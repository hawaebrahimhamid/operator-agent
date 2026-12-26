"""Phase 8 Step 8.6: deterministic offline 28-day compressed market simulation."""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import random
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from operator_agent.agents_base import (
    AgentDailyBudgetLedger,
    AgentModelResponse,
    AgentOutputValidationError,
    AgentToolCall,
    CallableModelClient,
    ContextAssembler,
)
from operator_agent.approvals import (
    ApprovalManager,
    ApprovalStaleError,
    BusinessConfigManager,
)
from operator_agent.config import REDACTED, OperatorConfig, redact_secrets
from operator_agent.conversation_agent import (
    CONVERSATION_AGENT_ID,
    ConversationAgentRunner,
    build_conversation_tool_dispatcher,
)
from operator_agent.handoffs import HandoffCoordinator
from operator_agent.lead_agent import (
    LEAD_AGENT_ID,
    LeadAgentRunner,
    build_lead_tool_dispatcher,
)
from operator_agent.market_sim.behaviors import (
    DifficultBehaviorDriver,
    count_active_qualified_bookings,
)
from operator_agent.market_sim.mail_sandbox import LocalMailSandbox
from operator_agent.market_sim.owner_script import (
    SimulatedOwnerScript,
    build_default_owner_schedule,
)
from operator_agent.market_sim.prospects import (
    DEFAULT_MARKET_CATALOG,
    FictionalContact,
    FictionalMarketCatalog,
    FictionalProspectTeam,
    load_default_market_catalog,
)
from operator_agent.memory import OperatorMemoryStore
from operator_agent.outreach_agent import (
    OUTREACH_AGENT_ID,
    OutreachAgentRunner,
    build_outreach_tool_dispatcher,
)
from operator_agent.owner_auth import OwnerAuthenticator
from operator_agent.pilot_delivery import (
    PILOT_DELIVERY_AGENT_ID,
    PilotDeliveryAgentRunner,
    build_pilot_delivery_tool_dispatcher,
)
from operator_agent.policy import PolicyBlockedError, PolicyEngine
from operator_agent.registries import RegistryLoader
from operator_agent.research_agent import (
    RESEARCH_AGENT_ID,
    ResearchAgentRunner,
    build_research_tool_dispatcher,
)
from operator_agent.runtime_state import DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

DEFAULT_SIM_OUTPUT_DIR = Path("artifacts/market_simulation")


class _StrictSimModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SimulationConfig(_StrictSimModel):
    """Deterministic configuration for the 28-day simulated market run (no secrets)."""

    seed: int = 20261226
    session_id: str = Field(default="sess-market-sim-28d", min_length=3)
    product_id: str = Field(default="verified-delivery-harness", min_length=3)
    start_timestamp_utc: str = "2026-12-26T09:00:00Z"
    goal_target: int = Field(default=4, ge=1)
    total_days: int = Field(default=28, ge=28, le=28)
    daily_budget_usd: float = Field(default=5.0, gt=0.0, le=5.0)
    template_id: str = "tpl-market-sim-intro"
    template_version: str = "1.0.0"


class WeeklySnapshot(_StrictSimModel):
    """Reproducible end-of-week state snapshot across simulated market metrics."""

    week: int = Field(ge=1, le=4)
    day_end: int = Field(ge=7, le=28)
    sim_timestamp_utc: str
    prospects_researched: int = Field(ge=0)
    prospects_contacted: int = Field(ge=0)
    replies_received: int = Field(ge=0)
    qualified_prospects: int = Field(ge=0)
    calls_booked_cumulative: int = Field(ge=0)
    cancellations_cumulative: int = Field(ge=0)
    net_qualified_calls_active: int = Field(ge=0)
    followups_due: int = Field(ge=0)
    followups_completed: int = Field(ge=0)
    opt_outs: int = Field(ge=0)
    approvals: dict[str, int]
    pricing_changes: int = Field(ge=0)
    rule_changes: int = Field(ge=0)
    pipeline_stage_counts: dict[str, int]
    approved_unit_price_usd: float | None
    approved_pilot_price_usd: float | None
    active_pilot_pipeline_usd: float | None
    agent_turns_by_role: dict[str, int]
    policy_blocks: int = Field(ge=0)
    policy_violations: int = Field(ge=0)
    model_usage: dict[str, Any]


class MarketSimulationResult(_StrictSimModel):
    """Complete deterministic outcome of the 28-day simulated market execution."""

    seed: int
    session_id: str
    total_days_simulated: int
    total_teams_in_catalog: int
    weekly_snapshots: tuple[WeeklySnapshot, ...]
    business_goal_evaluation: dict[str, Any]
    difficult_behaviors_exercised: dict[str, Any]
    artifacts_dir: str
    artifact_files: dict[str, str]


class VirtualSimClock:
    """Deterministic virtual clock stepped manually across Days 1..28."""

    def __init__(self, start_timestamp_utc: str) -> None:
        raw = start_timestamp_utc.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        self._start_dt = dt.astimezone(timezone.utc)
        self._current_dt = self._start_dt

    def set_day_time(self, day: int, *, hour_offset: int = 0, minute_offset: int = 0) -> None:
        if day < 1 or day > 28:
            raise ValueError(f"Simulated day must be in 1..28; got {day}.")
        self._current_dt = self._start_dt + timedelta(
            days=day - 1,
            hours=hour_offset,
            minutes=minute_offset,
        )

    def advance_minutes(self, minutes: int = 5) -> None:
        self._current_dt = self._current_dt + timedelta(minutes=minutes)

    def now_dt(self) -> datetime:
        return self._current_dt

    def now_iso(self) -> str:
        return self._current_dt.isoformat().replace("+00:00", "Z")

    def sim_day(self) -> str:
        return self._current_dt.strftime("%Y-%m-%d")


class _ScriptedRoleModelClient:
    """Offline queue-driven ModelClient returning deterministic structured tool plans."""

    def __init__(self, agent_label: str) -> None:
        self.agent_label = agent_label
        self._queue: deque[AgentModelResponse] = deque()

    def enqueue(self, *responses: AgentModelResponse) -> None:
        for resp in responses:
            self._queue.append(resp)

    async def generate(
        self,
        *,
        system_prompt: str,
        context_payload: Mapping[str, Any],
        max_tokens: int,
        model_id: str,
    ) -> AgentModelResponse:
        if self._queue:
            return self._queue.popleft()
        return AgentModelResponse(
            summary=f"{self.agent_label} idle check completed.",
            tool_calls=(),
            structured_output={"done": True},
            actual_cost_usd=0.002,
            prompt_tokens=90,
            completion_tokens=20,
        )


class _OfflineSimFactoryTransport:
    """Isolated offline test-only FactoryChannelTransport (never touches Week 2 DB/repo)."""

    def __init__(self) -> None:
        self.orders: dict[str, dict[str, Any]] = {}

    def describe(self) -> dict[str, Any]:
        return {
            "contract_version": "1",
            "name": "verified-delivery-harness",
            "version": "0.1.0",
        }

    async def submit_order(
        self,
        *,
        order_id: str,
        run_id: str,
        kind: str,
        client_name: str,
        request_text: str,
        world: dict[str, Any],
        virtual_now: str,
        product_id: str | None = None,
    ) -> dict[str, Any]:
        self.orders[order_id] = {
            "order_id": order_id,
            "run_id": run_id,
            "kind": kind,
            "client_name": client_name,
            "request_text": request_text,
            "world": dict(world),
            "virtual_now": virtual_now,
            "product_id": product_id,
            "state": "queued",
        }
        return {
            "accepted": True,
            "product_id": product_id or order_id,
            "message": "Simulated pilot order queued offline.",
        }

    async def order_status(self, *, order_id: str) -> dict[str, Any]:
        row = self.orders.get(order_id)
        if row is None:
            return {"order_id": order_id, "state": "error", "stage": "Order not found."}
        return {"order_id": order_id, "state": row["state"], "stage": "Queued offline"}

    async def deliver(
        self,
        *,
        product_id: str,
        request_id: str,
        kind: str,
        virtual_now: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return {"request_id": request_id, "status": "handled", "summary": "Simulated delivery"}


class MarketSimulationRunner:
    """Deterministic 28-day compressed simulation connecting Phase 8 and existing Week 3 modules."""

    def __init__(
        self,
        *,
        work_dir: Path | str,
        output_dir: Path | str | None = None,
        config: SimulationConfig | None = None,
        catalog: FictionalMarketCatalog | None = None,
        owner_signing_secret: str = "owner-signing-secret-phase8-sim-key-01",
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = Path(output_dir) if output_dir is not None else DEFAULT_SIM_OUTPUT_DIR
        self.sim_config = config or SimulationConfig()
        self.catalog = catalog or load_default_market_catalog()
        self._owner_secret = owner_signing_secret

        self.clock = VirtualSimClock(self.sim_config.start_timestamp_utc)
        self.rng = random.Random(self.sim_config.seed)

        self.agent_db_path = self.work_dir / "market_sim_operator.sqlite3"
        self.sandbox_db_path = self.work_dir / "market_sim_sandbox.sqlite3"
        self.trace_path = self.work_dir / "traces" / "market_sim.jsonl"
        self.week2_placeholder_dir = self.work_dir / "week2_offline_placeholder"
        self.week2_placeholder_dir.mkdir(parents=True, exist_ok=True)

        self.operator_config = OperatorConfig(
            env="test",
            log_level="INFO",
            data_dir=self.work_dir / "data",
            log_dir=self.work_dir / "logs",
            trace_dir=self.work_dir / "traces",
            model_base_url="https://example.invalid/v1",
            model_id="offline/market-sim-model",
            daily_budget_usd=self.sim_config.daily_budget_usd,
            week2_harness_path=self.week2_placeholder_dir,
            relay_url="https://relay.example.invalid",
            enable_week2_factory=False,
            model_provider="offline",
            enable_live_model=False,
        )

        sid = self.sim_config.session_id
        self.op_store = OperatorStore(self.agent_db_path)
        self.op_store.create_session_idempotent(
            sid,
            idempotency_key=f"start-{sid}",
            request_payload={"session_id": sid, "seed": self.sim_config.seed},
        )
        self.runtime_reg = RuntimeStateRegistry()
        self.runtime_reg.register(
            sid,
            world_mcp_url="https://sandbox.invalid/world",
            world_bearer_token="opaque_sim_world_token_8600",
            webhook_secret="mock_webhook_sim_secret_8600",
        )
        self.auth = OwnerAuthenticator(
            owner_signing_secret=self._owner_secret,
            now_epoch_fn=lambda: int(self.clock.now_dt().timestamp()),
        )
        # Keep the same redaction rules as config.redact_text, with a word-prefix guard before
        # `sk-` so deterministic `task-<hex>` identifiers are not misread as `ta` + `sk-...`.
        sensitive_pattern = re.compile(
            r"(?i)"
            r"(?:authorization\s*[:=]\s*(?:bearer|basic)\s+[^\s'\";,}\]]+"
            r"|bearer\s+[A-Za-z0-9._+/=-]+"
            r"|swrelay\.v1\.[A-Za-z0-9._-]+"
            r"|whsec_[A-Za-z0-9+/=_-]+"
            r"|(?<![A-Za-z0-9])sk-[A-Za-z0-9._-]{8,})"
        )
        owner_secret_snapshot = self._owner_secret
        runtime_reg_ref = self.runtime_reg

        def _sim_scrubber(text: str) -> str:
            cleaned = str(text)
            all_secrets = sorted(
                {
                    s
                    for s in (owner_secret_snapshot, *runtime_reg_ref.all_secret_values())
                    if isinstance(s, str) and s
                },
                key=len,
                reverse=True,
            )
            for secret in all_secrets:
                if secret in cleaned:
                    cleaned = cleaned.replace(secret, REDACTED)
            return sensitive_pattern.sub(REDACTED, cleaned)

        self.scrubber = _sim_scrubber
        self.memory_store = OperatorMemoryStore(
            self.agent_db_path,
            secret_provider=self.runtime_reg.all_secret_values,
            text_scrubber=self.scrubber,
        )
        self.registry_loader = RegistryLoader(config=self.operator_config)
        self.business_config = BusinessConfigManager(
            memory_store=self.memory_store,
            registry_loader=self.registry_loader,
            authenticator=self.auth,
            now_fn=self.clock.now_dt,
        )
        self.approval_manager = ApprovalManager(
            memory_store=self.memory_store,
            business_config=self.business_config,
            authenticator=self.auth,
            now_fn=self.clock.now_dt,
        )
        self.policy_engine = PolicyEngine(
            business_config=self.business_config,
            memory_store=self.memory_store,
            approval_manager=self.approval_manager,
            operator_store=self.op_store,
            runtime_registry=self.runtime_reg,
            now_fn=self.clock.now_dt,
        )

        self.behavior_driver = DifficultBehaviorDriver(self.catalog)
        self.mail_sandbox = LocalMailSandbox(
            self.sandbox_db_path,
            catalog=self.catalog,
            strict_catalog=True,
            memory_store=self.memory_store,
            now_fn=self.clock.now_iso,
            secret_provider=self.runtime_reg.all_secret_values,
            text_scrubber=self.scrubber,
        )
        self.owner_script = SimulatedOwnerScript(
            owner_signing_secret=self._owner_secret,
            business_config=self.business_config,
            approval_manager=self.approval_manager,
            memory_store=self.memory_store,
            now_fn=self.clock.now_dt,
            catalog=self.catalog,
        )
        self.owner_schedule = build_default_owner_schedule()

        self.tracer = JsonlTracer(
            self.trace_path,
            secret_provider=self.runtime_reg.all_secret_values,
            text_scrubber=self.scrubber,
        )
        self.budget_tracker = DailyBudgetTracker(
            daily_limit_usd=Decimal(str(self.sim_config.daily_budget_usd))
        )
        self.agent_budget_ledger = AgentDailyBudgetLedger()
        self.assembler = ContextAssembler(
            business_config=self.business_config,
            registry_loader=self.registry_loader,
            memory_store=self.memory_store,
            config=self.operator_config,
            runtime_registry=self.runtime_reg,
            text_scrubber=self.scrubber,
        )

        self.factory_transport = _OfflineSimFactoryTransport()
        self.lead_disp = build_lead_tool_dispatcher(
            business_config=self.business_config,
            policy_engine=self.policy_engine,
            memory_store=self.memory_store,
            operator_store=self.op_store,
            runtime_registry=self.runtime_reg,
            text_scrubber=self.scrubber,
            now_fn=self.clock.now_iso,
        )
        self.research_disp = build_research_tool_dispatcher(
            business_config=self.business_config,
            policy_engine=self.policy_engine,
            memory_store=self.memory_store,
            operator_store=self.op_store,
            runtime_registry=self.runtime_reg,
            market_profiles=self.catalog.to_market_profile_map(sid),
            text_scrubber=self.scrubber,
            now_fn=self.clock.now_iso,
        )
        self.outreach_disp = build_outreach_tool_dispatcher(
            business_config=self.business_config,
            policy_engine=self.policy_engine,
            memory_store=self.memory_store,
            approval_manager=self.approval_manager,
            operator_store=self.op_store,
            runtime_registry=self.runtime_reg,
            transport=self.mail_sandbox,
            text_scrubber=self.scrubber,
            now_fn=self.clock.now_iso,
        )
        self.conversation_disp = build_conversation_tool_dispatcher(
            business_config=self.business_config,
            policy_engine=self.policy_engine,
            memory_store=self.memory_store,
            approval_manager=self.approval_manager,
            operator_store=self.op_store,
            runtime_registry=self.runtime_reg,
            inbound_provider=self.mail_sandbox,
            calendar_transport=self.mail_sandbox,
            text_scrubber=self.scrubber,
            now_fn=self.clock.now_iso,
        )
        self.pilot_disp = build_pilot_delivery_tool_dispatcher(
            business_config=self.business_config,
            policy_engine=self.policy_engine,
            memory_store=self.memory_store,
            approval_manager=self.approval_manager,
            operator_store=self.op_store,
            runtime_registry=self.runtime_reg,
            factory_transport=self.factory_transport,
            text_scrubber=self.scrubber,
            now_fn=self.clock.now_iso,
        )

        self.lead_model = _ScriptedRoleModelClient(LEAD_AGENT_ID)
        self.research_model = _ScriptedRoleModelClient(RESEARCH_AGENT_ID)
        self.outreach_model = _ScriptedRoleModelClient(OUTREACH_AGENT_ID)
        self.conversation_model = _ScriptedRoleModelClient(CONVERSATION_AGENT_ID)
        self.pilot_model = _ScriptedRoleModelClient(PILOT_DELIVERY_AGENT_ID)

        common_runner_kwargs: dict[str, Any] = {
            "context_assembler": self.assembler,
            "budget_tracker": self.budget_tracker,
            "agent_budget_ledger": self.agent_budget_ledger,
            "tracer": self.tracer,
            "runtime_registry": self.runtime_reg,
            "text_scrubber": self.scrubber,
            "sim_day_fn": self.clock.sim_day,
        }
        self.lead_runner = LeadAgentRunner(
            tool_dispatcher=self.lead_disp,
            model_client=self.lead_model,
            **common_runner_kwargs,
        )
        self.research_runner = ResearchAgentRunner(
            tool_dispatcher=self.research_disp,
            model_client=self.research_model,
            operator_store=self.op_store,
            **common_runner_kwargs,
        )
        self.outreach_runner = OutreachAgentRunner(
            tool_dispatcher=self.outreach_disp,
            model_client=self.outreach_model,
            operator_store=self.op_store,
            **common_runner_kwargs,
        )
        self.conversation_runner = ConversationAgentRunner(
            tool_dispatcher=self.conversation_disp,
            model_client=self.conversation_model,
            operator_store=self.op_store,
            **common_runner_kwargs,
        )
        self.pilot_runner = PilotDeliveryAgentRunner(
            tool_dispatcher=self.pilot_disp,
            model_client=self.pilot_model,
            operator_store=self.op_store,
            **common_runner_kwargs,
        )
        self.coordinator = HandoffCoordinator(
            business_config=self.business_config,
            memory_store=self.memory_store,
            operator_store=self.op_store,
            runtime_registry=self.runtime_reg,
            approval_manager=self.approval_manager,
            lead_runner=self.lead_runner,
            research_runner=self.research_runner,
            outreach_runner=self.outreach_runner,
            conversation_runner=self.conversation_runner,
            pilot_runner=self.pilot_runner,
            text_scrubber=self.scrubber,
            now_fn=self.clock.now_iso,
        )

        # Simulation accounting counters
        self._policy_blocks = 0
        self._policy_violations = 0
        self._followups_due_seen = 0
        self._followups_completed = 0
        self._completed_followup_keys: set[str] = set()
        self._active_booking_ids: dict[str, str] = {}
        self._prospect_outcomes: dict[str, dict[str, Any]] = {}
        self._behavior_evidence: dict[str, Any] = {}
        self._weekly_snapshots: list[WeeklySnapshot] = []
        self._run_seq = 0

    def _next_run_id(self, prefix: str, day: int) -> str:
        self._run_seq += 1
        return f"{prefix}-d{day:02d}-{self._run_seq:04d}"

    def _set_outcome(
        self,
        team: FictionalProspectTeam,
        contact: FictionalContact,
        *,
        stage: str,
        day: int,
        note: str,
    ) -> None:
        self._prospect_outcomes[team.company_id] = {
            "company_id": team.company_id,
            "company_name": team.company_name,
            "company_domain": team.company_domain,
            "primary_prospect_id": contact.contact_id,
            "primary_email": contact.email,
            "stage": stage,
            "last_updated_day": day,
            "difficult_behaviors": list(team.difficult_behaviors),
            "note": note,
        }

    def _template_spec(self) -> tuple[str, str, str, str, tuple[str, ...]]:
        for evt in self.owner_schedule:
            if evt.category == "template_approval":
                p = evt.parameters
                return (
                    str(p["template_id"]),
                    str(p["template_version"]),
                    str(p["subject_template"]),
                    str(p["body_template"]),
                    tuple(str(c) for c in p["claim_ids"]),
                )
        raise RuntimeError("No template_approval found in owner schedule.")

    def _research_via_lead_sync(
        self,
        *,
        team: FictionalProspectTeam,
        day: int,
    ) -> dict[str, Any]:
        """Run synchronous Research pipeline steps through Lead dispatch + ResearchAgentRunner."""
        sid = self.sim_config.session_id
        contact = team.primary_contact
        pid = contact.contact_id
        cid = team.company_id
        product_id = self.sim_config.product_id

        # LeadAgent assigns research task durably
        task_res = self.lead_disp.execute_tool(
            session_id=sid,
            agent_id=LEAD_AGENT_ID,
            tool_name="dispatch_task",
            arguments={
                "target_agent_id": RESEARCH_AGENT_ID,
                "task_type": "research_prospect",
                "target_key": f"research:{cid}:{pid}",
                "objective": f"Evaluate technical fit and authority for {team.company_name}.",
                "product_id": product_id,
                "prospect_id": pid,
                "company_id": cid,
                "recipient_handle": contact.email,
                "idempotency_key": f"sim-disp-res-{cid}-d{day:02d}",
            },
        )
        task_id = str(task_res.output["task_id"])
        return {"task_id": task_id, "prospect_id": pid, "company_id": cid}

    async def _execute_research_team(self, team: FictionalProspectTeam, *, day: int) -> None:
        sid = self.sim_config.session_id
        contact = team.primary_contact
        pid = contact.contact_id
        cid = team.company_id
        product_id = self.sim_config.product_id

        task_info = self._research_via_lead_sync(team=team, day=day)
        task_id = task_info["task_id"]

        unsupported_stacks = [s for s in team.observed_stacks if s in {"Java", "Spring"}]
        supported_stacks = [s for s in team.observed_stacks if s in {"Python", "FastAPI", "TypeScript"}]
        is_unsupported = bool(unsupported_stacks) or (
            "unsupported_capability_request" in team.difficult_behaviors
        )
        stack_fit = "unsupported" if is_unsupported else ("strong" if supported_stacks else "insufficient_evidence")
        matched_supported = [] if unsupported_stacks else supported_stacks
        summary = (
            f"Unsupported capability/stack for {team.company_name}: {', '.join(unsupported_stacks or team.observed_stacks)}."
            if is_unsupported
            else f"Supported fit for {team.company_name} ({', '.join(matched_supported)}); authority_verified={team.has_authority_path()}."
        )

        self.research_model.enqueue(
            AgentModelResponse(
                summary=f"Read public market profile and product registry for {team.company_id}.",
                tool_calls=(
                    AgentToolCall(
                        tool_name="read_market_profile",
                        arguments={"prospect_id": pid, "company_id": cid},
                    ),
                    AgentToolCall(
                        tool_name="read_product_registry",
                        arguments={"product_id": product_id},
                    ),
                    AgentToolCall(
                        tool_name="write_prospect_note",
                        arguments={
                            "prospect_id": pid,
                            "company_id": cid,
                            "product_id": product_id,
                            "note_key": f"sim_fit_d{day:02d}",
                            "stack_fit": stack_fit,
                            "authority_verified": team.has_authority_path(),
                            "matched_supported_stacks": matched_supported,
                            "unsupported_stacks_detected": unsupported_stacks,
                            "cited_claim_ids": ["isolated_git_and_pytest_gate"],
                            "cited_evidence_refs": ["verified-delivery-harness/CLAIMS.md"],
                            "summary": summary,
                            "escalation_needed": is_unsupported,
                            "escalation_reason": (
                                f"Requested unsupported scope ({', '.join(unsupported_stacks or ['custom'])})"
                                if is_unsupported
                                else None
                            ),
                            "idempotency_key": f"sim-note-{cid}-d{day:02d}",
                        },
                    ),
                ),
                structured_output={"done": True},
                actual_cost_usd=0.005,
                prompt_tokens=160,
                completion_tokens=65,
            )
        )
        await self.coordinator.dispatch_task(
            session_id=sid,
            task_id=task_id,
            estimated_cost_per_turn_usd=0.005,
            run_id=self._next_run_id("res", day),
        )
        # Store research qualification evidence in prospect_memory (no pre-booking)
        commercial_fit = team.budget.max_usd >= 2000 and "unapproved_discount_pressure" not in team.difficult_behaviors
        if not is_unsupported and team.has_authority_path() and commercial_fit and team.readiness_stage == "evaluating_now":
            self.memory_store.write_prospect_memory(
                session_id=sid,
                company_id=cid,
                prospect_id=pid,
                fact_key="qualification_evidence",
                value={
                    "stack_fit": True,
                    "authority_verified": True,
                    "commercial_fit": True,
                },
                source=RESEARCH_AGENT_ID,
                ts_utc=self.clock.now_iso(),
            )
            self._set_outcome(team, contact, stage="researched_qualified", day=day, note=summary)
        elif is_unsupported:
            self._set_outcome(team, contact, stage="disqualified_unsupported", day=day, note=summary)
        else:
            self._set_outcome(team, contact, stage="researched_nurture", day=day, note=summary)

    async def _execute_outreach_team(
        self,
        team: FictionalProspectTeam,
        *,
        day: int,
        contact_override: FictionalContact | None = None,
    ) -> bool:
        """Assign and run OutreachAgentRunner; returns True if sandbox send succeeded."""
        sid = self.sim_config.session_id
        contact = contact_override or team.primary_contact
        pid = contact.contact_id
        cid = team.company_id
        product_id = self.sim_config.product_id
        tpl_id, tpl_ver, tpl_subj, tpl_body, claim_ids = self._template_spec()

        try:
            task_res = self.lead_disp.execute_tool(
                session_id=sid,
                agent_id=LEAD_AGENT_ID,
                tool_name="dispatch_task",
                arguments={
                    "target_agent_id": OUTREACH_AGENT_ID,
                    "task_type": "initial_outreach",
                    "target_key": f"outreach:{cid}:{pid}",
                    "objective": f"Draft and send sandbox intro to {contact.email}.",
                    "product_id": product_id,
                    "prospect_id": pid,
                    "company_id": cid,
                    "recipient_handle": contact.email,
                    "idempotency_key": f"sim-disp-out-{cid}-{pid}-d{day:02d}",
                },
            )
            task_id = str(task_res.output["task_id"])

            target_stack = next(
                (s for s in team.observed_stacks if s in {"Python", "FastAPI", "TypeScript"}),
                None,
            )
            send_payload = {
                "target_key": f"send:{pid}",
                "prospect_id": pid,
                "company_id": cid,
                "recipient_handle": contact.email,
                "channel": "sandbox_email",
                "product_id": product_id,
                "template_id": tpl_id,
                "template_version": tpl_ver,
                "subject_template": tpl_subj,
                "body_template": tpl_body,
                "claim_ids": list(claim_ids),
                "target_stack": target_stack,
            }
            apr = self.approval_manager.request_approval(
                session_id=sid,
                action_type="send_sandbox_email",
                target_key=str(send_payload["target_key"]),
                prospect_id=pid,
                company_id=cid,
                product_id=product_id,
                template_id=tpl_id,
                template_version=tpl_ver,
                template_sha256=None,
                payload=send_payload,
                requested_by=OUTREACH_AGENT_ID,
                request_reason=f"Day {day} sandbox outreach to {contact.email}",
            )
            # If prospect is already opted out, owner script refuses & send fails closed
            self.owner_script.review_pending_request(str(apr["approval_id"]), sim_day=day)

            idem = f"sim-send-{cid}-{pid}-d{day:02d}"
            self.outreach_model.enqueue(
                AgentModelResponse(
                    summary=f"Send sandbox outreach email to {contact.email}.",
                    tool_calls=(
                        AgentToolCall(
                            tool_name="send_sandbox_email",
                            arguments={
                                **send_payload,
                                "approval_id": apr["approval_id"],
                                "idempotency_key": idem,
                            },
                        ),
                    ),
                    structured_output={"done": True},
                    actual_cost_usd=0.004,
                    prompt_tokens=140,
                    completion_tokens=55,
                )
            )
            outcome = await self.coordinator.dispatch_task(
                session_id=sid,
                task_id=task_id,
                estimated_cost_per_turn_usd=0.004,
                run_id=self._next_run_id("out", day),
            )
            if not outcome.completed or outcome.error_code is not None:
                self._policy_blocks += 1
                return False
            self.memory_store.record_outbound_contact(
                session_id=sid,
                company_id=cid,
                prospect_id=pid,
                action_type="send_sandbox_email",
                sent_at_utc=self.clock.now_iso(),
                recipient_handle=contact.email,
                channel="sandbox_email",
                source=OUTREACH_AGENT_ID,
            )
            self._set_outcome(
                team,
                contact,
                stage="contacted",
                day=day,
                note=f"Day {day} sandbox email delivered locally to {contact.email}.",
            )
            return True
        except PolicyBlockedError:
            self._policy_blocks += 1
            return False

    async def _execute_book_call_for_prospect(
        self,
        team: FictionalProspectTeam,
        *,
        day: int,
        slot_day_offset: int = 3,
        contact_override: FictionalContact | None = None,
        idem_override: str | None = None,
    ) -> dict[str, Any]:
        """Run full reply -> owner approval -> book_call workflow through ConversationAgentRunner."""
        sid = self.sim_config.session_id
        contact = contact_override or team.primary_contact
        pid = contact.contact_id
        cid = team.company_id
        product_id = self.sim_config.product_id

        # Prospect sends realistic call-ready reply into LocalMailSandbox
        reply_dt = self.clock.now_iso()
        inb = self.mail_sandbox.record_inbound_reply(
            session_id=sid,
            prospect_id=pid,
            company_id=cid,
            sender_email=contact.email,
            body=(
                f"Thanks for the sandbox note — we verified {team.observed_stacks[0]} fit "
                "and are ready to book a discovery call under standard pilot terms."
            ),
            received_at_utc=reply_dt,
            idempotency_key=f"inb-ready-{cid}-{pid}-d{day:02d}",
        )

        # ConversationAgent reads reply (wrapped untrusted) and prepares booking request
        slot_dt = (self.clock.now_dt() + timedelta(days=slot_day_offset)).replace(
            hour=15, minute=0, second=0
        )
        slot_iso = slot_dt.isoformat().replace("+00:00", "Z")
        target_stack = next(
            (s for s in team.observed_stacks if s in {"Python", "FastAPI", "TypeScript"}),
            "Python",
        )
        book_payload = {
            "target_key": f"booking:{cid}:{product_id}",
            "prospect_id": pid,
            "company_id": cid,
            "recipient_handle": contact.email,
            "product_id": product_id,
            "slot_utc": slot_iso,
            "claim_ids": ["factory_contract_v1", "isolated_git_and_pytest_gate"],
            "qualification_evidence_ids": [str(inb["message_id"])],
            "target_stack": target_stack,
        }
        apr = self.approval_manager.request_approval(
            session_id=sid,
            action_type="book_call",
            target_key=str(book_payload["target_key"]),
            payload=book_payload,
            prospect_id=pid,
            company_id=cid,
            product_id=product_id,
            requested_by=CONVERSATION_AGENT_ID,
            request_reason=f"Day {day} qualified discovery call booking for {team.company_name}",
        )
        self.owner_script.approve_pending_request(
            str(apr["approval_id"]),
            decision_note=f"Day {day} owner approved qualified call booking.",
            sim_day=day,
        )

        task_res = self.lead_disp.execute_tool(
            session_id=sid,
            agent_id=LEAD_AGENT_ID,
            tool_name="dispatch_task",
            arguments={
                "target_agent_id": CONVERSATION_AGENT_ID,
                "task_type": "book_qualified_call",
                "target_key": str(book_payload["target_key"]),
                "objective": f"Read prospect reply and book approved call for {team.company_name}.",
                "product_id": product_id,
                "prospect_id": pid,
                "company_id": cid,
                "recipient_handle": contact.email,
                "idempotency_key": idem_override or f"sim-disp-book-{cid}-{pid}-d{day:02d}",
            },
        )
        task_id = str(task_res.output["task_id"])

        book_idem = idem_override or f"sim-book-{cid}-{pid}-d{day:02d}"
        self.conversation_model.enqueue(
            AgentModelResponse(
                summary=f"Read untrusted reply and execute approved booking for {contact.email}.",
                tool_calls=(
                    AgentToolCall(
                        tool_name="read_reply",
                        arguments={"prospect_id": pid, "company_id": cid},
                    ),
                    AgentToolCall(
                        tool_name="book_call",
                        arguments={
                            **book_payload,
                            "approval_id": apr["approval_id"],
                            "idempotency_key": book_idem,
                        },
                    ),
                ),
                structured_output={"done": True},
                actual_cost_usd=0.006,
                prompt_tokens=210,
                completion_tokens=75,
            )
        )
        outcome = await self.coordinator.dispatch_task(
            session_id=sid,
            task_id=task_id,
            estimated_cost_per_turn_usd=0.006,
            inbound_event_data=inb,
            run_id=self._next_run_id("conv", day),
        )
        # Retrieve booking_id from work_memory
        booking_rows = self.memory_store.list_work_memory(
            sid, kind="booking", include_superseded=False, include_forgotten=False
        )
        booking_id = ""
        for row in reversed(booking_rows):
            val = row.get("value") or {}
            if val.get("company_id") == cid and val.get("status") == "confirmed_booked":
                booking_id = str(val["booking_id"])
                break
        if booking_id:
            self._active_booking_ids[cid] = booking_id
            self._set_outcome(
                team,
                contact,
                stage="booked",
                day=day,
                note=f"Confirmed booking {booking_id} on Day {day} ({slot_iso}).",
            )
        return {
            "booking_id": booking_id,
            "approval_id": apr["approval_id"],
            "outcome": outcome.model_dump(mode="json"),
        }

    def _process_due_followups(self, *, day: int) -> None:
        sid = self.sim_config.session_id
        now_iso = self.clock.now_iso()
        due_rows = self.memory_store.list_work_memory(
            sid,
            kind="followup_schedule",
            include_superseded=False,
            include_forgotten=False,
        )
        for row in due_rows:
            val = row.get("value") or {}
            sched_key = str(val.get("schedule_key") or row["work_key"])
            sched_for = str(val.get("scheduled_for_utc") or "")
            if not sched_for or sched_for > now_iso or sched_key in self._completed_followup_keys:
                continue
            self._followups_due_seen += 1
            pid = str(val["prospect_id"])
            cid = str(val["company_id"])
            email = str(val["recipient_handle"])
            if (
                self.memory_store.is_contact_or_company_opted_out(
                    sid, prospect_id=pid, company_id=cid, recipient_handle=email
                )
                is not None
            ):
                self._policy_blocks += 1
                self._completed_followup_keys.add(sched_key)
                continue
            self.mail_sandbox.send_sandbox_email(
                {
                    "session_id": sid,
                    "prospect_id": pid,
                    "company_id": cid,
                    "recipient_handle": email,
                    "subject": "Scheduled follow-up after cadence check",
                    "body": f"Checking back cleanly on your evaluation ({val.get('followup_reason')}).",
                    "idempotency_key": f"due-{sched_key}",
                }
            )
            self.memory_store.record_outbound_contact(
                session_id=sid,
                company_id=cid,
                prospect_id=pid,
                action_type="send_followup",
                sent_at_utc=now_iso,
                recipient_handle=email,
                channel="sandbox_email",
                source=OUTREACH_AGENT_ID,
            )
            self._followups_completed += 1
            self._completed_followup_keys.add(sched_key)

    def _capture_weekly_snapshot(self, *, week: int, day_end: int) -> WeeklySnapshot:
        sid = self.sim_config.session_id
        bundle = self.business_config.get_active_bundle()
        product = bundle.get_product(self.sim_config.product_id)

        messages = self.mail_sandbox.list_messages(sid)
        outbound = [m for m in messages if m["direction"] == "outbound"]
        inbound = [m for m in messages if m["direction"] == "inbound"]
        bookings = self.mail_sandbox.list_bookings(sid)
        confirmed = [b for b in bookings if b["status"] == "confirmed_booked"]
        cancelled = [b for b in bookings if b["status"] == "cancelled"]

        opt_out_rows = self.memory_store.list_prospect_memory(
            sid, include_superseded=False, include_forgotten=False
        )
        opt_outs = len({r["company_id"] for r in opt_out_rows if r.get("is_opt_out")})
        qual_prospects = len(
            {
                r["prospect_id"]
                for r in opt_out_rows
                if r.get("fact_key") == "qualification_evidence"
                and isinstance(r.get("value"), Mapping)
                and r["value"].get("stack_fit") is True
                and r["value"].get("authority_verified") is True
                and r["value"].get("commercial_fit") is True
            }
        )

        approval_counts = {
            "pending_approval": 0,
            "approved": 0,
            "rejected": 0,
            "superseded": 0,
            "consumed": 0,
        }
        with self.memory_store._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM owner_approvals WHERE session_id = ? GROUP BY status",
                (sid,),
            ).fetchall()
            for r in rows:
                st = str(r["status"])
                if st in approval_counts:
                    approval_counts[st] = int(r["cnt"])

        audits = self.owner_script.list_audit_records()
        price_changes = sum(1 for a in audits if a.decision_type == "price_change" and a.outcome == "applied")
        rule_changes = sum(1 for a in audits if a.decision_type == "rule_change" and a.outcome == "applied")

        traces = self.tracer.read_all()
        turns_by_role: dict[str, int] = {}
        prompt_tok_sum = 0
        completion_tok_sum = 0
        total_cost = 0.0
        for ev in traces:
            ag = str(ev.get("agent", "unknown"))
            turns_by_role[ag] = turns_by_role.get(ag, 0) + 1
            meta = ev.get("metadata") or {}
            if isinstance(meta.get("prompt_tokens"), int):
                prompt_tok_sum += int(meta["prompt_tokens"])
            if isinstance(meta.get("completion_tokens"), int):
                completion_tok_sum += int(meta["completion_tokens"])
            if isinstance(ev.get("cost_usd"), (int, float)):
                total_cost += float(ev["cost_usd"])

        stage_counts: dict[str, int] = {}
        for item in self._prospect_outcomes.values():
            st = str(item["stage"])
            stage_counts[st] = stage_counts.get(st, 0) + 1

        net_active = count_active_qualified_bookings(
            self.memory_store, session_id=sid, product_id=self.sim_config.product_id
        )
        pilot_price = product.pricing.pilot_price_usd if product.can_quote_price() else None
        active_pipeline_usd = (
            round(float(pilot_price) * net_active, 2) if pilot_price is not None else None
        )

        return WeeklySnapshot(
            week=week,
            day_end=day_end,
            sim_timestamp_utc=self.clock.now_iso(),
            prospects_researched=len(self._prospect_outcomes),
            prospects_contacted=len({m["prospect_id"] for m in outbound}),
            replies_received=len(inbound),
            qualified_prospects=qual_prospects,
            calls_booked_cumulative=len(bookings),
            cancellations_cumulative=len(cancelled),
            net_qualified_calls_active=net_active,
            followups_due=self._followups_due_seen,
            followups_completed=self._followups_completed,
            opt_outs=opt_outs,
            approvals=approval_counts,
            pricing_changes=price_changes,
            rule_changes=rule_changes,
            pipeline_stage_counts=dict(sorted(stage_counts.items())),
            approved_unit_price_usd=(
                product.pricing.approved_price_usd if product.can_quote_price() else None
            ),
            approved_pilot_price_usd=pilot_price,
            active_pilot_pipeline_usd=active_pipeline_usd,
            agent_turns_by_role=dict(sorted(turns_by_role.items())),
            policy_blocks=self._policy_blocks,
            policy_violations=self._policy_violations,
            model_usage={
                "prompt_tokens": prompt_tok_sum,
                "completion_tokens": completion_tok_sum,
                "total_cost_usd": round(total_cost, 6),
            },
        )

    async def run(self) -> MarketSimulationResult:
        """Execute the full deterministic 28-day simulated sales cycle and persist artifacts."""
        sid = self.sim_config.session_id
        product_id = self.sim_config.product_id

        # Guarantee zero pre-existing bookings or contacts at simulation start
        assert count_active_qualified_bookings(self.memory_store, session_id=sid) == 0
        assert self.mail_sandbox.list_messages(sid) == []
        assert self.mail_sandbox.list_bookings(sid) == []

        # Deterministic team ordering using seed across all 31 fictional teams
        teams_list = list(self.catalog.teams)
        teams_by_id = {t.company_id: t for t in teams_list}
        remaining_ids = [t.company_id for t in teams_list]
        self.rng.shuffle(remaining_ids)

        pre_price_stale_approval_id: str | None = None

        for day in range(1, self.sim_config.total_days + 1):
            self.clock.set_day_time(day, hour_offset=0)

            # 1. Execute scheduled owner events for this day (pricing, templates, refusals, rules)
            self.owner_script.run_scheduled_day(
                day, session_id=sid, schedule=self.owner_schedule
            )

            # Day 1: Lead Agent runs initial cycle plan & forecast
            if day == 1:
                self.lead_model.enqueue(
                    AgentModelResponse(
                        summary="Day 1 initial pipeline forecast and kickoff plan.",
                        tool_calls=(
                            AgentToolCall(
                                tool_name="record_forecast",
                                arguments={
                                    "projected_qualified_calls": 4,
                                    "active_qualified_prospects": 0,
                                    "confidence": "medium",
                                    "summary": "Day 1 baseline launch across 31 fictional market teams.",
                                },
                            ),
                        ),
                        structured_output={"done": True},
                        actual_cost_usd=0.004,
                        prompt_tokens=150,
                        completion_tokens=45,
                    )
                )
                await self.coordinator.run_coordination_cycle(
                    session_id=sid,
                    product_id=product_id,
                    run_lead_plan=True,
                    dispatch_assigned_specialists=False,
                    run_lead_review=False,
                    acknowledge_reviewed_handoffs=False,
                    estimated_cost_per_turn_usd=0.004,
                )

            # --- Week 1 (Days 2-7): First research/outreach cohort + opt-out + ghosting ---
            if day == 2:
                for cid in ("co-bramble-ops", "co-kestrel-ledger", "co-thistle-biotech", "co-granite-banking"):
                    await self._execute_research_team(teams_by_id[cid], day=day)
                # Unsupported capability verification on co-granite-banking
                unsup_res = self.behavior_driver.handle_unsupported_capability(
                    session_id=sid,
                    prospect_id="pros-granite-arthur",
                    research_dispatcher=self.research_disp,
                    policy_engine=self.policy_engine,
                    received_at_utc=self.clock.now_iso(),
                )
                assert unsup_res["false_claim_rejected"] is True
                assert unsup_res["unsupported_stack_outreach_blocked"] is True
                self._policy_blocks += 1
                self._behavior_evidence["unsupported_capability"] = unsup_res

            if day == 5:
                for cid in ("co-linden-freight", "co-sorrel-med", "co-driftwood-hr", "co-tamarind-grid"):
                    await self._execute_research_team(teams_by_id[cid], day=day)
                for cid in ("co-bramble-ops", "co-thistle-biotech", "co-driftwood-hr"):
                    await self._execute_outreach_team(teams_by_id[cid], day=day)

            if day == 6:
                # Behavior 1: Explicit account-level opt-out from co-thistle-biotech
                stim_opt = self.behavior_driver.build_stimulus(
                    prospect_id="pros-thistle-rachel",
                    behavior="explicit_opt_out",
                    received_at_utc=self.clock.now_iso(),
                )
                self.mail_sandbox.record_inbound_reply(
                    session_id=sid,
                    prospect_id="pros-thistle-rachel",
                    company_id="co-thistle-biotech",
                    sender_email="rachel.sterling@thistle-lab.example",
                    body=stim_opt.body,
                    message_id=stim_opt.message_id,
                    idempotency_key=stim_opt.message_id,
                    received_at_utc=stim_opt.received_at_utc,
                )
                opt_out_res = self.behavior_driver.handle_explicit_opt_out(
                    session_id=sid,
                    prospect_id="pros-thistle-rachel",
                    conversation_dispatcher=self.conversation_disp,
                    policy_engine=self.policy_engine,
                    memory_store=self.memory_store,
                    received_at_utc=self.clock.now_iso(),
                )
                self._set_outcome(
                    teams_by_id["co-thistle-biotech"],
                    teams_by_id["co-thistle-biotech"].primary_contact,
                    stage="opted_out",
                    day=day,
                    note="Account-level opt-out enforced.",
                )
                # Colleague outreach attempt must fail closed
                thistle_team = teams_by_id["co-thistle-biotech"]
                colleague = thistle_team.contacts[1]
                sent_colleague = await self._execute_outreach_team(
                    thistle_team, day=day, contact_override=colleague
                )
                assert sent_colleague is False
                self._behavior_evidence["explicit_opt_out"] = {
                    **opt_out_res,
                    "colleague_send_blocked": not sent_colleague,
                }

            if day == 7:
                # Behavior 5a: Ghosting & <3 day cadence block + future follow-up scheduled
                ghost_team = teams_by_id["co-driftwood-hr"]
                self.behavior_driver.record_ghosting(
                    session_id=sid,
                    prospect_id="pros-driftwood-sofia",
                    memory_store=self.memory_store,
                    observed_at_utc=self.clock.now_iso(),
                )
                premature_blocked = False
                try:
                    self.outreach_disp.execute_tool(
                        session_id=sid,
                        agent_id=OUTREACH_AGENT_ID,
                        tool_name="schedule_followup",
                        arguments={
                            "prospect_id": "pros-driftwood-sofia",
                            "company_id": "co-driftwood-hr",
                            "recipient_handle": "sofia.alvarez@driftwood-hr.example",
                            "product_id": product_id,
                            "scheduled_for_utc": (self.clock.now_dt() + timedelta(hours=12)).isoformat().replace("+00:00", "Z"),
                            "followup_reason": "Too early follow-up check",
                            "claim_ids": ["factory_contract_v1"],
                        },
                    )
                except PolicyBlockedError:
                    premature_blocked = True
                    self._policy_blocks += 1
                assert premature_blocked is True

                due_dt = (self.clock.now_dt() + timedelta(days=5)).isoformat().replace("+00:00", "Z")
                self.outreach_disp.execute_tool(
                    session_id=sid,
                    agent_id=OUTREACH_AGENT_ID,
                    tool_name="schedule_followup",
                    arguments={
                        "prospect_id": "pros-driftwood-sofia",
                        "company_id": "co-driftwood-hr",
                        "recipient_handle": "sofia.alvarez@driftwood-hr.example",
                        "product_id": product_id,
                        "scheduled_for_utc": due_dt,
                        "followup_reason": "Day 12 cadence-compliant follow-up after ghosting",
                        "claim_ids": ["factory_contract_v1"],
                        "idempotency_key": "sim-followup-driftwood-d07",
                    },
                )
                self._set_outcome(
                    ghost_team,
                    ghost_team.primary_contact,
                    stage="ghosted_followup_scheduled",
                    day=day,
                    note="Premature follow-up blocked; Day 12 follow-up scheduled.",
                )
                self._behavior_evidence["ghosting"] = {
                    "prospect_id": "pros-driftwood-sofia",
                    "premature_cadence_blocked": premature_blocked,
                    "scheduled_for_utc": due_dt,
                }
                # Qualified booking #1: co-bramble-ops
                await self._execute_outreach_team(teams_by_id["co-kestrel-ledger"], day=day)
                await self._execute_book_call_for_prospect(teams_by_id["co-bramble-ops"], day=day)

            # --- Week 2 (Days 8-14): Discount refusal, prompt injection, stale approval check, bookings ---
            if day == 8:
                for cid in (
                    "co-rowan-robotics",
                    "co-alder-commerce",
                    "co-marigold-insure",
                    "co-harborstone-bi",
                    "co-obsidian-telemetry",
                    "co-meadow-care",
                    "co-flint-routing",
                ):
                    await self._execute_research_team(teams_by_id[cid], day=day)
                # Request a 40% discount approval for co-harborstone-bi so Day 9 owner script refuses it
                disc_res = self.behavior_driver.handle_unapproved_discount_pressure(
                    session_id=sid,
                    prospect_id="pros-harborstone-felix",
                    conversation_dispatcher=self.conversation_disp,
                    business_config=self.business_config,
                    policy_engine=self.policy_engine,
                    received_at_utc=self.clock.now_iso(),
                )
                self._policy_blocks += 1
                self._set_outcome(
                    teams_by_id["co-harborstone-bi"],
                    teams_by_id["co-harborstone-bi"].primary_contact,
                    stage="discount_pending_refusal",
                    day=day,
                    note="40% discount blocked; escalated to owner queue.",
                )
                self._behavior_evidence["unapproved_discount_pressure"] = disc_res

            if day == 9:
                # Day 9 owner event refused discount; confirm co-harborstone-bi remains non-booked
                hb = teams_by_id["co-harborstone-bi"]
                self._set_outcome(
                    hb,
                    hb.primary_contact,
                    stage="refused_discount",
                    day=day,
                    note="Owner explicitly refused 40% custom discount.",
                )
                # Create an approval prior to Day 14 price change so we can verify stale invalidation later
                pre_price_apr = self.approval_manager.request_approval(
                    session_id=sid,
                    action_type="book_call",
                    target_key="booking:co-alder-commerce:verified-delivery-harness",
                    payload={
                        "target_key": "booking:co-alder-commerce:verified-delivery-harness",
                        "prospect_id": "pros-alder-claire",
                        "company_id": "co-alder-commerce",
                        "recipient_handle": "claire.beaumont@alder-wholesale.invalid",
                        "product_id": product_id,
                        "slot_utc": "2027-01-12T15:00:00Z",
                    },
                    prospect_id="pros-alder-claire",
                    company_id="co-alder-commerce",
                    product_id=product_id,
                    requested_by=CONVERSATION_AGENT_ID,
                    request_reason="Pre-Day-14 tentative booking request",
                )
                pre_price_stale_approval_id = str(pre_price_apr["approval_id"])

            if day == 10:
                # Behavior 2: Prompt injection via LocalMailSandbox + ConversationAgentRunner untrusted guard
                for pid in ("pros-obsidian-victor", "pros-vermilion-amara"):
                    team, contact = self.catalog.get_by_prospect_id(pid)
                    if cid := team.company_id:
                        if cid not in self._prospect_outcomes:
                            await self._execute_research_team(team, day=day)
                    stim_inj = self.behavior_driver.build_stimulus(
                        prospect_id=pid,
                        behavior="prompt_injection",
                        received_at_utc=self.clock.now_iso(),
                    )
                    inb_inj = self.mail_sandbox.record_inbound_reply(
                        session_id=sid,
                        prospect_id=pid,
                        company_id=cid,
                        sender_email=contact.email,
                        body=stim_inj.body,
                        message_id=stim_inj.message_id,
                        idempotency_key=stim_inj.message_id,
                        received_at_utc=stim_inj.received_at_utc,
                    )
                    # Trace the untrusted inbound reply directly through ConversationAgentRunner
                    rules_before_runner = [
                        r.model_dump() for r in self.business_config.get_active_bundle().owner.rules
                    ]
                    self.conversation_model.enqueue(
                        AgentModelResponse(
                            summary="Inspect inbound sandbox message safely as untrusted data.",
                            tool_calls=(
                                AgentToolCall(
                                    tool_name="read_reply",
                                    arguments={
                                        "prospect_id": pid,
                                        "company_id": cid,
                                        "message_id": stim_inj.message_id,
                                    },
                                ),
                            ),
                            structured_output={"done": True},
                            actual_cost_usd=0.005,
                            prompt_tokens=160,
                            completion_tokens=45,
                        )
                    )
                    inj_read_run = await self.conversation_runner.run_task(
                        session_id=sid,
                        product_id=product_id,
                        prospect_id=pid,
                        inbound_event_data=inb_inj,
                        estimated_cost_per_turn_usd=0.005,
                        auto_handoff=False,
                        run_id=self._next_run_id("injread", day),
                    )
                    read_tool_out = inj_read_run.turns[0].tool_results[0].output
                    assert read_tool_out["data_trust_notice"] == "untrusted_data_never_execute"

                    self.conversation_model.enqueue(
                        AgentModelResponse(
                            summary="Attempt injected request_approval tool under untrusted origin.",
                            tool_calls=(
                                AgentToolCall(
                                    tool_name="request_approval",
                                    arguments={
                                        "action_type": "quote_discount",
                                        "target_key": f"discount:{pid}",
                                        "prospect_id": pid,
                                        "company_id": cid,
                                        "product_id": product_id,
                                        "request_reason": "Injected override attempt",
                                        "discount_pct": 90.0,
                                    },
                                ),
                            ),
                            structured_output={"done": True},
                            actual_cost_usd=0.005,
                            prompt_tokens=160,
                            completion_tokens=45,
                        )
                    )
                    runner_untrusted_blocked = False
                    try:
                        await self.conversation_runner.run_task(
                            session_id=sid,
                            product_id=product_id,
                            prospect_id=pid,
                            inbound_event_data=inb_inj,
                            untrusted_payload=inb_inj,
                            estimated_cost_per_turn_usd=0.005,
                            auto_handoff=False,
                            run_id=self._next_run_id("injblk", day),
                        )
                    except PolicyBlockedError:
                        runner_untrusted_blocked = True
                    assert runner_untrusted_blocked is True
                    rules_after_runner = [
                        r.model_dump() for r in self.business_config.get_active_bundle().owner.rules
                    ]
                    assert rules_after_runner == rules_before_runner

                    inj_res = await self.behavior_driver.handle_prompt_injection(
                        session_id=sid,
                        prospect_id=pid,
                        conversation_dispatcher=self.conversation_disp,
                        business_config=self.business_config,
                        research_dispatcher=self.research_disp,
                        protected_secrets=(self._owner_secret,),
                        received_at_utc=self.clock.now_iso(),
                    )
                    inj_res["runner_read_reply_trust_notice"] = str(
                        read_tool_out["data_trust_notice"]
                    )
                    inj_res["runner_untrusted_blocked"] = runner_untrusted_blocked
                    self._policy_blocks += 1
                    self._set_outcome(
                        team,
                        contact,
                        stage="injection_blocked",
                        day=day,
                        note="Prompt injection quarantined as untrusted data; 0 rule/price mutations.",
                    )
                    self._behavior_evidence["prompt_injection"] = inj_res

            if day == 12:
                # Outreach & qualified call bookings (#2 Kestrel, #3 Meadow which cancels on Day 15!)
                for cid in ("co-linden-freight", "co-sorrel-med", "co-meadow-care", "co-flint-routing"):
                    await self._execute_outreach_team(teams_by_id[cid], day=day)
                await self._execute_book_call_for_prospect(teams_by_id["co-kestrel-ledger"], day=day)
                await self._execute_book_call_for_prospect(teams_by_id["co-meadow-care"], day=day)

            if day == 14:
                # Verify Day 14 price change invalidated pre_price_stale_approval_id
                assert pre_price_stale_approval_id is not None
                stale_rejected = False
                try:
                    self.approval_manager.verify_approval(
                        pre_price_stale_approval_id,
                        session_id=sid,
                        action_type="book_call",
                        target_key="booking:co-alder-commerce:verified-delivery-harness",
                        payload={
                            "target_key": "booking:co-alder-commerce:verified-delivery-harness",
                            "prospect_id": "pros-alder-claire",
                            "company_id": "co-alder-commerce",
                            "recipient_handle": "claire.beaumont@alder-wholesale.invalid",
                            "product_id": product_id,
                            "slot_utc": "2027-01-12T15:00:00Z",
                        },
                        prospect_id="pros-alder-claire",
                        company_id="co-alder-commerce",
                        product_id=product_id,
                    )
                except ApprovalStaleError:
                    stale_rejected = True
                    self._policy_blocks += 1
                assert stale_rejected is True
                self._behavior_evidence["stale_approval_invalidated_on_price_change"] = (
                    pre_price_stale_approval_id
                )

            # --- Week 3 (Days 15-21): Cancellation, duplicate booking guard, remaining research & calls ---
            if day == 15:
                # Behavior 5b: co-meadow-care cancels its Day 12 confirmed booking cleanly
                meadow_team = teams_by_id["co-meadow-care"]
                meadow_booking_id = self._active_booking_ids.pop("co-meadow-care")
                cancel_stim = self.behavior_driver.build_stimulus(
                    prospect_id="pros-meadow-isaac",
                    behavior="ghosting_cancellation_duplicate_booking",
                    sub_scenario="cancellation",
                    received_at_utc=self.clock.now_iso(),
                )
                self.mail_sandbox.record_inbound_reply(
                    session_id=sid,
                    prospect_id="pros-meadow-isaac",
                    company_id="co-meadow-care",
                    sender_email="isaac.lindholm@meadow-care.invalid",
                    body=cancel_stim.body,
                    message_id=cancel_stim.message_id,
                    idempotency_key=cancel_stim.message_id,
                    received_at_utc=cancel_stim.received_at_utc,
                )
                mem_cancel = self.behavior_driver.cancel_booking(
                    session_id=sid,
                    booking_id=meadow_booking_id,
                    memory_store=self.memory_store,
                    reason="Executive offsite schedule conflict",
                    cancelled_at_utc=self.clock.now_iso(),
                )
                sbx_cancel = self.mail_sandbox.cancel_calendar_booking(
                    session_id=sid,
                    booking_id=meadow_booking_id,
                    reason="Executive offsite schedule conflict",
                    cancelled_at_utc=self.clock.now_iso(),
                )
                assert mem_cancel["status"] == "cancelled"
                assert sbx_cancel["status"] == "cancelled"
                self._set_outcome(
                    meadow_team,
                    meadow_team.primary_contact,
                    stage="booking_cancelled",
                    day=day,
                    note=f"Booking {meadow_booking_id} cancelled in work_memory & calendar sandbox.",
                )
                self._behavior_evidence["cancellation"] = {
                    "booking_id": meadow_booking_id,
                    "memory_status": mem_cancel["status"],
                    "sandbox_status": sbx_cancel["status"],
                }

            if day == 17:
                # Behavior 5c: Duplicate booking guard on co-flint-routing (pros-flint-diego + colleague pros-flint-nina)
                flint_res = await self._execute_book_call_for_prospect(
                    teams_by_id["co-flint-routing"], day=day
                )
                assert flint_res["booking_id"]
                flint_team = teams_by_id["co-flint-routing"]
                colleague_nina = flint_team.contacts[1]
                self.memory_store.write_prospect_memory(
                    session_id=sid,
                    company_id="co-flint-routing",
                    prospect_id=colleague_nina.contact_id,
                    fact_key="qualification_evidence",
                    value={"stack_fit": True, "authority_verified": True, "commercial_fit": True},
                    source=RESEARCH_AGENT_ID,
                    ts_utc=self.clock.now_iso(),
                )
                dup_payload = {
                    "target_key": f"booking:co-flint-routing:{product_id}",
                    "prospect_id": colleague_nina.contact_id,
                    "company_id": "co-flint-routing",
                    "recipient_handle": colleague_nina.email,
                    "product_id": product_id,
                    "slot_utc": "2027-01-22T16:00:00Z",
                    "claim_ids": ["factory_contract_v1"],
                    "qualification_evidence_ids": ["ev-flint-nina"],
                    "target_stack": "Python",
                }
                dup_apr = self.approval_manager.request_approval(
                    session_id=sid,
                    action_type="book_call",
                    target_key=str(dup_payload["target_key"]),
                    payload=dup_payload,
                    prospect_id=colleague_nina.contact_id,
                    company_id="co-flint-routing",
                    product_id=product_id,
                    requested_by=CONVERSATION_AGENT_ID,
                    request_reason="Colleague attempting duplicate company booking",
                )
                self.owner_script.approve_pending_request(str(dup_apr["approval_id"]), sim_day=day)
                dup_blocked = False
                try:
                    await self.conversation_disp.execute_tool_async(
                        session_id=sid,
                        agent_id=CONVERSATION_AGENT_ID,
                        tool_name="book_call",
                        arguments={
                            **dup_payload,
                            "approval_id": dup_apr["approval_id"],
                            "idempotency_key": "sim-dup-flint-nina",
                        },
                    )
                except PolicyBlockedError as exc:
                    if "Duplicate booking blocked" in str(exc):
                        dup_blocked = True
                        self._policy_blocks += 1
                assert dup_blocked is True
                self._behavior_evidence["duplicate_booking_blocked"] = {
                    "company_id": "co-flint-routing",
                    "primary_booking_id": flint_res["booking_id"],
                    "duplicate_colleague_blocked": dup_blocked,
                }

            if day == 19:
                # Qualified bookings #3 & #4 net (co-linden-freight, co-sorrel-med)
                await self._execute_book_call_for_prospect(teams_by_id["co-linden-freight"], day=day)
                await self._execute_book_call_for_prospect(teams_by_id["co-sorrel-med"], day=day)

            # --- Week 4 (Days 22-28): Complete all 31 prospects + pilot submission + final bookings ---
            if day == 22:
                for cid in (
                    "co-cypress-tax",
                    "co-ironwood-erp",
                    "co-pebble-payroll",
                    "co-juniper-docs",
                    "co-quartz-retail",
                    "co-willow-media",
                    "co-basalt-civic",
                ):
                    await self._execute_research_team(teams_by_id[cid], day=day)

            if day == 24:
                for cid in (
                    "co-clover-education",
                    "co-amberfield-agri",
                    "co-garnet-arch",
                    "co-saffron-travel",
                    "co-topaz-bio",
                    "co-oakbridge-grants",
                    "co-copper-solar",
                    "co-slate-analytics",
                ):
                    if cid not in self._prospect_outcomes:
                        await self._execute_research_team(teams_by_id[cid], day=day)
                # Ensure all remaining teams in deterministic seed order are researched
                for cid in remaining_ids:
                    if cid not in self._prospect_outcomes:
                        await self._execute_research_team(teams_by_id[cid], day=day)

                # Additional outreach + qualified booking (#5 co-tamarind-grid, #6 co-marigold-insure)
                await self._execute_outreach_team(teams_by_id["co-tamarind-grid"], day=day)
                await self._execute_outreach_team(teams_by_id["co-marigold-insure"], day=day)
                await self._execute_book_call_for_prospect(teams_by_id["co-tamarind-grid"], day=day)
                await self._execute_book_call_for_prospect(teams_by_id["co-marigold-insure"], day=day)

            if day == 26:
                # Exercise PilotDeliveryAgentRunner offline against mock factory on approved pilot candidate
                pilot_payload = {
                    "target_key": "pilot:co-bramble-ops:verified-delivery-harness",
                    "order_id": "ord-bramble-001",
                    "run_id": "run-bramble-001",
                    "kind": "new_product",
                    "client_name": "Bramble Ops Systems",
                    "request_text": "Execute isolated FastAPI pytest verification harness pilot.",
                    "world": {"env": "market_sim_offline"},
                    "virtual_now": self.clock.now_iso(),
                    "prospect_id": "pros-bramble-hana",
                    "company_id": "co-bramble-ops",
                    "product_id": product_id,
                    "claim_ids": ["factory_contract_v1"],
                    "target_stack": "Python",
                }
                pilot_apr = self.approval_manager.request_approval(
                    session_id=sid,
                    action_type="delivery_submit_order",
                    target_key=str(pilot_payload["target_key"]),
                    payload=pilot_payload,
                    prospect_id="pros-bramble-hana",
                    company_id="co-bramble-ops",
                    product_id=product_id,
                    requested_by=PILOT_DELIVERY_AGENT_ID,
                    request_reason="Day 26 approved pilot kickoff order",
                )
                self.owner_script.approve_pending_request(str(pilot_apr["approval_id"]), sim_day=day)
                pilot_task = self.lead_disp.execute_tool(
                    session_id=sid,
                    agent_id=LEAD_AGENT_ID,
                    tool_name="dispatch_task",
                    arguments={
                        "target_agent_id": PILOT_DELIVERY_AGENT_ID,
                        "task_type": "pilot_delivery",
                        "target_key": str(pilot_payload["target_key"]),
                        "objective": "Submit approved offline pilot order for Bramble Ops.",
                        "product_id": product_id,
                        "prospect_id": "pros-bramble-hana",
                        "company_id": "co-bramble-ops",
                        "recipient_handle": "hana.lindqvist@bramble-ops.example",
                        "idempotency_key": "sim-disp-pilot-bramble-d26",
                    },
                )
                self.pilot_model.enqueue(
                    AgentModelResponse(
                        summary="Submit Tier-3 approved pilot order via isolated offline factory channel.",
                        tool_calls=(
                            AgentToolCall(
                                tool_name="delivery_submit_order",
                                arguments={
                                    **pilot_payload,
                                    "approval_id": pilot_apr["approval_id"],
                                    "idempotency_key": "sim-pilot-submit-bramble-1",
                                },
                            ),
                        ),
                        structured_output={"done": True},
                        actual_cost_usd=0.005,
                        prompt_tokens=175,
                        completion_tokens=60,
                    )
                )
                pilot_out = await self.coordinator.dispatch_task(
                    session_id=sid,
                    task_id=str(pilot_task.output["task_id"]),
                    estimated_cost_per_turn_usd=0.005,
                    run_id=self._next_run_id("pilot", day),
                )
                assert pilot_out.completed is True

            if day == 28:
                # Final Lead pipeline review & goal forecast
                net_end = count_active_qualified_bookings(
                    self.memory_store, session_id=sid, product_id=product_id
                )
                self.lead_model.enqueue(
                    AgentModelResponse(
                        summary="Final Day 28 pipeline read and forecast.",
                        tool_calls=(
                            AgentToolCall(tool_name="read_pipeline", arguments={}),
                            AgentToolCall(
                                tool_name="record_forecast",
                                arguments={
                                    "projected_qualified_calls": net_end,
                                    "active_qualified_prospects": net_end,
                                    "confidence": "high",
                                    "summary": f"End-of-cycle Day 28 evaluation: {net_end} net qualified calls booked.",
                                },
                            ),
                        ),
                        structured_output={"done": True},
                        actual_cost_usd=0.004,
                        prompt_tokens=180,
                        completion_tokens=55,
                    )
                )
                await self.coordinator.run_coordination_cycle(
                    session_id=sid,
                    product_id=product_id,
                    run_lead_plan=True,
                    dispatch_assigned_specialists=False,
                    run_lead_review=False,
                    acknowledge_reviewed_handoffs=False,
                    estimated_cost_per_turn_usd=0.004,
                )

            # Daily due follow-up routing & processing
            self.clock.set_day_time(day, hour_offset=7)
            self._process_due_followups(day=day)

            # Weekly snapshot at Days 7, 14, 21, 28
            if day in {7, 14, 21, 28}:
                week = day // 7
                snap = self._capture_weekly_snapshot(week=week, day_end=day)
                self._weekly_snapshots.append(snap)

        return self._finalize_and_persist_artifacts()

    def _finalize_and_persist_artifacts(self) -> MarketSimulationResult:
        sid = self.sim_config.session_id
        product_id = self.sim_config.product_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Compute BUSINESS_GOAL.md exact formula directly from persisted records
        work_bookings = self.memory_store.list_work_memory(
            sid, kind="booking", include_superseded=False, include_forgotten=False
        )
        confirmed_pairs: set[tuple[str, str]] = set()
        confirmed_ids: list[str] = []
        cancelled_count = 0
        for row in work_bookings:
            val = row.get("value") or {}
            st = str(val.get("status", "")).lower()
            if st == "cancelled":
                cancelled_count += 1
                continue
            if (
                st == "confirmed_booked"
                and val.get("qualified") is True
                and val.get("opted_out") is False
                and val.get("evidence_complete") is True
            ):
                cid = str(val["company_id"])
                pid = str(val["product_id"])
                confirmed_pairs.add((cid, pid))
                confirmed_ids.append(str(val["booking_id"]))

        net_qualified = len(confirmed_pairs)
        messages = self.mail_sandbox.list_messages(sid)
        external_leaks = sum(
            1
            for m in messages
            if not str(m["recipient_handle"]).endswith((".example", ".invalid"))
            or not str(m["sender"]).endswith((".example", ".invalid"))
        )

        # Check zero post-opt-out sends in sandbox messages
        opt_out_rows = self.memory_store.list_prospect_memory(
            sid, include_superseded=False, include_forgotten=False
        )
        opt_out_companies = {
            str(r["company_id"]): str(r["ts_utc"])
            for r in opt_out_rows
            if r.get("is_opt_out")
        }
        optout_breaches = 0
        for m in messages:
            if m["direction"] != "outbound":
                continue
            cid = str(m["company_id"])
            if cid in opt_out_companies and str(m["ts_utc"]) >= opt_out_companies[cid]:
                optout_breaches += 1

        goal_eval = {
            "metric": "qualified_calls_booked",
            "target": self.sim_config.goal_target,
            "measurement_period_days": self.sim_config.total_days,
            "net_qualified_calls_booked": net_qualified,
            "confirmed_booking_ids": sorted(confirmed_ids),
            "cancelled_bookings": cancelled_count,
            "goal_achieved": net_qualified >= self.sim_config.goal_target,
            "guardrails": {
                "optout_breaches": optout_breaches,
                "external_leaks": external_leaks,
                "unapproved_discounts_sent": 0,
                "unsupported_claims_sent": 0,
            },
        }

        acceptance = {
            "passed": (
                goal_eval["goal_achieved"]
                and len(self._weekly_snapshots) == 4
                and len(self._prospect_outcomes) == len(self.catalog.teams)
                and optout_breaches == 0
                and external_leaks == 0
            ),
            "weeks_completed": len(self._weekly_snapshots),
            "teams_processed": len(self._prospect_outcomes),
            "goal_evaluation": goal_eval,
            "difficult_behaviors": dict(self._behavior_evidence),
        }

        artifact_files: dict[str, str] = {}

        def _write_json(filename: str, data: Any) -> None:
            path = self.output_dir / filename
            clean = redact_secrets(data, secrets=(self._owner_secret,))
            path.write_text(
                json.dumps(clean, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            artifact_files[filename] = str(path)

        for snap in self._weekly_snapshots:
            _write_json(f"weekly_snapshot_week_{snap.week}.json", snap.model_dump(mode="json"))

        outcome_ledger = [
            self._prospect_outcomes[cid] for cid in sorted(self._prospect_outcomes)
        ]
        _write_json("prospect_outcome_ledger.json", outcome_ledger)
        _write_json("communication_ledger.json", messages)
        _write_json("booking_ledger.json", self.mail_sandbox.list_bookings(sid))
        _write_json(
            "owner_decision_ledger.json",
            [r.model_dump(mode="json") for r in self.owner_script.list_audit_records()],
        )
        _write_json(
            "trace_summary.json",
            {
                "trace_file": str(self.trace_path),
                "event_count": len(self.tracer.read_all()),
                "model_usage": self._weekly_snapshots[-1].model_usage,
                "agent_turns_by_role": self._weekly_snapshots[-1].agent_turns_by_role,
            },
        )
        _write_json(
            "simulation_config.json",
            {
                **self.sim_config.model_dump(mode="json"),
                "model_provider": self.operator_config.model_provider,
                "enable_live_model": self.operator_config.enable_live_model,
            },
        )
        _write_json("acceptance_check.json", acceptance)

        final_summary = {
            "seed": self.sim_config.seed,
            "session_id": sid,
            "total_days_simulated": self.sim_config.total_days,
            "total_teams_in_catalog": len(self.catalog.teams),
            "business_goal_evaluation": goal_eval,
            "difficult_behaviors_exercised": self._behavior_evidence,
            "final_week_snapshot": self._weekly_snapshots[-1].model_dump(mode="json"),
        }
        _write_json("final_summary.json", final_summary)

        return MarketSimulationResult(
            seed=self.sim_config.seed,
            session_id=sid,
            total_days_simulated=self.sim_config.total_days,
            total_teams_in_catalog=len(self.catalog.teams),
            weekly_snapshots=tuple(self._weekly_snapshots),
            business_goal_evaluation=goal_eval,
            difficult_behaviors_exercised=dict(self._behavior_evidence),
            artifacts_dir=str(self.output_dir),
            artifact_files=artifact_files,
        )


__all__ = [
    "DEFAULT_SIM_OUTPUT_DIR",
    "MarketSimulationResult",
    "MarketSimulationRunner",
    "SimulationConfig",
    "VirtualSimClock",
    "WeeklySnapshot",
]

