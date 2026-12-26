"""Phase 6 Step 2: Lead Agent implementation.

Implements the ``lead-agent`` role strictly bound to ``registries/agents/lead-agent.yaml``:
- Reuses Step 1's ModelClient, ContextAssembler, ToolDispatcher, AgentDailyBudgetLedger,
  DailyBudgetTracker, PolicyEngine, and JsonlTracer.
- Registers and enforces the four Lead Agent tools:
    * ``read_pipeline`` (act)
    * ``dispatch_task`` (act, idempotent durable task assignment in work scope only)
    * ``record_forecast`` (act_and_notify, writes work memory + event ledger)
    * ``escalate_owner`` (act_and_notify, persists local escalation with delivered=False)
- Preserves write_scopes=("work",) only; blocks prospect/business writes, direct prospect
  outreach/bookings/orders, approval decisions, and registry mutations.
- Enforces both global and session kill switches before every write operation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
import hashlib
import json
from typing import Any, Literal
import uuid

from pydantic import Field

from operator_agent.agents_base import (
    AgentDailyBudgetLedger,
    AgentModelResponse,
    AgentOutputValidationError,
    AgentRuntimeError,
    ApprovalReadAdapter,
    ContextAssembler,
    ModelClient,
    TextScrubber,
    ToolDispatcher,
    ToolExecutionResult,
    _StrictAgentModel,
    _scrub_for_agent,
    _utc_day,
    _utc_now_iso,
    enforce_runner_context_budget,
)
from operator_agent.approvals import BusinessConfigManager
from operator_agent.memory import OperatorMemoryStore
from operator_agent.policy import PolicyBlockedError, PolicyEngine
from operator_agent.runtime_state import BudgetExceededError, DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

LEAD_AGENT_ID = "lead-agent"
LEAD_SPECIALIST_AGENTS = frozenset(
    {
        "research-agent",
        "outreach-agent",
        "conversation-agent",
        "pilot-delivery-agent",
    }
)
EXTERNAL_ENGAGEMENT_SPECIALISTS = frozenset(
    {
        "outreach-agent",
        "conversation-agent",
        "pilot-delivery-agent",
    }
)
LEAD_ALLOWED_TOOLS = frozenset(
    {
        "read_pipeline",
        "dispatch_task",
        "record_forecast",
        "escalate_owner",
    }
)


# ---------------------------------------------------------------------------
# Strict Pydantic Tool Input/Output and Run Schemas
# ---------------------------------------------------------------------------


class ReadPipelineInput(_StrictAgentModel):
    """Strict input schema for ``read_pipeline``."""

    product_id: str | None = None
    include_completed: bool = False
    include_prospect_summaries: bool = True


class ReadPipelineOutput(_StrictAgentModel):
    """Structured pipeline snapshot returned by ``read_pipeline``."""

    session_id: str
    goal_metric: dict[str, Any]
    qualified_calls_booked: int
    active_approvals: tuple[dict[str, Any], ...]
    opted_out_accounts: tuple[str, ...]
    prospect_stage_summaries: tuple[dict[str, Any], ...]
    tasks: tuple[dict[str, Any], ...]
    latest_forecast: dict[str, Any] | None = None
    pending_escalations_count: int
    product_catalog_summary: tuple[dict[str, Any], ...]
    read_at_utc: str


class DispatchTaskInput(_StrictAgentModel):
    """Strict input schema for ``dispatch_task``."""

    target_agent_id: Literal[
        "research-agent",
        "outreach-agent",
        "conversation-agent",
        "pilot-delivery-agent",
    ]
    task_type: str = Field(min_length=1, max_length=120)
    target_key: str = Field(min_length=1, max_length=200)
    objective: str = Field(min_length=3, max_length=500)
    product_id: str | None = None
    prospect_id: str | None = None
    company_id: str | None = None
    recipient_handle: str | None = None
    idempotency_key: str | None = None


class DispatchTaskOutput(_StrictAgentModel):
    """Structured task-assignment outcome (never executes the specialist inline)."""

    task_id: str
    created: bool
    replayed: bool
    executed_specialist: Literal[False] = False
    target_agent_id: str
    task_type: str
    target_key: str
    status: str
    current_step: str
    recorded_at_utc: str


class RecordForecastInput(_StrictAgentModel):
    """Strict input schema for ``record_forecast``."""

    projected_qualified_calls: int = Field(ge=0, le=1000)
    active_qualified_prospects: int = Field(ge=0, le=10000)
    confidence: Literal["low", "medium", "high"]
    summary: str = Field(min_length=5, max_length=600)
    risk_notes: tuple[str, ...] = ()


class RecordForecastOutput(_StrictAgentModel):
    """Structured forecast record persisted to work memory."""

    forecast_key: str
    goal_metric: str
    goal_target: int
    horizon_days: int
    verified_qualified_calls_booked: int
    projected_qualified_calls: int
    active_qualified_prospects: int
    gap_to_goal: int
    pacing_status: Literal["goal_met", "on_track", "at_risk", "behind"]
    confidence: Literal["low", "medium", "high"]
    recorded_at_utc: str


class EscalateOwnerInput(_StrictAgentModel):
    """Strict input schema for ``escalate_owner``."""

    channel: Literal["owner-digest-channel", "owner-approvals-queue"]
    urgency: Literal["digest", "action_needed", "urgent"]
    category: Literal[
        "pricing_or_discount",
        "booking_approval",
        "pilot_approval",
        "policy_blocker",
        "budget_or_pacing",
        "other",
    ]
    summary: str = Field(min_length=5, max_length=600)
    recommended_action: str = Field(min_length=5, max_length=400)
    related_task_id: str | None = None
    related_prospect_id: str | None = None
    related_product_id: str | None = None
    requires_owner_decision: bool = False
    idempotency_key: str | None = None


class EscalateOwnerOutput(_StrictAgentModel):
    """Structured local escalation record; explicitly reports delivered=False until transport delivery."""

    escalation_key: str
    channel: str
    urgency: str
    category: str
    requires_owner_decision: bool
    delivered: Literal[False] = False
    delivery_status: Literal["persisted_local_pending_delivery"] = "persisted_local_pending_delivery"
    recorded_at_utc: str


class LeadAgentTurnOutput(_StrictAgentModel):
    """Auditable outcome for one Lead Agent model + tool turn."""

    turn_index: int
    summary: str
    tool_results: tuple[ToolExecutionResult, ...]
    structured_output: dict[str, Any]
    cost_usd: float
    context_tokens: int


class LeadAgentRunOutput(_StrictAgentModel):
    """Auditable multi-turn outcome for ``LeadAgentRunner.run_session``."""

    agent_id: Literal["lead-agent"] = LEAD_AGENT_ID
    agent_version: str
    session_id: str
    run_id: str
    registry_bundle_hash: str
    model_id: str
    turns_executed: int
    completed: bool
    final_summary: str
    final_structured_output: dict[str, Any]
    turns: tuple[LeadAgentTurnOutput, ...]
    tool_results: tuple[ToolExecutionResult, ...]
    total_cost_usd: float


# ---------------------------------------------------------------------------
# Lead Tool Kit & Dispatcher Builder
# ---------------------------------------------------------------------------


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class LeadToolKit:
    """Implements the four registered Lead Agent tools with strict safety and write-scope guards."""

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        operator_store: OperatorStore | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        text_scrubber: TextScrubber | None = None,
        now_fn: Callable[[], str] | None = None,
    ) -> None:
        self.business_config = business_config
        self.memory_store = memory_store
        self.operator_store = operator_store
        self.runtime_registry = runtime_registry
        self._text_scrubber = text_scrubber
        self._now_fn = now_fn or _utc_now_iso
        self._approval_reader = ApprovalReadAdapter(memory_store.db_path)

    def _secrets(self) -> tuple[str, ...]:
        if self.runtime_registry is None:
            return ()
        return self.runtime_registry.all_secret_values()

    def _scrub(self, value: Any) -> Any:
        return _scrub_for_agent(
            value,
            runtime_registry=self.runtime_registry,
            text_scrubber=self._text_scrubber,
        )

    def _assert_not_stopped(self, session_id: str) -> None:
        global_stopped, global_reason = self.business_config.is_global_kill_switch_enabled()
        if global_stopped:
            raise PolicyBlockedError(
                f"Blocked by global kill switch: {global_reason or 'enabled'}."
            )
        if self.operator_store is not None and self.operator_store.is_session_stopped(session_id):
            raise PolicyBlockedError(
                f"Blocked by session kill switch for session {session_id!r}."
            )
        if self.runtime_registry is not None and self.runtime_registry.is_stopped(session_id):
            raise PolicyBlockedError(
                f"Blocked by runtime stop state for session {session_id!r}."
            )

    def _assert_lead_agent(self, agent_id: str) -> None:
        if agent_id != LEAD_AGENT_ID:
            raise PolicyBlockedError(
                f"LeadToolKit tools may only be invoked by {LEAD_AGENT_ID!r}, got {agent_id!r}."
            )
        bundle = self.business_config.get_active_bundle()
        agent = bundle.get_agent(agent_id)
        if tuple(agent.memory_permissions.write_scopes) != ("work",):
            raise PolicyBlockedError(
                f"Lead Agent write_scopes must remain ('work',), got {agent.memory_permissions.write_scopes!r}."
            )

    def _verified_bookings_and_work(self, session_id: str) -> tuple[int, dict[str, Any] | None, int]:
        work_rows = self.memory_store.list_work_memory(
            session_id,
            include_superseded=False,
            include_forgotten=False,
        )
        qualified_calls_booked = 0
        latest_forecast: dict[str, Any] | None = None
        pending_escalations = 0
        for row in work_rows:
            kind = str(row.get("kind", ""))
            val = row.get("value")
            if (
                kind == "booking"
                and isinstance(val, Mapping)
                and bool(val.get("verified")) is True
                and str(val.get("status", "")).lower() in {"booked", "confirmed"}
                and bool(val.get("qualified", True)) is True
            ):
                qualified_calls_booked += 1
            elif kind == "forecast" and isinstance(val, Mapping):
                latest_forecast = dict(self._scrub(val))
            elif kind == "owner_escalation":
                if isinstance(val, Mapping) and val.get("delivered") is False:
                    pending_escalations += 1
        return qualified_calls_booked, latest_forecast, pending_escalations

    def handle_read_pipeline(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_lead_agent(agent_id)
        try:
            args = ReadPipelineInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for read_pipeline: {exc}") from None

        bundle = self.business_config.get_active_bundle()
        if args.product_id is not None:
            bundle.get_product(args.product_id, allow_draft=True)

        qualified_calls_booked, latest_forecast, pending_escalations = self._verified_bookings_and_work(
            session_id
        )

        # Opted-out accounts and prospect stage summaries (excluding untrusted email bodies).
        all_prospect_rows = self.memory_store.list_prospect_memory(
            session_id,
            include_superseded=True,
            include_forgotten=False,
        )
        opted_out_accounts: set[str] = set()
        grouped: dict[tuple[str, str], dict[str, Any]] = {}

        for row in all_prospect_rows:
            val = row.get("value")
            fact_key = str(row.get("fact_key", ""))
            is_opt = (
                bool(row.get("is_opt_out"))
                or fact_key == "opt_out"
                or (isinstance(val, Mapping) and val.get("opted_out") is True)
            )
            if is_opt:
                comp = (
                    str(val.get("company_id")).strip()
                    if isinstance(val, Mapping) and val.get("company_id")
                    else str(row.get("company_id") or "").strip()
                )
                if comp and comp.lower() != "unknown":
                    opted_out_accounts.add(comp)

            if row.get("status") != "active" or not args.include_prospect_summaries:
                continue
            if fact_key in {"untrusted_email_body", "inbound_email_body", "raw_email_body", "email_body"}:
                continue
            p_id = str(row.get("prospect_id") or "")
            c_id = str(row.get("company_id") or "")
            bucket = grouped.setdefault(
                (p_id, c_id),
                {
                    "prospect_id": p_id,
                    "company_id": c_id,
                    "stage": None,
                    "qualified": None,
                    "opted_out": False,
                },
            )
            if isinstance(val, Mapping):
                if "stage" in val:
                    bucket["stage"] = val["stage"]
                if "qualified" in val:
                    bucket["qualified"] = bool(val["qualified"])
                if val.get("opted_out") is True:
                    bucket["opted_out"] = True
            elif fact_key in {"stage", "lifecycle_stage", "pipeline_stage"}:
                bucket["stage"] = val
            if is_opt:
                bucket["opted_out"] = True

        stage_summaries: list[dict[str, Any]] = []
        for (p_id, c_id), item in grouped.items():
            opt_match = self.memory_store.is_contact_or_company_opted_out(
                session_id,
                prospect_id=p_id or None,
                company_id=c_id or None,
            )
            if opt_match is not None:
                item["opted_out"] = True
                if c_id and c_id.lower() != "unknown":
                    opted_out_accounts.add(c_id)
            stage_summaries.append(self._scrub(item))

        if args.include_completed:
            with self.memory_store._connect() as conn:
                raw_task_rows = conn.execute(
                    """
                    SELECT * FROM task_checkpoints
                    WHERE session_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (session_id,),
                ).fetchall()
            all_tasks = [self.memory_store._row_to_task_dict(r) for r in raw_task_rows]
        else:
            all_tasks = self.memory_store.list_incomplete_tasks(session_id)

        def _safe_task_id(raw_id: Any) -> str:
            text = str(raw_id)
            for sec in self._secrets():
                if sec and sec in text:
                    text = text.replace(sec, "[REDACTED]")
            return text

        tasks_list = [
            {
                "task_id": _safe_task_id(t["task_id"]),
                **self._scrub(
                    {
                        "task_type": t["task_type"],
                        "target_key": t["target_key"],
                        "status": t["status"],
                        "current_step": t["current_step"],
                        "target_agent_id": (t.get("state") or {}).get("target_agent_id")
                        if isinstance(t.get("state"), Mapping)
                        else None,
                        "updated_at": t.get("updated_at"),
                    }
                ),
            }
            for t in all_tasks
            if args.include_completed or t["status"] != "completed"
        ]

        active_approvals = [
            self._scrub(row)
            for row in self._approval_reader.list_approvals_for_session(session_id)
            if str(row.get("status", "")) in {"pending_approval", "approved", "reserved"}
        ]

        products = (
            [bundle.get_product(args.product_id, allow_draft=True)]
            if args.product_id is not None
            else list(bundle.list_products(include_draft=True))
        )
        catalog_summary = [
            self._scrub(
                {
                    "product_id": p.product_id,
                    "version": p.version,
                    "status": p.status,
                    "title": p.title,
                    "unit": p.pricing.unit,
                    "pricing_approval_status": p.pricing.approval_status,
                    "quotable": p.can_quote_price(),
                    "approved_price_usd": p.pricing.approved_price_usd if p.can_quote_price() else None,
                    "pilot_price_usd": p.pricing.pilot_price_usd if p.can_quote_price() else None,
                }
            )
            for p in products
        ]

        out = ReadPipelineOutput(
            session_id=session_id,
            goal_metric={
                "metric": bundle.owner.goal.metric,
                "target": bundle.owner.goal.target,
                "horizon_days": bundle.owner.goal.horizon_days,
            },
            qualified_calls_booked=qualified_calls_booked,
            active_approvals=tuple(active_approvals),
            opted_out_accounts=tuple(sorted(opted_out_accounts)),
            prospect_stage_summaries=tuple(stage_summaries),
            tasks=tuple(tasks_list),
            latest_forecast=latest_forecast,
            pending_escalations_count=pending_escalations,
            product_catalog_summary=tuple(catalog_summary),
            read_at_utc=self._now_fn(),
        )
        return out.model_dump(mode="json")

    def handle_dispatch_task(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_lead_agent(agent_id)
        try:
            args = DispatchTaskInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for dispatch_task: {exc}") from None

        # Enforce global and session kill switches before any write side effect.
        self._assert_not_stopped(session_id)

        bundle = self.business_config.get_active_bundle()
        if args.target_agent_id not in LEAD_SPECIALIST_AGENTS:
            raise PolicyBlockedError(f"Unsupported specialist agent {args.target_agent_id!r}.")
        bundle.get_agent(args.target_agent_id)
        if args.product_id is not None:
            bundle.get_product(args.product_id, allow_draft=True)

        # Never assign external-facing specialist outreach to an opted-out contact/account.
        if args.target_agent_id in EXTERNAL_ENGAGEMENT_SPECIALISTS and (
            args.prospect_id or args.company_id or args.recipient_handle
        ):
            opt_match = self.memory_store.is_contact_or_company_opted_out(
                session_id,
                prospect_id=args.prospect_id,
                company_id=args.company_id,
                recipient_handle=args.recipient_handle,
            )
            if opt_match is not None:
                raise PolicyBlockedError(
                    f"Cannot dispatch {args.target_agent_id!r} for opted-out contact/account."
                )

        if args.idempotency_key:
            key_basis = {
                "session_id": session_id,
                "idempotency_key": args.idempotency_key.strip(),
            }
        else:
            key_basis = {
                "session_id": session_id,
                "target_agent_id": args.target_agent_id,
                "task_type": args.task_type.strip(),
                "target_key": args.target_key.strip(),
            }
        task_id = f"task-{_canonical_sha256(key_basis)[:16]}"

        assignment_payload = {
            "target_agent_id": args.target_agent_id,
            "task_type": args.task_type.strip(),
            "target_key": args.target_key.strip(),
            "objective": args.objective.strip(),
            "product_id": args.product_id,
            "prospect_id": args.prospect_id,
            "company_id": args.company_id,
            "recipient_handle": args.recipient_handle.strip().lower()
            if isinstance(args.recipient_handle, str) and args.recipient_handle.strip()
            else None,
        }
        assignment_hash = _canonical_sha256(assignment_payload)

        existing = self.memory_store.get_task(task_id)
        if existing is not None:
            existing_hash = (
                existing.get("state", {}).get("assignment_hash")
                if isinstance(existing.get("state"), Mapping)
                else None
            )
            if existing_hash != assignment_hash:
                raise AgentOutputValidationError(
                    f"Conflicting dispatch_task payload for existing task_id {task_id!r}."
                )
            replayed_out = DispatchTaskOutput(
                task_id=task_id,
                created=False,
                replayed=True,
                executed_specialist=False,
                target_agent_id=args.target_agent_id,
                task_type=existing["task_type"],
                target_key=existing["target_key"],
                status=existing["status"],
                current_step=existing["current_step"],
                recorded_at_utc=str(existing.get("updated_at") or existing.get("created_at") or self._now_fn()),
            )
            return replayed_out.model_dump(mode="json")

        now = self._now_fn()
        secrets = self._secrets()
        task_row = self.memory_store.create_task_with_outbox(
            task_id=task_id,
            session_id=session_id,
            task_type=args.task_type.strip(),
            target_key=args.target_key.strip(),
            current_step="assigned_pending_specialist",
            state={
                **assignment_payload,
                "assigned_by": LEAD_AGENT_ID,
                "assignment_hash": assignment_hash,
                "executed_specialist": False,
            },
            outbox_items=(),
            status="pending",
            completed_steps=(),
            source=LEAD_AGENT_ID,
            ts_utc=now,
            secrets=secrets,
        )
        self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=f"assignment:{task_id}",
            kind="task_assignment",
            value={
                "task_id": task_id,
                "target_agent_id": args.target_agent_id,
                "task_type": args.task_type.strip(),
                "target_key": args.target_key.strip(),
                "objective": args.objective.strip(),
                "assignment_hash": assignment_hash,
                "executed_specialist": False,
            },
            source=LEAD_AGENT_ID,
            prospect_id=args.prospect_id,
            product_id=args.product_id,
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        created_out = DispatchTaskOutput(
            task_id=task_id,
            created=True,
            replayed=False,
            executed_specialist=False,
            target_agent_id=args.target_agent_id,
            task_type=task_row["task_type"],
            target_key=task_row["target_key"],
            status=task_row["status"],
            current_step=task_row["current_step"],
            recorded_at_utc=now,
        )
        return created_out.model_dump(mode="json")

    def handle_record_forecast(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_lead_agent(agent_id)
        try:
            args = RecordForecastInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for record_forecast: {exc}") from None

        self._assert_not_stopped(session_id)

        bundle = self.business_config.get_active_bundle()
        verified_calls, _, _ = self._verified_bookings_and_work(session_id)
        goal_target = bundle.owner.goal.target
        horizon_days = bundle.owner.goal.horizon_days
        gap_to_goal = max(0, goal_target - verified_calls)
        if verified_calls >= goal_target:
            pacing_status: Literal["goal_met", "on_track", "at_risk", "behind"] = "goal_met"
        elif args.projected_qualified_calls >= goal_target:
            pacing_status = "on_track"
        elif args.projected_qualified_calls > 0:
            pacing_status = "at_risk"
        else:
            pacing_status = "behind"

        now = self._now_fn()
        forecast_key = f"forecast:{uuid.uuid4().hex[:12]}"
        secrets = self._secrets()
        payload = {
            "forecast_key": forecast_key,
            "goal_metric": bundle.owner.goal.metric,
            "goal_target": goal_target,
            "horizon_days": horizon_days,
            "verified_qualified_calls_booked": verified_calls,
            "projected_qualified_calls": args.projected_qualified_calls,
            "active_qualified_prospects": args.active_qualified_prospects,
            "gap_to_goal": gap_to_goal,
            "pacing_status": pacing_status,
            "confidence": args.confidence,
            "summary": args.summary.strip(),
            "risk_notes": list(args.risk_notes),
        }
        self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=forecast_key,
            kind="forecast",
            value=payload,
            source=LEAD_AGENT_ID,
            durable=False,
            ts_utc=now,
            secrets=secrets,
        )
        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="lead_agent.forecast_recorded",
            entity_ref=forecast_key,
            payload=payload,
            source=LEAD_AGENT_ID,
            ts_utc=now,
            secrets=secrets,
        )
        out = RecordForecastOutput(
            forecast_key=forecast_key,
            goal_metric=bundle.owner.goal.metric,
            goal_target=goal_target,
            horizon_days=horizon_days,
            verified_qualified_calls_booked=verified_calls,
            projected_qualified_calls=args.projected_qualified_calls,
            active_qualified_prospects=args.active_qualified_prospects,
            gap_to_goal=gap_to_goal,
            pacing_status=pacing_status,
            confidence=args.confidence,
            recorded_at_utc=now,
        )
        return out.model_dump(mode="json")

    def handle_escalate_owner(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_lead_agent(agent_id)
        try:
            args = EscalateOwnerInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for escalate_owner: {exc}") from None

        self._assert_not_stopped(session_id)

        bundle = self.business_config.get_active_bundle()
        approvals_queue = bundle.owner.contact.approvals_queue
        if args.requires_owner_decision and args.channel != approvals_queue:
            raise AgentOutputValidationError(
                f"Escalations with requires_owner_decision=True must target {approvals_queue!r}, got {args.channel!r}."
            )
        if args.related_product_id is not None:
            bundle.get_product(args.related_product_id, allow_draft=True)

        now = self._now_fn()
        secrets = self._secrets()
        canonical_payload = {
            "channel": args.channel,
            "urgency": args.urgency,
            "category": args.category,
            "summary": args.summary.strip(),
            "recommended_action": args.recommended_action.strip(),
            "related_task_id": args.related_task_id,
            "related_prospect_id": args.related_prospect_id,
            "related_product_id": args.related_product_id,
            "requires_owner_decision": args.requires_owner_decision,
        }
        payload_hash = _canonical_sha256(canonical_payload)

        if args.idempotency_key:
            esc_key = f"escalation:{_canonical_sha256({'session_id': session_id, 'idempotency_key': args.idempotency_key.strip()})[:16]}"
            existing_rows = self.memory_store.list_work_memory(
                session_id,
                work_key=esc_key,
                kind="owner_escalation",
                include_superseded=False,
                include_forgotten=False,
            )
            if existing_rows:
                prev = existing_rows[-1]["value"]
                if not isinstance(prev, Mapping) or prev.get("payload_hash") != payload_hash:
                    raise AgentOutputValidationError(
                        f"Conflicting escalate_owner payload for key {esc_key!r}."
                    )
                replayed = EscalateOwnerOutput(
                    escalation_key=esc_key,
                    channel=str(prev["channel"]),
                    urgency=str(prev["urgency"]),
                    category=str(prev["category"]),
                    requires_owner_decision=bool(prev["requires_owner_decision"]),
                    delivered=False,
                    delivery_status="persisted_local_pending_delivery",
                    recorded_at_utc=str(existing_rows[-1]["ts_utc"]),
                )
                return replayed.model_dump(mode="json")
        else:
            esc_key = f"escalation:{uuid.uuid4().hex[:12]}"

        persisted_value = {
            **canonical_payload,
            "escalation_key": esc_key,
            "payload_hash": payload_hash,
            "delivered": False,
            "delivery_status": "persisted_local_pending_delivery",
        }
        self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=esc_key,
            kind="owner_escalation",
            value=persisted_value,
            source=LEAD_AGENT_ID,
            prospect_id=args.related_prospect_id,
            product_id=args.related_product_id,
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="lead_agent.owner_escalation_recorded",
            entity_ref=esc_key,
            payload=persisted_value,
            source=LEAD_AGENT_ID,
            ts_utc=now,
            secrets=secrets,
        )
        out = EscalateOwnerOutput(
            escalation_key=esc_key,
            channel=args.channel,
            urgency=args.urgency,
            category=args.category,
            requires_owner_decision=args.requires_owner_decision,
            delivered=False,
            delivery_status="persisted_local_pending_delivery",
            recorded_at_utc=now,
        )
        return out.model_dump(mode="json")


def build_lead_tool_dispatcher(
    *,
    business_config: BusinessConfigManager,
    policy_engine: PolicyEngine,
    memory_store: OperatorMemoryStore,
    operator_store: OperatorStore | None = None,
    runtime_registry: RuntimeStateRegistry | None = None,
    text_scrubber: TextScrubber | None = None,
    now_fn: Callable[[], str] | None = None,
) -> ToolDispatcher:
    """Create a ToolDispatcher wired ONLY with the four registered Lead Agent tools."""
    toolkit = LeadToolKit(
        business_config=business_config,
        memory_store=memory_store,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        text_scrubber=text_scrubber,
        now_fn=now_fn,
    )
    return ToolDispatcher(
        business_config=business_config,
        policy_engine=policy_engine,
        tool_handlers={
            "read_pipeline": toolkit.handle_read_pipeline,
            "dispatch_task": toolkit.handle_dispatch_task,
            "record_forecast": toolkit.handle_record_forecast,
            "escalate_owner": toolkit.handle_escalate_owner,
        },
        tool_write_scopes={
            "read_pipeline": (),
            "dispatch_task": ("work",),
            "record_forecast": ("work",),
            "escalate_owner": ("work",),
        },
    )


# ---------------------------------------------------------------------------
# LeadAgentRunner (Multi-Turn Supervisor Loop Under Max Turns & Budgets)
# ---------------------------------------------------------------------------


class LeadAgentRunner:
    """Executes multi-turn Lead Agent planning/coordination runs under strict caps and policy checks."""

    def __init__(
        self,
        *,
        context_assembler: ContextAssembler,
        tool_dispatcher: ToolDispatcher,
        model_client: ModelClient,
        budget_tracker: DailyBudgetTracker,
        agent_budget_ledger: AgentDailyBudgetLedger | None = None,
        tracer: JsonlTracer | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        text_scrubber: TextScrubber | None = None,
        sim_day_fn: Callable[[], str] | None = None,
    ) -> None:
        self.context_assembler = context_assembler
        self.tool_dispatcher = tool_dispatcher
        self.model_client = model_client
        self.budget_tracker = budget_tracker
        self.agent_budget_ledger = agent_budget_ledger or AgentDailyBudgetLedger()
        self.tracer = tracer
        self._runtime_registry = runtime_registry
        self._text_scrubber = text_scrubber
        self._sim_day_fn = sim_day_fn or _utc_day

    def _scrub(self, value: Any) -> Any:
        return _scrub_for_agent(
            value,
            runtime_registry=self._runtime_registry,
            text_scrubber=self._text_scrubber,
        )

    async def run_session(
        self,
        *,
        session_id: str,
        objective: str = "Coordinate qualified-call pipeline and monitor pacing against goal.",
        product_id: str | None = None,
        prospect_id: str | None = None,
        allow_draft: bool = True,
        untrusted_payload: Mapping[str, Any] | None = None,
        estimated_cost_per_turn_usd: float = 0.01,
        max_turns: int | None = None,
        run_id: str | None = None,
        trigger: str = "phase6_step2_lead_agent",
    ) -> LeadAgentRunOutput:
        bundle = self.context_assembler.business_config.get_active_bundle()
        agent = bundle.get_agent(LEAD_AGENT_ID)
        registered_max_turns = agent.model_policy.max_turns
        if max_turns is not None:
            if max_turns < 1 or max_turns > registered_max_turns:
                raise AgentOutputValidationError(
                    f"Requested max_turns={max_turns} outside valid range [1, {registered_max_turns}]."
                )
            effective_max_turns = max_turns
        else:
            effective_max_turns = registered_max_turns

        effective_run_id = run_id or f"leadrun-{uuid.uuid4().hex[:12]}"
        sim_day = self._sim_day_fn()

        turns: list[LeadAgentTurnOutput] = []
        all_tool_results: list[ToolExecutionResult] = []
        prior_turn_history: list[dict[str, Any]] = []
        total_cost = Decimal("0")
        completed = False
        final_summary = ""
        final_structured_output: dict[str, Any] = {}
        last_model_id = ""
        last_bundle_hash = bundle.version_info.bundle_hash

        for turn_index in range(1, effective_max_turns + 1):
            ctx = self.context_assembler.assemble(
                agent_id=LEAD_AGENT_ID,
                session_id=session_id,
                product_id=product_id,
                prospect_id=prospect_id,
                allow_draft=allow_draft,
                untrusted_payload=untrusted_payload,
            )
            last_model_id = ctx.resolved_model_id
            last_bundle_hash = ctx.registry_bundle_hash

            context_payload: dict[str, Any] = {
                "session_id": session_id,
                "agent_id": ctx.agent_id,
                "turn_index": turn_index,
                "max_turns": effective_max_turns,
                "objective": objective,
                "product_id": ctx.runtime_context.product_id,
                "shared_facts": (
                    dict(ctx.compacted_shared_facts)
                    if ctx.compacted_shared_facts is not None
                    else ctx.runtime_context.model_dump(mode="json")["shared_facts"]
                ),
                "product_catalog": list(ctx.product_catalog),
                "pipeline_summary": dict(ctx.pipeline_summary),
                "pending_handoffs": list(ctx.pending_handoffs),
                "acknowledged_handoffs_count": ctx.acknowledged_handoffs_count,
                "scoped_work_memory": list(ctx.scoped_work_memory),
                "prospect_stage_summaries": list(ctx.prospect_stage_summaries),
                "preserved_fields": dict(ctx.preserved_fields),
                "allowed_tools": list(ctx.runtime_context.allowed_tools),
                "excluded_sources": list(ctx.excluded_sources),
                "prior_turns_history": list(prior_turn_history),
                "untrusted_input": ctx.untrusted_input,
            }
            context_payload = self._scrub(context_payload)
            context_payload, final_context_tokens = enforce_runner_context_budget(
                system_prompt=ctx.runtime_context.rendered_system_prompt,
                context_payload=context_payload,
                agent=agent,
                ctx=ctx,
            )

            reservation_id = f"{effective_run_id}:t{turn_index}:{uuid.uuid4().hex[:8]}"
            self.agent_budget_ledger.reserve(
                reservation_id,
                LEAD_AGENT_ID,
                sim_day,
                estimated_cost_per_turn_usd,
                agent.model_policy.daily_budget_usd,
            )
            try:
                self.budget_tracker.reserve(reservation_id, sim_day, estimated_cost_per_turn_usd)
            except Exception:
                self.agent_budget_ledger.release(reservation_id)
                raise

            committed = False
            try:
                raw_resp = await self.model_client.generate(
                    system_prompt=ctx.runtime_context.rendered_system_prompt,
                    context_payload=context_payload,
                    max_tokens=agent.model_policy.max_tokens_per_step,
                    model_id=ctx.resolved_model_id,
                )
                if isinstance(raw_resp, AgentModelResponse):
                    model_resp = raw_resp
                elif isinstance(raw_resp, Mapping):
                    try:
                        model_resp = AgentModelResponse.model_validate(dict(raw_resp))
                    except Exception as exc:
                        raise AgentOutputValidationError(f"Invalid AgentModelResponse: {exc}") from None
                else:
                    raise AgentOutputValidationError(
                        f"Unsupported model response type: {type(raw_resp).__name__}"
                    )

                if len(model_resp.tool_calls) > agent.model_policy.max_turns:
                    raise AgentOutputValidationError(
                        f"Turn {turn_index} requested {len(model_resp.tool_calls)} tool calls exceeding max_turns={agent.model_policy.max_turns}."
                    )

                projected_global = self.budget_tracker.spent_for_day(sim_day) + Decimal(
                    str(model_resp.actual_cost_usd)
                )
                if projected_global > self.budget_tracker.daily_limit_usd:
                    raise BudgetExceededError(
                        f"Actual cost {model_resp.actual_cost_usd} would push global day {sim_day} spend "
                        f"{projected_global} above limit {self.budget_tracker.daily_limit_usd}."
                    )

                # Commit turn spend once validated against both global and Lead Agent cumulative budgets.
                self.agent_budget_ledger.commit(
                    reservation_id,
                    model_resp.actual_cost_usd,
                    agent.model_policy.daily_budget_usd,
                )
                self.budget_tracker.commit(reservation_id, model_resp.actual_cost_usd)
                committed = True
            finally:
                if not committed:
                    self.agent_budget_ledger.release(reservation_id)
                    self.budget_tracker.release(reservation_id)

            has_untrusted = untrusted_payload is not None
            turn_results: list[ToolExecutionResult] = []
            for call in model_resp.tool_calls:
                res = self.tool_dispatcher.execute_tool(
                    session_id=session_id,
                    agent_id=LEAD_AGENT_ID,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    untrusted_origin=has_untrusted,
                )
                turn_results.append(res)
                all_tool_results.append(res)

            clean_summary = str(self._scrub(model_resp.summary))
            clean_structured = self._scrub(dict(model_resp.structured_output))
            if not isinstance(clean_structured, dict):
                clean_structured = {"value": clean_structured}

            turn_out = LeadAgentTurnOutput(
                turn_index=turn_index,
                summary=clean_summary,
                tool_results=tuple(turn_results),
                structured_output=clean_structured,
                cost_usd=float(model_resp.actual_cost_usd),
                context_tokens=final_context_tokens,
            )
            turns.append(turn_out)
            prior_turn_history.append(
                {
                    "turn_index": turn_index,
                    "summary": clean_summary,
                    "tool_results": [r.model_dump(mode="json") for r in turn_results],
                }
            )
            total_cost += Decimal(str(model_resp.actual_cost_usd))
            final_summary = clean_summary
            final_structured_output = clean_structured

            if self.tracer is not None:
                safe_meta = self._scrub(
                    {
                        "session_id": session_id,
                        "turn_index": turn_index,
                        "registry_bundle_hash": last_bundle_hash,
                        "tools": [r.tool_name for r in turn_results],
                        "prompt_tokens": model_resp.prompt_tokens,
                        "completion_tokens": model_resp.completion_tokens,
                    }
                )
                self.tracer.record(
                    run_id=effective_run_id,
                    trigger=trigger,
                    agent=LEAD_AGENT_ID,
                    context_summary=str(
                        self._scrub(f"turn={turn_index} bundle={last_bundle_hash}")
                    ),
                    context_tokens=final_context_tokens,
                    model=last_model_id,
                    cost_usd=float(model_resp.actual_cost_usd),
                    action=",".join(r.tool_name for r in turn_results) or "lead.plan",
                    reason=clean_summary,
                    metadata=safe_meta if isinstance(safe_meta, dict) else {"value": safe_meta},
                )

            explicit_done = clean_structured.get("done") is True
            if explicit_done or len(model_resp.tool_calls) == 0:
                completed = True
                break

        return LeadAgentRunOutput(
            agent_id=LEAD_AGENT_ID,
            agent_version=agent.version,
            session_id=session_id,
            run_id=effective_run_id,
            registry_bundle_hash=last_bundle_hash,
            model_id=last_model_id,
            turns_executed=len(turns),
            completed=completed,
            final_summary=final_summary,
            final_structured_output=final_structured_output,
            turns=tuple(turns),
            tool_results=tuple(all_tool_results),
            total_cost_usd=float(total_cost),
        )
