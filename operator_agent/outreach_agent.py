"""Phase 6 Step 4: Outreach Agent and trusted supervisor handoff.

Implements the ``outreach-agent`` specialist strictly bound to
``registries/agents/outreach-agent.yaml``:
- Exposes ONLY the three registered tools:
    * ``draft_email`` (act, local durable draft + optional template/approval request)
    * ``send_sandbox_email`` (wait_for_approval, requires BOTH verified approved
      template hash AND matching single-use Tier-3 approval_id, executed exclusively
      through ``OutboxDispatcher`` + injectable ``SandboxEmailTransport``)
    * ``schedule_followup`` (act_and_notify, durable local follow-up respecting 3-day
      verifiable cadence and opt-out blocks)
- Enforces opt-out (contact + cross-session account), live product status
  (blocks draft products like ``spec-readiness-audit``), verified claim/evidence
  references, unsupported stack rejection, unapproved numeric pricing protection,
  and dual global + session kill switches immediately before writes and dispatch.
- Separates agent tools from ``OutreachSupervisorCoordinator``, a trusted system
  coordinator (NOT an agent tool) that verifies task ownership and persists an
  idempotent handoff to ``work_memory`` + ``task_checkpoints`` without running
  ``lead-agent`` inline.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import inspect
import json
import re
from typing import Any, Literal, Protocol, runtime_checkable
import uuid

from pydantic import Field

from operator_agent.agents_base import (
    AgentDailyBudgetLedger,
    AgentModelResponse,
    AgentOutputValidationError,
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
from operator_agent.approvals import (
    ApprovalError,
    ApprovalManager,
    BusinessConfigManager,
    compute_template_content_hash,
)
from operator_agent.memory import (
    MemoryConflictError,
    OperatorMemoryStore,
    OutboxDispatcher,
    OutboxReconciliationError,
)
from operator_agent.policy import (
    MIN_FOLLOWUP_CADENCE_DAYS,
    OUTBOUND_MESSAGE_ACTIONS,
    PolicyApprovalRequiredError,
    PolicyBlockedError,
    PolicyEngine,
)
from operator_agent.registries import ProductRegistryEntry
from operator_agent.runtime_state import BudgetExceededError, DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

OUTREACH_AGENT_ID = "outreach-agent"
OUTREACH_ALLOWED_TOOLS = frozenset(
    {
        "draft_email",
        "send_sandbox_email",
        "schedule_followup",
    }
)
_UNAPPROVED_PRICE_QUOTE_RE = re.compile(
    r"(?:\$\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:usd|dollars?)\b)",
    re.IGNORECASE,
)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _parse_utc_iso(raw: str, *, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise AgentOutputValidationError(f"{field_name} must be a non-empty ISO-8601 timestamp.")
    norm = raw.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError as exc:
        raise AgentOutputValidationError(f"Invalid ISO-8601 timestamp for {field_name}: {exc}") from None
    if dt.tzinfo is None:
        raise AgentOutputValidationError(f"{field_name} must include timezone offset or 'Z'.")
    return dt.astimezone(timezone.utc)


def _assert_kill_switches_clear(
    *,
    session_id: str,
    business_config: BusinessConfigManager,
    operator_store: OperatorStore | None = None,
    runtime_registry: RuntimeStateRegistry | None = None,
) -> None:
    global_stopped, global_reason = business_config.is_global_kill_switch_enabled()
    if global_stopped:
        raise PolicyBlockedError(
            f"Blocked by global kill switch: {global_reason or 'enabled'}."
        )
    if operator_store is not None and operator_store.is_session_stopped(session_id):
        raise PolicyBlockedError(
            f"Blocked by session kill switch for session {session_id!r}."
        )
    if runtime_registry is not None and runtime_registry.is_stopped(session_id):
        raise PolicyBlockedError(
            f"Blocked by runtime stop state for session {session_id!r}."
        )


# ---------------------------------------------------------------------------
# Injectable Sandbox Email Transport Interface
# ---------------------------------------------------------------------------


@runtime_checkable
class SandboxEmailTransport(Protocol):
    """Explicit injectable sandbox transport for verified ``send_sandbox_email`` dispatch."""

    def send_sandbox_email(
        self,
        envelope: Mapping[str, Any],
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        """Deliver one policy-checked sandbox message and return receipt metadata."""
        ...


# ---------------------------------------------------------------------------
# Strict Pydantic Schemas (Tools, Handoffs, Run Output)
# ---------------------------------------------------------------------------


class DraftEmailInput(_StrictAgentModel):
    """Strict input schema for ``draft_email`` (local durable draft; never sends externally)."""

    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    recipient_handle: str = Field(min_length=3, max_length=200)
    product_id: str = Field(min_length=1, max_length=120)
    template_id: str = Field(min_length=1, max_length=120)
    template_version: str = Field(min_length=1, max_length=64)
    subject_template: str = Field(min_length=3, max_length=300)
    body_template: str = Field(min_length=10, max_length=4000)
    claim_ids: tuple[str, ...] = Field(min_length=1)
    target_stack: str | None = None
    request_template_approval: bool = False
    request_send_approval: bool = False
    target_key: str | None = None
    idempotency_key: str | None = None


class DraftEmailOutput(_StrictAgentModel):
    """Structured local draft result returned by ``draft_email``."""

    entry_id: str
    draft_key: str
    session_id: str
    prospect_id: str
    company_id: str
    product_id: str
    product_version: str
    template_id: str
    template_version: str
    template_sha256: str
    template_approved: bool
    template_record_id: str | None = None
    approval_id: str | None = None
    sent: Literal[False] = False
    created: bool
    replayed: bool
    recorded_at_utc: str


class SendSandboxEmailInput(_StrictAgentModel):
    """Strict input schema for ``send_sandbox_email``."""

    target_key: str = Field(min_length=1, max_length=200)
    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    recipient_handle: str = Field(min_length=3, max_length=200)
    channel: Literal["sandbox_email", "email"] = "sandbox_email"
    product_id: str = Field(min_length=1, max_length=120)
    template_id: str = Field(min_length=1, max_length=120)
    template_version: str = Field(min_length=1, max_length=64)
    subject_template: str = Field(min_length=3, max_length=300)
    body_template: str = Field(min_length=10, max_length=4000)
    claim_ids: tuple[str, ...] = Field(min_length=1)
    target_stack: str | None = None
    approval_id: str | None = None
    quoted_price_usd: float | None = Field(default=None, ge=0)
    discount_requested: bool = False
    discount_pct: float | None = Field(default=None, ge=0, le=100)
    custom_terms: bool = False
    bypass_approval_requested: bool = False
    idempotency_key: str = Field(min_length=1, max_length=200)


class SendSandboxEmailOutput(_StrictAgentModel):
    """Auditable outcome of a policy-gated ``send_sandbox_email`` outbox dispatch."""

    outbox_id: str
    idempotency_key: str
    session_id: str
    prospect_id: str
    company_id: str
    recipient_handle: str
    product_id: str
    product_version: str
    template_id: str
    template_version: str
    template_sha256: str
    approval_id: str
    approval_status: str
    outbox_status: str
    sent: bool
    executed_now: bool
    skipped_duplicate: bool
    transport_message_id: str | None = None
    recorded_at_utc: str


class ScheduleFollowupInput(_StrictAgentModel):
    """Strict input schema for ``schedule_followup``."""

    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    recipient_handle: str = Field(min_length=3, max_length=200)
    product_id: str = Field(min_length=1, max_length=120)
    scheduled_for_utc: str = Field(min_length=10, max_length=64)
    followup_reason: str = Field(min_length=5, max_length=500)
    claim_ids: tuple[str, ...] = ()
    target_stack: str | None = None
    template_id: str | None = None
    template_version: str | None = None
    idempotency_key: str | None = None


class ScheduleFollowupOutput(_StrictAgentModel):
    """Structured local follow-up schedule entry (does not send externally)."""

    schedule_key: str
    entry_id: str
    session_id: str
    prospect_id: str
    company_id: str
    product_id: str
    scheduled_for_utc: str
    sent: Literal[False] = False
    delivery_status: Literal["scheduled_local_pending_due"] = "scheduled_local_pending_due"
    created: bool
    replayed: bool
    recorded_at_utc: str


class OutreachHandoffOutput(_StrictAgentModel):
    """Trusted system-level handoff persisted in work_memory for Lead Agent pickup."""

    handoff_key: str
    task_id: str | None = None
    task_status: str | None = None
    current_step: str | None = None
    session_id: str
    prospect_id: str | None = None
    company_id: str | None = None
    product_id: str | None = None
    opted_out: bool
    draft_count: int
    sent_count: int
    scheduled_followup_count: int
    pending_approval_ids: tuple[str, ...]
    escalation_needed: bool
    created: bool
    replayed: bool
    delivered: Literal[False] = False
    delivery_status: Literal["persisted_local_pending_lead_review"] = "persisted_local_pending_lead_review"
    lead_executed_inline: Literal[False] = False
    recorded_at_utc: str


class OutreachAgentTurnOutput(_StrictAgentModel):
    """Auditable outcome for one Outreach Agent model + tool turn."""

    turn_index: int
    summary: str
    tool_results: tuple[ToolExecutionResult, ...]
    structured_output: dict[str, Any]
    cost_usd: float
    context_tokens: int


class OutreachAgentRunOutput(_StrictAgentModel):
    """Auditable multi-turn outcome for ``OutreachAgentRunner.run_task``."""

    agent_id: Literal["outreach-agent"] = OUTREACH_AGENT_ID
    agent_version: str
    session_id: str
    run_id: str
    task_id: str | None = None
    product_id: str | None = None
    prospect_id: str | None = None
    registry_bundle_hash: str
    model_id: str
    turns_executed: int
    completed: bool
    final_summary: str
    final_structured_output: dict[str, Any]
    turns: tuple[OutreachAgentTurnOutput, ...]
    tool_results: tuple[ToolExecutionResult, ...]
    handoff: OutreachHandoffOutput | None = None
    total_cost_usd: float


# ---------------------------------------------------------------------------
# OutreachToolKit
# ---------------------------------------------------------------------------


class OutreachToolKit:
    """Implements ``draft_email``, ``send_sandbox_email``, and ``schedule_followup``."""

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        approval_manager: ApprovalManager,
        policy_engine: PolicyEngine,
        operator_store: OperatorStore,
        runtime_registry: RuntimeStateRegistry | None = None,
        transport: SandboxEmailTransport | None = None,
        outbox_dispatcher: OutboxDispatcher | None = None,
        text_scrubber: TextScrubber | None = None,
        now_fn: Callable[[], str] | None = None,
    ) -> None:
        self.business_config = business_config
        self.memory_store = memory_store
        self.approval_manager = approval_manager
        self.policy_engine = policy_engine
        self.operator_store = operator_store
        self.runtime_registry = runtime_registry
        self.transport = transport
        self.outbox_dispatcher = outbox_dispatcher or self._build_outreach_outbox_dispatcher()
        self._text_scrubber = text_scrubber
        self._now_fn = now_fn or _utc_now_iso

    def _build_outreach_outbox_dispatcher(self) -> OutboxDispatcher:
        """Build an OutboxDispatcher enforcing full PolicyEngine + atomic approval binding.

        At ``pre_claim`` (while row status is 'pending'), runs full ``PolicyEngine``
        evaluation (kill switch, opt-out, product/claims, cadence across all outbox rows,
        template hash). At ``pre_execute`` (after this exact ``outbox_id`` moved to
        'dispatching'), re-verifies kill switches, opt-outs, exact template hash,
        concurrent ambiguous outbox rows excluding THIS ``outbox_id``, and atomically
        reserves the single-use Tier-3 approval before invoking the transport.
        """
        base_guard = self.policy_engine.make_pre_dispatch_guard()

        def _outreach_pre_guard(outbox_row: dict[str, Any], stage: str) -> None:
            if stage == "pre_claim":
                base_guard(outbox_row, "pre_claim")
                return

            # stage == "pre_execute"
            req = self.policy_engine._request_from_outbox_row(outbox_row)
            bundle = self.business_config.get_active_bundle()

            stopped, stop_reason = self.policy_engine._is_kill_switch_active(req.session_id)
            if stopped:
                raise PolicyBlockedError(f"Blocked by kill switch: {stop_reason}.")
            if req.untrusted_origin:
                raise PolicyBlockedError("Blocked: untrusted inbound origin.")

            opt_match = self.memory_store.is_contact_or_company_opted_out(
                req.session_id,
                prospect_id=req.prospect_id,
                company_id=req.company_id,
                recipient_handle=req.recipient_handle,
            )
            if opt_match is not None:
                raise PolicyBlockedError(
                    f"Blocked by permanent {opt_match['scope']} opt-out "
                    f"(matched by {opt_match['match_by']}; overrides prior approvals)."
                )

            if req.product_id is not None:
                prod = bundle.get_product(req.product_id, allow_draft=True)
                ok_prod, _, err_reason = self.policy_engine._validate_product_claims_and_stack(
                    prod,
                    claim_ids=req.claim_ids,
                    target_stack=req.target_stack,
                )
                if not ok_prod:
                    raise PolicyBlockedError(str(err_reason))

            # Ensure NO other ambiguous outbox row exists for this contact/recipient
            current_outbox_id = str(outbox_row["outbox_id"])
            norm_handle = req.recipient_handle.strip().lower() if req.recipient_handle else None
            for ob in self.memory_store.list_outbox_actions(req.session_id):
                if str(ob["outbox_id"]) == current_outbox_id:
                    continue
                if ob["action_type"] not in OUTBOUND_MESSAGE_ACTIONS:
                    continue
                opay = ob.get("payload") or {}
                ob_pid = opay.get("prospect_id")
                ob_handle = str(opay.get("recipient_handle") or opay.get("to") or "").strip().lower() or None
                same_target = (req.prospect_id and ob_pid == req.prospect_id) or (
                    norm_handle and ob_handle == norm_handle
                )
                if same_target and ob["status"] in {"dispatching", "needs_reconciliation"}:
                    raise PolicyBlockedError(
                        f"Concurrent ambiguous outbound action {ob['outbox_id']!r} ({ob['status']}); failing closed."
                    )

            matched_tpl = (
                self.approval_manager.match_approved_template(
                    template_id=req.template_id,
                    template_version=req.template_version,
                    subject_template=req.subject_template,
                    body_template=req.body_template,
                    product_id=req.product_id,
                    claim_ids=req.claim_ids,
                    active_bundle=bundle,
                )
                if req.template_id
                and req.template_version
                and req.subject_template is not None
                and req.body_template is not None
                and req.product_id is not None
                else None
            )
            if matched_tpl is None:
                raise PolicyApprovalRequiredError(
                    "Approved template check failed immediately before sandbox dispatch."
                )

            if not req.approval_id:
                raise PolicyApprovalRequiredError(
                    "send_sandbox_email requires a matching Tier-3 approval_id."
                )
            self.approval_manager.reserve_for_outbox(
                req.approval_id,
                session_id=req.session_id,
                action_type=req.action_type,
                target_key=req.target_key,
                payload=req.payload,
                outbox_id=current_outbox_id,
                execution_key=str(outbox_row["idempotency_key"]),
                prospect_id=req.prospect_id,
                company_id=req.company_id,
                product_id=req.product_id,
            )

        return OutboxDispatcher(
            memory_store=self.memory_store,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
            pre_dispatch_guard=_outreach_pre_guard,
            post_dispatch_hook=self.policy_engine.make_post_dispatch_hook(),
        )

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

    def _assert_outreach_agent(self, agent_id: str) -> None:
        if agent_id != OUTREACH_AGENT_ID:
            raise PolicyBlockedError(
                f"OutreachToolKit tools may only be invoked by {OUTREACH_AGENT_ID!r}, got {agent_id!r}."
            )
        agent = self.business_config.get_active_bundle().get_agent(agent_id)
        if tuple(agent.memory_permissions.write_scopes) != ("prospect", "work"):
            raise PolicyBlockedError(
                f"Outreach Agent write_scopes must remain ('prospect', 'work'), got {agent.memory_permissions.write_scopes!r}."
            )

    def _assert_not_opted_out(
        self,
        *,
        session_id: str,
        prospect_id: str,
        company_id: str,
        recipient_handle: str,
    ) -> None:
        opt_match = self.memory_store.is_contact_or_company_opted_out(
            session_id,
            prospect_id=prospect_id,
            company_id=company_id,
            recipient_handle=recipient_handle,
        )
        if opt_match is not None:
            raise PolicyBlockedError(
                f"Blocked by permanent {opt_match['scope']} opt-out "
                f"(matched by {opt_match['match_by']}; overrides approvals)."
            )

    def _validate_live_product_and_grounding(
        self,
        *,
        product_id: str,
        claim_ids: Sequence[str],
        target_stack: str | None,
        texts_to_scan: Sequence[str],
    ) -> ProductRegistryEntry:
        bundle = self.business_config.get_active_bundle()
        product = bundle.get_product(product_id, allow_draft=True)
        if product.status != "live":
            raise PolicyBlockedError(
                f"Product {product.product_id!r} has status {product.status!r}; only live products may be pitched."
            )
        cap_by_id = {c.claim_id: c for c in product.capabilities}
        for cid in claim_ids:
            cap = cap_by_id.get(cid)
            if cap is None:
                raise PolicyBlockedError(
                    f"Claim {cid!r} does not exist in product {product.product_id!r} capabilities."
                )
            if not cap.evidence_refs or any(not ref.strip() for ref in cap.evidence_refs):
                raise PolicyBlockedError(
                    f"Claim {cid!r} lacks verified evidence_refs."
                )
        if target_stack is not None and target_stack.strip():
            norm_stack = target_stack.strip().lower()
            unsupported = {
                s.strip().lower() for s in product.unsupported_and_limits.unsupported_stacks
            }
            if norm_stack in unsupported:
                raise PolicyBlockedError(
                    f"Target stack {target_stack!r} is explicitly unsupported for {product.product_id!r}."
                )
        if not product.can_quote_price():
            for txt in texts_to_scan:
                if _UNAPPROVED_PRICE_QUOTE_RE.search(txt):
                    raise PolicyBlockedError(
                        f"Unapproved numeric pricing cannot be quoted for {product.product_id!r} "
                        f"(approval_status={product.pricing.approval_status!r})."
                    )
        return product

    def handle_draft_email(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_outreach_agent(agent_id)
        try:
            args = DraftEmailInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for draft_email: {exc}") from None

        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )
        self._assert_not_opted_out(
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            recipient_handle=args.recipient_handle.strip(),
        )
        product = self._validate_live_product_and_grounding(
            product_id=args.product_id,
            claim_ids=args.claim_ids,
            target_stack=args.target_stack,
            texts_to_scan=(args.subject_template, args.body_template),
        )

        bundle = self.business_config.get_active_bundle()
        tpl_sha256 = compute_template_content_hash(
            template_id=args.template_id.strip(),
            subject_template=args.subject_template,
            body_template=args.body_template,
            claim_ids=args.claim_ids,
        )
        matched_tpl = self.approval_manager.match_approved_template(
            template_id=args.template_id.strip(),
            template_version=args.template_version.strip(),
            subject_template=args.subject_template,
            body_template=args.body_template,
            product_id=product.product_id,
            claim_ids=args.claim_ids,
            active_bundle=bundle,
        )

        draft_key = (
            f"draft:{_canonical_sha256({'session_id': session_id, 'idempotency_key': args.idempotency_key.strip()})[:16]}"
            if args.idempotency_key
            else f"draft:{_canonical_sha256({'session_id': session_id, 'prospect_id': args.prospect_id, 'product_id': product.product_id, 'template_id': args.template_id, 'template_version': args.template_version})[:16]}"
        )
        canonical_draft = {
            "prospect_id": args.prospect_id.strip(),
            "company_id": args.company_id.strip(),
            "recipient_handle": args.recipient_handle.strip().lower(),
            "product_id": product.product_id,
            "product_version": product.version,
            "template_id": args.template_id.strip(),
            "template_version": args.template_version.strip(),
            "template_sha256": tpl_sha256,
            "subject_template": args.subject_template,
            "body_template": args.body_template,
            "claim_ids": list(args.claim_ids),
            "target_stack": args.target_stack,
        }
        draft_hash = _canonical_sha256(canonical_draft)

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=draft_key,
            kind="email_draft",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("draft_hash") != draft_hash:
                raise AgentOutputValidationError(
                    f"Conflicting draft_email payload for existing key {draft_key!r}."
                )
            replayed = DraftEmailOutput(
                entry_id=str(existing[-1]["entry_id"]),
                draft_key=draft_key,
                session_id=session_id,
                prospect_id=args.prospect_id.strip(),
                company_id=args.company_id.strip(),
                product_id=product.product_id,
                product_version=product.version,
                template_id=args.template_id.strip(),
                template_version=args.template_version.strip(),
                template_sha256=tpl_sha256,
                template_approved=matched_tpl is not None,
                template_record_id=prev.get("template_record_id"),
                approval_id=prev.get("approval_id"),
                sent=False,
                created=False,
                replayed=True,
                recorded_at_utc=str(existing[-1]["ts_utc"]),
            )
            return replayed.model_dump(mode="json")

        secrets = self._secrets()
        tpl_record_id: str | None = (
            str(matched_tpl["template_record_id"]) if matched_tpl is not None else None
        )
        if args.request_template_approval and matched_tpl is None:
            tpl_rec = self.approval_manager.register_template(
                session_id=session_id,
                template_id=args.template_id.strip(),
                template_version=args.template_version.strip(),
                subject_template=args.subject_template,
                body_template=args.body_template,
                product_id=product.product_id,
                claim_ids=args.claim_ids,
                requested_by=OUTREACH_AGENT_ID,
            )
            tpl_record_id = str(tpl_rec["template_record_id"])

        approval_id: str | None = None
        if args.request_send_approval:
            target_k = args.target_key or f"{args.company_id.strip()}:{args.prospect_id.strip()}:{args.template_id.strip()}"
            send_payload = {
                "target_key": target_k,
                "prospect_id": args.prospect_id.strip(),
                "company_id": args.company_id.strip(),
                "recipient_handle": args.recipient_handle.strip(),
                "channel": "sandbox_email",
                "product_id": product.product_id,
                "template_id": args.template_id.strip(),
                "template_version": args.template_version.strip(),
                "subject_template": args.subject_template,
                "body_template": args.body_template,
                "claim_ids": list(args.claim_ids),
                "target_stack": args.target_stack,
            }
            req_rec = self.approval_manager.request_approval(
                session_id=session_id,
                action_type="send_sandbox_email",
                target_key=target_k,
                prospect_id=args.prospect_id.strip(),
                company_id=args.company_id.strip(),
                product_id=product.product_id,
                template_id=args.template_id.strip(),
                template_version=args.template_version.strip(),
                template_sha256=tpl_sha256,
                payload=send_payload,
                requested_by=OUTREACH_AGENT_ID,
                request_reason="Tier-3 approval requested for sandbox outreach send.",
                secrets=secrets,
            )
            approval_id = str(req_rec["approval_id"])

        now = self._now_fn()
        persisted_draft = {
            **canonical_draft,
            "draft_key": draft_key,
            "draft_hash": draft_hash,
            "template_approved": matched_tpl is not None,
            "template_record_id": tpl_record_id,
            "approval_id": approval_id,
            "sent": False,
        }
        wm_entry = self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=draft_key,
            kind="email_draft",
            value=persisted_draft,
            source=OUTREACH_AGENT_ID,
            prospect_id=args.prospect_id.strip(),
            product_id=product.product_id,
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        out = DraftEmailOutput(
            entry_id=str(wm_entry["entry_id"]),
            draft_key=draft_key,
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            product_id=product.product_id,
            product_version=product.version,
            template_id=args.template_id.strip(),
            template_version=args.template_version.strip(),
            template_sha256=tpl_sha256,
            template_approved=matched_tpl is not None,
            template_record_id=tpl_record_id,
            approval_id=approval_id,
            sent=False,
            created=True,
            replayed=False,
            recorded_at_utc=str(wm_entry["ts_utc"]),
        )
        return out.model_dump(mode="json")

    async def handle_send_sandbox_email(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_outreach_agent(agent_id)
        clean_args = dict(raw_args)
        try:
            args = SendSandboxEmailInput.model_validate(clean_args)
        except Exception as exc:
            raise AgentOutputValidationError(
                f"Invalid arguments for send_sandbox_email: {exc}"
            ) from None

        if args.bypass_approval_requested:
            raise PolicyBlockedError("Blocked: bypassing required owner approval is forbidden.")

        bundle = self.business_config.get_active_bundle()
        product = self._validate_live_product_and_grounding(
            product_id=args.product_id,
            claim_ids=args.claim_ids,
            target_stack=args.target_stack,
            texts_to_scan=(args.subject_template, args.body_template),
        )
        tpl_sha256 = compute_template_content_hash(
            template_id=args.template_id.strip(),
            subject_template=args.subject_template,
            body_template=args.body_template,
            claim_ids=args.claim_ids,
        )

        # Check existing staged/completed outbox row for this idempotency_key BEFORE
        # validating unconsumed approvals so genuine completed retries return safely
        # while conflicting reuse or ambiguous dispatching rows fail closed.
        existing_outbox: dict[str, Any] | None = None
        for ob in self.memory_store.list_outbox_actions(session_id):
            if ob.get("idempotency_key") == args.idempotency_key:
                existing_outbox = ob
                break

        if existing_outbox is not None:
            if existing_outbox["status"] == "completed":
                # Validate payload parity through stage_outbox_action (raises MemoryConflictError on mismatch)
                try:
                    self.memory_store.stage_outbox_action(
                        session_id=session_id,
                        idempotency_key=args.idempotency_key,
                        action_type="send_sandbox_email",
                        payload=clean_args,
                        source=OUTREACH_AGENT_ID,
                        secrets=self._secrets(),
                    )
                except MemoryConflictError as exc:
                    raise AgentOutputValidationError(str(exc)) from None
                res_dict = existing_outbox.get("result") or {}
                app_rec = (
                    self.approval_manager.get_approval(args.approval_id)
                    if args.approval_id
                    else None
                )
                return SendSandboxEmailOutput(
                    outbox_id=str(existing_outbox["outbox_id"]),
                    idempotency_key=args.idempotency_key,
                    session_id=session_id,
                    prospect_id=args.prospect_id.strip(),
                    company_id=args.company_id.strip(),
                    recipient_handle=args.recipient_handle.strip(),
                    product_id=product.product_id,
                    product_version=product.version,
                    template_id=args.template_id.strip(),
                    template_version=args.template_version.strip(),
                    template_sha256=tpl_sha256,
                    approval_id=str(args.approval_id or existing_outbox["payload"].get("approval_id", "")),
                    approval_status=str(app_rec["status"]) if app_rec else "consumed",
                    outbox_status="completed",
                    sent=True,
                    executed_now=False,
                    skipped_duplicate=True,
                    transport_message_id=(
                        str(res_dict["message_id"]) if res_dict.get("message_id") else None
                    ),
                    recorded_at_utc=str(existing_outbox.get("completed_at") or existing_outbox["updated_at"]),
                ).model_dump(mode="json")

            if existing_outbox["status"] in {"dispatching", "needs_reconciliation"}:
                raise OutboxReconciliationError(
                    f"Outbox {existing_outbox['outbox_id']!r} is in {existing_outbox['status']!r}; reconcile before retry."
                )

        # Fresh send pre-dispatch validations (NONE of these reserve or consume approvals on failure).
        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )
        self._assert_not_opted_out(
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            recipient_handle=args.recipient_handle.strip(),
        )

        # 1. Exact approved template ID + version + SHA-256 hash verification
        matched_tpl = self.approval_manager.match_approved_template(
            template_id=args.template_id.strip(),
            template_version=args.template_version.strip(),
            subject_template=args.subject_template,
            body_template=args.body_template,
            product_id=product.product_id,
            claim_ids=args.claim_ids,
            active_bundle=bundle,
        )
        if matched_tpl is None:
            raise PolicyApprovalRequiredError(
                f"Template {args.template_id!r}@{args.template_version} is unapproved, modified, revoked, or superseded."
            )

        # 2. Mandatory single-use Tier-3 approval_id (honoring outreach-agent.yaml wait_for_approval)
        if not args.approval_id:
            raise PolicyApprovalRequiredError(
                "send_sandbox_email requires an explicit single-use Tier-3 approval_id."
            )
        try:
            self.approval_manager.verify_approval(
                args.approval_id,
                session_id=session_id,
                action_type="send_sandbox_email",
                target_key=args.target_key.strip(),
                payload=clean_args,
                prospect_id=args.prospect_id.strip(),
                company_id=args.company_id.strip(),
                product_id=product.product_id,
            )
        except ApprovalError as exc:
            raise PolicyBlockedError(f"Tier-3 approval verification failed: {exc}") from None

        # 3. Verified SandboxEmailTransport must be configured before staging/sending
        if self.transport is None:
            raise PolicyBlockedError(
                "No SandboxEmailTransport configured; failing closed without fabricated delivery."
            )

        # 4. Stage durable outbox action (idempotent + conflict-checked)
        secrets = self._secrets()
        try:
            staged = self.memory_store.stage_outbox_action(
                session_id=session_id,
                idempotency_key=args.idempotency_key,
                action_type="send_sandbox_email",
                payload=clean_args,
                source=OUTREACH_AGENT_ID,
                secrets=secrets,
            )
        except MemoryConflictError as exc:
            raise AgentOutputValidationError(str(exc)) from None

        async def _execute_sandbox_transport(claimed_row: dict[str, Any]) -> Mapping[str, Any]:
            envelope = self._scrub(
                {
                    "outbox_id": claimed_row["outbox_id"],
                    "idempotency_key": claimed_row["idempotency_key"],
                    "session_id": session_id,
                    "prospect_id": args.prospect_id.strip(),
                    "company_id": args.company_id.strip(),
                    "recipient_handle": args.recipient_handle.strip(),
                    "channel": args.channel,
                    "product_id": product.product_id,
                    "product_version": product.version,
                    "template_id": args.template_id.strip(),
                    "template_version": args.template_version.strip(),
                    "template_sha256": tpl_sha256,
                    "subject": args.subject_template,
                    "body": args.body_template,
                    "claim_ids": list(args.claim_ids),
                    "approval_id": args.approval_id,
                }
            )
            raw_receipt = self.transport.send_sandbox_email(envelope)  # type: ignore[union-attr]
            if inspect.isawaitable(raw_receipt):
                raw_receipt = await raw_receipt
            if not isinstance(raw_receipt, Mapping):
                raise AgentOutputValidationError(
                    "SandboxEmailTransport must return a mapping confirmation."
                )
            accepted = raw_receipt.get("accepted")
            sent_flag = raw_receipt.get("sent")
            msg_id = raw_receipt.get("message_id")
            if sent_flag is False or accepted is False or (not msg_id and sent_flag is not True):
                raise AgentOutputValidationError(
                    "SandboxEmailTransport did not confirm message delivery."
                )
            return dict(self._scrub(dict(raw_receipt)))

        dispatched = await self.outbox_dispatcher.dispatch_action(
            staged["outbox_id"],
            _execute_sandbox_transport,
            step_name="sandbox_email_sent",
            source=OUTREACH_AGENT_ID,
            secrets=secrets,
        )
        res_payload = dispatched.get("result") or {}
        app_after = self.approval_manager.get_approval(args.approval_id)
        return SendSandboxEmailOutput(
            outbox_id=str(dispatched["outbox_id"]),
            idempotency_key=args.idempotency_key,
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            recipient_handle=args.recipient_handle.strip(),
            product_id=product.product_id,
            product_version=product.version,
            template_id=args.template_id.strip(),
            template_version=args.template_version.strip(),
            template_sha256=tpl_sha256,
            approval_id=args.approval_id,
            approval_status=str(app_after["status"]) if app_after else "unknown",
            outbox_status=str(dispatched["status"]),
            sent=str(dispatched["status"]) == "completed",
            executed_now=bool(dispatched.get("executed_now", False)),
            skipped_duplicate=bool(dispatched.get("skipped_duplicate", False)),
            transport_message_id=(
                str(res_payload["message_id"]) if res_payload.get("message_id") else None
            ),
            recorded_at_utc=str(dispatched.get("completed_at") or dispatched["updated_at"]),
        ).model_dump(mode="json")

    def handle_schedule_followup(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_outreach_agent(agent_id)
        try:
            args = ScheduleFollowupInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(
                f"Invalid arguments for schedule_followup: {exc}"
            ) from None

        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )
        self._assert_not_opted_out(
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            recipient_handle=args.recipient_handle.strip(),
        )
        product = self._validate_live_product_and_grounding(
            product_id=args.product_id,
            claim_ids=args.claim_ids,
            target_stack=args.target_stack,
            texts_to_scan=(args.followup_reason,),
        )
        due_dt = _parse_utc_iso(args.scheduled_for_utc, field_name="scheduled_for_utc")
        due_iso = due_dt.isoformat().replace("+00:00", "Z")

        # Verify 3-day cadence at scheduled_for_utc using persisted outbound evidence ONLY
        cadence_check = self.memory_store.verify_cadence_evidence(
            session_id,
            prospect_id=args.prospect_id.strip(),
            recipient_handle=args.recipient_handle.strip(),
            min_days=MIN_FOLLOWUP_CADENCE_DAYS,
            now_utc=due_iso,
            require_prior_contact=False,
            outbound_action_types=tuple(OUTBOUND_MESSAGE_ACTIONS),
        )
        if not cadence_check["allowed"]:
            raise PolicyBlockedError(str(cadence_check["reason"]))

        sched_key = (
            f"followup:{_canonical_sha256({'session_id': session_id, 'idempotency_key': args.idempotency_key.strip()})[:16]}"
            if args.idempotency_key
            else f"followup:{_canonical_sha256({'session_id': session_id, 'prospect_id': args.prospect_id, 'product_id': product.product_id, 'scheduled_for_utc': due_iso})[:16]}"
        )
        canonical_sched = {
            "prospect_id": args.prospect_id.strip(),
            "company_id": args.company_id.strip(),
            "recipient_handle": args.recipient_handle.strip().lower(),
            "product_id": product.product_id,
            "scheduled_for_utc": due_iso,
            "followup_reason": args.followup_reason.strip(),
            "claim_ids": list(args.claim_ids),
            "target_stack": args.target_stack,
            "template_id": args.template_id,
            "template_version": args.template_version,
        }
        sched_hash = _canonical_sha256(canonical_sched)

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=sched_key,
            kind="followup_schedule",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("sched_hash") != sched_hash:
                raise AgentOutputValidationError(
                    f"Conflicting schedule_followup payload for key {sched_key!r}."
                )
            return ScheduleFollowupOutput(
                schedule_key=sched_key,
                entry_id=str(existing[-1]["entry_id"]),
                session_id=session_id,
                prospect_id=args.prospect_id.strip(),
                company_id=args.company_id.strip(),
                product_id=product.product_id,
                scheduled_for_utc=due_iso,
                sent=False,
                delivery_status="scheduled_local_pending_due",
                created=False,
                replayed=True,
                recorded_at_utc=str(existing[-1]["ts_utc"]),
            ).model_dump(mode="json")

        now = self._now_fn()
        secrets = self._secrets()
        persisted = {
            **canonical_sched,
            "schedule_key": sched_key,
            "sched_hash": sched_hash,
            "sent": False,
            "delivery_status": "scheduled_local_pending_due",
        }
        entry = self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=sched_key,
            kind="followup_schedule",
            value=persisted,
            source=OUTREACH_AGENT_ID,
            prospect_id=args.prospect_id.strip(),
            product_id=product.product_id,
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="outreach.followup_scheduled",
            entity_ref=sched_key,
            payload=persisted,
            source=OUTREACH_AGENT_ID,
            ts_utc=now,
            secrets=secrets,
        )
        return ScheduleFollowupOutput(
            schedule_key=sched_key,
            entry_id=str(entry["entry_id"]),
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            product_id=product.product_id,
            scheduled_for_utc=due_iso,
            sent=False,
            delivery_status="scheduled_local_pending_due",
            created=True,
            replayed=False,
            recorded_at_utc=str(entry["ts_utc"]),
        ).model_dump(mode="json")


def build_outreach_tool_dispatcher(
    *,
    business_config: BusinessConfigManager,
    policy_engine: PolicyEngine,
    memory_store: OperatorMemoryStore,
    approval_manager: ApprovalManager,
    operator_store: OperatorStore,
    runtime_registry: RuntimeStateRegistry | None = None,
    transport: SandboxEmailTransport | None = None,
    outbox_dispatcher: OutboxDispatcher | None = None,
    text_scrubber: TextScrubber | None = None,
    now_fn: Callable[[], str] | None = None,
) -> ToolDispatcher:
    """Create a ToolDispatcher exposing ONLY Outreach Agent's three allowed tools."""
    toolkit = OutreachToolKit(
        business_config=business_config,
        memory_store=memory_store,
        approval_manager=approval_manager,
        policy_engine=policy_engine,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        transport=transport,
        outbox_dispatcher=outbox_dispatcher,
        text_scrubber=text_scrubber,
        now_fn=now_fn,
    )
    return ToolDispatcher(
        business_config=business_config,
        policy_engine=policy_engine,
        tool_handlers={
            "draft_email": toolkit.handle_draft_email,
            "send_sandbox_email": toolkit.handle_send_sandbox_email,
            "schedule_followup": toolkit.handle_schedule_followup,
        },
        tool_write_scopes={
            "draft_email": ("work",),
            "send_sandbox_email": ("prospect", "work"),
            "schedule_followup": ("work",),
        },
    )


# ---------------------------------------------------------------------------
# Trusted Supervisor Handoff (System-Level Only, NOT an Agent Tool)
# ---------------------------------------------------------------------------


class OutreachSupervisorCoordinator:
    """Trusted runtime coordinator persisting Outreach -> Lead Agent handoffs."""

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        operator_store: OperatorStore | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        now_fn: Callable[[], str] | None = None,
    ) -> None:
        self.business_config = business_config
        self.memory_store = memory_store
        self.operator_store = operator_store
        self.runtime_registry = runtime_registry
        self._now_fn = now_fn or _utc_now_iso

    def _secrets(self) -> tuple[str, ...]:
        if self.runtime_registry is None:
            return ()
        return self.runtime_registry.all_secret_values()

    def verify_assigned_task(self, *, session_id: str, task_id: str) -> dict[str, Any]:
        """Verify that ``task_id`` exists in ``session_id`` and belongs to ``outreach-agent``."""
        task = self.memory_store.get_task(task_id)
        if task is None:
            raise AgentOutputValidationError(f"Unknown task_id {task_id!r} for outreach handoff.")
        if task.get("session_id") != session_id:
            raise PolicyBlockedError(
                f"Task {task_id!r} belongs to session {task.get('session_id')!r}, not {session_id!r}."
            )
        state = task.get("state")
        assigned_to = state.get("target_agent_id") if isinstance(state, Mapping) else None
        if assigned_to != OUTREACH_AGENT_ID:
            raise PolicyBlockedError(
                f"Task ownership check failed: task {task_id!r} is assigned to {assigned_to!r}, not {OUTREACH_AGENT_ID!r}."
            )
        return task

    def persist_outreach_handoff(
        self,
        *,
        session_id: str,
        task_id: str | None = None,
        prospect_id: str | None = None,
        company_id: str | None = None,
        product_id: str | None = None,
        opted_out: bool = False,
        draft_count: int = 0,
        sent_count: int = 0,
        scheduled_followup_count: int = 0,
        pending_approval_ids: Sequence[str] = (),
        escalation_needed: bool = False,
        summary: str = "Outreach pass completed.",
        idempotency_key: str | None = None,
    ) -> OutreachHandoffOutput:
        """Persist durable, idempotent handoff in work_memory + task_checkpoints without inline Lead run."""
        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )

        verified_task: dict[str, Any] | None = None
        if task_id is not None:
            verified_task = self.verify_assigned_task(session_id=session_id, task_id=task_id)

        key_basis = (
            {"session_id": session_id, "idempotency_key": idempotency_key.strip()}
            if idempotency_key
            else {
                "session_id": session_id,
                "task_id": task_id,
                "prospect_id": prospect_id,
                "product_id": product_id,
            }
        )
        handoff_key = f"outreach_handoff:{_canonical_sha256(key_basis)[:16]}"

        canonical_payload = {
            "session_id": session_id,
            "task_id": task_id,
            "prospect_id": prospect_id,
            "company_id": company_id,
            "product_id": product_id,
            "opted_out": bool(opted_out),
            "draft_count": int(draft_count),
            "sent_count": int(sent_count),
            "scheduled_followup_count": int(scheduled_followup_count),
            "pending_approval_ids": list(pending_approval_ids),
            "escalation_needed": bool(escalation_needed),
            "summary": summary.strip(),
        }
        handoff_hash = _canonical_sha256(canonical_payload)

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=handoff_key,
            kind="outreach_handoff",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("handoff_hash") != handoff_hash:
                raise AgentOutputValidationError(
                    f"Conflicting outreach handoff payload for key {handoff_key!r}."
                )
            current_task = self.memory_store.get_task(task_id) if task_id is not None else None
            return OutreachHandoffOutput(
                handoff_key=handoff_key,
                task_id=task_id,
                task_status=str(current_task["status"]) if current_task else None,
                current_step=str(current_task["current_step"]) if current_task else None,
                session_id=session_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                opted_out=bool(opted_out),
                draft_count=int(draft_count),
                sent_count=int(sent_count),
                scheduled_followup_count=int(scheduled_followup_count),
                pending_approval_ids=tuple(pending_approval_ids),
                escalation_needed=bool(escalation_needed),
                created=False,
                replayed=True,
                delivered=False,
                delivery_status="persisted_local_pending_lead_review",
                lead_executed_inline=False,
                recorded_at_utc=str(existing[-1]["ts_utc"]),
            )

        now = self._now_fn()
        secrets = self._secrets()
        persisted_value = {
            **canonical_payload,
            "handoff_key": handoff_key,
            "handoff_hash": handoff_hash,
            "target_recipient": "lead-agent",
            "delivered": False,
            "delivery_status": "persisted_local_pending_lead_review",
            "lead_executed_inline": False,
        }

        final_task_status: str | None = None
        final_step: str | None = None
        if verified_task is not None and task_id is not None and verified_task["status"] != "completed":
            self.memory_store.checkpoint_and_stage_outbox(
                task_id=task_id,
                current_step="outreach_completed",
                completed_step="outreach_completed",
                state_updates={
                    "outreach_handoff_key": handoff_key,
                    "outreach_handoff_hash": handoff_hash,
                    "opted_out": bool(opted_out),
                    "sent_count": int(sent_count),
                    "pending_approval_ids": list(pending_approval_ids),
                    "escalation_needed": bool(escalation_needed),
                },
                work_record={
                    "work_key": handoff_key,
                    "kind": "outreach_handoff",
                    "prospect_id": prospect_id,
                    "product_id": product_id,
                    "durable": True,
                    "value": persisted_value,
                },
                source="supervisor:outreach_handoff",
                ts_utc=now,
                secrets=secrets,
            )
            completed_task = self.memory_store.complete_task(
                task_id,
                required_steps=("outreach_completed",),
                final_step="handoff_ready_for_lead",
                source="supervisor:outreach_handoff",
                ts_utc=now,
            )
            final_task_status = str(completed_task["status"])
            final_step = str(completed_task["current_step"])
        else:
            self.memory_store.write_work_memory(
                session_id=session_id,
                work_key=handoff_key,
                kind="outreach_handoff",
                value=persisted_value,
                source="supervisor:outreach_handoff",
                prospect_id=prospect_id,
                product_id=product_id,
                durable=True,
                ts_utc=now,
                secrets=secrets,
            )
            if verified_task is not None:
                final_task_status = str(verified_task["status"])
                final_step = str(verified_task["current_step"])

        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="supervisor.outreach_handoff_recorded",
            entity_ref=handoff_key,
            payload=persisted_value,
            source="supervisor:outreach_handoff",
            ts_utc=now,
            secrets=secrets,
        )
        return OutreachHandoffOutput(
            handoff_key=handoff_key,
            task_id=task_id,
            task_status=final_task_status,
            current_step=final_step,
            session_id=session_id,
            prospect_id=prospect_id,
            company_id=company_id,
            product_id=product_id,
            opted_out=bool(opted_out),
            draft_count=int(draft_count),
            sent_count=int(sent_count),
            scheduled_followup_count=int(scheduled_followup_count),
            pending_approval_ids=tuple(pending_approval_ids),
            escalation_needed=bool(escalation_needed),
            created=True,
            replayed=False,
            delivered=False,
            delivery_status="persisted_local_pending_lead_review",
            lead_executed_inline=False,
            recorded_at_utc=now,
        )


# ---------------------------------------------------------------------------
# OutreachAgentRunner
# ---------------------------------------------------------------------------


class OutreachAgentRunner:
    """Executes bounded Outreach Agent turns under policy, budget, and outbox controls."""

    def __init__(
        self,
        *,
        context_assembler: ContextAssembler,
        tool_dispatcher: ToolDispatcher,
        model_client: ModelClient,
        budget_tracker: DailyBudgetTracker,
        supervisor: OutreachSupervisorCoordinator | None = None,
        agent_budget_ledger: AgentDailyBudgetLedger | None = None,
        tracer: JsonlTracer | None = None,
        operator_store: OperatorStore | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        text_scrubber: TextScrubber | None = None,
        sim_day_fn: Callable[[], str] | None = None,
    ) -> None:
        self.context_assembler = context_assembler
        self.tool_dispatcher = tool_dispatcher
        self.model_client = model_client
        self.budget_tracker = budget_tracker
        eff_operator_store = operator_store or getattr(tool_dispatcher.policy_engine, "operator_store", None)
        self.supervisor = supervisor or OutreachSupervisorCoordinator(
            business_config=context_assembler.business_config,
            memory_store=context_assembler.memory_store,
            operator_store=eff_operator_store,
            runtime_registry=runtime_registry,
        )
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

    async def run_task(
        self,
        *,
        session_id: str,
        product_id: str,
        prospect_id: str,
        task_id: str | None = None,
        allow_draft: bool = True,
        untrusted_payload: Mapping[str, Any] | None = None,
        estimated_cost_per_turn_usd: float = 0.01,
        max_turns: int | None = None,
        auto_handoff: bool = True,
        handoff_idempotency_key: str | None = None,
        run_id: str | None = None,
        trigger: str = "lead_dispatch_outreach",
    ) -> OutreachAgentRunOutput:
        bundle = self.context_assembler.business_config.get_active_bundle()
        agent = bundle.get_agent(OUTREACH_AGENT_ID)
        registered_max_turns = agent.model_policy.max_turns
        if max_turns is not None:
            if max_turns < 1 or max_turns > registered_max_turns:
                raise AgentOutputValidationError(
                    f"Requested max_turns={max_turns} outside valid range [1, {registered_max_turns}]."
                )
            effective_max_turns = max_turns
        else:
            effective_max_turns = registered_max_turns

        if task_id is not None:
            self.supervisor.verify_assigned_task(session_id=session_id, task_id=task_id)

        effective_run_id = run_id or f"outrun-{uuid.uuid4().hex[:12]}"
        sim_day = self._sim_day_fn()

        turns: list[OutreachAgentTurnOutput] = []
        all_tool_results: list[ToolExecutionResult] = []
        prior_turn_history: list[dict[str, Any]] = []
        total_cost = Decimal("0")
        completed = False
        final_summary = ""
        final_structured_output: dict[str, Any] = {}
        last_model_id = ""
        last_bundle_hash = bundle.version_info.bundle_hash
        last_opted_out = False
        last_company_id: str | None = None
        draft_count = 0
        sent_count = 0
        scheduled_followup_count = 0
        pending_approval_ids: list[str] = []

        for turn_index in range(1, effective_max_turns + 1):
            ctx = self.context_assembler.assemble(
                agent_id=OUTREACH_AGENT_ID,
                session_id=session_id,
                product_id=product_id,
                prospect_id=prospect_id,
                allow_draft=allow_draft,
                untrusted_payload=untrusted_payload,
            )
            last_model_id = ctx.resolved_model_id
            last_bundle_hash = ctx.registry_bundle_hash
            last_opted_out = bool(ctx.preserved_fields.get("opted_out", False))

            context_payload: dict[str, Any] = {
                "session_id": session_id,
                "agent_id": ctx.agent_id,
                "task_id": task_id,
                "turn_index": turn_index,
                "max_turns": effective_max_turns,
                "product_id": ctx.runtime_context.product_id,
                "prospect_id": prospect_id,
                "shared_facts": (
                    dict(ctx.compacted_shared_facts)
                    if ctx.compacted_shared_facts is not None
                    else ctx.runtime_context.model_dump(mode="json")["shared_facts"]
                ),
                "scoped_prospect_memory": list(ctx.scoped_prospect_memory),
                "sent_history": list(ctx.sent_history),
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
                OUTREACH_AGENT_ID,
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
                res = await self.tool_dispatcher.execute_tool_async(
                    session_id=session_id,
                    agent_id=OUTREACH_AGENT_ID,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    untrusted_origin=has_untrusted,
                )
                turn_results.append(res)
                all_tool_results.append(res)

                if res.tool_name == "draft_email":
                    draft_count += 1
                    last_company_id = str(res.output["company_id"])
                    if res.output.get("approval_id") and str(res.output["approval_id"]) not in pending_approval_ids:
                        pending_approval_ids.append(str(res.output["approval_id"]))
                elif res.tool_name == "send_sandbox_email":
                    last_company_id = str(res.output["company_id"])
                    if res.output.get("sent") is True and res.output.get("executed_now") is True:
                        sent_count += 1
                elif res.tool_name == "schedule_followup":
                    scheduled_followup_count += 1
                    last_company_id = str(res.output["company_id"])

            clean_summary = str(self._scrub(model_resp.summary))
            clean_structured = self._scrub(dict(model_resp.structured_output))
            if not isinstance(clean_structured, dict):
                clean_structured = {"value": clean_structured}

            turn_out = OutreachAgentTurnOutput(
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
                        "task_id": task_id,
                        "prospect_id": prospect_id,
                        "product_id": product_id,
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
                    agent=OUTREACH_AGENT_ID,
                    context_summary=str(
                        self._scrub(f"turn={turn_index} bundle={last_bundle_hash} prospect={prospect_id}")
                    ),
                    context_tokens=final_context_tokens,
                    model=last_model_id,
                    cost_usd=float(model_resp.actual_cost_usd),
                    action=",".join(r.tool_name for r in turn_results) or "outreach.plan",
                    reason=clean_summary,
                    metadata=safe_meta if isinstance(safe_meta, dict) else {"value": safe_meta},
                )

            explicit_done = clean_structured.get("done") is True
            if explicit_done or len(model_resp.tool_calls) == 0:
                completed = True
                break

        handoff_out: OutreachHandoffOutput | None = None
        if auto_handoff and completed:
            handoff_out = self.supervisor.persist_outreach_handoff(
                session_id=session_id,
                task_id=task_id,
                prospect_id=prospect_id,
                company_id=last_company_id,
                product_id=product_id,
                opted_out=last_opted_out,
                draft_count=draft_count,
                sent_count=sent_count,
                scheduled_followup_count=scheduled_followup_count,
                pending_approval_ids=tuple(pending_approval_ids),
                escalation_needed=bool(last_opted_out or pending_approval_ids),
                summary=final_summary or "Outreach pass completed.",
                idempotency_key=handoff_idempotency_key or (f"handoff:{effective_run_id}" if task_id is None else None),
            )

        return OutreachAgentRunOutput(
            agent_id=OUTREACH_AGENT_ID,
            agent_version=agent.version,
            session_id=session_id,
            run_id=effective_run_id,
            task_id=task_id,
            product_id=product_id,
            prospect_id=prospect_id,
            registry_bundle_hash=last_bundle_hash,
            model_id=last_model_id,
            turns_executed=len(turns),
            completed=completed,
            final_summary=final_summary,
            final_structured_output=final_structured_output,
            turns=tuple(turns),
            tool_results=tuple(all_tool_results),
            handoff=handoff_out,
            total_cost_usd=float(total_cost),
        )
