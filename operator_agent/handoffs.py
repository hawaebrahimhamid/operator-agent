"""Phase 6 Step 7: Trusted HandoffCoordinator and Strict Validated Handoff Schemas.

Connects ``lead-agent`` and the four specialist agents (``research-agent``,
``outreach-agent``, ``conversation-agent``, ``pilot-delivery-agent``) through
validated, durable, structured handoffs without automatic downstream chaining:

- Only tasks explicitly created and assigned by ``lead-agent`` (verified in both
  ``task_checkpoints`` and ``work_memory`` via ``assignment_hash``) may start.
- Dispatches at most the single explicitly assigned specialist per task, using
  that specialist's own ``ContextAssembler``, ``ToolDispatcher``, and registered
  tool/memory permissions. Stops immediately after returning its validated
  ``HandoffEnvelope`` so ``lead-agent`` decides every subsequent dispatch.
- Validates every specialist output against its concrete Phase 6 Pydantic model
  (``ResearchHandoffOutput``, ``OutreachHandoffOutput``,
  ``ConversationHandoffOutput``, ``PilotHandoffOutput``), or ``TaskFailurePayload``
  on failure/incomplete runs.
- Enforces global, session, and runtime kill switches; outbox reconciliation
  gates (``needs_reconciliation``); opt-out blocks; unsupported-stack blocks;
  draft-product blocks; verified booking + Tier-3 approval gates for pilot
  delivery; active secret scrubbing; and untrusted-body isolation.
- Persists and retrieves pending handoffs cleanly via ``work_memory`` and
  acknowledges them idempotently through ``replace_memory()`` versioning after
  Lead review succeeds.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from typing import Any, Literal, Union
import uuid

from pydantic import Field, model_validator

from operator_agent.agents_base import (
    _EXTENDED_UNTRUSTED_BODY_KEYS,
    HANDOFF_WORK_KINDS,
    AgentOutputValidationError,
    AgentRuntimeError,
    ApprovalReadAdapter,
    TextScrubber,
    _StrictAgentModel,
    _scrub_for_agent,
    _strip_untrusted_keys,
    _utc_now_iso,
)
from operator_agent.approvals import ApprovalManager, BusinessConfigManager
from operator_agent.conversation_agent import (
    ConversationAgentRunOutput,
    ConversationAgentRunner,
    ConversationHandoffOutput,
)
from operator_agent.lead_agent import (
    LEAD_AGENT_ID,
    LeadAgentRunOutput,
    LeadAgentRunner,
)
from operator_agent.memory import (
    MemoryNotFoundError,
    OperatorMemoryStore,
    OutboxReconciliationError,
)
from operator_agent.outreach_agent import (
    OutreachAgentRunOutput,
    OutreachAgentRunner,
    OutreachHandoffOutput,
)
from operator_agent.pilot_delivery import (
    PilotAgentRunOutput,
    PilotDeliveryAgentRunner,
    PilotHandoffOutput,
    _assert_kill_switches_clear,
)
from operator_agent.policy import PolicyApprovalRequiredError, PolicyBlockedError
from operator_agent.research_agent import (
    ResearchAgentRunOutput,
    ResearchAgentRunner,
    ResearchHandoffOutput,
)
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.store import OperatorStore

SpecialistAgentId = Literal[
    "research-agent",
    "outreach-agent",
    "conversation-agent",
    "pilot-delivery-agent",
]
HandoffKind = Literal[
    "research_handoff",
    "outreach_handoff",
    "conversation_handoff",
    "pilot_handoff",
    "task_failure_handoff",
]
HandoffRouteRecommendation = Literal[
    "advance_to_outreach",
    "advance_to_conversation",
    "advance_to_pilot_delivery",
    "request_owner_approval",
    "escalate_owner",
    "halt_opted_out",
    "halt_unsupported_fit",
    "reconcile_outbox",
    "complete_pipeline_step",
    "retry_or_close_failed",
]

SPECIALIST_AGENT_IDS = frozenset(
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
LIVE_PRODUCT_REQUIRED_SPECIALISTS = frozenset(
    {
        "outreach-agent",
        "pilot-delivery-agent",
    }
)

_EXPLICIT_SECRET_KEYS = frozenset(
    {
        "secret",
        "raw_secret",
        "token",
        "run_token",
        "bearer_token",
        "access_token",
        "api_key",
        "apikey",
        "password",
        "authorization",
        "webhook_secret",
        "signing_secret",
        "owner_signing_secret",
        "factory_token",
    }
)
_UNSAFE_PAYLOAD_KEYS = _EXTENDED_UNTRUSTED_BODY_KEYS | _EXPLICIT_SECRET_KEYS

_SPECIALIST_KIND_MAP: Mapping[str, str] = {
    "research-agent": "research_handoff",
    "outreach-agent": "outreach_handoff",
    "conversation-agent": "conversation_handoff",
    "pilot-delivery-agent": "pilot_handoff",
}
_KIND_TO_SOURCE_AGENT: Mapping[str, str] = {
    "research_handoff": "research-agent",
    "outreach_handoff": "outreach-agent",
    "conversation_handoff": "conversation-agent",
    "pilot_handoff": "pilot-delivery-agent",
}
_HANDOFF_MODEL_BY_KIND: Mapping[str, type[_StrictAgentModel]] = {
    "research_handoff": ResearchHandoffOutput,
    "outreach_handoff": OutreachHandoffOutput,
    "conversation_handoff": ConversationHandoffOutput,
    "pilot_handoff": PilotHandoffOutput,
}
_RUN_OUTPUT_TYPE_BY_AGENT: Mapping[str, type[_StrictAgentModel]] = {
    "research-agent": ResearchAgentRunOutput,
    "outreach-agent": OutreachAgentRunOutput,
    "conversation-agent": ConversationAgentRunOutput,
    "pilot-delivery-agent": PilotAgentRunOutput,
}


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip()
    if val.endswith("Z"):
        val = val[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(val)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _scan_unsafe_payload(
    value: Any,
    *,
    secrets: Sequence[str] = (),
    text_scrubber: TextScrubber | None = None,
    path: str = "",
) -> None:
    """Fail closed if unsafe untrusted-body keys, secret keys, or unredacted secrets appear."""
    if isinstance(value, Mapping):
        for raw_k, v in value.items():
            key_str = str(raw_k)
            norm_k = key_str.strip().lower()
            cur_path = f"{path}.{key_str}" if path else key_str
            if norm_k in _UNSAFE_PAYLOAD_KEYS:
                raise AgentOutputValidationError(
                    f"Unsafe or secret-bearing payload key {cur_path!r} is forbidden in handoffs."
                )
            _scan_unsafe_payload(
                v,
                secrets=secrets,
                text_scrubber=text_scrubber,
                path=cur_path,
            )
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _scan_unsafe_payload(
                item,
                secrets=secrets,
                text_scrubber=text_scrubber,
                path=f"{path}[{idx}]",
            )
    elif isinstance(value, str):
        for sec in secrets:
            if sec and sec in value:
                raise AgentOutputValidationError(
                    f"Unredacted runtime secret detected in handoff field {path or '<root>'!r}."
                )
        if text_scrubber is not None and value:
            if text_scrubber(value) != value:
                raise AgentOutputValidationError(
                    f"Unredacted sensitive pattern detected in handoff field {path or '<root>'!r}."
                )


# ---------------------------------------------------------------------------
# Strict Frozen Pydantic Schemas for Handoffs and Orchestration
# ---------------------------------------------------------------------------


class TaskFailurePayload(_StrictAgentModel):
    """Structured failure/blocker payload when a specialist task does not complete normally."""

    error_code: str = Field(min_length=1, max_length=100)
    error_message: str = Field(min_length=1, max_length=1000)
    failed_step: str = Field(min_length=1, max_length=120)
    reconciliation_required: bool = False
    needs_reconciliation_outbox_ids: tuple[str, ...] = ()
    approval_required: bool = False
    max_turns_exhausted: bool = False
    cancelled: bool = False
    recorded_at_utc: str = Field(min_length=1)


SpecialistValidatedPayload = Union[
    ResearchHandoffOutput,
    OutreachHandoffOutput,
    ConversationHandoffOutput,
    PilotHandoffOutput,
    TaskFailurePayload,
]


class HandoffEnvelope(_StrictAgentModel):
    """Strict, validated, normalized specialist -> Lead Agent handoff envelope."""

    handoff_key: str = Field(min_length=1, max_length=120)
    handoff_hash: str = Field(min_length=64, max_length=64)
    work_entry_id: str | None = None
    source_agent_id: SpecialistAgentId
    target_agent_id: Literal["lead-agent"] = LEAD_AGENT_ID
    handoff_kind: HandoffKind
    session_id: str = Field(min_length=1)
    task_id: str | None = None
    task_status: str | None = None
    prospect_id: str | None = None
    company_id: str | None = None
    product_id: str | None = None
    registry_bundle_hash: str = Field(min_length=1)
    opted_out: bool = False
    escalation_needed: bool = False
    recommended_next_action: HandoffRouteRecommendation
    summary: str = Field(min_length=1, max_length=1500)
    specialist_output: SpecialistValidatedPayload
    delivery_status: Literal["persisted_local_pending_lead_review", "acknowledged_by_lead"]
    acknowledged_by_run_id: str | None = None
    version: int = Field(default=1, ge=1)
    recorded_at_utc: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> HandoffEnvelope:
        if not self.registry_bundle_hash.strip():
            raise ValueError("registry_bundle_hash must not be empty whitespace.")

        if self.handoff_kind == "task_failure_handoff":
            if not isinstance(self.specialist_output, TaskFailurePayload):
                raise ValueError(
                    "handoff_kind='task_failure_handoff' requires TaskFailurePayload."
                )
        else:
            expected_kind = _SPECIALIST_KIND_MAP[self.source_agent_id]
            if self.handoff_kind != expected_kind:
                raise ValueError(
                    f"source_agent_id={self.source_agent_id!r} requires handoff_kind={expected_kind!r}, got {self.handoff_kind!r}."
                )
            expected_model = _HANDOFF_MODEL_BY_KIND[self.handoff_kind]
            if not isinstance(self.specialist_output, expected_model):
                raise ValueError(
                    f"handoff_kind={self.handoff_kind!r} requires {expected_model.__name__}, "
                    f"got {type(self.specialist_output).__name__}."
                )
            spec = self.specialist_output
            if spec.handoff_key != self.handoff_key:
                raise ValueError(
                    f"Mismatched handoff_key {self.handoff_key!r} vs specialist_output {spec.handoff_key!r}."
                )
            if spec.session_id != self.session_id:
                raise ValueError(
                    f"Mismatched session_id {self.session_id!r} vs specialist_output {spec.session_id!r}."
                )
            if spec.task_id != self.task_id:
                raise ValueError(
                    f"Mismatched task_id {self.task_id!r} vs specialist_output {spec.task_id!r}."
                )
            if spec.prospect_id != self.prospect_id:
                raise ValueError(
                    f"Mismatched prospect_id {self.prospect_id!r} vs specialist_output {spec.prospect_id!r}."
                )
            if spec.company_id != self.company_id:
                raise ValueError(
                    f"Mismatched company_id {self.company_id!r} vs specialist_output {spec.company_id!r}."
                )
            if spec.product_id != self.product_id:
                raise ValueError(
                    f"Mismatched product_id {self.product_id!r} vs specialist_output {spec.product_id!r}."
                )
            if spec.escalation_needed != self.escalation_needed:
                raise ValueError(
                    "Mismatched escalation_needed between envelope and specialist_output."
                )
            if hasattr(spec, "opted_out") and bool(getattr(spec, "opted_out")) != self.opted_out:
                raise ValueError(
                    "Mismatched opted_out between envelope and specialist_output."
                )

        if self.delivery_status == "acknowledged_by_lead" and not (
            self.acknowledged_by_run_id and self.acknowledged_by_run_id.strip()
        ):
            raise ValueError(
                "acknowledged_by_run_id is required when delivery_status='acknowledged_by_lead'."
            )

        _scan_unsafe_payload(self.specialist_output.model_dump(mode="json"))
        _scan_unsafe_payload({"summary": self.summary})
        return self


class SpecialistDispatchOutcome(_StrictAgentModel):
    """Structured outcome for a single Lead-assigned specialist task dispatch."""

    task_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    target_agent_id: SpecialistAgentId
    executed: bool
    replayed: bool
    skipped_reason: str | None = None
    task_status: str = Field(min_length=1)
    current_step: str = Field(min_length=1)
    completed: bool
    handoff: HandoffEnvelope | None = None
    needs_reconciliation_outbox_ids: tuple[str, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    cost_usd: float = Field(default=0.0, ge=0.0)


class HandoffAckResult(_StrictAgentModel):
    """Durable, versioned acknowledgement result when Lead reviews a handoff."""

    handoff_key: str = Field(min_length=1)
    handoff_kind: HandoffKind
    previous_entry_id: str = Field(min_length=1)
    new_entry_id: str = Field(min_length=1)
    acknowledged_by_run_id: str = Field(min_length=1)
    replayed: bool
    version: int = Field(ge=2)
    delivery_status: Literal["acknowledged_by_lead"] = "acknowledged_by_lead"
    acknowledged_at_utc: str = Field(min_length=1)


class PipelineCycleOutput(_StrictAgentModel):
    """Structured outcome of one bounded Lead <-> Specialist coordination cycle."""

    session_id: str = Field(min_length=1)
    cycle_id: str = Field(min_length=1)
    registry_bundle_hash: str = Field(min_length=1)
    lead_plan_run: LeadAgentRunOutput | None = None
    dispatched_specialists: tuple[SpecialistDispatchOutcome, ...] = ()
    pending_handoffs: tuple[HandoffEnvelope, ...] = ()
    acknowledged_handoffs: tuple[HandoffAckResult, ...] = ()
    lead_review_run: LeadAgentRunOutput | None = None
    halted_by_kill_switch: bool = False
    reconciliation_required_outbox_ids: tuple[str, ...] = ()
    total_cycle_cost_usd: float = Field(default=0.0, ge=0.0)
    completed_at_utc: str = Field(min_length=1)


# ---------------------------------------------------------------------------
# Deterministic Route Recommendation & Normalization
# ---------------------------------------------------------------------------


def compute_recommended_next_action(
    specialist_output: SpecialistValidatedPayload,
) -> HandoffRouteRecommendation:
    """Derive deterministic next-step recommendation without auto-chaining execution."""
    if isinstance(specialist_output, TaskFailurePayload):
        if specialist_output.reconciliation_required:
            return "reconcile_outbox"
        if specialist_output.approval_required:
            return "request_owner_approval"
        return "retry_or_close_failed"

    if isinstance(specialist_output, ResearchHandoffOutput):
        if specialist_output.opted_out:
            return "halt_opted_out"
        if specialist_output.stack_fit == "unsupported":
            return "halt_unsupported_fit"
        if specialist_output.escalation_needed or specialist_output.stack_fit != "strong" or not specialist_output.sufficient_evidence:
            return "escalate_owner"
        return "advance_to_outreach"

    if isinstance(specialist_output, OutreachHandoffOutput):
        if specialist_output.opted_out:
            return "halt_opted_out"
        if specialist_output.pending_approval_ids:
            return "request_owner_approval"
        if specialist_output.escalation_needed:
            return "escalate_owner"
        if specialist_output.sent_count > 0:
            return "advance_to_conversation"
        return "complete_pipeline_step"

    if isinstance(specialist_output, ConversationHandoffOutput):
        if specialist_output.opted_out:
            return "halt_opted_out"
        if specialist_output.pending_approval_ids:
            return "request_owner_approval"
        if specialist_output.booking_confirmed_count > 0:
            return "advance_to_pilot_delivery"
        if specialist_output.escalation_needed:
            return "escalate_owner"
        return "complete_pipeline_step"

    if isinstance(specialist_output, PilotHandoffOutput):
        if specialist_output.escalation_needed:
            return "escalate_owner"
        return "complete_pipeline_step"

    raise AgentOutputValidationError(
        f"Unsupported specialist handoff model: {type(specialist_output).__name__}"
    )


# ---------------------------------------------------------------------------
# Trusted Runtime HandoffCoordinator (NOT an Agent Tool)
# ---------------------------------------------------------------------------


class HandoffCoordinator:
    """Trusted system-level coordinator for Lead <-> Specialist validated handoffs.

    This coordinator is never registered on any ``ToolDispatcher`` so specialists
    and ``lead-agent`` remain strictly confined to their registered tools and
    memory permissions, and no specialist can trigger another specialist directly.
    """

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        operator_store: OperatorStore | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        approval_manager: ApprovalManager | None = None,
        lead_runner: LeadAgentRunner | None = None,
        research_runner: ResearchAgentRunner | None = None,
        outreach_runner: OutreachAgentRunner | None = None,
        conversation_runner: ConversationAgentRunner | None = None,
        pilot_runner: PilotDeliveryAgentRunner | None = None,
        text_scrubber: TextScrubber | None = None,
        now_fn: Callable[[], str] | None = None,
    ) -> None:
        self.business_config = business_config
        self.memory_store = memory_store
        self.operator_store = operator_store
        self.runtime_registry = runtime_registry
        self.approval_manager = approval_manager
        self.lead_runner = lead_runner
        self.research_runner = research_runner
        self.outreach_runner = outreach_runner
        self.conversation_runner = conversation_runner
        self.pilot_runner = pilot_runner
        self._text_scrubber = text_scrubber
        self._now_fn = now_fn or _utc_now_iso
        self._approval_reader = ApprovalReadAdapter(memory_store.db_path)

    def _secrets(self) -> tuple[str, ...]:
        if self.runtime_registry is None:
            return ()
        return self.runtime_registry.all_secret_values()

    def _scrub(self, value: Any) -> Any:
        stripped = _strip_untrusted_keys(value)
        return _scrub_for_agent(
            stripped,
            runtime_registry=self.runtime_registry,
            text_scrubber=self._text_scrubber,
        )

    def _assert_kill_switches_clear(self, session_id: str) -> None:
        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )

    def _is_any_kill_switch_enabled(self, session_id: str) -> bool:
        try:
            self._assert_kill_switches_clear(session_id)
            return False
        except PolicyBlockedError:
            return True

    def _runner_for_agent(self, target_agent_id: str) -> Any:
        mapping: dict[str, Any] = {
            "research-agent": self.research_runner,
            "outreach-agent": self.outreach_runner,
            "conversation-agent": self.conversation_runner,
            "pilot-delivery-agent": self.pilot_runner,
        }
        return mapping.get(target_agent_id)

    def verify_task_assignment(
        self,
        *,
        session_id: str,
        task_id: str,
        expected_target_agent_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify task exists in ``session_id``, was explicitly assigned by ``lead-agent``, and matches hash."""
        task = self.memory_store.get_task(task_id)
        if task is None:
            raise AgentOutputValidationError(f"Unknown task_id {task_id!r}.")
        if task.get("session_id") != session_id:
            raise PolicyBlockedError(
                f"Task {task_id!r} belongs to session {task.get('session_id')!r}, not {session_id!r}."
            )

        state = task.get("state")
        if not isinstance(state, Mapping):
            raise AgentOutputValidationError(f"Task {task_id!r} has malformed state payload.")

        assigned_by = state.get("assigned_by")
        if assigned_by != LEAD_AGENT_ID:
            raise PolicyBlockedError(
                f"Task {task_id!r} was not assigned by {LEAD_AGENT_ID!r} (got {assigned_by!r})."
            )

        target_agent_id = state.get("target_agent_id")
        if not isinstance(target_agent_id, str) or target_agent_id not in SPECIALIST_AGENT_IDS:
            raise PolicyBlockedError(
                f"Task {task_id!r} has invalid target_agent_id {target_agent_id!r}."
            )
        if expected_target_agent_id is not None and target_agent_id != expected_target_agent_id:
            raise PolicyBlockedError(
                f"Task {task_id!r} is assigned to {target_agent_id!r}, expected {expected_target_agent_id!r}."
            )

        bundle = self.business_config.get_active_bundle()
        bundle.get_agent(target_agent_id)

        canonical_assignment = {
            "target_agent_id": target_agent_id,
            "task_type": str(task.get("task_type") or "").strip(),
            "target_key": str(task.get("target_key") or "").strip(),
            "objective": str(state.get("objective") or "").strip(),
            "product_id": state.get("product_id"),
            "prospect_id": state.get("prospect_id"),
            "company_id": state.get("company_id"),
            "recipient_handle": state.get("recipient_handle"),
        }
        expected_hash = _canonical_sha256(canonical_assignment)
        if state.get("assignment_hash") != expected_hash:
            raise AgentOutputValidationError(
                f"Task {task_id!r} assignment_hash integrity check failed."
            )
        if state.get("task_type") is not None and str(state.get("task_type")).strip() != canonical_assignment["task_type"]:
            raise AgentOutputValidationError(
                f"Task {task_id!r} task_type mismatch between checkpoint and state."
            )
        if state.get("target_key") is not None and str(state.get("target_key")).strip() != canonical_assignment["target_key"]:
            raise AgentOutputValidationError(
                f"Task {task_id!r} target_key mismatch between checkpoint and state."
            )

        assign_rows = self.memory_store.list_work_memory(
            session_id,
            work_key=f"assignment:{task_id}",
            kind="task_assignment",
            include_superseded=False,
            include_forgotten=False,
        )
        if not assign_rows:
            raise PolicyBlockedError(
                f"Task {task_id!r} lacks durable Lead assignment record in work_memory."
            )
        assign_val = assign_rows[-1].get("value")
        if (
            not isinstance(assign_val, Mapping)
            or assign_val.get("target_agent_id") != target_agent_id
            or assign_val.get("assignment_hash") != expected_hash
        ):
            raise AgentOutputValidationError(
                f"Task {task_id!r} work_memory assignment record conflicts with checkpoint state."
            )

        return task

    def _specialist_payload_from_raw(
        self,
        *,
        handoff_kind: str,
        raw_specialist_payload: Mapping[str, Any] | _StrictAgentModel,
    ) -> SpecialistValidatedPayload:
        if handoff_kind == "task_failure_handoff":
            if isinstance(raw_specialist_payload, TaskFailurePayload):
                return raw_specialist_payload
            try:
                return TaskFailurePayload.model_validate(dict(raw_specialist_payload))
            except Exception as exc:
                raise AgentOutputValidationError(
                    f"Invalid TaskFailurePayload: {exc}"
                ) from None

        model_cls = _HANDOFF_MODEL_BY_KIND.get(handoff_kind)
        if model_cls is None:
            raise AgentOutputValidationError(f"Unsupported handoff_kind {handoff_kind!r}.")
        if isinstance(raw_specialist_payload, model_cls):
            return raw_specialist_payload
        if isinstance(raw_specialist_payload, _StrictAgentModel):
            raise AgentOutputValidationError(
                f"Expected {model_cls.__name__} for {handoff_kind!r}, "
                f"got {type(raw_specialist_payload).__name__}."
            )
        try:
            return model_cls.model_validate(dict(raw_specialist_payload))
        except Exception as exc:
            raise AgentOutputValidationError(
                f"Failed strict validation for {model_cls.__name__}: {exc}"
            ) from None

    def _build_and_validate_envelope(
        self,
        *,
        specialist_output: SpecialistValidatedPayload,
        source_agent_id: SpecialistAgentId,
        handoff_kind: HandoffKind,
        handoff_key: str,
        handoff_hash: str,
        session_id: str,
        task_id: str | None,
        task_status: str | None,
        prospect_id: str | None,
        company_id: str | None,
        product_id: str | None,
        registry_bundle_hash: str,
        summary: str,
        delivery_status: Literal["persisted_local_pending_lead_review", "acknowledged_by_lead"],
        acknowledged_by_run_id: str | None,
        version: int,
        recorded_at_utc: str,
        work_entry_id: str | None = None,
        opted_out_override: bool | None = None,
        escalation_needed_override: bool | None = None,
    ) -> HandoffEnvelope:
        clean_summary = str(self._scrub(summary or "Handoff recorded.")).strip() or "Handoff recorded."
        spec_dict = specialist_output.model_dump(mode="json")
        _scan_unsafe_payload(
            spec_dict,
            secrets=self._secrets(),
            text_scrubber=self._text_scrubber,
        )
        _scan_unsafe_payload(
            {"summary": clean_summary},
            secrets=self._secrets(),
            text_scrubber=self._text_scrubber,
        )

        opted_out_val = (
            bool(opted_out_override)
            if opted_out_override is not None
            else bool(getattr(specialist_output, "opted_out", False))
        )
        esc_val = (
            bool(escalation_needed_override)
            if escalation_needed_override is not None
            else bool(getattr(specialist_output, "escalation_needed", False))
        )
        rec = compute_recommended_next_action(specialist_output)

        try:
            return HandoffEnvelope(
                handoff_key=handoff_key,
                handoff_hash=handoff_hash,
                work_entry_id=work_entry_id,
                source_agent_id=source_agent_id,
                target_agent_id=LEAD_AGENT_ID,
                handoff_kind=handoff_kind,
                session_id=session_id,
                task_id=task_id,
                task_status=task_status,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                registry_bundle_hash=registry_bundle_hash,
                opted_out=opted_out_val,
                escalation_needed=esc_val,
                recommended_next_action=rec,
                summary=clean_summary,
                specialist_output=specialist_output,
                delivery_status=delivery_status,
                acknowledged_by_run_id=acknowledged_by_run_id,
                version=version,
                recorded_at_utc=recorded_at_utc,
            )
        except Exception as exc:
            raise AgentOutputValidationError(
                f"HandoffEnvelope validation failed: {exc}"
            ) from None

    def validate_handoff_payload(
        self,
        raw_envelope_or_output: Mapping[str, Any] | _StrictAgentModel,
        *,
        expected_session_id: str,
        expected_source_agent_id: SpecialistAgentId,
        expected_handoff_kind: HandoffKind,
        expected_task_id: str | None = None,
        expected_bundle_hash: str | None = None,
    ) -> HandoffEnvelope:
        """Strictly validate a specialist handoff payload against schemas, ownership, secrets & conflicts."""
        active_bundle = self.business_config.get_active_bundle()
        target_bundle_hash = expected_bundle_hash or active_bundle.version_info.bundle_hash

        if isinstance(raw_envelope_or_output, _StrictAgentModel):
            raw_dict = raw_envelope_or_output.model_dump(mode="json")
        elif isinstance(raw_envelope_or_output, Mapping):
            raw_dict = dict(raw_envelope_or_output)
        else:
            raise AgentOutputValidationError(
                f"Unsupported handoff payload type: {type(raw_envelope_or_output).__name__}."
            )

        _scan_unsafe_payload(
            raw_dict,
            secrets=self._secrets(),
            text_scrubber=self._text_scrubber,
        )

        # Reject missing/wrong envelope-level routing fields when present on a dict.
        if "target_agent_id" in raw_dict and raw_dict["target_agent_id"] != LEAD_AGENT_ID:
            raise AgentOutputValidationError(
                f"Invalid handoff target_agent_id {raw_dict['target_agent_id']!r}; expected {LEAD_AGENT_ID!r}."
            )
        if "source_agent_id" in raw_dict and raw_dict["source_agent_id"] != expected_source_agent_id:
            raise AgentOutputValidationError(
                f"Invalid source_agent_id {raw_dict['source_agent_id']!r}; expected {expected_source_agent_id!r}."
            )
        if "handoff_kind" in raw_dict and raw_dict["handoff_kind"] != expected_handoff_kind:
            raise AgentOutputValidationError(
                f"Invalid handoff_kind {raw_dict['handoff_kind']!r}; expected {expected_handoff_kind!r}."
            )

        if "specialist_output" in raw_dict:
            env_bundle = str(raw_dict.get("registry_bundle_hash") or "").strip()
            if not env_bundle:
                raise AgentOutputValidationError("Missing registry_bundle_hash on handoff envelope.")
            if expected_bundle_hash is not None and env_bundle != expected_bundle_hash:
                raise AgentOutputValidationError(
                    f"Mismatched registry_bundle_hash {env_bundle!r}; expected {expected_bundle_hash!r}."
                )
            try:
                env = HandoffEnvelope.model_validate(raw_dict)
            except Exception as exc:
                raise AgentOutputValidationError(
                    f"Invalid HandoffEnvelope payload: {exc}"
                ) from None
            if env.session_id != expected_session_id:
                raise PolicyBlockedError(
                    f"Handoff session_id {env.session_id!r} != expected {expected_session_id!r}."
                )
            if expected_task_id is not None and env.task_id != expected_task_id:
                raise PolicyBlockedError(
                    f"Handoff task_id {env.task_id!r} != expected {expected_task_id!r}."
                )
            if env.source_agent_id != expected_source_agent_id:
                raise AgentOutputValidationError(
                    f"Handoff source_agent_id {env.source_agent_id!r} != {expected_source_agent_id!r}."
                )
            self._check_existing_handoff_conflict(
                session_id=expected_session_id,
                handoff_key=env.handoff_key,
                handoff_kind=env.handoff_kind,
                candidate_hash=env.handoff_hash,
            )
            return env

        # Validate direct specialist handoff output (ResearchHandoffOutput, etc.).
        spec = self._specialist_payload_from_raw(
            handoff_kind=expected_handoff_kind,
            raw_specialist_payload=raw_dict,
        )
        if isinstance(spec, TaskFailurePayload):
            raise AgentOutputValidationError(
                "Direct task_failure_handoff submission must include a full HandoffEnvelope."
            )
        if spec.session_id != expected_session_id:
            raise PolicyBlockedError(
                f"Handoff session_id {spec.session_id!r} != expected {expected_session_id!r}."
            )
        if expected_task_id is not None and spec.task_id != expected_task_id:
            raise PolicyBlockedError(
                f"Handoff task_id {spec.task_id!r} != expected {expected_task_id!r}."
            )
        if not target_bundle_hash.strip():
            raise AgentOutputValidationError("Missing registry_bundle_hash.")

        handoff_hash = self._compute_specialist_handoff_hash(
            spec=spec,
            handoff_kind=expected_handoff_kind,
            registry_bundle_hash=target_bundle_hash,
        )
        self._check_existing_handoff_conflict(
            session_id=expected_session_id,
            handoff_key=spec.handoff_key,
            handoff_kind=expected_handoff_kind,
            candidate_hash=handoff_hash,
        )
        return self._build_and_validate_envelope(
            specialist_output=spec,
            source_agent_id=expected_source_agent_id,
            handoff_kind=expected_handoff_kind,
            handoff_key=spec.handoff_key,
            handoff_hash=handoff_hash,
            session_id=spec.session_id,
            task_id=spec.task_id,
            task_status=spec.task_status,
            prospect_id=spec.prospect_id,
            company_id=spec.company_id,
            product_id=spec.product_id,
            registry_bundle_hash=target_bundle_hash,
            summary=f"{expected_source_agent_id} completed handoff {spec.handoff_key}.",
            delivery_status="persisted_local_pending_lead_review",
            acknowledged_by_run_id=None,
            version=1,
            recorded_at_utc=spec.recorded_at_utc,
        )

    def _compute_specialist_handoff_hash(
        self,
        *,
        spec: SpecialistValidatedPayload,
        handoff_kind: str,
        registry_bundle_hash: str,
    ) -> str:
        raw = spec.model_dump(mode="json")
        # Exclude replay/persistence status markers so replay preserves identical content hash.
        raw.pop("created", None)
        raw.pop("replayed", None)
        raw.pop("recorded_at_utc", None)
        raw.pop("delivered", None)
        raw.pop("delivery_status", None)
        raw.pop("task_status", None)
        raw.pop("current_step", None)
        return _canonical_sha256(
            {
                "handoff_kind": handoff_kind,
                "registry_bundle_hash": registry_bundle_hash,
                "spec": raw,
            }
        )

    def _check_existing_handoff_conflict(
        self,
        *,
        session_id: str,
        handoff_key: str,
        handoff_kind: str,
        candidate_hash: str,
    ) -> None:
        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=handoff_key,
            kind=handoff_kind,
            include_superseded=False,
            include_forgotten=False,
        )
        if not existing:
            return
        existing_env = self._envelope_from_work_row(existing[-1])
        if existing_env.handoff_hash != candidate_hash:
            raise AgentOutputValidationError(
                f"Conflicting handoff payload for existing key {handoff_key!r}."
            )

    def _find_task_outbox_reconciliation_ids(
        self,
        *,
        session_id: str,
        task_id: str,
        prospect_id: str | None,
        product_id: str | None,
    ) -> tuple[str, ...]:
        actions = self.memory_store.list_outbox_actions(session_id)
        has_dispatching = any(
            ob.get("status") == "dispatching"
            and (
                ob.get("task_id") == task_id
                or (
                    prospect_id
                    and isinstance(ob.get("payload"), Mapping)
                    and ob["payload"].get("prospect_id") == prospect_id
                    and (product_id is None or ob["payload"].get("product_id") == product_id)
                )
            )
            for ob in actions
        )
        if has_dispatching:
            if self.approval_manager is not None:
                self.approval_manager.reconcile_after_restart(session_id)
            else:
                self.memory_store.recover_after_restart(
                    session_id,
                    source="supervisor:handoff_recovery",
                    ts_utc=self._now_fn(),
                )
            actions = self.memory_store.list_outbox_actions(session_id)

        recon_ids: list[str] = []
        for ob in actions:
            if ob.get("status") != "needs_reconciliation":
                continue
            payload = ob.get("payload") if isinstance(ob.get("payload"), Mapping) else {}
            same_task = ob.get("task_id") == task_id
            same_target = bool(
                prospect_id
                and payload.get("prospect_id") == prospect_id
                and (product_id is None or payload.get("product_id") == product_id)
            )
            if same_task or same_target:
                recon_ids.append(str(ob["outbox_id"]))
        return tuple(recon_ids)

    def _has_unsupported_research_fit(
        self,
        *,
        session_id: str,
        prospect_id: str | None,
        product_id: str | None,
    ) -> bool:
        if not prospect_id:
            return False
        for row in self.memory_store.list_work_memory(
            session_id,
            kind="research_handoff",
            include_superseded=False,
            include_forgotten=False,
        ):
            val = row.get("value")
            if not isinstance(val, Mapping):
                continue
            if (val.get("prospect_id") or row.get("prospect_id")) != prospect_id:
                continue
            row_prod = val.get("product_id") or row.get("product_id")
            if product_id and row_prod and row_prod != product_id:
                continue
            if str(val.get("stack_fit") or "").lower() == "unsupported":
                return True

        for prow in self.memory_store.list_prospect_memory(
            session_id,
            prospect_id=prospect_id,
            include_superseded=False,
            include_forgotten=False,
        ):
            val = prow.get("value")
            if isinstance(val, Mapping):
                val_prod = val.get("product_id")
                if product_id and val_prod and val_prod != product_id:
                    continue
                if str(val.get("stack_fit") or "").lower() == "unsupported":
                    return True
            elif str(prow.get("fact_key", "")) == "stack_fit" and str(val).lower() == "unsupported":
                return True
        return False

    def _has_verified_qualified_booking(
        self,
        *,
        session_id: str,
        prospect_id: str,
        company_id: str | None,
        product_id: str,
    ) -> bool:
        for wrow in self.memory_store.list_work_memory(
            session_id,
            kind="booking",
            include_superseded=False,
            include_forgotten=False,
        ):
            wval = wrow.get("value")
            if not isinstance(wval, Mapping):
                continue
            status = str(wval.get("status", "")).lower()
            if (
                bool(wval.get("verified")) is True
                and bool(wval.get("qualified", True)) is True
                and status in {"booked", "confirmed", "confirmed_booked"}
                and wrow.get("prospect_id") == prospect_id
                and wrow.get("product_id") == product_id
            ):
                row_company = str(wval.get("company_id") or "").strip()
                if not company_id or not row_company or row_company == company_id:
                    return True
        return False

    def _has_valid_pilot_tier3_approval(
        self,
        *,
        session_id: str,
        prospect_id: str,
        company_id: str | None,
        product_id: str,
        bundle_hash: str,
        task_type: str,
    ) -> bool:
        if task_type.strip().lower() in {"pilot_status_poll", "delivery_order_status"}:
            # Allow status polling ONLY if an active/submitted pilot_order already exists.
            existing_orders = [
                w
                for w in self.memory_store.list_work_memory(
                    session_id,
                    kind="pilot_order",
                    include_superseded=False,
                    include_forgotten=False,
                )
                if w.get("prospect_id") == prospect_id and w.get("product_id") == product_id
            ]
            if existing_orders:
                return True

        if self.approval_manager is not None:
            self.approval_manager.expire_stale_approvals()

        now_dt = _parse_iso_dt(self._now_fn())
        candidates = self._approval_reader.list_approvals_for_session(session_id)
        for row in candidates:
            if row.get("action_type") != "delivery_submit_order":
                continue
            if row.get("prospect_id") != prospect_id or row.get("product_id") != product_id:
                continue
            row_comp = row.get("company_id")
            if company_id and row_comp and str(row_comp) != company_id:
                continue
            if str(row.get("status", "")) not in {"approved", "reserved"}:
                continue
            exp_dt = _parse_iso_dt(row.get("expires_at"))
            if exp_dt is not None and now_dt is not None and exp_dt <= now_dt:
                continue

            if self.approval_manager is not None:
                full_rec = self.approval_manager.get_approval(str(row["approval_id"]))
                if full_rec is None:
                    continue
                if full_rec.get("status") not in {"approved", "reserved"}:
                    continue
                if full_rec.get("bundle_hash") != bundle_hash:
                    continue
                return True

            # Read bundle_hash directly read-only if approval_manager was omitted.
            with self.memory_store._connect() as conn:
                b_row = conn.execute(
                    "SELECT bundle_hash FROM owner_approvals WHERE approval_id = ?",
                    (row["approval_id"],),
                ).fetchone()
            if b_row is not None and b_row["bundle_hash"] == bundle_hash:
                return True
        return False

    def _enforce_specialist_prerequisites(
        self,
        *,
        session_id: str,
        target_agent_id: SpecialistAgentId,
        task_type: str,
        prospect_id: str | None,
        company_id: str | None,
        product_id: str | None,
        recipient_handle: str | None,
    ) -> str:
        bundle = self.business_config.get_active_bundle()
        bundle.get_agent(target_agent_id)
        bundle_hash = bundle.version_info.bundle_hash

        if not product_id or not str(product_id).strip():
            raise PolicyBlockedError(
                f"Cannot dispatch {target_agent_id!r}: task lacks required product_id."
            )
        if not prospect_id or not str(prospect_id).strip():
            raise PolicyBlockedError(
                f"Cannot dispatch {target_agent_id!r}: task lacks required prospect_id."
            )

        product = bundle.get_product(str(product_id), allow_draft=True)
        if target_agent_id in LIVE_PRODUCT_REQUIRED_SPECIALISTS and product.status != "live":
            raise PolicyBlockedError(
                f"Cannot dispatch {target_agent_id!r} for non-live product "
                f"{product.product_id!r} (status={product.status!r})."
            )

        if target_agent_id in EXTERNAL_ENGAGEMENT_SPECIALISTS:
            opt_match = self.memory_store.is_contact_or_company_opted_out(
                session_id,
                prospect_id=prospect_id,
                company_id=company_id,
                recipient_handle=recipient_handle,
            )
            if opt_match is not None:
                raise PolicyBlockedError(
                    f"Cannot dispatch {target_agent_id!r}: contact/account is opted out."
                )

        if target_agent_id in {"outreach-agent", "pilot-delivery-agent"}:
            if self._has_unsupported_research_fit(
                session_id=session_id,
                prospect_id=prospect_id,
                product_id=product.product_id,
            ):
                raise PolicyBlockedError(
                    f"Cannot dispatch {target_agent_id!r}: Research found stack_fit='unsupported' for ({prospect_id!r}, {product.product_id!r})."
                )

        if target_agent_id == "pilot-delivery-agent":
            if not self._has_verified_qualified_booking(
                session_id=session_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product.product_id,
            ):
                raise PolicyBlockedError(
                    f"Cannot dispatch {target_agent_id!r}: no verified qualified call booking exists for ({prospect_id!r}, {product.product_id!r})."
                )
            if not self._has_valid_pilot_tier3_approval(
                session_id=session_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product.product_id,
                bundle_hash=bundle_hash,
                task_type=task_type,
            ):
                raise PolicyApprovalRequiredError(
                    f"Cannot dispatch {target_agent_id!r}: valid Tier-3 owner approval for delivery_submit_order is required."
                )

        return bundle_hash

    def _load_completed_task_envelope(
        self,
        *,
        session_id: str,
        task: Mapping[str, Any],
        target_agent_id: SpecialistAgentId,
    ) -> HandoffEnvelope | None:
        task_id = str(task["task_id"])
        state = task.get("state") if isinstance(task.get("state"), Mapping) else {}
        expected_kind = _SPECIALIST_KIND_MAP[target_agent_id]
        key_field = {
            "research-agent": "research_handoff_key",
            "outreach-agent": "outreach_handoff_key",
            "conversation-agent": "conversation_handoff_key",
            "pilot-delivery-agent": "pilot_handoff_key",
        }[target_agent_id]
        work_key = state.get(key_field)
        rows = self.memory_store.list_work_memory(
            session_id,
            work_key=str(work_key) if work_key else None,
            kind=expected_kind,
            include_superseded=False,
            include_forgotten=False,
        )
        matching = [
            r
            for r in rows
            if isinstance(r.get("value"), Mapping) and r["value"].get("task_id") == task_id
        ]
        if not matching:
            return None
        row = matching[-1]
        return self._envelope_from_work_row(row, task_row=task)

    def _envelope_from_work_row(
        self,
        row: Mapping[str, Any],
        *,
        task_row: Mapping[str, Any] | None = None,
    ) -> HandoffEnvelope:
        wkind = str(row.get("kind", ""))
        val = row.get("value")
        if not isinstance(val, Mapping):
            raise AgentOutputValidationError(
                f"Handoff row {row.get('work_key')!r} has non-mapping value."
            )
        if wkind not in HANDOFF_WORK_KINDS:
            raise AgentOutputValidationError(f"Unsupported handoff kind {wkind!r}.")

        session_id = str(val.get("session_id") or row.get("session_id") or "")
        task_id = val.get("task_id")
        if task_row is None and task_id:
            task_row = self.memory_store.get_task(str(task_id))

        source_agent = str(
            val.get("source_agent_id") or _KIND_TO_SOURCE_AGENT.get(wkind, "")
        )
        if source_agent not in SPECIALIST_AGENT_IDS:
            raise AgentOutputValidationError(
                f"Invalid or missing source_agent_id {source_agent!r} on handoff {row.get('work_key')!r}."
            )

        active_bundle = self.business_config.get_active_bundle()
        bundle_hash = str(val.get("registry_bundle_hash") or active_bundle.version_info.bundle_hash)
        delivery_status = str(
            val.get("delivery_status") or "persisted_local_pending_lead_review"
        )
        if delivery_status not in {"persisted_local_pending_lead_review", "acknowledged_by_lead"}:
            delivery_status = "persisted_local_pending_lead_review"
        ack_run_id = val.get("acknowledged_by_run_id")

        if wkind == "task_failure_handoff":
            fail_payload = TaskFailurePayload.model_validate(
                {
                    "error_code": str(val.get("error_code") or "execution_failed"),
                    "error_message": str(
                        self._scrub(val.get("error_message") or "Specialist task did not complete.")
                    ),
                    "failed_step": str(val.get("failed_step") or "specialist_failed"),
                    "reconciliation_required": bool(val.get("reconciliation_required", False)),
                    "needs_reconciliation_outbox_ids": tuple(
                        str(x) for x in (val.get("needs_reconciliation_outbox_ids") or ())
                    ),
                    "approval_required": bool(val.get("approval_required", False)),
                    "max_turns_exhausted": bool(val.get("max_turns_exhausted", False)),
                    "cancelled": bool(val.get("cancelled", False)),
                    "recorded_at_utc": str(val.get("recorded_at_utc") or row.get("ts_utc") or self._now_fn()),
                }
            )
            h_key = str(val.get("handoff_key") or row.get("work_key") or "")
            h_hash = str(
                val.get("handoff_hash")
                or _canonical_sha256(
                    {"handoff_key": h_key, "payload": fail_payload.model_dump(mode="json")}
                )
            )
            return self._build_and_validate_envelope(
                specialist_output=fail_payload,
                source_agent_id=source_agent,  # type: ignore[arg-type]
                handoff_kind="task_failure_handoff",
                handoff_key=h_key,
                handoff_hash=h_hash,
                session_id=session_id,
                task_id=str(task_id) if task_id is not None else None,
                task_status=str(task_row["status"]) if task_row else val.get("task_status"),
                prospect_id=val.get("prospect_id") or row.get("prospect_id"),
                company_id=val.get("company_id"),
                product_id=val.get("product_id") or row.get("product_id"),
                registry_bundle_hash=bundle_hash,
                summary=str(val.get("summary") or fail_payload.error_message),
                delivery_status=delivery_status,  # type: ignore[arg-type]
                acknowledged_by_run_id=str(ack_run_id) if ack_run_id else None,
                version=int(row.get("version") or 1),
                recorded_at_utc=str(row.get("ts_utc") or self._now_fn()),
                work_entry_id=str(row.get("entry_id")) if row.get("entry_id") else None,
                opted_out_override=bool(val.get("opted_out", False)),
                escalation_needed_override=bool(val.get("escalation_needed", True)),
            )

        # Build concrete specialist Pydantic output from stored work_memory record (or attached dict).
        raw_spec = val.get("specialist_output")
        if isinstance(raw_spec, Mapping):
            spec_dict = dict(raw_spec)
        else:
            spec_dict = self._reconstruct_specialist_output_dict(
                wkind=wkind,
                val=val,
                row=row,
                task_row=task_row,
            )
        spec_clean = self._scrub(spec_dict)
        spec_model = self._specialist_payload_from_raw(
            handoff_kind=wkind,
            raw_specialist_payload=spec_clean,
        )
        h_hash = str(
            val.get("envelope_hash")
            or val.get("handoff_hash")
            or self._compute_specialist_handoff_hash(
                spec=spec_model,
                handoff_kind=wkind,
                registry_bundle_hash=bundle_hash,
            )
        )
        return self._build_and_validate_envelope(
            specialist_output=spec_model,
            source_agent_id=source_agent,  # type: ignore[arg-type]
            handoff_kind=wkind,  # type: ignore[arg-type]
            handoff_key=str(getattr(spec_model, "handoff_key")),
            handoff_hash=h_hash,
            session_id=str(getattr(spec_model, "session_id")),
            task_id=getattr(spec_model, "task_id"),
            task_status=getattr(spec_model, "task_status"),
            prospect_id=getattr(spec_model, "prospect_id"),
            company_id=getattr(spec_model, "company_id"),
            product_id=getattr(spec_model, "product_id"),
            registry_bundle_hash=bundle_hash,
            summary=str(val.get("summary") or f"{source_agent} handoff ready for Lead review."),
            delivery_status=delivery_status,  # type: ignore[arg-type]
            acknowledged_by_run_id=str(ack_run_id) if ack_run_id else None,
            version=int(row.get("version") or 1),
            recorded_at_utc=str(row.get("ts_utc") or self._now_fn()),
            work_entry_id=str(row.get("entry_id")) if row.get("entry_id") else None,
        )

    @staticmethod
    def _reconstruct_specialist_output_dict(
        *,
        wkind: str,
        val: Mapping[str, Any],
        row: Mapping[str, Any],
        task_row: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        base = {
            "handoff_key": str(val.get("handoff_key") or row.get("work_key") or ""),
            "task_id": val.get("task_id"),
            "task_status": str(task_row["status"]) if task_row else None,
            "current_step": str(task_row["current_step"]) if task_row else None,
            "session_id": str(val.get("session_id") or row.get("session_id") or ""),
            "prospect_id": val.get("prospect_id") or row.get("prospect_id"),
            "company_id": val.get("company_id"),
            "product_id": val.get("product_id") or row.get("product_id"),
            "escalation_needed": bool(val.get("escalation_needed", False)),
            "created": True,
            "replayed": False,
            "delivered": False,
            "delivery_status": "persisted_local_pending_lead_review",
            "lead_executed_inline": False,
            "recorded_at_utc": str(row.get("ts_utc") or ""),
        }
        if wkind == "research_handoff":
            base.update(
                {
                    "stack_fit": val.get("stack_fit", "unknown"),
                    "authority_verified": bool(val.get("authority_verified", False)),
                    "opted_out": bool(val.get("opted_out", False)),
                    "sufficient_evidence": bool(val.get("sufficient_evidence", False)),
                    "prospect_note_entry_ids": list(val.get("prospect_note_entry_ids") or ()),
                }
            )
        elif wkind == "outreach_handoff":
            base.update(
                {
                    "opted_out": bool(val.get("opted_out", False)),
                    "draft_count": int(val.get("draft_count", 0)),
                    "sent_count": int(val.get("sent_count", 0)),
                    "scheduled_followup_count": int(val.get("scheduled_followup_count", 0)),
                    "pending_approval_ids": list(val.get("pending_approval_ids") or ()),
                }
            )
        elif wkind == "conversation_handoff":
            base.update(
                {
                    "opted_out": bool(val.get("opted_out", False)),
                    "reply_draft_count": int(val.get("reply_draft_count", 0)),
                    "booking_confirmed_count": int(val.get("booking_confirmed_count", 0)),
                    "pending_approval_ids": list(val.get("pending_approval_ids") or ()),
                }
            )
        elif wkind == "pilot_handoff":
            base.update(
                {
                    "order_ids": list(val.get("order_ids") or ()),
                    "submitted_count": int(val.get("submitted_count", 0)),
                    "delivery_completed": bool(val.get("delivery_completed", False)),
                }
            )
        return base

    def _record_specialist_failure(
        self,
        *,
        session_id: str,
        task_id: str,
        target_agent_id: SpecialistAgentId,
        prospect_id: str | None,
        company_id: str | None,
        product_id: str | None,
        registry_bundle_hash: str,
        next_task_status: Literal["failed", "waiting_approval", "cancelled"],
        failed_step: str,
        error_code: str,
        error_message: str,
        reconciliation_ids: tuple[str, ...] = (),
        approval_required: bool = False,
        max_turns_exhausted: bool = False,
        cancelled: bool = False,
        cost_usd: float = 0.0,
    ) -> SpecialistDispatchOutcome:
        now = self._now_fn()
        secrets = self._secrets()
        clean_err = str(self._scrub(error_message)).strip() or "Specialist task failed."
        if len(clean_err) > 1000:
            clean_err = clean_err[:997] + "..."

        fail_payload = TaskFailurePayload(
            error_code=error_code,
            error_message=clean_err,
            failed_step=failed_step,
            reconciliation_required=bool(reconciliation_ids),
            needs_reconciliation_outbox_ids=reconciliation_ids,
            approval_required=approval_required,
            max_turns_exhausted=max_turns_exhausted,
            cancelled=cancelled,
            recorded_at_utc=now,
        )
        handoff_key = f"task_failure_handoff:{_canonical_sha256({'session_id': session_id, 'task_id': task_id, 'failed_step': failed_step})[:16]}"
        handoff_hash = _canonical_sha256(
            {
                "task_id": task_id,
                "registry_bundle_hash": registry_bundle_hash,
                "failure": fail_payload.model_dump(mode="json"),
            }
        )
        summary_text = f"{target_agent_id} stopped ({error_code}): {clean_err}"
        if len(summary_text) > 1500:
            summary_text = summary_text[:1497] + "..."

        persisted_value = self._scrub(
            {
                "handoff_key": handoff_key,
                "handoff_hash": handoff_hash,
                "handoff_kind": "task_failure_handoff",
                "source_agent_id": target_agent_id,
                "target_recipient": LEAD_AGENT_ID,
                "session_id": session_id,
                "task_id": task_id,
                "task_status": next_task_status,
                "prospect_id": prospect_id,
                "company_id": company_id,
                "product_id": product_id,
                "registry_bundle_hash": registry_bundle_hash,
                "error_code": error_code,
                "error_message": clean_err,
                "failed_step": failed_step,
                "reconciliation_required": bool(reconciliation_ids),
                "needs_reconciliation_outbox_ids": list(reconciliation_ids),
                "approval_required": approval_required,
                "max_turns_exhausted": max_turns_exhausted,
                "cancelled": cancelled,
                "escalation_needed": True,
                "opted_out": False,
                "recommended_next_action": compute_recommended_next_action(fail_payload),
                "summary": summary_text,
                "delivered": False,
                "delivery_status": "persisted_local_pending_lead_review",
                "recorded_at_utc": now,
            }
        )

        self.memory_store.checkpoint_and_stage_outbox(
            task_id=task_id,
            current_step=failed_step,
            status=next_task_status,
            state_updates={
                "last_failure_code": error_code,
                "last_failure_message": clean_err,
                "failure_handoff_key": handoff_key,
                "needs_reconciliation_outbox_ids": list(reconciliation_ids),
            },
            outbox_items=(),
            work_record={
                "work_key": handoff_key,
                "kind": "task_failure_handoff",
                "prospect_id": prospect_id,
                "product_id": product_id,
                "durable": True,
                "value": persisted_value,
            },
            source="supervisor:handoff_failure",
            ts_utc=now,
            secrets=secrets,
        )
        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="supervisor.task_failure_handoff_recorded",
            entity_ref=handoff_key,
            payload=persisted_value,
            source="supervisor:handoff_failure",
            ts_utc=now,
            secrets=secrets,
        )
        rows = self.memory_store.list_work_memory(
            session_id,
            work_key=handoff_key,
            kind="task_failure_handoff",
            include_superseded=False,
            include_forgotten=False,
        )
        entry_id = str(rows[-1]["entry_id"]) if rows else None
        env = self._build_and_validate_envelope(
            specialist_output=fail_payload,
            source_agent_id=target_agent_id,
            handoff_kind="task_failure_handoff",
            handoff_key=handoff_key,
            handoff_hash=handoff_hash,
            session_id=session_id,
            task_id=task_id,
            task_status=next_task_status,
            prospect_id=prospect_id,
            company_id=company_id,
            product_id=product_id,
            registry_bundle_hash=registry_bundle_hash,
            summary=summary_text,
            delivery_status="persisted_local_pending_lead_review",
            acknowledged_by_run_id=None,
            version=1,
            recorded_at_utc=now,
            work_entry_id=entry_id,
            opted_out_override=False,
            escalation_needed_override=True,
        )
        return SpecialistDispatchOutcome(
            task_id=task_id,
            session_id=session_id,
            target_agent_id=target_agent_id,
            executed=True,
            replayed=False,
            skipped_reason=None,
            task_status=next_task_status,
            current_step=failed_step,
            completed=False,
            handoff=env,
            needs_reconciliation_outbox_ids=reconciliation_ids,
            error_code=error_code,
            error_message=clean_err,
            cost_usd=cost_usd,
        )

    async def dispatch_task(
        self,
        *,
        session_id: str,
        task_id: str,
        estimated_cost_per_turn_usd: float = 0.01,
        max_turns: int | None = None,
        allow_draft: bool = False,
        untrusted_payload: Mapping[str, Any] | None = None,
        inbound_event_data: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> SpecialistDispatchOutcome:
        """Execute at most ONE Lead-assigned specialist task and return its validated handoff.

        Never automatically chains into subsequent downstream specialists.
        """
        self._assert_kill_switches_clear(session_id)

        task = self.verify_task_assignment(session_id=session_id, task_id=task_id)
        state = dict(task.get("state") or {})
        target_agent_id: SpecialistAgentId = state["target_agent_id"]
        status = str(task.get("status") or "")
        current_step = str(task.get("current_step") or "")
        prospect_id = str(state["prospect_id"]) if state.get("prospect_id") is not None else None
        company_id = str(state["company_id"]) if state.get("company_id") is not None else None
        product_id = str(state["product_id"]) if state.get("product_id") is not None else None
        recipient_handle = (
            str(state["recipient_handle"]) if state.get("recipient_handle") is not None else None
        )

        # Replay completed or skip terminal/non-pending tasks safely without re-running specialist.
        if status == "completed":
            replayed_env = self._load_completed_task_envelope(
                session_id=session_id,
                task=task,
                target_agent_id=target_agent_id,
            )
            return SpecialistDispatchOutcome(
                task_id=task_id,
                session_id=session_id,
                target_agent_id=target_agent_id,
                executed=False,
                replayed=True,
                skipped_reason="already_completed",
                task_status="completed",
                current_step=current_step,
                completed=True,
                handoff=replayed_env,
                cost_usd=0.0,
            )
        if status in {"cancelled", "failed", "waiting_approval", "in_progress"}:
            return SpecialistDispatchOutcome(
                task_id=task_id,
                session_id=session_id,
                target_agent_id=target_agent_id,
                executed=False,
                replayed=False,
                skipped_reason=f"task_{status}",
                task_status=status,
                current_step=current_step,
                completed=False,
                cost_usd=0.0,
            )
        if status != "pending":
            raise PolicyBlockedError(
                f"Task {task_id!r} cannot start in status {status!r}."
            )

        # Reconciliation gate: halt blind retry if dispatching/needs_reconciliation outbox exists.
        recon_ids = self._find_task_outbox_reconciliation_ids(
            session_id=session_id,
            task_id=task_id,
            prospect_id=prospect_id,
            product_id=product_id,
        )
        if recon_ids:
            raise OutboxReconciliationError(
                f"Cannot dispatch task {task_id!r}: outbox actions require reconciliation first: {list(recon_ids)}."
            )

        # Business, product, opt-out, unsupported-fit, booking & Tier-3 approval prerequisites.
        bundle_hash = self._enforce_specialist_prerequisites(
            session_id=session_id,
            target_agent_id=target_agent_id,
            task_type=str(task.get("task_type") or ""),
            prospect_id=prospect_id,
            company_id=company_id,
            product_id=product_id,
            recipient_handle=recipient_handle,
        )

        runner = self._runner_for_agent(target_agent_id)
        if runner is None:
            raise AgentRuntimeError(
                f"No runner configured on HandoffCoordinator for {target_agent_id!r}."
            )

        # Mark task in_progress via checkpoint without staging unnecessary outbox rows.
        self.memory_store.checkpoint_and_stage_outbox(
            task_id=task_id,
            current_step="specialist_running",
            status="in_progress",
            state_updates={
                "active_runner": target_agent_id,
                "registry_bundle_hash": bundle_hash,
            },
            outbox_items=(),
            source="supervisor:handoff_coordinator",
            ts_utc=self._now_fn(),
            secrets=self._secrets(),
        )

        assert product_id is not None and prospect_id is not None
        eff_allow_draft = True if target_agent_id == "conversation-agent" else bool(allow_draft)
        try:
            if target_agent_id == "conversation-agent":
                raw_run_out = await runner.run_task(
                    session_id=session_id,
                    product_id=product_id,
                    prospect_id=prospect_id,
                    task_id=task_id,
                    allow_draft=eff_allow_draft,
                    inbound_event_data=inbound_event_data,
                    untrusted_payload=untrusted_payload,
                    estimated_cost_per_turn_usd=estimated_cost_per_turn_usd,
                    max_turns=max_turns,
                    auto_handoff=True,
                    run_id=run_id,
                )
            else:
                raw_run_out = await runner.run_task(
                    session_id=session_id,
                    product_id=product_id,
                    prospect_id=prospect_id,
                    task_id=task_id,
                    allow_draft=eff_allow_draft,
                    untrusted_payload=untrusted_payload,
                    estimated_cost_per_turn_usd=estimated_cost_per_turn_usd,
                    max_turns=max_turns,
                    auto_handoff=True,
                    run_id=run_id,
                )
        except asyncio.CancelledError:
            if self._is_any_kill_switch_enabled(session_id):
                raise PolicyBlockedError(
                    f"Specialist {target_agent_id!r} halted by active kill switch."
                )
            return self._record_specialist_failure(
                session_id=session_id,
                task_id=task_id,
                target_agent_id=target_agent_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                registry_bundle_hash=bundle_hash,
                next_task_status="cancelled",
                failed_step="specialist_cancelled",
                error_code="cancelled",
                error_message="Specialist execution was cancelled.",
                cancelled=True,
            )
        except PolicyApprovalRequiredError as exc:
            if self._is_any_kill_switch_enabled(session_id):
                raise PolicyBlockedError(
                    f"Specialist {target_agent_id!r} halted by active kill switch."
                ) from None
            return self._record_specialist_failure(
                session_id=session_id,
                task_id=task_id,
                target_agent_id=target_agent_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                registry_bundle_hash=bundle_hash,
                next_task_status="waiting_approval",
                failed_step="waiting_owner_approval",
                error_code="approval_required",
                error_message=str(exc),
                approval_required=True,
            )
        except OutboxReconciliationError as exc:
            recon_after = self._find_task_outbox_reconciliation_ids(
                session_id=session_id,
                task_id=task_id,
                prospect_id=prospect_id,
                product_id=product_id,
            )
            return self._record_specialist_failure(
                session_id=session_id,
                task_id=task_id,
                target_agent_id=target_agent_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                registry_bundle_hash=bundle_hash,
                next_task_status="failed",
                failed_step="needs_reconciliation",
                error_code="needs_reconciliation",
                error_message=str(exc),
                reconciliation_ids=recon_after,
            )
        except PolicyBlockedError as exc:
            if self._is_any_kill_switch_enabled(session_id):
                raise
            return self._record_specialist_failure(
                session_id=session_id,
                task_id=task_id,
                target_agent_id=target_agent_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                registry_bundle_hash=bundle_hash,
                next_task_status="failed",
                failed_step="specialist_policy_blocked",
                error_code="policy_blocked",
                error_message=str(exc),
            )
        except Exception as exc:
            if self._is_any_kill_switch_enabled(session_id):
                raise PolicyBlockedError(
                    f"Specialist {target_agent_id!r} halted by active kill switch."
                ) from None
            return self._record_specialist_failure(
                session_id=session_id,
                task_id=task_id,
                target_agent_id=target_agent_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                registry_bundle_hash=bundle_hash,
                next_task_status="failed",
                failed_step="specialist_execution_failed",
                error_code="execution_failed",
                error_message=f"{type(exc).__name__}: {exc}",
            )

        expected_run_cls = _RUN_OUTPUT_TYPE_BY_AGENT[target_agent_id]
        if not isinstance(raw_run_out, expected_run_cls):
            raise AgentOutputValidationError(
                f"Runner for {target_agent_id!r} returned {type(raw_run_out).__name__}, "
                f"expected {expected_run_cls.__name__}."
            )
        if raw_run_out.agent_id != target_agent_id or raw_run_out.session_id != session_id:
            raise AgentOutputValidationError(
                f"Specialist output identity mismatch for task {task_id!r}."
            )
        if raw_run_out.task_id is not None and raw_run_out.task_id != task_id:
            raise AgentOutputValidationError(
                f"Specialist output task_id {raw_run_out.task_id!r} != {task_id!r}."
            )

        if not raw_run_out.completed:
            return self._record_specialist_failure(
                session_id=session_id,
                task_id=task_id,
                target_agent_id=target_agent_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                registry_bundle_hash=raw_run_out.registry_bundle_hash,
                next_task_status="failed",
                failed_step="specialist_incomplete_max_turns",
                error_code="max_turns_exhausted",
                error_message=raw_run_out.final_summary
                or f"{target_agent_id} reached max_turns={raw_run_out.turns_executed} without completing.",
                max_turns_exhausted=True,
                cost_usd=float(raw_run_out.total_cost_usd),
            )

        if raw_run_out.handoff is None:
            raise AgentOutputValidationError(
                f"{target_agent_id} finished completed=True without producing a handoff."
            )

        expected_kind: HandoffKind = _SPECIALIST_KIND_MAP[target_agent_id]  # type: ignore[assignment]
        spec_validated = self._specialist_payload_from_raw(
            handoff_kind=expected_kind,
            raw_specialist_payload=raw_run_out.handoff,
        )
        run_bundle_hash = str(raw_run_out.registry_bundle_hash or "").strip()
        if not run_bundle_hash:
            raise AgentOutputValidationError(
                f"{target_agent_id} returned empty registry_bundle_hash."
            )

        handoff_hash = self._compute_specialist_handoff_hash(
            spec=spec_validated,
            handoff_kind=expected_kind,
            registry_bundle_hash=run_bundle_hash,
        )
        handoff_key = str(getattr(spec_validated, "handoff_key"))
        rows = self.memory_store.list_work_memory(
            session_id,
            work_key=handoff_key,
            kind=expected_kind,
            include_superseded=False,
            include_forgotten=False,
        )
        entry_id = str(rows[-1]["entry_id"]) if rows else None

        updated_task = self.memory_store.get_task(task_id)
        final_status = str(updated_task["status"]) if updated_task else "completed"
        final_step = str(updated_task["current_step"]) if updated_task else "handoff_ready_for_lead"

        clean_summary = (
            str(self._scrub(raw_run_out.final_summary)).strip()
            or f"{target_agent_id} completed task {task_id}."
        )
        envelope = self._build_and_validate_envelope(
            specialist_output=spec_validated,
            source_agent_id=target_agent_id,
            handoff_kind=expected_kind,
            handoff_key=handoff_key,
            handoff_hash=handoff_hash,
            session_id=session_id,
            task_id=task_id,
            task_status=final_status,
            prospect_id=getattr(spec_validated, "prospect_id"),
            company_id=getattr(spec_validated, "company_id"),
            product_id=getattr(spec_validated, "product_id"),
            registry_bundle_hash=run_bundle_hash,
            summary=clean_summary,
            delivery_status="persisted_local_pending_lead_review",
            acknowledged_by_run_id=None,
            version=int(rows[-1].get("version") or 1) if rows else 1,
            recorded_at_utc=getattr(spec_validated, "recorded_at_utc"),
            work_entry_id=entry_id,
        )

        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="supervisor.handoff_envelope_validated",
            entity_ref=handoff_key,
            payload=self._scrub(
                {
                    "handoff_key": envelope.handoff_key,
                    "handoff_hash": envelope.handoff_hash,
                    "handoff_kind": envelope.handoff_kind,
                    "source_agent_id": envelope.source_agent_id,
                    "target_agent_id": envelope.target_agent_id,
                    "task_id": envelope.task_id,
                    "registry_bundle_hash": envelope.registry_bundle_hash,
                    "recommended_next_action": envelope.recommended_next_action,
                    "delivery_status": envelope.delivery_status,
                }
            ),
            source="supervisor:handoff_coordinator",
            ts_utc=self._now_fn(),
            secrets=self._secrets(),
        )

        return SpecialistDispatchOutcome(
            task_id=task_id,
            session_id=session_id,
            target_agent_id=target_agent_id,
            executed=True,
            replayed=False,
            skipped_reason=None,
            task_status=final_status,
            current_step=final_step,
            completed=final_status == "completed",
            handoff=envelope,
            needs_reconciliation_outbox_ids=(),
            error_code=None,
            error_message=None,
            cost_usd=float(raw_run_out.total_cost_usd),
        )

    async def dispatch_pending_tasks(
        self,
        *,
        session_id: str,
        max_tasks: int = 10,
        estimated_cost_per_turn_usd: float = 0.01,
        max_turns: int | None = None,
        allow_draft: bool = False,
        untrusted_payload: Mapping[str, Any] | None = None,
        inbound_event_data: Mapping[str, Any] | None = None,
    ) -> list[SpecialistDispatchOutcome]:
        """Dispatch ONLY pending tasks already assigned at call entry (no automatic chaining)."""
        self._assert_kill_switches_clear(session_id)
        if max_tasks < 1:
            raise AgentOutputValidationError("max_tasks must be >= 1.")

        # Snapshot initial pending task IDs so any new tasks dispatched later are NOT chained.
        snapshot_tasks = [
            t
            for t in self.memory_store.list_incomplete_tasks(session_id)
            if t.get("status") == "pending"
        ][:max_tasks]

        outcomes: list[SpecialistDispatchOutcome] = []
        for t in snapshot_tasks:
            outcome = await self.dispatch_task(
                session_id=session_id,
                task_id=str(t["task_id"]),
                estimated_cost_per_turn_usd=estimated_cost_per_turn_usd,
                max_turns=max_turns,
                allow_draft=allow_draft,
                untrusted_payload=untrusted_payload,
                inbound_event_data=inbound_event_data,
            )
            outcomes.append(outcome)
        return outcomes

    def list_pending_handoffs(self, session_id: str) -> list[HandoffEnvelope]:
        """List validated unacknowledged specialist/failure handoffs awaiting Lead review."""
        rows = self.memory_store.list_work_memory(
            session_id,
            include_superseded=False,
            include_forgotten=False,
        )
        envelopes: list[HandoffEnvelope] = []
        for row in rows:
            if str(row.get("kind", "")) not in HANDOFF_WORK_KINDS:
                continue
            val = row.get("value")
            if isinstance(val, Mapping) and val.get("delivery_status") == "acknowledged_by_lead":
                continue
            envelopes.append(self._envelope_from_work_row(row))
        return envelopes

    def acknowledge_handoff(
        self,
        *,
        session_id: str,
        handoff_key: str,
        lead_run_id: str,
        decision_note: str | None = None,
    ) -> HandoffAckResult:
        """Idempotently acknowledge a reviewed handoff via ``replace_memory`` versioning."""
        self._assert_kill_switches_clear(session_id)
        if not lead_run_id or not lead_run_id.strip():
            raise AgentOutputValidationError("lead_run_id is required to acknowledge a handoff.")
        clean_run_id = lead_run_id.strip()

        all_rows = [
            r
            for r in self.memory_store.list_work_memory(
                session_id,
                work_key=handoff_key,
                include_superseded=False,
                include_forgotten=False,
            )
            if str(r.get("kind", "")) in HANDOFF_WORK_KINDS
        ]
        if not all_rows:
            raise MemoryNotFoundError(
                f"Unknown handoff_key {handoff_key!r} for session {session_id!r}."
            )
        row = all_rows[-1]
        val = row.get("value")
        if not isinstance(val, Mapping):
            raise AgentOutputValidationError(
                f"Malformed work_memory value for handoff {handoff_key!r}."
            )

        wkind: HandoffKind = str(row["kind"])  # type: ignore[assignment]
        cur_entry_id = str(row["entry_id"])
        cur_version = int(row.get("version") or 1)
        cur_status = str(val.get("delivery_status") or "persisted_local_pending_lead_review")
        if cur_status == "acknowledged_by_lead":
            prev_ack_run = str(val.get("acknowledged_by_run_id") or "")
            if prev_ack_run != clean_run_id:
                raise AgentOutputValidationError(
                    f"Handoff {handoff_key!r} already acknowledged by run {prev_ack_run!r}, "
                    f"cannot overwrite with {clean_run_id!r}."
                )
            prev_entry_id = str(val.get("acknowledged_from_entry_id") or cur_entry_id)
            return HandoffAckResult(
                handoff_key=handoff_key,
                handoff_kind=wkind,
                previous_entry_id=prev_entry_id,
                new_entry_id=cur_entry_id,
                acknowledged_by_run_id=clean_run_id,
                replayed=True,
                version=max(2, cur_version),
                delivery_status="acknowledged_by_lead",
                acknowledged_at_utc=str(val.get("acknowledged_at_utc") or row["ts_utc"]),
            )

        # Ensure the handoff passes strict schema & safety validation before acknowledgement.
        env = self._envelope_from_work_row(row)
        now = self._now_fn()
        secrets = self._secrets()
        updated_val = dict(val)
        updated_val.update(
            {
                "delivery_status": "acknowledged_by_lead",
                "delivered": True,
                "acknowledged_by_run_id": clean_run_id,
                "acknowledged_at_utc": now,
                "acknowledged_from_entry_id": cur_entry_id,
                "recommended_next_action": env.recommended_next_action,
            }
        )
        if decision_note is not None:
            updated_val["lead_decision_note"] = str(self._scrub(decision_note))

        replaced = self.memory_store.replace_memory(
            "work",
            cur_entry_id,
            updated_val,
            source="supervisor:lead_handoff_review",
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="supervisor.handoff_acknowledged",
            entity_ref=handoff_key,
            payload=self._scrub(
                {
                    "handoff_key": handoff_key,
                    "handoff_kind": wkind,
                    "previous_entry_id": cur_entry_id,
                    "new_entry_id": replaced["entry_id"],
                    "acknowledged_by_run_id": clean_run_id,
                    "version": replaced["version"],
                }
            ),
            source="supervisor:lead_handoff_review",
            ts_utc=now,
            secrets=secrets,
        )
        return HandoffAckResult(
            handoff_key=handoff_key,
            handoff_kind=wkind,
            previous_entry_id=cur_entry_id,
            new_entry_id=str(replaced["entry_id"]),
            acknowledged_by_run_id=clean_run_id,
            replayed=False,
            version=int(replaced["version"]),
            delivery_status="acknowledged_by_lead",
            acknowledged_at_utc=now,
        )

    async def run_coordination_cycle(
        self,
        *,
        session_id: str,
        objective: str = "Review pipeline and pending handoffs; dispatch next single specialist stage if warranted.",
        product_id: str | None = None,
        prospect_id: str | None = None,
        allow_draft: bool = True,
        run_lead_plan: bool = True,
        dispatch_assigned_specialists: bool = True,
        run_lead_review: bool = True,
        acknowledge_reviewed_handoffs: bool = True,
        max_specialists: int = 10,
        estimated_cost_per_turn_usd: float = 0.01,
    ) -> PipelineCycleOutput:
        """Execute ONE bounded Lead <-> Specialist coordination cycle (no multi-stage chaining)."""
        cycle_id = f"cycle-{uuid.uuid4().hex[:12]}"
        bundle = self.business_config.get_active_bundle()
        bundle_hash = bundle.version_info.bundle_hash

        if self._is_any_kill_switch_enabled(session_id):
            return PipelineCycleOutput(
                session_id=session_id,
                cycle_id=cycle_id,
                registry_bundle_hash=bundle_hash,
                halted_by_kill_switch=True,
                completed_at_utc=self._now_fn(),
            )

        # Surface any interrupted/needs_reconciliation outbox actions without blind retry.
        all_outbox = self.memory_store.list_outbox_actions(session_id)
        if any(ob.get("status") == "dispatching" for ob in all_outbox):
            if self.approval_manager is not None:
                self.approval_manager.reconcile_after_restart(session_id)
            else:
                self.memory_store.recover_after_restart(
                    session_id,
                    source="supervisor:handoff_recovery",
                    ts_utc=self._now_fn(),
                )
            all_outbox = self.memory_store.list_outbox_actions(session_id)
        recon_outbox_ids = tuple(
            str(ob["outbox_id"])
            for ob in all_outbox
            if ob.get("status") == "needs_reconciliation"
        )

        total_cost = Decimal("0")
        lead_plan_out: LeadAgentRunOutput | None = None
        if run_lead_plan:
            if self.lead_runner is None:
                raise AgentRuntimeError("lead_runner is required when run_lead_plan=True.")
            lead_plan_out = await self.lead_runner.run_session(
                session_id=session_id,
                objective=objective,
                product_id=product_id,
                prospect_id=prospect_id,
                allow_draft=allow_draft,
                estimated_cost_per_turn_usd=estimated_cost_per_turn_usd,
                trigger="handoff_cycle_plan",
            )
            total_cost += Decimal(str(lead_plan_out.total_cost_usd))

        dispatched_outcomes: list[SpecialistDispatchOutcome] = []
        if dispatch_assigned_specialists:
            snapshot_pending = [
                t
                for t in self.memory_store.list_incomplete_tasks(session_id)
                if t.get("status") == "pending"
            ][:max_specialists]
            for t in snapshot_pending:
                if self._is_any_kill_switch_enabled(session_id):
                    return PipelineCycleOutput(
                        session_id=session_id,
                        cycle_id=cycle_id,
                        registry_bundle_hash=bundle_hash,
                        lead_plan_run=lead_plan_out,
                        dispatched_specialists=tuple(dispatched_outcomes),
                        pending_handoffs=tuple(self.list_pending_handoffs(session_id)),
                        halted_by_kill_switch=True,
                        reconciliation_required_outbox_ids=recon_outbox_ids,
                        total_cycle_cost_usd=float(total_cost),
                        completed_at_utc=self._now_fn(),
                    )
                t_id = str(t["task_id"])
                state = dict(t.get("state") or {})
                target_agent_id = state.get("target_agent_id")
                try:
                    outcome = await self.dispatch_task(
                        session_id=session_id,
                        task_id=t_id,
                        estimated_cost_per_turn_usd=estimated_cost_per_turn_usd,
                    )
                except OutboxReconciliationError:
                    recon_after = self._find_task_outbox_reconciliation_ids(
                        session_id=session_id,
                        task_id=t_id,
                        prospect_id=state.get("prospect_id"),
                        product_id=state.get("product_id"),
                    )
                    recon_outbox_ids = tuple(sorted(set(recon_outbox_ids) | set(recon_after)))
                    outcome = SpecialistDispatchOutcome(
                        task_id=t_id,
                        session_id=session_id,
                        target_agent_id=target_agent_id,
                        executed=False,
                        replayed=False,
                        skipped_reason="needs_reconciliation",
                        task_status=str(t.get("status") or "pending"),
                        current_step=str(t.get("current_step") or "assigned_pending_specialist"),
                        completed=False,
                        needs_reconciliation_outbox_ids=recon_after,
                        error_code="needs_reconciliation",
                        error_message="Blocked on outbox reconciliation.",
                    )
                dispatched_outcomes.append(outcome)
                total_cost += Decimal(str(outcome.cost_usd))

        pre_review_pending = self.list_pending_handoffs(session_id)
        lead_review_out: LeadAgentRunOutput | None = None
        acked_results: list[HandoffAckResult] = []
        if run_lead_review and pre_review_pending:
            if self.lead_runner is None:
                raise AgentRuntimeError("lead_runner is required when run_lead_review=True.")
            if self._is_any_kill_switch_enabled(session_id):
                return PipelineCycleOutput(
                    session_id=session_id,
                    cycle_id=cycle_id,
                    registry_bundle_hash=bundle_hash,
                    lead_plan_run=lead_plan_out,
                    dispatched_specialists=tuple(dispatched_outcomes),
                    pending_handoffs=tuple(pre_review_pending),
                    halted_by_kill_switch=True,
                    reconciliation_required_outbox_ids=recon_outbox_ids,
                    total_cycle_cost_usd=float(total_cost),
                    completed_at_utc=self._now_fn(),
                )
            lead_review_out = await self.lead_runner.run_session(
                session_id=session_id,
                objective="Review completed specialist handoffs and decide next single action.",
                product_id=product_id,
                prospect_id=prospect_id,
                allow_draft=allow_draft,
                estimated_cost_per_turn_usd=estimated_cost_per_turn_usd,
                trigger="handoff_cycle_review",
            )
            total_cost += Decimal(str(lead_review_out.total_cost_usd))

            # Acknowledge ONLY handoffs that existed before Lead review completed cleanly.
            if acknowledge_reviewed_handoffs and lead_review_out.completed:
                for env in pre_review_pending:
                    acked = self.acknowledge_handoff(
                        session_id=session_id,
                        handoff_key=env.handoff_key,
                        lead_run_id=lead_review_out.run_id,
                    )
                    acked_results.append(acked)

        remaining_pending = self.list_pending_handoffs(session_id)
        return PipelineCycleOutput(
            session_id=session_id,
            cycle_id=cycle_id,
            registry_bundle_hash=bundle_hash,
            lead_plan_run=lead_plan_out,
            dispatched_specialists=tuple(dispatched_outcomes),
            pending_handoffs=tuple(remaining_pending),
            acknowledged_handoffs=tuple(acked_results),
            lead_review_run=lead_review_out,
            halted_by_kill_switch=False,
            reconciliation_required_outbox_ids=recon_outbox_ids,
            total_cycle_cost_usd=float(total_cost),
            completed_at_utc=self._now_fn(),
        )


__all__ = [
    "HandoffAckResult",
    "HandoffCoordinator",
    "HandoffEnvelope",
    "HandoffKind",
    "HandoffRouteRecommendation",
    "PipelineCycleOutput",
    "SpecialistAgentId",
    "SpecialistDispatchOutcome",
    "SpecialistValidatedPayload",
    "TaskFailurePayload",
    "compute_recommended_next_action",
]
