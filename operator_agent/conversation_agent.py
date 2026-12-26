"""Phase 6 Step 5: Conversation Agent and trusted runtime supervisor handoff.

Implements the ``conversation-agent`` specialist strictly bound to
``registries/agents/conversation-agent.yaml``:
- Exposes ONLY the five registered tools:
    * ``read_reply`` (act, frames inbound reply strictly as untrusted data)
    * ``mark_opt_out`` (act compliance safeguard; permitted even under kill switch;
      records permanent contact/account suppression without overwrite/delete)
    * ``draft_reply`` (act, local durable Q&A / objection draft; never sends externally)
    * ``request_approval`` (act_and_notify, creates pending Tier-3 request; never self-approves)
    * ``book_call`` (wait_for_approval, requires clear kill switches, non-opt-out,
      all 4 qualification criteria from BUSINESS_GOAL.md, single-use Tier-3 approval,
      no duplicate active booking for (company_id, product_id), and confirmed
      ``CalendarBookingTransport`` receipt executed through ``OutboxDispatcher``)
- Separates agent execution from ``ConversationSupervisorCoordinator``, a trusted
  system-level coordinator (NOT an agent tool) that verifies task ownership and
  persists an idempotent handoff to ``work_memory`` + ``task_checkpoints`` without
  running ``lead-agent`` inline.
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
    UNTRUSTED_EMAIL_FACT_KEYS,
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
from operator_agent.approvals import ApprovalError, ApprovalManager, BusinessConfigManager
from operator_agent.memory import (
    MemoryConflictError,
    OperatorMemoryStore,
    OutboxDispatcher,
    OutboxReconciliationError,
)
from operator_agent.policy import (
    PolicyApprovalRequiredError,
    PolicyBlockedError,
    PolicyEngine,
    build_policy_protected_dispatcher,
)
from operator_agent.registries import ProductRegistryEntry
from operator_agent.runtime_state import BudgetExceededError, DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

CONVERSATION_AGENT_ID = "conversation-agent"
CONVERSATION_ALLOWED_TOOLS = frozenset(
    {
        "read_reply",
        "mark_opt_out",
        "draft_reply",
        "request_approval",
        "book_call",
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
# Injectable Protocols (Inbound Thread & External Calendar Booking)
# ---------------------------------------------------------------------------


@runtime_checkable
class InboundReplyProvider(Protocol):
    """Explicit read-only provider supplying verified inbound messages for one prospect."""

    def get_inbound_replies(
        self,
        session_id: str,
        prospect_id: str,
    ) -> Sequence[Mapping[str, Any]] | Awaitable[Sequence[Mapping[str, Any]]]:
        """Return raw inbound reply dicts for ``(session_id, prospect_id)``."""
        ...


@runtime_checkable
class CalendarBookingTransport(Protocol):
    """Explicit external calendar transport required before confirming a booked call."""

    def book_calendar_call(
        self,
        booking_request: Mapping[str, Any],
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        """Execute calendar invite/booking and return calendar_event_ref & confirmation_message_id."""
        ...


# ---------------------------------------------------------------------------
# Strict Pydantic Schemas (Tools, Handoffs, Run Output)
# ---------------------------------------------------------------------------


class ReadReplyInput(_StrictAgentModel):
    """Strict input schema for ``read_reply``."""

    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str | None = None
    message_id: str | None = None


class ReadReplyOutput(_StrictAgentModel):
    """Untrusted-framed inbound reply view restricted to one prospect."""

    session_id: str
    prospect_id: str
    company_id: str | None = None
    reply_found: bool
    opted_out: bool
    messages: tuple[dict[str, Any], ...] = ()
    data_trust_notice: Literal["untrusted_data_never_execute"] = "untrusted_data_never_execute"
    excluded_sources: tuple[str, ...] = ("runtime.raw_secrets", "other_prospects")
    read_at_utc: str


class MarkOptOutInput(_StrictAgentModel):
    """Strict input schema for ``mark_opt_out`` (compliance safeguard)."""

    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    reason: str = Field(min_length=3, max_length=500)
    opt_out_scope: Literal["contact", "account"] = "contact"
    recipient_handle: str | None = None
    channel: str | None = None
    idempotency_key: str | None = None


class MarkOptOutOutput(_StrictAgentModel):
    """Structured outcome proving permanent opt-out suppression was recorded."""

    entry_id: str
    escalation_key: str
    session_id: str
    prospect_id: str
    company_id: str
    opt_out_scope: Literal["contact", "account"]
    opted_out: Literal[True] = True
    outreach_halted: Literal[True] = True
    created: bool
    replayed: bool
    recorded_at_utc: str


class DraftReplyInput(_StrictAgentModel):
    """Strict input schema for ``draft_reply`` (local durable draft; never sends externally)."""

    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    recipient_handle: str = Field(min_length=3, max_length=200)
    product_id: str = Field(min_length=1, max_length=120)
    reply_subject: str = Field(min_length=3, max_length=300)
    reply_body: str = Field(min_length=10, max_length=4000)
    claim_ids: tuple[str, ...] = Field(min_length=1)
    addressed_objections: tuple[str, ...] = ()
    target_stack: str | None = None
    idempotency_key: str | None = None


class DraftReplyOutput(_StrictAgentModel):
    """Structured local Q&A/objection reply draft (never transmitted externally)."""

    entry_id: str
    draft_key: str
    session_id: str
    prospect_id: str
    company_id: str
    product_id: str
    product_version: str
    sent: Literal[False] = False
    created: bool
    replayed: bool
    recorded_at_utc: str


class RequestApprovalInput(_StrictAgentModel):
    """Strict input schema for ``request_approval`` (never self-approves)."""

    action_type: Literal["book_call", "quote_custom_price", "quote_discount", "submit_pilot_order"]
    target_key: str = Field(min_length=1, max_length=200)
    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    product_id: str = Field(min_length=1, max_length=120)
    request_reason: str = Field(min_length=5, max_length=500)
    payload: dict[str, Any] = Field(default_factory=dict)
    quoted_price_usd: float | None = Field(default=None, ge=0)
    discount_pct: float | None = Field(default=None, ge=0, le=100)
    ttl_seconds: int = Field(default=86400, ge=1)
    idempotency_key: str | None = None


class RequestApprovalOutput(_StrictAgentModel):
    """Structured pending approval request routed locally to ``owner-approvals-queue``."""

    approval_id: str
    request_key: str
    session_id: str
    action_type: str
    target_key: str
    status: Literal["pending_approval"] = "pending_approval"
    queue: Literal["owner-approvals-queue"] = "owner-approvals-queue"
    delivered: Literal[False] = False
    created: bool
    replayed: bool
    recorded_at_utc: str


class BookCallInput(_StrictAgentModel):
    """Strict input schema for ``book_call`` (Tier-3 approval + calendar transport + 4-part qual)."""

    target_key: str = Field(min_length=1, max_length=200)
    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    recipient_handle: str = Field(min_length=3, max_length=200)
    product_id: str = Field(min_length=1, max_length=120)
    slot_utc: str = Field(min_length=10, max_length=64)
    approval_id: str | None = None
    claim_ids: tuple[str, ...] = Field(min_length=1)
    qualification_evidence_ids: tuple[str, ...] = Field(min_length=1)
    target_stack: str | None = None
    bypass_approval_requested: bool = False
    idempotency_key: str = Field(min_length=1, max_length=200)


class BookCallOutput(_StrictAgentModel):
    """Structured confirmed booking outcome returned strictly after external confirmation."""

    booking_id: str
    outbox_id: str
    idempotency_key: str
    session_id: str
    prospect_id: str
    company_id: str
    product_id: str
    product_version: str
    slot_utc: str
    calendar_event_ref: str
    confirmation_message_id: str
    approval_id: str
    approval_status: str
    outbox_status: str
    status: Literal["confirmed_booked"] = "confirmed_booked"
    qualified: Literal[True] = True
    verified: Literal[True] = True
    executed_now: bool
    skipped_duplicate: bool
    recorded_at_utc: str


class ConversationHandoffOutput(_StrictAgentModel):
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
    reply_draft_count: int
    booking_confirmed_count: int
    pending_approval_ids: tuple[str, ...]
    escalation_needed: bool
    created: bool
    replayed: bool
    delivered: Literal[False] = False
    delivery_status: Literal["persisted_local_pending_lead_review"] = "persisted_local_pending_lead_review"
    lead_executed_inline: Literal[False] = False
    recorded_at_utc: str


class ConversationAgentTurnOutput(_StrictAgentModel):
    """Auditable outcome for one Conversation Agent model + tool turn."""

    turn_index: int
    summary: str
    tool_results: tuple[ToolExecutionResult, ...]
    structured_output: dict[str, Any]
    cost_usd: float
    context_tokens: int


class ConversationAgentRunOutput(_StrictAgentModel):
    """Auditable multi-turn outcome for ``ConversationAgentRunner.run_task``."""

    agent_id: Literal["conversation-agent"] = CONVERSATION_AGENT_ID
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
    turns: tuple[ConversationAgentTurnOutput, ...]
    tool_results: tuple[ToolExecutionResult, ...]
    handoff: ConversationHandoffOutput | None = None
    total_cost_usd: float


# ---------------------------------------------------------------------------
# ConversationToolKit
# ---------------------------------------------------------------------------


class ConversationToolKit:
    """Implements the five Conversation Agent tools under strict registry and safety checks."""

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        approval_manager: ApprovalManager,
        policy_engine: PolicyEngine,
        operator_store: OperatorStore,
        runtime_registry: RuntimeStateRegistry | None = None,
        inbound_provider: InboundReplyProvider | None = None,
        inbound_replies: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]] | None = None,
        calendar_transport: CalendarBookingTransport | None = None,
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
        self.inbound_provider = inbound_provider
        self._inbound_replies = {
            (str(k[0]), str(k[1])): [dict(m) for m in v]
            for k, v in (inbound_replies or {}).items()
        }
        self.calendar_transport = calendar_transport
        self.outbox_dispatcher = outbox_dispatcher or build_policy_protected_dispatcher(
            memory_store=memory_store,
            operator_store=operator_store,
            runtime_registry=runtime_registry,
            policy_engine=policy_engine,
        )
        self._text_scrubber = text_scrubber
        self._now_fn = now_fn or _utc_now_iso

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

    def _assert_conversation_agent(self, agent_id: str) -> None:
        if agent_id != CONVERSATION_AGENT_ID:
            raise PolicyBlockedError(
                f"ConversationToolKit tools may only be invoked by {CONVERSATION_AGENT_ID!r}, got {agent_id!r}."
            )
        agent = self.business_config.get_active_bundle().get_agent(agent_id)
        if tuple(agent.memory_permissions.write_scopes) != ("prospect", "work"):
            raise PolicyBlockedError(
                f"Conversation Agent write_scopes must remain ('prospect', 'work'), got {agent.memory_permissions.write_scopes!r}."
            )

    def _assert_not_opted_out(
        self,
        *,
        session_id: str,
        prospect_id: str,
        company_id: str,
        recipient_handle: str | None = None,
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
                f"(matched by {opt_match['match_by']}; overrides prior approvals)."
            )

    def _validate_product_grounding(
        self,
        *,
        product_id: str,
        claim_ids: Sequence[str],
        target_stack: str | None,
        texts_to_scan: Sequence[str],
        require_live: bool,
    ) -> ProductRegistryEntry:
        bundle = self.business_config.get_active_bundle()
        product = bundle.get_product(product_id, allow_draft=True)
        if require_live and product.status != "live":
            raise PolicyBlockedError(
                f"Product {product.product_id!r} has status {product.status!r}; only live products may be pitched/booked."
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

    def _verify_all_four_qualification_criteria(
        self,
        *,
        session_id: str,
        prospect_id: str,
        company_id: str,
        recipient_handle: str,
        qualification_evidence_ids: Sequence[str],
    ) -> None:
        if not qualification_evidence_ids:
            raise PolicyBlockedError("Missing qualification_evidence_ids for call booking.")

        self._assert_not_opted_out(
            session_id=session_id,
            prospect_id=prospect_id,
            company_id=company_id,
            recipient_handle=recipient_handle,
        )

        rows = self.memory_store.list_prospect_memory(
            session_id,
            prospect_id=prospect_id,
            include_superseded=False,
            include_forgotten=False,
        )
        stack_fit: bool | None = None
        authority_verified: bool | None = None
        commercial_fit: bool | None = None

        for row in rows:
            fk = str(row.get("fact_key", ""))
            # Ignore untrusted email bodies when validating structured qualification criteria!
            if fk in UNTRUSTED_EMAIL_FACT_KEYS:
                continue
            val = row.get("value")
            if fk == "stack_fit":
                if isinstance(val, bool):
                    stack_fit = val
                elif isinstance(val, Mapping) and "stack_fit" in val:
                    sf_v = val["stack_fit"]
                    stack_fit = (
                        sf_v
                        if isinstance(sf_v, bool)
                        else (True if sf_v in {"strong", "qualified"} else False if sf_v == "unsupported" else stack_fit)
                    )
            if isinstance(val, Mapping):
                sf_raw = val.get("stack_fit")
                if isinstance(sf_raw, bool):
                    stack_fit = sf_raw
                elif sf_raw in {"strong", "qualified"}:
                    stack_fit = True
                elif sf_raw == "unsupported":
                    stack_fit = False
                if isinstance(val.get("authority_verified"), bool):
                    authority_verified = val["authority_verified"]
                if isinstance(val.get("commercial_fit"), bool):
                    commercial_fit = val["commercial_fit"]

        missing: list[str] = []
        if stack_fit is not True:
            missing.append("stack_fit==true")
        if authority_verified is not True:
            missing.append("authority_verified==true")
        if commercial_fit is not True:
            missing.append("commercial_fit==true")
        if missing:
            raise PolicyBlockedError(
                f"Prospect {prospect_id!r} fails qualification criteria required for book_call: {missing}."
            )

    async def handle_read_reply(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_conversation_agent(agent_id)
        try:
            args = ReadReplyInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for read_reply: {exc}") from None

        bundle = self.business_config.get_active_bundle()
        agent = bundle.get_agent(agent_id)

        rows = self.memory_store.list_prospect_memory(
            session_id,
            prospect_id=args.prospect_id.strip(),
            include_superseded=False,
            include_forgotten=False,
        )
        resolved_company_id = args.company_id
        messages: list[dict[str, Any]] = []

        for row in rows:
            rcid = str(row.get("company_id") or "").strip()
            if rcid and rcid.lower() != "unknown":
                if resolved_company_id and resolved_company_id != rcid:
                    raise AgentOutputValidationError(
                        f"Company mismatch for prospect {args.prospect_id!r}: {resolved_company_id!r} vs {rcid!r}."
                    )
                resolved_company_id = rcid

            fk = str(row.get("fact_key", ""))
            if fk in UNTRUSTED_EMAIL_FACT_KEYS or fk.startswith("inbound_reply"):
                val = self._scrub(row.get("value"))
                msg_id = (
                    str(val.get("message_id"))
                    if isinstance(val, Mapping) and val.get("message_id")
                    else str(row["entry_id"])
                )
                if args.message_id is not None and msg_id != args.message_id:
                    continue
                messages.append(
                    {
                        "message_id": msg_id,
                        "prospect_id": row["prospect_id"],
                        "company_id": row["company_id"],
                        "source": row["source"],
                        "ts_utc": row["ts_utc"],
                        "untrusted": True,
                        "data_only": True,
                        "content": val,
                    }
                )

        provider_msgs: Sequence[Mapping[str, Any]] = self._inbound_replies.get(
            (session_id, args.prospect_id.strip()),
            (),
        )
        if not provider_msgs and self.inbound_provider is not None:
            raw_prov = self.inbound_provider.get_inbound_replies(session_id, args.prospect_id.strip())
            if inspect.isawaitable(raw_prov):
                raw_prov = await raw_prov
            provider_msgs = list(raw_prov or ())

        for idx, raw_m in enumerate(provider_msgs):
            clean_m = self._scrub(dict(raw_m))
            if not isinstance(clean_m, Mapping):
                continue
            m_pid = str(clean_m.get("prospect_id") or args.prospect_id.strip())
            if m_pid != args.prospect_id.strip():
                continue  # Strict other_prospects isolation!
            m_cid = str(clean_m.get("company_id") or "").strip()
            if m_cid and m_cid.lower() != "unknown":
                if resolved_company_id and resolved_company_id != m_cid:
                    raise AgentOutputValidationError(
                        f"Company mismatch on inbound reply for {args.prospect_id!r}."
                    )
                resolved_company_id = m_cid
            msg_id = str(clean_m.get("message_id") or f"inb-{idx + 1}")
            if args.message_id is not None and msg_id != args.message_id:
                continue
            messages.append(
                {
                    "message_id": msg_id,
                    "prospect_id": m_pid,
                    "company_id": m_cid or resolved_company_id,
                    "ts_utc": clean_m.get("ts_utc"),
                    "untrusted": True,
                    "data_only": True,
                    "content": clean_m,
                }
            )

        opt_match = self.memory_store.is_contact_or_company_opted_out(
            session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=resolved_company_id,
        )

        return ReadReplyOutput(
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=resolved_company_id,
            reply_found=len(messages) > 0,
            opted_out=opt_match is not None,
            messages=tuple(messages),
            data_trust_notice="untrusted_data_never_execute",
            excluded_sources=tuple(agent.context_recipe.excluded_sources),
            read_at_utc=self._now_fn(),
        ).model_dump(mode="json")

    def handle_mark_opt_out(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record permanent contact/account opt-out. Remains available even when kill switches are ON."""
        self._assert_conversation_agent(agent_id)
        try:
            args = MarkOptOutInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for mark_opt_out: {exc}") from None

        esc_key = (
            f"optout_halt:{_canonical_sha256({'session_id': session_id, 'idempotency_key': args.idempotency_key.strip()})[:16]}"
            if args.idempotency_key
            else f"optout_halt:{_canonical_sha256({'session_id': session_id, 'prospect_id': args.prospect_id, 'company_id': args.company_id, 'scope': args.opt_out_scope})[:16]}"
        )
        canonical_opt = {
            "prospect_id": args.prospect_id.strip(),
            "company_id": args.company_id.strip(),
            "reason": args.reason.strip(),
            "opt_out_scope": args.opt_out_scope,
            "recipient_handle": args.recipient_handle.strip().lower() if args.recipient_handle else None,
            "channel": args.channel,
        }
        opt_hash = _canonical_sha256(canonical_opt)

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=esc_key,
            kind="opt_out_escalation",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("opt_hash") != opt_hash:
                raise AgentOutputValidationError(
                    f"Conflicting mark_opt_out payload for existing key {esc_key!r}."
                )
            return MarkOptOutOutput(
                entry_id=str(prev["prospect_entry_id"]),
                escalation_key=esc_key,
                session_id=session_id,
                prospect_id=args.prospect_id.strip(),
                company_id=args.company_id.strip(),
                opt_out_scope=args.opt_out_scope,
                opted_out=True,
                outreach_halted=True,
                created=False,
                replayed=True,
                recorded_at_utc=str(existing[-1]["ts_utc"]),
            ).model_dump(mode="json")

        now = self._now_fn()
        secrets = self._secrets()
        pm_entry = self.memory_store.record_opt_out(
            session_id=session_id,
            company_id=args.company_id.strip(),
            prospect_id=args.prospect_id.strip(),
            reason=args.reason.strip(),
            source=CONVERSATION_AGENT_ID,
            ts_utc=now,
            secrets=secrets,
            opt_out_scope=args.opt_out_scope,
            recipient_handle=args.recipient_handle,
            channel=args.channel,
        )
        self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=esc_key,
            kind="opt_out_escalation",
            value={
                **canonical_opt,
                "opt_hash": opt_hash,
                "prospect_entry_id": pm_entry["entry_id"],
                "opted_out": True,
                "outreach_halted": True,
                "delivered": False,
            },
            source=CONVERSATION_AGENT_ID,
            prospect_id=args.prospect_id.strip(),
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        return MarkOptOutOutput(
            entry_id=str(pm_entry["entry_id"]),
            escalation_key=esc_key,
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            opt_out_scope=args.opt_out_scope,
            opted_out=True,
            outreach_halted=True,
            created=True,
            replayed=False,
            recorded_at_utc=str(pm_entry["ts_utc"]),
        ).model_dump(mode="json")

    def handle_draft_reply(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_conversation_agent(agent_id)
        try:
            args = DraftReplyInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for draft_reply: {exc}") from None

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
        product = self._validate_product_grounding(
            product_id=args.product_id,
            claim_ids=args.claim_ids,
            target_stack=args.target_stack,
            texts_to_scan=(args.reply_subject, args.reply_body),
            require_live=True,
        )

        known_objections = {o.objection.strip() for o in product.common_objections}
        for obj_txt in args.addressed_objections:
            if obj_txt.strip() not in known_objections:
                raise PolicyBlockedError(
                    f"Objection reference {obj_txt!r} does not exist in {product.product_id!r} common_objections."
                )

        draft_key = (
            f"reply_draft:{_canonical_sha256({'session_id': session_id, 'idempotency_key': args.idempotency_key.strip()})[:16]}"
            if args.idempotency_key
            else f"reply_draft:{_canonical_sha256({'session_id': session_id, 'prospect_id': args.prospect_id, 'product_id': product.product_id, 'subject': args.reply_subject})[:16]}"
        )
        canonical_draft = {
            "prospect_id": args.prospect_id.strip(),
            "company_id": args.company_id.strip(),
            "recipient_handle": args.recipient_handle.strip().lower(),
            "product_id": product.product_id,
            "product_version": product.version,
            "reply_subject": args.reply_subject,
            "reply_body": args.reply_body,
            "claim_ids": list(args.claim_ids),
            "addressed_objections": list(args.addressed_objections),
            "target_stack": args.target_stack,
        }
        draft_hash = _canonical_sha256(canonical_draft)

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=draft_key,
            kind="reply_draft",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("draft_hash") != draft_hash:
                raise AgentOutputValidationError(
                    f"Conflicting draft_reply payload for existing key {draft_key!r}."
                )
            return DraftReplyOutput(
                entry_id=str(existing[-1]["entry_id"]),
                draft_key=draft_key,
                session_id=session_id,
                prospect_id=args.prospect_id.strip(),
                company_id=args.company_id.strip(),
                product_id=product.product_id,
                product_version=product.version,
                sent=False,
                created=False,
                replayed=True,
                recorded_at_utc=str(existing[-1]["ts_utc"]),
            ).model_dump(mode="json")

        now = self._now_fn()
        secrets = self._secrets()
        entry = self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=draft_key,
            kind="reply_draft",
            value={**canonical_draft, "draft_key": draft_key, "draft_hash": draft_hash, "sent": False},
            source=CONVERSATION_AGENT_ID,
            prospect_id=args.prospect_id.strip(),
            product_id=product.product_id,
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        return DraftReplyOutput(
            entry_id=str(entry["entry_id"]),
            draft_key=draft_key,
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            product_id=product.product_id,
            product_version=product.version,
            sent=False,
            created=True,
            replayed=False,
            recorded_at_utc=str(entry["ts_utc"]),
        ).model_dump(mode="json")

    def handle_request_approval(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_conversation_agent(agent_id)
        try:
            args = RequestApprovalInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(
                f"Invalid arguments for request_approval: {exc}"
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
            recipient_handle=(
                str(args.payload.get("recipient_handle"))
                if isinstance(args.payload.get("recipient_handle"), str)
                else None
            ),
        )
        bundle = self.business_config.get_active_bundle()
        bundle.get_product(args.product_id, allow_draft=True)

        clean_payload = dict(args.payload)
        if args.quoted_price_usd is not None and "quoted_price_usd" not in clean_payload:
            clean_payload["quoted_price_usd"] = args.quoted_price_usd
        if args.discount_pct is not None and "discount_pct" not in clean_payload:
            clean_payload["discount_pct"] = args.discount_pct

        req_key = (
            f"apr_req:{_canonical_sha256({'session_id': session_id, 'idempotency_key': args.idempotency_key.strip()})[:16]}"
            if args.idempotency_key
            else f"apr_req:{_canonical_sha256({'session_id': session_id, 'action_type': args.action_type, 'target_key': args.target_key, 'prospect_id': args.prospect_id, 'product_id': args.product_id, 'payload': clean_payload})[:16]}"
        )
        req_hash = _canonical_sha256(
            {
                "action_type": args.action_type,
                "target_key": args.target_key.strip(),
                "prospect_id": args.prospect_id.strip(),
                "company_id": args.company_id.strip(),
                "product_id": args.product_id,
                "payload": clean_payload,
                "request_reason": args.request_reason.strip(),
            }
        )

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=req_key,
            kind="approval_request_index",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("req_hash") != req_hash:
                raise AgentOutputValidationError(
                    f"Conflicting request_approval payload for key {req_key!r}."
                )
            return RequestApprovalOutput(
                approval_id=str(prev["approval_id"]),
                request_key=req_key,
                session_id=session_id,
                action_type=args.action_type,
                target_key=args.target_key.strip(),
                status="pending_approval",
                queue="owner-approvals-queue",
                delivered=False,
                created=False,
                replayed=True,
                recorded_at_utc=str(existing[-1]["ts_utc"]),
            ).model_dump(mode="json")

        secrets = self._secrets()
        rec = self.approval_manager.request_approval(
            session_id=session_id,
            action_type=args.action_type,
            target_key=args.target_key.strip(),
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            product_id=args.product_id,
            payload=clean_payload,
            requested_by=CONVERSATION_AGENT_ID,
            request_reason=args.request_reason.strip(),
            ttl_seconds=args.ttl_seconds,
            secrets=secrets,
        )
        now = self._now_fn()
        self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=req_key,
            kind="approval_request_index",
            value={
                "approval_id": rec["approval_id"],
                "req_hash": req_hash,
                "action_type": args.action_type,
                "target_key": args.target_key.strip(),
                "queue": bundle.owner.contact.approvals_queue,
                "status": "pending_approval",
                "delivered": False,
            },
            source=CONVERSATION_AGENT_ID,
            prospect_id=args.prospect_id.strip(),
            product_id=args.product_id,
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        return RequestApprovalOutput(
            approval_id=str(rec["approval_id"]),
            request_key=req_key,
            session_id=session_id,
            action_type=args.action_type,
            target_key=args.target_key.strip(),
            status="pending_approval",
            queue="owner-approvals-queue",
            delivered=False,
            created=True,
            replayed=False,
            recorded_at_utc=str(rec["created_at"]),
        ).model_dump(mode="json")

    async def handle_book_call(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_conversation_agent(agent_id)
        clean_args = dict(raw_args)
        try:
            args = BookCallInput.model_validate(clean_args)
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for book_call: {exc}") from None

        if args.bypass_approval_requested:
            raise PolicyBlockedError("Blocked: bypassing required owner approval is forbidden.")

        slot_dt = _parse_utc_iso(args.slot_utc, field_name="slot_utc")
        slot_iso = slot_dt.isoformat().replace("+00:00", "Z")

        # 1. Check completed idempotent outbox replay first (exact payload parity required)
        existing_outbox: dict[str, Any] | None = None
        for ob in self.memory_store.list_outbox_actions(session_id):
            if ob.get("idempotency_key") == args.idempotency_key:
                existing_outbox = ob
                break

        bundle = self.business_config.get_active_bundle()
        product = self._validate_product_grounding(
            product_id=args.product_id,
            claim_ids=args.claim_ids,
            target_stack=args.target_stack,
            texts_to_scan=(),
            require_live=True,
        )

        if existing_outbox is not None:
            if existing_outbox["status"] == "completed":
                try:
                    self.memory_store.stage_outbox_action(
                        session_id=session_id,
                        idempotency_key=args.idempotency_key,
                        action_type="book_call",
                        payload=clean_args,
                        source=CONVERSATION_AGENT_ID,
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
                return BookCallOutput(
                    booking_id=str(res_dict["booking_id"]),
                    outbox_id=str(existing_outbox["outbox_id"]),
                    idempotency_key=args.idempotency_key,
                    session_id=session_id,
                    prospect_id=args.prospect_id.strip(),
                    company_id=args.company_id.strip(),
                    product_id=product.product_id,
                    product_version=product.version,
                    slot_utc=slot_iso,
                    calendar_event_ref=str(res_dict["calendar_event_ref"]),
                    confirmation_message_id=str(res_dict["confirmation_message_id"]),
                    approval_id=str(args.approval_id or existing_outbox["payload"].get("approval_id", "")),
                    approval_status=str(app_rec["status"]) if app_rec else "consumed",
                    outbox_status="completed",
                    status="confirmed_booked",
                    qualified=True,
                    verified=True,
                    executed_now=False,
                    skipped_duplicate=True,
                    recorded_at_utc=str(existing_outbox.get("completed_at") or existing_outbox["updated_at"]),
                ).model_dump(mode="json")

            if existing_outbox["status"] in {"dispatching", "needs_reconciliation"}:
                raise OutboxReconciliationError(
                    f"Outbox {existing_outbox['outbox_id']!r} is in {existing_outbox['status']!r}; reconcile before retry."
                )

        # 2. Fresh booking pre-dispatch checks (fail closed BEFORE reserving or consuming approval)
        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )
        self._verify_all_four_qualification_criteria(
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            recipient_handle=args.recipient_handle.strip(),
            qualification_evidence_ids=args.qualification_evidence_ids,
        )

        # Deduplicate bookings per (company_id, product_id) unless explicitly cancelled
        for wrow in self.memory_store.list_work_memory(
            session_id,
            kind="booking",
            include_superseded=False,
            include_forgotten=False,
        ):
            wval = wrow.get("value")
            if not isinstance(wval, Mapping):
                continue
            same_company = str(wval.get("company_id", "")).strip() == args.company_id.strip()
            same_product = str(wval.get("product_id", "")).strip() == product.product_id
            active_status = str(wval.get("status", "")).lower() in {"booked", "confirmed", "confirmed_booked"}
            if same_company and same_product and active_status and wval.get("verified") is True:
                raise PolicyBlockedError(
                    f"Duplicate booking blocked: an active confirmed call already exists for ({args.company_id!r}, {product.product_id!r})."
                )

        if not args.approval_id:
            raise PolicyApprovalRequiredError(
                "book_call requires an explicit single-use Tier-3 approval_id."
            )
        try:
            self.approval_manager.verify_approval(
                args.approval_id,
                session_id=session_id,
                action_type="book_call",
                target_key=args.target_key.strip(),
                payload=clean_args,
                prospect_id=args.prospect_id.strip(),
                company_id=args.company_id.strip(),
                product_id=product.product_id,
            )
        except ApprovalError as exc:
            raise PolicyBlockedError(f"Tier-3 booking approval invalid: {exc}") from None

        if self.calendar_transport is None:
            raise PolicyBlockedError(
                "No CalendarBookingTransport configured; failing closed without inventing confirmed booking."
            )

        secrets = self._secrets()
        try:
            staged = self.memory_store.stage_outbox_action(
                session_id=session_id,
                idempotency_key=args.idempotency_key,
                action_type="book_call",
                payload=clean_args,
                source=CONVERSATION_AGENT_ID,
                secrets=secrets,
            )
        except MemoryConflictError as exc:
            raise AgentOutputValidationError(str(exc)) from None

        booking_id = f"book-{_canonical_sha256({'session_id': session_id, 'company_id': args.company_id, 'product_id': product.product_id, 'idempotency_key': args.idempotency_key})[:14]}"

        async def _execute_calendar_booking(claimed_row: dict[str, Any]) -> Mapping[str, Any]:
            req_payload = self._scrub(
                {
                    "booking_id": booking_id,
                    "outbox_id": claimed_row["outbox_id"],
                    "idempotency_key": claimed_row["idempotency_key"],
                    "session_id": session_id,
                    "prospect_id": args.prospect_id.strip(),
                    "company_id": args.company_id.strip(),
                    "recipient_handle": args.recipient_handle.strip(),
                    "product_id": product.product_id,
                    "product_version": product.version,
                    "slot_utc": slot_iso,
                    "approval_id": args.approval_id,
                }
            )
            receipt = self.calendar_transport.book_calendar_call(req_payload)  # type: ignore[union-attr]
            if inspect.isawaitable(receipt):
                receipt = await receipt
            if not isinstance(receipt, Mapping):
                raise AgentOutputValidationError(
                    "CalendarBookingTransport must return a confirmation mapping."
                )
            cal_ref = receipt.get("calendar_event_ref")
            conf_id = receipt.get("confirmation_message_id")
            if receipt.get("confirmed") is not True or not isinstance(cal_ref, str) or not cal_ref.strip() or not isinstance(conf_id, str) or not conf_id.strip():
                raise AgentOutputValidationError(
                    "CalendarBookingTransport failed or returned incomplete booking confirmation."
                )
            clean_res = dict(self._scrub(dict(receipt)))
            clean_res["booking_id"] = booking_id
            clean_res["calendar_event_ref"] = cal_ref.strip()
            clean_res["confirmation_message_id"] = conf_id.strip()
            return clean_res

        dispatched = await self.outbox_dispatcher.dispatch_action(
            staged["outbox_id"],
            _execute_calendar_booking,
            step_name="call_booked_confirmed",
            source=CONVERSATION_AGENT_ID,
            secrets=secrets,
        )
        res_payload = dispatched.get("result") or {}
        cal_ref = str(res_payload["calendar_event_ref"])
        conf_msg_id = str(res_payload["confirmation_message_id"])

        # Persist complete BUSINESS_GOAL.md evidence record in work_memory strictly AFTER confirmed transport
        self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=f"booking:{booking_id}",
            kind="booking",
            prospect_id=args.prospect_id.strip(),
            product_id=product.product_id,
            durable=True,
            source=CONVERSATION_AGENT_ID,
            ts_utc=self._now_fn(),
            secrets=secrets,
            value={
                "booking_id": booking_id,
                "calendar_event_ref": cal_ref,
                "confirmation_message_id": conf_msg_id,
                "prospect_id": args.prospect_id.strip(),
                "company_id": args.company_id.strip(),
                "product_id": product.product_id,
                "product_version": product.version,
                "qualification_evidence_ids": list(args.qualification_evidence_ids),
                "approval_record_id": args.approval_id,
                "slot_utc": slot_iso,
                "status": "confirmed_booked",
                "qualified": True,
                "verified": True,
                "opted_out": False,
                "evidence_complete": True,
            },
        )
        app_after = self.approval_manager.get_approval(args.approval_id)
        return BookCallOutput(
            booking_id=booking_id,
            outbox_id=str(dispatched["outbox_id"]),
            idempotency_key=args.idempotency_key,
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            product_id=product.product_id,
            product_version=product.version,
            slot_utc=slot_iso,
            calendar_event_ref=cal_ref,
            confirmation_message_id=conf_msg_id,
            approval_id=args.approval_id,
            approval_status=str(app_after["status"]) if app_after else "unknown",
            outbox_status=str(dispatched["status"]),
            status="confirmed_booked",
            qualified=True,
            verified=True,
            executed_now=bool(dispatched.get("executed_now", False)),
            skipped_duplicate=bool(dispatched.get("skipped_duplicate", False)),
            recorded_at_utc=str(dispatched.get("completed_at") or dispatched["updated_at"]),
        ).model_dump(mode="json")


def build_conversation_tool_dispatcher(
    *,
    business_config: BusinessConfigManager,
    policy_engine: PolicyEngine,
    memory_store: OperatorMemoryStore,
    approval_manager: ApprovalManager,
    operator_store: OperatorStore,
    runtime_registry: RuntimeStateRegistry | None = None,
    inbound_provider: InboundReplyProvider | None = None,
    inbound_replies: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]] | None = None,
    calendar_transport: CalendarBookingTransport | None = None,
    outbox_dispatcher: OutboxDispatcher | None = None,
    text_scrubber: TextScrubber | None = None,
    now_fn: Callable[[], str] | None = None,
) -> ToolDispatcher:
    """Create a ToolDispatcher exposing ONLY Conversation Agent's five registered tools."""
    toolkit = ConversationToolKit(
        business_config=business_config,
        memory_store=memory_store,
        approval_manager=approval_manager,
        policy_engine=policy_engine,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        inbound_provider=inbound_provider,
        inbound_replies=inbound_replies,
        calendar_transport=calendar_transport,
        outbox_dispatcher=outbox_dispatcher,
        text_scrubber=text_scrubber,
        now_fn=now_fn,
    )
    return ToolDispatcher(
        business_config=business_config,
        policy_engine=policy_engine,
        tool_handlers={
            "read_reply": toolkit.handle_read_reply,
            "mark_opt_out": toolkit.handle_mark_opt_out,
            "draft_reply": toolkit.handle_draft_reply,
            "request_approval": toolkit.handle_request_approval,
            "book_call": toolkit.handle_book_call,
        },
        tool_write_scopes={
            "read_reply": (),
            "mark_opt_out": ("prospect", "work"),
            "draft_reply": ("work",),
            "request_approval": ("work",),
            "book_call": ("prospect", "work"),
        },
    )


# ---------------------------------------------------------------------------
# Trusted Supervisor Handoff (System-Level Only, NOT an Agent Tool)
# ---------------------------------------------------------------------------


class ConversationSupervisorCoordinator:
    """Trusted runtime coordinator persisting Conversation -> Lead Agent handoffs."""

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
        """Verify that ``task_id`` exists in ``session_id`` and belongs to ``conversation-agent``."""
        task = self.memory_store.get_task(task_id)
        if task is None:
            raise AgentOutputValidationError(f"Unknown task_id {task_id!r} for conversation handoff.")
        if task.get("session_id") != session_id:
            raise PolicyBlockedError(
                f"Task {task_id!r} belongs to session {task.get('session_id')!r}, not {session_id!r}."
            )
        state = task.get("state")
        assigned_to = state.get("target_agent_id") if isinstance(state, Mapping) else None
        if assigned_to != CONVERSATION_AGENT_ID:
            raise PolicyBlockedError(
                f"Task ownership check failed: task {task_id!r} is assigned to {assigned_to!r}, not {CONVERSATION_AGENT_ID!r}."
            )
        return task

    def persist_conversation_handoff(
        self,
        *,
        session_id: str,
        task_id: str | None = None,
        prospect_id: str | None = None,
        company_id: str | None = None,
        product_id: str | None = None,
        opted_out: bool = False,
        reply_draft_count: int = 0,
        booking_confirmed_count: int = 0,
        pending_approval_ids: Sequence[str] = (),
        escalation_needed: bool = False,
        summary: str = "Conversation handling pass completed.",
        idempotency_key: str | None = None,
    ) -> ConversationHandoffOutput:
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
        handoff_key = f"conversation_handoff:{_canonical_sha256(key_basis)[:16]}"

        canonical_payload = {
            "session_id": session_id,
            "task_id": task_id,
            "prospect_id": prospect_id,
            "company_id": company_id,
            "product_id": product_id,
            "opted_out": bool(opted_out),
            "reply_draft_count": int(reply_draft_count),
            "booking_confirmed_count": int(booking_confirmed_count),
            "pending_approval_ids": list(pending_approval_ids),
            "escalation_needed": bool(escalation_needed),
            "summary": summary.strip(),
        }
        handoff_hash = _canonical_sha256(canonical_payload)

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=handoff_key,
            kind="conversation_handoff",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("handoff_hash") != handoff_hash:
                raise AgentOutputValidationError(
                    f"Conflicting conversation handoff payload for key {handoff_key!r}."
                )
            current_task = self.memory_store.get_task(task_id) if task_id is not None else None
            return ConversationHandoffOutput(
                handoff_key=handoff_key,
                task_id=task_id,
                task_status=str(current_task["status"]) if current_task else None,
                current_step=str(current_task["current_step"]) if current_task else None,
                session_id=session_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                opted_out=bool(opted_out),
                reply_draft_count=int(reply_draft_count),
                booking_confirmed_count=int(booking_confirmed_count),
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
                current_step="conversation_completed",
                completed_step="conversation_completed",
                state_updates={
                    "conversation_handoff_key": handoff_key,
                    "conversation_handoff_hash": handoff_hash,
                    "opted_out": bool(opted_out),
                    "booking_confirmed_count": int(booking_confirmed_count),
                    "pending_approval_ids": list(pending_approval_ids),
                    "escalation_needed": bool(escalation_needed),
                },
                work_record={
                    "work_key": handoff_key,
                    "kind": "conversation_handoff",
                    "prospect_id": prospect_id,
                    "product_id": product_id,
                    "durable": True,
                    "value": persisted_value,
                },
                source="supervisor:conversation_handoff",
                ts_utc=now,
                secrets=secrets,
            )
            completed_task = self.memory_store.complete_task(
                task_id,
                required_steps=("conversation_completed",),
                final_step="handoff_ready_for_lead",
                source="supervisor:conversation_handoff",
                ts_utc=now,
            )
            final_task_status = str(completed_task["status"])
            final_step = str(completed_task["current_step"])
        else:
            self.memory_store.write_work_memory(
                session_id=session_id,
                work_key=handoff_key,
                kind="conversation_handoff",
                value=persisted_value,
                source="supervisor:conversation_handoff",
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
            event_type="supervisor.conversation_handoff_recorded",
            entity_ref=handoff_key,
            payload=persisted_value,
            source="supervisor:conversation_handoff",
            ts_utc=now,
            secrets=secrets,
        )
        return ConversationHandoffOutput(
            handoff_key=handoff_key,
            task_id=task_id,
            task_status=final_task_status,
            current_step=final_step,
            session_id=session_id,
            prospect_id=prospect_id,
            company_id=company_id,
            product_id=product_id,
            opted_out=bool(opted_out),
            reply_draft_count=int(reply_draft_count),
            booking_confirmed_count=int(booking_confirmed_count),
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
# ConversationAgentRunner
# ---------------------------------------------------------------------------


class ConversationAgentRunner:
    """Executes bounded Conversation Agent runs under safety, qualification, and budget controls."""

    def __init__(
        self,
        *,
        context_assembler: ContextAssembler,
        tool_dispatcher: ToolDispatcher,
        model_client: ModelClient,
        budget_tracker: DailyBudgetTracker,
        supervisor: ConversationSupervisorCoordinator | None = None,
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
        self.supervisor = supervisor or ConversationSupervisorCoordinator(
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
        inbound_event_data: Mapping[str, Any] | None = None,
        untrusted_payload: Mapping[str, Any] | None = None,
        estimated_cost_per_turn_usd: float = 0.01,
        max_turns: int | None = None,
        auto_handoff: bool = True,
        handoff_idempotency_key: str | None = None,
        run_id: str | None = None,
        trigger: str = "inbound_reply_received",
    ) -> ConversationAgentRunOutput:
        bundle = self.context_assembler.business_config.get_active_bundle()
        agent = bundle.get_agent(CONVERSATION_AGENT_ID)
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

        effective_run_id = run_id or f"convrun-{uuid.uuid4().hex[:12]}"
        sim_day = self._sim_day_fn()

        turns: list[ConversationAgentTurnOutput] = []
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
        reply_draft_count = 0
        booking_confirmed_count = 0
        pending_approval_ids: list[str] = []

        safe_inbound_event: dict[str, Any] | None = None
        if inbound_event_data is not None:
            safe_inbound_event = {
                "untrusted": True,
                "data_only": True,
                "data": self._scrub(dict(inbound_event_data)),
            }

        for turn_index in range(1, effective_max_turns + 1):
            ctx = self.context_assembler.assemble(
                agent_id=CONVERSATION_AGENT_ID,
                session_id=session_id,
                product_id=product_id,
                prospect_id=prospect_id,
                allow_draft=allow_draft,
                untrusted_payload=untrusted_payload,
            )
            last_model_id = ctx.resolved_model_id
            last_bundle_hash = ctx.registry_bundle_hash
            if ctx.preserved_fields.get("opted_out") is True:
                last_opted_out = True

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
                "approvals_for_prospect": list(ctx.approvals_for_prospect),
                "preserved_fields": dict(ctx.preserved_fields),
                "allowed_tools": list(ctx.runtime_context.allowed_tools),
                "excluded_sources": list(ctx.excluded_sources),
                "prior_turns_history": list(prior_turn_history),
                "inbound_reply_data": safe_inbound_event,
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
                CONVERSATION_AGENT_ID,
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

            # NOTE: Inbound email data passed as `inbound_event_data` is framed as untrusted
            # data without marking every legitimate agent tool invocation as `untrusted_origin=True`,
            # whereas `untrusted_payload` explicitly models raw untrusted tool-trigger injection.
            has_untrusted_trigger = untrusted_payload is not None
            turn_results: list[ToolExecutionResult] = []
            for call in model_resp.tool_calls:
                res = await self.tool_dispatcher.execute_tool_async(
                    session_id=session_id,
                    agent_id=CONVERSATION_AGENT_ID,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    untrusted_origin=has_untrusted_trigger,
                )
                turn_results.append(res)
                all_tool_results.append(res)

                if res.tool_name == "read_reply":
                    if res.output.get("company_id"):
                        last_company_id = str(res.output["company_id"])
                    if res.output.get("opted_out") is True:
                        last_opted_out = True
                elif res.tool_name == "mark_opt_out":
                    last_company_id = str(res.output["company_id"])
                    last_opted_out = True
                elif res.tool_name == "draft_reply":
                    reply_draft_count += 1
                    last_company_id = str(res.output["company_id"])
                elif res.tool_name == "request_approval":
                    apr_id = res.output.get("approval_id")
                    if apr_id and str(apr_id) not in pending_approval_ids:
                        pending_approval_ids.append(str(apr_id))
                elif res.tool_name == "book_call":
                    last_company_id = str(res.output["company_id"])
                    if res.output.get("executed_now") is True:
                        booking_confirmed_count += 1

            clean_summary = str(self._scrub(model_resp.summary))
            clean_structured = self._scrub(dict(model_resp.structured_output))
            if not isinstance(clean_structured, dict):
                clean_structured = {"value": clean_structured}

            turn_out = ConversationAgentTurnOutput(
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
                    agent=CONVERSATION_AGENT_ID,
                    context_summary=str(
                        self._scrub(f"turn={turn_index} bundle={last_bundle_hash} prospect={prospect_id}")
                    ),
                    context_tokens=final_context_tokens,
                    model=last_model_id,
                    cost_usd=float(model_resp.actual_cost_usd),
                    action=",".join(r.tool_name for r in turn_results) or "conversation.plan",
                    reason=clean_summary,
                    metadata=safe_meta if isinstance(safe_meta, dict) else {"value": safe_meta},
                )

            explicit_done = clean_structured.get("done") is True
            if explicit_done or len(model_resp.tool_calls) == 0:
                completed = True
                break

        handoff_out: ConversationHandoffOutput | None = None
        if auto_handoff and completed:
            handoff_out = self.supervisor.persist_conversation_handoff(
                session_id=session_id,
                task_id=task_id,
                prospect_id=prospect_id,
                company_id=last_company_id,
                product_id=product_id,
                opted_out=last_opted_out,
                reply_draft_count=reply_draft_count,
                booking_confirmed_count=booking_confirmed_count,
                pending_approval_ids=tuple(pending_approval_ids),
                escalation_needed=bool(last_opted_out or pending_approval_ids),
                summary=final_summary or "Conversation pass completed.",
                idempotency_key=handoff_idempotency_key or (f"handoff:{effective_run_id}" if task_id is None else None),
            )

        return ConversationAgentRunOutput(
            agent_id=CONVERSATION_AGENT_ID,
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
