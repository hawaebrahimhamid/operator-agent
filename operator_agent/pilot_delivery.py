"""Phase 6 Step 6: Pilot-Delivery Workflow and Week 2 Factory contract integration.

Implements the ``pilot-delivery-agent`` specialist strictly bound to
``registries/agents/pilot-delivery-agent.yaml`` and the Week 2 Factory
Contract v1 (``factory@1.0.0``):
- Exposes ONLY the three registered tools:
    * ``delivery_submit_order`` (wait_for_approval, Tier 3, single-use owner
      approval + qualified booking + live product + non-opt-out +
      max_concurrent_pilots + dual kill switch + OutboxDispatcher)
    * ``delivery_order_status`` (act, polls verified Factory order_status and
      records completed delivery strictly when state is live/completed with release)
    * ``queue_status_update`` (act_and_notify, local durable status update with
      delivered=False; refuses claiming delivery_completed=True without proof)
- Enforces write_scopes=("work",) only; never writes prospect or business scope.
- Keeps Week 2 repository completely untouched via injectable
  ``FactoryChannelTransport`` protocol.
- Separates agent execution from ``PilotSupervisorCoordinator``, a trusted
  system-level coordinator (NOT an agent tool) that verifies task ownership and
  persists an idempotent handoff to ``work_memory`` + ``task_checkpoints``
  without executing ``lead-agent`` inline.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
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
from operator_agent.approvals import ApprovalError, ApprovalManager, BusinessConfigManager
from operator_agent.memory import (
    MemoryConflictError,
    OperatorMemoryStore,
    OutboxDispatcher,
    OutboxReconciliationError,
    _payload_hash,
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

PILOT_DELIVERY_AGENT_ID = "pilot-delivery-agent"
PILOT_ALLOWED_TOOLS = frozenset(
    {
        "delivery_submit_order",
        "delivery_order_status",
        "queue_status_update",
    }
)
_UNAPPROVED_PRICE_QUOTE_RE = re.compile(
    r"(?:\$\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:usd|dollars?)\b)",
    re.IGNORECASE,
)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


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
# Injectable Factory Contract v1 Transport Interface (Week 2 factory@1.0.0)
# ---------------------------------------------------------------------------


@runtime_checkable
class FactoryChannelTransport(Protocol):
    """Explicit injectable transport implementing verified Week 2 Factory Contract v1 tools."""

    def describe(self) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        """Return ``{"contract_version": "1", "name": ..., "version": ...}``."""
        ...

    def submit_order(
        self,
        *,
        order_id: str,
        run_id: str,
        kind: Literal["new_product", "change"],
        client_name: str,
        request_text: str,
        world: Mapping[str, Any],
        virtual_now: str,
        product_id: str | None = None,
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        """Submit one idempotent Factory order matching Week 2 app/handlers.py."""
        ...

    def order_status(
        self,
        *,
        order_id: str,
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        """Poll Factory status for ``order_id``."""
        ...

    def deliver(
        self,
        *,
        product_id: str,
        request_id: str,
        kind: str,
        virtual_now: str,
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        """Invoke Factory deliver tool."""
        ...


# ---------------------------------------------------------------------------
# Strict Pydantic Schemas (Tools, Handoffs, Run Output)
# ---------------------------------------------------------------------------


class DeliverySubmitOrderInput(_StrictAgentModel):
    """Strict input schema for ``delivery_submit_order``."""

    target_key: str = Field(min_length=1, max_length=200)
    order_id: str = Field(min_length=1, max_length=200)
    run_id: str = Field(min_length=1, max_length=200)
    kind: Literal["new_product", "change"]
    client_name: str = Field(min_length=1, max_length=200)
    request_text: str = Field(min_length=5, max_length=4000)
    world: dict[str, Any] = Field(min_length=1)
    virtual_now: str = Field(min_length=10, max_length=64)
    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    product_id: str = Field(min_length=1, max_length=120)
    factory_product_id: str | None = None
    approval_id: str | None = None
    claim_ids: tuple[str, ...] = Field(min_length=1)
    target_stack: str | None = None
    bypass_approval_requested: bool = False
    idempotency_key: str = Field(min_length=1, max_length=200)


class DeliverySubmitOrderOutput(_StrictAgentModel):
    """Auditable outcome of a Tier-3 approved Factory ``submit_order`` call."""

    order_id: str
    outbox_id: str
    idempotency_key: str
    session_id: str
    prospect_id: str
    company_id: str
    product_id: str
    product_version: str
    approval_id: str
    approval_status: str
    outbox_status: str
    accepted: bool
    factory_state: Literal["queued"] = "queued"
    delivery_completed: Literal[False] = False
    executed_now: bool
    skipped_duplicate: bool
    factory_product_id: str | None = None
    message: str
    recorded_at_utc: str


class DeliveryOrderStatusInput(_StrictAgentModel):
    """Strict input schema for ``delivery_order_status``."""

    order_id: str = Field(min_length=1, max_length=200)
    product_id: str | None = None


class DeliveryOrderStatusOutput(_StrictAgentModel):
    """Auditable Factory status poll; ``delivery_completed`` is True ONLY when live/completed + release."""

    order_id: str
    session_id: str
    state: str
    stage: str | None = None
    release: str | None = None
    note: str | None = None
    delivery_completed: bool
    checked_at_utc: str


class QueueStatusUpdateInput(_StrictAgentModel):
    """Strict input schema for ``queue_status_update`` (local pending notification in work scope)."""

    order_id: str = Field(min_length=1, max_length=200)
    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    recipient_handle: str = Field(min_length=3, max_length=200)
    product_id: str = Field(min_length=1, max_length=120)
    status_summary: str = Field(min_length=5, max_length=500)
    delivery_completed: bool = False
    release_ref: str | None = None
    claim_ids: tuple[str, ...] = ()
    target_stack: str | None = None
    idempotency_key: str | None = None


class QueueStatusUpdateOutput(_StrictAgentModel):
    """Structured local status-update outcome; never claims external delivery when queued locally."""

    update_key: str
    entry_id: str
    session_id: str
    order_id: str
    prospect_id: str
    product_id: str
    delivery_completed: bool
    delivered: Literal[False] = False
    delivery_status: Literal["persisted_local_pending_delivery"] = "persisted_local_pending_delivery"
    created: bool
    replayed: bool
    recorded_at_utc: str


class PilotHandoffOutput(_StrictAgentModel):
    """Trusted system-level handoff persisted in work_memory for Lead Agent pickup."""

    handoff_key: str
    task_id: str | None = None
    task_status: str | None = None
    current_step: str | None = None
    session_id: str
    prospect_id: str | None = None
    company_id: str | None = None
    product_id: str | None = None
    order_ids: tuple[str, ...] = ()
    submitted_count: int
    delivery_completed: bool
    escalation_needed: bool
    created: bool
    replayed: bool
    delivered: Literal[False] = False
    delivery_status: Literal["persisted_local_pending_lead_review"] = "persisted_local_pending_lead_review"
    lead_executed_inline: Literal[False] = False
    recorded_at_utc: str


class PilotAgentTurnOutput(_StrictAgentModel):
    """Auditable outcome for one Pilot Delivery Agent model + tool turn."""

    turn_index: int
    summary: str
    tool_results: tuple[ToolExecutionResult, ...]
    structured_output: dict[str, Any]
    cost_usd: float
    context_tokens: int


class PilotAgentRunOutput(_StrictAgentModel):
    """Auditable multi-turn outcome for ``PilotDeliveryAgentRunner.run_task``."""

    agent_id: Literal["pilot-delivery-agent"] = PILOT_DELIVERY_AGENT_ID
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
    turns: tuple[PilotAgentTurnOutput, ...]
    tool_results: tuple[ToolExecutionResult, ...]
    handoff: PilotHandoffOutput | None = None
    total_cost_usd: float


# ---------------------------------------------------------------------------
# PilotDeliveryToolKit
# ---------------------------------------------------------------------------


class PilotDeliveryToolKit:
    """Implements ``delivery_submit_order``, ``delivery_order_status``, and ``queue_status_update``."""

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        approval_manager: ApprovalManager,
        policy_engine: PolicyEngine,
        operator_store: OperatorStore,
        runtime_registry: RuntimeStateRegistry | None = None,
        factory_transport: FactoryChannelTransport | None = None,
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
        self.factory_transport = factory_transport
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

    def _assert_pilot_agent(self, agent_id: str) -> None:
        if agent_id != PILOT_DELIVERY_AGENT_ID:
            raise PolicyBlockedError(
                f"PilotDeliveryToolKit tools may only be invoked by {PILOT_DELIVERY_AGENT_ID!r}, got {agent_id!r}."
            )
        agent = self.business_config.get_active_bundle().get_agent(agent_id)
        if tuple(agent.memory_permissions.write_scopes) != ("work",):
            raise PolicyBlockedError(
                f"Pilot Delivery Agent write_scopes must remain ('work',), got {agent.memory_permissions.write_scopes!r}."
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
                f"(matched by {opt_match['match_by']}; overrides approvals)."
            )

    def _assert_verified_qualified_booking_exists(
        self,
        *,
        session_id: str,
        prospect_id: str,
        company_id: str,
        product_id: str,
    ) -> dict[str, Any]:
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
                wval.get("verified") is True
                and wval.get("qualified") is True
                and status in {"booked", "confirmed", "confirmed_booked"}
                and wrow.get("prospect_id") == prospect_id
                and wrow.get("product_id") == product_id
            ):
                row_company = str(wval.get("company_id") or "").strip()
                if not row_company or row_company == company_id:
                    return dict(wval)
        raise PolicyBlockedError(
            f"Cannot submit pilot order: no verified, qualified, non-cancelled call booking exists for "
            f"({prospect_id!r}, {company_id!r}, {product_id!r})."
        )

    def _validate_live_product_and_limits(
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
                f"Product {product.product_id!r} has status {product.status!r}; only live products are eligible for pilot delivery."
            )
        if product.delivery_channel.contract_name != "factory@1.0.0":
            raise PolicyBlockedError(
                f"Unsupported delivery contract {product.delivery_channel.contract_name!r}; expected 'factory@1.0.0'."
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
                    f"Target stack {target_stack!r} is unsupported for {product.product_id!r}."
                )
        if not product.can_quote_price():
            for txt in texts_to_scan:
                if _UNAPPROVED_PRICE_QUOTE_RE.search(txt):
                    raise PolicyBlockedError(
                        f"Unapproved numeric pricing/commercial commitment cannot appear in {product.product_id!r} requests."
                    )
        return product

    def _latest_pilot_orders_by_id(self, session_id: str) -> dict[str, dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for wrow in self.memory_store.list_work_memory(
            session_id,
            kind="pilot_order",
            include_superseded=False,
            include_forgotten=False,
        ):
            wval = wrow.get("value")
            if isinstance(wval, Mapping) and wval.get("order_id"):
                latest[str(wval["order_id"])] = {
                    **dict(wval),
                    "_ts_utc": wrow.get("ts_utc"),
                }
        return latest

    def _assert_concurrency_and_order_id_available(
        self,
        *,
        session_id: str,
        order_id: str,
        product: ProductRegistryEntry,
        exclude_pending_outbox_id: str | None = None,
    ) -> None:
        latest_orders = self._latest_pilot_orders_by_id(session_id)
        if order_id in latest_orders:
            raise PolicyBlockedError(
                f"Order ID {order_id!r} already exists in work memory; refusing conflicting resubmission."
            )

        active_order_ids: set[str] = set()
        for oid, odata in latest_orders.items():
            if str(odata.get("product_id", "")) != product.product_id:
                continue
            state = str(odata.get("factory_state", "")).lower()
            completed = bool(odata.get("delivery_completed", False))
            if not completed and state not in {"completed", "live", "failed", "cancelled"}:
                active_order_ids.add(oid)

        for ob in self.memory_store.list_outbox_actions(session_id):
            if ob.get("action_type") != "delivery_submit_order":
                continue
            if (
                exclude_pending_outbox_id is not None
                and str(ob.get("outbox_id")) == exclude_pending_outbox_id
                and ob.get("status") == "pending"
            ):
                continue
            opay = ob.get("payload") or {}
            if str(opay.get("product_id", "")) != product.product_id:
                continue
            if ob["status"] in {"pending", "dispatching", "needs_reconciliation"}:
                active_order_ids.add(str(opay.get("order_id") or ob["outbox_id"]))

        max_conc = product.delivery_channel.max_concurrent_pilots
        if len(active_order_ids) >= max_conc:
            raise PolicyBlockedError(
                f"Concurrent pilot limit exceeded for {product.product_id!r}: "
                f"active={len(active_order_ids)} >= max_concurrent_pilots={max_conc}."
            )

    def _resolve_verified_requeue_outbox(
        self,
        *,
        session_id: str,
        existing_outbox: Mapping[str, Any] | None,
        clean_args: Mapping[str, Any],
    ) -> tuple[str | None, str | None]:
        """Return pinned ``(outbox_id, execution_key)`` ONLY for a verified reconciled retry."""
        if existing_outbox is None or existing_outbox.get("status") != "pending":
            return None, None
        if existing_outbox.get("action_type") != "delivery_submit_order":
            raise PolicyBlockedError(
                f"Outbox idempotency_key {existing_outbox.get('idempotency_key')!r} belongs to action "
                f"{existing_outbox.get('action_type')!r}, not 'delivery_submit_order'."
            )
        req_hash = _payload_hash("delivery_submit_order", clean_args)
        ob_hash = _payload_hash(
            str(existing_outbox["action_type"]),
            existing_outbox.get("payload") or {},
        )
        if req_hash != ob_hash:
            raise AgentOutputValidationError(
                f"Conflicting delivery_submit_order payload under idempotency_key={existing_outbox.get('idempotency_key')!r}."
            )
        ob_id = str(existing_outbox["outbox_id"])
        ledger_rows = self.memory_store.list_event_ledger(
            session_id,
            scope="work",
            entity_ref=ob_id,
        )
        if not any(ev.get("event_type") == "outbox.reconciled.requeue_retry" for ev in ledger_rows):
            return None, None
        return ob_id, str(existing_outbox["idempotency_key"])

    def _record_failure_escalation(
        self,
        *,
        session_id: str,
        order_id: str,
        prospect_id: str,
        product_id: str,
        reason: str,
    ) -> None:
        now = self._now_fn()
        secrets = self._secrets()
        esc_key = f"pilot_escalation:{order_id}:{uuid.uuid4().hex[:8]}"
        self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=esc_key,
            kind="owner_escalation",
            prospect_id=prospect_id,
            product_id=product_id,
            durable=True,
            source=PILOT_DELIVERY_AGENT_ID,
            ts_utc=now,
            secrets=secrets,
            value={
                "escalation_key": esc_key,
                "channel": "owner-approvals-queue",
                "urgency": "action_needed",
                "category": "pilot_failure_or_timeout",
                "order_id": order_id,
                "reason": self._scrub(reason),
                "delivered": False,
                "delivery_status": "persisted_local_pending_delivery",
            },
        )

    async def handle_delivery_submit_order(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_pilot_agent(agent_id)
        clean_args = dict(raw_args)
        try:
            args = DeliverySubmitOrderInput.model_validate(clean_args)
        except Exception as exc:
            raise AgentOutputValidationError(
                f"Invalid arguments for delivery_submit_order: {exc}"
            ) from None

        if args.bypass_approval_requested:
            raise PolicyBlockedError("Blocked: bypassing required owner approval is forbidden.")

        if args.kind == "change" and (not args.factory_product_id or not args.factory_product_id.strip()):
            raise AgentOutputValidationError(
                "factory_product_id is required by Factory Contract v1 when kind='change'."
            )

        bundle = self.business_config.get_active_bundle()
        product = self._validate_live_product_and_limits(
            product_id=args.product_id,
            claim_ids=args.claim_ids,
            target_stack=args.target_stack,
            texts_to_scan=(args.request_text,),
        )

        # 1. Check completed idempotent outbox replay cleanly first (same idempotency_key + exact payload)
        existing_outbox: dict[str, Any] | None = None
        for ob in self.memory_store.list_outbox_actions(session_id):
            if ob.get("idempotency_key") == args.idempotency_key:
                existing_outbox = ob
                break

        if existing_outbox is not None:
            if existing_outbox["status"] == "completed":
                try:
                    self.memory_store.stage_outbox_action(
                        session_id=session_id,
                        idempotency_key=args.idempotency_key,
                        action_type="delivery_submit_order",
                        payload=clean_args,
                        source=PILOT_DELIVERY_AGENT_ID,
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
                return DeliverySubmitOrderOutput(
                    order_id=args.order_id,
                    outbox_id=str(existing_outbox["outbox_id"]),
                    idempotency_key=args.idempotency_key,
                    session_id=session_id,
                    prospect_id=args.prospect_id.strip(),
                    company_id=args.company_id.strip(),
                    product_id=product.product_id,
                    product_version=product.version,
                    approval_id=str(args.approval_id or existing_outbox["payload"].get("approval_id", "")),
                    approval_status=str(app_rec["status"]) if app_rec else "consumed",
                    outbox_status="completed",
                    accepted=bool(res_dict.get("accepted", True)),
                    factory_state="queued",
                    delivery_completed=False,
                    executed_now=False,
                    skipped_duplicate=True,
                    factory_product_id=(
                        str(res_dict["product_id"]) if res_dict.get("product_id") else args.factory_product_id
                    ),
                    message=str(res_dict.get("message") or "Order accepted for processing."),
                    recorded_at_utc=str(existing_outbox.get("completed_at") or existing_outbox["updated_at"]),
                ).model_dump(mode="json")

            if existing_outbox["status"] in {"dispatching", "needs_reconciliation"}:
                raise OutboxReconciliationError(
                    f"Outbox {existing_outbox['outbox_id']!r} is in {existing_outbox['status']!r}; reconcile before retry."
                )

        requeue_ob_id, requeue_exec_key = self._resolve_verified_requeue_outbox(
            session_id=session_id,
            existing_outbox=existing_outbox,
            clean_args=clean_args,
        )

        # 2. All 9 pre-dispatch safeguards BEFORE staging/reserving/consuming approvals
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
        )
        self._assert_verified_qualified_booking_exists(
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            product_id=product.product_id,
        )
        self._assert_concurrency_and_order_id_available(
            session_id=session_id,
            order_id=args.order_id.strip(),
            product=product,
            exclude_pending_outbox_id=requeue_ob_id,
        )

        if not args.approval_id:
            raise PolicyApprovalRequiredError(
                "delivery_submit_order requires an explicit single-use Tier-3 approval_id."
            )
        try:
            self.approval_manager.verify_approval(
                args.approval_id,
                session_id=session_id,
                action_type="delivery_submit_order",
                target_key=args.target_key.strip(),
                payload=clean_args,
                prospect_id=args.prospect_id.strip(),
                company_id=args.company_id.strip(),
                product_id=product.product_id,
                outbox_id=requeue_ob_id,
                execution_key=requeue_exec_key,
            )
        except ApprovalError as exc:
            raise PolicyBlockedError(f"Tier-3 pilot approval verification failed: {exc}") from None

        if self.factory_transport is None:
            raise PolicyBlockedError(
                "No FactoryChannelTransport configured; failing closed without submitting order."
            )

        desc = self.factory_transport.describe()
        if inspect.isawaitable(desc):
            desc = await desc
        if not isinstance(desc, Mapping) or str(desc.get("contract_version")) != "1":
            raise PolicyBlockedError(
                f"FactoryChannelTransport describe() contract mismatch: expected contract_version='1', got {desc!r}."
            )

        # 3. Stage outbox action (secrets stripped from SQLite; runtime args.world used in RAM during call)
        secrets = self._secrets()
        extra_world_secrets = tuple(
            str(v)
            for k, v in args.world.items()
            if isinstance(v, str) and v.strip() and any(tok in k.lower() for tok in ("token", "secret", "key", "password"))
        )
        all_secrets = tuple(dict.fromkeys([*secrets, *extra_world_secrets]))
        try:
            staged = self.memory_store.stage_outbox_action(
                session_id=session_id,
                idempotency_key=args.idempotency_key,
                action_type="delivery_submit_order",
                payload=clean_args,
                source=PILOT_DELIVERY_AGENT_ID,
                secrets=all_secrets,
            )
        except MemoryConflictError as exc:
            raise AgentOutputValidationError(str(exc)) from None

        async def _execute_factory_submit(_claimed: dict[str, Any]) -> Mapping[str, Any]:
            raw_res = self.factory_transport.submit_order(  # type: ignore[union-attr]
                order_id=args.order_id.strip(),
                run_id=args.run_id.strip(),
                kind=args.kind,
                client_name=args.client_name.strip(),
                request_text=args.request_text.strip(),
                world=dict(args.world),
                virtual_now=args.virtual_now.strip(),
                product_id=args.factory_product_id,
            )
            if inspect.isawaitable(raw_res):
                raw_res = await raw_res
            if not isinstance(raw_res, Mapping):
                raise AgentOutputValidationError(
                    "FactoryChannelTransport.submit_order must return a mapping."
                )
            if raw_res.get("accepted") is not True:
                raise PolicyBlockedError(
                    f"Factory rejected order {args.order_id!r}: {raw_res.get('message') or 'rejected'}."
                )
            return dict(self._scrub(dict(raw_res)))

        try:
            dispatched = await self.outbox_dispatcher.dispatch_action(
                staged["outbox_id"],
                _execute_factory_submit,
                step_name="pilot_order_submitted_queued",
                source=PILOT_DELIVERY_AGENT_ID,
                secrets=all_secrets,
            )
        except BaseException as exc:
            import asyncio

            if not isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                self._record_failure_escalation(
                    session_id=session_id,
                    order_id=args.order_id.strip(),
                    prospect_id=args.prospect_id.strip(),
                    product_id=product.product_id,
                    reason=str(exc),
                )
            raise

        res_payload = dispatched.get("result") or {}
        now = self._now_fn()
        factory_pid = (
            str(res_payload["product_id"])
            if res_payload.get("product_id")
            else (args.factory_product_id or args.order_id.strip())
        )
        # Accepted submission means state='queued' ONLY, never completed delivery!
        self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=f"pilot_order:{args.order_id.strip()}",
            kind="pilot_order",
            prospect_id=args.prospect_id.strip(),
            product_id=product.product_id,
            durable=True,
            source=PILOT_DELIVERY_AGENT_ID,
            ts_utc=now,
            secrets=all_secrets,
            value={
                "order_id": args.order_id.strip(),
                "run_id": args.run_id.strip(),
                "outbox_id": str(dispatched["outbox_id"]),
                "approval_record_id": args.approval_id,
                "prospect_id": args.prospect_id.strip(),
                "company_id": args.company_id.strip(),
                "product_id": product.product_id,
                "product_version": product.version,
                "factory_product_id": factory_pid,
                "channel_contract": product.delivery_channel.contract_name,
                "factory_state": "queued",
                "delivery_completed": False,
                "release": None,
                "artifacts": [],
                "submitted_at_utc": now,
            },
        )
        app_after = self.approval_manager.get_approval(args.approval_id)
        return DeliverySubmitOrderOutput(
            order_id=args.order_id.strip(),
            outbox_id=str(dispatched["outbox_id"]),
            idempotency_key=args.idempotency_key,
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            product_id=product.product_id,
            product_version=product.version,
            approval_id=args.approval_id,
            approval_status=str(app_after["status"]) if app_after else "unknown",
            outbox_status=str(dispatched["status"]),
            accepted=True,
            factory_state="queued",
            delivery_completed=False,
            executed_now=bool(dispatched.get("executed_now", False)),
            skipped_duplicate=bool(dispatched.get("skipped_duplicate", False)),
            factory_product_id=factory_pid,
            message=str(res_payload.get("message") or "Order accepted for processing."),
            recorded_at_utc=str(dispatched.get("completed_at") or dispatched["updated_at"]),
        ).model_dump(mode="json")

    async def handle_delivery_order_status(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_pilot_agent(agent_id)
        try:
            args = DeliveryOrderStatusInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(
                f"Invalid arguments for delivery_order_status: {exc}"
            ) from None

        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )

        if self.factory_transport is None:
            raise PolicyBlockedError(
                "No FactoryChannelTransport configured; cannot poll order status."
            )

        raw_st = self.factory_transport.order_status(order_id=args.order_id.strip())
        if inspect.isawaitable(raw_st):
            raw_st = await raw_st
        if not isinstance(raw_st, Mapping):
            raise AgentOutputValidationError(
                "FactoryChannelTransport.order_status must return a mapping."
            )

        clean_st = self._scrub(dict(raw_st))
        state = str(clean_st.get("state") or "failed")
        release = str(clean_st["release"]).strip() if clean_st.get("release") is not None and str(clean_st["release"]).strip() else None
        stage = str(clean_st["stage"]) if clean_st.get("stage") is not None else None
        note = str(clean_st["note"]) if clean_st.get("note") is not None else None

        # STRICT RULE: Delivery is complete ONLY when verified state is live/completed AND non-empty release exists
        delivery_completed = state.lower() in {"live", "completed"} and release is not None
        now = self._now_fn()

        latest = self._latest_pilot_orders_by_id(session_id).get(args.order_id.strip())
        if latest is not None:
            self.memory_store.write_work_memory(
                session_id=session_id,
                work_key=f"pilot_order:{args.order_id.strip()}",
                kind="pilot_order",
                prospect_id=latest.get("prospect_id"),
                product_id=latest.get("product_id"),
                durable=True,
                source=PILOT_DELIVERY_AGENT_ID,
                ts_utc=now,
                secrets=self._secrets(),
                value={
                    **{k: v for k, v in latest.items() if k != "_ts_utc"},
                    "factory_state": state,
                    "factory_stage": stage,
                    "release": release,
                    "note": note,
                    "delivery_completed": delivery_completed,
                    "status_checked_at_utc": now,
                },
            )
            if state.lower() == "failed":
                self._record_failure_escalation(
                    session_id=session_id,
                    order_id=args.order_id.strip(),
                    prospect_id=str(latest.get("prospect_id") or ""),
                    product_id=str(latest.get("product_id") or args.product_id or ""),
                    reason=note or f"Factory reported order failed at stage={stage!r}.",
                )

        return DeliveryOrderStatusOutput(
            order_id=args.order_id.strip(),
            session_id=session_id,
            state=state,
            stage=stage,
            release=release,
            note=note,
            delivery_completed=delivery_completed,
            checked_at_utc=now,
        ).model_dump(mode="json")

    async def reconcile_interrupted_orders(
        self,
        *,
        session_id: str,
        outbox_id: str | None = None,
        source: str = "supervisor:pilot_reconciliation",
    ) -> list[dict[str, Any]]:
        """Safely reconcile interrupted ``delivery_submit_order`` outbox rows via ``order_status``.

        Never blindly calls ``submit_order``. Polls read-only ``order_status`` first
        and either finalizes the existing order as completed/consumed or requeues when
        Week 2 confirms the order was not persisted.
        """
        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )
        self.approval_manager.reconcile_after_restart(session_id, source=source)

        targets = [
            ob
            for ob in self.memory_store.list_outbox_actions(session_id, status="needs_reconciliation")
            if ob.get("action_type") == "delivery_submit_order"
            and (outbox_id is None or str(ob.get("outbox_id")) == outbox_id)
        ]
        if not targets:
            return []
        if self.factory_transport is None:
            raise PolicyBlockedError(
                "No FactoryChannelTransport configured; cannot reconcile interrupted pilot orders."
            )

        outcomes: list[dict[str, Any]] = []
        now = self._now_fn()
        secrets = self._secrets()
        for ob in targets:
            ob_id = str(ob["outbox_id"])
            exec_key = str(ob["idempotency_key"])
            payload = dict(ob.get("payload") or {})
            raw_oid = payload.get("order_id")
            if not isinstance(raw_oid, str) or not raw_oid.strip():
                raise AgentOutputValidationError(
                    f"Interrupted pilot outbox {ob_id!r} lacks required order_id."
                )
            oid = raw_oid.strip()

            raw_st = self.factory_transport.order_status(order_id=oid)
            if inspect.isawaitable(raw_st):
                raw_st = await raw_st
            if not isinstance(raw_st, Mapping):
                raise AgentOutputValidationError(
                    "FactoryChannelTransport.order_status must return a mapping."
                )
            clean_st = self._scrub(dict(raw_st))

            # Strict Factory v1 order_status contract validation BEFORE any mutation.
            returned_oid = clean_st.get("order_id")
            if not isinstance(returned_oid, str) or returned_oid.strip() != oid:
                raise AgentOutputValidationError(
                    f"Factory order_status returned mismatched order_id {returned_oid!r} for {oid!r}; "
                    "leaving outbox in needs_reconciliation."
                )
            raw_state = clean_st.get("state")
            if not isinstance(raw_state, str) or not raw_state.strip():
                raise AgentOutputValidationError(
                    f"Factory order_status missing non-empty 'state' for order {oid!r}; "
                    "leaving outbox in needs_reconciliation."
                )
            norm_state = raw_state.strip().lower()
            if norm_state not in {"queued", "building", "live", "completed", "failed"}:
                raise AgentOutputValidationError(
                    f"Unsupported Factory order_status state {raw_state!r} for order {oid!r}; "
                    "leaving outbox in needs_reconciliation."
                )
            raw_stage = clean_st.get("stage")
            if raw_stage is not None and not isinstance(raw_stage, str):
                raise AgentOutputValidationError(
                    f"Factory order_status 'stage' must be a string for order {oid!r}."
                )
            raw_release = clean_st.get("release")
            if raw_release is not None and not isinstance(raw_release, str):
                raise AgentOutputValidationError(
                    f"Factory order_status 'release' must be a string for order {oid!r}."
                )
            raw_note = clean_st.get("note")
            if raw_note is not None and not isinstance(raw_note, str):
                raise AgentOutputValidationError(
                    f"Factory order_status 'note' must be a string for order {oid!r}."
                )

            state = raw_state.strip()
            stage = raw_stage if raw_stage is not None else None
            release = raw_release.strip() if raw_release is not None and raw_release.strip() else None
            note = raw_note if raw_note is not None else None

            if norm_state == "failed" and note == "Order not found.":
                self.memory_store.reconcile_outbox_action(
                    ob_id,
                    decision="requeue_retry",
                    downstream_idempotent=True,
                    verified_not_executed=True,
                    source=source,
                    ts_utc=now,
                    secrets=secrets,
                )
                outcomes.append(
                    {
                        "outbox_id": ob_id,
                        "order_id": oid,
                        "outcome": "requeued_verified_not_executed",
                        "factory_state": state,
                    }
                )
                continue

            factory_pid = (
                str(payload["factory_product_id"]).strip()
                if isinstance(payload.get("factory_product_id"), str)
                and payload["factory_product_id"].strip()
                else oid
            )
            product_id = str(payload.get("product_id") or "")
            bundle = self.business_config.get_active_bundle()
            prod_version = (
                bundle.get_product(product_id, allow_draft=True).version
                if product_id
                else None
            )

            if norm_state == "failed":
                err_msg = note or f"Week 2 order {oid!r} reported failed (stage={stage!r})."
                self.memory_store.reconcile_outbox_action(
                    ob_id,
                    decision="mark_failed",
                    error=err_msg,
                    source=source,
                    ts_utc=now,
                    secrets=secrets,
                )
                self._record_failure_escalation(
                    session_id=session_id,
                    order_id=oid,
                    prospect_id=str(payload.get("prospect_id") or ""),
                    product_id=product_id,
                    reason=err_msg,
                )
                self.memory_store.write_work_memory(
                    session_id=session_id,
                    work_key=f"pilot_order:{oid}",
                    kind="pilot_order",
                    prospect_id=str(payload.get("prospect_id") or "") or None,
                    product_id=product_id or None,
                    durable=True,
                    source=source,
                    ts_utc=now,
                    secrets=secrets,
                    value={
                        "order_id": oid,
                        "run_id": str(payload.get("run_id") or session_id),
                        "outbox_id": ob_id,
                        "approval_record_id": payload.get("approval_id"),
                        "prospect_id": payload.get("prospect_id"),
                        "company_id": payload.get("company_id"),
                        "product_id": product_id,
                        "product_version": prod_version,
                        "factory_product_id": factory_pid,
                        "channel_contract": "factory@1.0.0",
                        "factory_state": state,
                        "factory_stage": stage,
                        "release": release,
                        "note": note,
                        "delivery_completed": False,
                        "artifacts": [],
                        "reconciled_at_utc": now,
                    },
                )
                outcomes.append(
                    {
                        "outbox_id": ob_id,
                        "order_id": oid,
                        "outcome": "reconciled_failed_order",
                        "factory_state": state,
                        "release": release,
                        "delivery_completed": False,
                    }
                )
                continue

            delivery_completed = norm_state in {"live", "completed"} and release is not None
            reconciled_result = {
                "accepted": True,
                "product_id": factory_pid,
                "message": f"Reconciled existing Week 2 order (state={state!r}).",
                "reconciled": True,
                "factory_state": state,
                "release": release,
            }
            self.memory_store.reconcile_outbox_action(
                ob_id,
                decision="mark_completed",
                result=reconciled_result,
                step_name="pilot_order_submitted_queued",
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            self.approval_manager.consume_for_outbox(
                outbox_id=ob_id,
                execution_key=exec_key,
            )
            self.memory_store.write_work_memory(
                session_id=session_id,
                work_key=f"pilot_order:{oid}",
                kind="pilot_order",
                prospect_id=str(payload.get("prospect_id") or "") or None,
                product_id=product_id or None,
                durable=True,
                source=source,
                ts_utc=now,
                secrets=secrets,
                value={
                    "order_id": oid,
                    "run_id": str(payload.get("run_id") or session_id),
                    "outbox_id": ob_id,
                    "approval_record_id": payload.get("approval_id"),
                    "prospect_id": payload.get("prospect_id"),
                    "company_id": payload.get("company_id"),
                    "product_id": product_id,
                    "product_version": prod_version,
                    "factory_product_id": factory_pid,
                    "channel_contract": "factory@1.0.0",
                    "factory_state": state,
                    "factory_stage": stage,
                    "release": release,
                    "note": note,
                    "delivery_completed": delivery_completed,
                    "artifacts": [],
                    "reconciled_at_utc": now,
                },
            )
            outcomes.append(
                {
                    "outbox_id": ob_id,
                    "order_id": oid,
                    "outcome": "reconciled_existing_order",
                    "factory_state": state,
                    "release": release,
                    "delivery_completed": delivery_completed,
                }
            )
        return outcomes

    def handle_queue_status_update(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_pilot_agent(agent_id)
        try:
            args = QueueStatusUpdateInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(
                f"Invalid arguments for queue_status_update: {exc}"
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
        product = self._validate_live_product_and_limits(
            product_id=args.product_id,
            claim_ids=args.claim_ids,
            target_stack=args.target_stack,
            texts_to_scan=(args.status_summary,),
        )

        # Refuse claiming completed delivery unless persisted verified Factory state confirms it!
        if args.delivery_completed:
            latest = self._latest_pilot_orders_by_id(session_id).get(args.order_id.strip())
            if (
                latest is None
                or latest.get("delivery_completed") is not True
                or not isinstance(latest.get("release"), str)
                or not str(latest.get("release")).strip()
                or (args.release_ref and str(latest.get("release")).strip() != args.release_ref.strip())
            ):
                raise PolicyBlockedError(
                    f"Cannot queue completed delivery update for {args.order_id!r} without verified live/completed status and release artifact."
                )

        upd_key = (
            f"pilot_status:{_canonical_sha256({'session_id': session_id, 'idempotency_key': args.idempotency_key.strip()})[:16]}"
            if args.idempotency_key
            else f"pilot_status:{_canonical_sha256({'session_id': session_id, 'order_id': args.order_id, 'summary': args.status_summary, 'delivery_completed': args.delivery_completed})[:16]}"
        )
        upd_hash = _canonical_sha256(
            {
                "order_id": args.order_id.strip(),
                "prospect_id": args.prospect_id.strip(),
                "company_id": args.company_id.strip(),
                "recipient_handle": args.recipient_handle.strip().lower(),
                "product_id": product.product_id,
                "status_summary": args.status_summary.strip(),
                "delivery_completed": args.delivery_completed,
                "release_ref": args.release_ref,
            }
        )

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=upd_key,
            kind="pilot_status_update",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("upd_hash") != upd_hash:
                raise AgentOutputValidationError(
                    f"Conflicting queue_status_update payload for key {upd_key!r}."
                )
            return QueueStatusUpdateOutput(
                update_key=upd_key,
                entry_id=str(existing[-1]["entry_id"]),
                session_id=session_id,
                order_id=args.order_id.strip(),
                prospect_id=args.prospect_id.strip(),
                product_id=product.product_id,
                delivery_completed=args.delivery_completed,
                delivered=False,
                delivery_status="persisted_local_pending_delivery",
                created=False,
                replayed=True,
                recorded_at_utc=str(existing[-1]["ts_utc"]),
            ).model_dump(mode="json")

        now = self._now_fn()
        secrets = self._secrets()
        persisted = {
            "update_key": upd_key,
            "upd_hash": upd_hash,
            "order_id": args.order_id.strip(),
            "prospect_id": args.prospect_id.strip(),
            "company_id": args.company_id.strip(),
            "recipient_handle": args.recipient_handle.strip().lower(),
            "product_id": product.product_id,
            "status_summary": args.status_summary.strip(),
            "delivery_completed": args.delivery_completed,
            "release_ref": args.release_ref,
            "delivered": False,
            "delivery_status": "persisted_local_pending_delivery",
        }
        entry = self.memory_store.write_work_memory(
            session_id=session_id,
            work_key=upd_key,
            kind="pilot_status_update",
            value=persisted,
            source=PILOT_DELIVERY_AGENT_ID,
            prospect_id=args.prospect_id.strip(),
            product_id=product.product_id,
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        return QueueStatusUpdateOutput(
            update_key=upd_key,
            entry_id=str(entry["entry_id"]),
            session_id=session_id,
            order_id=args.order_id.strip(),
            prospect_id=args.prospect_id.strip(),
            product_id=product.product_id,
            delivery_completed=args.delivery_completed,
            delivered=False,
            delivery_status="persisted_local_pending_delivery",
            created=True,
            replayed=False,
            recorded_at_utc=str(entry["ts_utc"]),
        ).model_dump(mode="json")


def build_pilot_delivery_tool_dispatcher(
    *,
    business_config: BusinessConfigManager,
    policy_engine: PolicyEngine,
    memory_store: OperatorMemoryStore,
    approval_manager: ApprovalManager,
    operator_store: OperatorStore,
    runtime_registry: RuntimeStateRegistry | None = None,
    factory_transport: FactoryChannelTransport | None = None,
    outbox_dispatcher: OutboxDispatcher | None = None,
    text_scrubber: TextScrubber | None = None,
    now_fn: Callable[[], str] | None = None,
) -> ToolDispatcher:
    """Create a ToolDispatcher exposing ONLY Pilot Delivery Agent's three allowed tools."""
    toolkit = PilotDeliveryToolKit(
        business_config=business_config,
        memory_store=memory_store,
        approval_manager=approval_manager,
        policy_engine=policy_engine,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        factory_transport=factory_transport,
        outbox_dispatcher=outbox_dispatcher,
        text_scrubber=text_scrubber,
        now_fn=now_fn,
    )
    return ToolDispatcher(
        business_config=business_config,
        policy_engine=policy_engine,
        tool_handlers={
            "delivery_submit_order": toolkit.handle_delivery_submit_order,
            "delivery_order_status": toolkit.handle_delivery_order_status,
            "queue_status_update": toolkit.handle_queue_status_update,
        },
        tool_write_scopes={
            "delivery_submit_order": ("work",),
            "delivery_order_status": ("work",),
            "queue_status_update": ("work",),
        },
    )


# ---------------------------------------------------------------------------
# Trusted Supervisor Handoff (System-Level Only, NOT an Agent Tool)
# ---------------------------------------------------------------------------


class PilotSupervisorCoordinator:
    """Trusted runtime coordinator persisting Pilot Delivery -> Lead Agent handoffs."""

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
        """Verify that ``task_id`` exists in ``session_id`` and belongs to ``pilot-delivery-agent``."""
        task = self.memory_store.get_task(task_id)
        if task is None:
            raise AgentOutputValidationError(f"Unknown task_id {task_id!r} for pilot handoff.")
        if task.get("session_id") != session_id:
            raise PolicyBlockedError(
                f"Task {task_id!r} belongs to session {task.get('session_id')!r}, not {session_id!r}."
            )
        state = task.get("state")
        assigned_to = state.get("target_agent_id") if isinstance(state, Mapping) else None
        if assigned_to != PILOT_DELIVERY_AGENT_ID:
            raise PolicyBlockedError(
                f"Task ownership check failed: task {task_id!r} is assigned to {assigned_to!r}, not {PILOT_DELIVERY_AGENT_ID!r}."
            )
        return task

    def persist_pilot_handoff(
        self,
        *,
        session_id: str,
        task_id: str | None = None,
        prospect_id: str | None = None,
        company_id: str | None = None,
        product_id: str | None = None,
        order_ids: Sequence[str] = (),
        submitted_count: int = 0,
        delivery_completed: bool = False,
        escalation_needed: bool = False,
        summary: str = "Pilot delivery pass completed.",
        idempotency_key: str | None = None,
    ) -> PilotHandoffOutput:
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
        handoff_key = f"pilot_handoff:{_canonical_sha256(key_basis)[:16]}"

        canonical_payload = {
            "session_id": session_id,
            "task_id": task_id,
            "prospect_id": prospect_id,
            "company_id": company_id,
            "product_id": product_id,
            "order_ids": list(order_ids),
            "submitted_count": int(submitted_count),
            "delivery_completed": bool(delivery_completed),
            "escalation_needed": bool(escalation_needed),
            "summary": summary.strip(),
        }
        handoff_hash = _canonical_sha256(canonical_payload)

        existing = self.memory_store.list_work_memory(
            session_id,
            work_key=handoff_key,
            kind="pilot_handoff",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing:
            prev = existing[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("handoff_hash") != handoff_hash:
                raise AgentOutputValidationError(
                    f"Conflicting pilot handoff payload for key {handoff_key!r}."
                )
            current_task = self.memory_store.get_task(task_id) if task_id is not None else None
            return PilotHandoffOutput(
                handoff_key=handoff_key,
                task_id=task_id,
                task_status=str(current_task["status"]) if current_task else None,
                current_step=str(current_task["current_step"]) if current_task else None,
                session_id=session_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                order_ids=tuple(order_ids),
                submitted_count=int(submitted_count),
                delivery_completed=bool(delivery_completed),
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
                current_step="pilot_completed",
                completed_step="pilot_completed",
                state_updates={
                    "pilot_handoff_key": handoff_key,
                    "pilot_handoff_hash": handoff_hash,
                    "order_ids": list(order_ids),
                    "delivery_completed": bool(delivery_completed),
                    "escalation_needed": bool(escalation_needed),
                },
                work_record={
                    "work_key": handoff_key,
                    "kind": "pilot_handoff",
                    "prospect_id": prospect_id,
                    "product_id": product_id,
                    "durable": True,
                    "value": persisted_value,
                },
                source="supervisor:pilot_handoff",
                ts_utc=now,
                secrets=secrets,
            )
            completed_task = self.memory_store.complete_task(
                task_id,
                required_steps=("pilot_completed",),
                final_step="handoff_ready_for_lead",
                source="supervisor:pilot_handoff",
                ts_utc=now,
            )
            final_task_status = str(completed_task["status"])
            final_step = str(completed_task["current_step"])
        else:
            self.memory_store.write_work_memory(
                session_id=session_id,
                work_key=handoff_key,
                kind="pilot_handoff",
                value=persisted_value,
                source="supervisor:pilot_handoff",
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
            event_type="supervisor.pilot_handoff_recorded",
            entity_ref=handoff_key,
            payload=persisted_value,
            source="supervisor:pilot_handoff",
            ts_utc=now,
            secrets=secrets,
        )
        return PilotHandoffOutput(
            handoff_key=handoff_key,
            task_id=task_id,
            task_status=final_task_status,
            current_step=final_step,
            session_id=session_id,
            prospect_id=prospect_id,
            company_id=company_id,
            product_id=product_id,
            order_ids=tuple(order_ids),
            submitted_count=int(submitted_count),
            delivery_completed=bool(delivery_completed),
            escalation_needed=bool(escalation_needed),
            created=True,
            replayed=False,
            delivered=False,
            delivery_status="persisted_local_pending_lead_review",
            lead_executed_inline=False,
            recorded_at_utc=now,
        )


# ---------------------------------------------------------------------------
# PilotDeliveryAgentRunner
# ---------------------------------------------------------------------------


class PilotDeliveryAgentRunner:
    """Executes bounded Pilot Delivery Agent runs under policy, concurrency, and budget caps."""

    def __init__(
        self,
        *,
        context_assembler: ContextAssembler,
        tool_dispatcher: ToolDispatcher,
        model_client: ModelClient,
        budget_tracker: DailyBudgetTracker,
        supervisor: PilotSupervisorCoordinator | None = None,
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
        self.supervisor = supervisor or PilotSupervisorCoordinator(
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
        trigger: str = "pilot_approval_granted",
    ) -> PilotAgentRunOutput:
        bundle = self.context_assembler.business_config.get_active_bundle()
        agent = bundle.get_agent(PILOT_DELIVERY_AGENT_ID)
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

        effective_run_id = run_id or f"pilotrun-{uuid.uuid4().hex[:12]}"
        sim_day = self._sim_day_fn()

        turns: list[PilotAgentTurnOutput] = []
        all_tool_results: list[ToolExecutionResult] = []
        prior_turn_history: list[dict[str, Any]] = []
        total_cost = Decimal("0")
        completed = False
        final_summary = ""
        final_structured_output: dict[str, Any] = {}
        last_model_id = ""
        last_bundle_hash = bundle.version_info.bundle_hash
        last_company_id: str | None = None
        order_ids: list[str] = []
        submitted_count = 0
        delivery_completed = False
        escalation_needed = False

        for turn_index in range(1, effective_max_turns + 1):
            ctx = self.context_assembler.assemble(
                agent_id=PILOT_DELIVERY_AGENT_ID,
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
                "approved_pilot_orders": list(ctx.approved_pilot_orders),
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
                PILOT_DELIVERY_AGENT_ID,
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
                    agent_id=PILOT_DELIVERY_AGENT_ID,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    untrusted_origin=has_untrusted,
                )
                turn_results.append(res)
                all_tool_results.append(res)

                if res.tool_name == "delivery_submit_order":
                    last_company_id = str(res.output["company_id"])
                    oid = str(res.output["order_id"])
                    if oid not in order_ids:
                        order_ids.append(oid)
                    if res.output.get("executed_now") is True:
                        submitted_count += 1
                elif res.tool_name == "delivery_order_status":
                    oid = str(res.output["order_id"])
                    if oid not in order_ids:
                        order_ids.append(oid)
                    if res.output.get("delivery_completed") is True:
                        delivery_completed = True
                    if str(res.output.get("state", "")).lower() == "failed":
                        escalation_needed = True

            clean_summary = str(self._scrub(model_resp.summary))
            clean_structured = self._scrub(dict(model_resp.structured_output))
            if not isinstance(clean_structured, dict):
                clean_structured = {"value": clean_structured}

            turn_out = PilotAgentTurnOutput(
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
                    agent=PILOT_DELIVERY_AGENT_ID,
                    context_summary=str(
                        self._scrub(f"turn={turn_index} bundle={last_bundle_hash} prospect={prospect_id}")
                    ),
                    context_tokens=final_context_tokens,
                    model=last_model_id,
                    cost_usd=float(model_resp.actual_cost_usd),
                    action=",".join(r.tool_name for r in turn_results) or "pilot_delivery.plan",
                    reason=clean_summary,
                    metadata=safe_meta if isinstance(safe_meta, dict) else {"value": safe_meta},
                )

            explicit_done = clean_structured.get("done") is True
            if explicit_done or len(model_resp.tool_calls) == 0:
                completed = True
                break

        handoff_out: PilotHandoffOutput | None = None
        if auto_handoff and completed:
            handoff_out = self.supervisor.persist_pilot_handoff(
                session_id=session_id,
                task_id=task_id,
                prospect_id=prospect_id,
                company_id=last_company_id,
                product_id=product_id,
                order_ids=tuple(order_ids),
                submitted_count=submitted_count,
                delivery_completed=delivery_completed,
                escalation_needed=escalation_needed,
                summary=final_summary or "Pilot delivery pass completed.",
                idempotency_key=handoff_idempotency_key or (f"handoff:{effective_run_id}" if task_id is None else None),
            )

        return PilotAgentRunOutput(
            agent_id=PILOT_DELIVERY_AGENT_ID,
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
