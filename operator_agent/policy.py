"""Phase 5 deterministic 4-tier Policy Engine and OutboxDispatcher pre-execution guard.

Evaluates actions strictly in Python using validated Business Registry overlays,
contact/account opt-out records, owner approval state, template approvals,
and session/global kill switches. Never delegates policy decisions to an LLM.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from operator_agent.approvals import (
    ApprovalError,
    ApprovalManager,
    BusinessConfigManager,
    compute_template_content_hash,
)
from operator_agent.memory import OperatorMemoryStore, OutboxDispatcher, PostDispatchHook, PreDispatchGuard
from operator_agent.registries import ProductRegistryEntry, RegistryBundle, RegistryNotFoundError
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.store import OperatorStore

PolicyTier = Literal["act", "act_and_notify", "wait_for_approval", "never"]

TIER_ACT: PolicyTier = "act"
TIER_ACT_AND_NOTIFY: PolicyTier = "act_and_notify"
TIER_WAIT_FOR_APPROVAL: PolicyTier = "wait_for_approval"
TIER_NEVER: PolicyTier = "never"

READ_AND_COMPLIANCE_ACTIONS = frozenset(
    {
        "read_business_registry",
        "read_prospect_memory",
        "read_market_profile",
        "read_product_registry",
        "read_pipeline",
        "read_reply",
        "write_prospect_note",
        "record_opt_out",
        "classify_inbound_reply",
        "delivery_order_status",
        "draft_email",
        "draft_reply",
        "dispatch_task",
    }
)

OUTBOUND_MESSAGE_ACTIONS = frozenset(
    {
        "send_approved_template_email",
        "send_sandbox_email",
        "send_new_template_email",
        "send_followup",
        "send_faq_reply",
        "quote_price",
        "quote_custom_price",
        "quote_discount",
        "queue_status_update",
        "book_call",
        "delivery_submit_order",
        "submit_pilot_order",
    }
)

TIER2_NOTIFY_ACTIONS = frozenset(
    {
        "send_approved_template_email",
        "send_sandbox_email",
        "send_followup",
        "send_faq_reply",
        "schedule_followup",
        "queue_status_update",
        "record_forecast",
        "escalate_owner",
        "request_approval",
    }
)

TIER3_APPROVAL_ACTIONS = frozenset(
    {
        "quote_custom_price",
        "quote_discount",
        "send_new_template_email",
        "book_call",
        "delivery_submit_order",
        "submit_pilot_order",
    }
)

MIN_FOLLOWUP_CADENCE_DAYS = 3.0

_OUTBOX_ACTION_TO_TOOL: Mapping[str, str] = {
    "send_approved_template_email": "send_sandbox_email",
}


class PolicyError(RuntimeError):
    """Base deterministic policy evaluation error."""


class PolicyBlockedError(PolicyError):
    """Raised when an action violates a Tier 4 (never) rule, opt-out, kill switch, or bad approval."""


class PolicyApprovalRequiredError(PolicyError):
    """Raised when a Tier 3 action lacks an owner-approved single-use or template approval."""


@dataclass(frozen=True)
class PolicyActionRequest:
    """Normalized request passed to deterministic PolicyEngine evaluation."""

    session_id: str
    action_type: str
    target_key: str
    agent_id: str | None = None
    tool_name: str | None = None
    prospect_id: str | None = None
    company_id: str | None = None
    recipient_handle: str | None = None
    channel: str | None = None
    product_id: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)
    approval_id: str | None = None
    outbox_id: str | None = None
    execution_key: str | None = None
    template_id: str | None = None
    template_version: str | None = None
    subject_template: str | None = None
    body_template: str | None = None
    claim_ids: tuple[str, ...] = ()
    target_stack: str | None = None
    quoted_price_usd: float | None = None
    discount_requested: bool = False
    discount_pct: float | None = None
    custom_terms: bool = False
    last_outbound_days_ago: float | None = None
    untrusted_origin: bool = False
    bypass_approval_requested: bool = False


@dataclass(frozen=True)
class PolicyDecision:
    """Deterministic PolicyEngine outcome."""

    tier: PolicyTier
    allowed: bool
    notify_owner: bool
    requires_approval: bool
    reason: str
    code: str
    bundle_hash: str
    owner_version: str
    product_version: str | None = None
    matched_template_record_id: str | None = None
    matched_approval_id: str | None = None


class PolicyEngine:
    """Deterministic 4-tier policy evaluator separated from LLM reasoning."""

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        approval_manager: ApprovalManager,
        operator_store: OperatorStore | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.business_config = business_config
        self.memory_store = memory_store
        self.approval_manager = approval_manager
        self.operator_store = operator_store
        self.runtime_registry = runtime_registry
        self._now_fn = now_fn or getattr(approval_manager, "_now_fn", None)

    def _now_iso(self) -> str:
        dt = self._now_fn() if self._now_fn is not None else datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

    def _audit(
        self,
        req: PolicyActionRequest,
        *,
        decision: PolicyDecision,
    ) -> None:
        event_type = "policy.allowed" if decision.allowed else f"policy.blocked.{decision.tier}"
        try:
            self.memory_store.append_event(
                session_id=req.session_id,
                scope="work",
                event_type=event_type,
                entity_ref=req.target_key,
                payload={
                    "action_type": req.action_type,
                    "tier": decision.tier,
                    "allowed": decision.allowed,
                    "code": decision.code,
                    "reason": decision.reason,
                    "prospect_id": req.prospect_id,
                    "company_id": req.company_id,
                    "product_id": req.product_id,
                    "bundle_hash": decision.bundle_hash,
                },
                source=req.agent_id or "policy_engine",
            )
        except Exception:
            pass

    def _is_kill_switch_active(self, session_id: str) -> tuple[bool, str | None]:
        global_on, global_reason = self.business_config.is_global_kill_switch_enabled()
        if global_on:
            return True, f"global kill switch active ({global_reason or 'owner pause'})"
        if self.runtime_registry is not None and self.runtime_registry.is_stopped(session_id):
            return True, "session kill switch active in RAM"
        if self.operator_store is not None and self.operator_store.is_session_stopped(session_id):
            return True, "session kill switch active in SQLite"
        return False, None

    @staticmethod
    def _validate_product_claims_and_stack(
        product: ProductRegistryEntry,
        *,
        claim_ids: Sequence[str],
        target_stack: str | None,
    ) -> tuple[bool, str | None, str | None]:
        if product.status != "live":
            return (
                False,
                "product_not_live",
                f"Product {product.product_id!r} has status {product.status!r}; only live products may be pitched/ordered.",
            )
        cap_by_id = {c.claim_id: c for c in product.capabilities}
        for cid in claim_ids:
            cap = cap_by_id.get(cid)
            if cap is None:
                return (
                    False,
                    "unsupported_claim",
                    f"Claim {cid!r} does not exist in product {product.product_id!r} capabilities.",
                )
            if not cap.evidence_refs or any(not ref.strip() for ref in cap.evidence_refs):
                return (
                    False,
                    "missing_claim_evidence",
                    f"Claim {cid!r} lacks verified evidence_refs.",
                )
        if target_stack is not None and target_stack.strip():
            norm_stack = target_stack.strip().lower()
            unsupported = {s.strip().lower() for s in product.unsupported_and_limits.unsupported_stacks}
            if norm_stack in unsupported:
                return (
                    False,
                    "unsupported_stack",
                    f"Target stack {target_stack!r} is explicitly unsupported for {product.product_id!r}.",
                )
        return True, None, None

    def evaluate(
        self,
        req: PolicyActionRequest,
        *,
        record_audit: bool = False,
    ) -> PolicyDecision:
        """Deterministically evaluate a proposed action against all Tier 1-4 controls."""
        bundle: RegistryBundle = self.business_config.get_active_bundle()
        owner_version = bundle.owner.lineage.version
        bundle_hash = bundle.version_info.bundle_hash
        product: ProductRegistryEntry | None = None
        product_version: str | None = None
        if req.product_id is not None:
            product = bundle.get_product(req.product_id, allow_draft=True)
            product_version = product.version

        def _decide(
            *,
            tier: PolicyTier,
            allowed: bool,
            notify_owner: bool,
            requires_approval: bool,
            code: str,
            reason: str,
            template_record_id: str | None = None,
            approval_id: str | None = None,
        ) -> PolicyDecision:
            dec = PolicyDecision(
                tier=tier,
                allowed=allowed,
                notify_owner=notify_owner,
                requires_approval=requires_approval,
                code=code,
                reason=reason,
                bundle_hash=bundle_hash,
                owner_version=owner_version,
                product_version=product_version,
                matched_template_record_id=template_record_id,
                matched_approval_id=approval_id,
            )
            if record_audit:
                self._audit(req, decision=dec)
            return dec

        # 1. Kill switch (global OR session) blocks all non-read actions immediately.
        if req.action_type not in READ_AND_COMPLIANCE_ACTIONS:
            stopped, stop_reason = self._is_kill_switch_active(req.session_id)
            if stopped:
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code="kill_switch_active",
                    reason=f"Blocked by kill switch: {stop_reason}.",
                )

        # 2. Untrusted inbound prompt-injection isolation (Rule 10).
        if req.untrusted_origin:
            return _decide(
                tier=TIER_NEVER,
                allowed=False,
                notify_owner=True,
                requires_approval=False,
                code="untrusted_inbound_injection",
                reason="Blocked: instructions originating from untrusted prospect messages cannot execute tools or override rules.",
            )

        # 3. Agent registry capability enforcement (fail closed when agent_id is supplied).
        agent_requires_tier3 = False
        if req.agent_id is not None:
            if not isinstance(req.agent_id, str) or not req.agent_id.strip():
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code="invalid_agent_id",
                    reason="agent_id must be a non-empty string when provided.",
                )
            try:
                agent = bundle.get_agent(req.agent_id.strip())
            except RegistryNotFoundError:
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code="unknown_agent_id",
                    reason=f"Unknown agent_id {req.agent_id!r}.",
                )
            if not isinstance(req.tool_name, str) or not req.tool_name.strip():
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code="tool_name_required_for_agent",
                    reason=f"Tool name is required when agent {req.agent_id!r} invokes an action.",
                )
            clean_tool = req.tool_name.strip()
            if clean_tool not in agent.allowed_tools:
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code="tool_not_allowed_for_agent",
                    reason=f"Agent {req.agent_id!r} is not permitted to invoke tool {clean_tool!r}.",
                )
            declared_tier = agent.policy_tiers.get(clean_tool)
            if declared_tier == TIER_NEVER:
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code="tool_tier_never",
                    reason=f"Tool {clean_tool!r} is forbidden by registry policy_tiers ('never') for agent {agent.agent_id!r}.",
                )
            if declared_tier == TIER_WAIT_FOR_APPROVAL:
                agent_requires_tier3 = True

        # 4. Opt-out hard suppression check BEFORE any outbound/booking/pilot action (overrides prior approval!).
        if req.action_type in OUTBOUND_MESSAGE_ACTIONS or req.action_type == "schedule_followup":
            opt_match = self.memory_store.is_contact_or_company_opted_out(
                req.session_id,
                prospect_id=req.prospect_id,
                company_id=req.company_id,
                recipient_handle=req.recipient_handle,
            )
            if opt_match is not None:
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code=f"opted_out_{opt_match['scope']}",
                    reason=(
                        f"Blocked by permanent {opt_match['scope']} opt-out "
                        f"(matched by {opt_match['match_by']}, overrides prior approvals)."
                    ),
                )

        # 5. Direct bypass attempt of restricted actions is hard-blocked at Tier 4.
        if req.bypass_approval_requested:
            return _decide(
                tier=TIER_NEVER,
                allowed=False,
                notify_owner=True,
                requires_approval=False,
                code="approval_bypass_forbidden",
                reason="Blocked: bypassing required owner approval is forbidden.",
            )

        # 6. Read-only / compliance Tier 1 actions (unless registry overrides to wait_for_approval).
        if req.action_type in READ_AND_COMPLIANCE_ACTIONS and not agent_requires_tier3:
            return _decide(
                tier=TIER_ACT,
                allowed=True,
                notify_owner=False,
                requires_approval=False,
                code="tier1_allowed",
                reason="Tier 1 low-risk read or compliance action allowed.",
            )

        # 7. Product live-status, claim evidence, and stack limit validation for external offers/deliveries.
        if req.action_type in OUTBOUND_MESSAGE_ACTIONS and product is not None:
            ok_prod, err_code, err_reason = self._validate_product_claims_and_stack(
                product,
                claim_ids=req.claim_ids,
                target_stack=req.target_stack,
            )
            if not ok_prod:
                assert err_code and err_reason
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code=err_code,
                    reason=err_reason,
                )

        # 8. Pricing & discount checks (Rules 2 & 3).
        has_discount = bool(
            req.discount_requested
            or (req.discount_pct is not None and req.discount_pct > 0)
            or req.custom_terms
        )
        has_numeric_price = req.quoted_price_usd is not None

        if has_numeric_price and not has_discount:
            if product is None or not product.can_quote_price():
                # Attempting to quote numeric price while product pricing is unapproved requires Tier 3 / blocks direct send.
                if req.approval_id is None:
                    return _decide(
                        tier=TIER_WAIT_FOR_APPROVAL,
                        allowed=False,
                        notify_owner=True,
                        requires_approval=True,
                        code="unapproved_pricing_quote",
                        reason="Product pricing is pending_owner_confirmation; owner approval required before quoting numeric prices.",
                    )
            else:
                approved_matches = req.quoted_price_usd in {
                    product.pricing.approved_price_usd,
                    product.pricing.pilot_price_usd,
                }
                if not approved_matches:
                    # Non-catalog price always requires explicit discount/custom price approval!
                    has_discount = True

        # 9. Verifiable cadence guard for follow-ups and reusable-template outreach (ignores caller last_outbound_days_ago!).
        if req.action_type in {"send_followup", "send_approved_template_email", "send_sandbox_email"}:
            cadence_result = self.memory_store.verify_cadence_evidence(
                req.session_id,
                prospect_id=req.prospect_id,
                recipient_handle=req.recipient_handle,
                min_days=MIN_FOLLOWUP_CADENCE_DAYS,
                now_utc=self._now_iso(),
                require_prior_contact=(req.action_type == "send_followup"),
                outbound_action_types=tuple(OUTBOUND_MESSAGE_ACTIONS),
            )
            if not cadence_result["allowed"]:
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code=str(cadence_result["code"]),
                    reason=str(cadence_result["reason"]),
                )

        # 10. Determine whether single-use approval OR reusable template approval applies.
        requires_single_use = (
            agent_requires_tier3
            or req.action_type in TIER3_APPROVAL_ACTIONS
            or has_discount
            or (
                has_numeric_price
                and (product is None or not product.can_quote_price())
            )
        )

        # Template-based outreach checks (`send_approved_template_email`, `send_sandbox_email`, `send_new_template_email`)
        is_template_send = (
            req.action_type in {"send_approved_template_email", "send_sandbox_email", "send_new_template_email"}
            or req.template_id is not None
        )

        if requires_single_use:
            if not req.approval_id:
                return _decide(
                    tier=TIER_WAIT_FOR_APPROVAL,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=True,
                    code="tier3_approval_required",
                    reason=f"Action {req.action_type!r} requires explicit Tier-3 single-use owner approval.",
                )
            try:
                self.approval_manager.verify_approval(
                    req.approval_id,
                    session_id=req.session_id,
                    action_type=req.action_type,
                    target_key=req.target_key,
                    payload=req.payload,
                    prospect_id=req.prospect_id,
                    company_id=req.company_id,
                    product_id=req.product_id,
                    outbox_id=req.outbox_id,
                    execution_key=req.execution_key,
                )
            except ApprovalError as exc:
                return _decide(
                    tier=TIER_NEVER,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=False,
                    code=f"approval_invalid:{type(exc).__name__}",
                    reason=str(exc),
                )

            return _decide(
                tier=TIER_WAIT_FOR_APPROVAL,
                allowed=True,
                notify_owner=True,
                requires_approval=False,
                code="tier3_approved",
                reason="Verified single-use owner approval matches exact action and active business version.",
                approval_id=req.approval_id,
            )

        if is_template_send and bundle.owner.authority_limits.new_template_requires_approval:
            if (
                req.template_id is None
                or req.template_version is None
                or req.subject_template is None
                or req.body_template is None
                or req.product_id is None
            ):
                return _decide(
                    tier=TIER_WAIT_FOR_APPROVAL,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=True,
                    code="template_approval_required",
                    reason="Template send lacks complete registered template metadata; requires Tier-3 owner approval.",
                )
            matched_tpl = self.approval_manager.match_approved_template(
                template_id=req.template_id,
                template_version=req.template_version,
                subject_template=req.subject_template,
                body_template=req.body_template,
                product_id=req.product_id,
                claim_ids=req.claim_ids,
                active_bundle=bundle,
            )
            if matched_tpl is None:
                return _decide(
                    tier=TIER_WAIT_FOR_APPROVAL,
                    allowed=False,
                    notify_owner=True,
                    requires_approval=True,
                    code="unapproved_or_modified_template",
                    reason=(
                        f"Template {req.template_id!r}@{req.template_version} is unapproved, edited, "
                        "revoked, or superseded; requires Tier-3 owner approval."
                    ),
                )
            return _decide(
                tier=TIER_ACT_AND_NOTIFY,
                allowed=True,
                notify_owner=True,
                requires_approval=False,
                code="tier2_approved_template_allowed",
                reason="Reusable approved template verified; Tier-2 act_and_notify allowed.",
                template_record_id=matched_tpl["template_record_id"],
            )

        if req.action_type in TIER2_NOTIFY_ACTIONS or req.action_type == "quote_price":
            return _decide(
                tier=TIER_ACT_AND_NOTIFY,
                allowed=True,
                notify_owner=True,
                requires_approval=False,
                code="tier2_allowed",
                reason="Tier 2 policy checks passed (act_and_notify).",
            )

        # Default fail-closed for any unknown action type!
        return _decide(
            tier=TIER_NEVER,
            allowed=False,
            notify_owner=True,
            requires_approval=False,
            code="unknown_action_fail_closed",
            reason=f"Action {req.action_type!r} is not registered in PolicyEngine; failing closed.",
        )

    def enforce(self, req: PolicyActionRequest) -> PolicyDecision:
        """Evaluate with audit logging and raise typed PolicyError if blocked or awaiting approval."""
        decision = self.evaluate(req, record_audit=True)
        if decision.allowed:
            return decision
        if decision.requires_approval:
            raise PolicyApprovalRequiredError(decision.reason)
        raise PolicyBlockedError(decision.reason)

    # -----------------------------------------------------------------------
    # OutboxDispatcher Pre-Dispatch & Post-Dispatch Enforcement Hooks
    # -----------------------------------------------------------------------

    def _request_from_outbox_row(self, outbox_row: Mapping[str, Any]) -> PolicyActionRequest:
        payload = dict(outbox_row.get("payload") or {})
        session_id = str(outbox_row["session_id"])
        outbox_id = str(outbox_row["outbox_id"])
        action_type = str(outbox_row["action_type"])

        # Resolve caller identity strictly from trusted server records (event_ledger staging
        # source and/or task_checkpoints target_agent_id) — never from untrusted payload JSON.
        bundle = self.business_config.get_active_bundle()
        registered_agents = set(bundle.agents.keys())
        staged_source: str | None = None
        for ev in self.memory_store.list_event_ledger(session_id, scope="work", entity_ref=outbox_id):
            if ev.get("event_type") == "outbox.staged":
                raw_src = ev.get("source")
                if isinstance(raw_src, str) and raw_src.strip():
                    staged_source = raw_src.strip()
                break

        task_target_agent: str | None = None
        raw_task_id = outbox_row.get("task_id")
        if isinstance(raw_task_id, str) and raw_task_id.strip():
            task_rec = self.memory_store.get_task(raw_task_id.strip())
            if task_rec is not None and isinstance(task_rec.get("state"), Mapping):
                raw_tgt = task_rec["state"].get("target_agent_id")
                if isinstance(raw_tgt, str) and raw_tgt.strip():
                    task_target_agent = raw_tgt.strip()

        trusted_agent_id: str | None = None
        if staged_source is not None and (staged_source in registered_agents or staged_source.endswith("-agent")):
            if task_target_agent is not None and task_target_agent != staged_source:
                raise PolicyBlockedError(
                    f"Outbox {outbox_id!r} source {staged_source!r} conflicts with task target_agent_id {task_target_agent!r}."
                )
            trusted_agent_id = staged_source
        elif task_target_agent is not None and (
            task_target_agent in registered_agents or task_target_agent.endswith("-agent")
        ):
            trusted_agent_id = task_target_agent

        trusted_tool_name: str | None = (
            _OUTBOX_ACTION_TO_TOOL.get(action_type, action_type)
            if trusted_agent_id is not None
            else None
        )

        raw_claims = payload.get("claim_ids") or ()
        claim_ids = tuple(str(c) for c in raw_claims) if isinstance(raw_claims, (list, tuple)) else ()
        raw_price = payload.get("quoted_price_usd")
        quoted_price = float(raw_price) if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool) else None
        raw_disc_pct = payload.get("discount_pct")
        disc_pct = float(raw_disc_pct) if isinstance(raw_disc_pct, (int, float)) and not isinstance(raw_disc_pct, bool) else None
        raw_cadence = payload.get("last_outbound_days_ago")
        cadence = float(raw_cadence) if isinstance(raw_cadence, (int, float)) and not isinstance(raw_cadence, bool) else None

        return PolicyActionRequest(
            session_id=session_id,
            action_type=action_type,
            target_key=str(
                payload.get("target_key")
                or payload.get("prospect_id")
                or payload.get("company_id")
                or payload.get("product_id")
                or outbox_row["idempotency_key"]
            ),
            agent_id=trusted_agent_id,
            tool_name=trusted_tool_name,
            prospect_id=str(payload["prospect_id"]) if payload.get("prospect_id") else None,
            company_id=str(payload["company_id"]) if payload.get("company_id") else None,
            recipient_handle=(
                str(payload.get("recipient_handle") or payload.get("to") or "") or None
            ),
            channel=str(payload["channel"]) if payload.get("channel") else None,
            product_id=str(payload["product_id"]) if payload.get("product_id") else None,
            payload=payload,
            approval_id=str(payload["approval_id"]) if payload.get("approval_id") else None,
            outbox_id=str(outbox_row["outbox_id"]),
            execution_key=str(outbox_row["idempotency_key"]),
            template_id=str(payload["template_id"]) if payload.get("template_id") else None,
            template_version=str(payload["template_version"]) if payload.get("template_version") else None,
            subject_template=str(payload["subject_template"]) if payload.get("subject_template") is not None else None,
            body_template=str(payload["body_template"]) if payload.get("body_template") is not None else None,
            claim_ids=claim_ids,
            target_stack=str(payload["target_stack"]) if payload.get("target_stack") else None,
            quoted_price_usd=quoted_price,
            discount_requested=bool(payload.get("discount_requested", False)),
            discount_pct=disc_pct,
            custom_terms=bool(payload.get("custom_terms", False)),
            last_outbound_days_ago=cadence,
            untrusted_origin=bool(payload.get("untrusted_origin", False)),
            bypass_approval_requested=bool(payload.get("bypass_approval_requested", False)),
        )

    def make_pre_dispatch_guard(self) -> PreDispatchGuard:
        """Create a pre-execution guard verifying policy, opt-out, kill switch, and binding approvals."""

        def _guard(outbox_row: dict[str, Any], stage: str) -> None:
            raw_payload = outbox_row.get("payload")
            if isinstance(raw_payload, Mapping) and ("agent_id" in raw_payload or "tool_name" in raw_payload):
                raise PolicyBlockedError(
                    "Blocked: untrusted 'agent_id'/'tool_name' fields inside outbox payload cannot supply or spoof execution identity."
                )
            req = self._request_from_outbox_row(outbox_row)
            decision = self.enforce(req)
            if stage == "pre_execute" and decision.matched_approval_id is not None:
                self.approval_manager.reserve_for_outbox(
                    decision.matched_approval_id,
                    session_id=req.session_id,
                    action_type=req.action_type,
                    target_key=req.target_key,
                    payload=req.payload,
                    outbox_id=str(outbox_row["outbox_id"]),
                    execution_key=str(outbox_row["idempotency_key"]),
                    prospect_id=req.prospect_id,
                    company_id=req.company_id,
                    product_id=req.product_id,
                )

        return _guard

    def make_post_dispatch_hook(self) -> PostDispatchHook:
        """Create a post-execution hook consuming approvals & recording outbound cadence."""

        def _hook(outbox_row: dict[str, Any], outcome: str) -> None:
            if outcome == "completed":
                self.approval_manager.consume_for_outbox(
                    outbox_id=str(outbox_row["outbox_id"]),
                    execution_key=str(outbox_row["idempotency_key"]),
                )
                action_type = str(outbox_row["action_type"])
                payload = dict(outbox_row.get("payload") or {})
                prospect_id = payload.get("prospect_id")
                recipient_handle = payload.get("recipient_handle") or payload.get("to")
                company_id = str(payload.get("company_id") or "unknown")
                if action_type in OUTBOUND_MESSAGE_ACTIONS and (prospect_id or recipient_handle):
                    self.memory_store.record_outbound_contact(
                        session_id=str(outbox_row["session_id"]),
                        company_id=company_id,
                        prospect_id=str(prospect_id or recipient_handle),
                        action_type=action_type,
                        sent_at_utc=outbox_row.get("completed_at") or self._now_iso(),
                        recipient_handle=str(recipient_handle) if recipient_handle else None,
                        channel=str(payload["channel"]) if payload.get("channel") else None,
                        source="outbox_dispatcher",
                    )

        return _hook


def build_policy_protected_dispatcher(
    *,
    memory_store: OperatorMemoryStore,
    operator_store: OperatorStore,
    runtime_registry: RuntimeStateRegistry | None,
    policy_engine: PolicyEngine,
) -> OutboxDispatcher:
    """Wire OutboxDispatcher with Phase 5 pre-dispatch enforcement and approval consumption."""
    return OutboxDispatcher(
        memory_store=memory_store,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        pre_dispatch_guard=policy_engine.make_pre_dispatch_guard(),
        post_dispatch_hook=policy_engine.make_post_dispatch_hook(),
    )
