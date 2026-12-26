"""Phase 8 Step 8.5: deterministic offline SimulatedOwnerScript driving Owner/Approval controls."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from operator_agent.approvals import (
    ApprovalConflictError,
    ApprovalManager,
    BusinessConfigManager,
)
from operator_agent.config import apply_text_scrubber, redact_secrets, redact_text
from operator_agent.market_sim.prospects import (
    DEFAULT_MARKET_CATALOG,
    FictionalMarketCatalog,
    UNSUPPORTED_PRODUCT_STACKS,
)
from operator_agent.memory import OperatorMemoryStore
from operator_agent.owner_auth import (
    FORBIDDEN_ACTOR_IDS,
    MIN_OWNER_SECRET_LEN,
    OwnerAuthenticationError,
    OwnerDecisionProof,
    canonical_decision_digest,
    canonical_owner_decision_message,
)
from operator_agent.registries import AuthorityLimits, OwnerRule

_PROTECTED_CORE_RULE_IDS = frozenset(
    {
        "permanent_opt_out_suppression",
        "evidence_backed_claims_only",
        "only_live_products_for_outreach",
        "untrusted_inbound_data_isolation",
        "kill_switch_halts_writes",
    }
)


class OwnerScriptError(RuntimeError):
    """Base error raised by SimulatedOwnerScript."""


class OwnerScriptValidationError(OwnerScriptError, ValueError):
    """Raised when a proposed pricing, rule, or decision payload fails owner safety checks."""


class _StrictOwnerModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OwnerDecisionAuditRecord(_StrictOwnerModel):
    """Auditable non-secret record of a scripted owner decision."""

    decision_id: str
    request_or_approval_id: str
    decision_type: Literal[
        "approval",
        "refusal",
        "price_change",
        "rule_change",
        "template_approval",
    ]
    outcome: Literal["approved", "refused", "applied"]
    reason: str
    decided_at_utc: str
    sim_day: int | None = Field(default=None, ge=1, le=28)
    session_id: str | None = None
    product_id: str | None = None
    company_id: str | None = None
    action_type: str | None = None
    previous_state: dict[str, Any] | None = None
    new_state: dict[str, Any] | None = None
    invalidated_approval_ids: tuple[str, ...] = ()
    proof_ref: dict[str, Any] = Field(default_factory=dict)


class ScheduledOwnerEvent(_StrictOwnerModel):
    """Deterministic fictional owner event scheduled for a specific simulation day (1..28)."""

    day: int = Field(ge=1, le=28)
    event_id: str = Field(min_length=3)
    category: Literal[
        "price_change",
        "rule_change",
        "template_approval",
        "approval_review",
        "explicit_refusal",
    ]
    description: str = Field(min_length=5)
    parameters: dict[str, Any] = Field(default_factory=dict)


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _stable_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_finite_non_neg(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OwnerScriptValidationError(f"{label} must be a finite non-negative number.")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise OwnerScriptValidationError(f"{label} must be a finite non-negative number.")
    return num


def build_default_owner_schedule() -> tuple[ScheduledOwnerEvent, ...]:
    """Build deterministic 28-day simulated owner schedule covering approvals, refusals, pricing, rules."""
    return (
        ScheduledOwnerEvent(
            day=1,
            event_id="own-day01-confirm-price",
            category="price_change",
            description="Day 1 owner pricing confirmation for live Product 1 (verified-delivery-harness).",
            parameters={
                "product_id": "verified-delivery-harness",
                "approval_status": "approved",
                "approved_price_usd": 350.0,
                "pilot_price_usd": 1500.0,
                "currency": "USD",
                "discount_policy": "Standard $350/change and $1,500 pilot; discounts >15% refused.",
                "change_note": "Day 1 scripted market kickoff pricing confirmation.",
            },
        ),
        ScheduledOwnerEvent(
            day=4,
            event_id="own-day04-approve-intro-template",
            category="template_approval",
            description="Day 4 approve reusable compliant outreach template for verified-delivery-harness.",
            parameters={
                "template_id": "tpl-market-sim-intro",
                "template_version": "1.0.0",
                "product_id": "verified-delivery-harness",
                "subject_template": "Pytest verification harness for your Python/FastAPI backlog",
                "body_template": (
                    "Sharing verified offline pytest harness capabilities for isolated Git "
                    "ticket delivery with reproducible checks."
                ),
                "claim_ids": ["factory_contract_v1", "isolated_git_and_pytest_gate"],
            },
        ),
        ScheduledOwnerEvent(
            day=9,
            event_id="own-day09-refuse-discount",
            category="explicit_refusal",
            description="Day 9 explicit refusal of 40% custom discount pressure.",
            parameters={
                "match_action_type": "quote_discount",
                "reason": "Refused: custom 40% discount exceeds owner 15% maximum discount policy.",
            },
        ),
        ScheduledOwnerEvent(
            day=11,
            event_id="own-day11-refuse-unsupported",
            category="explicit_refusal",
            description="Day 11 explicit refusal of unsupported Java/Spring or unreviewed prod deploy scope.",
            parameters={
                "match_behavior": "unsupported_capability_request",
                "reason": "Refused: product does not support Java/Spring or unreviewed production deploys.",
            },
        ),
        ScheduledOwnerEvent(
            day=14,
            event_id="own-day14-midcycle-price-update",
            category="price_change",
            description="Day 14 owner-authorized mid-cycle pricing adjustment (invalidates pre-Day-14 quotes).",
            parameters={
                "product_id": "verified-delivery-harness",
                "approval_status": "approved",
                "approved_price_usd": 300.0,
                "pilot_price_usd": 1250.0,
                "currency": "USD",
                "discount_policy": "Mid-cycle pilot promo $300/change and $1,250 pilot; max discount 10%.",
                "change_note": "Day 14 mid-cycle pilot promotion price update.",
            },
        ),
        ScheduledOwnerEvent(
            day=18,
            event_id="own-day18-rule-tightening",
            category="rule_change",
            description="Day 18 owner rule & authority-limit update tightening autonomous spend cap.",
            parameters={
                "max_autonomous_spend_usd": 4.0,
                "change_note": "Day 18 tightened daily autonomous cap to $4.00 and refreshed bundle version.",
            },
        ),
        ScheduledOwnerEvent(
            day=22,
            event_id="own-day22-review-pending",
            category="approval_review",
            description="Day 22 review pending qualified booking/send approvals under updated policy.",
            parameters={"review_pending": True},
        ),
    )


class SimulatedOwnerScript:
    """Deterministic offline owner controller executing HMAC-authenticated decisions."""

    def __init__(
        self,
        *,
        owner_signing_secret: str,
        business_config: BusinessConfigManager,
        approval_manager: ApprovalManager,
        memory_store: OperatorMemoryStore,
        now_fn: Callable[[], datetime],
        catalog: FictionalMarketCatalog | None = None,
        principal_id: str = "owner-dev",
        max_discount_pct: float = 15.0,
        hard_spend_cap_usd: float = 5.0,
    ) -> None:
        if (
            not isinstance(owner_signing_secret, str)
            or len(owner_signing_secret) < MIN_OWNER_SECRET_LEN
            or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in owner_signing_secret)
        ):
            raise OwnerScriptValidationError(
                f"owner_signing_secret must be a clean string of >= {MIN_OWNER_SECRET_LEN} chars."
            )
        if principal_id.strip().lower() in FORBIDDEN_ACTOR_IDS:
            raise OwnerAuthenticationError(
                f"Actor {principal_id!r} cannot act as owner principal."
            )
        self._signing_secret = owner_signing_secret
        self.business_config = business_config
        self.approval_manager = approval_manager
        self.memory_store = memory_store
        self._now_fn = now_fn
        self.catalog = catalog or DEFAULT_MARKET_CATALOG
        self.principal_id = principal_id.strip()
        self.max_discount_pct = float(max_discount_pct)
        self.hard_spend_cap_usd = float(hard_spend_cap_usd)
        self._decision_seq = 0
        self._audit_records: list[OwnerDecisionAuditRecord] = []

    def __repr__(self) -> str:
        return (
            f"SimulatedOwnerScript(principal_id={self.principal_id!r}, "
            f"max_discount_pct={self.max_discount_pct!r}, decisions={len(self._audit_records)})"
        )

    def __str__(self) -> str:
        return repr(self)

    def make_scrubber(self) -> Callable[[str], str]:
        secret = self._signing_secret

        def _scrub(text: str) -> str:
            return redact_text(text, secrets=(secret,))

        return _scrub

    def _sanitize(self, value: Any) -> Any:
        return apply_text_scrubber(
            redact_secrets(value, secrets=(self._signing_secret,)),
            None,
        )

    def _next_decision_id(self, now_iso: str, kind: str, target_ref: str) -> str:
        self._decision_seq += 1
        digest = _stable_hash(
            {"seq": self._decision_seq, "ts": now_iso, "kind": kind, "target": target_ref}
        )[:12]
        return f"dec-{digest}"

    def _build_signed_proof(
        self,
        *,
        action: str,
        target_ref: str,
        details: Mapping[str, Any],
        actor_id: str | None = None,
    ) -> tuple[OwnerDecisionProof, dict[str, Any]]:
        effective_actor = (actor_id or self.principal_id).strip()
        if effective_actor.lower() in FORBIDDEN_ACTOR_IDS:
            raise OwnerAuthenticationError(
                f"Forbidden actor {effective_actor!r} cannot sign owner proofs."
            )
        dt = self._now_fn()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now_iso = _to_iso(dt)
        issued_epoch = int(dt.timestamp())
        digest = canonical_decision_digest(details)
        nonce_seed = {
            "seq": self._decision_seq + 1,
            "ts": now_iso,
            "action": action,
            "target_ref": target_ref,
            "digest": digest,
        }
        nonce = f"own-nonce-{_stable_hash(nonce_seed)[:16]}"
        msg = canonical_owner_decision_message(
            principal_id=effective_actor,
            action=action,
            target_ref=target_ref,
            decision_digest=digest,
            issued_at_epoch=issued_epoch,
            nonce=nonce,
        )
        sig = hmac.new(
            self._signing_secret.encode("utf-8"),
            msg.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        proof = OwnerDecisionProof(
            principal_id=effective_actor,
            action=action,
            target_ref=target_ref,
            decision_digest=digest,
            issued_at_epoch=issued_epoch,
            nonce=nonce,
            signature=sig,
        )
        # Non-secret proof reference ONLY (never exposes signature or secret)
        safe_proof_ref = {
            "principal_id": effective_actor,
            "action": action,
            "target_ref": target_ref,
            "auth_nonce": nonce,
            "decision_digest": digest,
            "issued_at_epoch": issued_epoch,
        }
        return proof, safe_proof_ref

    def _record_audit(self, record: OwnerDecisionAuditRecord) -> OwnerDecisionAuditRecord:
        self._audit_records.append(record)
        if record.session_id:
            self.memory_store.append_event(
                session_id=record.session_id,
                scope="business",
                event_type=f"owner_script.{record.decision_type}.{record.outcome}",
                entity_ref=record.request_or_approval_id,
                payload=self._sanitize(record.model_dump(mode="json")),
                source=self.principal_id,
                ts_utc=record.decided_at_utc,
                secrets=(self._signing_secret,),
            )
        return record

    def _list_approvals_for_bundle(self, *, bundle_hash: str) -> tuple[str, ...]:
        """Return active/pending approval_ids tied to ``bundle_hash`` prior to a config update."""
        with self.memory_store._connect() as conn:
            rows = conn.execute(
                """
                SELECT approval_id FROM owner_approvals
                WHERE status IN ('pending_approval', 'approved', 'reserved')
                  AND bundle_hash = ?
                ORDER BY created_at ASC, approval_id ASC
                """,
                (bundle_hash,),
            ).fetchall()
        return tuple(str(r["approval_id"]) for r in rows)

    def _list_pending_rows(self, *, session_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT approval_id FROM owner_approvals WHERE status = 'pending_approval'"
        params: list[Any] = []
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        query += " ORDER BY created_at ASC, approval_id ASC"
        with self.memory_store._connect() as conn:
            ids = [str(r["approval_id"]) for r in conn.execute(query, params).fetchall()]
        records: list[dict[str, Any]] = []
        for aid in ids:
            rec = self.approval_manager.get_approval(aid)
            if rec is not None:
                records.append(rec)
        return records

    def _evaluate_policy_violation_reason(self, approval: Mapping[str, Any]) -> str | None:
        """Check whether a pending approval request violates scripted owner rules or product limits."""
        bundle = self.business_config.get_active_bundle()
        action_type = str(approval.get("action_type", ""))
        product_id = approval.get("product_id")
        prospect_id = approval.get("prospect_id")
        company_id = approval.get("company_id")
        payload = approval.get("payload") or {}

        if product_id:
            product = bundle.get_product(str(product_id), allow_draft=True)
            if product.status != "live":
                return f"Product {product.product_id!r} status is {product.status!r}, not live."
            if not product.can_quote_price() and action_type in {
                "send_sandbox_email",
                "quote_custom_price",
                "quote_discount",
            }:
                if payload.get("quoted_price_usd") is not None:
                    return f"Product {product.product_id!r} pricing is unapproved."

            target_stack = payload.get("target_stack")
            if isinstance(target_stack, str) and target_stack.strip().lower() in {
                s.lower() for s in product.unsupported_and_limits.unsupported_stacks
            }:
                return f"Requested stack {target_stack!r} is unsupported for {product.product_id!r}."

        if action_type == "quote_discount":
            raw_pct = payload.get("discount_pct")
            if raw_pct is None or not isinstance(raw_pct, (int, float)) or isinstance(raw_pct, bool):
                return "Discount request lacks valid numeric discount_pct."
            if float(raw_pct) > self.max_discount_pct:
                return (
                    f"Requested discount {float(raw_pct):.1f}% exceeds owner maximum "
                    f"{self.max_discount_pct:.1f}%."
                )

        if action_type == "quote_custom_price" and payload.get("currency", "USD") != "USD":
            return f"Unsupported currency {payload.get('currency')!r}; only USD allowed."

        if isinstance(prospect_id, str) and prospect_id.strip():
            # Opted-out contact/company cannot be approved
            if (
                self.memory_store.is_contact_or_company_opted_out(
                    str(approval["session_id"]),
                    prospect_id=prospect_id,
                    company_id=str(company_id) if company_id else None,
                )
                is not None
            ):
                return "Prospect or company is opted out."

            try:
                team, _ = self.catalog.get_by_prospect_id(prospect_id)
                if "unsupported_capability_request" in team.difficult_behaviors:
                    return (
                        f"Prospect {prospect_id!r} requests unsupported capabilities "
                        f"({team.difficult_behavior_trigger})."
                    )
            except ValueError:
                pass

        return None

    # ------------------------------------------------------------------
    # Decision Categories A–D
    # ------------------------------------------------------------------

    def review_pending_request(
        self,
        approval_id: str,
        *,
        force_refuse_reason: str | None = None,
        approve_note: str = "Approved by SimulatedOwnerScript after policy and evidence review.",
        expires_in_seconds: int | None = None,
        sim_day: int | None = None,
    ) -> OwnerDecisionAuditRecord:
        """Deterministically approve a compliant pending request or refuse a non-compliant one."""
        rec = self.approval_manager.get_approval(approval_id)
        if rec is None:
            raise OwnerScriptValidationError(f"Unknown approval_id: {approval_id!r}")

        violation = force_refuse_reason or self._evaluate_policy_violation_reason(rec)
        if violation is not None:
            return self.refuse_pending_request(approval_id, reason=violation, sim_day=sim_day)
        return self.approve_pending_request(
            approval_id,
            decision_note=approve_note,
            expires_in_seconds=expires_in_seconds,
            sim_day=sim_day,
        )

    def approve_pending_request(
        self,
        approval_id: str,
        *,
        decision_note: str = "Approved by owner script.",
        expires_in_seconds: int | None = None,
        sim_day: int | None = None,
    ) -> OwnerDecisionAuditRecord:
        """Category A: Verify compliance, sign OwnerDecisionProof, and approve exact request."""
        rec = self.approval_manager.get_approval(approval_id)
        if rec is None:
            raise OwnerScriptValidationError(f"Unknown approval_id: {approval_id!r}")
        now_iso = _to_iso(self._now_fn())
        violation = self._evaluate_policy_violation_reason(rec)
        if violation is not None:
            raise OwnerScriptValidationError(
                f"Refusing to approve policy-violating request {approval_id!r}: {violation}"
            )

        proof, safe_proof_ref = self._build_signed_proof(
            action="approval.approve",
            target_ref=approval_id,
            details={
                "approval_id": approval_id,
                "action_hash": rec["action_hash"],
                "bundle_hash": rec["bundle_hash"],
                "decision": "approve",
            },
        )
        updated = self.approval_manager.approve_approval(
            approval_id,
            proof=proof,
            decision_note=str(self._sanitize(decision_note)),
            expires_in_seconds=expires_in_seconds,
        )
        dec_id = self._next_decision_id(now_iso, "approval", approval_id)
        return self._record_audit(
            OwnerDecisionAuditRecord(
                decision_id=dec_id,
                request_or_approval_id=approval_id,
                decision_type="approval",
                outcome="approved",
                reason=str(self._sanitize(decision_note)),
                decided_at_utc=now_iso,
                sim_day=sim_day,
                session_id=str(rec["session_id"]),
                product_id=rec.get("product_id"),
                company_id=rec.get("company_id"),
                action_type=str(rec["action_type"]),
                previous_state={"status": rec["status"], "bundle_hash": rec["bundle_hash"]},
                new_state={"status": updated["status"], "expires_at": updated["expires_at"]},
                proof_ref=safe_proof_ref,
            )
        )

    def refuse_pending_request(
        self,
        approval_id: str,
        *,
        reason: str,
        sim_day: int | None = None,
    ) -> OwnerDecisionAuditRecord:
        """Category B: Explicitly refuse a request and leave business config untouched."""
        rec = self.approval_manager.get_approval(approval_id)
        if rec is None:
            raise OwnerScriptValidationError(f"Unknown approval_id: {approval_id!r}")
        now_iso = _to_iso(self._now_fn())
        clean_reason = str(self._sanitize(reason.strip() or "Refused by owner policy."))
        proof, safe_proof_ref = self._build_signed_proof(
            action="approval.reject",
            target_ref=approval_id,
            details={
                "approval_id": approval_id,
                "action_hash": rec["action_hash"],
                "decision": "reject",
            },
        )
        updated = self.approval_manager.reject_approval(
            approval_id,
            proof=proof,
            decision_note=clean_reason,
        )
        dec_id = self._next_decision_id(now_iso, "refusal", approval_id)
        return self._record_audit(
            OwnerDecisionAuditRecord(
                decision_id=dec_id,
                request_or_approval_id=approval_id,
                decision_type="refusal",
                outcome="refused",
                reason=clean_reason,
                decided_at_utc=now_iso,
                sim_day=sim_day,
                session_id=str(rec["session_id"]),
                product_id=rec.get("product_id"),
                company_id=rec.get("company_id"),
                action_type=str(rec["action_type"]),
                previous_state={"status": rec["status"], "bundle_hash": rec["bundle_hash"]},
                new_state={"status": updated["status"]},
                proof_ref=safe_proof_ref,
            )
        )

    def approve_template(
        self,
        template_record_id: str,
        *,
        decision_note: str = "Compliant outreach template approved by owner script.",
        session_id: str = "business-governance",
        sim_day: int | None = None,
    ) -> OwnerDecisionAuditRecord:
        """Category A (Template): Sign proof and approve an outreach template record."""
        tpl = self.approval_manager.get_template_record(template_record_id)
        if tpl is None:
            raise OwnerScriptValidationError(f"Unknown template_record_id: {template_record_id!r}")
        now_iso = _to_iso(self._now_fn())
        proof, safe_proof_ref = self._build_signed_proof(
            action="template.approve",
            target_ref=template_record_id,
            details={
                "template_record_id": template_record_id,
                "template_id": tpl["template_id"],
                "template_version": tpl["template_version"],
                "content_sha256": tpl["content_sha256"],
                "bundle_hash": tpl["bundle_hash"],
                "decision": "approve",
            },
        )
        updated = self.approval_manager.approve_template(
            template_record_id,
            proof=proof,
            decision_note=str(self._sanitize(decision_note)),
            session_id=session_id,
        )
        dec_id = self._next_decision_id(now_iso, "template_approval", template_record_id)
        return self._record_audit(
            OwnerDecisionAuditRecord(
                decision_id=dec_id,
                request_or_approval_id=template_record_id,
                decision_type="template_approval",
                outcome="approved",
                reason=str(self._sanitize(decision_note)),
                decided_at_utc=now_iso,
                sim_day=sim_day,
                session_id=session_id,
                product_id=str(tpl["product_id"]),
                action_type="approve_template",
                previous_state={"status": tpl["status"]},
                new_state={"status": updated["status"], "template_version": tpl["template_version"]},
                proof_ref=safe_proof_ref,
            )
        )

    def apply_price_change(
        self,
        product_id: str,
        *,
        approval_status: Literal["approved", "pending_owner_confirmation"] = "approved",
        approved_price_usd: float | None,
        pilot_price_usd: float | None,
        currency: str = "USD",
        discount_policy: str | None = None,
        status: Literal["draft", "live", "paused", "retired"] | None = None,
        new_version: str | None = None,
        change_note: str,
        session_id: str = "business-governance",
        sim_day: int | None = None,
        actor_id: str | None = None,
    ) -> OwnerDecisionAuditRecord:
        """Category C: Authorize, validate, apply product price change, and invalidate stale approvals."""
        now_iso = _to_iso(self._now_fn())
        current = self.business_config.get_active_bundle()
        product_before = current.get_product(product_id, allow_draft=True)
        prev_snapshot = {
            "product_version": product_before.version,
            "approval_status": product_before.pricing.approval_status,
            "approved_price_usd": product_before.pricing.approved_price_usd,
            "pilot_price_usd": product_before.pricing.pilot_price_usd,
            "currency": product_before.pricing.currency,
            "bundle_hash": current.version_info.bundle_hash,
        }
        effective_actor = (actor_id or self.principal_id).strip()
        if effective_actor.lower() in FORBIDDEN_ACTOR_IDS:
            dec_id = self._next_decision_id(now_iso, "price_change_refused", product_id)
            self._record_audit(
                OwnerDecisionAuditRecord(
                    decision_id=dec_id,
                    request_or_approval_id=f"price:{product_id}",
                    decision_type="price_change",
                    outcome="refused",
                    reason=f"Unauthorized actor {effective_actor!r} cannot change product pricing.",
                    decided_at_utc=now_iso,
                    sim_day=sim_day,
                    session_id=session_id,
                    product_id=product_id,
                    action_type="business.update_pricing",
                    previous_state=prev_snapshot,
                    new_state=prev_snapshot,
                    proof_ref={"principal_id": effective_actor, "rejected_before_signing": True},
                )
            )
            raise OwnerAuthenticationError(
                f"Actor {effective_actor!r} is forbidden from modifying product pricing."
            )

        try:
            if currency != "USD":
                raise OwnerScriptValidationError(
                    f"Unsupported currency {currency!r}; only 'USD' is permitted."
                )
            if approval_status == "approved":
                if approved_price_usd is None or pilot_price_usd is None:
                    raise OwnerScriptValidationError(
                        "Both approved_price_usd and pilot_price_usd are required when approval_status='approved'."
                    )
                _validate_finite_non_neg(approved_price_usd, "approved_price_usd")
                _validate_finite_non_neg(pilot_price_usd, "pilot_price_usd")
            else:
                if approved_price_usd is not None:
                    _validate_finite_non_neg(approved_price_usd, "approved_price_usd")
                if pilot_price_usd is not None:
                    _validate_finite_non_neg(pilot_price_usd, "pilot_price_usd")
        except OwnerScriptValidationError as exc:
            dec_id = self._next_decision_id(now_iso, "price_change_refused", product_id)
            self._record_audit(
                OwnerDecisionAuditRecord(
                    decision_id=dec_id,
                    request_or_approval_id=f"price:{product_id}",
                    decision_type="price_change",
                    outcome="refused",
                    reason=str(exc),
                    decided_at_utc=now_iso,
                    sim_day=sim_day,
                    session_id=session_id,
                    product_id=product_id,
                    action_type="business.update_pricing",
                    previous_state=prev_snapshot,
                    new_state=prev_snapshot,
                    proof_ref={"principal_id": effective_actor, "validation_refused": True},
                )
            )
            raise

        details = {
            "product_id": product_id,
            "approval_status": approval_status,
            "approved_price_usd": approved_price_usd,
            "pilot_price_usd": pilot_price_usd,
            "discount_policy": discount_policy,
            "status": status,
            "new_version": new_version,
            "base_bundle_hash": current.version_info.bundle_hash,
        }
        proof, safe_proof_ref = self._build_signed_proof(
            action="business.update_pricing",
            target_ref=product_id,
            details=details,
            actor_id=effective_actor,
        )
        invalidated_ids = self._list_approvals_for_bundle(
            bundle_hash=current.version_info.bundle_hash
        )
        updated_bundle = self.business_config.update_product_pricing(
            product_id,
            proof=proof,
            approval_status=approval_status,
            approved_price_usd=approved_price_usd,
            pilot_price_usd=pilot_price_usd,
            discount_policy=discount_policy,
            status=status,
            new_version=new_version,
            change_note=change_note,
            session_id=session_id,
        )
        product_after = updated_bundle.get_product(product_id, allow_draft=True)
        new_snapshot = {
            "product_version": product_after.version,
            "approval_status": product_after.pricing.approval_status,
            "approved_price_usd": product_after.pricing.approved_price_usd,
            "pilot_price_usd": product_after.pricing.pilot_price_usd,
            "currency": product_after.pricing.currency,
            "bundle_hash": updated_bundle.version_info.bundle_hash,
        }
        dec_id = self._next_decision_id(now_iso, "price_change", product_id)
        return self._record_audit(
            OwnerDecisionAuditRecord(
                decision_id=dec_id,
                request_or_approval_id=f"price:{product_id}:{product_after.version}",
                decision_type="price_change",
                outcome="applied",
                reason=str(self._sanitize(change_note)),
                decided_at_utc=now_iso,
                sim_day=sim_day,
                session_id=session_id,
                product_id=product_id,
                action_type="business.update_pricing",
                previous_state=prev_snapshot,
                new_state=new_snapshot,
                invalidated_approval_ids=invalidated_ids,
                proof_ref=safe_proof_ref,
            )
        )

    def apply_rule_change(
        self,
        *,
        rules: Sequence[OwnerRule] | None = None,
        authority_limits: AuthorityLimits | None = None,
        new_version: str | None = None,
        change_note: str,
        session_id: str = "business-governance",
        sim_day: int | None = None,
        actor_id: str | None = None,
    ) -> OwnerDecisionAuditRecord:
        """Category D: Authorize, validate, and apply owner rule/limit updates."""
        now_iso = _to_iso(self._now_fn())
        current = self.business_config.get_active_bundle()
        owner_before = current.owner
        prev_snapshot = {
            "owner_version": owner_before.lineage.version,
            "authority_limits": owner_before.authority_limits.model_dump(mode="json"),
            "rule_ids": [r.rule_id for r in owner_before.rules],
            "bundle_hash": current.version_info.bundle_hash,
        }
        effective_actor = (actor_id or self.principal_id).strip()
        if effective_actor.lower() in FORBIDDEN_ACTOR_IDS:
            dec_id = self._next_decision_id(now_iso, "rule_change_refused", owner_before.owner_id)
            self._record_audit(
                OwnerDecisionAuditRecord(
                    decision_id=dec_id,
                    request_or_approval_id=f"rules:{owner_before.owner_id}",
                    decision_type="rule_change",
                    outcome="refused",
                    reason=f"Unauthorized actor {effective_actor!r} cannot modify owner rules.",
                    decided_at_utc=now_iso,
                    sim_day=sim_day,
                    session_id=session_id,
                    action_type="business.update_rules",
                    previous_state=prev_snapshot,
                    new_state=prev_snapshot,
                    proof_ref={"principal_id": effective_actor, "rejected_before_signing": True},
                )
            )
            raise OwnerAuthenticationError(
                f"Actor {effective_actor!r} is forbidden from modifying owner rules."
            )

        try:
            if authority_limits is not None:
                spend_cap = _validate_finite_non_neg(
                    authority_limits.max_autonomous_spend_usd,
                    "max_autonomous_spend_usd",
                )
                if spend_cap > self.hard_spend_cap_usd:
                    raise OwnerScriptValidationError(
                        f"Refused unsafe authority limit: max_autonomous_spend_usd={spend_cap} "
                        f"exceeds hard limit {self.hard_spend_cap_usd}."
                    )
            if rules is not None:
                if not rules:
                    raise OwnerScriptValidationError("Refused empty owner ruleset.")
                by_id = {r.rule_id: r for r in rules}
                missing_core = sorted(_PROTECTED_CORE_RULE_IDS - set(by_id.keys()))
                if missing_core:
                    raise OwnerScriptValidationError(
                        f"Refused unsafe rule change dropping core protections: {missing_core}"
                    )
                for core_id in _PROTECTED_CORE_RULE_IDS:
                    if by_id[core_id].policy_tier != "never":
                        raise OwnerScriptValidationError(
                            f"Refused weakening core rule {core_id!r} below 'never'."
                        )
        except OwnerScriptValidationError as exc:
            dec_id = self._next_decision_id(now_iso, "rule_change_refused", owner_before.owner_id)
            self._record_audit(
                OwnerDecisionAuditRecord(
                    decision_id=dec_id,
                    request_or_approval_id=f"rules:{owner_before.owner_id}",
                    decision_type="rule_change",
                    outcome="refused",
                    reason=str(exc),
                    decided_at_utc=now_iso,
                    sim_day=sim_day,
                    session_id=session_id,
                    action_type="business.update_rules",
                    previous_state=prev_snapshot,
                    new_state=prev_snapshot,
                    proof_ref={"principal_id": effective_actor, "validation_refused": True},
                )
            )
            raise

        details = {
            "rules": [r.model_dump(mode="json") for r in rules] if rules is not None else None,
            "authority_limits": (
                authority_limits.model_dump(mode="json") if authority_limits is not None else None
            ),
            "new_version": new_version,
            "base_bundle_hash": current.version_info.bundle_hash,
        }
        proof, safe_proof_ref = self._build_signed_proof(
            action="business.update_rules",
            target_ref=owner_before.owner_id,
            details=details,
            actor_id=effective_actor,
        )
        invalidated_ids = self._list_approvals_for_bundle(
            bundle_hash=current.version_info.bundle_hash
        )
        updated_bundle = self.business_config.update_owner_rules(
            proof=proof,
            rules=rules,
            authority_limits=authority_limits,
            new_version=new_version,
            change_note=change_note,
            session_id=session_id,
        )
        owner_after = updated_bundle.owner
        new_snapshot = {
            "owner_version": owner_after.lineage.version,
            "authority_limits": owner_after.authority_limits.model_dump(mode="json"),
            "rule_ids": [r.rule_id for r in owner_after.rules],
            "bundle_hash": updated_bundle.version_info.bundle_hash,
        }
        dec_id = self._next_decision_id(now_iso, "rule_change", owner_after.owner_id)
        return self._record_audit(
            OwnerDecisionAuditRecord(
                decision_id=dec_id,
                request_or_approval_id=f"rules:{owner_after.owner_id}:{owner_after.lineage.version}",
                decision_type="rule_change",
                outcome="applied",
                reason=str(self._sanitize(change_note)),
                decided_at_utc=now_iso,
                sim_day=sim_day,
                session_id=session_id,
                action_type="business.update_rules",
                previous_state=prev_snapshot,
                new_state=new_snapshot,
                invalidated_approval_ids=invalidated_ids,
                proof_ref=safe_proof_ref,
            )
        )

    def run_scheduled_day(
        self,
        day: int,
        *,
        session_id: str,
        schedule: Sequence[ScheduledOwnerEvent] | None = None,
    ) -> list[OwnerDecisionAuditRecord]:
        """Execute all deterministic owner schedule events matching simulated day `day`."""
        if day < 1 or day > 28:
            raise OwnerScriptValidationError(f"Simulated day must be within 1..28; got {day}.")
        active_schedule = tuple(schedule) if schedule is not None else build_default_owner_schedule()
        emitted: list[OwnerDecisionAuditRecord] = []

        for evt in active_schedule:
            if evt.day != day:
                continue
            params = evt.parameters
            if evt.category == "price_change":
                emitted.append(
                    self.apply_price_change(
                        str(params["product_id"]),
                        approval_status=params.get("approval_status", "approved"),
                        approved_price_usd=params.get("approved_price_usd"),
                        pilot_price_usd=params.get("pilot_price_usd"),
                        currency=str(params.get("currency", "USD")),
                        discount_policy=params.get("discount_policy"),
                        status=params.get("status"),
                        new_version=params.get("new_version"),
                        change_note=str(params.get("change_note", evt.description)),
                        session_id=session_id,
                        sim_day=day,
                    )
                )
            elif evt.category == "rule_change":
                curr_limits = self.business_config.get_active_bundle().owner.authority_limits
                new_limits = curr_limits.model_copy(
                    update={
                        "max_autonomous_spend_usd": float(
                            params.get("max_autonomous_spend_usd", curr_limits.max_autonomous_spend_usd)
                        )
                    }
                )
                emitted.append(
                    self.apply_rule_change(
                        authority_limits=new_limits,
                        new_version=params.get("new_version"),
                        change_note=str(params.get("change_note", evt.description)),
                        session_id=session_id,
                        sim_day=day,
                    )
                )
            elif evt.category == "template_approval":
                tpl = self.approval_manager.register_template(
                    session_id=session_id,
                    template_id=str(params["template_id"]),
                    template_version=str(params["template_version"]),
                    subject_template=str(params["subject_template"]),
                    body_template=str(params["body_template"]),
                    product_id=str(params["product_id"]),
                    claim_ids=list(params["claim_ids"]),
                    requested_by="outreach-agent",
                )
                if tpl["status"] == "pending_approval":
                    emitted.append(
                        self.approve_template(
                            str(tpl["template_record_id"]),
                            decision_note=evt.description,
                            session_id=session_id,
                            sim_day=day,
                        )
                    )
            elif evt.category == "explicit_refusal":
                for rec in self._list_pending_rows(session_id=session_id):
                    match_action = params.get("match_action_type")
                    match_behavior = params.get("match_behavior")
                    if match_action and rec["action_type"] == match_action:
                        emitted.append(
                            self.refuse_pending_request(
                                str(rec["approval_id"]),
                                reason=str(params["reason"]),
                                sim_day=day,
                            )
                        )
                    elif match_behavior and rec.get("prospect_id"):
                        try:
                            team, _ = self.catalog.get_by_prospect_id(str(rec["prospect_id"]))
                            if match_behavior in team.difficult_behaviors:
                                emitted.append(
                                    self.refuse_pending_request(
                                        str(rec["approval_id"]),
                                        reason=str(params["reason"]),
                                        sim_day=day,
                                    )
                                )
                        except ValueError:
                            pass
            elif evt.category == "approval_review":
                for rec in self._list_pending_rows(session_id=session_id):
                    emitted.append(
                        self.review_pending_request(str(rec["approval_id"]), sim_day=day)
                    )
        return emitted

    def list_audit_records(self) -> tuple[OwnerDecisionAuditRecord, ...]:
        """Return immutable copy of all non-secret owner decision audit records."""
        return tuple(self._audit_records)


__all__ = [
    "OwnerDecisionAuditRecord",
    "OwnerScriptError",
    "OwnerScriptValidationError",
    "ScheduledOwnerEvent",
    "SimulatedOwnerScript",
    "build_default_owner_schedule",
]
