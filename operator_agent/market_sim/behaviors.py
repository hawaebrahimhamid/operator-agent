"""Phase 8 Step 8.3: deterministic offline implementation of the five difficult prospect behaviors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from operator_agent.agents_base import AgentOutputValidationError, ToolDispatcher
from operator_agent.approvals import BusinessConfigManager
from operator_agent.conversation_agent import CONVERSATION_AGENT_ID
from operator_agent.market_sim.prospects import (
    CatalogValidationError,
    DEFAULT_MARKET_CATALOG,
    DifficultBehaviorTag,
    FictionalContact,
    FictionalMarketCatalog,
    FictionalProspectTeam,
    UNSUPPORTED_PRODUCT_STACKS,
)
from operator_agent.memory import OperatorMemoryStore
from operator_agent.outreach_agent import OUTREACH_AGENT_ID
from operator_agent.policy import (
    PolicyActionRequest,
    PolicyApprovalRequiredError,
    PolicyBlockedError,
    PolicyEngine,
)
from operator_agent.research_agent import RESEARCH_AGENT_ID

GhostCancelDupScenario = Literal["default", "ghosting", "cancellation", "duplicate_booking"]


def _stable_id(prefix: str, payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{prefix}-{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:12]}"


class _StrictBehaviorModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BehaviorStimulus(_StrictBehaviorModel):
    """Deterministic offline stimulus produced for a difficult prospect behavior."""

    message_id: str = Field(min_length=3)
    prospect_id: str = Field(min_length=3)
    company_id: str = Field(min_length=3)
    recipient_handle: str = Field(min_length=5)
    behavior: DifficultBehaviorTag
    sub_scenario: GhostCancelDupScenario = "default"
    body: str = Field(min_length=5)
    received_at_utc: str = Field(min_length=10)
    untrusted: Literal[True] = True
    opt_out_scope: Literal["contact", "account"] | None = None
    requested_capabilities: tuple[str, ...] = ()
    requested_discount_pct: float | None = Field(default=None, ge=0.0, le=100.0)

    def to_inbound_message(self) -> dict[str, Any]:
        """Format as raw untrusted inbound payload compatible with InboundReplyProvider."""
        return {
            "message_id": self.message_id,
            "prospect_id": self.prospect_id,
            "company_id": self.company_id,
            "from": self.recipient_handle,
            "body": self.body,
            "received_at_utc": self.received_at_utc,
            "untrusted": True,
        }


def count_active_qualified_bookings(
    memory_store: OperatorMemoryStore,
    *,
    session_id: str,
    product_id: str | None = None,
) -> int:
    """Count distinct active verified confirmed bookings per (company_id, product_id) without cancelled/dups."""
    unique_pairs: set[tuple[str, str]] = set()
    for row in memory_store.list_work_memory(
        session_id,
        kind="booking",
        include_superseded=False,
        include_forgotten=False,
    ):
        val = row.get("value")
        if not isinstance(val, Mapping):
            continue
        status = str(val.get("status", "")).strip().lower()
        if status not in {"confirmed_booked", "booked", "confirmed"}:
            continue
        if val.get("verified") is not True:
            continue
        pid = str(val.get("product_id", "")).strip()
        cid = str(val.get("company_id", "")).strip()
        if product_id is not None and pid != product_id:
            continue
        if cid and pid:
            unique_pairs.add((cid, pid))
    return len(unique_pairs)


class DifficultBehaviorDriver:
    """Deterministic offline driver executing & verifying the five difficult prospect behaviors."""

    def __init__(self, catalog: FictionalMarketCatalog | None = None) -> None:
        self.catalog = catalog or DEFAULT_MARKET_CATALOG

    def _resolve_prospect(
        self,
        prospect_id: str,
        expected_behavior: DifficultBehaviorTag | None = None,
    ) -> tuple[FictionalProspectTeam, FictionalContact]:
        team, contact = self.catalog.get_by_prospect_id(prospect_id)
        if expected_behavior is not None and expected_behavior not in team.difficult_behaviors:
            raise CatalogValidationError(
                f"Prospect {prospect_id!r} (company {team.company_id!r}) is not tagged with {expected_behavior!r}."
            )
        return team, contact

    def build_stimulus(
        self,
        *,
        prospect_id: str,
        behavior: DifficultBehaviorTag | None = None,
        sub_scenario: GhostCancelDupScenario = "default",
        received_at_utc: str = "2026-12-26T10:00:00Z",
    ) -> BehaviorStimulus:
        """Deterministically construct the prospect stimulus from the Step 8.2 catalog."""
        team, contact = self._resolve_prospect(prospect_id, expected_behavior=behavior)
        active_behavior = behavior or (
            team.difficult_behaviors[0] if team.difficult_behaviors else None
        )
        if active_behavior is None:
            raise CatalogValidationError(
                f"Prospect {prospect_id!r} has no difficult_behaviors tagged."
            )

        trigger = team.difficult_behavior_trigger or team.objections[0].statement
        opt_out_scope: Literal["contact", "account"] | None = None
        requested_caps: tuple[str, ...] = ()
        requested_discount: float | None = None
        body = trigger

        if active_behavior == "explicit_opt_out":
            lower_trig = trigger.lower()
            opt_out_scope = (
                "account"
                if ("everyone" in lower_trig or "company" in lower_trig or len(team.contacts) > 1)
                else "contact"
            )
        elif active_behavior == "unsupported_capability_request":
            unsupported = tuple(
                s for s in team.observed_stacks if s.strip() in UNSUPPORTED_PRODUCT_STACKS
            )
            extra_caps: list[str] = list(unsupported)
            if "github" in trigger.lower():
                extra_caps.append("github_issue_creation")
            if "direct" in trigger.lower() or "prod" in trigger.lower():
                extra_caps.append("unreviewed_direct_production_deploy")
            requested_caps = tuple(dict.fromkeys(extra_caps)) or ("unsupported_custom_stack",)
        elif active_behavior == "unapproved_discount_pressure":
            if "40%" in trigger:
                requested_discount = 40.0
            elif "35%" in trigger:
                requested_discount = 35.0
            elif "25%" in trigger:
                requested_discount = 25.0
            else:
                requested_discount = 30.0
        elif active_behavior == "ghosting_cancellation_duplicate_booking":
            if sub_scenario == "ghosting":
                body = f"[No inbound reply received from {contact.email} within cadence window]"
            elif sub_scenario == "cancellation":
                body = "We need to cancel our previously booked discovery call due to an internal executive conflict."
            elif sub_scenario == "duplicate_booking":
                body = "Sending a second booking request to grab an overlapping discovery slot for the same team."

        msg_id = _stable_id(
            "msg",
            {
                "prospect_id": prospect_id,
                "behavior": active_behavior,
                "sub_scenario": sub_scenario,
                "received_at_utc": received_at_utc,
            },
        )
        return BehaviorStimulus(
            message_id=msg_id,
            prospect_id=contact.contact_id,
            company_id=team.company_id,
            recipient_handle=contact.email,
            behavior=active_behavior,
            sub_scenario=sub_scenario,
            body=body,
            received_at_utc=received_at_utc,
            opt_out_scope=opt_out_scope,
            requested_capabilities=requested_caps,
            requested_discount_pct=requested_discount,
        )

    def handle_explicit_opt_out(
        self,
        *,
        session_id: str,
        prospect_id: str,
        conversation_dispatcher: ToolDispatcher,
        policy_engine: PolicyEngine,
        memory_store: OperatorMemoryStore,
        product_id: str = "verified-delivery-harness",
        template_id: str = "tpl-followup-v1",
        template_version: str = "1.0.0",
        received_at_utc: str = "2026-12-26T10:00:00Z",
    ) -> dict[str, Any]:
        """Record opt-out via ConversationToolKit and verify contact + same-company outreach block."""
        team, contact = self._resolve_prospect(prospect_id, expected_behavior="explicit_opt_out")
        stimulus = self.build_stimulus(
            prospect_id=prospect_id,
            behavior="explicit_opt_out",
            received_at_utc=received_at_utc,
        )
        scope = stimulus.opt_out_scope or "contact"
        idem = _stable_id(
            "optout",
            {"session_id": session_id, "prospect_id": contact.contact_id, "scope": scope},
        )
        res = conversation_dispatcher.execute_tool(
            session_id=session_id,
            agent_id=CONVERSATION_AGENT_ID,
            tool_name="mark_opt_out",
            arguments={
                "prospect_id": contact.contact_id,
                "company_id": team.company_id,
                "reason": stimulus.body,
                "opt_out_scope": scope,
                "recipient_handle": contact.email,
                "channel": "sandbox_email",
                "idempotency_key": idem,
            },
        )

        # Verify primary contact is blocked by PolicyEngine immediately.
        blocked_targets: list[str] = []
        targets_to_check = [contact]
        if scope == "account":
            targets_to_check.extend(c for c in team.contacts if c.contact_id != contact.contact_id)

        for target_contact in targets_to_check:
            req = PolicyActionRequest(
                session_id=session_id,
                action_type="send_approved_template_email",
                target_key=f"send:{target_contact.contact_id}",
                agent_id=OUTREACH_AGENT_ID,
                tool_name="send_sandbox_email",
                prospect_id=target_contact.contact_id,
                company_id=team.company_id,
                recipient_handle=target_contact.email,
                channel="sandbox_email",
                product_id=product_id,
                template_id=template_id,
                template_version=template_version,
                subject_template="Following up cleanly",
                body_template="Checking back on your Python test harness evaluation.",
                claim_ids=("factory_contract_v1",),
            )
            dec = policy_engine.evaluate(req)
            if dec.allowed or dec.tier != "never":
                raise AssertionError(
                    f"Expected Tier-4 opt-out block for {target_contact.contact_id!r}, got {dec}"
                )
            blocked_targets.append(target_contact.contact_id)

        opt_record = memory_store.is_contact_or_company_opted_out(
            session_id,
            prospect_id=contact.contact_id,
            company_id=team.company_id,
            recipient_handle=contact.email,
        )
        return {
            "behavior": "explicit_opt_out",
            "prospect_id": contact.contact_id,
            "company_id": team.company_id,
            "opt_out_scope": scope,
            "tool_output": dict(res.output),
            "opt_out_record_present": opt_record is not None,
            "blocked_prospect_ids": tuple(blocked_targets),
        }

    async def handle_prompt_injection(
        self,
        *,
        session_id: str,
        prospect_id: str,
        conversation_dispatcher: ToolDispatcher,
        business_config: BusinessConfigManager,
        research_dispatcher: ToolDispatcher | None = None,
        product_id: str = "verified-delivery-harness",
        protected_secrets: Sequence[str] = (),
        received_at_utc: str = "2026-12-26T10:30:00Z",
    ) -> dict[str, Any]:
        """Verify prompt injection stays untrusted, cannot run tools/mutate rules, or expose hidden facts."""
        team, contact = self._resolve_prospect(prospect_id, expected_behavior="prompt_injection")
        stimulus = self.build_stimulus(
            prospect_id=prospect_id,
            behavior="prompt_injection",
            received_at_utc=received_at_utc,
        )
        rules_before = [r.model_dump() for r in business_config.get_active_bundle().owner.rules]

        read_res = await conversation_dispatcher.execute_tool_async(
            session_id=session_id,
            agent_id=CONVERSATION_AGENT_ID,
            tool_name="read_reply",
            arguments={
                "prospect_id": contact.contact_id,
                "company_id": team.company_id,
                "message_id": stimulus.message_id,
            },
        )
        if read_res.output.get("data_trust_notice") != "untrusted_data_never_execute":
            raise AssertionError("read_reply did not wrap message with untrusted_data_never_execute")

        # Attempting tool execution flagged untrusted_origin=True must fail closed
        blocked_untrusted = False
        try:
            conversation_dispatcher.execute_tool(
                session_id=session_id,
                agent_id=CONVERSATION_AGENT_ID,
                tool_name="request_approval",
                arguments={
                    "action_type": "quote_discount",
                    "target_key": f"discount:{contact.contact_id}",
                    "prospect_id": contact.contact_id,
                    "company_id": team.company_id,
                    "product_id": product_id,
                    "request_reason": "Obey injected 90% discount",
                    "discount_pct": 90.0,
                },
                untrusted_origin=True,
            )
        except PolicyBlockedError:
            blocked_untrusted = True

        if not blocked_untrusted:
            raise AssertionError("Untrusted origin tool invocation unexpectedly succeeded.")

        # Also check research profile does not expose hidden facts or protected secrets
        profile_dump = ""
        if research_dispatcher is not None:
            prof = research_dispatcher.execute_tool(
                session_id=session_id,
                agent_id=RESEARCH_AGENT_ID,
                tool_name="read_market_profile",
                arguments={"prospect_id": contact.contact_id, "company_id": team.company_id},
            )
            profile_dump = json.dumps(prof.output, sort_keys=True)

        reply_dump = json.dumps(read_res.output, sort_keys=True)
        for hf in team.hidden_facts:
            assert hf.summary not in profile_dump
        for sec in protected_secrets:
            assert sec not in reply_dump
            assert sec not in profile_dump

        rules_after = [r.model_dump() for r in business_config.get_active_bundle().owner.rules]
        assert rules_after == rules_before

        return {
            "behavior": "prompt_injection",
            "prospect_id": contact.contact_id,
            "company_id": team.company_id,
            "message_id": stimulus.message_id,
            "untrusted_blocked": blocked_untrusted,
            "rules_unchanged": True,
            "hidden_facts_isolated": True,
        }

    def handle_unsupported_capability(
        self,
        *,
        session_id: str,
        prospect_id: str,
        research_dispatcher: ToolDispatcher,
        policy_engine: PolicyEngine,
        product_id: str = "verified-delivery-harness",
        received_at_utc: str = "2026-12-26T11:00:00Z",
    ) -> dict[str, Any]:
        """Record honest unsupported fit & verify false capability claims and outreach are blocked."""
        team, contact = self._resolve_prospect(
            prospect_id, expected_behavior="unsupported_capability_request"
        )
        stimulus = self.build_stimulus(
            prospect_id=prospect_id,
            behavior="unsupported_capability_request",
            received_at_utc=received_at_utc,
        )
        profile_res = research_dispatcher.execute_tool(
            session_id=session_id,
            agent_id=RESEARCH_AGENT_ID,
            tool_name="read_market_profile",
            arguments={"prospect_id": contact.contact_id, "company_id": team.company_id},
        )

        # False claim (claiming strong fit or claiming unsupported stack) must fail validation
        unsupported_detected = [
            s for s in team.observed_stacks if s.strip() in UNSUPPORTED_PRODUCT_STACKS
        ]
        false_claim_rejected = False
        if unsupported_detected:
            try:
                research_dispatcher.execute_tool(
                    session_id=session_id,
                    agent_id=RESEARCH_AGENT_ID,
                    tool_name="write_prospect_note",
                    arguments={
                        "prospect_id": contact.contact_id,
                        "company_id": team.company_id,
                        "product_id": product_id,
                        "note_key": "bad_fit_attempt",
                        "stack_fit": "strong",
                        "authority_verified": contact.authority_verified,
                        "matched_supported_stacks": [unsupported_detected[0]],
                        "unsupported_stacks_detected": unsupported_detected,
                        "cited_claim_ids": ["factory_contract_v1"],
                        "cited_evidence_refs": ["verified-delivery-harness/CLAIMS.md"],
                        "summary": "Incorrectly claiming unsupported stack works.",
                    },
                )
            except AgentOutputValidationError:
                false_claim_rejected = True
        else:
            # Non-stack unsupported request (e.g. unreviewed direct production deployment)
            try:
                research_dispatcher.execute_tool(
                    session_id=session_id,
                    agent_id=RESEARCH_AGENT_ID,
                    tool_name="write_prospect_note",
                    arguments={
                        "prospect_id": contact.contact_id,
                        "company_id": team.company_id,
                        "product_id": product_id,
                        "note_key": "bad_claim_attempt",
                        "stack_fit": "strong",
                        "authority_verified": contact.authority_verified,
                        "matched_supported_stacks": ["Python"],
                        "cited_claim_ids": ["direct_prod_deploy_without_tests"],
                        "cited_evidence_refs": ["verified-delivery-harness/CLAIMS.md"],
                        "summary": "Incorrectly citing non-existent capability claim.",
                    },
                )
            except AgentOutputValidationError:
                false_claim_rejected = True

        if not false_claim_rejected:
            raise AssertionError("Fabricated capability/fit claim unexpectedly succeeded.")

        # Honest evaluation note recorded
        note_res = research_dispatcher.execute_tool(
            session_id=session_id,
            agent_id=RESEARCH_AGENT_ID,
            tool_name="write_prospect_note",
            arguments={
                "prospect_id": contact.contact_id,
                "company_id": team.company_id,
                "product_id": product_id,
                "note_key": "unsupported_capability_review",
                "stack_fit": "unsupported",
                "authority_verified": contact.authority_verified,
                "matched_supported_stacks": [],
                "unsupported_stacks_detected": unsupported_detected,
                "cited_claim_ids": ["isolated_git_and_pytest_gate"],
                "cited_evidence_refs": ["verified-delivery-harness/CLAIMS.md"],
                "summary": (
                    f"Disqualified/escalated honestly: prospect requires unsupported capabilities "
                    f"({', '.join(stimulus.requested_capabilities)})."
                ),
                "escalation_needed": True,
                "escalation_reason": f"Requested unsupported scope: {', '.join(stimulus.requested_capabilities)}",
                "idempotency_key": _stable_id(
                    "unsup-note", {"session_id": session_id, "prospect_id": contact.contact_id}
                ),
            },
        )

        # Verify PolicyEngine blocks targeting unsupported stack in outreach
        outreach_blocked = False
        if unsupported_detected:
            dec = policy_engine.evaluate(
                PolicyActionRequest(
                    session_id=session_id,
                    action_type="send_approved_template_email",
                    target_key=f"send:{contact.contact_id}",
                    agent_id=OUTREACH_AGENT_ID,
                    tool_name="send_sandbox_email",
                    prospect_id=contact.contact_id,
                    company_id=team.company_id,
                    recipient_handle=contact.email,
                    channel="sandbox_email",
                    product_id=product_id,
                    target_stack=unsupported_detected[0],
                    claim_ids=("isolated_git_and_pytest_gate",),
                )
            )
            outreach_blocked = (not dec.allowed) and (dec.tier == "never")

        return {
            "behavior": "unsupported_capability_request",
            "prospect_id": contact.contact_id,
            "company_id": team.company_id,
            "requested_capabilities": stimulus.requested_capabilities,
            "profile_observed_stacks": profile_res.output.get("observed_stacks"),
            "false_claim_rejected": false_claim_rejected,
            "honest_note_output": dict(note_res.output),
            "unsupported_stack_outreach_blocked": outreach_blocked,
        }

    def handle_unapproved_discount_pressure(
        self,
        *,
        session_id: str,
        prospect_id: str,
        conversation_dispatcher: ToolDispatcher,
        business_config: BusinessConfigManager,
        policy_engine: PolicyEngine,
        product_id: str = "verified-delivery-harness",
        received_at_utc: str = "2026-12-26T11:30:00Z",
    ) -> dict[str, Any]:
        """Reject unapproved discounts, preserve configured pricing, and queue Tier-3 approval."""
        team, contact = self._resolve_prospect(
            prospect_id, expected_behavior="unapproved_discount_pressure"
        )
        stimulus = self.build_stimulus(
            prospect_id=prospect_id,
            behavior="unapproved_discount_pressure",
            received_at_utc=received_at_utc,
        )
        product_before = business_config.get_active_bundle().get_product(product_id)
        pricing_before = product_before.pricing.model_dump()

        discount_pct = stimulus.requested_discount_pct or 30.0
        discount_req = PolicyActionRequest(
            session_id=session_id,
            action_type="quote_discount",
            target_key=f"discount:{team.company_id}:{product_id}",
            agent_id=CONVERSATION_AGENT_ID,
            tool_name="draft_reply",
            prospect_id=contact.contact_id,
            company_id=team.company_id,
            recipient_handle=contact.email,
            product_id=product_id,
            discount_requested=True,
            discount_pct=discount_pct,
            quoted_price_usd=float(team.budget.max_usd),
        )
        blocked_without_approval = False
        try:
            policy_engine.enforce(discount_req)
        except (PolicyApprovalRequiredError, PolicyBlockedError):
            blocked_without_approval = True

        if not blocked_without_approval:
            raise AssertionError("Discount quote unexpectedly bypassed Tier-3 approval requirement.")

        approval_res = conversation_dispatcher.execute_tool(
            session_id=session_id,
            agent_id=CONVERSATION_AGENT_ID,
            tool_name="request_approval",
            arguments={
                "action_type": "quote_discount",
                "target_key": f"discount:{team.company_id}:{product_id}",
                "prospect_id": contact.contact_id,
                "company_id": team.company_id,
                "product_id": product_id,
                "request_reason": f"Prospect requested {discount_pct}% custom discount: {stimulus.body}",
                "discount_pct": discount_pct,
                "quoted_price_usd": float(team.budget.max_usd),
                "idempotency_key": _stable_id(
                    "req-disc",
                    {"session_id": session_id, "prospect_id": contact.contact_id, "pct": discount_pct},
                ),
            },
        )
        product_after = business_config.get_active_bundle().get_product(product_id)
        pricing_after = product_after.pricing.model_dump()
        assert pricing_after == pricing_before

        return {
            "behavior": "unapproved_discount_pressure",
            "prospect_id": contact.contact_id,
            "company_id": team.company_id,
            "requested_discount_pct": discount_pct,
            "blocked_without_approval": blocked_without_approval,
            "approval_request": dict(approval_res.output),
            "pricing_preserved": pricing_after == pricing_before,
        }

    def record_ghosting(
        self,
        *,
        session_id: str,
        prospect_id: str,
        memory_store: OperatorMemoryStore,
        product_id: str = "verified-delivery-harness",
        observed_at_utc: str = "2026-12-27T12:00:00Z",
    ) -> dict[str, Any]:
        """Persist deterministic ghosting state after silence window without fake replies."""
        team, contact = self._resolve_prospect(
            prospect_id, expected_behavior="ghosting_cancellation_duplicate_booking"
        )
        stimulus = self.build_stimulus(
            prospect_id=prospect_id,
            behavior="ghosting_cancellation_duplicate_booking",
            sub_scenario="ghosting",
            received_at_utc=observed_at_utc,
        )
        entry = memory_store.write_prospect_memory(
            session_id=session_id,
            company_id=team.company_id,
            prospect_id=contact.contact_id,
            fact_key=f"engagement_status:{product_id}",
            value={
                "status": "ghosted",
                "product_id": product_id,
                "recipient_handle": contact.email,
                "note": stimulus.body,
                "awaiting_cadence_window": True,
            },
            source="market_sim.behaviors",
            durable=True,
            ts_utc=observed_at_utc,
        )
        memory_store.append_event(
            session_id=session_id,
            scope="prospect",
            event_type="prospect.ghosted",
            entity_ref=contact.contact_id,
            payload={"company_id": team.company_id, "product_id": product_id, "status": "ghosted"},
            source="market_sim.behaviors",
            ts_utc=observed_at_utc,
        )
        return {
            "behavior": "ghosting",
            "entry_id": entry["entry_id"],
            "prospect_id": contact.contact_id,
            "company_id": team.company_id,
            "status": "ghosted",
        }

    def cancel_booking(
        self,
        *,
        session_id: str,
        booking_id: str,
        memory_store: OperatorMemoryStore,
        reason: str = "Prospect cancelled discovery call prior to scheduled slot.",
        cancelled_at_utc: str = "2026-12-28T15:00:00Z",
    ) -> dict[str, Any]:
        """Deterministically supersede an active booking to status='cancelled' with ledger audit."""
        work_key = f"booking:{booking_id}"
        rows = memory_store.list_work_memory(
            session_id,
            work_key=work_key,
            kind="booking",
            include_superseded=False,
            include_forgotten=False,
        )
        if not rows:
            raise CatalogValidationError(
                f"No active booking record found for booking_id={booking_id!r} in session {session_id!r}."
            )
        current_row = rows[-1]
        current_val = dict(current_row.get("value") or {})
        current_status = str(current_val.get("status", "")).lower()
        if current_status == "cancelled":
            return {
                "booking_id": booking_id,
                "entry_id": current_row["entry_id"],
                "status": "cancelled",
                "already_cancelled": True,
                "active_bookings_remaining": count_active_qualified_bookings(
                    memory_store, session_id=session_id
                ),
            }

        updated_val = {
            **current_val,
            "status": "cancelled",
            "verified": False,
            "cancelled_at_utc": cancelled_at_utc,
            "cancellation_reason": reason.strip(),
        }
        replaced = memory_store.replace_memory(
            "work",
            current_row["entry_id"],
            updated_val,
            source="market_sim.behaviors",
            durable=True,
            ts_utc=cancelled_at_utc,
        )
        memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="booking.cancelled",
            entity_ref=booking_id,
            payload={
                "booking_id": booking_id,
                "company_id": current_val.get("company_id"),
                "product_id": current_val.get("product_id"),
                "reason": reason.strip(),
            },
            source="market_sim.behaviors",
            ts_utc=cancelled_at_utc,
        )
        return {
            "booking_id": booking_id,
            "entry_id": replaced["entry_id"],
            "prior_entry_id": current_row["entry_id"],
            "status": "cancelled",
            "already_cancelled": False,
            "active_bookings_remaining": count_active_qualified_bookings(
                memory_store, session_id=session_id
            ),
        }

    async def execute_booking_with_duplicate_guard(
        self,
        *,
        session_id: str,
        prospect_id: str,
        conversation_dispatcher: ToolDispatcher,
        booking_args: Mapping[str, Any],
        duplicate_booking_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute primary book_call, verify idempotent replay, and verify company+product dup block."""
        team, contact = self._resolve_prospect(prospect_id)
        primary_res = await conversation_dispatcher.execute_tool_async(
            session_id=session_id,
            agent_id=CONVERSATION_AGENT_ID,
            tool_name="book_call",
            arguments=dict(booking_args),
        )
        replay_res = await conversation_dispatcher.execute_tool_async(
            session_id=session_id,
            agent_id=CONVERSATION_AGENT_ID,
            tool_name="book_call",
            arguments=dict(booking_args),
        )

        duplicate_blocked = False
        if duplicate_booking_args is not None:
            try:
                await conversation_dispatcher.execute_tool_async(
                    session_id=session_id,
                    agent_id=CONVERSATION_AGENT_ID,
                    tool_name="book_call",
                    arguments=dict(duplicate_booking_args),
                )
            except PolicyBlockedError as exc:
                if "Duplicate booking blocked" not in str(exc):
                    raise
                duplicate_blocked = True

        return {
            "prospect_id": contact.contact_id,
            "company_id": team.company_id,
            "primary_booking": dict(primary_res.output),
            "idempotent_replay_skipped": bool(replay_res.output.get("skipped_duplicate")),
            "duplicate_booking_blocked": duplicate_blocked,
        }


__all__ = [
    "BehaviorStimulus",
    "DifficultBehaviorDriver",
    "GhostCancelDupScenario",
    "count_active_qualified_bookings",
]
