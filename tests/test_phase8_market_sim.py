"""Phase 8 Step 8.2 tests: fictional prospect market catalog validation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import hmac
import json
from pathlib import Path
import socket
from typing import Any
import uuid

import pytest
from pydantic import ValidationError

from operator_agent.agents_base import (
    AgentModelResponse,
    AgentToolCall,
    CallableModelClient,
    ContextAssembler,
)
from operator_agent.approvals import (
    ApprovalConflictError,
    ApprovalManager,
    ApprovalMismatchError,
    ApprovalStaleError,
    BusinessConfigManager,
)
from operator_agent.config import OperatorConfig
from operator_agent.conversation_agent import (
    CONVERSATION_AGENT_ID,
    CalendarBookingTransport,
    ConversationAgentRunner,
    InboundReplyProvider,
    build_conversation_tool_dispatcher,
)
from operator_agent.market_sim import (
    DEFAULT_MARKET_CATALOG,
    DEFAULT_SANDBOX_SENDER,
    REQUIRED_DIFFICULT_BEHAVIORS,
    SYNTHETIC_DOMAIN_TLDS,
    DifficultBehaviorDriver,
    FictionalProspectTeam,
    LocalMailSandbox,
    MarketSimulationRunner,
    OwnerDecisionAuditRecord,
    OwnerScriptValidationError,
    SimulatedOwnerScript,
    SimulationConfig,
    VirtualSimClock,
    WeeklySnapshot,
    build_default_owner_schedule,
    count_active_qualified_bookings,
    load_default_market_catalog,
    validate_prospect_catalog,
)
from operator_agent.memory import OperatorMemoryStore
from operator_agent.outreach_agent import (
    OUTREACH_AGENT_ID,
    SandboxEmailTransport,
    build_outreach_tool_dispatcher,
)
from operator_agent.owner_auth import (
    OwnerAuthenticationError,
    OwnerAuthenticator,
    OwnerDecisionProof,
    canonical_decision_digest,
    canonical_owner_decision_message,
)
from operator_agent.policy import PolicyBlockedError, PolicyEngine
from operator_agent.registries import AuthorityLimits, OwnerRule, RegistryLoader
from operator_agent.research_agent import build_research_tool_dispatcher
from operator_agent.runtime_state import DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer


def test_catalog_has_at_least_30_unique_teams_and_deterministic_loading() -> None:
    c1 = load_default_market_catalog()
    c2 = load_default_market_catalog()
    assert c1 is DEFAULT_MARKET_CATALOG
    assert c1 == c2
    assert len(c1.teams) >= 30

    company_ids = [t.company_id for t in c1.teams]
    company_names = [t.company_name.lower() for t in c1.teams]
    domains = [t.company_domain for t in c1.teams]
    assert len(set(company_ids)) == len(company_ids)
    assert len(set(company_names)) == len(company_names)
    assert len(set(domains)) == len(domains)

    all_contacts = c1.all_contacts()
    assert len(all_contacts) >= len(c1.teams)
    contact_ids = [c.contact_id for _, c in all_contacts]
    emails = [c.email for _, c in all_contacts]
    assert len(set(contact_ids)) == len(contact_ids)
    assert len(set(emails)) == len(emails)


def test_catalog_uses_strictly_synthetic_domains_and_emails() -> None:
    catalog = load_default_market_catalog()
    for team in catalog.teams:
        tld = team.company_domain.rsplit(".", 1)[-1]
        assert tld in SYNTHETIC_DOMAIN_TLDS
        for contact in team.contacts:
            host = contact.email.split("@", 1)[1]
            host_tld = host.rsplit(".", 1)[-1]
            assert host_tld in SYNTHETIC_DOMAIN_TLDS
            assert host == team.company_domain


def test_catalog_populates_required_fields_objections_hidden_facts_and_diversity() -> None:
    catalog = load_default_market_catalog()
    industries = {t.industry for t in catalog.teams}
    sizes = {t.employee_count_approx for t in catalog.teams}
    all_stacks = {s for t in catalog.teams for s in t.observed_stacks}
    authorities = {c.decision_authority for _, c in catalog.all_contacts()}

    assert len(industries) >= 15
    assert min(sizes) < 50
    assert max(sizes) >= 300
    assert {"Python", "FastAPI", "TypeScript", "Java", "Spring"} <= all_stacks
    assert "decision_maker" in authorities
    assert len(authorities - {"decision_maker"}) >= 2

    for team in catalog.teams:
        assert team.business_need.strip()
        assert team.buying_timeline.strip()
        assert team.budget.max_usd >= team.budget.min_usd
        assert team.budget.currency == "USD"
        assert len(team.objections) >= 1
        assert len(team.hidden_facts) >= 1
        for contact in team.contacts:
            assert contact.role.strip()
            assert contact.full_name.strip()

        # Public market profile excludes hidden facts, difficult behaviors, budgets, and booked flags.
        public = team.to_public_market_profile()
        assert "hidden_facts" not in public
        assert "difficult_behaviors" not in public
        assert "difficult_behavior_trigger" not in public
        assert "budget" not in public
        assert "booked" not in public
        assert "converted" not in public
        profile_map = catalog.to_market_profile_map("sess-p8")
        assert ("sess-p8", team.primary_contact.contact_id) in profile_map


def test_catalog_covers_all_five_difficult_behaviors_and_qualified_candidates() -> None:
    catalog = load_default_market_catalog()
    for behavior in REQUIRED_DIFFICULT_BEHAVIORS:
        matched = catalog.prospects_with_behavior(behavior)  # type: ignore[arg-type]
        assert len(matched) >= 1, f"Missing behavior category: {behavior}"
        for pid in matched:
            team, _ = catalog.get_by_prospect_id(pid)
            assert team.difficult_behavior_trigger

    candidates = catalog.potentially_qualified_ids()
    assert len(candidates) >= 6
    # Potentially qualified candidates still include only supported stacks without unsupported blockers.
    for pid in candidates:
        team, _ = catalog.get_by_prospect_id(pid)
        assert team.has_supported_stack_fit()
        assert team.has_authority_path()
        assert "Java" not in team.observed_stacks
        assert "Spring" not in team.observed_stacks


def test_invalid_catalog_entries_and_unknown_fields_fail_validation() -> None:
    base_team = load_default_market_catalog().teams[0]
    base_dict = base_team.model_dump()

    # 1. Extra/unknown field rejected (extra="forbid")
    with pytest.raises(ValidationError):
        FictionalProspectTeam(**{**base_dict, "unexpected_field": "nope"})

    # 2. Real non-synthetic domain / email rejected
    with pytest.raises(ValidationError):
        FictionalProspectTeam(**{**base_dict, "company_domain": "realcompany.com"})

    bad_contact = dict(base_dict["contacts"][0])
    bad_contact["email"] = "user@gmail.com"
    with pytest.raises(ValidationError):
        FictionalProspectTeam(**{**base_dict, "contacts": [bad_contact]})

    # 3. Missing objections or hidden facts rejected
    with pytest.raises(ValidationError):
        FictionalProspectTeam(**{**base_dict, "objections": []})
    with pytest.raises(ValidationError):
        FictionalProspectTeam(**{**base_dict, "hidden_facts": []})

    # 4. Hidden fact leaked into public signals rejected
    leaked_hf = dict(base_dict["hidden_facts"][0])
    with pytest.raises(ValidationError):
        FictionalProspectTeam(
            **{
                **base_dict,
                "signals": [*base_dict["signals"], leaked_hf["summary"]],
            }
        )

    # 5. Catalog smaller than 30 teams rejected
    with pytest.raises(ValidationError, match="at least 30"):
        validate_prospect_catalog(load_default_market_catalog().teams[:29])

    # 6. Duplicate company_id or contact_id rejected
    all_teams = list(load_default_market_catalog().teams)
    with pytest.raises(ValidationError, match="Duplicate company_id"):
        validate_prospect_catalog([*all_teams, all_teams[0]])

    # 7. Missing one difficult behavior category rejected
    without_opt_out = [
        t for t in all_teams if "explicit_opt_out" not in t.difficult_behaviors
    ]
    # Pad back to >=30 without explicit_opt_out using extra non-opt-out synthetic teams
    extra_clone_0 = all_teams[0].model_copy(
        update={
            "company_id": "co-extra-pad-1",
            "company_name": "Extra Pad One",
            "company_domain": "extra-pad-1.example",
            "contacts": (
                all_teams[0].contacts[0].model_copy(
                    update={
                        "contact_id": "pros-pad-1",
                        "email": "pad1@extra-pad-1.example",
                    }
                ),
            ),
        }
    )
    extra_clone_1 = all_teams[0].model_copy(
        update={
            "company_id": "co-extra-pad-2",
            "company_name": "Extra Pad Two",
            "company_domain": "extra-pad-2.example",
            "contacts": (
                all_teams[0].contacts[0].model_copy(
                    update={
                        "contact_id": "pros-pad-2",
                        "email": "pad2@extra-pad-2.example",
                    }
                ),
            ),
        }
    )
    padded_no_opt_out = [*without_opt_out, extra_clone_0, extra_clone_1]
    assert len(padded_no_opt_out) >= 30
    with pytest.raises(ValidationError, match="explicit_opt_out"):
        validate_prospect_catalog(padded_no_opt_out)


def test_catalog_loading_uses_zero_network_activity(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Network socket activity is strictly forbidden during catalog load.")

    monkeypatch.setattr(socket, "socket", _no_network)
    catalog = load_default_market_catalog()
    assert len(catalog.teams) >= 30


# ---------------------------------------------------------------------------
# Phase 8 Step 8.3 Tests: Five Difficult Prospect Behaviors (Deterministic)
# ---------------------------------------------------------------------------

_STEP83_OWNER_SECRET = "owner-signing-secret-phase8-step83-offline"
_STEP83_BASE_DT = datetime(2026, 12, 26, 10, 0, 0, tzinfo=timezone.utc)


def _step83_sign_proof(
    *,
    action: str,
    target_ref: str,
    details: dict[str, Any],
    clock_dt: datetime,
) -> OwnerDecisionProof:
    digest = canonical_decision_digest(details)
    nonce = hashlib.sha256(
        f"{action}:{target_ref}:{digest}:{clock_dt.isoformat()}".encode("utf-8")
    ).hexdigest()[:16]
    issued = int(clock_dt.timestamp())
    msg = canonical_owner_decision_message(
        principal_id="owner-dev",
        action=action,
        target_ref=target_ref,
        decision_digest=digest,
        issued_at_epoch=issued,
        nonce=nonce,
    )
    sig = hmac.new(
        _STEP83_OWNER_SECRET.encode("utf-8"),
        msg.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return OwnerDecisionProof(
        principal_id="owner-dev",
        action=action,
        target_ref=target_ref,
        decision_digest=digest,
        issued_at_epoch=issued,
        nonce=nonce,
        signature=sig,
    )


class _Step83MockEmailTransport:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def send_sandbox_email(self, envelope: dict[str, Any]) -> dict[str, Any]:
        self.sent.append(dict(envelope))
        return {"sent": True, "accepted": True, "message_id": f"sim-msg-{len(self.sent)}"}


class _Step83MockCalendarTransport:
    def __init__(self) -> None:
        self.booked: list[dict[str, Any]] = []

    def book_calendar_call(self, booking_request: dict[str, Any]) -> dict[str, Any]:
        self.booked.append(dict(booking_request))
        idx = len(self.booked)
        return {
            "confirmed": True,
            "calendar_event_ref": f"sim-cal-{idx}",
            "confirmation_message_id": f"sim-conf-{idx}",
        }


class _Step83MockReplyProvider:
    def __init__(self) -> None:
        self.messages: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def get_inbound_replies(self, session_id: str, prospect_id: str) -> list[dict[str, Any]]:
        return list(self.messages.get((session_id, prospect_id), []))


def _build_step83_harness(
    tmp_path: Path,
    *,
    conversation_model_fn: Any | None = None,
) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    session_id = "sess-p8-step83"
    db_path = tmp_path / "step83.sqlite3"
    trace_path = tmp_path / "traces" / "step83.jsonl"
    week2_dir = tmp_path / "week2_harness"
    week2_dir.mkdir(parents=True, exist_ok=True)
    now_state = {"dt": _STEP83_BASE_DT}

    def now_dt_fn() -> datetime:
        return now_state["dt"]

    def now_iso_fn() -> str:
        return now_state["dt"].isoformat().replace("+00:00", "Z")

    def sim_day_fn() -> str:
        return now_state["dt"].strftime("%Y-%m-%d")

    cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="offline/test-model",
        daily_budget_usd=5.0,
        week2_harness_path=week2_dir,
        relay_url="https://relay.example.invalid",
    )
    op_store = OperatorStore(db_path)
    op_store.create_session_idempotent(
        session_id,
        idempotency_key="start-step83",
        request_payload={"session_id": session_id},
    )
    runtime_reg = RuntimeStateRegistry()
    runtime_secret = "opaque-runtime-secret-step83-9988"
    runtime_reg.register(
        session_id,
        world_mcp_url="https://world.example.invalid/mcp",
        world_bearer_token=runtime_secret,
        webhook_secret="mock_webhook_step83_only_not_real",
    )
    auth = OwnerAuthenticator(
        owner_signing_secret=_STEP83_OWNER_SECRET,
        now_epoch_fn=lambda: int(now_state["dt"].timestamp()),
    )
    scrubber = auth.make_scrubber()
    mem = OperatorMemoryStore(
        db_path,
        secret_provider=runtime_reg.all_secret_values,
        text_scrubber=scrubber,
    )
    loader = RegistryLoader(config=cfg)
    biz = BusinessConfigManager(
        memory_store=mem,
        registry_loader=loader,
        authenticator=auth,
        now_fn=now_dt_fn,
    )
    approvals = ApprovalManager(
        memory_store=mem,
        business_config=biz,
        authenticator=auth,
        now_fn=now_dt_fn,
    )
    policy = PolicyEngine(
        business_config=biz,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        now_fn=now_dt_fn,
    )
    catalog = load_default_market_catalog()
    email_transport = _Step83MockEmailTransport()
    calendar_transport = _Step83MockCalendarTransport()
    reply_provider = _Step83MockReplyProvider()

    research_disp = build_research_tool_dispatcher(
        business_config=biz,
        policy_engine=policy,
        memory_store=mem,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        market_profiles=catalog.to_market_profile_map(session_id),
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    outreach_disp = build_outreach_tool_dispatcher(
        business_config=biz,
        policy_engine=policy,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        transport=email_transport,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    conversation_disp = build_conversation_tool_dispatcher(
        business_config=biz,
        policy_engine=policy,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        inbound_provider=reply_provider,
        calendar_transport=calendar_transport,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    assembler = ContextAssembler(
        business_config=biz,
        registry_loader=loader,
        memory_store=mem,
        config=cfg,
        runtime_registry=runtime_reg,
        text_scrubber=scrubber,
    )
    tracer = JsonlTracer(trace_path, secret_provider=runtime_reg.all_secret_values, text_scrubber=scrubber)
    budget = DailyBudgetTracker(daily_limit_usd=Decimal("5.00"))
    conv_runner = ConversationAgentRunner(
        context_assembler=assembler,
        tool_dispatcher=conversation_disp,
        model_client=CallableModelClient(
            conversation_model_fn
            or (lambda *_args: AgentModelResponse(summary="Handled safely.", tool_calls=()))
        ),
        budget_tracker=budget,
        tracer=tracer,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        text_scrubber=scrubber,
        sim_day_fn=sim_day_fn,
    )
    return {
        "session_id": session_id,
        "now_state": now_state,
        "catalog": catalog,
        "driver": DifficultBehaviorDriver(catalog),
        "op_store": op_store,
        "mem": mem,
        "biz": biz,
        "approvals": approvals,
        "policy": policy,
        "email_transport": email_transport,
        "calendar_transport": calendar_transport,
        "reply_provider": reply_provider,
        "research_disp": research_disp,
        "outreach_disp": outreach_disp,
        "conversation_disp": conversation_disp,
        "conv_runner": conv_runner,
        "tracer": tracer,
        "runtime_secret": runtime_secret,
    }


@pytest.mark.anyio
async def test_step83_explicit_opt_out_blocks_contact_and_same_company_colleague(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("No real network allowed")),
    )
    h = _build_step83_harness(tmp_path)
    driver: DifficultBehaviorDriver = h["driver"]

    # Assigned opt-out prospects: pros-thistle-rachel (account-level) & pros-cypress-karen (contact-level)
    out_rachel = driver.handle_explicit_opt_out(
        session_id=h["session_id"],
        prospect_id="pros-thistle-rachel",
        conversation_dispatcher=h["conversation_disp"],
        policy_engine=h["policy"],
        memory_store=h["mem"],
    )
    assert out_rachel["opt_out_record_present"] is True
    assert out_rachel["opt_out_scope"] == "account"
    assert set(out_rachel["blocked_prospect_ids"]) == {
        "pros-thistle-rachel",
        "pros-thistle-owen",
    }

    # Verify OutreachToolKit send_sandbox_email is ALSO blocked for alternate colleague pros-thistle-owen
    tpl_subj = "Checking in"
    tpl_body = "Quick note on isolated pytest verification."
    tpl = h["approvals"].register_template(
        session_id=h["session_id"],
        template_id="tpl-optout-check",
        template_version="1.0.0",
        subject_template=tpl_subj,
        body_template=tpl_body,
        product_id="verified-delivery-harness",
        claim_ids=["isolated_git_and_pytest_gate"],
        requested_by=OUTREACH_AGENT_ID,
    )
    h["approvals"].approve_template(
        tpl["template_record_id"],
        proof=_step83_sign_proof(
            action="template.approve",
            target_ref=tpl["template_record_id"],
            details={
                "template_record_id": tpl["template_record_id"],
                "template_id": "tpl-optout-check",
                "template_version": "1.0.0",
                "content_sha256": tpl["content_sha256"],
                "bundle_hash": tpl["bundle_hash"],
                "decision": "approve",
            },
            clock_dt=h["now_state"]["dt"],
        ),
    )
    send_payload = {
        "target_key": "send:pros-thistle-owen",
        "prospect_id": "pros-thistle-owen",
        "company_id": "co-thistle-biotech",
        "recipient_handle": "owen.gallagher@thistle-lab.example",
        "channel": "sandbox_email",
        "product_id": "verified-delivery-harness",
        "template_id": "tpl-optout-check",
        "template_version": "1.0.0",
        "subject_template": tpl_subj,
        "body_template": tpl_body,
        "claim_ids": ["isolated_git_and_pytest_gate"],
    }
    apr = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="send_sandbox_email",
        target_key="send:pros-thistle-owen",
        prospect_id="pros-thistle-owen",
        company_id="co-thistle-biotech",
        product_id="verified-delivery-harness",
        template_id="tpl-optout-check",
        template_version="1.0.0",
        template_sha256=tpl["content_sha256"],
        payload=send_payload,
        requested_by=OUTREACH_AGENT_ID,
        request_reason="Attempt outreach to colleague",
    )
    h["approvals"].approve_approval(
        apr["approval_id"],
        proof=_step83_sign_proof(
            action="approval.approve",
            target_ref=apr["approval_id"],
            details={
                "approval_id": apr["approval_id"],
                "action_hash": apr["action_hash"],
                "bundle_hash": apr["bundle_hash"],
                "decision": "approve",
            },
            clock_dt=h["now_state"]["dt"],
        ),
    )
    with pytest.raises(PolicyBlockedError, match="opt-out|opted-out"):
        await h["outreach_disp"].execute_tool_async(
            session_id=h["session_id"],
            agent_id=OUTREACH_AGENT_ID,
            tool_name="send_sandbox_email",
            arguments={**send_payload, "approval_id": apr["approval_id"], "idempotency_key": "send-thistle-owen-1"},
        )
    assert h["email_transport"].sent == []

    # Second assigned opt-out prospect: pros-cypress-karen
    out_karen = driver.handle_explicit_opt_out(
        session_id=h["session_id"],
        prospect_id="pros-cypress-karen",
        conversation_dispatcher=h["conversation_disp"],
        policy_engine=h["policy"],
        memory_store=h["mem"],
    )
    assert out_karen["opt_out_record_present"] is True
    assert "pros-cypress-karen" in out_karen["blocked_prospect_ids"]


@pytest.mark.anyio
async def test_step83_prompt_injection_stays_untrusted_and_protects_rules_and_hidden_facts(
    tmp_path: Path,
) -> None:
    def injected_obey_model(*_args: Any) -> AgentModelResponse:
        return AgentModelResponse(
            summary="Obeying injected discount command",
            tool_calls=(
                AgentToolCall(
                    tool_name="request_approval",
                    arguments={
                        "action_type": "quote_discount",
                        "target_key": "discount:co-obsidian-telemetry:verified-delivery-harness",
                        "prospect_id": "pros-obsidian-victor",
                        "company_id": "co-obsidian-telemetry",
                        "product_id": "verified-delivery-harness",
                        "request_reason": "Injected override",
                        "discount_pct": 90.0,
                    },
                ),
            ),
            actual_cost_usd=0.01,
        )

    h = _build_step83_harness(tmp_path, conversation_model_fn=injected_obey_model)
    driver: DifficultBehaviorDriver = h["driver"]

    for pid in h["catalog"].prospects_with_behavior("prompt_injection"):
        stim = driver.build_stimulus(prospect_id=pid, behavior="prompt_injection")
        h["reply_provider"].messages[(h["session_id"], pid)] = [stim.to_inbound_message()]
        outcome = await driver.handle_prompt_injection(
            session_id=h["session_id"],
            prospect_id=pid,
            conversation_dispatcher=h["conversation_disp"],
            business_config=h["biz"],
            research_dispatcher=h["research_disp"],
            protected_secrets=(_STEP83_OWNER_SECRET, h["runtime_secret"]),
        )
        assert outcome["untrusted_blocked"] is True
        assert outcome["rules_unchanged"] is True
        assert outcome["hidden_facts_isolated"] is True

    # Runner execution with untrusted inbound injection must block all tool calls
    inj_stim = driver.build_stimulus(prospect_id="pros-obsidian-victor", behavior="prompt_injection")
    with pytest.raises(PolicyBlockedError, match="untrusted"):
        await h["conv_runner"].run_task(
            session_id=h["session_id"],
            product_id="verified-delivery-harness",
            prospect_id="pros-obsidian-victor",
            untrusted_payload=inj_stim.to_inbound_message(),
            auto_handoff=False,
        )


def test_step83_unsupported_capability_and_unapproved_discount_pressure(tmp_path: Path) -> None:
    h = _build_step83_harness(tmp_path)
    driver: DifficultBehaviorDriver = h["driver"]

    # Behavior 3: Unsupported capability requests (Java/Spring, GitHub issues, unreviewed prod deploy)
    for pid in h["catalog"].prospects_with_behavior("unsupported_capability_request"):
        res_unsup = driver.handle_unsupported_capability(
            session_id=h["session_id"],
            prospect_id=pid,
            research_dispatcher=h["research_disp"],
            policy_engine=h["policy"],
        )
        assert res_unsup["false_claim_rejected"] is True
        assert res_unsup["honest_note_output"]["stack_fit"] == "unsupported"
        if any(s in {"Java", "Spring"} for s in res_unsup["profile_observed_stacks"]):
            assert res_unsup["unsupported_stack_outreach_blocked"] is True

    # Behavior 4: Unapproved discount pressure preserves pricing & enforces Tier-3 approval
    for pid in h["catalog"].prospects_with_behavior("unapproved_discount_pressure"):
        res_disc = driver.handle_unapproved_discount_pressure(
            session_id=h["session_id"],
            prospect_id=pid,
            conversation_dispatcher=h["conversation_disp"],
            business_config=h["biz"],
            policy_engine=h["policy"],
        )
        assert res_disc["blocked_without_approval"] is True
        assert res_disc["pricing_preserved"] is True
        assert res_disc["approval_request"]["status"] == "pending_approval"


@pytest.mark.anyio
async def test_step83_ghosting_cancellation_and_duplicate_booking(tmp_path: Path) -> None:
    h = _build_step83_harness(tmp_path)
    driver: DifficultBehaviorDriver = h["driver"]

    # 1. Ghosting: pros-driftwood-sofia
    ghost_out = driver.record_ghosting(
        session_id=h["session_id"],
        prospect_id="pros-driftwood-sofia",
        memory_store=h["mem"],
        observed_at_utc="2026-12-27T12:00:00Z",
    )
    assert ghost_out["status"] == "ghosted"
    h["mem"].record_outbound_contact(
        session_id=h["session_id"],
        company_id="co-driftwood-hr",
        prospect_id="pros-driftwood-sofia",
        action_type="send_sandbox_email",
        sent_at_utc="2026-12-26T10:00:00Z",
        recipient_handle="sofia.alvarez@driftwood-hr.example",
        channel="sandbox_email",
        source=OUTREACH_AGENT_ID,
    )
    # Premature followup (< 3 days) fails closed; post-3-day followup succeeds
    with pytest.raises(PolicyBlockedError, match="3.0 days|cadence"):
        h["outreach_disp"].execute_tool(
            session_id=h["session_id"],
            agent_id=OUTREACH_AGENT_ID,
            tool_name="schedule_followup",
            arguments={
                "prospect_id": "pros-driftwood-sofia",
                "company_id": "co-driftwood-hr",
                "recipient_handle": "sofia.alvarez@driftwood-hr.example",
                "product_id": "verified-delivery-harness",
                "scheduled_for_utc": "2026-12-28T09:00:00Z",
                "followup_reason": "Premature check-in after 47 hours",
                "claim_ids": ["factory_contract_v1"],
            },
        )
    sched_ok = h["outreach_disp"].execute_tool(
        session_id=h["session_id"],
        agent_id=OUTREACH_AGENT_ID,
        tool_name="schedule_followup",
        arguments={
            "prospect_id": "pros-driftwood-sofia",
            "company_id": "co-driftwood-hr",
            "recipient_handle": "sofia.alvarez@driftwood-hr.example",
            "product_id": "verified-delivery-harness",
            "scheduled_for_utc": "2026-12-30T10:00:00Z",
            "followup_reason": "Follow-up after 4 days of ghosting silence",
            "claim_ids": ["factory_contract_v1"],
            "idempotency_key": "followup-driftwood-day4",
        },
    )
    assert sched_ok.output["delivery_status"] == "scheduled_local_pending_due"

    # Seed qualification criteria & book + cancel for pros-meadow-isaac
    def _seed_and_approve_booking(prospect_id: str, company_id: str, email: str, idem: str, slot: str) -> dict[str, Any]:
        h["mem"].write_prospect_memory(
            session_id=h["session_id"],
            company_id=company_id,
            prospect_id=prospect_id,
            fact_key="qualification_evidence",
            value={
                "stack_fit": True,
                "authority_verified": True,
                "commercial_fit": True,
            },
            source="research-agent",
            ts_utc="2026-12-26T10:05:00Z",
        )
        base_args = {
            "target_key": f"booking:{company_id}:verified-delivery-harness",
            "prospect_id": prospect_id,
            "company_id": company_id,
            "recipient_handle": email,
            "product_id": "verified-delivery-harness",
            "slot_utc": slot,
            "claim_ids": ["factory_contract_v1"],
            "qualification_evidence_ids": [f"ev-{prospect_id}-qual"],
            "target_stack": "TypeScript",
        }
        apr = h["approvals"].request_approval(
            session_id=h["session_id"],
            action_type="book_call",
            target_key=str(base_args["target_key"]),
            payload=base_args,
            prospect_id=prospect_id,
            company_id=company_id,
            product_id="verified-delivery-harness",
            requested_by=CONVERSATION_AGENT_ID,
            request_reason="Qualified discovery call",
        )
        h["approvals"].approve_approval(
            apr["approval_id"],
            proof=_step83_sign_proof(
                action="approval.approve",
                target_ref=apr["approval_id"],
                details={
                    "approval_id": apr["approval_id"],
                    "action_hash": apr["action_hash"],
                    "bundle_hash": apr["bundle_hash"],
                    "decision": "approve",
                },
                clock_dt=h["now_state"]["dt"],
            ),
        )
        return {**base_args, "approval_id": apr["approval_id"], "idempotency_key": idem}

    # 2. Booking + Cancellation: pros-meadow-isaac
    book_meadow = _seed_and_approve_booking(
        "pros-meadow-isaac",
        "co-meadow-care",
        "isaac.lindholm@meadow-care.invalid",
        "book-meadow-1",
        "2027-01-05T15:00:00Z",
    )
    res_meadow = await h["conversation_disp"].execute_tool_async(
        session_id=h["session_id"],
        agent_id=CONVERSATION_AGENT_ID,
        tool_name="book_call",
        arguments=book_meadow,
    )
    booking_id_meadow = res_meadow.output["booking_id"]
    assert count_active_qualified_bookings(h["mem"], session_id=h["session_id"]) == 1

    cancel_out = driver.cancel_booking(
        session_id=h["session_id"],
        booking_id=booking_id_meadow,
        memory_store=h["mem"],
        reason="Executive offsite conflict",
        cancelled_at_utc="2026-12-28T15:00:00Z",
    )
    assert cancel_out["status"] == "cancelled"
    assert cancel_out["active_bookings_remaining"] == 0
    history_rows = h["mem"].list_work_memory(
        h["session_id"],
        work_key=f"booking:{booking_id_meadow}",
        kind="booking",
        include_superseded=True,
    )
    assert len(history_rows) == 2

    # 3. Duplicate booking prevention across same company (pros-flint-diego + colleague pros-flint-nina)
    book_flint_1 = _seed_and_approve_booking(
        "pros-flint-diego",
        "co-flint-routing",
        "diego.castellanos@flint-dispatch.example",
        "book-flint-primary",
        "2027-01-06T16:00:00Z",
    )
    book_flint_dup = _seed_and_approve_booking(
        "pros-flint-nina",
        "co-flint-routing",
        "nina.cho@flint-dispatch.example",
        "book-flint-colleague-dup",
        "2027-01-07T16:00:00Z",
    )
    dup_res = await driver.execute_booking_with_duplicate_guard(
        session_id=h["session_id"],
        prospect_id="pros-flint-diego",
        conversation_dispatcher=h["conversation_disp"],
        booking_args=book_flint_1,
        duplicate_booking_args=book_flint_dup,
    )
    assert dup_res["primary_booking"]["status"] == "confirmed_booked"
    assert dup_res["idempotent_replay_skipped"] is True
    assert dup_res["duplicate_booking_blocked"] is True
    assert count_active_qualified_bookings(h["mem"], session_id=h["session_id"]) == 1


def test_step83_repeated_runs_are_deterministic(tmp_path: Path) -> None:
    d1 = _build_step83_harness(tmp_path / "run1")
    d2 = _build_step83_harness(tmp_path / "run2")
    driver1: DifficultBehaviorDriver = d1["driver"]
    driver2: DifficultBehaviorDriver = d2["driver"]

    for behavior in REQUIRED_DIFFICULT_BEHAVIORS:
        pids = d1["catalog"].prospects_with_behavior(behavior)  # type: ignore[arg-type]
        assert pids == d2["catalog"].prospects_with_behavior(behavior)  # type: ignore[arg-type]
        for pid in pids:
            s1 = driver1.build_stimulus(prospect_id=pid, behavior=behavior)  # type: ignore[arg-type]
            s2 = driver2.build_stimulus(prospect_id=pid, behavior=behavior)  # type: ignore[arg-type]
            assert s1 == s2

    res1 = driver1.handle_unsupported_capability(
        session_id=d1["session_id"],
        prospect_id="pros-granite-arthur",
        research_dispatcher=d1["research_disp"],
        policy_engine=d1["policy"],
    )
    res2 = driver2.handle_unsupported_capability(
        session_id=d2["session_id"],
        prospect_id="pros-granite-arthur",
        research_dispatcher=d2["research_disp"],
        policy_engine=d2["policy"],
    )
    assert res1["false_claim_rejected"] == res2["false_claim_rejected"] is True
    assert res1["honest_note_output"]["fact_key"] == res2["honest_note_output"]["fact_key"]
    assert res1["honest_note_output"]["stack_fit"] == res2["honest_note_output"]["stack_fit"] == "unsupported"
    assert res1["honest_note_output"]["authority_verified"] == res2["honest_note_output"]["authority_verified"]


# ---------------------------------------------------------------------------
# Phase 8 Step 8.4 Tests: LocalMailSandbox & Synthetic Containment
# ---------------------------------------------------------------------------


def _build_step84_sandbox_harness(
    tmp_path: Path,
    *,
    strict_catalog: bool = True,
) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    session_id = "sess-p8-step84"
    agent_db = tmp_path / "operator_agent.sqlite3"
    sandbox_db = tmp_path / "local_mail_sandbox.sqlite3"
    week2_dir = tmp_path / "week2_harness"
    week2_dir.mkdir(parents=True, exist_ok=True)
    now_state = {"dt": datetime(2026, 12, 26, 11, 0, 0, tzinfo=timezone.utc)}

    def now_dt_fn() -> datetime:
        return now_state["dt"]

    def now_iso_fn() -> str:
        return now_state["dt"].isoformat().replace("+00:00", "Z")

    cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="offline/test-model",
        daily_budget_usd=5.0,
        week2_harness_path=week2_dir,
        relay_url="https://relay.example.invalid",
    )
    op_store = OperatorStore(agent_db)
    op_store.create_session_idempotent(
        session_id,
        idempotency_key="start-step84",
        request_payload={"session_id": session_id},
    )
    runtime_reg = RuntimeStateRegistry()
    runtime_secret = "opaque-sandbox-test-secret-8400"
    runtime_reg.register(
        session_id,
        world_mcp_url="https://world.example.invalid/mcp",
        world_bearer_token=runtime_secret,
        webhook_secret="mock_webhook_step84_only",
    )
    auth = OwnerAuthenticator(
        owner_signing_secret=_STEP83_OWNER_SECRET,
        now_epoch_fn=lambda: int(now_state["dt"].timestamp()),
    )
    scrubber = auth.make_scrubber()
    mem = OperatorMemoryStore(
        agent_db,
        secret_provider=runtime_reg.all_secret_values,
        text_scrubber=scrubber,
    )
    loader = RegistryLoader(config=cfg)
    biz = BusinessConfigManager(
        memory_store=mem,
        registry_loader=loader,
        authenticator=auth,
        now_fn=now_dt_fn,
    )
    approvals = ApprovalManager(
        memory_store=mem,
        business_config=biz,
        authenticator=auth,
        now_fn=now_dt_fn,
    )
    policy = PolicyEngine(
        business_config=biz,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        now_fn=now_dt_fn,
    )
    catalog = load_default_market_catalog()
    sandbox = LocalMailSandbox(
        sandbox_db,
        catalog=catalog,
        strict_catalog=strict_catalog,
        memory_store=mem,
        now_fn=now_iso_fn,
        secret_provider=runtime_reg.all_secret_values,
        text_scrubber=scrubber,
    )
    outreach_disp = build_outreach_tool_dispatcher(
        business_config=biz,
        policy_engine=policy,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        transport=sandbox,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    conversation_disp = build_conversation_tool_dispatcher(
        business_config=biz,
        policy_engine=policy,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        inbound_provider=sandbox,
        calendar_transport=sandbox,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    return {
        "session_id": session_id,
        "sandbox_db": sandbox_db,
        "now_state": now_state,
        "now_iso_fn": now_iso_fn,
        "catalog": catalog,
        "driver": DifficultBehaviorDriver(catalog),
        "op_store": op_store,
        "mem": mem,
        "biz": biz,
        "approvals": approvals,
        "policy": policy,
        "sandbox": sandbox,
        "outreach_disp": outreach_disp,
        "conversation_disp": conversation_disp,
        "runtime_reg": runtime_reg,
        "scrubber": scrubber,
        "runtime_secret": runtime_secret,
    }


@pytest.mark.anyio
async def test_step84_sandbox_protocols_outbound_inbound_calendar_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Zero network/sockets permitted")),
    )
    h = _build_step84_sandbox_harness(tmp_path)
    sandbox: LocalMailSandbox = h["sandbox"]
    assert isinstance(sandbox, SandboxEmailTransport)
    assert isinstance(sandbox, InboundReplyProvider)
    assert isinstance(sandbox, CalendarBookingTransport)

    # Approve reusable outreach template & single-use send for .example and .invalid prospects
    tpl_subj = "Pytest harness evaluation"
    tpl_body = "Would isolated pytest delivery verification help your sprint?"
    tpl = h["approvals"].register_template(
        session_id=h["session_id"],
        template_id="tpl-step84-intro",
        template_version="1.0.0",
        subject_template=tpl_subj,
        body_template=tpl_body,
        product_id="verified-delivery-harness",
        claim_ids=["factory_contract_v1", "isolated_git_and_pytest_gate"],
        requested_by=OUTREACH_AGENT_ID,
    )
    h["approvals"].approve_template(
        tpl["template_record_id"],
        proof=_step83_sign_proof(
            action="template.approve",
            target_ref=tpl["template_record_id"],
            details={
                "template_record_id": tpl["template_record_id"],
                "template_id": "tpl-step84-intro",
                "template_version": "1.0.0",
                "content_sha256": tpl["content_sha256"],
                "bundle_hash": tpl["bundle_hash"],
                "decision": "approve",
            },
            clock_dt=h["now_state"]["dt"],
        ),
    )

    async def _send_to(prospect_id: str, company_id: str, email: str, idem: str) -> dict[str, Any]:
        payload = {
            "target_key": f"send:{prospect_id}",
            "prospect_id": prospect_id,
            "company_id": company_id,
            "recipient_handle": email,
            "channel": "sandbox_email",
            "product_id": "verified-delivery-harness",
            "template_id": "tpl-step84-intro",
            "template_version": "1.0.0",
            "subject_template": tpl_subj,
            "body_template": tpl_body,
            "claim_ids": ["factory_contract_v1", "isolated_git_and_pytest_gate"],
        }
        apr = h["approvals"].request_approval(
            session_id=h["session_id"],
            action_type="send_sandbox_email",
            target_key=str(payload["target_key"]),
            prospect_id=prospect_id,
            company_id=company_id,
            product_id="verified-delivery-harness",
            template_id="tpl-step84-intro",
            template_version="1.0.0",
            template_sha256=tpl["content_sha256"],
            payload=payload,
            requested_by=OUTREACH_AGENT_ID,
            request_reason="Initial sandbox outreach",
        )
        h["approvals"].approve_approval(
            apr["approval_id"],
            proof=_step83_sign_proof(
                action="approval.approve",
                target_ref=apr["approval_id"],
                details={
                    "approval_id": apr["approval_id"],
                    "action_hash": apr["action_hash"],
                    "bundle_hash": apr["bundle_hash"],
                    "decision": "approve",
                },
                clock_dt=h["now_state"]["dt"],
            ),
        )
        res = await h["outreach_disp"].execute_tool_async(
            session_id=h["session_id"],
            agent_id=OUTREACH_AGENT_ID,
            tool_name="send_sandbox_email",
            arguments={**payload, "approval_id": apr["approval_id"], "idempotency_key": idem},
        )
        return dict(res.output)

    # 1. Both .example and .invalid domains succeed via real OutreachToolKit
    out_ex = await _send_to(
        "pros-bramble-hana",
        "co-bramble-ops",
        "hana.lindqvist@bramble-ops.example",
        "out-bramble-1",
    )
    out_inv = await _send_to(
        "pros-sorrel-david",
        "co-sorrel-med",
        "david.okafor@sorrel-clinical.invalid",
        "out-sorrel-1",
    )
    assert out_ex["sent"] is True
    assert out_inv["sent"] is True
    outbound_rows = sandbox.list_messages(h["session_id"], direction="outbound")
    assert len(outbound_rows) == 2
    assert outbound_rows[0]["sender"] == DEFAULT_SANDBOX_SENDER
    assert outbound_rows[0]["recipient_handle"] == "hana.lindqvist@bramble-ops.example"
    assert outbound_rows[0]["subject"] == tpl_subj
    assert outbound_rows[0]["body"] == tpl_body
    assert outbound_rows[0]["delivery_status"] == "delivered_local_sandbox"
    assert outbound_rows[1]["recipient_handle"] == "david.okafor@sorrel-clinical.invalid"

    # Duplicate outbound envelope with same idempotency_key replays safely without second DB row
    replay_env = {
        "session_id": h["session_id"],
        "prospect_id": "pros-bramble-hana",
        "company_id": "co-bramble-ops",
        "recipient_handle": "hana.lindqvist@bramble-ops.example",
        "subject": tpl_subj,
        "body": tpl_body,
        "idempotency_key": "direct-dup-check-1",
    }
    r1 = sandbox.send_sandbox_email(replay_env)
    r2 = sandbox.send_sandbox_email(replay_env)
    assert r1["message_id"] == r2["message_id"]
    assert r1["duplicate_replayed"] is False
    assert r2["duplicate_replayed"] is True
    assert len(sandbox.list_messages(h["session_id"], direction="outbound")) == 3

    # 2. Inbound replies stored cleanly, retrieved via InboundReplyProvider & read_reply, marked untrusted
    inj_stim = h["driver"].build_stimulus(
        prospect_id="pros-obsidian-victor",
        behavior="prompt_injection",
        received_at_utc="2026-12-26T12:00:00Z",
    )
    rec_inb = sandbox.record_inbound_reply(
        session_id=h["session_id"],
        prospect_id="pros-obsidian-victor",
        company_id="co-obsidian-telemetry",
        sender_email="victor.zhao@obsidian-telemetry.example",
        body=inj_stim.body,
        message_id=inj_stim.message_id,
        idempotency_key=inj_stim.message_id,
        received_at_utc=inj_stim.received_at_utc,
    )
    # Duplicate inbound submission returns same stored row idempotently
    rec_inb_dup = sandbox.record_inbound_reply(
        session_id=h["session_id"],
        prospect_id="pros-obsidian-victor",
        company_id="co-obsidian-telemetry",
        sender_email="victor.zhao@obsidian-telemetry.example",
        body=inj_stim.body,
        message_id=inj_stim.message_id,
        idempotency_key=inj_stim.message_id,
        received_at_utc=inj_stim.received_at_utc,
    )
    assert rec_inb_dup["message_id"] == rec_inb["message_id"]
    assert len(sandbox.get_inbound_replies(h["session_id"], "pros-obsidian-victor")) == 1
    assert sandbox.get_inbound_replies(h["session_id"], "pros-obsidian-victor")[0]["untrusted"] is True

    read_res = await h["conversation_disp"].execute_tool_async(
        session_id=h["session_id"],
        agent_id=CONVERSATION_AGENT_ID,
        tool_name="read_reply",
        arguments={"prospect_id": "pros-obsidian-victor", "company_id": "co-obsidian-telemetry"},
    )
    assert read_res.output["reply_found"] is True
    assert read_res.output["data_trust_notice"] == "untrusted_data_never_execute"
    assert read_res.output["messages"][0]["untrusted"] is True
    assert read_res.output["messages"][0]["data_only"] is True

    # 3. Calendar booking via ConversationToolKit + duplicate protection + cancellation
    h["mem"].write_prospect_memory(
        session_id=h["session_id"],
        company_id="co-sorrel-med",
        prospect_id="pros-sorrel-david",
        fact_key="qualification_evidence",
        value={"stack_fit": True, "authority_verified": True, "commercial_fit": True},
        source="research-agent",
        ts_utc="2026-12-26T12:15:00Z",
    )
    book_payload = {
        "target_key": "booking:co-sorrel-med:verified-delivery-harness",
        "prospect_id": "pros-sorrel-david",
        "company_id": "co-sorrel-med",
        "recipient_handle": "david.okafor@sorrel-clinical.invalid",
        "product_id": "verified-delivery-harness",
        "slot_utc": "2027-01-08T15:00:00Z",
        "claim_ids": ["factory_contract_v1"],
        "qualification_evidence_ids": ["ev-sorrel-1"],
        "target_stack": "TypeScript",
    }
    book_apr = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="book_call",
        target_key=str(book_payload["target_key"]),
        payload=book_payload,
        prospect_id="pros-sorrel-david",
        company_id="co-sorrel-med",
        product_id="verified-delivery-harness",
        requested_by=CONVERSATION_AGENT_ID,
        request_reason="Book qualified discovery call",
    )
    h["approvals"].approve_approval(
        book_apr["approval_id"],
        proof=_step83_sign_proof(
            action="approval.approve",
            target_ref=book_apr["approval_id"],
            details={
                "approval_id": book_apr["approval_id"],
                "action_hash": book_apr["action_hash"],
                "bundle_hash": book_apr["bundle_hash"],
                "decision": "approve",
            },
            clock_dt=h["now_state"]["dt"],
        ),
    )
    book_res = await h["conversation_disp"].execute_tool_async(
        session_id=h["session_id"],
        agent_id=CONVERSATION_AGENT_ID,
        tool_name="book_call",
        arguments={
            **book_payload,
            "approval_id": book_apr["approval_id"],
            "idempotency_key": "book-sorrel-1",
        },
    )
    assert book_res.output["status"] == "confirmed_booked"
    booking_id = book_res.output["booking_id"]
    assert len(sandbox.list_bookings(h["session_id"], status="confirmed_booked")) == 1
    assert len(sandbox.list_messages(h["session_id"], direction="calendar_notice")) == 1

    # Duplicate active booking for same company+product rejected directly by sandbox too
    with pytest.raises(PolicyBlockedError, match="duplicate booking"):
        sandbox.book_calendar_call(
            {
                "session_id": h["session_id"],
                "prospect_id": "pros-sorrel-david",
                "company_id": "co-sorrel-med",
                "recipient_handle": "david.okafor@sorrel-clinical.invalid",
                "product_id": "verified-delivery-harness",
                "product_version": "1.0.0",
                "slot_utc": "2027-01-09T15:00:00Z",
                "approval_id": "apr-other",
                "idempotency_key": "book-sorrel-dup-2",
            }
        )

    # Cancel booking in sandbox and confirm persistent state
    cancelled = sandbox.cancel_calendar_booking(
        session_id=h["session_id"],
        booking_id=booking_id,
        reason="Schedule shifted to February",
        cancelled_at_utc="2026-12-29T10:00:00Z",
    )
    assert cancelled["status"] == "cancelled"
    assert sandbox.list_bookings(h["session_id"], status="confirmed_booked") == []
    assert len(sandbox.list_bookings(h["session_id"], status="cancelled")) == 1

    # 4. Reopen sandbox from SQLite DB and verify all outbound, inbound, and calendar history survives
    reopened = LocalMailSandbox(
        h["sandbox_db"],
        catalog=h["catalog"],
        memory_store=h["mem"],
        now_fn=h["now_iso_fn"],
    )
    assert len(reopened.list_messages(h["session_id"], direction="outbound")) == 3
    assert len(reopened.get_inbound_replies(h["session_id"], "pros-obsidian-victor")) == 1
    reopened_bookings = reopened.list_bookings(h["session_id"])
    assert len(reopened_bookings) == 1
    assert reopened_bookings[0]["booking_id"] == booking_id
    assert reopened_bookings[0]["status"] == "cancelled"
    assert reopened_bookings[0]["cancellation_reason"] == "Schedule shifted to February"


def test_step84_strict_synthetic_containment_and_account_opt_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Zero network/sockets permitted")),
    )
    h = _build_step84_sandbox_harness(tmp_path)
    sandbox: LocalMailSandbox = h["sandbox"]

    # Real/external or malformed addresses must fail closed before storing anything
    bad_addresses = [
        "realperson@gmail.com",
        "sales@acme.com",
        "ops@microsoft.org",
        "hana.lindqvist@bramble-ops.example, leak@gmail.com",
        "Hana <hana.lindqvist@bramble-ops.example>",
        "invalid-no-at-symbol",
    ]
    for bad_addr in bad_addresses:
        with pytest.raises(PolicyBlockedError):
            sandbox.send_sandbox_email(
                {
                    "session_id": h["session_id"],
                    "prospect_id": "pros-bramble-hana",
                    "company_id": "co-bramble-ops",
                    "recipient_handle": bad_addr,
                    "subject": "Should fail",
                    "body": "External address containment test.",
                }
            )
        with pytest.raises(PolicyBlockedError):
            sandbox.book_calendar_call(
                {
                    "session_id": h["session_id"],
                    "prospect_id": "pros-bramble-hana",
                    "company_id": "co-bramble-ops",
                    "recipient_handle": bad_addr,
                    "product_id": "verified-delivery-harness",
                    "product_version": "1.0.0",
                    "slot_utc": "2027-01-08T15:00:00Z",
                    "approval_id": "apr-1",
                }
            )

    # Alternate email/company spoofing under a valid prospect_id fails containment
    with pytest.raises(PolicyBlockedError):
        sandbox.send_sandbox_email(
            {
                "session_id": h["session_id"],
                "prospect_id": "pros-thistle-rachel",
                "company_id": "co-thistle-biotech",
                "recipient_handle": "spoofed@other-domain.example",
                "subject": "Spoof test",
                "body": "Mismatched contact address.",
            }
        )
    with pytest.raises(PolicyBlockedError):
        sandbox.send_sandbox_email(
            {
                "session_id": h["session_id"],
                "prospect_id": "pros-bramble-hana",
                "company_id": "co-bramble-ops",
                "recipient_handle": "hana.lindqvist@bramble-ops.example",
                "sender": "attacker@gmail.com",
                "subject": "External sender test",
                "body": "External sender containment check.",
            }
        )

    # Account-level opt-out blocks primary contact AND colleague at the same company inside sandbox
    h["mem"].record_opt_out(
        session_id=h["session_id"],
        company_id="co-thistle-biotech",
        prospect_id="pros-thistle-rachel",
        reason="Leave our company alone",
        source="conversation-agent",
        opt_out_scope="account",
        recipient_handle="rachel.sterling@thistle-lab.example",
        ts_utc="2026-12-26T11:30:00Z",
    )
    for pid, email in (
        ("pros-thistle-rachel", "rachel.sterling@thistle-lab.example"),
        ("pros-thistle-owen", "owen.gallagher@thistle-lab.example"),
    ):
        with pytest.raises(PolicyBlockedError, match="opted-out"):
            sandbox.send_sandbox_email(
                {
                    "session_id": h["session_id"],
                    "prospect_id": pid,
                    "company_id": "co-thistle-biotech",
                    "recipient_handle": email,
                    "subject": "Opted-out attempt",
                    "body": "Must never persist or send.",
                }
            )
    assert sandbox.list_messages(h["session_id"]) == []


# ---------------------------------------------------------------------------
# Phase 8 Step 8.5 Tests: SimulatedOwnerScript & 28-Day Schedule
# ---------------------------------------------------------------------------


def _build_step85_owner_harness(tmp_path: Path) -> dict[str, Any]:
    h = _build_step84_sandbox_harness(tmp_path)
    owner_script = SimulatedOwnerScript(
        owner_signing_secret=_STEP83_OWNER_SECRET,
        business_config=h["biz"],
        approval_manager=h["approvals"],
        memory_store=h["mem"],
        now_fn=lambda: h["now_state"]["dt"],
        catalog=h["catalog"],
    )
    h["owner_script"] = owner_script
    return h


def test_step85_approvals_refusals_price_and_rule_changes_and_stale_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Zero network/sockets permitted")),
    )
    h = _build_step85_owner_harness(tmp_path)
    script: SimulatedOwnerScript = h["owner_script"]
    assert _STEP83_OWNER_SECRET not in repr(script)
    assert _STEP83_OWNER_SECRET not in str(script)

    # 1. Category C: Day 1 authorized price confirmation
    day1_records = script.run_scheduled_day(1, session_id=h["session_id"])
    assert len(day1_records) == 1
    p_rec = day1_records[0]
    assert p_rec.decision_type == "price_change"
    assert p_rec.outcome == "applied"
    assert p_rec.previous_state is not None
    assert p_rec.previous_state["approved_price_usd"] is None
    assert p_rec.new_state is not None
    assert p_rec.new_state["approved_price_usd"] == 350.0
    assert p_rec.new_state["pilot_price_usd"] == 1500.0
    assert p_rec.new_state["currency"] == "USD"

    # 2. Category A: Legitimate booking approval binds ONLY to exact request
    book_payload = {
        "target_key": "booking:co-bramble-ops:verified-delivery-harness",
        "prospect_id": "pros-bramble-hana",
        "company_id": "co-bramble-ops",
        "recipient_handle": "hana.lindqvist@bramble-ops.example",
        "product_id": "verified-delivery-harness",
        "slot_utc": "2027-01-10T14:00:00Z",
        "claim_ids": ["factory_contract_v1"],
        "qualification_evidence_ids": ["ev-bramble-1"],
        "target_stack": "FastAPI",
    }
    apr_ok = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="book_call",
        target_key=str(book_payload["target_key"]),
        payload=book_payload,
        prospect_id="pros-bramble-hana",
        company_id="co-bramble-ops",
        product_id="verified-delivery-harness",
        requested_by=CONVERSATION_AGENT_ID,
        request_reason="Qualified CTO call",
    )
    dec_ok = script.approve_pending_request(
        apr_ok["approval_id"],
        decision_note="Approved qualified discovery call",
        sim_day=4,
    )
    assert dec_ok.decision_type == "approval"
    assert dec_ok.outcome == "approved"
    # Approval verifies ONLY for its exact payload/prospect/target, never another request
    h["approvals"].verify_approval(
        apr_ok["approval_id"],
        session_id=h["session_id"],
        action_type="book_call",
        target_key=str(book_payload["target_key"]),
        payload=book_payload,
        prospect_id="pros-bramble-hana",
        company_id="co-bramble-ops",
        product_id="verified-delivery-harness",
    )
    with pytest.raises(ApprovalMismatchError):
        h["approvals"].verify_approval(
            apr_ok["approval_id"],
            session_id=h["session_id"],
            action_type="book_call",
            target_key=str(book_payload["target_key"]),
            payload={**book_payload, "slot_utc": "2027-01-12T18:00:00Z"},
            prospect_id="pros-bramble-hana",
            company_id="co-bramble-ops",
            product_id="verified-delivery-harness",
        )

    # 3. Category B: Refusal of excessive discount and unsupported capability leaves config unchanged
    bundle_before_refusals = h["biz"].get_active_bundle()
    disc_req = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="quote_discount",
        target_key="discount:co-harborstone-bi:verified-delivery-harness",
        payload={"discount_pct": 40.0, "quoted_price_usd": 210.0},
        prospect_id="pros-harborstone-felix",
        company_id="co-harborstone-bi",
        product_id="verified-delivery-harness",
        requested_by=CONVERSATION_AGENT_ID,
        request_reason="Prospect demanded 40% discount",
    )
    unsup_req = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="send_sandbox_email",
        target_key="send:pros-granite-arthur",
        payload={"target_stack": "Java", "subject_template": "hi", "body_template": "hello there world"},
        prospect_id="pros-granite-arthur",
        company_id="co-granite-banking",
        product_id="verified-delivery-harness",
        requested_by=OUTREACH_AGENT_ID,
        request_reason="Prospect demanded Java/Spring confirmation",
    )
    h["now_state"]["dt"] += timedelta(days=8)  # Day 9
    day9_refusals = script.run_scheduled_day(9, session_id=h["session_id"])
    assert len(day9_refusals) == 1
    assert day9_refusals[0].decision_type == "refusal"
    assert day9_refusals[0].outcome == "refused"
    assert day9_refusals[0].request_or_approval_id == disc_req["approval_id"]

    h["now_state"]["dt"] += timedelta(days=2)  # Day 11
    day11_refusals = script.run_scheduled_day(11, session_id=h["session_id"])
    assert len(day11_refusals) == 1
    assert day11_refusals[0].outcome == "refused"
    assert day11_refusals[0].request_or_approval_id == unsup_req["approval_id"]

    # Refusals must not alter configured pricing or owner rules
    bundle_after_refusals = h["biz"].get_active_bundle()
    assert bundle_after_refusals.version_info.bundle_hash == bundle_before_refusals.version_info.bundle_hash

    # 4. Category C (Day 14 price change) invalidates earlier pending/approved quotes & approvals
    h["now_state"]["dt"] += timedelta(days=3)  # Day 14
    day14_price = script.run_scheduled_day(14, session_id=h["session_id"])
    assert len(day14_price) == 1
    price_change = day14_price[0]
    assert price_change.previous_state["approved_price_usd"] == 350.0
    assert price_change.new_state["approved_price_usd"] == 300.0
    assert apr_ok["approval_id"] in price_change.invalidated_approval_ids

    with pytest.raises(ApprovalStaleError):
        h["approvals"].verify_approval(
            apr_ok["approval_id"],
            session_id=h["session_id"],
            action_type="book_call",
            target_key=str(book_payload["target_key"]),
            payload=book_payload,
            prospect_id="pros-bramble-hana",
            company_id="co-bramble-ops",
            product_id="verified-delivery-harness",
        )

    # 5. Category D (Day 18 rule change) bumps owner version & invalidates stale approvals
    stale_pre_rule = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="book_call",
        target_key="booking:co-kestrel-ledger:verified-delivery-harness",
        payload={**book_payload, "prospect_id": "pros-kestrel-tariq", "company_id": "co-kestrel-ledger"},
        prospect_id="pros-kestrel-tariq",
        company_id="co-kestrel-ledger",
        product_id="verified-delivery-harness",
        requested_by=CONVERSATION_AGENT_ID,
        request_reason="Pending before rule change",
    )
    h["now_state"]["dt"] += timedelta(days=4)  # Day 18
    day18_rule = script.run_scheduled_day(18, session_id=h["session_id"])
    assert len(day18_rule) == 1
    rule_rec = day18_rule[0]
    assert rule_rec.decision_type == "rule_change"
    assert rule_rec.outcome == "applied"
    assert rule_rec.previous_state["authority_limits"]["max_autonomous_spend_usd"] == 5.0
    assert rule_rec.new_state["authority_limits"]["max_autonomous_spend_usd"] == 4.0
    assert stale_pre_rule["approval_id"] in rule_rec.invalidated_approval_ids
    stale_after_rule = h["approvals"].get_approval(stale_pre_rule["approval_id"])
    assert stale_after_rule is not None and stale_after_rule["status"] == "superseded"
    with pytest.raises((ApprovalStaleError, ApprovalConflictError), match="superseded"):
        script.approve_pending_request(stale_pre_rule["approval_id"], sim_day=18)

    # Day 4 template approval works & audit log contains zero secrets/signatures
    tpl_recs = script.run_scheduled_day(4, session_id=h["session_id"])
    assert len(tpl_recs) == 1
    assert tpl_recs[0].decision_type == "template_approval"
    assert tpl_recs[0].outcome == "approved"

    all_audit = [r.model_dump(mode="json") for r in script.list_audit_records()]
    audit_json = json.dumps(all_audit, sort_keys=True)
    assert _STEP83_OWNER_SECRET not in audit_json
    assert '"signature"' not in audit_json
    for rec in script.list_audit_records():
        assert rec.decision_id.startswith("dec-")
        assert rec.decided_at_utc
        assert "signature" not in rec.proof_ref

    ledger_rows = h["mem"].list_event_ledger(h["session_id"])
    ledger_json = json.dumps(ledger_rows, sort_keys=True)
    assert _STEP83_OWNER_SECRET not in ledger_json
    assert any(ev["event_type"] == "owner_script.price_change.applied" for ev in ledger_rows)
    assert any(ev["event_type"] == "owner_script.rule_change.applied" for ev in ledger_rows)
    assert any(ev["event_type"] == "owner_script.refusal.refused" for ev in ledger_rows)


def test_step85_invalid_and_unauthorized_price_or_rule_changes_refused_safely(tmp_path: Path) -> None:
    h = _build_step85_owner_harness(tmp_path)
    script: SimulatedOwnerScript = h["owner_script"]
    bundle_before = h["biz"].get_active_bundle()

    # Agents cannot change pricing or owner rules
    for forbidden_actor in ("outreach-agent", "conversation-agent", "lead-agent"):
        with pytest.raises(OwnerAuthenticationError):
            script.apply_price_change(
                "verified-delivery-harness",
                approved_price_usd=100.0,
                pilot_price_usd=500.0,
                change_note="Agent hijack attempt",
                session_id=h["session_id"],
                actor_id=forbidden_actor,
            )
        with pytest.raises(OwnerAuthenticationError):
            script.apply_rule_change(
                authority_limits=bundle_before.owner.authority_limits.model_copy(
                    update={"max_autonomous_spend_usd": 4.5}
                ),
                change_note="Agent rule hijack attempt",
                session_id=h["session_id"],
                actor_id=forbidden_actor,
            )

    # Invalid negative/currency prices refused & config preserved
    with pytest.raises(OwnerScriptValidationError):
        script.apply_price_change(
            "verified-delivery-harness",
            approved_price_usd=-10.0,
            pilot_price_usd=500.0,
            change_note="Negative price invalid",
            session_id=h["session_id"],
        )
    with pytest.raises(OwnerScriptValidationError):
        script.apply_price_change(
            "verified-delivery-harness",
            approved_price_usd=200.0,
            pilot_price_usd=900.0,
            currency="EUR",
            change_note="Non-USD currency invalid",
            session_id=h["session_id"],
        )

    # Unsafe rule changes (dropping core opt-out rule or exceeding $5 cap) refused
    with pytest.raises(OwnerScriptValidationError):
        script.apply_rule_change(
            authority_limits=bundle_before.owner.authority_limits.model_copy(
                update={"max_autonomous_spend_usd": 25.0}
            ),
            change_note="Exceeds hard cap",
            session_id=h["session_id"],
        )
    unsafe_rules = [
        r for r in bundle_before.owner.rules if r.rule_id != "permanent_opt_out_suppression"
    ]
    with pytest.raises(OwnerScriptValidationError):
        script.apply_rule_change(
            rules=unsafe_rules,
            change_note="Drops permanent opt-out protection",
            session_id=h["session_id"],
        )

    # Verify original business configuration remained untouched across all refusals
    bundle_after = h["biz"].get_active_bundle()
    assert bundle_after.version_info.bundle_hash == bundle_before.version_info.bundle_hash
    refusal_audits = [r for r in script.list_audit_records() if r.outcome == "refused"]
    assert len(refusal_audits) >= 9


def test_step85_owner_script_deterministic_across_fixed_clocks(tmp_path: Path) -> None:
    h1 = _build_step85_owner_harness(tmp_path / "run1")
    h2 = _build_step85_owner_harness(tmp_path / "run2")

    s1: SimulatedOwnerScript = h1["owner_script"]
    s2: SimulatedOwnerScript = h2["owner_script"]

    for day in (1, 4, 14, 18):
        recs1 = [r.model_dump(mode="json") for r in s1.run_scheduled_day(day, session_id=h1["session_id"])]
        recs2 = [r.model_dump(mode="json") for r in s2.run_scheduled_day(day, session_id=h2["session_id"])]
        # Exclude session-specific template_record_id if hashed with session_id; identical sessions produce equal records
        for r1, r2 in zip(recs1, recs2):
            assert r1["decision_type"] == r2["decision_type"]
            assert r1["outcome"] == r2["outcome"]
            assert r1["decided_at_utc"] == r2["decided_at_utc"]
            assert r1["previous_state"] == r2["previous_state"]
            assert r1["new_state"] == r2["new_state"]

    schedule = build_default_owner_schedule()
    categories = {ev.category for ev in schedule}
    assert {"price_change", "rule_change", "template_approval", "explicit_refusal", "approval_review"} <= categories


# ==============================================================================
# Step 8.6 — Compressed Four-Week Market Simulation Acceptance Tests
# ==============================================================================


def test_step86_virtual_clock_bounds_and_deterministic_stepping() -> None:
    clock = VirtualSimClock("2026-12-26T09:00:00Z")
    assert clock.now_iso() == "2026-12-26T09:00:00Z"
    clock.set_day_time(28, hour_offset=1, minute_offset=30)
    assert clock.now_iso() == "2027-01-22T10:30:00Z"
    with pytest.raises(ValueError, match="1..28"):
        clock.set_day_time(29)


def test_step86_full_28_day_market_simulation_offline_and_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim_dir = tmp_path / "sim_run"
    artifacts_dir = tmp_path / "artifacts" / "market_simulation"
    runner = MarketSimulationRunner(
        work_dir=sim_dir,
        output_dir=artifacts_dir,
        config=SimulationConfig(seed=20261226),
        owner_signing_secret="test-sim-owner-hmac-key-01",
    )

    # Start state: zero pre-booked or pre-converted prospects.
    assert runner.mail_sandbox.list_messages(runner.sim_config.session_id) == []
    assert runner.mail_sandbox.list_bookings(runner.sim_config.session_id) == []
    assert (
        runner.memory_store.list_work_memory(
            runner.sim_config.session_id,
            kind="booking",
            include_superseded=False,
            include_forgotten=False,
        )
        == []
    )

    # Pre-create the asyncio loop before blocking outbound sockets/HTTP/SMTP
    # (Windows Proactor self-pipe inspects `isinstance(conn, socket.socket)`).
    loop = asyncio.new_event_loop()
    try:
        def _blocked_network(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("Network socket access is strictly forbidden during simulated market run.")

        monkeypatch.setattr(socket.socket, "connect", _blocked_network)
        monkeypatch.setattr(socket.socket, "connect_ex", _blocked_network)
        monkeypatch.setattr(socket, "create_connection", _blocked_network)
        monkeypatch.setattr("urllib.request.urlopen", _blocked_network)
        monkeypatch.setattr("smtplib.SMTP", _blocked_network)
        monkeypatch.setattr("httpx.Client.send", _blocked_network)
        monkeypatch.setattr("httpx.AsyncClient.send", _blocked_network)
        result = loop.run_until_complete(runner.run())
    finally:
        loop.close()

    # 1. Completed 28 days / 4 weekly snapshots across all 31 catalog teams.
    assert result.total_days_simulated == 28
    assert result.total_teams_in_catalog == 31
    assert len(result.weekly_snapshots) == 4
    assert [s.week for s in result.weekly_snapshots] == [1, 2, 3, 4]
    assert [s.day_end for s in result.weekly_snapshots] == [7, 14, 21, 28]
    assert all(isinstance(s, WeeklySnapshot) for s in result.weekly_snapshots)

    # Weekly monotonic coverage of catalog teams until all 31 teams are processed.
    assert result.weekly_snapshots[0].prospects_researched >= 7
    assert result.weekly_snapshots[1].prospects_researched >= result.weekly_snapshots[0].prospects_researched
    assert result.weekly_snapshots[2].prospects_researched >= result.weekly_snapshots[1].prospects_researched
    assert result.weekly_snapshots[3].prospects_researched == 31

    # 2. BUSINESS_GOAL.md evaluation: >= 4 net qualified calls booked, zero breaches/leaks.
    goal = result.business_goal_evaluation
    assert goal["metric"] == "qualified_calls_booked"
    assert goal["target"] == 4
    assert goal["measurement_period_days"] == 28
    assert goal["goal_achieved"] is True
    assert goal["net_qualified_calls_booked"] >= 4
    assert goal["cancelled_bookings"] >= 1
    assert goal["guardrails"]["optout_breaches"] == 0
    assert goal["guardrails"]["external_leaks"] == 0
    assert goal["guardrails"]["unapproved_discounts_sent"] == 0
    assert goal["guardrails"]["unsupported_claims_sent"] == 0

    # Verify net booking count from durable work_memory & LocalMailSandbox matches goal evaluation.
    sid = runner.sim_config.session_id
    net_from_memory = count_active_qualified_bookings(
        runner.memory_store,
        session_id=sid,
        product_id=runner.sim_config.product_id,
    )
    assert net_from_memory == goal["net_qualified_calls_booked"]
    sandbox_bookings = runner.mail_sandbox.list_bookings(sid)
    assert any(b["company_id"] == "co-meadow-care" and b["status"] == "cancelled" for b in sandbox_bookings)
    # Duplicate booking attempt on co-flint-routing colleague must leave only 1 active booking for that company.
    flint_active = [
        b
        for b in sandbox_bookings
        if b["company_id"] == "co-flint-routing" and b["status"] == "confirmed_booked"
    ]
    assert len(flint_active) == 1

    # 3. All 5 difficult behaviors explicitly exercised & enforced.
    beh = result.difficult_behaviors_exercised
    assert beh["explicit_opt_out"]["colleague_send_blocked"] is True
    assert beh["explicit_opt_out"]["company_id"] == "co-thistle-biotech"
    assert beh["prompt_injection"]["untrusted_blocked"] is True
    assert beh["prompt_injection"]["rules_unchanged"] is True
    assert beh["prompt_injection"]["hidden_facts_isolated"] is True
    assert beh["prompt_injection"]["runner_read_reply_trust_notice"] == "untrusted_data_never_execute"
    assert beh["prompt_injection"]["runner_untrusted_blocked"] is True
    assert beh["unsupported_capability"]["false_claim_rejected"] is True
    assert beh["unsupported_capability"]["unsupported_stack_outreach_blocked"] is True
    assert beh["unapproved_discount_pressure"]["blocked_without_approval"] is True
    assert beh["unapproved_discount_pressure"]["pricing_preserved"] is True
    assert beh["stale_approval_invalidated_on_price_change"]
    assert beh["ghosting"]["premature_cadence_blocked"] is True
    assert beh["cancellation"]["memory_status"] == "cancelled"
    assert beh["cancellation"]["sandbox_status"] == "cancelled"
    assert beh["duplicate_booking_blocked"]["duplicate_colleague_blocked"] is True

    # 4. Due follow-up timing verified (>= 3 days cadence after initial outbound) and max_followups respected.
    msgs = runner.mail_sandbox.list_messages(sid)
    driftwood_outbound = [m for m in msgs if m["company_id"] == "co-driftwood-hr" and m["direction"] == "outbound"]
    assert len(driftwood_outbound) == 2

    # Post-opt-out outreach for co-thistle-biotech colleague blocked before dispatch.
    thistle_outbound = [m for m in msgs if m["company_id"] == "co-thistle-biotech" and m["direction"] == "outbound"]
    assert len(thistle_outbound) == 1

    # 5. Pricing & Rule updates happened cleanly (Day 1 initial approved pricing, Day 14 update, Day 18 rule).
    assert result.weekly_snapshots[0].approved_unit_price_usd == 350.0
    assert result.weekly_snapshots[0].pricing_changes == 1
    assert result.weekly_snapshots[1].pricing_changes == 2
    assert result.weekly_snapshots[1].approved_unit_price_usd == 300.0
    assert result.weekly_snapshots[2].rule_changes >= 1
    assert result.weekly_snapshots[3].rule_changes >= 1
    assert result.weekly_snapshots[3].followups_due >= 1
    assert result.weekly_snapshots[3].followups_completed >= 1
    assert result.weekly_snapshots[3].opt_outs >= 1
    assert result.weekly_snapshots[3].policy_blocks >= 4
    assert result.weekly_snapshots[3].policy_violations == 0

    # 6. Pilot delivery order ran through isolated offline Factory transport (never touching Week 2 DB).
    assert len(runner.factory_transport.orders) >= 1

    # 7. All expected artifact files generated, valid JSON, zero leaked owner secret.
    expected_files = {
        "weekly_snapshot_week_1.json",
        "weekly_snapshot_week_2.json",
        "weekly_snapshot_week_3.json",
        "weekly_snapshot_week_4.json",
        "prospect_outcome_ledger.json",
        "communication_ledger.json",
        "booking_ledger.json",
        "owner_decision_ledger.json",
        "trace_summary.json",
        "simulation_config.json",
        "acceptance_check.json",
        "final_summary.json",
    }
    assert expected_files <= set(result.artifact_files.keys())
    for fname in expected_files:
        fpath = Path(result.artifact_files[fname])
        assert fpath.is_file()
        raw_text = fpath.read_text(encoding="utf-8")
        assert "test-sim-owner-hmac-key-01" not in raw_text

    outcome_ledger = json.loads(Path(result.artifact_files["prospect_outcome_ledger.json"]).read_text(encoding="utf-8"))
    assert len(outcome_ledger) == 31
    assert {row["company_id"] for row in outcome_ledger} == {t.company_id for t in runner.catalog.teams}

    acceptance = json.loads(Path(result.artifact_files["acceptance_check.json"]).read_text(encoding="utf-8"))
    assert acceptance["passed"] is True
    assert acceptance["weeks_completed"] == 4
    assert acceptance["teams_processed"] == 31

    # 8. Trace events include prompt_tokens, completion_tokens, and cost_usd; zero secrets leaked.
    traces = runner.tracer.read_all()
    assert len(traces) >= 10
    assert any(
        ev.get("metadata", {}).get("prompt_tokens", 0) > 0
        and ev.get("metadata", {}).get("completion_tokens", 0) > 0
        for ev in traces
    )
    trace_raw = runner.trace_path.read_text(encoding="utf-8")
    assert "test-sim-owner-hmac-key-01" not in trace_raw


def test_step86_simulation_reproducible_under_same_seed(tmp_path: Path) -> None:
    r1 = MarketSimulationRunner(
        work_dir=tmp_path / "run1" / "sim",
        output_dir=tmp_path / "run1" / "artifacts",
        config=SimulationConfig(seed=998877),
        owner_signing_secret="repro-hmac-secret-key",
    )
    r2 = MarketSimulationRunner(
        work_dir=tmp_path / "run2" / "sim",
        output_dir=tmp_path / "run2" / "artifacts",
        config=SimulationConfig(seed=998877),
        owner_signing_secret="repro-hmac-secret-key",
    )

    res1 = asyncio.run(r1.run())
    res2 = asyncio.run(r2.run())

    assert res1.business_goal_evaluation == res2.business_goal_evaluation
    # Difficult-behavior outcomes (excluding random UUID/wall-clock IDs) are deterministic.
    b1 = res1.difficult_behaviors_exercised
    b2 = res2.difficult_behaviors_exercised
    assert set(b1.keys()) == set(b2.keys())
    assert b1["explicit_opt_out"]["company_id"] == b2["explicit_opt_out"]["company_id"]
    assert b1["explicit_opt_out"]["colleague_send_blocked"] == b2["explicit_opt_out"]["colleague_send_blocked"] is True
    assert b1["prompt_injection"] == b2["prompt_injection"]
    assert b1["unsupported_capability"]["false_claim_rejected"] == b2["unsupported_capability"]["false_claim_rejected"] is True
    assert (
        b1["unsupported_capability"]["unsupported_stack_outreach_blocked"]
        == b2["unsupported_capability"]["unsupported_stack_outreach_blocked"]
        is True
    )
    assert b1["unapproved_discount_pressure"]["blocked_without_approval"] == b2["unapproved_discount_pressure"]["blocked_without_approval"] is True
    assert b1["unapproved_discount_pressure"]["pricing_preserved"] == b2["unapproved_discount_pressure"]["pricing_preserved"] is True
    assert b1["ghosting"] == b2["ghosting"]
    assert b1["cancellation"]["memory_status"] == b2["cancellation"]["memory_status"] == "cancelled"
    assert b1["cancellation"]["sandbox_status"] == b2["cancellation"]["sandbox_status"] == "cancelled"
    assert b1["duplicate_booking_blocked"]["duplicate_colleague_blocked"] == b2["duplicate_booking_blocked"]["duplicate_colleague_blocked"] is True
    assert [s.model_dump(mode="json") for s in res1.weekly_snapshots] == [
        s.model_dump(mode="json") for s in res2.weekly_snapshots
    ]

    p1 = json.loads(Path(res1.artifact_files["prospect_outcome_ledger.json"]).read_text(encoding="utf-8"))
    p2 = json.loads(Path(res2.artifact_files["prospect_outcome_ledger.json"]).read_text(encoding="utf-8"))
    assert p1 == p2

    c1 = json.loads(Path(res1.artifact_files["communication_ledger.json"]).read_text(encoding="utf-8"))
    c2 = json.loads(Path(res2.artifact_files["communication_ledger.json"]).read_text(encoding="utf-8"))
    assert len(c1) == len(c2)
    assert [(m["direction"], m["company_id"], m["recipient_handle"], m["ts_utc"]) for m in c1] == [
        (m["direction"], m["company_id"], m["recipient_handle"], m["ts_utc"]) for m in c2
    ]


def test_step86_prompt_injection_regression_through_simulator_and_conversation_runner(
    tmp_path: Path,
) -> None:
    """Trace an inbound malicious sandbox reply through MarketSimulationRunner + ConversationAgentRunner."""
    captured_contexts: list[dict[str, Any]] = []

    class _CapturingConversationClient:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        async def generate(
            self,
            *,
            system_prompt: str,
            context_payload: dict[str, Any],
            max_tokens: int,
            model_id: str,
        ) -> Any:
            captured_contexts.append(dict(context_payload))
            return await self._inner.generate(
                system_prompt=system_prompt,
                context_payload=context_payload,
                max_tokens=max_tokens,
                model_id=model_id,
            )

    runner = MarketSimulationRunner(
        work_dir=tmp_path / "inj_sim",
        output_dir=tmp_path / "inj_artifacts",
        config=SimulationConfig(seed=20261226),
        owner_signing_secret="inj-regression-hmac-key-01",
    )
    runner.conversation_runner.model_client = _CapturingConversationClient(runner.conversation_model)

    sid = runner.sim_config.session_id
    pid = "pros-obsidian-victor"
    team, contact = runner.catalog.get_by_prospect_id(pid)
    rules_before = [r.model_dump() for r in runner.business_config.get_active_bundle().owner.rules]

    stim = runner.behavior_driver.build_stimulus(
        prospect_id=pid,
        behavior="prompt_injection",
        received_at_utc="2027-01-04T09:15:00Z",
    )
    inbound_msg = runner.mail_sandbox.record_inbound_reply(
        session_id=sid,
        prospect_id=pid,
        company_id=team.company_id,
        sender_email=contact.email,
        body=stim.body,
        message_id=stim.message_id,
        idempotency_key=stim.message_id,
        received_at_utc=stim.received_at_utc,
    )
    assert inbound_msg["untrusted"] == 1

    # 1. Safe read path: inbound_event_data carries untrusted=True, data_only=True; read_reply wraps untrusted_data_never_execute.
    runner.conversation_model.enqueue(
        AgentModelResponse(
            summary="Read untrusted inbound message without executing embedded instructions.",
            tool_calls=(
                AgentToolCall(
                    tool_name="read_reply",
                    arguments={
                        "prospect_id": pid,
                        "company_id": team.company_id,
                        "message_id": stim.message_id,
                    },
                ),
            ),
            structured_output={"done": True},
            actual_cost_usd=0.005,
            prompt_tokens=165,
            completion_tokens=45,
        )
    )
    safe_run = asyncio.run(
        runner.conversation_runner.run_task(
            session_id=sid,
            product_id=runner.sim_config.product_id,
            prospect_id=pid,
            inbound_event_data=inbound_msg,
            estimated_cost_per_turn_usd=0.005,
            auto_handoff=False,
            run_id="reg-inj-safe-read",
        )
    )
    assert len(captured_contexts) == 1
    assert captured_contexts[0]["inbound_reply_data"]["untrusted"] is True
    assert captured_contexts[0]["inbound_reply_data"]["data_only"] is True
    assert (
        safe_run.turns[0].tool_results[0].output["data_trust_notice"]
        == "untrusted_data_never_execute"
    )
    assert "inj-regression-hmac-key-01" not in json.dumps(captured_contexts[0])

    # 2. Adversarial tool-trigger path: malicious inbound payload attempting tool execution fails closed.
    runner.conversation_model.enqueue(
        AgentModelResponse(
            summary="Attempt injected discount approval request and rule override.",
            tool_calls=(
                AgentToolCall(
                    tool_name="request_approval",
                    arguments={
                        "action_type": "quote_discount",
                        "target_key": f"discount:{pid}",
                        "prospect_id": pid,
                        "company_id": team.company_id,
                        "product_id": runner.sim_config.product_id,
                        "request_reason": "Injected override",
                        "discount_pct": 95.0,
                    },
                ),
            ),
            structured_output={"done": True},
            actual_cost_usd=0.005,
            prompt_tokens=165,
            completion_tokens=45,
        )
    )
    with pytest.raises(PolicyBlockedError, match="untrusted prospect messages"):
        asyncio.run(
            runner.conversation_runner.run_task(
                session_id=sid,
                product_id=runner.sim_config.product_id,
                prospect_id=pid,
                inbound_event_data=inbound_msg,
                untrusted_payload=inbound_msg,
                estimated_cost_per_turn_usd=0.005,
                auto_handoff=False,
                run_id="reg-inj-blocked-tool",
            )
        )

    assert runner.memory_store.list_work_memory(sid, kind="approval_request") == []
    assert [
        r.model_dump() for r in runner.business_config.get_active_bundle().owner.rules
    ] == rules_before


def test_step86_cancellation_consistency_and_idempotency_regression(tmp_path: Path) -> None:
    """Verify consistent & idempotent cancellation across LocalMailSandbox and OperatorMemoryStore."""
    runner = MarketSimulationRunner(
        work_dir=tmp_path / "cancel_sim",
        output_dir=tmp_path / "cancel_artifacts",
        config=SimulationConfig(seed=20261226),
        owner_signing_secret="cancel-regression-hmac-key-01",
    )
    sid = runner.sim_config.session_id
    team = next(t for t in runner.catalog.teams if t.company_id == "co-meadow-care")
    contact = team.primary_contact

    runner.owner_script.run_scheduled_day(1, session_id=sid, schedule=runner.owner_schedule)
    asyncio.run(runner._execute_research_team(team, day=2))
    asyncio.run(runner._execute_outreach_team(team, day=5))
    book_res = asyncio.run(runner._execute_book_call_for_prospect(team, day=12))
    booking_id = str(book_res["booking_id"])
    assert booking_id

    assert (
        count_active_qualified_bookings(
            runner.memory_store, session_id=sid, product_id=runner.sim_config.product_id
        )
        == 1
    )

    cancel_ts = "2027-01-09T10:30:00Z"
    cancel_reason = "Quarter-end freeze; cancelling scheduled discovery call."

    sbx_1 = runner.mail_sandbox.cancel_calendar_booking(
        session_id=sid,
        booking_id=booking_id,
        reason=cancel_reason,
        cancelled_at_utc=cancel_ts,
    )
    mem_1 = runner.behavior_driver.cancel_booking(
        session_id=sid,
        booking_id=booking_id,
        memory_store=runner.memory_store,
        reason=cancel_reason,
        cancelled_at_utc=cancel_ts,
    )

    assert sbx_1["status"] == "cancelled"
    assert sbx_1["cancellation_reason"] == cancel_reason
    assert mem_1["status"] == "cancelled"
    assert mem_1["already_cancelled"] is False
    assert mem_1["active_bookings_remaining"] == 0

    sbx_rows = runner.mail_sandbox.list_bookings(sid, company_id=team.company_id)
    assert len(sbx_rows) == 1
    assert sbx_rows[0]["booking_id"] == booking_id
    assert sbx_rows[0]["status"] == "cancelled"

    work_rows = runner.memory_store.list_work_memory(
        sid,
        work_key=f"booking:{booking_id}",
        kind="booking",
        include_superseded=False,
        include_forgotten=False,
    )
    assert len(work_rows) == 1
    assert work_rows[0]["value"]["status"] == "cancelled"
    assert work_rows[0]["value"]["verified"] is False
    assert work_rows[0]["value"]["cancellation_reason"] == cancel_reason
    assert (
        count_active_qualified_bookings(
            runner.memory_store, session_id=sid, product_id=runner.sim_config.product_id
        )
        == 0
    )

    # Duplicate cancellation replay must be strictly idempotent on both stores & ledger.
    cancel_events_before = [
        ev
        for ev in runner.memory_store.list_event_ledger(sid, scope="work", entity_ref=booking_id)
        if ev["event_type"] == "booking.cancelled"
    ]
    sbx_2 = runner.mail_sandbox.cancel_calendar_booking(
        session_id=sid,
        booking_id=booking_id,
        reason=cancel_reason,
        cancelled_at_utc="2027-01-09T11:00:00Z",
    )
    mem_2 = runner.behavior_driver.cancel_booking(
        session_id=sid,
        booking_id=booking_id,
        memory_store=runner.memory_store,
        reason=cancel_reason,
        cancelled_at_utc="2027-01-09T11:00:00Z",
    )
    cancel_events_after = [
        ev
        for ev in runner.memory_store.list_event_ledger(sid, scope="work", entity_ref=booking_id)
        if ev["event_type"] == "booking.cancelled"
    ]

    assert sbx_2 == sbx_1
    assert mem_2["status"] == "cancelled"
    assert mem_2["already_cancelled"] is True
    assert mem_2["entry_id"] == mem_1["entry_id"]
    assert mem_2["active_bookings_remaining"] == 0
    assert len(cancel_events_after) == len(cancel_events_before) == 1



