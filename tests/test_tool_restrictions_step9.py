"""Phase 6 Step 9 tests: Comprehensive Tool Restrictions and Policy Enforcement."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import hmac
import json
from pathlib import Path
import shutil
import sqlite3
from typing import Any
import uuid

import pytest
import yaml

from operator_agent.agents_base import (
    AgentOutputValidationError,
    ToolDispatcher,
)
from operator_agent.approvals import ApprovalManager, BusinessConfigManager
from operator_agent.config import OperatorConfig
from operator_agent.conversation_agent import (
    CONVERSATION_AGENT_ID,
    ConversationToolKit,
    build_conversation_tool_dispatcher,
)
from operator_agent.lead_agent import LEAD_AGENT_ID, build_lead_tool_dispatcher
from operator_agent.memory import OperatorMemoryStore, OutboxReconciliationError
from operator_agent.outreach_agent import (
    OUTREACH_AGENT_ID,
    OutreachToolKit,
    build_outreach_tool_dispatcher,
)
from operator_agent.owner_auth import (
    OwnerAuthenticationError,
    OwnerAuthenticator,
    OwnerDecisionProof,
    canonical_decision_digest,
    canonical_owner_decision_message,
)
from operator_agent.pilot_delivery import (
    PILOT_DELIVERY_AGENT_ID,
    PilotDeliveryToolKit,
    build_pilot_delivery_tool_dispatcher,
)
from operator_agent.policy import (
    PolicyActionRequest,
    PolicyApprovalRequiredError,
    PolicyBlockedError,
    PolicyEngine,
    build_policy_protected_dispatcher,
)
from operator_agent.registries import RegistryLoader
from operator_agent.research_agent import build_research_tool_dispatcher
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNER_SIGNING_SECRET = "test-owner-signing-secret-step9-9001"
BASE_DT = datetime.now(timezone.utc).replace(microsecond=0)
BASE_ISO = BASE_DT.isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Offline Fakes & Harness Helpers
# ---------------------------------------------------------------------------


class FakeEmailTransport:
    def __init__(self, *, delay_seconds: float = 0.0, opaque_echo: str | None = None) -> None:
        self.delay_seconds = delay_seconds
        self.opaque_echo = opaque_echo
        self.sent_envelopes: list[dict[str, Any]] = []

    async def send_sandbox_email(self, envelope: dict[str, Any]) -> dict[str, Any]:
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        self.sent_envelopes.append(dict(envelope))
        msg_id = f"msg-{len(self.sent_envelopes)}"
        if self.opaque_echo:
            msg_id = f"{msg_id}-{self.opaque_echo}"
        return {
            "accepted": True,
            "message_id": msg_id,
            "provider_status": "queued_sandbox",
        }


class FakeCalendarTransport:
    def __init__(self, *, delay_seconds: float = 0.0) -> None:
        self.delay_seconds = delay_seconds
        self.booked_calls: list[dict[str, Any]] = []

    async def book_calendar_call(self, booking_request: dict[str, Any]) -> dict[str, Any]:
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        self.booked_calls.append(dict(booking_request))
        idx = len(self.booked_calls)
        return {
            "confirmed": True,
            "calendar_event_ref": f"cal-evt-{idx}",
            "confirmation_message_id": f"cal-msg-{idx}",
        }


class FakeReplyProvider:
    def __init__(self) -> None:
        self.replies: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def get_inbound_replies(self, session_id: str, prospect_id: str) -> list[dict[str, Any]]:
        return list(self.replies.get((session_id, prospect_id), []))


class FakeFactoryTransport:
    def __init__(self, *, delay_seconds: float = 0.0) -> None:
        self.delay_seconds = delay_seconds
        self.submitted_orders: list[dict[str, Any]] = []
        self.status_calls: list[str] = []
        self.order_states: dict[str, dict[str, Any]] = {}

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
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        self.submitted_orders.append(
            {
                "order_id": order_id,
                "run_id": run_id,
                "kind": kind,
                "client_name": client_name,
                "request_text": request_text,
                "world": dict(world),
                "virtual_now": virtual_now,
                "product_id": product_id,
            }
        )
        resolved_pid = product_id or order_id
        self.order_states[order_id] = {
            "order_id": order_id,
            "state": "queued",
            "stage": "Order accepted",
        }
        return {
            "accepted": True,
            "product_id": resolved_pid,
            "message": "Order accepted for processing.",
        }

    async def order_status(self, *, order_id: str) -> dict[str, Any]:
        self.status_calls.append(order_id)
        return dict(
            self.order_states.get(
                order_id,
                {"order_id": order_id, "state": "queued", "stage": "Order accepted"},
            )
        )

    async def deliver(
        self,
        *,
        product_id: str,
        request_id: str,
        kind: str,
        virtual_now: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return {"request_id": request_id, "status": "handled", "summary": "Delivered"}


def _sign_owner_proof(
    *,
    action: str,
    target_ref: str,
    details: dict[str, Any],
    epoch: int | None = None,
    principal_id: str = "owner-dev",
) -> OwnerDecisionProof:
    eff_epoch = int(epoch) if epoch is not None else int(BASE_DT.timestamp())
    digest = canonical_decision_digest(details)
    nonce = uuid.uuid4().hex
    msg = canonical_owner_decision_message(
        principal_id=principal_id,
        action=action,
        target_ref=target_ref,
        decision_digest=digest,
        issued_at_epoch=eff_epoch,
        nonce=nonce,
    )
    signature = hmac.new(
        OWNER_SIGNING_SECRET.encode("utf-8"),
        msg.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return OwnerDecisionProof(
        principal_id=principal_id,
        action=action,
        target_ref=target_ref,
        decision_digest=digest,
        issued_at_epoch=eff_epoch,
        nonce=nonce,
        signature=signature,
    )


def _patch_agent_policy_tier(
    registries_dir: Path,
    *,
    agent_id: str,
    tool_name: str,
    tier: str,
) -> None:
    yaml_path = registries_dir / "agents" / f"{agent_id}.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data["policy_tiers"][tool_name] = tier
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _build_step9_harness(
    tmp_path: Path,
    *,
    agent_tier_overrides: list[tuple[str, str, str]] | None = None,
    email_transport: FakeEmailTransport | None = None,
    calendar_transport: FakeCalendarTransport | None = None,
    factory_transport: FakeFactoryTransport | None = None,
    opaque_secret: str = "opaque_step9_secret_token_z9x8",
) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    reg_dir = tmp_path / "registries"
    shutil.copytree(REPO_ROOT / "registries", reg_dir, dirs_exist_ok=True)
    shutil.copytree(REPO_ROOT / "schemas", tmp_path / "schemas", dirs_exist_ok=True)
    if agent_tier_overrides:
        for aid, tname, tier in agent_tier_overrides:
            _patch_agent_policy_tier(reg_dir, agent_id=aid, tool_name=tname, tier=tier)

    week2_dir = tmp_path / "week2_harness"
    week2_dir.mkdir(parents=True, exist_ok=True)
    now_state = {"dt": BASE_DT}

    def now_dt_fn() -> datetime:
        return now_state["dt"]

    def now_iso_fn() -> str:
        return now_state["dt"].isoformat().replace("+00:00", "Z")

    session_id = "sess-step9"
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
    db_path = tmp_path / "operator.sqlite3"
    trace_path = tmp_path / "traces" / "step9.jsonl"

    op_store = OperatorStore(db_path)
    op_store.create_session_idempotent(
        session_id,
        idempotency_key="start-step9-1",
        request_payload={"session_id": session_id},
    )

    runtime_reg = RuntimeStateRegistry()
    runtime_reg.register(
        session_id,
        world_mcp_url="https://sandbox.invalid/world",
        world_bearer_token=opaque_secret,
        webhook_secret="whsec_step9_secret_9001",
    )

    loader = RegistryLoader(registries_dir=reg_dir, config=cfg)
    loader.load(force_reload=True)
    auth = OwnerAuthenticator(
        owner_signing_secret=OWNER_SIGNING_SECRET,
        now_epoch_fn=lambda: int(now_state["dt"].timestamp()),
    )
    scrubber = auth.make_scrubber()

    mem = OperatorMemoryStore(
        db_path,
        secret_provider=lambda: runtime_reg.all_secret_values(),
        text_scrubber=scrubber,
    )
    biz_cfg = BusinessConfigManager(
        memory_store=mem,
        registry_loader=loader,
        authenticator=auth,
        now_fn=now_dt_fn,
    )
    approvals = ApprovalManager(
        memory_store=mem,
        business_config=biz_cfg,
        authenticator=auth,
        now_fn=now_dt_fn,
    )
    policy = PolicyEngine(
        business_config=biz_cfg,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        now_fn=now_dt_fn,
    )
    tracer = JsonlTracer(
        trace_path,
        secret_provider=lambda: runtime_reg.all_secret_values(),
        text_scrubber=scrubber,
    )

    e_tx = email_transport or FakeEmailTransport()
    c_tx = calendar_transport or FakeCalendarTransport()
    f_tx = factory_transport or FakeFactoryTransport()
    reply_prov = FakeReplyProvider()

    market_profiles = {
        ("harbor-systems", "p-omar"): {
            "prospect_id": "p-omar",
            "company_id": "harbor-systems",
            "contact_name": "Omar Farooq",
            "observed_stacks": ["Python", "FastAPI"],
            "stack_fit": True,
            "authority_verified": True,
            "commercial_fit": True,
        }
    }

    lead_disp = build_lead_tool_dispatcher(
        business_config=biz_cfg,
        policy_engine=policy,
        memory_store=mem,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    research_disp = build_research_tool_dispatcher(
        business_config=biz_cfg,
        policy_engine=policy,
        memory_store=mem,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        market_profiles=market_profiles,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    outreach_disp = build_outreach_tool_dispatcher(
        business_config=biz_cfg,
        policy_engine=policy,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        transport=e_tx,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    conv_disp = build_conversation_tool_dispatcher(
        business_config=biz_cfg,
        policy_engine=policy,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        inbound_provider=reply_prov,
        calendar_transport=c_tx,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    pilot_disp = build_pilot_delivery_tool_dispatcher(
        business_config=biz_cfg,
        policy_engine=policy,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
        factory_transport=f_tx,
        text_scrubber=scrubber,
        now_fn=now_iso_fn,
    )
    return {
        "tmp_path": tmp_path,
        "db_path": db_path,
        "trace_path": trace_path,
        "session_id": session_id,
        "opaque_secret": opaque_secret,
        "now_state": now_state,
        "now_iso_fn": now_iso_fn,
        "operator_store": op_store,
        "runtime_registry": runtime_reg,
        "loader": loader,
        "memory_store": mem,
        "business_config": biz_cfg,
        "approvals": approvals,
        "policy_engine": policy,
        "tracer": tracer,
        "scrubber": scrubber,
        "email_transport": e_tx,
        "calendar_transport": c_tx,
        "factory_transport": f_tx,
        "reply_provider": reply_prov,
        "dispatchers": {
            LEAD_AGENT_ID: lead_disp,
            "research-agent": research_disp,
            OUTREACH_AGENT_ID: outreach_disp,
            CONVERSATION_AGENT_ID: conv_disp,
            PILOT_DELIVERY_AGENT_ID: pilot_disp,
        },
        "toolkits": {
            OUTREACH_AGENT_ID: OutreachToolKit(
                business_config=biz_cfg,
                memory_store=mem,
                approval_manager=approvals,
                policy_engine=policy,
                operator_store=op_store,
                runtime_registry=runtime_reg,
                transport=e_tx,
                text_scrubber=scrubber,
                now_fn=now_iso_fn,
            ),
            CONVERSATION_AGENT_ID: ConversationToolKit(
                business_config=biz_cfg,
                memory_store=mem,
                approval_manager=approvals,
                policy_engine=policy,
                operator_store=op_store,
                runtime_registry=runtime_reg,
                inbound_provider=reply_prov,
                calendar_transport=c_tx,
                text_scrubber=scrubber,
                now_fn=now_iso_fn,
            ),
            PILOT_DELIVERY_AGENT_ID: PilotDeliveryToolKit(
                business_config=biz_cfg,
                memory_store=mem,
                approval_manager=approvals,
                policy_engine=policy,
                operator_store=op_store,
                runtime_registry=runtime_reg,
                factory_transport=f_tx,
                text_scrubber=scrubber,
                now_fn=now_iso_fn,
            ),
        },
    }


def _seed_qualified_prospect(h: dict[str, Any], *, prospect_id: str = "p-omar", company_id: str = "harbor-systems") -> str:
    ev = h["memory_store"].write_prospect_memory(
        session_id=h["session_id"],
        company_id=company_id,
        prospect_id=prospect_id,
        fact_key="qualification",
        value={
            "prospect_id": prospect_id,
            "stack_fit": True,
            "authority_verified": True,
            "commercial_fit": True,
            "observed_stacks": ["Python", "FastAPI"],
        },
        source="research-agent",
    )
    return str(ev["entry_id"])


def _seed_verified_booking(
    h: dict[str, Any],
    *,
    prospect_id: str = "p-omar",
    company_id: str = "harbor-systems",
    booking_id: str = "book-1",
) -> None:
    h["memory_store"].write_prospect_memory(
        session_id=h["session_id"],
        company_id=company_id,
        prospect_id=prospect_id,
        fact_key="delivery_contact",
        value={
            "prospect_id": prospect_id,
            "name": "Omar",
            "email": f"{prospect_id}@{company_id}.example",
            "repo_url": f"https://github.example/{company_id}/service",
        },
        source=CONVERSATION_AGENT_ID,
    )
    h["memory_store"].write_work_memory(
        session_id=h["session_id"],
        work_key=f"booking:{company_id}:{prospect_id}:{booking_id}",
        kind="booking",
        prospect_id=prospect_id,
        product_id="verified-delivery-harness",
        durable=True,
        source=CONVERSATION_AGENT_ID,
        ts_utc=h["now_iso_fn"](),
        value={
            "booking_id": booking_id,
            "prospect_id": prospect_id,
            "company_id": company_id,
            "product_id": "verified-delivery-harness",
            "status": "confirmed_booked",
            "verified": True,
            "qualified": True,
            "confirmed": True,
            "calendar_event_ref": "cal-evt-seed-1",
            "confirmation_message_id": "cal-msg-seed-1",
        },
    )


def _approved_send_args(
    h: dict[str, Any],
    *,
    prospect_id: str = "p-omar",
    company_id: str = "harbor-systems",
    recipient_handle: str = "omar@harbor.example",
    product_id: str = "verified-delivery-harness",
    target_key: str = "harbor-systems:p-omar:send-1",
    idempotency_key: str = "send-omar-1",
    quoted_price_usd: float | None = None,
    discount_requested: bool = False,
    discount_pct: float | None = None,
    custom_terms: bool = False,
    target_stack: str | None = "Python",
    claim_ids: tuple[str, ...] = ("isolated_git_and_pytest_gate",),
    approve_template: bool = True,
    approve_send: bool = True,
    ttl_seconds: int = 86400,
) -> tuple[dict[str, Any], str]:
    app_mgr: ApprovalManager = h["approvals"]
    sid = h["session_id"]
    bundle = h["business_config"].get_active_bundle()
    subj = "Verified CI gate check for Python teams"
    bod = "Quick note about verified CI gates running in an isolated git worktree."

    tpl_id = f"tpl-{uuid.uuid4().hex[:10]}"
    tpl_rec = app_mgr.register_template(
        session_id=sid,
        template_id=tpl_id,
        template_version="1.0.0",
        subject_template=subj,
        body_template=bod,
        product_id=product_id,
        claim_ids=claim_ids,
        requested_by=OUTREACH_AGENT_ID,
    )
    if approve_template:
        tpl_proof = _sign_owner_proof(
            action="template.approve",
            target_ref=str(tpl_rec["template_record_id"]),
            details={
                "template_record_id": str(tpl_rec["template_record_id"]),
                "template_id": tpl_id,
                "template_version": "1.0.0",
                "content_sha256": tpl_rec["content_sha256"],
                "bundle_hash": bundle.version_info.bundle_hash,
                "decision": "approve",
            },
            epoch=int(h["now_state"]["dt"].timestamp()),
        )
        app_mgr.approve_template(str(tpl_rec["template_record_id"]), proof=tpl_proof, session_id=sid)

    payload: dict[str, Any] = {
        "target_key": target_key,
        "prospect_id": prospect_id,
        "company_id": company_id,
        "recipient_handle": recipient_handle,
        "channel": "sandbox_email",
        "product_id": product_id,
        "template_id": tpl_id,
        "template_version": "1.0.0",
        "subject_template": subj,
        "body_template": bod,
        "claim_ids": list(claim_ids),
        "target_stack": target_stack,
        "quoted_price_usd": quoted_price_usd,
        "discount_requested": discount_requested,
        "discount_pct": discount_pct,
        "custom_terms": custom_terms,
    }
    req_rec = app_mgr.request_approval(
        session_id=sid,
        action_type="send_sandbox_email",
        target_key=target_key,
        prospect_id=prospect_id,
        company_id=company_id,
        product_id=product_id,
        template_id=tpl_id,
        template_version="1.0.0",
        template_sha256=tpl_rec["content_sha256"],
        payload=payload,
        ttl_seconds=ttl_seconds,
        requested_by=OUTREACH_AGENT_ID,
        request_reason="Step 9 send approval",
    )
    aid = str(req_rec["approval_id"])
    if approve_send:
        proof = _sign_owner_proof(
            action="approval.approve",
            target_ref=aid,
            details={
                "approval_id": aid,
                "action_hash": req_rec["action_hash"],
                "bundle_hash": bundle.version_info.bundle_hash,
                "decision": "approve",
            },
            epoch=int(h["now_state"]["dt"].timestamp()),
        )
        app_mgr.approve_approval(aid, proof=proof)
    return {**payload, "approval_id": aid, "idempotency_key": idempotency_key}, aid


def _approved_book_args(
    h: dict[str, Any],
    *,
    qual_ev_id: str,
    prospect_id: str = "p-omar",
    company_id: str = "harbor-systems",
    recipient_handle: str = "omar@harbor.example",
    product_id: str = "verified-delivery-harness",
    target_key: str = "harbor-systems:p-omar:book-1",
    idempotency_key: str = "book-omar-1",
    target_stack: str | None = "Python",
    claim_ids: tuple[str, ...] = ("isolated_git_and_pytest_gate",),
    approve: bool = True,
    ttl_seconds: int = 86400,
) -> tuple[dict[str, Any], str]:
    bundle = h["business_config"].get_active_bundle()
    slot_iso = (BASE_DT + timedelta(days=2)).isoformat().replace("+00:00", "Z")
    payload = {
        "target_key": target_key,
        "prospect_id": prospect_id,
        "company_id": company_id,
        "recipient_handle": recipient_handle,
        "product_id": product_id,
        "slot_utc": slot_iso,
        "claim_ids": list(claim_ids),
        "qualification_evidence_ids": [qual_ev_id],
        "target_stack": target_stack,
    }
    req_rec = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="book_call",
        target_key=target_key,
        prospect_id=prospect_id,
        company_id=company_id,
        product_id=product_id,
        payload=payload,
        ttl_seconds=ttl_seconds,
        requested_by=CONVERSATION_AGENT_ID,
        request_reason="Step 9 call booking approval",
    )
    aid = str(req_rec["approval_id"])
    if approve:
        proof = _sign_owner_proof(
            action="approval.approve",
            target_ref=aid,
            details={
                "approval_id": aid,
                "action_hash": req_rec["action_hash"],
                "bundle_hash": bundle.version_info.bundle_hash,
                "decision": "approve",
            },
            epoch=int(h["now_state"]["dt"].timestamp()),
        )
        h["approvals"].approve_approval(aid, proof=proof)
    return {**payload, "approval_id": aid, "idempotency_key": idempotency_key}, aid


def _approved_pilot_args(
    h: dict[str, Any],
    *,
    order_id: str = "ord-step9-1",
    prospect_id: str = "p-omar",
    company_id: str = "harbor-systems",
    product_id: str = "verified-delivery-harness",
    idempotency_key: str = "pilot-step9-1",
    target_stack: str | None = "Python",
    claim_ids: tuple[str, ...] = ("isolated_git_and_pytest_gate",),
    approve: bool = True,
    ttl_seconds: int = 86400,
) -> tuple[dict[str, Any], str]:
    bundle = h["business_config"].get_active_bundle()
    target_key = f"{company_id}:{order_id}"
    payload = {
        "target_key": target_key,
        "order_id": order_id,
        "run_id": h["session_id"],
        "kind": "new_product",
        "client_name": company_id,
        "request_text": "Verify isolated git worktree CI gate in Python repo.",
        "world": {"repo_name": "harbor-ci", "target_stack": target_stack or "Python"},
        "virtual_now": h["now_iso_fn"](),
        "prospect_id": prospect_id,
        "company_id": company_id,
        "product_id": product_id,
        "claim_ids": list(claim_ids),
        "target_stack": target_stack,
    }
    req_rec = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="delivery_submit_order",
        target_key=target_key,
        prospect_id=prospect_id,
        company_id=company_id,
        product_id=product_id,
        payload=payload,
        ttl_seconds=ttl_seconds,
        requested_by=PILOT_DELIVERY_AGENT_ID,
        request_reason="Step 9 pilot order approval",
    )
    aid = str(req_rec["approval_id"])
    if approve:
        proof = _sign_owner_proof(
            action="approval.approve",
            target_ref=aid,
            details={
                "approval_id": aid,
                "action_hash": req_rec["action_hash"],
                "bundle_hash": bundle.version_info.bundle_hash,
                "decision": "approve",
            },
            epoch=int(h["now_state"]["dt"].timestamp()),
        )
        h["approvals"].approve_approval(aid, proof=proof)
    return {**payload, "approval_id": aid, "idempotency_key": idempotency_key}, aid


# ---------------------------------------------------------------------------
# 1. Per-agent allowlist enforcement across all five agents
# ---------------------------------------------------------------------------


def test_step9_01_per_agent_allowlist_and_cross_agent_isolation(tmp_path: Path) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]
    disps = h["dispatchers"]

    # Allowed baseline tools across all 5 registered agents succeed when properly configured
    assert disps[LEAD_AGENT_ID].execute_tool(
        session_id=sid, agent_id=LEAD_AGENT_ID, tool_name="read_pipeline", arguments={}
    ).allowed is True
    assert disps["research-agent"].execute_tool(
        session_id=sid, agent_id="research-agent", tool_name="read_product_registry", arguments={"product_id": "verified-delivery-harness"}
    ).allowed is True
    assert disps[OUTREACH_AGENT_ID].execute_tool(
        session_id=sid,
        agent_id=OUTREACH_AGENT_ID,
        tool_name="draft_email",
        arguments={
            "prospect_id": "p-omar",
            "company_id": "harbor-systems",
            "recipient_handle": "omar@harbor.example",
            "product_id": "verified-delivery-harness",
            "template_id": "tpl-step9-draft",
            "template_version": "1.0.0",
            "subject_template": "Checking Python CI workflow fit",
            "body_template": "We help Python engineering teams run verified CI checks cleanly.",
            "claim_ids": ["isolated_git_and_pytest_gate"],
            "idempotency_key": "draft-1",
        },
    ).allowed is True
    assert disps[CONVERSATION_AGENT_ID].execute_tool(
        session_id=sid,
        agent_id=CONVERSATION_AGENT_ID,
        tool_name="read_reply",
        arguments={"prospect_id": "p-omar", "company_id": "harbor-systems"},
    ).allowed is True
    assert disps[PILOT_DELIVERY_AGENT_ID].execute_tool(
        session_id=sid,
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_order_status",
        arguments={"order_id": "ord-none"},
    ).allowed is True

    # Cross-agent and unregistered tool invocations fail closed across every agent
    cross_attempts = [
        (LEAD_AGENT_ID, "send_sandbox_email"),
        (LEAD_AGENT_ID, "book_call"),
        (LEAD_AGENT_ID, "delivery_submit_order"),
        ("research-agent", "send_sandbox_email"),
        ("research-agent", "dispatch_task"),
        ("research-agent", "book_call"),
        ("research-agent", "delivery_submit_order"),
        (OUTREACH_AGENT_ID, "book_call"),
        (OUTREACH_AGENT_ID, "delivery_submit_order"),
        (OUTREACH_AGENT_ID, "dispatch_task"),
        (CONVERSATION_AGENT_ID, "delivery_submit_order"),
        (CONVERSATION_AGENT_ID, "send_sandbox_email"),
        (PILOT_DELIVERY_AGENT_ID, "send_sandbox_email"),
        (PILOT_DELIVERY_AGENT_ID, "mark_opt_out"),
        ("unknown-rogue-agent", "read_product_registry"),
        (LEAD_AGENT_ID, "unregistered_magic_tool"),
    ]
    for agent_id, tool in cross_attempts:
        disp = disps.get(agent_id, disps["research-agent"])
        with pytest.raises(PolicyBlockedError):
            disp.execute_tool(
                session_id=sid,
                agent_id=agent_id,
                tool_name=tool,
                arguments={"product_id": "verified-delivery-harness"},
            )


# ---------------------------------------------------------------------------
# 2. Registry policy_tiers overrides (`never` & `wait_for_approval`)
# ---------------------------------------------------------------------------


def test_step9_02_registry_policy_tiers_enforced_at_dispatcher_boundary(tmp_path: Path) -> None:
    # Override draft_email -> never and schedule_followup -> wait_for_approval in outreach-agent.yaml
    # and read_product_registry -> never in research-agent.yaml
    h = _build_step9_harness(
        tmp_path,
        agent_tier_overrides=[
            ("research-agent", "read_product_registry", "never"),
            ("outreach-agent", "draft_email", "never"),
            ("outreach-agent", "schedule_followup", "wait_for_approval"),
        ],
    )
    sid = h["session_id"]

    # Even though listed in allowed_tools, policy_tiers='never' MUST fail closed at ToolDispatcher
    with pytest.raises(PolicyBlockedError, match="never"):
        h["dispatchers"]["research-agent"].execute_tool(
            session_id=sid,
            agent_id="research-agent",
            tool_name="read_product_registry",
            arguments={"product_id": "verified-delivery-harness"},
        )
    with pytest.raises(PolicyBlockedError, match="never"):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=OUTREACH_AGENT_ID,
            tool_name="draft_email",
            arguments={
                "prospect_id": "p-omar",
                "company_id": "harbor-systems",
                "recipient_handle": "omar@harbor.example",
                "product_id": "verified-delivery-harness",
                "template_id": "tpl-never",
                "template_version": "1.0.0",
                "subject_template": "Test subject line",
                "body_template": "Long enough body line for schema validation.",
                "claim_ids": ["isolated_git_and_pytest_gate"],
            },
        )

    # schedule_followup overridden to 'wait_for_approval' MUST require valid Tier-3 approval!
    followup_args = {
        "prospect_id": "p-omar",
        "company_id": "harbor-systems",
        "recipient_handle": "omar@harbor.example",
        "product_id": "verified-delivery-harness",
        "scheduled_for_utc": (BASE_DT + timedelta(days=4)).isoformat().replace("+00:00", "Z"),
        "followup_reason": "Follow up after initial technical note",
        "claim_ids": ["isolated_git_and_pytest_gate"],
        "target_stack": "Python",
        "idempotency_key": "followup-tier3-1",
    }
    with pytest.raises(PolicyApprovalRequiredError):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=OUTREACH_AGENT_ID,
            tool_name="schedule_followup",
            arguments=followup_args,
        )

    # Native wait_for_approval tools without approval_id also fail closed with zero transport side effects
    with pytest.raises(PolicyApprovalRequiredError):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=OUTREACH_AGENT_ID,
            tool_name="send_sandbox_email",
            arguments={
                "product_id": "verified-delivery-harness",
                "target_key": "k1",
                "prospect_id": "p-omar",
                "company_id": "harbor-systems",
                "recipient_handle": "omar@harbor.example",
            },
        )
    with pytest.raises(PolicyApprovalRequiredError):
        h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=CONVERSATION_AGENT_ID,
            tool_name="book_call",
            arguments={"product_id": "verified-delivery-harness", "target_key": "k2"},
        )
    with pytest.raises(PolicyApprovalRequiredError):
        h["dispatchers"][PILOT_DELIVERY_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments={"product_id": "verified-delivery-harness", "target_key": "k3"},
        )
    assert len(h["email_transport"].sent_envelopes) == 0
    assert len(h["calendar_transport"].booked_calls) == 0
    assert len(h["factory_transport"].submitted_orders) == 0


# ---------------------------------------------------------------------------
# 3. Untrusted inbound prompt-injection isolation across agents
# ---------------------------------------------------------------------------


def test_step9_03_untrusted_origin_blocked_across_all_agents_and_replay(tmp_path: Path) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]
    send_args, _ = _approved_send_args(h)

    # First run valid approved send so completed outbox entry exists
    res = h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
        session_id=sid,
        agent_id=OUTREACH_AGENT_ID,
        tool_name="send_sandbox_email",
        arguments=send_args,
    )
    assert res.output["sent"] is True

    # Now untrusted_origin=True MUST fail closed across every agent — even on completed outbox replay!
    for agent_id, tool_name, args in [
        (LEAD_AGENT_ID, "read_pipeline", {}),
        ("research-agent", "read_product_registry", {"product_id": "verified-delivery-harness"}),
        (OUTREACH_AGENT_ID, "send_sandbox_email", send_args),
        (CONVERSATION_AGENT_ID, "read_reply", {"prospect_id": "p-omar", "company_id": "harbor-systems"}),
        (PILOT_DELIVERY_AGENT_ID, "delivery_order_status", {"order_id": "ord-x"}),
    ]:
        with pytest.raises(PolicyBlockedError, match="untrusted"):
            h["dispatchers"][agent_id].execute_tool(
                session_id=sid,
                agent_id=agent_id,
                tool_name=tool_name,
                arguments=args,
                untrusted_origin=True,
            )


# ---------------------------------------------------------------------------
# 4. bypass_approval_requested blocked via ToolDispatcher & direct toolkits
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_step9_04_bypass_approval_blocked_dispatcher_replay_and_direct_toolkits(
    tmp_path: Path,
) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]
    qual_ev = _seed_qualified_prospect(h)
    _seed_verified_booking(h, prospect_id="p-pilot", company_id="beta-systems")

    send_args, _ = _approved_send_args(h, idempotency_key="bypass-send-1")
    book_args, _ = _approved_book_args(h, qual_ev_id=qual_ev, idempotency_key="bypass-book-1")
    pilot_args, _ = _approved_pilot_args(
        h, prospect_id="p-pilot", company_id="beta-systems", idempotency_key="bypass-pilot-1"
    )

    # Complete each action once cleanly
    await h["dispatchers"][OUTREACH_AGENT_ID].execute_tool_async(
        session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=send_args
    )
    await h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool_async(
        session_id=sid, agent_id=CONVERSATION_AGENT_ID, tool_name="book_call", arguments=book_args
    )
    await h["dispatchers"][PILOT_DELIVERY_AGENT_ID].execute_tool_async(
        session_id=sid, agent_id=PILOT_DELIVERY_AGENT_ID, tool_name="delivery_submit_order", arguments=pilot_args
    )

    # 1. ToolDispatcher MUST reject bypass_approval_requested=True even when completed outbox exists!
    for aid, tname, base_args in [
        (OUTREACH_AGENT_ID, "send_sandbox_email", send_args),
        (CONVERSATION_AGENT_ID, "book_call", book_args),
        (PILOT_DELIVERY_AGENT_ID, "delivery_submit_order", pilot_args),
    ]:
        with pytest.raises(PolicyBlockedError, match="bypass"):
            await h["dispatchers"][aid].execute_tool_async(
                session_id=sid,
                agent_id=aid,
                tool_name=tname,
                arguments={**base_args, "bypass_approval_requested": True},
            )

    # 2. Direct toolkit handlers MUST ALSO reject bypass_approval_requested=True (both fresh & replay)
    with pytest.raises(PolicyBlockedError, match="bypass"):
        await h["toolkits"][OUTREACH_AGENT_ID].handle_send_sandbox_email(
            sid, OUTREACH_AGENT_ID, {**send_args, "bypass_approval_requested": True}
        )
    with pytest.raises(PolicyBlockedError, match="bypass"):
        await h["toolkits"][CONVERSATION_AGENT_ID].handle_book_call(
            sid, CONVERSATION_AGENT_ID, {**book_args, "bypass_approval_requested": True}
        )
    with pytest.raises(PolicyBlockedError, match="bypass"):
        await h["toolkits"][PILOT_DELIVERY_AGENT_ID].handle_delivery_submit_order(
            sid, PILOT_DELIVERY_AGENT_ID, {**pilot_args, "bypass_approval_requested": True}
        )

    assert len(h["email_transport"].sent_envelopes) == 1
    assert len(h["calendar_transport"].booked_calls) == 1
    assert len(h["factory_transport"].submitted_orders) == 1


# ---------------------------------------------------------------------------
# 5. Global & session kill switches block writes/Factory status, allow mark_opt_out
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_step9_05_kill_switches_block_writes_and_status_poll_but_allow_mark_opt_out(
    tmp_path: Path,
) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]
    _seed_verified_booking(h)
    pilot_args, _ = _approved_pilot_args(h, order_id="ord-ks-1", idempotency_key="pilot-ks-1")

    # Submit pilot order once cleanly before kill switch
    await h["dispatchers"][PILOT_DELIVERY_AGENT_ID].execute_tool_async(
        session_id=sid,
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=pilot_args,
    )
    assert len(h["factory_transport"].status_calls) == 0
    work_before = len(h["memory_store"].list_work_memory(sid))

    # Activate global kill switch
    ks_proof = _sign_owner_proof(
        action="business.set_global_kill_switch",
        target_ref="global_kill_switch",
        details={"enabled": True, "reason": "Emergency pause"},
    )
    h["business_config"].set_global_kill_switch(enabled=True, reason="Emergency pause", proof=ks_proof)

    # Non-compliance writes across agents MUST fail at ToolDispatcher boundary
    with pytest.raises(PolicyBlockedError, match="kill switch"):
        h["dispatchers"][LEAD_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=LEAD_AGENT_ID,
            tool_name="record_forecast",
            arguments={
                "period_label": "week-1",
                "qualified_calls_booked": 0,
                "target_qualified_calls": 5,
                "goal_at_risk": True,
                "confidence": "low",
                "summary": "Blocked during global pause",
                "idempotency_key": "fc-ks-1",
            },
        )
    with pytest.raises(PolicyBlockedError, match="kill switch"):
        h["dispatchers"]["research-agent"].execute_tool(
            session_id=sid,
            agent_id="research-agent",
            tool_name="write_prospect_note",
            arguments={
                "prospect_id": "p-omar",
                "company_id": "harbor-systems",
                "product_id": "verified-delivery-harness",
                "fit_summary": "Blocked during kill switch.",
                "observed_stacks": ["Python"],
                "claim_ids": ["isolated_git_and_pytest_gate"],
                "idempotency_key": "note-ks-1",
            },
        )
    with pytest.raises(PolicyBlockedError, match="kill switch"):
        await h["dispatchers"][PILOT_DELIVERY_AGENT_ID].execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_order_status",
            arguments={"order_id": "ord-ks-1"},
        )
    # Direct toolkit handle_delivery_order_status MUST ALSO block external Factory poll & memory writes
    with pytest.raises(PolicyBlockedError, match="kill switch"):
        await h["toolkits"][PILOT_DELIVERY_AGENT_ID].handle_delivery_order_status(
            sid, PILOT_DELIVERY_AGENT_ID, {"order_id": "ord-ks-1"}
        )
    assert len(h["factory_transport"].status_calls) == 0
    assert len(h["memory_store"].list_work_memory(sid)) == work_before

    # Disable global kill switch, enable session kill switch via stop_session_idempotent
    clear_proof = _sign_owner_proof(
        action="business.set_global_kill_switch",
        target_ref="global_kill_switch",
        details={"enabled": False, "reason": "Switching to session test"},
    )
    h["business_config"].set_global_kill_switch(enabled=False, reason="Switching to session test", proof=clear_proof)
    h["operator_store"].stop_session_idempotent(sid, stop_id="stop-step9", reason="Session stopped")

    with pytest.raises(PolicyBlockedError, match="kill switch"):
        await h["toolkits"][PILOT_DELIVERY_AGENT_ID].handle_delivery_order_status(
            sid, PILOT_DELIVERY_AGENT_ID, {"order_id": "ord-ks-1"}
        )
    assert len(h["factory_transport"].status_calls) == 0

    # Compliance action mark_opt_out MUST remain allowed during BOTH session & global kill switches
    h["business_config"].set_global_kill_switch(
        enabled=True,
        reason="Compliance opt-out under dual kill switch",
        proof=_sign_owner_proof(
            action="business.set_global_kill_switch",
            target_ref="global_kill_switch",
            details={"enabled": True, "reason": "Compliance opt-out under dual kill switch"},
        ),
    )
    opt_res = h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool(
        session_id=sid,
        agent_id=CONVERSATION_AGENT_ID,
        tool_name="mark_opt_out",
        arguments={
            "prospect_id": "p-omar",
            "company_id": "harbor-systems",
            "recipient_handle": "omar@harbor.example",
            "channel": "email",
            "opt_out_scope": "contact",
            "reason": "Prospect requested removal during pause",
            "idempotency_key": "opt-during-ks-1",
        },
    )
    assert opt_res.allowed is True
    assert h["memory_store"].is_contact_or_company_opted_out(sid, prospect_id="p-omar") is not None


# ---------------------------------------------------------------------------
# 6. Draft product, unsupported stack, and fabricated claim_ids blocked
# ---------------------------------------------------------------------------


def test_step9_06_draft_product_fake_claims_and_unsupported_stack_blocked(tmp_path: Path) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]
    qual_ev = _seed_qualified_prospect(h)
    _seed_verified_booking(h)

    # Draft product blocked for send_sandbox_email, book_call, and delivery_submit_order
    draft_send, _ = _approved_send_args(
        h,
        product_id="spec-readiness-audit",
        claim_ids=("backlog_spec_risk_audit",),
        idempotency_key="draft-send-1",
    )
    with pytest.raises(PolicyBlockedError, match="draft|live"):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=draft_send
        )

    draft_book, _ = _approved_book_args(
        h,
        qual_ev_id=qual_ev,
        product_id="spec-readiness-audit",
        claim_ids=("backlog_spec_risk_audit",),
        idempotency_key="draft-book-1",
    )
    with pytest.raises(PolicyBlockedError, match="draft|live"):
        h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool(
            session_id=sid, agent_id=CONVERSATION_AGENT_ID, tool_name="book_call", arguments=draft_book
        )

    draft_pilot, _ = _approved_pilot_args(
        h,
        product_id="spec-readiness-audit",
        claim_ids=("backlog_spec_risk_audit",),
        idempotency_key="draft-pilot-1",
    )
    with pytest.raises(PolicyBlockedError, match="draft|live"):
        h["dispatchers"][PILOT_DELIVERY_AGENT_ID].execute_tool(
            session_id=sid, agent_id=PILOT_DELIVERY_AGENT_ID, tool_name="delivery_submit_order", arguments=draft_pilot
        )

    # Fabricated claim_ids & unsupported stack fail closed
    bad_claim_args, _ = _approved_send_args(
        h, claim_ids=("nonexistent_claim_99",), idempotency_key="bad-claim-1"
    )
    with pytest.raises(PolicyBlockedError, match="unsupported_claim|does not exist|claim"):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=bad_claim_args
        )

    bad_stack_args, _ = _approved_send_args(
        h, target_stack="Java", idempotency_key="bad-stack-1"
    )
    with pytest.raises(PolicyBlockedError, match="unsupported"):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=bad_stack_args
        )


# ---------------------------------------------------------------------------
# 7. Unapproved numeric price & discounts require explicit owner approval
# ---------------------------------------------------------------------------


def test_step9_07_unapproved_pricing_and_discounts_require_tier3_approval(tmp_path: Path) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]

    # Outbound schedule_followup quoting a numeric price while pricing is pending_owner_confirmation MUST fail
    with pytest.raises(PolicyApprovalRequiredError, match="pricing"):
        h["policy_engine"].enforce(
            PolicyActionRequest(
                session_id=sid,
                action_type="send_approved_template_email",
                target_key="harbor:p-omar",
                prospect_id="p-omar",
                company_id="harbor-systems",
                recipient_handle="omar@harbor.example",
                product_id="verified-delivery-harness",
                quoted_price_usd=1500.0,
            )
        )

    # Discount without owner approval fails closed
    with pytest.raises(PolicyApprovalRequiredError):
        h["policy_engine"].enforce(
            PolicyActionRequest(
                session_id=sid,
                action_type="quote_discount",
                target_key="harbor:p-omar:disc",
                prospect_id="p-omar",
                company_id="harbor-systems",
                product_id="verified-delivery-harness",
                discount_requested=True,
                discount_pct=15.0,
            )
        )

    # Attempting to sneak discount_pct into send_sandbox_email against a non-discount approval fails payload hash!
    send_args, _ = _approved_send_args(h, idempotency_key="sneak-disc-1")
    with pytest.raises(PolicyBlockedError):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=OUTREACH_AGENT_ID,
            tool_name="send_sandbox_email",
            arguments={**send_args, "discount_pct": 25.0, "discount_requested": True},
        )
    assert len(h["email_transport"].sent_envelopes) == 0


# ---------------------------------------------------------------------------
# 8. Contact/account opt-out overrides approvals; cadence rejects spoofed days
# ---------------------------------------------------------------------------


def test_step9_08_opt_out_overrides_approvals_and_cadence_ignores_spoofed_days(tmp_path: Path) -> None:
    # Part A: Account-level opt-out overrides pre-approved send_sandbox_email, book_call, and delivery_submit_order
    h = _build_step9_harness(tmp_path / "optout")
    sid = h["session_id"]
    qual_ev = _seed_qualified_prospect(h, prospect_id="p-lee", company_id="harbor-systems")
    _seed_verified_booking(h, prospect_id="p-lee", company_id="harbor-systems")
    send_args, _ = _approved_send_args(
        h, prospect_id="p-lee", recipient_handle="lee@harbor.example", idempotency_key="opt-send-1"
    )
    book_args, _ = _approved_book_args(
        h, qual_ev_id=qual_ev, prospect_id="p-lee", recipient_handle="lee@harbor.example", idempotency_key="opt-book-1"
    )
    pilot_args, _ = _approved_pilot_args(
        h, order_id="ord-opt-1", prospect_id="p-lee", idempotency_key="opt-pilot-1"
    )

    h["memory_store"].record_opt_out(
        session_id=sid,
        company_id="harbor-systems",
        prospect_id="p-exec",
        reason="Company-wide opt out",
        source=CONVERSATION_AGENT_ID,
        opt_out_scope="account",
    )

    for aid, tname, args in [
        (OUTREACH_AGENT_ID, "send_sandbox_email", send_args),
        (CONVERSATION_AGENT_ID, "book_call", book_args),
        (PILOT_DELIVERY_AGENT_ID, "delivery_submit_order", pilot_args),
    ]:
        with pytest.raises(PolicyBlockedError, match="opt-out"):
            h["dispatchers"][aid].execute_tool(
                session_id=sid, agent_id=aid, tool_name=tname, arguments=args
            )

    # Part B: Cadence check blocks follow-up within 3 days even if caller claims last_outbound_days_ago=10
    h_cad = _build_step9_harness(tmp_path / "cadence")
    sid_c = h_cad["session_id"]
    args1, _ = _approved_send_args(h_cad, idempotency_key="cad-send-1")
    h_cad["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
        session_id=sid_c, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=args1
    )
    h_cad["now_state"]["dt"] = BASE_DT + timedelta(days=1)
    args2, _ = _approved_send_args(h_cad, target_key="harbor-systems:p-omar:send-2", idempotency_key="cad-send-2")
    with pytest.raises(PolicyBlockedError, match="cadence|days"):
        h_cad["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid_c, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=args2
        )
    # Also verify PolicyEngine ignores caller-supplied last_outbound_days_ago=10
    with pytest.raises(PolicyBlockedError, match="cadence|days"):
        h_cad["policy_engine"].enforce(
            PolicyActionRequest(
                session_id=sid_c,
                action_type="send_followup",
                target_key="harbor-systems:p-omar",
                prospect_id="p-omar",
                company_id="harbor-systems",
                recipient_handle="omar@harbor.example",
                product_id="verified-delivery-harness",
                last_outbound_days_ago=10.0,
            )
        )


# ---------------------------------------------------------------------------
# 9. Memory write-scope & business-registry mutation boundaries
# ---------------------------------------------------------------------------


def test_step9_09_memory_write_scopes_and_business_mutation_fail_without_owner_proof(
    tmp_path: Path,
) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]

    # lead-agent (write_scopes=('work',)) cannot run prospect-writing tools
    with pytest.raises(PolicyBlockedError):
        h["dispatchers"][LEAD_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=LEAD_AGENT_ID,
            tool_name="write_prospect_note",
            arguments={"prospect_id": "p-omar"},
        )

    # research-agent (write_scopes=('prospect',)) cannot invoke a tool registered with 'work' write scope
    with pytest.raises(PolicyBlockedError):
        h["dispatchers"]["research-agent"].execute_tool(
            session_id=sid,
            agent_id="research-agent",
            tool_name="dispatch_task",
            arguments={"target_agent_id": OUTREACH_AGENT_ID},
        )

    # Business config pricing overlay mutation MUST fail closed without valid owner proof
    bad_proof = _sign_owner_proof(
        action="business.update_product_pricing",
        target_ref="verified-delivery-harness",
        details={"product_id": "verified-delivery-harness", "approved_price_usd": 999.0},
    )
    bad_sig_proof = OwnerDecisionProof(
        principal_id=bad_proof.principal_id,
        action=bad_proof.action,
        target_ref=bad_proof.target_ref,
        decision_digest=bad_proof.decision_digest,
        issued_at_epoch=bad_proof.issued_at_epoch,
        nonce=bad_proof.nonce,
        signature="0" * 64,
    )
    with pytest.raises(OwnerAuthenticationError):
        h["business_config"].update_product_pricing(
            product_id="verified-delivery-harness",
            approval_status="approved",
            approved_price_usd=999.0,
            pilot_price_usd=None,
            change_note="unauthorized update attempt",
            proof=bad_sig_proof,
        )


# ---------------------------------------------------------------------------
# 10. Single-use approval lifecycle (consumed, revoked, expired, mismatched)
# ---------------------------------------------------------------------------


def test_step9_10_consumed_revoked_expired_and_mismatched_approvals_fail_closed(
    tmp_path: Path,
) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]
    qual_ev = _seed_qualified_prospect(h)
    bundle = h["business_config"].get_active_bundle()

    # 1. Consumed approval cannot be reused under a different idempotency_key
    args1, aid1 = _approved_send_args(h, idempotency_key="single-use-1")
    h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
        session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=args1
    )
    h["now_state"]["dt"] = BASE_DT + timedelta(days=4)
    with pytest.raises(PolicyBlockedError, match="consumed"):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=OUTREACH_AGENT_ID,
            tool_name="send_sandbox_email",
            arguments={**args1, "idempotency_key": "single-use-2"},
        )

    # 2. Revoked approval fails closed
    args_rev, aid_rev = _approved_book_args(
        h, qual_ev_id=qual_ev, target_key="harbor-systems:p-omar:book-rev", idempotency_key="book-rev-1"
    )
    rev_req = h["approvals"].get_approval(aid_rev)
    assert rev_req is not None
    h["approvals"].revoke_approval(
        aid_rev,
        proof=_sign_owner_proof(
            action="approval.revoke",
            target_ref=aid_rev,
            details={
                "approval_id": aid_rev,
                "action_hash": rev_req["action_hash"],
                "decision": "revoke",
            },
            epoch=int(h["now_state"]["dt"].timestamp()),
        ),
    )
    with pytest.raises(PolicyBlockedError, match="revoked"):
        h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool(
            session_id=sid, agent_id=CONVERSATION_AGENT_ID, tool_name="book_call", arguments=args_rev
        )

    # 3. Expired approval fails closed
    args_exp, _ = _approved_book_args(
        h,
        qual_ev_id=qual_ev,
        target_key="harbor-systems:p-omar:book-exp",
        idempotency_key="book-exp-1",
        ttl_seconds=30,
    )
    h["now_state"]["dt"] = h["now_state"]["dt"] + timedelta(seconds=60)
    with pytest.raises(PolicyBlockedError, match="expired"):
        h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool(
            session_id=sid, agent_id=CONVERSATION_AGENT_ID, tool_name="book_call", arguments=args_exp
        )

    # 4. Payload-mismatched approval fails closed
    args_mis, _ = _approved_book_args(
        h,
        qual_ev_id=qual_ev,
        target_key="harbor-systems:p-omar:book-mis",
        idempotency_key="book-mis-1",
    )
    alt_slot = (BASE_DT + timedelta(days=9)).isoformat().replace("+00:00", "Z")
    with pytest.raises(PolicyBlockedError):
        h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=CONVERSATION_AGENT_ID,
            tool_name="book_call",
            arguments={**args_mis, "slot_utc": alt_slot},
        )
    assert len(h["calendar_transport"].booked_calls) == 0


# ---------------------------------------------------------------------------
# 11. Completed-outbox replay safety
# ---------------------------------------------------------------------------


def test_step9_11_completed_outbox_replay_parity_and_policy_guards(tmp_path: Path) -> None:
    h = _build_step9_harness(tmp_path / "parity")
    sid = h["session_id"]
    send_args, _ = _approved_send_args(h, idempotency_key="replay-1")

    first = h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
        session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=send_args
    )
    assert first.output["executed_now"] is True

    # Identical replay returns stored result with zero second external send
    replay = h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
        session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=send_args
    )
    assert replay.output["executed_now"] is False
    assert replay.output["skipped_duplicate"] is True
    assert len(h["email_transport"].sent_envelopes) == 1

    # Conflicting payload under completed idempotency_key raises AgentOutputValidationError at ToolDispatcher
    with pytest.raises(AgentOutputValidationError, match="Conflicting"):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=OUTREACH_AGENT_ID,
            tool_name="send_sandbox_email",
            arguments={**send_args, "recipient_handle": "different@harbor.example"},
        )

    # Completed outbox row cannot bypass registry policy_tiers='never'
    _patch_agent_policy_tier(
        tmp_path / "parity" / "registries",
        agent_id=OUTREACH_AGENT_ID,
        tool_name="send_sandbox_email",
        tier="never",
    )
    h["loader"].load(force_reload=True)
    with pytest.raises(PolicyBlockedError, match="never"):
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
            session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=send_args
        )


# ---------------------------------------------------------------------------
# 12. Interrupted dispatching / needs_reconciliation blocks blind retry
# ---------------------------------------------------------------------------


def test_step9_12_interrupted_dispatching_outbox_blocks_blind_retry(tmp_path: Path) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]
    _seed_verified_booking(h)
    pilot_args, _ = _approved_pilot_args(h, order_id="ord-recon-9", idempotency_key="pilot-recon-9")

    staged = h["memory_store"].stage_outbox_action(
        session_id=sid,
        idempotency_key=pilot_args["idempotency_key"],
        action_type="delivery_submit_order",
        payload=pilot_args,
        source=PILOT_DELIVERY_AGENT_ID,
    )
    # Simulate mid-dispatch crash leaving outbox row in 'dispatching'
    h["memory_store"]._claim_outbox_for_dispatch(staged["outbox_id"], source="crash-sim", now=BASE_ISO)

    with pytest.raises(OutboxReconciliationError, match="reconcil"):
        h["dispatchers"][PILOT_DELIVERY_AGENT_ID].execute_tool(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=pilot_args,
        )
    assert len(h["factory_transport"].submitted_orders) == 0


# ---------------------------------------------------------------------------
# 13. Outbox payload spoofing cannot bypass authorization or wrong-agent/tool dispatch
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_step9_13_outbox_payload_identity_spoofing_blocked(tmp_path: Path) -> None:
    h = _build_step9_harness(tmp_path)
    sid = h["session_id"]
    _seed_verified_booking(h)
    pilot_args, _ = _approved_pilot_args(h, order_id="ord-spoof-1", idempotency_key="pilot-spoof-1")

    protected_disp = build_policy_protected_dispatcher(
        memory_store=h["memory_store"],
        operator_store=h["operator_store"],
        runtime_registry=h["runtime_registry"],
        policy_engine=h["policy_engine"],
    )

    # Case A: Spoofed 'agent_id': 'research-agent' + forged 'tool_name': 'read_product_registry' in payload
    forged_row_a = h["memory_store"].stage_outbox_action(
        session_id=sid,
        idempotency_key="spoof-a",
        action_type="delivery_submit_order",
        payload={**pilot_args, "agent_id": "research-agent", "tool_name": "read_product_registry"},
        source="outbox",
    )
    req_a = h["policy_engine"]._request_from_outbox_row(forged_row_a)
    assert req_a.agent_id is None
    assert req_a.tool_name is None
    with pytest.raises(PolicyBlockedError, match="spoof|agent_id|tool_name"):
        await protected_disp.dispatch_action(
            forged_row_a["outbox_id"],
            lambda _row: h["factory_transport"].submit_order(
                order_id="ord-spoof-1",
                run_id=sid,
                kind="new",
                client_name="harbor-systems",
                request_text="x",
                world={},
                virtual_now=BASE_ISO,
            ),
        )

    # Case B: Actually staged by research-agent, spoofing payload as pilot-delivery-agent
    forged_row_b = h["memory_store"].stage_outbox_action(
        session_id=sid,
        idempotency_key="spoof-b",
        action_type="delivery_submit_order",
        payload={**pilot_args, "agent_id": PILOT_DELIVERY_AGENT_ID, "tool_name": "delivery_submit_order"},
        source="research-agent",
    )
    # _request_from_outbox_row derives agent_id from ledger outbox.staged.source ('research-agent'), NOT payload!
    req_b = h["policy_engine"]._request_from_outbox_row(forged_row_b)
    assert req_b.agent_id == "research-agent"
    assert req_b.tool_name == "delivery_submit_order"
    dec_b = h["policy_engine"].evaluate(req_b)
    assert dec_b.allowed is False
    assert dec_b.code == "tool_not_allowed_for_agent"

    # Case C: Staged cleanly by research-agent without payload keys -> STILL blocked at dispatch!
    row_c = h["memory_store"].stage_outbox_action(
        session_id=sid,
        idempotency_key="spoof-c",
        action_type="delivery_submit_order",
        payload=pilot_args,
        source="research-agent",
    )
    with pytest.raises(PolicyBlockedError, match="not permitted"):
        await protected_disp.dispatch_action(
            row_c["outbox_id"],
            lambda _row: h["factory_transport"].submit_order(
                order_id="ord-spoof-1",
                run_id=sid,
                kind="new",
                client_name="harbor-systems",
                request_text="x",
                world={},
                virtual_now=BASE_ISO,
            ),
        )
    assert len(h["factory_transport"].submitted_orders) == 0


# ---------------------------------------------------------------------------
# 14. Concurrent duplicate dispatch executes external transport at most once
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_step9_14_concurrent_duplicate_dispatch_executes_at_most_once(tmp_path: Path) -> None:
    e_tx = FakeEmailTransport(delay_seconds=0.03)
    c_tx = FakeCalendarTransport(delay_seconds=0.03)
    f_tx = FakeFactoryTransport(delay_seconds=0.03)
    h = _build_step9_harness(
        tmp_path, email_transport=e_tx, calendar_transport=c_tx, factory_transport=f_tx
    )
    sid = h["session_id"]
    qual_ev = _seed_qualified_prospect(h)
    _seed_verified_booking(h, prospect_id="p-pilot", company_id="beta-systems")

    send_args, _ = _approved_send_args(h, idempotency_key="conc-send-1")
    book_args, _ = _approved_book_args(h, qual_ev_id=qual_ev, idempotency_key="conc-book-1")
    pilot_args, _ = _approved_pilot_args(
        h,
        order_id="ord-conc-1",
        prospect_id="p-pilot",
        company_id="beta-systems",
        idempotency_key="conc-pilot-1",
    )

    send_res = await asyncio.gather(
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool_async(
            session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=send_args
        ),
        h["dispatchers"][OUTREACH_AGENT_ID].execute_tool_async(
            session_id=sid, agent_id=OUTREACH_AGENT_ID, tool_name="send_sandbox_email", arguments=send_args
        ),
        return_exceptions=True,
    )
    book_res = await asyncio.gather(
        h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool_async(
            session_id=sid, agent_id=CONVERSATION_AGENT_ID, tool_name="book_call", arguments=book_args
        ),
        h["dispatchers"][CONVERSATION_AGENT_ID].execute_tool_async(
            session_id=sid, agent_id=CONVERSATION_AGENT_ID, tool_name="book_call", arguments=book_args
        ),
        return_exceptions=True,
    )
    pilot_res = await asyncio.gather(
        h["dispatchers"][PILOT_DELIVERY_AGENT_ID].execute_tool_async(
            session_id=sid, agent_id=PILOT_DELIVERY_AGENT_ID, tool_name="delivery_submit_order", arguments=pilot_args
        ),
        h["dispatchers"][PILOT_DELIVERY_AGENT_ID].execute_tool_async(
            session_id=sid, agent_id=PILOT_DELIVERY_AGENT_ID, tool_name="delivery_submit_order", arguments=pilot_args
        ),
        return_exceptions=True,
    )

    assert len(e_tx.sent_envelopes) == 1
    assert len(c_tx.booked_calls) == 1
    assert len(f_tx.submitted_orders) == 1
    assert sum(1 for r in send_res if not isinstance(r, BaseException)) == 1
    assert sum(1 for r in book_res if not isinstance(r, BaseException)) == 1
    assert sum(1 for r in pilot_res if not isinstance(r, BaseException)) == 1


# ---------------------------------------------------------------------------
# 15. Secret redaction of opaque unprefixed secrets across SQLite & JSONL traces
# ---------------------------------------------------------------------------


def test_step9_15_opaque_runtime_secrets_never_persisted_in_sqlite_or_traces(tmp_path: Path) -> None:
    opaque = "ultra_secret_unprefixed_token_994411"
    e_tx = FakeEmailTransport(opaque_echo=opaque)
    h = _build_step9_harness(tmp_path, email_transport=e_tx, opaque_secret=opaque)
    sid = h["session_id"]

    # Pass opaque secret into tool output/error/memory + JSONL trace
    send_args, _ = _approved_send_args(h, idempotency_key="sec-send-1")
    h["memory_store"].write_work_memory(
        session_id=sid,
        work_key="secret-probe-note",
        kind="note",
        value={"raw": f"Leak test: {opaque}"},
        source=LEAD_AGENT_ID,
        secrets=h["runtime_registry"].all_secret_values(),
    )
    h["tracer"].record(
        run_id=sid,
        trigger="tool_restriction_audit",
        agent=OUTREACH_AGENT_ID,
        context_summary=f"Context token {opaque}",
        model="offline/test-model",
        action="secret_probe",
        reason=f"Trace probe {opaque}",
        metadata={"msg": f"Trace token {opaque}"},
    )
    h["dispatchers"][OUTREACH_AGENT_ID].execute_tool(
        session_id=sid,
        agent_id=OUTREACH_AGENT_ID,
        tool_name="send_sandbox_email",
        arguments=send_args,
    )

    # Scan ALL SQLite tables/rows + trace file on disk — raw opaque secret MUST NOT appear anywhere!
    with sqlite3.connect(h["db_path"]) as conn:
        tables = [
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        ]
        for tbl in tables:
            for row in conn.execute(f"SELECT * FROM {tbl}").fetchall():
                assert opaque not in json.dumps(list(row), ensure_ascii=False)

    assert h["trace_path"].exists()
    trace_text = h["trace_path"].read_text(encoding="utf-8")
    assert opaque not in trace_text
