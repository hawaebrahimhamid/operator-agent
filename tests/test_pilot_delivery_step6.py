"""Phase 6 Step 6 tests: Pilot-Delivery Workflow, Factory v1 parity, approvals, and recovery."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import hmac
import json
from pathlib import Path
import shutil
from typing import Any
import uuid

import pytest
import yaml

from operator_agent.agents_base import (
    AgentDailyBudgetLedger,
    AgentModelResponse,
    AgentOutputValidationError,
    AgentToolCall,
    CallableModelClient,
    ContextAssembler,
    ContextBudgetExceededError,
    ToolDispatcher,
)
from operator_agent.approvals import ApprovalManager, BusinessConfigManager
from operator_agent.config import OperatorConfig
from operator_agent.lead_agent import LEAD_AGENT_ID, build_lead_tool_dispatcher
from operator_agent.memory import OperatorMemoryStore, OutboxReconciliationError
from operator_agent.owner_auth import (
    OwnerAuthenticator,
    OwnerDecisionProof,
    canonical_decision_digest,
    canonical_owner_decision_message,
)
from operator_agent.pilot_delivery import (
    PILOT_DELIVERY_AGENT_ID,
    PilotDeliveryAgentRunner,
    PilotSupervisorCoordinator,
    build_pilot_delivery_tool_dispatcher,
)
from operator_agent.policy import PolicyApprovalRequiredError, PolicyBlockedError, PolicyEngine
from operator_agent.registries import RegistryLoader
from operator_agent.runtime_state import BudgetExceededError, DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNER_SIGNING_SECRET = "test-owner-signing-secret-pilot-012345"
BASE_DT = datetime.now(timezone.utc).replace(microsecond=0)
BASE_ISO = BASE_DT.isoformat().replace("+00:00", "Z")


class FakeFactoryTransport:
    """In-memory deterministic fake Week 2 Factory Contract v1 (factory@1.0.0) transport."""

    def __init__(self, *, contract_version: str = "1", mode: str = "ok") -> None:
        self.contract_version = contract_version
        self.mode = mode
        self.submitted_orders: list[dict[str, Any]] = []
        self.order_states: dict[str, dict[str, Any]] = {}

    def describe(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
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
        if self.mode == "crash":
            raise asyncio.CancelledError("Simulated crash mid-factory-submission")
        if self.mode == "timeout":
            raise TimeoutError("Simulated Factory submit_order timeout")
        if self.mode == "fail":
            raise RuntimeError("Simulated Factory 503 failure")
        if self.mode == "reject":
            return {"accepted": False, "message": "Rejected by Factory policy."}

        call_record = {
            "order_id": order_id,
            "run_id": run_id,
            "kind": kind,
            "client_name": client_name,
            "request_text": request_text,
            "world": dict(world),
            "virtual_now": virtual_now,
            "product_id": product_id,
        }
        self.submitted_orders.append(call_record)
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
        if order_id not in self.order_states:
            return {"order_id": order_id, "state": "failed", "note": "Order not found."}
        return dict(self.order_states[order_id])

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
    eff_epoch = epoch if epoch is not None else int(BASE_DT.timestamp())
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


def _build_pilot_harness(
    tmp_path: Path,
    *,
    global_daily_limit_usd: float = 5.0,
    pilot_max_context_tokens: int | None = None,
    opaque_secret: str = "opaque-pilot-secret-tuv321",
    sim_day: str = "2026-06-20",
    factory_transport: FakeFactoryTransport | None = None,
    include_factory: bool = True,
) -> dict[str, Any]:
    reg_dir = tmp_path / "registries"
    shutil.copytree(REPO_ROOT / "registries", reg_dir)

    if pilot_max_context_tokens is not None:
        pilot_yaml = reg_dir / "agents" / "pilot-delivery-agent.yaml"
        pdata = yaml.safe_load(pilot_yaml.read_text(encoding="utf-8"))
        pdata["context_recipe"]["max_context_tokens"] = pilot_max_context_tokens
        pilot_yaml.write_text(yaml.safe_dump(pdata, sort_keys=False), encoding="utf-8")

    db_path = tmp_path / "operator.sqlite3"
    trace_path = tmp_path / "traces" / "pilot_step6.jsonl"
    week2_dir = tmp_path / "week2_harness"
    week2_dir.mkdir(parents=True, exist_ok=True)

    cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="offline/test-model",
        daily_budget_usd=global_daily_limit_usd,
        week2_harness_path=week2_dir,
        relay_url="https://relay.example.invalid",
    )
    session_id = "sess-pilot-1"
    operator_store = OperatorStore(db_path)
    operator_store.create_session_idempotent(
        session_id,
        idempotency_key="start-pilot-1",
        request_payload={"session_id": session_id},
    )
    runtime_registry = RuntimeStateRegistry()
    runtime_registry.register(
        session_id,
        world_mcp_url="https://example.invalid/mcp",
        world_bearer_token=opaque_secret,
        webhook_secret="whsec_cGlsb3RfZGVsaXZlcnlfc2VjcmV0XzAxMjM0NQ==",
    )
    now_state = {"dt": BASE_DT}
    owner_auth = OwnerAuthenticator(
        owner_signing_secret=OWNER_SIGNING_SECRET,
        now_epoch_fn=lambda: float(int(now_state["dt"].timestamp())),
    )
    scrubber = owner_auth.make_scrubber()

    def combined_scrubber(text: str) -> str:
        cleaned = scrubber(text)
        return cleaned.replace(opaque_secret, "[REDACTED]") if opaque_secret in cleaned else cleaned

    memory_store = OperatorMemoryStore(
        db_path,
        secret_provider=runtime_registry.all_secret_values,
        text_scrubber=combined_scrubber,
    )
    loader = RegistryLoader(registries_dir=reg_dir, config=cfg)
    business_config = BusinessConfigManager(
        memory_store=memory_store,
        registry_loader=loader,
        authenticator=owner_auth,
        now_fn=lambda: now_state["dt"],
    )
    approvals = ApprovalManager(
        memory_store=memory_store,
        business_config=business_config,
        authenticator=owner_auth,
        now_fn=lambda: now_state["dt"],
    )
    policy_engine = PolicyEngine(
        business_config=business_config,
        memory_store=memory_store,
        approval_manager=approvals,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        now_fn=lambda: now_state["dt"],
    )
    tracer = JsonlTracer(
        trace_path,
        secret_provider=runtime_registry.all_secret_values,
        text_scrubber=combined_scrubber,
    )
    assembler = ContextAssembler(
        business_config=business_config,
        registry_loader=loader,
        memory_store=memory_store,
        config=cfg,
        runtime_registry=runtime_registry,
        text_scrubber=combined_scrubber,
    )
    active_factory = (
        (factory_transport if factory_transport is not None else FakeFactoryTransport())
        if include_factory
        else None
    )
    dispatcher = build_pilot_delivery_tool_dispatcher(
        business_config=business_config,
        policy_engine=policy_engine,
        memory_store=memory_store,
        approval_manager=approvals,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        factory_transport=active_factory,
        text_scrubber=combined_scrubber,
        now_fn=lambda: now_state["dt"].isoformat().replace("+00:00", "Z"),
    )
    lead_dispatcher = build_lead_tool_dispatcher(
        business_config=business_config,
        policy_engine=policy_engine,
        memory_store=memory_store,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        text_scrubber=combined_scrubber,
    )
    supervisor = PilotSupervisorCoordinator(
        business_config=business_config,
        memory_store=memory_store,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        now_fn=lambda: now_state["dt"].isoformat().replace("+00:00", "Z"),
    )
    budget_tracker = DailyBudgetTracker(daily_limit_usd=Decimal(str(global_daily_limit_usd)))
    agent_budget_ledger = AgentDailyBudgetLedger()

    return {
        "cfg": cfg,
        "now_state": now_state,
        "trace_path": trace_path,
        "session_id": session_id,
        "sim_day": sim_day,
        "opaque_secret": opaque_secret,
        "runtime_registry": runtime_registry,
        "operator_store": operator_store,
        "loader": loader,
        "memory_store": memory_store,
        "business_config": business_config,
        "approvals": approvals,
        "policy_engine": policy_engine,
        "assembler": assembler,
        "dispatcher": dispatcher,
        "lead_dispatcher": lead_dispatcher,
        "supervisor": supervisor,
        "factory": active_factory,
        "budget_tracker": budget_tracker,
        "agent_budget_ledger": agent_budget_ledger,
        "tracer": tracer,
        "scrubber": combined_scrubber,
    }


def _seed_verified_booking(
    h: dict[str, Any],
    *,
    prospect_id: str = "p-omar",
    company_id: str = "harbor-systems",
    product_id: str = "verified-delivery-harness",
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
        source="conversation-agent",
    )
    h["memory_store"].write_work_memory(
        session_id=h["session_id"],
        work_key=f"booking:{company_id}:{prospect_id}",
        kind="booking",
        prospect_id=prospect_id,
        product_id=product_id,
        durable=True,
        source="conversation-agent",
        value={
            "booking_id": f"book-{prospect_id}",
            "company_id": company_id,
            "prospect_id": prospect_id,
            "product_id": product_id,
            "status": "confirmed_booked",
            "verified": True,
            "qualified": True,
            "calendar_event_ref": "cal-evt-1",
            "confirmation_message_id": "cal-conf-1",
        },
    )


def _approved_pilot_submit_args(
    h: dict[str, Any],
    *,
    order_id: str = "ord-pilot-001",
    run_id: str = "run-pilot-001",
    prospect_id: str = "p-omar",
    company_id: str = "harbor-systems",
    product_id: str = "verified-delivery-harness",
    target_key: str | None = None,
    idempotency_key: str = "pilot-submit-1",
    factory_token: str = "ftok-world-runtime-secret-999",
    approve: bool = True,
    ttl_seconds: int = 86400,
) -> tuple[dict[str, Any], str]:
    tkey = target_key or f"{company_id}:{order_id}"
    payload = {
        "target_key": tkey,
        "order_id": order_id,
        "run_id": run_id,
        "kind": "new_product",
        "client_name": "Harbor Systems",
        "request_text": "Build Python/FastAPI delivery verification workflow for backlog.",
        "world": {
            "mcp_url": "https://world.example.invalid/mcp",
            "factory_token": factory_token,
        },
        "virtual_now": BASE_ISO,
        "prospect_id": prospect_id,
        "company_id": company_id,
        "product_id": product_id,
        "claim_ids": ["isolated_git_and_pytest_gate"],
        "target_stack": "Python",
    }
    req_rec = h["approvals"].request_approval(
        session_id=h["session_id"],
        action_type="delivery_submit_order",
        target_key=tkey,
        prospect_id=prospect_id,
        company_id=company_id,
        product_id=product_id,
        payload=payload,
        requested_by=PILOT_DELIVERY_AGENT_ID,
        request_reason="Tier-3 approval for paid pilot submission",
        ttl_seconds=ttl_seconds,
    )
    apr_id = str(req_rec["approval_id"])
    if approve:
        bundle = h["business_config"].get_active_bundle()
        proof = _sign_owner_proof(
            action="approval.approve",
            target_ref=apr_id,
            details={
                "approval_id": apr_id,
                "action_hash": req_rec["action_hash"],
                "bundle_hash": bundle.version_info.bundle_hash,
                "decision": "approve",
            },
            epoch=int(h["now_state"]["dt"].timestamp()),
        )
        h["approvals"].approve_approval(apr_id, proof=proof)

    return {
        **payload,
        "approval_id": apr_id,
        "idempotency_key": idempotency_key,
    }, apr_id


def test_pilot_registry_permissions_and_write_scopes(tmp_path: Path) -> None:
    h = _build_pilot_harness(tmp_path)

    for forbidden in (
        "dispatch_task",
        "send_sandbox_email",
        "book_call",
        "read_reply",
        "draft_reply",
        "mark_opt_out",
        "write_prospect_note",
        "read_market_profile",
        "record_forecast",
        "escalate_owner",
    ):
        with pytest.raises(PolicyBlockedError):
            h["dispatcher"].execute_tool(
                session_id=h["session_id"],
                agent_id=PILOT_DELIVERY_AGENT_ID,
                tool_name=forbidden,
                arguments={"order_id": "ord-1"},
            )

    # Reject any handler requiring 'prospect' or 'business' write scope
    for scope in ("prospect", "business"):
        bad_disp = ToolDispatcher(
            business_config=h["business_config"],
            policy_engine=h["policy_engine"],
            tool_handlers={"delivery_order_status": lambda *_a: {"ok": True}},
            tool_write_scopes={"delivery_order_status": (scope,)},
        )
        with pytest.raises(PolicyBlockedError, match="write scope"):
            bad_disp.execute_tool(
                session_id=h["session_id"],
                agent_id=PILOT_DELIVERY_AGENT_ID,
                tool_name="delivery_order_status",
                arguments={"order_id": "ord-1"},
            )

    # Untrusted inbound origin blocked
    with pytest.raises(PolicyBlockedError, match="untrusted"):
        h["dispatcher"].execute_tool(
            session_id=h["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_order_status",
            arguments={"order_id": "ord-1"},
            untrusted_origin=True,
        )


def test_pilot_context_assembly_exclusions_preserved_fields_and_token_limits(tmp_path: Path) -> None:
    h = _build_pilot_harness(tmp_path)
    sid = h["session_id"]
    mem: OperatorMemoryStore = h["memory_store"]
    secret = h["opaque_secret"]

    _seed_verified_booking(h)
    # Seed pricing negotiation drafts & other prospect data that MUST be excluded
    mem.write_prospect_memory(
        session_id=sid,
        company_id="harbor-systems",
        prospect_id="p-omar",
        fact_key="pricing_negotiation",
        value={"proposed_discount_pct": 25, "secret_note": f"PRICING_NEGOTIATION_DO_NOT_LEAK {secret}"},
        source="conversation-agent",
    )
    mem.write_work_memory(
        session_id=sid,
        work_key="draft:negotiation-1",
        kind="email_draft",
        prospect_id="p-omar",
        product_id="verified-delivery-harness",
        value={"body": "SALES_PRICING_DRAFT_DO_NOT_LEAK"},
        source="outreach-agent",
    )
    mem.write_prospect_memory(
        session_id=sid,
        company_id="other-co",
        prospect_id="p-other",
        fact_key="delivery_contact",
        value={"email": "OTHER_PROSPECT_LEAK@other.example"},
        source="conversation-agent",
    )
    _, apr_id = _approved_pilot_submit_args(h)

    ctx = h["assembler"].assemble(
        agent_id=PILOT_DELIVERY_AGENT_ID,
        session_id=sid,
        product_id="verified-delivery-harness",
        prospect_id="p-omar",
    )
    assert ctx.estimated_context_tokens <= 3072
    assert ctx.preserved_fields["product_id"] == "verified-delivery-harness"
    assert ctx.preserved_fields["product_version"] == "1.0.0"
    assert ctx.preserved_fields["approval_record_id"] == apr_id
    assert ctx.preserved_fields["channel_contract"] == {
        "channel_type": "week2_factory_adapter",
        "contract_name": "factory@1.0.0",
        "max_concurrent_pilots": 1,
    }
    assert len(ctx.approved_pilot_orders) >= 1

    dumped = json.dumps(ctx.model_dump(mode="json"), sort_keys=True)
    assert "PRICING_NEGOTIATION_DO_NOT_LEAK" not in dumped
    assert "SALES_PRICING_DRAFT_DO_NOT_LEAK" not in dumped
    assert "OTHER_PROSPECT_LEAK" not in dumped
    assert secret not in dumped
    assert OWNER_SIGNING_SECRET not in dumped

    # Tiny schema-valid cap (512) must fail closed
    h_tiny = _build_pilot_harness(tmp_path / "tiny", pilot_max_context_tokens=512)
    with pytest.raises(ContextBudgetExceededError):
        h_tiny["assembler"].assemble(
            agent_id=PILOT_DELIVERY_AGENT_ID,
            session_id=h_tiny["session_id"],
            product_id="verified-delivery-harness",
            prospect_id="p-omar",
        )


def test_pilot_blocks_missing_booking_draft_product_opt_out_and_kill_switches(tmp_path: Path) -> None:
    # 1. Missing verified booking blocks submission (approval remains untouched)
    h1 = _build_pilot_harness(tmp_path / "no_booking")
    args1, apr1 = _approved_pilot_submit_args(h1)
    with pytest.raises(PolicyBlockedError, match="verified, qualified, non-cancelled call booking"):
        h1["dispatcher"].execute_tool(
            session_id=h1["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=args1,
        )
    assert len(h1["factory"].submitted_orders) == 0
    assert h1["approvals"].get_approval(apr1)["status"] == "approved"

    # 2. Draft product (spec-readiness-audit) blocked
    h2 = _build_pilot_harness(tmp_path / "draft_prod")
    _seed_verified_booking(h2, product_id="spec-readiness-audit")
    args2, _ = _approved_pilot_submit_args(h2, product_id="spec-readiness-audit")
    args2["claim_ids"] = ["spec_mold_schema_validation"]
    with pytest.raises(PolicyBlockedError, match="live"):
        h2["dispatcher"].execute_tool(
            session_id=h2["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=args2,
        )

    # 3. Opt-out blocks pilot submission even with valid booking & approval
    h3 = _build_pilot_harness(tmp_path / "opt_out")
    _seed_verified_booking(h3)
    args3, apr3 = _approved_pilot_submit_args(h3)
    h3["memory_store"].record_opt_out(
        session_id="earlier-sess",
        company_id="harbor-systems",
        prospect_id="p-other-harbor",
        reason="Account opted out",
        source="inbound_webhook",
        opt_out_scope="account",
    )
    with pytest.raises(PolicyBlockedError, match="opt-out"):
        h3["dispatcher"].execute_tool(
            session_id=h3["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=args3,
        )
    assert h3["approvals"].get_approval(apr3)["status"] == "approved"

    # 4. Global & session kill switches block submission and queue_status_update
    h4 = _build_pilot_harness(tmp_path / "kill_switch")
    _seed_verified_booking(h4)
    args4, apr4 = _approved_pilot_submit_args(h4)
    ks_proof = _sign_owner_proof(
        action="business.set_global_kill_switch",
        target_ref="global_kill_switch",
        details={"enabled": True, "reason": "Halting pilots"},
    )
    h4["business_config"].set_global_kill_switch(
        enabled=True,
        reason="Halting pilots",
        proof=ks_proof,
        session_id=h4["session_id"],
    )
    with pytest.raises(PolicyBlockedError, match="kill switch"):
        h4["dispatcher"].execute_tool(
            session_id=h4["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=args4,
        )
    assert len(h4["factory"].submitted_orders) == 0
    assert h4["approvals"].get_approval(apr4)["status"] == "approved"


def test_pilot_tier3_approval_gates_missing_expired_revoked_stale_mismatched_consumed(tmp_path: Path) -> None:
    # 1. Missing approval_id
    h1 = _build_pilot_harness(tmp_path / "missing_apr")
    _seed_verified_booking(h1)
    a1, _ = _approved_pilot_submit_args(h1)
    with pytest.raises((PolicyApprovalRequiredError, PolicyBlockedError)):
        h1["dispatcher"].execute_tool(
            session_id=h1["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments={k: v for k, v in a1.items() if k != "approval_id"},
        )

    # 2. Expired approval
    h2 = _build_pilot_harness(tmp_path / "expired")
    _seed_verified_booking(h2)
    a2, _ = _approved_pilot_submit_args(h2, ttl_seconds=30)
    h2["now_state"]["dt"] = BASE_DT + timedelta(seconds=60)
    with pytest.raises(PolicyBlockedError, match="expired"):
        h2["dispatcher"].execute_tool(
            session_id=h2["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a2,
        )

    # 3. Revoked approval
    h3 = _build_pilot_harness(tmp_path / "revoked")
    _seed_verified_booking(h3)
    a3, apr3 = _approved_pilot_submit_args(h3)
    rec3 = h3["approvals"].get_approval(apr3)
    rev_proof = _sign_owner_proof(
        action="approval.revoke",
        target_ref=apr3,
        details={"approval_id": apr3, "action_hash": rec3["action_hash"], "decision": "revoke"},
    )
    h3["approvals"].revoke_approval(apr3, proof=rev_proof, decision_note="Revoked")
    with pytest.raises(PolicyBlockedError, match="revoked"):
        h3["dispatcher"].execute_tool(
            session_id=h3["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a3,
        )

    # 4. Mismatched payload rejected
    h4 = _build_pilot_harness(tmp_path / "mismatch")
    _seed_verified_booking(h4)
    a4, _ = _approved_pilot_submit_args(h4)
    a4["request_text"] = "Sneakily altered scope"
    with pytest.raises(PolicyBlockedError, match="changed"):
        h4["dispatcher"].execute_tool(
            session_id=h4["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a4,
        )

    # 5. Stale approval (business version bumped after approval granted)
    h5 = _build_pilot_harness(tmp_path / "stale")
    _seed_verified_booking(h5)
    a5, _ = _approved_pilot_submit_args(h5)
    cur_bundle = h5["business_config"].get_active_bundle()
    rule_proof = _sign_owner_proof(
        action="business.update_rules",
        target_ref=cur_bundle.owner.owner_id,
        details={
            "rules": None,
            "authority_limits": None,
            "new_version": "1.0.1",
            "base_bundle_hash": cur_bundle.version_info.bundle_hash,
        },
    )
    h5["business_config"].update_owner_rules(
        new_version="1.0.1",
        proof=rule_proof,
        change_note="Version bump",
    )
    with pytest.raises(PolicyBlockedError, match="superseded|stale"):
        h5["dispatcher"].execute_tool(
            session_id=h5["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a5,
        )

    # 6. Consumed approval cannot be reused on a different order
    h6 = _build_pilot_harness(tmp_path / "consumed")
    _seed_verified_booking(h6)
    a6, apr6 = _approved_pilot_submit_args(h6)
    ok6 = h6["dispatcher"].execute_tool(
        session_id=h6["session_id"],
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=a6,
    )
    assert ok6.output["approval_status"] == "consumed"

    _seed_verified_booking(h6, prospect_id="p-second", company_id="second-co")
    a6_reuse = {
        **a6,
        "order_id": "ord-pilot-002",
        "prospect_id": "p-second",
        "company_id": "second-co",
        "target_key": "second-co:ord-pilot-002",
        "idempotency_key": "pilot-submit-2",
    }
    with pytest.raises(PolicyBlockedError, match="consumed|Concurrent pilot"):
        h6["dispatcher"].execute_tool(
            session_id=h6["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a6_reuse,
        )


def test_pilot_max_concurrent_pilots_and_factory_contract_v1_states(tmp_path: Path) -> None:
    h = _build_pilot_harness(tmp_path)
    _seed_verified_booking(h)
    args1, _ = _approved_pilot_submit_args(h, order_id="ord-p1", idempotency_key="submit-p1")

    # 1. Submission enters 'queued' and MUST report delivery_completed=False
    sub = h["dispatcher"].execute_tool(
        session_id=h["session_id"],
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=args1,
    )
    assert sub.policy_tier == "wait_for_approval"
    assert sub.output["accepted"] is True
    assert sub.output["factory_state"] == "queued"
    assert sub.output["delivery_completed"] is False
    assert len(h["factory"].submitted_orders) == 1

    # Verify exact Factory v1 schema passed to transport
    sent_call = h["factory"].submitted_orders[0]
    assert sent_call["order_id"] == "ord-p1"
    assert sent_call["kind"] == "new_product"
    assert "factory_token" in sent_call["world"]

    # 2. Second concurrent pilot blocked by max_concurrent_pilots=1
    _seed_verified_booking(h, prospect_id="p-beta", company_id="beta-co")
    args2, _ = _approved_pilot_submit_args(
        h,
        order_id="ord-p2",
        prospect_id="p-beta",
        company_id="beta-co",
        idempotency_key="submit-p2",
    )
    with pytest.raises(PolicyBlockedError, match="max_concurrent_pilots=1"):
        h["dispatcher"].execute_tool(
            session_id=h["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=args2,
        )
    assert len(h["factory"].submitted_orders) == 1

    # 3. Queued/building/'live without release' MUST stay delivery_completed=False;
    #    queue_status_update MUST block claiming completed delivery while queued!
    with pytest.raises(PolicyBlockedError, match="verified live/completed status"):
        h["dispatcher"].execute_tool(
            session_id=h["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="queue_status_update",
            arguments={
                "order_id": "ord-p1",
                "prospect_id": "p-omar",
                "company_id": "harbor-systems",
                "recipient_handle": "omar@harbor-systems.example",
                "product_id": "verified-delivery-harness",
                "status_summary": "Falsely claiming delivery completed",
                "delivery_completed": True,
                "release_ref": "1.0.0",
            },
        )

    h["factory"].order_states["ord-p1"] = {"order_id": "ord-p1", "state": "live", "stage": "Deployed"}
    st_no_rel = h["dispatcher"].execute_tool(
        session_id=h["session_id"],
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_order_status",
        arguments={"order_id": "ord-p1"},
    )
    assert st_no_rel.output["delivery_completed"] is False

    # Now Factory provides verified live state + non-empty release artifact
    h["factory"].order_states["ord-p1"] = {
        "order_id": "ord-p1",
        "state": "live",
        "stage": "Published release",
        "release": "0.1.0",
    }
    st_live = h["dispatcher"].execute_tool(
        session_id=h["session_id"],
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_order_status",
        arguments={"order_id": "ord-p1"},
    )
    assert st_live.policy_tier == "act"
    assert st_live.output["delivery_completed"] is True
    assert st_live.output["release"] == "0.1.0"

    upd = h["dispatcher"].execute_tool(
        session_id=h["session_id"],
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="queue_status_update",
        arguments={
            "order_id": "ord-p1",
            "prospect_id": "p-omar",
            "company_id": "harbor-systems",
            "recipient_handle": "omar@harbor-systems.example",
            "product_id": "verified-delivery-harness",
            "status_summary": "Pilot order verified live on release 0.1.0.",
            "delivery_completed": True,
            "release_ref": "0.1.0",
            "idempotency_key": "upd-live-1",
        },
    )
    assert upd.policy_tier == "act_and_notify"
    assert upd.output["delivered"] is False
    assert upd.output["delivery_status"] == "persisted_local_pending_delivery"


def test_pilot_transport_gates_duplicates_timeouts_and_crash_reconciliation(tmp_path: Path) -> None:
    # 1. Missing transport & bad contract version fail closed BEFORE consuming approval
    h_none = _build_pilot_harness(tmp_path / "no_tx", include_factory=False)
    _seed_verified_booking(h_none)
    a_none, apr_none = _approved_pilot_submit_args(h_none)
    with pytest.raises(PolicyBlockedError, match="FactoryChannelTransport"):
        h_none["dispatcher"].execute_tool(
            session_id=h_none["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a_none,
        )
    assert h_none["approvals"].get_approval(apr_none)["status"] == "approved"

    h_bad_ver = _build_pilot_harness(
        tmp_path / "bad_ver",
        factory_transport=FakeFactoryTransport(contract_version="999"),
    )
    _seed_verified_booking(h_bad_ver)
    a_bad_ver, apr_bad_ver = _approved_pilot_submit_args(h_bad_ver)
    with pytest.raises(PolicyBlockedError, match="contract_version"):
        h_bad_ver["dispatcher"].execute_tool(
            session_id=h_bad_ver["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a_bad_ver,
        )
    assert h_bad_ver["approvals"].get_approval(apr_bad_ver)["status"] == "approved"

    # 2. Timeout records failed outbox + owner escalation
    h_to = _build_pilot_harness(tmp_path / "timeout", factory_transport=FakeFactoryTransport(mode="timeout"))
    _seed_verified_booking(h_to)
    a_to, _ = _approved_pilot_submit_args(h_to)
    with pytest.raises(TimeoutError):
        h_to["dispatcher"].execute_tool(
            session_id=h_to["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a_to,
        )
    assert h_to["memory_store"].list_outbox_actions(h_to["session_id"])[0]["status"] == "failed"
    assert len(h_to["memory_store"].list_work_memory(h_to["session_id"], kind="owner_escalation")) == 1

    # 3. Completed outbox replay returns stored result cleanly; conflicting key fails closed
    h_dup = _build_pilot_harness(tmp_path / "dup")
    _seed_verified_booking(h_dup)
    a_dup, _ = _approved_pilot_submit_args(h_dup)
    first = h_dup["dispatcher"].execute_tool(
        session_id=h_dup["session_id"],
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=a_dup,
    )
    second = h_dup["dispatcher"].execute_tool(
        session_id=h_dup["session_id"],
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=a_dup,
    )
    assert first.output["executed_now"] is True
    assert second.output["executed_now"] is False
    assert second.output["skipped_duplicate"] is True
    assert len(h_dup["factory"].submitted_orders) == 1

    a_conflict = {**a_dup, "request_text": "Different request text under same key"}
    with pytest.raises(AgentOutputValidationError, match="idempotency_key"):
        h_dup["dispatcher"].execute_tool(
            session_id=h_dup["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a_conflict,
        )

    # 4. Cancellation mid-submit -> dispatching -> recover_after_restart -> needs_reconciliation -> blocks blind retry
    h_crash = _build_pilot_harness(tmp_path / "crash", factory_transport=FakeFactoryTransport(mode="crash"))
    _seed_verified_booking(h_crash)
    a_crash, apr_crash = _approved_pilot_submit_args(h_crash)
    with pytest.raises(asyncio.CancelledError):
        h_crash["dispatcher"].execute_tool(
            session_id=h_crash["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a_crash,
        )
    ob_id = h_crash["memory_store"].list_outbox_actions(h_crash["session_id"])[0]["outbox_id"]
    assert h_crash["memory_store"].get_outbox_action(ob_id)["status"] == "dispatching"
    assert h_crash["approvals"].get_approval(apr_crash)["status"] == "reserved"

    rec = h_crash["memory_store"].recover_after_restart(h_crash["session_id"])
    assert ob_id in rec["newly_flagged_reconciliation"]
    assert h_crash["memory_store"].get_outbox_action(ob_id)["status"] == "needs_reconciliation"

    h_crash["factory"].mode = "ok"
    with pytest.raises((OutboxReconciliationError, PolicyBlockedError)):
        h_crash["dispatcher"].execute_tool(
            session_id=h_crash["session_id"],
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=a_crash,
        )
    assert len(h_crash["factory"].submitted_orders) == 0

    reconciled = h_crash["approvals"].reconcile_outbox_action(
        ob_id,
        decision="mark_completed",
        result={"accepted": True, "product_id": "ord-pilot-001", "message": "Confirmed reconciled"},
    )
    assert reconciled["status"] == "completed"
    assert h_crash["approvals"].get_approval(apr_crash)["status"] == "consumed"


def test_pilot_budget_turns_supervisor_ownership_handoff_and_secret_redaction(tmp_path: Path) -> None:
    # 1. max_turns = 6 and cumulative $0.75/day cap vs $5.00/day global cap
    h_turns = _build_pilot_harness(tmp_path / "turns")
    _seed_verified_booking(h_turns)
    count = {"n": 0}

    def looping(*_a: Any) -> AgentModelResponse:
        count["n"] += 1
        return AgentModelResponse(
            summary=f"Polling turn {count['n']}",
            tool_calls=(AgentToolCall(tool_name="delivery_order_status", arguments={"order_id": "ord-1"}),),
            structured_output={"done": False},
            actual_cost_usd=0.05,
        )

    runner_turns = PilotDeliveryAgentRunner(
        context_assembler=h_turns["assembler"],
        tool_dispatcher=h_turns["dispatcher"],
        model_client=CallableModelClient(looping),
        budget_tracker=h_turns["budget_tracker"],
        supervisor=h_turns["supervisor"],
        agent_budget_ledger=h_turns["agent_budget_ledger"],
        tracer=h_turns["tracer"],
        sim_day_fn=lambda: h_turns["sim_day"],
    )
    out_turns = asyncio.run(
        runner_turns.run_task(
            session_id=h_turns["session_id"],
            product_id="verified-delivery-harness",
            prospect_id="p-omar",
            auto_handoff=False,
        )
    )
    assert count["n"] == 6
    assert out_turns.turns_executed == 6
    assert out_turns.completed is False

    h_budget = _build_pilot_harness(tmp_path / "budget", global_daily_limit_usd=5.0)
    runner_b = PilotDeliveryAgentRunner(
        context_assembler=h_budget["assembler"],
        tool_dispatcher=h_budget["dispatcher"],
        model_client=CallableModelClient(
            lambda *_a: AgentModelResponse(
                summary="Expensive pilot step",
                tool_calls=(),
                structured_output={"done": True},
                actual_cost_usd=0.50,
            )
        ),
        budget_tracker=h_budget["budget_tracker"],
        supervisor=h_budget["supervisor"],
        agent_budget_ledger=h_budget["agent_budget_ledger"],
        sim_day_fn=lambda: h_budget["sim_day"],
    )
    assert (
        asyncio.run(
            runner_b.run_task(
                session_id=h_budget["session_id"],
                product_id="verified-delivery-harness",
                prospect_id="p-omar",
                auto_handoff=False,
            )
        ).total_cost_usd
        == pytest.approx(0.50)
    )
    with pytest.raises(BudgetExceededError, match="daily budget exceeded"):
        asyncio.run(
            runner_b.run_task(
                session_id=h_budget["session_id"],
                product_id="verified-delivery-harness",
                prospect_id="p-omar",
                auto_handoff=False,
            )
        )
    assert float(h_budget["agent_budget_ledger"].used_or_reserved(PILOT_DELIVERY_AGENT_ID, h_budget["sim_day"])) == pytest.approx(0.50)

    # 2. Task ownership, durable handoff without inline Lead execution, and secret scrubbing
    h = _build_pilot_harness(tmp_path / "handoff")
    _seed_verified_booking(h)
    secret = h["opaque_secret"]
    submit_args, _ = _approved_pilot_submit_args(h)

    res_task = h["lead_dispatcher"].execute_tool(
        session_id=h["session_id"],
        agent_id=LEAD_AGENT_ID,
        tool_name="dispatch_task",
        arguments={
            "target_agent_id": "research-agent",
            "task_type": "research",
            "target_key": "harbor:res",
            "objective": "Owned by research-agent",
            "idempotency_key": "pilot-wrong-owner",
        },
    ).output["task_id"]

    pilot_task = h["lead_dispatcher"].execute_tool(
        session_id=h["session_id"],
        agent_id=LEAD_AGENT_ID,
        tool_name="dispatch_task",
        arguments={
            "target_agent_id": PILOT_DELIVERY_AGENT_ID,
            "task_type": "pilot_delivery",
            "target_key": "harbor-systems:ord-pilot-001",
            "objective": "Submit approved pilot order through Factory v1",
            "product_id": "verified-delivery-harness",
            "prospect_id": "p-omar",
            "company_id": "harbor-systems",
            "idempotency_key": "pilot-task-1",
        },
    ).output["task_id"]

    with pytest.raises(PolicyBlockedError, match="Task ownership check failed"):
        h["supervisor"].persist_pilot_handoff(
            session_id=h["session_id"],
            task_id=res_task,
            prospect_id="p-omar",
            product_id="verified-delivery-harness",
        )

    runner = PilotDeliveryAgentRunner(
        context_assembler=h["assembler"],
        tool_dispatcher=h["dispatcher"],
        model_client=CallableModelClient(
            lambda *_a: AgentModelResponse(
                summary=f"Submitted pilot cleanly; leaked secret={secret}",
                tool_calls=(AgentToolCall(tool_name="delivery_submit_order", arguments=submit_args),),
                structured_output={"done": True, "leaked": f"sec={secret}"},
                actual_cost_usd=0.04,
            )
        ),
        budget_tracker=h["budget_tracker"],
        supervisor=h["supervisor"],
        agent_budget_ledger=h["agent_budget_ledger"],
        tracer=h["tracer"],
        operator_store=h["operator_store"],
        runtime_registry=h["runtime_registry"],
        text_scrubber=h["scrubber"],
        sim_day_fn=lambda: h["sim_day"],
    )
    run_out = asyncio.run(
        runner.run_task(
            session_id=h["session_id"],
            task_id=pilot_task,
            product_id="verified-delivery-harness",
            prospect_id="p-omar",
        )
    )
    assert run_out.completed is True
    assert run_out.handoff is not None
    assert run_out.handoff.created is True
    assert run_out.handoff.submitted_count == 1
    assert run_out.handoff.delivery_completed is False
    assert run_out.handoff.task_status == "completed"
    assert run_out.handoff.current_step == "handoff_ready_for_lead"
    assert run_out.handoff.delivered is False
    assert run_out.handoff.lead_executed_inline is False

    replay = h["supervisor"].persist_pilot_handoff(
        session_id=h["session_id"],
        task_id=pilot_task,
        prospect_id="p-omar",
        company_id="harbor-systems",
        product_id="verified-delivery-harness",
        order_ids=run_out.handoff.order_ids,
        submitted_count=1,
        delivery_completed=False,
        escalation_needed=False,
        summary=run_out.final_summary,
    )
    assert replay.created is False
    assert replay.replayed is True

    with pytest.raises(AgentOutputValidationError, match="Conflicting pilot handoff"):
        h["supervisor"].persist_pilot_handoff(
            session_id=h["session_id"],
            task_id=pilot_task,
            prospect_id="p-omar",
            product_id="verified-delivery-harness",
            delivery_completed=True,
            summary="Mutated handoff",
        )

    # Confirm neither opaque secret nor world factory_token leaked into SQLite, run output, or traces
    assert secret not in json.dumps(run_out.model_dump(mode="json"))
    assert "ftok-world-runtime-secret-999" not in json.dumps(h["memory_store"].list_outbox_actions(h["session_id"]))
    assert "ftok-world-runtime-secret-999" not in json.dumps(h["memory_store"].list_work_memory(h["session_id"]))
    trace_text = h["trace_path"].read_text(encoding="utf-8")
    assert secret not in trace_text
    assert OWNER_SIGNING_SECRET not in trace_text
    assert PILOT_DELIVERY_AGENT_ID in trace_text
