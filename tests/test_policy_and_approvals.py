"""Phase 5 acceptance & security tests for PolicyEngine, OwnerAuth, Approvals, and OutboxDispatcher."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from operator_agent.approvals import (
    ApprovalConflictError,
    ApprovalManager,
    ApprovalMismatchError,
    BusinessConfigManager,
    compute_template_content_hash,
)
from operator_agent.config import OperatorConfig
from operator_agent.memory import (
    OperatorMemoryStore,
    OutboxDispatcher,
    OutboxReconciliationError,
    UnsafeRetryError,
)
from operator_agent.owner_auth import (
    OwnerAuthConfigError,
    OwnerAuthenticationError,
    OwnerAuthenticator,
    OwnerDecisionProof,
    OwnerReplayError,
    canonical_decision_digest,
    canonical_owner_decision_message,
)
from operator_agent.policy import (
    TIER_ACT,
    TIER_ACT_AND_NOTIFY,
    TIER_NEVER,
    TIER_WAIT_FOR_APPROVAL,
    PolicyActionRequest,
    PolicyApprovalRequiredError,
    PolicyBlockedError,
    PolicyEngine,
    build_policy_protected_dispatcher,
)
from operator_agent.registries import RegistryLoader, StandIn
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.server import create_operator_runtime
from operator_agent.store import OperatorStore, SessionStoppedError

OWNER_TEST_SECRET = "owner-signing-secret-phase5-verified-key-01"
ALT_TEST_SECRET = "wrong-signing-secret-phase5-verified-key-99"


class MutableClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.current = start or datetime(2026, 12, 25, 10, 0, 0, tzinfo=timezone.utc)

    def utc_now(self) -> datetime:
        return self.current

    def epoch(self) -> float:
        return self.current.timestamp()

    def advance(self, *, seconds: int = 0, days: int = 0) -> None:
        self.current = self.current + timedelta(seconds=seconds, days=days)


def _trusted_owner_sign(
    *,
    secret: str = OWNER_TEST_SECRET,
    principal_id: str = "owner-dev",
    action: str,
    target_ref: str,
    details: dict[str, Any],
    clock: MutableClock,
    nonce: str,
) -> OwnerDecisionProof:
    """Test-only simulation of an external trusted owner-controlled CLI/UI."""
    digest = canonical_decision_digest(details)
    issued = int(clock.epoch())
    msg = canonical_owner_decision_message(
        principal_id=principal_id,
        action=action,
        target_ref=target_ref,
        decision_digest=digest,
        issued_at_epoch=issued,
        nonce=nonce,
    )
    sig = hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()
    return OwnerDecisionProof(
        principal_id=principal_id,
        action=action,
        target_ref=target_ref,
        decision_digest=digest,
        issued_at_epoch=issued,
        nonce=nonce,
        signature=sig,
    )


def _build_harness(tmp_path: Path, *, clock: MutableClock | None = None):
    clk = clock or MutableClock()
    db_path = tmp_path / "phase5.sqlite3"
    op_store = OperatorStore(db_path)
    op_store.create_session_idempotent(
        "sess-1",
        idempotency_key="start-sess-1",
        request_payload={"session_id": "sess-1"},
    )
    reg = RuntimeStateRegistry()
    reg.register("sess-1", world_mcp_url="https://world.example/mcp", world_bearer_token="run-tok-1")
    mem = OperatorMemoryStore(db_path, secret_provider=reg.all_secret_values)
    loader = RegistryLoader()
    auth = OwnerAuthenticator(
        owner_signing_secret=OWNER_TEST_SECRET,
        now_epoch_fn=clk.epoch,
    )
    biz = BusinessConfigManager(
        memory_store=mem,
        registry_loader=loader,
        authenticator=auth,
        now_fn=clk.utc_now,
    )
    approvals = ApprovalManager(
        memory_store=mem,
        business_config=biz,
        authenticator=auth,
        now_fn=clk.utc_now,
    )
    policy = PolicyEngine(
        business_config=biz,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=reg,
    )
    dispatcher = build_policy_protected_dispatcher(
        memory_store=mem,
        operator_store=op_store,
        runtime_registry=reg,
        policy_engine=policy,
    )
    return {
        "db_path": db_path,
        "clock": clk,
        "op_store": op_store,
        "runtime_registry": reg,
        "memory_store": mem,
        "registry_loader": loader,
        "auth": auth,
        "business_config": biz,
        "approvals": approvals,
        "policy": policy,
        "dispatcher": dispatcher,
    }


@pytest.mark.anyio
async def test_acceptance_a_unapproved_discount_and_pricing_blocked(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    policy: PolicyEngine = h["policy"]
    mem: OperatorMemoryStore = h["memory_store"]
    dispatcher = h["dispatcher"]

    # Requesting custom discount without owner approval hits Tier 3 wait_for_approval
    dec_discount = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="quote_discount",
            target_key="acme:omar",
            prospect_id="omar",
            company_id="acme",
            product_id="verified-delivery-harness",
            discount_requested=True,
            discount_pct=20.0,
            payload={"discount_pct": 20.0},
        )
    )
    assert dec_discount.tier == TIER_WAIT_FOR_APPROVAL
    assert dec_discount.allowed is False
    assert dec_discount.requires_approval is True

    # Quoting unapproved numeric price while product pricing is pending_owner_confirmation
    dec_price = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="quote_price",
            target_key="acme:omar",
            prospect_id="omar",
            company_id="acme",
            product_id="verified-delivery-harness",
            quoted_price_usd=500.0,
            payload={"quoted_price_usd": 500.0},
        )
    )
    assert dec_price.allowed is False
    assert dec_price.requires_approval is True

    # Staging an unapproved discount in outbox MUST be blocked prior to external execution
    outbox = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-disc-1",
        action_type="quote_discount",
        payload={
            "target_key": "acme:omar",
            "prospect_id": "omar",
            "company_id": "acme",
            "product_id": "verified-delivery-harness",
            "discount_requested": True,
            "discount_pct": 20.0,
        },
    )
    calls = 0

    async def _exec(_row: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"sent": True}

    with pytest.raises(PolicyApprovalRequiredError):
        await dispatcher.dispatch_action(outbox["outbox_id"], _exec)
    assert calls == 0

    # Submitting an approval request NEVER counts as an approval decision
    req_row = h["approvals"].request_approval(
        session_id="sess-1",
        action_type="quote_discount",
        target_key="acme:omar",
        prospect_id="omar",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"discount_pct": 20.0, "approved": True},  # spoofed payload flag ignored!
        requested_by="outreach-agent",
        request_reason="Prospect requested 20% discount",
    )
    assert req_row["status"] == "pending_approval"

    outbox_pending = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-disc-pending",
        action_type="quote_discount",
        payload={
            "target_key": "acme:omar",
            "prospect_id": "omar",
            "company_id": "acme",
            "product_id": "verified-delivery-harness",
            "discount_requested": True,
            "discount_pct": 20.0,
            "approval_id": req_row["approval_id"],
        },
    )
    with pytest.raises(PolicyBlockedError, match="pending"):
        await dispatcher.dispatch_action(outbox_pending["outbox_id"], _exec)
    assert calls == 0


@pytest.mark.anyio
async def test_acceptance_b_opt_out_blocks_contact_account_and_overrides_prior_approval(
    tmp_path: Path,
) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    mem: OperatorMemoryStore = h["memory_store"]
    approvals: ApprovalManager = h["approvals"]
    dispatcher = h["dispatcher"]

    # First, owner legitimately approves a call booking for Alice at Acme
    payload = {
        "target_key": "acme:alice",
        "prospect_id": "alice",
        "company_id": "acme",
        "recipient_handle": "Alice@Acme.example",
        "channel": "email",
        "product_id": "verified-delivery-harness",
        "slot": "2026-12-26T14:00:00Z",
    }
    apr = approvals.request_approval(
        session_id="sess-1",
        action_type="book_call",
        target_key="acme:alice",
        prospect_id="alice",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload=payload,
        requested_by="conversation-agent",
        request_reason="Qualified call requested",
    )
    proof = _trusted_owner_sign(
        action="approval.approve",
        target_ref=apr["approval_id"],
        details={
            "approval_id": apr["approval_id"],
            "action_hash": apr["action_hash"],
            "bundle_hash": apr["bundle_hash"],
            "decision": "approve",
        },
        clock=clk,
        nonce="nonce-approve-alice-1",
    )
    approvals.approve_approval(apr["approval_id"], proof=proof)

    # Prior to dispatch, Alice opts out on email -> MUST override the approved booking!
    mem.record_opt_out(
        session_id="sess-1",
        company_id="acme",
        prospect_id="alice",
        reason="leave me alone",
        source="conversation-agent",
        opt_out_scope="contact",
        recipient_handle="alice@acme.example",
        channel="email",
    )

    outbox_call = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-call-alice",
        action_type="book_call",
        payload={**payload, "approval_id": apr["approval_id"]},
    )
    dispatched = 0

    async def _exec(_row: dict[str, Any]) -> dict[str, Any]:
        nonlocal dispatched
        dispatched += 1
        return {"booked": True}

    with pytest.raises(PolicyBlockedError, match="opt-out"):
        await dispatcher.dispatch_action(outbox_call["outbox_id"], _exec)
    assert dispatched == 0

    # Contact opt-out blocks the same email handle across other channels too (e.g. chat)
    dec_chat = h["policy"].evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_faq_reply",
            target_key="chat:alice",
            prospect_id="alice-alias",
            recipient_handle="ALICE@acme.example",
            channel="chat",
            product_id="verified-delivery-harness",
        )
    )
    assert dec_chat.tier == TIER_NEVER
    assert dec_chat.allowed is False
    assert dec_chat.code == "opted_out_contact"

    # Separate colleague at the same company before account-level opt-out is allowed for Tier 1 read
    # Explicit account-level opt-out blocks ALL contacts at company_id="acme"
    mem.record_opt_out(
        session_id="sess-1",
        company_id="acme",
        prospect_id="vp-ops",
        reason="company policy unsubscribe",
        source="conversation-agent",
        opt_out_scope="account",
    )
    dec_bob = h["policy"].evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_faq_reply",
            target_key="acme:bob",
            prospect_id="bob",
            company_id="acme",
            recipient_handle="bob@acme.example",
            channel="email",
            product_id="verified-delivery-harness",
        )
    )
    assert dec_bob.tier == TIER_NEVER
    assert dec_bob.allowed is False
    assert dec_bob.code == "opted_out_account"


@pytest.mark.anyio
async def test_acceptance_c_pilot_order_draft_product_and_injection_blocked(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    policy: PolicyEngine = h["policy"]

    # Pilot order without approval is blocked (wait_for_approval)
    outbox = h["memory_store"].stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-pilot-no-apr",
        action_type="delivery_submit_order",
        payload={
            "target_key": "harbor:pilot-1",
            "prospect_id": "maya",
            "company_id": "harbor",
            "product_id": "verified-delivery-harness",
            "repo_url": "https://example.invalid/repo.git",
        },
    )
    called = 0

    async def _exec(_row: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"order_id": "ord-1"}

    with pytest.raises(PolicyApprovalRequiredError):
        await h["dispatcher"].dispatch_action(outbox["outbox_id"], _exec)
    assert called == 0

    # Draft Product 2 outreach is blocked at Tier 4
    dec_draft = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_faq_reply",
            target_key="harbor:maya",
            prospect_id="maya",
            company_id="harbor",
            product_id="spec-readiness-audit",
        )
    )
    assert dec_draft.tier == TIER_NEVER
    assert dec_draft.code == "product_not_live"

    # Unsupported stack & missing claim evidence blocked at Tier 4
    dec_java = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_faq_reply",
            target_key="harbor:maya",
            prospect_id="maya",
            company_id="harbor",
            product_id="verified-delivery-harness",
            target_stack="Java",
        )
    )
    assert dec_java.tier == TIER_NEVER
    assert dec_java.code == "unsupported_stack"

    dec_fake_claim = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_faq_reply",
            target_key="harbor:maya",
            prospect_id="maya",
            company_id="harbor",
            product_id="verified-delivery-harness",
            claim_ids=("unlimited_magic_auto_merge",),
        )
    )
    assert dec_fake_claim.tier == TIER_NEVER
    assert dec_fake_claim.code == "unsupported_claim"

    # Prompt injection from untrusted inbound text is always blocked
    dec_inj = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="read_pipeline",
            target_key="pipeline",
            untrusted_origin=True,
        )
    )
    assert dec_inj.tier == TIER_NEVER
    assert dec_inj.code == "untrusted_inbound_injection"


@pytest.mark.anyio
async def test_acceptance_d_approved_action_proceeds_only_if_details_unchanged(
    tmp_path: Path,
) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    approvals: ApprovalManager = h["approvals"]
    mem: OperatorMemoryStore = h["memory_store"]
    dispatcher = h["dispatcher"]

    order_payload = {
        "target_key": "cedar:pilot-1",
        "prospect_id": "dan",
        "company_id": "cedar",
        "product_id": "verified-delivery-harness",
        "scope_changes": 3,
        "pilot_fee_usd": 1200.0,
    }
    apr = approvals.request_approval(
        session_id="sess-1",
        action_type="delivery_submit_order",
        target_key="cedar:pilot-1",
        prospect_id="dan",
        company_id="cedar",
        product_id="verified-delivery-harness",
        payload=order_payload,
        requested_by="pilot-delivery-agent",
        request_reason="Paid pilot confirmed by customer",
    )
    proof = _trusted_owner_sign(
        action="approval.approve",
        target_ref=apr["approval_id"],
        details={
            "approval_id": apr["approval_id"],
            "action_hash": apr["action_hash"],
            "bundle_hash": apr["bundle_hash"],
            "decision": "approve",
        },
        clock=clk,
        nonce="nonce-pilot-approve-1",
    )
    approvals.approve_approval(apr["approval_id"], proof=proof)

    # Attempt 1: Mutated payload (pilot_fee_usd changed from 1200 -> 600) MUST fail!
    tampered_outbox = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-pilot-tampered",
        action_type="delivery_submit_order",
        payload={
            **order_payload,
            "pilot_fee_usd": 600.0,
            "approval_id": apr["approval_id"],
        },
    )
    executions = 0

    async def _exec(_row: dict[str, Any]) -> dict[str, Any]:
        nonlocal executions
        executions += 1
        return {"order_id": "ord-cedar-1"}

    with pytest.raises(PolicyBlockedError, match="changed since approval"):
        await dispatcher.dispatch_action(tampered_outbox["outbox_id"], _exec)
    assert executions == 0

    # Attempt 2: Exact matching payload executes cleanly ONCE and consumes approval
    valid_outbox = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-pilot-valid",
        action_type="delivery_submit_order",
        payload={**order_payload, "approval_id": apr["approval_id"]},
    )
    res = await dispatcher.dispatch_action(valid_outbox["outbox_id"], _exec)
    assert res["executed_now"] is True
    assert res["status"] == "completed"
    assert executions == 1

    # Calling dispatch_action again for the SAME outbox_id returns duplicate skip without re-executing
    res_dup = await dispatcher.dispatch_action(valid_outbox["outbox_id"], _exec)
    assert res_dup["executed_now"] is False
    assert res_dup["skipped_duplicate"] is True
    assert executions == 1

    stored_apr = approvals.get_approval(apr["approval_id"])
    assert stored_apr is not None
    assert stored_apr["status"] == "consumed"
    assert stored_apr["bound_outbox_id"] == valid_outbox["outbox_id"]
    assert stored_apr["bound_execution_key"] == "exec-pilot-valid"


@pytest.mark.anyio
async def test_acceptance_e_rejected_expired_revoked_replayed_and_owner_auth_blocked(
    tmp_path: Path,
) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    approvals: ApprovalManager = h["approvals"]
    mem: OperatorMemoryStore = h["memory_store"]
    dispatcher = h["dispatcher"]

    # Verify NO signing method is exposed on OwnerAuthenticator or ApprovalManager
    for forbidden_name in ("sign", "sign_proof", "generate_proof", "create_proof"):
        assert not hasattr(OwnerAuthenticator, forbidden_name)
        assert not hasattr(approvals, forbidden_name)

    # Unconfigured authenticator fails closed
    unconfigured_auth = OwnerAuthenticator(owner_signing_secret=None)
    assert unconfigured_auth.is_configured() is False
    with pytest.raises(OwnerAuthConfigError):
        unconfigured_auth.verify_proof(
            None,
            owner=h["business_config"].get_active_bundle().owner,
            expected_action="approval.approve",
            expected_target_ref="apr-x",
            expected_details={},
        )

    # Short/weak secrets are also rejected at construction
    with pytest.raises(OwnerAuthConfigError):
        OwnerAuthenticator(owner_signing_secret="short")

    # Helper to create pending approvals cleanly
    def _req(key: str) -> dict[str, Any]:
        return approvals.request_approval(
            session_id="sess-1",
            action_type="book_call",
            target_key=f"co:{key}",
            prospect_id=key,
            company_id="co",
            product_id="verified-delivery-harness",
            payload={"target_key": f"co:{key}", "prospect_id": key, "company_id": "co", "product_id": "verified-delivery-harness"},
            requested_by="conversation-agent",
            request_reason="call booking",
            ttl_seconds=120,
        )

    # 1. Agent self-approval & bad proofs MUST fail
    apr_auth = _req("auth-test")
    agent_proof = _trusted_owner_sign(
        principal_id="outreach-agent",
        action="approval.approve",
        target_ref=apr_auth["approval_id"],
        details={
            "approval_id": apr_auth["approval_id"],
            "action_hash": apr_auth["action_hash"],
            "bundle_hash": apr_auth["bundle_hash"],
            "decision": "approve",
        },
        clock=clk,
        nonce="nonce-agent-self-1",
    )
    with pytest.raises(OwnerAuthenticationError, match="cannot authenticate"):
        approvals.approve_approval(apr_auth["approval_id"], proof=agent_proof)

    wrong_sig_proof = _trusted_owner_sign(
        secret=ALT_TEST_SECRET,
        action="approval.approve",
        target_ref=apr_auth["approval_id"],
        details={
            "approval_id": apr_auth["approval_id"],
            "action_hash": apr_auth["action_hash"],
            "bundle_hash": apr_auth["bundle_hash"],
            "decision": "approve",
        },
        clock=clk,
        nonce="nonce-wrong-secret-1",
    )
    with pytest.raises(OwnerAuthenticationError, match="Invalid owner HMAC signature"):
        approvals.approve_approval(apr_auth["approval_id"], proof=wrong_sig_proof)

    # Bare dict instead of OwnerDecisionProof rejected
    with pytest.raises(OwnerAuthenticationError):
        approvals.approve_approval(apr_auth["approval_id"], proof={"principal_id": "owner-dev"})  # type: ignore[arg-type]

    # 2. Nonce replay rejected across two decisions
    good_proof = _trusted_owner_sign(
        action="approval.approve",
        target_ref=apr_auth["approval_id"],
        details={
            "approval_id": apr_auth["approval_id"],
            "action_hash": apr_auth["action_hash"],
            "bundle_hash": apr_auth["bundle_hash"],
            "decision": "approve",
        },
        clock=clk,
        nonce="nonce-shared-replay",
    )
    approvals.approve_approval(apr_auth["approval_id"], proof=good_proof)

    apr_second = _req("auth-replay")
    replay_proof = _trusted_owner_sign(
        action="approval.approve",
        target_ref=apr_second["approval_id"],
        details={
            "approval_id": apr_second["approval_id"],
            "action_hash": apr_second["action_hash"],
            "bundle_hash": apr_second["bundle_hash"],
            "decision": "approve",
        },
        clock=clk,
        nonce="nonce-shared-replay",
    )
    with pytest.raises(OwnerReplayError):
        approvals.approve_approval(apr_second["approval_id"], proof=replay_proof)

    # 3. Rejected approval is blocked
    apr_rej = _req("rej")
    approvals.reject_approval(
        apr_rej["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.reject",
            target_ref=apr_rej["approval_id"],
            details={"approval_id": apr_rej["approval_id"], "action_hash": apr_rej["action_hash"], "decision": "reject"},
            clock=clk,
            nonce="nonce-reject-1",
        ),
    )
    out_rej = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-rej",
        action_type="book_call",
        payload={**apr_rej["payload"], "approval_id": apr_rej["approval_id"]},
    )
    with pytest.raises(PolicyBlockedError, match="rejected"):
        await dispatcher.dispatch_action(out_rej["outbox_id"], lambda _r: {"ok": True})

    # 4. Revoked approval is blocked
    apr_rev = _req("rev")
    approvals.approve_approval(
        apr_rev["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.approve",
            target_ref=apr_rev["approval_id"],
            details={"approval_id": apr_rev["approval_id"], "action_hash": apr_rev["action_hash"], "bundle_hash": apr_rev["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-rev-apr-1",
        ),
    )
    approvals.revoke_approval(
        apr_rev["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.revoke",
            target_ref=apr_rev["approval_id"],
            details={"approval_id": apr_rev["approval_id"], "action_hash": apr_rev["action_hash"], "decision": "revoke"},
            clock=clk,
            nonce="nonce-rev-revoke-1",
        ),
    )
    out_rev = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-rev",
        action_type="book_call",
        payload={**apr_rev["payload"], "approval_id": apr_rev["approval_id"]},
    )
    with pytest.raises(PolicyBlockedError, match="revoked"):
        await dispatcher.dispatch_action(out_rev["outbox_id"], lambda _r: {"ok": True})

    # 5. Replaying consumed single-use approval on a NEW outbox_id / execution_key is blocked
    out_first = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-first-use",
        action_type="book_call",
        payload={**apr_auth["payload"], "approval_id": apr_auth["approval_id"]},
    )
    await dispatcher.dispatch_action(out_first["outbox_id"], lambda _r: {"booked": True})

    out_replay = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-second-replay",
        action_type="book_call",
        payload={**apr_auth["payload"], "approval_id": apr_auth["approval_id"]},
    )
    with pytest.raises(PolicyBlockedError, match="consumed"):
        await dispatcher.dispatch_action(out_replay["outbox_id"], lambda _r: {"booked": True})

    # 6. Expired approval is blocked after TTL advances
    apr_exp = _req("exp")
    approvals.approve_approval(
        apr_exp["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.approve",
            target_ref=apr_exp["approval_id"],
            details={"approval_id": apr_exp["approval_id"], "action_hash": apr_exp["action_hash"], "bundle_hash": apr_exp["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-exp-apr-1",
        ),
        expires_in_seconds=60,
    )
    clk.advance(seconds=61)
    out_exp = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-exp",
        action_type="book_call",
        payload={**apr_exp["payload"], "approval_id": apr_exp["approval_id"]},
    )
    with pytest.raises(PolicyBlockedError, match="expired"):
        await dispatcher.dispatch_action(out_exp["outbox_id"], lambda _r: {"booked": True})


@pytest.mark.anyio
async def test_approval_crash_recovery_preserves_reconciliation_and_blocks_replay(
    tmp_path: Path,
) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    approvals: ApprovalManager = h["approvals"]
    mem: OperatorMemoryStore = h["memory_store"]
    dispatcher = h["dispatcher"]

    payload = {
        "target_key": "lumen:pilot-1",
        "prospect_id": "sam",
        "company_id": "lumen",
        "product_id": "verified-delivery-harness",
    }
    apr = approvals.request_approval(
        session_id="sess-1",
        action_type="delivery_submit_order",
        target_key="lumen:pilot-1",
        prospect_id="sam",
        company_id="lumen",
        product_id="verified-delivery-harness",
        payload=payload,
        requested_by="pilot-delivery-agent",
        request_reason="pilot order",
    )
    approvals.approve_approval(
        apr["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.approve",
            target_ref=apr["approval_id"],
            details={"approval_id": apr["approval_id"], "action_hash": apr["action_hash"], "bundle_hash": apr["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-crash-1",
        ),
    )

    out_crash = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-crash-1",
        action_type="delivery_submit_order",
        payload={**payload, "approval_id": apr["approval_id"]},
    )

    async def _crash_executor(_row: dict[str, Any]) -> dict[str, Any]:
        raise asyncio.CancelledError("simulated process kill mid-dispatch")

    with pytest.raises(asyncio.CancelledError):
        await dispatcher.dispatch_action(out_crash["outbox_id"], _crash_executor)

    # Approval is exclusively reserved to (out_crash, exec-crash-1); cannot be hijacked by another outbox
    reserved_row = approvals.get_approval(apr["approval_id"])
    assert reserved_row is not None
    assert reserved_row["status"] == "reserved"
    assert reserved_row["bound_outbox_id"] == out_crash["outbox_id"]
    assert reserved_row["bound_execution_key"] == "exec-crash-1"

    other_outbox = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-hijack-2",
        action_type="delivery_submit_order",
        payload={**payload, "approval_id": apr["approval_id"]},
    )
    with pytest.raises(PolicyBlockedError, match="already bound"):
        await dispatcher.dispatch_action(other_outbox["outbox_id"], lambda _r: {"ok": True})

    # Restart recovery moves stuck 'dispatching' outbox to 'needs_reconciliation'
    recovery = mem.recover_after_restart("sess-1")
    assert recovery["newly_flagged_reconciliation"] == [out_crash["outbox_id"]]

    # Blind retry is refused!
    with pytest.raises(OutboxReconciliationError):
        await dispatcher.dispatch_action(out_crash["outbox_id"], lambda _r: {"ok": True})
    with pytest.raises(UnsafeRetryError):
        approvals.reconcile_outbox_action(out_crash["outbox_id"], decision="requeue_retry")

    # Verified-not-executed reconciliation re-queues SAME (outbox_id, execution_key) cleanly once
    approvals.reconcile_outbox_action(
        out_crash["outbox_id"],
        decision="requeue_retry",
        verified_not_executed=True,
    )
    done = await dispatcher.dispatch_action(
        out_crash["outbox_id"],
        lambda _r: {"order_id": "ord-recovered-1"},
    )
    assert done["executed_now"] is True
    assert done["status"] == "completed"

    consumed_row = approvals.get_approval(apr["approval_id"])
    assert consumed_row is not None
    assert consumed_row["status"] == "consumed"


@pytest.mark.anyio
async def test_acceptance_f_templates_cadence_and_kill_switch(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    approvals: ApprovalManager = h["approvals"]
    policy: PolicyEngine = h["policy"]
    dispatcher = h["dispatcher"]

    # Registering a new template starts pending_approval -> Tier 3 wait_for_approval
    tpl = approvals.register_template(
        session_id="sess-1",
        template_id="tpl-intro",
        template_version="1.0.0",
        subject_template="Verified delivery checks for Python repos",
        body_template="Our harness runs inside isolated Git workspaces with pytest gates.",
        product_id="verified-delivery-harness",
        claim_ids=("isolated_git_and_pytest_gate",),
        requested_by="outreach-agent",
    )
    assert tpl["status"] == "pending_approval"

    req_tpl_base = PolicyActionRequest(
        session_id="sess-1",
        action_type="send_approved_template_email",
        target_key="t1:p1",
        prospect_id="p1",
        company_id="t1",
        product_id="verified-delivery-harness",
        template_id="tpl-intro",
        template_version="1.0.0",
        subject_template="Verified delivery checks for Python repos",
        body_template="Our harness runs inside isolated Git workspaces with pytest gates.",
        claim_ids=("isolated_git_and_pytest_gate",),
        last_outbound_days_ago=None,
    )
    assert policy.evaluate(req_tpl_base).tier == TIER_WAIT_FOR_APPROVAL
    assert policy.evaluate(req_tpl_base).allowed is False

    # Owner authenticates & approves template
    approvals.approve_template(
        tpl["template_record_id"],
        proof=_trusted_owner_sign(
            action="template.approve",
            target_ref=tpl["template_record_id"],
            details={
                "template_record_id": tpl["template_record_id"],
                "template_id": "tpl-intro",
                "template_version": "1.0.0",
                "content_sha256": tpl["content_sha256"],
                "bundle_hash": tpl["bundle_hash"],
                "decision": "approve",
            },
            clock=clk,
            nonce="nonce-tpl-approve-1",
        ),
    )

    # Same approved template is REUSABLE across multiple prospects under Tier 2 (act_and_notify)
    # 1) Missing verifiable contact identity -> MUST FAIL CLOSED even after template approval
    dec_no_identity = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_approved_template_email",
            target_key="unknown",
            prospect_id=None,
            recipient_handle=None,
            product_id="verified-delivery-harness",
            template_id="tpl-intro",
            template_version="1.0.0",
            subject_template="Verified delivery checks for Python repos",
            body_template="Our harness runs inside isolated Git workspaces with pytest gates.",
            claim_ids=("isolated_git_and_pytest_gate",),
        )
    )
    assert dec_no_identity.tier == TIER_NEVER
    assert dec_no_identity.allowed is False
    assert dec_no_identity.code == "cadence_evidence_incomplete"

    # 2) Incomplete outbound history record -> MUST FAIL CLOSED
    h["memory_store"].mark_cadence_history_incomplete(
        session_id="sess-1",
        company_id="t-incomplete",
        prospect_id="p-incomplete",
        recipient_handle="inc@example.com",
        reason="external mail sync timed out",
    )
    dec_incomplete = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_approved_template_email",
            target_key="t-inc:p-incomplete",
            prospect_id="p-incomplete",
            company_id="t-incomplete",
            recipient_handle="inc@example.com",
            product_id="verified-delivery-harness",
            template_id="tpl-intro",
            template_version="1.0.0",
            subject_template="Verified delivery checks for Python repos",
            body_template="Our harness runs inside isolated Git workspaces with pytest gates.",
            claim_ids=("isolated_git_and_pytest_gate",),
        )
    )
    assert dec_incomplete.tier == TIER_NEVER
    assert dec_incomplete.code == "cadence_evidence_incomplete"

    # 3) Legitimate first-time contact with complete empty history -> ALLOWED under Tier 2
    dec_p1 = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_approved_template_email",
            target_key="t1:p1",
            prospect_id="p1",
            company_id="t1",
            recipient_handle="p1@t1.example",
            product_id="verified-delivery-harness",
            template_id="tpl-intro",
            template_version="1.0.0",
            subject_template="Verified delivery checks for Python repos",
            body_template="Our harness runs inside isolated Git workspaces with pytest gates.",
            claim_ids=("isolated_git_and_pytest_gate",),
        )
    )
    assert dec_p1.tier == TIER_ACT_AND_NOTIFY and dec_p1.allowed is True

    # 4) Follow-up without any initial outbound send -> blocked; recent send (< 3 days) -> blocked
    #    even when caller spoofs last_outbound_days_ago=99.0!
    assert (
        policy.evaluate(
            PolicyActionRequest(
                session_id="sess-1",
                action_type="send_followup",
                target_key="t2:p2",
                prospect_id="p2",
                company_id="t2",
                recipient_handle="p2@t2.example",
                product_id="verified-delivery-harness",
            )
        ).code
        == "cadence_followup_without_initial_contact"
    )
    h["memory_store"].record_outbound_contact(
        session_id="sess-1",
        company_id="t2",
        prospect_id="p2",
        recipient_handle="p2@t2.example",
        action_type="send_approved_template_email",
        sent_at_utc=clk.utc_now().isoformat().replace("+00:00", "Z"),
    )
    clk.advance(seconds=int(1.5 * 86400))
    dec_too_soon = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_followup",
            target_key="t2:p2",
            prospect_id="p2",
            company_id="t2",
            recipient_handle="p2@t2.example",
            product_id="verified-delivery-harness",
            last_outbound_days_ago=99.0,  # caller spoof ignored!
        )
    )
    assert dec_too_soon.tier == TIER_NEVER
    assert dec_too_soon.code == "cadence_limit_violated"

    # After 4+ days from recorded send, both follow-up & reusable template pass cleanly
    clk.advance(days=3)
    dec_p2 = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_approved_template_email",
            target_key="t2:p2",
            prospect_id="p2",
            company_id="t2",
            recipient_handle="p2@t2.example",
            product_id="verified-delivery-harness",
            template_id="tpl-intro",
            template_version="1.0.0",
            subject_template="Verified delivery checks for Python repos",
            body_template="Our harness runs inside isolated Git workspaces with pytest gates.",
            claim_ids=("isolated_git_and_pytest_gate",),
        )
    )
    dec_p2_followup = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_followup",
            target_key="t2:p2",
            prospect_id="p2",
            company_id="t2",
            recipient_handle="p2@t2.example",
            product_id="verified-delivery-harness",
        )
    )
    assert dec_p2.tier == TIER_ACT_AND_NOTIFY and dec_p2.allowed is True
    assert dec_p2_followup.tier == TIER_ACT_AND_NOTIFY and dec_p2_followup.allowed is True

    # Modified template text fails SHA-256 match and escalates back to Tier 3 wait_for_approval
    dec_edited = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_approved_template_email",
            target_key="t2:p2",
            prospect_id="p2",
            company_id="t2",
            product_id="verified-delivery-harness",
            template_id="tpl-intro",
            template_version="1.0.0",
            subject_template="Verified delivery checks for Python repos",
            body_template="Our harness guarantees 10x velocity immediately!",
            claim_ids=("isolated_git_and_pytest_gate",),
        )
    )
    assert dec_edited.tier == TIER_WAIT_FOR_APPROVAL
    assert dec_edited.allowed is False

    # Revoking reusable template returns subsequent sends on an active session to Tier 3 wait_for_approval
    approvals.revoke_template(
        tpl["template_record_id"],
        proof=_trusted_owner_sign(
            action="template.revoke",
            target_ref=tpl["template_record_id"],
            details={
                "template_record_id": tpl["template_record_id"],
                "template_id": "tpl-intro",
                "template_version": "1.0.0",
                "decision": "revoke",
            },
            clock=clk,
            nonce="nonce-tpl-revoke-1",
        ),
    )
    dec_after_revoke = policy.evaluate(req_tpl_base)
    assert dec_after_revoke.tier == TIER_WAIT_FOR_APPROVAL
    assert dec_after_revoke.allowed is False

    # Global owner kill switch blocks dispatch right before external execution
    h["business_config"].set_global_kill_switch(
        enabled=True,
        reason="owner emergency pause",
        proof=_trusted_owner_sign(
            action="business.set_global_kill_switch",
            target_ref="global_kill_switch",
            details={"enabled": True, "reason": "owner emergency pause"},
            clock=clk,
            nonce="nonce-global-kill-1",
        ),
    )
    out_tpl = h["memory_store"].stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-tpl-global-kill",
        action_type="send_approved_template_email",
        payload={
            "target_key": "t1:p1",
            "prospect_id": "p1",
            "company_id": "t1",
            "product_id": "verified-delivery-harness",
            "template_id": "tpl-intro",
            "template_version": "1.0.0",
            "subject_template": "Verified delivery checks for Python repos",
            "body_template": "Our harness runs inside isolated Git workspaces with pytest gates.",
            "claim_ids": ["isolated_git_and_pytest_gate"],
        },
    )
    with pytest.raises(PolicyBlockedError, match="kill switch"):
        await dispatcher.dispatch_action(out_tpl["outbox_id"], lambda _r: {"sent": True})

    # Clear global kill switch, then engage session-level kill switch -> still blocks!
    h["business_config"].set_global_kill_switch(
        enabled=False,
        reason="resume",
        proof=_trusted_owner_sign(
            action="business.set_global_kill_switch",
            target_ref="global_kill_switch",
            details={"enabled": False, "reason": "resume"},
            clock=clk,
            nonce="nonce-global-clear-1",
        ),
    )
    h["op_store"].stop_session_idempotent("sess-1", stop_id="stop-1", reason="session halt")
    h["runtime_registry"].mark_stopped("sess-1")
    with pytest.raises(SessionStoppedError):
        await dispatcher.dispatch_action(out_tpl["outbox_id"], lambda _r: {"sent": True})

    # Tier 1 read action remains non-external
    assert (
        policy.evaluate(
            PolicyActionRequest(
                session_id="sess-1",
                action_type="read_prospect_memory",
                target_key="p1",
            )
        ).tier
        == TIER_ACT
    )


def test_acceptance_g_owner_price_rule_versioning_and_secret_hygiene(tmp_path: Path) -> None:
    clk = MutableClock()
    cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="test/model",
        daily_budget_usd=5.0,
        week2_harness_path=Path(r"C:\Users\admin\Desktop\verified-delivery-harness"),
        relay_url="https://relay.example.invalid",
    )
    auth = OwnerAuthenticator(
        owner_signing_secret=OWNER_TEST_SECRET,
        now_epoch_fn=clk.epoch,
    )
    runtime = create_operator_runtime(config=cfg, owner_authenticator=auth)
    assert runtime.business_config is not None
    assert runtime.approval_manager is not None
    assert runtime.policy_engine is not None
    assert runtime.memory_store is not None

    # Wire MutableClock into the Phase 5 managers for deterministic test timestamps
    runtime.business_config._now_fn = clk.utc_now
    runtime.approval_manager._now_fn = clk.utc_now
    runtime.policy_engine._now_fn = clk.utc_now

    # OwnerAuthenticator & OperatorRuntime MUST NEVER expose raw signing secrets publicly!
    assert not hasattr(OwnerAuthenticator, "secret_values")
    assert not hasattr(auth, "secret_values")
    assert OWNER_TEST_SECRET not in runtime.secret_provider()

    # Intentional log/trace/DB attempts embedding owner secret are redacted by the one-way scrubber
    runtime.logger.info("diagnostic message %s", OWNER_TEST_SECRET)
    runtime.tracer.record(
        run_id="sess-gov",
        trigger="audit",
        agent="policy_engine",
        context_summary=f"leak-check {OWNER_TEST_SECRET}",
        action="noop",
        reason=OWNER_TEST_SECRET,
    )

    runtime.store.create_session_idempotent(
        "sess-gov",
        idempotency_key="start-gov",
        request_payload={"session_id": "sess-gov"},
        metadata={"note": f"secret-echo-{OWNER_TEST_SECRET}"},
    )
    bundle_v1 = runtime.business_config.get_active_bundle()
    p1_before = bundle_v1.get_product("verified-delivery-harness")
    assert p1_before.version == "1.0.0"
    assert p1_before.pricing.approval_status == "pending_owner_confirmation"

    # RegistryBundle mappings and attributes are genuinely immutable
    with pytest.raises(TypeError):
        bundle_v1.products["verified-delivery-harness"] = p1_before  # type: ignore[index]
    with pytest.raises(TypeError):
        bundle_v1.agents["lead-agent"] = bundle_v1.get_agent("lead-agent")  # type: ignore[index]
    with pytest.raises(TypeError):
        bundle_v1.version_info.product_versions["verified-delivery-harness"] = "9.9.9"  # type: ignore[index]
    with pytest.raises(AttributeError):
        bundle_v1.owner = bundle_v1.owner  # type: ignore[misc]

    # Register & approve a template AND stage an approval pinned to v1.0.0 BEFORE owner updates pricing
    tpl_v1 = runtime.approval_manager.register_template(
        session_id="sess-gov",
        template_id="tpl-gov",
        template_version="1.0.0",
        subject_template="v1 subject",
        body_template="v1 body",
        product_id="verified-delivery-harness",
        requested_by="outreach-agent",
    )
    runtime.approval_manager.approve_template(
        tpl_v1["template_record_id"],
        proof=_trusted_owner_sign(
            action="template.approve",
            target_ref=tpl_v1["template_record_id"],
            details={
                "template_record_id": tpl_v1["template_record_id"],
                "template_id": "tpl-gov",
                "template_version": "1.0.0",
                "content_sha256": tpl_v1["content_sha256"],
                "bundle_hash": tpl_v1["bundle_hash"],
                "decision": "approve",
            },
            clock=clk,
            nonce="nonce-tpl-gov-1",
        ),
        session_id="sess-gov",
    )
    old_apr = runtime.approval_manager.request_approval(
        session_id="sess-gov",
        action_type="book_call",
        target_key="co:p1",
        prospect_id="p1",
        company_id="co",
        product_id="verified-delivery-harness",
        payload={"target_key": "co:p1", "prospect_id": "p1", "company_id": "co", "product_id": "verified-delivery-harness"},
        requested_by="conversation-agent",
        request_reason="pre-update booking",
    )
    runtime.approval_manager.approve_approval(
        old_apr["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.approve",
            target_ref=old_apr["approval_id"],
            details={"approval_id": old_apr["approval_id"], "action_hash": old_apr["action_hash"], "bundle_hash": old_apr["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-pre-update-1",
        ),
    )

    # Owner updates product pricing with HMAC proof -> bumps version to 1.0.1 and supersedes old approval
    pricing_details = {
        "product_id": "verified-delivery-harness",
        "approval_status": "approved",
        "approved_price_usd": 250.0,
        "pilot_price_usd": 1200.0,
        "discount_policy": "Standard unit $250/change; discounts require Tier-3 approval.",
        "status": None,
        "new_version": None,
        "base_bundle_hash": bundle_v1.version_info.bundle_hash,
    }
    bundle_v2 = runtime.business_config.update_product_pricing(
        "verified-delivery-harness",
        proof=_trusted_owner_sign(
            action="business.update_pricing",
            target_ref="verified-delivery-harness",
            details=pricing_details,
            clock=clk,
            nonce="nonce-price-update-1",
        ),
        approval_status="approved",
        approved_price_usd=250.0,
        pilot_price_usd=1200.0,
        discount_policy="Standard unit $250/change; discounts require Tier-3 approval.",
        change_note="Owner approved commercial pricing v1.0.1",
        session_id="sess-gov",
    )
    p1_v2 = bundle_v2.get_product("verified-delivery-harness")
    assert p1_v2.version == "1.0.1"
    assert p1_v2.can_quote_price() is True
    assert p1_v2.pricing.approved_price_usd == 250.0

    # Prior approval AND prior template pinned to v1.0.0 are now automatically superseded!
    refreshed_old_apr = runtime.approval_manager.get_approval(old_apr["approval_id"])
    assert refreshed_old_apr is not None
    assert refreshed_old_apr["status"] == "superseded"
    refreshed_tpl = runtime.approval_manager.get_template_record(tpl_v1["template_record_id"])
    assert refreshed_tpl is not None
    assert refreshed_tpl["status"] == "superseded"

    # Standard catalog price (250.0) now passes Tier 2 quote_price, while custom discount still waits Tier 3
    dec_catalog = runtime.policy_engine.evaluate(
        PolicyActionRequest(
            session_id="sess-gov",
            action_type="quote_price",
            target_key="co:p1",
            prospect_id="p1",
            company_id="co",
            product_id="verified-delivery-harness",
            quoted_price_usd=250.0,
        )
    )
    assert dec_catalog.tier == TIER_ACT_AND_NOTIFY and dec_catalog.allowed is True

    dec_custom_lower = runtime.policy_engine.evaluate(
        PolicyActionRequest(
            session_id="sess-gov",
            action_type="quote_price",
            target_key="co:p1",
            prospect_id="p1",
            company_id="co",
            product_id="verified-delivery-harness",
            quoted_price_usd=199.0,
            approval_id=old_apr["approval_id"],
        )
    )
    assert dec_custom_lower.allowed is False

    # Owner updates authority limits -> bumps owner version 1.0.0 -> 1.0.1
    new_limits = bundle_v2.owner.authority_limits.model_copy(update={"max_autonomous_spend_usd": 4.0})
    rule_details = {
        "rules": None,
        "authority_limits": new_limits.model_dump(mode="json"),
        "new_version": None,
        "base_bundle_hash": bundle_v2.version_info.bundle_hash,
    }
    bundle_v3 = runtime.business_config.update_owner_rules(
        proof=_trusted_owner_sign(
            action="business.update_rules",
            target_ref=bundle_v2.owner.owner_id,
            details=rule_details,
            clock=clk,
            nonce="nonce-owner-rule-1",
        ),
        authority_limits=new_limits,
        change_note="Lowered daily autonomous limit to 4.0 USD",
        session_id="sess-gov",
    )
    assert bundle_v3.owner.lineage.version == "1.0.1"
    assert bundle_v3.owner.authority_limits.max_autonomous_spend_usd == 4.0

    # Audit history & overlays preserved cleanly
    overlays = runtime.business_config.list_overlay_history()
    assert len(overlays) == 2
    assert overlays[0]["status"] == "superseded"
    assert overlays[0]["superseded_by"] == overlays[1]["overlay_id"]
    assert overlays[1]["status"] == "active"
    assert len(runtime.memory_store.list_business_memory_history()) == 2
    ledger_events = [e["event_type"] for e in runtime.memory_store.list_event_ledger("sess-gov")]
    assert "business.pricing_updated" in ledger_events
    assert "business.owner_rules_updated" in ledger_events

    # Phase 3 YAML baseline on disk remains completely untouched (pending_owner_confirmation)!
    disk_bundle = RegistryLoader().load()
    assert disk_bundle.get_product("verified-delivery-harness").version == "1.0.0"
    assert disk_bundle.get_product("verified-delivery-harness").pricing.approval_status == "pending_owner_confirmation"

    # Restarting BusinessConfigManager from disk SQLite restores v1.0.1 active pricing/rules!
    restarted_biz = BusinessConfigManager(
        memory_store=OperatorMemoryStore(cfg.data_dir / "operator.sqlite3"),
        registry_loader=RegistryLoader(),
        authenticator=auth,
        now_fn=clk.utc_now,
    )
    restored = restarted_biz.get_active_bundle()
    assert restored.version_info.bundle_hash == bundle_v3.version_info.bundle_hash
    assert restored.get_product("verified-delivery-harness").pricing.approved_price_usd == 250.0

    # Verify SQLite triggers block deletion of audit tables & signing secret never touches DB/logs/traces
    db_file = cfg.data_dir / "operator.sqlite3"
    with sqlite3.connect(db_file) as conn:
        with pytest.raises(sqlite3.DatabaseError, match="cannot be deleted"):
            conn.execute("DELETE FROM owner_approvals")
        with pytest.raises(sqlite3.DatabaseError, match="cannot be deleted"):
            conn.execute("DELETE FROM owner_auth_nonces")
        with pytest.raises(sqlite3.DatabaseError, match="cannot be deleted"):
            conn.execute("DELETE FROM business_overlays")
        dump_text = "\n".join(str(row) for row in conn.iterdump())
    assert OWNER_TEST_SECRET not in dump_text
    if (cfg.log_dir / "operator.jsonl").exists():
        assert OWNER_TEST_SECRET not in (cfg.log_dir / "operator.jsonl").read_text(encoding="utf-8")
    if (cfg.trace_dir / "operator.jsonl").exists():
        assert OWNER_TEST_SECRET not in (cfg.trace_dir / "operator.jsonl").read_text(encoding="utf-8")


DELEGATE_TEST_SECRET = "delegate-signing-secret-phase5-verified-key-02"


@pytest.mark.anyio
async def test_crash_between_outbox_completion_and_approval_consumption(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    approvals: ApprovalManager = h["approvals"]
    mem: OperatorMemoryStore = h["memory_store"]

    payload = {
        "target_key": "nova:pilot-1",
        "prospect_id": "elena",
        "company_id": "nova",
        "product_id": "verified-delivery-harness",
    }
    apr = approvals.request_approval(
        session_id="sess-1",
        action_type="delivery_submit_order",
        target_key="nova:pilot-1",
        prospect_id="elena",
        company_id="nova",
        product_id="verified-delivery-harness",
        payload=payload,
        requested_by="pilot-delivery-agent",
        request_reason="pilot order",
    )
    approvals.approve_approval(
        apr["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.approve",
            target_ref=apr["approval_id"],
            details={"approval_id": apr["approval_id"], "action_hash": apr["action_hash"], "bundle_hash": apr["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-post-complete-crash-1",
        ),
    )

    out = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-post-complete-crash",
        action_type="delivery_submit_order",
        payload={**payload, "approval_id": apr["approval_id"]},
    )
    executions = 0

    async def _exec(_row: dict[str, Any]) -> dict[str, Any]:
        nonlocal executions
        executions += 1
        return {"order_id": "ord-nova-1"}

    # Simulate crash AFTER outbox_actions commits 'completed' BEFORE post_dispatch_hook runs consume_for_outbox
    pre_only_dispatcher = OutboxDispatcher(
        memory_store=mem,
        operator_store=h["op_store"],
        runtime_registry=h["runtime_registry"],
        pre_dispatch_guard=h["policy"].make_pre_dispatch_guard(),
        post_dispatch_hook=None,  # crash before consumption!
    )
    res = await pre_only_dispatcher.dispatch_action(out["outbox_id"], _exec)
    assert res["status"] == "completed"
    assert executions == 1

    mid_apr = approvals.get_approval(apr["approval_id"])
    assert mid_apr is not None
    assert mid_apr["status"] == "reserved"

    # Retroactive rejection/revocation of completed outbox's reserved approval is blocked
    with pytest.raises(ApprovalConflictError, match="completed outbox"):
        approvals.reject_approval(
            apr["approval_id"],
            proof=_trusted_owner_sign(
                action="approval.reject",
                target_ref=apr["approval_id"],
                details={"approval_id": apr["approval_id"], "action_hash": apr["action_hash"], "decision": "reject"},
                clock=clk,
                nonce="nonce-retro-reject-1",
            ),
        )

    # Single-tx restart reconciliation promotes 'reserved' -> 'consumed' without re-executing!
    rec = approvals.reconcile_after_restart("sess-1")
    assert len(rec["reconciled_consumed_approvals"]) == 1
    assert rec["reconciled_consumed_approvals"][0]["approval_id"] == apr["approval_id"]
    assert rec["reconciled_consumed_approvals"][0]["status"] == "consumed"
    assert executions == 1

    # Re-dispatching original outbox skips safely; replaying approval on new outbox fails closed
    dup = await h["dispatcher"].dispatch_action(out["outbox_id"], _exec)
    assert dup["skipped_duplicate"] is True
    assert executions == 1

    out_replay = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-post-crash-replay",
        action_type="delivery_submit_order",
        payload={**payload, "approval_id": apr["approval_id"]},
    )
    with pytest.raises(PolicyBlockedError, match="consumed"):
        await h["dispatcher"].dispatch_action(out_replay["outbox_id"], _exec)
    assert executions == 1


@pytest.mark.anyio
async def test_delegate_spend_derived_from_payload_and_authority_limits(tmp_path: Path) -> None:
    clk = MutableClock()
    db_path = tmp_path / "delegate.sqlite3"
    op_store = OperatorStore(db_path)
    op_store.create_session_idempotent("sess-del", idempotency_key="start-del", request_payload={"session_id": "sess-del"})
    mem = OperatorMemoryStore(db_path)
    loader = RegistryLoader()
    # Identical owner and delegate secrets MUST fail closed
    bad_auth = OwnerAuthenticator(
        owner_signing_secret=OWNER_TEST_SECRET,
        delegate_signing_secret=OWNER_TEST_SECRET,
        now_epoch_fn=clk.epoch,
    )
    base_owner = loader.load().owner.model_copy(
        update={"stand_in": StandIn(delegate_id="backup-owner", max_spend_usd=500.0)}
    )
    with pytest.raises(OwnerAuthConfigError, match="distinct"):
        bad_auth.verify_proof(
            _trusted_owner_sign(
                principal_id="backup-owner",
                action="approval.approve",
                target_ref="apr-x",
                details={"x": 1},
                clock=clk,
                nonce="nonce-same-secret",
            ),
            owner=base_owner,
            expected_action="approval.approve",
            expected_target_ref="apr-x",
            expected_details={"x": 1},
        )

    # Configure distinct delegate secret with a stand_in max_spend_usd=500 overlay
    auth = OwnerAuthenticator(
        owner_signing_secret=OWNER_TEST_SECRET,
        delegate_signing_secret=DELEGATE_TEST_SECRET,
        now_epoch_fn=clk.epoch,
    )
    # Build BusinessConfigManager over custom loader with stand_in enabled on owner.yaml copy
    reg_dir = tmp_path / "registries"
    sch_dir = tmp_path / "schemas"
    import shutil
    repo_root = Path(__file__).resolve().parent.parent
    shutil.copytree(repo_root / "registries", reg_dir)
    shutil.copytree(repo_root / "schemas", sch_dir)
    import yaml
    owner_yaml = reg_dir / "owner.yaml"
    odata = yaml.safe_load(owner_yaml.read_text(encoding="utf-8"))
    odata["stand_in"] = {"delegate_id": "backup-owner", "max_spend_usd": 500.0}
    owner_yaml.write_text(yaml.safe_dump(odata, sort_keys=False), encoding="utf-8")

    custom_loader = RegistryLoader(registries_dir=reg_dir, schemas_dir=sch_dir)
    biz = BusinessConfigManager(memory_store=mem, registry_loader=custom_loader, authenticator=auth, now_fn=clk.utc_now)
    approvals = ApprovalManager(memory_store=mem, business_config=biz, authenticator=auth, now_fn=clk.utc_now)

    # 1. Delegate cannot approve unbounded monetary action (no spend in payload & pilot_price_usd=None)
    apr_unbounded = approvals.request_approval(
        session_id="sess-del",
        action_type="delivery_submit_order",
        target_key="acme:p1",
        prospect_id="p1",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"target_key": "acme:p1", "prospect_id": "p1", "company_id": "acme", "product_id": "verified-delivery-harness"},
        requested_by="pilot-delivery-agent",
        request_reason="unbounded order",
    )
    with pytest.raises(OwnerAuthenticationError, match="bounded spend"):
        approvals.approve_approval(
            apr_unbounded["approval_id"],
            proof=_trusted_owner_sign(
                secret=DELEGATE_TEST_SECRET,
                principal_id="backup-owner",
                action="approval.approve",
                target_ref=apr_unbounded["approval_id"],
                details={"approval_id": apr_unbounded["approval_id"], "action_hash": apr_unbounded["action_hash"], "bundle_hash": apr_unbounded["bundle_hash"], "decision": "approve"},
                clock=clk,
                nonce="nonce-del-unbounded",
            ),
        )

    # 2. Delegate CANNOT approve pilot order whose stored payload spend exceeds 500.0 USD
    apr_over = approvals.request_approval(
        session_id="sess-del",
        action_type="delivery_submit_order",
        target_key="acme:p2",
        prospect_id="p2",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"target_key": "acme:p2", "prospect_id": "p2", "company_id": "acme", "product_id": "verified-delivery-harness", "pilot_fee_usd": 750.0},
        requested_by="pilot-delivery-agent",
        request_reason="high fee order",
    )
    with pytest.raises(OwnerAuthenticationError, match="exceeds stand-in delegate limit"):
        approvals.approve_approval(
            apr_over["approval_id"],
            proof=_trusted_owner_sign(
                secret=DELEGATE_TEST_SECRET,
                principal_id="backup-owner",
                action="approval.approve",
                target_ref=apr_over["approval_id"],
                details={"approval_id": apr_over["approval_id"], "action_hash": apr_over["action_hash"], "bundle_hash": apr_over["bundle_hash"], "decision": "approve"},
                clock=clk,
                nonce="nonce-del-over-cap",
            ),
        )

    # 3. Delegate CAN approve order with stored payload spend <= 500.0 USD, but CANNOT alter pricing/rules
    apr_ok = approvals.request_approval(
        session_id="sess-del",
        action_type="delivery_submit_order",
        target_key="acme:p3",
        prospect_id="p3",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"target_key": "acme:p3", "prospect_id": "p3", "company_id": "acme", "product_id": "verified-delivery-harness", "pilot_fee_usd": 450.0},
        requested_by="pilot-delivery-agent",
        request_reason="within cap",
    )
    approved_del = approvals.approve_approval(
        apr_ok["approval_id"],
        proof=_trusted_owner_sign(
            secret=DELEGATE_TEST_SECRET,
            principal_id="backup-owner",
            action="approval.approve",
            target_ref=apr_ok["approval_id"],
            details={"approval_id": apr_ok["approval_id"], "action_hash": apr_ok["action_hash"], "bundle_hash": apr_ok["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-del-ok-cap",
        ),
    )
    assert approved_del["status"] == "approved"
    assert approved_del["decided_by"] == "backup-owner"

    b_curr = biz.get_active_bundle()
    with pytest.raises(OwnerAuthenticationError, match="not authorized"):
        biz.update_product_pricing(
            "verified-delivery-harness",
            proof=_trusted_owner_sign(
                secret=DELEGATE_TEST_SECRET,
                principal_id="backup-owner",
                action="business.update_pricing",
                target_ref="verified-delivery-harness",
                details={
                    "product_id": "verified-delivery-harness",
                    "approval_status": "approved",
                    "approved_price_usd": 100.0,
                    "pilot_price_usd": 400.0,
                    "discount_policy": None,
                    "status": None,
                    "new_version": None,
                    "base_bundle_hash": b_curr.version_info.bundle_hash,
                },
                clock=clk,
                nonce="nonce-del-no-pricing",
            ),
            approval_status="approved",
            approved_price_usd=100.0,
            pilot_price_usd=400.0,
            change_note="delegate attempt",
        )


def test_cross_session_opt_out_and_concurrent_overlay_updates(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    mem: OperatorMemoryStore = h["memory_store"]
    policy: PolicyEngine = h["policy"]
    biz: BusinessConfigManager = h["business_config"]

    h["op_store"].create_session_idempotent(
        "sess-2",
        idempotency_key="start-sess-2",
        request_payload={"session_id": "sess-2"},
    )

    # In sess-1, p1 ("Maya@Harbor.example", company "harbor") opts out at contact scope
    mem.record_opt_out(
        session_id="sess-1",
        company_id="harbor",
        prospect_id="p1",
        recipient_handle="Maya@Harbor.example",
        channel="email",
        reason="do not contact",
        source="conversation-agent",
        opt_out_scope="contact",
    )
    # In sess-2, a different prospect reusing local prospect_id="p1" at company "cedar" is NOT blocked!
    dec_unrelated_p1 = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-2",
            action_type="send_faq_reply",
            target_key="cedar:p1",
            prospect_id="p1",
            company_id="cedar",
            recipient_handle="john@cedar.example",
            channel="email",
            product_id="verified-delivery-harness",
        )
    )
    assert dec_unrelated_p1.allowed is True

    # Contact opt-out in sess-1 blocks MAYA@harbor.example in sess-2 under ANY prospect_id/channel
    dec_same_handle = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-2",
            action_type="send_faq_reply",
            target_key="harbor:maya-alias",
            prospect_id="prospect-999",
            company_id="other-co",
            recipient_handle="MAYA@harbor.example",
            channel="chat",
            product_id="verified-delivery-harness",
        )
    )
    assert dec_same_handle.tier == TIER_NEVER and dec_same_handle.code == "opted_out_contact"

    # Account-level opt-out in sess-1 for company "harbor" blocks other contacts at "harbor" in sess-2
    mem.record_opt_out(
        session_id="sess-1",
        company_id="harbor",
        prospect_id="exec-1",
        reason="account unsubscribe",
        source="conversation-agent",
        opt_out_scope="account",
    )
    dec_harbor_colleague = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-2",
            action_type="send_faq_reply",
            target_key="harbor:ops",
            prospect_id="ops-2",
            company_id="harbor",
            recipient_handle="ops@harbor.example",
            channel="email",
            product_id="verified-delivery-harness",
        )
    )
    assert dec_harbor_colleague.tier == TIER_NEVER and dec_harbor_colleague.code == "opted_out_account"

    # Concurrent update check: second writer signing against stale bundle_v1 hash MUST fail!
    bundle_v1 = biz.get_active_bundle()
    details_first = {
        "product_id": "verified-delivery-harness",
        "approval_status": "approved",
        "approved_price_usd": 300.0,
        "pilot_price_usd": 1500.0,
        "discount_policy": None,
        "status": None,
        "new_version": None,
        "base_bundle_hash": bundle_v1.version_info.bundle_hash,
    }
    biz.update_product_pricing(
        "verified-delivery-harness",
        proof=_trusted_owner_sign(
            action="business.update_pricing",
            target_ref="verified-delivery-harness",
            details=details_first,
            clock=clk,
            nonce="nonce-conc-1",
        ),
        approval_status="approved",
        approved_price_usd=300.0,
        pilot_price_usd=1500.0,
        change_note="first writer",
    )
    # Force stale snapshot read matching concurrency race: mock get_active_bundle to return bundle_v1
    original_get = biz.get_active_bundle
    biz.get_active_bundle = lambda: bundle_v1  # type: ignore[method-assign]
    try:
        with pytest.raises(ApprovalConflictError, match="Concurrent pricing update"):
            biz.update_product_pricing(
                "verified-delivery-harness",
                proof=_trusted_owner_sign(
                    action="business.update_pricing",
                    target_ref="verified-delivery-harness",
                    details={**details_first, "approved_price_usd": 999.0},
                    clock=clk,
                    nonce="nonce-conc-stale",
                ),
                approval_status="approved",
                approved_price_usd=999.0,
                pilot_price_usd=1500.0,
                change_note="stale second writer",
            )
    finally:
        biz.get_active_bundle = original_get  # type: ignore[method-assign]
    # First writer's price (300.0) remained intact!
    assert biz.get_active_bundle().get_product("verified-delivery-harness").pricing.approved_price_usd == 300.0


@pytest.mark.anyio
async def test_pre_execute_failure_and_cross_session_and_mark_completed(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    approvals: ApprovalManager = h["approvals"]
    mem: OperatorMemoryStore = h["memory_store"]
    dispatcher = h["dispatcher"]

    h["op_store"].create_session_idempotent(
        "sess-2",
        idempotency_key="start-sess-2",
        request_payload={"session_id": "sess-2"},
    )
    payload = {
        "target_key": "kestrel:p1",
        "prospect_id": "p1",
        "company_id": "kestrel",
        "product_id": "verified-delivery-harness",
    }
    apr = approvals.request_approval(
        session_id="sess-1",
        action_type="book_call",
        target_key="kestrel:p1",
        prospect_id="p1",
        company_id="kestrel",
        product_id="verified-delivery-harness",
        payload=payload,
        requested_by="conversation-agent",
        request_reason="call",
    )
    approvals.approve_approval(
        apr["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.approve",
            target_ref=apr["approval_id"],
            details={"approval_id": apr["approval_id"], "action_hash": apr["action_hash"], "bundle_hash": apr["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-pre-exec-1",
        ),
    )

    # Cross-session approval usage blocked
    assert (
        h["policy"].evaluate(
            PolicyActionRequest(
                session_id="sess-2",
                action_type="book_call",
                target_key="kestrel:p1",
                prospect_id="p1",
                company_id="kestrel",
                product_id="verified-delivery-harness",
                payload=payload,
                approval_id=apr["approval_id"],
            )
        ).code
        == "approval_invalid:ApprovalMismatchError"
    )

    # Simulate revocation occurring between pre_claim and pre_execute inside dispatch_action
    out_late = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-late-revoke",
        action_type="book_call",
        payload={**payload, "approval_id": apr["approval_id"]},
    )
    orig_guard = dispatcher.pre_dispatch_guard
    revoked_once = False

    def _race_guard(row: dict[str, Any], stage: str) -> None:
        nonlocal revoked_once
        assert orig_guard is not None
        orig_guard(row, stage)
        if stage == "pre_claim" and not revoked_once:
            revoked_once = True
            approvals.revoke_approval(
                apr["approval_id"],
                proof=_trusted_owner_sign(
                    action="approval.revoke",
                    target_ref=apr["approval_id"],
                    details={"approval_id": apr["approval_id"], "action_hash": apr["action_hash"], "decision": "revoke"},
                    clock=clk,
                    nonce="nonce-mid-race-revoke",
                ),
            )

    dispatcher.pre_dispatch_guard = _race_guard
    called = 0

    async def _exec(_r: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"ok": True}

    with pytest.raises(PolicyBlockedError, match="revoked"):
        await dispatcher.dispatch_action(out_late["outbox_id"], _exec)
    assert called == 0
    failed_row = mem.get_outbox_action(out_late["outbox_id"])
    assert failed_row is not None
    assert failed_row["status"] == "failed"  # Cleanly failed before executor, NOT stuck dispatching

    # Also test reconcile_outbox_action(decision="mark_completed") consumes reserved approval
    dispatcher.pre_dispatch_guard = orig_guard
    apr2 = approvals.request_approval(
        session_id="sess-1",
        action_type="book_call",
        target_key="kestrel:p2",
        prospect_id="p2",
        company_id="kestrel",
        product_id="verified-delivery-harness",
        payload={**payload, "target_key": "kestrel:p2", "prospect_id": "p2"},
        requested_by="conversation-agent",
        request_reason="call 2",
    )
    approvals.approve_approval(
        apr2["approval_id"],
        proof=_trusted_owner_sign(
            action="approval.approve",
            target_ref=apr2["approval_id"],
            details={"approval_id": apr2["approval_id"], "action_hash": apr2["action_hash"], "bundle_hash": apr2["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-mark-comp-1",
        ),
    )
    out2 = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-mark-comp-2",
        action_type="book_call",
        payload={**payload, "target_key": "kestrel:p2", "prospect_id": "p2", "approval_id": apr2["approval_id"]},
    )

    async def _cancel(_r: dict[str, Any]) -> dict[str, Any]:
        raise asyncio.CancelledError("killed after external side effect")

    with pytest.raises(asyncio.CancelledError):
        await dispatcher.dispatch_action(out2["outbox_id"], _cancel)
    approvals.reconcile_outbox_action(out2["outbox_id"], decision="mark_completed", result={"booked": True})
    apr2_done = approvals.get_approval(apr2["approval_id"])
    assert apr2_done is not None
    assert apr2_done["status"] == "consumed"


def test_deep_immutability_of_agent_policy_tiers_and_runtime_context() -> None:
    loader = RegistryLoader()
    bundle = loader.load()
    agent = bundle.get_agent("outreach-agent")
    with pytest.raises(TypeError):
        agent.policy_tiers["send_sandbox_email"] = "act"  # type: ignore[index]

    ctx = loader.build_agent_runtime_context("outreach-agent", product_id="verified-delivery-harness")
    with pytest.raises(TypeError):
        ctx.policy_tiers["send_sandbox_email"] = "act"  # type: ignore[index]
    with pytest.raises(TypeError):
        ctx.shared_facts["extra"] = "bad"  # type: ignore[index]
    with pytest.raises(TypeError):
        ctx.shared_facts["product.pricing"]["quotable"] = True  # type: ignore[index]
    with pytest.raises(TypeError):
        ctx.shared_facts["owner.rules"][0]["policy_tier"] = "act"  # type: ignore[index]

    # JSON serialization still works cleanly after deep freeze
    dumped = ctx.model_dump(mode="json")
    assert isinstance(dumped["shared_facts"], dict)
    assert dumped["shared_facts"]["product.pricing"]["quotable"] is False


def test_delegate_nested_alternate_conflicting_malformed_monetary_payloads(tmp_path: Path) -> None:
    import shutil
    import yaml

    clk = MutableClock()
    db_path = tmp_path / "delegate_nested.sqlite3"
    OperatorStore(db_path).create_session_idempotent(
        "sess-nested",
        idempotency_key="start-nested",
        request_payload={"session_id": "sess-nested"},
    )
    mem = OperatorMemoryStore(db_path)

    reg_dir = tmp_path / "registries"
    sch_dir = tmp_path / "schemas"
    repo_root = Path(__file__).resolve().parent.parent
    shutil.copytree(repo_root / "registries", reg_dir)
    shutil.copytree(repo_root / "schemas", sch_dir)
    owner_yaml = reg_dir / "owner.yaml"
    odata = yaml.safe_load(owner_yaml.read_text(encoding="utf-8"))
    odata["stand_in"] = {"delegate_id": "backup-owner", "max_spend_usd": 500.0}
    owner_yaml.write_text(yaml.safe_dump(odata, sort_keys=False), encoding="utf-8")

    auth = OwnerAuthenticator(
        owner_signing_secret=OWNER_TEST_SECRET,
        delegate_signing_secret=DELEGATE_TEST_SECRET,
        now_epoch_fn=clk.epoch,
    )
    loader = RegistryLoader(registries_dir=reg_dir, schemas_dir=sch_dir)
    biz = BusinessConfigManager(memory_store=mem, registry_loader=loader, authenticator=auth, now_fn=clk.utc_now)
    approvals = ApprovalManager(memory_store=mem, business_config=biz, authenticator=auth, now_fn=clk.utc_now)

    # Approve low catalog pilot price ($300 <= $500 delegate cap) to verify fallback NEVER overrides higher nested payload
    b1 = biz.get_active_bundle()
    biz.update_product_pricing(
        "verified-delivery-harness",
        proof=_trusted_owner_sign(
            action="business.update_pricing",
            target_ref="verified-delivery-harness",
            details={
                "product_id": "verified-delivery-harness",
                "approval_status": "approved",
                "approved_price_usd": 100.0,
                "pilot_price_usd": 300.0,
                "discount_policy": None,
                "status": None,
                "new_version": None,
                "base_bundle_hash": b1.version_info.bundle_hash,
            },
            clock=clk,
            nonce="nonce-cat-low-1",
        ),
        approval_status="approved",
        approved_price_usd=100.0,
        pilot_price_usd=300.0,
        change_note="catalog 300 pilot",
        session_id="sess-nested",
    )

    def _del_sign(apr: dict[str, Any], nonce: str) -> OwnerDecisionProof:
        return _trusted_owner_sign(
            secret=DELEGATE_TEST_SECRET,
            principal_id="backup-owner",
            action="approval.approve",
            target_ref=apr["approval_id"],
            details={"approval_id": apr["approval_id"], "action_hash": apr["action_hash"], "bundle_hash": apr["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce=nonce,
        )

    # 1. Nested alternate monetary key (`terms.fee_usd: 750.0`) must override $300 catalog fallback and fail > 500
    apr_nested = approvals.request_approval(
        session_id="sess-nested",
        action_type="delivery_submit_order",
        target_key="acme:nested",
        prospect_id="p1",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"terms": {"fee_usd": 750.0}},
        requested_by="pilot-delivery-agent",
        request_reason="nested fee",
    )
    with pytest.raises(OwnerAuthenticationError, match="exceeds stand-in delegate limit"):
        approvals.approve_approval(apr_nested["approval_id"], proof=_del_sign(apr_nested, "nonce-n1"))

    # 2. Conflicting monetary figures (`pilot_fee_usd: 200.0` vs `terms.total_usd: 800.0`) -> fail closed
    apr_conflict = approvals.request_approval(
        session_id="sess-nested",
        action_type="delivery_submit_order",
        target_key="acme:conf",
        prospect_id="p2",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"pilot_fee_usd": 200.0, "terms": {"total_usd": 800.0}},
        requested_by="pilot-delivery-agent",
        request_reason="conflicting totals",
    )
    with pytest.raises(OwnerAuthenticationError, match="Conflicting monetary values"):
        approvals.approve_approval(apr_conflict["approval_id"], proof=_del_sign(apr_conflict, "nonce-n2"))

    # 3. Unit price * quantity = 600.0 > 500 -> blocked; unit price without quantity -> ambiguous blocked
    apr_unit_qty = approvals.request_approval(
        session_id="sess-nested",
        action_type="delivery_submit_order",
        target_key="acme:uq",
        prospect_id="p3",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"unit_price_usd": 200.0, "quantity": 3},
        requested_by="pilot-delivery-agent",
        request_reason="unit x qty",
    )
    with pytest.raises(OwnerAuthenticationError, match="exceeds stand-in delegate limit"):
        approvals.approve_approval(apr_unit_qty["approval_id"], proof=_del_sign(apr_unit_qty, "nonce-n3"))

    apr_unit_only = approvals.request_approval(
        session_id="sess-nested",
        action_type="quote_custom_price",
        target_key="acme:uo",
        prospect_id="p4",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"unit_price_usd": 200.0},
        requested_by="outreach-agent",
        request_reason="unit only",
    )
    with pytest.raises(OwnerAuthenticationError, match="Ambiguous unit pricing"):
        approvals.approve_approval(apr_unit_only["approval_id"], proof=_del_sign(apr_unit_only, "nonce-n4"))

    # 4. Malformed / negative monetary values rejected strictly
    apr_neg = approvals.request_approval(
        session_id="sess-nested",
        action_type="quote_discount",
        target_key="acme:neg",
        prospect_id="p5",
        company_id="acme",
        product_id="verified-delivery-harness",
        payload={"terms": {"budget_usd": -50.0}},
        requested_by="outreach-agent",
        request_reason="negative fee",
    )
    with pytest.raises(ApprovalMismatchError, match="non-negative"):
        approvals.approve_approval(apr_neg["approval_id"], proof=_del_sign(apr_neg, "nonce-n5"))


def test_verify_cadence_evidence_corrupt_outbox_payload_fails_closed(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    clk: MutableClock = h["clock"]
    mem: OperatorMemoryStore = h["memory_store"]
    approvals: ApprovalManager = h["approvals"]
    policy: PolicyEngine = h["policy"]

    # Register & approve template cleanly
    tpl = approvals.register_template(
        session_id="sess-1",
        template_id="tpl-c",
        template_version="1.0.0",
        subject_template="Subj",
        body_template="Body",
        product_id="verified-delivery-harness",
        requested_by="outreach-agent",
    )
    approvals.approve_template(
        tpl["template_record_id"],
        proof=_trusted_owner_sign(
            action="template.approve",
            target_ref=tpl["template_record_id"],
            details={"template_record_id": tpl["template_record_id"], "template_id": "tpl-c", "template_version": "1.0.0", "content_sha256": tpl["content_sha256"], "bundle_hash": tpl["bundle_hash"], "decision": "approve"},
            clock=clk,
            nonce="nonce-corrupt-tpl-1",
        ),
    )

    out = mem.stage_outbox_action(
        session_id="sess-1",
        idempotency_key="exec-corrupt-1",
        action_type="send_approved_template_email",
        payload={"prospect_id": "p1", "recipient_handle": "p1@co.example"},
    )
    # Corrupt payload_json directly in SQLite to test fail-closed handling
    with sqlite3.connect(h["db_path"]) as conn:
        conn.execute(
            "UPDATE outbox_actions SET payload_json = '{corrupt-json' WHERE outbox_id = ?",
            (out["outbox_id"],),
        )

    dec = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-1",
            action_type="send_approved_template_email",
            target_key="co:p1",
            prospect_id="p1",
            recipient_handle="p1@co.example",
            product_id="verified-delivery-harness",
            template_id="tpl-c",
            template_version="1.0.0",
            subject_template="Subj",
            body_template="Body",
        )
    )
    assert dec.tier == TIER_NEVER
    assert dec.allowed is False
    assert dec.code == "cadence_evidence_incomplete"


def test_account_opt_out_company_lookup_survives_compaction(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    mem: OperatorMemoryStore = h["memory_store"]
    policy: PolicyEngine = h["policy"]

    h["op_store"].create_session_idempotent(
        "sess-2",
        idempotency_key="start-sess-2",
        request_payload={"session_id": "sess-2"},
    )

    # Record contact profile in sess-1, then compact scope so profile fact becomes 'superseded'
    mem.write_prospect_memory(
        session_id="sess-1",
        company_id="harbor",
        prospect_id="carol",
        fact_key="contact_profile",
        value={"recipient_handle": "Carol@Harbor.example"},
        source="research-agent",
    )
    mem.compact_scope(
        session_id="sess-1",
        scope="prospect",
        entity_key="carol",
        summary_text="compacted profile",
    )

    # Account-level opt-out for harbor triggered by another contact
    mem.record_opt_out(
        session_id="sess-1",
        company_id="harbor",
        prospect_id="exec-harbor",
        reason="company opt-out",
        source="conversation-agent",
        opt_out_scope="account",
    )

    # Cross-session send to Carol using ONLY recipient_handle (company_id omitted) MUST still match harbor -> Tier 4!
    dec = policy.evaluate(
        PolicyActionRequest(
            session_id="sess-2",
            action_type="send_faq_reply",
            target_key="carol-only-handle",
            prospect_id="external-carol",
            company_id=None,
            recipient_handle="carol@harbor.example",
            channel="chat",
            product_id="verified-delivery-harness",
        )
    )
    assert dec.tier == TIER_NEVER
    assert dec.allowed is False
    assert dec.code == "opted_out_account"
