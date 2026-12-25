"""Phase 7 Step 3 integration tests: Test-mode runtime wiring for Week2FactoryAdapter."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import sqlite3
from typing import Any
import uuid

import pytest

from operator_agent.agents_base import AgentOutputValidationError
from operator_agent.approvals import ApprovalManager
from operator_agent.config import OperatorConfig, load_config
from operator_agent.conversation_agent import CONVERSATION_AGENT_ID
from operator_agent.memory import OutboxReconciliationError
from operator_agent.owner_auth import (
    OwnerAuthenticator,
    OwnerDecisionProof,
    canonical_decision_digest,
    canonical_owner_decision_message,
)
from operator_agent.pilot_delivery import PILOT_DELIVERY_AGENT_ID
from operator_agent.policy import PolicyApprovalRequiredError, PolicyBlockedError
from operator_agent.server import create_operator_runtime
from operator_agent.week2_factory_adapter import (
    Week2FactoryAdapter,
    Week2FactoryConfigError,
    derive_pilot_order_keys,
)

OWNER_SIGNING_SECRET = "test-owner-signing-secret-phase7-w3"


def _get_real_week2_root() -> Path:
    root = load_config().week2_harness_path
    if not (root / "app" / "handlers.py").is_file():
        pytest.skip(f"Week 2 reference harness not present at {root}")
    return root


def _snapshot_file(path: Path) -> tuple[bool, int | None, int | None, str | None]:
    if not path.exists():
        return False, None, None, None
    st = path.stat()
    return True, st.st_size, st.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


def _sign_owner_proof(
    *,
    action: str,
    target_ref: str,
    details: dict[str, Any],
    epoch: int | None = None,
    principal_id: str = "owner-dev",
) -> OwnerDecisionProof:
    eff_epoch = int(epoch) if epoch is not None else int(datetime.now(timezone.utc).timestamp())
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


def _make_runtime(
    tmp_path: Path,
    *,
    env: str = "test",
    enable_week2_factory: bool = True,
    week2_db_path: Path | None = None,
    week2_harness_path: Path | None = None,
) -> Any:
    root = week2_harness_path or _get_real_week2_root()
    cfg = OperatorConfig(
        env=env,
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="offline/test-model",
        daily_budget_usd=5.0,
        week2_harness_path=root,
        relay_url="https://relay.example.invalid",
        enable_week2_factory=enable_week2_factory,
        week2_db_path=week2_db_path,
    )
    auth = OwnerAuthenticator(owner_signing_secret=OWNER_SIGNING_SECRET)
    return create_operator_runtime(
        config=cfg,
        owner_authenticator=auth,
    )


def _seed_session_and_booking(
    runtime: Any,
    *,
    session_id: str = "sess-p7-1",
    prospect_id: str = "p-omar",
    company_id: str = "harbor-systems",
    product_id: str = "verified-delivery-harness",
) -> None:
    runtime.store.create_session_idempotent(
        session_id,
        idempotency_key=f"start-{session_id}",
        request_payload={"session_id": session_id},
    )
    assert runtime.memory_store is not None
    runtime.memory_store.write_prospect_memory(
        session_id=session_id,
        company_id=company_id,
        prospect_id=prospect_id,
        fact_key="delivery_contact",
        value={
            "prospect_id": prospect_id,
            "name": "Omar Farooq",
            "email": f"{prospect_id}@{company_id}.example",
            "repo_url": f"https://github.example/{company_id}/service",
        },
        source=CONVERSATION_AGENT_ID,
    )
    runtime.memory_store.write_work_memory(
        session_id=session_id,
        work_key=f"booking:{company_id}:{prospect_id}",
        kind="booking",
        prospect_id=prospect_id,
        product_id=product_id,
        durable=True,
        source=CONVERSATION_AGENT_ID,
        value={
            "booking_id": f"book-{prospect_id}",
            "company_id": company_id,
            "prospect_id": prospect_id,
            "product_id": product_id,
            "status": "confirmed_booked",
            "verified": True,
            "qualified": True,
            "calendar_event_ref": "cal-evt-p7-1",
        },
    )


def _build_approved_submit_args(
    runtime: Any,
    *,
    session_id: str = "sess-p7-1",
    prospect_id: str = "p-omar",
    company_id: str = "harbor-systems",
    product_id: str = "verified-delivery-harness",
    approve: bool = True,
    factory_token: str = "opaque_w2_runtime_tok_4411",
) -> tuple[dict[str, Any], str, str]:
    order_id, idempotency_key = derive_pilot_order_keys(
        session_id=session_id,
        company_id=company_id,
        product_id=product_id,
        prospect_id=prospect_id,
    )
    target_key = f"{company_id}:{order_id}"
    vnow = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    payload = {
        "target_key": target_key,
        "order_id": order_id,
        "run_id": session_id,
        "kind": "new_product",
        "client_name": company_id,
        "request_text": "Verify isolated git worktree pytest verification gate in Python repo.",
        "world": {
            "repo_name": "harbor-ci",
            "target_stack": "Python",
            "factory_token": factory_token,
        },
        "virtual_now": vnow,
        "prospect_id": prospect_id,
        "company_id": company_id,
        "product_id": product_id,
        "claim_ids": ["isolated_git_and_pytest_gate"],
        "target_stack": "Python",
    }
    assert runtime.approval_manager is not None
    assert runtime.business_config is not None
    bundle = runtime.business_config.get_active_bundle()
    req_rec = runtime.approval_manager.request_approval(
        session_id=session_id,
        action_type="delivery_submit_order",
        target_key=target_key,
        prospect_id=prospect_id,
        company_id=company_id,
        product_id=product_id,
        payload=payload,
        requested_by=PILOT_DELIVERY_AGENT_ID,
        request_reason="Phase 7 pilot order approval",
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
        )
        runtime.approval_manager.approve_approval(aid, proof=proof)
    return {**payload, "approval_id": aid, "idempotency_key": idempotency_key}, aid, order_id


@pytest.mark.anyio
async def test_phase7_runtime_wiring_creates_adapter_enforces_approval_and_prevents_duplicates(
    tmp_path: Path,
) -> None:
    root = _get_real_week2_root()
    normal_w2_db = root / "data" / "orders.sqlite3"
    normal_before = _snapshot_file(normal_w2_db)

    rt = _make_runtime(tmp_path)
    assert isinstance(rt.factory_transport, Week2FactoryAdapter)
    assert rt.factory_transport.week2_db_path == (tmp_path / "data" / "week2_test_orders.sqlite3").resolve()
    assert rt.pilot_toolkit is not None
    assert rt.pilot_dispatcher is not None
    assert rt.pilot_toolkit.outbox_dispatcher is rt.outbox_dispatcher

    sid = "sess-p7-1"
    _seed_session_and_booking(rt, session_id=sid)

    # 1. Submission without Tier-3 approval fails closed; Week 2 DB is not even created
    unapproved_args, _, order_id = _build_approved_submit_args(rt, session_id=sid, approve=False)
    no_apr_args = {**unapproved_args}
    no_apr_args.pop("approval_id")
    with pytest.raises(PolicyApprovalRequiredError):
        await rt.pilot_dispatcher.execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=no_apr_args,
        )
    # Pending (unapproved) approval_id also fails closed
    with pytest.raises(PolicyBlockedError):
        await rt.pilot_dispatcher.execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=unapproved_args,
        )
    assert not rt.factory_transport.week2_db_path.exists()

    # 2. Approved pilot reaches real Week 2 once through authorized PolicyEngine + OutboxDispatcher
    approved_args, aid, order_id = _build_approved_submit_args(
        rt, session_id=sid, prospect_id="p-omar", approve=True
    )
    res = await rt.pilot_dispatcher.execute_tool_async(
        session_id=sid,
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=approved_args,
    )
    assert res.allowed is True
    assert res.output["accepted"] is True
    assert res.output["factory_state"] == "queued"
    assert res.output["delivery_completed"] is False
    assert res.output["executed_now"] is True
    assert res.output["approval_status"] == "consumed"

    with sqlite3.connect(rt.factory_transport.week2_db_path) as conn:
        rows = conn.execute("SELECT order_id, data_json FROM orders").fetchall()
        assert len(rows) == 1
        assert rows[0][0] == order_id
        assert "opaque_w2_runtime_tok_4411" not in rows[0][1]

    # 3. Restart runtime against SAME tmp_path DBs and retry same logical pilot
    rt_restarted = _make_runtime(tmp_path)
    replay = await rt_restarted.pilot_dispatcher.execute_tool_async(
        session_id=sid,
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=approved_args,
    )
    assert replay.output["executed_now"] is False
    assert replay.output["skipped_duplicate"] is True

    # Even with a brand-new idempotency_key for the same pilot/product, concurrent/duplicate guard blocks!
    other_apr_args, _, _ = _build_approved_submit_args(
        rt_restarted, session_id=sid, prospect_id="p-omar", approve=True
    )
    with pytest.raises(PolicyBlockedError, match="already exists|max_concurrent_pilots|consumed"):
        await rt_restarted.pilot_dispatcher.execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments={**other_apr_args, "idempotency_key": "pilot-new-key-should-block"},
        )

    # Order status poll works across restarted runtime against Week 2 SQLite
    st = await rt_restarted.pilot_dispatcher.execute_tool_async(
        session_id=sid,
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_order_status",
        arguments={"order_id": order_id},
    )
    assert st.output["state"] == "queued"
    assert st.output["delivery_completed"] is False

    with sqlite3.connect(rt.factory_transport.week2_db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1

    # Normal Week 2 repository DB untouched
    assert _snapshot_file(normal_w2_db) == normal_before


@pytest.mark.anyio
async def test_phase7_restart_recovery_reconciles_existing_week2_order_via_order_status(
    tmp_path: Path,
) -> None:
    rt1 = _make_runtime(tmp_path)
    sid = "sess-p7-recon"
    _seed_session_and_booking(rt1, session_id=sid)
    args, aid, order_id = _build_approved_submit_args(rt1, session_id=sid, approve=True)

    # Persist order in Week 2 DB, reserve approval, and simulate crash while outbox is 'dispatching'
    w2_res = rt1.factory_transport.submit_order(
        order_id=args["order_id"],
        run_id=args["run_id"],
        kind=args["kind"],
        client_name=args["client_name"],
        request_text=args["request_text"],
        world=args["world"],
        virtual_now=args["virtual_now"],
    )
    assert w2_res["accepted"] is True

    staged = rt1.memory_store.stage_outbox_action(
        session_id=sid,
        idempotency_key=args["idempotency_key"],
        action_type="delivery_submit_order",
        payload=args,
        source=PILOT_DELIVERY_AGENT_ID,
    )
    rt1.approval_manager.reserve_for_outbox(
        aid,
        session_id=sid,
        action_type="delivery_submit_order",
        target_key=args["target_key"],
        payload=args,
        outbox_id=staged["outbox_id"],
        execution_key=args["idempotency_key"],
        prospect_id=args["prospect_id"],
        company_id=args["company_id"],
        product_id=args["product_id"],
    )
    rt1.memory_store._claim_outbox_for_dispatch(
        staged["outbox_id"],
        source=PILOT_DELIVERY_AGENT_ID,
        now=args["virtual_now"],
    )

    # Restart runtime and attempt blind retry -> MUST fail closed without resubmitting!
    rt2 = _make_runtime(tmp_path)
    with pytest.raises((PolicyBlockedError, OutboxReconciliationError)):
        await rt2.pilot_dispatcher.execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=args,
        )
    with pytest.raises(OutboxReconciliationError):
        await rt2.pilot_toolkit.handle_delivery_submit_order(
            sid, PILOT_DELIVERY_AGENT_ID, args
        )

    # Simulate Week 2 progressing the existing order to live release before reconciliation
    with sqlite3.connect(rt2.factory_transport.week2_db_path) as conn:
        rec = json.loads(
            conn.execute("SELECT data_json FROM orders WHERE order_id = ?", (order_id,)).fetchone()[0]
        )
        rec["state"] = "live"
        rec["release"] = "1.0.0"
        conn.execute(
            "UPDATE orders SET data_json = ? WHERE order_id = ?",
            (json.dumps(rec), order_id),
        )

    # Reconcile safely via Week 2 order_status() -> marks completed, consumes approval, updates work_memory
    recon = await rt2.pilot_toolkit.reconcile_interrupted_orders(session_id=sid)
    assert len(recon) == 1
    assert recon[0]["outcome"] == "reconciled_existing_order"
    assert recon[0]["order_id"] == order_id
    assert recon[0]["factory_state"] == "live"
    assert recon[0]["release"] == "1.0.0"
    assert recon[0]["delivery_completed"] is True

    apr_after = rt2.approval_manager.get_approval(aid)
    assert apr_after is not None and apr_after["status"] == "consumed"

    # Replaying submit_order now returns completed outcome without duplicating Week 2 row
    replay = await rt2.pilot_dispatcher.execute_tool_async(
        session_id=sid,
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=args,
    )
    assert replay.output["executed_now"] is False
    assert replay.output["skipped_duplicate"] is True
    with sqlite3.connect(rt2.factory_transport.week2_db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1


@pytest.mark.anyio
async def test_phase7_optout_kill_switch_and_invalid_runtime_config_fail_closed(
    tmp_path: Path,
) -> None:
    root = _get_real_week2_root()

    # 1. Invalid / unsafe runtime configuration MUST fail closed
    with pytest.raises(ValueError, match="restricted to local/test mode"):
        _make_runtime(tmp_path / "prod_block", env="production", enable_week2_factory=True)

    with pytest.raises(Week2FactoryConfigError, match="isolated"):
        _make_runtime(
            tmp_path / "unsafe_db",
            env="test",
            enable_week2_factory=True,
            week2_db_path=root / "data" / "orders.sqlite3",
        )

    with pytest.raises(Week2FactoryConfigError, match="does not exist"):
        _make_runtime(
            tmp_path / "missing_root",
            env="test",
            enable_week2_factory=True,
            week2_harness_path=tmp_path / "no-such-week2",
        )

    # 2. Account opt-out & kill switches remain strictly enforced over wired runtime
    rt = _make_runtime(tmp_path / "guards")
    sid = "sess-p7-guards"
    _seed_session_and_booking(rt, session_id=sid)
    args, _, order_id = _build_approved_submit_args(rt, session_id=sid, approve=True)

    rt.memory_store.record_opt_out(
        session_id=sid,
        company_id="harbor-systems",
        prospect_id="p-omar",
        reason="Opt-out blocks even pre-approved Week 2 pilot submission",
        source=CONVERSATION_AGENT_ID,
        opt_out_scope="account",
    )
    with pytest.raises(PolicyBlockedError, match="opt-out"):
        await rt.pilot_dispatcher.execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=args,
        )
    assert not rt.factory_transport.week2_db_path.exists()

    # Global kill switch blocks both submission & order_status reconciliation/polling
    ks_proof = _sign_owner_proof(
        action="business.set_global_kill_switch",
        target_ref="global_kill_switch",
        details={"enabled": True, "reason": "Emergency Phase 7 halt"},
    )
    rt.business_config.set_global_kill_switch(
        enabled=True,
        reason="Emergency Phase 7 halt",
        proof=ks_proof,
    )
    with pytest.raises(PolicyBlockedError, match="kill switch"):
        await rt.pilot_dispatcher.execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_order_status",
            arguments={"order_id": order_id},
        )


@pytest.mark.anyio
async def test_phase7_verified_absence_order_not_found_recovery_through_pilot_dispatcher(
    tmp_path: Path,
) -> None:
    """Defect B: 'Order not found.' requeues safely so the exact same pilot recovers once."""
    rt1 = _make_runtime(tmp_path)
    sid = "sess-p7-notfound"
    _seed_session_and_booking(rt1, session_id=sid)
    args, aid, order_id = _build_approved_submit_args(rt1, session_id=sid, approve=True)

    # Crash AFTER staging + reserving approval + claiming 'dispatching', BEFORE Week 2 ever received the order
    staged = rt1.memory_store.stage_outbox_action(
        session_id=sid,
        idempotency_key=args["idempotency_key"],
        action_type="delivery_submit_order",
        payload=args,
        source=PILOT_DELIVERY_AGENT_ID,
    )
    rt1.approval_manager.reserve_for_outbox(
        aid,
        session_id=sid,
        action_type="delivery_submit_order",
        target_key=args["target_key"],
        payload=args,
        outbox_id=staged["outbox_id"],
        execution_key=args["idempotency_key"],
        prospect_id=args["prospect_id"],
        company_id=args["company_id"],
        product_id=args["product_id"],
    )
    rt1.memory_store._claim_outbox_for_dispatch(
        staged["outbox_id"],
        source=PILOT_DELIVERY_AGENT_ID,
        now=args["virtual_now"],
    )

    # Restarted runtime reconciles via real Week 2 order_status() -> exact "Order not found."
    rt2 = _make_runtime(tmp_path)
    recon = await rt2.pilot_toolkit.reconcile_interrupted_orders(session_id=sid)
    assert recon == [
        {
            "outbox_id": staged["outbox_id"],
            "order_id": order_id,
            "outcome": "requeued_verified_not_executed",
            "factory_state": "failed",
        }
    ]
    ob_pending = rt2.memory_store.get_outbox_action(staged["outbox_id"])
    assert ob_pending is not None and ob_pending["status"] == "pending"

    # Reserved approval binding MUST STILL reject tampered payload or different idempotency_key
    with pytest.raises(PolicyBlockedError, match="bound to outbox"):
        await rt2.pilot_dispatcher.execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments={**args, "idempotency_key": "different-idem-key"},
        )
    with pytest.raises(AgentOutputValidationError, match="Conflicting"):
        await rt2.pilot_dispatcher.execute_tool_async(
            session_id=sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments={**args, "request_text": "Tampered payload under same idempotency_key"},
        )

    # Normal authorized retry through pilot_dispatcher + PolicyEngine succeeds ONCE!
    res = await rt2.pilot_dispatcher.execute_tool_async(
        session_id=sid,
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=args,
    )
    assert res.allowed is True
    assert res.output["accepted"] is True
    assert res.output["order_id"] == order_id
    assert res.output["factory_state"] == "queued"
    assert res.output["executed_now"] is True
    assert res.output["approval_status"] == "consumed"

    # Replay after completion stays idempotent with zero second Week 2 order
    replay = await rt2.pilot_dispatcher.execute_tool_async(
        session_id=sid,
        agent_id=PILOT_DELIVERY_AGENT_ID,
        tool_name="delivery_submit_order",
        arguments=args,
    )
    assert replay.output["executed_now"] is False
    assert replay.output["skipped_duplicate"] is True

    with sqlite3.connect(rt2.factory_transport.week2_db_path) as conn:
        rows = conn.execute("SELECT order_id FROM orders").fetchall()
        assert rows == [(order_id,)]


class _StubOrderStatusTransport:
    def __init__(self, status_responses: list[Any]) -> None:
        self._responses = list(status_responses)
        self.status_calls: list[str] = []
        self.submit_calls: list[dict[str, Any]] = []

    def describe(self) -> dict[str, Any]:
        return {"contract_version": "1", "name": "stub", "version": "0.1.0"}

    def submit_order(self, **kwargs: Any) -> dict[str, Any]:
        self.submit_calls.append(dict(kwargs))
        return {"accepted": True, "product_id": kwargs["order_id"], "message": "ok"}

    def order_status(self, *, order_id: str) -> Any:
        self.status_calls.append(order_id)
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def deliver(self, **kwargs: Any) -> dict[str, Any]:
        return {"request_id": kwargs["request_id"], "status": "rejected", "summary": "none"}


def _stage_crashed_pilot_outbox(
    rt: Any,
    *,
    sid: str,
    args: dict[str, Any],
    aid: str,
) -> str:
    staged = rt.memory_store.stage_outbox_action(
        session_id=sid,
        idempotency_key=args["idempotency_key"],
        action_type="delivery_submit_order",
        payload=args,
        source=PILOT_DELIVERY_AGENT_ID,
    )
    rt.approval_manager.reserve_for_outbox(
        aid,
        session_id=sid,
        action_type="delivery_submit_order",
        target_key=args["target_key"],
        payload=args,
        outbox_id=staged["outbox_id"],
        execution_key=args["idempotency_key"],
        prospect_id=args["prospect_id"],
        company_id=args["company_id"],
        product_id=args["product_id"],
    )
    rt.memory_store._claim_outbox_for_dispatch(
        staged["outbox_id"],
        source=PILOT_DELIVERY_AGENT_ID,
        now=args["virtual_now"],
    )
    return str(staged["outbox_id"])


@pytest.mark.anyio
async def test_phase7_reconcile_strict_order_status_validation_and_kill_switch(
    tmp_path: Path,
) -> None:
    """Defect A + security: malformed/unknown/mismatched/failed order_status & kill switches."""
    # 1. Missing/empty state, unknown state, mismatched order_id, and uncertain transport failure
    #    MUST fail closed and leave outbox in 'needs_reconciliation' with zero submit_order calls.
    for idx, bad_reply in enumerate(
        [
            {"order_id": "placeholder"},  # missing state
            {"order_id": "placeholder", "state": "   "},  # empty state
            {"order_id": "placeholder", "state": "paused_weird"},  # unsupported state
            {"order_id": "other-order-999", "state": "live", "release": "1.0.0"},  # mismatched order_id
            RuntimeError("Transient order_status failure"),  # uncertain status response
        ]
    ):
        sub_dir = tmp_path / f"bad_{idx}"
        sid = f"sess-bad-{idx}"
        stub = _StubOrderStatusTransport([])
        cfg = OperatorConfig(
            env="test",
            log_level="INFO",
            data_dir=sub_dir / "data",
            log_dir=sub_dir / "logs",
            trace_dir=sub_dir / "traces",
            model_base_url="https://example.invalid/v1",
            model_id="offline/test-model",
            daily_budget_usd=5.0,
            week2_harness_path=sub_dir / "unused-w2",
            relay_url="https://relay.example.invalid",
        )
        rt = create_operator_runtime(
            config=cfg,
            owner_authenticator=OwnerAuthenticator(owner_signing_secret=OWNER_SIGNING_SECRET),
            factory_transport=stub,
        )
        _seed_session_and_booking(rt, session_id=sid)
        args, aid, order_id = _build_approved_submit_args(rt, session_id=sid, approve=True)
        if isinstance(bad_reply, dict) and bad_reply.get("order_id") == "placeholder":
            bad_reply = {**bad_reply, "order_id": order_id}
        stub._responses.append(bad_reply)
        ob_id = _stage_crashed_pilot_outbox(rt, sid=sid, args=args, aid=aid)

        with pytest.raises((AgentOutputValidationError, RuntimeError)):
            await rt.pilot_toolkit.reconcile_interrupted_orders(session_id=sid)

        ob_after = rt.memory_store.get_outbox_action(ob_id)
        assert ob_after is not None and ob_after["status"] == "needs_reconciliation"
        apr_after = rt.approval_manager.get_approval(aid)
        assert apr_after is not None and apr_after["status"] == "reserved"
        assert len(stub.submit_calls) == 0

    # 2. Confirmed Week 2 failed order (note != "Order not found.") marks outbox 'failed' (never completed)
    f_dir = tmp_path / "confirmed_fail"
    f_sid = "sess-confirmed-fail"
    f_stub = _StubOrderStatusTransport([])
    f_cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=f_dir / "data",
        log_dir=f_dir / "logs",
        trace_dir=f_dir / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="offline/test-model",
        daily_budget_usd=5.0,
        week2_harness_path=f_dir / "unused-w2",
        relay_url="https://relay.example.invalid",
    )
    f_rt = create_operator_runtime(
        config=f_cfg,
        owner_authenticator=OwnerAuthenticator(owner_signing_secret=OWNER_SIGNING_SECRET),
        factory_transport=f_stub,
    )
    _seed_session_and_booking(f_rt, session_id=f_sid)
    f_args, f_aid, f_oid = _build_approved_submit_args(f_rt, session_id=f_sid, approve=True)
    f_stub._responses.append(
        {"order_id": f_oid, "state": "failed", "stage": "Verification", "note": "Pytest gate failed."}
    )
    f_ob_id = _stage_crashed_pilot_outbox(f_rt, sid=f_sid, args=f_args, aid=f_aid)

    res_list = await f_rt.pilot_toolkit.reconcile_interrupted_orders(session_id=f_sid)
    assert len(res_list) == 1
    assert res_list[0]["outcome"] == "reconciled_failed_order"
    assert res_list[0]["delivery_completed"] is False

    f_ob = f_rt.memory_store.get_outbox_action(f_ob_id)
    assert f_ob is not None and f_ob["status"] == "failed"
    assert len(f_stub.submit_calls) == 0
    escs = f_rt.memory_store.list_work_memory(f_sid, kind="owner_escalation")
    assert len(escs) >= 1

    # Retrying after confirmed failure MUST fail closed and NEVER trigger submit_order
    with pytest.raises((PolicyBlockedError, OutboxReconciliationError)):
        await f_rt.pilot_dispatcher.execute_tool_async(
            session_id=f_sid,
            agent_id=PILOT_DELIVERY_AGENT_ID,
            tool_name="delivery_submit_order",
            arguments=f_args,
        )
    assert len(f_stub.submit_calls) == 0

    # 3. Active kill switch blocks direct reconcile_interrupted_orders before calling order_status
    ks_dir = tmp_path / "recon_ks"
    ks_sid = "sess-recon-ks"
    ks_stub = _StubOrderStatusTransport([{"order_id": "any", "state": "queued"}])
    ks_cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=ks_dir / "data",
        log_dir=ks_dir / "logs",
        trace_dir=ks_dir / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="offline/test-model",
        daily_budget_usd=5.0,
        week2_harness_path=ks_dir / "unused-w2",
        relay_url="https://relay.example.invalid",
    )
    ks_rt = create_operator_runtime(
        config=ks_cfg,
        owner_authenticator=OwnerAuthenticator(owner_signing_secret=OWNER_SIGNING_SECRET),
        factory_transport=ks_stub,
    )
    _seed_session_and_booking(ks_rt, session_id=ks_sid)
    ks_args, ks_aid, _ = _build_approved_submit_args(ks_rt, session_id=ks_sid, approve=True)
    _stage_crashed_pilot_outbox(ks_rt, sid=ks_sid, args=ks_args, aid=ks_aid)
    ks_rt.store.stop_session_idempotent(ks_sid, stop_id="stop-recon-1", reason="Kill switch active")

    with pytest.raises(PolicyBlockedError, match="kill switch"):
        await ks_rt.pilot_toolkit.reconcile_interrupted_orders(session_id=ks_sid)
    assert len(ks_stub.status_calls) == 0
    assert len(ks_stub.submit_calls) == 0
