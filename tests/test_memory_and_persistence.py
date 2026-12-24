"""Phase 4 persistence, three-scope memory, checkpoints, outbox, and restart-recovery tests."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sqlite3
from typing import Any

import pytest
import yaml

from operator_agent.memory import (
    MemoryConflictError,
    OperatorMemoryStore,
    OutboxDispatcher,
    OutboxReconciliationError,
    ProtectedMemoryError,
    TaskIncompleteError,
    UnsafeRetryError,
)
from operator_agent.registries import RegistryLoader
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.store import OperatorStore, SessionStoppedError


def _create_session(store: OperatorStore, session_id: str = "sess-p4") -> None:
    store.create_session_idempotent(
        session_id,
        idempotency_key=f"start-{session_id}",
        request_payload={"session_id": session_id},
    )


def test_three_memory_scopes_isolated_and_business_versioned(tmp_path: Path) -> None:
    db_path = tmp_path / "phase4.db"
    op_store = OperatorStore(db_path)
    assert set(op_store.inspect_schema().keys()) == {
        "idempotency_records",
        "inbox_events",
        "sessions",
        "world_action_audit",
    }
    _create_session(op_store, "sess-scopes")
    mem = OperatorMemoryStore(db_path)

    assert len(mem.inspect_phase4_tables()) == 7
    assert {
        "idempotency_records",
        "inbox_events",
        "sessions",
        "world_action_audit",
    } <= set(op_store.inspect_schema().keys())

    # 1. Prospect memory and Work memory stay independent scopes
    pm = mem.write_prospect_memory(
        session_id="sess-scopes",
        company_id="northstar-fintech",
        prospect_id="maya-chen",
        fact_key="fit_note",
        value={"stack": "Python/FastAPI", "fit": True},
        source="research-agent",
    )
    wm = mem.write_work_memory(
        session_id="sess-scopes",
        work_key="booking:northstar:p1",
        kind="booking",
        prospect_id="maya-chen",
        product_id="verified-delivery-harness",
        value={"status": "pending_owner_approval"},
        source="conversation-agent",
    )
    assert pm["entry_id"].startswith("pm-")
    assert wm["entry_id"].startswith("wm-")
    assert len(mem.list_prospect_memory("sess-scopes")) == 1
    assert len(mem.list_work_memory("sess-scopes")) == 1

    # 2. Business memory syncs versioned RegistryBundle and chains superseded_by on updates
    loader = RegistryLoader()
    b1 = loader.load()
    snap1 = mem.sync_business_memory(b1, session_id="sess-scopes")
    assert snap1["status"] == "active"
    assert snap1["bundle_hash"] == b1.version_info.bundle_hash

    # Simulate updated registry YAML in temp directory -> new active snapshot supersedes old one
    import shutil

    reg_dst = tmp_path / "registries"
    sch_dst = tmp_path / "schemas"
    repo_root = Path(__file__).resolve().parent.parent
    shutil.copytree(repo_root / "registries", reg_dst)
    shutil.copytree(repo_root / "schemas", sch_dst)
    p1_path = reg_dst / "products" / "verified-delivery-harness.yaml"
    p1_data = yaml.safe_load(p1_path.read_text(encoding="utf-8"))
    p1_data["version"] = "1.0.1"
    p1_path.write_text(yaml.safe_dump(p1_data, sort_keys=False), encoding="utf-8")

    b2 = RegistryLoader(registries_dir=reg_dst, schemas_dir=sch_dst).load()
    snap2 = mem.sync_business_memory(b2, session_id="sess-scopes")
    assert snap2["status"] == "active"
    assert snap2["bundle_hash"] == b2.version_info.bundle_hash
    active = mem.get_active_business_memory()
    assert active is not None and active["snapshot_id"] == snap2["snapshot_id"]
    history = mem.list_business_memory_history()
    assert len(history) == 2
    assert history[0]["status"] == "superseded"
    assert history[0]["superseded_by"] == snap2["snapshot_id"]


def test_replacement_forgetting_and_immutable_protection(tmp_path: Path) -> None:
    db_path = tmp_path / "forget.db"
    op_store = OperatorStore(db_path)
    _create_session(op_store, "sess-forget")
    mem = OperatorMemoryStore(db_path)

    note1 = mem.write_prospect_memory(
        session_id="sess-forget",
        company_id="harborline",
        prospect_id="omar",
        fact_key="stated_need",
        value={"summary": "initially asked about batch size"},
        source="conversation-agent",
    )
    note2 = mem.replace_memory(
        "prospect",
        note1["entry_id"],
        {"summary": "confirmed 20 tickets/month"},
        source="conversation-agent",
    )
    assert note2["version"] == 2
    active_notes = mem.list_prospect_memory("sess-forget", prospect_id="omar")
    assert [n["entry_id"] for n in active_notes] == [note2["entry_id"]]
    all_notes = mem.list_prospect_memory("sess-forget", prospect_id="omar", include_superseded=True)
    assert all_notes[0]["status"] == "superseded"
    assert all_notes[0]["superseded_by"] == note2["entry_id"]

    # Non-durable entry can be tombstoned while ledger keeps history
    mem.forget_memory("prospect", note2["entry_id"], reason="prospect_corrected", source="owner")
    assert mem.list_prospect_memory("sess-forget", prospect_id="omar") == []

    # Opt-out suppression and durable approval CANNOT be forgotten or deleted
    opt_out = mem.record_opt_out(
        session_id="sess-forget",
        company_id="harborline",
        prospect_id="maya",
        reason="leave me alone",
        source="conversation-agent",
    )
    approval = mem.write_work_memory(
        session_id="sess-forget",
        work_key="approval:apr-1",
        kind="approval",
        prospect_id="omar",
        value={"decision": "approved", "discount_pct": 0},
        source="owner-dev",
    )

    with pytest.raises(ProtectedMemoryError):
        mem.forget_memory("prospect", opt_out["entry_id"], reason="cleanup", source="admin")
    with pytest.raises(ProtectedMemoryError):
        mem.forget_memory("work", approval["entry_id"], reason="cleanup", source="admin")
    with pytest.raises(ProtectedMemoryError):
        mem.forget_memory("business", "any", reason="cleanup", source="admin")

    # SQLite triggers and restricted FKs protect event_ledger & opt-outs even against raw SQL
    with sqlite3.connect(db_path) as conn:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM event_ledger")
        with pytest.raises(sqlite3.DatabaseError, match="immutable"):
            conn.execute("UPDATE event_ledger SET event_type = 'tampered'")
        with pytest.raises(sqlite3.DatabaseError, match="opt-out suppression"):
            conn.execute("DELETE FROM prospect_memory WHERE is_opt_out = 1")

    assert mem.is_prospect_opted_out("sess-forget", "maya") is True
    assert len(mem.list_event_ledger("sess-forget")) >= 4


def test_compaction_preserves_opt_outs_approvals_bookings_and_commitments(tmp_path: Path) -> None:
    db_path = tmp_path / "compact.db"
    op_store = OperatorStore(db_path)
    _create_session(op_store, "sess-cmp")
    mem = OperatorMemoryStore(db_path)

    opt_out = mem.record_opt_out(
        session_id="sess-cmp",
        company_id="cedar",
        prospect_id="lead-1",
        reason="opted out on day 2",
        source="conversation-agent",
    )
    durable_commit = mem.write_prospect_memory(
        session_id="sess-cmp",
        company_id="cedar",
        prospect_id="lead-1",
        fact_key="commitment",
        value={"promised_followup": "none - suppressed"},
        source="conversation-agent",
        durable=True,
    )
    chatter1 = mem.write_prospect_memory(
        session_id="sess-cmp",
        company_id="cedar",
        prospect_id="lead-1",
        fact_key="reply_chatter",
        value={"msg": "thanks for reaching out"},
        source="conversation-agent",
    )
    chatter2 = mem.write_prospect_memory(
        session_id="sess-cmp",
        company_id="cedar",
        prospect_id="lead-1",
        fact_key="reply_chatter",
        value={"msg": "circling back next week"},
        source="conversation-agent",
    )

    cmp_prospect = mem.compact_scope(
        session_id="sess-cmp",
        scope="prospect",
        entity_key="lead-1",
        summary_text="2 chatter entries compacted; opt-out preserved.",
    )
    assert set(cmp_prospect["compacted_entry_ids"]) == {chatter1["entry_id"], chatter2["entry_id"]}
    assert set(cmp_prospect["preserved_entry_ids"]) == {opt_out["entry_id"], durable_commit["entry_id"]}
    assert mem.is_prospect_opted_out("sess-cmp", "lead-1") is True

    # Work compaction keeps approvals, bookings, pilot orders, and durable commitments
    approval = mem.write_work_memory(
        session_id="sess-cmp",
        work_key="acct:cedar",
        kind="approval",
        value={"approval_id": "apr-22", "approved": True},
        source="owner-dev",
    )
    booking = mem.write_work_memory(
        session_id="sess-cmp",
        work_key="acct:cedar",
        kind="booking",
        value={"booking_id": "bk-22", "status": "confirmed_booked"},
        source="conversation-agent",
    )
    pilot = mem.write_work_memory(
        session_id="sess-cmp",
        work_key="acct:cedar",
        kind="pilot_order",
        value={"order_id": "ord-22", "status": "submitted"},
        source="pilot-delivery-agent",
    )
    stale_note = mem.write_work_memory(
        session_id="sess-cmp",
        work_key="acct:cedar",
        kind="note",
        value={"draft": "scratch thought"},
        source="lead-agent",
        durable=False,
    )
    cmp_work = mem.compact_scope(
        session_id="sess-cmp",
        scope="work",
        entity_key="acct:cedar",
        summary_text="Compacted scratch note; kept approval, booking, and pilot.",
    )
    assert cmp_work["compacted_entry_ids"] == [stale_note["entry_id"]]
    assert set(cmp_work["preserved_entry_ids"]) == {
        approval["entry_id"],
        booking["entry_id"],
        pilot["entry_id"],
    }


@pytest.mark.anyio
async def test_restart_recovery_resumes_pending_work_without_repeating_completed_action(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "restart.db"
    op_store1 = OperatorStore(db_path)
    _create_session(op_store1, "sess-res")
    mem1 = OperatorMemoryStore(db_path)
    reg1 = RuntimeStateRegistry()
    reg1.register("sess-res", world_mcp_url="https://world.example.test/mcp", world_bearer_token="tok-res")
    dispatcher1 = OutboxDispatcher(memory_store=mem1, operator_store=op_store1, runtime_registry=reg1)

    task = mem1.create_task_with_outbox(
        task_id="task-pilot-1",
        session_id="sess-res",
        task_type="outreach_and_booking",
        target_key="northstar",
        current_step="step_1_prepare",
        state={"prospect": "maya"},
        outbox_items=[
            {"outbox_id": "out-1", "idempotency_key": "req-email-1", "action_type": "send_email", "payload": {"to": "maya"}},
            {"outbox_id": "out-2", "idempotency_key": "req-book-1", "action_type": "book_call", "payload": {"slot": "10:00"}},
        ],
    )
    assert task["status"] == "in_progress"

    # Conflicting payload under reused idempotency_key rejected atomically
    with pytest.raises(MemoryConflictError):
        mem1.stage_outbox_action(
            session_id="sess-res",
            idempotency_key="req-email-1",
            action_type="send_email",
            payload={"to": "tampered"},
        )

    executed_calls: list[str] = []

    async def external_executor(action: dict[str, Any]) -> dict[str, Any]:
        executed_calls.append(action["outbox_id"])
        return {"sent": action["outbox_id"]}

    # Execute ONLY action #1 before simulated server crash
    res1 = await dispatcher1.dispatch_action("out-1", external_executor, step_name="step_email_sent")
    assert res1["executed_now"] is True
    assert res1["status"] == "completed"

    # Interrupted task cannot be prematurely finalized while out-2 or required step remains open
    with pytest.raises(TaskIncompleteError):
        mem1.complete_task("task-pilot-1", required_steps=["step_email_sent", "step_call_booked"])

    # --- SIMULATED SERVER RESTART (new OperatorStore, new OperatorMemoryStore, empty RAM registry) ---
    op_store2 = OperatorStore(db_path)
    mem2 = OperatorMemoryStore(db_path)
    reg2 = RuntimeStateRegistry()
    dispatcher2 = OutboxDispatcher(memory_store=mem2, operator_store=op_store2, runtime_registry=reg2)

    recovery = mem2.recover_after_restart("sess-res")
    assert [t["task_id"] for t in recovery["incomplete_tasks"]] == ["task-pilot-1"]
    assert [o["outbox_id"] for o in recovery["pending_outbox_actions"]] == ["out-2"]
    assert recovery["incomplete_tasks"][0]["completed_steps"] == ["step_email_sent"]

    # Re-dispatching out-1 after restart MUST NOT repeat external action #1
    replay1 = await dispatcher2.dispatch_action("out-1", external_executor, step_name="step_email_sent")
    assert replay1["executed_now"] is False
    assert replay1["skipped_duplicate"] is True
    assert replay1["result"] == {"sent": "out-1"}

    # Pending out-2 resumes and completes cleanly, allowing task completion
    res2 = await dispatcher2.dispatch_action("out-2", external_executor, step_name="step_call_booked")
    assert res2["executed_now"] is True
    completed_task = mem2.complete_task(
        "task-pilot-1",
        required_steps=["step_email_sent", "step_call_booked"],
    )
    assert completed_task["status"] == "completed"
    assert executed_calls == ["out-1", "out-2"]  # Exactly once each across restart!


@pytest.mark.anyio
async def test_interrupted_dispatching_reconciles_safely_without_blind_retry(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "recon.db"
    op_store1 = OperatorStore(db_path)
    _create_session(op_store1, "sess-recon")
    mem1 = OperatorMemoryStore(db_path)
    mem1.create_task_with_outbox(
        task_id="task-crash",
        session_id="sess-recon",
        task_type="pilot_submit",
        target_key="harborline",
        current_step="submitting",
        outbox_items=[
            {"outbox_id": "out-crash", "idempotency_key": "req-pilot-1", "action_type": "submit_order", "payload": {"order": 1}}
        ],
    )
    dispatcher1 = OutboxDispatcher(memory_store=mem1, operator_store=op_store1)

    async def crashing_executor(_action: dict[str, Any]) -> dict[str, Any]:
        raise asyncio.CancelledError("process killed mid-dispatch")

    with pytest.raises(asyncio.CancelledError):
        await dispatcher1.dispatch_action("out-crash", crashing_executor, step_name="submitted")

    # After restart, row is left in 'dispatching' and recovery flags it 'needs_reconciliation'
    op_store2 = OperatorStore(db_path)
    mem2 = OperatorMemoryStore(db_path)
    dispatcher2 = OutboxDispatcher(memory_store=mem2, operator_store=op_store2)
    recovery = mem2.recover_after_restart("sess-recon")
    assert recovery["newly_flagged_reconciliation"] == ["out-crash"]

    invoked = 0

    async def safe_exec(_action: dict[str, Any]) -> dict[str, Any]:
        nonlocal invoked
        invoked += 1
        return {"ok": True}

    # Blind dispatch raises OutboxReconciliationError; unsafe retry raises UnsafeRetryError
    with pytest.raises(OutboxReconciliationError):
        await dispatcher2.dispatch_action("out-crash", safe_exec)
    with pytest.raises(UnsafeRetryError):
        mem2.reconcile_outbox_action("out-crash", decision="requeue_retry")
    assert invoked == 0

    # Safe reconciliation with downstream_idempotent=True allows explicit retry and task completion
    mem2.reconcile_outbox_action("out-crash", decision="requeue_retry", downstream_idempotent=True)
    done = await dispatcher2.dispatch_action("out-crash", safe_exec, step_name="submitted")
    assert done["executed_now"] is True and invoked == 1
    assert mem2.complete_task("task-crash", required_steps=["submitted"])["status"] == "completed"


@pytest.mark.anyio
async def test_kill_switch_blocks_outbox_and_no_secrets_persisted(tmp_path: Path) -> None:
    db_path = tmp_path / "sec_ks.db"
    opaque_secret = "opaque-phase4-secret-999"
    whsec = "whsec_phase4secret123456"
    reg = RuntimeStateRegistry()
    reg.register(
        "sess-ks",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token=opaque_secret,
        webhook_secret=whsec,
    )
    op_store = OperatorStore(db_path, secret_provider=reg.all_secret_values)
    _create_session(op_store, "sess-ks")
    mem = OperatorMemoryStore(db_path, secret_provider=reg.all_secret_values)

    mem.write_prospect_memory(
        session_id="sess-ks",
        company_id="acme",
        prospect_id="p1",
        fact_key="note",
        value={"note": f"quoted {opaque_secret}", "ok": "normal text kept"},
        source="conversation-agent",
    )
    mem.create_task_with_outbox(
        task_id="task-ks",
        session_id="sess-ks",
        task_type="send_followup",
        target_key="p1",
        current_step="queued",
        state={"note": f"state {whsec}"},
        outbox_items=[
            {
                "outbox_id": "out-ks",
                "idempotency_key": "req-ks-1",
                "action_type": "send_email",
                "payload": {"body": f"body {opaque_secret}"},
            }
        ],
    )

    # Engage durable + RAM kill switch before outbox dispatch
    op_store.stop_session_idempotent("sess-ks", stop_id="stop-ks", reason=f"halted {opaque_secret}")
    reg.mark_stopped("sess-ks")
    dispatcher = OutboxDispatcher(memory_store=mem, operator_store=op_store, runtime_registry=reg)

    calls = 0

    async def should_never_run(_action: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"ok": True}

    with pytest.raises(SessionStoppedError):
        await dispatcher.dispatch_action("out-ks", should_never_run)
    assert calls == 0

    with sqlite3.connect(db_path) as conn:
        dump = "\n".join(conn.iterdump())
    assert opaque_secret not in dump
    assert whsec not in dump
    assert "normal text kept" in dump
    ledger_types = [e["event_type"] for e in mem.list_event_ledger("sess-ks")]
    assert "outbox.blocked_stopped" in ledger_types
