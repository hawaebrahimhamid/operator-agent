"""Focused tests for RAM-only runtime_state and durable SQLite WAL OperatorStore."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal
from pathlib import Path
import sqlite3
import threading

import pytest

from operator_agent.config import OperatorConfig, load_config
from operator_agent.runtime_state import (
    LIFECYCLE_STOPPED,
    BudgetExceededError,
    DailyBudgetTracker,
    RuntimeStateError,
    RuntimeStateRegistry,
    sanitize_for_persistence,
)
from operator_agent.store import (
    IdempotencyConflictError,
    InboxEventNotFoundError,
    InboxEventStateError,
    OperatorStore,
    SessionNotFoundError,
    SessionStoppedError,
)


def test_runtime_credentials_stay_in_ram_and_scrub_logs() -> None:
    registry = RuntimeStateRegistry()
    creds = registry.register(
        "sess-001",
        world_mcp_url="https://swan.10academy.org/api/mcp/world",
        world_bearer_token="tok-world-secret-999",
        extra_tokens={"app_token": "tok-app-secret-888"},
        webhook_secret="whsec_test_secret_777",
        outbound_secret="whsec_out_secret_666",
        token_expires_at="2026-12-25T00:00:00Z",
        store_key="db-1",
    )

    rendered = repr(creds) + " " + str(creds)
    assert "tok-world-secret-999" not in rendered
    assert "tok-app-secret-888" not in rendered
    assert "whsec_test_secret_777" not in rendered
    assert "whsec_out_secret_666" not in rendered

    summary = creds.to_safe_summary()
    assert summary["has_world_bearer_token"] is True
    assert summary["extra_token_keys"] == ["app_token"]

    scrubbed = creds.scrub_text("Failed call with tok-world-secret-999 and tok-app-secret-888")
    assert "tok-world-secret-999" not in scrubbed
    assert "tok-app-secret-888" not in scrubbed

    stopped = registry.mark_stopped("sess-001")
    assert stopped is not None
    assert stopped.lifecycle_state == LIFECYCLE_STOPPED
    assert stopped.world_bearer_token is None
    assert stopped.extra_tokens == {}
    assert registry.is_stopped("sess-001") is True


def test_runtime_registry_blocks_store_mismatch_unless_allowed() -> None:
    registry = RuntimeStateRegistry()
    registry.register("sess-mismatch", world_bearer_token="tok-1", store_key="store-a")
    with pytest.raises(RuntimeStateError):
        registry.register("sess-mismatch", world_bearer_token="tok-2", store_key="store-b")


def test_daily_budget_tracker_enforces_hard_5_dollar_cap() -> None:
    tracker = DailyBudgetTracker(daily_limit_usd=Decimal("5.00"))
    tracker.reserve("req-1", "day-1", 3.50)
    tracker.commit("req-1", 3.25)

    assert tracker.spent_for_day("day-1") == Decimal("3.25")
    with pytest.raises(BudgetExceededError):
        tracker.reserve("req-2", "day-1", 1.76)

    # Different simulated day has its own 5.00 cap; unused reservations release cleanly.
    tracker.reserve("req-3", "day-2", 4.00)
    tracker.release("req-3")
    tracker.reserve("req-4", "day-2", 5.00)
    tracker.commit("req-4", 5.00)
    assert tracker.spent_for_day("day-2") == Decimal("5.00")


def test_store_schema_wal_and_zero_persisted_secrets(tmp_path: Path) -> None:
    db_path = tmp_path / "operator.sqlite3"
    store = OperatorStore(db_path)

    assert store.journal_mode() == "wal"
    schema = store.inspect_schema()
    assert set(schema.keys()) == {
        "sessions",
        "idempotency_records",
        "inbox_events",
        "world_action_audit",
    }
    for table, cols in schema.items():
        for col in cols:
            assert "token" not in col and "secret" not in col, f"{table}.{col} leaked secret schema"

    secret_bearer = "SUPER_SECRET_BEARER_TOKEN_12345"
    secret_wh = "whsec_TOP_SECRET_WEBHOOK_98765"
    secret_api = "sk-TOP_SECRET_API_KEY_54321"
    payload = {
        "session_id": "sess-sec-1",
        "goal": "qualified_calls_booked >= 4",
        "world": {
            "mcp_url": "https://example.invalid/mcp",
            "factory_token": secret_bearer,
            "webhook_secret": secret_wh,
        },
        "api_key": secret_api,
    }
    clean = sanitize_for_persistence(payload)
    assert "factory_token" not in clean["world"]
    assert "webhook_secret" not in clean["world"]
    assert "api_key" not in clean

    created, resp = store.create_session_idempotent(
        "sess-sec-1",
        idempotency_key="start-key-1",
        request_payload=payload,
        metadata=payload,
        response_factory=lambda: {"accepted": True, "session_id": "sess-sec-1", "token": secret_bearer},
    )
    assert created is True
    assert "token" not in resp

    raw_bytes = db_path.read_bytes().decode("utf-8", errors="ignore")
    assert secret_bearer not in raw_bytes
    assert secret_wh not in raw_bytes
    assert secret_api not in raw_bytes


def test_store_idempotency_conflicts_and_restart_survival(tmp_path: Path) -> None:
    db_path = tmp_path / "operator.sqlite3"
    registry = RuntimeStateRegistry()
    store1 = OperatorStore(db_path)

    # 1. Repeated start_session creates 1 session and returns cached result
    start_req = {"session_id": "sess-1", "goal": "4 calls"}
    c1, r1 = store1.create_session_idempotent(
        "sess-1", idempotency_key="k-start", request_payload=start_req, metadata=start_req
    )
    c2, r2 = store1.create_session_idempotent(
        "sess-1", idempotency_key="k-start", request_payload=start_req, metadata=start_req
    )
    assert c1 is True and c2 is False
    assert r1 == r2
    with pytest.raises(IdempotencyConflictError):
        store1.create_session_idempotent(
            "sess-1", idempotency_key="k-start", request_payload={"session_id": "sess-1", "goal": "99 calls"}
        )

    registry.register("sess-1", world_bearer_token="tok-live-1", store_key=str(db_path))

    # 2. Repeated deliver processes once; conflicting payload rejected
    ev_payload = {"from": "omar", "text": "Can we get 25% off?"}
    d1, dr1 = store1.record_event_idempotent(
        "sess-1", event_id="evt-1", event_type="mail.reply", payload=ev_payload
    )
    d2, dr2 = store1.record_event_idempotent(
        "sess-1", event_id="evt-1", event_type="mail.reply", payload=ev_payload
    )
    assert d1 is True and d2 is False
    assert dr1 == dr2
    assert len(store1.list_inbox_events("sess-1")) == 1
    with pytest.raises(IdempotencyConflictError):
        store1.record_event_idempotent(
            "sess-1", event_id="evt-1", event_type="mail.reply", payload={"from": "omar", "text": "tampered"}
        )

    # 3. Repeated stop returns original response and blocks writes
    s1, sr1 = store1.stop_session_idempotent("sess-1", stop_id="stop-1", reason="kill_switch")
    s2, sr2 = store1.stop_session_idempotent("sess-1", stop_id="stop-1", reason="kill_switch")
    assert s1 is True and s2 is False
    assert sr1 == sr2
    with pytest.raises(SessionStoppedError):
        store1.assert_session_writable("sess-1")
    with pytest.raises(IdempotencyConflictError):
        store1.stop_session_idempotent("sess-1", stop_id="stop-1", reason="different_reason")

    # 4. Simulated process restart: fresh OperatorStore + empty RAM RuntimeStateRegistry
    registry.clear()
    store2 = OperatorStore(db_path)
    assert registry.get("sess-1") is None  # RAM tokens do not survive restart
    assert store2.is_session_stopped("sess-1") is True
    sess_after = store2.get_session("sess-1")
    assert sess_after is not None and sess_after["status"] == "stopped"
    with pytest.raises(SessionStoppedError):
        store2.assert_session_writable("sess-1")

    # Repeat start/deliver/stop after restart still return cached results without duplicating rows
    c3, r3 = store2.create_session_idempotent(
        "sess-1", idempotency_key="k-start", request_payload=start_req
    )
    d3, dr3 = store2.record_event_idempotent(
        "sess-1", event_id="evt-1", event_type="mail.reply", payload=ev_payload
    )
    s3, sr3 = store2.stop_session_idempotent("sess-1", stop_id="stop-1", reason="kill_switch")
    assert (c3, d3, s3) == (False, False, False)
    assert r3 == r1 and dr3 == dr1 and sr3 == sr1


def test_store_unknown_session_and_generic_idempotency_release(tmp_path: Path) -> None:
    store = OperatorStore(tmp_path / "operator.sqlite3")
    with pytest.raises(SessionNotFoundError):
        store.assert_session_writable("missing-sess")

    outcome, _ = store.claim_idempotency("world_call", "req-a", {"tool": "send_email"})
    assert outcome == "claimed"
    store.release_idempotency("world_call", "req-a")

    outcome2, _ = store.claim_idempotency("world_call", "req-a", {"tool": "send_email"})
    assert outcome2 == "claimed"
    store.complete_idempotency("world_call", "req-a", {"sent": True})

    outcome3, rec = store.claim_idempotency("world_call", "req-a", {"tool": "send_email"})
    assert outcome3 == "existing"
    assert rec == {"status": "completed", "response": {"sent": True}}


def test_config_enable_relay_defaults_false_and_validates_strictly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPERATOR_ENABLE_RELAY", raising=False)
    missing_env = tmp_path / "nonexistent.env"

    default_cfg = load_config(project_root=tmp_path, env_file=missing_env)
    assert default_cfg.enable_relay is False

    for false_val in ("false", "FALSE", "0", "no", "off", " False "):
        monkeypatch.setenv("OPERATOR_ENABLE_RELAY", false_val)
        cfg = load_config(project_root=tmp_path, env_file=missing_env)
        assert cfg.enable_relay is False

    for true_val in ("true", "TRUE", "1", "yes", "on", " True "):
        monkeypatch.setenv("OPERATOR_ENABLE_RELAY", true_val)
        cfg = load_config(project_root=tmp_path, env_file=missing_env)
        assert cfg.enable_relay is True

    for invalid_val in ("maybe", "2", "enabled", "tru"):
        monkeypatch.setenv("OPERATOR_ENABLE_RELAY", invalid_val)
        with pytest.raises(ValueError, match="OPERATOR_ENABLE_RELAY"):
            load_config(project_root=tmp_path, env_file=missing_env)

    with pytest.raises(ValueError, match="enable_relay"):
        OperatorConfig(
            env="test",
            log_level="INFO",
            data_dir=tmp_path / "data",
            log_dir=tmp_path / "logs",
            trace_dir=tmp_path / "traces",
            model_base_url="https://example.invalid/v1",
            model_id="test-model",
            daily_budget_usd=5.0,
            week2_harness_path=tmp_path / "week2",
            relay_url="https://relay.example.invalid/api/mcp/relay",
            enable_relay="yes",  # type: ignore[arg-type]
        )


def test_inbox_enqueue_claim_complete_and_idempotency(tmp_path: Path) -> None:
    store = OperatorStore(tmp_path / "inbox_basic.sqlite3")
    store.create_session_idempotent(
        "sess-q1",
        idempotency_key="start-q1",
        request_payload={"session_id": "sess-q1"},
    )

    created, resp1 = store.enqueue_inbox_event(
        "sess-q1",
        event_id="ev-q1",
        event_type="prospect.reply",
        payload={"text": "Interested"},
    )
    assert created is True
    assert resp1["status"] == "accepted"

    # Duplicate enqueue replays without duplicating or altering row.
    created2, resp2 = store.enqueue_inbox_event(
        "sess-q1",
        event_id="ev-q1",
        event_type="prospect.reply",
        payload={"text": "Interested"},
    )
    assert created2 is False
    assert resp2 == resp1
    assert len(store.list_inbox_events("sess-q1")) == 1

    # Conflicting payload raises IdempotencyConflictError.
    with pytest.raises(IdempotencyConflictError):
        store.enqueue_inbox_event(
            "sess-q1",
            event_id="ev-q1",
            event_type="prospect.reply",
            payload={"text": "Tampered"},
        )

    claimed = store.claim_next_inbox_event(
        worker_id="worker-a",
        now_iso="2026-12-26T10:00:00Z",
    )
    assert claimed is not None
    assert claimed["event_id"] == "ev-q1"
    assert claimed["status"] == "claimed"
    assert claimed["attempt_count"] == 1
    assert claimed["claim_owner"] == "worker-a"

    # Second claim sees nothing eligible while claimed.
    assert (
        store.claim_next_inbox_event(
            worker_id="worker-b",
            now_iso="2026-12-26T10:00:01Z",
        )
        is None
    )

    # Another worker cannot complete a claim owned by worker-a.
    with pytest.raises(InboxEventStateError):
        store.complete_inbox_event("ev-q1", worker_id="worker-b", now_iso="2026-12-26T10:00:02Z")

    done1 = store.complete_inbox_event(
        "ev-q1",
        worker_id="worker-a",
        now_iso="2026-12-26T10:00:05Z",
    )
    assert done1["completed"] is True
    assert done1["already_processed"] is False
    assert done1["event"]["status"] == "processed"
    processed_at = done1["event"]["processed_at"]
    assert processed_at is not None

    # Repeat completion is an idempotent no-op and preserves original processed_at.
    done2 = store.complete_inbox_event(
        "ev-q1",
        worker_id="worker-a",
        now_iso="2026-12-26T10:00:10Z",
    )
    assert done2["completed"] is False
    assert done2["already_processed"] is True
    assert done2["event"]["processed_at"] == processed_at

    # Missing event fails loudly.
    with pytest.raises(InboxEventNotFoundError):
        store.complete_inbox_event("missing-ev", worker_id="worker-a")


def test_inbox_concurrent_claims_exactly_one_worker_wins(tmp_path: Path) -> None:
    db_path = tmp_path / "inbox_race.sqlite3"
    store_setup = OperatorStore(db_path)
    store_setup.create_session_idempotent(
        "sess-race",
        idempotency_key="start-race",
        request_payload={"session_id": "sess-race"},
    )
    store_setup.enqueue_inbox_event(
        "sess-race",
        event_id="ev-race-1",
        event_type="webhook.event",
        payload={"seq": 1},
    )

    barrier = threading.Barrier(2)

    def _worker_claim(worker_name: str) -> dict[str, object] | None:
        worker_store = OperatorStore(db_path)
        barrier.wait(timeout=5.0)
        return worker_store.claim_next_inbox_event(
            worker_id=worker_name,
            now_iso="2026-12-26T10:00:00Z",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_worker_claim, "worker-1")
        f2 = pool.submit(_worker_claim, "worker-2")
        r1 = f1.result(timeout=5.0)
        r2 = f2.result(timeout=5.0)

    winners = [r for r in (r1, r2) if r is not None]
    assert len(winners) == 1
    assert winners[0]["event_id"] == "ev-race-1"
    assert winners[0]["attempt_count"] == 1


def test_inbox_retries_bounded_terminal_failure_and_secret_redaction(tmp_path: Path) -> None:
    db_path = tmp_path / "inbox_retry.sqlite3"
    opaque_secret = "opaque-err-secret-555"
    store = OperatorStore(db_path, secret_provider=lambda: (opaque_secret,))
    store.create_session_idempotent(
        "sess-retry",
        idempotency_key="start-retry",
        request_payload={"session_id": "sess-retry"},
    )
    store.enqueue_inbox_event(
        "sess-retry",
        event_id="ev-retry-1",
        event_type="mail.reply",
        payload={"n": 1},
        max_attempts=2,
    )

    c1 = store.claim_next_inbox_event(worker_id="w1", now_iso="2026-12-26T10:00:00Z")
    assert c1 is not None and c1["attempt_count"] == 1

    long_leaky_err = (
        f"Failed with {opaque_secret} Authorization: Bearer leaked-bearer-tok sk-secretkey99999 "
        + ("d" * 600)
    )
    fail1 = store.fail_inbox_event(
        "ev-retry-1",
        worker_id="w1",
        error_code=f"err_{opaque_secret}",
        error_message=long_leaky_err,
        retry_delay_seconds=30.0,
        now_iso="2026-12-26T10:00:05Z",
    )
    assert fail1["outcome"] == "requeued"
    ev_after_1 = fail1["event"]
    assert ev_after_1["status"] == "pending"
    assert ev_after_1["claim_owner"] is None
    assert len(str(ev_after_1["last_error"])) <= 500

    with closing(sqlite3.connect(db_path)) as conn:
        raw_dump = "\n".join(conn.iterdump())
    assert opaque_secret not in raw_dump
    assert "leaked-bearer-tok" not in raw_dump
    assert "sk-secretkey99999" not in raw_dump

    # Not eligible before retry delay expires.
    assert (
        store.claim_next_inbox_event(worker_id="w2", now_iso="2026-12-26T10:00:30Z")
        is None
    )

    # Eligible once retry delay has elapsed.
    c2 = store.claim_next_inbox_event(worker_id="w2", now_iso="2026-12-26T10:00:36Z")
    assert c2 is not None and c2["attempt_count"] == 2

    # Failing at max_attempts moves to terminal failed and stops further claims.
    fail2 = store.fail_inbox_event(
        "ev-retry-1",
        worker_id="w2",
        error_code="downstream_down",
        error_message="Permanent failure",
        retry_delay_seconds=10.0,
        now_iso="2026-12-26T10:00:40Z",
    )
    assert fail2["outcome"] == "failed"
    assert fail2["event"]["status"] == "failed"
    assert store.claim_next_inbox_event(worker_id="w3", now_iso="2026-12-26T12:00:00Z") is None


def test_inbox_stale_claim_recovery_and_lease_boundaries(tmp_path: Path) -> None:
    store = OperatorStore(tmp_path / "inbox_stale.sqlite3")
    store.create_session_idempotent(
        "sess-stale",
        idempotency_key="start-stale",
        request_payload={"session_id": "sess-stale"},
    )
    store.enqueue_inbox_event(
        "sess-stale",
        event_id="ev-stale-1",
        event_type="mail.reply",
        payload={"msg": "crash"},
        max_attempts=2,
    )

    c1 = store.claim_next_inbox_event(
        worker_id="crashed-worker-1",
        lease_seconds=10.0,
        now_iso="2026-12-26T10:00:00Z",
    )
    assert c1 is not None and c1["attempt_count"] == 1

    # Unexpired lease is NOT reclaimed.
    assert store.reclaim_stale_inbox_events(now_iso="2026-12-26T10:00:09.999999Z") == []
    ev_mid = store.get_inbox_event("ev-stale-1")
    assert ev_mid is not None and ev_mid["status"] == "claimed"

    # Expired lease returns to pending while preserving attempt_count=1.
    recovered1 = store.reclaim_stale_inbox_events(now_iso="2026-12-26T10:00:10Z")
    assert len(recovered1) == 1
    assert recovered1[0]["status"] == "pending"
    assert recovered1[0]["attempt_count"] == 1
    assert recovered1[0]["claim_owner"] is None
    assert recovered1[0]["last_error_code"] == "stale_claim_recovered"

    # Reclaimed up to max_attempts=2; second crash triggers terminal failed.
    c2 = store.claim_next_inbox_event(
        worker_id="crashed-worker-2",
        lease_seconds=10.0,
        now_iso="2026-12-26T10:00:15Z",
    )
    assert c2 is not None and c2["attempt_count"] == 2
    recovered2 = store.reclaim_stale_inbox_events(now_iso="2026-12-26T10:00:30Z")
    assert len(recovered2) == 1
    assert recovered2[0]["status"] == "failed"
    assert recovered2[0]["last_error_code"] == "stale_claim_exhausted"


def test_inbox_stopped_session_rejects_pending_claimed_and_new_events(tmp_path: Path) -> None:
    store = OperatorStore(tmp_path / "inbox_stop.sqlite3")
    store.create_session_idempotent(
        "sess-stop",
        idempotency_key="start-stop",
        request_payload={"session_id": "sess-stop"},
    )
    store.enqueue_inbox_event(
        "sess-stop", event_id="ev-done", event_type="mail", payload={"i": 1}
    )
    store.enqueue_inbox_event(
        "sess-stop", event_id="ev-claimed", event_type="mail", payload={"i": 2}
    )
    store.enqueue_inbox_event(
        "sess-stop", event_id="ev-pending", event_type="mail", payload={"i": 3}
    )

    c_done = store.claim_next_inbox_event(worker_id="w1", now_iso="2026-12-26T10:00:00Z")
    assert c_done is not None and c_done["event_id"] == "ev-done"
    store.complete_inbox_event("ev-done", worker_id="w1", now_iso="2026-12-26T10:00:01Z")

    c_mid = store.claim_next_inbox_event(worker_id="w1", now_iso="2026-12-26T10:00:02Z")
    assert c_mid is not None and c_mid["event_id"] == "ev-claimed"

    # Stopping atomically transitions pending & claimed to rejected while preserving rows.
    store.stop_session_idempotent("sess-stop", stop_id="stop-1", reason="kill_switch")

    all_events = {ev["event_id"]: ev for ev in store.list_inbox_events("sess-stop")}
    assert set(all_events.keys()) == {"ev-done", "ev-claimed", "ev-pending"}
    assert all_events["ev-done"]["status"] == "processed"
    assert all_events["ev-claimed"]["status"] == "rejected"
    assert all_events["ev-pending"]["status"] == "rejected"

    # New delivery for stopped session persists as rejected and cannot be claimed.
    created_new, new_resp = store.enqueue_inbox_event(
        "sess-stop", event_id="ev-after-stop", event_type="mail", payload={"i": 4}
    )
    assert created_new is True
    assert new_resp["status"] == "rejected"
    ev_new = store.get_inbox_event("ev-after-stop")
    assert ev_new is not None and ev_new["status"] == "rejected"

    assert store.claim_next_inbox_event(worker_id="w2") is None
    with pytest.raises(SessionStoppedError):
        store.complete_inbox_event("ev-claimed", worker_id="w1")

    fail_stopped = store.fail_inbox_event(
        "ev-claimed",
        worker_id="w1",
        error_code="late_err",
        error_message="failed after stop",
    )
    assert fail_stopped["outcome"] == "rejected"
    assert fail_stopped["event"]["status"] == "rejected"


def test_inbox_legacy_7_column_schema_migration_preserves_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                status TEXT NOT NULL CHECK (status IN ('active', 'stopped', 'completed', 'failed')),
                contract_id TEXT NOT NULL,
                contract_version TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                stopped_at TEXT,
                stop_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE idempotency_records (
                tool_name TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                session_id TEXT,
                request_sha256 TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('in_flight', 'completed')),
                response_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tool_name, idempotency_key)
            );
            CREATE TABLE inbox_events (
                event_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('pending', 'processed', 'rejected')),
                created_at TEXT NOT NULL,
                processed_at TEXT
            );
            CREATE TABLE world_action_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                tool_name TEXT NOT NULL,
                outcome TEXT NOT NULL CHECK (outcome IN ('executed', 'blocked_stopped', 'failed')),
                created_at TEXT NOT NULL
            );
            INSERT INTO sessions VALUES (
                'sess-leg', 'active', 'operator', '1.0.0', '{}', NULL, NULL,
                '2026-12-25T00:00:00Z', '2026-12-25T00:00:00Z'
            );
            INSERT INTO inbox_events VALUES (
                'ev-leg-pend', 'sess-leg', 'mail.reply', '{"k":"v1"}', 'pending',
                '2026-12-25T00:01:00Z', NULL
            );
            INSERT INTO inbox_events VALUES (
                'ev-leg-done', 'sess-leg', 'mail.reply', '{"k":"v2"}', 'processed',
                '2026-12-25T00:02:00Z', '2026-12-25T00:03:00Z'
            );
            INSERT INTO inbox_events VALUES (
                'ev-leg-rej', 'sess-leg', 'mail.reply', '{"k":"v3"}', 'rejected',
                '2026-12-25T00:04:00Z', NULL
            );
            """
        )

    store = OperatorStore(db_path)
    schema = store.inspect_schema()
    assert set(schema.keys()) == {
        "sessions",
        "idempotency_records",
        "inbox_events",
        "world_action_audit",
    }
    for table, cols in schema.items():
        for col in cols:
            assert "token" not in col and "secret" not in col, f"{table}.{col} leaked secret schema"

    # Second open confirms migration is idempotent and indexes exist.
    store2 = OperatorStore(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='inbox_events'"
            ).fetchall()
        }
    assert {"idx_inbox_events_claim", "idx_inbox_events_session_status"} <= indexes

    events = {ev["event_id"]: ev for ev in store2.list_inbox_events("sess-leg")}
    assert events["ev-leg-pend"]["payload"] == {"k": "v1"}
    assert events["ev-leg-pend"]["status"] == "pending"
    assert events["ev-leg-done"]["status"] == "processed"
    assert events["ev-leg-done"]["processed_at"] == "2026-12-25T00:03:00Z"
    assert events["ev-leg-rej"]["status"] == "rejected"

    claimed = store2.claim_next_inbox_event(worker_id="mig-worker")
    assert claimed is not None and claimed["event_id"] == "ev-leg-pend"
    done = store2.complete_inbox_event("ev-leg-pend", worker_id="mig-worker")
    assert done["completed"] is True
    assert done["event"]["status"] == "processed"


def test_runtime_registry_retains_retired_secrets_bounded_for_redaction_only() -> None:
    with pytest.raises(RuntimeStateError):
        RuntimeStateRegistry(max_retired_secrets=-1)

    reg = RuntimeStateRegistry(max_retired_secrets=3)
    reg.register(
        "s-rot",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="opaque-rot-1",
    )
    reg.register(
        "s-rot",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="opaque-rot-2",
    )

    assert "opaque-rot-1" in reg.all_secret_values()
    assert "opaque-rot-2" in reg.all_secret_values()
    creds_rot = reg.get("s-rot")
    assert creds_rot is not None
    assert creds_rot.secret_values() == ("opaque-rot-2",)
    assert "opaque-rot-1" not in repr(reg)
    assert "opaque-rot-1" not in repr(creds_rot)
    assert "opaque-rot-1" not in str(creds_rot.to_safe_summary())

    # Stop wipes world bearer token while keeping it in retired redaction list.
    reg.register(
        "s-stop",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="opaque-stop-3",
        webhook_secret="whsec_c2VjcmV0X2Zvcl9zdG9wXzEyMzQ1",
    )
    stopped = reg.mark_stopped("s-stop")
    assert stopped is not None
    assert "opaque-stop-3" not in stopped.secret_values()
    assert "opaque-stop-3" in reg.all_secret_values()

    # Revoke removes session from get() while keeping remaining webhook secret retired for redaction.
    reg.revoke_session("s-stop")
    assert reg.get("s-stop") is None
    assert "whsec_c2VjcmV0X2Zvcl9zdG9wXzEyMzQ1" in reg.all_secret_values()

    # Bounded eviction retains newest 3 retired secrets and drops oldest ('opaque-rot-1').
    reg.register(
        "s-extra",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="opaque-extra-4",
    )
    reg.revoke_session("s-extra")
    all_secs = reg.all_secret_values()
    assert "opaque-rot-1" not in all_secs
    assert "opaque-stop-3" in all_secs
    assert "whsec_c2VjcmV0X2Zvcl9zdG9wXzEyMzQ1" in all_secs
    assert "opaque-extra-4" in all_secs
