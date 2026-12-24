"""Focused tests for RAM-only runtime_state and durable SQLite WAL OperatorStore."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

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
