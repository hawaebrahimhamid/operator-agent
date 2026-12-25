"""Durable SQLite WAL store for session lifecycle, idempotency, inbox events, and kill switch."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from operator_agent.config import apply_text_scrubber
from operator_agent.runtime_state import sanitize_for_persistence


class StoreError(RuntimeError):
    """Base error for OperatorStore persistence failures."""


class IdempotencyConflictError(StoreError):
    """Raised when an idempotency key is reused with different request parameters."""


class SessionStoppedError(StoreError):
    """Raised when an operation attempts a World write after the session was stopped."""


class SessionNotFoundError(StoreError):
    """Raised when a referenced session does not exist in SQLite."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_request_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 hash over secret-stripped JSON input."""
    sanitized = sanitize_for_persistence(payload)
    encoded = json.dumps(
        sanitized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class OperatorStore:
    """SQLite WAL durable state and idempotency store (stores zero secrets)."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        secret_provider: Callable[[], Sequence[str]] | None = None,
        text_scrubber: Callable[[str], str] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._secret_provider = secret_provider
        self._text_scrubber = text_scrubber
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _sanitize_value(self, value: Any, *, secrets: Sequence[str] = ()) -> Any:
        effective = self._effective_secrets(secrets)
        cleaned = sanitize_for_persistence(value, secrets=effective)
        return apply_text_scrubber(cleaned, self._text_scrubber)

    def _effective_secrets(self, secrets: Sequence[str] = ()) -> tuple[str, ...]:
        collected = [s for s in secrets if isinstance(s, str) and s]
        if self._secret_provider is not None:
            try:
                for s in self._secret_provider():
                    if isinstance(s, str) and s:
                        collected.append(s)
            except Exception:
                pass
        return tuple(sorted(set(collected), key=len, reverse=True))

    @contextmanager
    def _connect(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            if immediate:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._connect(immediate=True) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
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

                CREATE TABLE IF NOT EXISTS idempotency_records (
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

                CREATE TABLE IF NOT EXISTS inbox_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'processed', 'rejected')),
                    created_at TEXT NOT NULL,
                    processed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS world_action_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    tool_name TEXT NOT NULL,
                    outcome TEXT NOT NULL CHECK (outcome IN ('executed', 'blocked_stopped', 'failed')),
                    created_at TEXT NOT NULL
                );
                """
            )

    def inspect_schema(self) -> dict[str, list[str]]:
        """Return mapping of SQLite table names to column names (for security audit tests)."""
        with self._connect() as conn:
            tables = [
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            schema: dict[str, list[str]] = {}
            for table in tables:
                cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
                schema[table] = [col["name"] for col in cols]
            return schema

    def journal_mode(self) -> str:
        """Return active SQLite journal_mode (expected 'wal')."""
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row is not None else ""

    def create_session_idempotent(
        self,
        session_id: str,
        *,
        idempotency_key: str,
        request_payload: Mapping[str, Any],
        contract_id: str = "operator",
        contract_version: str = "1.0.0",
        metadata: Mapping[str, Any] | None = None,
        response_factory: Callable[[], Mapping[str, Any]] | None = None,
        secrets: Sequence[str] = (),
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically create a durable session once or return the cached duplicate result."""
        req_hash = canonical_request_hash(request_payload)
        clean_meta = self._sanitize_value(dict(metadata or {}), secrets=secrets)
        meta_json = json.dumps(clean_meta, ensure_ascii=False, allow_nan=False)
        now = _utc_now_iso()

        with self._connect(immediate=True) as conn:
            existing_idem = conn.execute(
                """
                SELECT session_id, request_sha256, status, response_json
                FROM idempotency_records
                WHERE tool_name = 'start_session' AND idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()

            if existing_idem is not None:
                if existing_idem["request_sha256"] != req_hash:
                    raise IdempotencyConflictError(
                        f"start_session key {idempotency_key!r} reused with conflicting payload."
                    )
                if existing_idem["response_json"] is not None:
                    return False, json.loads(existing_idem["response_json"])
                raise IdempotencyConflictError(
                    f"start_session key {idempotency_key!r} is still in flight."
                )

            existing_session = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if existing_session is not None:
                raise IdempotencyConflictError(
                    f"Session {session_id!r} already exists under a different idempotency key."
                )

            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, status, contract_id, contract_version,
                    metadata_json, stopped_at, stop_reason, created_at, updated_at
                ) VALUES (?, 'active', ?, ?, ?, NULL, NULL, ?, ?)
                """,
                (session_id, contract_id, contract_version, meta_json, now, now),
            )
            response = dict(
                response_factory()
                if response_factory is not None
                else {"accepted": True, "session_id": session_id, "status": "active"}
            )
            clean_resp = self._sanitize_value(response, secrets=secrets)
            resp_json = json.dumps(clean_resp, ensure_ascii=False, allow_nan=False)
            conn.execute(
                """
                INSERT INTO idempotency_records (
                    tool_name, idempotency_key, session_id, request_sha256,
                    status, response_json, created_at, updated_at
                ) VALUES ('start_session', ?, ?, ?, 'completed', ?, ?, ?)
                """,
                (idempotency_key, session_id, req_hash, resp_json, now, now),
            )
            return True, clean_resp

    def record_event_idempotent(
        self,
        session_id: str,
        *,
        event_id: str,
        event_type: str,
        payload: Mapping[str, Any],
        response_factory: Callable[[], Mapping[str, Any]] | None = None,
        secrets: Sequence[str] = (),
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically enqueue an inbound event once or return its original result."""
        req_hash = canonical_request_hash(
            {"session_id": session_id, "event_id": event_id, "event_type": event_type, "payload": payload}
        )
        clean_payload = self._sanitize_value(dict(payload), secrets=secrets)
        payload_json = json.dumps(clean_payload, ensure_ascii=False, allow_nan=False)
        now = _utc_now_iso()

        with self._connect(immediate=True) as conn:
            sess = conn.execute(
                "SELECT status FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if sess is None:
                raise SessionNotFoundError(f"Unknown session_id: {session_id!r}")

            existing_idem = conn.execute(
                """
                SELECT request_sha256, response_json
                FROM idempotency_records
                WHERE tool_name = 'deliver' AND idempotency_key = ?
                """,
                (event_id,),
            ).fetchone()
            if existing_idem is not None:
                if existing_idem["request_sha256"] != req_hash:
                    raise IdempotencyConflictError(
                        f"deliver event_id {event_id!r} reused with conflicting payload."
                    )
                if existing_idem["response_json"] is not None:
                    return False, json.loads(existing_idem["response_json"])
                raise IdempotencyConflictError(f"deliver event_id {event_id!r} is in flight.")

            event_status = "rejected" if sess["status"] == "stopped" else "pending"
            conn.execute(
                """
                INSERT INTO inbox_events (
                    event_id, session_id, event_type, payload_json, status, created_at, processed_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                (event_id, session_id, event_type, payload_json, event_status, now),
            )
            default_resp = {
                "event_id": event_id,
                "status": "rejected" if event_status == "rejected" else "accepted",
            }
            response = dict(response_factory() if response_factory is not None else default_resp)
            clean_resp = self._sanitize_value(response, secrets=secrets)
            resp_json = json.dumps(clean_resp, ensure_ascii=False, allow_nan=False)
            conn.execute(
                """
                INSERT INTO idempotency_records (
                    tool_name, idempotency_key, session_id, request_sha256,
                    status, response_json, created_at, updated_at
                ) VALUES ('deliver', ?, ?, ?, 'completed', ?, ?, ?)
                """,
                (event_id, session_id, req_hash, resp_json, now, now),
            )
            return True, clean_resp

    def stop_session_idempotent(
        self,
        session_id: str,
        *,
        stop_id: str,
        reason: str = "owner_stop",
        response_factory: Callable[[], Mapping[str, Any]] | None = None,
        secrets: Sequence[str] = (),
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically engage the durable kill switch for `session_id` once."""
        req_hash = canonical_request_hash(
            {"session_id": session_id, "stop_id": stop_id, "reason": reason}
        )
        clean_reason = str(self._sanitize_value(reason, secrets=secrets))
        now = _utc_now_iso()

        with self._connect(immediate=True) as conn:
            sess = conn.execute(
                "SELECT status FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if sess is None:
                raise SessionNotFoundError(f"Unknown session_id: {session_id!r}")

            existing_idem = conn.execute(
                """
                SELECT request_sha256, response_json
                FROM idempotency_records
                WHERE tool_name = 'stop' AND idempotency_key = ?
                """,
                (stop_id,),
            ).fetchone()
            if existing_idem is not None:
                if existing_idem["request_sha256"] != req_hash:
                    raise IdempotencyConflictError(
                        f"stop key {stop_id!r} reused with conflicting details."
                    )
                if existing_idem["response_json"] is not None:
                    return False, json.loads(existing_idem["response_json"])
                raise IdempotencyConflictError(f"stop key {stop_id!r} is in flight.")

            conn.execute(
                """
                UPDATE sessions
                SET status = 'stopped',
                    stopped_at = COALESCE(stopped_at, ?),
                    stop_reason = COALESCE(stop_reason, ?),
                    updated_at = ?
                WHERE session_id = ?
                """,
                (now, clean_reason, now, session_id),
            )
            default_resp = {"stopped": True, "session_id": session_id, "status": "stopped"}
            response = dict(response_factory() if response_factory is not None else default_resp)
            clean_resp = self._sanitize_value(response, secrets=secrets)
            resp_json = json.dumps(clean_resp, ensure_ascii=False, allow_nan=False)
            conn.execute(
                """
                INSERT INTO idempotency_records (
                    tool_name, idempotency_key, session_id, request_sha256,
                    status, response_json, created_at, updated_at
                ) VALUES ('stop', ?, ?, ?, 'completed', ?, ?, ?)
                """,
                (stop_id, session_id, req_hash, resp_json, now, now),
            )
            return True, clean_resp

    def claim_idempotency(
        self,
        tool_name: str,
        idempotency_key: str,
        request_payload: Any,
        *,
        session_id: str | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Claim a generic in-flight idempotency slot or return an existing record."""
        req_hash = canonical_request_hash(request_payload)
        now = _utc_now_iso()
        with self._connect(immediate=True) as conn:
            row = conn.execute(
                """
                SELECT request_sha256, status, response_json
                FROM idempotency_records
                WHERE tool_name = ? AND idempotency_key = ?
                """,
                (tool_name, idempotency_key),
            ).fetchone()
            if row is not None:
                if row["request_sha256"] != req_hash:
                    raise IdempotencyConflictError(
                        f"{tool_name} key {idempotency_key!r} reused with conflicting payload."
                    )
                cached = json.loads(row["response_json"]) if row["response_json"] is not None else None
                return "existing", {"status": row["status"], "response": cached}

            conn.execute(
                """
                INSERT INTO idempotency_records (
                    tool_name, idempotency_key, session_id, request_sha256,
                    status, response_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'in_flight', NULL, ?, ?)
                """,
                (tool_name, idempotency_key, session_id, req_hash, now, now),
            )
            return "claimed", None

    def complete_idempotency(
        self,
        tool_name: str,
        idempotency_key: str,
        response_payload: Mapping[str, Any],
        *,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Persist sanitized response for a completed idempotency key."""
        clean_resp = self._sanitize_value(dict(response_payload), secrets=secrets)
        resp_json = json.dumps(clean_resp, ensure_ascii=False, allow_nan=False)
        now = _utc_now_iso()
        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                UPDATE idempotency_records
                SET status = 'completed', response_json = ?, updated_at = ?
                WHERE tool_name = ? AND idempotency_key = ?
                """,
                (resp_json, now, tool_name, idempotency_key),
            )
        return clean_resp

    def release_idempotency(self, tool_name: str, idempotency_key: str) -> None:
        """Delete an uncompleted `in_flight` claim so a failed call before side-effect can retry."""
        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                DELETE FROM idempotency_records
                WHERE tool_name = ? AND idempotency_key = ? AND status = 'in_flight'
                """,
                (tool_name, idempotency_key),
            )

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Fetch persisted session state without secrets."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "session_id": row["session_id"],
                "status": row["status"],
                "contract_id": row["contract_id"],
                "contract_version": row["contract_version"],
                "metadata": json.loads(row["metadata_json"]),
                "stopped_at": row["stopped_at"],
                "stop_reason": row["stop_reason"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def is_session_stopped(self, session_id: str) -> bool:
        """Return True when `session_id` exists with status `'stopped'`."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return row is not None and row["status"] == "stopped"

    def assert_session_writable(self, session_id: str) -> None:
        """Raise SessionNotFoundError or SessionStoppedError if World writes are disallowed."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise SessionNotFoundError(f"Unknown session_id: {session_id!r}")
            if row["status"] == "stopped":
                raise SessionStoppedError(f"Session {session_id!r} is stopped; writes blocked.")

    def record_world_action(self, session_id: str, tool_name: str, outcome: str) -> None:
        """Record non-secret audit row for World write execution or kill-switch block."""
        now = _utc_now_iso()
        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO world_action_audit (session_id, tool_name, outcome, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, tool_name, outcome, now),
            )

    def list_inbox_events(self, session_id: str) -> list[dict[str, Any]]:
        """List stored inbox events for a session."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM inbox_events WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "session_id": r["session_id"],
                    "event_type": r["event_type"],
                    "payload": json.loads(r["payload_json"]),
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "processed_at": r["processed_at"],
                }
                for r in rows
            ]
