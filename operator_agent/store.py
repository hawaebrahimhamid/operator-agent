"""Durable SQLite WAL store for session lifecycle, idempotency, inbox events, and kill switch."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from operator_agent.config import apply_text_scrubber
from operator_agent.runtime_state import sanitize_for_persistence

MAX_INBOX_ERROR_CHARS = 500
DEFAULT_INBOX_MAX_ATTEMPTS = 3
DEFAULT_INBOX_LEASE_SECONDS = 60.0


class StoreError(RuntimeError):
    """Base error for OperatorStore persistence failures."""


class IdempotencyConflictError(StoreError):
    """Raised when an idempotency key is reused with different request parameters."""


class SessionStoppedError(StoreError):
    """Raised when an operation attempts a World write after the session was stopped."""


class SessionNotFoundError(StoreError):
    """Raised when a referenced session does not exist in SQLite."""


class InboxEventNotFoundError(StoreError, LookupError):
    """Raised when an inbox event_id cannot be found in SQLite."""


class InboxEventStateError(StoreError):
    """Raised when an inbox state transition or claim ownership check fails."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parse_utc_iso(ts_iso: str, *, field_name: str = "timestamp") -> datetime:
    if not isinstance(ts_iso, str) or not ts_iso.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 string.")
    text = ts_iso.strip()
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _normalize_utc_iso(ts_iso: str | None, *, field_name: str = "timestamp") -> str:
    if ts_iso is None:
        return _utc_now_iso()
    return _format_utc_iso(_parse_utc_iso(ts_iso, field_name=field_name))


def _require_worker_id(worker_id: Any) -> str:
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError("worker_id must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in worker_id):
        raise ValueError("worker_id must not contain control characters.")
    return worker_id.strip()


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
                    status TEXT NOT NULL CHECK (status IN ('pending', 'claimed', 'processed', 'failed', 'rejected')),
                    created_at TEXT NOT NULL,
                    processed_at TEXT,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    claim_owner TEXT,
                    claimed_at TEXT,
                    claim_expires_at TEXT,
                    next_retry_at TEXT,
                    last_error_code TEXT,
                    last_error TEXT,
                    updated_at TEXT NOT NULL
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
            self._migrate_inbox_events_if_needed(conn)
            conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_inbox_events_claim
                    ON inbox_events(status, next_retry_at, created_at);
                CREATE INDEX IF NOT EXISTS idx_inbox_events_session_status
                    ON inbox_events(session_id, status, created_at);
                """
            )

    @staticmethod
    def _migrate_inbox_events_if_needed(conn: sqlite3.Connection) -> None:
        """Atomically migrate legacy 7-column inbox_events schema preserving all existing rows."""
        table_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='inbox_events'"
        ).fetchone()
        if table_row is None:
            return
        table_sql = str(table_row["sql"] or "")
        existing_cols = {
            str(col["name"]) for col in conn.execute("PRAGMA table_info(inbox_events)").fetchall()
        }
        required_cols = {
            "event_id",
            "session_id",
            "event_type",
            "payload_json",
            "status",
            "created_at",
            "processed_at",
            "attempt_count",
            "max_attempts",
            "claim_owner",
            "claimed_at",
            "claim_expires_at",
            "next_retry_at",
            "last_error_code",
            "last_error",
            "updated_at",
        }
        has_expanded_status_check = "'claimed'" in table_sql and "'failed'" in table_sql
        if required_cols.issubset(existing_cols) and has_expanded_status_check:
            return

        now = _utc_now_iso()
        conn.execute("DROP TABLE IF EXISTS inbox_events_new")
        conn.execute(
            """
            CREATE TABLE inbox_events_new (
                event_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('pending', 'claimed', 'processed', 'failed', 'rejected')),
                created_at TEXT NOT NULL,
                processed_at TEXT,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                claim_owner TEXT,
                claimed_at TEXT,
                claim_expires_at TEXT,
                next_retry_at TEXT,
                last_error_code TEXT,
                last_error TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        attempt_expr = "attempt_count" if "attempt_count" in existing_cols else "0"
        max_expr = "max_attempts" if "max_attempts" in existing_cols else str(DEFAULT_INBOX_MAX_ATTEMPTS)
        claim_owner_expr = "claim_owner" if "claim_owner" in existing_cols else "NULL"
        claimed_at_expr = "claimed_at" if "claimed_at" in existing_cols else "NULL"
        claim_exp_expr = "claim_expires_at" if "claim_expires_at" in existing_cols else "NULL"
        next_retry_expr = "next_retry_at" if "next_retry_at" in existing_cols else "NULL"
        err_code_expr = "last_error_code" if "last_error_code" in existing_cols else "NULL"
        err_msg_expr = "last_error" if "last_error" in existing_cols else "NULL"
        updated_expr = (
            "COALESCE(updated_at, processed_at, created_at, ?)"
            if "updated_at" in existing_cols
            else "COALESCE(processed_at, created_at, ?)"
        )
        conn.execute(
            f"""
            INSERT INTO inbox_events_new (
                event_id, session_id, event_type, payload_json, status, created_at, processed_at,
                attempt_count, max_attempts, claim_owner, claimed_at, claim_expires_at,
                next_retry_at, last_error_code, last_error, updated_at
            )
            SELECT
                event_id, session_id, event_type, payload_json, status, created_at, processed_at,
                {attempt_expr}, {max_expr}, {claim_owner_expr}, {claimed_at_expr}, {claim_exp_expr},
                {next_retry_expr}, {err_code_expr}, {err_msg_expr}, {updated_expr}
            FROM inbox_events
            """,
            (now,),
        )
        conn.execute("DROP TABLE inbox_events")
        conn.execute("ALTER TABLE inbox_events_new RENAME TO inbox_events")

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
        max_attempts: int = DEFAULT_INBOX_MAX_ATTEMPTS,
        next_retry_at: str | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically enqueue an inbound event once or return its original result."""
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be an integer >= 1.")
        normalized_next_retry = (
            _normalize_utc_iso(next_retry_at, field_name="next_retry_at")
            if next_retry_at is not None
            else None
        )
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

            event_status = "rejected" if sess["status"] != "active" else "pending"
            conn.execute(
                """
                INSERT INTO inbox_events (
                    event_id, session_id, event_type, payload_json, status, created_at, processed_at,
                    attempt_count, max_attempts, claim_owner, claimed_at, claim_expires_at,
                    next_retry_at, last_error_code, last_error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, 0, ?, NULL, NULL, NULL, ?, NULL, NULL, ?)
                """,
                (
                    event_id,
                    session_id,
                    event_type,
                    payload_json,
                    event_status,
                    now,
                    max_attempts,
                    normalized_next_retry if event_status == "pending" else None,
                    now,
                ),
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

    def enqueue_inbox_event(
        self,
        session_id: str,
        *,
        event_id: str,
        event_type: str,
        payload: Mapping[str, Any],
        secrets: Sequence[str] = (),
        max_attempts: int = DEFAULT_INBOX_MAX_ATTEMPTS,
        next_retry_at: str | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Persist a pending (or stopped-rejected) inbox event idempotently."""
        return self.record_event_idempotent(
            session_id,
            event_id=event_id,
            event_type=event_type,
            payload=payload,
            secrets=secrets,
            max_attempts=max_attempts,
            next_retry_at=next_retry_at,
        )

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
            conn.execute(
                """
                UPDATE inbox_events
                SET status = 'rejected',
                    claim_owner = NULL,
                    claimed_at = NULL,
                    claim_expires_at = NULL,
                    next_retry_at = NULL,
                    last_error_code = COALESCE(last_error_code, 'session_stopped'),
                    updated_at = ?
                WHERE session_id = ? AND status IN ('pending', 'claimed')
                """,
                (now, session_id),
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

    def resolve_single_session_id(self) -> str | None:
        """Return the active session ID strictly when exactly one active session exists."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions WHERE status = 'active' LIMIT 2"
            ).fetchall()
            if len(rows) == 1:
                return str(rows[0]["session_id"])
            return None

    def resolve_idempotent_session_id(self, tool_name: str, idempotency_key: str) -> str | None:
        """Return the session ID bound to an already-recorded idempotency key."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT session_id FROM idempotency_records
                WHERE tool_name = ? AND idempotency_key = ? AND session_id IS NOT NULL
                LIMIT 1
                """,
                (tool_name, idempotency_key),
            ).fetchone()
            if row is not None and row["session_id"]:
                return str(row["session_id"])
            return None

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

    @staticmethod
    def _row_to_inbox_event(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "event_id": row["event_id"],
            "session_id": row["session_id"],
            "event_type": row["event_type"],
            "payload": json.loads(row["payload_json"]),
            "status": row["status"],
            "created_at": row["created_at"],
            "processed_at": row["processed_at"],
            "attempt_count": int(row["attempt_count"]),
            "max_attempts": int(row["max_attempts"]),
            "claim_owner": row["claim_owner"],
            "claimed_at": row["claimed_at"],
            "claim_expires_at": row["claim_expires_at"],
            "next_retry_at": row["next_retry_at"],
            "last_error_code": row["last_error_code"],
            "last_error": row["last_error"],
            "updated_at": row["updated_at"],
        }

    def get_inbox_event(self, event_id: str) -> dict[str, Any] | None:
        """Fetch one persisted inbox event by event_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM inbox_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            return self._row_to_inbox_event(row) if row is not None else None

    def claim_next_inbox_event(
        self,
        *,
        worker_id: str,
        session_id: str | None = None,
        lease_seconds: float = DEFAULT_INBOX_LEASE_SECONDS,
        now_iso: str | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim one eligible pending inbox event for an active session.

        SQLite claiming provides exclusive worker ownership per claim, not guaranteed
        exactly-once external side effects across crashes or lease expiry; downstream
        side effects must independently be idempotent.
        """
        clean_worker = _require_worker_id(worker_id)
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)):
            raise ValueError("lease_seconds must be a positive finite number.")
        lease_f = float(lease_seconds)
        if not math.isfinite(lease_f) or lease_f <= 0.0:
            raise ValueError("lease_seconds must be a positive finite number.")

        now_dt = _parse_utc_iso(now_iso, field_name="now_iso") if now_iso is not None else datetime.now(timezone.utc)
        now_str = _format_utc_iso(now_dt)
        expires_str = _format_utc_iso(now_dt + timedelta(seconds=lease_f))

        with self._connect(immediate=True) as conn:
            if session_id is not None:
                candidate = conn.execute(
                    """
                    SELECT e.event_id
                    FROM inbox_events e
                    JOIN sessions s ON s.session_id = e.session_id
                    WHERE s.status = 'active'
                      AND e.session_id = ?
                      AND e.status = 'pending'
                      AND (e.next_retry_at IS NULL OR e.next_retry_at <= ?)
                    ORDER BY COALESCE(e.next_retry_at, e.created_at) ASC, e.created_at ASC, e.rowid ASC
                    LIMIT 1
                    """,
                    (session_id, now_str),
                ).fetchone()
            else:
                candidate = conn.execute(
                    """
                    SELECT e.event_id
                    FROM inbox_events e
                    JOIN sessions s ON s.session_id = e.session_id
                    WHERE s.status = 'active'
                      AND e.status = 'pending'
                      AND (e.next_retry_at IS NULL OR e.next_retry_at <= ?)
                    ORDER BY COALESCE(e.next_retry_at, e.created_at) ASC, e.created_at ASC, e.rowid ASC
                    LIMIT 1
                    """,
                    (now_str,),
                ).fetchone()

            if candidate is None:
                return None

            event_id = str(candidate["event_id"])
            cursor = conn.execute(
                """
                UPDATE inbox_events
                SET status = 'claimed',
                    claim_owner = ?,
                    claimed_at = ?,
                    claim_expires_at = ?,
                    attempt_count = attempt_count + 1,
                    updated_at = ?
                WHERE event_id = ?
                  AND status = 'pending'
                  AND EXISTS (
                      SELECT 1 FROM sessions s
                      WHERE s.session_id = inbox_events.session_id AND s.status = 'active'
                  )
                """,
                (clean_worker, now_str, expires_str, now_str, event_id),
            )
            if cursor.rowcount != 1:
                return None

            claimed_row = conn.execute(
                "SELECT * FROM inbox_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            assert claimed_row is not None
            return self._row_to_inbox_event(claimed_row)

    def complete_inbox_event(
        self,
        event_id: str,
        *,
        worker_id: str,
        now_iso: str | None = None,
    ) -> dict[str, Any]:
        """Atomically mark a claimed event ``processed`` (idempotent on repeat completion)."""
        clean_worker = _require_worker_id(worker_id)
        now_str = _normalize_utc_iso(now_iso, field_name="now_iso")
        stopped_error_msg: str | None = None

        with self._connect(immediate=True) as conn:
            row = conn.execute(
                """
                SELECT e.*, s.status AS session_status
                FROM inbox_events e
                JOIN sessions s ON s.session_id = e.session_id
                WHERE e.event_id = ?
                """,
                (event_id,),
            ).fetchone()
            if row is None:
                raise InboxEventNotFoundError(f"Unknown inbox event_id: {event_id!r}")

            if row["status"] == "processed":
                return {
                    "event": self._row_to_inbox_event(row),
                    "completed": False,
                    "already_processed": True,
                }

            if row["session_status"] != "active" or row["status"] == "rejected":
                if row["status"] in ("pending", "claimed"):
                    conn.execute(
                        """
                        UPDATE inbox_events
                        SET status = 'rejected',
                            claim_owner = NULL,
                            claimed_at = NULL,
                            claim_expires_at = NULL,
                            next_retry_at = NULL,
                            last_error_code = COALESCE(last_error_code, 'session_stopped'),
                            updated_at = ?
                        WHERE event_id = ?
                        """,
                        (now_str, event_id),
                    )
                stopped_error_msg = (
                    f"Session {row['session_id']!r} is not active; cannot complete inbox event {event_id!r}."
                )
            else:
                if row["status"] != "claimed" or row["claim_owner"] != clean_worker:
                    raise InboxEventStateError(
                        f"Inbox event {event_id!r} cannot be completed by {clean_worker!r} "
                        f"(status={row['status']!r}, claim_owner={row['claim_owner']!r})."
                    )
                cursor = conn.execute(
                    """
                    UPDATE inbox_events
                    SET status = 'processed',
                        processed_at = ?,
                        claim_owner = NULL,
                        claimed_at = NULL,
                        claim_expires_at = NULL,
                        next_retry_at = NULL,
                        last_error_code = NULL,
                        last_error = NULL,
                        updated_at = ?
                    WHERE event_id = ?
                      AND status = 'claimed'
                      AND claim_owner = ?
                      AND EXISTS (
                          SELECT 1 FROM sessions s
                          WHERE s.session_id = inbox_events.session_id AND s.status = 'active'
                      )
                    """,
                    (now_str, now_str, event_id, clean_worker),
                )
                if cursor.rowcount != 1:
                    raise InboxEventStateError(f"Concurrent state change prevented completing {event_id!r}.")
                updated_row = conn.execute(
                    "SELECT * FROM inbox_events WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                assert updated_row is not None
                return {
                    "event": self._row_to_inbox_event(updated_row),
                    "completed": True,
                    "already_processed": False,
                }

        assert stopped_error_msg is not None
        raise SessionStoppedError(stopped_error_msg)

    def _sanitize_inbox_error(
        self,
        *,
        error_code: str,
        error_message: str | None,
        secrets: Sequence[str] = (),
    ) -> tuple[str, str | None]:
        raw_code = str(error_code).strip() if isinstance(error_code, str) else "processing_error"
        clean_code = str(self._sanitize_value(raw_code or "processing_error", secrets=secrets)).strip()
        clean_code = clean_code[:100] or "processing_error"
        if error_message is None:
            return clean_code, None
        clean_msg = str(self._sanitize_value(str(error_message), secrets=secrets)).replace("\x00", "")
        if len(clean_msg) > MAX_INBOX_ERROR_CHARS:
            clean_msg = clean_msg[:MAX_INBOX_ERROR_CHARS]
        return clean_code, clean_msg

    def fail_inbox_event(
        self,
        event_id: str,
        *,
        worker_id: str,
        error_code: str = "processing_error",
        error_message: str | None = None,
        retry_delay_seconds: float = 0.0,
        now_iso: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Record a safe error and requeue to ``pending`` if bounded attempts remain, else ``failed``."""
        clean_worker = _require_worker_id(worker_id)
        if isinstance(retry_delay_seconds, bool) or not isinstance(retry_delay_seconds, (int, float)):
            raise ValueError("retry_delay_seconds must be a finite non-negative number.")
        delay_f = float(retry_delay_seconds)
        if not math.isfinite(delay_f) or delay_f < 0.0:
            raise ValueError("retry_delay_seconds must be a finite non-negative number.")

        now_dt = _parse_utc_iso(now_iso, field_name="now_iso") if now_iso is not None else datetime.now(timezone.utc)
        now_str = _format_utc_iso(now_dt)
        clean_code, clean_msg = self._sanitize_inbox_error(
            error_code=error_code,
            error_message=error_message,
            secrets=secrets,
        )

        with self._connect(immediate=True) as conn:
            row = conn.execute(
                """
                SELECT e.*, s.status AS session_status
                FROM inbox_events e
                JOIN sessions s ON s.session_id = e.session_id
                WHERE e.event_id = ?
                """,
                (event_id,),
            ).fetchone()
            if row is None:
                raise InboxEventNotFoundError(f"Unknown inbox event_id: {event_id!r}")

            if row["session_status"] != "active" or row["status"] == "rejected":
                # Never allow a stopped/inactive session's event to return to pending.
                conn.execute(
                    """
                    UPDATE inbox_events
                    SET status = 'rejected',
                        claim_owner = NULL,
                        claimed_at = NULL,
                        claim_expires_at = NULL,
                        next_retry_at = NULL,
                        last_error_code = ?,
                        last_error = ?,
                        updated_at = ?
                    WHERE event_id = ?
                    """,
                    (clean_code, clean_msg, now_str, event_id),
                )
                updated_row = conn.execute(
                    "SELECT * FROM inbox_events WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                assert updated_row is not None
                return {"event": self._row_to_inbox_event(updated_row), "outcome": "rejected"}

            if row["status"] != "claimed" or row["claim_owner"] != clean_worker:
                raise InboxEventStateError(
                    f"Inbox event {event_id!r} cannot be failed by {clean_worker!r} "
                    f"(status={row['status']!r}, claim_owner={row['claim_owner']!r})."
                )

            if int(row["attempt_count"]) < int(row["max_attempts"]):
                next_status = "pending"
                next_retry_str: str | None = _format_utc_iso(now_dt + timedelta(seconds=delay_f))
                outcome = "requeued"
            else:
                next_status = "failed"
                next_retry_str = None
                outcome = "failed"

            conn.execute(
                """
                UPDATE inbox_events
                SET status = ?,
                    claim_owner = NULL,
                    claimed_at = NULL,
                    claim_expires_at = NULL,
                    next_retry_at = ?,
                    last_error_code = ?,
                    last_error = ?,
                    updated_at = ?
                WHERE event_id = ? AND status = 'claimed' AND claim_owner = ?
                """,
                (next_status, next_retry_str, clean_code, clean_msg, now_str, event_id, clean_worker),
            )
            updated_row = conn.execute(
                "SELECT * FROM inbox_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            assert updated_row is not None
            return {"event": self._row_to_inbox_event(updated_row), "outcome": outcome}

    def reclaim_stale_inbox_events(
        self,
        *,
        now_iso: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Recover expired ``claimed`` events after a worker crash without resetting attempt_count."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1.")
        now_str = _normalize_utc_iso(now_iso, field_name="now_iso")
        recovered: list[dict[str, Any]] = []

        with self._connect(immediate=True) as conn:
            stale_rows = conn.execute(
                """
                SELECT e.event_id, e.attempt_count, e.max_attempts, s.status AS session_status
                FROM inbox_events e
                JOIN sessions s ON s.session_id = e.session_id
                WHERE e.status = 'claimed'
                  AND e.claim_expires_at IS NOT NULL
                  AND e.claim_expires_at <= ?
                ORDER BY e.claim_expires_at ASC, e.rowid ASC
                LIMIT ?
                """,
                (now_str, limit),
            ).fetchall()

            for stale in stale_rows:
                ev_id = str(stale["event_id"])
                if stale["session_status"] != "active":
                    conn.execute(
                        """
                        UPDATE inbox_events
                        SET status = 'rejected',
                            claim_owner = NULL,
                            claimed_at = NULL,
                            claim_expires_at = NULL,
                            next_retry_at = NULL,
                            last_error_code = COALESCE(last_error_code, 'session_stopped'),
                            updated_at = ?
                        WHERE event_id = ? AND status = 'claimed'
                        """,
                        (now_str, ev_id),
                    )
                elif int(stale["attempt_count"]) < int(stale["max_attempts"]):
                    conn.execute(
                        """
                        UPDATE inbox_events
                        SET status = 'pending',
                            claim_owner = NULL,
                            claimed_at = NULL,
                            claim_expires_at = NULL,
                            next_retry_at = ?,
                            last_error_code = 'stale_claim_recovered',
                            updated_at = ?
                        WHERE event_id = ? AND status = 'claimed'
                        """,
                        (now_str, now_str, ev_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE inbox_events
                        SET status = 'failed',
                            claim_owner = NULL,
                            claimed_at = NULL,
                            claim_expires_at = NULL,
                            next_retry_at = NULL,
                            last_error_code = 'stale_claim_exhausted',
                            updated_at = ?
                        WHERE event_id = ? AND status = 'claimed'
                        """,
                        (now_str, ev_id),
                    )
                updated_row = conn.execute(
                    "SELECT * FROM inbox_events WHERE event_id = ?",
                    (ev_id,),
                ).fetchone()
                if updated_row is not None:
                    recovered.append(self._row_to_inbox_event(updated_row))

        return recovered

    def list_inbox_events(self, session_id: str) -> list[dict[str, Any]]:
        """List stored inbox events for a session."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM inbox_events WHERE session_id = ? ORDER BY created_at ASC, rowid ASC",
                (session_id,),
            ).fetchall()
            return [self._row_to_inbox_event(r) for r in rows]
