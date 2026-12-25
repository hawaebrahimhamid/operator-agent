"""Phase 4 durable persistence, three-scope memory, checkpoints, and transactional outbox.

Implements all eight Phase 4 persistence and memory components sharing the
existing SQLite WAL database alongside ``OperatorStore`` without modifying
Phase 2 tables:
1. Prospect memory (``prospect_memory``)
2. Work memory (``work_memory``)
3. Business memory (``business_memory``)
4. Append-only immutable event ledger (``event_ledger``)
5. Durable multi-step task checkpoints (``task_checkpoints``)
6. Transactional outbox for external side effects (``outbox_actions``)
7. Versioned replacement & protected forgetting (``replace_memory``, ``forget_memory``)
8. Commitment-preserving compaction (``compact_scope`` + ``memory_compactions``)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import sqlite3
from typing import Any
import uuid

from operator_agent.config import apply_text_scrubber, redact_text
from operator_agent.registries import RegistryBundle
from operator_agent.runtime_state import RuntimeStateRegistry, sanitize_for_persistence
from operator_agent.store import (
    OperatorStore,
    SessionNotFoundError,
    SessionStoppedError,
)

DURABLE_WORK_KINDS = frozenset({"approval", "booking", "pilot_order", "commitment"})
VALID_TASK_STATUSES = frozenset(
    {"pending", "in_progress", "waiting_approval", "completed", "failed", "cancelled"}
)


class MemoryError(RuntimeError):
    """Base error for Phase 4 persistence and memory operations."""


class ProtectedMemoryError(MemoryError):
    """Raised when attempting to forget or delete opt-outs, durable commitments, or audit history."""


class MemoryNotFoundError(MemoryError, LookupError):
    """Raised when a memory, task, or outbox record cannot be found."""


class MemoryConflictError(MemoryError):
    """Raised when an outbox idempotency_key is reused with conflicting payload."""


class TaskIncompleteError(MemoryError):
    """Raised when attempting to mark a task completed while steps or outbox actions remain unfinished."""


class OutboxReconciliationError(MemoryError):
    """Raised when an interrupted 'dispatching' outbox action requires reconciliation."""


class UnsafeRetryError(MemoryError):
    """Raised when attempting to retry a potentially non-idempotent outbox action without safety confirmation."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def _payload_hash(action_type: str, payload: Mapping[str, Any]) -> str:
    clean = sanitize_for_persistence({"action_type": action_type, "payload": dict(payload)})
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class OperatorMemoryStore:
    """SQLite WAL persistence engine for three-scope memory, ledger, checkpoints, and outbox."""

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
                CREATE TABLE IF NOT EXISTS prospect_memory (
                    entry_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    company_id TEXT NOT NULL,
                    prospect_id TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'forgotten')),
                    is_opt_out INTEGER NOT NULL DEFAULT 0 CHECK (is_opt_out IN (0, 1)),
                    durable INTEGER NOT NULL DEFAULT 0 CHECK (durable IN (0, 1)),
                    source TEXT NOT NULL,
                    ts_utc TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    superseded_by TEXT REFERENCES prospect_memory(entry_id),
                    forgotten_at TEXT,
                    forget_reason TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_prospect_lookup
                    ON prospect_memory(session_id, prospect_id, fact_key, status);
                CREATE INDEX IF NOT EXISTS idx_prospect_optout
                    ON prospect_memory(session_id, is_opt_out, status);

                CREATE TABLE IF NOT EXISTS work_memory (
                    entry_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    work_key TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    prospect_id TEXT,
                    product_id TEXT,
                    value_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'forgotten')),
                    durable INTEGER NOT NULL DEFAULT 0 CHECK (durable IN (0, 1)),
                    source TEXT NOT NULL,
                    ts_utc TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    superseded_by TEXT REFERENCES work_memory(entry_id),
                    forgotten_at TEXT,
                    forget_reason TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_work_lookup
                    ON work_memory(session_id, work_key, status);

                CREATE TABLE IF NOT EXISTS business_memory (
                    snapshot_id TEXT PRIMARY KEY,
                    bundle_hash TEXT NOT NULL UNIQUE,
                    owner_version TEXT NOT NULL,
                    product_versions_json TEXT NOT NULL,
                    agent_versions_json TEXT NOT NULL,
                    compiled_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('active', 'superseded')),
                    source TEXT NOT NULL,
                    ts_utc TEXT NOT NULL,
                    superseded_by TEXT REFERENCES business_memory(snapshot_id)
                );

                CREATE TABLE IF NOT EXISTS event_ledger (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    session_id TEXT NOT NULL,
                    scope TEXT NOT NULL CHECK (scope IN ('prospect', 'work', 'business', 'system')),
                    event_type TEXT NOT NULL,
                    entity_ref TEXT,
                    payload_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    ts_utc TEXT NOT NULL,
                    preserved_forever INTEGER NOT NULL DEFAULT 1 CHECK (preserved_forever = 1)
                );
                CREATE INDEX IF NOT EXISTS idx_ledger_session_seq
                    ON event_ledger(session_id, seq);

                CREATE TABLE IF NOT EXISTS task_checkpoints (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    target_key TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'in_progress', 'waiting_approval', 'completed', 'failed', 'cancelled')),
                    current_step TEXT NOT NULL,
                    completed_steps_json TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_task_session_status
                    ON task_checkpoints(session_id, status);

                CREATE TABLE IF NOT EXISTS outbox_actions (
                    outbox_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    task_id TEXT REFERENCES task_checkpoints(task_id),
                    idempotency_key TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'dispatching', 'needs_reconciliation', 'completed', 'failed', 'cancelled')),
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    dispatched_at TEXT,
                    completed_at TEXT,
                    UNIQUE (session_id, idempotency_key)
                );
                CREATE INDEX IF NOT EXISTS idx_outbox_session_status
                    ON outbox_actions(session_id, status);

                CREATE TABLE IF NOT EXISTS memory_compactions (
                    compaction_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    scope TEXT NOT NULL CHECK (scope IN ('prospect', 'work')),
                    entity_key TEXT NOT NULL,
                    summary_entry_id TEXT NOT NULL,
                    compacted_entry_ids_json TEXT NOT NULL,
                    preserved_entry_ids_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    ts_utc TEXT NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS prevent_event_ledger_delete
                BEFORE DELETE ON event_ledger
                BEGIN
                    SELECT RAISE(ABORT, 'event_ledger is append-only and cannot be deleted');
                END;

                CREATE TRIGGER IF NOT EXISTS prevent_event_ledger_update
                BEFORE UPDATE ON event_ledger
                BEGIN
                    SELECT RAISE(ABORT, 'event_ledger is immutable and cannot be updated');
                END;

                CREATE TRIGGER IF NOT EXISTS prevent_opt_out_delete
                BEFORE DELETE ON prospect_memory
                WHEN OLD.is_opt_out = 1
                BEGIN
                    SELECT RAISE(ABORT, 'opt-out suppression records cannot be deleted');
                END;
                """
            )

    def inspect_phase4_tables(self) -> list[str]:
        """Return existing Phase 4 table names in this SQLite database."""
        expected = {
            "prospect_memory",
            "work_memory",
            "business_memory",
            "event_ledger",
            "task_checkpoints",
            "outbox_actions",
            "memory_compactions",
        }
        with self._connect() as conn:
            found = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
        return sorted(expected & found)

    def _sanitize_json_str(self, value: Any, *, secrets: Sequence[str] = ()) -> str:
        eff = self._effective_secrets(secrets)
        cleaned = apply_text_scrubber(
            sanitize_for_persistence(value, secrets=eff),
            self._text_scrubber,
        )
        return json.dumps(cleaned, ensure_ascii=False, allow_nan=False)

    def _scrub_str(self, value: str, *, secrets: Sequence[str] = ()) -> str:
        cleaned = redact_text(str(value), secrets=self._effective_secrets(secrets))
        if self._text_scrubber is not None:
            cleaned = self._text_scrubber(cleaned)
        return cleaned

    def _append_ledger_tx(
        self,
        conn: sqlite3.Connection,
        *,
        session_id: str,
        scope: str,
        event_type: str,
        entity_ref: str | None,
        payload: Any,
        source: str,
        ts_utc: str | None = None,
        event_id: str | None = None,
        secrets: Sequence[str] = (),
    ) -> str:
        eid = event_id or _new_id("led")
        now = ts_utc or _utc_now_iso()
        payload_json = self._sanitize_json_str(payload, secrets=secrets)
        conn.execute(
            """
            INSERT INTO event_ledger (
                event_id, session_id, scope, event_type, entity_ref,
                payload_json, source, ts_utc, preserved_forever
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (eid, session_id, scope, event_type, entity_ref, payload_json, source, now),
        )
        return eid

    # -----------------------------------------------------------------------
    # 1. Event Ledger (Append-Only)
    # -----------------------------------------------------------------------

    def append_event(
        self,
        *,
        session_id: str,
        scope: str,
        event_type: str,
        payload: Mapping[str, Any] | Any,
        source: str,
        entity_ref: str | None = None,
        event_id: str | None = None,
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> str:
        """Append an immutable event to ``event_ledger`` without storing secrets."""
        with self._connect(immediate=True) as conn:
            return self._append_ledger_tx(
                conn,
                session_id=session_id,
                scope=scope,
                event_type=event_type,
                entity_ref=entity_ref,
                payload=dict(payload) if isinstance(payload, Mapping) else payload,
                source=source,
                ts_utc=ts_utc,
                event_id=event_id,
                secrets=secrets,
            )

    def list_event_ledger(
        self,
        session_id: str,
        *,
        scope: str | None = None,
        entity_ref: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM event_ledger WHERE session_id = ?"
        params: list[Any] = [session_id]
        if scope is not None:
            query += " AND scope = ?"
            params.append(scope)
        if entity_ref is not None:
            query += " AND entity_ref = ?"
            params.append(entity_ref)
        query += " ORDER BY seq ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [
                {
                    "seq": r["seq"],
                    "event_id": r["event_id"],
                    "session_id": r["session_id"],
                    "scope": r["scope"],
                    "event_type": r["event_type"],
                    "entity_ref": r["entity_ref"],
                    "payload": json.loads(r["payload_json"]),
                    "source": r["source"],
                    "ts_utc": r["ts_utc"],
                    "preserved_forever": bool(r["preserved_forever"]),
                }
                for r in rows
            ]

    # -----------------------------------------------------------------------
    # 2. Prospect Memory
    # -----------------------------------------------------------------------

    def write_prospect_memory(
        self,
        *,
        session_id: str,
        company_id: str,
        prospect_id: str,
        fact_key: str,
        value: Mapping[str, Any] | Any,
        source: str,
        is_opt_out: bool = False,
        durable: bool = False,
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Write a prospect-scope entry, recording lineage and ledger event."""
        now = ts_utc or _utc_now_iso()
        entry_id = _new_id("pm")
        effective_durable = True if is_opt_out else durable
        val_json = self._sanitize_json_str(value, secrets=secrets)
        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO prospect_memory (
                    entry_id, session_id, company_id, prospect_id, fact_key,
                    value_json, status, is_opt_out, durable, source, ts_utc, version
                ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, 1)
                """,
                (
                    entry_id,
                    session_id,
                    company_id,
                    prospect_id,
                    fact_key,
                    val_json,
                    1 if is_opt_out else 0,
                    1 if effective_durable else 0,
                    source,
                    now,
                ),
            )
            self._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="prospect",
                event_type="prospect.opt_out_recorded" if is_opt_out else "prospect.memory_written",
                entity_ref=prospect_id,
                payload={"entry_id": entry_id, "fact_key": fact_key, "is_opt_out": is_opt_out},
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            row = conn.execute("SELECT * FROM prospect_memory WHERE entry_id = ?", (entry_id,)).fetchone()
            assert row is not None
            return self._row_to_prospect_dict(row)

    def record_opt_out(
        self,
        *,
        session_id: str,
        company_id: str,
        prospect_id: str,
        reason: str,
        source: str,
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
        opt_out_scope: str = "contact",
        recipient_handle: str | None = None,
        channel: str | None = None,
    ) -> dict[str, Any]:
        """Persist a permanent contact- or account-level opt-out suppression record."""
        if opt_out_scope not in {"contact", "account"}:
            raise ValueError(f"opt_out_scope must be 'contact' or 'account', got {opt_out_scope!r}.")
        clean_handle = (
            recipient_handle.strip().lower()
            if isinstance(recipient_handle, str) and recipient_handle.strip()
            else None
        )
        return self.write_prospect_memory(
            session_id=session_id,
            company_id=company_id,
            prospect_id=prospect_id,
            fact_key="opt_out",
            value={
                "opted_out": True,
                "scope": opt_out_scope,
                "company_id": company_id,
                "prospect_id": prospect_id,
                "recipient_handle": clean_handle,
                "channel": channel,
                "reason": self._scrub_str(reason, secrets=secrets),
            },
            source=source,
            is_opt_out=True,
            durable=True,
            ts_utc=ts_utc,
            secrets=secrets,
        )

    def is_prospect_opted_out(self, session_id: str, prospect_id: str) -> bool:
        """Return True whenever an active or superseded opt-out suppression exists."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM prospect_memory
                WHERE session_id = ? AND prospect_id = ? AND is_opt_out = 1
                LIMIT 1
                """,
                (session_id, prospect_id),
            ).fetchone()
            return row is not None

    def is_contact_or_company_opted_out(
        self,
        session_id: str,
        *,
        prospect_id: str | None = None,
        company_id: str | None = None,
        recipient_handle: str | None = None,
    ) -> dict[str, Any] | None:
        """Check contact & account opt-outs cleanly across channels and sessions.

        - Within ``session_id``: matches ``prospect_id``, normalized ``recipient_handle``,
          or same-session ``company_id`` account suppression.
        - Across OTHER sessions: NEVER assumes ``prospect_id`` is globally unique; matches
          ONLY normalized ``recipient_handle`` (contact-level across channels) OR verified
          non-empty ``company_id`` (account-level).
        """
        norm_handle = (
            recipient_handle.strip().lower()
            if isinstance(recipient_handle, str) and recipient_handle.strip()
            else None
        )
        norm_company = (
            company_id.strip()
            if isinstance(company_id, str) and company_id.strip() and company_id.strip().lower() != "unknown"
            else None
        )
        with self._connect() as conn:
            verified_company_ids: set[str] = set()
            if norm_company:
                verified_company_ids.add(norm_company)
            if isinstance(prospect_id, str) and prospect_id.strip():
                comp_rows = conn.execute(
                    "SELECT DISTINCT company_id FROM prospect_memory WHERE session_id = ? AND prospect_id = ?",
                    (session_id, prospect_id.strip()),
                ).fetchall()
                for cr in comp_rows:
                    cid = str(cr["company_id"]).strip() if cr["company_id"] else ""
                    if cid and cid.lower() != "unknown":
                        verified_company_ids.add(cid)
            if norm_handle is not None:
                all_prospect_rows = conn.execute(
                    "SELECT company_id, value_json FROM prospect_memory WHERE status IN ('active', 'superseded')"
                ).fetchall()
                for pr in all_prospect_rows:
                    try:
                        pval = json.loads(pr["value_json"])
                    except Exception:
                        continue
                    if isinstance(pval, dict):
                        ph = pval.get("recipient_handle")
                        if isinstance(ph, str) and ph.strip().lower() == norm_handle:
                            cid = str(pr["company_id"]).strip() if pr["company_id"] else ""
                            if cid and cid.lower() != "unknown":
                                verified_company_ids.add(cid)

            opt_rows = conn.execute(
                """
                SELECT * FROM prospect_memory
                WHERE is_opt_out = 1
                ORDER BY ts_utc ASC, rowid ASC
                """
            ).fetchall()

            for r in opt_rows:
                val = json.loads(r["value_json"])
                scope = str(val.get("scope") or "contact")
                row_handle = (
                    str(val["recipient_handle"]).strip().lower()
                    if val.get("recipient_handle")
                    else None
                )
                same_session = r["session_id"] == session_id
                row_company = str(r["company_id"]).strip() if r["company_id"] else ""

                # Contact suppression: same-session prospect_id OR normalized recipient_handle across any session/channel.
                if same_session and prospect_id and r["prospect_id"] == prospect_id:
                    return {
                        "opted_out": True,
                        "scope": scope,
                        "match_by": "prospect_id",
                        "entry_id": r["entry_id"],
                        "company_id": r["company_id"],
                        "prospect_id": r["prospect_id"],
                        "cross_session": False,
                    }
                if norm_handle and row_handle and row_handle == norm_handle:
                    return {
                        "opted_out": True,
                        "scope": scope,
                        "match_by": "recipient_handle",
                        "entry_id": r["entry_id"],
                        "company_id": r["company_id"],
                        "prospect_id": r["prospect_id"],
                        "cross_session": not same_session,
                    }
                # Account suppression: matches verified company_id (never unknown/empty) across sessions & channels.
                if scope == "account" and row_company and row_company in verified_company_ids:
                    return {
                        "opted_out": True,
                        "scope": "account",
                        "match_by": "company_id",
                        "entry_id": r["entry_id"],
                        "company_id": r["company_id"],
                        "prospect_id": r["prospect_id"],
                        "cross_session": not same_session,
                    }
        return None

    def record_outbound_contact(
        self,
        *,
        session_id: str,
        company_id: str,
        prospect_id: str,
        action_type: str,
        sent_at_utc: str | None = None,
        recipient_handle: str | None = None,
        channel: str | None = None,
        source: str = "outbox_dispatcher",
    ) -> dict[str, Any]:
        """Record a verified completed outbound send for tamper-resistant cadence checks."""
        ts = sent_at_utc or _utc_now_iso()
        clean_handle = (
            recipient_handle.strip().lower()
            if isinstance(recipient_handle, str) and recipient_handle.strip()
            else None
        )
        return self.write_prospect_memory(
            session_id=session_id,
            company_id=company_id,
            prospect_id=prospect_id,
            fact_key="outbound_contact",
            value={
                "action_type": action_type,
                "sent_at_utc": ts,
                "recipient_handle": clean_handle,
                "channel": channel,
                "complete": True,
            },
            source=source,
            ts_utc=ts,
        )

    def mark_cadence_history_incomplete(
        self,
        *,
        session_id: str,
        company_id: str,
        prospect_id: str,
        reason: str,
        recipient_handle: str | None = None,
        source: str = "cadence_sync",
    ) -> dict[str, Any]:
        """Mark a contact's outbound cadence history incomplete so policy fails closed."""
        clean_handle = (
            recipient_handle.strip().lower()
            if isinstance(recipient_handle, str) and recipient_handle.strip()
            else None
        )
        return self.write_prospect_memory(
            session_id=session_id,
            company_id=company_id,
            prospect_id=prospect_id,
            fact_key="cadence_history_status",
            value={
                "complete": False,
                "reason": self._scrub_str(reason),
                "recipient_handle": clean_handle,
            },
            source=source,
        )

    def verify_cadence_evidence(
        self,
        session_id: str,
        *,
        prospect_id: str | None = None,
        recipient_handle: str | None = None,
        min_days: float = 3.0,
        now_utc: str | None = None,
        require_prior_contact: bool = False,
        outbound_action_types: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Deterministically evaluate outbound cadence from persisted SQLite records only."""
        norm_prospect = prospect_id.strip() if isinstance(prospect_id, str) and prospect_id.strip() else None
        norm_handle = (
            recipient_handle.strip().lower()
            if isinstance(recipient_handle, str) and recipient_handle.strip()
            else None
        )
        if norm_prospect is None and norm_handle is None:
            return {
                "allowed": False,
                "code": "cadence_evidence_incomplete",
                "reason": "Cadence cannot be verified without a concrete prospect_id or recipient_handle.",
            }

        def _parse_ts(raw: Any) -> datetime | None:
            if not isinstance(raw, str) or not raw.strip():
                return None
            try:
                norm = raw.strip()
                if norm.endswith("Z"):
                    norm = norm[:-1] + "+00:00"
                dt = datetime.fromisoformat(norm)
                return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
            except Exception:
                return None

        now_dt = _parse_ts(now_utc) or datetime.now(timezone.utc)
        outbound_set = set(outbound_action_types)

        with self._connect() as conn:
            # 1. Fail closed if cadence history is flagged incomplete for this contact
            status_rows = conn.execute(
                """
                SELECT session_id, prospect_id, value_json FROM prospect_memory
                WHERE fact_key = 'cadence_history_status' AND status = 'active'
                """
            ).fetchall()
            for sr in status_rows:
                try:
                    sval = json.loads(sr["value_json"])
                except Exception:
                    return {
                        "allowed": False,
                        "code": "cadence_evidence_incomplete",
                        "reason": "Corrupt cadence_history_status record; failing closed.",
                    }
                sr_handle = (
                    str(sval.get("recipient_handle")).strip().lower()
                    if sval.get("recipient_handle")
                    else None
                )
                matches = (sr["session_id"] == session_id and norm_prospect and sr["prospect_id"] == norm_prospect) or (
                    norm_handle is not None and sr_handle == norm_handle
                )
                if matches and not bool(sval.get("complete", False)):
                    return {
                        "allowed": False,
                        "code": "cadence_evidence_incomplete",
                        "reason": f"Outbound history marked incomplete: {sval.get('reason') or 'unverified'}.",
                    }

            # 2. Scan outbox_actions for ambiguous in-flight / needs_reconciliation or completed outbound sends
            if outbound_set:
                outbox_rows = conn.execute("SELECT * FROM outbox_actions").fetchall()
                prior_timestamps: list[datetime] = []
                for ob in outbox_rows:
                    if ob["action_type"] not in outbound_set:
                        continue
                    try:
                        opay = json.loads(ob["payload_json"])
                    except Exception:
                        return {
                            "allowed": False,
                            "code": "cadence_evidence_incomplete",
                            "reason": f"Malformed payload_json on outbox action {ob['outbox_id']!r}; failing closed.",
                        }
                    if not isinstance(opay, dict):
                        return {
                            "allowed": False,
                            "code": "cadence_evidence_incomplete",
                            "reason": f"Non-object payload_json on outbox action {ob['outbox_id']!r}; failing closed.",
                        }
                    ob_prospect = str(opay.get("prospect_id")).strip() if opay.get("prospect_id") else None
                    raw_h = opay.get("recipient_handle") or opay.get("to")
                    ob_handle = str(raw_h).strip().lower() if isinstance(raw_h, str) and raw_h.strip() else None
                    matches = (ob["session_id"] == session_id and norm_prospect and ob_prospect == norm_prospect) or (
                        norm_handle is not None and ob_handle == norm_handle
                    )
                    if not matches:
                        continue
                    if ob["status"] in {"dispatching", "needs_reconciliation"}:
                        return {
                            "allowed": False,
                            "code": "cadence_evidence_incomplete",
                            "reason": f"Ambiguous outbound action {ob['outbox_id']!r} ({ob['status']}); failing closed.",
                        }
                    if ob["status"] == "completed":
                        dt = _parse_ts(ob["completed_at"])
                        if dt is None:
                            return {
                                "allowed": False,
                                "code": "cadence_evidence_incomplete",
                                "reason": f"Completed outbound action {ob['outbox_id']!r} lacks valid completed_at timestamp.",
                            }
                        prior_timestamps.append(dt)
            else:
                prior_timestamps = []

            # 3. Also inspect prospect_memory outbound_contact logs
            oc_rows = conn.execute(
                """
                SELECT session_id, prospect_id, value_json, ts_utc FROM prospect_memory
                WHERE fact_key = 'outbound_contact' AND status = 'active'
                """
            ).fetchall()
            for ocr in oc_rows:
                try:
                    oval = json.loads(ocr["value_json"])
                except Exception:
                    return {
                        "allowed": False,
                        "code": "cadence_evidence_incomplete",
                        "reason": "Corrupt outbound_contact record; failing closed.",
                    }
                oc_handle = (
                    str(oval.get("recipient_handle")).strip().lower()
                    if oval.get("recipient_handle")
                    else None
                )
                matches = (ocr["session_id"] == session_id and norm_prospect and ocr["prospect_id"] == norm_prospect) or (
                    norm_handle is not None and oc_handle == norm_handle
                )
                if not matches:
                    continue
                if oval.get("complete") is False:
                    return {
                        "allowed": False,
                        "code": "cadence_evidence_incomplete",
                        "reason": "Incomplete outbound_contact history record.",
                    }
                dt = _parse_ts(oval.get("sent_at_utc") or ocr["ts_utc"])
                if dt is None:
                    return {
                        "allowed": False,
                        "code": "cadence_evidence_incomplete",
                        "reason": "Outbound_contact record lacks valid sent_at_utc timestamp.",
                    }
                prior_timestamps.append(dt)

        if not prior_timestamps:
            if require_prior_contact:
                return {
                    "allowed": False,
                    "code": "cadence_followup_without_initial_contact",
                    "reason": "Follow-up blocked: no verified prior outbound contact exists.",
                }
            return {
                "allowed": True,
                "code": "cadence_first_contact_allowed",
                "reason": "No prior outbound contact exists and history is complete; first contact allowed.",
                "prior_outbound_count": 0,
                "elapsed_days": None,
            }

        latest_ts = max(prior_timestamps)
        elapsed_days = (now_dt - latest_ts).total_seconds() / 86400.0
        if elapsed_days < min_days:
            return {
                "allowed": False,
                "code": "cadence_limit_violated",
                "reason": (
                    f"Outbound blocked by cadence limit: latest contact was {elapsed_days:.2f} days ago "
                    f"(minimum cadence is {min_days} days)."
                ),
                "prior_outbound_count": len(prior_timestamps),
                "elapsed_days": elapsed_days,
            }
        return {
            "allowed": True,
            "code": "cadence_verified_ok",
            "reason": f"Verified outbound cadence ({elapsed_days:.2f} >= {min_days} days).",
            "prior_outbound_count": len(prior_timestamps),
            "elapsed_days": elapsed_days,
        }

    def list_prospect_memory(
        self,
        session_id: str,
        *,
        prospect_id: str | None = None,
        include_superseded: bool = False,
        include_forgotten: bool = False,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM prospect_memory WHERE session_id = ?"
        params: list[Any] = [session_id]
        if prospect_id is not None:
            query += " AND prospect_id = ?"
            params.append(prospect_id)
        allowed = ["'active'"]
        if include_superseded:
            allowed.append("'superseded'")
        if include_forgotten:
            allowed.append("'forgotten'")
        query += f" AND status IN ({', '.join(allowed)}) ORDER BY ts_utc ASC, rowid ASC"
        with self._connect() as conn:
            return [self._row_to_prospect_dict(r) for r in conn.execute(query, params).fetchall()]

    @staticmethod
    def _row_to_prospect_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "entry_id": row["entry_id"],
            "session_id": row["session_id"],
            "company_id": row["company_id"],
            "prospect_id": row["prospect_id"],
            "fact_key": row["fact_key"],
            "value": json.loads(row["value_json"]),
            "status": row["status"],
            "is_opt_out": bool(row["is_opt_out"]),
            "durable": bool(row["durable"]),
            "source": row["source"],
            "ts_utc": row["ts_utc"],
            "version": row["version"],
            "superseded_by": row["superseded_by"],
            "forgotten_at": row["forgotten_at"],
            "forget_reason": row["forget_reason"],
        }

    # -----------------------------------------------------------------------
    # 3. Work Memory
    # -----------------------------------------------------------------------

    def write_work_memory(
        self,
        *,
        session_id: str,
        work_key: str,
        kind: str,
        value: Mapping[str, Any] | Any,
        source: str,
        prospect_id: str | None = None,
        product_id: str | None = None,
        durable: bool | None = None,
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Write a work-scope entry; approvals, bookings, pilots, and commitments default durable=True."""
        now = ts_utc or _utc_now_iso()
        entry_id = _new_id("wm")
        effective_durable = (kind in DURABLE_WORK_KINDS) if durable is None else durable
        val_json = self._sanitize_json_str(value, secrets=secrets)
        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO work_memory (
                    entry_id, session_id, work_key, kind, prospect_id, product_id,
                    value_json, status, durable, source, ts_utc, version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, 1)
                """,
                (
                    entry_id,
                    session_id,
                    work_key,
                    kind,
                    prospect_id,
                    product_id,
                    val_json,
                    1 if effective_durable else 0,
                    source,
                    now,
                ),
            )
            self._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="work",
                event_type="work.memory_written",
                entity_ref=work_key,
                payload={"entry_id": entry_id, "kind": kind, "durable": effective_durable},
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            row = conn.execute("SELECT * FROM work_memory WHERE entry_id = ?", (entry_id,)).fetchone()
            assert row is not None
            return self._row_to_work_dict(row)

    def list_work_memory(
        self,
        session_id: str,
        *,
        work_key: str | None = None,
        kind: str | None = None,
        include_superseded: bool = False,
        include_forgotten: bool = False,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM work_memory WHERE session_id = ?"
        params: list[Any] = [session_id]
        if work_key is not None:
            query += " AND work_key = ?"
            params.append(work_key)
        if kind is not None:
            query += " AND kind = ?"
            params.append(kind)
        allowed = ["'active'"]
        if include_superseded:
            allowed.append("'superseded'")
        if include_forgotten:
            allowed.append("'forgotten'")
        query += f" AND status IN ({', '.join(allowed)}) ORDER BY ts_utc ASC, rowid ASC"
        with self._connect() as conn:
            return [self._row_to_work_dict(r) for r in conn.execute(query, params).fetchall()]

    @staticmethod
    def _row_to_work_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "entry_id": row["entry_id"],
            "session_id": row["session_id"],
            "work_key": row["work_key"],
            "kind": row["kind"],
            "prospect_id": row["prospect_id"],
            "product_id": row["product_id"],
            "value": json.loads(row["value_json"]),
            "status": row["status"],
            "durable": bool(row["durable"]),
            "source": row["source"],
            "ts_utc": row["ts_utc"],
            "version": row["version"],
            "superseded_by": row["superseded_by"],
            "forgotten_at": row["forgotten_at"],
            "forget_reason": row["forget_reason"],
        }

    # -----------------------------------------------------------------------
    # 4. Business Memory (Registry Snapshot Sync & Versioning)
    # -----------------------------------------------------------------------

    def _sync_business_memory_tx(
        self,
        conn: sqlite3.Connection,
        bundle: RegistryBundle,
        *,
        session_id: str | None = None,
        source: str = "registry_loader",
        ts_utc: str | None = None,
    ) -> dict[str, Any]:
        """Persist validated RegistryBundle inside caller-owned transaction (no nested connect)."""
        now = ts_utc or _utc_now_iso()
        compiled = {
            "owner": bundle.owner.model_dump(mode="json"),
            "products": {pid: bundle.products[pid].model_dump(mode="json") for pid in sorted(bundle.products)},
            "agents": {
                aid: {
                    "agent_id": bundle.agents[aid].agent_id,
                    "version": bundle.agents[aid].version,
                    "role": bundle.agents[aid].role,
                }
                for aid in sorted(bundle.agents)
            },
        }
        compiled_json = self._sanitize_json_str(compiled)
        prod_vers_json = json.dumps(dict(bundle.version_info.product_versions), sort_keys=True)
        agent_vers_json = json.dumps(dict(bundle.version_info.agent_versions), sort_keys=True)
        bundle_hash = bundle.version_info.bundle_hash

        existing_same = conn.execute(
            "SELECT * FROM business_memory WHERE bundle_hash = ?",
            (bundle_hash,),
        ).fetchone()
        if existing_same is not None:
            if existing_same["status"] != "active":
                prev_actives = conn.execute(
                    "SELECT snapshot_id FROM business_memory WHERE status = 'active'"
                ).fetchall()
                for prev in prev_actives:
                    conn.execute(
                        "UPDATE business_memory SET status = 'superseded', superseded_by = ? WHERE snapshot_id = ?",
                        (existing_same["snapshot_id"], prev["snapshot_id"]),
                    )
                conn.execute(
                    "UPDATE business_memory SET status = 'active', superseded_by = NULL WHERE snapshot_id = ?",
                    (existing_same["snapshot_id"],),
                )
                existing_same = conn.execute(
                    "SELECT * FROM business_memory WHERE snapshot_id = ?",
                    (existing_same["snapshot_id"],),
                ).fetchone()
                assert existing_same is not None
            return self._row_to_business_dict(existing_same)

        snapshot_id = _new_id("bm")
        prev_active = conn.execute(
            "SELECT snapshot_id FROM business_memory WHERE status = 'active'"
        ).fetchall()
        conn.execute(
            """
            INSERT INTO business_memory (
                snapshot_id, bundle_hash, owner_version,
                product_versions_json, agent_versions_json, compiled_json,
                status, source, ts_utc, superseded_by
            ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, NULL)
            """,
            (
                snapshot_id,
                bundle_hash,
                bundle.version_info.owner_version,
                prod_vers_json,
                agent_vers_json,
                compiled_json,
                source,
                now,
            ),
        )
        for prev in prev_active:
            conn.execute(
                "UPDATE business_memory SET status = 'superseded', superseded_by = ? WHERE snapshot_id = ?",
                (snapshot_id, prev["snapshot_id"]),
            )
        if session_id is not None:
            self._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="business",
                event_type="business.registry_synced",
                entity_ref=snapshot_id,
                payload={"bundle_hash": bundle_hash, "owner_version": bundle.version_info.owner_version},
                source=source,
                ts_utc=now,
            )
        row = conn.execute("SELECT * FROM business_memory WHERE snapshot_id = ?", (snapshot_id,)).fetchone()
        assert row is not None
        return self._row_to_business_dict(row)

    def sync_business_memory(
        self,
        bundle: RegistryBundle,
        *,
        session_id: str | None = None,
        source: str = "registry_loader",
        ts_utc: str | None = None,
    ) -> dict[str, Any]:
        """Persist current validated RegistryBundle as the active business snapshot."""
        with self._connect(immediate=True) as conn:
            return self._sync_business_memory_tx(
                conn,
                bundle,
                session_id=session_id,
                source=source,
                ts_utc=ts_utc,
            )

    def get_active_business_memory(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM business_memory WHERE status = 'active' ORDER BY ts_utc DESC, rowid DESC LIMIT 1"
            ).fetchone()
            return self._row_to_business_dict(row) if row is not None else None

    def list_business_memory_history(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM business_memory ORDER BY ts_utc ASC, rowid ASC").fetchall()
            return [self._row_to_business_dict(r) for r in rows]

    @staticmethod
    def _row_to_business_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "snapshot_id": row["snapshot_id"],
            "bundle_hash": row["bundle_hash"],
            "owner_version": row["owner_version"],
            "product_versions": json.loads(row["product_versions_json"]),
            "agent_versions": json.loads(row["agent_versions_json"]),
            "compiled": json.loads(row["compiled_json"]),
            "status": row["status"],
            "source": row["source"],
            "ts_utc": row["ts_utc"],
            "superseded_by": row["superseded_by"],
        }

    # -----------------------------------------------------------------------
    # 5. Memory Replacement and Protected Forgetting
    # -----------------------------------------------------------------------

    def replace_memory(
        self,
        scope: str,
        entry_id: str,
        new_value: Mapping[str, Any] | Any,
        *,
        source: str,
        durable: bool | None = None,
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Supersede an active prospect/work record without losing lineage."""
        if scope not in {"prospect", "work"}:
            raise ProtectedMemoryError(f"Scope {scope!r} does not support direct agent replacement.")
        now = ts_utc or _utc_now_iso()
        table = "prospect_memory" if scope == "prospect" else "work_memory"
        val_json = self._sanitize_json_str(new_value, secrets=secrets)
        new_id = _new_id("pm" if scope == "prospect" else "wm")

        with self._connect(immediate=True) as conn:
            old = conn.execute(f"SELECT * FROM {table} WHERE entry_id = ?", (entry_id,)).fetchone()
            if old is None:
                raise MemoryNotFoundError(f"Unknown {scope} entry_id: {entry_id!r}")
            if old["status"] == "superseded" and old["superseded_by"] is not None:
                raise MemoryConflictError(f"{scope} entry {entry_id!r} was already superseded.")

            new_version = int(old["version"]) + 1
            if scope == "prospect":
                # Opt-out protection can never be weakened via replacement.
                keep_opt_out = int(old["is_opt_out"])
                eff_durable = 1 if keep_opt_out else (int(old["durable"]) if durable is None else int(durable))
                conn.execute(
                    """
                    INSERT INTO prospect_memory (
                        entry_id, session_id, company_id, prospect_id, fact_key,
                        value_json, status, is_opt_out, durable, source, ts_utc, version
                    ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        old["session_id"],
                        old["company_id"],
                        old["prospect_id"],
                        old["fact_key"],
                        val_json,
                        keep_opt_out,
                        eff_durable,
                        source,
                        now,
                        new_version,
                    ),
                )
                entity_ref = old["prospect_id"]
            else:
                eff_durable = int(old["durable"]) if durable is None else int(durable)
                if old["kind"] in DURABLE_WORK_KINDS:
                    eff_durable = 1
                conn.execute(
                    """
                    INSERT INTO work_memory (
                        entry_id, session_id, work_key, kind, prospect_id, product_id,
                        value_json, status, durable, source, ts_utc, version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        old["session_id"],
                        old["work_key"],
                        old["kind"],
                        old["prospect_id"],
                        old["product_id"],
                        val_json,
                        eff_durable,
                        source,
                        now,
                        new_version,
                    ),
                )
                entity_ref = old["work_key"]

            conn.execute(
                f"UPDATE {table} SET status = 'superseded', superseded_by = ? WHERE entry_id = ?",
                (new_id, entry_id),
            )
            self._append_ledger_tx(
                conn,
                session_id=old["session_id"],
                scope=scope,
                event_type=f"{scope}.memory_replaced",
                entity_ref=entity_ref,
                payload={"old_entry_id": entry_id, "new_entry_id": new_id, "version": new_version},
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            created = conn.execute(f"SELECT * FROM {table} WHERE entry_id = ?", (new_id,)).fetchone()
            assert created is not None
            return self._row_to_prospect_dict(created) if scope == "prospect" else self._row_to_work_dict(created)

    def forget_memory(
        self,
        scope: str,
        entry_id: str,
        *,
        reason: str,
        source: str,
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Tombstone non-protected memory while preserving opt-out and durable audit records."""
        if scope == "business":
            raise ProtectedMemoryError("business memory entries cannot be forgotten.")
        if scope not in {"prospect", "work"}:
            raise ProtectedMemoryError(f"Unsupported scope for forgetting: {scope!r}")

        now = ts_utc or _utc_now_iso()
        clean_reason = self._scrub_str(reason, secrets=secrets)
        table = "prospect_memory" if scope == "prospect" else "work_memory"

        with self._connect(immediate=True) as conn:
            row = conn.execute(f"SELECT * FROM {table} WHERE entry_id = ?", (entry_id,)).fetchone()
            if row is None:
                raise MemoryNotFoundError(f"Unknown {scope} entry_id: {entry_id!r}")
            if scope == "prospect" and int(row["is_opt_out"]) == 1:
                raise ProtectedMemoryError(
                    f"Opt-out suppression record {entry_id!r} cannot be forgotten."
                )
            if int(row["durable"]) == 1:
                raise ProtectedMemoryError(
                    f"Durable {scope} commitment/approval {entry_id!r} cannot be forgotten."
                )

            conn.execute(
                f"UPDATE {table} SET status = 'forgotten', forgotten_at = ?, forget_reason = ? WHERE entry_id = ?",
                (now, clean_reason, entry_id),
            )
            entity_ref = row["prospect_id"] if scope == "prospect" else row["work_key"]
            self._append_ledger_tx(
                conn,
                session_id=row["session_id"],
                scope=scope,
                event_type=f"{scope}.memory_forgotten",
                entity_ref=entity_ref,
                payload={"entry_id": entry_id, "reason": clean_reason},
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            updated = conn.execute(f"SELECT * FROM {table} WHERE entry_id = ?", (entry_id,)).fetchone()
            assert updated is not None
            return self._row_to_prospect_dict(updated) if scope == "prospect" else self._row_to_work_dict(updated)

    # -----------------------------------------------------------------------
    # 6. Commitment-Preserving Compaction
    # -----------------------------------------------------------------------

    def compact_scope(
        self,
        *,
        session_id: str,
        scope: str,
        entity_key: str,
        summary_text: str,
        source: str = "compactor",
        keep_recent_non_durable: int = 0,
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Compact stale non-durable chatter while keeping opt-outs & durable commitments intact."""
        if scope not in {"prospect", "work"}:
            raise ProtectedMemoryError(f"Compaction is only supported for 'prospect' or 'work', got {scope!r}.")
        if keep_recent_non_durable < 0:
            raise ValueError("keep_recent_non_durable must be >= 0.")

        now = ts_utc or _utc_now_iso()
        clean_summary = self._scrub_str(summary_text, secrets=secrets)
        table = "prospect_memory" if scope == "prospect" else "work_memory"
        key_col = "prospect_id" if scope == "prospect" else "work_key"

        with self._connect(immediate=True) as conn:
            rows = conn.execute(
                f"SELECT * FROM {table} WHERE session_id = ? AND {key_col} = ? AND status = 'active' ORDER BY ts_utc ASC, rowid ASC",
                (session_id, entity_key),
            ).fetchall()

            preserved: list[sqlite3.Row] = []
            eligible_non_durable: list[sqlite3.Row] = []
            for r in rows:
                is_protected = bool(r["durable"]) or (scope == "prospect" and bool(r["is_opt_out"]))
                if scope == "work" and r["kind"] in DURABLE_WORK_KINDS:
                    is_protected = True
                if is_protected:
                    preserved.append(r)
                else:
                    eligible_non_durable.append(r)

            if keep_recent_non_durable > 0:
                to_compact = eligible_non_durable[:-keep_recent_non_durable]
                kept_recent = eligible_non_durable[-keep_recent_non_durable:]
            else:
                to_compact = eligible_non_durable
                kept_recent = []

            preserved_ids = [r["entry_id"] for r in [*preserved, *kept_recent]]
            compacted_ids = [r["entry_id"] for r in to_compact]

            summary_id = _new_id("cmp_sum")
            summary_payload = {
                "compacted_summary": clean_summary,
                "compacted_count": len(compacted_ids),
                "preserved_entry_ids": preserved_ids,
            }
            summary_json = self._sanitize_json_str(summary_payload, secrets=secrets)

            if scope == "prospect":
                company_id = rows[0]["company_id"] if rows else "unknown"
                conn.execute(
                    """
                    INSERT INTO prospect_memory (
                        entry_id, session_id, company_id, prospect_id, fact_key,
                        value_json, status, is_opt_out, durable, source, ts_utc, version
                    ) VALUES (?, ?, ?, ?, 'compacted_summary', ?, 'active', 0, 0, ?, ?, 1)
                    """,
                    (summary_id, session_id, company_id, entity_key, summary_json, source, now),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO work_memory (
                        entry_id, session_id, work_key, kind, prospect_id, product_id,
                        value_json, status, durable, source, ts_utc, version
                    ) VALUES (?, ?, ?, 'compacted_summary', NULL, NULL, ?, 'active', 0, ?, ?, 1)
                    """,
                    (summary_id, session_id, entity_key, summary_json, source, now),
                )

            for row in to_compact:
                conn.execute(
                    f"UPDATE {table} SET status = 'superseded', superseded_by = ? WHERE entry_id = ?",
                    (summary_id, row["entry_id"]),
                )

            compaction_id = _new_id("cmp")
            conn.execute(
                """
                INSERT INTO memory_compactions (
                    compaction_id, session_id, scope, entity_key, summary_entry_id,
                    compacted_entry_ids_json, preserved_entry_ids_json, source, ts_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    compaction_id,
                    session_id,
                    scope,
                    entity_key,
                    summary_id,
                    json.dumps(compacted_ids),
                    json.dumps(preserved_ids),
                    source,
                    now,
                ),
            )
            self._append_ledger_tx(
                conn,
                session_id=session_id,
                scope=scope,
                event_type=f"{scope}.memory_compacted",
                entity_ref=entity_key,
                payload={
                    "compaction_id": compaction_id,
                    "summary_entry_id": summary_id,
                    "compacted_entry_ids": compacted_ids,
                    "preserved_entry_ids": preserved_ids,
                },
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            return {
                "compaction_id": compaction_id,
                "summary_entry_id": summary_id,
                "compacted_entry_ids": compacted_ids,
                "preserved_entry_ids": preserved_ids,
            }

    # -----------------------------------------------------------------------
    # 7. Durable Task Checkpoints & Atomic Transactional Outbox Staging
    # -----------------------------------------------------------------------

    def create_task_with_outbox(
        self,
        *,
        task_id: str,
        session_id: str,
        task_type: str,
        target_key: str,
        current_step: str,
        state: Mapping[str, Any] | None = None,
        outbox_items: Sequence[Mapping[str, Any]] = (),
        status: str = "in_progress",
        completed_steps: Sequence[str] = (),
        source: str = "supervisor",
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Atomically create a task checkpoint and stage initial outbox side effects."""
        if status not in VALID_TASK_STATUSES:
            raise ValueError(f"Unsupported task status: {status!r}")
        if status == "completed" and outbox_items:
            raise TaskIncompleteError("Cannot create task as completed while outbox_items are pending.")
        now = ts_utc or _utc_now_iso()
        state_json = self._sanitize_json_str(dict(state or {}), secrets=secrets)
        steps_json = json.dumps(list(completed_steps))

        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO task_checkpoints (
                    task_id, session_id, task_type, target_key, status,
                    current_step, completed_steps_json, state_json, attempt_count,
                    last_error, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?, NULL)
                """,
                (task_id, session_id, task_type, target_key, status, current_step, steps_json, state_json, now, now),
            )
            staged = [
                self._stage_outbox_tx(
                    conn,
                    session_id=session_id,
                    task_id=task_id,
                    item=item,
                    now=now,
                    source=source,
                    secrets=secrets,
                )
                for item in outbox_items
            ]
            self._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="work",
                event_type="task.created",
                entity_ref=task_id,
                payload={
                    "task_type": task_type,
                    "current_step": current_step,
                    "staged_outbox_ids": [o["outbox_id"] for o in staged],
                },
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            row = conn.execute("SELECT * FROM task_checkpoints WHERE task_id = ?", (task_id,)).fetchone()
            assert row is not None
            return self._row_to_task_dict(row)

    def checkpoint_and_stage_outbox(
        self,
        *,
        task_id: str,
        current_step: str,
        completed_step: str | None = None,
        state_updates: Mapping[str, Any] | None = None,
        status: str | None = None,
        outbox_items: Sequence[Mapping[str, Any]] = (),
        work_record: Mapping[str, Any] | None = None,
        source: str = "supervisor",
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Atomically advance checkpoint, write optional work memory, and stage outbox items."""
        if status is not None and status not in VALID_TASK_STATUSES:
            raise ValueError(f"Unsupported task status: {status!r}")
        now = ts_utc or _utc_now_iso()

        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM task_checkpoints WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                raise MemoryNotFoundError(f"Unknown task_id: {task_id!r}")

            session_id = row["session_id"]
            steps: list[str] = json.loads(row["completed_steps_json"])
            if completed_step and completed_step not in steps:
                steps.append(completed_step)
            merged_state = json.loads(row["state_json"])
            if state_updates:
                merged_state.update(dict(state_updates))
            next_status = status or row["status"]
            if next_status == "completed":
                raise TaskIncompleteError(
                    "Use complete_task() to finalize a task after verifying all steps and outbox actions."
                )

            if work_record is not None:
                wk_key = str(work_record["work_key"])
                wk_kind = str(work_record["kind"])
                wk_durable = 1 if (work_record.get("durable") or wk_kind in DURABLE_WORK_KINDS) else 0
                conn.execute(
                    """
                    INSERT INTO work_memory (
                        entry_id, session_id, work_key, kind, prospect_id, product_id,
                        value_json, status, durable, source, ts_utc, version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, 1)
                    """,
                    (
                        _new_id("wm"),
                        session_id,
                        wk_key,
                        wk_kind,
                        work_record.get("prospect_id"),
                        work_record.get("product_id"),
                        self._sanitize_json_str(work_record.get("value", {}), secrets=secrets),
                        wk_durable,
                        source,
                        now,
                    ),
                )

            staged = [
                self._stage_outbox_tx(
                    conn,
                    session_id=session_id,
                    task_id=task_id,
                    item=item,
                    now=now,
                    source=source,
                    secrets=secrets,
                )
                for item in outbox_items
            ]

            conn.execute(
                """
                UPDATE task_checkpoints
                SET current_step = ?, completed_steps_json = ?, state_json = ?,
                    status = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (
                    current_step,
                    json.dumps(steps),
                    self._sanitize_json_str(merged_state, secrets=secrets),
                    next_status,
                    now,
                    task_id,
                ),
            )
            self._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="work",
                event_type="task.checkpointed",
                entity_ref=task_id,
                payload={
                    "current_step": current_step,
                    "completed_step": completed_step,
                    "staged_outbox_ids": [o["outbox_id"] for o in staged],
                },
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            updated = conn.execute("SELECT * FROM task_checkpoints WHERE task_id = ?", (task_id,)).fetchone()
            assert updated is not None
            return self._row_to_task_dict(updated)

    def complete_task(
        self,
        task_id: str,
        *,
        required_steps: Sequence[str] = (),
        final_step: str = "completed",
        source: str = "supervisor",
        ts_utc: str | None = None,
    ) -> dict[str, Any]:
        """Mark task completed ONLY when every required step and staged outbox item finished."""
        now = ts_utc or _utc_now_iso()
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM task_checkpoints WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                raise MemoryNotFoundError(f"Unknown task_id: {task_id!r}")

            completed_steps: list[str] = json.loads(row["completed_steps_json"])
            missing = [step for step in required_steps if step not in completed_steps]
            if missing:
                raise TaskIncompleteError(
                    f"Task {task_id!r} cannot complete; missing required steps: {missing}"
                )

            unfinished_outbox = conn.execute(
                """
                SELECT outbox_id, status FROM outbox_actions
                WHERE task_id = ? AND status NOT IN ('completed', 'cancelled')
                """,
                (task_id,),
            ).fetchall()
            if unfinished_outbox:
                pending_desc = [(r["outbox_id"], r["status"]) for r in unfinished_outbox]
                raise TaskIncompleteError(
                    f"Task {task_id!r} cannot complete while outbox actions remain unfinished: {pending_desc}"
                )

            conn.execute(
                """
                UPDATE task_checkpoints
                SET status = 'completed', current_step = ?, updated_at = ?, completed_at = ?
                WHERE task_id = ?
                """,
                (final_step, now, now, task_id),
            )
            self._append_ledger_tx(
                conn,
                session_id=row["session_id"],
                scope="work",
                event_type="task.completed",
                entity_ref=task_id,
                payload={"completed_steps": completed_steps},
                source=source,
                ts_utc=now,
            )
            updated = conn.execute("SELECT * FROM task_checkpoints WHERE task_id = ?", (task_id,)).fetchone()
            assert updated is not None
            return self._row_to_task_dict(updated)

    def _stage_outbox_tx(
        self,
        conn: sqlite3.Connection,
        *,
        session_id: str,
        task_id: str | None,
        item: Mapping[str, Any],
        now: str,
        source: str,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        idem_key = str(item["idempotency_key"])
        action_type = str(item["action_type"])
        payload = dict(item.get("payload") or {})
        outbox_id = str(item.get("outbox_id") or _new_id("out"))
        req_hash = _payload_hash(action_type, payload)

        existing = conn.execute(
            "SELECT * FROM outbox_actions WHERE session_id = ? AND idempotency_key = ?",
            (session_id, idem_key),
        ).fetchone()
        if existing is not None:
            existing_hash = _payload_hash(existing["action_type"], json.loads(existing["payload_json"]))
            if existing_hash != req_hash:
                raise MemoryConflictError(
                    f"Outbox idempotency_key {idem_key!r} reused with conflicting payload."
                )
            return self._row_to_outbox_dict(existing)

        payload_json = self._sanitize_json_str(payload, secrets=secrets)
        conn.execute(
            """
            INSERT INTO outbox_actions (
                outbox_id, session_id, task_id, idempotency_key, action_type,
                payload_json, status, attempt_count, result_json, last_error,
                created_at, updated_at, dispatched_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, NULL, NULL, ?, ?, NULL, NULL)
            """,
            (outbox_id, session_id, task_id, idem_key, action_type, payload_json, now, now),
        )
        self._append_ledger_tx(
            conn,
            session_id=session_id,
            scope="work",
            event_type="outbox.staged",
            entity_ref=outbox_id,
            payload={"idempotency_key": idem_key, "action_type": action_type, "task_id": task_id},
            source=source,
            ts_utc=now,
            secrets=secrets,
        )
        inserted = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
        assert inserted is not None
        return self._row_to_outbox_dict(inserted)

    def stage_outbox_action(
        self,
        *,
        session_id: str,
        idempotency_key: str,
        action_type: str,
        payload: Mapping[str, Any],
        task_id: str | None = None,
        source: str = "outbox",
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Transactionally stage a standalone outbox side effect."""
        now = ts_utc or _utc_now_iso()
        with self._connect(immediate=True) as conn:
            return self._stage_outbox_tx(
                conn,
                session_id=session_id,
                task_id=task_id,
                item={
                    "idempotency_key": idempotency_key,
                    "action_type": action_type,
                    "payload": payload,
                },
                now=now,
                source=source,
                secrets=secrets,
            )

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM task_checkpoints WHERE task_id = ?", (task_id,)).fetchone()
            return self._row_to_task_dict(row) if row is not None else None

    def list_incomplete_tasks(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM task_checkpoints
                WHERE session_id = ? AND status IN ('pending', 'in_progress', 'waiting_approval')
                ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
            return [self._row_to_task_dict(r) for r in rows]

    def get_outbox_action(self, outbox_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
            return self._row_to_outbox_dict(row) if row is not None else None

    def list_outbox_actions(
        self,
        session_id: str,
        *,
        status: str | None = None,
        task_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM outbox_actions WHERE session_id = ?"
        params: list[Any] = [session_id]
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if task_id is not None:
            query += " AND task_id = ?"
            params.append(task_id)
        query += " ORDER BY created_at ASC, rowid ASC"
        with self._connect() as conn:
            return [self._row_to_outbox_dict(r) for r in conn.execute(query, params).fetchall()]

    @staticmethod
    def _row_to_task_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "task_id": row["task_id"],
            "session_id": row["session_id"],
            "task_type": row["task_type"],
            "target_key": row["target_key"],
            "status": row["status"],
            "current_step": row["current_step"],
            "completed_steps": json.loads(row["completed_steps_json"]),
            "state": json.loads(row["state_json"]),
            "attempt_count": row["attempt_count"],
            "last_error": row["last_error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "completed_at": row["completed_at"],
        }

    @staticmethod
    def _row_to_outbox_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "outbox_id": row["outbox_id"],
            "session_id": row["session_id"],
            "task_id": row["task_id"],
            "idempotency_key": row["idempotency_key"],
            "action_type": row["action_type"],
            "payload": json.loads(row["payload_json"]),
            "status": row["status"],
            "attempt_count": row["attempt_count"],
            "result": json.loads(row["result_json"]) if row["result_json"] is not None else None,
            "last_error": row["last_error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "dispatched_at": row["dispatched_at"],
            "completed_at": row["completed_at"],
        }

    # -----------------------------------------------------------------------
    # 8. Outbox Recovery, Reconciliation & Kill-Switch-Enforced Dispatch
    # -----------------------------------------------------------------------

    def _recover_after_restart_tx(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        *,
        source: str = "recovery",
        now: str | None = None,
    ) -> dict[str, Any]:
        """Reconcile interrupted 'dispatching' rows safely inside caller-owned transaction."""
        ts = now or _utc_now_iso()
        reconciled_ids: list[str] = []

        stuck = conn.execute(
            "SELECT * FROM outbox_actions WHERE session_id = ? AND status = 'dispatching'",
            (session_id,),
        ).fetchall()
        for row in stuck:
            conn.execute(
                """
                UPDATE outbox_actions
                SET status = 'needs_reconciliation', updated_at = ?,
                    last_error = COALESCE(last_error, 'interrupted mid-dispatch before completion')
                WHERE outbox_id = ?
                """,
                (ts, row["outbox_id"]),
            )
            reconciled_ids.append(row["outbox_id"])
            self._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="work",
                event_type="outbox.needs_reconciliation",
                entity_ref=row["outbox_id"],
                payload={
                    "idempotency_key": row["idempotency_key"],
                    "action_type": row["action_type"],
                    "task_id": row["task_id"],
                },
                source=source,
                ts_utc=ts,
            )

        incomplete_tasks = [
            self._row_to_task_dict(r)
            for r in conn.execute(
                """
                SELECT * FROM task_checkpoints
                WHERE session_id = ? AND status IN ('pending', 'in_progress', 'waiting_approval')
                ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
        ]
        pending_outbox = [
            self._row_to_outbox_dict(r)
            for r in conn.execute(
                """
                SELECT * FROM outbox_actions
                WHERE session_id = ? AND status = 'pending'
                ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
        ]
        needs_recon = [
            self._row_to_outbox_dict(r)
            for r in conn.execute(
                """
                SELECT * FROM outbox_actions
                WHERE session_id = ? AND status = 'needs_reconciliation'
                ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
        ]

        return {
            "session_id": session_id,
            "newly_flagged_reconciliation": reconciled_ids,
            "needs_reconciliation_actions": needs_recon,
            "pending_outbox_actions": pending_outbox,
            "incomplete_tasks": incomplete_tasks,
        }

    def recover_after_restart(
        self,
        session_id: str,
        *,
        source: str = "recovery",
        ts_utc: str | None = None,
    ) -> dict[str, Any]:
        """Reconcile interrupted 'dispatching' rows safely without blind retries and surface pending work."""
        now = ts_utc or _utc_now_iso()
        with self._connect(immediate=True) as conn:
            return self._recover_after_restart_tx(
                conn,
                session_id,
                source=source,
                now=now,
            )

    def _reconcile_outbox_action_tx(
        self,
        conn: sqlite3.Connection,
        outbox_id: str,
        *,
        decision: str,
        result: Mapping[str, Any] | None = None,
        error: str | None = None,
        downstream_idempotent: bool = False,
        verified_not_executed: bool = False,
        step_name: str | None = None,
        source: str = "reconciliation",
        now: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Resolve an interrupted 'needs_reconciliation' outbox item inside caller-owned tx."""
        if decision not in {"mark_completed", "requeue_retry", "mark_failed"}:
            raise ValueError(f"Unsupported reconciliation decision: {decision!r}")
        ts = now or _utc_now_iso()

        row = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
        if row is None:
            raise MemoryNotFoundError(f"Unknown outbox_id: {outbox_id!r}")
        if row["status"] not in {"needs_reconciliation", "dispatching"}:
            raise OutboxReconciliationError(
                f"Outbox {outbox_id!r} has status {row['status']!r}, not needing reconciliation."
            )

        if decision == "requeue_retry":
            if not (downstream_idempotent or verified_not_executed):
                raise UnsafeRetryError(
                    f"Refusing blind retry for {outbox_id!r}: downstream_idempotent or verified_not_executed must be True."
                )
            conn.execute(
                "UPDATE outbox_actions SET status = 'pending', updated_at = ? WHERE outbox_id = ?",
                (ts, outbox_id),
            )
        elif decision == "mark_completed":
            res_json = self._sanitize_json_str(dict(result or {"reconciled": True}), secrets=secrets)
            conn.execute(
                """
                UPDATE outbox_actions
                SET status = 'completed', result_json = ?, last_error = NULL,
                    updated_at = ?, completed_at = ?
                WHERE outbox_id = ?
                """,
                (res_json, ts, ts, outbox_id),
            )
            if step_name and row["task_id"] is not None:
                self._record_completed_step_tx(conn, row["task_id"], step_name, ts)
        else:
            clean_err = self._scrub_str(error or "reconciled as failed", secrets=secrets)
            conn.execute(
                "UPDATE outbox_actions SET status = 'failed', last_error = ?, updated_at = ? WHERE outbox_id = ?",
                (clean_err, ts, outbox_id),
            )

        self._append_ledger_tx(
            conn,
            session_id=row["session_id"],
            scope="work",
            event_type=f"outbox.reconciled.{decision}",
            entity_ref=outbox_id,
            payload={"decision": decision, "step_name": step_name},
            source=source,
            ts_utc=ts,
            secrets=secrets,
        )
        updated = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
        assert updated is not None
        return self._row_to_outbox_dict(updated)

    def reconcile_outbox_action(
        self,
        outbox_id: str,
        *,
        decision: str,
        result: Mapping[str, Any] | None = None,
        error: str | None = None,
        downstream_idempotent: bool = False,
        verified_not_executed: bool = False,
        step_name: str | None = None,
        source: str = "reconciliation",
        ts_utc: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Explicitly resolve an interrupted 'needs_reconciliation' outbox item."""
        now = ts_utc or _utc_now_iso()
        with self._connect(immediate=True) as conn:
            return self._reconcile_outbox_action_tx(
                conn,
                outbox_id,
                decision=decision,
                result=result,
                error=error,
                downstream_idempotent=downstream_idempotent,
                verified_not_executed=verified_not_executed,
                step_name=step_name,
                source=source,
                now=now,
                secrets=secrets,
            )

    def _claim_outbox_for_dispatch(
        self,
        outbox_id: str,
        *,
        source: str,
        now: str,
    ) -> tuple[str, dict[str, Any]]:
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
            if row is None:
                raise MemoryNotFoundError(f"Unknown outbox_id: {outbox_id!r}")
            status = row["status"]
            if status == "completed":
                return "already_completed", self._row_to_outbox_dict(row)
            if status in {"dispatching", "needs_reconciliation"}:
                raise OutboxReconciliationError(
                    f"Outbox {outbox_id!r} is in status {status!r}; reconcile before dispatching."
                )
            if status in {"failed", "cancelled"}:
                return status, self._row_to_outbox_dict(row)

            conn.execute(
                """
                UPDATE outbox_actions
                SET status = 'dispatching', attempt_count = attempt_count + 1,
                    dispatched_at = ?, updated_at = ?
                WHERE outbox_id = ?
                """,
                (now, now, outbox_id),
            )
            self._append_ledger_tx(
                conn,
                session_id=row["session_id"],
                scope="work",
                event_type="outbox.dispatching",
                entity_ref=outbox_id,
                payload={"idempotency_key": row["idempotency_key"], "action_type": row["action_type"]},
                source=source,
                ts_utc=now,
            )
            claimed = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
            assert claimed is not None
            return "claimed", self._row_to_outbox_dict(claimed)

    def _finalize_outbox_success(
        self,
        outbox_id: str,
        *,
        result: Mapping[str, Any],
        step_name: str | None,
        source: str,
        now: str,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        res_json = self._sanitize_json_str(dict(result), secrets=secrets)
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
            assert row is not None
            conn.execute(
                """
                UPDATE outbox_actions
                SET status = 'completed', result_json = ?, last_error = NULL,
                    completed_at = ?, updated_at = ?
                WHERE outbox_id = ?
                """,
                (res_json, now, now, outbox_id),
            )
            if step_name and row["task_id"] is not None:
                self._record_completed_step_tx(conn, row["task_id"], step_name, now)
            self._append_ledger_tx(
                conn,
                session_id=row["session_id"],
                scope="work",
                event_type="outbox.completed",
                entity_ref=outbox_id,
                payload={"idempotency_key": row["idempotency_key"], "step_name": step_name},
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            done = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
            assert done is not None
            return self._row_to_outbox_dict(done)

    def _finalize_outbox_failure(
        self,
        outbox_id: str,
        *,
        error: str,
        source: str,
        now: str,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        clean_err = self._scrub_str(error, secrets=secrets)
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
            assert row is not None
            conn.execute(
                """
                UPDATE outbox_actions
                SET status = 'failed', last_error = ?, updated_at = ?
                WHERE outbox_id = ?
                """,
                (clean_err, now, outbox_id),
            )
            self._append_ledger_tx(
                conn,
                session_id=row["session_id"],
                scope="work",
                event_type="outbox.failed",
                entity_ref=outbox_id,
                payload={"idempotency_key": row["idempotency_key"], "error": clean_err},
                source=source,
                ts_utc=now,
                secrets=secrets,
            )
            done = conn.execute("SELECT * FROM outbox_actions WHERE outbox_id = ?", (outbox_id,)).fetchone()
            assert done is not None
            return self._row_to_outbox_dict(done)

    @staticmethod
    def _record_completed_step_tx(
        conn: sqlite3.Connection,
        task_id: str,
        step_name: str,
        now: str,
    ) -> None:
        task_row = conn.execute("SELECT completed_steps_json FROM task_checkpoints WHERE task_id = ?", (task_id,)).fetchone()
        if task_row is None:
            return
        steps: list[str] = json.loads(task_row["completed_steps_json"])
        if step_name not in steps:
            steps.append(step_name)
        conn.execute(
            "UPDATE task_checkpoints SET completed_steps_json = ?, updated_at = ? WHERE task_id = ?",
            (json.dumps(steps), now, task_id),
        )


OutboxExecutor = Callable[[dict[str, Any]], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]
PreDispatchGuard = Callable[[dict[str, Any], str], Any]
PostDispatchHook = Callable[[dict[str, Any], str], Any]


class OutboxDispatcher:
    """Executes staged ``outbox_actions`` once per idempotency_key, honoring kill switch & policy."""

    def __init__(
        self,
        *,
        memory_store: OperatorMemoryStore,
        operator_store: OperatorStore,
        runtime_registry: RuntimeStateRegistry | None = None,
        pre_dispatch_guard: PreDispatchGuard | None = None,
        post_dispatch_hook: PostDispatchHook | None = None,
    ) -> None:
        self.memory_store = memory_store
        self.operator_store = operator_store
        self.runtime_registry = runtime_registry
        self.pre_dispatch_guard = pre_dispatch_guard
        self.post_dispatch_hook = post_dispatch_hook

    async def _run_pre_guard(self, action_row: dict[str, Any], stage: str) -> None:
        if self.pre_dispatch_guard is None:
            return
        outcome = self.pre_dispatch_guard(action_row, stage)
        if inspect.isawaitable(outcome):
            await outcome

    async def _run_post_hook(self, action_row: dict[str, Any], outcome: str) -> None:
        if self.post_dispatch_hook is None:
            return
        res = self.post_dispatch_hook(action_row, outcome)
        if inspect.isawaitable(res):
            await res

    def _assert_kill_switch_clear(self, session_id: str, action_label: str) -> None:
        if self.runtime_registry is not None and self.runtime_registry.is_stopped(session_id):
            self._record_blocked(session_id, action_label, source="runtime_registry")
            raise SessionStoppedError(f"Outbox action {action_label!r} blocked: session {session_id!r} is stopped in RAM.")
        try:
            self.operator_store.assert_session_writable(session_id)
        except SessionStoppedError:
            self._record_blocked(session_id, action_label, source="sqlite_store")
            raise
        except SessionNotFoundError:
            raise

    def _record_blocked(self, session_id: str, action_label: str, *, source: str) -> None:
        safe_label = self.memory_store._scrub_str(action_label)
        try:
            self.operator_store.record_world_action(session_id, safe_label, "blocked_stopped")
        except SessionNotFoundError:
            pass
        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="outbox.blocked_stopped",
            entity_ref=safe_label,
            payload={"action": safe_label, "source": source},
            source="outbox_dispatcher",
        )

    async def dispatch_action(
        self,
        outbox_id: str,
        executor: OutboxExecutor,
        *,
        step_name: str | None = None,
        source: str = "outbox_dispatcher",
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Dispatch a single staged outbox item safely after kill-switch, policy & status verification."""
        existing = self.memory_store.get_outbox_action(outbox_id)
        if existing is None:
            raise MemoryNotFoundError(f"Unknown outbox_id: {outbox_id!r}")

        if existing["status"] == "completed":
            return {**existing, "executed_now": False, "skipped_duplicate": True}

        if existing["status"] in {"dispatching", "needs_reconciliation"}:
            raise OutboxReconciliationError(
                f"Outbox {outbox_id!r} has status {existing['status']!r}; reconcile explicitly before retry."
            )

        session_id = existing["session_id"]
        self._assert_kill_switch_clear(session_id, existing["action_type"])
        await self._run_pre_guard(existing, "pre_claim")

        now = _utc_now_iso()
        claim_outcome, claimed = self.memory_store._claim_outbox_for_dispatch(
            outbox_id,
            source=source,
            now=now,
        )
        if claim_outcome == "already_completed":
            return {**claimed, "executed_now": False, "skipped_duplicate": True}
        if claim_outcome != "claimed":
            raise OutboxReconciliationError(
                f"Outbox {outbox_id!r} cannot be dispatched in status {claim_outcome!r}."
            )

        # Re-check kill switch, opt-out, and bind single-use approval immediately prior to external side effect.
        try:
            self._assert_kill_switch_clear(session_id, claimed["action_type"])
            await self._run_pre_guard(claimed, "pre_execute")
        except BaseException as exc:
            # Executor has not run; cleanly fail outbox claim instead of leaving 'dispatching'.
            self.memory_store._finalize_outbox_failure(
                outbox_id,
                error=str(exc),
                source=source,
                now=_utc_now_iso(),
                secrets=secrets,
            )
            raise

        try:
            raw_res = executor(claimed)
            if inspect.isawaitable(raw_res):
                res = await raw_res
            else:
                res = raw_res
        except BaseException as exc:
            # If cancelled/killed mid-dispatch (Crash/KeyboardInterrupt/CancelledError),
            # intentionally leave row in 'dispatching' so restart recovery moves it to
            # 'needs_reconciliation' rather than blindly retrying!
            import asyncio

            if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                raise
            self.memory_store._finalize_outbox_failure(
                outbox_id,
                error=str(exc),
                source=source,
                now=_utc_now_iso(),
                secrets=secrets,
            )
            raise

        completed = self.memory_store._finalize_outbox_success(
            outbox_id,
            result=dict(res),
            step_name=step_name,
            source=source,
            now=_utc_now_iso(),
            secrets=secrets,
        )
        await self._run_post_hook(completed, "completed")
        return {**completed, "executed_now": True, "skipped_duplicate": False}
