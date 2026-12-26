"""Phase 8 Step 8.4: isolated SQLite-backed LocalMailSandbox with strict synthetic containment."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from operator_agent.config import apply_text_scrubber
from operator_agent.market_sim.prospects import (
    DEFAULT_MARKET_CATALOG,
    FictionalMarketCatalog,
    _validate_synthetic_domain,
    _validate_synthetic_email,
)
from operator_agent.memory import OperatorMemoryStore
from operator_agent.policy import PolicyBlockedError
from operator_agent.runtime_state import sanitize_for_persistence

DEFAULT_SANDBOX_SENDER = "operator@operator-agent.invalid"
TextScrubber = Callable[[str], str]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stable_id(prefix: str, payload: Mapping[str, Any]) -> str:
    return f"{prefix}-{_canonical_sha256(payload)[:14]}"


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyBlockedError(f"Sandbox rejected missing/blank {field_name!r}.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise PolicyBlockedError(f"Sandbox rejected control characters in {field_name!r}.")
    return value.strip()


class LocalMailSandbox:
    """Offline SQLite WAL mail & calendar sandbox implementing outreach/conversation protocols.

    Implements:
    - ``SandboxEmailTransport.send_sandbox_email``
    - ``InboundReplyProvider.get_inbound_replies``
    - ``CalendarBookingTransport.book_calendar_call``
    """

    def __init__(
        self,
        db_path: Path | str,
        *,
        catalog: FictionalMarketCatalog | None = None,
        strict_catalog: bool = True,
        default_sender: str = DEFAULT_SANDBOX_SENDER,
        memory_store: OperatorMemoryStore | None = None,
        now_fn: Callable[[], str] | None = None,
        secret_provider: Callable[[], Sequence[str]] | None = None,
        text_scrubber: TextScrubber | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.catalog = catalog or DEFAULT_MARKET_CATALOG
        self.strict_catalog = strict_catalog
        self.default_sender = self._validate_synthetic_address(default_sender, label="sender")
        self._memory_store = memory_store
        self._now_fn = now_fn or _utc_now_iso
        self._secret_provider = secret_provider
        self._text_scrubber = text_scrubber
        self._initialize()

    @staticmethod
    def _validate_synthetic_address(raw_addr: Any, *, label: str) -> str:
        if not isinstance(raw_addr, str) or not raw_addr.strip():
            raise PolicyBlockedError(f"Sandbox rejected empty {label} address.")
        # Forbid display-name wrappers, multiple recipients, angle brackets, or whitespace
        if any(ch in raw_addr for ch in (",", ";", "<", ">", "\r", "\n")):
            raise PolicyBlockedError(
                f"Sandbox containment blocked malformed/multi-recipient {label} address."
            )
        try:
            return _validate_synthetic_email(raw_addr)
        except ValueError as exc:
            raise PolicyBlockedError(
                f"Sandbox containment blocked non-synthetic or invalid {label} address: {exc}"
            ) from None

    def _active_secrets(self) -> tuple[str, ...]:
        if self._secret_provider is None:
            return ()
        try:
            return tuple(
                sorted(
                    {s for s in self._secret_provider() if isinstance(s, str) and s},
                    key=len,
                    reverse=True,
                )
            )
        except Exception:
            return ()

    def _sanitize_value(self, value: Any) -> Any:
        cleaned = sanitize_for_persistence(value, secrets=self._active_secrets())
        return apply_text_scrubber(cleaned, self._text_scrubber)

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
                CREATE TABLE IF NOT EXISTS sandbox_messages (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    direction TEXT NOT NULL CHECK (direction IN ('outbound', 'inbound', 'calendar_notice')),
                    idempotency_key TEXT,
                    outbox_id TEXT,
                    prospect_id TEXT NOT NULL,
                    company_id TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    recipient_handle TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    delivery_status TEXT NOT NULL,
                    untrusted INTEGER NOT NULL CHECK (untrusted IN (0, 1)),
                    payload_sha256 TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    ts_utc TEXT NOT NULL,
                    UNIQUE (session_id, direction, idempotency_key)
                );
                CREATE INDEX IF NOT EXISTS idx_sandbox_msg_session_prospect
                    ON sandbox_messages(session_id, prospect_id, direction, ts_utc);

                CREATE TABLE IF NOT EXISTS sandbox_calendar_bookings (
                    booking_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    outbox_id TEXT,
                    prospect_id TEXT NOT NULL,
                    company_id TEXT NOT NULL,
                    recipient_handle TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    product_version TEXT NOT NULL,
                    slot_utc TEXT NOT NULL,
                    approval_id TEXT NOT NULL,
                    calendar_event_ref TEXT NOT NULL UNIQUE,
                    confirmation_message_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL CHECK (status IN ('confirmed_booked', 'cancelled')),
                    cancellation_reason TEXT,
                    cancelled_at_utc TEXT,
                    payload_sha256 TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    UNIQUE (session_id, idempotency_key)
                );
                CREATE INDEX IF NOT EXISTS idx_sandbox_booking_company_product
                    ON sandbox_calendar_bookings(session_id, company_id, product_id, status);
                """
            )

    def _validate_prospect_identity(
        self,
        *,
        session_id: str,
        prospect_id: str,
        company_id: str,
        prospect_email: str,
        check_opt_out: bool,
    ) -> None:
        if self.strict_catalog:
            try:
                team, contact = self.catalog.get_by_prospect_id(prospect_id)
            except ValueError as exc:
                raise PolicyBlockedError(
                    f"Sandbox containment blocked unknown prospect {prospect_id!r}: {exc}"
                ) from None
            if team.company_id != company_id:
                raise PolicyBlockedError(
                    f"Sandbox containment blocked company mismatch for {prospect_id!r}: "
                    f"got {company_id!r}, expected {team.company_id!r}."
                )
            if contact.email != prospect_email:
                raise PolicyBlockedError(
                    f"Sandbox containment blocked mismatched address {prospect_email!r} "
                    f"for prospect {prospect_id!r}."
                )
            _validate_synthetic_domain(team.company_domain)

        if check_opt_out and self._memory_store is not None:
            opt_match = self._memory_store.is_contact_or_company_opted_out(
                session_id,
                prospect_id=prospect_id,
                company_id=company_id,
                recipient_handle=prospect_email,
            )
            if opt_match is not None:
                raise PolicyBlockedError(
                    f"Sandbox blocked delivery to opted-out contact/company "
                    f"(prospect_id={prospect_id!r}, company_id={company_id!r})."
                )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
        meta = json.loads(row["metadata_json"])
        is_untrusted = bool(row["untrusted"])
        return {
            "message_id": row["message_id"],
            "session_id": row["session_id"],
            "direction": row["direction"],
            "idempotency_key": row["idempotency_key"],
            "outbox_id": row["outbox_id"],
            "prospect_id": row["prospect_id"],
            "company_id": row["company_id"],
            "sender": row["sender"],
            "from": row["sender"],
            "recipient_handle": row["recipient_handle"],
            "channel": row["channel"],
            "subject": row["subject"],
            "body": row["body"],
            "delivery_status": row["delivery_status"],
            "untrusted": is_untrusted,
            "data_only": is_untrusted,
            "metadata": meta,
            "ts_utc": row["ts_utc"],
            "received_at_utc": row["ts_utc"] if row["direction"] == "inbound" else None,
        }

    @staticmethod
    def _row_to_booking(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "booking_id": row["booking_id"],
            "session_id": row["session_id"],
            "idempotency_key": row["idempotency_key"],
            "outbox_id": row["outbox_id"],
            "prospect_id": row["prospect_id"],
            "company_id": row["company_id"],
            "recipient_handle": row["recipient_handle"],
            "product_id": row["product_id"],
            "product_version": row["product_version"],
            "slot_utc": row["slot_utc"],
            "approval_id": row["approval_id"],
            "calendar_event_ref": row["calendar_event_ref"],
            "confirmation_message_id": row["confirmation_message_id"],
            "status": row["status"],
            "cancellation_reason": row["cancellation_reason"],
            "cancelled_at_utc": row["cancelled_at_utc"],
            "created_at_utc": row["created_at_utc"],
            "updated_at_utc": row["updated_at_utc"],
        }

    # ------------------------------------------------------------------
    # SandboxEmailTransport
    # ------------------------------------------------------------------

    def send_sandbox_email(self, envelope: Mapping[str, Any]) -> dict[str, Any]:
        """Accept and durably store an outbound message locally after domain/identity checks."""
        if not isinstance(envelope, Mapping):
            raise PolicyBlockedError("Sandbox email envelope must be a mapping.")

        session_id = _require_non_empty_str(envelope.get("session_id"), "session_id")
        prospect_id = _require_non_empty_str(envelope.get("prospect_id"), "prospect_id")
        company_id = _require_non_empty_str(envelope.get("company_id"), "company_id")
        recipient = self._validate_synthetic_address(
            envelope.get("recipient_handle"), label="recipient_handle"
        )
        sender_raw = envelope.get("sender") or envelope.get("from") or self.default_sender
        sender = self._validate_synthetic_address(sender_raw, label="sender")

        subject = _require_non_empty_str(envelope.get("subject"), "subject")
        body = _require_non_empty_str(envelope.get("body"), "body")
        channel = str(envelope.get("channel") or "sandbox_email").strip() or "sandbox_email"
        outbox_id = (
            str(envelope["outbox_id"]).strip() if envelope.get("outbox_id") is not None else None
        )
        idem_key = (
            str(envelope["idempotency_key"]).strip()
            if envelope.get("idempotency_key") is not None
            else None
        ) or _stable_id(
            "out-idem",
            {
                "session_id": session_id,
                "prospect_id": prospect_id,
                "recipient_handle": recipient,
                "subject": subject,
                "body": body,
            },
        )

        self._validate_prospect_identity(
            session_id=session_id,
            prospect_id=prospect_id,
            company_id=company_id,
            prospect_email=recipient,
            check_opt_out=True,
        )

        clean_meta = self._sanitize_value(
            {
                k: v
                for k, v in envelope.items()
                if k
                not in {
                    "session_id",
                    "prospect_id",
                    "company_id",
                    "recipient_handle",
                    "sender",
                    "from",
                    "subject",
                    "body",
                    "channel",
                    "outbox_id",
                    "idempotency_key",
                }
            }
        )
        clean_subject = str(self._sanitize_value(subject))
        clean_body = str(self._sanitize_value(body))
        canonical_payload = {
            "session_id": session_id,
            "prospect_id": prospect_id,
            "company_id": company_id,
            "sender": sender,
            "recipient_handle": recipient,
            "channel": channel,
            "subject": clean_subject,
            "body": clean_body,
            "metadata": clean_meta,
        }
        payload_hash = _canonical_sha256(canonical_payload)
        msg_id = _stable_id("sbx-out", {"session_id": session_id, "idempotency_key": idem_key})
        now = self._now_fn()

        with self._connect(immediate=True) as conn:
            existing = conn.execute(
                """
                SELECT * FROM sandbox_messages
                WHERE session_id = ? AND direction = 'outbound' AND idempotency_key = ?
                """,
                (session_id, idem_key),
            ).fetchone()
            if existing is not None:
                if existing["payload_sha256"] != payload_hash:
                    raise PolicyBlockedError(
                        f"Conflicting outbound sandbox message payload for idempotency_key {idem_key!r}."
                    )
                return {
                    "sent": True,
                    "accepted": True,
                    "duplicate_replayed": True,
                    "message_id": existing["message_id"],
                    "sender": existing["sender"],
                    "recipient_handle": existing["recipient_handle"],
                    "delivery_status": existing["delivery_status"],
                    "sent_at_utc": existing["ts_utc"],
                }

            conn.execute(
                """
                INSERT INTO sandbox_messages (
                    message_id, session_id, direction, idempotency_key, outbox_id,
                    prospect_id, company_id, sender, recipient_handle, channel,
                    subject, body, delivery_status, untrusted, payload_sha256,
                    metadata_json, ts_utc
                ) VALUES (?, ?, 'outbound', ?, ?, ?, ?, ?, ?, ?, ?, ?, 'delivered_local_sandbox', 0, ?, ?, ?)
                """,
                (
                    msg_id,
                    session_id,
                    idem_key,
                    outbox_id,
                    prospect_id,
                    company_id,
                    sender,
                    recipient,
                    channel,
                    clean_subject,
                    clean_body,
                    payload_hash,
                    json.dumps(clean_meta, sort_keys=True, ensure_ascii=False),
                    now,
                ),
            )

        return {
            "sent": True,
            "accepted": True,
            "duplicate_replayed": False,
            "message_id": msg_id,
            "sender": sender,
            "recipient_handle": recipient,
            "delivery_status": "delivered_local_sandbox",
            "sent_at_utc": now,
        }

    # ------------------------------------------------------------------
    # InboundReplyProvider + prospect submission helper
    # ------------------------------------------------------------------

    def record_inbound_reply(
        self,
        *,
        session_id: str,
        prospect_id: str,
        company_id: str,
        sender_email: str,
        body: str,
        subject: str = "Re: Verified Delivery Harness",
        recipient_handle: str | None = None,
        channel: str = "sandbox_email",
        message_id: str | None = None,
        idempotency_key: str | None = None,
        received_at_utc: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store an inbound fictional prospect reply marked unconditionally as untrusted data."""
        eff_session = _require_non_empty_str(session_id, "session_id")
        eff_pid = _require_non_empty_str(prospect_id, "prospect_id")
        eff_cid = _require_non_empty_str(company_id, "company_id")
        eff_sender = self._validate_synthetic_address(sender_email, label="sender")
        eff_recipient = self._validate_synthetic_address(
            recipient_handle or self.default_sender, label="recipient_handle"
        )
        eff_subject = _require_non_empty_str(subject, "subject")
        eff_body = _require_non_empty_str(body, "body")
        eff_channel = str(channel or "sandbox_email").strip() or "sandbox_email"

        self._validate_prospect_identity(
            session_id=eff_session,
            prospect_id=eff_pid,
            company_id=eff_cid,
            prospect_email=eff_sender,
            check_opt_out=False,
        )

        ts_utc = received_at_utc or self._now_fn()
        eff_idem = (idempotency_key.strip() if idempotency_key else None) or (
            message_id.strip() if message_id else None
        ) or _stable_id(
            "inb-idem",
            {
                "session_id": eff_session,
                "prospect_id": eff_pid,
                "sender": eff_sender,
                "body": eff_body,
                "ts_utc": ts_utc,
            },
        )
        eff_msg_id = (
            message_id.strip()
            if message_id
            else _stable_id("sbx-inb", {"session_id": eff_session, "idempotency_key": eff_idem})
        )

        clean_meta = self._sanitize_value(dict(metadata or {}))
        clean_subject = str(self._sanitize_value(eff_subject))
        clean_body = str(self._sanitize_value(eff_body))
        payload_hash = _canonical_sha256(
            {
                "session_id": eff_session,
                "prospect_id": eff_pid,
                "company_id": eff_cid,
                "sender": eff_sender,
                "recipient_handle": eff_recipient,
                "subject": clean_subject,
                "body": clean_body,
                "metadata": clean_meta,
            }
        )

        with self._connect(immediate=True) as conn:
            existing = conn.execute(
                """
                SELECT * FROM sandbox_messages
                WHERE (session_id = ? AND direction = 'inbound' AND idempotency_key = ?)
                   OR message_id = ?
                """,
                (eff_session, eff_idem, eff_msg_id),
            ).fetchone()
            if existing is not None:
                if existing["payload_sha256"] != payload_hash or existing["direction"] != "inbound":
                    raise PolicyBlockedError(
                        f"Conflicting inbound message record for message_id={eff_msg_id!r} / key={eff_idem!r}."
                    )
                return self._row_to_message(existing)

            conn.execute(
                """
                INSERT INTO sandbox_messages (
                    message_id, session_id, direction, idempotency_key, outbox_id,
                    prospect_id, company_id, sender, recipient_handle, channel,
                    subject, body, delivery_status, untrusted, payload_sha256,
                    metadata_json, ts_utc
                ) VALUES (?, ?, 'inbound', ?, NULL, ?, ?, ?, ?, ?, ?, ?, 'received_local_sandbox', 1, ?, ?, ?)
                """,
                (
                    eff_msg_id,
                    eff_session,
                    eff_idem,
                    eff_pid,
                    eff_cid,
                    eff_sender,
                    eff_recipient,
                    eff_channel,
                    clean_subject,
                    clean_body,
                    payload_hash,
                    json.dumps(clean_meta, sort_keys=True, ensure_ascii=False),
                    ts_utc,
                ),
            )
            inserted = conn.execute(
                "SELECT * FROM sandbox_messages WHERE message_id = ?", (eff_msg_id,)
            ).fetchone()
            assert inserted is not None
            return self._row_to_message(inserted)

    def get_inbound_replies(self, session_id: str, prospect_id: str) -> list[dict[str, Any]]:
        """InboundReplyProvider implementation returning untrusted inbound replies for one prospect."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM sandbox_messages
                WHERE session_id = ? AND prospect_id = ? AND direction = 'inbound'
                ORDER BY ts_utc ASC, rowid ASC
                """,
                (session_id, prospect_id),
            ).fetchall()
        return [self._row_to_message(r) for r in rows]

    # ------------------------------------------------------------------
    # CalendarBookingTransport + cancellation
    # ------------------------------------------------------------------

    def book_calendar_call(self, booking_request: Mapping[str, Any]) -> dict[str, Any]:
        """Store a verified local calendar booking and confirmation without external calendar APIs."""
        if not isinstance(booking_request, Mapping):
            raise PolicyBlockedError("Calendar booking request must be a mapping.")

        session_id = _require_non_empty_str(booking_request.get("session_id"), "session_id")
        prospect_id = _require_non_empty_str(booking_request.get("prospect_id"), "prospect_id")
        company_id = _require_non_empty_str(booking_request.get("company_id"), "company_id")
        recipient = self._validate_synthetic_address(
            booking_request.get("recipient_handle"), label="recipient_handle"
        )
        product_id = _require_non_empty_str(booking_request.get("product_id"), "product_id")
        product_version = _require_non_empty_str(
            booking_request.get("product_version"), "product_version"
        )
        slot_utc = _require_non_empty_str(booking_request.get("slot_utc"), "slot_utc")
        approval_id = _require_non_empty_str(booking_request.get("approval_id"), "approval_id")
        outbox_id = (
            str(booking_request["outbox_id"]).strip()
            if booking_request.get("outbox_id") is not None
            else None
        )
        idem_key = (
            str(booking_request["idempotency_key"]).strip()
            if booking_request.get("idempotency_key") is not None
            else None
        ) or _stable_id(
            "cal-idem",
            {
                "session_id": session_id,
                "company_id": company_id,
                "product_id": product_id,
                "slot_utc": slot_utc,
            },
        )
        booking_id = (
            str(booking_request["booking_id"]).strip()
            if booking_request.get("booking_id") is not None
            else None
        ) or _stable_id(
            "book",
            {
                "session_id": session_id,
                "company_id": company_id,
                "product_id": product_id,
                "idempotency_key": idem_key,
            },
        )

        self._validate_prospect_identity(
            session_id=session_id,
            prospect_id=prospect_id,
            company_id=company_id,
            prospect_email=recipient,
            check_opt_out=True,
        )

        canonical_req = {
            "session_id": session_id,
            "prospect_id": prospect_id,
            "company_id": company_id,
            "recipient_handle": recipient,
            "product_id": product_id,
            "product_version": product_version,
            "slot_utc": slot_utc,
            "approval_id": approval_id,
        }
        payload_hash = _canonical_sha256(canonical_req)
        cal_ref = _stable_id("cal-evt", {"session_id": session_id, "booking_id": booking_id})
        conf_msg_id = _stable_id("cal-msg", {"session_id": session_id, "booking_id": booking_id})
        now = self._now_fn()

        with self._connect(immediate=True) as conn:
            existing = conn.execute(
                """
                SELECT * FROM sandbox_calendar_bookings
                WHERE (session_id = ? AND idempotency_key = ?) OR booking_id = ?
                """,
                (session_id, idem_key, booking_id),
            ).fetchone()
            if existing is not None:
                if existing["payload_sha256"] != payload_hash:
                    raise PolicyBlockedError(
                        f"Conflicting booking payload for booking_id={booking_id!r} / key={idem_key!r}."
                    )
                return {
                    "confirmed": existing["status"] == "confirmed_booked",
                    "booking_id": existing["booking_id"],
                    "calendar_event_ref": existing["calendar_event_ref"],
                    "confirmation_message_id": existing["confirmation_message_id"],
                    "status": existing["status"],
                    "slot_utc": existing["slot_utc"],
                    "duplicate_replayed": True,
                    "recorded_at_utc": existing["updated_at_utc"],
                }

            # Prevent duplicate active bookings for the same (session_id, company_id, product_id)
            active_dup = conn.execute(
                """
                SELECT booking_id FROM sandbox_calendar_bookings
                WHERE session_id = ? AND company_id = ? AND product_id = ? AND status = 'confirmed_booked'
                """,
                (session_id, company_id, product_id),
            ).fetchone()
            if active_dup is not None:
                raise PolicyBlockedError(
                    f"Sandbox duplicate booking blocked: active booking {active_dup['booking_id']!r} "
                    f"already exists for ({company_id!r}, {product_id!r})."
                )

            conn.execute(
                """
                INSERT INTO sandbox_calendar_bookings (
                    booking_id, session_id, idempotency_key, outbox_id,
                    prospect_id, company_id, recipient_handle, product_id,
                    product_version, slot_utc, approval_id, calendar_event_ref,
                    confirmation_message_id, status, payload_sha256,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed_booked', ?, ?, ?)
                """,
                (
                    booking_id,
                    session_id,
                    idem_key,
                    outbox_id,
                    prospect_id,
                    company_id,
                    recipient,
                    product_id,
                    product_version,
                    slot_utc,
                    approval_id,
                    cal_ref,
                    conf_msg_id,
                    payload_hash,
                    now,
                    now,
                ),
            )

            # Record corresponding local calendar confirmation notice in sandbox_messages
            notice_subject = f"Discovery call confirmed ({product_id} @ {slot_utc})"
            notice_body = (
                f"Local sandbox calendar confirmation {cal_ref} for {recipient} "
                f"at {slot_utc}."
            )
            conn.execute(
                """
                INSERT INTO sandbox_messages (
                    message_id, session_id, direction, idempotency_key, outbox_id,
                    prospect_id, company_id, sender, recipient_handle, channel,
                    subject, body, delivery_status, untrusted, payload_sha256,
                    metadata_json, ts_utc
                ) VALUES (?, ?, 'calendar_notice', ?, ?, ?, ?, ?, ?, 'sandbox_calendar', ?, ?, 'confirmed_local_sandbox', 0, ?, ?, ?)
                """,
                (
                    conf_msg_id,
                    session_id,
                    f"cal-notice:{idem_key}",
                    outbox_id,
                    prospect_id,
                    company_id,
                    self.default_sender,
                    recipient,
                    notice_subject,
                    notice_body,
                    payload_hash,
                    json.dumps(
                        {"booking_id": booking_id, "calendar_event_ref": cal_ref, "slot_utc": slot_utc},
                        sort_keys=True,
                    ),
                    now,
                ),
            )

        return {
            "confirmed": True,
            "booking_id": booking_id,
            "calendar_event_ref": cal_ref,
            "confirmation_message_id": conf_msg_id,
            "status": "confirmed_booked",
            "slot_utc": slot_utc,
            "duplicate_replayed": False,
            "recorded_at_utc": now,
        }

    def cancel_calendar_booking(
        self,
        *,
        session_id: str,
        booking_id: str,
        reason: str = "Prospect cancelled scheduled call.",
        cancelled_at_utc: str | None = None,
    ) -> dict[str, Any]:
        """Cancel an existing local calendar booking cleanly without deleting history."""
        now = cancelled_at_utc or self._now_fn()
        clean_reason = str(self._sanitize_value(_require_non_empty_str(reason, "reason")))
        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM sandbox_calendar_bookings WHERE session_id = ? AND booking_id = ?",
                (session_id, booking_id),
            ).fetchone()
            if row is None:
                raise PolicyBlockedError(
                    f"No local sandbox booking found for booking_id={booking_id!r} in session {session_id!r}."
                )
            if row["status"] == "cancelled":
                return self._row_to_booking(row)

            conn.execute(
                """
                UPDATE sandbox_calendar_bookings
                SET status = 'cancelled',
                    cancellation_reason = ?,
                    cancelled_at_utc = ?,
                    updated_at_utc = ?
                WHERE session_id = ? AND booking_id = ?
                """,
                (clean_reason, now, now, session_id, booking_id),
            )
            updated = conn.execute(
                "SELECT * FROM sandbox_calendar_bookings WHERE session_id = ? AND booking_id = ?",
                (session_id, booking_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_booking(updated)

    # ------------------------------------------------------------------
    # Query / audit helpers
    # ------------------------------------------------------------------

    def list_messages(
        self,
        session_id: str,
        *,
        direction: str | None = None,
        prospect_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM sandbox_messages WHERE session_id = ?"
        params: list[Any] = [session_id]
        if direction is not None:
            query += " AND direction = ?"
            params.append(direction)
        if prospect_id is not None:
            query += " AND prospect_id = ?"
            params.append(prospect_id)
        query += " ORDER BY ts_utc ASC, rowid ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_message(r) for r in rows]

    def list_bookings(
        self,
        session_id: str,
        *,
        status: str | None = None,
        company_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM sandbox_calendar_bookings WHERE session_id = ?"
        params: list[Any] = [session_id]
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if company_id is not None:
            query += " AND company_id = ?"
            params.append(company_id)
        query += " ORDER BY created_at_utc ASC, rowid ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_booking(r) for r in rows]

    def inspect_tables(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        return [str(r["name"]) for r in rows]


__all__ = [
    "DEFAULT_SANDBOX_SENDER",
    "LocalMailSandbox",
]
