"""In-memory session credentials, secret sanitization, and hard daily budget tracking.

Run tokens and webhook secrets live strictly in RAM (`RuntimeStateRegistry`) and
are intentionally separated from SQLite persistence.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from operator_agent.config import is_sensitive_key, redact_text

DEFAULT_MAX_RETIRED_SECRETS = 256

LIFECYCLE_ACTIVE = "active"
LIFECYCLE_STOPPED = "stopped"
LIFECYCLE_COMPLETED = "completed"
LIFECYCLE_FAILED = "failed"
VALID_LIFECYCLE_STATES = frozenset(
    {LIFECYCLE_ACTIVE, LIFECYCLE_STOPPED, LIFECYCLE_COMPLETED, LIFECYCLE_FAILED}
)


class RuntimeStateError(ValueError):
    """Raised when ephemeral runtime session arguments are invalid."""


class BudgetValidationError(ValueError):
    """Raised when a budget limit or cost amount is invalid."""


class BudgetExceededError(RuntimeError):
    """Raised when a model call would exceed the hard daily budget cap."""


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeStateError(f"{field_name} must be a non-empty string.")
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise RuntimeStateError(f"{field_name} must not contain control characters.")
    return value


def _optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(value, field_name)


def _to_decimal_usd(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise BudgetValidationError(f"{field_name} must be a finite non-negative number.")
    if isinstance(value, Decimal):
        if not value.is_finite() or value < Decimal("0"):
            raise BudgetValidationError(f"{field_name} must be a finite non-negative number.")
        return value
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise BudgetValidationError(f"{field_name} must be a finite non-negative number.")
    return Decimal(str(numeric))


def _is_credential_key(key: str) -> bool:
    normalized = key.strip().lower()
    return (
        is_sensitive_key(normalized)
        or normalized.endswith("_token")
        or normalized.endswith("_secret")
        or normalized.endswith("_key")
        or normalized == "bearer"
    )


def sanitize_for_persistence(value: Any, *, secrets: Sequence[str] = ()) -> Any:
    """Strip credential keys and mask literal active secrets and secret patterns before persistence."""
    sorted_secrets = tuple(sorted({s for s in secrets if isinstance(s, str) and s}, key=len, reverse=True))

    def _sanitize(node: Any) -> Any:
        if isinstance(node, str):
            return redact_text(node, secrets=sorted_secrets)
        if isinstance(node, Mapping):
            cleaned: dict[str, Any] = {}
            for k, v in node.items():
                key_str = str(k)
                if _is_credential_key(key_str):
                    continue
                cleaned[key_str] = _sanitize(v)
            return cleaned
        if isinstance(node, (list, tuple)):
            return [_sanitize(item) for item in node]
        return node

    return _sanitize(value)


@dataclass(frozen=True)
class SessionCredentials:
    """Ephemeral session tokens and secrets held strictly in RAM."""

    session_id: str
    world_mcp_url: str | None = None
    world_bearer_token: str | None = field(default=None, repr=False)
    extra_tokens: dict[str, str] = field(default_factory=dict, repr=False)
    webhook_secret: str | None = field(default=None, repr=False)
    outbound_secret: str | None = field(default=None, repr=False)
    token_expires_at: str | None = None
    store_key: str | None = None
    lifecycle_state: str = LIFECYCLE_ACTIVE

    def __repr__(self) -> str:
        return (
            f"SessionCredentials(session_id={self.session_id!r}, "
            f"world_mcp_url={self.world_mcp_url!r}, "
            f"has_world_bearer_token={self.world_bearer_token is not None}, "
            f"extra_token_count={len(self.extra_tokens)}, "
            f"has_webhook_secret={self.webhook_secret is not None}, "
            f"has_outbound_secret={self.outbound_secret is not None}, "
            f"lifecycle_state={self.lifecycle_state!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def to_safe_summary(self) -> dict[str, Any]:
        """Return safe observability metadata without secret strings."""
        return {
            "session_id": self.session_id,
            "world_mcp_url": self.world_mcp_url,
            "has_world_bearer_token": self.world_bearer_token is not None,
            "extra_token_keys": sorted(self.extra_tokens.keys()),
            "has_webhook_secret": self.webhook_secret is not None,
            "has_outbound_secret": self.outbound_secret is not None,
            "token_expires_at": self.token_expires_at,
            "lifecycle_state": self.lifecycle_state,
        }

    def secret_values(self) -> tuple[str, ...]:
        """Return active secret values for redaction in logs and trace errors."""
        candidates: list[str] = []
        for val in (self.world_bearer_token, self.webhook_secret, self.outbound_secret):
            if isinstance(val, str) and val:
                candidates.append(val)
        for val in self.extra_tokens.values():
            if isinstance(val, str) and val:
                candidates.append(val)
        return tuple(dict.fromkeys(candidates))

    def scrub_text(self, text: str) -> str:
        """Mask both exact session token values and pattern-based secrets in text."""
        return redact_text(str(text), secrets=self.secret_values())


class RuntimeStateRegistry:
    """Thread-safe RAM registry for ephemeral World MCP tokens and webhook secrets."""

    def __init__(self, *, max_retired_secrets: int = DEFAULT_MAX_RETIRED_SECRETS) -> None:
        if (
            isinstance(max_retired_secrets, bool)
            or not isinstance(max_retired_secrets, int)
            or max_retired_secrets < 0
        ):
            raise RuntimeStateError("max_retired_secrets must be a non-negative integer.")
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionCredentials] = {}
        self._max_retired_secrets = max_retired_secrets
        self._retired_secrets: deque[str] = deque()

    def _retire_secret_values(self, secrets: Sequence[str]) -> None:
        if self._max_retired_secrets == 0:
            return
        for val in secrets:
            if not isinstance(val, str) or not val:
                continue
            if val in self._retired_secrets:
                self._retired_secrets.remove(val)
            self._retired_secrets.append(val)
            while len(self._retired_secrets) > self._max_retired_secrets:
                self._retired_secrets.popleft()

    def __repr__(self) -> str:
        with self._lock:
            return f"RuntimeStateRegistry(session_count={len(self._sessions)})"

    def __str__(self) -> str:
        return self.__repr__()

    def register(
        self,
        session_id: str,
        *,
        world_mcp_url: str | None = None,
        world_bearer_token: str | None = None,
        extra_tokens: Mapping[str, str] | None = None,
        webhook_secret: str | None = None,
        outbound_secret: str | None = None,
        token_expires_at: str | None = None,
        store_key: str | None = None,
        replace_on_store_mismatch: bool = False,
    ) -> SessionCredentials:
        """Store or update RAM-only credentials for an active session."""
        sid = _require_non_empty_str(session_id, "session_id")
        clean_url = _optional_non_empty_str(world_mcp_url, "world_mcp_url")
        clean_bearer = _optional_non_empty_str(world_bearer_token, "world_bearer_token")
        clean_wh = _optional_non_empty_str(webhook_secret, "webhook_secret")
        clean_out = _optional_non_empty_str(outbound_secret, "outbound_secret")
        clean_exp = _optional_non_empty_str(token_expires_at, "token_expires_at")

        clean_extra: dict[str, str] = {}
        if extra_tokens is not None:
            for k, v in extra_tokens.items():
                key = _require_non_empty_str(k, "extra_tokens.key")
                val = _require_non_empty_str(v, f"extra_tokens[{key}]")
                clean_extra[key] = val

        with self._lock:
            existing = self._sessions.get(sid)
            if existing is not None and not replace_on_store_mismatch:
                if existing.store_key is not None and store_key is not None and existing.store_key != store_key:
                    raise RuntimeStateError(
                        f"Session {sid!r} already registered under a different store_key."
                    )
            lifecycle = LIFECYCLE_ACTIVE
            if existing is not None and existing.lifecycle_state == LIFECYCLE_STOPPED:
                lifecycle = LIFECYCLE_STOPPED
                clean_bearer = None
                clean_extra = {}

            creds = SessionCredentials(
                session_id=sid,
                world_mcp_url=clean_url,
                world_bearer_token=clean_bearer,
                extra_tokens=clean_extra,
                webhook_secret=clean_wh,
                outbound_secret=clean_out,
                token_expires_at=clean_exp,
                store_key=store_key,
                lifecycle_state=lifecycle,
            )
            if existing is not None:
                active_new = set(creds.secret_values())
                self._retire_secret_values(
                    [s for s in existing.secret_values() if s not in active_new]
                )
            self._sessions[sid] = creds
            return creds

    def get(self, session_id: str) -> SessionCredentials | None:
        """Return RAM credentials for `session_id`, or None if absent."""
        with self._lock:
            return self._sessions.get(session_id)

    def mark_stopped(self, session_id: str) -> SessionCredentials | None:
        """Transition RAM state to stopped and immediately wipe World bearer tokens."""
        sid = _require_non_empty_str(session_id, "session_id")
        with self._lock:
            existing = self._sessions.get(sid)
            if existing is None:
                creds = SessionCredentials(session_id=sid, lifecycle_state=LIFECYCLE_STOPPED)
            else:
                creds = SessionCredentials(
                    session_id=existing.session_id,
                    world_mcp_url=existing.world_mcp_url,
                    world_bearer_token=None,
                    extra_tokens={},
                    webhook_secret=existing.webhook_secret,
                    outbound_secret=existing.outbound_secret,
                    token_expires_at=existing.token_expires_at,
                    store_key=existing.store_key,
                    lifecycle_state=LIFECYCLE_STOPPED,
                )
                active_kept = set(creds.secret_values())
                self._retire_secret_values(
                    [s for s in existing.secret_values() if s not in active_kept]
                )
            self._sessions[sid] = creds
            return creds

    def is_stopped(self, session_id: str) -> bool:
        """Return True when `session_id` has been stopped in RAM."""
        with self._lock:
            existing = self._sessions.get(session_id)
            return existing is not None and existing.lifecycle_state == LIFECYCLE_STOPPED

    def revoke_session(self, session_id: str) -> None:
        """Remove all ephemeral credentials for `session_id` from memory."""
        with self._lock:
            removed = self._sessions.pop(session_id, None)
            if removed is not None:
                self._retire_secret_values(removed.secret_values())

    def clear(self) -> None:
        """Clear all ephemeral runtime state (e.g. test isolation or process shutdown)."""
        with self._lock:
            self._sessions.clear()
            self._retired_secrets.clear()

    def all_secret_values(self) -> tuple[str, ...]:
        """Collect all known active and bounded retired session secrets for redaction."""
        with self._lock:
            values: list[str] = []
            for creds in self._sessions.values():
                values.extend(creds.secret_values())
            values.extend(self._retired_secrets)
            return tuple(sorted({v for v in values if v}, key=len, reverse=True))


class DailyBudgetTracker:
    """Thread-safe Decimal tracker enforcing a hard USD limit per simulated day."""

    def __init__(self, daily_limit_usd: float | Decimal = Decimal("5.00")) -> None:
        self._limit = _to_decimal_usd(daily_limit_usd, "daily_limit_usd")
        self._lock = threading.Lock()
        self._spent_by_day: dict[str, Decimal] = {}
        self._reserved_by_day: dict[str, Decimal] = {}
        self._reservations: dict[str, tuple[str, Decimal]] = {}

    @property
    def daily_limit_usd(self) -> Decimal:
        """Return configured immutable daily budget ceiling."""
        return self._limit

    def reserve(self, reservation_id: str, sim_day: str, amount_usd: float | Decimal) -> None:
        """Reserve estimated USD spend for `sim_day`, raising BudgetExceededError over cap."""
        rid = _require_non_empty_str(reservation_id, "reservation_id")
        day = _require_non_empty_str(sim_day, "sim_day")
        amount = _to_decimal_usd(amount_usd, "amount_usd")

        with self._lock:
            if rid in self._reservations:
                return
            used = self._spent_by_day.get(day, Decimal("0")) + self._reserved_by_day.get(
                day, Decimal("0")
            )
            if used + amount > self._limit:
                raise BudgetExceededError(
                    f"Simulated day {day} spend {used + amount} exceeds hard cap {self._limit} USD."
                )
            self._reserved_by_day[day] = self._reserved_by_day.get(day, Decimal("0")) + amount
            self._reservations[rid] = (day, amount)

    def commit(self, reservation_id: str, actual_cost_usd: float | Decimal) -> None:
        """Finalize a reservation with actual USD spent (releases excess reservation)."""
        rid = _require_non_empty_str(reservation_id, "reservation_id")
        actual = _to_decimal_usd(actual_cost_usd, "actual_cost_usd")

        with self._lock:
            entry = self._reservations.pop(rid, None)
            if entry is None:
                raise BudgetValidationError(f"Unknown reservation_id: {rid!r}")
            day, reserved = entry
            self._reserved_by_day[day] = max(
                Decimal("0"), self._reserved_by_day.get(day, Decimal("0")) - reserved
            )
            new_spent = self._spent_by_day.get(day, Decimal("0")) + actual
            self._spent_by_day[day] = new_spent

    def release(self, reservation_id: str) -> None:
        """Cancel an unused reservation (e.g. failed request before cost incurred)."""
        rid = _require_non_empty_str(reservation_id, "reservation_id")
        with self._lock:
            entry = self._reservations.pop(rid, None)
            if entry is None:
                return
            day, reserved = entry
            self._reserved_by_day[day] = max(
                Decimal("0"), self._reserved_by_day.get(day, Decimal("0")) - reserved
            )

    def spent_for_day(self, sim_day: str) -> Decimal:
        """Return committed USD spend for `sim_day`."""
        with self._lock:
            return self._spent_by_day.get(sim_day, Decimal("0"))
