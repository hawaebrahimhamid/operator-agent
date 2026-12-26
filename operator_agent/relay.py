"""Sim Hours MCP Relay client and ack-after-durable-processing worker.

Verified protocol constraints enforced here:
- Endpoint path: ``/api/mcp/relay`` with Bearer runtime credential.
- Verified tools: ``endpoint_inbox_next`` (``wait_s <= 25``),
  ``endpoint_inbox_ack``, and ``endpoint_reply`` (64 KiB output cap, XOR
  ``output`` / ``error``).
- Reply outcomes handled explicitly: ``accepted``, ``duplicate``, ``expired``,
  and ``unknown``.
- Strict durability invariant: an inbox item is NEVER acknowledged via
  ``endpoint_inbox_ack`` before its processing outcome is durably committed to
  ``OperatorStore``.
- Relay keys and secrets are held only in RAM and redacted from errors, logs,
  and traces.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import math
import os
import re
import time
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv
import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from operator_agent.config import redact_secrets, redact_text
from operator_agent.runtime_state import sanitize_for_persistence
from operator_agent.store import IdempotencyConflictError, OperatorStore
from operator_agent.tracing import JsonlTracer

logger = logging.getLogger(__name__)

ENV_RELAY_URL = "SIMHOURS_RELAY_URL"
ENV_RELAY_KEY = "SIMHOURS_RELAY_KEY"
DEFAULT_RELAY_PATH = "/api/mcp/relay"

DEFAULT_RELAY_WAIT_S = 20
MIN_RELAY_WAIT_S = 0
MAX_RELAY_WAIT_S = 25
MAX_RELAY_REPLY_BYTES = 65_536  # 64 KiB verified Relay output cap
MAX_RELAY_ERROR_MESSAGE_CHARS = 500
MAX_RETRY_DELAY_S = 10.0

VALID_RELAY_REPLY_STATUSES = frozenset({"accepted", "duplicate", "expired", "unknown"})
_PERMANENT_AUTH_STATUS_CODES = frozenset({401, 403})
_TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504})

_UNSET = object()

_SENSITIVE_TEXT_RE = re.compile(
    r"(?i)(?:authorization\s*[:=]\s*(?:(?:bearer|basic)\s+)?['\"]?[^\s'\";,}\]]+['\"]?|bearer\s+\S+|swrelay\.v1\.[A-Za-z0-9._-]+|whsec_[A-Za-z0-9+/=_-]+)"
)
_HTTP_STATUS_RE = re.compile(
    r"\bHTTP\s+([1-5]\d{2})\b|\bstatus(?:\s+code)?[:=\s]+([1-5]\d{2})\b",
    re.IGNORECASE,
)


class RelayError(RuntimeError):
    """Base error for Sim Hours Relay operations."""


class RelayConfigError(RelayError, ValueError):
    """Raised when Relay URL, credential, concurrency, or rate limit config is invalid."""


class RelayValidationError(RelayError, ValueError):
    """Raised when Relay inputs, inbox items, or reply payloads violate protocol rules."""


class RelayResponseError(RelayError):
    """Raised when the Relay endpoint returns malformed or missing fields."""


class RelayToolError(RelayError):
    """Raised when a Relay MCP transport or tool invocation fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        transient: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.transient = transient


class RelayAuthError(RelayToolError):
    """Raised when the Relay rejects bearer credentials (HTTP 401/403)."""


@dataclass(frozen=True)
class RelayConfig:
    """In-memory Relay endpoint configuration (``relay_key`` omitted from repr)."""

    relay_url: str
    relay_key: str = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "relay_url", validate_relay_url(self.relay_url))
        object.__setattr__(self, "relay_key", validate_relay_key(self.relay_key))

    def __repr__(self) -> str:
        return f"RelayConfig(relay_url={self.relay_url!r})"


@dataclass
class _RelayTransportState:
    last_status_code: int | None = None
    last_retry_after_s: float | None = None

    def record_response(self, response: Any) -> None:
        try:
            status = getattr(response, "status_code", None)
            if not isinstance(status, int) or isinstance(status, bool):
                return
            if 200 <= status < 400:
                self.last_status_code = None
                self.last_retry_after_s = None
                return
            self.last_status_code = status
            self.last_retry_after_s = _parse_retry_after(getattr(response, "headers", None))
        except Exception:
            return

    def consume(self) -> tuple[int | None, float | None]:
        status = self.last_status_code
        retry_after = self.last_retry_after_s
        self.last_status_code = None
        self.last_retry_after_s = None
        return status, retry_after


_RELAY_TRANSPORT_STATE: ContextVar[_RelayTransportState | None] = ContextVar(
    "_operator_relay_transport_state",
    default=None,
)


def _has_control_or_nul(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _contains_nul(value: Any) -> bool:
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, bytes):
        return b"\x00" in value
    if isinstance(value, Mapping):
        return any(_contains_nul(k) or _contains_nul(v) for k, v in value.items())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_nul(item) for item in value)
    return False


def scrub_relay_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Redact Relay bearer tokens and credential patterns from text."""
    cleaned = str(text)
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        if secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _SENSITIVE_TEXT_RE.sub("[REDACTED]", cleaned)
    return redact_text(cleaned)


def validate_relay_url(relay_url: Any, *, require_relay_path: bool = True) -> str:
    """Validate an HTTP(S) Relay URL pointing to ``/api/mcp/relay`` without userinfo."""
    if not isinstance(relay_url, str) or not relay_url.strip():
        raise RelayConfigError("relay_url must be a non-empty string.")
    if relay_url != relay_url.strip() or _has_control_or_nul(relay_url) or any(ch.isspace() for ch in relay_url):
        raise RelayConfigError("relay_url must not contain whitespace or control characters.")
    parsed = urlsplit(relay_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise RelayConfigError("relay_url must be a valid http or https URL with a host.")
    if parsed.username is not None or parsed.password is not None:
        raise RelayConfigError("relay_url must not embed userinfo credentials.")
    if parsed.fragment:
        raise RelayConfigError("relay_url must not include a URL fragment.")
    if parsed.query:
        raise RelayConfigError("relay_url must not include query parameters.")
    if require_relay_path and not parsed.path.rstrip("/").endswith(DEFAULT_RELAY_PATH):
        raise RelayConfigError(f"relay_url path must end with {DEFAULT_RELAY_PATH!r}.")
    return relay_url


def validate_relay_key(relay_key: Any) -> str:
    """Validate a non-empty Relay bearer credential."""
    if not isinstance(relay_key, str) or not relay_key.strip():
        raise RelayConfigError("relay_key must be a non-empty string.")
    if _has_control_or_nul(relay_key) or any(ch.isspace() for ch in relay_key):
        raise RelayConfigError("relay_key must not contain whitespace or control characters.")
    return relay_key


def load_relay_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = False,
) -> RelayConfig:
    """Load and validate Relay URL and bearer key from environment variables."""
    if env is None and load_dotenv_file:
        load_dotenv()
    source = env if env is not None else os.environ
    raw_url = source.get(ENV_RELAY_URL)
    raw_key = source.get(ENV_RELAY_KEY)
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise RelayConfigError(f"Missing required Relay environment variable {ENV_RELAY_URL!r}.")
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise RelayConfigError(f"Missing required Relay environment variable {ENV_RELAY_KEY!r}.")
    return RelayConfig(relay_url=raw_url, relay_key=raw_key)


def _validate_identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RelayValidationError(f"{field_name} must be a non-empty string.")
    if _has_control_or_nul(value):
        raise RelayValidationError(f"{field_name} must not contain control characters.")
    return value


def _serialize_json_object(value: Any, *, field_name: str) -> tuple[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise RelayValidationError(f"{field_name} must be a JSON object.")
    if _contains_nul(value):
        raise RelayValidationError(f"{field_name} must not contain NUL bytes.")
    try:
        serialized = json.dumps(dict(value), allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise RelayValidationError(f"{field_name} must be strictly JSON serializable: {exc}") from None
    if "\x00" in serialized:
        raise RelayValidationError(f"{field_name} must not contain NUL bytes.")
    decoded = json.loads(serialized)
    if not isinstance(decoded, dict):
        raise RelayValidationError(f"{field_name} must decode to a JSON object.")
    return serialized, decoded


def validate_relay_output(output: Any, *, secrets: Sequence[str] = ()) -> dict[str, Any]:
    """Validate ``endpoint_reply.output`` (JSON object, <= 64 KiB, no NUL bytes, no secrets)."""
    serialized, detached = _serialize_json_object(output, field_name="output")
    byte_length = len(serialized.encode("utf-8"))
    if byte_length > MAX_RELAY_REPLY_BYTES:
        raise RelayValidationError(
            f"Relay reply output exceeds {MAX_RELAY_REPLY_BYTES} UTF-8 bytes (got {byte_length})."
        )
    if _SENSITIVE_TEXT_RE.search(serialized):
        raise RelayValidationError("Relay reply output must not contain credential material.")
    for secret in secrets:
        if isinstance(secret, str) and secret and secret in serialized:
            raise RelayValidationError("Relay reply output must not contain active credential material.")
    return detached


def _contains_credential_material(text: str, secrets: Sequence[str] = ()) -> bool:
    if _SENSITIVE_TEXT_RE.search(text):
        return True
    for secret in secrets:
        if isinstance(secret, str) and secret and secret in text:
            return True
    return scrub_relay_secrets(text, secrets) != text


def validate_relay_error(error: Any, *, secrets: Sequence[str] = ()) -> dict[str, str]:
    """Validate ``endpoint_reply.error`` with required ``code`` and optional ``message`` (<= 500 chars)."""
    if not isinstance(error, Mapping):
        raise RelayValidationError(
            "Relay reply error must be an object containing 'code' and optional 'message' only."
        )
    keys = set(error.keys())
    if "code" not in keys or not keys.issubset({"code", "message"}):
        raise RelayValidationError(
            "Relay reply error must be an object containing 'code' and optional 'message' only."
        )
    code = error.get("code")
    if not isinstance(code, str) or not code.strip():
        raise RelayValidationError("Relay reply error.code must be a non-empty string.")
    if _has_control_or_nul(code) or any(ch.isspace() for ch in code):
        raise RelayValidationError("Relay reply error.code must not contain whitespace or control chars.")
    if _contains_credential_material(code, secrets):
        raise RelayValidationError("Relay reply error.code must not contain credential material.")

    validated: dict[str, str] = {"code": code}
    if "message" in keys:
        message = error.get("message")
        if not isinstance(message, str):
            raise RelayValidationError("Relay reply error.message must be a string.")
        if "\x00" in message:
            raise RelayValidationError("Relay reply error.message must not contain NUL bytes.")
        if len(message) > MAX_RELAY_ERROR_MESSAGE_CHARS:
            raise RelayValidationError(
                f"Relay reply error.message must not exceed {MAX_RELAY_ERROR_MESSAGE_CHARS} characters."
            )
        if _contains_credential_material(message, secrets):
            raise RelayValidationError("Relay reply error.message must not contain credential material.")
        validated["message"] = message
    return validated


def validate_relay_reply_arguments(
    message_id: Any,
    *,
    output: Any = _UNSET,
    error: Any = _UNSET,
    secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate ``endpoint_reply`` inputs using strict XOR of ``output`` vs ``error``."""
    clean_id = _validate_identifier(message_id, "message_id")
    has_output = output is not _UNSET
    has_error = error is not _UNSET
    if has_output == has_error:
        raise RelayValidationError("endpoint_reply requires exactly one of 'output' or 'error'.")
    if has_output:
        return {"message_id": clean_id, "output": validate_relay_output(output, secrets=secrets)}
    return {"message_id": clean_id, "error": validate_relay_error(error, secrets=secrets)}


def validate_relay_item(item: Any) -> dict[str, Any]:
    """Validate minimum confirmed Relay inbox item fields without inventing schemas.

    Confirmed fields: ``message_id`` and ``kind`` (kept opaque/extensible for
    provisional payloads).
    """
    _, detached = _serialize_json_object(item, field_name="item")
    message_id = _validate_identifier(detached.get("message_id"), "item.message_id")
    kind = _validate_identifier(detached.get("kind"), "item.kind")
    normalized = dict(detached)
    normalized["message_id"] = message_id
    normalized["kind"] = kind
    return normalized


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("retry-after")
    if not isinstance(raw, str) or not raw.strip():
        return None
    candidate = raw.strip()
    try:
        seconds = float(candidate)
    except ValueError:
        try:
            dt = parsedate_to_datetime(candidate)
        except (TypeError, ValueError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delay = (dt - datetime.now(timezone.utc)).total_seconds()
        return min(max(delay, 0.0), MAX_RETRY_DELAY_S)
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, MAX_RETRY_DELAY_S)


def _iter_leaves(exc: BaseException) -> list[BaseException]:
    leaves: list[BaseException] = []
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, BaseExceptionGroup):
            stack = list(cur.exceptions) + stack
            continue
        leaves.append(cur)
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        elif cur.__context__ is not None and not cur.__suppress_context__:
            stack.append(cur.__context__)
    return leaves


def _raise_if_cancellation(exc: BaseException) -> None:
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
        raise exc
    if isinstance(exc, BaseExceptionGroup):
        cancelled, _ = exc.split(
            lambda leaf: isinstance(leaf, (asyncio.CancelledError, KeyboardInterrupt, SystemExit))
        )
        if cancelled is not None:
            raise exc


def _format_safe_exception(exc: BaseException, secrets: Sequence[str] = ()) -> str:
    parts: list[str] = []
    for leaf in _iter_leaves(exc):
        detail = scrub_relay_secrets(str(leaf), secrets).strip()
        entry = f"{type(leaf).__name__}: {detail}" if detail else type(leaf).__name__
        if entry not in parts:
            parts.append(entry)
    return "; ".join(parts) if parts else scrub_relay_secrets(str(exc), secrets)


def _classify_relay_error(
    exc: BaseException,
    *,
    hook_status: int | None = None,
    hook_retry_after: float | None = None,
) -> tuple[int | None, float | None, bool, int | None]:
    auth_status: int | None = None
    status_code: int | None = hook_status
    transient = False
    retry_afters: list[float] = []
    if hook_retry_after is not None:
        retry_afters.append(hook_retry_after)

    for leaf in _iter_leaves(exc):
        if isinstance(leaf, RelayAuthError):
            code = getattr(leaf, "status_code", None)
            auth_status = code if code in _PERMANENT_AUTH_STATUS_CODES else 401
        elif isinstance(leaf, httpx2.HTTPStatusError):
            resp = leaf.response
            code = getattr(resp, "status_code", None)
            if isinstance(code, int):
                status_code = code
                if code in _PERMANENT_AUTH_STATUS_CODES:
                    auth_status = code
                elif code in _TRANSIENT_STATUS_CODES:
                    transient = True
                parsed_ra = _parse_retry_after(getattr(resp, "headers", None))
                if parsed_ra is not None:
                    retry_afters.append(parsed_ra)
        elif isinstance(
            leaf,
            (
                httpx2.TimeoutException,
                httpx2.ConnectError,
                httpx2.ReadError,
                httpx2.WriteError,
                httpx2.RemoteProtocolError,
                TimeoutError,
                asyncio.TimeoutError,
            ),
        ):
            transient = True

        attr_code = getattr(leaf, "status_code", None)
        if isinstance(attr_code, int):
            status_code = status_code or attr_code
            if attr_code in _PERMANENT_AUTH_STATUS_CODES:
                auth_status = attr_code
            elif attr_code in _TRANSIENT_STATUS_CODES:
                transient = True

        msg = str(leaf)
        for match in _HTTP_STATUS_RE.finditer(msg):
            raw = next((g for g in match.groups() if g is not None), None)
            if raw is None:
                continue
            parsed_code = int(raw)
            status_code = status_code or parsed_code
            if parsed_code in _PERMANENT_AUTH_STATUS_CODES:
                auth_status = parsed_code
            elif parsed_code in _TRANSIENT_STATUS_CODES:
                transient = True

    if auth_status is None and hook_status in _PERMANENT_AUTH_STATUS_CODES:
        auth_status = hook_status
    if hook_status in _TRANSIENT_STATUS_CODES:
        transient = True
    if auth_status is not None:
        transient = False

    return auth_status, (max(retry_afters) if retry_afters else None), transient, status_code


def _extract_structured_result(result: Any, tool_name: str, *, secrets: Sequence[str] = ()) -> dict[str, Any]:
    if result is None:
        raise RelayResponseError(f"Relay tool {tool_name!r} returned None.")
    if isinstance(result, Mapping):
        is_error = result.get("is_error", result.get("isError", False))
        structured = (
            result["structured_content"]
            if "structured_content" in result
            else result.get("structuredContent")
        )
        content = result.get("content")
    else:
        is_error = getattr(result, "is_error", getattr(result, "isError", False))
        structured = getattr(result, "structured_content", None)
        if structured is None:
            structured = getattr(result, "structuredContent", None)
        content = getattr(result, "content", None)

    if is_error:
        msg = "Relay MCP tool returned an error."
        if isinstance(content, list):
            parts = []
            for item in content:
                text = item.get("text") if isinstance(item, Mapping) else getattr(item, "text", None)
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            if parts:
                msg = "; ".join(parts)
        raise RelayToolError(f"Relay tool {tool_name!r} failed: {scrub_relay_secrets(msg, secrets)}")

    if isinstance(structured, Mapping):
        _, clean = _serialize_json_object(structured, field_name=f"{tool_name}.structuredContent")
        return clean

    if isinstance(content, list):
        for item in content:
            text = item.get("text") if isinstance(item, Mapping) else getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                try:
                    loaded = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(loaded, Mapping):
                    _, clean = _serialize_json_object(loaded, field_name=f"{tool_name}.text_json")
                    return clean

    raise RelayResponseError(f"Relay tool {tool_name!r} returned neither structuredContent nor JSON object text.")


class RelayClient:
    """Streamable HTTP MCP client for Sim Hours Relay (``/api/mcp/relay``)."""

    def __init__(
        self,
        config: RelayConfig,
        *,
        timeout_s: float = 35.0,
        sse_read_timeout_s: float = 40.0,
        max_concurrency: int = 1,
        min_request_interval_s: float = 0.0,
        max_transient_retries: int = 2,
        session_factory: Callable[[str, str], Any] | None = None,
        http_client_factory: Callable[[dict[str, str]], Any] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        if (
            not isinstance(max_concurrency, int)
            or isinstance(max_concurrency, bool)
            or max_concurrency < 1
        ):
            raise RelayConfigError("max_concurrency must be a positive integer.")
        if (
            isinstance(min_request_interval_s, bool)
            or not isinstance(min_request_interval_s, (int, float))
            or not math.isfinite(min_request_interval_s)
            or min_request_interval_s < 0
        ):
            raise RelayConfigError("min_request_interval_s must be a non-negative finite number.")
        if (
            not isinstance(max_transient_retries, int)
            or isinstance(max_transient_retries, bool)
            or max_transient_retries < 0
        ):
            raise RelayConfigError("max_transient_retries must be a non-negative integer.")

        self.config = config
        self.timeout_s = float(timeout_s)
        self.sse_read_timeout_s = float(sse_read_timeout_s)
        self.max_concurrency = max_concurrency
        self.min_request_interval_s = float(min_request_interval_s)
        self.max_transient_retries = max_transient_retries
        self._session_factory = session_factory
        self._http_client_factory = http_client_factory
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._monotonic_fn = monotonic_fn or time.monotonic
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._rate_lock = asyncio.Lock()
        self._last_request_at: float | None = None

    def __repr__(self) -> str:
        return f"RelayClient(relay_url={self.config.relay_url!r}, max_concurrency={self.max_concurrency})"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **kwargs: Any) -> RelayClient:
        return cls(load_relay_config(env), **kwargs)

    async def _acquire_rate_slot(self) -> None:
        if self.min_request_interval_s <= 0.0:
            return
        async with self._rate_lock:
            now = self._monotonic_fn()
            if self._last_request_at is not None:
                elapsed = now - self._last_request_at
                if elapsed < self.min_request_interval_s:
                    await self._sleep_fn(self.min_request_interval_s - elapsed)
                    now = self._monotonic_fn()
            self._last_request_at = now

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[Any]:
        """Open an authenticated MCP Streamable HTTP session to the Relay."""
        secrets = (self.config.relay_key,)
        if self._session_factory is not None:
            try:
                async with self._session_factory(self.config.relay_url, self.config.relay_key) as sess:
                    init_fn = getattr(sess, "initialize", None)
                    if callable(init_fn):
                        await init_fn()
                    yield sess
            except RelayError:
                raise
            except BaseException as exc:
                _raise_if_cancellation(exc)
                safe_msg = _format_safe_exception(exc, secrets)
                auth_status, retry_after_s, transient, status_code = _classify_relay_error(exc)
                if auth_status is not None:
                    raise RelayAuthError(
                        f"Relay auth failed (HTTP {auth_status}): {safe_msg}",
                        status_code=auth_status,
                    ) from None
                raise RelayToolError(
                    f"Relay session failed: {safe_msg}",
                    status_code=status_code,
                    retry_after_s=retry_after_s,
                    transient=transient,
                ) from None
            return

        headers = {"Authorization": f"Bearer {self.config.relay_key}"}
        timeout = httpx2.Timeout(self.timeout_s, read=self.sse_read_timeout_s)
        transport_state = _RelayTransportState()

        async def _on_response(response: httpx2.Response) -> None:
            transport_state.record_response(response)

        def _attach_hook(client: Any) -> Any:
            hooks = getattr(client, "event_hooks", None)
            if isinstance(hooks, dict):
                existing = hooks.get("response")
                if isinstance(existing, list):
                    existing.append(_on_response)
                else:
                    hooks["response"] = [_on_response]
            return client

        def _default_http_client(hdrs: dict[str, str]) -> Any:
            return httpx2.AsyncClient(headers=hdrs, timeout=timeout)

        client_factory = self._http_client_factory or _default_http_client
        state_token = _RELAY_TRANSPORT_STATE.set(transport_state)
        try:
            async with _attach_hook(client_factory(headers)) as http_client:
                async with streamable_http_client(
                    self.config.relay_url,
                    http_client=http_client,
                ) as (read_stream, write_stream):
                    async with ClientSession(
                        read_stream,
                        write_stream,
                        validate_tool_results=False,
                    ) as mcp_session:
                        await mcp_session.initialize()
                        yield mcp_session
        except RelayError:
            raise
        except BaseException as exc:
            _raise_if_cancellation(exc)
            safe_msg = _format_safe_exception(exc, secrets)
            hook_status, hook_retry_after = transport_state.consume()
            auth_status, retry_after_s, transient, status_code = _classify_relay_error(
                exc,
                hook_status=hook_status,
                hook_retry_after=hook_retry_after,
            )
            if auth_status is not None:
                raise RelayAuthError(
                    f"Relay auth failed (HTTP {auth_status}): {safe_msg}",
                    status_code=auth_status,
                ) from None
            raise RelayToolError(
                f"Relay connection failed: {safe_msg}",
                status_code=status_code,
                retry_after_s=retry_after_s,
                transient=transient,
            ) from None
        finally:
            _RELAY_TRANSPORT_STATE.reset(state_token)

    async def _call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: Any = None,
    ) -> dict[str, Any]:
        secrets = (self.config.relay_key,)

        async def _invoke_once(active_session: Any) -> Any:
            async with self._semaphore:
                await self._acquire_rate_slot()
                try:
                    return await active_session.call_tool(tool_name, arguments)
                except RelayError:
                    raise
                except BaseException as exc:
                    _raise_if_cancellation(exc)
                    safe_msg = _format_safe_exception(exc, secrets)
                    t_state = _RELAY_TRANSPORT_STATE.get()
                    hook_status, hook_retry_after = (
                        t_state.consume() if t_state is not None else (None, None)
                    )
                    auth_status, retry_after_s, transient, status_code = _classify_relay_error(
                        exc,
                        hook_status=hook_status,
                        hook_retry_after=hook_retry_after,
                    )
                    if auth_status is not None:
                        raise RelayAuthError(
                            f"Relay auth failed on {tool_name!r} (HTTP {auth_status}): {safe_msg}",
                            status_code=auth_status,
                        ) from None
                    raise RelayToolError(
                        f"Relay tool {tool_name!r} failed: {safe_msg}",
                        status_code=status_code,
                        retry_after_s=retry_after_s,
                        transient=transient,
                    ) from None

        if session is not None:
            raw_result = await _invoke_once(session)
        else:
            raw_result = None
            for attempt in range(self.max_transient_retries + 1):
                try:
                    async with self.open_session() as active_session:
                        raw_result = await _invoke_once(active_session)
                    break
                except RelayAuthError:
                    raise
                except RelayToolError as exc:
                    if not exc.transient or attempt >= self.max_transient_retries:
                        raise
                    delay = min(0.25 * (2**attempt), MAX_RETRY_DELAY_S)
                    if exc.retry_after_s is not None:
                        delay = min(max(delay, exc.retry_after_s), MAX_RETRY_DELAY_S)
                    if delay > 0.0:
                        await self._sleep_fn(delay)

        return _extract_structured_result(raw_result, tool_name, secrets=secrets)

    async def endpoint_inbox_next(
        self,
        wait_s: int = DEFAULT_RELAY_WAIT_S,
        *,
        session: Any = None,
    ) -> dict[str, Any] | None:
        """Poll the Relay inbox with verified bound ``0 <= wait_s <= 25``."""
        if (
            isinstance(wait_s, bool)
            or not isinstance(wait_s, int)
            or wait_s < MIN_RELAY_WAIT_S
            or wait_s > MAX_RELAY_WAIT_S
        ):
            raise RelayValidationError(
                f"wait_s must be an integer between {MIN_RELAY_WAIT_S} and {MAX_RELAY_WAIT_S}."
            )
        data = await self._call_tool("endpoint_inbox_next", {"wait_s": wait_s}, session=session)
        if "item" not in data:
            raise RelayResponseError("endpoint_inbox_next response is missing 'item'.")
        raw_item = data["item"]
        if raw_item is None:
            return None
        return validate_relay_item(raw_item)

    async def endpoint_inbox_ack(
        self,
        message_id: str,
        *,
        session: Any = None,
    ) -> bool:
        """Acknowledge a Relay inbox item via ``endpoint_inbox_ack``."""
        clean_id = _validate_identifier(message_id, "message_id")
        data = await self._call_tool("endpoint_inbox_ack", {"message_id": clean_id}, session=session)
        acked = data.get("acked")
        if not isinstance(acked, bool):
            raise RelayResponseError("endpoint_inbox_ack response.acked must be a boolean.")
        return acked

    async def endpoint_reply(
        self,
        message_id: str,
        *,
        output: Any = _UNSET,
        error: Any = _UNSET,
        session: Any = None,
    ) -> dict[str, Any]:
        """Submit an ``output`` (<= 64 KiB) or safe ``error`` reply and verify reply outcome."""
        args = validate_relay_reply_arguments(
            message_id,
            output=output,
            error=error,
            secrets=(self.config.relay_key,),
        )
        data = await self._call_tool("endpoint_reply", args, session=session)
        status = data.get("status")
        if not isinstance(status, str) or status not in VALID_RELAY_REPLY_STATUSES:
            raise RelayResponseError(
                f"endpoint_reply response.status ({status!r}) must be one of {sorted(VALID_RELAY_REPLY_STATUSES)}."
            )
        return data


RelayItemHandler = Callable[[dict[str, Any]], Awaitable[Mapping[str, Any]]]


class RelayWorker:
    """Executes Relay inbox items with ack-after-durable-processing semantics."""

    def __init__(
        self,
        *,
        client: RelayClient,
        store: OperatorStore,
        item_handler: RelayItemHandler,
        tracer: JsonlTracer | None = None,
        wait_s: int = DEFAULT_RELAY_WAIT_S,
        max_reply_retries: int = 2,
        secret_provider: Callable[[], Sequence[str]] | None = None,
        now_ms_fn: Callable[[], float] | None = None,
    ) -> None:
        if (
            isinstance(wait_s, bool)
            or not isinstance(wait_s, int)
            or wait_s < MIN_RELAY_WAIT_S
            or wait_s > MAX_RELAY_WAIT_S
        ):
            raise RelayValidationError(
                f"wait_s must be an integer between {MIN_RELAY_WAIT_S} and {MAX_RELAY_WAIT_S}."
            )
        if now_ms_fn is not None and not callable(now_ms_fn):
            raise RelayValidationError("now_ms_fn must be callable.")
        self.client = client
        self.store = store
        self.item_handler = item_handler
        self.tracer = tracer
        self.wait_s = wait_s
        self.max_reply_retries = max_reply_retries
        self._secret_provider = secret_provider
        self._now_ms_fn: Callable[[], float] = (
            now_ms_fn if now_ms_fn is not None else (lambda: time.time() * 1000.0)
        )

    def _active_secrets(self) -> tuple[str, ...]:
        collected = [self.client.config.relay_key]
        if self._secret_provider is not None:
            try:
                for s in self._secret_provider():
                    if isinstance(s, str) and s:
                        collected.append(s)
            except Exception:
                pass
        return tuple(sorted(set(collected), key=len, reverse=True))

    def _trace(self, *, run_id: str, action: str, reason: str, metadata: dict[str, Any]) -> None:
        if self.tracer is None:
            return
        secrets = self._active_secrets()
        safe_meta = redact_secrets(metadata, secrets=secrets)
        self.tracer.record(
            run_id=run_id,
            trigger="relay_worker",
            agent="relay_worker",
            context_summary=scrub_relay_secrets(action, secrets),
            action=action,
            reason=scrub_relay_secrets(reason, secrets),
            metadata=safe_meta if isinstance(safe_meta, dict) else {"value": safe_meta},
        )

    def _prepare_reply_kwargs(self, raw_outcome: Mapping[str, Any]) -> dict[str, Any]:
        """Validate/normalize handler result into XOR output/error respecting 64 KiB cap."""
        secrets = self._active_secrets()
        if "error" in raw_outcome and "output" not in raw_outcome:
            raw_error = raw_outcome["error"]
            candidate_error: Any = raw_error
            if isinstance(raw_error, Mapping) and isinstance(raw_error.get("message"), str):
                raw_message = raw_error["message"]
                if len(raw_message) <= MAX_RELAY_ERROR_MESSAGE_CHARS:
                    candidate_error = dict(raw_error)
                    candidate_error["message"] = scrub_relay_secrets(raw_message, secrets)
            try:
                return {"error": validate_relay_error(candidate_error, secrets=secrets)}
            except RelayValidationError:
                return {"error": {"code": "handler_error"}}

        candidate_output = raw_outcome["output"] if "output" in raw_outcome else dict(raw_outcome)
        clean_candidate = sanitize_for_persistence(candidate_output, secrets=secrets)
        try:
            clean_output = validate_relay_output(clean_candidate, secrets=secrets)
            return {"output": clean_output}
        except RelayValidationError as exc:
            msg = str(exc)
            if "exceeds" in msg:
                return {"error": {"code": "output_too_large"}}
            return {"error": {"code": "invalid_output"}}

    async def _sleep_with_stop(
        self,
        delay_s: float,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Sleep up to ``delay_s`` while waking immediately if ``stop_event`` is set."""
        if delay_s <= 0.0:
            return
        if stop_event is None or self.client._sleep_fn is not asyncio.sleep:
            await self.client._sleep_fn(delay_s)
            return
        if stop_event.is_set():
            return
        stop_task = asyncio.create_task(stop_event.wait())
        sleep_task = asyncio.create_task(asyncio.sleep(delay_s))
        try:
            done, pending = await asyncio.wait(
                {stop_task, sleep_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        except BaseException:
            stop_task.cancel()
            sleep_task.cancel()
            await asyncio.gather(stop_task, sleep_task, return_exceptions=True)
            raise

    @staticmethod
    def _extract_deadline_ms(item: Mapping[str, Any]) -> tuple[bool, float | None]:
        """Return ``(has_deadline, deadline_ms)``; malformed deadlines fail closed to ``None``."""
        raw_deadline_ms = item.get("deadline_ms")
        if raw_deadline_ms is not None:
            if (
                isinstance(raw_deadline_ms, (int, float))
                and not isinstance(raw_deadline_ms, bool)
            ):
                parsed_ms = float(raw_deadline_ms)
                if math.isfinite(parsed_ms):
                    return True, parsed_ms
            return True, None

        raw_deadline = item.get("deadline")
        if raw_deadline is not None:
            if isinstance(raw_deadline, str):
                text = raw_deadline.strip()
                if text:
                    if text.endswith(("Z", "z")):
                        text = f"{text[:-1]}+00:00"
                    try:
                        parsed_dt = datetime.fromisoformat(text)
                    except ValueError:
                        return True, None
                    if parsed_dt.tzinfo is None:
                        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
                    epoch_ms = parsed_dt.timestamp() * 1000.0
                    if math.isfinite(epoch_ms):
                        return True, epoch_ms
            return True, None

        return False, None

    def _remaining_deadline_ms(self, item: Mapping[str, Any]) -> float | None:
        """Compute remaining milliseconds until deadline, or ``None`` if no deadline was given."""
        has_deadline, deadline_ms = self._extract_deadline_ms(item)
        if not has_deadline:
            return None
        if deadline_ms is None:
            return 0.0
        now_ms = float(self._now_ms_fn())
        if not math.isfinite(now_ms):
            return 0.0
        return deadline_ms - now_ms

    async def process_once(
        self,
        *,
        session: Any = None,
        stop_event: asyncio.Event | None = None,
    ) -> dict[str, Any] | None:
        """Poll once, record outcome durably FIRST, then ack and reply."""
        item = await self.client.endpoint_inbox_next(wait_s=self.wait_s, session=session)
        if item is None:
            return None

        if stop_event is not None and stop_event.is_set():
            # Leave unacked if shutdown was requested before processing began.
            return {
                "message_id": item["message_id"],
                "kind": item["kind"],
                "durably_recorded": False,
                "acked": False,
                "replied": False,
                "interrupted": True,
            }

        message_id = item["message_id"]
        kind = item["kind"]
        raw_tool = item.get("tool")
        tool_name = raw_tool.strip() if isinstance(raw_tool, str) and raw_tool.strip() else None
        secrets = self._active_secrets()

        def _extract_error_code(rk: Mapping[str, Any]) -> str | None:
            err = rk.get("error")
            if isinstance(err, Mapping) and err.get("code") is not None:
                return str(err["code"])
            return None

        def _log_processed_item(
            *,
            acked_val: bool,
            reply_status_val: str | None,
            error_code_val: str | None,
        ) -> None:
            safe_msg_id = scrub_relay_secrets(message_id, secrets)
            safe_kind = scrub_relay_secrets(kind, secrets)
            safe_tool = scrub_relay_secrets(tool_name, secrets) if tool_name else None
            safe_reply = scrub_relay_secrets(reply_status_val, secrets) if reply_status_val else None
            safe_err = scrub_relay_secrets(error_code_val, secrets) if error_code_val else None
            structured: dict[str, Any] = {
                "message_id": safe_msg_id,
                "kind": safe_kind,
                "tool": safe_tool,
                "acked": acked_val,
                "reply_status": safe_reply,
            }
            if safe_err is not None:
                structured["error_code"] = safe_err
                logger.info(
                    "Processed Relay item message_id=%s kind=%s tool=%s acked=%s reply_status=%s error_code=%s",
                    safe_msg_id,
                    safe_kind,
                    safe_tool,
                    acked_val,
                    safe_reply,
                    safe_err,
                    extra={"structured": structured},
                )
            else:
                logger.info(
                    "Processed Relay item message_id=%s kind=%s tool=%s acked=%s reply_status=%s",
                    safe_msg_id,
                    safe_kind,
                    safe_tool,
                    acked_val,
                    safe_reply,
                    extra={"structured": structured},
                )

        # Step 1: Durably execute & persist outcome BEFORE calling endpoint_inbox_ack.
        durable_record: dict[str, Any] | None = None
        deadline_exceeded = False
        try:
            claim_status, existing = self.store.claim_idempotency(
                "relay_inbox",
                message_id,
                {"message_id": message_id, "kind": kind},
            )
        except IdempotencyConflictError as exc:
            logger.warning(
                "Relay idempotency conflict for message_id=%s: %s",
                message_id,
                scrub_relay_secrets(str(exc), secrets),
            )
            durable_record = {"reply_kwargs": {"error": {"code": "idempotency_conflict"}}}
        else:
            if claim_status == "existing" and existing is not None and existing.get("response") is not None:
                durable_record = dict(existing["response"])
            else:
                try:
                    remaining_ms = self._remaining_deadline_ms(item)
                    if remaining_ms is not None and remaining_ms <= 0.0:
                        deadline_exceeded = True
                        logger.warning(
                            "Relay item deadline already expired before execution for message_id=%s kind=%s.",
                            message_id,
                            kind,
                        )
                        self._trace(
                            run_id=message_id,
                            action="relay.deadline_exceeded",
                            reason="expired_before_execution",
                            metadata={
                                "message_id": message_id,
                                "kind": kind,
                                "stage": "before_handler",
                            },
                        )
                        reply_kwargs = {"error": {"code": "deadline_exceeded"}}
                    else:
                        try:
                            if remaining_ms is not None:
                                raw_outcome = await asyncio.wait_for(
                                    self.item_handler(dict(item)),
                                    timeout=remaining_ms / 1000.0,
                                )
                            else:
                                raw_outcome = await self.item_handler(dict(item))
                        except asyncio.TimeoutError:
                            if stop_event is not None and stop_event.is_set():
                                self.store.release_idempotency("relay_inbox", message_id)
                                return {
                                    "message_id": message_id,
                                    "kind": kind,
                                    "durably_recorded": False,
                                    "acked": False,
                                    "replied": False,
                                    "interrupted": True,
                                }
                            deadline_exceeded = True
                            logger.warning(
                                "Relay item handler exceeded deadline for message_id=%s kind=%s.",
                                message_id,
                                kind,
                            )
                            self._trace(
                                run_id=message_id,
                                action="relay.deadline_exceeded",
                                reason="handler_timeout",
                                metadata={
                                    "message_id": message_id,
                                    "kind": kind,
                                    "stage": "during_handler",
                                },
                            )
                            reply_kwargs = {"error": {"code": "deadline_exceeded"}}
                        else:
                            if stop_event is not None and stop_event.is_set():
                                self.store.release_idempotency("relay_inbox", message_id)
                                return {
                                    "message_id": message_id,
                                    "kind": kind,
                                    "durably_recorded": False,
                                    "acked": False,
                                    "replied": False,
                                    "interrupted": True,
                                }
                            reply_kwargs = self._prepare_reply_kwargs(raw_outcome)

                    durable_record = self.store.complete_idempotency(
                        "relay_inbox",
                        message_id,
                        sanitize_for_persistence(
                            {"reply_kwargs": reply_kwargs, "kind": kind},
                            secrets=secrets,
                        ),
                        secrets=secrets,
                    )
                except BaseException:
                    self.store.release_idempotency("relay_inbox", message_id)
                    raise

        reply_kwargs = dict(durable_record["reply_kwargs"])
        error_code = _extract_error_code(reply_kwargs)

        # Step 2: Acknowledge ONLY after durable persistence succeeded.
        acked = await self.client.endpoint_inbox_ack(message_id, session=session)
        if not acked:
            self._trace(
                run_id=message_id,
                action="relay.ack_skipped",
                reason="not_acked",
                metadata={"message_id": message_id, "kind": kind, "durably_recorded": True},
            )
            _log_processed_item(
                acked_val=False,
                reply_status_val=None,
                error_code_val=error_code,
            )
            return {
                "message_id": message_id,
                "kind": kind,
                "durably_recorded": True,
                "acked": False,
                "replied": False,
            }

        # Step 3: Reply and handle all verified statuses safely.
        reply_res: dict[str, Any] | None = None
        for attempt in range(self.max_reply_retries + 1):
            reply_session = session if attempt == 0 else None
            try:
                reply_res = await self.client.endpoint_reply(
                    message_id,
                    session=reply_session,
                    **reply_kwargs,
                )
                break
            except RelayAuthError:
                raise
            except (RelayToolError, RelayResponseError) as exc:
                if attempt >= self.max_reply_retries:
                    raise
                delay = min(0.25 * (2**attempt), MAX_RETRY_DELAY_S)
                ra = getattr(exc, "retry_after_s", None)
                if ra is not None:
                    delay = min(max(delay, ra), MAX_RETRY_DELAY_S)
                await self._sleep_with_stop(delay, stop_event)

        assert reply_res is not None
        reply_status = str(reply_res["status"])
        if reply_status in {"expired", "unknown"}:
            logger.warning(
                "Relay endpoint_reply returned non-accepted status=%s for message_id=%s.",
                reply_status,
                message_id,
            )

        self._trace(
            run_id=message_id,
            action="relay.processed",
            reason=reply_status,
            metadata={
                "message_id": message_id,
                "kind": kind,
                "durably_recorded": True,
                "acked": True,
                "reply_status": reply_status,
            },
        )
        _log_processed_item(
            acked_val=True,
            reply_status_val=reply_status,
            error_code_val=error_code,
        )
        result: dict[str, Any] = {
            "message_id": message_id,
            "kind": kind,
            "durably_recorded": True,
            "acked": True,
            "replied": True,
            "reply_status": reply_status,
        }
        if deadline_exceeded:
            result["deadline_exceeded"] = True
        return result

    async def run(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        max_iterations: int | None = None,
        max_consecutive_errors: int | None = None,
        reconnect_delay_s: float = 0.5,
        max_reconnect_delay_s: float = MAX_RETRY_DELAY_S,
    ) -> dict[str, int]:
        """Continuously poll the Relay inbox until stopped, cancelled, or bounded.

        Only safe inbox polling reconnects automatically; non-idempotent handlers
        are guarded by SQLite ``claim_idempotency`` and never retried blindly.
        """
        if max_iterations is not None and (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 0
        ):
            raise RelayValidationError("max_iterations must be a non-negative integer.")
        if max_consecutive_errors is not None and (
            isinstance(max_consecutive_errors, bool)
            or not isinstance(max_consecutive_errors, int)
            or max_consecutive_errors < 1
        ):
            raise RelayValidationError("max_consecutive_errors must be a positive integer.")
        if (
            isinstance(reconnect_delay_s, bool)
            or not isinstance(reconnect_delay_s, (int, float))
            or not math.isfinite(reconnect_delay_s)
            or reconnect_delay_s < 0.0
        ):
            raise RelayValidationError("reconnect_delay_s must be a non-negative finite number.")
        if (
            isinstance(max_reconnect_delay_s, bool)
            or not isinstance(max_reconnect_delay_s, (int, float))
            or not math.isfinite(max_reconnect_delay_s)
            or max_reconnect_delay_s < reconnect_delay_s
        ):
            raise RelayValidationError(
                "max_reconnect_delay_s must be a finite number >= reconnect_delay_s."
            )

        iterations = 0
        handled = 0
        skipped_unacked = 0
        consecutive_errors = 0
        delay = float(reconnect_delay_s)

        def _should_stop() -> bool:
            if stop_event is not None and stop_event.is_set():
                return True
            if max_iterations is not None and iterations >= max_iterations:
                return True
            return False

        while not _should_stop():
            try:
                async with self.client.open_session() as active_session:
                    while not _should_stop():
                        outcome = await self.process_once(
                            session=active_session,
                            stop_event=stop_event,
                        )
                        iterations += 1
                        consecutive_errors = 0
                        delay = float(reconnect_delay_s)
                        if outcome is None:
                            continue
                        if outcome.get("acked"):
                            handled += 1
                        else:
                            skipped_unacked += 1
            except asyncio.CancelledError:
                raise
            except (RelayConfigError, RelayValidationError, RelayAuthError) as exc:
                safe_msg = scrub_relay_secrets(str(exc), self._active_secrets())
                if isinstance(exc, RelayAuthError):
                    logger.error(
                        "Relay authentication failed; stopping RelayWorker: %s",
                        safe_msg,
                    )
                    if safe_msg != str(exc):
                        raise RelayAuthError(safe_msg, status_code=exc.status_code) from None
                elif safe_msg != str(exc):
                    raise type(exc)(safe_msg) from None
                raise
            except (RelayToolError, RelayResponseError, Exception) as exc:
                auth_status, retry_after_s, _transient, _status_code = _classify_relay_error(exc)
                if auth_status is not None:
                    safe_auth = scrub_relay_secrets(str(exc), self._active_secrets())
                    logger.error("Relay authentication failed; stopping RelayWorker: %s", safe_auth)
                    raise RelayAuthError(safe_auth, status_code=auth_status) from None

                consecutive_errors += 1
                logger.warning(
                    "RelayWorker loop error (%d): %s",
                    consecutive_errors,
                    _format_safe_exception(exc, self._active_secrets()),
                )
                if _should_stop():
                    break
                if max_consecutive_errors is not None and consecutive_errors >= max_consecutive_errors:
                    raise
                wait_delay = delay
                if retry_after_s is not None:
                    wait_delay = max(wait_delay, retry_after_s)
                if getattr(exc, "retry_after_s", None) is not None:
                    wait_delay = max(wait_delay, float(exc.retry_after_s))
                wait_delay = min(wait_delay, float(max_reconnect_delay_s))
                await self._sleep_with_stop(wait_delay, stop_event)
                delay = min(max(delay * 2.0, float(reconnect_delay_s)), float(max_reconnect_delay_s))

        return {
            "iterations": iterations,
            "handled": handled,
            "skipped_unacked": skipped_unacked,
        }
