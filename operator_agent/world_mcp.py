"""Schema-independent World MCP client using MCP Streamable HTTP.

Key guarantees:
- Dynamically discovers available World tools via ``tools/list`` rather than
  hardcoding Market Week tool names or schemas.
- Reads runtime URLs and bearer credentials exclusively from the in-memory
  ``RuntimeStateRegistry`` (never from SQLite or persisted artifacts).
- Validates tool inputs against discovered JSON Schemas before sending calls.
- Enforces the dual RAM + SQLite kill switch immediately before every World
  write call and records ``blocked_stopped`` / ``executed`` / ``failed`` outcomes
  in ``OperatorStore``.
- Uses bounded retries only for safe read-only operations and never blindly
  retries potentially non-idempotent World writes.
- Redacts bearer tokens and secret material from exceptions, logs, and traces.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import math
import re
from typing import Any
from urllib.parse import urlsplit

import httpx2
import jsonschema
from mcp import types
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from operator_agent.config import apply_text_scrubber, redact_secrets, redact_text
from operator_agent.runtime_state import (
    LIFECYCLE_STOPPED,
    RuntimeStateRegistry,
    SessionCredentials,
)
from operator_agent.store import (
    OperatorStore,
    SessionNotFoundError,
    SessionStoppedError,
)
from operator_agent.tracing import JsonlTracer

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 15.0
DEFAULT_SSE_READ_TIMEOUT_S = 30.0
DEFAULT_MAX_TRANSIENT_RETRIES = 2
MAX_PAGINATION_PAGES = 100
MAX_RETRY_DELAY_S = 10.0

_PERMANENT_AUTH_STATUS_CODES = frozenset({401, 403})
_TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 502, 503, 504})
_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+([1-5]\d{2})\b|\bstatus(?:\s+code)?[:=\s]+([1-5]\d{2})\b", re.IGNORECASE)
_TRANSIENT_TEXT_RE = re.compile(
    r"\b(?:429|502|503|504|timed?\s*out|timeout|connection\s+reset|temporarily\s+unavailable|remote\s+protocol)\b",
    re.IGNORECASE,
)


class WorldMcpError(RuntimeError):
    """Base error for World MCP client failures."""


class WorldMcpConfigError(WorldMcpError, ValueError):
    """Raised when World MCP URL, bearer token, or client options are invalid."""


class WorldMcpValidationError(WorldMcpError, ValueError):
    """Raised when a tool name or argument payload fails catalog/schema checks."""


class WorldMcpResponseError(WorldMcpError):
    """Raised when the remote MCP server returns malformed or unsafe metadata/results."""


class WorldMcpAuthError(WorldMcpError):
    """Raised on missing credentials, 401/403 HTTP auth errors, or expired tokens."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class WorldMcpToolError(WorldMcpError):
    """Raised on MCP transport failures or remote tool errors."""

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


class WorldMcpStoppedError(WorldMcpError, SessionStoppedError):
    """Raised when a World MCP write is blocked because the session is stopped."""


class WorldMcpSessionNotFoundError(WorldMcpError, SessionNotFoundError):
    """Raised when a World MCP call references an unknown session."""


@dataclass
class _TransportFailureState:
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
            self.last_retry_after_s = _parse_retry_after(
                getattr(response, "headers", None)
            )
        except Exception:
            return

    def consume(self) -> tuple[int | None, float | None]:
        status = self.last_status_code
        retry_after = self.last_retry_after_s
        self.last_status_code = None
        self.last_retry_after_s = None
        return status, retry_after


_TRANSPORT_STATE: ContextVar[_TransportFailureState | None] = ContextVar(
    "_world_mcp_transport_state",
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


def _scrub_secret_values(
    text: str,
    secrets: Sequence[str] = (),
    *,
    text_scrubber: Callable[[str], str] | None = None,
) -> str:
    cleaned = text
    for secret in secrets:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = redact_text(cleaned)
    if text_scrubber is not None:
        cleaned = text_scrubber(cleaned)
    return cleaned


def _scrub_payload(
    value: Any,
    secrets: Sequence[str] = (),
    *,
    text_scrubber: Callable[[str], str] | None = None,
) -> Any:
    redacted = redact_secrets(value, secrets=secrets)
    if isinstance(redacted, str):
        return _scrub_secret_values(redacted, secrets, text_scrubber=text_scrubber)
    if isinstance(redacted, dict):
        return {
            k: _scrub_payload(v, secrets, text_scrubber=text_scrubber)
            for k, v in redacted.items()
        }
    if isinstance(redacted, list):
        return [
            _scrub_payload(item, secrets, text_scrubber=text_scrubber)
            for item in redacted
        ]
    return redacted


def _validate_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise WorldMcpConfigError("world_mcp_url must be a non-empty URL string.")
    if url != url.strip() or _has_control_or_nul(url) or any(ch.isspace() for ch in url):
        raise WorldMcpConfigError("world_mcp_url must not contain whitespace or control characters.")
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise WorldMcpConfigError("world_mcp_url must use http or https.")
    if not parsed.netloc or not parsed.hostname:
        raise WorldMcpConfigError("world_mcp_url must include a host.")
    if parsed.username is not None or parsed.password is not None:
        raise WorldMcpConfigError("world_mcp_url must not embed userinfo credentials.")
    if parsed.fragment:
        raise WorldMcpConfigError("world_mcp_url must not include a URL fragment.")
    if parsed.query:
        raise WorldMcpConfigError("world_mcp_url must not include query parameters.")
    return url


def _validate_bearer_token(token: str) -> str:
    if not isinstance(token, str) or not token:
        raise WorldMcpAuthError("world_bearer_token is required in RAM.", status_code=401)
    if _has_control_or_nul(token) or any(ch.isspace() for ch in token):
        raise WorldMcpConfigError("world_bearer_token must not contain whitespace or control characters.")
    return token


def _validate_json_dict(
    value: Any,
    *,
    field_name: str,
    error_cls: type[Exception],
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise error_cls(f"{field_name} must be a JSON object/mapping.")
    if _contains_nul(value):
        raise error_cls(f"{field_name} must not contain NUL bytes.")
    raw = dict(value)
    try:
        serialized = json.dumps(raw, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise error_cls(f"{field_name} must be strictly JSON serializable: {exc}") from None
    if "\x00" in serialized:
        raise error_cls(f"{field_name} must not contain NUL bytes.")
    decoded = json.loads(serialized)
    if not isinstance(decoded, dict) or _contains_nul(decoded):
        raise error_cls(f"{field_name} must decode to a clean JSON object.")
    return decoded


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


def _iter_exception_leaves(exc: BaseException) -> list[BaseException]:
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


def _format_safe_exception(
    exc: BaseException,
    secrets: Sequence[str] = (),
    *,
    text_scrubber: Callable[[str], str] | None = None,
) -> str:
    parts: list[str] = []
    for leaf in _iter_exception_leaves(exc):
        detail = _scrub_secret_values(str(leaf), secrets, text_scrubber=text_scrubber).strip()
        entry = f"{type(leaf).__name__}: {detail}" if detail else type(leaf).__name__
        if entry not in parts:
            parts.append(entry)
    return "; ".join(parts) if parts else _scrub_secret_values(str(exc), secrets, text_scrubber=text_scrubber)


def _classify_transport_error(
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

    for leaf in _iter_exception_leaves(exc):
        if isinstance(leaf, httpx2.HTTPStatusError):
            resp = leaf.response
            code = getattr(resp, "status_code", None)
            if isinstance(code, int):
                status_code = code
                if code in _PERMANENT_AUTH_STATUS_CODES:
                    auth_status = code
                elif code in _TRANSIENT_HTTP_STATUS_CODES:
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

        code_attr = getattr(leaf, "status_code", None)
        if isinstance(code_attr, int):
            status_code = status_code or code_attr
            if code_attr in _PERMANENT_AUTH_STATUS_CODES:
                auth_status = code_attr
            elif code_attr in _TRANSIENT_HTTP_STATUS_CODES:
                transient = True

        msg = str(leaf)
        for match in _HTTP_STATUS_RE.finditer(msg):
            group_val = next((g for g in match.groups() if g is not None), None)
            if group_val is None:
                continue
            parsed_code = int(group_val)
            status_code = status_code or parsed_code
            if parsed_code in _PERMANENT_AUTH_STATUS_CODES:
                auth_status = parsed_code
            elif parsed_code in _TRANSIENT_HTTP_STATUS_CODES:
                transient = True
        if _TRANSIENT_TEXT_RE.search(msg):
            transient = True

    if auth_status is None and hook_status in _PERMANENT_AUTH_STATUS_CODES:
        auth_status = hook_status
    if hook_status in _TRANSIENT_HTTP_STATUS_CODES:
        transient = True
    if auth_status is not None:
        transient = False

    return auth_status, (max(retry_afters) if retry_afters else None), transient, status_code


def _normalize_tool_metadata(raw_tool: Any) -> dict[str, Any]:
    if isinstance(raw_tool, Mapping):
        name = raw_tool.get("name")
        title = raw_tool.get("title")
        description = raw_tool.get("description")
        input_schema = (
            raw_tool["input_schema"]
            if "input_schema" in raw_tool
            else raw_tool.get("inputSchema")
        )
        output_schema = (
            raw_tool["output_schema"]
            if "output_schema" in raw_tool
            else raw_tool.get("outputSchema")
        )
    else:
        name = getattr(raw_tool, "name", None)
        title = getattr(raw_tool, "title", None)
        description = getattr(raw_tool, "description", None)
        input_schema = getattr(raw_tool, "input_schema", None)
        if input_schema is None:
            input_schema = getattr(raw_tool, "inputSchema", None)
        output_schema = getattr(raw_tool, "output_schema", None)
        if output_schema is None:
            output_schema = getattr(raw_tool, "outputSchema", None)

    if (
        not isinstance(name, str)
        or not name
        or _has_control_or_nul(name)
        or any(ch.isspace() for ch in name)
    ):
        raise WorldMcpResponseError("Tool descriptor.name must be a non-empty identifier without whitespace.")

    if title is not None and (not isinstance(title, str) or "\x00" in title):
        raise WorldMcpResponseError(f"Tool {name!r} returned invalid title metadata.")
    if description is not None and (not isinstance(description, str) or "\x00" in description):
        raise WorldMcpResponseError(f"Tool {name!r} returned invalid description metadata.")

    clean_input_schema = (
        {"type": "object"}
        if input_schema is None
        else _validate_json_dict(
            input_schema,
            field_name=f"tool[{name!r}].input_schema",
            error_cls=WorldMcpResponseError,
        )
    )
    clean_output_schema = (
        None
        if output_schema is None
        else _validate_json_dict(
            output_schema,
            field_name=f"tool[{name!r}].output_schema",
            error_cls=WorldMcpResponseError,
        )
    )
    return {
        "name": name,
        "title": title,
        "description": description,
        "input_schema": clean_input_schema,
        "output_schema": clean_output_schema,
        "trusted": False,
    }


def _extract_error_text(result: Any) -> str:
    content = getattr(result, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = item.get("text") if isinstance(item, Mapping) else getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        if parts:
            return "; ".join(parts)
    return "MCP tool returned an error."


def _normalize_call_tool_result(
    result: Any,
    *,
    tool_name: str,
    secrets: Sequence[str],
    text_scrubber: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    if result is None:
        raise WorldMcpResponseError(f"MCP tool {tool_name!r} returned None.")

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

    if not isinstance(is_error, bool):
        raise WorldMcpResponseError(f"MCP tool {tool_name!r} returned non-boolean is_error.")
    if is_error:
        safe_err = _scrub_secret_values(_extract_error_text(result), secrets, text_scrubber=text_scrubber)
        raise WorldMcpToolError(f"MCP tool {tool_name!r} reported an error: {safe_err}")

    text_parts: list[str] = []
    if content is not None:
        if not isinstance(content, list):
            raise WorldMcpResponseError(f"MCP tool {tool_name!r} returned non-list content.")
        for item in content:
            text = item.get("text") if isinstance(item, Mapping) else getattr(item, "text", None)
            if text is None:
                continue
            if not isinstance(text, str) or "\x00" in text:
                raise WorldMcpResponseError(f"MCP tool {tool_name!r} returned invalid text content.")
            for secret in secrets:
                if secret and secret in text:
                    raise WorldMcpResponseError(
                        f"MCP tool {tool_name!r} response exposed credential material."
                    )
            if text_scrubber is not None and text_scrubber(text) != text:
                raise WorldMcpResponseError(
                    f"MCP tool {tool_name!r} response exposed credential material."
                )
            if text.strip():
                text_parts.append(text)

    combined_text = "\n".join(text_parts) if text_parts else None

    if structured is not None:
        clean_structured = _validate_json_dict(
            structured,
            field_name=f"tool[{tool_name!r}].structured_content",
            error_cls=WorldMcpResponseError,
        )
        serialized = json.dumps(clean_structured, allow_nan=False)
        for secret in secrets:
            if secret and secret in serialized:
                raise WorldMcpResponseError(
                    f"MCP tool {tool_name!r} response exposed credential material."
                )
        if text_scrubber is not None and text_scrubber(serialized) != serialized:
            raise WorldMcpResponseError(
                f"MCP tool {tool_name!r} response exposed credential material."
            )
        return {
            "tool": tool_name,
            "trusted": False,
            "data": clean_structured,
            "text": combined_text,
        }

    parsed_data: dict[str, Any] | None = None
    if combined_text is not None:
        try:
            loaded = json.loads(combined_text)
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            parsed_data = _validate_json_dict(
                loaded,
                field_name=f"tool[{tool_name!r}].text_json",
                error_cls=WorldMcpResponseError,
            )

    return {
        "tool": tool_name,
        "trusted": False,
        "data": parsed_data,
        "text": combined_text,
    }


class WorldMcpClient:
    """Persistent-kill-switch-aware MCP Streamable HTTP client for World tools."""

    def __init__(
        self,
        *,
        store: OperatorStore,
        runtime_registry: RuntimeStateRegistry,
        tracer: JsonlTracer | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        sse_read_timeout_s: float = DEFAULT_SSE_READ_TIMEOUT_S,
        max_transient_retries: int = DEFAULT_MAX_TRANSIENT_RETRIES,
        session_factory: Callable[[str, str], Any] | None = None,
        http_client_factory: Callable[[dict[str, str]], Any] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        secret_provider: Callable[[], Sequence[str]] | None = None,
        text_scrubber: Callable[[str], str] | None = None,
    ) -> None:
        if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise WorldMcpConfigError("timeout_s must be a positive finite number.")
        if (
            not isinstance(sse_read_timeout_s, (int, float))
            or isinstance(sse_read_timeout_s, bool)
            or not math.isfinite(sse_read_timeout_s)
            or sse_read_timeout_s <= 0
        ):
            raise WorldMcpConfigError("sse_read_timeout_s must be a positive finite number.")
        if (
            not isinstance(max_transient_retries, int)
            or isinstance(max_transient_retries, bool)
            or max_transient_retries < 0
        ):
            raise WorldMcpConfigError("max_transient_retries must be a non-negative integer.")

        self._store = store
        self._runtime_registry = runtime_registry
        self._tracer = tracer
        self.timeout_s = float(timeout_s)
        self.sse_read_timeout_s = float(sse_read_timeout_s)
        self.max_transient_retries = max_transient_retries
        self._session_factory = session_factory
        self._http_client_factory = http_client_factory
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._secret_provider = secret_provider
        self._text_scrubber = text_scrubber
        self._catalogs: dict[str, dict[str, dict[str, Any]]] = {}

    def _collect_secrets(
        self,
        session_id: str | None = None,
        extra: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Collect per-session and cross-session active secrets for safe redaction."""
        collected: list[str] = [s for s in extra if isinstance(s, str) and s]
        if session_id:
            creds = self._runtime_registry.get(session_id)
            if creds is not None:
                collected.extend(creds.secret_values())
        try:
            collected.extend(self._runtime_registry.all_secret_values())
        except Exception:
            pass
        if self._secret_provider is not None:
            try:
                for s in self._secret_provider():
                    if isinstance(s, str) and s:
                        collected.append(s)
            except Exception:
                pass
        return tuple(sorted(set(collected), key=len, reverse=True))

    def __repr__(self) -> str:
        return f"WorldMcpClient(cached_sessions={len(self._catalogs)})"

    def __str__(self) -> str:
        return self.__repr__()

    def get_catalog(self, session_id: str) -> dict[str, dict[str, Any]] | None:
        """Return a deep copy of the discovered tool catalog for ``session_id``, if any."""
        catalog = self._catalogs.get(session_id)
        if catalog is None:
            return None
        return json.loads(json.dumps(catalog, allow_nan=False))

    def _trace(
        self,
        event_type: str,
        *,
        session_id: str,
        payload: dict[str, Any],
        secrets: Sequence[str] = (),
    ) -> None:
        if self._tracer is None:
            return
        safe_payload = _scrub_payload(payload, secrets, text_scrubber=self._text_scrubber)
        meta = safe_payload if isinstance(safe_payload, dict) else {"value": safe_payload}
        summary = _scrub_secret_values(
            f"session={session_id} action={event_type}",
            secrets,
            text_scrubber=self._text_scrubber,
        )
        self._tracer.record(
            run_id=session_id,
            trigger="world_mcp",
            agent="world_mcp_client",
            context_summary=summary,
            action=event_type,
            reason=str(meta.get("detail") or meta.get("source") or event_type),
            metadata=meta,
        )

    def _resolve_credentials(self, session_id: str) -> tuple[str, str, SessionCredentials]:
        if self._store.is_session_stopped(session_id):
            raise WorldMcpStoppedError(f"Session {session_id!r} is stopped in SQLite store.")
        creds = self._runtime_registry.get(session_id)
        if creds is None:
            raise WorldMcpAuthError(
                f"No runtime credentials loaded in RAM for session {session_id!r}.",
                status_code=401,
            )
        if creds.lifecycle_state == LIFECYCLE_STOPPED:
            raise WorldMcpStoppedError(f"Session {session_id!r} is stopped in runtime registry.")
        if creds.token_expires_at is not None:
            now_utc = datetime.now(timezone.utc)
            raw_exp = creds.token_expires_at
            if isinstance(raw_exp, str):
                iso_candidate = raw_exp.strip()
                if iso_candidate.endswith("Z"):
                    iso_candidate = iso_candidate[:-1] + "+00:00"
                try:
                    expires = datetime.fromisoformat(iso_candidate)
                except ValueError:
                    raise WorldMcpAuthError(
                        f"World bearer token expiry for session {session_id!r} is malformed.",
                        status_code=401,
                    ) from None
            elif isinstance(raw_exp, datetime):
                expires = raw_exp
            else:
                raise WorldMcpAuthError(
                    f"World bearer token expiry for session {session_id!r} has invalid type.",
                    status_code=401,
                )
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if expires <= now_utc:
                raise WorldMcpAuthError(
                    f"World bearer token for session {session_id!r} has expired.",
                    status_code=401,
                )
        url = _validate_url(creds.world_mcp_url)
        token = _validate_bearer_token(creds.world_bearer_token)
        return url, token, creds

    def _assert_session_allows_write(self, session_id: str, tool_name: str) -> None:
        """Enforce both RAM and SQLite kill-switch checks prior to any World write."""
        safe_tool = _scrub_secret_values(
            tool_name,
            secrets=self._collect_secrets(session_id),
            text_scrubber=self._text_scrubber,
        )
        if self._runtime_registry.is_stopped(session_id):
            self._record_blocked_stopped(session_id, safe_tool, source="runtime_registry")
            raise WorldMcpStoppedError(
                f"World MCP write {safe_tool!r} blocked: session {session_id!r} is stopped in RAM."
            )

        try:
            self._store.assert_session_writable(session_id)
        except SessionStoppedError as exc:
            self._record_blocked_stopped(session_id, safe_tool, source="sqlite_store")
            raise WorldMcpStoppedError(
                f"World MCP write {safe_tool!r} blocked: {exc}"
            ) from None
        except SessionNotFoundError as exc:
            raise WorldMcpSessionNotFoundError(str(exc)) from None

        creds = self._runtime_registry.get(session_id)
        if creds is not None and creds.lifecycle_state == LIFECYCLE_STOPPED:
            self._record_blocked_stopped(session_id, safe_tool, source="credentials_state")
            raise WorldMcpStoppedError(
                f"World MCP write {safe_tool!r} blocked: credentials for {session_id!r} are stopped."
            )

    def _record_blocked_stopped(self, session_id: str, tool_name: str, *, source: str) -> None:
        secrets = self._collect_secrets(session_id)
        safe_tool = _scrub_secret_values(tool_name, secrets=secrets, text_scrubber=self._text_scrubber)
        try:
            self._store.record_world_action(session_id, safe_tool, "blocked_stopped")
        except SessionNotFoundError:
            pass
        logger.warning(
            "Blocked World MCP write tool=%s session_id=%s source=%s",
            safe_tool,
            session_id,
            source,
        )
        self._trace(
            "world_mcp.call_tool.blocked_stopped",
            session_id=session_id,
            payload={"tool": safe_tool, "source": source},
            secrets=secrets,
        )

    def _record_write_outcome(
        self,
        session_id: str,
        tool_name: str,
        outcome: str,
        *,
        secrets: Sequence[str] = (),
        detail: str | None = None,
    ) -> None:
        safe_tool = _scrub_secret_values(tool_name, secrets=secrets, text_scrubber=self._text_scrubber)
        safe_detail = (
            _scrub_secret_values(detail, secrets=secrets, text_scrubber=self._text_scrubber)
            if detail is not None
            else None
        )
        try:
            self._store.record_world_action(session_id, safe_tool, outcome)
        except SessionNotFoundError:
            pass
        payload: dict[str, Any] = {"tool": safe_tool, "outcome": outcome}
        if safe_detail is not None:
            payload["detail"] = safe_detail
        self._trace(
            f"world_mcp.call_tool.{outcome}",
            session_id=session_id,
            payload=payload,
            secrets=secrets,
        )

    def _compute_retry_delay(self, attempt: int, *, retry_after_s: float | None = None) -> float:
        backoff = min(0.25 * (2**attempt), MAX_RETRY_DELAY_S)
        if retry_after_s is not None:
            return min(max(backoff, retry_after_s), MAX_RETRY_DELAY_S)
        return backoff

    @asynccontextmanager
    async def open_session(self, session_id: str) -> AsyncIterator[tuple[Any, tuple[str, ...]]]:
        """Open and initialize an authenticated MCP Streamable HTTP session."""
        url, token, _creds = self._resolve_credentials(session_id)
        secrets = self._collect_secrets(session_id, (token,))

        if self._session_factory is not None:
            try:
                async with self._session_factory(url, token) as custom_session:
                    init_fn = getattr(custom_session, "initialize", None)
                    if callable(init_fn):
                        await init_fn()
                    yield custom_session, secrets
            except (
                WorldMcpError,
                SessionStoppedError,
                SessionNotFoundError,
            ):
                raise
            except BaseException as exc:
                _raise_if_cancellation(exc)
                safe_msg = _format_safe_exception(exc, secrets, text_scrubber=self._text_scrubber)
                auth_status, retry_after_s, transient, status_code = _classify_transport_error(exc)
                if auth_status is not None:
                    label = "authentication" if auth_status == 401 else "authorization"
                    raise WorldMcpAuthError(
                        f"World MCP {label} failed (HTTP {auth_status}): {safe_msg}",
                        status_code=auth_status,
                    ) from None
                raise WorldMcpToolError(
                    f"World MCP session failed: {safe_msg}",
                    status_code=status_code,
                    retry_after_s=retry_after_s,
                    transient=transient,
                ) from None
            return

        headers = {"Authorization": f"Bearer {token}"}
        timeout = httpx2.Timeout(self.timeout_s, read=self.sse_read_timeout_s)
        transport_state = _TransportFailureState()

        async def _on_response(response: httpx2.Response) -> None:
            transport_state.record_response(response)

        def _attach_response_hook(client: Any) -> Any:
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
        state_token = _TRANSPORT_STATE.set(transport_state)
        try:
            async with _attach_response_hook(client_factory(headers)) as http_client:
                async with streamable_http_client(
                    url,
                    http_client=http_client,
                ) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as mcp_session:
                        await mcp_session.initialize()
                        yield mcp_session, secrets
        except (
            WorldMcpError,
            SessionStoppedError,
            SessionNotFoundError,
        ):
            raise
        except BaseException as exc:
            _raise_if_cancellation(exc)
            safe_msg = _format_safe_exception(exc, secrets, text_scrubber=self._text_scrubber)
            hook_status, hook_retry_after = transport_state.consume()
            auth_status, retry_after_s, transient, status_code = _classify_transport_error(
                exc,
                hook_status=hook_status,
                hook_retry_after=hook_retry_after,
            )
            if auth_status is not None:
                label = "authentication" if auth_status == 401 else "authorization"
                raise WorldMcpAuthError(
                    f"World MCP {label} failed (HTTP {auth_status}): {safe_msg}",
                    status_code=auth_status,
                ) from None
            raise WorldMcpToolError(
                f"World MCP connection failed: {safe_msg}",
                status_code=status_code,
                retry_after_s=retry_after_s,
                transient=transient,
            ) from None
        finally:
            _TRANSPORT_STATE.reset(state_token)

    async def list_tools(
        self,
        session_id: str,
        *,
        session: Any = None,
    ) -> list[dict[str, Any]]:
        """Discover all available World tools via ``tools/list`` with cursor pagination."""
        secrets = self._collect_secrets(session_id)

        discovered: dict[str, dict[str, Any]] = {}
        ordered_tools: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        async def _fetch_pages(active_session: Any, active_secrets: Sequence[str]) -> None:
            nonlocal cursor
            for _page in range(MAX_PAGINATION_PAGES):
                try:
                    if cursor is None:
                        page_res = await active_session.list_tools()
                    else:
                        page_res = await active_session.list_tools(
                            params=types.PaginatedRequestParams(cursor=cursor)
                        )
                except WorldMcpError:
                    raise
                except BaseException as exc:
                    _raise_if_cancellation(exc)
                    safe_msg = _format_safe_exception(exc, active_secrets, text_scrubber=self._text_scrubber)
                    t_state = _TRANSPORT_STATE.get()
                    hook_status, hook_retry_after = (
                        t_state.consume() if t_state is not None else (None, None)
                    )
                    auth_status, retry_after_s, transient, status_code = _classify_transport_error(
                        exc,
                        hook_status=hook_status,
                        hook_retry_after=hook_retry_after,
                    )
                    if auth_status is not None:
                        label = "authentication" if auth_status == 401 else "authorization"
                        raise WorldMcpAuthError(
                            f"World MCP {label} failed on list_tools (HTTP {auth_status}): {safe_msg}",
                            status_code=auth_status,
                        ) from None
                    raise WorldMcpToolError(
                        f"World MCP list_tools failed: {safe_msg}",
                        status_code=status_code,
                        retry_after_s=retry_after_s,
                        transient=transient,
                    ) from None

                if page_res is None:
                    raise WorldMcpResponseError("list_tools returned None.")

                raw_tools = (
                    page_res.get("tools")
                    if isinstance(page_res, Mapping)
                    else getattr(page_res, "tools", None)
                )
                if not isinstance(raw_tools, Sequence) or isinstance(raw_tools, (str, bytes)):
                    raise WorldMcpResponseError("list_tools result.tools must be a sequence.")

                for raw_tool in raw_tools:
                    normalized = _normalize_tool_metadata(raw_tool)
                    tool_name = normalized["name"]
                    if tool_name in discovered:
                        raise WorldMcpResponseError(f"list_tools returned duplicate tool {tool_name!r}.")
                    discovered[tool_name] = normalized
                    ordered_tools.append(normalized)

                if isinstance(page_res, Mapping):
                    next_cursor = (
                        page_res.get("next_cursor")
                        if "next_cursor" in page_res
                        else page_res.get("nextCursor")
                    )
                else:
                    next_cursor = getattr(page_res, "next_cursor", None)
                    if next_cursor is None:
                        next_cursor = getattr(page_res, "nextCursor", None)

                if next_cursor is None:
                    return
                if not isinstance(next_cursor, str) or not next_cursor or _has_control_or_nul(next_cursor):
                    raise WorldMcpResponseError("list_tools returned malformed next_cursor.")
                if next_cursor == cursor or next_cursor in seen_cursors:
                    raise WorldMcpResponseError("list_tools returned repeated next_cursor.")
                seen_cursors.add(next_cursor)
                cursor = next_cursor

            raise WorldMcpResponseError(
                f"list_tools exceeded maximum pagination depth ({MAX_PAGINATION_PAGES})."
            )

        if session is not None:
            await _fetch_pages(session, secrets)
        else:
            for attempt in range(self.max_transient_retries + 1):
                discovered.clear()
                ordered_tools.clear()
                cursor = None
                seen_cursors.clear()
                try:
                    async with self.open_session(session_id) as (active_session, active_secrets):
                        secrets = active_secrets
                        await _fetch_pages(active_session, active_secrets)
                    break
                except WorldMcpAuthError:
                    raise
                except WorldMcpStoppedError:
                    raise
                except WorldMcpToolError as exc:
                    if not exc.transient or attempt >= self.max_transient_retries:
                        raise
                    delay = self._compute_retry_delay(attempt, retry_after_s=exc.retry_after_s)
                    if delay > 0.0:
                        await self._sleep_fn(delay)

        self._catalogs[session_id] = discovered
        self._trace(
            "world_mcp.list_tools",
            session_id=session_id,
            payload={"tool_names": [tool["name"] for tool in ordered_tools]},
            secrets=secrets,
        )
        return json.loads(json.dumps(ordered_tools, allow_nan=False))

    def _validate_call(
        self,
        session_id: str,
        name: Any,
        arguments: Any,
        *,
        secrets: Sequence[str] = (),
    ) -> tuple[str, dict[str, Any]]:
        if (
            not isinstance(name, str)
            or not name
            or _has_control_or_nul(name)
            or any(ch.isspace() for ch in name)
        ):
            raise WorldMcpValidationError("Tool name must be a non-empty identifier without whitespace.")

        catalog = self._catalogs.get(session_id)
        if catalog is None:
            raise WorldMcpValidationError(
                f"Tool catalog not yet discovered for session {session_id!r}; call list_tools() first."
            )
        tool_meta = catalog.get(name)
        if tool_meta is None:
            raise WorldMcpValidationError(
                f"Tool {name!r} is not present in discovered catalog for session {session_id!r}."
            )

        clean_args: dict[str, Any] = (
            {}
            if arguments is None
            else _validate_json_dict(
                arguments,
                field_name=f"arguments[{name!r}]",
                error_cls=WorldMcpValidationError,
            )
        )

        input_schema = tool_meta.get("input_schema")
        if input_schema is not None:
            try:
                jsonschema.validate(instance=clean_args, schema=input_schema)
            except jsonschema.ValidationError as exc:
                raise WorldMcpValidationError(
                    f"Arguments for tool {name!r} failed schema validation: "
                    f"{_scrub_secret_values(exc.message, secrets, text_scrubber=self._text_scrubber)}"
                ) from None
            except jsonschema.SchemaError as exc:
                raise WorldMcpResponseError(
                    f"Discovered input_schema for tool {name!r} is invalid: {exc.message}"
                ) from None

        return name, clean_args

    async def call_tool(
        self,
        session_id: str,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        read_only: bool = False,
        session: Any = None,
    ) -> dict[str, Any]:
        """Validate schema and kill switch, then call a discovered World MCP tool.

        Parameters
        ----------
        session_id:
            Run/session identifier owning the runtime World MCP credentials.
        name:
            Tool name returned by ``list_tools(session_id)``.
        arguments:
            JSON-serializable argument dictionary validated against the tool's ``input_schema``.
        read_only:
            Defaults to ``False`` (fail-closed: treated as a World write). Only
            read-only calls (``read_only=True``) are eligible for bounded retries
            and skip write-side kill-switch blocking unless credentials themselves
            are stopped/revoked. Writes NEVER retry automatically.
        session:
            Optional pre-opened MCP session object for caller-managed batching/tests.
        """
        is_write = not read_only

        # Pre-check kill switch even before validation/catalog checks so stopped
        # sessions fail closed with zero outbound network activity.
        if is_write:
            safe_name = name if isinstance(name, str) and name else "<unknown>"
            self._assert_session_allows_write(session_id, safe_name)

        secrets = self._collect_secrets(session_id)
        clean_name, clean_args = self._validate_call(
            session_id,
            name,
            arguments,
            secrets=secrets,
        )

        # Re-check immediately prior to network dispatch in case state changed concurrently.
        if is_write:
            self._assert_session_allows_write(session_id, clean_name)

        async def _invoke(active_session: Any, active_secrets: Sequence[str]) -> Any:
            try:
                return await active_session.call_tool(clean_name, clean_args)
            except WorldMcpError:
                raise
            except BaseException as exc:
                _raise_if_cancellation(exc)
                safe_msg = _format_safe_exception(exc, active_secrets)
                t_state = _TRANSPORT_STATE.get()
                hook_status, hook_retry_after = (
                    t_state.consume() if t_state is not None else (None, None)
                )
                auth_status, retry_after_s, transient, status_code = _classify_transport_error(
                    exc,
                    hook_status=hook_status,
                    hook_retry_after=hook_retry_after,
                )
                if auth_status is not None:
                    label = "authentication" if auth_status == 401 else "authorization"
                    raise WorldMcpAuthError(
                        f"World MCP {label} failed calling {clean_name!r} (HTTP {auth_status}): {safe_msg}",
                        status_code=auth_status,
                    ) from None
                raise WorldMcpToolError(
                    f"Failed calling World MCP tool {clean_name!r}: {safe_msg}",
                    status_code=status_code,
                    retry_after_s=retry_after_s,
                    transient=transient,
                ) from None

        try:
            if session is not None:
                if is_write:
                    self._assert_session_allows_write(session_id, clean_name)
                raw_result = await _invoke(session, secrets)
            elif read_only:
                raw_result = None
                for attempt in range(self.max_transient_retries + 1):
                    try:
                        async with self.open_session(session_id) as (active_session, active_secrets):
                            secrets = active_secrets
                            raw_result = await _invoke(active_session, active_secrets)
                        break
                    except (WorldMcpAuthError, WorldMcpStoppedError):
                        raise
                    except WorldMcpToolError as exc:
                        if not exc.transient or attempt >= self.max_transient_retries:
                            raise
                        delay = self._compute_retry_delay(attempt, retry_after_s=exc.retry_after_s)
                        if delay > 0.0:
                            await self._sleep_fn(delay)
            else:
                # Non-idempotent World writes MUST execute at most once; never retry blindly.
                self._assert_session_allows_write(session_id, clean_name)
                async with self.open_session(session_id) as (active_session, active_secrets):
                    secrets = active_secrets
                    self._assert_session_allows_write(session_id, clean_name)
                    raw_result = await _invoke(active_session, active_secrets)

            t_state = _TRANSPORT_STATE.get()
            if t_state is not None:
                t_state.consume()

            normalized = _normalize_call_tool_result(
                raw_result,
                tool_name=clean_name,
                secrets=secrets,
                text_scrubber=self._text_scrubber,
            )
        except WorldMcpStoppedError:
            raise
        except BaseException as exc:
            _raise_if_cancellation(exc)
            if is_write:
                self._record_write_outcome(
                    session_id,
                    clean_name,
                    "failed",
                    secrets=secrets,
                    detail=_scrub_secret_values(str(exc), secrets, text_scrubber=self._text_scrubber),
                )
            raise

        if is_write:
            self._record_write_outcome(
                session_id,
                clean_name,
                "executed",
                secrets=secrets,
            )
        else:
            self._trace(
                "world_mcp.call_tool.read",
                session_id=session_id,
                payload={"tool": clean_name},
                secrets=secrets,
            )
        return normalized
