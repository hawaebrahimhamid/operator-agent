"""Async OpenRouter ModelClient provider adapter with fail-closed security and bounded retries."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
import json
import logging
import math
import os
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from operator_agent.agents_base import (
    AgentModelResponse,
    AgentOutputValidationError,
    AgentRuntimeError,
    AgentToolCall,
    ModelClient,
)
from operator_agent.config import OperatorConfig, load_config, redact_text

MODEL_API_KEY_ENV = "OPERATOR_MODEL_API_KEY"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_CONNECT_TIMEOUT_S = 10.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_S = 0.25
MAX_RETRY_AFTER_S = 5.0
RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 502, 503, 504})

_MIN_API_KEY_LEN = 12
_PLACEHOLDER_EXACT = frozenset(
    {
        "replace-with-model-api-key",
        "replace_with_model_api_key",
        "replace-with-api-key",
        "your-api-key",
        "your_api_key",
        "your-openrouter-key",
        "api-key-here",
        "placeholder",
        "changeme",
        "change-me",
        "dummy",
        "test-key",
        "test",
        "none",
        "null",
        "todo",
        "xxx",
    }
)
_PLACEHOLDER_PREFIXES = (
    "replace-with-",
    "replace_with_",
    "your-",
    "your_",
    "<insert",
    "sk-placeholder",
    "sk_placeholder",
)


class ModelClientConfigError(AgentRuntimeError, ValueError):
    """Raised when live ModelClient configuration or API key validation fails."""


class ModelProviderError(AgentRuntimeError):
    """Raised when an upstream LLM provider call fails cleanly and safely."""


class _ProviderDecisionPayload(BaseModel):
    """Strict model JSON decision payload excluding billing/token metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str = Field(min_length=1)
    tool_calls: tuple[AgentToolCall, ...] = ()
    structured_output: dict[str, Any] = Field(default_factory=dict)


def _validate_api_key(api_key: Any) -> str:
    if not isinstance(api_key, str):
        raise ModelClientConfigError(f"{MODEL_API_KEY_ENV} is missing; failing closed.")
    if not api_key or not api_key.strip():
        raise ModelClientConfigError(f"{MODEL_API_KEY_ENV} is blank; failing closed.")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in api_key):
        raise ModelClientConfigError(
            f"{MODEL_API_KEY_ENV} must not contain whitespace or control characters."
        )
    normalized = api_key.lower()
    if normalized in _PLACEHOLDER_EXACT or normalized.startswith(_PLACEHOLDER_PREFIXES):
        raise ModelClientConfigError(
            f"{MODEL_API_KEY_ENV} appears to be a placeholder value; failing closed."
        )
    if len(api_key) < _MIN_API_KEY_LEN:
        raise ModelClientConfigError(
            f"{MODEL_API_KEY_ENV} is shorter than minimum allowed length; failing closed."
        )
    return api_key


def _validate_base_url(base_url: Any) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ModelClientConfigError("model_base_url must be a non-empty http/https URL.")
    candidate = base_url.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in candidate):
        raise ModelClientConfigError("model_base_url must not contain whitespace or control characters.")
    parsed = urlsplit(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ModelClientConfigError("model_base_url must be a valid http or https URL with a host.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ModelClientConfigError(
            "model_base_url must not include embedded credentials, query strings, or fragments."
        )
    return candidate.rstrip("/")


def _validate_positive_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelClientConfigError(f"{label} must be a positive finite number.")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ModelClientConfigError(f"{label} must be a positive finite number.")
    return num


def _require_non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelProviderError(f"Provider response missing valid non-negative integer {label}.")
    return value


def _require_non_negative_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelProviderError(
            f"Provider response missing valid finite non-negative {label}; refusing to default to $0."
        )
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ModelProviderError(
            f"Provider response returned invalid {label}; refusing to default to $0."
        )
    return num


def _retry_delay_seconds(
    attempt: int,
    *,
    base_backoff_s: float,
    retry_after_header: str | None = None,
) -> float:
    delay = base_backoff_s * (2**attempt)
    if retry_after_header:
        try:
            parsed = float(retry_after_header.strip())
            if math.isfinite(parsed) and parsed >= 0.0:
                delay = max(delay, min(parsed, MAX_RETRY_AFTER_S))
        except ValueError:
            pass
    return min(delay, MAX_RETRY_AFTER_S)


class OpenRouterModelClient:
    """Async OpenRouter Chat Completions client satisfying the Phase 6 ModelClient protocol."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        logger: logging.Logger | None = None,
        app_title: str | None = "Operator Agent",
    ) -> None:
        self._api_key = _validate_api_key(api_key)
        self.base_url = _validate_base_url(base_url)
        self.timeout_s = _validate_positive_finite(timeout_s, "timeout_s")
        self.connect_timeout_s = min(
            _validate_positive_finite(connect_timeout_s, "connect_timeout_s"),
            self.timeout_s,
        )
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ModelClientConfigError("max_retries must be a non-negative integer.")
        self.max_retries = max_retries
        if isinstance(retry_backoff_s, bool) or not isinstance(retry_backoff_s, (int, float)):
            raise ModelClientConfigError("retry_backoff_s must be a non-negative finite number.")
        backoff = float(retry_backoff_s)
        if not math.isfinite(backoff) or backoff < 0.0:
            raise ModelClientConfigError("retry_backoff_s must be a non-negative finite number.")
        self.retry_backoff_s = backoff
        self._transport = transport
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._logger = logger
        self._app_title = app_title.strip() if isinstance(app_title, str) and app_title.strip() else None

    @classmethod
    def from_env(
        cls,
        *,
        config: OperatorConfig | None = None,
        env: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        logger: logging.Logger | None = None,
    ) -> OpenRouterModelClient:
        """Construct an OpenRouterModelClient using explicit env mapping or os.environ (never reads .env directly)."""
        cfg = config or load_config()
        source = env if env is not None else os.environ
        raw_key = source.get(MODEL_API_KEY_ENV)
        return cls(
            api_key=raw_key if raw_key is not None else "",
            base_url=cfg.model_base_url,
            timeout_s=cfg.model_timeout_s,
            max_retries=cfg.model_max_retries,
            transport=transport,
            sleep_fn=sleep_fn,
            logger=logger,
        )

    def make_scrubber(self) -> Callable[[str], str]:
        """Return a one-way text scrubber covering this client's API key without exposing it."""
        secret = self._api_key

        def _scrub(text: str) -> str:
            return redact_text(text, secrets=(secret,))

        return _scrub

    def _sanitize_text(self, value: Any) -> str:
        return redact_text(str(value), secrets=(self._api_key,))

    def __repr__(self) -> str:
        return (
            f"OpenRouterModelClient(base_url={self.base_url!r}, "
            f"timeout_s={self.timeout_s!r}, max_retries={self.max_retries!r}, "
            f"configured=True)"
        )

    def __str__(self) -> str:
        return repr(self)

    def _build_request_payload(
        self,
        *,
        system_prompt: str,
        context_payload: Mapping[str, Any],
        max_tokens: int,
        model_id: str,
    ) -> dict[str, Any]:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ModelClientConfigError("model_id must be a non-empty string.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ModelClientConfigError("max_tokens must be a positive integer.")

        try:
            serialized_context = json.dumps(
                dict(context_payload),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
        except (TypeError, ValueError) as exc:
            raise ModelClientConfigError(
                self._sanitize_text(f"context_payload is not JSON-serializable: {exc}")
            ) from None

        schema_instruction = (
            "Respond ONLY with a valid JSON object matching keys "
            '{"summary": string, "tool_calls": [{"tool_name": string, "arguments": object}], '
            '"structured_output": object}. Do not include extra keys.'
        )
        full_system_prompt = (
            f"{system_prompt.rstrip()}\n\n{schema_instruction}"
            if system_prompt and system_prompt.strip()
            else schema_instruction
        )

        return {
            "model": model_id.strip(),
            "messages": [
                {"role": "system", "content": full_system_prompt},
                {"role": "user", "content": serialized_context},
            ],
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }

    def _parse_response_payload(self, body: Any) -> AgentModelResponse:
        if not isinstance(body, Mapping):
            raise AgentOutputValidationError("Provider response JSON must be an object.")
        if body.get("error") is not None:
            raise ModelProviderError("Provider returned an error payload in completion response.")

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise AgentOutputValidationError("Provider response missing non-empty choices[0] object.")

        message = choices[0].get("message")
        if not isinstance(message, Mapping):
            raise AgentOutputValidationError("Provider response choices[0] missing message object.")

        native_tool_calls = message.get("tool_calls")
        if native_tool_calls not in (None, [], ()):
            raise AgentOutputValidationError(
                "Unsupported native provider tool_calls envelope; structured JSON content is required."
            )

        raw_content = message.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            raise AgentOutputValidationError("Provider response message.content must be non-empty JSON.")

        try:
            parsed_content = json.loads(raw_content)
        except json.JSONDecodeError:
            raise AgentOutputValidationError(
                "Provider response message.content is not valid JSON."
            ) from None

        if not isinstance(parsed_content, Mapping):
            raise AgentOutputValidationError(
                "Provider response message.content JSON must decode to an object."
            )

        try:
            decision = _ProviderDecisionPayload.model_validate(dict(parsed_content))
        except Exception as exc:
            raise AgentOutputValidationError(
                self._sanitize_text(f"Invalid structured model decision payload: {exc}")
            ) from None

        usage = body.get("usage")
        if not isinstance(usage, Mapping):
            raise ModelProviderError("Provider response missing usage metadata.")

        prompt_tokens = _require_non_negative_int(usage.get("prompt_tokens"), "prompt_tokens")
        completion_tokens = _require_non_negative_int(
            usage.get("completion_tokens"), "completion_tokens"
        )
        actual_cost_usd = _require_non_negative_finite_float(usage.get("cost"), "usage.cost")

        try:
            return AgentModelResponse(
                summary=decision.summary,
                tool_calls=decision.tool_calls,
                structured_output=decision.structured_output,
                actual_cost_usd=actual_cost_usd,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        except Exception as exc:
            raise AgentOutputValidationError(
                self._sanitize_text(f"Invalid AgentModelResponse: {exc}")
            ) from None

    async def generate(
        self,
        *,
        system_prompt: str,
        context_payload: Mapping[str, Any],
        max_tokens: int,
        model_id: str,
    ) -> AgentModelResponse:
        """Send one structured chat completion request and return validated AgentModelResponse."""
        request_body = self._build_request_payload(
            system_prompt=system_prompt,
            context_payload=context_payload,
            max_tokens=max_tokens,
            model_id=model_id,
        )
        endpoint = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._app_title is not None:
            headers["X-Title"] = self._app_title

        timeout = httpx.Timeout(
            timeout=self.timeout_s,
            connect=self.connect_timeout_s,
            read=self.timeout_s,
            write=self.connect_timeout_s,
            pool=self.connect_timeout_s,
        )

        client_kwargs: dict[str, Any] = {"timeout": timeout}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(endpoint, headers=headers, json=request_body)
                except httpx.ReadTimeout:
                    # Never retry ReadTimeout: provider may already have processed and billed request.
                    raise ModelProviderError(
                        "Model provider read timeout; request not retried to avoid duplicate billing."
                    ) from None
                except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
                    if attempt < self.max_retries:
                        delay = _retry_delay_seconds(attempt, base_backoff_s=self.retry_backoff_s)
                        if delay > 0:
                            await self._sleep_fn(delay)
                        continue
                    raise ModelProviderError(
                        self._sanitize_text(
                            f"Model provider connection failed ({type(exc).__name__})."
                        )
                    ) from None
                except httpx.HTTPError as exc:
                    raise ModelProviderError(
                        self._sanitize_text(
                            f"Model provider transport failure ({type(exc).__name__}); not retried."
                        )
                    ) from None

                status = response.status_code
                if status in RETRYABLE_HTTP_STATUS_CODES and attempt < self.max_retries:
                    delay = _retry_delay_seconds(
                        attempt,
                        base_backoff_s=self.retry_backoff_s,
                        retry_after_header=response.headers.get("retry-after"),
                    )
                    if delay > 0:
                        await self._sleep_fn(delay)
                    continue

                if status < 200 or status >= 300:
                    raise ModelProviderError(
                        f"Model provider request failed with HTTP {status}."
                    )

                try:
                    decoded = response.json()
                except ValueError:
                    raise ModelProviderError("Model provider returned invalid JSON.") from None

                parsed = self._parse_response_payload(decoded)
                if self._logger is not None:
                    self._logger.info(
                        self._sanitize_text("OpenRouter model generation succeeded"),
                        extra={
                            "structured": {
                                "model_id": model_id.strip(),
                                "prompt_tokens": parsed.prompt_tokens,
                                "completion_tokens": parsed.completion_tokens,
                                "actual_cost_usd": parsed.actual_cost_usd,
                            }
                        },
                    )
                return parsed

        raise ModelProviderError("Model provider request failed after bounded retries.")


def build_model_client(
    config: OperatorConfig | None = None,
    *,
    offline_client: ModelClient | None = None,
    env: Mapping[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    logger: logging.Logger | None = None,
) -> ModelClient:
    """Return offline_client by default; require explicit opt-in for OpenRouterModelClient."""
    cfg = config or load_config()
    if cfg.model_provider == "offline" and not cfg.enable_live_model:
        if offline_client is not None:
            return offline_client
        raise ModelClientConfigError(
            "Offline model mode is active (default); pass an explicit offline_client or opt in to live execution."
        )
    if cfg.model_provider != "openrouter" or not cfg.enable_live_model:
        raise ModelClientConfigError(
            "Live OpenRouter execution requires BOTH model_provider='openrouter' and enable_live_model=True."
        )
    return OpenRouterModelClient.from_env(
        config=cfg,
        env=env,
        transport=transport,
        sleep_fn=sleep_fn,
        logger=logger,
    )
