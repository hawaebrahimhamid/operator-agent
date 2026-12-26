"""Environment configuration and secret redaction helpers for Operator Agent."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback before venv install
    load_dotenv = None

_SENSITIVE_KEY_TOKENS = (
    "secret",
    "token",
    "api_key",
    "apikey",
    "password",
    "authorization",
    "relay_key",
    "webhook_secret",
    "owner_auth",
    "signing_key",
    "hmac_signature",
)

_SENSITIVE_TEXT_RE = re.compile(
    r"(?i)"
    r"(?:authorization\s*[:=]\s*(?:bearer|basic)\s+[^\s'\";,}\]]+"
    r"|bearer\s+[A-Za-z0-9._+/=-]+"
    r"|swrelay\.v1\.[A-Za-z0-9._-]+"
    r"|whsec_[A-Za-z0-9+/=_-]+"
    r"|sk-[A-Za-z0-9._-]{8,})"
)

REDACTED = "[REDACTED]"


def is_sensitive_key(key: str) -> bool:
    """Return True when a field name looks like a credential or secret."""
    normalized = key.strip().lower()
    return any(tok in normalized for tok in _SENSITIVE_KEY_TOKENS)


def redact_text(value: str, *, secrets: Sequence[str] = ()) -> str:
    """Mask literal active secrets plus bearer tokens, relay keys, webhook secrets, and API keys."""
    cleaned = str(value)
    for secret in sorted({s for s in secrets if isinstance(s, str) and s}, key=len, reverse=True):
        if secret in cleaned:
            cleaned = cleaned.replace(secret, REDACTED)
    return _SENSITIVE_TEXT_RE.sub(REDACTED, cleaned)


_NON_SECRET_TOKEN_COUNT_KEYS = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "context_tokens",
        "max_tokens",
        "max_context_tokens",
        "max_tokens_per_step",
    }
)


def redact_secrets(value: Any, *, secrets: Sequence[str] = ()) -> Any:
    """Recursively sanitize dicts, lists, and strings before logging or tracing."""
    sorted_secrets = tuple(sorted({s for s in secrets if isinstance(s, str) and s}, key=len, reverse=True))

    def _redact(node: Any) -> Any:
        if isinstance(node, str):
            return redact_text(node, secrets=sorted_secrets)
        if isinstance(node, Mapping):
            sanitized: dict[str, Any] = {}
            for k, v in node.items():
                key_str = str(k)
                if (
                    key_str.strip().lower() in _NON_SECRET_TOKEN_COUNT_KEYS
                    and isinstance(v, int)
                    and not isinstance(v, bool)
                    and v >= 0
                ):
                    sanitized[key_str] = v
                elif is_sensitive_key(key_str):
                    sanitized[key_str] = REDACTED
                else:
                    sanitized[key_str] = _redact(v)
            return sanitized
        if isinstance(node, (list, tuple)):
            return [_redact(item) for item in node]
        return node

    return _redact(value)


def apply_text_scrubber(value: Any, scrubber: Callable[[str], str] | None) -> Any:
    """Recursively apply an opaque one-way text scrubber without exposing raw secrets."""
    if scrubber is None:
        return value
    if isinstance(value, str):
        return scrubber(value)
    if isinstance(value, Mapping):
        return {key: apply_text_scrubber(val, scrubber) for key, val in value.items()}
    if isinstance(value, list):
        return [apply_text_scrubber(item, scrubber) for item in value]
    if isinstance(value, tuple):
        return tuple(apply_text_scrubber(item, scrubber) for item in value)
    return value


@dataclass(frozen=True)
class OperatorConfig:
    """Typed non-secret runtime settings for the Operator Agent."""

    env: str
    log_level: str
    data_dir: Path
    log_dir: Path
    trace_dir: Path
    model_base_url: str
    model_id: str
    daily_budget_usd: float
    week2_harness_path: Path
    relay_url: str
    enable_week2_factory: bool = False
    week2_db_path: Path | None = None
    model_provider: str = "offline"
    enable_live_model: bool = False
    model_timeout_s: float = 30.0
    model_max_retries: int = 2
    enable_relay: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enable_relay, bool):
            raise ValueError("OperatorConfig.enable_relay must be a boolean.")


def _parse_strict_bool_env(raw: str | None, env_name: str, *, default: bool = False) -> bool:
    """Parse boolean env var strictly; reject non-boolean non-empty strings."""
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized == "":
        return default
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{env_name} must be a valid boolean ('true'/'false', '1'/'0', 'yes'/'no', 'on'/'off')."
    )


def load_config(
    project_root: Path | None = None,
    *,
    env_file: Path | None = None,
) -> OperatorConfig:
    """Load non-secret settings from `.env` (if present) and environment variables."""
    root = project_root or Path(__file__).resolve().parent.parent
    dotenv_path = env_file or (root / ".env")
    if load_dotenv is not None and dotenv_path.is_file():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    def _resolve_dir(raw: str) -> Path:
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else (root / candidate)

    budget_raw = os.getenv("OPERATOR_DAILY_BUDGET_USD", "5.00").strip()
    daily_budget = float(budget_raw) if budget_raw else 5.00
    if daily_budget < 0:
        raise ValueError("OPERATOR_DAILY_BUDGET_USD must be non-negative")

    raw_w2_enable = os.getenv("OPERATOR_ENABLE_WEEK2_FACTORY", "").strip().lower()
    enable_week2_factory = raw_w2_enable in {"1", "true", "yes", "on"}
    raw_w2_db = os.getenv("OPERATOR_WEEK2_DB_PATH", "").strip()
    week2_db_path = _resolve_dir(raw_w2_db) if raw_w2_db else None

    model_provider = os.getenv("OPERATOR_MODEL_PROVIDER", "offline").strip().lower() or "offline"
    if model_provider not in {"offline", "openrouter"}:
        raise ValueError("OPERATOR_MODEL_PROVIDER must be 'offline' or 'openrouter'")

    raw_live_model = os.getenv("OPERATOR_ENABLE_LIVE_MODEL", "").strip().lower()
    enable_live_model = raw_live_model in {"1", "true", "yes", "on"}

    timeout_raw = os.getenv("OPERATOR_MODEL_TIMEOUT_S", "30.0").strip()
    model_timeout_s = float(timeout_raw) if timeout_raw else 30.0
    if not (model_timeout_s > 0.0 and model_timeout_s != float("inf")):
        raise ValueError("OPERATOR_MODEL_TIMEOUT_S must be a positive finite number")

    retries_raw = os.getenv("OPERATOR_MODEL_MAX_RETRIES", "2").strip()
    model_max_retries = int(retries_raw) if retries_raw else 2
    if model_max_retries < 0:
        raise ValueError("OPERATOR_MODEL_MAX_RETRIES must be non-negative")

    enable_relay = _parse_strict_bool_env(
        os.getenv("OPERATOR_ENABLE_RELAY"),
        "OPERATOR_ENABLE_RELAY",
        default=False,
    )

    return OperatorConfig(
        env=os.getenv("OPERATOR_ENV", "test").strip() or "test",
        log_level=os.getenv("OPERATOR_LOG_LEVEL", "INFO").strip().upper() or "INFO",
        data_dir=_resolve_dir(os.getenv("OPERATOR_DATA_DIR", "data")),
        log_dir=_resolve_dir(os.getenv("OPERATOR_LOG_DIR", "data/logs")),
        trace_dir=_resolve_dir(os.getenv("OPERATOR_TRACE_DIR", "traces/local")),
        model_base_url=os.getenv("OPERATOR_MODEL_BASE_URL", "https://openrouter.ai/api/v1").strip(),
        model_id=os.getenv("OPERATOR_MODEL_ID", "openai/gpt-4o-mini").strip(),
        daily_budget_usd=daily_budget,
        week2_harness_path=Path(
            os.getenv("WEEK2_HARNESS_PATH", r"C:\Users\admin\Desktop\verified-delivery-harness")
        ),
        relay_url=os.getenv("SIMHOURS_RELAY_URL", "https://swan.10academy.org/api/mcp/relay").strip(),
        enable_week2_factory=enable_week2_factory,
        week2_db_path=week2_db_path,
        model_provider=model_provider,
        enable_live_model=enable_live_model,
        model_timeout_s=model_timeout_s,
        model_max_retries=model_max_retries,
        enable_relay=enable_relay,
    )
