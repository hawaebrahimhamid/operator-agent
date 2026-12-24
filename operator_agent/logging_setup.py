"""Structured JSON logging with automatic secret redaction."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from operator_agent.config import redact_secrets, redact_text

SecretProvider = Callable[[], Sequence[str]]


class JsonFormatter(logging.Formatter):
    """Format log records as single-line UTF-8 JSON with redacted secrets."""

    def __init__(self, *, secret_provider: SecretProvider | None = None) -> None:
        super().__init__()
        self._secret_provider = secret_provider

    def _active_secrets(self) -> tuple[str, ...]:
        if self._secret_provider is None:
            return ()
        try:
            return tuple(s for s in self._secret_provider() if isinstance(s, str) and s)
        except Exception:
            return ()

    def format(self, record: logging.LogRecord) -> str:
        secrets = self._active_secrets()
        payload: dict[str, Any] = {
            "ts_utc": datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage(), secrets=secrets),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict) and extra_fields:
            payload["fields"] = redact_secrets(extra_fields, secrets=secrets)
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info), secrets=secrets)
        return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def configure_logging(
    level: str = "INFO",
    log_file: Path | None = None,
    logger_name: str = "operator_agent",
    *,
    secret_provider: SecretProvider | None = None,
) -> logging.Logger:
    """Create or reconfigure a structured logger without duplicating handlers."""
    target_logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    target_logger.setLevel(numeric_level)
    target_logger.propagate = False

    for existing in list(target_logger.handlers):
        target_logger.removeHandler(existing)
        existing.close()

    formatter = JsonFormatter(secret_provider=secret_provider)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    target_logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        target_logger.addHandler(file_handler)

    return target_logger
