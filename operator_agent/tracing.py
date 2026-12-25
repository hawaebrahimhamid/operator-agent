"""JSONL execution trace writer and reader for Week 3 observability."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from operator_agent.config import apply_text_scrubber, redact_secrets

SecretProvider = Callable[[], Sequence[str]]
TextScrubber = Callable[[str], str]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class TraceEvent:
    """Single traceable operator step recording trigger, context, model, cost, action, and reason."""

    run_id: str
    step_index: int
    trigger: str
    agent: str
    context_summary: str
    context_tokens: int
    model: str
    cost_usd: float
    action: str
    reason: str
    ts_utc: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_sanitized_dict(self, *, secrets: Sequence[str] = ()) -> dict[str, Any]:
        """Validate numeric invariants and redact active secrets and patterns before serialization."""
        if not self.run_id.strip():
            raise ValueError("TraceEvent.run_id must be non-empty")
        if self.step_index < 0:
            raise ValueError("TraceEvent.step_index must be >= 0")
        if self.context_tokens < 0:
            raise ValueError("TraceEvent.context_tokens must be >= 0")
        if not math.isfinite(self.cost_usd) or self.cost_usd < 0:
            raise ValueError("TraceEvent.cost_usd must be finite and >= 0")

        raw = asdict(self)
        return redact_secrets(raw, secrets=secrets)


class JsonlTracer:
    """Append-only JSON Lines tracer for run observability (`traces/*.jsonl`)."""

    def __init__(
        self,
        trace_path: Path,
        *,
        secret_provider: SecretProvider | None = None,
        text_scrubber: TextScrubber | None = None,
    ) -> None:
        self.trace_path = trace_path
        self._secret_provider = secret_provider
        self._text_scrubber = text_scrubber
        self._next_step = self._infer_next_step()

    def _active_secrets(self) -> tuple[str, ...]:
        if self._secret_provider is None:
            return ()
        try:
            return tuple(s for s in self._secret_provider() if isinstance(s, str) and s)
        except Exception:
            return ()

    def _infer_next_step(self) -> int:
        if not self.trace_path.is_file():
            return 0
        count = 0
        with self.trace_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    count += 1
        return count

    def record(
        self,
        *,
        run_id: str,
        trigger: str,
        agent: str,
        context_summary: str,
        context_tokens: int = 0,
        model: str = "none",
        cost_usd: float = 0.0,
        action: str,
        reason: str,
        metadata: dict[str, Any] | None = None,
        step_index: int | None = None,
    ) -> TraceEvent:
        """Append a sanitized TraceEvent line to disk and return it."""
        idx = self._next_step if step_index is None else step_index
        event = TraceEvent(
            run_id=run_id,
            step_index=idx,
            trigger=trigger,
            agent=agent,
            context_summary=context_summary,
            context_tokens=context_tokens,
            model=model,
            cost_usd=cost_usd,
            action=action,
            reason=reason,
            metadata=dict(metadata or {}),
        )
        payload = apply_text_scrubber(
            event.to_sanitized_dict(secrets=self._active_secrets()),
            self._text_scrubber,
        )
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        self._next_step = max(self._next_step + 1, idx + 1)
        return event

    def read_all(self) -> list[dict[str, Any]]:
        """Read all recorded trace dictionaries from the JSONL file."""
        if not self.trace_path.is_file():
            return []
        events: list[dict[str, Any]] = []
        with self.trace_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    events.append(json.loads(stripped))
        return events
