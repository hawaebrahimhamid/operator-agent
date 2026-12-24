"""Minimal smoke tests for Phase 1 setup, config redaction, logging, and JSONL tracing."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

import operator_agent
from operator_agent import JsonlTracer, configure_logging, load_config, redact_secrets


def test_package_imports_and_config_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPERATOR_ENV", raising=False)
    monkeypatch.delenv("OPERATOR_LOG_LEVEL", raising=False)
    cfg = load_config(project_root=tmp_path)

    assert operator_agent.__version__ == "0.1.0"
    assert cfg.env == "test"
    assert cfg.log_level == "INFO"
    assert cfg.trace_dir == tmp_path / "traces" / "local"
    assert cfg.daily_budget_usd == 5.00


def test_redact_secrets_scrubs_credentials() -> None:
    sample = {
        "api_key": "sk-secretvalue123456",
        "relay_key": "swrelay.v1.agent1.secretvalue",
        "note": "Authorization: Bearer my-run-token and whsec_abc123==",
        "safe": "harborline-logistics",
    }
    cleaned = redact_secrets(sample)

    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["relay_key"] == "[REDACTED]"
    assert "my-run-token" not in cleaned["note"]
    assert "whsec_abc123==" not in cleaned["note"]
    assert cleaned["safe"] == "harborline-logistics"


def test_structured_logging_writes_redacted_json(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "operator.jsonl"
    logger = configure_logging(
        level="INFO",
        log_file=log_path,
        logger_name="operator_agent.test_smoke",
    )
    try:
        logger.info(
            "Startup bearer swrelay.v1.agent1.secretvalue",
            extra={"structured": {"token": "tok-xyz", "phase": "setup"}},
        )
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["level"] == "INFO"
    assert "secretvalue" not in entry["message"]
    assert entry["fields"]["token"] == "[REDACTED]"
    assert entry["fields"]["phase"] == "setup"


def test_jsonl_tracer_records_and_reads_steps(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces" / "run-001.jsonl"
    tracer = JsonlTracer(trace_file)

    ev1 = tracer.record(
        run_id="run-001",
        trigger="smoke_test",
        agent="system",
        context_summary="phase 1 initialization",
        context_tokens=42,
        model="none",
        cost_usd=0.0,
        action="init_trace",
        reason="verify JSONL tracing schema",
        metadata={"webhook_secret": "whsec_do_not_leak", "step_ok": True},
    )
    ev2 = tracer.record(
        run_id="run-001",
        trigger="smoke_test",
        agent="system",
        context_summary="second step",
        action="verify_append",
        reason="verify auto step_index increment",
    )

    assert ev1.step_index == 0
    assert ev2.step_index == 1

    rows = tracer.read_all()
    assert len(rows) == 2
    assert rows[0]["run_id"] == "run-001"
    assert rows[0]["metadata"]["webhook_secret"] == "[REDACTED]"
    assert rows[0]["metadata"]["step_ok"] is True
    assert rows[1]["step_index"] == 1
