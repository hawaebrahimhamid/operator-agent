"""Regression tests for literal active-secret redaction across persistence, traces, logs, and errors."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sqlite3
from typing import Any

import httpx2
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from operator_agent.contract_core import (
    ContractConflictError,
    ContractSchemaError,
    ContractSchemaSpec,
    OperatorContractAdapter,
    OperatorContractCore,
)
from operator_agent.logging_setup import configure_logging
from operator_agent.relay import RelayClient, RelayConfig, RelayWorker
from operator_agent.runtime_state import RuntimeStateRegistry, sanitize_for_persistence
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

FAKE_OPAQUE_SECRET = "opaque-token-no-prefix-999"
FAKE_OUTBOUND_SECRET = "opaque-outbound-secret-888"
FAKE_WHSEC = "whsec_prefixedsecret123456"


def test_backward_compatible_sanitize_for_persistence_and_registry_repr() -> None:
    reg = RuntimeStateRegistry()
    reg.register(
        session_id="s-1",
        world_mcp_url="https://world.example.test/world",
        world_bearer_token=FAKE_OPAQUE_SECRET,
        outbound_secret=FAKE_OUTBOUND_SECRET,
        webhook_secret=FAKE_WHSEC,
    )
    assert FAKE_OPAQUE_SECRET not in repr(reg)
    all_secs = reg.all_secret_values()
    assert set(all_secs) == {FAKE_OPAQUE_SECRET, FAKE_OUTBOUND_SECRET, FAKE_WHSEC}
    assert [len(s) for s in all_secs] == sorted([len(s) for s in all_secs], reverse=True)

    # Backward-compatible call without `secrets` still strips credential keys and patterns.
    base_clean = sanitize_for_persistence(
        {"token": "abc", "note": "Bearer xyz123", "ok": "plain text"}
    )
    assert "token" not in base_clean
    assert base_clean["note"] == "[REDACTED]"
    assert base_clean["ok"] == "plain text"

    # With `secrets`, unprefixed opaque tokens in ordinary keys are masked too.
    literal_clean = sanitize_for_persistence(
        {"note": f"echo {FAKE_OPAQUE_SECRET}", "ok": "normal text unchanged"},
        secrets=reg.all_secret_values(),
    )
    assert literal_clean["note"] == "echo [REDACTED]"
    assert literal_clean["ok"] == "normal text unchanged"


@pytest.mark.anyio
async def test_unprefixed_opaque_secret_absent_from_db_traces_logs_and_outcomes(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_path = tmp_path / "sec_reg.db"
    trace_path = tmp_path / "sec_reg.jsonl"
    log_path = tmp_path / "sec_reg.log"

    reg = RuntimeStateRegistry()
    logger = configure_logging(
        level="INFO",
        log_file=log_path,
        secret_provider=reg.all_secret_values,
    )
    store = OperatorStore(db_path, secret_provider=reg.all_secret_values)
    tracer = JsonlTracer(trace_path, secret_provider=reg.all_secret_values)

    async def on_deliver(_req: Any, _res: dict[str, Any]) -> dict[str, Any]:
        return {
            "note": f"hook saw {FAKE_OPAQUE_SECRET}",
            "nested": [f"out={FAKE_OUTBOUND_SECRET}"],
            "summary": "delivery queued",
        }

    core = OperatorContractCore(
        store=store,
        runtime_registry=reg,
        tracer=tracer,
        on_deliver=on_deliver,
    )

    with caplog.at_level(logging.INFO):
        await core.dispatch(
            "start_session",
            {
                "session_id": "sess-sec",
                "idempotency_key": "start-sec",
                "world_mcp_url": "https://world.example.test/world",
                "world_bearer_token": FAKE_OPAQUE_SECRET,
                "webhook_secret": FAKE_WHSEC,
                "metadata": {
                    "description": f"session note with {FAKE_OPAQUE_SECRET}",
                    "normal_label": "harborline-pilot",
                },
            },
        )
        reg.register(
            session_id="sess-sec",
            world_mcp_url="https://world.example.test/world",
            world_bearer_token=FAKE_OPAQUE_SECRET,
            webhook_secret=FAKE_WHSEC,
            outbound_secret=FAKE_OUTBOUND_SECRET,
        )

        deliver_out = await core.dispatch(
            "deliver",
            {
                "session_id": "sess-sec",
                "event_id": "ev-sec-1",
                "event_type": "mail.reply",
                "payload": {
                    "note": f"prospect quoted {FAKE_OPAQUE_SECRET} and {FAKE_OUTBOUND_SECRET}",
                    "body": "clean text unchanged",
                    "secret": FAKE_WHSEC,
                },
            },
        )

        # Direct logger and direct tracer call must also scrub active opaque secrets.
        logger.info("direct log note=%s safe=%s", FAKE_OPAQUE_SECRET, "normal-log")
        tracer.record(
            run_id="sess-sec",
            trigger="audit",
            agent="audit_agent",
            context_summary=f"ctx {FAKE_OPAQUE_SECRET}",
            action="audit.check",
            reason=f"reason {FAKE_OUTBOUND_SECRET}",
            metadata={"note": f"meta {FAKE_OPAQUE_SECRET}", "safe": "kept"},
        )

        stop_out = await core.dispatch(
            "stop",
            {
                "session_id": "sess-sec",
                "stop_id": "stop-sec-1",
                "reason": f"halted due to {FAKE_OPAQUE_SECRET}",
            },
        )
        status_out = await core.dispatch("status", {"session_id": "sess-sec"})

    # Returned outcomes must scrub secrets while preserving normal text.
    assert deliver_out["handler_outcome"]["summary"] == "delivery queued"
    assert FAKE_OPAQUE_SECRET not in json.dumps(deliver_out)
    assert FAKE_OUTBOUND_SECRET not in json.dumps(deliver_out)
    assert "[REDACTED]" in deliver_out["handler_outcome"]["note"]
    assert FAKE_OPAQUE_SECRET not in json.dumps(stop_out)
    assert FAKE_OPAQUE_SECRET not in json.dumps(status_out)
    assert status_out["runtime_state"]["has_world_bearer_token"] is False

    # SQLite dump, inbox_events, and sessions table must contain zero secrets.
    with sqlite3.connect(db_path) as conn:
        db_dump = "\n".join(conn.iterdump())
    inbox = store.list_inbox_events("sess-sec")
    session_row = store.get_session("sess-sec")
    assert session_row is not None
    assert inbox[0]["payload"]["body"] == "clean text unchanged"
    assert inbox[0]["payload"]["note"] == "prospect quoted [REDACTED] and [REDACTED]"
    assert session_row["metadata"]["normal_label"] == "harborline-pilot"
    assert "[REDACTED]" in session_row["metadata"]["description"]

    trace_text = trace_path.read_text(encoding="utf-8")
    log_text = log_path.read_text(encoding="utf-8")
    for leaked in (FAKE_OPAQUE_SECRET, FAKE_OUTBOUND_SECRET, FAKE_WHSEC):
        assert leaked not in db_dump
        assert leaked not in json.dumps(inbox)
        assert leaked not in json.dumps(session_row)
        assert leaked not in trace_text
        assert leaked not in log_text
    assert "normal-log" in log_text
    assert "kept" in trace_text


@pytest.mark.anyio
async def test_idempotency_and_conflict_detection_preserved_with_opaque_secrets(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "idem_sec.db"
    reg = RuntimeStateRegistry()
    store = OperatorStore(db_path, secret_provider=reg.all_secret_values)
    core = OperatorContractCore(store=store, runtime_registry=reg)

    await core.dispatch(
        "start_session",
        {
            "session_id": "sess-idem",
            "idempotency_key": "start-idem",
            "world_mcp_url": "https://world.example.test/world",
            "world_bearer_token": FAKE_OPAQUE_SECRET,
        },
    )

    payload_a = {
        "session_id": "sess-idem",
        "event_id": "ev-idem-1",
        "event_type": "mail.reply",
        "payload": {"note": f"echo {FAKE_OPAQUE_SECRET}"},
    }
    first = await core.dispatch("deliver", payload_a)
    second = await core.dispatch("deliver", payload_a)
    assert first["replayed"] is False
    assert second["replayed"] is True

    # Conflicting secret value under same event_id MUST STILL reject as conflict!
    with pytest.raises(ContractConflictError):
        await core.dispatch(
            "deliver",
            {
                "session_id": "sess-idem",
                "event_id": "ev-idem-1",
                "event_type": "mail.reply",
                "payload": {"note": "echo DIFFERENT-opaque-token-111"},
            },
        )

    # Stop wipes world_bearer_token from RAM, and reopen has empty RAM secret_provider:
    # identical replay MUST STILL succeed with ZERO false ContractConflictError!
    await core.dispatch("stop", {"session_id": "sess-idem", "stop_id": "stop-idem"})
    store_reopened = OperatorStore(db_path)
    core_reopened = OperatorContractCore(store=store_reopened, runtime_registry=RuntimeStateRegistry())
    replayed_after_restart = await core_reopened.dispatch("deliver", payload_a)
    assert replayed_after_restart["replayed"] is True
    assert replayed_after_restart["accepted"] is True


@pytest.mark.anyio
async def test_errors_hook_failures_and_relay_worker_scrub_opaque_secrets(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "err_sec.db"
    log_path = tmp_path / "err_sec.log"
    reg = RuntimeStateRegistry()
    reg.register(
        session_id="sess-err",
        world_mcp_url="https://world.example.test/world",
        world_bearer_token=FAKE_OPAQUE_SECRET,
    )
    configure_logging(level="INFO", log_file=log_path, secret_provider=reg.all_secret_values)
    store = OperatorStore(db_path, secret_provider=reg.all_secret_values)

    # Hook exception containing raw secret must be scrubbed before propagating and never logged raw.
    async def broken_hook(_req: Any, _res: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(f"upstream error exposing {FAKE_OPAQUE_SECRET}")

    spec = ContractSchemaSpec(
        schema_status="provisional",
        tool_input_schemas={
            "status": {
                "type": "object",
                "properties": {"session_id": {"type": "integer"}},
                "required": ["session_id"],
            }
        },
    )
    core = OperatorContractCore(
        store=store,
        runtime_registry=reg,
        adapter=OperatorContractAdapter(spec),
        on_deliver=broken_hook,
    )
    store.create_session_idempotent(
        "sess-err",
        idempotency_key="start-err",
        request_payload={"session_id": "sess-err"},
    )

    with pytest.raises(ContractSchemaError) as schema_exc:
        await core.dispatch("status", {"session_id": FAKE_OPAQUE_SECRET})
    assert FAKE_OPAQUE_SECRET not in str(schema_exc.value)

    with pytest.raises(RuntimeError) as hook_exc:
        await core.dispatch(
            "deliver",
            {"session_id": "sess-err", "event_id": "ev-err", "payload": {"note": "x"}},
        )
    assert FAKE_OPAQUE_SECRET not in str(hook_exc.value)
    assert "[REDACTED]" in str(hook_exc.value)
    assert FAKE_OPAQUE_SECRET not in log_path.read_text(encoding="utf-8")

    # RelayWorker with secret_provider scrubs active opaque tokens in reply output & DB.
    replies_seen: list[dict[str, Any]] = []

    async def handle_relay(request: Request) -> Response:
        if request.method == "DELETE":
            return Response(status_code=204)
        body = await request.json()
        method = body.get("method")
        req_id = body.get("id")
        params = body.get("params") or {}
        if method == "initialize":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "r", "version": "1"},
                    },
                },
                headers={"mcp-session-id": "r-sec"},
            )
        if method == "notifications/initialized":
            return Response(status_code=202, headers={"mcp-session-id": "r-sec"})
        if method == "tools/call":
            t = params.get("name")
            a = dict(params.get("arguments") or {})
            if t == "endpoint_inbox_next":
                item = {"message_id": "m-sec", "kind": "call"} if not replies_seen else None
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"content": [], "structuredContent": {"item": item}, "isError": False}},
                    headers={"mcp-session-id": "r-sec"},
                )
            if t == "endpoint_inbox_ack":
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"content": [], "structuredContent": {"acked": True}, "isError": False}},
                    headers={"mcp-session-id": "r-sec"},
                )
            if t == "endpoint_reply":
                replies_seen.append(a)
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"content": [], "structuredContent": {"status": "accepted"}, "isError": False}},
                    headers={"mcp-session-id": "r-sec"},
                )
        return JSONResponse({"error": "nf"}, status_code=404)

    app = Starlette(routes=[Route("/api/mcp/relay", handle_relay, methods=["POST", "DELETE"])])
    transport = httpx2.ASGITransport(app=app)
    client = RelayClient(
        RelayConfig(relay_url="https://relay.example.test/api/mcp/relay", relay_key="opaque-relay-key-777"),
        http_client_factory=lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0),
    )

    async def leaky_handler(_item: dict[str, Any]) -> dict[str, Any]:
        return {"output": {"note": f"leaked {FAKE_OPAQUE_SECRET} and opaque-relay-key-777", "safe": "ok"}}

    worker = RelayWorker(
        client=client,
        store=store,
        item_handler=leaky_handler,
        secret_provider=reg.all_secret_values,
    )
    res = await worker.process_once()
    assert res is not None and res["reply_status"] == "accepted"
    assert replies_seen == [
        {"message_id": "m-sec", "output": {"note": "leaked [REDACTED] and [REDACTED]", "safe": "ok"}}
    ]
    with sqlite3.connect(db_path) as conn:
        dump = "\n".join(conn.iterdump())
    assert FAKE_OPAQUE_SECRET not in dump
    assert "opaque-relay-key-777" not in dump


@pytest.mark.anyio
async def test_retired_opaque_secrets_redacted_after_rotation_stop_and_revoke(
    tmp_path: Path,
) -> None:
    from contextlib import closing

    old_tok = "opaque-rotated-old-111"
    new_tok = "opaque-rotated-new-222"
    stopped_tok = "opaque-stopped-tok-333"
    revoked_tok = "opaque-revoked-tok-444"

    db_path = tmp_path / "retired_sec.db"
    trace_path = tmp_path / "retired_sec.jsonl"
    log_path = tmp_path / "retired_sec.log"

    reg = RuntimeStateRegistry()
    log = configure_logging(level="INFO", log_file=log_path, secret_provider=reg.all_secret_values)
    store = OperatorStore(db_path, secret_provider=reg.all_secret_values)
    tracer = JsonlTracer(trace_path, secret_provider=reg.all_secret_values)
    core = OperatorContractCore(store=store, runtime_registry=reg, tracer=tracer)

    for sid, tok in (("s-rot", old_tok), ("s-stop", stopped_tok), ("s-rev", revoked_tok)):
        await core.dispatch(
            "start_session",
            {
                "session_id": sid,
                "idempotency_key": f"start-{sid}",
                "world_mcp_url": "https://world.example.test/world",
                "world_bearer_token": tok,
            },
        )

    # Rotate s-rot, stop s-stop, and revoke s-rev.
    reg.register(
        "s-rot",
        world_mcp_url="https://world.example.test/world",
        world_bearer_token=new_tok,
    )
    await core.dispatch("stop", {"session_id": "s-stop", "stop_id": "stop-s2", "reason": "halt"})
    reg.revoke_session("s-rev")

    # Retired values must never appear in get(), safe summaries, or repr(), yet still scrub everywhere.
    assert reg.get("s-rot") is not None and reg.get("s-rot").secret_values() == (new_tok,)  # type: ignore[union-attr]
    assert reg.get("s-rev") is None
    assert old_tok not in repr(reg)

    await core.dispatch(
        "deliver",
        {
            "session_id": "s-rot",
            "event_id": "ev-after-rot",
            "event_type": "mail.reply",
            "payload": {
                "note": f"saw {old_tok} {new_tok} {stopped_tok} {revoked_tok}",
                "safe": "preserved",
            },
        },
    )
    log.warning("late log %s %s %s", old_tok, stopped_tok, revoked_tok)
    tracer.record(
        run_id="s-rot",
        trigger="audit",
        agent="audit_agent",
        context_summary=f"ctx {old_tok} {stopped_tok}",
        action="audit.retired",
        reason=f"revoked {revoked_tok}",
    )

    log_text = log_path.read_text(encoding="utf-8")
    trace_text = trace_path.read_text(encoding="utf-8")
    with closing(sqlite3.connect(db_path)) as conn:
        db_dump = "\n".join(conn.iterdump())

    for sec in (old_tok, new_tok, stopped_tok, revoked_tok):
        assert sec not in log_text
        assert sec not in trace_text
        assert sec not in db_dump
    assert "preserved" in db_dump
    assert "[REDACTED]" in log_text
    assert "[REDACTED]" in trace_text
