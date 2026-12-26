"""Offline tests for Meklit contract clarifications, Relay dispatch, and explicit Relay runner."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx as httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.applications import Starlette

from operator_agent.config import OperatorConfig, load_config
from operator_agent.contract_core import (
    DELIVER_ALLOWED_STATUSES,
    ContractSchemaSpec,
    ContractValidationError,
    OperatorContractAdapter,
    OperatorContractCore,
)
from operator_agent.relay import RelayClient, RelayConfig, RelayConfigError
from operator_agent.relay_runner import build_relay_runner, main as relay_runner_main, run_relay_runner
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.server import build_relay_item_handler, create_app, create_operator_runtime
from operator_agent.store import OperatorStore


def _make_offline_config(tmp_path: Path, *, enable_relay: bool = False) -> OperatorConfig:
    return OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://openrouter.ai/api/v1",
        model_id="openai/gpt-4o-mini",
        daily_budget_usd=5.0,
        week2_harness_path=tmp_path / "unused_week2",
        relay_url="https://relay.example.invalid/api/mcp/relay",
        enable_relay=enable_relay,
    )


def _fake_relay_transport(
    inbox_items: list[dict[str, Any]],
    *,
    expected_key: str,
    replies: list[dict[str, Any]],
    acks: list[str],
    drained_event: asyncio.Event | None = None,
) -> httpx2.ASGITransport:
    queue = list(inbox_items)

    async def handle_relay(request: Request) -> Response:
        if request.headers.get("authorization") != f"Bearer {expected_key}":
            return JSONResponse({"error": "unauthorized"}, status_code=401)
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
                        "serverInfo": {"name": "fake-simhours-relay", "version": "1"},
                    },
                },
                headers={"mcp-session-id": "fake-relay-sess"},
            )
        if method == "notifications/initialized":
            return Response(status_code=202, headers={"mcp-session-id": "fake-relay-sess"})
        if method == "tools/call":
            tool_name = params.get("name")
            args = dict(params.get("arguments") or {})
            if tool_name == "endpoint_inbox_next":
                item = queue.pop(0) if queue else None
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [],
                            "structuredContent": {"item": item},
                            "isError": False,
                        },
                    },
                    headers={"mcp-session-id": "fake-relay-sess"},
                )
            if tool_name == "endpoint_inbox_ack":
                acks.append(str(args["message_id"]))
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [],
                            "structuredContent": {"acked": True},
                            "isError": False,
                        },
                    },
                    headers={"mcp-session-id": "fake-relay-sess"},
                )
            if tool_name == "endpoint_reply":
                replies.append(args)
                if drained_event is not None and not queue:
                    drained_event.set()
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [],
                            "structuredContent": {"status": "accepted"},
                            "isError": False,
                        },
                    },
                    headers={"mcp-session-id": "fake-relay-sess"},
                )
        return JSONResponse({"error": "not found"}, status_code=404)

    app = Starlette(routes=[Route("/api/mcp/relay", handle_relay, methods=["POST", "DELETE"])])
    return httpx2.ASGITransport(app=app)


@pytest.mark.anyio
async def test_describe_and_deliver_statuses_and_110_support(tmp_path: Path) -> None:
    store = OperatorStore(tmp_path / "c110.db")
    registry = RuntimeStateRegistry()
    spec = ContractSchemaSpec(contract_version="1.1.0")
    core = OperatorContractCore(
        store=store,
        runtime_registry=registry,
        adapter=OperatorContractAdapter(schema_spec=spec),
    )

    desc = await core.dispatch("describe", {})
    assert desc["contract"] == "operator"
    assert desc["contract_version"] == "1"
    assert isinstance(desc["contract_version"], str)
    assert desc["name"] == "operator-agent"
    assert desc["version"] == "0.1.0"
    assert "turns" not in desc

    started = await core.dispatch(
        "start_session",
        {
            "session_id": "sess-110",
            "idempotency_key": "idem-110",
            "world_mcp_url": "https://world.example.invalid/mcp",
            "world_bearer_token": "tok-110-secret",
        },
    )
    assert started["accepted"] is True

    active_deliver = await core.dispatch(
        "deliver",
        {
            "session_id": "sess-110",
            "event_id": "ev-active",
            "event_type": "tick",
            "payload": {"step": 1},
        },
    )
    assert active_deliver["accepted"] is True
    assert active_deliver["status"] == "accepted"
    assert active_deliver["status"] in DELIVER_ALLOWED_STATUSES

    await core.dispatch("stop", {"session_id": "sess-110", "stop_id": "stop-110", "reason": "done"})
    stopped_deliver = await core.dispatch(
        "deliver",
        {
            "session_id": "sess-110",
            "event_id": "ev-stopped",
            "event_type": "tick",
            "payload": {"step": 2},
        },
    )
    assert stopped_deliver["accepted"] is False
    assert stopped_deliver["status"] == "ignored"
    assert stopped_deliver["status"] in DELIVER_ALLOWED_STATUSES
    ev_row = store.get_inbox_event("ev-stopped")
    assert ev_row is not None and ev_row["status"] == "rejected"


@pytest.mark.anyio
async def test_relay_handler_args_health_dispatch_and_probe_separation(tmp_path: Path) -> None:
    runtime = create_operator_runtime(
        config=_make_offline_config(tmp_path, enable_relay=True),
        project_root=tmp_path,
        schema_spec=ContractSchemaSpec(contract_version="1.1.0"),
    )
    handler = build_relay_item_handler(
        runtime.contract_core,
        secret_provider=runtime.secret_provider,
        text_scrubber=runtime._internal_text_scrubber,
    )

    # 1. kind="health" dispatches requested tool="describe" (not a hardcoded stub).
    health_res = await handler({"message_id": "m-health", "kind": "health", "tool": "describe", "args": {}})
    assert health_res == {
        "output": {
            "contract": "operator",
            "contract_version": "1",
            "name": "operator-agent",
            "version": "0.1.0",
            "tools": ["describe", "start_session", "deliver", "status", "stop"],
            "schema_status": "provisional",
            "notes": runtime.contract_core.adapter.schema_spec.notes,
        }
    }

    # Missing/unsupported tool inside kind="health" fails closed rather than returning fake ok.
    bad_health = await handler({"message_id": "m-health-bad", "kind": "health"})
    assert bad_health == {"error": {"code": "unsupported_tool"}}

    # 2. kind="probe" stays separate and avoids operator@1.0.0 mismatch / invented fields.
    probe_res = await handler({"message_id": "m-probe", "kind": "probe"})
    assert probe_res == {
        "output": {
            "ok": True,
            "contract": "operator",
            "contract_version": "1",
            "schema_status": "provisional",
        }
    }

    # 3. kind="call" reads official item["args"] (start_session -> deliver -> stop -> deliver=ignored).
    call_start = await handler(
        {
            "message_id": "m-start",
            "kind": "call",
            "tool": "start_session",
            "args": {
                "session_id": "sess-args",
                "idempotency_key": "idem-args",
                "world_mcp_url": "https://world.example.invalid/mcp",
                "world_bearer_token": "tok-call-args-secret",
            },
        }
    )
    assert call_start["output"]["accepted"] is True
    assert "tok-call-args-secret" not in json.dumps(call_start)

    call_deliver = await handler(
        {
            "message_id": "m-deliver",
            "kind": "call",
            "tool": "deliver",
            "args": {
                "session_id": "sess-args",
                "event_id": "ev-args-1",
                "event_type": "message.received",
                "payload": {"msg": "hello"},
            },
        }
    )
    assert call_deliver["output"]["status"] == "accepted"

    # Backward-compatible arguments fallback when args is omitted.
    call_status = await handler(
        {
            "message_id": "m-status",
            "kind": "call",
            "tool": "status",
            "arguments": {"session_id": "sess-args"},
        }
    )
    assert call_status["output"]["status"] == "active"

    # Malformed non-mapping args fails closed cleanly.
    bad_args = await handler({"message_id": "m-bad-args", "kind": "call", "tool": "status", "args": ["bad"]})
    assert bad_args == {"error": {"code": "invalid_arguments"}}


def test_default_runtime_and_app_stay_offline_without_opt_in(tmp_path: Path) -> None:
    cfg = load_config(project_root=tmp_path, env_file=tmp_path / "nonexistent.env")
    assert cfg.enable_relay is False
    runtime = create_operator_runtime(config=cfg, project_root=tmp_path)
    assert runtime.relay_worker is None
    app = create_app(runtime, allow_insecure_local=True)
    assert app is not None

    with pytest.raises(RelayConfigError, match="OPERATOR_ENABLE_RELAY=true"):
        build_relay_runner(
            project_root=tmp_path,
            env={
                "OPERATOR_ENABLE_RELAY": "false",
                "SIMHOURS_RELAY_KEY": "swrelay.v1.should-not-start",
            },
        )


def test_relay_runner_dotenv_check_only_and_secret_scrubbing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_secret = "swrelay.v1.isolated-dotenv-test-secret"
    for key in (
        "OPERATOR_ENABLE_RELAY",
        "SIMHOURS_RELAY_KEY",
        "SIMHOURS_RELAY_URL",
        "OPERATOR_DATA_DIR",
        "OPERATOR_LOG_DIR",
        "OPERATOR_TRACE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "OPERATOR_ENABLE_RELAY=true",
                "SIMHOURS_RELAY_URL=https://relay.example.invalid/api/mcp/relay",
                f"SIMHOURS_RELAY_KEY={fake_secret}",
                "OPERATOR_DATA_DIR=data",
                "OPERATOR_LOG_DIR=logs",
                "OPERATOR_TRACE_DIR=traces",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = relay_runner_main(
        ["--project-root", str(tmp_path), "--env-file", str(env_path), "--check-only"]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert fake_secret not in captured.out
    assert fake_secret not in captured.err

    log_text = (tmp_path / "logs" / "operator.jsonl").read_text(encoding="utf-8")
    assert fake_secret not in log_text

    # Missing key fails cleanly without exposing anything.
    monkeypatch.delenv("SIMHOURS_RELAY_KEY", raising=False)
    env_missing_key = tmp_path / "missing_key.env"
    env_missing_key.write_text("OPERATOR_ENABLE_RELAY=true\n", encoding="utf-8")
    rc_fail = relay_runner_main(
        ["--project-root", str(tmp_path), "--env-file", str(env_missing_key), "--check-only"]
    )
    assert rc_fail == 1


@pytest.mark.anyio
async def test_relay_runner_startup_health_call_and_clean_shutdown_offline(tmp_path: Path) -> None:
    fake_secret = "swrelay.v1.runner-e2e-fake-secret"
    replies: list[dict[str, Any]] = []
    acks: list[str] = []
    stop_event = asyncio.Event()
    drained = asyncio.Event()

    inbox = [
        {"message_id": "m-h1", "kind": "health", "tool": "describe", "args": {}},
        {
            "message_id": "m-c1",
            "kind": "call",
            "tool": "start_session",
            "args": {
                "session_id": "sess-runner",
                "idempotency_key": "idem-runner",
            },
        },
        {
            "message_id": "m-c2",
            "kind": "call",
            "tool": "stop",
            "args": {
                "session_id": "sess-runner",
                "stop_id": "stop-runner",
                "reason": "owner_halt",
            },
        },
        {
            "message_id": "m-c3",
            "kind": "call",
            "tool": "deliver",
            "args": {
                "session_id": "sess-runner",
                "event_id": "ev-after-halt",
                "event_type": "tick",
                "payload": {},
            },
        },
    ]
    transport = _fake_relay_transport(
        inbox,
        expected_key=fake_secret,
        replies=replies,
        acks=acks,
        drained_event=drained,
    )

    context = build_relay_runner(
        project_root=tmp_path,
        env={
            "OPERATOR_ENABLE_RELAY": "true",
            "SIMHOURS_RELAY_URL": "https://relay.example.invalid/api/mcp/relay",
            "SIMHOURS_RELAY_KEY": fake_secret,
            "OPERATOR_DATA_DIR": "data",
            "OPERATOR_LOG_DIR": "logs",
            "OPERATOR_TRACE_DIR": "traces",
        },
        wait_s=0,
        client_factory=lambda relay_cfg: RelayClient(
            relay_cfg,
            http_client_factory=lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0),
        ),
    )

    # Confirm secret scrubber actively redacts the Relay key even before worker runs.
    assert context.runtime._internal_text_scrubber is not None
    assert context.runtime._internal_text_scrubber(f"leaked {fake_secret}") == "leaked [REDACTED]"

    async def _trigger_stop_once_drained() -> None:
        await asyncio.wait_for(drained.wait(), timeout=5.0)
        stop_event.set()

    stopper_task = asyncio.create_task(_trigger_stop_once_drained())
    stats = await run_relay_runner(
        context=context,
        stop_event=stop_event,
        max_consecutive_errors=2,
        install_signal_handlers=False,
    )
    await stopper_task

    assert stats["handled"] == 4
    assert acks == ["m-h1", "m-c1", "m-c2", "m-c3"]
    assert len(replies) == 4
    assert replies[0]["output"]["contract"] == "operator"
    assert replies[0]["output"]["contract_version"] == "1"
    assert replies[0]["output"]["name"] == "operator-agent"
    assert replies[0]["output"]["version"] == "0.1.0"
    assert replies[1]["output"]["accepted"] is True
    assert replies[2]["output"]["stopped"] is True
    assert replies[3]["output"]["accepted"] is False
    assert replies[3]["output"]["status"] == "ignored"

    # Confirm logs and traces contain zero instances of the Relay key.
    log_text = (tmp_path / "logs" / "operator.jsonl").read_text(encoding="utf-8")
    trace_text = (tmp_path / "traces" / "operator.jsonl").read_text(encoding="utf-8")
    assert fake_secret not in log_text
    assert fake_secret not in trace_text


@pytest.mark.anyio
async def test_dispatch_contract_error_warning_logs_safe_arg_shape_only(
    tmp_path: Path,
) -> None:
    fake_relay_key = "swrelay.v1.warn-test-secret"
    fake_bearer = "tok-warn-super-secret-value"
    runtime = create_operator_runtime(
        config=_make_offline_config(tmp_path, enable_relay=True),
        project_root=tmp_path,
        schema_spec=ContractSchemaSpec(contract_version="1.1.0"),
    )
    assert runtime._register_internal_secret is not None
    runtime._register_internal_secret(fake_relay_key)
    runtime._register_internal_secret(fake_bearer)
    handler = build_relay_item_handler(
        runtime.contract_core,
        secret_provider=runtime.secret_provider,
        text_scrubber=runtime._internal_text_scrubber,
    )

    res = await handler(
        {
            "message_id": "m-status-missing-id",
            "kind": "call",
            "tool": "status",
            "args": {
                "world_bearer_token": fake_bearer,
                "custom_secret": fake_relay_key,
                "attempt_count": 3,
                "payload": {"sensitive_nested": "should-never-log"},
            },
        }
    )
    assert res == {"error": {"code": "invalid_arguments"}}

    log_lines = [
        json.loads(line)
        for line in (tmp_path / "logs" / "operator.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    warnings = [
        entry
        for entry in log_lines
        if entry.get("logger") == "operator_agent.server" and entry.get("level") == "WARNING"
    ]
    assert len(warnings) == 1
    warn = warnings[0]
    msg = warn["message"]
    assert "tool=status" in msg
    assert "error_code=invalid_arguments" in msg
    assert "attempt_count" in msg
    assert "world_bearer_token" in msg
    assert "detail=" in msg

    fields = warn["fields"]
    assert fields["tool"] == "status"
    assert fields["error_code"] == "invalid_arguments"
    assert fields["arg_keys"] == ["attempt_count", "custom_secret", "payload", "world_bearer_token"]
    assert fields["arg_types"] == [
        "attempt_count:int",
        "custom_secret:str",
        "payload:dict",
        "world_bearer_token:str",
    ]
    assert "session_id" in fields["detail"]

    raw_log_text = (tmp_path / "logs" / "operator.jsonl").read_text(encoding="utf-8")
    assert fake_bearer not in raw_log_text
    assert fake_relay_key not in raw_log_text
    assert "should-never-log" not in raw_log_text


@pytest.mark.anyio
async def test_relay_worker_info_logs_per_item_and_error_code_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    fake_secret = "swrelay.v1.info-log-secret"
    secret_arg_val = "tok-never-appear-in-relay-info"
    replies: list[dict[str, Any]] = []
    acks: list[str] = []
    stop_event = asyncio.Event()
    drained = asyncio.Event()

    inbox = [
        {"message_id": "m-ok", "kind": "health", "tool": "describe", "args": {}},
        {
            "message_id": "m-err",
            "kind": "call",
            "tool": "stop",
            "args": {"unknown_key": secret_arg_val, "reason": "halt"},
        },
    ]
    transport = _fake_relay_transport(
        inbox,
        expected_key=fake_secret,
        replies=replies,
        acks=acks,
        drained_event=drained,
    )
    context = build_relay_runner(
        project_root=tmp_path,
        env={
            "OPERATOR_ENABLE_RELAY": "true",
            "SIMHOURS_RELAY_URL": "https://relay.example.invalid/api/mcp/relay",
            "SIMHOURS_RELAY_KEY": fake_secret,
            "OPERATOR_DATA_DIR": "data",
            "OPERATOR_LOG_DIR": "logs",
            "OPERATOR_TRACE_DIR": "traces",
        },
        wait_s=0,
        client_factory=lambda relay_cfg: RelayClient(
            relay_cfg,
            http_client_factory=lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0),
        ),
    )

    async def _stop_after_drain() -> None:
        await asyncio.wait_for(drained.wait(), timeout=5.0)
        stop_event.set()

    stopper = asyncio.create_task(_stop_after_drain())
    await run_relay_runner(
        context=context,
        stop_event=stop_event,
        max_consecutive_errors=2,
        install_signal_handlers=False,
    )
    await stopper

    log_lines = [
        json.loads(line)
        for line in (tmp_path / "logs" / "operator.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    relay_infos = [
        entry
        for entry in log_lines
        if entry.get("logger") == "operator_agent.relay" and entry.get("level") == "INFO"
    ]
    assert len(relay_infos) == 2

    first_fields = relay_infos[0]["fields"]
    assert first_fields["message_id"] == "m-ok"
    assert first_fields["kind"] == "health"
    assert first_fields["tool"] == "describe"
    assert first_fields["acked"] is True
    assert first_fields["reply_status"] == "accepted"
    assert "error_code" not in first_fields

    second_fields = relay_infos[1]["fields"]
    assert second_fields["message_id"] == "m-err"
    assert second_fields["kind"] == "call"
    assert second_fields["tool"] == "stop"
    assert second_fields["acked"] is True
    assert second_fields["reply_status"] == "accepted"
    assert second_fields["error_code"] == "invalid_arguments"

    raw_log_text = "\n".join(json.dumps(x) for x in log_lines)
    assert fake_secret not in raw_log_text
    assert secret_arg_val not in raw_log_text
    assert "unknown_key" in raw_log_text  # from server.py WARNING arg_keys


@pytest.mark.anyio
async def test_relay_run_id_correlates_deliver_status_stop_without_mutating_args(
    tmp_path: Path,
) -> None:
    fake_secret = "swrelay.v1.run-id-corr-secret"
    replies: list[dict[str, Any]] = []
    acks: list[str] = []
    stop_event = asyncio.Event()
    drained = asyncio.Event()

    deliver_args = {
        "event_id": "check-event_id",
        "kind": "reply",
        "payload": {"channel": "sandbox"},
        "virtual_now": "2026-12-26T00:05:00Z",
    }
    stop_args = {
        "reason": "check_stop",
        "stop_id": "check-stop_id",
        "virtual_now": "2026-12-26T00:10:00Z",
    }
    inbox = [
        {
            "message_id": "m-1",
            "run_id": "check-run_id",
            "kind": "call",
            "tool": "start_session",
            "args": {"run_id": "check-run_id"},
        },
        {
            "message_id": "m-2",
            "run_id": "check-run_id",
            "kind": "call",
            "tool": "deliver",
            "args": dict(deliver_args),
        },
        {
            "message_id": "m-3",
            "run_id": "check-run_id",
            "kind": "call",
            "tool": "status",
            "args": {},
        },
        {
            "message_id": "m-4",
            "run_id": "check-run_id",
            "kind": "call",
            "tool": "stop",
            "args": dict(stop_args),
        },
        {
            "message_id": "m-5",
            "run_id": "check-run_id",
            "kind": "call",
            "tool": "start_session",
            "args": {"run_id": "check-run_id"},
        },
        {
            "message_id": "m-6",
            "run_id": "check-run_id",
            "kind": "call",
            "tool": "deliver",
            "args": {
                "event_id": "check-event_after_stop",
                "kind": "reply",
                "payload": {"channel": "sandbox"},
                "virtual_now": "2026-12-26T00:15:00Z",
            },
        },
    ]
    transport = _fake_relay_transport(
        inbox,
        expected_key=fake_secret,
        replies=replies,
        acks=acks,
        drained_event=drained,
    )
    context = build_relay_runner(
        project_root=tmp_path,
        env={
            "OPERATOR_ENABLE_RELAY": "true",
            "SIMHOURS_RELAY_URL": "https://relay.example.invalid/api/mcp/relay",
            "SIMHOURS_RELAY_KEY": fake_secret,
            "OPERATOR_DATA_DIR": "data",
            "OPERATOR_LOG_DIR": "logs",
            "OPERATOR_TRACE_DIR": "traces",
        },
        wait_s=0,
        client_factory=lambda relay_cfg: RelayClient(
            relay_cfg,
            http_client_factory=lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0),
        ),
    )

    # Confirm original observed arg templates are never mutated by dispatch/worker.
    assert "session_id" not in deliver_args and "run_id" not in deliver_args
    assert "session_id" not in stop_args and "run_id" not in stop_args

    async def _stop_after_drain() -> None:
        await asyncio.wait_for(drained.wait(), timeout=5.0)
        stop_event.set()

    stopper = asyncio.create_task(_stop_after_drain())
    stats = await run_relay_runner(
        context=context,
        stop_event=stop_event,
        max_consecutive_errors=2,
        install_signal_handlers=False,
    )
    await stopper

    assert stats["handled"] == 6
    assert [r["output"]["accepted"] for r in (replies[0], replies[1], replies[4], replies[5])] == [
        True,
        True,
        True,
        False,
    ]
    assert replies[1]["output"]["status"] == "accepted"
    assert replies[1]["output"]["session_id"] == "check-run_id"
    assert replies[2]["output"]["session_id"] == "check-run_id"
    assert replies[2]["output"]["status"] == "active"
    assert replies[2]["output"]["inbox_event_count"] == 1
    assert replies[3]["output"]["session_id"] == "check-run_id"
    assert replies[3]["output"]["stopped"] is True
    assert replies[3]["output"]["stop_id"] == "check-stop_id"
    assert "replayed" not in replies[0]["output"]
    assert "replayed" not in replies[4]["output"]
    assert replies[4]["output"] == replies[0]["output"]
    assert replies[5]["output"]["status"] == "ignored"
    assert replies[5]["output"]["accepted"] is False

    # Original argument templates remain unmutated.
    assert "session_id" not in deliver_args and "run_id" not in deliver_args
    assert "session_id" not in stop_args and "run_id" not in stop_args

    # SQLite holds the exact inbox events under check-run_id and stopped status.
    # m-2 was transitioned from pending -> rejected (session_stopped) when m-4 stopped check-run_id.
    sess = context.runtime.store.get_session("check-run_id")
    assert sess is not None and sess["status"] == "stopped"
    events = context.runtime.store.list_inbox_events("check-run_id")
    assert [(e["event_id"], e["status"], e["last_error_code"]) for e in events] == [
        ("check-event_id", "rejected", "session_stopped"),
        ("check-event_after_stop", "rejected", None),
    ]


@pytest.mark.anyio
async def test_relay_correlation_precedence_missing_context_unknown_and_multi_session_safety(
    tmp_path: Path,
) -> None:
    runtime = create_operator_runtime(
        config=_make_offline_config(tmp_path, enable_relay=True),
        project_root=tmp_path,
        schema_spec=ContractSchemaSpec(contract_version="1.1.0"),
    )
    handler = build_relay_item_handler(
        runtime.contract_core,
        secret_provider=runtime.secret_provider,
        text_scrubber=runtime._internal_text_scrubber,
    )

    # Create two independent active sessions: run-alpha and run-beta.
    for run_id in ("run-alpha", "run-beta"):
        res = await handler(
            {
                "message_id": f"m-start-{run_id}",
                "run_id": run_id,
                "kind": "call",
                "tool": "start_session",
                "args": {"run_id": run_id},
            }
        )
        assert res["output"]["accepted"] is True

    # 1. Explicit args["session_id"] takes precedence over Relay item["run_id"].
    deliver_args_explicit = {
        "session_id": "run-alpha",
        "event_id": "ev-explicit-alpha",
        "kind": "reply",
        "payload": {"ok": 1},
        "virtual_now": "2026-12-26T00:00:00Z",
    }
    res_explicit = await handler(
        {
            "message_id": "m-explicit-precedence",
            "run_id": "run-beta",
            "kind": "call",
            "tool": "deliver",
            "args": deliver_args_explicit,
        }
    )
    assert res_explicit["output"]["session_id"] == "run-alpha"
    assert res_explicit["output"]["accepted"] is True
    assert len(runtime.store.list_inbox_events("run-alpha")) == 1
    assert len(runtime.store.list_inbox_events("run-beta")) == 0

    # Explicit empty session_id must fail closed instead of falling back to item["run_id"].
    res_explicit_empty = await handler(
        {
            "message_id": "m-explicit-empty",
            "run_id": "run-beta",
            "kind": "call",
            "tool": "status",
            "args": {"session_id": ""},
        }
    )
    assert res_explicit_empty == {"error": {"code": "invalid_arguments"}}

    # 2. Multi-session safety: missing item["run_id"] never selects an arbitrary session.
    for tool_name, tool_args in (
        ("status", {}),
        ("deliver", {"event_id": "ev-no-run", "kind": "reply", "payload": {}, "virtual_now": "t"}),
        ("stop", {"reason": "halt", "stop_id": "st-no-run", "virtual_now": "t"}),
    ):
        missing_relay_ctx = await handler(
            {"message_id": f"m-noctx-{tool_name}", "kind": "call", "tool": tool_name, "args": tool_args}
        )
        assert missing_relay_ctx == {"error": {"code": "invalid_arguments"}}

    # Direct HTTP/MCP contract_core.dispatch without Relay context still rejects missing session_id.
    with pytest.raises(ContractValidationError):
        await runtime.contract_core.dispatch("status", {})
    with pytest.raises(ContractValidationError):
        await runtime.contract_core.dispatch(
            "deliver",
            {"event_id": "ev-direct", "kind": "reply", "payload": {}, "virtual_now": "t"},
        )
    with pytest.raises(ContractValidationError):
        await runtime.contract_core.dispatch(
            "stop",
            {"reason": "halt", "stop_id": "st-direct", "virtual_now": "t"},
        )

    # 3. Unknown Relay run_id fails with session_not_found and never touches existing sessions.
    for tool_name, tool_args in (
        ("status", {}),
        ("deliver", {"event_id": "ev-unk", "kind": "reply", "payload": {}, "virtual_now": "t"}),
        ("stop", {"reason": "halt", "stop_id": "st-unk", "virtual_now": "t"}),
    ):
        unknown_ctx = await handler(
            {
                "message_id": f"m-unk-{tool_name}",
                "run_id": "run-does-not-exist",
                "kind": "call",
                "tool": tool_name,
                "args": tool_args,
            }
        )
        assert unknown_ctx == {"error": {"code": "session_not_found"}}

    # 4. Stopping run-beta via Relay run_id affects only run-beta; run-alpha stays active.
    stop_beta = await handler(
        {
            "message_id": "m-stop-beta",
            "run_id": "run-beta",
            "kind": "call",
            "tool": "stop",
            "args": {"reason": "done", "stop_id": "stop-beta", "virtual_now": "t"},
        }
    )
    assert stop_beta["output"]["session_id"] == "run-beta"
    assert stop_beta["output"]["stopped"] is True
    assert runtime.store.get_session("run-beta")["status"] == "stopped"
    assert runtime.store.get_session("run-alpha")["status"] == "active"


@pytest.mark.anyio
async def test_relay_single_active_session_fallback_and_strict_boundaries(
    tmp_path: Path,
) -> None:
    runtime = create_operator_runtime(
        config=_make_offline_config(tmp_path, enable_relay=True),
        project_root=tmp_path,
        schema_spec=ContractSchemaSpec(contract_version="1.1.0"),
    )
    handler = build_relay_item_handler(
        runtime.contract_core,
        secret_provider=runtime.secret_provider,
        text_scrubber=runtime._internal_text_scrubber,
    )

    # 1. Zero active sessions: Relay without session_id/run_id fails safely.
    assert runtime.store.resolve_single_session_id() is None
    for tool_name, tool_args in (
        ("status", {}),
        ("deliver", {"event_id": "ev-0", "kind": "reply", "payload": {}, "virtual_now": "t"}),
        ("stop", {"reason": "halt", "stop_id": "st-0", "virtual_now": "t"}),
    ):
        res0 = await handler({"message_id": f"m-0-{tool_name}", "kind": "call", "tool": tool_name, "args": tool_args})
        assert res0 == {"error": {"code": "invalid_arguments"}}

    # 2. Start exactly ONE active session (Check Contract style: only args.run_id provided).
    start_res = await handler(
        {
            "message_id": "m-start-single",
            "kind": "call",
            "tool": "start_session",
            "args": {"run_id": "check-run_id"},
        }
    )
    assert start_res["output"]["accepted"] is True
    assert runtime.store.resolve_single_session_id() == "check-run_id"

    # 3. Direct HTTP/MCP requests still reject missing session_id even with 1 active session!
    with pytest.raises(ContractValidationError):
        await runtime.contract_core.dispatch("status", {})
    with pytest.raises(ContractValidationError):
        await runtime.contract_core.dispatch(
            "deliver",
            {"event_id": "ev-http", "kind": "reply", "payload": {}, "virtual_now": "t"},
        )
    with pytest.raises(ContractValidationError):
        await runtime.contract_core.dispatch(
            "stop",
            {"reason": "halt", "stop_id": "st-http", "virtual_now": "t"},
        )

    app = create_app(runtime, operator_bearer_token="test-http-bearer-strict")
    transport = httpx2.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            headers={"Authorization": "Bearer test-http-bearer-strict"},
            timeout=5.0,
        ) as mcp_http:
            async with streamable_http_client("http://testserver/mcp", http_client=mcp_http) as (
                read_stream,
                write_stream,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    http_status = await session.call_tool("status", {})
                    assert http_status.is_error is True
                    assert http_status.structured_content["error"]["code"] == "invalid_arguments"

    # 4. Explicit unknown ID (in args or top-level Relay run_id) still fails with session_not_found.
    unk_explicit = await handler(
        {
            "message_id": "m-unk-explicit",
            "kind": "call",
            "tool": "status",
            "args": {"session_id": "missing-explicit-id"},
        }
    )
    assert unk_explicit == {"error": {"code": "session_not_found"}}

    unk_relay_run = await handler(
        {
            "message_id": "m-unk-relay-run",
            "run_id": "missing-relay-run-id",
            "kind": "call",
            "tool": "status",
            "args": {},
        }
    )
    assert unk_relay_run == {"error": {"code": "session_not_found"}}

    # 5. Relay deliver, status, and stop WITHOUT top-level item["run_id"] succeed against the single active session.
    deliv_res = await handler(
        {
            "message_id": "m-deliv-single",
            "kind": "call",
            "tool": "deliver",
            "args": {
                "event_id": "ev-single-1",
                "kind": "reply",
                "payload": {"msg": "hi"},
                "virtual_now": "2026-12-26T00:00:00Z",
            },
        }
    )
    assert deliv_res["output"]["accepted"] is True
    assert deliv_res["output"]["status"] == "accepted"
    assert deliv_res["output"]["session_id"] == "check-run_id"
    assert "replayed" not in deliv_res["output"]

    status_res = await handler(
        {"message_id": "m-status-single", "kind": "call", "tool": "status", "args": {}}
    )
    assert status_res["output"]["session_id"] == "check-run_id"
    assert status_res["output"]["status"] == "active"
    assert status_res["output"]["inbox_event_count"] == 1

    stop_res = await handler(
        {
            "message_id": "m-stop-single",
            "kind": "call",
            "tool": "stop",
            "args": {
                "reason": "check_done",
                "stop_id": "stop-single-1",
                "virtual_now": "2026-12-26T00:01:00Z",
            },
        }
    )
    assert stop_res["output"]["session_id"] == "check-run_id"
    assert stop_res["output"]["stopped"] is True
    assert stop_res["output"]["status"] == "stopped"
    assert "replayed" not in stop_res["output"]

    # 6. Stopped session is NOT used for fallback (0 active sessions -> fail closed!).
    assert runtime.store.resolve_single_session_id() is None
    post_stop_no_id = await handler(
        {"message_id": "m-after-stop-no-id", "kind": "call", "tool": "status", "args": {}}
    )
    assert post_stop_no_id == {"error": {"code": "invalid_arguments"}}

    post_stop_deliver_no_id = await handler(
        {
            "message_id": "m-after-stop-deliv-no-id",
            "kind": "call",
            "tool": "deliver",
            "args": {"event_id": "ev-single-2", "kind": "reply", "payload": {}, "virtual_now": "t"},
        }
    )
    assert post_stop_deliver_no_id == {"error": {"code": "invalid_arguments"}}

    # 7. Idempotent replays of already-recorded deliver/stop SUCCEED after stop without item["run_id"],
    #    matching Check contract's idempotent/deliver & idempotent/stop sequence.
    replay_deliver = await handler(
        {
            "message_id": "m-replay-deliv-after-stop",
            "kind": "call",
            "tool": "deliver",
            "args": {
                "event_id": "ev-single-1",
                "kind": "reply",
                "payload": {"msg": "hi"},
                "virtual_now": "2026-12-26T00:00:00Z",
            },
        }
    )
    assert replay_deliver["output"]["accepted"] is True
    assert replay_deliver["output"]["status"] == "accepted"
    assert replay_deliver["output"]["session_id"] == "check-run_id"
    assert "replayed" not in replay_deliver["output"]
    assert replay_deliver["output"] == deliv_res["output"]

    replay_stop = await handler(
        {
            "message_id": "m-replay-stop-after-stop",
            "kind": "call",
            "tool": "stop",
            "args": {
                "reason": "check_done",
                "stop_id": "stop-single-1",
                "virtual_now": "2026-12-26T00:01:00Z",
            },
        }
    )
    assert replay_stop["output"]["stopped"] is True
    assert replay_stop["output"]["status"] == "stopped"
    assert replay_stop["output"]["session_id"] == "check-run_id"
    assert "replayed" not in replay_stop["output"]
    assert replay_stop["output"] == stop_res["output"]

    # Conflicting payload on replayed key still raises idempotency_conflict.
    conflict_deliver = await handler(
        {
            "message_id": "m-conflict-deliv-after-stop",
            "kind": "call",
            "tool": "deliver",
            "args": {
                "event_id": "ev-single-1",
                "kind": "reply",
                "payload": {"msg": "tampered"},
                "virtual_now": "2026-12-26T00:00:00Z",
            },
        }
    )
    assert conflict_deliver == {"error": {"code": "idempotency_conflict"}}

    # Direct dispatch without Relay context remains strict even for known event_id.
    with pytest.raises(ContractValidationError):
        await runtime.contract_core.dispatch(
            "deliver",
            {
                "event_id": "ev-single-1",
                "kind": "reply",
                "payload": {"msg": "hi"},
                "virtual_now": "2026-12-26T00:00:00Z",
            },
        )


@pytest.mark.anyio
async def test_relay_multiple_active_sessions_fail_closed_without_run_id(tmp_path: Path) -> None:
    runtime = create_operator_runtime(
        config=_make_offline_config(tmp_path, enable_relay=True),
        project_root=tmp_path,
        schema_spec=ContractSchemaSpec(contract_version="1.1.0"),
    )
    handler = build_relay_item_handler(
        runtime.contract_core,
        secret_provider=runtime.secret_provider,
        text_scrubber=runtime._internal_text_scrubber,
    )

    for sid in ("active-one", "active-two"):
        res = await handler(
            {
                "message_id": f"m-start-{sid}",
                "kind": "call",
                "tool": "start_session",
                "args": {"run_id": sid},
            }
        )
        assert res["output"]["accepted"] is True

    assert runtime.store.resolve_single_session_id() is None

    for tool_name, tool_args in (
        ("status", {}),
        ("deliver", {"event_id": "ev-ambig", "kind": "reply", "payload": {}, "virtual_now": "t"}),
        ("stop", {"reason": "halt", "stop_id": "st-ambig", "virtual_now": "t"}),
    ):
        res = await handler(
            {"message_id": f"m-ambig-{tool_name}", "kind": "call", "tool": tool_name, "args": tool_args}
        )
        assert res == {"error": {"code": "invalid_arguments"}}

    # Once active-two is stopped with explicit run_id, active-one is the sole active session.
    stopped_two = await handler(
        {
            "message_id": "m-stop-two",
            "run_id": "active-two",
            "kind": "call",
            "tool": "stop",
            "args": {"reason": "done", "stop_id": "stop-two", "virtual_now": "t"},
        }
    )
    assert stopped_two["output"]["stopped"] is True
    assert runtime.store.resolve_single_session_id() == "active-one"



