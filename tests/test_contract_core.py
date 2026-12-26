"""Offline tests for OperatorContractCore and ContractSchemaSpec/Adapter boundary.

NOTE: All payload shapes used in these tests are test-only provisional fixtures,
NOT verified official Sim Hours operator@1.0.0 JSON schemas.
"""

from __future__ import annotations

import json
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
    OPERATOR_CONTRACT_IDENTITY,
    OPERATOR_TOOLS,
    ContractConflictError,
    ContractNotFoundError,
    ContractSchemaError,
    ContractSchemaSpec,
    ContractValidationError,
    OperatorContractAdapter,
    OperatorContractCore,
)
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer
from operator_agent.world_mcp import WorldMcpClient, WorldMcpStoppedError


class _FakeWorldMcp:
    """Minimal fake Streamable HTTP World MCP server for end-to-end stop verification."""

    def __init__(self) -> None:
        self.http_calls = 0
        self.writes: list[tuple[str, dict[str, Any]]] = []

        async def handle(request: Request) -> Response:
            if request.method == "DELETE":
                return Response(status_code=204)
            self.http_calls += 1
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
                            "serverInfo": {"name": "test-world", "version": "1.0.0"},
                        },
                    },
                    headers={"mcp-session-id": "w-1"},
                )
            if method == "notifications/initialized":
                return Response(status_code=202, headers={"mcp-session-id": "w-1"})
            if method == "tools/list":
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "test_only_action",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"event_id": {"type": "string"}},
                                        "required": ["event_id"],
                                    },
                                }
                            ]
                        },
                    },
                    headers={"mcp-session-id": "w-1"},
                )
            if method == "tools/call":
                self.writes.append((str(params.get("name")), dict(params.get("arguments") or {})))
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [], "structuredContent": {"done": True}, "isError": False},
                    },
                    headers={"mcp-session-id": "w-1"},
                )
            return JSONResponse({"error": "not found"}, status_code=404)

        self.app = Starlette(routes=[Route("/world", handle, methods=["POST", "DELETE"])])

    def http_factory(self):
        transport = httpx2.ASGITransport(app=self.app)
        return lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0)


@pytest.mark.anyio
async def test_describe_identity_and_unknown_tool_rejection(tmp_path: Path) -> None:
    store = OperatorStore(tmp_path / "op.db")
    registry = RuntimeStateRegistry()
    core = OperatorContractCore(store=store, runtime_registry=registry)

    desc = await core.dispatch("describe", {})
    assert desc["contract"] == "operator"
    assert desc["contract_version"] == "1"
    assert desc["name"] == "operator-agent"
    assert desc["version"] == "0.1.0"
    assert tuple(desc["tools"]) == OPERATOR_TOOLS
    assert desc["schema_status"] == "provisional"
    assert "health.expect" not in desc
    assert "idempotent_on" not in desc

    with pytest.raises(ContractValidationError):
        await core.dispatch("nonexistent_tool", {})


@pytest.mark.anyio
async def test_adapter_enforces_configured_test_only_schema_spec(tmp_path: Path) -> None:
    # Test-only schema spec (NOT an official Sim Hours schema).
    spec = ContractSchemaSpec(
        schema_status="provisional",
        tool_input_schemas={
            "status": {
                "type": "object",
                "properties": {"session_id": {"type": "string", "minLength": 3}},
                "required": ["session_id"],
                "additionalProperties": False,
            }
        },
    )
    adapter = OperatorContractAdapter(spec)
    core = OperatorContractCore(
        store=OperatorStore(tmp_path / "op.db"),
        runtime_registry=RuntimeStateRegistry(),
        adapter=adapter,
    )

    with pytest.raises(ContractSchemaError):
        await core.dispatch("status", {"session_id": "x"})
    with pytest.raises(ContractSchemaError):
        await core.dispatch("status", {"session_id": "abc", "unexpected": True})


@pytest.mark.anyio
async def test_start_session_idempotency_conflict_and_no_db_secrets(tmp_path: Path) -> None:
    db_path = tmp_path / "op.db"
    trace_path = tmp_path / "trace.jsonl"
    store = OperatorStore(db_path)
    registry = RuntimeStateRegistry()
    tracer = JsonlTracer(trace_path)
    core = OperatorContractCore(store=store, runtime_registry=registry, tracer=tracer)

    # Test-only start_session input shape.
    start_args = {
        "session_id": "sess-100",
        "idempotency_key": "idem-start-100",
        "world_mcp_url": "https://world.example.test/world",
        "world_bearer_token": "tok-super-secret-abc",
        "webhook_secret": "whsec_super_secret_def",
        "product_id": "verified-delivery-harness",
    }
    first = await core.dispatch("start_session", start_args)
    assert first["accepted"] is True
    assert first["session_id"] == "sess-100"
    assert first["replayed"] is False

    # Identical retry returns preserved original response cleanly.
    replay = await core.dispatch("start_session", start_args)
    assert replay["accepted"] is True
    assert replay["session_id"] == "sess-100"
    assert replay["replayed"] is True

    # Conflicting payload under same idempotency_key or session_id raises ContractConflictError.
    with pytest.raises(ContractConflictError):
        await core.dispatch(
            "start_session",
            {
                "session_id": "sess-100",
                "idempotency_key": "idem-start-100",
                "world_mcp_url": "https://other.example.test/world",
                "world_bearer_token": "tok-super-secret-abc",
            },
        )

    # Secrets remain in RAM only, never persisted in SQLite or JSONL traces.
    with sqlite3.connect(db_path) as conn:
        dump = "\n".join(conn.iterdump())
    assert "tok-super-secret-abc" not in dump
    assert "whsec_super_secret_def" not in dump
    assert "tok-super-secret-abc" not in trace_path.read_text(encoding="utf-8")
    assert "whsec_super_secret_def" not in trace_path.read_text(encoding="utf-8")

    # Status output omits all secrets.
    status_out = await core.dispatch("status", {"session_id": "sess-100"})
    serialized_status = json.dumps(status_out)
    assert status_out["status"] == "active"
    assert "tok-super-secret-abc" not in serialized_status
    assert "whsec_super_secret_def" not in serialized_status


@pytest.mark.anyio
async def test_deliver_idempotency_conflict_and_once_only_hook(tmp_path: Path) -> None:
    store = OperatorStore(tmp_path / "op.db")
    registry = RuntimeStateRegistry()
    hook_calls: list[str] = []

    async def on_deliver(req: Any, _res: dict[str, Any]) -> dict[str, Any]:
        hook_calls.append(req.event_id)
        return {"processed": req.event_id}

    core = OperatorContractCore(store=store, runtime_registry=registry, on_deliver=on_deliver)

    with pytest.raises(ContractNotFoundError):
        await core.dispatch("deliver", {"session_id": "missing", "event_id": "ev-1"})

    await core.dispatch("start_session", {"session_id": "sess-200", "idempotency_key": "start-200"})

    ev_payload = {
        "session_id": "sess-200",
        "event_id": "ev-1",
        "event_type": "prospect.reply",
        "payload": {"prospect": "maya-chen", "body": "no thanks"},
    }
    res1 = await core.dispatch("deliver", ev_payload)
    assert res1["accepted"] is True
    assert res1["replayed"] is False
    assert hook_calls == ["ev-1"]

    res2 = await core.dispatch("deliver", ev_payload)
    assert res2["accepted"] is True
    assert res2["replayed"] is True
    assert hook_calls == ["ev-1"]  # Hook NOT re-invoked on duplicate replay.

    with pytest.raises(ContractConflictError):
        await core.dispatch(
            "deliver",
            {
                "session_id": "sess-200",
                "event_id": "ev-1",
                "event_type": "prospect.reply",
                "payload": {"prospect": "maya-chen", "body": "different"},
            },
        )


@pytest.mark.anyio
async def test_durable_stop_blocks_world_writes_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "op.db"
    fake_world = _FakeWorldMcp()
    store1 = OperatorStore(db_path)
    reg1 = RuntimeStateRegistry()
    world1 = WorldMcpClient(
        store=store1,
        runtime_registry=reg1,
        http_client_factory=fake_world.http_factory(),
    )

    async def on_deliver(req: Any, _res: dict[str, Any]) -> dict[str, Any]:
        return await world1.call_tool(req.session_id, "test_only_action", {"event_id": req.event_id})

    core1 = OperatorContractCore(
        store=store1,
        runtime_registry=reg1,
        world_mcp=world1,
        on_deliver=on_deliver,
    )

    await core1.dispatch(
        "start_session",
        {
            "session_id": "sess-stop",
            "idempotency_key": "start-stop",
            "world_mcp_url": "https://world.example.test/world",
            "world_bearer_token": "tok-stop-test",
        },
    )
    await world1.list_tools("sess-stop")

    # Active deliver invokes World MCP write cleanly.
    await core1.dispatch(
        "deliver",
        {"session_id": "sess-stop", "event_id": "ev-active", "event_type": "tick"},
    )
    assert fake_world.writes == [("test_only_action", {"event_id": "ev-active"})]

    # Stop session and verify idempotency + conflict detection.
    stop1 = await core1.dispatch(
        "stop",
        {"session_id": "sess-stop", "stop_id": "stop-1", "reason": "owner_halt"},
    )
    assert stop1["stopped"] is True
    assert stop1["replayed"] is False

    stop_replay = await core1.dispatch(
        "stop",
        {"session_id": "sess-stop", "stop_id": "stop-1", "reason": "owner_halt"},
    )
    assert stop_replay["stopped"] is True
    assert stop_replay["replayed"] is True

    with pytest.raises(ContractConflictError):
        await core1.dispatch(
            "stop",
            {"session_id": "sess-stop", "stop_id": "stop-1", "reason": "different_reason"},
        )

    # Deliver after stop rejects without calling World MCP.
    http_before = fake_world.http_calls
    post_stop_deliver = await core1.dispatch(
        "deliver",
        {"session_id": "sess-stop", "event_id": "ev-after-stop", "event_type": "tick"},
    )
    assert post_stop_deliver["accepted"] is False
    assert post_stop_deliver["status"] == "ignored"
    assert fake_world.http_calls == http_before

    # Simulate restart: fresh SQLite store, fresh RAM registry, fresh WorldMcpClient & Core.
    store2 = OperatorStore(db_path)
    reg2 = RuntimeStateRegistry()
    world2 = WorldMcpClient(
        store=store2,
        runtime_registry=reg2,
        http_client_factory=fake_world.http_factory(),
    )
    core2 = OperatorContractCore(store=store2, runtime_registry=reg2, world_mcp=world2)
    status2 = await core2.dispatch("status", {"session_id": "sess-stop"})
    assert status2["stopped"] is True

    with pytest.raises(WorldMcpStoppedError):
        await world2.call_tool("sess-stop", "test_only_action", {"event_id": "ev-restart"})
    assert fake_world.http_calls == http_before


@pytest.mark.anyio
async def test_deliver_stop_race_returns_rejected_and_preserves_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "deliver_stop_race.db"
    fake_world = _FakeWorldMcp()
    store = OperatorStore(db_path)
    registry = RuntimeStateRegistry()
    world = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        http_client_factory=fake_world.http_factory(),
    )
    hook_calls: list[str] = []

    async def on_deliver(req: Any, _res: dict[str, Any]) -> dict[str, Any]:
        hook_calls.append(req.event_id)
        return await world.call_tool(req.session_id, "test_only_action", {"event_id": req.event_id})

    core = OperatorContractCore(
        store=store,
        runtime_registry=registry,
        world_mcp=world,
        on_deliver=on_deliver,
    )
    await core.dispatch(
        "start_session",
        {
            "session_id": "sess-race",
            "idempotency_key": "start-race",
            "world_mcp_url": "https://world.example.test/world",
            "world_bearer_token": "tok-race-1",
        },
    )
    await world.list_tools("sess-race")

    # Pre-stop event stays replayable as originally accepted even after later Stop.
    pre_stop_req = {
        "session_id": "sess-race",
        "event_id": "ev-before-stop",
        "event_type": "tick",
        "payload": {"step": 1},
    }
    pre_res = await core.dispatch("deliver", pre_stop_req)
    assert pre_res["accepted"] is True
    assert hook_calls == ["ev-before-stop"]

    # Simulate Stop committing right after deliver's initial pre-check and before SQLite write.
    orig_record = store.record_event_idempotent
    stop_triggered = False

    def racing_record_event(*args: Any, **kwargs: Any) -> tuple[bool, dict[str, Any]]:
        nonlocal stop_triggered
        if not stop_triggered:
            stop_triggered = True
            store.stop_session_idempotent("sess-race", stop_id="stop-race-commit", reason="race")
            registry.mark_stopped("sess-race")
        return orig_record(*args, **kwargs)

    monkeypatch.setattr(store, "record_event_idempotent", racing_record_event)

    race_req = {
        "session_id": "sess-race",
        "event_id": "ev-during-stop-race",
        "event_type": "tick",
        "payload": {"step": 2},
    }
    race_res = await core.dispatch("deliver", race_req)
    assert stop_triggered is True
    assert race_res["accepted"] is False
    assert race_res["status"] == "ignored"
    assert race_res["replayed"] is False
    assert hook_calls == ["ev-before-stop"]
    assert len(fake_world.writes) == 1

    ev_row = store.get_inbox_event("ev-during-stop-race")
    assert ev_row is not None and ev_row["status"] == "rejected"

    # Replaying the raced deliver returns cached ignored response cleanly.
    race_replay = await core.dispatch("deliver", race_req)
    assert race_replay["accepted"] is False
    assert race_replay["status"] == "ignored"
    assert race_replay["replayed"] is True

    # Replaying the earlier pre-stop deliver preserves its original accepted response without firing hook.
    pre_replay = await core.dispatch("deliver", pre_stop_req)
    assert pre_replay["accepted"] is True
    assert pre_replay["status"] == "accepted"
    assert pre_replay["replayed"] is True
    assert hook_calls == ["ev-before-stop"]
    assert len(fake_world.writes) == 1
