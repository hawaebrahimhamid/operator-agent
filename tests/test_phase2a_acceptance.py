"""Phase 2A Step 5 offline acceptance tests covering criteria A through G.

All external contract envelopes and World/Relay servers here use local offline
test-only fixtures. None represent verified official Sim Hours schemas or
live Market Week tool catalogs.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import hashlib
import hmac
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
    OPERATOR_CONTRACT_IDENTITY,
    OPERATOR_TOOLS,
    ContractConflictError,
    ContractError,
    ContractNotFoundError,
    ContractSchemaSpec,
    ContractValidationError,
    OperatorContractAdapter,
    OperatorContractCore,
)
from operator_agent.logging_setup import configure_logging
from operator_agent.relay import (
    MAX_RELAY_REPLY_BYTES,
    MAX_RELAY_WAIT_S,
    RelayClient,
    RelayConfig,
    RelayValidationError,
    RelayWorker,
)
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer
from operator_agent.webhook_auth import (
    WebhookSignatureError,
    verify_and_parse_json_webhook,
)
from operator_agent.world_mcp import (
    WorldMcpAuthError,
    WorldMcpClient,
    WorldMcpStoppedError,
    WorldMcpToolError,
)


def _make_webhook_signature(msg_id: str, ts: int, body: bytes, raw_secret: bytes) -> str:
    signed = f"{msg_id}.{ts}.".encode("utf-8") + body
    digest = hmac.new(raw_secret, signed, hashlib.sha256).digest()
    return "v1," + base64.b64encode(digest).decode("ascii")


class _OfflineWorldServer:
    """Offline ASGI Streamable HTTP server simulating arbitrary discovered World tools."""

    def __init__(self, *, expected_token: str = "world-tok-accept-1") -> None:
        self.expected_token = expected_token
        self.http_calls = 0
        self.write_calls: list[tuple[str, dict[str, Any]]] = []
        self.read_calls: list[tuple[str, dict[str, Any]]] = []
        self.queued_statuses: list[tuple[int, dict[str, str]]] = []

        async def handle(request: Request) -> Response:
            if request.method == "DELETE":
                return Response(status_code=204)
            self.http_calls += 1
            if self.queued_statuses:
                code, hdrs = self.queued_statuses.pop(0)
                return JSONResponse({"error": f"status {code}"}, status_code=code, headers=hdrs)
            if request.headers.get("authorization") != f"Bearer {self.expected_token}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)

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
                            "serverInfo": {"name": "offline-world", "version": "1.0.0"},
                        },
                    },
                    headers={"mcp-session-id": "accept-w1"},
                )
            if method == "notifications/initialized":
                return Response(status_code=202, headers={"mcp-session-id": "accept-w1"})
            if method == "tools/list":
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "discovered_lookup_tool",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"key": {"type": "string"}},
                                        "required": ["key"],
                                        "additionalProperties": False,
                                    },
                                },
                                {
                                    "name": "discovered_write_tool",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"action_id": {"type": "string"}},
                                        "required": ["action_id"],
                                        "additionalProperties": False,
                                    },
                                },
                            ]
                        },
                    },
                    headers={"mcp-session-id": "accept-w1"},
                )
            if method == "tools/call":
                tool_name = str(params.get("name", ""))
                args = dict(params.get("arguments") or {})
                if tool_name == "discovered_lookup_tool":
                    self.read_calls.append((tool_name, args))
                else:
                    self.write_calls.append((tool_name, args))
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [],
                            "structuredContent": {"ok": True, "tool": tool_name, "args": args},
                            "isError": False,
                        },
                    },
                    headers={"mcp-session-id": "accept-w1"},
                )
            return JSONResponse({"error": "not found"}, status_code=404)

        self.app = Starlette(routes=[Route("/world", handle, methods=["POST", "DELETE"])])

    def http_factory(self):
        transport = httpx2.ASGITransport(app=self.app)
        return lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0)


class _OfflineRelayServer:
    """Offline ASGI Streamable HTTP server simulating /api/mcp/relay."""

    def __init__(self, *, expected_key: str = "swrelay.v1.accept-key") -> None:
        self.expected_key = expected_key
        self.inbox: list[dict[str, Any]] = []
        self.queued_statuses: list[tuple[int, dict[str, str]]] = []
        self.next_reply_status = "accepted"
        self.acks: list[str] = []
        self.replies: list[dict[str, Any]] = []
        self.events_in_order: list[str] = []

        async def handle(request: Request) -> Response:
            if request.method == "DELETE":
                return Response(status_code=204)
            if self.queued_statuses:
                code, hdrs = self.queued_statuses.pop(0)
                return JSONResponse({"error": f"status {code}"}, status_code=code, headers=hdrs)
            if request.headers.get("authorization") != f"Bearer {self.expected_key}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)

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
                            "serverInfo": {"name": "offline-relay", "version": "1.0.0"},
                        },
                    },
                    headers={"mcp-session-id": "accept-r1"},
                )
            if method == "notifications/initialized":
                return Response(status_code=202, headers={"mcp-session-id": "accept-r1"})
            if method == "tools/call":
                tool_name = str(params.get("name", ""))
                args = dict(params.get("arguments") or {})
                self.events_in_order.append(tool_name)
                if tool_name == "endpoint_inbox_next":
                    item = self.inbox.pop(0) if self.inbox else None
                    return JSONResponse(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {"content": [], "structuredContent": {"item": item}, "isError": False},
                        },
                        headers={"mcp-session-id": "accept-r1"},
                    )
                if tool_name == "endpoint_inbox_ack":
                    self.acks.append(str(args["message_id"]))
                    return JSONResponse(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {"content": [], "structuredContent": {"acked": True}, "isError": False},
                        },
                        headers={"mcp-session-id": "accept-r1"},
                    )
                if tool_name == "endpoint_reply":
                    self.replies.append(args)
                    return JSONResponse(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [],
                                "structuredContent": {"status": self.next_reply_status},
                                "isError": False,
                            },
                        },
                        headers={"mcp-session-id": "accept-r1"},
                    )
            return JSONResponse({"error": "not found"}, status_code=404)

        self.app = Starlette(routes=[Route("/api/mcp/relay", handle, methods=["POST", "DELETE"])])

    def http_factory(self):
        transport = httpx2.ASGITransport(app=self.app)
        return lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0)


@pytest.mark.anyio
async def test_acceptance_a_five_tool_contract_flow_and_safe_errors(tmp_path: Path) -> None:
    """Criterion A: describe -> start_session -> deliver -> status -> stop & safe errors."""
    store = OperatorStore(tmp_path / "accept_a.db")
    registry = RuntimeStateRegistry()
    core = OperatorContractCore(store=store, runtime_registry=registry)

    desc = await core.dispatch("describe", {})
    assert desc["contract"] == "operator"
    assert desc["contract_version"] == "1"
    assert desc["name"] == "operator-agent"
    assert desc["version"] == "0.1.0"
    assert tuple(desc["tools"]) == OPERATOR_TOOLS

    with pytest.raises(ContractNotFoundError):
        await core.dispatch("status", {"session_id": "unknown-sess"})
    with pytest.raises(ContractValidationError):
        await core.dispatch("unsupported_tool", {})

    started = await core.dispatch(
        "start_session",
        {
            "session_id": "sess-a",
            "idempotency_key": "start-a",
            "world_mcp_url": "https://world.example.test/world",
            "world_bearer_token": "tok-a-secret",
        },
    )
    assert started["accepted"] is True
    assert started["status"] == "active"

    status_active = await core.dispatch("status", {"session_id": "sess-a"})
    assert status_active["status"] == "active"
    assert status_active["stopped"] is False
    assert status_active["inbox_event_count"] == 0

    delivered = await core.dispatch(
        "deliver",
        {"session_id": "sess-a", "event_id": "ev-a1", "event_type": "tick", "payload": {"n": 1}},
    )
    assert delivered["accepted"] is True
    assert delivered["status"] == "accepted"

    status_after_deliver = await core.dispatch("status", {"session_id": "sess-a"})
    assert status_after_deliver["inbox_event_count"] == 1

    stopped = await core.dispatch(
        "stop",
        {"session_id": "sess-a", "stop_id": "stop-a", "reason": "operator_end"},
    )
    assert stopped["stopped"] is True
    assert stopped["status"] == "stopped"

    status_stopped = await core.dispatch("status", {"session_id": "sess-a"})
    assert status_stopped["stopped"] is True
    assert status_stopped["stop_reason"] == "operator_end"
    assert "tok-a-secret" not in json.dumps(status_stopped)


@pytest.mark.anyio
async def test_acceptance_b_idempotency_and_conflict_rejection(tmp_path: Path) -> None:
    """Criterion B: idempotent start_session, deliver, stop and conflict rejection."""
    db_path = tmp_path / "accept_b.db"
    store = OperatorStore(db_path)
    registry = RuntimeStateRegistry()
    deliver_executions: list[str] = []

    async def on_deliver(req: Any, _res: dict[str, Any]) -> dict[str, Any]:
        deliver_executions.append(req.event_id)
        return {"ran": req.event_id}

    core = OperatorContractCore(store=store, runtime_registry=registry, on_deliver=on_deliver)

    start_args = {"session_id": "sess-b", "idempotency_key": "idem-start-b"}
    s1 = await core.dispatch("start_session", start_args)
    s2 = await core.dispatch("start_session", start_args)
    assert s1["replayed"] is False and s2["replayed"] is True
    assert s2["session_id"] == "sess-b"

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1

    with pytest.raises(ContractConflictError):
        await core.dispatch(
            "start_session",
            {"session_id": "sess-b", "idempotency_key": "idem-start-b", "metadata": {"extra": 1}},
        )

    ev_args = {"session_id": "sess-b", "event_id": "idem-ev-b", "event_type": "reply", "payload": {"x": 1}}
    d1 = await core.dispatch("deliver", ev_args)
    d2 = await core.dispatch("deliver", ev_args)
    assert d1["replayed"] is False and d2["replayed"] is True
    assert deliver_executions == ["idem-ev-b"]

    with pytest.raises(ContractConflictError):
        await core.dispatch(
            "deliver",
            {"session_id": "sess-b", "event_id": "idem-ev-b", "event_type": "reply", "payload": {"x": 2}},
        )

    st1 = await core.dispatch("stop", {"session_id": "sess-b", "stop_id": "idem-stop-b", "reason": "done"})
    st2 = await core.dispatch("stop", {"session_id": "sess-b", "stop_id": "idem-stop-b", "reason": "done"})
    assert st1["replayed"] is False and st2["replayed"] is True
    assert st2["stop_id"] == st1["stop_id"] and st2["stopped"] is True

    with pytest.raises(ContractConflictError):
        await core.dispatch(
            "stop",
            {"session_id": "sess-b", "stop_id": "idem-stop-b", "reason": "tampered"},
        )


@pytest.mark.anyio
async def test_acceptance_c_kill_switch_persists_across_reopen_and_state_recovery(
    tmp_path: Path,
) -> None:
    """Criterion C: stopped session blocks World writes across SQLite reopen & RAM recovery."""
    db_path = tmp_path / "accept_c.db"
    world_server = _OfflineWorldServer(expected_token="tok-kill-check")
    store1 = OperatorStore(db_path)
    reg1 = RuntimeStateRegistry()
    world1 = WorldMcpClient(store=store1, runtime_registry=reg1, http_client_factory=world_server.http_factory())
    core1 = OperatorContractCore(store=store1, runtime_registry=reg1, world_mcp=world1)

    await core1.dispatch(
        "start_session",
        {
            "session_id": "sess-c",
            "idempotency_key": "start-c",
            "world_mcp_url": "https://world.example.test/world",
            "world_bearer_token": "tok-kill-check",
        },
    )
    await world1.list_tools("sess-c")
    await world1.call_tool("sess-c", "discovered_write_tool", {"action_id": "act-before-stop"})
    assert world_server.write_calls == [("discovered_write_tool", {"action_id": "act-before-stop"})]

    await core1.dispatch("stop", {"session_id": "sess-c", "stop_id": "stop-c", "reason": "halt"})
    http_calls_at_stop = world_server.http_calls

    with pytest.raises(WorldMcpStoppedError):
        await world1.call_tool("sess-c", "discovered_write_tool", {"action_id": "act-after-stop"})
    assert world_server.http_calls == http_calls_at_stop

    # Reopen SQLite store in fresh process state, even with fresh credentials recovered into RAM.
    store2 = OperatorStore(db_path)
    reg2 = RuntimeStateRegistry()
    reg2.register(
        session_id="sess-c",
        world_mcp_url="https://world.example.test/world",
        world_bearer_token="tok-kill-check",
    )
    world2 = WorldMcpClient(store=store2, runtime_registry=reg2, http_client_factory=world_server.http_factory())

    with pytest.raises(WorldMcpStoppedError):
        await world2.call_tool("sess-c", "discovered_write_tool", {"action_id": "act-after-restart"})
    assert world_server.http_calls == http_calls_at_stop


@pytest.mark.anyio
async def test_acceptance_d_relay_durability_restart_outcomes_limits_and_rate_control(
    tmp_path: Path,
) -> None:
    """Criterion D: ack-after-durable-processing, restart reuse, outcomes, 25s/64KiB/rate limits."""
    db_path = tmp_path / "accept_d.db"
    relay_server = _OfflineRelayServer()
    cfg = RelayConfig(
        relay_url="https://relay.example.test/api/mcp/relay",
        relay_key="swrelay.v1.accept-key",
    )
    sleeps: list[float] = []
    clock = [10.0]

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        clock[0] += delay

    client = RelayClient(
        cfg,
        max_concurrency=1,
        min_request_interval_s=0.05,
        max_transient_retries=2,
        http_client_factory=relay_server.http_factory(),
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )

    # 25-second wait limit and 64 KiB output cap enforced.
    with pytest.raises(RelayValidationError):
        await client.endpoint_inbox_next(wait_s=MAX_RELAY_WAIT_S + 1)
    too_big = {"payload": "x" * MAX_RELAY_REPLY_BYTES}
    with pytest.raises(RelayValidationError):
        await client.endpoint_reply("msg-x", output=too_big)

    # Unpersisted failure must NEVER call endpoint_inbox_ack.
    store1 = OperatorStore(db_path)

    async def crash_handler(_item: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("crash prior to durable save")

    relay_server.inbox.append({"message_id": "msg-unacked", "kind": "call"})
    with pytest.raises(RuntimeError):
        await RelayWorker(client=client, store=store1, item_handler=crash_handler).process_once()
    assert relay_server.acks == []

    # Transient 429 rate-limit + all 4 reply outcomes + restart recovery.
    processed: list[str] = []

    async def ok_handler(item: dict[str, Any]) -> dict[str, Any]:
        processed.append(item["message_id"])
        return {"output": {"handled": item["message_id"]}}

    relay_server.queued_statuses.append((429, {"Retry-After": "0.1"}))
    for idx, expected_status in enumerate(("accepted", "duplicate", "expired", "unknown")):
        relay_server.next_reply_status = expected_status
        relay_server.inbox.append({"message_id": f"msg-out-{idx}", "kind": "call"})
        out = await RelayWorker(client=client, store=store1, item_handler=ok_handler).process_once()
        assert out is not None and out["reply_status"] == expected_status and out["acked"] is True
    assert any(d >= 0.1 - 1e-9 for d in sleeps)

    # Restart simulation for already durably committed message: handler NOT re-executed.
    store2 = OperatorStore(db_path)
    client2 = RelayClient(cfg, http_client_factory=relay_server.http_factory(), sleep_fn=fake_sleep)
    relay_server.next_reply_status = "duplicate"
    relay_server.inbox.append({"message_id": "msg-out-0", "kind": "call"})
    restarted_out = await RelayWorker(client=client2, store=store2, item_handler=ok_handler).process_once()
    assert restarted_out is not None and restarted_out["acked"] is True
    assert processed.count("msg-out-0") == 1


@pytest.mark.anyio
async def test_acceptance_e_webhook_security_and_zero_secret_leakage(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Criterion E: pre-parse verification, stale rejection, and zero secret leaks in DB/logs/traces."""
    raw_secret = b"0123456789abcdef0123456789abcdef"
    whsec = "whsec_" + base64.b64encode(raw_secret).decode("ascii")
    world_token = "tok-never-leak-anywhere-555"
    now_epoch = 1_766_500_000

    # Invalid signature must fail BEFORE JSON parsing (invalid JSON still raises WebhookSignatureError).
    bad_json = b"{broken-json"
    bad_sig = _make_webhook_signature("wh-bad", now_epoch, bad_json, b"wrongwrongwrongwrongwrongwrong!!")
    with pytest.raises(WebhookSignatureError):
        verify_and_parse_json_webhook(
            raw_body=bad_json,
            headers={"webhook-id": "wh-bad", "webhook-timestamp": str(now_epoch), "webhook-signature": bad_sig},
            secret=whsec,
            now_epoch=now_epoch,
        )

    # Stale timestamp (> 300s) rejected.
    valid_body = json.dumps(
        {
            "event_type": "prospect.reply",
            "note": f"Bearer {world_token}",
            "nested_secret": world_token,
        }
    ).encode("utf-8")
    stale_ts = now_epoch - 301
    stale_sig = _make_webhook_signature("wh-stale", stale_ts, valid_body, raw_secret)
    with pytest.raises(WebhookSignatureError):
        verify_and_parse_json_webhook(
            raw_body=valid_body,
            headers={"webhook-id": "wh-stale", "webhook-timestamp": str(stale_ts), "webhook-signature": stale_sig},
            secret=whsec,
            now_epoch=now_epoch,
        )

    # Valid signature passes and dispatches into OperatorContractCore cleanly without leaking secrets.
    log_file = tmp_path / "operator.log"
    configure_logging(level="INFO", log_file=log_file)
    db_path = tmp_path / "accept_e.db"
    trace_path = tmp_path / "trace_e.jsonl"
    store = OperatorStore(db_path)
    registry = RuntimeStateRegistry()
    tracer = JsonlTracer(trace_path)
    core = OperatorContractCore(store=store, runtime_registry=registry, tracer=tracer)

    with caplog.at_level(logging.INFO):
        await core.dispatch(
            "start_session",
            {
                "session_id": "sess-e",
                "idempotency_key": "start-e",
                "world_mcp_url": "https://world.example.test/world",
                "world_bearer_token": world_token,
                "webhook_secret": whsec,
            },
        )
        fresh_sig = _make_webhook_signature("wh-ok-1", now_epoch, valid_body, raw_secret)
        verified, parsed = verify_and_parse_json_webhook(
            raw_body=valid_body,
            headers={"webhook-id": "wh-ok-1", "webhook-timestamp": str(now_epoch), "webhook-signature": fresh_sig},
            secret=whsec,
            now_epoch=now_epoch,
        )
        assert verified.verified is True
        await core.dispatch(
            "deliver",
            {"session_id": "sess-e", "event_id": verified.webhook_id, "event_type": parsed["event_type"], "payload": parsed},
        )

    with sqlite3.connect(db_path) as conn:
        db_dump = "\n".join(conn.iterdump())
    trace_text = trace_path.read_text(encoding="utf-8")
    log_text = log_file.read_text(encoding="utf-8")
    assert whsec not in db_dump and whsec not in trace_text and whsec not in caplog.text and whsec not in log_text
    assert world_token not in db_dump and world_token not in trace_text and world_token not in log_text


@pytest.mark.anyio
async def test_acceptance_f_world_mcp_retry_policy_auth_and_pre_write_kill_switch(
    tmp_path: Path,
) -> None:
    """Criterion F: reads retry cleanly, writes NEVER auto-retry, 401/403 safe, pre-write kill switch."""
    db_path = tmp_path / "accept_f.db"
    server = _OfflineWorldServer(expected_token="tok-world-f")
    store = OperatorStore(db_path)
    store.create_session_idempotent("sess-f", idempotency_key="start-f", request_payload={"session_id": "sess-f"})
    registry = RuntimeStateRegistry()
    registry.register(
        session_id="sess-f",
        world_mcp_url="https://world.example.test/world",
        world_bearer_token="tok-world-f",
    )
    sleeps: list[float] = []

    async def fake_sleep(d: float) -> None:
        sleeps.append(d)

    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        http_client_factory=server.http_factory(),
        sleep_fn=fake_sleep,
        max_transient_retries=2,
    )

    # list_tools retries transiently once and succeeds.
    server.queued_statuses.append((503, {"Retry-After": "0.02"}))
    tools = await client.list_tools("sess-f")
    assert len(tools) == 2
    assert len(sleeps) == 1

    # Explicit read_only=True retries transiently and succeeds.
    sleeps.clear()
    server.queued_statuses.append((503, {}))
    read_out = await client.call_tool("sess-f", "discovered_lookup_tool", {"key": "k1"}, read_only=True)
    assert read_out["data"]["ok"] is True
    assert len(sleeps) == 1

    # Non-idempotent write NEVER retries on 503 (executes 1 attempt and raises).
    sleeps.clear()
    server.queued_statuses.append((503, {}))
    attempts_before = server.http_calls
    with pytest.raises(WorldMcpToolError):
        await client.call_tool("sess-f", "discovered_write_tool", {"action_id": "w1"})
    assert sleeps == []
    assert server.http_calls == attempts_before + 1

    # Auth 401 fails without retry and hides token.
    bad_reg = RuntimeStateRegistry()
    bad_reg.register(session_id="sess-f", world_mcp_url="https://world.example.test/world", world_bearer_token="bad-tok-secret")
    bad_client = WorldMcpClient(store=store, runtime_registry=bad_reg, http_client_factory=server.http_factory(), sleep_fn=fake_sleep)
    with pytest.raises(WorldMcpAuthError) as auth_err:
        await bad_client.list_tools("sess-f")
    assert auth_err.value.status_code == 401
    assert "bad-tok-secret" not in str(auth_err.value)

    # Immediate pre-write kill switch inside session blocks write before active call_tool.
    class _SpySession:
        def __init__(self) -> None:
            self.call_count = 0

        async def initialize(self) -> None:
            return None

        async def call_tool(self, _name: str, _args: dict[str, Any]) -> Any:
            self.call_count += 1
            return {"content": [], "structuredContent": {"ok": True}, "isError": False}

    spy = _SpySession()

    @asynccontextmanager
    async def stopping_during_open(_url: str, _tok: str):
        # Simulate stop occurring right before active_session.call_tool fires.
        store.stop_session_idempotent("sess-f", stop_id="stop-race", reason="race_stop")
        yield spy

    race_client = WorldMcpClient(store=store, runtime_registry=registry, session_factory=stopping_during_open)
    race_client._catalogs["sess-f"] = client.get_catalog("sess-f") or {}
    with pytest.raises(WorldMcpStoppedError):
        await race_client.call_tool("sess-f", "discovered_write_tool", {"action_id": "race-1"})
    assert spy.call_count == 0


@pytest.mark.anyio
async def test_acceptance_g_provisional_contract_boundary_no_invented_schemas(
    tmp_path: Path,
) -> None:
    """Criterion G: operator@1.0.0 stays explicitly provisional with zero invented official schemas."""
    spec = ContractSchemaSpec()
    assert spec.schema_status == "provisional"
    assert spec.tool_input_schemas is None
    assert spec.tool_output_schemas is None
    assert spec.verified_describe_extensions is None
    assert "provisional" in spec.notes.lower()

    adapter = OperatorContractAdapter(spec)
    core = OperatorContractCore(
        store=OperatorStore(tmp_path / "accept_g.db"),
        runtime_registry=RuntimeStateRegistry(),
        adapter=adapter,
    )
    desc = await core.dispatch("describe", {})
    assert desc["contract"] == "operator"
    assert desc["contract_version"] == "1"
    assert desc["schema_status"] == "provisional"
    assert "provisional" in str(desc["notes"]).lower()

    # Must NOT invent unverified Sim Hours contract fields.
    for unverified_key in ("health", "health.expect", "idempotent_on", "timeout_ms", "inputSchema", "outputSchema"):
        assert unverified_key not in desc

    # Provisional field aliasing is explicitly surfaced on parsed requests, not disguised.
    parsed_start = adapter.parse_start_session({"run_id": "run-alias-1"})
    assert "session_id<-run_id" in parsed_start.provisional_fields
    assert "idempotency_key<-run_id" in parsed_start.provisional_fields
