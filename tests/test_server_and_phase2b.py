"""Tests for Phase 2B ASGI Streamable HTTP server wrapper, RelayWorker.run(), and secret wiring.

All external payloads and simulated MCP servers use explicitly test-only provisional
fixtures. Official Sim Hours schemas are NOT claimed or invented.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
from pathlib import Path
import sqlite3
from typing import Any

import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from operator_agent.config import OperatorConfig
from operator_agent.contract_core import OPERATOR_CONTRACT_IDENTITY, OPERATOR_TOOLS
from operator_agent.relay import (
    RelayAuthError,
    RelayClient,
    RelayConfig,
    RelayToolError,
    RelayWorker,
)
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.server import build_relay_item_handler, create_app, create_operator_runtime
from operator_agent.store import OperatorStore
from operator_agent.world_mcp import WorldMcpAuthError, WorldMcpClient, WorldMcpToolError

TEST_RAW_WHSEC = b"0123456789abcdef0123456789abcdef"
TEST_WHSEC = "whsec_" + base64.b64encode(TEST_RAW_WHSEC).decode("ascii")
NOW_EPOCH = 1_766_500_000


def _sign_webhook(msg_id: str, ts: int | str, raw_body: bytes, raw_secret: bytes = TEST_RAW_WHSEC) -> str:
    signed = f"{msg_id}.{ts}.".encode("utf-8") + raw_body
    digest = hmac.new(raw_secret, signed, hashlib.sha256).digest()
    return "v1," + base64.b64encode(digest).decode("ascii")


def _make_test_config(tmp_path: Path) -> OperatorConfig:
    return OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="test-model",
        daily_budget_usd=5.00,
        week2_harness_path=tmp_path / "unused-week2",
        relay_url="https://relay.example.test/api/mcp/relay",
    )


@pytest.mark.anyio
async def test_asgi_mcp_server_five_tools_auth_startup_and_shutdown(tmp_path: Path) -> None:
    runtime = create_operator_runtime(config=_make_test_config(tmp_path))
    lifecycle_events: list[str] = []

    async def on_start(_rt: Any) -> None:
        lifecycle_events.append("started")

    async def on_stop(_rt: Any) -> None:
        lifecycle_events.append("stopped")

    app = create_app(
        runtime,
        operator_bearer_token="op-server-bearer-secret",
        on_startup=on_start,
        on_shutdown=on_stop,
    )
    transport = httpx2.ASGITransport(app=app)

    async with app.router.lifespan_context(app):
        assert lifecycle_events == ["started"]

        async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as http:
            # /health exposes verified identity & tools without fabricated expectations.
            health = await http.get("/health")
            assert health.status_code == 200
            h_json = health.json()
            assert h_json["ok"] is True
            assert h_json["contract"] == OPERATOR_CONTRACT_IDENTITY
            assert h_json["schema_status"] == "provisional"
            assert tuple(h_json["tools"]) == OPERATOR_TOOLS

            # Unauthenticated /mcp rejected with 401 and no token leakage.
            unauth = await http.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert unauth.status_code == 401
            assert "op-server-bearer-secret" not in unauth.text

        # Real Streamable HTTP MCP client end-to-end against /mcp.
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            headers={"Authorization": "Bearer op-server-bearer-secret"},
            timeout=5.0,
        ) as mcp_http:
            async with streamable_http_client("http://testserver/mcp", http_client=mcp_http) as (
                read_stream,
                write_stream,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    assert tuple(t.name for t in listed.tools) == OPERATOR_TOOLS

                    desc_res = await session.call_tool("describe", {})
                    assert desc_res.is_error is False
                    assert desc_res.structured_content is not None
                    assert desc_res.structured_content["contract"] == OPERATOR_CONTRACT_IDENTITY
                    assert desc_res.structured_content["schema_status"] == "provisional"

                    # Start session with opaque token; ensure token never leaks in MCP result/traces/DB.
                    start_res = await session.call_tool(
                        "start_session",
                        {
                            "session_id": "mcp-sess-1",
                            "idempotency_key": "idem-mcp-1",
                            "world_mcp_url": "https://world.example.test/mcp",
                            "world_bearer_token": "opaque-mcp-world-token-123",
                            "webhook_secret": TEST_WHSEC,
                        },
                    )
                    assert start_res.is_error is False
                    assert "opaque-mcp-world-token-123" not in json.dumps(start_res.structured_content)

                    # deliver enqueues durably with status='pending' without synchronous World writes.
                    deliv_res = await session.call_tool(
                        "deliver",
                        {
                            "session_id": "mcp-sess-1",
                            "event_id": "ev-mcp-1",
                            "event_type": "prospect.reply",
                            "payload": {"note": "echo opaque-mcp-world-token-123", "text": "hello"},
                        },
                    )
                    assert deliv_res.is_error is False
                    assert deliv_res.structured_content is not None
                    assert deliv_res.structured_content["accepted"] is True

                    inbox = runtime.store.list_inbox_events("mcp-sess-1")
                    assert len(inbox) == 1
                    assert inbox[0]["status"] == "pending"
                    assert inbox[0]["payload"]["text"] == "hello"
                    assert inbox[0]["payload"]["note"] == "echo [REDACTED]"

                    status_res = await session.call_tool("status", {"session_id": "mcp-sess-1"})
                    assert status_res.is_error is False
                    assert status_res.structured_content is not None
                    assert status_res.structured_content["status"] == "active"

                    stop_res = await session.call_tool(
                        "stop",
                        {"session_id": "mcp-sess-1", "stop_id": "stop-mcp-1", "reason": "done"},
                    )
                    assert stop_res.is_error is False
                    assert stop_res.structured_content is not None
                    assert stop_res.structured_content["stopped"] is True

                    # Unknown 6th tool fails safely with isError=True.
                    bad_tool = await session.call_tool("invented_sixth_tool", {})
                    assert bad_tool.is_error is True

    assert lifecycle_events == ["started", "stopped"]

    # Confirm zero opaque/webhook/server secrets across SQLite, JSONL traces, and logs.
    db_dump = "\n".join(sqlite3.connect(tmp_path / "data" / "operator.sqlite3").iterdump())
    trace_text = (tmp_path / "traces" / "operator.jsonl").read_text(encoding="utf-8")
    log_text = (tmp_path / "logs" / "operator.jsonl").read_text(encoding="utf-8")
    for secret in ("opaque-mcp-world-token-123", TEST_WHSEC, "op-server-bearer-secret"):
        assert secret not in db_dump
        assert secret not in trace_text
        assert secret not in log_text


@pytest.mark.anyio
async def test_webhook_http_route_verifies_before_json_and_handles_errors(tmp_path: Path) -> None:
    now = [float(NOW_EPOCH)]
    runtime = create_operator_runtime(config=_make_test_config(tmp_path))
    opaque_world = "opaque-webhook-world-tok-456"
    await runtime.contract_core.dispatch(
        "start_session",
        {
            "session_id": "wh-sess-1",
            "idempotency_key": "start-wh-1",
            "world_mcp_url": "https://world.example.test/mcp",
            "world_bearer_token": opaque_world,
            "webhook_secret": TEST_WHSEC,
        },
    )

    app = create_app(runtime, now_epoch_provider=lambda: now[0])
    transport = httpx2.ASGITransport(app=app)

    async with app.router.lifespan_context(app):
        async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as http:
            # 1. Invalid signature on malformed JSON MUST return 401 (signature checked BEFORE JSON parse!).
            malformed = b"{not-valid-json"
            bad_sig = _sign_webhook("wh-bad-1", NOW_EPOCH, malformed, raw_secret=b"wrongwrongwrongwrongwrongwrong!!")
            r_bad_sig = await http.post(
                "/webhooks/wh-sess-1",
                content=malformed,
                headers={
                    "webhook-id": "wh-bad-1",
                    "webhook-timestamp": str(NOW_EPOCH),
                    "webhook-signature": bad_sig,
                },
            )
            assert r_bad_sig.status_code == 401
            assert TEST_WHSEC not in r_bad_sig.text

            # 2. Valid signature on malformed JSON returns 400 (signature passed, JSON rejected safely).
            good_sig_bad_json = _sign_webhook("wh-bad-json", NOW_EPOCH, malformed)
            r_bad_json = await http.post(
                "/webhooks/wh-sess-1",
                content=malformed,
                headers={
                    "webhook-id": "wh-bad-json",
                    "webhook-timestamp": str(NOW_EPOCH),
                    "webhook-signature": good_sig_bad_json,
                },
            )
            assert r_bad_json.status_code == 400

            # 3. Expired timestamp (> 300s old) rejected with 401.
            valid_body = json.dumps(
                {"event_type": "prospect.reply", "note": f"quoted {opaque_world}"}
            ).encode("utf-8")
            stale_ts = NOW_EPOCH - 301
            stale_sig = _sign_webhook("wh-stale", stale_ts, valid_body)
            r_stale = await http.post(
                "/webhooks/wh-sess-1",
                content=valid_body,
                headers={
                    "webhook-id": "wh-stale",
                    "webhook-timestamp": str(stale_ts),
                    "webhook-signature": stale_sig,
                },
            )
            assert r_stale.status_code == 401

            # 4. Unknown session without configured RAM secret fails closed with 401.
            r_unknown = await http.post(
                "/webhooks/no-such-session",
                content=valid_body,
                headers={
                    "webhook-id": "wh-unk",
                    "webhook-timestamp": str(NOW_EPOCH),
                    "webhook-signature": _sign_webhook("wh-unk", NOW_EPOCH, valid_body),
                },
            )
            assert r_unknown.status_code == 401

            # 5. Valid webhook accepted -> durably queued as pending and opaque secret scrubbed.
            fresh_sig = _sign_webhook("wh-ok-1", NOW_EPOCH, valid_body)
            ok_headers = {
                "webhook-id": "wh-ok-1",
                "webhook-timestamp": str(NOW_EPOCH),
                "webhook-signature": fresh_sig,
            }
            r_ok = await http.post("/webhooks/wh-sess-1", content=valid_body, headers=ok_headers)
            assert r_ok.status_code == 200
            assert r_ok.json()["accepted"] is True
            assert r_ok.json()["replayed"] is False

            # Replay same webhook -> 200 replayed=True.
            r_replay = await http.post("/webhooks/wh-sess-1", content=valid_body, headers=ok_headers)
            assert r_replay.status_code == 200
            assert r_replay.json()["replayed"] is True

            # Reused webhook-id with conflicting payload -> 409 Conflict.
            conflict_body = json.dumps({"event_type": "prospect.reply", "note": "tampered"}).encode("utf-8")
            r_conflict = await http.post(
                "/webhooks/wh-sess-1",
                content=conflict_body,
                headers={
                    "webhook-id": "wh-ok-1",
                    "webhook-timestamp": str(NOW_EPOCH),
                    "webhook-signature": _sign_webhook("wh-ok-1", NOW_EPOCH, conflict_body),
                },
            )
            assert r_conflict.status_code == 409

    db_dump = "\n".join(sqlite3.connect(tmp_path / "data" / "operator.sqlite3").iterdump())
    assert opaque_world not in db_dump
    assert TEST_WHSEC not in db_dump


@pytest.mark.anyio
async def test_relay_worker_run_polling_backoff_and_graceful_cancellation(tmp_path: Path) -> None:
    db_path = tmp_path / "relay_life.db"
    store = OperatorStore(db_path)

    inbox: list[dict[str, Any]] = [
        {"message_id": "m-1", "kind": "call", "tool": "describe", "arguments": {}},
    ]
    acks: list[str] = []
    replies: list[dict[str, Any]] = []
    poll_count = 0
    transient_failures_left = 2

    async def handle_relay(request: Request) -> Response:
        nonlocal poll_count, transient_failures_left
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
                        "serverInfo": {"name": "relay-life", "version": "1"},
                    },
                },
                headers={"mcp-session-id": "r-life"},
            )
        if method == "notifications/initialized":
            return Response(status_code=202, headers={"mcp-session-id": "r-life"})
        if method == "tools/call":
            name = params.get("name")
            args = dict(params.get("arguments") or {})
            if name == "endpoint_inbox_next":
                poll_count += 1
                if transient_failures_left > 0:
                    transient_failures_left -= 1
                    return JSONResponse({"error": "temporary"}, status_code=503, headers={"Retry-After": "0.02"})
                item = inbox.pop(0) if inbox else None
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"content": [], "structuredContent": {"item": item}, "isError": False}},
                    headers={"mcp-session-id": "r-life"},
                )
            if name == "endpoint_inbox_ack":
                acks.append(str(args["message_id"]))
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"content": [], "structuredContent": {"acked": True}, "isError": False}},
                    headers={"mcp-session-id": "r-life"},
                )
            if name == "endpoint_reply":
                replies.append(args)
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"content": [], "structuredContent": {"status": "accepted"}, "isError": False}},
                    headers={"mcp-session-id": "r-life"},
                )
        return JSONResponse({"error": "not found"}, status_code=404)

    app = Starlette(routes=[Route("/api/mcp/relay", handle_relay, methods=["POST", "DELETE"])])
    transport = httpx2.ASGITransport(app=app)
    sleeps: list[float] = []

    async def fake_sleep(d: float) -> None:
        sleeps.append(d)

    client = RelayClient(
        RelayConfig(relay_url="https://relay.example.test/api/mcp/relay", relay_key="swrelay.v1.life-secret"),
        max_transient_retries=0,  # Force RelayWorker.run() reconnect/backoff loop to handle transient 503s.
        http_client_factory=lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0),
        sleep_fn=fake_sleep,
    )
    runtime = create_operator_runtime(config=_make_test_config(tmp_path))
    worker = RelayWorker(
        client=client,
        store=runtime.store,
        item_handler=build_relay_item_handler(runtime.contract_core),
        tracer=runtime.tracer,
        secret_provider=runtime.secret_provider,
    )

    stats = await worker.run(max_iterations=2, max_consecutive_errors=3, reconnect_delay_s=0.05)
    assert stats == {"iterations": 2, "handled": 1, "skipped_unacked": 0}
    assert acks == ["m-1"]
    assert len(replies) == 1 and replies[0]["output"]["contract"] == OPERATOR_CONTRACT_IDENTITY
    assert len(sleeps) >= 2

    # In-flight interruption before durable completion leaves item UNACKED and releases in_flight slot.
    in_flight_started = asyncio.Event()
    stop_event = asyncio.Event()
    handler_attempts = 0

    async def slow_interruptible_handler(_item: dict[str, Any]) -> dict[str, Any]:
        nonlocal handler_attempts
        handler_attempts += 1
        in_flight_started.set()
        await asyncio.sleep(5.0)
        return {"output": {"ok": True}}

    inbox.append({"message_id": "m-inflight-cancel", "kind": "call"})
    acks.clear()
    cancel_worker = RelayWorker(client=client, store=runtime.store, item_handler=slow_interruptible_handler)
    task = asyncio.create_task(cancel_worker.run(stop_event=stop_event))
    await asyncio.wait_for(in_flight_started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert acks == []
    assert handler_attempts == 1
    # In-flight record was released so a retry can re-claim it cleanly.
    claim_status, _ = runtime.store.claim_idempotency(
        "relay_inbox",
        "m-inflight-cancel",
        {"message_id": "m-inflight-cancel", "kind": "call"},
    )
    assert claim_status == "claimed"

    # Auth failure in run() fails fast without looping forever.
    bad_client = RelayClient(
        RelayConfig(relay_url="https://relay.example.test/api/mcp/relay", relay_key="swrelay.v1.bad-secret"),
        session_factory=_raising_auth_session_factory("swrelay.v1.bad-secret"),
        sleep_fn=fake_sleep,
    )
    auth_worker = RelayWorker(client=bad_client, store=store, item_handler=slow_interruptible_handler)
    with pytest.raises(RelayAuthError) as auth_exc:
        await auth_worker.run(max_iterations=5)
    assert "swrelay.v1.bad-secret" not in str(auth_exc.value)


def _raising_auth_session_factory(secret: str):
    @asynccontextmanager
    async def _factory(_url: str, _key: str):
        raise RelayAuthError(f"HTTP 401 unauthorized {secret}", status_code=401)
        yield  # pragma: no cover

    return _factory


@pytest.mark.anyio
async def test_world_mcp_token_expiry_and_cross_session_redaction(tmp_path: Path) -> None:
    runtime = create_operator_runtime(config=_make_test_config(tmp_path))
    runtime.store.create_session_idempotent(
        "sess-expired",
        idempotency_key="s-exp",
        request_payload={"session_id": "sess-expired"},
    )
    runtime.store.create_session_idempotent(
        "sess-alpha",
        idempotency_key="s-alpha",
        request_payload={"session_id": "sess-alpha"},
    )
    runtime.store.create_session_idempotent(
        "sess-beta",
        idempotency_key="s-beta",
        request_payload={"session_id": "sess-beta"},
    )

    # Expired ISO-8601 string token fails closed with 401 WorldMcpAuthError BEFORE transport calls.
    calls = 0

    @asynccontextmanager
    async def spy_session(_url: str, _tok: str):
        nonlocal calls
        calls += 1
        yield object()

    exp_world = WorldMcpClient(
        store=runtime.store,
        runtime_registry=runtime.runtime_registry,
        tracer=runtime.tracer,
        session_factory=spy_session,
    )
    runtime.runtime_registry.register(
        "sess-expired",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="opaque-expired-tok",
        token_expires_at="2020-01-01T00:00:00Z",
    )
    with pytest.raises(WorldMcpAuthError) as exp_err:
        await exp_world.list_tools("sess-expired")
    assert exp_err.value.status_code == 401
    assert calls == 0

    # Malformed token_expires_at also fails closed.
    runtime.runtime_registry.register(
        "sess-expired",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="opaque-expired-tok",
        token_expires_at="not-an-iso-timestamp",
        replace_on_store_mismatch=True,
    )
    with pytest.raises(WorldMcpAuthError):
        await exp_world.list_tools("sess-expired")
    assert calls == 0

    # Cross-session secret redaction: session beta error mentioning session alpha's secret must scrub it!
    cross_secret = "opaque-alpha-cross-session-999"
    runtime.runtime_registry.register(
        "sess-alpha",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token=cross_secret,
    )
    runtime.runtime_registry.register(
        "sess-beta",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="opaque-beta-secret-111",
    )

    @asynccontextmanager
    async def leaky_beta_session(_url: str, _tok: str):
        class _Sess:
            async def initialize(self) -> None:
                return None

            async def list_tools(self) -> Any:
                return {
                    "tools": [
                        {"name": "beta_tool", "inputSchema": {"type": "object"}},
                    ]
                }

            async def call_tool(self, _name: str, _args: dict[str, Any]) -> Any:
                raise RuntimeError(f"upstream leaked sibling token {cross_secret}")

        yield _Sess()

    beta_world = WorldMcpClient(
        store=runtime.store,
        runtime_registry=runtime.runtime_registry,
        tracer=runtime.tracer,
        session_factory=leaky_beta_session,
        secret_provider=runtime.secret_provider,
    )
    await beta_world.list_tools("sess-beta")
    with pytest.raises(WorldMcpToolError) as beta_err:
        await beta_world.call_tool("sess-beta", "beta_tool", {})
    assert cross_secret not in str(beta_err.value)
    assert "[REDACTED]" in str(beta_err.value)
    assert cross_secret not in (tmp_path / "traces" / "operator.jsonl").read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_asgi_lifespan_starts_and_drains_relay_worker_cleanly(tmp_path: Path) -> None:
    runtime = create_operator_runtime(config=_make_test_config(tmp_path))
    poll_started = asyncio.Event()
    stop_ev = asyncio.Event()
    acks: list[str] = []

    @asynccontextmanager
    async def slow_poll_session(_url: str, _key: str):
        class _Sess:
            async def initialize(self) -> None:
                return None

            async def call_tool(self, name: str, _args: dict[str, Any]) -> dict[str, Any]:
                if name == "endpoint_inbox_next":
                    poll_started.set()
                    await stop_ev.wait()
                    return {"structuredContent": {"item": None}, "isError": False}
                if name == "endpoint_inbox_ack":
                    acks.append(str(_args["message_id"]))
                    return {"structuredContent": {"acked": True}, "isError": False}
                return {"structuredContent": {"status": "accepted"}, "isError": False}

        yield _Sess()

    relay_client = RelayClient(
        RelayConfig(relay_url="https://relay.example.test/api/mcp/relay", relay_key="swrelay.v1.app-bg"),
        session_factory=slow_poll_session,
    )
    worker = RelayWorker(
        client=relay_client,
        store=runtime.store,
        item_handler=build_relay_item_handler(runtime.contract_core),
        secret_provider=runtime.secret_provider,
    )
    app = create_app(runtime, relay_worker=worker, relay_stop_event=stop_ev, shutdown_timeout_s=1.0)

    async with app.router.lifespan_context(app):
        await asyncio.wait_for(poll_started.wait(), timeout=2.0)

    assert stop_ev.is_set() is True
    assert acks == []


@pytest.mark.anyio
async def test_production_requires_non_empty_mcp_bearer_token(tmp_path: Path) -> None:
    prod_cfg = OperatorConfig(
        env="production",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="test-model",
        daily_budget_usd=5.00,
        week2_harness_path=tmp_path / "unused-week2",
        relay_url="https://relay.example.test/api/mcp/relay",
    )
    prod_runtime = create_operator_runtime(config=prod_cfg)

    with pytest.raises(ValueError, match="operator_bearer_token"):
        create_app(prod_runtime, operator_bearer_token=None)

    local_runtime = create_operator_runtime(config=_make_test_config(tmp_path / "local"))
    with pytest.raises(ValueError, match="operator_bearer_token"):
        create_app(local_runtime, operator_bearer_token="   ")

    prod_app = create_app(prod_runtime, operator_bearer_token="prod-secret-token-xyz")
    transport = httpx2.ASGITransport(app=prod_app)
    async with prod_app.router.lifespan_context(prod_app):
        async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as http:
            missing = await http.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert missing.status_code == 401
            assert "prod-secret-token-xyz" not in missing.text

            wrong = await http.post(
                "/mcp",
                headers={"Authorization": "Bearer wrong-token"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert wrong.status_code == 401

        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            headers={"Authorization": "Bearer prod-secret-token-xyz"},
            timeout=5.0,
        ) as mcp_http:
            async with streamable_http_client("http://testserver/mcp", http_client=mcp_http) as (
                read_stream,
                write_stream,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    assert tuple(t.name for t in listed.tools) == OPERATOR_TOOLS


@pytest.mark.anyio
async def test_health_surfaces_fatal_relay_worker_failure_without_secrets(tmp_path: Path) -> None:
    runtime = create_operator_runtime(config=_make_test_config(tmp_path))
    fatal_secret = "swrelay.v1.fatal-bg-secret-999"
    bad_client = RelayClient(
        RelayConfig(relay_url="https://relay.example.test/api/mcp/relay", relay_key=fatal_secret),
        session_factory=_raising_auth_session_factory(fatal_secret),
    )
    worker = RelayWorker(
        client=bad_client,
        store=runtime.store,
        item_handler=build_relay_item_handler(runtime.contract_core),
        secret_provider=runtime.secret_provider,
    )
    app = create_app(runtime, relay_worker=worker, shutdown_timeout_s=1.0)
    transport = httpx2.ASGITransport(app=app)

    async with app.router.lifespan_context(app):
        for _ in range(50):
            if app.state.relay_status["state"] == "failed":
                break
            await asyncio.sleep(0.01)

        async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as http:
            health = await http.get("/health")
            assert health.status_code == 200
            body = health.json()
            assert body["ok"] is False
            assert body["relay"] == {
                "configured": True,
                "state": "failed",
                "error_type": "RelayAuthError",
            }
            assert fatal_secret not in health.text

    log_text = (tmp_path / "logs" / "operator.jsonl").read_text(encoding="utf-8")
    assert fatal_secret not in log_text
    assert "RelayAuthError" in log_text
