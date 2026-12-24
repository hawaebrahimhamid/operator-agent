"""Offline tests for Sim Hours MCP Relay client and ack-after-durable worker."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from operator_agent.relay import (
    MAX_RELAY_REPLY_BYTES,
    RelayAuthError,
    RelayClient,
    RelayConfig,
    RelayConfigError,
    RelayToolError,
    RelayValidationError,
    RelayWorker,
    load_relay_config,
)
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer


class _FakeRelayMcpServer:
    """In-memory ASGI Streamable HTTP server simulating /api/mcp/relay."""

    def __init__(self, *, expected_key: str = "swrelay.v1.secret-abc") -> None:
        self.expected_key = expected_key
        self.inbox_queue: list[dict[str, Any]] = []
        self.queued_http_statuses: list[tuple[int, dict[str, str]]] = []
        self.reply_status_to_return: str = "accepted"
        self.acked_ids: list[str] = []
        self.replies_received: list[dict[str, Any]] = []
        self.auth_headers_seen: list[str | None] = []
        self.call_log: list[str] = []
        self.http_attempts = 0
        self.concurrent_now = 0
        self.max_concurrent_observed = 0
        self.artificial_delay_s = 0.0

        async def handle_relay(request: Request) -> Response:
            if request.method == "DELETE":
                return Response(status_code=204)

            self.http_attempts += 1
            auth_header = request.headers.get("authorization")
            self.auth_headers_seen.append(auth_header)

            if self.queued_http_statuses:
                code, hdrs = self.queued_http_statuses.pop(0)
                return JSONResponse(
                    {"error": f"http {code} key={self.expected_key}"},
                    status_code=code,
                    headers=hdrs,
                )

            if auth_header != f"Bearer {self.expected_key}":
                return JSONResponse(
                    {"error": f"unauthorized bearer {auth_header or ''}"},
                    status_code=401,
                )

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
                            "serverInfo": {"name": "fake-relay", "version": "1.0.0"},
                        },
                    },
                    headers={"mcp-session-id": "relay-sess-1"},
                )

            if method == "notifications/initialized":
                return Response(status_code=202, headers={"mcp-session-id": "relay-sess-1"})

            if method == "tools/list":
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {"name": "endpoint_inbox_next", "inputSchema": {"type": "object"}},
                                {"name": "endpoint_inbox_ack", "inputSchema": {"type": "object"}},
                                {"name": "endpoint_reply", "inputSchema": {"type": "object"}},
                            ]
                        },
                    },
                    headers={"mcp-session-id": "relay-sess-1"},
                )

            if method == "tools/call":
                tool_name = str(params.get("name", ""))
                args = dict(params.get("arguments") or {})
                self.concurrent_now += 1
                self.max_concurrent_observed = max(self.max_concurrent_observed, self.concurrent_now)
                try:
                    if self.artificial_delay_s > 0:
                        await asyncio.sleep(self.artificial_delay_s)
                    self.call_log.append(tool_name)

                    if tool_name == "endpoint_inbox_next":
                        item = self.inbox_queue.pop(0) if self.inbox_queue else None
                        return JSONResponse(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"content": [], "structuredContent": {"item": item}, "isError": False},
                            },
                            headers={"mcp-session-id": "relay-sess-1"},
                        )

                    if tool_name == "endpoint_inbox_ack":
                        self.acked_ids.append(str(args["message_id"]))
                        return JSONResponse(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"content": [], "structuredContent": {"acked": True}, "isError": False},
                            },
                            headers={"mcp-session-id": "relay-sess-1"},
                        )

                    if tool_name == "endpoint_reply":
                        self.replies_received.append(args)
                        return JSONResponse(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": [],
                                    "structuredContent": {"status": self.reply_status_to_return},
                                    "isError": False,
                                },
                            },
                            headers={"mcp-session-id": "relay-sess-1"},
                        )
                finally:
                    self.concurrent_now -= 1

            return JSONResponse({"error": "not found"}, status_code=404)

        self.app = Starlette(routes=[Route("/api/mcp/relay", handle_relay, methods=["POST", "DELETE"])])

    def http_factory(self):
        transport = httpx2.ASGITransport(app=self.app)
        return lambda hdrs: httpx2.AsyncClient(headers=hdrs, transport=transport, timeout=5.0)


def test_relay_config_wait_and_output_limits() -> None:
    cfg = load_relay_config(
        {
            "SIMHOURS_RELAY_URL": "https://swan.10academy.org/api/mcp/relay",
            "SIMHOURS_RELAY_KEY": "swrelay.v1.secret-1",
        }
    )
    assert cfg.relay_url == "https://swan.10academy.org/api/mcp/relay"
    assert "swrelay.v1.secret-1" not in repr(cfg)

    with pytest.raises(RelayConfigError):
        RelayConfig(relay_url="https://swan.10academy.org/wrong/path", relay_key="k")
    with pytest.raises(RelayConfigError):
        RelayConfig(relay_url="https://user:pass@swan.10academy.org/api/mcp/relay", relay_key="k")
    with pytest.raises(RelayConfigError):
        RelayConfig(relay_url="https://swan.10academy.org/api/mcp/relay", relay_key="")


@pytest.mark.anyio
async def test_relay_auth_wait_limit_and_64kib_reply_limit() -> None:
    server = _FakeRelayMcpServer(expected_key="swrelay.v1.live-secret")
    cfg = RelayConfig(
        relay_url="https://relay.example.test/api/mcp/relay",
        relay_key="swrelay.v1.live-secret",
    )
    client = RelayClient(cfg, http_client_factory=server.http_factory())

    # wait_s > 25 or < 0 or bool rejected before hitting network.
    for bad_wait in (-1, 26, True):
        with pytest.raises(RelayValidationError):
            await client.endpoint_inbox_next(wait_s=bad_wait)  # type: ignore[arg-type]
    assert server.http_attempts == 0

    # 64 KiB boundary enforced on endpoint_reply output.
    overhead = len(json.dumps({"blob": ""}))
    at_limit = {"blob": "a" * (MAX_RELAY_REPLY_BYTES - overhead)}
    over_limit = {"blob": "a" * (MAX_RELAY_REPLY_BYTES - overhead + 1)}

    server.inbox_queue.append({"message_id": "msg-1", "kind": "call", "tool": "describe"})
    item = await client.endpoint_inbox_next(wait_s=25)
    assert item is not None and item["message_id"] == "msg-1"
    assert await client.endpoint_inbox_ack("msg-1") is True

    reply_res = await client.endpoint_reply("msg-1", output=at_limit)
    assert reply_res["status"] == "accepted"

    with pytest.raises(RelayValidationError):
        await client.endpoint_reply("msg-1", output=over_limit)
    with pytest.raises(RelayValidationError):
        await client.endpoint_reply("msg-1", output={"ok": True}, error={"code": "nope"})
    with pytest.raises(RelayValidationError):
        await client.endpoint_reply("msg-1")

    assert all(h == "Bearer swrelay.v1.live-secret" for h in server.auth_headers_seen)


@pytest.mark.anyio
async def test_relay_worker_acks_only_after_durable_persistence_and_recovers(tmp_path: Path) -> None:
    db_path = tmp_path / "relay.db"
    store1 = OperatorStore(db_path)
    server = _FakeRelayMcpServer()
    cfg = RelayConfig(
        relay_url="https://relay.example.test/api/mcp/relay",
        relay_key="swrelay.v1.secret-abc",
    )
    client1 = RelayClient(cfg, http_client_factory=server.http_factory())

    handler_calls: list[str] = []

    async def failing_handler(item: dict[str, Any]) -> dict[str, Any]:
        handler_calls.append(item["message_id"])
        raise RuntimeError("boom before durable commit")

    worker_fail = RelayWorker(client=client1, store=store1, item_handler=failing_handler)
    server.inbox_queue.append({"message_id": "msg-fail", "kind": "call"})
    with pytest.raises(RuntimeError, match="boom"):
        await worker_fail.process_once()

    # CRITICAL INVARIANT: ack MUST NOT have been called when durable persistence did not complete.
    assert server.acked_ids == []
    assert handler_calls == ["msg-fail"]

    # Now simulate durable commit succeeding BEFORE ack, followed by crash/restart recovery.
    executions: list[str] = []

    async def good_handler(item: dict[str, Any]) -> dict[str, Any]:
        executions.append(item["message_id"])
        return {"output": {"handled": item["message_id"]}}

    # Pre-commit durable outcome cleanly via first process_once, except simulate ack returning False once.
    store2 = OperatorStore(db_path)
    async with client1.open_session() as sess:
        server.inbox_queue.append({"message_id": "msg-recover", "kind": "call"})

        # First cycle runs handler, persists outcome, acks, replies.
        res_ok = await RelayWorker(client=client1, store=store2, item_handler=good_handler).process_once(
            session=sess
        )
        assert res_ok == {
            "message_id": "msg-recover",
            "kind": "call",
            "durably_recorded": True,
            "acked": True,
            "replied": True,
            "reply_status": "accepted",
        }
        assert server.call_log[-3:] == [
            "endpoint_inbox_next",
            "endpoint_inbox_ack",
            "endpoint_reply",
        ]

    # Re-open SQLite in brand-new Store & Worker and re-deliver same message_id:
    # durable record prevents re-executing good_handler!
    store3 = OperatorStore(db_path)
    client3 = RelayClient(cfg, http_client_factory=server.http_factory())
    worker3 = RelayWorker(client=client3, store=store3, item_handler=good_handler)
    server.inbox_queue.append({"message_id": "msg-recover", "kind": "call"})
    replay_res = await worker3.process_once()
    assert replay_res is not None and replay_res["acked"] is True
    assert executions == ["msg-recover"]  # Still executed ONLY ONCE across restart!


@pytest.mark.anyio
async def test_relay_handles_all_four_reply_outcomes_and_oversized_output(tmp_path: Path) -> None:
    store = OperatorStore(tmp_path / "outcomes.db")
    server = _FakeRelayMcpServer()
    cfg = RelayConfig(
        relay_url="https://relay.example.test/api/mcp/relay",
        relay_key="swrelay.v1.secret-abc",
    )
    client = RelayClient(cfg, http_client_factory=server.http_factory())

    async def ok_handler(item: dict[str, Any]) -> dict[str, Any]:
        if item["message_id"] == "msg-huge":
            return {"output": {"huge": "x" * 70_000}}
        return {"output": {"id": item["message_id"]}}

    worker = RelayWorker(client=client, store=store, item_handler=ok_handler)

    for idx, status in enumerate(("accepted", "duplicate", "expired", "unknown")):
        msg_id = f"msg-status-{idx}"
        server.reply_status_to_return = status
        server.inbox_queue.append({"message_id": msg_id, "kind": "health"})
        res = await worker.process_once()
        assert res is not None
        assert res["reply_status"] == status
        assert res["replied"] is True

    # Oversized output safely degrades to {"error": {"code": "output_too_large"}} instead of crashing.
    server.reply_status_to_return = "accepted"
    server.inbox_queue.append({"message_id": "msg-huge", "kind": "call"})
    huge_res = await worker.process_once()
    assert huge_res is not None and huge_res["replied"] is True
    assert server.replies_received[-1] == {
        "message_id": "msg-huge",
        "error": {"code": "output_too_large"},
    }


@pytest.mark.anyio
async def test_relay_concurrency_rate_limit_retries_and_redaction(tmp_path: Path) -> None:
    server = _FakeRelayMcpServer(expected_key="swrelay.v1.never-leak-key")
    server.artificial_delay_s = 0.01
    cfg = RelayConfig(
        relay_url="https://relay.example.test/api/mcp/relay",
        relay_key="swrelay.v1.never-leak-key",
    )

    sleeps: list[float] = []
    clock = [100.0]

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        clock[0] += delay

    client = RelayClient(
        cfg,
        max_concurrency=1,
        min_request_interval_s=0.05,
        max_transient_retries=2,
        http_client_factory=server.http_factory(),
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )

    # Concurrent calls bounded to max_concurrency=1 and paced by min_request_interval_s.
    await asyncio.gather(
        client.endpoint_inbox_next(wait_s=0),
        client.endpoint_inbox_next(wait_s=0),
    )
    assert server.max_concurrent_observed == 1
    assert any(d >= 0.05 - 1e-9 for d in sleeps)

    # Transient 429 with Retry-After recovers safely.
    sleeps.clear()
    server.queued_http_statuses.append((429, {"Retry-After": "0.2"}))
    assert await client.endpoint_inbox_next(wait_s=1) is None
    assert any(d >= 0.2 - 1e-9 for d in sleeps)

    # HTTP 401 fails immediately without retrying and redacts relay_key.
    sleeps.clear()
    bad_client = RelayClient(
        RelayConfig(
            relay_url="https://relay.example.test/api/mcp/relay",
            relay_key="swrelay.v1.wrong-secret-key",
        ),
        http_client_factory=server.http_factory(),
        sleep_fn=fake_sleep,
    )
    attempts_before = server.http_attempts
    with pytest.raises(RelayAuthError) as auth_exc:
        await bad_client.endpoint_inbox_next(wait_s=0)
    assert auth_exc.value.status_code == 401
    assert "swrelay.v1.wrong-secret-key" not in str(auth_exc.value)
    assert "swrelay.v1.never-leak-key" not in str(auth_exc.value)
    assert sleeps == []
    assert server.http_attempts == attempts_before + 1

    # Verify tracing also scrubs relay_key cleanly.
    tracer = JsonlTracer(tmp_path / "relay_trace.jsonl")
    store = OperatorStore(tmp_path / "trace_check.db")
    server.inbox_queue.append({"message_id": "msg-trace", "kind": "probe"})
    worker = RelayWorker(
        client=client,
        store=store,
        item_handler=lambda _item: _async_return({"output": {"ok": True}}),
        tracer=tracer,
    )
    await worker.process_once()
    assert "swrelay.v1.never-leak-key" not in (tmp_path / "relay_trace.jsonl").read_text(
        encoding="utf-8"
    )

    # Exhausted 503 raises RelayToolError cleanly.
    server.queued_http_statuses.extend([(503, {}), (503, {}), (503, {})])
    with pytest.raises(RelayToolError) as err503:
        await client.endpoint_inbox_next(wait_s=0)
    assert "swrelay.v1.never-leak-key" not in str(err503.value)

    # Timeout errors are classified transient and redact secrets cleanly.
    timeout_attempts = 0
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def timeout_then_ok_session(_url: str, _key: str):
        nonlocal timeout_attempts
        timeout_attempts += 1
        if timeout_attempts == 1:
            raise httpx2.ReadTimeout("timed out with swrelay.v1.never-leak-key")

        class _OkSess:
            async def initialize(self) -> None:
                return None

            async def call_tool(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
                return {"structuredContent": {"item": None}, "isError": False}

        yield _OkSess()

    sleeps.clear()
    timeout_client = RelayClient(
        cfg,
        max_transient_retries=1,
        session_factory=timeout_then_ok_session,
        sleep_fn=fake_sleep,
    )
    assert await timeout_client.endpoint_inbox_next(wait_s=0) is None
    assert timeout_attempts == 2
    assert len(sleeps) == 1

    # Always-timing-out session raises RelayToolError(transient=True) without leaking key.
    @asynccontextmanager
    async def always_timeout_session(_url: str, _key: str):
        raise httpx2.ReadTimeout("socket timeout swrelay.v1.never-leak-key")
        yield  # pragma: no cover

    always_timeout_client = RelayClient(
        cfg,
        max_transient_retries=0,
        session_factory=always_timeout_session,
        sleep_fn=fake_sleep,
    )
    with pytest.raises(RelayToolError) as to_exc:
        await always_timeout_client.endpoint_inbox_next(wait_s=0)
    assert to_exc.value.transient is True
    assert "swrelay.v1.never-leak-key" not in str(to_exc.value)


async def _async_return(val: dict[str, Any]) -> dict[str, Any]:
    return val
