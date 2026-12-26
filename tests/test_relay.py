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
    MAX_RELAY_ERROR_MESSAGE_CHARS,
    MAX_RELAY_REPLY_BYTES,
    RelayAuthError,
    RelayClient,
    RelayConfig,
    RelayConfigError,
    RelayToolError,
    RelayValidationError,
    RelayWorker,
    load_relay_config,
    validate_relay_error,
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


@pytest.mark.anyio
async def test_relay_worker_skips_handler_when_deadline_already_expired(tmp_path: Path) -> None:
    db_path = tmp_path / "expired_deadline.db"
    store = OperatorStore(db_path)
    tracer = JsonlTracer(tmp_path / "expired_trace.jsonl")
    server = _FakeRelayMcpServer(expected_key="swrelay.v1.secret-deadline-1")
    cfg = RelayConfig(
        relay_url="https://relay.example.test/api/mcp/relay",
        relay_key="swrelay.v1.secret-deadline-1",
    )
    client = RelayClient(cfg, http_client_factory=server.http_factory())

    handler_calls: list[str] = []
    side_effects: list[str] = []

    async def tracked_handler(item: dict[str, Any]) -> dict[str, Any]:
        handler_calls.append(item["message_id"])
        side_effects.append(item["message_id"])
        return {"output": {"ok": True}}

    worker = RelayWorker(
        client=client,
        store=store,
        item_handler=tracked_handler,
        tracer=tracer,
        now_ms_fn=lambda: 10_000.0,
    )

    server.inbox_queue.extend(
        [
            {"message_id": "msg-exp-ms", "kind": "call", "deadline_ms": 9_999},
            {"message_id": "msg-exp-exact", "kind": "call", "deadline_ms": 10_000},
            {
                "message_id": "msg-exp-iso",
                "kind": "call",
                "deadline": "1970-01-01T00:00:09.500Z",
            },
        ]
    )

    for expected_id in ("msg-exp-ms", "msg-exp-exact", "msg-exp-iso"):
        res = await worker.process_once()
        assert res == {
            "message_id": expected_id,
            "kind": "call",
            "durably_recorded": True,
            "acked": True,
            "replied": True,
            "reply_status": "accepted",
            "deadline_exceeded": True,
        }

    assert handler_calls == []
    assert side_effects == []
    assert server.acked_ids == ["msg-exp-ms", "msg-exp-exact", "msg-exp-iso"]
    assert server.replies_received == [
        {"message_id": "msg-exp-ms", "error": {"code": "deadline_exceeded"}},
        {"message_id": "msg-exp-exact", "error": {"code": "deadline_exceeded"}},
        {"message_id": "msg-exp-iso", "error": {"code": "deadline_exceeded"}},
    ]

    # Re-delivering the same message_id uses the durable deadline_exceeded outcome.
    server.inbox_queue.append(
        {"message_id": "msg-exp-ms", "kind": "call", "deadline_ms": 99_999}
    )
    replay_res = await worker.process_once()
    assert replay_res is not None
    assert replay_res["acked"] is True
    assert replay_res["replied"] is True
    assert handler_calls == []
    assert server.replies_received[-1] == {
        "message_id": "msg-exp-ms",
        "error": {"code": "deadline_exceeded"},
    }

    trace_text = (tmp_path / "expired_trace.jsonl").read_text(encoding="utf-8")
    assert "relay.deadline_exceeded" in trace_text
    assert "swrelay.v1.secret-deadline-1" not in trace_text


@pytest.mark.anyio
async def test_relay_worker_cancels_slow_handler_on_deadline_and_prevents_side_effects(
    tmp_path: Path,
) -> None:
    import time

    db_path = tmp_path / "slow_deadline.db"
    store = OperatorStore(db_path)
    tracer = JsonlTracer(tmp_path / "slow_trace.jsonl")
    server = _FakeRelayMcpServer(expected_key="swrelay.v1.secret-deadline-2")
    cfg = RelayConfig(
        relay_url="https://relay.example.test/api/mcp/relay",
        relay_key="swrelay.v1.secret-deadline-2",
    )
    client = RelayClient(cfg, http_client_factory=server.http_factory())

    with pytest.raises(RelayValidationError):
        RelayWorker(
            client=client,
            store=store,
            item_handler=lambda _item: _async_return({"output": {"ok": True}}),
            now_ms_fn="invalid",  # type: ignore[arg-type]
        )

    started: list[str] = []
    post_sleep_side_effects: list[str] = []
    cancelled_inside_handler: list[str] = []

    async def slow_handler(item: dict[str, Any]) -> dict[str, Any]:
        started.append(item["message_id"])
        try:
            await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            cancelled_inside_handler.append(item["message_id"])
            raise
        post_sleep_side_effects.append(item["message_id"])
        return {"output": {"unexpected": True}}

    worker = RelayWorker(
        client=client,
        store=store,
        item_handler=slow_handler,
        tracer=tracer,
        now_ms_fn=lambda: 10_000.0,
    )

    # Fixed clock ensures MCP session setup/SQLite claim never pre-expires the 40ms window.
    server.inbox_queue.append(
        {"message_id": "msg-slow-timeout", "kind": "call", "deadline_ms": 10_040.0}
    )

    t0 = time.monotonic()
    res = await worker.process_once()
    elapsed_s = time.monotonic() - t0

    # Wait past any background tick to confirm cancelled coroutine did not commit late side effects.
    await asyncio.sleep(0.05)

    assert elapsed_s < 0.35
    assert started == ["msg-slow-timeout"]
    assert cancelled_inside_handler == ["msg-slow-timeout"]
    assert post_sleep_side_effects == []
    assert res == {
        "message_id": "msg-slow-timeout",
        "kind": "call",
        "durably_recorded": True,
        "acked": True,
        "replied": True,
        "reply_status": "accepted",
        "deadline_exceeded": True,
    }
    assert server.call_log[-3:] == [
        "endpoint_inbox_next",
        "endpoint_inbox_ack",
        "endpoint_reply",
    ]
    assert server.replies_received == [
        {"message_id": "msg-slow-timeout", "error": {"code": "deadline_exceeded"}}
    ]

    # Verify outcome was persisted durably in SQLite before ack.
    reopened = OperatorStore(db_path)
    claim_status, existing = reopened.claim_idempotency(
        "relay_inbox",
        "msg-slow-timeout",
        {"message_id": "msg-slow-timeout", "kind": "call"},
    )
    assert claim_status == "existing"
    assert existing is not None
    assert existing["response"]["reply_kwargs"] == {"error": {"code": "deadline_exceeded"}}

    trace_text = (tmp_path / "slow_trace.jsonl").read_text(encoding="utf-8")
    assert "relay.deadline_exceeded" in trace_text
    assert "swrelay.v1.secret-deadline-2" not in trace_text


def test_validate_relay_error_supports_optional_message_and_redacts_secrets() -> None:
    assert MAX_RELAY_ERROR_MESSAGE_CHARS == 500

    # Valid code-only error preserves exact shape.
    assert validate_relay_error({"code": "deadline_exceeded"}) == {"code": "deadline_exceeded"}

    # Valid code + message, including exact 500-character boundary.
    assert validate_relay_error(
        {"code": "upstream_timeout", "message": "Downstream timed out"}
    ) == {"code": "upstream_timeout", "message": "Downstream timed out"}
    boundary_msg = "a" * MAX_RELAY_ERROR_MESSAGE_CHARS
    assert validate_relay_error({"code": "ok", "message": boundary_msg}) == {
        "code": "ok",
        "message": boundary_msg,
    }

    # Missing, invalid, or unsafe code rejected.
    for bad_error in (
        "not-a-dict",
        {},
        {"message": "only message"},
        {"code": None},
        {"code": 123},
        {"code": ""},
        {"code": "   "},
        {"code": "has space"},
        {"code": "has\nnewline"},
        {"code": "swrelay.v1.secret-token"},
        {"code": "ok", "extra": "nope"},
        {"code": "ok", "message": "ok", "extra": "nope"},
    ):
        with pytest.raises(RelayValidationError):
            validate_relay_error(bad_error)

    # Non-string message rejected.
    for bad_message in (None, 123, True, ["err"], {"text": "err"}):
        with pytest.raises(RelayValidationError):
            validate_relay_error({"code": "bad_request", "message": bad_message})

    # Message longer than 500 chars or containing NUL byte rejected.
    with pytest.raises(RelayValidationError, match="500"):
        validate_relay_error({"code": "too_long", "message": "a" * (MAX_RELAY_ERROR_MESSAGE_CHARS + 1)})
    with pytest.raises(RelayValidationError):
        validate_relay_error({"code": "bad_nul", "message": "abc\x00def"})

    # Secret-containing message is rejected cleanly without echoing the secret.
    secret_messages = (
        "Authorization: Bearer super-secret-value-123",
        "leaked swrelay.v1.secret-error-value here",
        "api key sk-secretapikey999999 leaked",
        "failed with opaque-secret-xyz",
    )
    for raw_msg in secret_messages:
        with pytest.raises(RelayValidationError) as exc_info:
            validate_relay_error(
                {"code": "upstream_failed", "message": raw_msg},
                secrets=("opaque-secret-xyz",),
            )
        exc_text = str(exc_info.value)
        assert "super-secret-value-123" not in exc_text
        assert "swrelay.v1.secret-error-value" not in exc_text
        assert "sk-secretapikey999999" not in exc_text
        assert "opaque-secret-xyz" not in exc_text


@pytest.mark.anyio
async def test_relay_client_and_worker_error_message_handling(tmp_path: Path) -> None:
    opaque_secret = "opaque-err-secret-999"
    relay_key = "swrelay.v1.err-relay-key"
    server = _FakeRelayMcpServer(expected_key=relay_key)
    cfg = RelayConfig(
        relay_url="https://relay.example.test/api/mcp/relay",
        relay_key=relay_key,
    )
    client = RelayClient(cfg, http_client_factory=server.http_factory())
    store = OperatorStore(tmp_path / "error_msg.db")
    tracer = JsonlTracer(tmp_path / "error_msg_trace.jsonl")

    # Direct endpoint_reply rejects active relay_key in error.message before transport.
    attempts_before = server.http_attempts
    with pytest.raises(RelayValidationError) as direct_exc:
        await client.endpoint_reply(
            "msg-direct",
            error={"code": "bad", "message": f"oops {relay_key}"},
        )
    assert relay_key not in str(direct_exc.value)
    assert server.http_attempts == attempts_before

    # Direct endpoint_reply accepts valid code + safe message.
    ok_reply = await client.endpoint_reply(
        "msg-direct-ok",
        error={"code": "upstream_error", "message": "Temporary timeout"},
    )
    assert ok_reply["status"] == "accepted"
    assert server.replies_received[-1] == {
        "message_id": "msg-direct-ok",
        "error": {"code": "upstream_error", "message": "Temporary timeout"},
    }

    # RelayWorker preserves safe error.message, scrubs secret-bearing error.message,
    # and falls back to handler_error when error.message exceeds 500 characters.
    async def error_handler(item: dict[str, Any]) -> dict[str, Any]:
        msg_id = item["message_id"]
        if msg_id == "msg-err-safe":
            return {"error": {"code": "bad_input", "message": "Missing field"}}
        if msg_id == "msg-err-secret":
            return {
                "error": {
                    "code": "upstream_auth",
                    "message": f"Rejected token {opaque_secret} and {relay_key}",
                }
            }
        return {"error": {"code": "too_long", "message": "z" * 501}}

    worker = RelayWorker(
        client=client,
        store=store,
        item_handler=error_handler,
        tracer=tracer,
        secret_provider=lambda: (opaque_secret,),
    )
    server.inbox_queue.extend(
        [
            {"message_id": "msg-err-safe", "kind": "call"},
            {"message_id": "msg-err-secret", "kind": "call"},
            {"message_id": "msg-err-long", "kind": "call"},
        ]
    )

    for _ in range(3):
        res = await worker.process_once()
        assert res is not None and res["replied"] is True

    assert server.replies_received[-3:] == [
        {
            "message_id": "msg-err-safe",
            "error": {"code": "bad_input", "message": "Missing field"},
        },
        {
            "message_id": "msg-err-secret",
            "error": {
                "code": "upstream_auth",
                "message": "Rejected token [REDACTED] and [REDACTED]",
            },
        },
        {
            "message_id": "msg-err-long",
            "error": {"code": "handler_error"},
        },
    ]

    import sqlite3

    trace_text = (tmp_path / "error_msg_trace.jsonl").read_text(encoding="utf-8")
    assert opaque_secret not in trace_text
    assert relay_key not in trace_text
    with sqlite3.connect(tmp_path / "error_msg.db") as conn:
        db_dump = "\n".join(conn.iterdump())
    assert opaque_secret not in db_dump
    assert relay_key not in db_dump
    status_secret, existing_secret = store.claim_idempotency(
        "relay_inbox",
        "msg-err-secret",
        {"message_id": "msg-err-secret", "kind": "call"},
    )
    assert status_secret == "existing"
    assert existing_secret is not None
    assert existing_secret["response"]["reply_kwargs"] == {
        "error": {
            "code": "upstream_auth",
            "message": "Rejected token [REDACTED] and [REDACTED]",
        }
    }


@pytest.mark.anyio
async def test_relay_url_rejects_query_strings_and_shutdown_stops_cleanly_on_transient_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(RelayConfigError, match="query"):
        RelayConfig(
            relay_url="https://relay.example.test/api/mcp/relay?token=should-reject",
            relay_key="swrelay.v1.secret-query-check",
        )

    from contextlib import asynccontextmanager

    stop_event = asyncio.Event()
    attempts = 0

    @asynccontextmanager
    async def transient_on_shutdown_session(_url: str, _key: str):
        nonlocal attempts
        attempts += 1
        stop_event.set()
        raise RelayToolError("connection dropped during shutdown", transient=True)
        yield  # pragma: no cover

    client = RelayClient(
        RelayConfig(
            relay_url="https://relay.example.test/api/mcp/relay",
            relay_key="swrelay.v1.secret-shutdown-check",
        ),
        max_transient_retries=0,
        session_factory=transient_on_shutdown_session,
    )
    worker = RelayWorker(
        client=client,
        store=OperatorStore(tmp_path / "shutdown_transient.db"),
        item_handler=lambda _item: _async_return({"output": {"ok": True}}),
    )

    stats = await worker.run(
        stop_event=stop_event,
        max_consecutive_errors=1,
        reconnect_delay_s=0.05,
    )
    assert attempts == 1
    assert stats == {"iterations": 0, "handled": 0, "skipped_unacked": 0}
