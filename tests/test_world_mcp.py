"""Tests for schema-independent WorldMcpClient, Streamable HTTP, and kill switch."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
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

from operator_agent.logging_setup import configure_logging
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer
from operator_agent.world_mcp import (
    WorldMcpAuthError,
    WorldMcpClient,
    WorldMcpConfigError,
    WorldMcpResponseError,
    WorldMcpStoppedError,
    WorldMcpToolError,
    WorldMcpValidationError,
)


class _FakeStreamableMcpServer:
    """In-memory ASGI Streamable HTTP MCP test server (no hardcoded Market Week tools)."""

    def __init__(
        self,
        *,
        expected_token: str = "world-secret-token-xyz",
        pages: list[dict[str, Any]] | None = None,
    ) -> None:
        self.expected_token = expected_token
        self.pages = pages or [
            {
                "tools": [
                    {
                        "name": "custom_alpha_lookup",
                        "description": "Arbitrary discovered read tool",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                            "additionalProperties": False,
                        },
                    }
                ],
                "nextCursor": "page-2",
            },
            {
                "tools": [
                    {
                        "name": "custom_beta_dispatch",
                        "description": "Arbitrary discovered write tool",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string", "minLength": 1},
                                "note": {"type": "string"},
                            },
                            "required": ["target"],
                            "additionalProperties": False,
                        },
                    }
                ],
                "nextCursor": None,
            },
        ]
        self.methods_seen: list[str] = []
        self.auth_headers_seen: list[str | None] = []
        self.tool_calls_seen: list[tuple[str, dict[str, Any]]] = []
        self.http_attempts: int = 0
        self.queued_http_statuses: list[tuple[int, dict[str, str]]] = []
        self.tool_call_override: Any = None
        self.deleted_sessions: list[str] = []
        self.session_id = "mcp-sess-1"

        async def handle_mcp(request: Request) -> Response:
            if request.method == "DELETE":
                self.deleted_sessions.append(request.headers.get("mcp-session-id", ""))
                return Response(status_code=204)

            self.http_attempts += 1
            auth_header = request.headers.get("authorization")
            self.auth_headers_seen.append(auth_header)

            if self.queued_http_statuses:
                status_code, extra_headers = self.queued_http_statuses.pop(0)
                return JSONResponse(
                    {"error": f"simulated status {status_code} for token {self.expected_token}"},
                    status_code=status_code,
                    headers=extra_headers,
                )

            if auth_header != f"Bearer {self.expected_token}":
                return JSONResponse(
                    {"error": f"unauthorized token {auth_header or '<missing>'}"},
                    status_code=401,
                )

            body = await request.json()
            method = body.get("method")
            req_id = body.get("id")
            params = body.get("params") or {}
            self.methods_seen.append(str(method))

            if method == "initialize":
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "fake-world-mcp", "version": "1.0.0"},
                        },
                    },
                    headers={"mcp-session-id": self.session_id},
                )

            if method == "notifications/initialized":
                return Response(status_code=202, headers={"mcp-session-id": self.session_id})

            if method == "tools/list":
                cursor = params.get("cursor")
                page_idx = 0 if cursor is None else 1
                page = self.pages[page_idx]
                result: dict[str, Any] = {"tools": page["tools"]}
                if page.get("nextCursor") is not None:
                    result["nextCursor"] = page["nextCursor"]
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "result": result},
                    headers={"mcp-session-id": self.session_id},
                )

            if method == "tools/call":
                tool_name = str(params.get("name", ""))
                args = dict(params.get("arguments") or {})
                self.tool_calls_seen.append((tool_name, args))
                if self.tool_call_override is not None:
                    result_payload = self.tool_call_override(tool_name, args)
                else:
                    result_payload = {
                        "content": [{"type": "text", "text": json.dumps({"ok": True, "tool": tool_name})}],
                        "structuredContent": {"ok": True, "echo": args},
                        "isError": False,
                    }
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "result": result_payload},
                    headers={"mcp-session-id": self.session_id},
                )

            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                },
                status_code=404,
            )

        self.app = Starlette(routes=[Route("/mcp", handle_mcp, methods=["POST", "DELETE"])])

    def build_http_client_factory(self):
        transport = httpx2.ASGITransport(app=self.app)

        def _factory(headers: dict[str, str]) -> httpx2.AsyncClient:
            return httpx2.AsyncClient(headers=headers, transport=transport, timeout=5.0)

        return _factory


def _setup_active_session(
    tmp_path: Path,
    *,
    session_id: str = "sess-1",
    token: str = "world-secret-token-xyz",
    url: str = "https://world.example.test/mcp",
) -> tuple[Path, OperatorStore, RuntimeStateRegistry, JsonlTracer]:
    db_path = tmp_path / "operator.db"
    trace_path = tmp_path / "trace.jsonl"
    store = OperatorStore(db_path)
    store.create_session_idempotent(
        session_id,
        idempotency_key=f"start-{session_id}",
        request_payload={"session_id": session_id},
    )
    registry = RuntimeStateRegistry()
    registry.register(
        session_id=session_id,
        world_mcp_url=url,
        world_bearer_token=token,
        webhook_secret="whsec_secret_do_not_leak",
        outbound_secret="outbound_secret_do_not_leak",
    )
    tracer = JsonlTracer(trace_path)
    return db_path, store, registry, tracer


def _read_world_audit(db_path: Path, session_id: str) -> list[tuple[str, str]]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT tool_name, outcome FROM world_action_audit WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
    return [(str(r[0]), str(r[1])) for r in rows]


@pytest.mark.anyio
async def test_streamable_http_lifecycle_discovery_and_bearer_auth(tmp_path: Path) -> None:
    db_path, store, registry, tracer = _setup_active_session(tmp_path)
    server = _FakeStreamableMcpServer()
    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        http_client_factory=server.build_http_client_factory(),
    )

    tools = await client.list_tools("sess-1")
    assert [t["name"] for t in tools] == ["custom_alpha_lookup", "custom_beta_dispatch"]
    assert server.methods_seen == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/list",
    ]
    assert all(h == "Bearer world-secret-token-xyz" for h in server.auth_headers_seen)

    res = await client.call_tool(
        "sess-1",
        "custom_beta_dispatch",
        {"target": "lead-42", "note": "intro"},
    )
    assert res["tool"] == "custom_beta_dispatch"
    assert res["data"] == {"ok": True, "echo": {"target": "lead-42", "note": "intro"}}
    assert server.tool_calls_seen == [("custom_beta_dispatch", {"target": "lead-42", "note": "intro"})]
    assert _read_world_audit(db_path, "sess-1") == [("custom_beta_dispatch", "executed")]


@pytest.mark.anyio
async def test_rejects_401_and_403_without_retrying_and_redacts_token(tmp_path: Path) -> None:
    _, store, registry, tracer = _setup_active_session(tmp_path, token="super-secret-bearer-999")
    server = _FakeStreamableMcpServer(expected_token="different-server-token")
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        http_client_factory=server.build_http_client_factory(),
        sleep_fn=fake_sleep,
        max_transient_retries=2,
    )

    with pytest.raises(WorldMcpAuthError) as exc_info:
        await client.list_tools("sess-1")
    assert exc_info.value.status_code == 401
    assert "super-secret-bearer-999" not in str(exc_info.value)
    assert server.http_attempts == 1
    assert sleeps == []

    # Verify HTTP 403 authorization failure also fails immediately without retry.
    server2 = _FakeStreamableMcpServer(expected_token="super-secret-bearer-999")
    server2.queued_http_statuses.append((403, {}))
    client2 = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        http_client_factory=server2.build_http_client_factory(),
        sleep_fn=fake_sleep,
    )
    with pytest.raises(WorldMcpAuthError) as exc_info2:
        await client2.list_tools("sess-1")
    assert exc_info2.value.status_code == 403
    assert server2.http_attempts == 1
    assert sleeps == []


@pytest.mark.anyio
async def test_jsonschema_and_input_validation_blocks_before_network(tmp_path: Path) -> None:
    _, store, registry, _ = _setup_active_session(tmp_path)
    server = _FakeStreamableMcpServer()
    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        http_client_factory=server.build_http_client_factory(),
    )

    await client.list_tools("sess-1")
    attempts_after_discovery = server.http_attempts

    # Unknown tool rejected
    with pytest.raises(WorldMcpValidationError):
        await client.call_tool("sess-1", "undeclared_tool", {})

    # Missing required property rejected
    with pytest.raises(WorldMcpValidationError):
        await client.call_tool("sess-1", "custom_beta_dispatch", {"note": "missing target"})

    # Unexpected extra property rejected (additionalProperties: false)
    with pytest.raises(WorldMcpValidationError):
        await client.call_tool(
            "sess-1",
            "custom_beta_dispatch",
            {"target": "lead-1", "extra": 123},
        )

    # Non-finite JSON value rejected
    with pytest.raises(WorldMcpValidationError):
        await client.call_tool(
            "sess-1",
            "custom_beta_dispatch",
            {"target": "lead-1", "note": float("nan")},  # type: ignore[dict-item]
        )

    # NUL byte rejected
    with pytest.raises(WorldMcpValidationError):
        await client.call_tool(
            "sess-1",
            "custom_beta_dispatch",
            {"target": "lead-1\x00evil"},
        )

    assert server.http_attempts == attempts_after_discovery
    assert server.tool_calls_seen == []


@pytest.mark.anyio
async def test_safe_bounded_retry_on_reads_and_no_retry_on_writes(tmp_path: Path) -> None:
    db_path, store, registry, _ = _setup_active_session(tmp_path)
    server = _FakeStreamableMcpServer()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        http_client_factory=server.build_http_client_factory(),
        sleep_fn=fake_sleep,
        max_transient_retries=2,
    )

    # Transient 503 during list_tools recovers on retry.
    server.queued_http_statuses.append((503, {"Retry-After": "0.1"}))
    tools = await client.list_tools("sess-1")
    assert len(tools) == 2
    assert len(sleeps) == 1
    assert sleeps[0] >= 0.1

    # Transient 503 on read_only=True recovers on retry.
    sleeps.clear()
    server.queued_http_statuses.append((503, {"Retry-After": "0.05"}))
    read_res = await client.call_tool(
        "sess-1",
        "custom_alpha_lookup",
        {"query": "northstar"},
        read_only=True,
    )
    assert read_res["data"]["echo"] == {"query": "northstar"}
    assert len(sleeps) == 1

    # Transient 503 on default write call MUST NOT retry (executes once and fails).
    sleeps.clear()
    server.queued_http_statuses.append((503, {"Retry-After": "0.05"}))
    attempts_before_write = server.http_attempts
    with pytest.raises(WorldMcpToolError) as write_exc:
        await client.call_tool(
            "sess-1",
            "custom_beta_dispatch",
            {"target": "lead-99"},
        )
    assert write_exc.value.transient is True
    assert sleeps == []
    assert server.http_attempts == attempts_before_write + 1
    assert _read_world_audit(db_path, "sess-1") == [("custom_beta_dispatch", "failed")]


@pytest.mark.anyio
async def test_kill_switch_blocks_write_after_stop_with_zero_outbound_calls(tmp_path: Path) -> None:
    db_path, store, registry, tracer = _setup_active_session(tmp_path)
    server = _FakeStreamableMcpServer()
    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        http_client_factory=server.build_http_client_factory(),
    )
    await client.list_tools("sess-1")

    # Engage durable + RAM kill switch.
    store.stop_session_idempotent("sess-1", stop_id="stop-1", reason="operator_halt")
    registry.mark_stopped("sess-1")
    attempts_before_stop_write = server.http_attempts

    with pytest.raises(WorldMcpStoppedError):
        await client.call_tool(
            "sess-1",
            "custom_beta_dispatch",
            {"target": "lead-blocked"},
        )

    assert server.http_attempts == attempts_before_stop_write
    assert server.tool_calls_seen == []
    assert _read_world_audit(db_path, "sess-1") == [("custom_beta_dispatch", "blocked_stopped")]


@pytest.mark.anyio
async def test_kill_switch_enforced_after_reopening_sqlite_in_fresh_client_and_registry(
    tmp_path: Path,
) -> None:
    db_path, store1, registry1, _ = _setup_active_session(tmp_path)
    server = _FakeStreamableMcpServer()
    client1 = WorldMcpClient(
        store=store1,
        runtime_registry=registry1,
        http_client_factory=server.build_http_client_factory(),
    )
    await client1.list_tools("sess-1")
    store1.stop_session_idempotent("sess-1", stop_id="stop-restart", reason="shutdown")

    # Simulate fresh process/instance: brand-new OperatorStore pointing to same SQLite DB,
    # brand-new RuntimeStateRegistry (even if re-registered with fresh tokens!).
    store2 = OperatorStore(db_path)
    registry2 = RuntimeStateRegistry()
    registry2.register(
        session_id="sess-1",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="world-secret-token-xyz",
    )
    client2 = WorldMcpClient(
        store=store2,
        runtime_registry=registry2,
        http_client_factory=server.build_http_client_factory(),
    )
    attempts_before_restart_write = server.http_attempts

    # Even without catalog in client2, kill switch blocks BEFORE any network or discovery call.
    with pytest.raises(WorldMcpStoppedError):
        await client2.call_tool(
            "sess-1",
            "custom_beta_dispatch",
            {"target": "lead-after-restart"},
        )

    assert server.http_attempts == attempts_before_restart_write
    assert server.tool_calls_seen == []
    assert _read_world_audit(db_path, "sess-1") == [("custom_beta_dispatch", "blocked_stopped")]


@pytest.mark.anyio
async def test_redacts_secrets_in_errors_and_jsonl_traces_and_validates_config(tmp_path: Path) -> None:
    db_path, store, registry, tracer = _setup_active_session(
        tmp_path, token="tok-never-leak-777"
    )
    server = _FakeStreamableMcpServer(expected_token="tok-never-leak-777")

    def bad_result(tool_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": "leaked tok-never-leak-777"}],
            "isError": True,
        }

    server.tool_call_override = bad_result
    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        http_client_factory=server.build_http_client_factory(),
    )
    await client.list_tools("sess-1")

    with pytest.raises(WorldMcpToolError) as err:
        await client.call_tool("sess-1", "custom_beta_dispatch", {"target": "lead-5"})
    assert "tok-never-leak-777" not in str(err.value)
    assert "[REDACTED]" in str(err.value)

    trace_text = (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    assert "tok-never-leak-777" not in trace_text
    assert "whsec_secret_do_not_leak" not in trace_text
    assert "outbound_secret_do_not_leak" not in trace_text
    assert _read_world_audit(db_path, "sess-1") == [("custom_beta_dispatch", "failed")]

    # Secret also rejected in non-error tool responses.
    server.tool_call_override = lambda _t, _a: {
        "content": [{"type": "text", "text": "raw body contains tok-never-leak-777"}],
        "isError": False,
    }
    with pytest.raises(WorldMcpResponseError):
        await client.call_tool("sess-1", "custom_alpha_lookup", {"query": "x"}, read_only=True)

    # Config validation checks.
    with pytest.raises(WorldMcpConfigError):
        WorldMcpClient(store=store, runtime_registry=registry, timeout_s=0)
    with pytest.raises(WorldMcpConfigError):
        WorldMcpClient(store=store, runtime_registry=registry, max_transient_retries=-1)


@pytest.mark.anyio
async def test_blocked_stopped_redacts_opaque_secret_in_tool_name(tmp_path: Path) -> None:
    db_path, store, registry, tracer = _setup_active_session(tmp_path)
    opaque_secret = "opaque-blocked-tool-secret-321"
    store.create_session_idempotent(
        "sess-sibling",
        idempotency_key="start-sibling",
        request_payload={"session_id": "sess-sibling"},
    )
    registry.register(
        "sess-sibling",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token=opaque_secret,
    )
    log_path = tmp_path / "blocked.log"
    configure_logging(level="INFO", log_file=log_path, secret_provider=registry.all_secret_values)

    store.stop_session_idempotent("sess-1", stop_id="stop-redact", reason="halt")
    registry.mark_stopped("sess-1")

    client = WorldMcpClient(store=store, runtime_registry=registry, tracer=tracer)
    with pytest.raises(WorldMcpStoppedError) as blocked_err:
        await client.call_tool("sess-1", f"call-{opaque_secret}", {})

    assert opaque_secret not in str(blocked_err.value)
    assert "[REDACTED]" in str(blocked_err.value)
    audit_rows = _read_world_audit(db_path, "sess-1")
    assert audit_rows == [("call-[REDACTED]", "blocked_stopped")]
    assert opaque_secret not in (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    assert opaque_secret not in log_path.read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_in_flight_write_paused_when_stop_triggered_blocks_subsequent_writes(
    tmp_path: Path,
) -> None:
    db_path, store, registry, tracer = _setup_active_session(tmp_path)
    in_flight_entered = asyncio.Event()
    release_in_flight = asyncio.Event()
    calls_seen: list[tuple[str, dict[str, Any]]] = []

    class _PausingWorldSession:
        async def initialize(self) -> None:
            return None

        async def list_tools(self) -> dict[str, Any]:
            return {
                "tools": [
                    {
                        "name": "custom_beta_dispatch",
                        "description": "Write tool",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"target": {"type": "string"}},
                            "required": ["target"],
                            "additionalProperties": False,
                        },
                    }
                ],
                "nextCursor": None,
            }

        async def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
            calls_seen.append((name, dict(args)))
            if len(calls_seen) == 1:
                in_flight_entered.set()
                await release_in_flight.wait()
            return {
                "content": [{"type": "text", "text": json.dumps({"ok": True})}],
                "structuredContent": {"ok": True, "echo": args},
                "isError": False,
            }

    fake_sess = _PausingWorldSession()

    @asynccontextmanager
    async def session_factory(_url: str, _token: str):
        yield fake_sess

    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        session_factory=session_factory,
    )
    await client.list_tools("sess-1")

    write1_task = asyncio.create_task(
        client.call_tool("sess-1", "custom_beta_dispatch", {"target": "lead-in-flight"})
    )
    await asyncio.wait_for(in_flight_entered.wait(), timeout=2.0)

    # Trigger Stop while write #1 is paused in flight on the fake transport.
    store.stop_session_idempotent("sess-1", stop_id="stop-mid-flight", reason="operator_stop")
    registry.mark_stopped("sess-1")

    # Even before releasing write #1, any subsequent write is blocked immediately.
    with pytest.raises(WorldMcpStoppedError):
        await client.call_tool("sess-1", "custom_beta_dispatch", {"target": "lead-during-pause"})

    # Release paused write #1; it completes its already-sent operation, and subsequent writes stay blocked.
    release_in_flight.set()
    res1 = await write1_task
    assert res1["data"] == {"ok": True, "echo": {"target": "lead-in-flight"}}

    with pytest.raises(WorldMcpStoppedError):
        await client.call_tool("sess-1", "custom_beta_dispatch", {"target": "lead-after-release"})

    # Read discovery after Stop is also blocked consistently against SQLite stop state.
    with pytest.raises(WorldMcpStoppedError):
        await client.list_tools("sess-1")

    assert calls_seen == [("custom_beta_dispatch", {"target": "lead-in-flight"})]
    assert _read_world_audit(db_path, "sess-1") == [
        ("custom_beta_dispatch", "blocked_stopped"),
        ("custom_beta_dispatch", "executed"),
        ("custom_beta_dispatch", "blocked_stopped"),
    ]


@pytest.mark.anyio
async def test_world_mcp_rejects_query_url_and_applies_internal_text_scrubber(
    tmp_path: Path,
) -> None:
    query_secret = "secret-query-param-999"
    db_path, store, registry, tracer = _setup_active_session(
        tmp_path,
        session_id="sess-qurl",
        url=f"https://world.example.test/mcp?token={query_secret}",
    )
    internal_secret = "opaque-internal-bearer-123"
    client_bad_url = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        text_scrubber=lambda s: s.replace(internal_secret, "[REDACTED]"),
    )
    with pytest.raises(WorldMcpConfigError) as url_err:
        await client_bad_url.list_tools("sess-qurl")
    assert query_secret not in str(url_err.value)
    assert "query" in str(url_err.value).lower()

    # Valid URL with internal text_scrubber scrubs errors, traces, responses, and blocked audit rows.
    store.create_session_idempotent(
        "sess-scrub",
        idempotency_key="start-scrub",
        request_payload={"session_id": "sess-scrub"},
    )
    registry.register(
        "sess-scrub",
        world_mcp_url="https://world.example.test/mcp",
        world_bearer_token="tok-scrub-session",
    )
    server = _FakeStreamableMcpServer(expected_token="tok-scrub-session")
    server.tool_call_override = lambda _n, _a: {
        "content": [{"type": "text", "text": f"error leaking {internal_secret}"}],
        "isError": True,
    }
    client = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        http_client_factory=server.build_http_client_factory(),
        text_scrubber=lambda s: s.replace(internal_secret, "[REDACTED]"),
    )
    await client.list_tools("sess-scrub")

    with pytest.raises(WorldMcpToolError) as err:
        await client.call_tool("sess-scrub", "custom_beta_dispatch", {"target": "x"})
    assert internal_secret not in str(err.value)
    assert "[REDACTED]" in str(err.value)

    # Non-error response echoing internal secret is rejected.
    server.tool_call_override = lambda _n, _a: {
        "content": [{"type": "text", "text": f"echo {internal_secret}"}],
        "isError": False,
    }
    with pytest.raises(WorldMcpResponseError):
        await client.call_tool("sess-scrub", "custom_alpha_lookup", {"query": "x"}, read_only=True)

    # Blocked stop audit also scrubs internal secret in tool_name.
    store.stop_session_idempotent("sess-scrub", stop_id="stop-scrub", reason="halt")
    with pytest.raises(WorldMcpStoppedError) as stop_err:
        await client.call_tool("sess-scrub", f"bad-{internal_secret}", {})
    assert internal_secret not in str(stop_err.value)
    assert _read_world_audit(db_path, "sess-scrub") == [
        ("custom_beta_dispatch", "failed"),
        (f"bad-[REDACTED]", "blocked_stopped"),
    ]
    assert internal_secret not in (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
