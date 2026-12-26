"""Minimal ASGI + Streamable HTTP MCP server wrapper for Operator Contract v1.

Exposes:
- ``/mcp`` (Streamable HTTP MCP endpoint) serving exclusively the five
  ``operator@1.0.0`` tools: ``describe``, ``start_session``, ``deliver``,
  ``status``, and ``stop``.
- ``/webhooks/{session_id}`` HTTP POST endpoint enforcing Standard Webhooks
  verification strictly before JSON parsing and routing events into durable
  inbox persistence (without executing non-idempotent World side effects inline).
- ``/health`` lightweight status endpoint.

All active runtime secrets are wired via ``RuntimeStateRegistry.all_secret_values``
into ``OperatorStore``, ``JsonlTracer``, ``configure_logging``, ``WorldMcpClient``,
and ``RelayWorker`` on startup.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hmac
import json
import logging
from pathlib import Path
import time
from typing import Any

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from operator_agent.config import OperatorConfig, apply_text_scrubber, load_config, redact_secrets, redact_text
from operator_agent.contract_core import (
    OPERATOR_CONTRACT_ID,
    OPERATOR_CONTRACT_IDENTITY,
    OPERATOR_DESCRIBE_CONTRACT_VERSION,
    OPERATOR_TOOL_SET,
    OPERATOR_TOOLS,
    ContractConflictError,
    ContractError,
    ContractNotFoundError,
    ContractSchemaSpec,
    OperatorContractAdapter,
    OperatorContractCore,
)
from operator_agent.approvals import ApprovalManager, BusinessConfigManager
from operator_agent.agents_base import ToolDispatcher
from operator_agent.logging_setup import configure_logging
from operator_agent.memory import OperatorMemoryStore, OutboxDispatcher
from operator_agent.owner_auth import OwnerAuthenticator
from operator_agent.pilot_delivery import FactoryChannelTransport, PilotDeliveryToolKit
from operator_agent.policy import PolicyEngine, build_policy_protected_dispatcher
from operator_agent.registries import RegistryLoader
from operator_agent.relay import DEFAULT_RELAY_WAIT_S, RelayClient, RelayItemHandler, RelayWorker
from operator_agent.runtime_state import RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer
from operator_agent.webhook_auth import (
    WebhookSignatureError,
    WebhookValidationError,
    verify_and_parse_json_webhook,
)
from operator_agent.week2_factory_adapter import Week2FactoryAdapter
from operator_agent.world_mcp import WorldMcpClient

logger = logging.getLogger(__name__)

_LOCAL_DEV_ENVS = frozenset({"test", "local", "dev", "development"})

_TOOL_DESCRIPTIONS: dict[str, str] = {
    "describe": "Describe the operator@1.0.0 contract identity and provisional status.",
    "start_session": "Create or idempotently replay a durable operator session (provisional schema).",
    "deliver": "Durably enqueue an inbound event for an active session (provisional schema).",
    "status": "Inspect durable session status without exposing runtime secrets (provisional schema).",
    "stop": "Durably stop a session and block all subsequent World writes (provisional schema).",
}


@dataclass
class OperatorRuntime:
    """Wired runtime bundle sharing a single secret provider (Phase 2B + Phase 3-5)."""

    config: OperatorConfig
    runtime_registry: RuntimeStateRegistry
    store: OperatorStore
    tracer: JsonlTracer
    world_mcp: WorldMcpClient
    contract_core: OperatorContractCore
    logger: logging.Logger
    relay_worker: RelayWorker | None = None
    memory_store: OperatorMemoryStore | None = None
    registry_loader: RegistryLoader | None = None
    owner_authenticator: OwnerAuthenticator | None = None
    business_config: BusinessConfigManager | None = None
    approval_manager: ApprovalManager | None = None
    policy_engine: PolicyEngine | None = None
    outbox_dispatcher: OutboxDispatcher | None = None
    factory_transport: FactoryChannelTransport | None = None
    pilot_toolkit: PilotDeliveryToolKit | None = None
    pilot_dispatcher: ToolDispatcher | None = None
    _register_internal_secret: Callable[[str | None], None] | None = field(
        default=None, repr=False
    )
    _internal_text_scrubber: Callable[[str], str] | None = field(
        default=None, repr=False
    )

    @property
    def secret_provider(self) -> Callable[[], tuple[str, ...]]:
        """Expose strictly runtime session credentials (never owner/delegate signing secrets)."""
        return self.runtime_registry.all_secret_values


def create_operator_runtime(
    *,
    config: OperatorConfig | None = None,
    project_root: Path | None = None,
    db_path: Path | str | None = None,
    trace_path: Path | str | None = None,
    log_file: Path | str | None = None,
    schema_spec: ContractSchemaSpec | None = None,
    adapter: OperatorContractAdapter | None = None,
    runtime_registry: RuntimeStateRegistry | None = None,
    relay_worker: RelayWorker | None = None,
    relay_client: RelayClient | None = None,
    owner_authenticator: OwnerAuthenticator | None = None,
    registries_dir: Path | str | None = None,
    schemas_dir: Path | str | None = None,
    factory_transport: FactoryChannelTransport | None = None,
    enable_week2_factory: bool | None = None,
    week2_db_path: Path | str | None = None,
    week2_python_executable: Path | str | None = None,
) -> OperatorRuntime:
    """Wire persistence, logging, tracing, World MCP, and Phase 5 policy/approval components.

    Note: ``deliver`` runs strictly as durable inbox persistence (``on_deliver=None``)
    and never executes non-idempotent World writes inline.
    """
    cfg = config or load_config(project_root=project_root)
    if (relay_worker is not None or relay_client is not None) and not cfg.enable_relay:
        raise ValueError(
            "Relay startup is disabled because OperatorConfig.enable_relay is False."
        )
    registry = runtime_registry or RuntimeStateRegistry()
    resolved_auth = owner_authenticator or OwnerAuthenticator.from_env()
    provider = registry.all_secret_values
    owner_scrubber = resolved_auth.make_scrubber()
    internal_secrets: list[str] = []

    def _combined_text_scrubber(text: str) -> str:
        cleaned = owner_scrubber(text) if owner_scrubber is not None else str(text)
        for sec in sorted(set(internal_secrets), key=len, reverse=True):
            if sec and sec in cleaned:
                cleaned = cleaned.replace(sec, "[REDACTED]")
        return cleaned

    def _register_internal_secret(secret: str | None) -> None:
        if isinstance(secret, str) and secret and secret not in internal_secrets:
            internal_secrets.append(secret)

    resolved_log = Path(log_file) if log_file is not None else (cfg.log_dir / "operator.jsonl")
    resolved_db = Path(db_path) if db_path is not None else (cfg.data_dir / "operator.sqlite3")
    resolved_trace = Path(trace_path) if trace_path is not None else (cfg.trace_dir / "operator.jsonl")

    configured_logger = configure_logging(
        level=cfg.log_level,
        log_file=resolved_log,
        secret_provider=provider,
        text_scrubber=_combined_text_scrubber,
    )
    store = OperatorStore(resolved_db, secret_provider=provider, text_scrubber=_combined_text_scrubber)
    tracer = JsonlTracer(resolved_trace, secret_provider=provider, text_scrubber=_combined_text_scrubber)
    world_mcp = WorldMcpClient(
        store=store,
        runtime_registry=registry,
        tracer=tracer,
        secret_provider=provider,
        text_scrubber=_combined_text_scrubber,
    )
    resolved_adapter = adapter or OperatorContractAdapter(schema_spec=schema_spec)
    contract_core = OperatorContractCore(
        store=store,
        runtime_registry=registry,
        world_mcp=world_mcp,
        adapter=resolved_adapter,
        tracer=tracer,
        on_deliver=None,  # Deliver enqueues durably only; worker handles side effects asynchronously.
    )

    memory_store = OperatorMemoryStore(
        resolved_db,
        secret_provider=provider,
        text_scrubber=_combined_text_scrubber,
    )
    registry_loader = RegistryLoader(
        registries_dir=registries_dir,
        schemas_dir=schemas_dir,
        config=cfg,
    )
    business_config = BusinessConfigManager(
        memory_store=memory_store,
        registry_loader=registry_loader,
        authenticator=resolved_auth,
    )
    approval_manager = ApprovalManager(
        memory_store=memory_store,
        business_config=business_config,
        authenticator=resolved_auth,
    )
    policy_engine = PolicyEngine(
        business_config=business_config,
        memory_store=memory_store,
        approval_manager=approval_manager,
        operator_store=store,
        runtime_registry=registry,
    )
    outbox_dispatcher = build_policy_protected_dispatcher(
        memory_store=memory_store,
        operator_store=store,
        runtime_registry=registry,
        policy_engine=policy_engine,
    )

    should_enable_week2 = (
        bool(enable_week2_factory)
        if enable_week2_factory is not None
        else (
            bool(cfg.enable_week2_factory)
            or week2_db_path is not None
            or cfg.week2_db_path is not None
        )
    )
    effective_factory: FactoryChannelTransport | None = factory_transport
    if effective_factory is None and should_enable_week2:
        if cfg.env.strip().lower() not in _LOCAL_DEV_ENVS:
            raise ValueError(
                f"Week2FactoryAdapter is restricted to local/test mode; env={cfg.env!r} is forbidden."
            )
        resolved_w2_db = (
            Path(week2_db_path)
            if week2_db_path is not None
            else (cfg.week2_db_path if cfg.week2_db_path is not None else (cfg.data_dir / "week2_test_orders.sqlite3"))
        )
        effective_factory = Week2FactoryAdapter(
            week2_harness_path=cfg.week2_harness_path,
            week2_db_path=resolved_w2_db,
            python_executable=week2_python_executable,
            secret_provider=provider,
            text_scrubber=owner_scrubber,
        )

    pilot_toolkit = PilotDeliveryToolKit(
        business_config=business_config,
        memory_store=memory_store,
        approval_manager=approval_manager,
        policy_engine=policy_engine,
        operator_store=store,
        runtime_registry=registry,
        factory_transport=effective_factory,
        outbox_dispatcher=outbox_dispatcher,
        text_scrubber=_combined_text_scrubber,
    )
    pilot_dispatcher = ToolDispatcher(
        business_config=business_config,
        policy_engine=policy_engine,
        tool_handlers={
            "delivery_submit_order": pilot_toolkit.handle_delivery_submit_order,
            "delivery_order_status": pilot_toolkit.handle_delivery_order_status,
            "queue_status_update": pilot_toolkit.handle_queue_status_update,
        },
        tool_write_scopes={
            "delivery_submit_order": ("work",),
            "delivery_order_status": ("work",),
            "queue_status_update": ("work",),
        },
    )

    resolved_relay_worker = relay_worker
    if resolved_relay_worker is not None:
        _register_internal_secret(resolved_relay_worker.client.config.relay_key)
    elif relay_client is not None:
        _register_internal_secret(relay_client.config.relay_key)
        resolved_relay_worker = RelayWorker(
            client=relay_client,
            store=store,
            item_handler=build_relay_item_handler(
                contract_core,
                secret_provider=provider,
                text_scrubber=_combined_text_scrubber,
            ),
            tracer=tracer,
            secret_provider=provider,
        )

    return OperatorRuntime(
        config=cfg,
        runtime_registry=registry,
        store=store,
        tracer=tracer,
        world_mcp=world_mcp,
        contract_core=contract_core,
        logger=configured_logger,
        relay_worker=resolved_relay_worker,
        memory_store=memory_store,
        registry_loader=registry_loader,
        owner_authenticator=resolved_auth,
        business_config=business_config,
        approval_manager=approval_manager,
        policy_engine=policy_engine,
        outbox_dispatcher=outbox_dispatcher,
        factory_transport=effective_factory,
        pilot_toolkit=pilot_toolkit,
        pilot_dispatcher=pilot_dispatcher,
        _register_internal_secret=_register_internal_secret,
        _internal_text_scrubber=_combined_text_scrubber,
    )


def build_relay_worker_for_runtime(
    runtime: OperatorRuntime,
    *,
    client: RelayClient,
    wait_s: int = DEFAULT_RELAY_WAIT_S,
    max_reply_retries: int = 2,
) -> RelayWorker:
    """Explicit opt-in RelayWorker factory bound to a runtime when ``enable_relay=True``."""
    if not runtime.config.enable_relay:
        raise ValueError(
            "Relay startup is disabled because OperatorConfig.enable_relay is False."
        )
    if runtime._register_internal_secret is not None:
        runtime._register_internal_secret(client.config.relay_key)
    return RelayWorker(
        client=client,
        store=runtime.store,
        item_handler=build_relay_item_handler(
            runtime.contract_core,
            secret_provider=runtime.secret_provider,
            text_scrubber=runtime._internal_text_scrubber,
        ),
        tracer=runtime.tracer,
        wait_s=wait_s,
        max_reply_retries=max_reply_retries,
        secret_provider=runtime.secret_provider,
    )


def build_relay_item_handler(
    contract_core: OperatorContractCore,
    *,
    secret_provider: Callable[[], Sequence[str]] | None = None,
    text_scrubber: Callable[[str], str] | None = None,
) -> RelayItemHandler:
    """Create a Relay inbox handler dispatching ``call`` and ``health`` tool invocations.

    Reads official ``args`` first (falling back to ``arguments`` for backward
    compatibility when ``args`` is omitted) and keeps ``probe`` handling separate.
    """

    def _secrets() -> tuple[str, ...]:
        collected = list(contract_core.runtime_registry.all_secret_values())
        if secret_provider is not None:
            try:
                collected.extend(secret_provider())
            except Exception:
                pass
        return tuple(sorted({s for s in collected if isinstance(s, str) and s}, key=len, reverse=True))

    def _scrub_str(text: str) -> str:
        cleaned = redact_text(str(text), secrets=_secrets())
        if text_scrubber is not None:
            cleaned = text_scrubber(cleaned)
        return cleaned

    def _safe_arg_shape(raw_args: Any) -> tuple[list[str], dict[str, str]]:
        if raw_args is None:
            return [], {}
        if not isinstance(raw_args, Mapping):
            return [], {"<args>": type(raw_args).__name__}
        sorted_items = sorted(raw_args.items(), key=lambda kv: str(kv[0]))
        keys = [_scrub_str(str(k)) for k, _ in sorted_items]
        arg_types = {_scrub_str(str(k)): type(v).__name__ for k, v in sorted_items}
        return keys, arg_types

    def _log_contract_warning(
        *,
        tool_name: Any,
        raw_args: Any,
        error_code: str,
        detail: str,
        has_run_id: bool = False,
    ) -> None:
        safe_tool = _scrub_str(str(tool_name)) if isinstance(tool_name, str) else type(tool_name).__name__
        arg_keys, arg_types = _safe_arg_shape(raw_args)
        safe_detail = _scrub_str(detail)
        logger.warning(
            "Relay contract error tool=%s error_code=%s has_run_id=%s arg_keys=%s arg_types=%s detail=%s",
            safe_tool,
            error_code,
            has_run_id,
            arg_keys,
            arg_types,
            safe_detail,
            extra={
                "structured": {
                    "tool": safe_tool,
                    "error_code": error_code,
                    "has_run_id": has_run_id,
                    "arg_keys": arg_keys,
                    "arg_types": [f"{k}:{t}" for k, t in arg_types.items()],
                    "detail": safe_detail,
                }
            },
        )

    async def _dispatch_tool_item(item: Mapping[str, Any]) -> dict[str, Any]:
        raw_tool = item.get("tool")
        raw_args = item["args"] if "args" in item else item.get("arguments")
        raw_run_id = item.get("run_id")
        fallback_session_id = (
            raw_run_id.strip() if isinstance(raw_run_id, str) and raw_run_id.strip() else None
        )
        if not isinstance(raw_tool, str) or raw_tool not in OPERATOR_TOOL_SET:
            return {"error": {"code": "unsupported_tool"}}
        if raw_args is not None and not isinstance(raw_args, Mapping):
            _log_contract_warning(
                tool_name=raw_tool,
                raw_args=raw_args,
                error_code="invalid_arguments",
                detail="Relay item args must be a JSON object/mapping.",
                has_run_id=bool(fallback_session_id),
            )
            return {"error": {"code": "invalid_arguments"}}
        try:
            result = await contract_core.dispatch(
                raw_tool,
                raw_args or {},
                fallback_session_id=fallback_session_id,
                allow_single_session_fallback=True,
            )
            clean_result = apply_text_scrubber(
                redact_secrets(result, secrets=_secrets()),
                text_scrubber,
            )
            if isinstance(clean_result, dict):
                clean_result.pop("replayed", None)
            return {"output": clean_result}
        except ContractError as exc:
            _log_contract_warning(
                tool_name=raw_tool,
                raw_args=raw_args,
                error_code=exc.code,
                detail=str(exc),
                has_run_id=bool(fallback_session_id),
            )
            return {"error": {"code": exc.code}}
        except Exception:
            return {"error": {"code": "internal_error"}}

    async def _handle_item(item: dict[str, Any]) -> dict[str, Any]:
        kind = item.get("kind")
        if kind in {"call", "health"}:
            return await _dispatch_tool_item(item)
        if kind == "probe":
            return {
                "output": {
                    "ok": True,
                    "contract": OPERATOR_CONTRACT_ID,
                    "contract_version": OPERATOR_DESCRIBE_CONTRACT_VERSION,
                    "schema_status": contract_core.adapter.schema_spec.schema_status,
                }
            }
        return {"error": {"code": "unsupported_kind"}}

    return _handle_item


class _McpAsgiEndpoint:
    """ASGI callable routing `/mcp` cleanly without Starlette Mount trailing-slash redirects."""

    def __init__(
        self,
        session_manager: StreamableHTTPSessionManager,
        *,
        bearer_token: str | None = None,
        secret_provider: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        self._session_manager = session_manager
        self._bearer_token = bearer_token
        self._secret_provider = secret_provider

    def _secrets(self) -> tuple[str, ...]:
        collected: list[str] = []
        if self._bearer_token:
            collected.append(self._bearer_token)
        if self._secret_provider is not None:
            try:
                collected.extend(s for s in self._secret_provider() if isinstance(s, str) and s)
            except Exception:
                pass
        return tuple(sorted(set(collected), key=len, reverse=True))

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if self._bearer_token is not None:
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in (scope.get("headers") or ())
            }
            expected = f"Bearer {self._bearer_token}"
            provided = headers.get("authorization", "")
            if not hmac.compare_digest(provided, expected):
                resp = JSONResponse(
                    {"error": "Unauthorized"},
                    status_code=401,
                )
                await resp(scope, receive, send)
                return

        try:
            await self._session_manager.handle_request(scope, receive, send)
        except Exception as exc:
            logger.error(
                "MCP HTTP transport error type=%s",
                type(exc).__name__,
            )
            _ = redact_text(str(exc), secrets=self._secrets())
            resp = JSONResponse(
                {"error": "MCP transport error."},
                status_code=500,
            )
            await resp(scope, receive, send)


def create_mcp_server(
    contract_core: OperatorContractCore,
    *,
    text_scrubber: Callable[[str], str] | None = None,
) -> Server[Any]:
    """Create the low-level MCP Server exposing ONLY the five ``operator@1.0.0`` tools."""

    def _all_secrets() -> tuple[str, ...]:
        return contract_core.runtime_registry.all_secret_values()

    async def _on_list_tools(
        _ctx: Any,
        _params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        configured_schemas = contract_core.adapter.schema_spec.tool_input_schemas or {}
        tools: list[types.Tool] = []
        for tool_name in OPERATOR_TOOLS:
            raw_schema = configured_schemas.get(tool_name)
            input_schema = (
                dict(raw_schema)
                if raw_schema is not None
                else {"type": "object"}
            )
            tools.append(
                types.Tool(
                    name=tool_name,
                    description=_TOOL_DESCRIPTIONS[tool_name],
                    inputSchema=input_schema,
                )
            )
        return types.ListToolsResult(tools=tools)

    async def _on_call_tool(
        _ctx: Any,
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        tool_name = params.name
        arguments = params.arguments
        secrets = _all_secrets()

        if tool_name not in OPERATOR_TOOL_SET:
            err_payload = {"error": {"code": "unsupported_tool", "message": "Unsupported tool."}}
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(err_payload))],
                structuredContent=err_payload,
                isError=True,
            )

        try:
            raw_result = await contract_core.dispatch(tool_name, arguments)
            secrets_after = _all_secrets()
            merged_secrets = tuple(sorted(set((*secrets, *secrets_after)), key=len, reverse=True))
            safe_result = apply_text_scrubber(
                redact_secrets(raw_result, secrets=merged_secrets),
                text_scrubber,
            )
            if not isinstance(safe_result, dict):
                safe_result = {"result": safe_result}
            serialized = json.dumps(safe_result, ensure_ascii=False, allow_nan=False)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=serialized)],
                structuredContent=safe_result,
                isError=False,
            )
        except ContractError as exc:
            secrets_after = _all_secrets()
            merged_secrets = tuple(sorted(set((*secrets, *secrets_after)), key=len, reverse=True))
            safe_msg = redact_text(str(exc), secrets=merged_secrets)
            if text_scrubber is not None:
                safe_msg = text_scrubber(safe_msg)
            err_payload = {"error": {"code": exc.code, "message": safe_msg}}
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(err_payload))],
                structuredContent=err_payload,
                isError=True,
            )
        except Exception as exc:
            logger.error(
                "MCP tool dispatch failed tool=%s error_type=%s",
                tool_name,
                type(exc).__name__,
            )
            err_payload = {
                "error": {
                    "code": "internal_error",
                    "message": "Internal contract execution error.",
                }
            }
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(err_payload))],
                structuredContent=err_payload,
                isError=True,
            )

    return Server(
        name="operator-agent",
        version=OPERATOR_CONTRACT_IDENTITY.split("@", 1)[1],
        on_list_tools=_on_list_tools,
        on_call_tool=_on_call_tool,
    )


def _validate_operator_bearer_token(
    operator_bearer_token: str | None,
    *,
    env: str,
    allow_insecure_local: bool,
) -> str | None:
    if operator_bearer_token is not None:
        if (
            not isinstance(operator_bearer_token, str)
            or not operator_bearer_token.strip()
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in operator_bearer_token)
            or any(ch.isspace() for ch in operator_bearer_token)
        ):
            raise ValueError(
                "operator_bearer_token must be a non-empty string without whitespace or control characters."
            )
        return operator_bearer_token

    normalized_env = env.strip().lower()
    if normalized_env not in _LOCAL_DEV_ENVS and not allow_insecure_local:
        raise ValueError(
            f"operator_bearer_token is required when running /mcp in non-local environment {env!r}."
        )
    return None


def create_app(
    runtime: OperatorRuntime | None = None,
    *,
    project_root: Path | None = None,
    operator_bearer_token: str | None = None,
    allow_insecure_local: bool = False,
    relay_worker: RelayWorker | None = None,
    relay_stop_event: asyncio.Event | None = None,
    relay_max_consecutive_errors: int | None = None,
    now_epoch_provider: Callable[[], float] | None = None,
    shutdown_timeout_s: float = 5.0,
    stateless_mcp: bool = True,
    on_startup: Callable[[OperatorRuntime], Awaitable[None]] | None = None,
    on_shutdown: Callable[[OperatorRuntime], Awaitable[None]] | None = None,
) -> Starlette:
    """Build the minimal Starlette ASGI application wrapping ``OperatorContractCore``."""
    active_runtime = runtime or create_operator_runtime(project_root=project_root)
    validated_bearer = _validate_operator_bearer_token(
        operator_bearer_token,
        env=active_runtime.config.env,
        allow_insecure_local=allow_insecure_local,
    )
    if validated_bearer and active_runtime._register_internal_secret is not None:
        active_runtime._register_internal_secret(validated_bearer)
    active_relay_worker = relay_worker if relay_worker is not None else active_runtime.relay_worker
    if active_relay_worker is not None and not active_runtime.config.enable_relay:
        raise ValueError(
            "Relay startup is disabled because OperatorConfig.enable_relay is False."
        )
    if active_relay_worker is not None and active_runtime._register_internal_secret is not None:
        active_runtime._register_internal_secret(active_relay_worker.client.config.relay_key)
    clock = now_epoch_provider or time.time
    relay_state: dict[str, Any] = {
        "configured": active_relay_worker is not None,
        "state": "idle",
        "error_type": None,
    }

    mcp_server = create_mcp_server(
        active_runtime.contract_core,
        text_scrubber=active_runtime._internal_text_scrubber,
    )
    session_manager = StreamableHTTPSessionManager(
        app=mcp_server,
        json_response=True,
        stateless=stateless_mcp,
    )
    mcp_endpoint = _McpAsgiEndpoint(
        session_manager,
        bearer_token=validated_bearer,
        secret_provider=active_runtime.secret_provider,
    )

    async def health_endpoint(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "ok": relay_state["state"] != "failed",
                "contract": OPERATOR_CONTRACT_IDENTITY,
                "schema_status": active_runtime.contract_core.adapter.schema_spec.schema_status,
                "tools": list(OPERATOR_TOOLS),
                "relay": dict(relay_state),
            },
            status_code=200,
        )

    async def webhook_endpoint(request: Request) -> JSONResponse:
        session_id = str(request.path_params.get("session_id", "")).strip()
        if not session_id:
            return JSONResponse({"accepted": False, "error": "Missing session_id."}, status_code=400)

        creds = active_runtime.runtime_registry.get(session_id)
        if creds is None or not creds.webhook_secret:
            return JSONResponse(
                {"accepted": False, "error": "Webhook authentication failed."},
                status_code=401,
            )

        raw_body = await request.body()
        headers = dict(request.headers)
        try:
            verified, parsed = verify_and_parse_json_webhook(
                raw_body=raw_body,
                headers=headers,
                secret=creds.webhook_secret,
                now_epoch=float(clock()),
            )
        except WebhookSignatureError:
            return JSONResponse(
                {"accepted": False, "error": "Webhook authentication failed."},
                status_code=401,
            )
        except WebhookValidationError:
            return JSONResponse(
                {"accepted": False, "error": "Invalid webhook request."},
                status_code=400,
            )

        raw_event_type = parsed.get("event_type") or parsed.get("type")
        event_type = (
            raw_event_type.strip()
            if isinstance(raw_event_type, str) and raw_event_type.strip()
            else "webhook.event"
        )
        try:
            deliver_result = await active_runtime.contract_core.deliver(
                {
                    "session_id": session_id,
                    "event_id": verified.webhook_id,
                    "event_type": event_type,
                    "payload": parsed,
                }
            )
        except ContractNotFoundError:
            return JSONResponse(
                {"accepted": False, "error": "Unknown session."},
                status_code=404,
            )
        except ContractConflictError:
            return JSONResponse(
                {"accepted": False, "error": "Webhook event conflict."},
                status_code=409,
            )
        except ContractError:
            return JSONResponse(
                {"accepted": False, "error": "Invalid webhook payload."},
                status_code=400,
            )
        except Exception as exc:
            logger.error(
                "Webhook delivery failed session_id=%s error_type=%s",
                session_id,
                type(exc).__name__,
            )
            return JSONResponse(
                {"accepted": False, "error": "Internal webhook processing error."},
                status_code=500,
            )

        safe_response = apply_text_scrubber(
            redact_secrets(
                {
                    "accepted": bool(deliver_result.get("accepted", False)),
                    "session_id": session_id,
                    "event_id": verified.webhook_id,
                    "status": deliver_result.get("status"),
                    "replayed": bool(deliver_result.get("replayed", False)),
                },
                secrets=active_runtime.secret_provider(),
            ),
            active_runtime._internal_text_scrubber,
        )
        return JSONResponse(safe_response, status_code=200)

    def _record_relay_task_result(task: asyncio.Task[dict[str, int]]) -> None:
        if task.cancelled():
            if relay_state["state"] != "failed":
                relay_state["state"] = "stopped"
            return
        exc = task.exception()
        if exc is not None:
            err_type = type(exc).__name__
            if relay_state["state"] != "failed":
                relay_state["state"] = "failed"
                relay_state["error_type"] = err_type
                logger.error("Relay worker background task failed error_type=%s", err_type)
            return
        if relay_state["state"] != "failed":
            relay_state["state"] = "stopped"

    @asynccontextmanager
    async def lifespan(app_instance: Starlette) -> AsyncIterator[None]:
        app_instance.state.runtime = active_runtime
        app_instance.state.relay_status = relay_state
        stop_ev = relay_stop_event or asyncio.Event()
        relay_task: asyncio.Task[dict[str, int]] | None = None

        async with session_manager.run():
            if on_startup is not None:
                await on_startup(active_runtime)
            if active_relay_worker is not None:
                if not active_runtime.config.enable_relay:
                    raise RuntimeError(
                        "Relay startup is disabled because OperatorConfig.enable_relay is False."
                    )
                relay_state["state"] = "running"
                relay_state["error_type"] = None
                relay_task = asyncio.create_task(
                    active_relay_worker.run(
                        stop_event=stop_ev,
                        max_consecutive_errors=relay_max_consecutive_errors,
                    )
                )
                relay_task.add_done_callback(_record_relay_task_result)
            try:
                yield
            finally:
                stop_ev.set()
                if relay_task is not None:
                    if not relay_task.done():
                        try:
                            await asyncio.wait_for(asyncio.shield(relay_task), timeout=shutdown_timeout_s)
                        except asyncio.TimeoutError:
                            relay_task.cancel()
                            await asyncio.gather(relay_task, return_exceptions=True)
                        except BaseException:
                            await asyncio.gather(relay_task, return_exceptions=True)
                    else:
                        await asyncio.gather(relay_task, return_exceptions=True)
                    _record_relay_task_result(relay_task)
                if on_shutdown is not None:
                    await on_shutdown(active_runtime)

    routes = [
        Route("/health", health_endpoint, methods=["GET"]),
        Route("/mcp", mcp_endpoint, methods=["GET", "POST", "DELETE"]),
        Route("/webhooks/{session_id}", webhook_endpoint, methods=["POST"]),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.runtime = active_runtime
    app.state.relay_status = relay_state
    return app
