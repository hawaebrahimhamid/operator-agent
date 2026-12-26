"""Schema-independent Operator Contract v1 core (``operator@1.0.0``).

Only the five Operator contract tools are supported:
``describe``, ``start_session``, ``deliver``, ``status``, and ``stop``.

All external Sim Hours input/output schemas and field mappings that have not
yet been verified against a live contract schema are isolated inside
``ContractSchemaSpec`` and ``OperatorContractAdapter`` and explicitly marked as
``provisional``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
import json
import logging
from typing import Any

import jsonschema

from operator_agent.config import redact_secrets, redact_text
from operator_agent.runtime_state import (
    LIFECYCLE_STOPPED,
    RuntimeStateError,
    RuntimeStateRegistry,
    sanitize_for_persistence,
)
from operator_agent.store import (
    IdempotencyConflictError,
    OperatorStore,
    SessionNotFoundError,
)
from operator_agent.tracing import JsonlTracer
from operator_agent.world_mcp import WorldMcpClient

logger = logging.getLogger(__name__)

OPERATOR_CONTRACT_ID = "operator"
OPERATOR_CONTRACT_VERSION = "1.0.0"
OPERATOR_DESCRIBE_CONTRACT_VERSION = "1"
OPERATOR_REGISTERED_CONTRACT_VERSION = "1.1.0"
SUPPORTED_CONTRACT_VERSIONS = frozenset(
    {OPERATOR_CONTRACT_VERSION, OPERATOR_REGISTERED_CONTRACT_VERSION}
)
OPERATOR_CONTRACT_IDENTITY = f"{OPERATOR_CONTRACT_ID}@{OPERATOR_CONTRACT_VERSION}"
OPERATOR_SERVICE_NAME = "operator-agent"
OPERATOR_SERVICE_VERSION = "0.1.0"
DELIVER_ALLOWED_STATUSES = frozenset({"handled", "accepted", "deferred", "ignored"})
OPERATOR_TOOLS: tuple[str, ...] = (
    "describe",
    "start_session",
    "deliver",
    "status",
    "stop",
)
OPERATOR_TOOL_SET = frozenset(OPERATOR_TOOLS)


class ContractError(RuntimeError):
    """Base error for Operator Contract v1 dispatching."""

    code: str = "contract_error"


class ContractValidationError(ContractError, ValueError):
    """Raised when tool name or arguments fail validation."""

    code = "invalid_arguments"


class ContractConflictError(ContractError):
    """Raised when an idempotency key or session ID is reused with conflicting data."""

    code = "idempotency_conflict"


class ContractNotFoundError(ContractError):
    """Raised when a session_id cannot be found in durable storage."""

    code = "session_not_found"


class ContractSchemaError(ContractError):
    """Raised when caller-supplied ContractSchemaSpec fails schema verification."""

    code = "schema_mismatch"


def _collect_secrets(
    runtime_registry: RuntimeStateRegistry,
    session_id: str | None = None,
    extra_secrets: tuple[str, ...] = (),
) -> tuple[str, ...]:
    secrets = list(extra_secrets)
    secrets.extend(runtime_registry.all_secret_values())
    if session_id:
        creds = runtime_registry.get(session_id)
        if creds is not None:
            secrets.extend(creds.secret_values())
    return tuple(sorted({s for s in secrets if s}, key=len, reverse=True))


def _scrub(text: str, secrets: tuple[str, ...] = ()) -> str:
    return redact_text(str(text), secrets=secrets)


def _scrub_obj(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    return redact_secrets(value, secrets=secrets)


def _validate_json_mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{field_name} must be a JSON object/mapping.")
    try:
        serialized = json.dumps(dict(value), allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(f"{field_name} must be strictly JSON serializable: {exc}") from None
    if "\x00" in serialized:
        raise ContractValidationError(f"{field_name} must not contain NUL bytes.")
    decoded = json.loads(serialized)
    if not isinstance(decoded, dict):
        raise ContractValidationError(f"{field_name} must decode to a JSON object.")
    return decoded


def _require_non_empty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError(f"{field_name} must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ContractValidationError(f"{field_name} must not contain control characters.")
    return value.strip()


def _first_non_empty_str(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[str | None, str | None]:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), key
    return None, None


def _resolve_session_id(
    arguments: Mapping[str, Any],
    *,
    tool_name: str,
    fallback_session_id: str | None = None,
    fallback_tag: str = "session_id<-relay.run_id",
) -> tuple[str, str | None]:
    has_explicit = ("session_id" in arguments) or ("run_id" in arguments)
    session_id, sid_key = _first_non_empty_str(arguments, ("session_id", "run_id"))
    if session_id is not None:
        _require_non_empty_str(session_id, field_name=sid_key or "session_id")
        provisional_tag = None if sid_key == "session_id" else f"session_id<-{sid_key}"
        return session_id, provisional_tag
    if has_explicit:
        raise ContractValidationError(
            f"{tool_name} requires a non-empty 'session_id' (or provisional alias 'run_id')."
        )
    if fallback_session_id is not None:
        clean_fallback = _require_non_empty_str(fallback_session_id, field_name="relay.run_id")
        return clean_fallback, fallback_tag
    raise ContractValidationError(
        f"{tool_name} requires a non-empty 'session_id' (or provisional alias 'run_id')."
    )


@dataclass(frozen=True)
class StartSessionRequest:
    """Internal canonical representation for ``start_session``."""

    session_id: str
    idempotency_key: str
    request_payload: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    world_mcp_url: str | None = None
    world_bearer_token: str | None = field(default=None, repr=False)
    webhook_secret: str | None = field(default=None, repr=False)
    outbound_secret: str | None = field(default=None, repr=False)
    extra_secrets: tuple[str, ...] = field(default=(), repr=False)
    provisional_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeliverRequest:
    """Internal canonical representation for ``deliver``."""

    session_id: str
    event_id: str
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    provisional_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class StatusRequest:
    """Internal canonical representation for ``status``."""

    session_id: str
    provisional_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class StopRequest:
    """Internal canonical representation for ``stop``."""

    session_id: str
    stop_id: str
    reason: str = "owner_stop"
    provisional_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContractSchemaSpec:
    """Explicit schema boundary for ``operator@1.0.0``.

    Keep ``schema_status="provisional"`` until official Sim Hours JSON schemas
    are verified directly from the platform. Do NOT fabricate ``idempotent_on``,
    ``timeout_ms``, or ``health.expect`` defaults here.
    """

    contract_id: str = OPERATOR_CONTRACT_ID
    contract_version: str = OPERATOR_CONTRACT_VERSION
    schema_status: str = "provisional"
    tool_input_schemas: Mapping[str, Mapping[str, Any]] | None = None
    tool_output_schemas: Mapping[str, Mapping[str, Any]] | None = None
    verified_describe_extensions: Mapping[str, Any] | None = None
    notes: str = (
        "PROVISIONAL: external Sim Hours operator@1.0.0 input/output schemas "
        "and field names have not yet been verified."
    )

    def __post_init__(self) -> None:
        if self.contract_id != OPERATOR_CONTRACT_ID or self.contract_version not in SUPPORTED_CONTRACT_VERSIONS:
            raise ContractValidationError(
                f"Unsupported contract {self.contract_id}@{self.contract_version}; "
                f"supported versions: {', '.join(sorted(SUPPORTED_CONTRACT_VERSIONS))}."
            )
        if self.schema_status not in {"provisional", "verified"}:
            raise ContractValidationError("schema_status must be 'provisional' or 'verified'.")


class OperatorContractAdapter:
    """Translates external tool payloads to/from canonical Operator Core requests.

    Any fallback alias resolution performed when ``schema_status == 'provisional'``
    is explicitly flagged via ``provisional_fields`` rather than disguised as an
    official Sim Hours contract.
    """

    def __init__(
        self,
        schema_spec: ContractSchemaSpec | None = None,
        *,
        start_session_parser: Callable[[dict[str, Any]], StartSessionRequest] | None = None,
        deliver_parser: Callable[[dict[str, Any]], DeliverRequest] | None = None,
        status_parser: Callable[[dict[str, Any]], StatusRequest] | None = None,
        stop_parser: Callable[[dict[str, Any]], StopRequest] | None = None,
    ) -> None:
        self.schema_spec = schema_spec or ContractSchemaSpec()
        self._start_session_parser = start_session_parser
        self._deliver_parser = deliver_parser
        self._status_parser = status_parser
        self._stop_parser = stop_parser

    def validate_input(self, tool_name: str, arguments: Mapping[str, Any] | None) -> dict[str, Any]:
        if tool_name not in OPERATOR_TOOL_SET:
            raise ContractValidationError(
                f"Unsupported Operator tool {tool_name!r}; expected one of {list(OPERATOR_TOOLS)}."
            )
        clean_args = {} if arguments is None else _validate_json_mapping(arguments, field_name=f"{tool_name}.arguments")

        schemas = self.schema_spec.tool_input_schemas
        if schemas is not None and tool_name in schemas:
            try:
                jsonschema.validate(instance=clean_args, schema=dict(schemas[tool_name]))
            except jsonschema.ValidationError as exc:
                raise ContractSchemaError(
                    f"Input for {tool_name!r} failed configured ContractSchemaSpec: {exc.message}"
                ) from None
            except jsonschema.SchemaError as exc:
                raise ContractSchemaError(
                    f"Invalid input schema configured for {tool_name!r}: {exc.message}"
                ) from None
        return clean_args

    def validate_output(self, tool_name: str, output: Mapping[str, Any]) -> dict[str, Any]:
        clean_output = _validate_json_mapping(output, field_name=f"{tool_name}.output")
        schemas = self.schema_spec.tool_output_schemas
        if schemas is not None and tool_name in schemas:
            try:
                jsonschema.validate(instance=clean_output, schema=dict(schemas[tool_name]))
            except jsonschema.ValidationError as exc:
                raise ContractSchemaError(
                    f"Output for {tool_name!r} failed configured ContractSchemaSpec: {exc.message}"
                ) from None
            except jsonschema.SchemaError as exc:
                raise ContractSchemaError(
                    f"Invalid output schema configured for {tool_name!r}: {exc.message}"
                ) from None
        return clean_output

    def parse_start_session(self, arguments: dict[str, Any]) -> StartSessionRequest:
        if self._start_session_parser is not None:
            return self._start_session_parser(arguments)

        # PROVISIONAL default adapter extraction until official schema is verified.
        provisional: list[str] = []
        session_id, sid_key = _first_non_empty_str(arguments, ("session_id", "run_id"))
        if session_id is None:
            raise ContractValidationError(
                "start_session requires a non-empty 'session_id' (or provisional alias 'run_id')."
            )
        _require_non_empty_str(session_id, field_name=sid_key or "session_id")
        if sid_key != "session_id":
            provisional.append(f"session_id<-{sid_key}")

        idem_key, idem_source = _first_non_empty_str(
            arguments, ("idempotency_key", "request_id", "session_id", "run_id")
        )
        assert idem_key is not None
        if idem_source != "idempotency_key":
            provisional.append(f"idempotency_key<-{idem_source}")

        world_mcp_url, url_key = _first_non_empty_str(arguments, ("world_mcp_url", "mcp_url"))
        if url_key and url_key != "world_mcp_url":
            provisional.append(f"world_mcp_url<-{url_key}")

        world_token, tok_key = _first_non_empty_str(
            arguments, ("world_bearer_token", "world_token", "bearer_token", "run_token")
        )
        if tok_key and tok_key != "world_bearer_token":
            provisional.append(f"world_bearer_token<-{tok_key}")

        webhook_secret, _ = _first_non_empty_str(arguments, ("webhook_secret",))
        outbound_secret, _ = _first_non_empty_str(arguments, ("outbound_secret",))

        extra_secrets = tuple(
            s for s in (world_token, webhook_secret, outbound_secret) if s
        )
        raw_meta = arguments.get("metadata")
        metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        if "product_id" in arguments and "product_id" not in metadata:
            metadata["product_id"] = arguments["product_id"]

        return StartSessionRequest(
            session_id=session_id,
            idempotency_key=idem_key,
            request_payload=arguments,
            metadata=sanitize_for_persistence(metadata),
            world_mcp_url=world_mcp_url,
            world_bearer_token=world_token,
            webhook_secret=webhook_secret,
            outbound_secret=outbound_secret,
            extra_secrets=extra_secrets,
            provisional_fields=tuple(provisional),
        )

    def parse_deliver(
        self,
        arguments: dict[str, Any],
        *,
        fallback_session_id: str | None = None,
        fallback_tag: str = "session_id<-relay.run_id",
    ) -> DeliverRequest:
        if self._deliver_parser is not None:
            return self._deliver_parser(arguments)

        # PROVISIONAL default adapter extraction until official schema is verified.
        provisional: list[str] = []
        session_id, sid_tag = _resolve_session_id(
            arguments,
            tool_name="deliver",
            fallback_session_id=fallback_session_id,
            fallback_tag=fallback_tag,
        )
        if sid_tag is not None:
            provisional.append(sid_tag)

        event_id, ev_key = _first_non_empty_str(
            arguments, ("event_id", "delivery_id", "idempotency_key", "request_id")
        )
        if event_id is None:
            raise ContractValidationError(
                "deliver requires a non-empty 'event_id' (or provisional alias 'delivery_id'/'idempotency_key')."
            )
        _require_non_empty_str(event_id, field_name=ev_key or "event_id")
        if ev_key != "event_id":
            provisional.append(f"event_id<-{ev_key}")

        event_type, et_key = _first_non_empty_str(arguments, ("event_type", "type", "kind"))
        if event_type is None:
            event_type = "provisional.event"
            provisional.append("event_type<-default")
        elif et_key != "event_type":
            provisional.append(f"event_type<-{et_key}")

        raw_payload = arguments.get("payload")
        if isinstance(raw_payload, Mapping):
            payload = dict(raw_payload)
        else:
            payload = {
                k: v
                for k, v in arguments.items()
                if k not in {"session_id", "run_id", "event_id", "delivery_id", "idempotency_key", "request_id"}
            }
            if payload:
                provisional.append("payload<-envelope_remainder")

        return DeliverRequest(
            session_id=session_id,
            event_id=event_id,
            event_type=event_type,
            payload=payload,
            provisional_fields=tuple(provisional),
        )

    def parse_status(
        self,
        arguments: dict[str, Any],
        *,
        fallback_session_id: str | None = None,
        fallback_tag: str = "session_id<-relay.run_id",
    ) -> StatusRequest:
        if self._status_parser is not None:
            return self._status_parser(arguments)

        provisional: list[str] = []
        session_id, sid_tag = _resolve_session_id(
            arguments,
            tool_name="status",
            fallback_session_id=fallback_session_id,
            fallback_tag=fallback_tag,
        )
        if sid_tag is not None:
            provisional.append(sid_tag)
        return StatusRequest(session_id=session_id, provisional_fields=tuple(provisional))

    def parse_stop(
        self,
        arguments: dict[str, Any],
        *,
        fallback_session_id: str | None = None,
        fallback_tag: str = "session_id<-relay.run_id",
    ) -> StopRequest:
        if self._stop_parser is not None:
            return self._stop_parser(arguments)

        provisional: list[str] = []
        session_id, sid_tag = _resolve_session_id(
            arguments,
            tool_name="stop",
            fallback_session_id=fallback_session_id,
            fallback_tag=fallback_tag,
        )
        if sid_tag is not None:
            provisional.append(sid_tag)

        stop_id, st_key = _first_non_empty_str(arguments, ("stop_id", "idempotency_key", "request_id"))
        if stop_id is None:
            stop_id = f"stop:{session_id}"
            provisional.append("stop_id<-session_id_default")
        elif st_key != "stop_id":
            provisional.append(f"stop_id<-{st_key}")

        reason, _ = _first_non_empty_str(arguments, ("reason", "stop_reason"))
        return StopRequest(
            session_id=session_id,
            stop_id=stop_id,
            reason=reason or "owner_stop",
            provisional_fields=tuple(provisional),
        )


DeliverHook = Callable[[DeliverRequest, dict[str, Any]], Awaitable[dict[str, Any] | None]]


class OperatorContractCore:
    """Durable, kill-switch-enforced implementation of ``operator@1.0.0``."""

    def __init__(
        self,
        *,
        store: OperatorStore,
        runtime_registry: RuntimeStateRegistry,
        world_mcp: WorldMcpClient | None = None,
        adapter: OperatorContractAdapter | None = None,
        tracer: JsonlTracer | None = None,
        on_deliver: DeliverHook | None = None,
    ) -> None:
        self.store = store
        self.runtime_registry = runtime_registry
        self.world_mcp = world_mcp
        self.adapter = adapter or OperatorContractAdapter()
        self.tracer = tracer
        self._on_deliver = on_deliver

    def _trace(
        self,
        *,
        session_id: str,
        action: str,
        reason: str,
        metadata: dict[str, Any],
        secrets: tuple[str, ...] = (),
    ) -> None:
        if self.tracer is None:
            return
        safe_meta = _scrub_obj(metadata, secrets)
        self.tracer.record(
            run_id=session_id,
            trigger="operator_contract",
            agent="operator_contract_core",
            context_summary=_scrub(f"contract={OPERATOR_CONTRACT_IDENTITY} action={action}", secrets),
            action=action,
            reason=_scrub(reason, secrets),
            metadata=safe_meta if isinstance(safe_meta, dict) else {"value": safe_meta},
        )

    def _prepare_fallback_session(
        self,
        arguments: Mapping[str, Any],
        *,
        fallback_session_id: str | None,
        allow_single_session_fallback: bool,
        idempotency_lookup: tuple[str, str] | None = None,
    ) -> tuple[str | None, str]:
        if fallback_session_id is not None:
            return fallback_session_id, "session_id<-relay.run_id"
        if not allow_single_session_fallback:
            return None, "session_id<-relay.run_id"
        if ("session_id" in arguments) or ("run_id" in arguments):
            return None, "session_id<-relay.run_id"
        single_id = self.store.resolve_single_session_id()
        if single_id is not None:
            return single_id, "session_id<-single_active_session"
        if idempotency_lookup is not None:
            idem_sid = self.store.resolve_idempotent_session_id(
                idempotency_lookup[0],
                idempotency_lookup[1],
            )
            if idem_sid is not None:
                return idem_sid, "session_id<-idempotency_record"
        return None, "session_id<-relay.run_id"

    async def dispatch(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        fallback_session_id: str | None = None,
        allow_single_session_fallback: bool = False,
    ) -> dict[str, Any]:
        """Dispatch one of the five ``operator@1.0.0`` tools."""
        secrets = _collect_secrets(self.runtime_registry)
        try:
            clean_args = self.adapter.validate_input(tool_name, arguments)

            if tool_name == "describe":
                result = await self.describe(clean_args)
            elif tool_name == "start_session":
                result = await self.start_session(clean_args)
            elif tool_name == "deliver":
                result = await self.deliver(
                    clean_args,
                    fallback_session_id=fallback_session_id,
                    allow_single_session_fallback=allow_single_session_fallback,
                )
            elif tool_name == "status":
                result = await self.status(
                    clean_args,
                    fallback_session_id=fallback_session_id,
                    allow_single_session_fallback=allow_single_session_fallback,
                )
            elif tool_name == "stop":
                result = await self.stop(
                    clean_args,
                    fallback_session_id=fallback_session_id,
                    allow_single_session_fallback=allow_single_session_fallback,
                )
            else:
                raise ContractValidationError(f"Unsupported Operator tool {tool_name!r}.")

            return self.adapter.validate_output(tool_name, result)
        except ContractError as exc:
            secrets_now = _collect_secrets(self.runtime_registry)
            all_sec = tuple(sorted(set((*secrets, *secrets_now)), key=len, reverse=True))
            scrubbed = _scrub(str(exc), all_sec)
            if scrubbed != str(exc):
                raise type(exc)(scrubbed) from None
            raise

    async def describe(self, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Return confirmed ``describe`` contract metadata without inventing unverified schemas."""
        if arguments is not None:
            _validate_json_mapping(arguments, field_name="describe.arguments")
        spec = self.adapter.schema_spec
        response: dict[str, Any] = {
            "contract": OPERATOR_CONTRACT_ID,
            "contract_version": OPERATOR_DESCRIBE_CONTRACT_VERSION,
            "name": OPERATOR_SERVICE_NAME,
            "version": OPERATOR_SERVICE_VERSION,
            "tools": list(OPERATOR_TOOLS),
            "schema_status": spec.schema_status,
            "notes": spec.notes,
        }
        if spec.verified_describe_extensions:
            response.update(dict(spec.verified_describe_extensions))
        return response

    async def start_session(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Create or idempotently replay a session, keeping credentials strictly in RAM."""
        clean_args = self.adapter.validate_input("start_session", arguments)
        req = self.adapter.parse_start_session(clean_args)
        secrets = _collect_secrets(self.runtime_registry, req.session_id, req.extra_secrets)

        def _build_initial_response() -> dict[str, Any]:
            return {
                "contract": OPERATOR_CONTRACT_IDENTITY,
                "schema_status": self.adapter.schema_spec.schema_status,
                "session_id": req.session_id,
                "status": "active",
                "accepted": True,
                "idempotency_key": req.idempotency_key,
            }

        clean_meta = sanitize_for_persistence(req.metadata, secrets=secrets)
        try:
            created, stored_response = self.store.create_session_idempotent(
                req.session_id,
                idempotency_key=req.idempotency_key,
                request_payload=req.request_payload,
                contract_id=OPERATOR_CONTRACT_ID,
                contract_version=self.adapter.schema_spec.contract_version,
                metadata=clean_meta,
                response_factory=_build_initial_response,
                secrets=secrets,
            )
        except IdempotencyConflictError as exc:
            raise ContractConflictError(_scrub(str(exc), secrets)) from None

        if self.store.is_session_stopped(req.session_id):
            self.runtime_registry.mark_stopped(req.session_id)
        elif req.world_mcp_url is not None or req.world_bearer_token is not None:
            try:
                existing_creds = self.runtime_registry.get(req.session_id)
                if existing_creds is None or existing_creds.lifecycle_state != LIFECYCLE_STOPPED:
                    self.runtime_registry.register(
                        session_id=req.session_id,
                        world_mcp_url=req.world_mcp_url or "",
                        world_bearer_token=req.world_bearer_token or "",
                        webhook_secret=req.webhook_secret,
                        outbound_secret=req.outbound_secret,
                    )
            except RuntimeStateError as exc:
                raise ContractValidationError(_scrub(str(exc), secrets)) from None

        result = dict(stored_response)
        result["replayed"] = not created
        self._trace(
            session_id=req.session_id,
            action="operator.start_session",
            reason="replayed" if not created else "created",
            metadata={
                "created": created,
                "has_runtime_credentials": self.runtime_registry.get(req.session_id) is not None,
                "provisional_fields": list(req.provisional_fields),
            },
            secrets=secrets,
        )
        return result

    async def deliver(
        self,
        arguments: Mapping[str, Any],
        *,
        fallback_session_id: str | None = None,
        allow_single_session_fallback: bool = False,
    ) -> dict[str, Any]:
        """Durably accept or idempotently replay an inbound event for an existing session."""
        clean_args = self.adapter.validate_input("deliver", arguments)
        deliver_key, _ = _first_non_empty_str(
            clean_args, ("event_id", "delivery_id", "idempotency_key", "request_id")
        )
        resolved_fallback, fallback_tag = self._prepare_fallback_session(
            clean_args,
            fallback_session_id=fallback_session_id,
            allow_single_session_fallback=allow_single_session_fallback,
            idempotency_lookup=("deliver", deliver_key) if deliver_key is not None else None,
        )
        req = self.adapter.parse_deliver(
            clean_args,
            fallback_session_id=resolved_fallback,
            fallback_tag=fallback_tag,
        )
        secrets = _collect_secrets(self.runtime_registry, req.session_id)

        def _is_rejected_state() -> bool:
            sess = self.store.get_session(req.session_id)
            return (
                (sess is not None and sess["status"] != "active")
                or self.runtime_registry.is_stopped(req.session_id)
            )

        def _build_deliver_response() -> dict[str, Any]:
            if _is_rejected_state():
                return {
                    "contract": OPERATOR_CONTRACT_IDENTITY,
                    "schema_status": self.adapter.schema_spec.schema_status,
                    "session_id": req.session_id,
                    "event_id": req.event_id,
                    "event_type": req.event_type,
                    "accepted": False,
                    "status": "ignored",
                }
            return {
                "contract": OPERATOR_CONTRACT_IDENTITY,
                "schema_status": self.adapter.schema_spec.schema_status,
                "session_id": req.session_id,
                "event_id": req.event_id,
                "event_type": req.event_type,
                "accepted": True,
                "status": "accepted",
            }

        try:
            created, stored_response = self.store.record_event_idempotent(
                req.session_id,
                event_id=req.event_id,
                event_type=req.event_type,
                payload=req.payload,
                response_factory=_build_deliver_response,
                secrets=secrets,
            )
        except SessionNotFoundError as exc:
            raise ContractNotFoundError(_scrub(str(exc), secrets)) from None
        except IdempotencyConflictError as exc:
            raise ContractConflictError(_scrub(str(exc), secrets)) from None

        inbox_row = self.store.get_inbox_event(req.event_id) if created else None
        rejected_on_create = bool(created and inbox_row is not None and inbox_row["status"] == "rejected")
        result = dict(stored_response)
        if rejected_on_create and result.get("accepted", False) is not False:
            result["accepted"] = False
            result["status"] = "ignored"
        if result.get("status") not in DELIVER_ALLOWED_STATUSES:
            result["status"] = "ignored" if result.get("accepted") is False else "accepted"
        result["replayed"] = not created

        rejected_now = rejected_on_create or (result.get("accepted") is False)
        if created and not rejected_now and self._on_deliver is not None:
            # Re-check kill switch right before downstream handler/World invocation.
            if not self.store.is_session_stopped(req.session_id) and not self.runtime_registry.is_stopped(
                req.session_id
            ):
                try:
                    hook_result = await self._on_deliver(req, dict(result))
                except BaseException as exc:
                    if isinstance(exc, ContractError):
                        scrubbed = _scrub(str(exc), secrets)
                        if scrubbed != str(exc):
                            raise type(exc)(scrubbed) from None
                        raise
                    if type(exc).__module__.startswith("operator_agent."):
                        raise
                    logger.error(
                        "deliver hook failed session_id=%s event_id=%s error_type=%s",
                        req.session_id,
                        req.event_id,
                        type(exc).__name__,
                    )
                    raise RuntimeError(_scrub(str(exc), secrets)) from None
                if isinstance(hook_result, Mapping):
                    safe_hook = sanitize_for_persistence(dict(hook_result), secrets=secrets)
                    result["handler_outcome"] = safe_hook

        self._trace(
            session_id=req.session_id,
            action="operator.deliver",
            reason=str(result.get("status", "accepted")),
            metadata={
                "event_id": req.event_id,
                "event_type": req.event_type,
                "created": created,
                "stopped": rejected_now,
                "provisional_fields": list(req.provisional_fields),
            },
            secrets=secrets,
        )
        return result

    async def status(
        self,
        arguments: Mapping[str, Any],
        *,
        fallback_session_id: str | None = None,
        allow_single_session_fallback: bool = False,
    ) -> dict[str, Any]:
        """Return durable session status and non-secret runtime state summary."""
        clean_args = self.adapter.validate_input("status", arguments)
        resolved_fallback, fallback_tag = self._prepare_fallback_session(
            clean_args,
            fallback_session_id=fallback_session_id,
            allow_single_session_fallback=allow_single_session_fallback,
        )
        req = self.adapter.parse_status(
            clean_args,
            fallback_session_id=resolved_fallback,
            fallback_tag=fallback_tag,
        )
        secrets = _collect_secrets(self.runtime_registry, req.session_id)

        session_row = self.store.get_session(req.session_id)
        if session_row is None:
            raise ContractNotFoundError(f"Unknown session_id: {req.session_id!r}")

        creds = self.runtime_registry.get(req.session_id)
        inbox = self.store.list_inbox_events(req.session_id)
        safe_stop_reason = (
            _scrub(str(session_row["stop_reason"]), secrets)
            if session_row["stop_reason"] is not None
            else None
        )
        response = {
            "contract": OPERATOR_CONTRACT_IDENTITY,
            "schema_status": self.adapter.schema_spec.schema_status,
            "session_id": session_row["session_id"],
            "status": session_row["status"],
            "stopped": session_row["status"] == "stopped",
            "stopped_at": session_row["stopped_at"],
            "stop_reason": safe_stop_reason,
            "inbox_event_count": len(inbox),
            "runtime_state": (
                creds.to_safe_summary()
                if creds is not None
                else {"session_id": req.session_id, "credentials_loaded": False}
            ),
        }
        self._trace(
            session_id=req.session_id,
            action="operator.status",
            reason=str(session_row["status"]),
            metadata={"status": session_row["status"], "inbox_event_count": len(inbox)},
            secrets=secrets,
        )
        return response

    async def stop(
        self,
        arguments: Mapping[str, Any],
        *,
        fallback_session_id: str | None = None,
        allow_single_session_fallback: bool = False,
    ) -> dict[str, Any]:
        """Durably engage the kill switch in SQLite and RAM, preserving repeat responses."""
        clean_args = self.adapter.validate_input("stop", arguments)
        stop_key, _ = _first_non_empty_str(clean_args, ("stop_id", "idempotency_key", "request_id"))
        resolved_fallback, fallback_tag = self._prepare_fallback_session(
            clean_args,
            fallback_session_id=fallback_session_id,
            allow_single_session_fallback=allow_single_session_fallback,
            idempotency_lookup=("stop", stop_key) if stop_key is not None else None,
        )
        req = self.adapter.parse_stop(
            clean_args,
            fallback_session_id=resolved_fallback,
            fallback_tag=fallback_tag,
        )
        secrets = _collect_secrets(self.runtime_registry, req.session_id)

        clean_reason = _scrub(req.reason, secrets)

        def _build_stop_response() -> dict[str, Any]:
            return {
                "contract": OPERATOR_CONTRACT_IDENTITY,
                "schema_status": self.adapter.schema_spec.schema_status,
                "session_id": req.session_id,
                "stop_id": req.stop_id,
                "stopped": True,
                "status": "stopped",
                "reason": clean_reason,
            }

        try:
            created, stored_response = self.store.stop_session_idempotent(
                req.session_id,
                stop_id=req.stop_id,
                reason=req.reason,
                response_factory=_build_stop_response,
                secrets=secrets,
            )
        except SessionNotFoundError as exc:
            raise ContractNotFoundError(_scrub(str(exc), secrets)) from None
        except IdempotencyConflictError as exc:
            raise ContractConflictError(_scrub(str(exc), secrets)) from None

        # Always enforce the in-memory kill switch as well.
        self.runtime_registry.mark_stopped(req.session_id)

        result = dict(stored_response)
        result["replayed"] = not created
        self._trace(
            session_id=req.session_id,
            action="operator.stop",
            reason=req.reason,
            metadata={
                "stop_id": req.stop_id,
                "created": created,
                "provisional_fields": list(req.provisional_fields),
            },
            secrets=secrets,
        )
        return result
