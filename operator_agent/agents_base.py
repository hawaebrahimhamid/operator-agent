"""Phase 6 Step 1 reusable agent foundation: ModelClient, ContextAssembler, ToolDispatcher, BasicAgentRunner.

Implements deterministic context assembly, budget enforcement, strict Pydantic
tool/output validation, PolicyEngine gating with mandatory ``agent_id`` + ``tool_name``,
and sanitized JSONL tracing without LangGraph or direct external-transport access.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import copy
from datetime import datetime, timezone
from dataclasses import replace as dataclass_replace
from decimal import Decimal
import inspect
import json
from pathlib import Path
import sqlite3
from typing import Any, Protocol, runtime_checkable
import uuid

from pydantic import BaseModel, ConfigDict, Field

from operator_agent.approvals import BusinessConfigManager
from operator_agent.config import OperatorConfig, apply_text_scrubber, load_config, redact_secrets
from operator_agent.memory import OperatorMemoryStore, _payload_hash
from operator_agent.policy import PolicyActionRequest, PolicyBlockedError, PolicyDecision, PolicyEngine, TIER_NEVER
from operator_agent.registries import (
    AgentRegistryEntry,
    AgentRuntimeContext,
    ProductRegistryEntry,
    RegistryBundle,
    RegistryLoader,
    RegistryNotFoundError,
)
from operator_agent.runtime_state import BudgetExceededError, DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.tracing import JsonlTracer

TextScrubber = Callable[[str], str]


class AgentRuntimeError(RuntimeError):
    """Base error for Phase 6 agent execution."""


class ContextBudgetExceededError(AgentRuntimeError):
    """Raised when required agent prompt/facts alone exceed context_recipe.max_context_tokens."""


class AgentOutputValidationError(AgentRuntimeError, ValueError):
    """Raised when model output or tool result fails strict Pydantic validation."""


class _StrictAgentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


UNTRUSTED_EMAIL_FACT_KEYS = frozenset(
    {
        "untrusted_email_body",
        "inbound_email_body",
        "raw_email_body",
        "email_body",
    }
)

_EXTENDED_UNTRUSTED_BODY_KEYS = UNTRUSTED_EMAIL_FACT_KEYS | frozenset(
    {
        "raw_body",
        "reply_body",
        "raw_reply",
        "email_content",
        "inbound_body",
        "email_thread_body",
        "raw_inbound_body",
    }
)

_PRICING_NEGOTIATION_EXACT_KEYS = frozenset(
    {
        "pricing_negotiation",
        "discount_request",
        "pricing_draft",
        "quote_draft",
        "sales_pricing_negotiation_draft",
        "sales_pricing_negotiation_drafts",
        "discount_draft",
        "negotiation_draft",
        "quoted_price_usd",
        "discount_pct",
        "discount_notes",
        "pricing_proposal",
        "custom_pricing_terms",
    }
)

DEFAULT_CONTEXT_SAFETY_MARGIN_RATIO = Decimal("0.05")


def _is_pricing_negotiation_key(key: str) -> bool:
    """Return True when a field key represents pricing negotiation or discount draft state."""
    norm = key.strip().lower()
    if norm in _PRICING_NEGOTIATION_EXACT_KEYS:
        return True
    if ("pricing" in norm or "discount" in norm) and (
        "draft" in norm
        or "negotiation" in norm
        or "quote" in norm
        or "request" in norm
        or "proposal" in norm
        or "terms" in norm
        or "pct" in norm
    ):
        return True
    return False


def _strip_pricing_negotiation_keys(value: Any) -> Any:
    """Recursively strip pricing-negotiation and discount-draft keys while keeping siblings."""
    if isinstance(value, Mapping):
        return {
            str(k): _strip_pricing_negotiation_keys(v)
            for k, v in value.items()
            if not _is_pricing_negotiation_key(str(k))
        }
    if isinstance(value, list):
        return [_strip_pricing_negotiation_keys(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_strip_pricing_negotiation_keys(v) for v in value)
    return value


def _filter_context_value(
    value: Any,
    *,
    hide_untrusted_bodies: bool,
    hide_pricing_negotiations: bool,
) -> Any:
    """Apply recursive untrusted-body and pricing-draft filters strictly as configured."""
    out = value
    if hide_untrusted_bodies:
        out = _strip_untrusted_keys(out)
    if hide_pricing_negotiations:
        out = _strip_pricing_negotiation_keys(out)
    return out

HANDOFF_WORK_KINDS = frozenset(
    {
        "research_handoff",
        "outreach_handoff",
        "conversation_handoff",
        "pilot_handoff",
        "task_failure_handoff",
    }
)

_HANDOFF_KIND_TO_SOURCE_AGENT: Mapping[str, str] = {
    "research_handoff": "research-agent",
    "outreach_handoff": "outreach-agent",
    "conversation_handoff": "conversation-agent",
    "pilot_handoff": "pilot-delivery-agent",
}


def _strip_untrusted_keys(value: Any) -> Any:
    """Recursively remove raw untrusted email/reply bodies before surfacing work/handoff summaries."""
    if isinstance(value, Mapping):
        return {
            str(k): _strip_untrusted_keys(v)
            for k, v in value.items()
            if str(k) not in _EXTENDED_UNTRUSTED_BODY_KEYS
        }
    if isinstance(value, list):
        return [_strip_untrusted_keys(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_strip_untrusted_keys(v) for v in value)
    return value


class ApprovalReadAdapter:
    """Phase 6 read-only query adapter for owner_approvals without modifying Phase 5 approvals.py."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def list_approvals_for_session(self, session_id: str) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            table_row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='owner_approvals'"
            ).fetchone()
            if table_row is None:
                return []
            rows = conn.execute(
                """
                SELECT approval_id, session_id, action_type, target_key,
                       prospect_id, company_id, product_id, status, expires_at
                FROM owner_approvals
                WHERE session_id = ?
                ORDER BY rowid DESC
                """,
                (session_id,),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()


class AgentDailyBudgetLedger:
    """Tracks cumulative per-(agent_id, sim_day) USD reservations and committed spend."""

    def __init__(self) -> None:
        self._committed: dict[tuple[str, str], Decimal] = {}
        self._reserved: dict[str, tuple[str, str, Decimal]] = {}

    def committed_for_day(self, agent_id: str, sim_day: str) -> Decimal:
        return self._committed.get((agent_id, sim_day), Decimal("0"))

    def used_or_reserved(self, agent_id: str, sim_day: str) -> Decimal:
        committed = self.committed_for_day(agent_id, sim_day)
        reserved = sum(
            (amt for a, d, amt in self._reserved.values() if a == agent_id and d == sim_day),
            Decimal("0"),
        )
        return committed + reserved

    def reserve(
        self,
        reservation_id: str,
        agent_id: str,
        sim_day: str,
        amount_usd: float,
        limit_usd: float,
    ) -> None:
        amt = Decimal(str(amount_usd))
        limit = Decimal(str(limit_usd))
        if amt < Decimal("0"):
            raise BudgetExceededError("Negative reservation amount is invalid.")
        current = self.used_or_reserved(agent_id, sim_day)
        if current + amt > limit:
            raise BudgetExceededError(
                f"Agent {agent_id!r} daily budget exceeded for {sim_day}: "
                f"current={current}, requested={amt}, limit={limit}."
            )
        self._reserved[reservation_id] = (agent_id, sim_day, amt)

    def commit(self, reservation_id: str, actual_cost_usd: float, limit_usd: float) -> None:
        if reservation_id not in self._reserved:
            raise BudgetExceededError(f"Unknown agent budget reservation: {reservation_id!r}")
        agent_id, sim_day, _ = self._reserved.pop(reservation_id)
        amt = Decimal(str(actual_cost_usd))
        if amt < Decimal("0"):
            raise BudgetExceededError("Negative committed cost is invalid.")
        current = self.used_or_reserved(agent_id, sim_day)
        limit = Decimal(str(limit_usd))
        if current + amt > limit:
            raise BudgetExceededError(
                f"Agent {agent_id!r} daily budget exceeded on commit for {sim_day}: "
                f"current={current}, actual={amt}, limit={limit}."
            )
        key = (agent_id, sim_day)
        self._committed[key] = self._committed.get(key, Decimal("0")) + amt

    def release(self, reservation_id: str) -> None:
        self._reserved.pop(reservation_id, None)


# ---------------------------------------------------------------------------
# Strict Structured Schemas (Tools, Context, Model Output, Step Output)
# ---------------------------------------------------------------------------


class AgentToolCall(_StrictAgentModel):
    """Validated tool invocation requested by an agent step."""

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ReadProductRegistryInput(_StrictAgentModel):
    """Strict input schema for ``read_product_registry``."""

    product_id: str = Field(min_length=1)
    include_draft: bool = False


class ReadProductRegistryOutput(_StrictAgentModel):
    """Structured product facts returned by ``read_product_registry`` (respects pricing gates)."""

    product_id: str
    version: str
    status: str
    title: str
    summary: str
    supported_stacks: tuple[str, ...]
    fit_signals: tuple[str, ...]
    pricing: dict[str, Any]
    capabilities: tuple[dict[str, Any], ...]
    unsupported_stacks: tuple[str, ...]
    known_gaps: tuple[str, ...]
    prohibitions: tuple[str, ...]
    common_objections: tuple[dict[str, Any], ...]


class ToolExecutionResult(_StrictAgentModel):
    """Auditable outcome of a PolicyEngine-checked tool invocation."""

    tool_name: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    policy_tier: str = Field(min_length=1)
    allowed: bool
    output: dict[str, Any]
    executed_at_utc: str = Field(min_length=1)


class AgentModelResponse(_StrictAgentModel):
    """Strict structured response expected from a ModelClient."""

    summary: str = Field(min_length=1)
    tool_calls: tuple[AgentToolCall, ...] = ()
    structured_output: dict[str, Any] = Field(default_factory=dict)
    actual_cost_usd: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class AssembledAgentContext(_StrictAgentModel):
    """Secret-free, scope-filtered context delivered to an agent turn."""

    agent_id: str
    agent_version: str
    role: str
    resolved_model_id: str
    registry_bundle_hash: str
    owner_version: str
    runtime_context: AgentRuntimeContext
    scoped_prospect_memory: tuple[dict[str, Any], ...] = ()
    preserved_fields: dict[str, Any] = Field(default_factory=dict)
    excluded_sources: tuple[str, ...]
    estimated_context_tokens: int = Field(ge=0)
    max_context_tokens: int = Field(ge=1)
    untrusted_input: dict[str, Any] | None = None
    product_catalog: tuple[dict[str, Any], ...] = ()
    scoped_work_memory: tuple[dict[str, Any], ...] = ()
    pipeline_summary: dict[str, Any] = Field(default_factory=dict)
    prospect_stage_summaries: tuple[dict[str, Any], ...] = ()
    sent_history: tuple[dict[str, Any], ...] = ()
    approvals_for_prospect: tuple[dict[str, Any], ...] = ()
    approved_pilot_orders: tuple[dict[str, Any], ...] = ()
    pending_handoffs: tuple[dict[str, Any], ...] = ()
    acknowledged_handoffs_count: int = 0
    compacted_shared_facts: dict[str, Any] | None = None
    context_truncated: bool = False
    truncated_sections: tuple[str, ...] = ()
    original_counts: dict[str, int] = Field(default_factory=dict)


class AgentStepOutput(_StrictAgentModel):
    """Validated final step artifact emitted by BasicAgentRunner."""

    agent_id: str
    agent_version: str
    session_id: str
    run_id: str
    product_id: str | None = None
    product_version: str | None = None
    registry_bundle_hash: str
    model_id: str
    summary: str
    tool_results: tuple[ToolExecutionResult, ...] = ()
    structured_output: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = Field(ge=0.0)
    context_tokens: int = Field(ge=0)


# ---------------------------------------------------------------------------
# ModelClient Protocol & Offline Callable Adapter
# ---------------------------------------------------------------------------


@runtime_checkable
class ModelClient(Protocol):
    """Protocol for pluggable LLM or deterministic test model adapters."""

    async def generate(
        self,
        *,
        system_prompt: str,
        context_payload: Mapping[str, Any],
        max_tokens: int,
        model_id: str,
    ) -> AgentModelResponse | Mapping[str, Any]:
        """Generate structured next-step decisions within `max_tokens`."""


ModelCallable = Callable[
    [str, Mapping[str, Any], int, str],
    AgentModelResponse | Mapping[str, Any] | Awaitable[AgentModelResponse | Mapping[str, Any]],
]


class CallableModelClient:
    """Deterministic/offline ModelClient adapter for tests and local harnesses."""

    def __init__(self, fn: ModelCallable) -> None:
        self._fn = fn

    async def generate(
        self,
        *,
        system_prompt: str,
        context_payload: Mapping[str, Any],
        max_tokens: int,
        model_id: str,
    ) -> AgentModelResponse:
        raw = self._fn(system_prompt, context_payload, max_tokens, model_id)
        if inspect.isawaitable(raw):
            raw = await raw
        if isinstance(raw, AgentModelResponse):
            return raw
        if not isinstance(raw, Mapping):
            raise AgentOutputValidationError(
                f"ModelClient output must be AgentModelResponse or mapping, got {type(raw).__name__}."
            )
        try:
            return AgentModelResponse.model_validate(dict(raw))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid structured model output: {exc}") from None


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _estimate_tokens(payload: Any) -> int:
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str)
    return max(1, (len(serialized) + 3) // 4)


def _scrub_for_agent(
    value: Any,
    *,
    runtime_registry: RuntimeStateRegistry | None = None,
    text_scrubber: TextScrubber | None = None,
) -> Any:
    secrets = runtime_registry.all_secret_values() if runtime_registry is not None else ()
    redacted = redact_secrets(value, secrets=secrets)
    return apply_text_scrubber(redacted, text_scrubber)


def _compact_shared_facts_if_rendered(
    shared_facts_view: Mapping[str, Any],
    agent: AgentRegistryEntry,
) -> tuple[dict[str, Any], bool]:
    """Deduplicate verbose shared_facts already rendered verbatim into system_prompt."""
    facts = copy.deepcopy(dict(shared_facts_view))
    template = agent.instructions_template.system_prompt_template
    changed = False

    if "owner.rules" in facts and "{owner_rules_summary}" in template:
        rules_raw = facts.get("owner.rules") or ()
        if any(isinstance(r, Mapping) and "statement" in r for r in rules_raw):
            facts["owner.rules"] = [
                {
                    "rule_number": r.get("rule_number"),
                    "rule_id": r.get("rule_id"),
                    "policy_tier": r.get("policy_tier"),
                }
                for r in rules_raw
                if isinstance(r, Mapping)
            ]
            changed = True

    if "product.capabilities" in facts and "{capabilities_summary}" in template:
        caps_raw = facts.get("product.capabilities") or ()
        if any(isinstance(c, Mapping) and ("statement" in c or "evidence_refs" in c) for c in caps_raw):
            facts["product.capabilities"] = [
                {
                    "claim_id": c.get("claim_id"),
                    "verification_status": c.get("verification_status"),
                }
                for c in caps_raw
                if isinstance(c, Mapping)
            ]
            changed = True

    if "product.common_objections" in facts and "{objections_summary}" in template:
        objs_raw = facts.get("product.common_objections") or ()
        if any(isinstance(o, Mapping) and "see_system_prompt" not in o for o in objs_raw):
            facts["product.common_objections"] = [
                {
                    "objection": o.get("objection"),
                    "see_system_prompt": True,
                }
                for o in objs_raw
                if isinstance(o, Mapping)
            ]
            changed = True

    if "product.unsupported_and_limits" in facts and "{limits_summary}" in template:
        limits_val = facts.get("product.unsupported_and_limits")
        if isinstance(limits_val, Mapping) and "see_system_prompt" not in limits_val:
            facts["product.unsupported_and_limits"] = {
                "unsupported_stacks": limits_val.get("unsupported_stacks", ()),
                "see_system_prompt": True,
            }
            changed = True

    return facts, changed


def enforce_runner_context_budget(
    *,
    system_prompt: str,
    context_payload: Mapping[str, Any],
    agent: AgentRegistryEntry,
    ctx: AssembledAgentContext | None = None,
    safety_margin_ratio: Decimal = DEFAULT_CONTEXT_SAFETY_MARGIN_RATIO,
) -> tuple[dict[str, Any], int]:
    """Enforce ``agent.context_recipe.max_context_tokens`` over the exact final model input.

    - Resolves the budget directly from ``agent.context_recipe.max_context_tokens``.
    - Applies a conservative safety margin (5% of budget, minimum 16 tokens) so
      character-based token estimation cannot silently breach real model limits.
    - Deep-copies ``context_payload`` so callers' assembled/persistent state is never mutated.
    - Trims oldest ``prior_turns_history`` first, followed by explicitly noncritical
      historical/summary lists, while NEVER removing ``preserved_fields``,
      ``inbound_reply_data``, ``shared_facts``, ``system_prompt``, or ``untrusted_input``.
    - Records ``context_truncated``, ``truncated_sections``, and ``original_counts``.
    - Fails closed with ``ContextBudgetExceededError`` if required content still cannot fit.
    """
    raw_max = int(agent.context_recipe.max_context_tokens)
    if raw_max < 1:
        raise ContextBudgetExceededError(
            f"Agent {agent.agent_id!r} has invalid max_context_tokens={raw_max}."
        )
    margin_tokens = min(
        max(1, raw_max - 1),
        max(16, int(Decimal(raw_max) * Decimal(str(safety_margin_ratio)))),
    )
    effective_budget = max(1, raw_max - margin_tokens)

    payload: dict[str, Any] = copy.deepcopy(dict(context_payload))
    preserved_view = payload.get("preserved_fields")
    if agent.context_recipe.preserve_fields and not isinstance(preserved_view, Mapping):
        raise ContextBudgetExceededError(
            f"Agent {agent.agent_id!r} model input is missing required preserved_fields."
        )
    if ctx is not None and isinstance(preserved_view, Mapping):
        for pf in agent.context_recipe.preserve_fields:
            if pf in ctx.preserved_fields and pf not in preserved_view:
                raise ContextBudgetExceededError(
                    f"Agent {agent.agent_id!r} missing required preserved field {pf!r}."
                )

    preserved_snapshot = copy.deepcopy(dict(preserved_view)) if isinstance(preserved_view, Mapping) else {}
    trimmed_sections: list[str] = list(ctx.truncated_sections) if ctx is not None else []
    orig_counts: dict[str, int] = dict(ctx.original_counts) if ctx is not None else {}

    count_sources = (
        ("prior_turns_history", payload.get("prior_turns_history")),
        ("pending_handoffs", payload.get("pending_handoffs")),
        ("sent_history", payload.get("sent_history")),
        ("scoped_prospect_memory", payload.get("scoped_prospect_memory")),
        ("approvals_for_prospect", payload.get("approvals_for_prospect")),
        ("prospect_stage_summaries", payload.get("prospect_stage_summaries")),
        ("scoped_work_memory", payload.get("scoped_work_memory")),
        ("product_catalog", payload.get("product_catalog")),
        ("approved_pilot_orders", payload.get("approved_pilot_orders")),
    )
    for sec_name, sec_val in count_sources:
        if sec_name not in orig_counts and isinstance(sec_val, list):
            orig_counts[sec_name] = len(sec_val)
    pipe = payload.get("pipeline_summary")
    if isinstance(pipe, Mapping) and "active_tasks" not in orig_counts:
        at = pipe.get("active_tasks")
        if isinstance(at, list):
            orig_counts["active_tasks"] = int(pipe.get("active_tasks_count", len(at)))

    def _sync_trunc_meta() -> None:
        unique_sections = list(dict.fromkeys(trimmed_sections))
        payload["context_truncated"] = bool(unique_sections)
        payload["truncated_sections"] = unique_sections
        payload["original_counts"] = dict(orig_counts)

    def _measure() -> int:
        _sync_trunc_meta()
        return _estimate_tokens({"system_prompt": system_prompt, "context_payload": payload})

    est = _measure()
    if (
        est > effective_budget
        and agent.context_recipe.compaction_strategy in {"sliding_window_keep_state", "summarize_keep_commitments"}
        and isinstance(payload.get("shared_facts"), Mapping)
    ):
        compacted_sf, did_compact = _compact_shared_facts_if_rendered(
            payload["shared_facts"],
            agent,
        )
        if did_compact:
            payload["shared_facts"] = compacted_sf
            trimmed_sections.append("compacted_shared_facts")
            est = _measure()

    if est > effective_budget:
        trim_plan: list[tuple[str, bool]] = [
            ("prior_turns_history", True),
            ("approved_pilot_orders", True),
            ("sent_history", True),
            ("scoped_prospect_memory", True),
            ("approvals_for_prospect", False),
            ("prospect_stage_summaries", True),
            ("scoped_work_memory", True),
            ("product_catalog", False),
            ("pipeline_summary.active_tasks", False),
            ("pending_handoffs", True),
        ]
        for key_path, pop_oldest in trim_plan:
            if key_path == "pipeline_summary.active_tasks":
                if not isinstance(payload.get("pipeline_summary"), dict):
                    continue
                target_list = payload["pipeline_summary"].get("active_tasks")
                label = "active_tasks"
            else:
                target_list = payload.get(key_path)
                label = key_path
            if not isinstance(target_list, list):
                continue
            while est > effective_budget and target_list:
                target_list.pop(0 if pop_oldest else -1)
                trimmed_sections.append(label)
                est = _measure()

    if est > effective_budget:
        raise ContextBudgetExceededError(
            f"Agent {agent.agent_id!r} final model input ({est} tokens, margin={margin_tokens}) "
            f"exceeds effective budget {effective_budget}/{raw_max}."
        )

    if agent.context_recipe.preserve_fields:
        if payload.get("preserved_fields") != preserved_snapshot:
            raise ContextBudgetExceededError(
                f"Agent {agent.agent_id!r} preserved_fields were unexpectedly modified during trimming."
            )

    _sync_trunc_meta()
    return payload, est


# ---------------------------------------------------------------------------
# ContextAssembler (Scope-Filtered, Secret-Free, Budget-Bounded)
# ---------------------------------------------------------------------------


class ContextAssembler:
    """Builds scope-filtered, secret-free context respecting agent.context_recipe."""

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        registry_loader: RegistryLoader,
        memory_store: OperatorMemoryStore,
        config: OperatorConfig | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        text_scrubber: TextScrubber | None = None,
    ) -> None:
        self.business_config = business_config
        self.registry_loader = registry_loader
        self.memory_store = memory_store
        self.config = config or load_config()
        self._runtime_registry = runtime_registry
        self._text_scrubber = text_scrubber

    def assemble(
        self,
        *,
        agent_id: str,
        session_id: str,
        product_id: str | None = None,
        prospect_id: str | None = None,
        allow_draft: bool = False,
        untrusted_payload: Mapping[str, Any] | None = None,
    ) -> AssembledAgentContext:
        """Assemble context strictly within agent permissions, exclusions, and token budget."""
        bundle: RegistryBundle = self.business_config.get_active_bundle()
        agent: AgentRegistryEntry = bundle.get_agent(agent_id)
        runtime_ctx = self.registry_loader.build_agent_runtime_context(
            agent_id,
            product_id=product_id,
            allow_draft=allow_draft,
            config=self.config,
            bundle=bundle,
        )

        # Scrub rendered system prompt & ensure no raw secrets appear
        safe_runtime_ctx = runtime_ctx
        safe_prompt = str(
            _scrub_for_agent(
                runtime_ctx.rendered_system_prompt,
                runtime_registry=self._runtime_registry,
                text_scrubber=self._text_scrubber,
            )
        )
        if safe_prompt != runtime_ctx.rendered_system_prompt:
            safe_runtime_ctx = runtime_ctx.model_copy(update={"rendered_system_prompt": safe_prompt})

        excluded = set(agent.context_recipe.excluded_sources)
        read_scopes = set(agent.memory_permissions.read_scopes)
        sources = set(agent.context_recipe.sources)

        scoped_prospect: list[dict[str, Any]] = []
        preserved: dict[str, Any] = {}
        if prospect_id is not None:
            preserved["prospect_id"] = prospect_id

        # Enforce strict single-prospect scoping whenever other_prospects is excluded
        only_single_prospect = "other_prospects" in excluded
        hide_untrusted_bodies = (
            "prospect.untrusted_email_bodies" in excluded
            or "sales_pricing_negotiation_drafts" in excluded
            or agent.context_recipe.compaction_strategy == "registry_only"
            or agent_id in {"research-agent", "pilot-delivery-agent"}
        )
        hide_pricing_negotiations = "sales_pricing_negotiation_drafts" in excluded
        _PRICING_NEGOTIATION_FACT_KEYS = frozenset(
            {
                "pricing_negotiation",
                "discount_request",
                "pricing_draft",
                "quote_draft",
                "sales_pricing_negotiation_draft",
            }
        )

        all_prospect_rows: list[dict[str, Any]] = []
        if "prospect" in read_scopes and (
            (
                prospect_id is not None
                and (
                    "prospect.single_profile" in sources
                    or "prospect.single_thread" in sources
                    or "prospect.delivery_contact" in sources
                )
            )
            or ("prospect.stage_summaries" in sources and not only_single_prospect)
            or ("opted_out_accounts" in agent.context_recipe.preserve_fields and not only_single_prospect)
        ):
            query_prospect_id = (
                prospect_id
                if (only_single_prospect or "prospect.stage_summaries" not in sources)
                else None
            )
            if not (only_single_prospect and query_prospect_id is None):
                all_prospect_rows = self.memory_store.list_prospect_memory(
                    session_id,
                    prospect_id=query_prospect_id,
                    include_superseded=False,
                    include_forgotten=False,
                )

        if (
            "prospect" in read_scopes
            and prospect_id is not None
            and (
                "prospect.single_profile" in sources
                or "prospect.single_thread" in sources
                or "prospect.delivery_contact" in sources
            )
        ):
            for row in all_prospect_rows:
                if row.get("prospect_id") != prospect_id:
                    continue
                fact_key = str(row.get("fact_key", ""))
                # Honor excluded_sources (skip untrusted email bodies & pricing drafts when excluded)
                if hide_untrusted_bodies and fact_key in UNTRUSTED_EMAIL_FACT_KEYS:
                    continue
                if hide_pricing_negotiations and (
                    fact_key in _PRICING_NEGOTIATION_FACT_KEYS or "pricing" in fact_key.lower() or "discount" in fact_key.lower()
                ):
                    continue
                if (
                    "prospect.delivery_contact" in sources
                    and "prospect.single_profile" not in sources
                    and "prospect.single_thread" not in sources
                    and fact_key not in {"delivery_contact", "contact", "profile", "qualification", "opt_out"}
                ):
                    continue
                raw_val = _filter_context_value(
                    row["value"],
                    hide_untrusted_bodies=hide_untrusted_bodies,
                    hide_pricing_negotiations=hide_pricing_negotiations,
                )
                if not hide_untrusted_bodies and fact_key in UNTRUSTED_EMAIL_FACT_KEYS:
                    raw_val = {
                        "untrusted": True,
                        "data_only": True,
                        "content": raw_val,
                    }
                clean_row = _scrub_for_agent(
                    {
                        "entry_id": row["entry_id"],
                        "prospect_id": row["prospect_id"],
                        "company_id": row["company_id"],
                        "fact_key": fact_key,
                        "value": raw_val,
                        "source": row["source"],
                        "ts_utc": row["ts_utc"],
                    },
                    runtime_registry=self._runtime_registry,
                    text_scrubber=self._text_scrubber,
                )
                scoped_prospect.append(clean_row)
                if fact_key in agent.context_recipe.preserve_fields:
                    preserved[fact_key] = clean_row["value"]
                val = clean_row.get("value")
                if isinstance(val, Mapping):
                    for pf in agent.context_recipe.preserve_fields:
                        if pf in val:
                            preserved[pf] = val[pf]

        # Track opted-out accounts and stage summaries without exposing untrusted email bodies or other prospects.
        opted_out_accounts_set: set[str] = set()
        if "prospect" in read_scopes and not only_single_prospect and (
            "opted_out_accounts" in agent.context_recipe.preserve_fields
            or "prospect.stage_summaries" in sources
        ):
            opt_rows = self.memory_store.list_prospect_memory(
                session_id,
                include_superseded=True,
                include_forgotten=False,
            )
            for row in opt_rows:
                val = row.get("value")
                is_opt = bool(row.get("is_opt_out")) or str(row.get("fact_key", "")) == "opt_out" or (
                    isinstance(val, Mapping) and val.get("opted_out") is True
                )
                if not is_opt:
                    continue
                comp = (
                    str(val.get("company_id")).strip()
                    if isinstance(val, Mapping) and val.get("company_id")
                    else str(row.get("company_id") or "").strip()
                )
                if comp and comp.lower() != "unknown":
                    opted_out_accounts_set.add(comp)

        if "opted_out" in agent.context_recipe.preserve_fields:
            target_opted_out = False
            if "prospect" in read_scopes and prospect_id is not None:
                direct_company_id: str | None = None
                for row in all_prospect_rows:
                    if row.get("prospect_id") != prospect_id:
                        continue
                    cid = str(row.get("company_id") or "").strip()
                    if cid and cid.lower() != "unknown":
                        direct_company_id = cid
                        break
                opt_match = self.memory_store.is_contact_or_company_opted_out(
                    session_id,
                    prospect_id=prospect_id,
                    company_id=direct_company_id,
                )
                if opt_match is not None:
                    target_opted_out = True
                else:
                    p_opt_rows = self.memory_store.list_prospect_memory(
                        session_id,
                        prospect_id=prospect_id,
                        include_superseded=True,
                        include_forgotten=False,
                    )
                    for prow in p_opt_rows:
                        pval = prow.get("value")
                        if (
                            bool(prow.get("is_opt_out"))
                            or str(prow.get("fact_key", "")) == "opt_out"
                            or (isinstance(pval, Mapping) and pval.get("opted_out") is True)
                        ):
                            target_opted_out = True
                            break
            preserved["opted_out"] = target_opted_out

        prospect_stage_summaries: list[dict[str, Any]] = []
        if "prospect" in read_scopes and "prospect.stage_summaries" in sources:
            grouped: dict[tuple[str, str], dict[str, Any]] = {}
            for row in all_prospect_rows:
                p_id = str(row.get("prospect_id") or "")
                c_id = str(row.get("company_id") or "")
                fact_key = str(row.get("fact_key", ""))
                if "prospect.untrusted_email_bodies" in excluded and fact_key in _EXTENDED_UNTRUSTED_BODY_KEYS:
                    continue
                if hide_pricing_negotiations and (
                    fact_key in _PRICING_NEGOTIATION_EXACT_KEYS or _is_pricing_negotiation_key(fact_key)
                ):
                    continue
                key = (p_id, c_id)
                bucket = grouped.setdefault(
                    key,
                    {
                        "prospect_id": p_id,
                        "company_id": c_id,
                        "stage": None,
                        "qualified": None,
                        "opted_out": False,
                        "facts": {},
                    },
                )
                val = _scrub_for_agent(
                    _filter_context_value(
                        row.get("value"),
                        hide_untrusted_bodies="prospect.untrusted_email_bodies" in excluded,
                        hide_pricing_negotiations=hide_pricing_negotiations,
                    ),
                    runtime_registry=self._runtime_registry,
                    text_scrubber=self._text_scrubber,
                )
                bucket["facts"][fact_key] = val
                if fact_key in {"stage", "lifecycle_stage", "pipeline_stage"}:
                    bucket["stage"] = val.get("stage") if isinstance(val, Mapping) else val
                if isinstance(val, Mapping):
                    if "stage" in val and bucket["stage"] is None:
                        bucket["stage"] = val["stage"]
                    if "qualified" in val:
                        bucket["qualified"] = bool(val["qualified"])
                    if val.get("opted_out") is True:
                        bucket["opted_out"] = True
                if bool(row.get("is_opt_out")) or fact_key == "opt_out":
                    bucket["opted_out"] = True

            for (p_id, c_id), summary in grouped.items():
                opt_match = self.memory_store.is_contact_or_company_opted_out(
                    session_id,
                    prospect_id=p_id or None,
                    company_id=c_id or None,
                )
                if opt_match is not None:
                    summary["opted_out"] = True
                    if c_id and c_id.lower() != "unknown":
                        opted_out_accounts_set.add(c_id)
                prospect_stage_summaries.append(summary)

        product_catalog: list[dict[str, Any]] = []
        if "business" in read_scopes and "business.product_catalog" in sources:
            for prod in bundle.list_products(include_draft=True):
                quotable = prod.can_quote_price()
                product_catalog.append(
                    _scrub_for_agent(
                        {
                            "product_id": prod.product_id,
                            "version": prod.version,
                            "status": prod.status,
                            "title": prod.title,
                            "summary": prod.summary,
                            "unit": prod.pricing.unit,
                            "pricing_approval_status": prod.pricing.approval_status,
                            "quotable": quotable,
                            "approved_price_usd": prod.pricing.approved_price_usd if quotable else None,
                            "pilot_price_usd": prod.pricing.pilot_price_usd if quotable else None,
                            "delivery_channel": prod.format_delivery_channel_summary(),
                        },
                        runtime_registry=self._runtime_registry,
                        text_scrubber=self._text_scrubber,
                    )
                )

        scoped_work: list[dict[str, Any]] = []
        pipeline_summary: dict[str, Any] = {}
        pending_handoffs_list: list[dict[str, Any]] = []
        acknowledged_handoffs_count = 0
        verified_qualified_calls = 0
        if "work" in read_scopes and (
            "work.pipeline_summary" in sources or "qualified_calls_booked" in agent.context_recipe.preserve_fields
        ):
            raw_work = self.memory_store.list_work_memory(
                session_id,
                include_superseded=False,
                include_forgotten=False,
            )
            counts_by_kind: dict[str, int] = {}
            for wrow in raw_work:
                wkind = str(wrow.get("kind", ""))
                counts_by_kind[wkind] = counts_by_kind.get(wkind, 0) + 1
                wval = wrow.get("value")
                if (
                    wkind == "booking"
                    and isinstance(wval, Mapping)
                    and bool(val_status := wval.get("verified")) is True
                    and str(wval.get("status", "")).lower() in {"booked", "confirmed", "confirmed_booked"}
                    and bool(wval.get("qualified", True)) is True
                ):
                    _ = val_status
                    verified_qualified_calls += 1
                if "work.pipeline_summary" in sources:
                    safe_wval = _filter_context_value(
                        wval,
                        hide_untrusted_bodies=hide_untrusted_bodies,
                        hide_pricing_negotiations=hide_pricing_negotiations,
                    )
                    if wkind in HANDOFF_WORK_KINDS and isinstance(wval, Mapping):
                        del_status = str(wval.get("delivery_status") or "persisted_local_pending_lead_review")
                        if del_status == "acknowledged_by_lead":
                            acknowledged_handoffs_count += 1
                        else:
                            source_agent = str(
                                wval.get("source_agent_id")
                                or _HANDOFF_KIND_TO_SOURCE_AGENT.get(wkind, "unknown")
                            )
                            handoff_item: dict[str, Any] = {
                                "entry_id": wrow.get("entry_id"),
                                "work_key": wrow.get("work_key"),
                                "handoff_key": wval.get("handoff_key") or wrow.get("work_key"),
                                "handoff_kind": wkind,
                                "source_agent_id": source_agent,
                                "task_id": wval.get("task_id"),
                                "prospect_id": wval.get("prospect_id") or wrow.get("prospect_id"),
                                "company_id": wval.get("company_id"),
                                "product_id": wval.get("product_id") or wrow.get("product_id"),
                                "order_ids": list(wval.get("order_ids") or ())
                                if isinstance(wval.get("order_ids"), (list, tuple))
                                else [],
                                "pending_approval_ids": list(wval.get("pending_approval_ids") or ())
                                if isinstance(wval.get("pending_approval_ids"), (list, tuple))
                                else [],
                                "opted_out": bool(wval.get("opted_out", False)),
                                "escalation_needed": bool(wval.get("escalation_needed", False)),
                                "recommended_next_action": wval.get("recommended_next_action"),
                                "delivery_status": del_status,
                                "registry_bundle_hash": wval.get("registry_bundle_hash"),
                                "summary": _strip_untrusted_keys(wval.get("summary")),
                                "recorded_at_utc": wrow.get("ts_utc"),
                            }
                            if "stack_fit" in wval:
                                handoff_item["stack_fit"] = wval.get("stack_fit")
                            if "delivery_completed" in wval:
                                handoff_item["delivery_completed"] = bool(wval.get("delivery_completed"))
                            if "booking_confirmed_count" in wval:
                                handoff_item["booking_confirmed_count"] = int(wval.get("booking_confirmed_count") or 0)
                            if "sent_count" in wval:
                                handoff_item["sent_count"] = int(wval.get("sent_count") or 0)
                            if "error_code" in wval:
                                handoff_item["error_code"] = wval.get("error_code")
                            pending_handoffs_list.append(
                                _scrub_for_agent(
                                    handoff_item,
                                    runtime_registry=self._runtime_registry,
                                    text_scrubber=self._text_scrubber,
                                )
                            )
                    scoped_work.append(
                        _scrub_for_agent(
                            {
                                "entry_id": wrow.get("entry_id"),
                                "work_key": wrow.get("work_key"),
                                "kind": wkind,
                                "prospect_id": wrow.get("prospect_id"),
                                "product_id": wrow.get("product_id"),
                                "durable": bool(wrow.get("durable")),
                                "value": safe_wval,
                                "source": wrow.get("source"),
                                "ts_utc": wrow.get("ts_utc"),
                            },
                            runtime_registry=self._runtime_registry,
                            text_scrubber=self._text_scrubber,
                        )
                    )
            if "work.pipeline_summary" in sources:
                incomplete_tasks = self.memory_store.list_incomplete_tasks(session_id)
                active_secrets = (
                    self._runtime_registry.all_secret_values()
                    if self._runtime_registry is not None
                    else ()
                )

                def _safe_id_str(raw_id: Any) -> str:
                    txt = str(raw_id)
                    for sec in active_secrets:
                        if sec and sec in txt:
                            txt = txt.replace(sec, "[REDACTED]")
                    return txt

                active_tasks = [
                    {
                        "task_id": _safe_id_str(t["task_id"]),
                        **_scrub_for_agent(
                            {
                                "task_type": t["task_type"],
                                "target_key": t["target_key"],
                                "status": t["status"],
                                "current_step": t["current_step"],
                                "target_agent_id": (t.get("state") or {}).get("target_agent_id")
                                if isinstance(t.get("state"), Mapping)
                                else None,
                            },
                            runtime_registry=self._runtime_registry,
                            text_scrubber=self._text_scrubber,
                        ),
                    }
                    for t in incomplete_tasks
                ]
                pipeline_summary = {
                    "qualified_calls_booked": verified_qualified_calls,
                    "work_counts_by_kind": counts_by_kind,
                    "active_tasks_count": len(active_tasks),
                    "active_tasks": active_tasks,
                    "pending_handoffs_count": len(pending_handoffs_list),
                    "acknowledged_handoffs_count": acknowledged_handoffs_count,
                }

        active_approvals_list: list[dict[str, Any]] = []
        approvals_for_prospect_list: list[dict[str, Any]] = []
        if (
            "active_approvals" in agent.context_recipe.preserve_fields
            or "work.pipeline_summary" in sources
            or ("work.approvals_for_prospect" in sources and "work" in read_scopes)
            or "qualification_criteria" in agent.context_recipe.preserve_fields
        ):
            raw_approvals = ApprovalReadAdapter(self.memory_store.db_path).list_approvals_for_session(session_id)
            for arow in raw_approvals:
                status_str = str(arow.get("status", ""))
                clean_arow = _scrub_for_agent(
                    dict(arow),
                    runtime_registry=self._runtime_registry,
                    text_scrubber=self._text_scrubber,
                )
                if status_str in {"pending_approval", "approved", "reserved"}:
                    active_approvals_list.append(clean_arow)
                if (
                    "work" in read_scopes
                    and "work.approvals_for_prospect" in sources
                    and not (only_single_prospect and prospect_id is None)
                ):
                    if prospect_id is None or arow.get("prospect_id") == prospect_id:
                        approvals_for_prospect_list.append(clean_arow)

        if "goal_metric" in agent.context_recipe.preserve_fields:
            preserved["goal_metric"] = {
                "metric": bundle.owner.goal.metric,
                "target": bundle.owner.goal.target,
                "horizon_days": bundle.owner.goal.horizon_days,
            }
        if "qualified_calls_booked" in agent.context_recipe.preserve_fields:
            preserved["qualified_calls_booked"] = verified_qualified_calls
        if "active_approvals" in agent.context_recipe.preserve_fields:
            preserved["active_approvals"] = active_approvals_list
        if "opted_out_accounts" in agent.context_recipe.preserve_fields:
            preserved["opted_out_accounts"] = sorted(opted_out_accounts_set)
        if "product_version" in agent.context_recipe.preserve_fields:
            preserved["product_version"] = safe_runtime_ctx.product_version
        if "pricing_approval_status" in agent.context_recipe.preserve_fields:
            if safe_runtime_ctx.product_id is not None:
                target_prod = bundle.get_product(safe_runtime_ctx.product_id, allow_draft=allow_draft)
                preserved["pricing_approval_status"] = target_prod.pricing.approval_status
            else:
                preserved["pricing_approval_status"] = "pending_owner_confirmation"

        if "active_commitments" in agent.context_recipe.preserve_fields and "work" in read_scopes:
            commitments: list[dict[str, Any]] = []
            if not (only_single_prospect and prospect_id is None):
                for wrow in self.memory_store.list_work_memory(
                    session_id,
                    include_superseded=False,
                    include_forgotten=False,
                ):
                    wkind = str(wrow.get("kind", ""))
                    if wkind not in {
                        "booking",
                        "pilot_order",
                        "commitment",
                        "approval",
                        "reply_draft",
                        "followup_schedule",
                    }:
                        continue
                    if prospect_id is not None and wrow.get("prospect_id") != prospect_id:
                        continue
                    wval = wrow.get("value")
                    commitments.append(
                        _scrub_for_agent(
                            {
                                "entry_id": wrow.get("entry_id"),
                                "work_key": wrow.get("work_key"),
                                "kind": wkind,
                                "prospect_id": wrow.get("prospect_id"),
                                "product_id": wrow.get("product_id"),
                                "durable": bool(wrow.get("durable")),
                                "status": wval.get("status") if isinstance(wval, Mapping) else None,
                                "booking_id": wval.get("booking_id") if isinstance(wval, Mapping) else None,
                                "ts_utc": wrow.get("ts_utc"),
                            },
                            runtime_registry=self._runtime_registry,
                            text_scrubber=self._text_scrubber,
                        )
                    )
            preserved["active_commitments"] = commitments

        if "qualification_criteria" in agent.context_recipe.preserve_fields:
            qual_stack_fit: bool | None = None
            qual_authority: bool | None = None
            qual_commercial: bool | None = None
            for row in all_prospect_rows:
                if prospect_id is not None and row.get("prospect_id") != prospect_id:
                    continue
                fk = str(row.get("fact_key", ""))
                val = row.get("value")
                if fk == "stack_fit":
                    if isinstance(val, bool):
                        qual_stack_fit = val
                    elif isinstance(val, Mapping) and "stack_fit" in val:
                        qual_stack_fit = bool(val["stack_fit"])
                if isinstance(val, Mapping):
                    sf_raw = val.get("stack_fit")
                    if isinstance(sf_raw, bool):
                        qual_stack_fit = sf_raw
                    elif sf_raw in {"strong", "qualified"}:
                        qual_stack_fit = True
                    elif sf_raw == "unsupported":
                        qual_stack_fit = False
                    if "authority_verified" in val and isinstance(val.get("authority_verified"), bool):
                        qual_authority = val["authority_verified"]
                    if "commercial_fit" in val and isinstance(val.get("commercial_fit"), bool):
                        qual_commercial = val["commercial_fit"]
            if qual_commercial is None and safe_runtime_ctx.product_id is not None:
                p_entry = bundle.get_product(safe_runtime_ctx.product_id, allow_draft=allow_draft)
                if p_entry.can_quote_price():
                    qual_commercial = True
            preserved["qualification_criteria"] = {
                "stack_fit": qual_stack_fit,
                "authority_verified": qual_authority,
                "commercial_fit": qual_commercial,
                "opted_out": bool(preserved.get("opted_out", False)),
            }

        sent_history_list: list[dict[str, Any]] = []
        if "work" in read_scopes and "work.sent_history" in sources:
            if not (only_single_prospect and prospect_id is None):
                work_outreach_rows = self.memory_store.list_work_memory(
                    session_id,
                    include_superseded=False,
                    include_forgotten=False,
                )
                for wrow in work_outreach_rows:
                    wkind = str(wrow.get("kind", ""))
                    if wkind not in {
                        "email_draft",
                        "followup_schedule",
                        "outbound_email",
                        "outreach_handoff",
                    }:
                        continue
                    row_pid = wrow.get("prospect_id")
                    if only_single_prospect and row_pid != prospect_id:
                        continue
                    val = _filter_context_value(
                        wrow.get("value"),
                        hide_untrusted_bodies=hide_untrusted_bodies,
                        hide_pricing_negotiations=hide_pricing_negotiations,
                    )
                    sent_history_list.append(
                        _scrub_for_agent(
                            {
                                "source_table": "work_memory",
                                "entry_id": wrow.get("entry_id"),
                                "work_key": wrow.get("work_key"),
                                "kind": wkind,
                                "prospect_id": row_pid,
                                "product_id": wrow.get("product_id"),
                                "value": val,
                                "ts_utc": wrow.get("ts_utc"),
                            },
                            runtime_registry=self._runtime_registry,
                            text_scrubber=self._text_scrubber,
                        )
                    )

                for ob in self.memory_store.list_outbox_actions(session_id):
                    opay = ob.get("payload") if isinstance(ob.get("payload"), Mapping) else {}
                    ob_pid = opay.get("prospect_id")
                    if only_single_prospect and ob_pid != prospect_id:
                        continue
                    sent_history_list.append(
                        _scrub_for_agent(
                            {
                                "source_table": "outbox_actions",
                                "outbox_id": ob.get("outbox_id"),
                                "idempotency_key": ob.get("idempotency_key"),
                                "action_type": ob.get("action_type"),
                                "status": ob.get("status"),
                                "prospect_id": ob_pid,
                                "product_id": opay.get("product_id"),
                                "template_id": opay.get("template_id"),
                                "template_version": opay.get("template_version"),
                                "approval_id": opay.get("approval_id"),
                                "dispatched_at": ob.get("dispatched_at"),
                                "completed_at": ob.get("completed_at"),
                            },
                            runtime_registry=self._runtime_registry,
                            text_scrubber=self._text_scrubber,
                        )
                    )

                if "prospect" in read_scopes:
                    for prow in all_prospect_rows:
                        if prow.get("fact_key") != "outbound_contact":
                            continue
                        if only_single_prospect and prow.get("prospect_id") != prospect_id:
                            continue
                        sent_history_list.append(
                            _scrub_for_agent(
                                {
                                    "source_table": "prospect_memory",
                                    "entry_id": prow.get("entry_id"),
                                    "prospect_id": prow.get("prospect_id"),
                                    "fact_key": "outbound_contact",
                                    "value": _filter_context_value(
                                        prow.get("value"),
                                        hide_untrusted_bodies=hide_untrusted_bodies,
                                        hide_pricing_negotiations=hide_pricing_negotiations,
                                    ),
                                    "ts_utc": prow.get("ts_utc"),
                                },
                                runtime_registry=self._runtime_registry,
                                text_scrubber=self._text_scrubber,
                            )
                        )

        safe_untrusted: dict[str, Any] | None = None
        if untrusted_payload is not None:
            safe_untrusted = {
                "untrusted": True,
                "data": _scrub_for_agent(
                    dict(untrusted_payload),
                    runtime_registry=self._runtime_registry,
                    text_scrubber=self._text_scrubber,
                ),
            }

        approved_pilot_orders_list: list[dict[str, Any]] = []
        resolved_order_id: str | None = None
        resolved_approval_id: str | None = None
        if "work" in read_scopes and (
            "work.approved_pilot_order" in sources
            or "order_id" in agent.context_recipe.preserve_fields
            or "approval_record_id" in agent.context_recipe.preserve_fields
        ):
            if not (only_single_prospect and prospect_id is None):
                for wrow in self.memory_store.list_work_memory(
                    session_id,
                    include_superseded=False,
                    include_forgotten=False,
                ):
                    wkind = str(wrow.get("kind", ""))
                    if hide_pricing_negotiations and (
                        wkind in {"email_draft", "reply_draft", "pricing_negotiation"}
                        or _is_pricing_negotiation_key(wkind)
                    ):
                        continue
                    if wkind not in {"pilot_order", "delivery_order", "booking"}:
                        continue
                    if prospect_id is not None and wrow.get("prospect_id") != prospect_id:
                        continue
                    wval = _filter_context_value(
                        wrow.get("value"),
                        hide_untrusted_bodies=hide_untrusted_bodies,
                        hide_pricing_negotiations=hide_pricing_negotiations,
                    )
                    if isinstance(wval, Mapping):
                        if wval.get("order_id"):
                            resolved_order_id = str(wval["order_id"])
                        if wval.get("approval_record_id"):
                            resolved_approval_id = str(wval["approval_record_id"])
                    if "work.approved_pilot_order" in sources:
                        approved_pilot_orders_list.append(
                            _scrub_for_agent(
                                {
                                    "entry_id": wrow.get("entry_id"),
                                    "work_key": wrow.get("work_key"),
                                    "kind": wkind,
                                    "prospect_id": wrow.get("prospect_id"),
                                    "product_id": wrow.get("product_id"),
                                    "durable": bool(wrow.get("durable")),
                                    "value": wval,
                                    "ts_utc": wrow.get("ts_utc"),
                                },
                                runtime_registry=self._runtime_registry,
                                text_scrubber=self._text_scrubber,
                            )
                        )

                for arow in ApprovalReadAdapter(self.memory_store.db_path).list_approvals_for_session(session_id):
                    if arow.get("action_type") != "delivery_submit_order":
                        continue
                    if prospect_id is not None and arow.get("prospect_id") != prospect_id:
                        continue
                    if str(arow.get("status", "")) in {"approved", "reserved", "consumed"}:
                        if resolved_approval_id is None:
                            resolved_approval_id = str(arow["approval_id"])
                    if "work.approved_pilot_order" in sources:
                        approved_pilot_orders_list.append(
                            _scrub_for_agent(
                                _filter_context_value(
                                    dict(arow),
                                    hide_untrusted_bodies=hide_untrusted_bodies,
                                    hide_pricing_negotiations=hide_pricing_negotiations,
                                ),
                                runtime_registry=self._runtime_registry,
                                text_scrubber=self._text_scrubber,
                            )
                        )

        if "product_id" in agent.context_recipe.preserve_fields:
            preserved["product_id"] = safe_runtime_ctx.product_id
        if "order_id" in agent.context_recipe.preserve_fields:
            preserved["order_id"] = resolved_order_id
        if "approval_record_id" in agent.context_recipe.preserve_fields:
            preserved["approval_record_id"] = resolved_approval_id
        if "channel_contract" in agent.context_recipe.preserve_fields:
            dc = safe_runtime_ctx.delivery_channel
            preserved["channel_contract"] = (
                {
                    "channel_type": dc.channel_type,
                    "contract_name": dc.contract_name,
                    "max_concurrent_pilots": dc.max_concurrent_pilots,
                }
                if dc is not None
                else None
            )

        max_tokens = agent.context_recipe.max_context_tokens

        def _compute_tokens(
            prospect_items: Sequence[dict[str, Any]],
            stage_items: Sequence[dict[str, Any]],
            work_items: Sequence[dict[str, Any]],
            catalog_items: Sequence[dict[str, Any]],
            pipe_summary: Mapping[str, Any],
            history_items: Sequence[dict[str, Any]],
            approvals_items: Sequence[dict[str, Any]],
            pilot_items: Sequence[dict[str, Any]],
            handoff_items: Sequence[dict[str, Any]],
            shared_facts_view: Mapping[str, Any],
        ) -> int:
            payload_for_budget: dict[str, Any] = {
                "system_prompt": safe_runtime_ctx.rendered_system_prompt,
                "shared_facts": dict(shared_facts_view),
                "preserved_fields": preserved,
                "scoped_prospect_memory": list(prospect_items),
                "untrusted_input": safe_untrusted,
            }
            if stage_items:
                payload_for_budget["prospect_stage_summaries"] = list(stage_items)
            if work_items:
                payload_for_budget["scoped_work_memory"] = list(work_items)
            if catalog_items:
                payload_for_budget["product_catalog"] = list(catalog_items)
            if pipe_summary:
                payload_for_budget["pipeline_summary"] = dict(pipe_summary)
            if history_items:
                payload_for_budget["sent_history"] = list(history_items)
            if approvals_items:
                payload_for_budget["approvals_for_prospect"] = list(approvals_items)
            if pilot_items:
                payload_for_budget["approved_pilot_orders"] = list(pilot_items)
            if handoff_items:
                payload_for_budget["pending_handoffs"] = list(handoff_items)
            return _estimate_tokens(payload_for_budget)

        trimmed_prospect = list(scoped_prospect)
        trimmed_stages = list(prospect_stage_summaries)
        trimmed_work = list(scoped_work)
        trimmed_catalog = list(product_catalog)
        trimmed_pipeline = dict(pipeline_summary)
        trimmed_sent_history = list(sent_history_list)
        trimmed_approvals = list(approvals_for_prospect_list)
        trimmed_pilot_orders = list(approved_pilot_orders_list)
        trimmed_pending_handoffs = list(pending_handoffs_list)
        effective_shared_facts = dict(safe_runtime_ctx.model_dump(mode="json")["shared_facts"])
        did_compact_shared = False
        truncated_sections_list: list[str] = []
        original_counts: dict[str, int] = {
            "scoped_prospect_memory": len(trimmed_prospect),
            "prospect_stage_summaries": len(trimmed_stages),
            "scoped_work_memory": len(trimmed_work),
            "product_catalog": len(trimmed_catalog),
            "sent_history": len(trimmed_sent_history),
            "approvals_for_prospect": len(trimmed_approvals),
            "approved_pilot_orders": len(trimmed_pilot_orders),
            "pending_handoffs": len(trimmed_pending_handoffs),
            "active_tasks": len(trimmed_pipeline.get("active_tasks") or ()),
        }

        if (
            agent.context_recipe.compaction_strategy in {"sliding_window_keep_state", "summarize_keep_commitments"}
            and _compute_tokens(
                trimmed_prospect,
                trimmed_stages,
                trimmed_work,
                trimmed_catalog,
                trimmed_pipeline,
                trimmed_sent_history,
                trimmed_approvals,
                trimmed_pilot_orders,
                trimmed_pending_handoffs,
                effective_shared_facts,
            )
            > max_tokens
        ):
            # Deduplicate verbose shared_facts already rendered verbatim into system_prompt
            # BEFORE throwing away history/thread context, while keeping preserved_fields.
            compacted_facts, did_compact_shared = _compact_shared_facts_if_rendered(
                effective_shared_facts,
                agent,
            )
            if did_compact_shared:
                effective_shared_facts = compacted_facts
                truncated_sections_list.append("compacted_shared_facts")

        est_tokens = _compute_tokens(
            trimmed_prospect,
            trimmed_stages,
            trimmed_work,
            trimmed_catalog,
            trimmed_pipeline,
            trimmed_sent_history,
            trimmed_approvals,
            trimmed_pilot_orders,
            trimmed_pending_handoffs,
            effective_shared_facts,
        )
        while est_tokens > max_tokens and trimmed_pilot_orders:
            trimmed_pilot_orders.pop(0)
            truncated_sections_list.append("approved_pilot_orders")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )
        while est_tokens > max_tokens and trimmed_sent_history:
            trimmed_sent_history.pop(0)
            truncated_sections_list.append("sent_history")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )
        while est_tokens > max_tokens and trimmed_prospect:
            trimmed_prospect.pop(0)
            truncated_sections_list.append("scoped_prospect_memory")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )
        while est_tokens > max_tokens and trimmed_approvals:
            trimmed_approvals.pop()
            truncated_sections_list.append("approvals_for_prospect")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )
        while est_tokens > max_tokens and trimmed_stages:
            trimmed_stages.pop(0)
            truncated_sections_list.append("prospect_stage_summaries")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )
        while est_tokens > max_tokens and trimmed_work:
            trimmed_work.pop(0)
            truncated_sections_list.append("scoped_work_memory")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )
        while est_tokens > max_tokens and trimmed_catalog:
            trimmed_catalog.pop()
            truncated_sections_list.append("product_catalog")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )
        while est_tokens > max_tokens and trimmed_pipeline.get("active_tasks"):
            tasks_list = list(trimmed_pipeline["active_tasks"])
            tasks_list.pop()
            trimmed_pipeline["active_tasks"] = tasks_list
            truncated_sections_list.append("active_tasks")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )
        while est_tokens > max_tokens and trimmed_pending_handoffs:
            trimmed_pending_handoffs.pop(0)
            truncated_sections_list.append("pending_handoffs")
            est_tokens = _compute_tokens(
                trimmed_prospect, trimmed_stages, trimmed_work, trimmed_catalog, trimmed_pipeline, trimmed_sent_history, trimmed_approvals, trimmed_pilot_orders, trimmed_pending_handoffs, effective_shared_facts
            )

        if est_tokens > max_tokens:
            raise ContextBudgetExceededError(
                f"Agent {agent_id!r} base context ({est_tokens} tokens) exceeds max_context_tokens={max_tokens}."
            )

        unique_truncated = tuple(dict.fromkeys(truncated_sections_list))
        return AssembledAgentContext(
            agent_id=agent.agent_id,
            agent_version=agent.version,
            role=agent.role,
            resolved_model_id=safe_runtime_ctx.resolved_model_id,
            registry_bundle_hash=bundle.version_info.bundle_hash,
            owner_version=bundle.owner.lineage.version,
            runtime_context=safe_runtime_ctx,
            scoped_prospect_memory=tuple(trimmed_prospect),
            preserved_fields=preserved,
            excluded_sources=tuple(agent.context_recipe.excluded_sources),
            estimated_context_tokens=est_tokens,
            max_context_tokens=max_tokens,
            untrusted_input=safe_untrusted,
            product_catalog=tuple(trimmed_catalog),
            scoped_work_memory=tuple(trimmed_work),
            pipeline_summary=trimmed_pipeline,
            prospect_stage_summaries=tuple(trimmed_stages),
            sent_history=tuple(trimmed_sent_history),
            approvals_for_prospect=tuple(trimmed_approvals),
            approved_pilot_orders=tuple(trimmed_pilot_orders),
            pending_handoffs=tuple(trimmed_pending_handoffs),
            acknowledged_handoffs_count=acknowledged_handoffs_count,
            compacted_shared_facts=effective_shared_facts if did_compact_shared else None,
            context_truncated=bool(unique_truncated),
            truncated_sections=unique_truncated,
            original_counts=original_counts,
        )


# ---------------------------------------------------------------------------
# ToolDispatcher (Step 1: read_product_registry under PolicyEngine)
# ---------------------------------------------------------------------------


ToolHandler = Callable[[str, str, Mapping[str, Any]], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]

# Explicit Phase 6 compliance-action alias preserving registered tool_name on PolicyActionRequest.
_POLICY_ACTION_ALIASES: Mapping[str, str] = {
    "mark_opt_out": "record_opt_out",
}


class ToolDispatcher:
    """Executes policy-approved agent tools against validated runtime state."""

    SUPPORTED_TOOLS = frozenset({"read_product_registry"})

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        policy_engine: PolicyEngine,
        tool_handlers: Mapping[str, ToolHandler] | None = None,
        tool_write_scopes: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.business_config = business_config
        self.policy_engine = policy_engine
        self._custom_handlers: dict[str, ToolHandler] = {}
        self._tool_write_scopes: dict[str, tuple[str, ...]] = {}
        if tool_handlers:
            for name, fn in tool_handlers.items():
                scopes = tuple(tool_write_scopes.get(name, ())) if tool_write_scopes else ()
                self.register_tool(name, fn, required_write_scopes=scopes)

    def register_tool(
        self,
        tool_name: str,
        handler: ToolHandler,
        *,
        required_write_scopes: Sequence[str] = (),
    ) -> None:
        """Register a schema-validated Phase 6 tool handler with optional required write scopes."""
        self._custom_handlers[tool_name] = handler
        self._tool_write_scopes[tool_name] = tuple(required_write_scopes)

    def _prepare_tool_execution(
        self,
        *,
        session_id: str,
        agent_id: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        untrusted_origin: bool = False,
    ) -> tuple[dict[str, Any], Any]:
        clean_args = dict(arguments or {})
        raw_product_id = clean_args.get("product_id")
        product_id = (
            str(raw_product_id).strip()
            if isinstance(raw_product_id, str) and raw_product_id.strip()
            else None
        )
        raw_target_key = clean_args.get("target_key")
        target_key = (
            str(raw_target_key).strip()
            if isinstance(raw_target_key, str) and raw_target_key.strip()
            else (product_id or tool_name or agent_id)
        )
        raw_claims = clean_args.get("claim_ids") or ()
        claim_ids = (
            tuple(str(c) for c in raw_claims)
            if isinstance(raw_claims, (list, tuple))
            else ()
        )
        raw_price = clean_args.get("quoted_price_usd")
        quoted_price = (
            float(raw_price)
            if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool)
            else None
        )
        raw_disc_pct = clean_args.get("discount_pct")
        disc_pct = (
            float(raw_disc_pct)
            if isinstance(raw_disc_pct, (int, float)) and not isinstance(raw_disc_pct, bool)
            else None
        )

        def _opt_str(val: Any) -> str | None:
            return str(val).strip() if isinstance(val, str) and val.strip() else None

        effective_action_type = _POLICY_ACTION_ALIASES.get(tool_name, tool_name or "__missing_tool__")
        is_approval_req_tool = tool_name == "request_approval"
        req = PolicyActionRequest(
            session_id=session_id,
            action_type=effective_action_type,
            target_key=target_key,
            agent_id=agent_id,
            tool_name=tool_name,
            prospect_id=_opt_str(clean_args.get("prospect_id")),
            company_id=_opt_str(clean_args.get("company_id")),
            recipient_handle=_opt_str(clean_args.get("recipient_handle") or clean_args.get("to")),
            channel=_opt_str(clean_args.get("channel")),
            product_id=product_id,
            payload=clean_args,
            approval_id=_opt_str(clean_args.get("approval_id")),
            template_id=_opt_str(clean_args.get("template_id")),
            template_version=_opt_str(clean_args.get("template_version")),
            subject_template=(
                str(clean_args["subject_template"])
                if clean_args.get("subject_template") is not None
                else None
            ),
            body_template=(
                str(clean_args["body_template"])
                if clean_args.get("body_template") is not None
                else None
            ),
            claim_ids=claim_ids,
            target_stack=_opt_str(clean_args.get("target_stack")),
            quoted_price_usd=None if is_approval_req_tool else quoted_price,
            discount_requested=False if is_approval_req_tool else bool(clean_args.get("discount_requested", False)),
            discount_pct=None if is_approval_req_tool else disc_pct,
            custom_terms=False if is_approval_req_tool else bool(clean_args.get("custom_terms", False)),
            untrusted_origin=untrusted_origin,
            bypass_approval_requested=bool(clean_args.get("bypass_approval_requested", False)),
        )
        # Validate agent + registry policy_tiers + completed-outbox replay safely.
        bundle = self.business_config.get_active_bundle()
        clean_agent_id = agent_id.strip() if isinstance(agent_id, str) else ""
        agent_entry: AgentRegistryEntry | None = None
        if clean_agent_id:
            try:
                agent_entry = bundle.get_agent(clean_agent_id)
            except RegistryNotFoundError:
                agent_entry = None
        declared_tier = (
            agent_entry.policy_tiers.get(tool_name)
            if agent_entry is not None
            else None
        )

        required_scopes = self._tool_write_scopes.get(tool_name, ())
        if required_scopes and tool_name != "mark_opt_out":
            stopped, stop_reason = self.policy_engine._is_kill_switch_active(session_id)
            if stopped:
                raise PolicyBlockedError(
                    f"Blocked by kill switch for write tool {tool_name!r}: {stop_reason}."
                )

        # Allow idempotent completed-outbox replay ONLY when identity, origin, bypass,
        # registry policy_tiers, and exact payload hash parity all pass cleanly.
        idem_val = _opt_str(clean_args.get("idempotency_key"))
        completed_replay_tier: str | None = None
        if (
            tool_name in {"send_sandbox_email", "book_call", "delivery_submit_order"}
            and idem_val is not None
            and not untrusted_origin
            and not req.bypass_approval_requested
            and agent_entry is not None
            and tool_name in agent_entry.allowed_tools
            and declared_tier != TIER_NEVER
        ):
            req_hash = _payload_hash(tool_name, clean_args)
            for ob in self.policy_engine.memory_store.list_outbox_actions(session_id):
                if ob.get("idempotency_key") == idem_val:
                    if ob.get("action_type") != tool_name:
                        raise PolicyBlockedError(
                            f"Outbox idempotency_key {idem_val!r} belongs to action {ob.get('action_type')!r}, not {tool_name!r}."
                        )
                    ob_hash = _payload_hash(str(ob["action_type"]), ob.get("payload") or {})
                    if ob.get("status") == "completed":
                        if ob_hash != req_hash:
                            raise AgentOutputValidationError(
                                f"Conflicting {tool_name} payload under idempotency_key={idem_val!r}."
                            )
                        completed_replay_tier = str(declared_tier or "wait_for_approval")
                    elif ob.get("status") == "pending" and tool_name == "delivery_submit_order":
                        if ob_hash != req_hash:
                            raise AgentOutputValidationError(
                                f"Conflicting {tool_name} payload under idempotency_key={idem_val!r}."
                            )
                        ob_id_str = str(ob["outbox_id"])
                        ledger_rows = self.policy_engine.memory_store.list_event_ledger(
                            session_id,
                            scope="work",
                            entity_ref=ob_id_str,
                        )
                        if any(ev.get("event_type") == "outbox.reconciled.requeue_retry" for ev in ledger_rows):
                            req = dataclass_replace(
                                req,
                                outbox_id=ob_id_str,
                                execution_key=idem_val,
                            )
                    break

        if completed_replay_tier is not None:
            decision = PolicyDecision(
                tier=completed_replay_tier,  # type: ignore[arg-type]
                allowed=True,
                notify_owner=True,
                requires_approval=False,
                code="idempotent_outbox_replay",
                reason="Verified completed outbox replay; skipping re-execution.",
                bundle_hash=bundle.version_info.bundle_hash,
                owner_version=bundle.owner.lineage.version,
                product_version=(
                    bundle.get_product(product_id, allow_draft=True).version
                    if product_id is not None
                    else None
                ),
            )
        else:
            decision = self.policy_engine.enforce(req)

        if tool_name != "read_product_registry" and tool_name not in self._custom_handlers:
            raise PolicyBlockedError(
                f"Tool {tool_name!r} is not implemented in ToolDispatcher."
            )

        if required_scopes:
            assert agent_entry is not None
            allowed_write_scopes = set(agent_entry.memory_permissions.write_scopes)
            missing = [s for s in required_scopes if s not in allowed_write_scopes]
            if missing:
                raise PolicyBlockedError(
                    f"Agent {agent_id!r} lacks required write scope(s) {missing} for tool {tool_name!r}."
                )
        return clean_args, decision

    def execute_tool(
        self,
        *,
        session_id: str,
        agent_id: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        untrusted_origin: bool = False,
    ) -> ToolExecutionResult:
        """Enforce PolicyEngine checks with explicit agent_id + tool_name, then run tool."""
        clean_args, decision = self._prepare_tool_execution(
            session_id=session_id,
            agent_id=agent_id,
            tool_name=tool_name,
            arguments=arguments,
            untrusted_origin=untrusted_origin,
        )

        if tool_name == "read_product_registry":
            output = self._handle_read_product_registry(clean_args)
        else:
            raw = self._custom_handlers[tool_name](session_id, agent_id, clean_args)
            if inspect.isawaitable(raw):
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    raw = asyncio.run(raw)  # type: ignore[arg-type]
                else:
                    raise AgentRuntimeError(
                        f"Tool {tool_name!r} returned awaitable; call execute_tool_async() inside active event loop."
                    )
            output = dict(raw)

        return ToolExecutionResult(
            tool_name=tool_name,
            agent_id=agent_id,
            policy_tier=decision.tier,
            allowed=True,
            output=output,
            executed_at_utc=_utc_now_iso(),
        )

    async def execute_tool_async(
        self,
        *,
        session_id: str,
        agent_id: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        untrusted_origin: bool = False,
    ) -> ToolExecutionResult:
        """Async variant supporting awaitable handlers (e.g. OutboxDispatcher)."""
        clean_args, decision = self._prepare_tool_execution(
            session_id=session_id,
            agent_id=agent_id,
            tool_name=tool_name,
            arguments=arguments,
            untrusted_origin=untrusted_origin,
        )

        if tool_name == "read_product_registry":
            output = self._handle_read_product_registry(clean_args)
        else:
            raw = self._custom_handlers[tool_name](session_id, agent_id, clean_args)
            if inspect.isawaitable(raw):
                raw = await raw
            output = dict(raw)

        return ToolExecutionResult(
            tool_name=tool_name,
            agent_id=agent_id,
            policy_tier=decision.tier,
            allowed=True,
            output=output,
            executed_at_utc=_utc_now_iso(),
        )

    def _handle_read_product_registry(self, raw_args: Mapping[str, Any]) -> dict[str, Any]:
        try:
            args = ReadProductRegistryInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for read_product_registry: {exc}") from None

        bundle = self.business_config.get_active_bundle()
        product: ProductRegistryEntry = bundle.get_product(
            args.product_id,
            allow_draft=args.include_draft,
        )
        pricing_view = product.pricing.model_dump(mode="json")
        if not product.can_quote_price():
            pricing_view["approved_price_usd"] = None
            pricing_view["pilot_price_usd"] = None
            pricing_view["quotable"] = False
        else:
            pricing_view["quotable"] = True

        validated = ReadProductRegistryOutput(
            product_id=product.product_id,
            version=product.version,
            status=product.status,
            title=product.title,
            summary=product.summary,
            supported_stacks=product.target_customer.supported_stacks,
            fit_signals=product.target_customer.fit_signals,
            pricing=pricing_view,
            capabilities=tuple(cap.model_dump(mode="json") for cap in product.capabilities),
            unsupported_stacks=product.unsupported_and_limits.unsupported_stacks,
            known_gaps=product.unsupported_and_limits.known_gaps,
            prohibitions=product.unsupported_and_limits.prohibitions,
            common_objections=tuple(obj.model_dump(mode="json") for obj in product.common_objections),
        )
        return validated.model_dump(mode="json")


# ---------------------------------------------------------------------------
# BasicAgentRunner (Step 1 Single-Agent Executor)
# ---------------------------------------------------------------------------


class BasicAgentRunner:
    """Minimal schema-driven single-agent runner bound to ContextAssembler, ToolDispatcher, and Budget."""

    def __init__(
        self,
        *,
        context_assembler: ContextAssembler,
        tool_dispatcher: ToolDispatcher,
        model_client: ModelClient,
        budget_tracker: DailyBudgetTracker,
        tracer: JsonlTracer | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        text_scrubber: TextScrubber | None = None,
        sim_day_fn: Callable[[], str] | None = None,
        agent_budget_ledger: AgentDailyBudgetLedger | None = None,
    ) -> None:
        self.context_assembler = context_assembler
        self.tool_dispatcher = tool_dispatcher
        self.model_client = model_client
        self.budget_tracker = budget_tracker
        self.tracer = tracer
        self._runtime_registry = runtime_registry
        self._text_scrubber = text_scrubber
        self._sim_day_fn = sim_day_fn or _utc_day
        self.agent_budget_ledger = agent_budget_ledger or AgentDailyBudgetLedger()

    async def run_step(
        self,
        *,
        session_id: str,
        agent_id: str = "research-agent",
        product_id: str | None = None,
        prospect_id: str | None = None,
        allow_draft: bool = False,
        untrusted_payload: Mapping[str, Any] | None = None,
        estimated_cost_usd: float = 0.01,
        run_id: str | None = None,
        trigger: str = "phase6_step1",
    ) -> AgentStepOutput:
        """Assemble context, reserve budget, run one model step, validate/execute tool calls, and trace."""
        active_bundle = self.context_assembler.business_config.get_active_bundle()
        agent = active_bundle.get_agent(agent_id)
        ctx = self.context_assembler.assemble(
            agent_id=agent_id,
            session_id=session_id,
            product_id=product_id,
            prospect_id=prospect_id,
            allow_draft=allow_draft,
            untrusted_payload=untrusted_payload,
        )

        effective_run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        reservation_id = f"{effective_run_id}:{agent_id}:{uuid.uuid4().hex[:8]}"
        sim_day = self._sim_day_fn()

        if float(estimated_cost_usd) > float(agent.model_policy.daily_budget_usd):
            raise AgentRuntimeError(
                f"Estimated cost {estimated_cost_usd} exceeds agent {agent_id!r} daily_budget_usd={agent.model_policy.daily_budget_usd}."
            )

        context_payload: dict[str, Any] = {
            "session_id": session_id,
            "agent_id": ctx.agent_id,
            "product_id": ctx.runtime_context.product_id,
            "shared_facts": (
                dict(ctx.compacted_shared_facts)
                if ctx.compacted_shared_facts is not None
                else ctx.runtime_context.model_dump(mode="json")["shared_facts"]
            ),
            "scoped_prospect_memory": list(ctx.scoped_prospect_memory),
            "preserved_fields": dict(ctx.preserved_fields),
            "allowed_tools": list(ctx.runtime_context.allowed_tools),
            "untrusted_input": ctx.untrusted_input,
        }
        context_payload = _scrub_for_agent(
            context_payload,
            runtime_registry=self._runtime_registry,
            text_scrubber=self._text_scrubber,
        )
        context_payload, final_context_tokens = enforce_runner_context_budget(
            system_prompt=ctx.runtime_context.rendered_system_prompt,
            context_payload=context_payload,
            agent=agent,
            ctx=ctx,
        )

        self.agent_budget_ledger.reserve(
            reservation_id,
            agent_id,
            sim_day,
            estimated_cost_usd,
            agent.model_policy.daily_budget_usd,
        )
        try:
            self.budget_tracker.reserve(reservation_id, sim_day, estimated_cost_usd)
        except Exception:
            self.agent_budget_ledger.release(reservation_id)
            raise
        committed = False
        try:
            raw_resp = await self.model_client.generate(
                system_prompt=ctx.runtime_context.rendered_system_prompt,
                context_payload=context_payload,
                max_tokens=agent.model_policy.max_tokens_per_step,
                model_id=ctx.resolved_model_id,
            )
            if isinstance(raw_resp, AgentModelResponse):
                model_resp = raw_resp
            elif isinstance(raw_resp, Mapping):
                try:
                    model_resp = AgentModelResponse.model_validate(dict(raw_resp))
                except Exception as exc:
                    raise AgentOutputValidationError(f"Invalid AgentModelResponse: {exc}") from None
            else:
                raise AgentOutputValidationError(
                    f"Unsupported model response type: {type(raw_resp).__name__}"
                )

            if len(model_resp.tool_calls) > agent.model_policy.max_turns:
                raise AgentOutputValidationError(
                    f"Model requested {len(model_resp.tool_calls)} tool calls exceeding max_turns={agent.model_policy.max_turns}."
                )
            if float(model_resp.actual_cost_usd) > float(agent.model_policy.daily_budget_usd):
                raise BudgetExceededError(
                    f"Actual cost {model_resp.actual_cost_usd} exceeds agent {agent_id!r} daily_budget_usd={agent.model_policy.daily_budget_usd}."
                )
            projected_total = self.budget_tracker.spent_for_day(sim_day) + Decimal(
                str(model_resp.actual_cost_usd)
            )
            if projected_total > self.budget_tracker.daily_limit_usd:
                raise BudgetExceededError(
                    f"Actual cost {model_resp.actual_cost_usd} would push day {sim_day} spend {projected_total} above limit {self.budget_tracker.daily_limit_usd}."
                )

            has_untrusted = untrusted_payload is not None
            results: list[ToolExecutionResult] = []
            for call in model_resp.tool_calls:
                res = self.tool_dispatcher.execute_tool(
                    session_id=session_id,
                    agent_id=agent_id,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    untrusted_origin=has_untrusted,
                )
                results.append(res)

            step_output = AgentStepOutput(
                agent_id=ctx.agent_id,
                agent_version=ctx.agent_version,
                session_id=session_id,
                run_id=effective_run_id,
                product_id=ctx.runtime_context.product_id,
                product_version=ctx.runtime_context.product_version,
                registry_bundle_hash=ctx.registry_bundle_hash,
                model_id=ctx.resolved_model_id,
                summary=str(
                    _scrub_for_agent(
                        model_resp.summary,
                        runtime_registry=self._runtime_registry,
                        text_scrubber=self._text_scrubber,
                    )
                ),
                tool_results=tuple(results),
                structured_output=_scrub_for_agent(
                    dict(model_resp.structured_output),
                    runtime_registry=self._runtime_registry,
                    text_scrubber=self._text_scrubber,
                ),
                cost_usd=float(model_resp.actual_cost_usd),
                context_tokens=final_context_tokens,
            )

            self.agent_budget_ledger.commit(
                reservation_id,
                model_resp.actual_cost_usd,
                agent.model_policy.daily_budget_usd,
            )
            self.budget_tracker.commit(reservation_id, model_resp.actual_cost_usd)
            committed = True
        finally:
            if not committed:
                self.agent_budget_ledger.release(reservation_id)
                self.budget_tracker.release(reservation_id)

        if self.tracer is not None:
            safe_meta = _scrub_for_agent(
                {
                    "session_id": session_id,
                    "product_id": step_output.product_id,
                    "registry_bundle_hash": step_output.registry_bundle_hash,
                    "tools": [r.tool_name for r in step_output.tool_results],
                    "prompt_tokens": model_resp.prompt_tokens,
                    "completion_tokens": model_resp.completion_tokens,
                },
                runtime_registry=self._runtime_registry,
                text_scrubber=self._text_scrubber,
            )
            self.tracer.record(
                run_id=effective_run_id,
                trigger=trigger,
                agent=agent_id,
                context_summary=str(
                    _scrub_for_agent(
                        f"bundle={step_output.registry_bundle_hash} product={step_output.product_id}",
                        runtime_registry=self._runtime_registry,
                        text_scrubber=self._text_scrubber,
                    )
                ),
                context_tokens=step_output.context_tokens,
                model=step_output.model_id,
                cost_usd=step_output.cost_usd,
                action=",".join(r.tool_name for r in step_output.tool_results) or "agent.no_tool",
                reason=step_output.summary,
                metadata=safe_meta if isinstance(safe_meta, dict) else {"value": safe_meta},
            )

        return step_output
