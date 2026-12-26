"""Phase 6 Step 3: Research Agent and trusted runtime supervisor handoff.

Implements the ``research-agent`` specialist strictly bound to
``registries/agents/research-agent.yaml``:
- Reuses Step 1/2 infrastructure (``ModelClient``, ``ContextAssembler``,
  ``ToolDispatcher``, ``AgentDailyBudgetLedger``, ``DailyBudgetTracker``,
  ``PolicyEngine``, ``JsonlTracer``).
- Exposes ONLY the three registered tools:
    * ``read_market_profile`` (act, read-only single-prospect lookup)
    * ``read_product_registry`` (act, built into ``ToolDispatcher``)
    * ``write_prospect_note`` (act, writes ONLY to ``prospect_memory``)
- Enforces anti-fabrication checks (valid claim IDs, valid evidence refs,
  supported vs unsupported stacks, unapproved pricing protection, opt-out
  immutability, missing-profile fail-safe).
- Separates agent execution from ``ResearchSupervisorCoordinator``, a trusted
  system-level runtime coordinator (NOT an agent tool) that verifies task
  ownership and persists an idempotent handoff to ``work_memory`` +
  ``task_checkpoints`` without executing ``lead-agent`` inline.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
import hashlib
import json
import re
from typing import Any, Literal
import uuid

from pydantic import Field

from operator_agent.agents_base import (
    UNTRUSTED_EMAIL_FACT_KEYS,
    AgentDailyBudgetLedger,
    AgentModelResponse,
    AgentOutputValidationError,
    ContextAssembler,
    ModelClient,
    TextScrubber,
    ToolDispatcher,
    ToolExecutionResult,
    _StrictAgentModel,
    _scrub_for_agent,
    _utc_day,
    _utc_now_iso,
    enforce_runner_context_budget,
)
from operator_agent.approvals import BusinessConfigManager
from operator_agent.memory import OperatorMemoryStore
from operator_agent.policy import PolicyBlockedError, PolicyEngine
from operator_agent.registries import ProductRegistryEntry
from operator_agent.runtime_state import BudgetExceededError, DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

RESEARCH_AGENT_ID = "research-agent"
RESEARCH_ALLOWED_TOOLS = frozenset(
    {
        "read_market_profile",
        "read_product_registry",
        "write_prospect_note",
    }
)
_RESERVED_NOTE_KEYS = frozenset(
    {
        "opt_out",
        "outbound_contact",
        "cadence_history_status",
        *UNTRUSTED_EMAIL_FACT_KEYS,
    }
)
_UNAPPROVED_PRICE_QUOTE_RE = re.compile(
    r"(?:\$\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:usd|dollars?)\b)",
    re.IGNORECASE,
)

MarketProfileProvider = Callable[[str, str], Mapping[str, Any] | None]


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _assert_kill_switches_clear(
    *,
    session_id: str,
    business_config: BusinessConfigManager,
    operator_store: OperatorStore | None = None,
    runtime_registry: RuntimeStateRegistry | None = None,
) -> None:
    global_stopped, global_reason = business_config.is_global_kill_switch_enabled()
    if global_stopped:
        raise PolicyBlockedError(
            f"Blocked by global kill switch: {global_reason or 'enabled'}."
        )
    if operator_store is not None and operator_store.is_session_stopped(session_id):
        raise PolicyBlockedError(
            f"Blocked by session kill switch for session {session_id!r}."
        )
    if runtime_registry is not None and runtime_registry.is_stopped(session_id):
        raise PolicyBlockedError(
            f"Blocked by runtime stop state for session {session_id!r}."
        )


# ---------------------------------------------------------------------------
# Strict Pydantic Schemas (Tools, Notes, Handoffs, Run Output)
# ---------------------------------------------------------------------------


class ReadMarketProfileInput(_StrictAgentModel):
    """Strict input schema for ``read_market_profile``."""

    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str | None = None


class ReadMarketProfileOutput(_StrictAgentModel):
    """Verified single-prospect profile snapshot; reports missing evidence honestly."""

    session_id: str
    prospect_id: str
    company_id: str | None = None
    profile_found: bool
    sufficient_evidence: bool
    missing_fields: tuple[str, ...] = ()
    opted_out: bool
    authority_verified: bool
    observed_stacks: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()
    facts: dict[str, Any] = Field(default_factory=dict)
    excluded_sources: tuple[str, ...] = ("runtime.raw_secrets", "other_prospects")
    read_at_utc: str


class WriteProspectNoteInput(_StrictAgentModel):
    """Strict input schema for ``write_prospect_note`` (writes prospect scope ONLY)."""

    prospect_id: str = Field(min_length=1, max_length=200)
    company_id: str = Field(min_length=1, max_length=200)
    product_id: str = Field(min_length=1, max_length=120)
    note_key: str = Field(min_length=1, max_length=120)
    stack_fit: Literal["strong", "partial", "unsupported", "insufficient_evidence"]
    authority_verified: bool
    matched_supported_stacks: tuple[str, ...] = ()
    unsupported_stacks_detected: tuple[str, ...] = ()
    cited_claim_ids: tuple[str, ...] = ()
    cited_evidence_refs: tuple[str, ...] = ()
    discovery_questions: tuple[str, ...] = ()
    summary: str = Field(min_length=5, max_length=600)
    escalation_needed: bool = False
    escalation_reason: str | None = None
    include_draft: bool = False
    idempotency_key: str | None = None


class WriteProspectNoteOutput(_StrictAgentModel):
    """Auditable prospect-note persistence result restricted to ``prospect`` scope."""

    entry_id: str
    session_id: str
    prospect_id: str
    company_id: str
    product_id: str
    product_version: str
    fact_key: str
    stack_fit: Literal["strong", "partial", "unsupported", "insufficient_evidence"]
    authority_verified: bool
    created: bool
    replayed: bool
    write_scope: Literal["prospect"] = "prospect"
    recorded_at_utc: str


class ResearchHandoffOutput(_StrictAgentModel):
    """Trusted system-level handoff persisted in work_memory for Lead Agent pickup."""

    handoff_key: str
    task_id: str | None = None
    task_status: str | None = None
    current_step: str | None = None
    session_id: str
    prospect_id: str | None = None
    company_id: str | None = None
    product_id: str | None = None
    stack_fit: Literal["strong", "partial", "unsupported", "insufficient_evidence", "unknown"]
    authority_verified: bool
    opted_out: bool
    sufficient_evidence: bool
    escalation_needed: bool
    prospect_note_entry_ids: tuple[str, ...]
    created: bool
    replayed: bool
    delivered: Literal[False] = False
    delivery_status: Literal["persisted_local_pending_lead_review"] = "persisted_local_pending_lead_review"
    lead_executed_inline: Literal[False] = False
    recorded_at_utc: str


class ResearchAgentTurnOutput(_StrictAgentModel):
    """Auditable outcome for one Research Agent model + tool turn."""

    turn_index: int
    summary: str
    tool_results: tuple[ToolExecutionResult, ...]
    structured_output: dict[str, Any]
    cost_usd: float
    context_tokens: int


class ResearchAgentRunOutput(_StrictAgentModel):
    """Auditable multi-turn outcome for ``ResearchAgentRunner.run_task``."""

    agent_id: Literal["research-agent"] = RESEARCH_AGENT_ID
    agent_version: str
    session_id: str
    run_id: str
    task_id: str | None = None
    product_id: str | None = None
    prospect_id: str | None = None
    registry_bundle_hash: str
    model_id: str
    turns_executed: int
    completed: bool
    final_summary: str
    final_structured_output: dict[str, Any]
    turns: tuple[ResearchAgentTurnOutput, ...]
    tool_results: tuple[ToolExecutionResult, ...]
    handoff: ResearchHandoffOutput | None = None
    total_cost_usd: float


# ---------------------------------------------------------------------------
# ResearchToolKit (Strictly Prospect-Write / Business+Prospect Read Tools)
# ---------------------------------------------------------------------------


class ResearchToolKit:
    """Implements ``read_market_profile`` and ``write_prospect_note`` for ``research-agent``."""

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        operator_store: OperatorStore | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        market_profiles: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
        profile_provider: MarketProfileProvider | None = None,
        text_scrubber: TextScrubber | None = None,
        now_fn: Callable[[], str] | None = None,
    ) -> None:
        self.business_config = business_config
        self.memory_store = memory_store
        self.operator_store = operator_store
        self.runtime_registry = runtime_registry
        self._market_profiles = {
            (str(k[0]), str(k[1])): dict(v) for k, v in (market_profiles or {}).items()
        }
        self._profile_provider = profile_provider
        self._text_scrubber = text_scrubber
        self._now_fn = now_fn or _utc_now_iso

    def _secrets(self) -> tuple[str, ...]:
        if self.runtime_registry is None:
            return ()
        return self.runtime_registry.all_secret_values()

    def _scrub(self, value: Any) -> Any:
        return _scrub_for_agent(
            value,
            runtime_registry=self.runtime_registry,
            text_scrubber=self._text_scrubber,
        )

    def _assert_research_agent(self, agent_id: str) -> None:
        if agent_id != RESEARCH_AGENT_ID:
            raise PolicyBlockedError(
                f"ResearchToolKit tools may only be invoked by {RESEARCH_AGENT_ID!r}, got {agent_id!r}."
            )
        agent = self.business_config.get_active_bundle().get_agent(agent_id)
        if tuple(agent.memory_permissions.write_scopes) != ("prospect",):
            raise PolicyBlockedError(
                f"Research Agent write_scopes must remain ('prospect',), got {agent.memory_permissions.write_scopes!r}."
            )

    def handle_read_market_profile(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_research_agent(agent_id)
        try:
            args = ReadMarketProfileInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for read_market_profile: {exc}") from None

        bundle = self.business_config.get_active_bundle()
        agent = bundle.get_agent(agent_id)

        # Gather verified profile records strictly for (session_id, prospect_id) only.
        rows = self.memory_store.list_prospect_memory(
            session_id,
            prospect_id=args.prospect_id,
            include_superseded=False,
            include_forgotten=False,
        )
        facts: dict[str, Any] = {}
        observed_stacks: list[str] = []
        signals: list[str] = []
        resolved_company_id: str | None = args.company_id
        authority_verified = False
        profile_found = False

        for row in rows:
            fact_key = str(row.get("fact_key", ""))
            if fact_key in UNTRUSTED_EMAIL_FACT_KEYS:
                continue
            profile_found = True
            row_cid = str(row.get("company_id") or "").strip()
            if row_cid and row_cid.lower() != "unknown":
                if resolved_company_id and resolved_company_id != row_cid:
                    raise AgentOutputValidationError(
                        f"Company mismatch for prospect {args.prospect_id!r}: requested {resolved_company_id!r}, stored {row_cid!r}."
                    )
                resolved_company_id = row_cid

            val = self._scrub(row.get("value"))
            if isinstance(val, Mapping):
                val = {k: v for k, v in val.items() if str(k) not in UNTRUSTED_EMAIL_FACT_KEYS}
                for st in val.get("observed_stacks", ()) if isinstance(val.get("observed_stacks"), (list, tuple)) else ():
                    if isinstance(st, str) and st.strip() and st.strip() not in observed_stacks:
                        observed_stacks.append(st.strip())
                single_stack = val.get("stack")
                if isinstance(single_stack, str) and single_stack.strip() and single_stack.strip() not in observed_stacks:
                    observed_stacks.append(single_stack.strip())
                for sig in val.get("signals", ()) if isinstance(val.get("signals"), (list, tuple)) else ():
                    if isinstance(sig, str) and sig.strip() and sig.strip() not in signals:
                        signals.append(sig.strip())
                if val.get("authority_verified") is True:
                    authority_verified = True
            facts[fact_key] = val

        # Optional injected read-only market profile store (keyed strictly by session_id, prospect_id).
        ext_profile: Mapping[str, Any] | None = self._market_profiles.get((session_id, args.prospect_id))
        if ext_profile is None and self._profile_provider is not None:
            ext_profile = self._profile_provider(session_id, args.prospect_id)

        if ext_profile is not None:
            profile_found = True
            clean_ext = self._scrub(dict(ext_profile))
            if isinstance(clean_ext, Mapping):
                clean_ext = {
                    k: v for k, v in clean_ext.items() if str(k) not in UNTRUSTED_EMAIL_FACT_KEYS
                }
                ext_cid = str(clean_ext.get("company_id") or "").strip()
                if ext_cid and ext_cid.lower() != "unknown":
                    if resolved_company_id and resolved_company_id != ext_cid:
                        raise AgentOutputValidationError(
                            f"Company mismatch for prospect {args.prospect_id!r}: {resolved_company_id!r} vs {ext_cid!r}."
                        )
                    resolved_company_id = ext_cid
                for st in clean_ext.get("observed_stacks", ()) if isinstance(clean_ext.get("observed_stacks"), (list, tuple)) else ():
                    if isinstance(st, str) and st.strip() and st.strip() not in observed_stacks:
                        observed_stacks.append(st.strip())
                for sig in clean_ext.get("signals", ()) if isinstance(clean_ext.get("signals"), (list, tuple)) else ():
                    if isinstance(sig, str) and sig.strip() and sig.strip() not in signals:
                        signals.append(sig.strip())
                if clean_ext.get("authority_verified") is True:
                    authority_verified = True
                facts["market_profile"] = clean_ext

        opt_match = self.memory_store.is_contact_or_company_opted_out(
            session_id,
            prospect_id=args.prospect_id,
            company_id=resolved_company_id,
        )
        opted_out = opt_match is not None

        missing_fields: list[str] = []
        if not profile_found:
            missing_fields.extend(["market_profile", "observed_stacks", "authority_verified"])
        else:
            if not observed_stacks:
                missing_fields.append("observed_stacks")
            if not resolved_company_id:
                missing_fields.append("company_id")

        sufficient_evidence = bool(profile_found and observed_stacks)

        out = ReadMarketProfileOutput(
            session_id=session_id,
            prospect_id=args.prospect_id,
            company_id=resolved_company_id,
            profile_found=profile_found,
            sufficient_evidence=sufficient_evidence,
            missing_fields=tuple(missing_fields),
            opted_out=opted_out,
            authority_verified=authority_verified,
            observed_stacks=tuple(observed_stacks),
            signals=tuple(signals),
            facts=facts,
            excluded_sources=tuple(agent.context_recipe.excluded_sources),
            read_at_utc=self._now_fn(),
        )
        return out.model_dump(mode="json")

    def _validate_note_grounding(
        self,
        args: WriteProspectNoteInput,
        product: ProductRegistryEntry,
    ) -> None:
        raw_key = args.note_key.strip().lower()
        if raw_key in _RESERVED_NOTE_KEYS or raw_key.startswith("opt_out"):
            raise PolicyBlockedError(
                f"write_prospect_note cannot write reserved or opt-out key {args.note_key!r}."
            )

        valid_claim_ids = {cap.claim_id for cap in product.capabilities}
        for cid in args.cited_claim_ids:
            if cid not in valid_claim_ids:
                raise AgentOutputValidationError(
                    f"Unknown or fabricated claim_id {cid!r} for product {product.product_id!r}."
                )

        valid_evidence_refs: set[str] = set()
        for cap in product.capabilities:
            valid_evidence_refs.update(cap.evidence_refs)
        for obj in product.common_objections:
            valid_evidence_refs.update(obj.evidence_refs)
        for ref in args.cited_evidence_refs:
            if ref not in valid_evidence_refs:
                raise AgentOutputValidationError(
                    f"Unknown or fabricated evidence_ref {ref!r} for product {product.product_id!r}."
                )

        supported_map = {s.strip().lower(): s for s in product.target_customer.supported_stacks}
        unsupported_map = {
            s.strip().lower(): s for s in product.unsupported_and_limits.unsupported_stacks
        }

        for st in args.matched_supported_stacks:
            norm = st.strip().lower()
            if norm in unsupported_map:
                raise AgentOutputValidationError(
                    f"Unsupported stack {st!r} cannot be listed in matched_supported_stacks for {product.product_id!r}."
                )
            if norm not in supported_map:
                raise AgentOutputValidationError(
                    f"Stack {st!r} is not in registered supported_stacks for {product.product_id!r}."
                )

        if args.unsupported_stacks_detected and args.stack_fit in {"strong", "partial"}:
            raise AgentOutputValidationError(
                "Prospects with detected unsupported stacks cannot be classified as 'strong' or 'partial' fit."
            )

        if not product.can_quote_price():
            texts_to_check = [args.summary, *args.discovery_questions]
            if args.escalation_reason:
                texts_to_check.append(args.escalation_reason)
            for txt in texts_to_check:
                if _UNAPPROVED_PRICE_QUOTE_RE.search(txt):
                    raise PolicyBlockedError(
                        f"Unapproved numeric pricing cannot be asserted for {product.product_id!r} "
                        f"(approval_status={product.pricing.approval_status!r})."
                    )

    def handle_write_prospect_note(
        self,
        session_id: str,
        agent_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_research_agent(agent_id)
        try:
            args = WriteProspectNoteInput.model_validate(dict(raw_args))
        except Exception as exc:
            raise AgentOutputValidationError(f"Invalid arguments for write_prospect_note: {exc}") from None

        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )

        bundle = self.business_config.get_active_bundle()
        product = bundle.get_product(args.product_id, allow_draft=args.include_draft)
        self._validate_note_grounding(args, product)

        fact_key = f"research_note:{args.product_id}:{args.note_key.strip()}"
        if args.idempotency_key:
            idem_ref = f"note:{_canonical_sha256({'session_id': session_id, 'idempotency_key': args.idempotency_key.strip()})[:16]}"
        else:
            idem_ref = f"note:{_canonical_sha256({'session_id': session_id, 'prospect_id': args.prospect_id, 'fact_key': fact_key})[:16]}"

        canonical_payload = {
            "prospect_id": args.prospect_id.strip(),
            "company_id": args.company_id.strip(),
            "product_id": product.product_id,
            "product_version": product.version,
            "fact_key": fact_key,
            "stack_fit": args.stack_fit,
            "authority_verified": args.authority_verified,
            "matched_supported_stacks": list(args.matched_supported_stacks),
            "unsupported_stacks_detected": list(args.unsupported_stacks_detected),
            "cited_claim_ids": list(args.cited_claim_ids),
            "cited_evidence_refs": list(args.cited_evidence_refs),
            "discovery_questions": [q.strip() for q in args.discovery_questions],
            "summary": args.summary.strip(),
            "escalation_needed": args.escalation_needed,
            "escalation_reason": args.escalation_reason.strip() if args.escalation_reason else None,
        }
        note_hash = _canonical_sha256(canonical_payload)

        # Idempotent replay / conflict detection across existing prospect notes
        existing_rows = self.memory_store.list_prospect_memory(
            session_id,
            prospect_id=args.prospect_id.strip(),
            include_superseded=False,
            include_forgotten=False,
        )
        for erow in existing_rows:
            eval_dict = erow.get("value")
            if isinstance(eval_dict, Mapping) and eval_dict.get("idempotency_ref") == idem_ref:
                if eval_dict.get("note_hash") != note_hash:
                    raise AgentOutputValidationError(
                        f"Conflicting write_prospect_note payload for existing key {idem_ref!r}."
                    )
                replayed = WriteProspectNoteOutput(
                    entry_id=str(erow["entry_id"]),
                    session_id=session_id,
                    prospect_id=args.prospect_id.strip(),
                    company_id=args.company_id.strip(),
                    product_id=product.product_id,
                    product_version=product.version,
                    fact_key=fact_key,
                    stack_fit=args.stack_fit,
                    authority_verified=args.authority_verified,
                    created=False,
                    replayed=True,
                    write_scope="prospect",
                    recorded_at_utc=str(erow["ts_utc"]),
                )
                return replayed.model_dump(mode="json")

        now = self._now_fn()
        secrets = self._secrets()
        persisted_value = {
            **canonical_payload,
            "idempotency_ref": idem_ref,
            "note_hash": note_hash,
            "registry_bundle_hash": bundle.version_info.bundle_hash,
            "write_scope": "prospect",
        }
        entry = self.memory_store.write_prospect_memory(
            session_id=session_id,
            company_id=args.company_id.strip(),
            prospect_id=args.prospect_id.strip(),
            fact_key=fact_key,
            value=persisted_value,
            source=RESEARCH_AGENT_ID,
            is_opt_out=False,
            durable=True,
            ts_utc=now,
            secrets=secrets,
        )
        out = WriteProspectNoteOutput(
            entry_id=str(entry["entry_id"]),
            session_id=session_id,
            prospect_id=args.prospect_id.strip(),
            company_id=args.company_id.strip(),
            product_id=product.product_id,
            product_version=product.version,
            fact_key=fact_key,
            stack_fit=args.stack_fit,
            authority_verified=args.authority_verified,
            created=True,
            replayed=False,
            write_scope="prospect",
            recorded_at_utc=str(entry["ts_utc"]),
        )
        return out.model_dump(mode="json")


def build_research_tool_dispatcher(
    *,
    business_config: BusinessConfigManager,
    policy_engine: PolicyEngine,
    memory_store: OperatorMemoryStore,
    operator_store: OperatorStore | None = None,
    runtime_registry: RuntimeStateRegistry | None = None,
    market_profiles: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
    profile_provider: MarketProfileProvider | None = None,
    text_scrubber: TextScrubber | None = None,
    now_fn: Callable[[], str] | None = None,
) -> ToolDispatcher:
    """Create a ToolDispatcher exposing ONLY Research Agent's three allowed tools."""
    toolkit = ResearchToolKit(
        business_config=business_config,
        memory_store=memory_store,
        operator_store=operator_store,
        runtime_registry=runtime_registry,
        market_profiles=market_profiles,
        profile_provider=profile_provider,
        text_scrubber=text_scrubber,
        now_fn=now_fn,
    )
    return ToolDispatcher(
        business_config=business_config,
        policy_engine=policy_engine,
        tool_handlers={
            "read_market_profile": toolkit.handle_read_market_profile,
            "write_prospect_note": toolkit.handle_write_prospect_note,
        },
        tool_write_scopes={
            "read_market_profile": (),
            "write_prospect_note": ("prospect",),
        },
    )


# ---------------------------------------------------------------------------
# Trusted Runtime Supervisor Handoff (System-Level Only, NOT an Agent Tool)
# ---------------------------------------------------------------------------


class ResearchSupervisorCoordinator:
    """Trusted system-level coordinator for durable Research -> Lead Agent handoffs.

    This class is NEVER registered as an agent tool on ``ToolDispatcher`` so that
    ``research-agent`` itself retains ``write_scopes=('prospect',)`` only.
    """

    def __init__(
        self,
        *,
        business_config: BusinessConfigManager,
        memory_store: OperatorMemoryStore,
        operator_store: OperatorStore | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        now_fn: Callable[[], str] | None = None,
    ) -> None:
        self.business_config = business_config
        self.memory_store = memory_store
        self.operator_store = operator_store
        self.runtime_registry = runtime_registry
        self._now_fn = now_fn or _utc_now_iso

    def _secrets(self) -> tuple[str, ...]:
        if self.runtime_registry is None:
            return ()
        return self.runtime_registry.all_secret_values()

    def verify_assigned_task(self, *, session_id: str, task_id: str) -> dict[str, Any]:
        """Verify that ``task_id`` exists in ``session_id`` and is assigned to ``research-agent``."""
        task = self.memory_store.get_task(task_id)
        if task is None:
            raise AgentOutputValidationError(f"Unknown task_id {task_id!r} for research handoff.")
        if task.get("session_id") != session_id:
            raise PolicyBlockedError(
                f"Task {task_id!r} belongs to session {task.get('session_id')!r}, not {session_id!r}."
            )
        state = task.get("state")
        assigned_to = state.get("target_agent_id") if isinstance(state, Mapping) else None
        if assigned_to != RESEARCH_AGENT_ID:
            raise PolicyBlockedError(
                f"Task ownership check failed: task {task_id!r} is assigned to {assigned_to!r}, not {RESEARCH_AGENT_ID!r}."
            )
        return task

    def persist_research_handoff(
        self,
        *,
        session_id: str,
        task_id: str | None = None,
        prospect_id: str | None = None,
        company_id: str | None = None,
        product_id: str | None = None,
        stack_fit: Literal["strong", "partial", "unsupported", "insufficient_evidence", "unknown"] = "unknown",
        authority_verified: bool = False,
        opted_out: bool = False,
        sufficient_evidence: bool = False,
        escalation_needed: bool = False,
        prospect_note_entry_ids: Sequence[str] = (),
        summary: str = "Research pass completed.",
        idempotency_key: str | None = None,
    ) -> ResearchHandoffOutput:
        """Persist a durable, idempotent handoff in work_memory + task_checkpoints for Lead Agent."""
        _assert_kill_switches_clear(
            session_id=session_id,
            business_config=self.business_config,
            operator_store=self.operator_store,
            runtime_registry=self.runtime_registry,
        )

        verified_task: dict[str, Any] | None = None
        if task_id is not None:
            verified_task = self.verify_assigned_task(session_id=session_id, task_id=task_id)

        if idempotency_key:
            key_basis = {
                "session_id": session_id,
                "idempotency_key": idempotency_key.strip(),
            }
        else:
            key_basis = {
                "session_id": session_id,
                "task_id": task_id,
                "prospect_id": prospect_id,
                "product_id": product_id,
            }
        handoff_key = f"research_handoff:{_canonical_sha256(key_basis)[:16]}"

        canonical_payload = {
            "session_id": session_id,
            "task_id": task_id,
            "prospect_id": prospect_id,
            "company_id": company_id,
            "product_id": product_id,
            "stack_fit": stack_fit,
            "authority_verified": bool(authority_verified),
            "opted_out": bool(opted_out),
            "sufficient_evidence": bool(sufficient_evidence),
            "escalation_needed": bool(escalation_needed),
            "prospect_note_entry_ids": list(prospect_note_entry_ids),
            "summary": summary.strip(),
        }
        handoff_hash = _canonical_sha256(canonical_payload)

        existing_rows = self.memory_store.list_work_memory(
            session_id,
            work_key=handoff_key,
            kind="research_handoff",
            include_superseded=False,
            include_forgotten=False,
        )
        if existing_rows:
            prev = existing_rows[-1].get("value")
            if not isinstance(prev, Mapping) or prev.get("handoff_hash") != handoff_hash:
                raise AgentOutputValidationError(
                    f"Conflicting research handoff payload for existing key {handoff_key!r}."
                )
            current_task = self.memory_store.get_task(task_id) if task_id is not None else None
            return ResearchHandoffOutput(
                handoff_key=handoff_key,
                task_id=task_id,
                task_status=str(current_task["status"]) if current_task else None,
                current_step=str(current_task["current_step"]) if current_task else None,
                session_id=session_id,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                stack_fit=stack_fit,
                authority_verified=bool(authority_verified),
                opted_out=bool(opted_out),
                sufficient_evidence=bool(sufficient_evidence),
                escalation_needed=bool(escalation_needed),
                prospect_note_entry_ids=tuple(prospect_note_entry_ids),
                created=False,
                replayed=True,
                delivered=False,
                delivery_status="persisted_local_pending_lead_review",
                lead_executed_inline=False,
                recorded_at_utc=str(existing_rows[-1]["ts_utc"]),
            )

        now = self._now_fn()
        secrets = self._secrets()
        persisted_value = {
            **canonical_payload,
            "handoff_key": handoff_key,
            "handoff_hash": handoff_hash,
            "target_recipient": "lead-agent",
            "delivered": False,
            "delivery_status": "persisted_local_pending_lead_review",
            "lead_executed_inline": False,
        }
        final_task_status: str | None = None
        final_step: str | None = None
        if verified_task is not None and task_id is not None:
            if verified_task["status"] != "completed":
                self.memory_store.checkpoint_and_stage_outbox(
                    task_id=task_id,
                    current_step="research_completed",
                    completed_step="research_completed",
                    state_updates={
                        "research_handoff_key": handoff_key,
                        "research_handoff_hash": handoff_hash,
                        "stack_fit": stack_fit,
                        "authority_verified": bool(authority_verified),
                        "opted_out": bool(opted_out),
                        "escalation_needed": bool(escalation_needed),
                    },
                    work_record={
                        "work_key": handoff_key,
                        "kind": "research_handoff",
                        "prospect_id": prospect_id,
                        "product_id": product_id,
                        "durable": True,
                        "value": persisted_value,
                    },
                    source="supervisor:research_handoff",
                    ts_utc=now,
                    secrets=secrets,
                )
                completed_task = self.memory_store.complete_task(
                    task_id,
                    required_steps=("research_completed",),
                    final_step="handoff_ready_for_lead",
                    source="supervisor:research_handoff",
                    ts_utc=now,
                )
                final_task_status = str(completed_task["status"])
                final_step = str(completed_task["current_step"])
            else:
                self.memory_store.write_work_memory(
                    session_id=session_id,
                    work_key=handoff_key,
                    kind="research_handoff",
                    value=persisted_value,
                    source="supervisor:research_handoff",
                    prospect_id=prospect_id,
                    product_id=product_id,
                    durable=True,
                    ts_utc=now,
                    secrets=secrets,
                )
                final_task_status = str(verified_task["status"])
                final_step = str(verified_task["current_step"])
        else:
            self.memory_store.write_work_memory(
                session_id=session_id,
                work_key=handoff_key,
                kind="research_handoff",
                value=persisted_value,
                source="supervisor:research_handoff",
                prospect_id=prospect_id,
                product_id=product_id,
                durable=True,
                ts_utc=now,
                secrets=secrets,
            )

        self.memory_store.append_event(
            session_id=session_id,
            scope="work",
            event_type="supervisor.research_handoff_recorded",
            entity_ref=handoff_key,
            payload=persisted_value,
            source="supervisor:research_handoff",
            ts_utc=now,
            secrets=secrets,
        )

        return ResearchHandoffOutput(
            handoff_key=handoff_key,
            task_id=task_id,
            task_status=final_task_status,
            current_step=final_step,
            session_id=session_id,
            prospect_id=prospect_id,
            company_id=company_id,
            product_id=product_id,
            stack_fit=stack_fit,
            authority_verified=bool(authority_verified),
            opted_out=bool(opted_out),
            sufficient_evidence=bool(sufficient_evidence),
            escalation_needed=bool(escalation_needed),
            prospect_note_entry_ids=tuple(prospect_note_entry_ids),
            created=True,
            replayed=False,
            delivered=False,
            delivery_status="persisted_local_pending_lead_review",
            lead_executed_inline=False,
            recorded_at_utc=now,
        )


# ---------------------------------------------------------------------------
# ResearchAgentRunner (Multi-Turn Specialist Loop Under Max Turns & Budgets)
# ---------------------------------------------------------------------------


class ResearchAgentRunner:
    """Executes bounded Research Agent runs and coordinates optional supervisor handoff."""

    def __init__(
        self,
        *,
        context_assembler: ContextAssembler,
        tool_dispatcher: ToolDispatcher,
        model_client: ModelClient,
        budget_tracker: DailyBudgetTracker,
        supervisor: ResearchSupervisorCoordinator | None = None,
        agent_budget_ledger: AgentDailyBudgetLedger | None = None,
        tracer: JsonlTracer | None = None,
        operator_store: OperatorStore | None = None,
        runtime_registry: RuntimeStateRegistry | None = None,
        text_scrubber: TextScrubber | None = None,
        sim_day_fn: Callable[[], str] | None = None,
    ) -> None:
        self.context_assembler = context_assembler
        self.tool_dispatcher = tool_dispatcher
        self.model_client = model_client
        self.budget_tracker = budget_tracker
        eff_operator_store = operator_store or getattr(tool_dispatcher.policy_engine, "operator_store", None)
        self.supervisor = supervisor or ResearchSupervisorCoordinator(
            business_config=context_assembler.business_config,
            memory_store=context_assembler.memory_store,
            operator_store=eff_operator_store,
            runtime_registry=runtime_registry,
        )
        self.agent_budget_ledger = agent_budget_ledger or AgentDailyBudgetLedger()
        self.tracer = tracer
        self._runtime_registry = runtime_registry
        self._text_scrubber = text_scrubber
        self._sim_day_fn = sim_day_fn or _utc_day

    def _scrub(self, value: Any) -> Any:
        return _scrub_for_agent(
            value,
            runtime_registry=self._runtime_registry,
            text_scrubber=self._text_scrubber,
        )

    async def run_task(
        self,
        *,
        session_id: str,
        product_id: str,
        prospect_id: str,
        task_id: str | None = None,
        allow_draft: bool = False,
        untrusted_payload: Mapping[str, Any] | None = None,
        estimated_cost_per_turn_usd: float = 0.01,
        max_turns: int | None = None,
        auto_handoff: bool = True,
        handoff_idempotency_key: str | None = None,
        run_id: str | None = None,
        trigger: str = "lead_dispatch_research",
    ) -> ResearchAgentRunOutput:
        bundle = self.context_assembler.business_config.get_active_bundle()
        agent = bundle.get_agent(RESEARCH_AGENT_ID)
        registered_max_turns = agent.model_policy.max_turns
        if max_turns is not None:
            if max_turns < 1 or max_turns > registered_max_turns:
                raise AgentOutputValidationError(
                    f"Requested max_turns={max_turns} outside valid range [1, {registered_max_turns}]."
                )
            effective_max_turns = max_turns
        else:
            effective_max_turns = registered_max_turns

        if task_id is not None:
            self.supervisor.verify_assigned_task(session_id=session_id, task_id=task_id)

        effective_run_id = run_id or f"resrun-{uuid.uuid4().hex[:12]}"
        sim_day = self._sim_day_fn()

        turns: list[ResearchAgentTurnOutput] = []
        all_tool_results: list[ToolExecutionResult] = []
        prior_turn_history: list[dict[str, Any]] = []
        total_cost = Decimal("0")
        completed = False
        final_summary = ""
        final_structured_output: dict[str, Any] = {}
        last_model_id = ""
        last_bundle_hash = bundle.version_info.bundle_hash
        last_opted_out = False
        last_company_id: str | None = None
        last_sufficient_evidence = False
        last_stack_fit: Literal["strong", "partial", "unsupported", "insufficient_evidence", "unknown"] = "unknown"
        last_authority_verified = False
        last_escalation_needed = False
        note_entry_ids: list[str] = []

        for turn_index in range(1, effective_max_turns + 1):
            ctx = self.context_assembler.assemble(
                agent_id=RESEARCH_AGENT_ID,
                session_id=session_id,
                product_id=product_id,
                prospect_id=prospect_id,
                allow_draft=allow_draft,
                untrusted_payload=untrusted_payload,
            )
            last_model_id = ctx.resolved_model_id
            last_bundle_hash = ctx.registry_bundle_hash
            last_opted_out = bool(ctx.preserved_fields.get("opted_out", False))

            context_payload: dict[str, Any] = {
                "session_id": session_id,
                "agent_id": ctx.agent_id,
                "task_id": task_id,
                "turn_index": turn_index,
                "max_turns": effective_max_turns,
                "product_id": ctx.runtime_context.product_id,
                "prospect_id": prospect_id,
                "shared_facts": (
                    dict(ctx.compacted_shared_facts)
                    if ctx.compacted_shared_facts is not None
                    else ctx.runtime_context.model_dump(mode="json")["shared_facts"]
                ),
                "scoped_prospect_memory": list(ctx.scoped_prospect_memory),
                "preserved_fields": dict(ctx.preserved_fields),
                "allowed_tools": list(ctx.runtime_context.allowed_tools),
                "excluded_sources": list(ctx.excluded_sources),
                "prior_turns_history": list(prior_turn_history),
                "untrusted_input": ctx.untrusted_input,
            }
            context_payload = self._scrub(context_payload)
            context_payload, final_context_tokens = enforce_runner_context_budget(
                system_prompt=ctx.runtime_context.rendered_system_prompt,
                context_payload=context_payload,
                agent=agent,
                ctx=ctx,
            )

            reservation_id = f"{effective_run_id}:t{turn_index}:{uuid.uuid4().hex[:8]}"
            self.agent_budget_ledger.reserve(
                reservation_id,
                RESEARCH_AGENT_ID,
                sim_day,
                estimated_cost_per_turn_usd,
                agent.model_policy.daily_budget_usd,
            )
            try:
                self.budget_tracker.reserve(reservation_id, sim_day, estimated_cost_per_turn_usd)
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
                        f"Turn {turn_index} requested {len(model_resp.tool_calls)} tool calls exceeding max_turns={agent.model_policy.max_turns}."
                    )

                projected_global = self.budget_tracker.spent_for_day(sim_day) + Decimal(
                    str(model_resp.actual_cost_usd)
                )
                if projected_global > self.budget_tracker.daily_limit_usd:
                    raise BudgetExceededError(
                        f"Actual cost {model_resp.actual_cost_usd} would push global day {sim_day} spend "
                        f"{projected_global} above limit {self.budget_tracker.daily_limit_usd}."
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

            has_untrusted = untrusted_payload is not None
            turn_results: list[ToolExecutionResult] = []
            for call in model_resp.tool_calls:
                res = self.tool_dispatcher.execute_tool(
                    session_id=session_id,
                    agent_id=RESEARCH_AGENT_ID,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    untrusted_origin=has_untrusted,
                )
                turn_results.append(res)
                all_tool_results.append(res)

                if res.tool_name == "read_market_profile":
                    if res.output.get("company_id"):
                        last_company_id = str(res.output["company_id"])
                    if res.output.get("opted_out") is True:
                        last_opted_out = True
                    if res.output.get("authority_verified") is True:
                        last_authority_verified = True
                    last_sufficient_evidence = bool(res.output.get("sufficient_evidence", False))
                    if not last_sufficient_evidence and last_stack_fit == "unknown":
                        last_stack_fit = "insufficient_evidence"
                elif res.tool_name == "write_prospect_note":
                    last_company_id = str(res.output["company_id"])
                    last_stack_fit = res.output["stack_fit"]
                    last_authority_verified = bool(res.output["authority_verified"])
                    if res.output.get("entry_id") and str(res.output["entry_id"]) not in note_entry_ids:
                        note_entry_ids.append(str(res.output["entry_id"]))
                    if last_stack_fit in {"strong", "partial", "unsupported"}:
                        last_sufficient_evidence = True
                    if call.arguments.get("escalation_needed") is True:
                        last_escalation_needed = True

            clean_summary = str(self._scrub(model_resp.summary))
            clean_structured = self._scrub(dict(model_resp.structured_output))
            if not isinstance(clean_structured, dict):
                clean_structured = {"value": clean_structured}

            turn_out = ResearchAgentTurnOutput(
                turn_index=turn_index,
                summary=clean_summary,
                tool_results=tuple(turn_results),
                structured_output=clean_structured,
                cost_usd=float(model_resp.actual_cost_usd),
                context_tokens=final_context_tokens,
            )
            turns.append(turn_out)
            prior_turn_history.append(
                {
                    "turn_index": turn_index,
                    "summary": clean_summary,
                    "tool_results": [r.model_dump(mode="json") for r in turn_results],
                }
            )
            total_cost += Decimal(str(model_resp.actual_cost_usd))
            final_summary = clean_summary
            final_structured_output = clean_structured

            if self.tracer is not None:
                safe_meta = self._scrub(
                    {
                        "session_id": session_id,
                        "task_id": task_id,
                        "prospect_id": prospect_id,
                        "product_id": product_id,
                        "turn_index": turn_index,
                        "registry_bundle_hash": last_bundle_hash,
                        "tools": [r.tool_name for r in turn_results],
                        "prompt_tokens": model_resp.prompt_tokens,
                        "completion_tokens": model_resp.completion_tokens,
                    }
                )
                self.tracer.record(
                    run_id=effective_run_id,
                    trigger=trigger,
                    agent=RESEARCH_AGENT_ID,
                    context_summary=str(
                        self._scrub(f"turn={turn_index} bundle={last_bundle_hash} prospect={prospect_id}")
                    ),
                    context_tokens=final_context_tokens,
                    model=last_model_id,
                    cost_usd=float(model_resp.actual_cost_usd),
                    action=",".join(r.tool_name for r in turn_results) or "research.plan",
                    reason=clean_summary,
                    metadata=safe_meta if isinstance(safe_meta, dict) else {"value": safe_meta},
                )

            explicit_done = clean_structured.get("done") is True
            if explicit_done or len(model_resp.tool_calls) == 0:
                completed = True
                break

        handoff_out: ResearchHandoffOutput | None = None
        if auto_handoff and completed:
            handoff_out = self.supervisor.persist_research_handoff(
                session_id=session_id,
                task_id=task_id,
                prospect_id=prospect_id,
                company_id=last_company_id,
                product_id=product_id,
                stack_fit=last_stack_fit,
                authority_verified=last_authority_verified,
                opted_out=last_opted_out,
                sufficient_evidence=last_sufficient_evidence,
                escalation_needed=last_escalation_needed,
                prospect_note_entry_ids=tuple(note_entry_ids),
                summary=final_summary or "Research completed.",
                idempotency_key=handoff_idempotency_key or (f"handoff:{effective_run_id}" if task_id is None else None),
            )

        return ResearchAgentRunOutput(
            agent_id=RESEARCH_AGENT_ID,
            agent_version=agent.version,
            session_id=session_id,
            run_id=effective_run_id,
            task_id=task_id,
            product_id=product_id,
            prospect_id=prospect_id,
            registry_bundle_hash=last_bundle_hash,
            model_id=last_model_id,
            turns_executed=len(turns),
            completed=completed,
            final_summary=final_summary,
            final_structured_output=final_structured_output,
            turns=tuple(turns),
            tool_results=tuple(all_tool_results),
            handoff=handoff_out,
            total_cost_usd=float(total_cost),
        )
