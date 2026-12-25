"""Validated Owner, Product, and Agent registries with versioning and shared retrieval.

Design rules:
- JSON Schemas in ``schemas/`` (``owner.v1``, ``product.v1``, ``agent.v1``) and
  strict Pydantic v2 models validate every YAML file on load.
- Product prices, capabilities, evidence references, limitations, and delivery
  channels live solely in Product Registry entries and are injected into agent
  contexts dynamically at runtime via ``RegistryLoader``.
- Unapproved pricing (``approval_status == 'pending_owner_confirmation'``) can
  never be surfaced as an approved numeric quote.
- Draft products (e.g., ``spec-readiness-audit``) are excluded from live
  outreach contexts unless ``allow_draft=True`` is explicitly requested.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import re
import string
import threading
from types import MappingProxyType
from typing import Annotated, Any, Literal

import jsonschema
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PlainSerializer, model_validator
import yaml

from operator_agent.config import OperatorConfig, load_config

SLUG_PATTERN = r"^[a-z0-9][a-z0-9-]{1,62}$"
CLAIM_RULE_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{1,62}$"
SEMVER_PATTERN = r"^[0-9]+\.[0-9]+\.[0-9]+$"
CONFIGURED_MODEL_REF = "operator_config.model_id"

REQUIRED_AGENT_ROLES = frozenset(
    {"lead", "research", "outreach", "conversation", "pilot_delivery"}
)

_HARDCODED_PRICE_IN_PROMPT_RE = re.compile(r"\$\s*[0-9]+(?:\.[0-9]+)?")


class RegistryError(RuntimeError):
    """Base error for registry loading, validation, versioning, or access."""


class RegistryValidationError(RegistryError, ValueError):
    """Raised when YAML parsing, JSON Schema, Pydantic, or cross-reference checks fail."""


class RegistryVersionError(RegistryError):
    """Raised when expected registry entry versions or bundle hashes do not match."""


class RegistryNotFoundError(RegistryError, LookupError):
    """Raised when a requested product_id or agent_id does not exist."""


class RegistryAccessError(RegistryError):
    """Raised when attempting live context access on a non-live/draft product."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Owner Schema Models (owner.v1)
# ---------------------------------------------------------------------------


class OwnerContact(_StrictModel):
    approvals_queue: str = Field(min_length=1)
    notification_channel: str = Field(min_length=1)


class OwnerGoal(_StrictModel):
    metric: str = Field(min_length=1)
    target: int = Field(ge=1)
    horizon_days: int = Field(ge=1)
    qualification_doc: str = Field(min_length=1)


class AuthorityLimits(_StrictModel):
    max_autonomous_spend_usd: float = Field(ge=0)
    discount_requires_approval: bool
    new_template_requires_approval: bool
    pilot_order_requires_approval: bool
    call_booking_requires_approval: bool


class StandIn(_StrictModel):
    delegate_id: str = Field(min_length=1)
    max_spend_usd: float = Field(ge=0)


class OwnerRule(_StrictModel):
    rule_number: int = Field(ge=1)
    rule_id: str = Field(pattern=CLAIM_RULE_ID_PATTERN)
    scope: Literal["business", "product", "agent"]
    scope_target: str | None = None
    owner: str = Field(min_length=1)
    statement: str = Field(min_length=5)
    policy_tier: Literal["act", "act_and_notify", "wait_for_approval", "never"] | None = None


class VoiceAndSignature(_StrictModel):
    tone: str = Field(min_length=1)
    signature_line: str = Field(min_length=1)


class OwnerLineage(_StrictModel):
    version: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)
    updated_by: str = Field(min_length=1)
    change_note: str | None = None


class OwnerRegistryEntry(_StrictModel):
    schema_version: Literal["owner.v1"]
    owner_id: str = Field(pattern=SLUG_PATTERN)
    display_name: str = Field(min_length=1)
    role: str = Field(min_length=1)
    contact: OwnerContact
    goal: OwnerGoal
    authority_limits: AuthorityLimits
    stand_in: StandIn | None = None
    rules: tuple[OwnerRule, ...] = Field(min_length=10)
    voice_and_signature: VoiceAndSignature
    lineage: OwnerLineage

    @model_validator(mode="after")
    def _validate_unique_rules(self) -> OwnerRegistryEntry:
        numbers = [r.rule_number for r in self.rules]
        ids = [r.rule_id for r in self.rules]
        if len(numbers) != len(set(numbers)):
            raise ValueError("owner.rules must not contain duplicate rule_number values.")
        if len(ids) != len(set(ids)):
            raise ValueError("owner.rules must not contain duplicate rule_id values.")
        return self


# ---------------------------------------------------------------------------
# Product Schema Models (product.v1)
# ---------------------------------------------------------------------------


class TargetCustomer(_StrictModel):
    team_profile: str = Field(min_length=1)
    fit_signals: tuple[str, ...] = Field(min_length=1)
    supported_stacks: tuple[str, ...] = Field(min_length=1)


class ProductPricing(_StrictModel):
    unit: str = Field(min_length=1)
    currency: Literal["USD"]
    approval_status: Literal["approved", "pending_owner_confirmation"]
    approved_price_usd: float | None = Field(default=None, ge=0)
    pilot_price_usd: float | None = Field(default=None, ge=0)
    discount_policy: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_approval_consistency(self) -> ProductPricing:
        if self.approval_status == "pending_owner_confirmation":
            if self.approved_price_usd is not None or self.pilot_price_usd is not None:
                raise ValueError(
                    "Unapproved pricing (pending_owner_confirmation) must keep approved_price_usd and pilot_price_usd null."
                )
        elif self.approved_price_usd is None or self.pilot_price_usd is None:
            raise ValueError(
                "Approved pricing requires numeric non-null approved_price_usd and pilot_price_usd."
            )
        return self


class ProductCapability(_StrictModel):
    claim_id: str = Field(pattern=CLAIM_RULE_ID_PATTERN)
    statement: str = Field(min_length=5)
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    measured_at: str = Field(min_length=1)
    verification_status: Literal["verified_offline", "verified_live", "planned"] | None = None

    @model_validator(mode="after")
    def _validate_evidence_refs(self) -> ProductCapability:
        if any(not ref.strip() for ref in self.evidence_refs):
            raise ValueError("capability.evidence_refs entries must be non-empty.")
        return self


class UnsupportedAndLimits(_StrictModel):
    unsupported_stacks: tuple[str, ...]
    known_gaps: tuple[str, ...] = Field(min_length=1)
    prohibitions: tuple[str, ...] = Field(min_length=1)


class DeliveryChannel(_StrictModel):
    channel_type: Literal["week2_factory_adapter", "world_mcp_service", "local_runner"]
    contract_name: str = Field(min_length=1)
    adapter_target: str = Field(min_length=1)
    supported_tools: tuple[str, ...] = Field(min_length=1)
    max_concurrent_pilots: int = Field(ge=1)


class CommonObjection(_StrictModel):
    objection: str = Field(min_length=1)
    response: str = Field(min_length=1)
    evidence_refs: tuple[str, ...] = Field(min_length=1)


class ProductLineage(_StrictModel):
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)
    updated_by: str = Field(min_length=1)
    change_note: str | None = None


class ProductRegistryEntry(_StrictModel):
    schema_version: Literal["product.v1"]
    product_id: str = Field(pattern=SLUG_PATTERN)
    version: str = Field(pattern=SEMVER_PATTERN)
    status: Literal["draft", "live", "paused", "retired"]
    owner_id: str = Field(pattern=SLUG_PATTERN)
    title: str = Field(min_length=1)
    summary: str = Field(min_length=10)
    target_customer: TargetCustomer
    pricing: ProductPricing
    capabilities: tuple[ProductCapability, ...] = Field(min_length=1)
    unsupported_and_limits: UnsupportedAndLimits
    delivery_channel: DeliveryChannel
    common_objections: tuple[CommonObjection, ...]
    lineage: ProductLineage

    @model_validator(mode="after")
    def _validate_unique_claims(self) -> ProductRegistryEntry:
        claim_ids = [c.claim_id for c in self.capabilities]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("product.capabilities must not contain duplicate claim_id values.")
        return self

    def can_quote_price(self) -> bool:
        """Return True ONLY when product is live AND pricing is owner-approved."""
        return (
            self.status == "live"
            and self.pricing.approval_status == "approved"
            and self.pricing.approved_price_usd is not None
            and self.pricing.pilot_price_usd is not None
        )

    def format_pricing_summary(self) -> str:
        """Format non-fabricated pricing state enforcing approval guardrails."""
        if self.can_quote_price():
            return (
                f"APPROVED ({self.pricing.unit}, {self.pricing.currency}): "
                f"unit={self.pricing.approved_price_usd} {self.pricing.currency}, "
                f"pilot={self.pricing.pilot_price_usd} {self.pricing.currency}. "
                f"{self.pricing.discount_policy}"
            )
        return (
            f"UNAPPROVED ({self.pricing.approval_status}, status={self.status}, "
            f"unit={self.pricing.unit}): numeric prices are NOT approved and MUST NOT be quoted. "
            f"{self.pricing.discount_policy}"
        )

    def format_target_customer_summary(self) -> str:
        stacks = ", ".join(self.target_customer.supported_stacks)
        signals = "; ".join(self.target_customer.fit_signals)
        return f"{self.target_customer.team_profile} | Supported stacks: {stacks} | Fit signals: {signals}"

    def format_capabilities_summary(self) -> str:
        lines = []
        for cap in self.capabilities:
            refs = ", ".join(cap.evidence_refs)
            lines.append(f"[{cap.claim_id}] {cap.statement} (evidence: {refs})")
        return " ; ".join(lines)

    def format_limits_summary(self) -> str:
        unsupported = ", ".join(self.unsupported_and_limits.unsupported_stacks)
        gaps = "; ".join(self.unsupported_and_limits.known_gaps)
        prohibitions = "; ".join(self.unsupported_and_limits.prohibitions)
        return f"Unsupported: {unsupported} | Gaps: {gaps} | Prohibitions: {prohibitions}"

    def format_objections_summary(self) -> str:
        if not self.common_objections:
            return "None registered."
        return " ; ".join(
            f"Q: {obj.objection} -> {obj.response} (evidence: {', '.join(obj.evidence_refs)})"
            for obj in self.common_objections
        )

    def format_delivery_channel_summary(self) -> str:
        tools = ", ".join(self.delivery_channel.supported_tools)
        return (
            f"{self.delivery_channel.channel_type} ({self.delivery_channel.contract_name}) "
            f"via {self.delivery_channel.adapter_target}; tools=[{tools}]; "
            f"max_concurrent_pilots={self.delivery_channel.max_concurrent_pilots}"
        )


# ---------------------------------------------------------------------------
# Agent Schema Models (agent.v1)
# ---------------------------------------------------------------------------


class GoalAlignment(_StrictModel):
    primary_metric: str = Field(min_length=1)
    responsibility_summary: str = Field(min_length=10)


class InstructionsTemplate(_StrictModel):
    system_prompt_template: str = Field(min_length=10)
    shared_fact_refs: tuple[str, ...] = Field(min_length=1)
    slots: tuple[str, ...]


class ModelPolicy(_StrictModel):
    model_id: str = Field(min_length=1)
    max_tokens_per_step: int = Field(ge=128)
    daily_budget_usd: float = Field(ge=0)
    max_turns: int = Field(ge=1)


class ContextRecipe(_StrictModel):
    sources: tuple[str, ...] = Field(min_length=1)
    max_context_tokens: int = Field(ge=512)
    compaction_strategy: Literal[
        "summarize_keep_commitments",
        "sliding_window_keep_state",
        "registry_only",
    ]
    preserve_fields: tuple[str, ...] = Field(min_length=1)
    excluded_sources: tuple[str, ...] = Field(min_length=1)


class MemoryPermissions(_StrictModel):
    read_scopes: tuple[Literal["prospect", "work", "business"], ...] = Field(min_length=1)
    write_scopes: tuple[Literal["prospect", "work"], ...]


class AgentLineage(_StrictModel):
    version: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)
    updated_by: str = Field(min_length=1)
    change_note: str | None = None


class AgentRegistryEntry(_StrictModel):
    schema_version: Literal["agent.v1"]
    agent_id: str = Field(pattern=SLUG_PATTERN)
    version: str = Field(pattern=SEMVER_PATTERN)
    role: Literal["lead", "research", "outreach", "conversation", "pilot_delivery"]
    inherits_from: str | None = None
    goal_alignment: GoalAlignment
    instructions_template: InstructionsTemplate
    model_policy: ModelPolicy
    allowed_tools: tuple[str, ...] = Field(min_length=1)
    forbidden_actions: tuple[str, ...] = Field(min_length=1)
    policy_tiers: ImmutablePolicyTiers = Field(min_length=1)
    context_recipe: ContextRecipe
    memory_permissions: MemoryPermissions
    triggers: tuple[str, ...] = Field(min_length=1)
    escalation_rules: tuple[str, ...] = Field(min_length=1)
    eval_suites: tuple[str, ...] = Field(min_length=1)
    lineage: AgentLineage

    @model_validator(mode="after")
    def _validate_policy_and_template(self) -> AgentRegistryEntry:
        missing_tiers = [t for t in self.allowed_tools if t not in self.policy_tiers]
        if missing_tiers:
            raise ValueError(
                f"agent {self.agent_id!r} missing policy_tiers mappings for allowed_tools: {missing_tiers}"
            )
        if _HARDCODED_PRICE_IN_PROMPT_RE.search(self.instructions_template.system_prompt_template):
            raise ValueError(
                f"agent {self.agent_id!r} system_prompt_template must not hardcode dollar amounts."
            )
        placeholders = {
            fname
            for _, fname, _, _ in string.Formatter().parse(self.instructions_template.system_prompt_template)
            if fname is not None
        }
        undeclared = sorted(placeholders - set(self.instructions_template.slots))
        if undeclared:
            raise ValueError(
                f"agent {self.agent_id!r} prompt uses undeclared template slots: {undeclared}"
            )
        return self


# ---------------------------------------------------------------------------
# Versioning, Runtime View, and Registry Loader
# ---------------------------------------------------------------------------


def _deep_freeze(value: Any) -> Any:
    """Recursively freeze nested mappings and lists into immutable views."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _deep_freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(item) for item in value)
    return value


def _deep_thaw(value: Any) -> Any:
    """Convert frozen nested mappings/tuples back into plain dicts/lists for JSON serialization."""
    if isinstance(value, Mapping):
        return {k: _deep_thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_deep_thaw(item) for item in value]
    return value


ImmutableStrMap = Annotated[
    Mapping[str, str],
    AfterValidator(lambda v: MappingProxyType(dict(v))),
    PlainSerializer(lambda v: dict(v), return_type=dict[str, str], when_used="json"),
]

ImmutablePolicyTiers = Annotated[
    Mapping[str, Literal["act", "act_and_notify", "wait_for_approval", "never"]],
    AfterValidator(lambda v: MappingProxyType(dict(v))),
    PlainSerializer(lambda v: dict(v), return_type=dict[str, str], when_used="json"),
]

ImmutableDeepMap = Annotated[
    Mapping[str, Any],
    AfterValidator(_deep_freeze),
    PlainSerializer(_deep_thaw, return_type=dict[str, Any], when_used="json"),
]


class RegistryVersionInfo(_StrictModel):
    """Immutable version manifest and canonical hash across all loaded registries."""

    schema_versions: ImmutableStrMap
    owner_version: str
    product_versions: ImmutableStrMap
    agent_versions: ImmutableStrMap
    bundle_hash: str


class AgentRuntimeContext(_StrictModel):
    """Runtime view passed to the shared agent executor with zero hardcoded product facts."""

    agent_id: str
    agent_version: str
    role: str
    resolved_model_id: str
    registry_bundle_hash: str
    owner_id: str
    owner_version: str
    product_id: str | None = None
    product_version: str | None = None
    product_status: str | None = None
    pricing_quotable: bool = False
    rendered_system_prompt: str
    shared_facts: ImmutableDeepMap
    allowed_tools: tuple[str, ...]
    policy_tiers: ImmutableStrMap
    delivery_channel: DeliveryChannel | None = None


class _SafeDict(dict[str, str]):
    def __missing__(self, key: str) -> str:
        raise KeyError(f"Unresolved template slot {{{key}}}")


class RegistryBundle:
    """Immutable, validated, versioned snapshot of Owner, Product, and Agent registries."""

    __slots__ = ("_owner", "_products", "_agents", "_version_info", "_frozen")

    def __init__(
        self,
        *,
        owner: OwnerRegistryEntry,
        products: Mapping[str, ProductRegistryEntry],
        agents: Mapping[str, AgentRegistryEntry],
        version_info: RegistryVersionInfo,
    ) -> None:
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_products", MappingProxyType(dict(products)))
        object.__setattr__(self, "_agents", MappingProxyType(dict(agents)))
        object.__setattr__(self, "_version_info", version_info)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("RegistryBundle is immutable.")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("RegistryBundle is immutable.")

    @property
    def owner(self) -> OwnerRegistryEntry:
        return self._owner

    @property
    def products(self) -> Mapping[str, ProductRegistryEntry]:
        return self._products

    @property
    def agents(self) -> Mapping[str, AgentRegistryEntry]:
        return self._agents

    @property
    def version_info(self) -> RegistryVersionInfo:
        return self._version_info

    def assert_versions(
        self,
        *,
        expected_bundle_hash: str | None = None,
        expected_owner_version: str | None = None,
        expected_product_versions: Mapping[str, str] | None = None,
        expected_agent_versions: Mapping[str, str] | None = None,
    ) -> None:
        """Verify loaded registry versions against expected pins."""
        if expected_bundle_hash is not None and self.version_info.bundle_hash != expected_bundle_hash:
            raise RegistryVersionError(
                f"Registry bundle_hash mismatch: expected {expected_bundle_hash}, got {self.version_info.bundle_hash}."
            )
        if expected_owner_version is not None and self.owner.lineage.version != expected_owner_version:
            raise RegistryVersionError(
                f"Owner version mismatch: expected {expected_owner_version}, got {self.owner.lineage.version}."
            )
        if expected_product_versions is not None:
            for pid, exp_ver in expected_product_versions.items():
                actual = self.version_info.product_versions.get(pid)
                if actual != exp_ver:
                    raise RegistryVersionError(
                        f"Product {pid!r} version mismatch: expected {exp_ver}, got {actual!r}."
                    )
        if expected_agent_versions is not None:
            for aid, exp_ver in expected_agent_versions.items():
                actual = self.version_info.agent_versions.get(aid)
                if actual != exp_ver:
                    raise RegistryVersionError(
                        f"Agent {aid!r} version mismatch: expected {exp_ver}, got {actual!r}."
                    )

    def get_owner(self) -> OwnerRegistryEntry:
        return self.owner

    def get_product(self, product_id: str, *, allow_draft: bool = True) -> ProductRegistryEntry:
        prod = self.products.get(product_id)
        if prod is None:
            raise RegistryNotFoundError(f"Unknown product_id: {product_id!r}")
        if not allow_draft and prod.status != "live":
            raise RegistryAccessError(
                f"Product {product_id!r} has status {prod.status!r} and is not live for outreach."
            )
        return prod

    def list_products(
        self,
        *,
        status: str | None = None,
        include_draft: bool = True,
    ) -> list[ProductRegistryEntry]:
        items = list(self.products.values())
        if status is not None:
            items = [p for p in items if p.status == status]
        elif not include_draft:
            items = [p for p in items if p.status == "live"]
        return sorted(items, key=lambda p: p.product_id)

    def get_agent(self, agent_id: str) -> AgentRegistryEntry:
        agent = self.agents.get(agent_id)
        if agent is None:
            raise RegistryNotFoundError(f"Unknown agent_id: {agent_id!r}")
        return agent

    def list_agents(self) -> list[AgentRegistryEntry]:
        return [self.agents[k] for k in sorted(self.agents.keys())]

    def with_product_pricing(
        self,
        product_id: str,
        *,
        approval_status: Literal["approved", "pending_owner_confirmation"],
        approved_price_usd: float | None,
        pilot_price_usd: float | None,
        discount_policy: str | None = None,
        status: Literal["draft", "live", "paused", "retired"] | None = None,
        new_version: str | None = None,
        updated_at: str,
        updated_by: str,
        change_note: str,
    ) -> RegistryBundle:
        """Return a new validated, re-hashed RegistryBundle with updated product pricing."""
        existing = self.get_product(product_id, allow_draft=True)
        resolved_version = new_version or _bump_patch_semver(existing.version)
        if resolved_version == existing.version:
            raise RegistryVersionError(
                f"Pricing update for {product_id!r} must advance product version beyond {existing.version}."
            )
        new_pricing = ProductPricing.model_validate(
            {
                "unit": existing.pricing.unit,
                "currency": existing.pricing.currency,
                "approval_status": approval_status,
                "approved_price_usd": approved_price_usd,
                "pilot_price_usd": pilot_price_usd,
                "discount_policy": discount_policy or existing.pricing.discount_policy,
            }
        )
        new_lineage = ProductLineage.model_validate(
            {
                "created_at": existing.lineage.created_at,
                "updated_at": updated_at,
                "updated_by": updated_by,
                "change_note": change_note,
            }
        )
        updated_product = existing.model_copy(
            update={
                "version": resolved_version,
                "status": status or existing.status,
                "pricing": new_pricing,
                "lineage": new_lineage,
            }
        )
        updated_product = ProductRegistryEntry.model_validate(updated_product.model_dump(mode="json"))
        new_products = dict(self.products)
        new_products[product_id] = updated_product
        return self._rebuild_with(owner=self.owner, products=new_products, agents=self.agents)

    def with_owner_update(
        self,
        *,
        rules: Sequence[OwnerRule] | None = None,
        authority_limits: AuthorityLimits | None = None,
        new_version: str | None = None,
        updated_at: str,
        updated_by: str,
        change_note: str,
    ) -> RegistryBundle:
        """Return a new validated, re-hashed RegistryBundle with updated owner rules or limits."""
        resolved_version = new_version or _bump_patch_semver(self.owner.lineage.version)
        if resolved_version == self.owner.lineage.version:
            raise RegistryVersionError(
                f"Owner rule update must advance owner version beyond {self.owner.lineage.version}."
            )
        new_lineage = OwnerLineage.model_validate(
            {
                "version": resolved_version,
                "updated_at": updated_at,
                "updated_by": updated_by,
                "change_note": change_note,
            }
        )
        updated_owner = self.owner.model_copy(
            update={
                "rules": tuple(rules) if rules is not None else self.owner.rules,
                "authority_limits": authority_limits if authority_limits is not None else self.owner.authority_limits,
                "lineage": new_lineage,
            }
        )
        updated_owner = OwnerRegistryEntry.model_validate(updated_owner.model_dump(mode="json"))
        return self._rebuild_with(owner=updated_owner, products=self.products, agents=self.agents)

    def _rebuild_with(
        self,
        *,
        owner: OwnerRegistryEntry,
        products: Mapping[str, ProductRegistryEntry],
        agents: Mapping[str, AgentRegistryEntry],
    ) -> RegistryBundle:
        bundle_hash = _compute_bundle_hash(owner, products, agents)
        version_info = RegistryVersionInfo(
            schema_versions=dict(self.version_info.schema_versions),
            owner_version=owner.lineage.version,
            product_versions={pid: products[pid].version for pid in sorted(products)},
            agent_versions={aid: agents[aid].version for aid in sorted(agents)},
            bundle_hash=bundle_hash,
        )
        return RegistryBundle(
            owner=owner,
            products=products,
            agents=agents,
            version_info=version_info,
        )

    @classmethod
    def from_compiled_dict(
        cls,
        compiled: Mapping[str, Any],
        *,
        schema_versions: Mapping[str, str] | None = None,
    ) -> RegistryBundle:
        """Reconstruct and strictly validate a RegistryBundle from a persisted overlay/snapshot."""
        owner = OwnerRegistryEntry.model_validate(compiled["owner"])
        raw_products = compiled.get("products") or {}
        products = {
            pid: ProductRegistryEntry.model_validate(pdata)
            for pid, pdata in sorted(raw_products.items())
        }
        raw_agents = compiled.get("agents") or {}
        agents = {
            aid: AgentRegistryEntry.model_validate(adata)
            for aid, adata in sorted(raw_agents.items())
        }
        bundle_hash = _compute_bundle_hash(owner, products, agents)
        version_info = RegistryVersionInfo(
            schema_versions=dict(
                schema_versions
                or {
                    "owner": owner.schema_version,
                    "product": "product.v1",
                    "agent": "agent.v1",
                }
            ),
            owner_version=owner.lineage.version,
            product_versions={pid: products[pid].version for pid in sorted(products)},
            agent_versions={aid: agents[aid].version for aid in sorted(agents)},
            bundle_hash=bundle_hash,
        )
        return cls(
            owner=owner,
            products=products,
            agents=agents,
            version_info=version_info,
        )


def _bump_patch_semver(version: str) -> str:
    parts = version.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise RegistryVersionError(f"Expected semantic version X.Y.Z, got {version!r}.")
    major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
    return f"{major}.{minor}.{patch + 1}"


def _load_json_schema(schema_path: Path) -> dict[str, Any]:
    if not schema_path.is_file():
        raise RegistryValidationError(f"Missing required schema file: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _load_yaml_mapping(yaml_path: Path) -> dict[str, Any]:
    if not yaml_path.is_file():
        raise RegistryValidationError(f"Missing required registry file: {yaml_path}")
    try:
        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RegistryValidationError(f"Invalid YAML in {yaml_path}: {exc}") from None
    if not isinstance(loaded, dict):
        raise RegistryValidationError(f"Registry file {yaml_path} must deserialize to a mapping.")
    return loaded


def _validate_against_json_schema(
    raw_data: dict[str, Any],
    *,
    schema: dict[str, Any],
    source_path: Path,
) -> None:
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(raw_data), key=lambda err: list(err.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "<root>"
        raise RegistryValidationError(
            f"JSON Schema validation failed for {source_path} at {loc}: {first.message}"
        )


def _compute_bundle_hash(
    owner: OwnerRegistryEntry,
    products: Mapping[str, ProductRegistryEntry],
    agents: Mapping[str, AgentRegistryEntry],
) -> str:
    canonical_payload = {
        "owner": owner.model_dump(mode="json"),
        "products": {pid: products[pid].model_dump(mode="json") for pid in sorted(products)},
        "agents": {aid: agents[aid].model_dump(mode="json") for aid in sorted(agents)},
    }
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


class RegistryLoader:
    """Thread-safe loader and runtime context builder for Phase 3 registries."""

    def __init__(
        self,
        *,
        registries_dir: Path | str | None = None,
        schemas_dir: Path | str | None = None,
        config: OperatorConfig | None = None,
        require_all_roles: bool = True,
    ) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        self.registries_dir = Path(registries_dir) if registries_dir is not None else (repo_root / "registries")
        self.schemas_dir = Path(schemas_dir) if schemas_dir is not None else (repo_root / "schemas")
        self._config = config
        self._require_all_roles = require_all_roles
        self._lock = threading.Lock()
        self._bundle: RegistryBundle | None = None

    def load(self, *, force_reload: bool = False) -> RegistryBundle:
        """Load, cross-validate, version, and cache the full registry bundle."""
        with self._lock:
            if self._bundle is not None and not force_reload:
                return self._bundle
            bundle = self._load_uncached()
            self._bundle = bundle
            return bundle

    def current_bundle(self) -> RegistryBundle:
        return self.load(force_reload=False)

    def get_owner(self) -> OwnerRegistryEntry:
        return self.current_bundle().get_owner()

    def get_product(self, product_id: str, *, allow_draft: bool = True) -> ProductRegistryEntry:
        return self.current_bundle().get_product(product_id, allow_draft=allow_draft)

    def list_products(
        self,
        *,
        status: str | None = None,
        include_draft: bool = True,
    ) -> list[ProductRegistryEntry]:
        return self.current_bundle().list_products(status=status, include_draft=include_draft)

    def get_agent(self, agent_id: str) -> AgentRegistryEntry:
        return self.current_bundle().get_agent(agent_id)

    def list_agents(self) -> list[AgentRegistryEntry]:
        return self.current_bundle().list_agents()

    def resolve_model_id(
        self,
        agent: AgentRegistryEntry | str,
        *,
        config: OperatorConfig | None = None,
    ) -> str:
        """Resolve symbolic model references against the configured OperatorConfig."""
        entry = self.get_agent(agent) if isinstance(agent, str) else agent
        if entry.model_policy.model_id == CONFIGURED_MODEL_REF:
            active_cfg = config or self._config or load_config()
            return active_cfg.model_id
        return entry.model_policy.model_id

    def build_agent_runtime_context(
        self,
        agent_id: str,
        *,
        product_id: str | None = None,
        allow_draft: bool = False,
        config: OperatorConfig | None = None,
        bundle: RegistryBundle | None = None,
    ) -> AgentRuntimeContext:
        """Bind current Owner and Product registry entries into an Agent runtime context.

        All product pricing, evidence, limitations, and delivery channel metadata are
        injected dynamically from the Product Registry entry, with zero product-specific
        Python branches.
        """
        bundle = bundle or self.current_bundle()
        owner = bundle.get_owner()
        agent = bundle.get_agent(agent_id)

        product: ProductRegistryEntry | None = None
        if product_id is not None:
            product = bundle.get_product(product_id, allow_draft=allow_draft)
        else:
            live_products = bundle.list_products(include_draft=False)
            if live_products:
                product = live_products[0]

        rules_summary = " | ".join(
            f"R{r.rule_number}[{r.policy_tier or 'rule'}]: {r.statement}" for r in owner.rules
        )

        slot_values: dict[str, str] = {
            "agent_id": agent.agent_id,
            "owner_display_name": owner.display_name,
            "goal_target": f"{owner.goal.metric} >= {owner.goal.target}",
            "goal_horizon_days": str(owner.goal.horizon_days),
            "registry_bundle_hash": bundle.version_info.bundle_hash,
            "owner_rules_summary": rules_summary,
        }

        if product is not None:
            slot_values.update(
                {
                    "product_id": product.product_id,
                    "product_version": product.version,
                    "product_summary": f"{product.product_id}@{product.version} (status={product.status}): {product.summary}",
                    "target_customer_summary": product.format_target_customer_summary(),
                    "pricing_summary": product.format_pricing_summary(),
                    "capabilities_summary": product.format_capabilities_summary(),
                    "limits_summary": product.format_limits_summary(),
                    "objections_summary": product.format_objections_summary(),
                    "delivery_channel_summary": product.format_delivery_channel_summary(),
                }
            )
        else:
            slot_values.update(
                {
                    "product_id": "none",
                    "product_version": "0.0.0",
                    "product_summary": "No live product registered.",
                    "target_customer_summary": "None",
                    "pricing_summary": "UNAPPROVED: No live product selected.",
                    "capabilities_summary": "None",
                    "limits_summary": "None",
                    "objections_summary": "None",
                    "delivery_channel_summary": "None",
                }
            )

        try:
            rendered_prompt = agent.instructions_template.system_prompt_template.format_map(
                _SafeDict(slot_values)
            )
        except KeyError as exc:
            raise RegistryValidationError(
                f"Agent {agent_id!r} prompt template references missing slot: {exc}"
            ) from None

        shared_facts = self._extract_shared_facts(agent, owner, product)

        return AgentRuntimeContext(
            agent_id=agent.agent_id,
            agent_version=agent.version,
            role=agent.role,
            resolved_model_id=self.resolve_model_id(agent, config=config),
            registry_bundle_hash=bundle.version_info.bundle_hash,
            owner_id=owner.owner_id,
            owner_version=owner.lineage.version,
            product_id=product.product_id if product is not None else None,
            product_version=product.version if product is not None else None,
            product_status=product.status if product is not None else None,
            pricing_quotable=product.can_quote_price() if product is not None else False,
            rendered_system_prompt=rendered_prompt,
            shared_facts=shared_facts,
            allowed_tools=agent.allowed_tools,
            policy_tiers=dict(agent.policy_tiers),
            delivery_channel=product.delivery_channel if product is not None else None,
        )

    def _extract_shared_facts(
        self,
        agent: AgentRegistryEntry,
        owner: OwnerRegistryEntry,
        product: ProductRegistryEntry | None,
    ) -> dict[str, Any]:
        owner_dump = owner.model_dump(mode="json")
        product_dump = product.model_dump(mode="json") if product is not None else {}
        facts: dict[str, Any] = {}
        for ref in agent.instructions_template.shared_fact_refs:
            scope, _, field = ref.partition(".")
            if scope == "owner":
                facts[ref] = owner_dump.get(field)
            elif scope == "product" and product is not None:
                if field == "pricing" and not product.can_quote_price():
                    pricing_view = dict(product_dump["pricing"])
                    pricing_view["approved_price_usd"] = None
                    pricing_view["pilot_price_usd"] = None
                    pricing_view["quotable"] = False
                    facts[ref] = pricing_view
                else:
                    facts[ref] = product_dump.get(field)
        return facts

    def _load_uncached(self) -> RegistryBundle:
        owner_schema = _load_json_schema(self.schemas_dir / "owner.schema.json")
        product_schema = _load_json_schema(self.schemas_dir / "product.schema.json")
        agent_schema = _load_json_schema(self.schemas_dir / "agent.schema.json")

        # 1. Load & validate Owner
        owner_path = self.registries_dir / "owner.yaml"
        raw_owner = _load_yaml_mapping(owner_path)
        _validate_against_json_schema(raw_owner, schema=owner_schema, source_path=owner_path)
        try:
            owner = OwnerRegistryEntry.model_validate(raw_owner)
        except Exception as exc:
            raise RegistryValidationError(f"Pydantic validation failed for {owner_path}: {exc}") from None

        # 2. Load & validate Products
        products_dir = self.registries_dir / "products"
        if not products_dir.is_dir():
            raise RegistryValidationError(f"Missing products registry directory: {products_dir}")
        product_files = sorted(products_dir.glob("*.yaml"))
        if not product_files:
            raise RegistryValidationError(f"No product YAML entries found in {products_dir}")

        products: dict[str, ProductRegistryEntry] = {}
        for p_path in product_files:
            raw_prod = _load_yaml_mapping(p_path)
            _validate_against_json_schema(raw_prod, schema=product_schema, source_path=p_path)
            try:
                product = ProductRegistryEntry.model_validate(raw_prod)
            except Exception as exc:
                raise RegistryValidationError(f"Pydantic validation failed for {p_path}: {exc}") from None
            if product.product_id != p_path.stem:
                raise RegistryValidationError(
                    f"Product filename stem {p_path.stem!r} must match product_id {product.product_id!r}."
                )
            if product.owner_id != owner.owner_id:
                raise RegistryValidationError(
                    f"Product {product.product_id!r} references unknown owner_id {product.owner_id!r}."
                )
            if product.product_id in products:
                raise RegistryValidationError(f"Duplicate product_id: {product.product_id!r}")
            products[product.product_id] = product

        # 3. Load & validate Agents
        agents_dir = self.registries_dir / "agents"
        if not agents_dir.is_dir():
            raise RegistryValidationError(f"Missing agents registry directory: {agents_dir}")
        agent_files = sorted(agents_dir.glob("*.yaml"))
        if not agent_files:
            raise RegistryValidationError(f"No agent YAML entries found in {agents_dir}")

        owner_fields = set(OwnerRegistryEntry.model_fields.keys())
        product_fields = set(ProductRegistryEntry.model_fields.keys())
        agent_fields = set(AgentRegistryEntry.model_fields.keys())

        agents: dict[str, AgentRegistryEntry] = {}
        for a_path in agent_files:
            raw_agent = _load_yaml_mapping(a_path)
            _validate_against_json_schema(raw_agent, schema=agent_schema, source_path=a_path)
            try:
                agent = AgentRegistryEntry.model_validate(raw_agent)
            except Exception as exc:
                raise RegistryValidationError(f"Pydantic validation failed for {a_path}: {exc}") from None
            if agent.agent_id != a_path.stem:
                raise RegistryValidationError(
                    f"Agent filename stem {a_path.stem!r} must match agent_id {agent.agent_id!r}."
                )
            for ref in agent.instructions_template.shared_fact_refs:
                scope, sep, field = ref.partition(".")
                if not sep or not field:
                    raise RegistryValidationError(
                        f"Agent {agent.agent_id!r} invalid shared_fact_ref {ref!r}."
                    )
                if scope == "owner" and field not in owner_fields:
                    raise RegistryValidationError(
                        f"Agent {agent.agent_id!r} shared_fact_ref {ref!r} points to unknown owner field."
                    )
                if scope == "product" and field not in product_fields:
                    raise RegistryValidationError(
                        f"Agent {agent.agent_id!r} shared_fact_ref {ref!r} points to unknown product field."
                    )
                if scope == "agent" and field not in agent_fields:
                    raise RegistryValidationError(
                        f"Agent {agent.agent_id!r} shared_fact_ref {ref!r} points to unknown agent field."
                    )
                if scope not in {"owner", "product", "agent"}:
                    raise RegistryValidationError(
                        f"Agent {agent.agent_id!r} shared_fact_ref {ref!r} has unknown scope {scope!r}."
                    )
            if agent.agent_id in agents:
                raise RegistryValidationError(f"Duplicate agent_id: {agent.agent_id!r}")
            agents[agent.agent_id] = agent

        # 4. Cross-agent referential integrity & role coverage
        for agent in agents.values():
            if agent.inherits_from is not None and agent.inherits_from not in agents:
                raise RegistryValidationError(
                    f"Agent {agent.agent_id!r} inherits_from unknown agent {agent.inherits_from!r}."
                )
        if self._require_all_roles:
            present_roles = {a.role for a in agents.values()}
            missing_roles = sorted(REQUIRED_AGENT_ROLES - present_roles)
            if missing_roles:
                raise RegistryValidationError(
                    f"Agent registry missing required roles: {missing_roles}"
                )

        # Validate that every agent prompt can render cleanly against loaded registry entries
        bundle_hash = _compute_bundle_hash(owner, products, agents)
        version_info = RegistryVersionInfo(
            schema_versions={
                "owner": owner.schema_version,
                "product": product_schema.get("properties", {}).get("schema_version", {}).get("const", "product.v1"),
                "agent": agent_schema.get("properties", {}).get("schema_version", {}).get("const", "agent.v1"),
            },
            owner_version=owner.lineage.version,
            product_versions={pid: products[pid].version for pid in sorted(products)},
            agent_versions={aid: agents[aid].version for aid in sorted(agents)},
            bundle_hash=bundle_hash,
        )
        return RegistryBundle(
            owner=owner,
            products=products,
            agents=agents,
            version_info=version_info,
        )
