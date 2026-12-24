"""Phase 3 acceptance and validation tests for Owner, Product, and Agent registries."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest
import yaml

from operator_agent.config import OperatorConfig
from operator_agent.registries import (
    CONFIGURED_MODEL_REF,
    REQUIRED_AGENT_ROLES,
    RegistryAccessError,
    RegistryLoader,
    RegistryValidationError,
    RegistryVersionError,
)


def _copy_registries(tmp_path: Path) -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parent.parent
    reg_dst = tmp_path / "registries"
    sch_dst = tmp_path / "schemas"
    shutil.copytree(repo_root / "registries", reg_dst)
    shutil.copytree(repo_root / "schemas", sch_dst)
    return reg_dst, sch_dst


def test_real_registries_load_validate_and_preserve_unapproved_pricing_and_draft() -> None:
    loader = RegistryLoader()
    bundle = loader.load()

    # 1. Owner record matches approved details and Phase 1 schema
    owner = loader.get_owner()
    assert owner.schema_version == "owner.v1"
    assert owner.owner_id == "owner-dev"
    assert owner.display_name == "Hawa Ebrahim Hamid"
    assert owner.goal.metric == "qualified_calls_booked"
    assert owner.goal.target == 4
    assert owner.goal.horizon_days == 28
    assert len(owner.rules) >= 10

    # 2. Both products load and preserve unapproved pricing + draft Product 2
    all_products = loader.list_products(include_draft=True)
    assert [p.product_id for p in all_products] == [
        "spec-readiness-audit",
        "verified-delivery-harness",
    ]
    live_products = loader.list_products(include_draft=False)
    assert [p.product_id for p in live_products] == ["verified-delivery-harness"]

    p1 = loader.get_product("verified-delivery-harness")
    assert p1.status == "live"
    assert p1.pricing.unit == "per_accepted_change"
    assert p1.pricing.approval_status == "pending_owner_confirmation"
    assert p1.pricing.approved_price_usd is None
    assert p1.pricing.pilot_price_usd is None
    assert p1.can_quote_price() is False
    assert p1.delivery_channel.contract_name == "factory@1.0.0"

    p2 = loader.get_product("spec-readiness-audit", allow_draft=True)
    assert p2.status == "draft"
    assert p2.pricing.unit == "per_audit_batch"
    assert p2.pricing.approval_status == "pending_owner_confirmation"
    assert p2.pricing.approved_price_usd is None
    assert p2.pricing.pilot_price_usd is None
    assert p2.can_quote_price() is False

    # 3. Lead + 4 specialist agents load with configured model ref and no product duplication
    agents = loader.list_agents()
    assert {a.agent_id for a in agents} == {
        "lead-agent",
        "research-agent",
        "outreach-agent",
        "conversation-agent",
        "pilot-delivery-agent",
    }
    assert {a.role for a in agents} == REQUIRED_AGENT_ROLES
    for agent in agents:
        assert agent.model_policy.model_id == CONFIGURED_MODEL_REF
        prompt = agent.instructions_template.system_prompt_template.lower()
        assert "verified-delivery-harness" not in prompt
        assert "spec-readiness-audit" not in prompt
        assert "factory@1.0.0" not in prompt
        assert "per_accepted_change" not in prompt
        assert "per_audit_batch" not in prompt

    assert bundle.version_info.bundle_hash.startswith("sha256:")


def test_unapproved_prices_cannot_be_quoted_and_configured_model_resolves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPERATOR_MODEL_ID", "configured/model-from-env")
    loader = RegistryLoader()

    # Draft Product 2 is blocked from non-draft live outreach agent contexts.
    with pytest.raises(RegistryAccessError):
        loader.build_agent_runtime_context("outreach-agent", product_id="spec-readiness-audit")

    ctx = loader.build_agent_runtime_context("outreach-agent", product_id="verified-delivery-harness")
    assert ctx.pricing_quotable is False
    assert ctx.resolved_model_id == "configured/model-from-env"
    assert "MUST NOT be quoted" in ctx.rendered_system_prompt
    assert ctx.shared_facts["product.pricing"]["quotable"] is False
    assert ctx.shared_facts["product.pricing"]["approved_price_usd"] is None

    # Explicit config overrides env resolution cleanly without hardcoding models in YAML.
    custom_cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://example.invalid/v1",
        model_id="custom/config-model-v2",
        daily_budget_usd=5.0,
        week2_harness_path=tmp_path,
        relay_url="https://relay.example.test/api/mcp/relay",
    )
    ctx2 = loader.build_agent_runtime_context(
        "conversation-agent",
        product_id="verified-delivery-harness",
        config=custom_cfg,
    )
    assert ctx2.resolved_model_id == "custom/config-model-v2"


def test_same_agents_handle_product_2_purely_via_registry_entry(tmp_path: Path) -> None:
    reg_dir, sch_dir = _copy_registries(tmp_path)

    # First verify draft access works explicitly via allow_draft=True across all 5 agents.
    draft_loader = RegistryLoader(registries_dir=reg_dir, schemas_dir=sch_dir)
    for agent_id in (
        "lead-agent",
        "research-agent",
        "outreach-agent",
        "conversation-agent",
        "pilot-delivery-agent",
    ):
        ctx = draft_loader.build_agent_runtime_context(
            agent_id,
            product_id="spec-readiness-audit",
            allow_draft=True,
        )
        assert ctx.product_id == "spec-readiness-audit"
        assert ctx.product_version == "0.1.0"
        assert ctx.pricing_quotable is False

    # Now add a second live product purely as a YAML file in a temporary registry (no code changes!).
    p2_path = reg_dir / "products" / "spec-readiness-audit.yaml"
    p2_data = yaml.safe_load(p2_path.read_text(encoding="utf-8"))
    p2_data["status"] = "live"
    p2_data["version"] = "1.0.0"
    p2_data["delivery_channel"]["supported_tools"] = ["describe", "submit_order", "order_status"]
    p2_path.write_text(yaml.safe_dump(p2_data, sort_keys=False), encoding="utf-8")

    swapped_loader = RegistryLoader(registries_dir=reg_dir, schemas_dir=sch_dir)
    live_ids = [p.product_id for p in swapped_loader.list_products(include_draft=False)]
    assert live_ids == ["spec-readiness-audit", "verified-delivery-harness"]

    for agent_id in (
        "lead-agent",
        "research-agent",
        "outreach-agent",
        "conversation-agent",
        "pilot-delivery-agent",
    ):
        ctx = swapped_loader.build_agent_runtime_context(
            agent_id,
            product_id="spec-readiness-audit",
            allow_draft=False,
        )
        assert ctx.product_id == "spec-readiness-audit"
        assert ctx.product_status == "live"
        assert ctx.delivery_channel is not None
        assert ctx.delivery_channel.contract_name == "factory@1.0.0"
        if agent_id in {"outreach-agent", "conversation-agent"}:
            assert "spec-readiness-audit@1.0.0" in ctx.rendered_system_prompt
            assert "per_audit_batch" in ctx.rendered_system_prompt


def test_registry_versioning_and_pin_enforcement(tmp_path: Path) -> None:
    reg_dir, sch_dir = _copy_registries(tmp_path)
    loader = RegistryLoader(registries_dir=reg_dir, schemas_dir=sch_dir)
    b1 = loader.load()

    b1.assert_versions(
        expected_bundle_hash=b1.version_info.bundle_hash,
        expected_owner_version="1.0.0",
        expected_product_versions={
            "verified-delivery-harness": "1.0.0",
            "spec-readiness-audit": "0.1.0",
        },
        expected_agent_versions={"lead-agent": "1.0.0"},
    )

    with pytest.raises(RegistryVersionError):
        b1.assert_versions(expected_product_versions={"verified-delivery-harness": "9.9.9"})

    # Mutate a product version and confirm bundle_hash changes deterministically on reload.
    p1_path = reg_dir / "products" / "verified-delivery-harness.yaml"
    p1_data = yaml.safe_load(p1_path.read_text(encoding="utf-8"))
    p1_data["version"] = "1.0.1"
    p1_path.write_text(yaml.safe_dump(p1_data, sort_keys=False), encoding="utf-8")

    b2 = loader.load(force_reload=True)
    assert b2.version_info.bundle_hash != b1.version_info.bundle_hash
    with pytest.raises(RegistryVersionError):
        b2.assert_versions(expected_bundle_hash=b1.version_info.bundle_hash)


def test_invalid_registry_records_are_rejected(tmp_path: Path) -> None:
    # 1. Extra unsupported property rejected by schema & strict Pydantic model.
    reg_dir, sch_dir = _copy_registries(tmp_path / "case1")
    owner_path = reg_dir / "owner.yaml"
    owner_data = yaml.safe_load(owner_path.read_text(encoding="utf-8"))
    owner_data["unexpected_field"] = "bad"
    owner_path.write_text(yaml.safe_dump(owner_data, sort_keys=False), encoding="utf-8")
    with pytest.raises(RegistryValidationError):
        RegistryLoader(registries_dir=reg_dir, schemas_dir=sch_dir).load()

    # 2. Unapproved product containing numeric approved_price_usd is rejected.
    reg_dir2, sch_dir2 = _copy_registries(tmp_path / "case2")
    p1_path = reg_dir2 / "products" / "verified-delivery-harness.yaml"
    p1_data = yaml.safe_load(p1_path.read_text(encoding="utf-8"))
    p1_data["pricing"]["approved_price_usd"] = 199.0
    p1_path.write_text(yaml.safe_dump(p1_data, sort_keys=False), encoding="utf-8")
    with pytest.raises(RegistryValidationError):
        RegistryLoader(registries_dir=reg_dir2, schemas_dir=sch_dir2).load()

    # 3. Capability without evidence_refs is rejected.
    reg_dir3, sch_dir3 = _copy_registries(tmp_path / "case3")
    p1_path3 = reg_dir3 / "products" / "verified-delivery-harness.yaml"
    p1_data3 = yaml.safe_load(p1_path3.read_text(encoding="utf-8"))
    p1_data3["capabilities"][0]["evidence_refs"] = []
    p1_path3.write_text(yaml.safe_dump(p1_data3, sort_keys=False), encoding="utf-8")
    with pytest.raises(RegistryValidationError):
        RegistryLoader(registries_dir=reg_dir3, schemas_dir=sch_dir3).load()

    # 4. Agent writing to business memory or hardcoding dollar price in prompt is rejected.
    reg_dir4, sch_dir4 = _copy_registries(tmp_path / "case4")
    outreach_path = reg_dir4 / "agents" / "outreach-agent.yaml"
    outreach_data = yaml.safe_load(outreach_path.read_text(encoding="utf-8"))
    outreach_data["instructions_template"]["system_prompt_template"] += " Only $99!"
    outreach_path.write_text(yaml.safe_dump(outreach_data, sort_keys=False), encoding="utf-8")
    with pytest.raises(RegistryValidationError):
        RegistryLoader(registries_dir=reg_dir4, schemas_dir=sch_dir4).load()

    # 5. Product referencing unknown owner_id is rejected.
    reg_dir5, sch_dir5 = _copy_registries(tmp_path / "case5")
    p1_path5 = reg_dir5 / "products" / "verified-delivery-harness.yaml"
    p1_data5 = yaml.safe_load(p1_path5.read_text(encoding="utf-8"))
    p1_data5["owner_id"] = "ghost-owner"
    p1_path5.write_text(yaml.safe_dump(p1_data5, sort_keys=False), encoding="utf-8")
    with pytest.raises(RegistryValidationError):
        RegistryLoader(registries_dir=reg_dir5, schemas_dir=sch_dir5).load()
