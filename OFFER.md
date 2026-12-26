# Product Catalog & Commercial Offer

> **Single Source of Truth:** Every product capability, evidence reference, limitation, delivery channel, and commercial pricing status in this document comes strictly from [registries/products/](file:///d:/TRP/Operator_Agent/registries/products/verified-delivery-harness.yaml) validated against [schemas/product.schema.json](file:///d:/TRP/Operator_Agent/schemas/product.schema.json). Agents never hardcode product facts in prompts.

---

## 1. Product 1 — `verified-delivery-harness` (Live)

- **Registry Source:** [registries/products/verified-delivery-harness.yaml](file:///d:/TRP/Operator_Agent/registries/products/verified-delivery-harness.yaml) (`v1.0.0`, `status: live`, owner: `owner-dev`)
- **Summary:** Verification-gated software delivery harness (`factory@1.0.0`) that accepts product orders over MCP Relay, discovers role-separated World tools, builds changes inside isolated Git workspaces with `pytest` gates, and handles order delivery.
- **Target Customer:** Engineering teams maintaining **Python**, **FastAPI**, or **TypeScript** repositories with testable acceptance criteria, automated test suites, and a need for isolated Git build workspaces rather than unreviewed direct production deploys.

### Commercial Pricing Status (Truthful Disclosure)

- **Base Registry State:** `pricing.approval_status: pending_owner_confirmation` (`approved_price_usd: null`, `pilot_price_usd: null`, `unit: per_accepted_change`, `currency: USD`). Agents are strictly forbidden by Policy Gate (`unapproved_pricing` -> `wait_for_approval` / `never`) from quoting numeric prices in base configuration without an owner-signed business overlay.
- **Simulated 28-Day Offline Overlay Evolution (`market/owner_decision_ledger.json`):** Inside the synthetic 28-day market simulation only (`sess-market-sim-28d`), `SimulatedOwnerScript` exercised owner pricing confirmation (`v1.0.1`: \$350/change, \$1,500 pilot on Day 1) and an owner price adjustment (`v1.0.2`: \$300/change, \$1,250 pilot on Day 14), automatically invalidating stale pre-change approvals (`apr-5e0ef663dc3840f9`). No live commercial transactions or real owner invoices occurred.

### Evidence-Backed Capabilities

| Claim ID | Capability Statement | Verification Status | Source Evidence |
|---|---|---|---|
| `factory_contract_v1` | Factory Contract v1 tools (`describe`, `submit_order`, `order_status`, `deliver`) with SQLite WAL atomic order/delivery idempotency | `verified_offline` | `verified-delivery-harness/CLAIMS.md`, `app/contract.py`, `app/handlers.py`, `app/order_store.py`, `tests/test_handlers.py` |
| `ram_only_credentials` | Per-run `factory_token`, `app_token`, and `webhook_secret` held strictly in RAM (`OrderRuntimeRegistry`) and redacted from SQLite/logs | `verified_offline` | `verified-delivery-harness/CLAIMS.md`, `app/services/runtime_state.py`, `app/config.py`, `tests/test_runtime_state.py` |
| `role_separated_world_discovery` | Role-separated World MCP discovery (`factory` vs `app`) with cursor pagination and 60-question SQLite budget (28 factory, 23 app tools live in Larkspur Run 3) | `verified_live` | `verified-delivery-harness/CLAIMS.md`, `RESULTS.md`, `conversations/larkspur-order-1-discovery-tools.json`, `tests/test_world_discovery.py` |
| `isolated_git_and_pytest_gate` | Isolated Git workspace builds with 40-char SHA commits, subprocess `pytest` verification gates, and release tracking | `verified_offline` | `verified-delivery-harness/CLAIMS.md`, `app/services/repo_manager.py`, `test_runner.py`, `release_manager.py`, `tests/test_phase3_integration.py` |

### Unsupported Stacks, Known Gaps & Prohibitions

- **Unsupported Stacks:** `Java`, `Spring`, and unreviewed direct production deployments outside verification gates.
- **Known Gaps (from Week 2 & Product Registry):**
  - No GitHub or Git issue creation under a harness identity is implemented.
  - Week 2 local databases record `0` completed live customer deployments/releases (`Larkspur Run 3` halted in Discovery due to an invalid `persona_id`).
  - `verified-delivery-harness/app/main.py` does not wire live webhook extraction or deferred-ticket resumption.
- **Prohibitions:** Never quote unapproved numeric prices/discounts without Tier-3 owner approval; never claim live customer deployments or GitHub issue creation; never accept Java/Spring or unverified direct-to-prod requests.

---

## 2. Product 2 — `spec-readiness-audit` (Draft Registry-Only Swappable Offer)

- **Registry Source:** [registries/products/spec-readiness-audit.yaml](file:///d:/TRP/Operator_Agent/registries/products/spec-readiness-audit.yaml) (`v0.1.0`, `status: draft`, owner: `owner-dev`)
- **Summary:** Structured specification completeness and automated `pytest` readiness audit for an owner-approved batch of up to 10 backlog specs (`per_audit_batch`) ahead of onboarding onto `verified-delivery-harness`.
- **Supported Stacks:** `Python`, `FastAPI`, `TypeScript`.
- **Pricing Status:** `pending_owner_confirmation` (`approved_price_usd: null`, `pilot_price_usd: null`).
- **Evidence-Backed Capabilities (All `verified_offline` in Week 2):**
  - `spec_mold_schema_validation` (`app/policies/product_mold.py`, `tests/test_product_mold.py`)
  - `isolated_repo_containment_check` (`app/services/repo_manager.py`, `tests/test_repo_manager.py`)
  - `pytest_gate_readiness_check` (`app/services/test_runner.py`, `tests/test_test_runner.py`)
- **Prohibitions:** Cannot be pitched in live outbound sales while `status: draft` (`only_live_products_for_outreach` / Policy Gate block verified in [tests/test_registries.py](file:///d:/TRP/Operator_Agent/tests/test_registries.py) and [tests/test_policy_and_approvals.py](file:///d:/TRP/Operator_Agent/tests/test_policy_and_approvals.py)). Swapping or activating this product requires only registry configuration changes and zero agent workflow code edits.
