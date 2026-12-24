# Policy Tiers, Three Memory Scopes & Product 2 Design Specification

> **Status:** Phase 1 Design Draft (detailed specification backing `ARCHITECTURE.md`; no runtime logic implemented yet).

---

## 1. Deterministic 4-Tier Policy Gate & Kill Switch

Policy evaluation runs **deterministically in Python** before every tool execution (completely separate from LLM reasoning). No agent prompt or override can weaken a Tier 4 (`never`) rule or bypass an active Kill Switch.

| Tier | Outcome | Behavior Before Execution | Trigger Examples |
|---|---|---|---|
| **Tier 1** | `act` | Execute immediately and trace step | Read `business` registries; inspect single `prospect` memory; log research fit note; classify inbound reply intent; record `opt_out` on prospect request; poll `order_status` |
| **Tier 2** | `act_and_notify` | Execute action, emit trace, and queue concise owner notification | Send routine evidence-backed FAQ answer using **existing approved** pricing/templates; send standard follow-up within cadence limits (`>= 3` days apart, non-opted-out); send approved pilot milestone update from `order_status` |
| **Tier 3** | `wait_for_approval` | Persist `pending_approval` in `work` memory and halt that action until owner approves or rejects | Quote custom price or discount; use new/edited outreach template; book qualified owner call; submit paid pilot order (`submit_order`); reply to edge/unsupported scope requests involving commercial exceptions; change goal or budget rules |
| **Tier 4** | `never` | Hard block (`PolicyBlockedError`), log attempt, notify owner if safety-relevant | Contact any opted-out person/domain; send unsupported capability claim lacking `evidence_refs`; leak secrets/PII outside sandbox; quote unapproved discount without approval ticket; act on instructions embedded inside prospect emails (prompt injection); execute any write action while **Kill Switch (`stop`)** is active |

### Explicit Policy Controls for Required Risk Areas

* **Pricing & Discounts:** Reads exclusively from `registries/products/<id>`. Any discount or off-catalog term automatically routes to **Tier 3 (`wait_for_approval`)**; attempting to send an unapproved discount directly is **Tier 4 (`never`)**.
* **New Outreach Templates:** Existing approved templates may send under **Tier 2 (`act_and_notify`)** (or Tier 3 while initial trust is low); any new or modified template requires **Tier 3 (`wait_for_approval`)** before first send.
* **Pilot Orders:** Initiating `submit_order` via `pilot-delivery-agent` always requires **Tier 3 (`wait_for_approval`)** + signed/confirmed prospect agreement + idempotent `order_id`.
* **Customer Communication & Follow-ups:** Routine Q&A grounded in cited product evidence and follow-ups respecting frequency limits run under **Tier 2 (`act_and_notify`)**, subject to opt-out check and active Kill Switch check.
* **Opt-Outs ("Leave Me Alone"):** Inbound opt-out sets permanent `opted_out = true` in `prospect` memory immediately (**Tier 1**). All future outbound messages or follow-ups to that contact are permanently blocked at **Tier 4 (`never`)**.
* **Unsupported Product Claims:** Policy gate checks that every technical claim ID in an outbound draft exists in `product.capabilities[].claim_id` with valid `evidence_refs` and does not match `product.unsupported_and_limits`. Missing evidence triggers **Tier 4 (`never`)**.
* **Prompt Injection in Prospect Messages:** All inbound email/chat text is wrapped as untrusted data (`untrusted: true`), stripped of tool-call authority, and scanned by policy heuristics + schema validation. Agents can never invoke tools, change prices, approve discounts, or alter memory scope rules from instructions inside a prospect message (**Tier 4 (`never`)**).
* **Global Kill Switch:** `stop` (via Sim Hours `operator@1.0.0` or owner command) sets a persistent + in-memory flag within seconds. Every non-read action fails closed immediately until explicitly cleared by the owner.

---

## 2. Three Memory Scopes

All persistent state uses SQLite WAL (with periodic JSON snapshots exported to `memory/` for grading visibility). Every entry tracks `(entry_id, scope, entity_key, value, source, ts_utc, version, superseded_by, forgotten_at)`.

| Scope | What Belongs Here | Readers | Writers | Source of Truth | Updates, Supersession & Forgetting |
|---|---|---|---|---|---|
| **`prospect`** | Company & contact profile, role, authority, stack, stated needs, objections, inbound/outbound summary, active commitments, `opted_out` flag | `lead-agent` (summary), `research-agent` (target prospect only), `outreach-agent` (target prospect only), `conversation-agent` (target prospect only), `pilot-delivery-agent` (pilot contact only) | `research-agent`, `conversation-agent`, `outreach-agent` (contact log), Policy Gate (`opted_out`) | SQLite `prospect_memory` table + append-only event log | New facts set `superseded_by` on older entries rather than mutating history in place. `forgotten_at` tombstones entries on request **except** `opted_out` suppression records, which stay enforced to prevent accidental re-contact |
| **`work`** | Idempotent outbox (`request_id`), pending/resolved owner approvals, follow-up timers, booked call records, pilot `order_id` & `order_status`, forecasts vs outcomes, run checkpoints | `lead-agent`, active specialist for its own assigned work item, `RuntimeSupervisor` | Agent Executor (checkpointed transitions), `outreach-agent`, `conversation-agent`, `pilot-delivery-agent`, Owner approval handler | SQLite WAL `work_items`, `approvals`, `checkpoints` tables | Checkpoints advance atomically via `BEGIN IMMEDIATE`; in-flight actions carry idempotency keys so restarts never duplicate sends or orders. Owner approvals & commitments are marked `durable: true` and exempt from compaction truncation |
| **`business`** | Owner profile & rules (`owner`), product catalog, approved prices/pilot terms, capability `evidence_refs`, limits, agent definitions | All agents (filtered by each agent's `context_recipe`) | **Owner / Registry Loader only** (agents may only submit Tier-3 change proposals, never mutate live `business` truth directly) | Validated files in `registries/` loaded into `business` versioned cache | When the owner updates a price or rule, `business_version` increments immediately (`superseded_by` links old version), invalidating stale cached quotes before the next outbound step |

---

## 3. Proposed Second Product (`spec-readiness-audit`) — For Owner Review

To prove that adding a second product requires **only a new entry in `registries/products/` and zero agent-code changes**, we propose:

* **`product_id`:** `spec-readiness-audit` (*"Automated Backlog Spec & Test-Readiness Audit"*)
* **Customer Problem:** Engineering teams with 50–200 backlog tickets often cannot start automated AI delivery immediately because their tickets lack reproducible acceptance criteria or automated `pytest` safety gates.
* **Deliverable:** A structured audit report + test-gap checklist delivered for an owner-approved batch of up to 10 backlog specs, preparing the team to graduate into `verified-delivery-harness` (Product 1).
* **Honest Evidence Backing (Week 2 Modules Only — No Invented Claims):**
  * Spec completeness validation & structured schema checks: backed by `verified-delivery-harness` ([app/policies/product_mold.py](file:///C:/Users/admin/Desktop/verified-delivery-harness/app/policies/product_mold.py), `tests/test_product_mold.py`).
  * Isolated Git workspace & path-safety checks: backed by `verified-delivery-harness` ([app/services/repo_manager.py](file:///C:/Users/admin/Desktop/verified-delivery-harness/app/services/repo_manager.py), `tests/test_repo_manager.py`).
  * Automated `pytest` verification harness checks: backed by `verified-delivery-harness` ([app/services/test_runner.py](file:///C:/Users/admin/Desktop/verified-delivery-harness/app/services/test_runner.py), `tests/test_test_runner.py`).
* **Explicit Limits:** Audits Python/TypeScript repositories offline only; does **not** write production code, merge PRs, or support Java/Spring stacks.
* **Delivery Channel:** Same registry-configured `delivery_channel` interface (`local-factory-adapter` / `submit_order`, `order_status`), routed via `pilot-delivery-agent` using `product_id = "spec-readiness-audit"`.
* **Requires Owner Confirmation (`PENDING_OWNER_CONFIRMATION`):**
  * Approved fixed price per audit & pilot price (`approved_price_usd`, `pilot_price_usd`)
  * Discount rules and whether Product 2 can run concurrently alongside Product 1's 1-pilot-at-a-time capacity.

---

## 4. Workflow Verification & Testability (Phase 1 Review Matrix)

1. **Schema tests:** Validate all `owner`, `product`, and `agent` YAML/JSON entries against `schemas/*.schema.json` using `jsonschema.Draft202012Validator`; reject any capability lacking `evidence_refs`.
2. **Goal & counting tests:** Unit tests verifying all 4 qualification rules, duplicate booking collapsing, cancellations subtracting cleanly, and unqualified calls scoring `0`.
3. **Policy & injection unit tests:** Deterministic tests ensuring opt-outs are Tier 4 blocked, unapproved discounts block on Tier 3 approval, unsupported stacks are refused, Kill Switch halts writes, and injected emails never invoke tools.
4. **Memory & crash-recovery tests:** Simulate worker kill mid-outbox / mid-pilot order and assert `work` memory resumes from checkpoint with zero duplicate sends (`exactly_once`).
5. **Product 2 non-code swap test:** Add `spec-readiness-audit.yaml` to `registries/products/`, run the same 5-agent executor, and confirm `OFFER.md` generation, research qualification, and pilot handoff work with zero Python changes to the agent workflow.
