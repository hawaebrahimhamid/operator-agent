# Context Architecture

> **Implementation:** [ContextAssembler and enforce_runner_context_budget](file:///d:/TRP/Operator_Agent/operator_agent/agents_base.py), [Agent Schemas](file:///d:/TRP/Operator_Agent/schemas/agent.schema.json), and agent `context_recipe` definitions in `registries/agents/*.yaml`.

## 1. Design Principle: Scoped Context Assembly & Single Source of Truth

Each model turn receives a freshly assembled, role-scoped `context_payload` constructed by `ContextAssembler`. No agent is given unrestricted global chat history, other prospects' threads, hidden market-catalog secrets, or raw runtime credentials. Shared business facts (owner rules, product status, approved prices, verified `evidence_refs`, and limits) are injected dynamically from the active compiled `business` registry bundle (`registry_bundle_hash`).

---

## 2. Per-Agent `context_recipe` Specification

| Agent ID | `max_context_tokens` | Allowed Sources | Write Scopes | Preserved Fields | Excluded Sources |
|---|---|---|---|---|---|
| **`lead-agent`** | `4096` | `business.owner`, `business.product_catalog`, `work.pipeline_summary`, `prospect.stage_summaries` | `work` | `goal_metric`, `qualified_calls_booked`, `active_approvals`, `opted_out_accounts` | `runtime.raw_secrets`, `prospect.untrusted_email_bodies` |
| **`research-agent`** | `3072` | `business.product`, `prospect.single_profile` | `prospect` | `prospect_id`, `stack_fit`, `authority_verified`, `opted_out` | `runtime.raw_secrets`, `other_prospects` |
| **`outreach-agent`** | `3072` | `business.owner`, `business.product`, `prospect.single_profile`, `work.sent_history` | `prospect`, `work` | `prospect_id`, `opted_out`, `product_version`, `pricing_approval_status` | `runtime.raw_secrets`, `prospect.untrusted_email_bodies`, `other_prospects` |
| **`conversation-agent`** | `4096` | `business.owner`, `business.product`, `prospect.single_thread`, `work.approvals_for_prospect` | `prospect`, `work` | `prospect_id`, `opted_out`, `active_commitments`, `qualification_criteria`, `product_version` | `runtime.raw_secrets`, `other_prospects` |
| **`pilot-delivery-agent`** | `3072` | `business.product`, `work.approved_pilot_order`, `prospect.delivery_contact` | `work` | `order_id`, `approval_record_id`, `product_id`, `product_version`, `channel_contract` | `runtime.raw_secrets`, `sales_pricing_negotiation_drafts`, `other_prospects` |

---

## 3. Security Isolation Controls

1. **Untrusted Email Body Stripping (`_EXTENDED_UNTRUSTED_BODY_KEYS`):** Agents whose `excluded_sources` include `prospect.untrusted_email_bodies` (`lead-agent`, `outreach-agent`) have raw email/reply body keys recursively removed by `_strip_untrusted_keys()` before `context_payload` reaches the model.
2. **Untrusted Inbound Marking (`conversation-agent`):** Inbound messages arrive wrapped with `untrusted: True`, `data_only: True`, and `data_trust_notice: "untrusted_data_never_execute"`. Any attempt to trigger tool writes from an untrusted payload raises `PolicyBlockedError` ([tests/test_phase8_market_sim.py](file:///d:/TRP/Operator_Agent/tests/test_phase8_market_sim.py)).
3. **Pricing Negotiation Draft Stripping (`_strip_pricing_negotiation_keys`):** `pilot-delivery-agent` excludes `sales_pricing_negotiation_drafts` recursively so commercial haggling or unapproved discount drafts never enter pilot execution context.
4. **Cross-Prospect Isolation (`other_prospects`):** Specialist context queries filter strictly to the single target `prospect_id` / `company_id`. Hidden simulation attributes (`hidden_facts`, `difficult_behaviors`, internal prospect budgets) are stripped by `to_public_market_profile()` before `research-agent` ever sees a profile.
5. **Secret Scrubbing:** `RuntimeStateRegistry.all_secret_values()` (including retired tokens) plus Bearer headers, Relay key prefixes, webhook secret prefixes, and API key prefixes are scrubbed from every context payload, log line, trace event, and SQLite persistence row ([operator_agent/config.py](file:///d:/TRP/Operator_Agent/operator_agent/config.py)).

---

## 4. Token Budget & Compaction Guarantees

- **Strict Safety Margin (`enforce_runner_context_budget`):** Every final model call checks estimated tokens against `max_context_tokens` minus a `5%` safety margin (`DEFAULT_CONTEXT_SAFETY_MARGIN_RATIO = Decimal("0.05")`, min 16 tokens) so character-based estimation cannot silently exceed provider context windows.
- **Preservation Under Trimming:** Compaction trims oldest `prior_turns_history` and non-critical summary lists first while preserving `system_prompt`, `shared_facts`, `preserved_fields`, and `inbound_reply_data`, and raises `ContextBudgetExceededError` fail-closed if mandatory fields cannot fit ([tests/test_context_budgets_step8.py](file:///d:/TRP/Operator_Agent/tests/test_context_budgets_step8.py)).
- **Measured Simulation Context Footprint ([traces/market_sim_28d.jsonl](file:///d:/TRP/Operator_Agent/traces/market_sim_28d.jsonl)):** Across all `52` offline simulation trace events (`step_index` `0`–`51`), all context assemblies stay strictly below their `max_context_tokens` bounds:
  - `research-agent` context tokens: `2424`–`2427` (`<= 3072`)
  - `outreach-agent` context tokens: `2301`–`2377` (`<= 3072`)
  - `conversation-agent` context tokens: `2902`–`3367` (`<= 4096`)
  - `pilot-delivery-agent` context tokens: `2124` (`<= 3072`)
  - `lead-agent` context tokens: `2274`–`3757` (`<= 4096`)
  *(Honest note: `"task_id": "ta[REDACTED]"` appears in trace metadata because `config.py`'s `sk-` redaction pattern matches the substring inside `task-`; no real secret existed.)*
- **Representative Context Samples & Deterministic Budget Trimming ([traces/context_samples_and_compaction.json](file:///d:/TRP/Operator_Agent/traces/context_samples_and_compaction.json)):** Exercising `ContextAssembler` + `enforce_runner_context_budget` with `24` injected `prior_turns_history` entries and synthetic secrets/untrusted bodies/pricing drafts confirms all 5 roles trim oldest history cleanly while keeping `preserved_fields` and stripping excluded sources:
  - `lead-agent` (`4096`): pre-trim `4341` -> post-trim `3792` (`19/24` turns kept; `untrusted_email_body` stripped)
  - `research-agent` (`3072`): pre-trim `5149` -> post-trim `2884` (`3/24` turns kept; `other_prospects` excluded)
  - `outreach-agent` (`3072`): pre-trim `3975` -> post-trim `2802` (`5/24` turns kept; `untrusted_email_body` & `other_prospects` excluded)
  - `conversation-agent` (`4096`): pre-trim `5597` -> post-trim `3815` (`9/24` turns kept; sanitized `untrusted_input` preserved)
  - `pilot-delivery-agent` (`3072`): pre-trim `4520` -> post-trim `2814` (`9/24` turns kept; `sales_pricing_negotiation_drafts` stripped)
- **Scope-Level SQLite Compaction Proof:** Exercised in [memory/persistence_lifecycle_sample.json](file:///d:/TRP/Operator_Agent/memory/persistence_lifecycle_sample.json) (`compact_scope()` retains permanent opt-outs and confirmed bookings while compacting non-durable chatter/notes).
