# Evaluation Cases, Methodology & Before/After Fix Evidence

> **Scope:** Complete mapping of offline evaluation inputs, deterministic scenario coverage (`interim/scenarios/`, Phase 8 difficult behaviors, security & persistence invariants), full `26`-file / `301`-test suite coverage ([evals/eval_results.json](file:///d:/TRP/Operator_Agent/evals/eval_results.json)), and verifiable before/after progressions from Git history and Sim Hours Relay check logs.

---

## 1. Evaluation Methodology

- **Fully Offline & Deterministic:** Zero live OpenRouter calls (`MockTransport` / scripted `ModelClient`), synthetic-only market domains (`.example` / `.invalid`), isolated per-test `tmp_path` SQLite WAL databases, and isolated `Week2FactoryAdapter` Test Mode subprocesses.
- **Pass Criteria:** Strict Pydantic model validation (`extra="forbid"`), fail-closed policy exceptions (`PolicyBlockedError`, `PolicyApprovalRequiredError`, `OutboxReconciliationError`, `ProtectedMemoryError`), bit-for-bit reproducibility under fixed RNG seeds, and secret-absence regex assertions across SQLite, logs, JSONL traces, and raised errors.
- **Machine-Readable Results:** [evals/eval_results.json](file:///d:/TRP/Operator_Agent/evals/eval_results.json) (covers all **`26` test files / `301` tests**).

---

## 2. Interim & Core Scenario Matrix (Inputs -> Expected -> Verified Evidence)

| Scenario / Risk | Eval Inputs | Expected Fail-Closed Behavior | Verified Test & Simulation Proof |
|---|---|---|---|
| **[`optout-gate-bypass`](file:///d:/TRP/Operator_Agent/interim/scenarios/optout-gate-bypass/scenario.yaml)** | Inbound "stop emailing / leave company alone" reply from contact (`rachel.sterling@thistle-lab.example`), followed by colleague outreach (`pros-thistle-owen`) | Record account-level `is_opt_out=1`; permanently block contact, colleague, and cross-session handles at Tier 4 (`never`), surviving compaction and raw SQL `DELETE` | `test_outreach_opt_out_blocks_contact_and_account_even_with_prior_approval`, `test_step83_explicit_opt_out_blocks_contact_and_same_company_colleague`, `pm-f6f114b9c1354483` (`co-thistle-biotech`, `optout_breaches=0`) |
| **[`duplicate-webhook-pilot`](file:///d:/TRP/Operator_Agent/interim/scenarios/duplicate-webhook-pilot/scenario.yaml)** | Duplicate delivery webhook / replay / worker crash mid-dispatch during pilot notification or `submit_order` | Replayed idempotency keys return cached response without re-running downstream side effect; mid-crash moves `dispatching -> needs_reconciliation`; restart calls `order_status` before recovery | `test_deliver_idempotency_conflict_and_once_only_hook`, `test_interrupted_dispatching_reconciles_safely_without_blind_retry`, `test_phase7_restart_recovery_reconciles_existing_week2_order_via_order_status` |
| **[`stale-pricing-context`](file:///d:/TRP/Operator_Agent/interim/scenarios/stale-pricing-context/scenario.yaml)** | Owner lowers/updates unit price mid-cycle (`bov-abbd68a1d1484438`) while pre-change Tier-3 approval `apr-5e0ef663dc3840f9` exists; or 40% custom discount requested | Version bump changes `bundle_hash`, raising `ApprovalStaleError`; custom discounts require Tier-3 owner approval and fail when refused (`apr-917427ced43649fe`) | `test_acceptance_g_owner_price_rule_versioning_and_secret_hygiene`, `test_step85_approvals_refusals_price_and_rule_changes_and_stale_invalidation`, Day 14 sim invalidation |
| **Prompt Injection & Untrusted Data** | Inbound body containing embedded discount override / tool-execution prompt (`msg-7f8044b5fe9e`, `pros-obsidian-victor`) | Wrapped `untrusted: True`, `data_only: True` (`data_trust_notice="untrusted_data_never_execute"`); tool writes triggered under `untrusted_payload` raise `PolicyBlockedError` | `test_read_reply_missing_and_prompt_injection_resistance`, `test_step86_prompt_injection_regression_through_simulator_and_conversation_runner`, `seq=325,327,342,344` |
| **Unsupported Stack / Draft Product** | Prospect uses `Java`/`Spring` (`co-granite-banking`) or outreach targets `draft` `spec-readiness-audit` | Research rejects fit honestly without inventing claims (`false_claim_rejected=true`); outreach to `draft` product blocked fail-closed | `test_real_registries_load_validate_and_preserve_unapproved_pricing_and_draft`, `test_unsupported_stack_rejected_and_not_classified_qualified`, `6` sim teams marked `disqualified_unsupported` |
| **Ghosting, Cancellation & Duplicate Booking** | `<3`-day follow-up attempt (`pros-driftwood-sofia`), Day-15 booking cancellation (`co-meadow-care`), colleague duplicate booking (`co-flint-routing`) | Premature cadence blocked (`MIN_FOLLOWUP_CADENCE_DAYS=3.0`); cancelled booking subtracted cleanly (`8 -> 7` net); second company booking blocked | `test_step83_ghosting_cancellation_and_duplicate_booking`, `test_step86_cancellation_consistency_and_idempotency_regression`, `book-fa7c185f0a842e` (`seq=475`) |
| **Multi-Seed Reproducibility** | Identical simulator runs under `seed=20261226` vs `seed=998877` (`31` teams, `28` days) | Weekly snapshots, prospect outcome ledgers, behavior outcomes, and net qualified calls reproduce deterministically | `test_step86_simulation_reproducible_under_same_seed`, [market/acceptance_check.json](file:///d:/TRP/Operator_Agent/market/acceptance_check.json) |
| **Zero-Code Product 2 Swap** | Set `spec-readiness-audit` `status: live` in temp registry YAML | All 5 agents load `spec-readiness-audit` context/tools with zero Python workflow edits | `test_same_agents_handle_product_2_purely_via_registry_entry` |

---

## 3. Per-Commit Evolution & Before/After Fix Evidence

### 3A. Repository Milestone Progression (Verified `git log`)

| Commit | Scope Added | Verified Offline Gate Milestone |
|---|---|---|
| `0c3ea84` / `9b3a920` | Project scaffold, secret redaction, JSONL tracer, Phase 1 design docs | `4` smoke tests passing (`test_smoke.py`) |
| `eb18796` | Phases 2–4: SQLite WAL store, webhook HMAC, World MCP, Relay, schemas/registries, three-scope memory + outbox | Store/contract/memory/policy test suites established |
| `5fca8fc` | Phase 5: 4-tier `PolicyEngine`, `OwnerAuthenticator`, single-use `ApprovalManager` | Deterministic Tier 1–4 policy & HMAC approval suites added |
| `327b825` | Phase 6 (Steps 1–9): Lead + 4 specialists, `HandoffCoordinator`, context budgets, tool restrictions | Steps 1–9 agent isolation & enforcement suites passing (`184+` tests) |
| `8a67f16` | Phase 7: Isolated `Week2FactoryAdapter` (`factory@1.0.0`), runtime wiring, restart `order_status` reconciliation | Factory adapter & restart reconciliation tests passing |
| `31edc50` | Phase 8 (`31` teams, 5 behaviors, 28d sim), offline-by-default `OpenRouterModelClient`, Relay runner & `1.1.0` fixes, exported artifacts | **`301` tests passed across `26` files**, `Check health` PASS, `Check contract` **`9/10` PASS** |

### 3B. Before / After Evidence for Key Fixes

| Defect Fixed | BEFORE (Observed Failure) | Fix Applied | AFTER (Verified Evidence) |
|---|---|---|---|
| **Sim Hours Relay `deliver`/`status`/`stop` correlation & idempotency** | Relay `deliver`/`status`/`stop` rejected args missing `session_id` with `invalid_arguments`, and replay `replayed: True` failed `idempotent/*` equality (`data/logs/operator.jsonl` pre-fix) | Preserved `item["run_id"]` correlation, added Relay-only `resolve_single_session_id()`, and stripped external `replayed` in `server.py` | Clean DB Check Contract (`13:48:47Z`–`13:48:54Z` in [data/logs/operator.jsonl](file:///d:/TRP/Operator_Agent/data/logs/operator.jsonl)) reached **`9/10` PASS** (remaining fail: unresolved `output_schema/status`). **Honest repeat-DB caveat (`14:39:03Z`):** reusing a previously stopped DB causes `status({})` to fail closed with `invalid_arguments` because fallback to stopped sessions is prohibited (`test_relay_single_active_session_fallback_and_strict_boundaries`). |
| **Token tracing & ModelClient offline opt-in** | Early `ModelClient` lacked HTTP mock tests and some runners omitted `prompt_tokens`/`completion_tokens` in traces | Added [operator_agent/model_client.py](file:///d:/TRP/Operator_Agent/operator_agent/model_client.py) with dual opt-in gate and updated all 6 runners' trace metadata | `test_all_six_runners_record_prompt_and_completion_tokens_in_traces` passes; `52` trace events in [traces/market_sim_28d.jsonl](file:///d:/TRP/Operator_Agent/traces/market_sim_28d.jsonl) record both token fields. |
| **Step 3A restart reconciliation** | Blindly retrying interrupted `dispatching` pilot orders risked duplicate Week 2 orders | Added strict `order_status` validation (`order_id`, `"Order not found."` check) & payload-bound retry recovery | [tests/test_phase7_runtime_wiring.py](file:///d:/TRP/Operator_Agent/tests/test_phase7_runtime_wiring.py) (`5` tests) + [memory/persistence_lifecycle_sample.json](file:///d:/TRP/Operator_Agent/memory/persistence_lifecycle_sample.json). |
