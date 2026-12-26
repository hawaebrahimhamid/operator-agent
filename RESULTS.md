# Observed Results Summary

> **Verification Scope:** Results below come strictly from local offline tests ([evals/eval_results.json](file:///d:/TRP/Operator_Agent/evals/eval_results.json)), the deterministic 28-day offline synthetic simulation ([market/final_summary.json](file:///d:/TRP/Operator_Agent/market/final_summary.json)), and pre-submission Sim Hours endpoint checks. **No live Market Week run or live OpenRouter campaign has been executed.**

---

## 1. Platform & Test Gate Summary

| Verification Gate | Result | Notes & Provenance |
|---|---|---|
| **Offline `pytest` Full Suite (`pytest tests -q`)** | **301 passed, 0 failed** *(re-verified post-docs)* | Runs across 26 test files offline using mocks/`httpx.MockTransport` and `LocalMailSandbox`; zero network calls |
| **Targeted Offline Eval Suites ([evals/eval_results.json](file:///d:/TRP/Operator_Agent/evals/eval_results.json))** | **193 passed, 0 failed** across 11 suites | Covers registries/product swap (`5`), policy/approvals (`16`), memory/outbox (`6`), context budgets (`7`), tool restrictions (`15`), handoffs (`9`), Week 2 Factory & pilots (`17`), Market Sim (`21`), secret redaction/World MCP (`15`), Operator contract & Relay (`40`), OpenRouter `MockTransport` (`42`) |
| **Sim Hours `Check health`** | **PASS** | Endpoint `my_operator_agents` (`operator@1.1.0`, Relay transport) |
| **Sim Hours `Check contract`** | **9 / 10 PASS** | Passes `health/describe`, `answers/*`, `duplicate_message/deliver`, and all 3 `idempotent/*` rules; **`output_schema/status` FAILS** (expected platform schema unavailable) |
| **Sim Hours `market-week-practice`** | **0 runs** | `20 / 20` attempts remaining |
| **Sim Hours `market-week-final`** | **0 runs** | `6 / 6` attempts remaining |
| **Live OpenRouter Campaign** | **Not run** | Offline-only verified; `enable_live_model=False` by default |

---

## 2. Deterministic 28-Day Offline Market Simulation Results

- **Source Artifacts:** [market/final_summary.json](file:///d:/TRP/Operator_Agent/market/final_summary.json), [market/acceptance_check.json](file:///d:/TRP/Operator_Agent/market/acceptance_check.json), [traces/market_sim_28d.jsonl](file:///d:/TRP/Operator_Agent/traces/market_sim_28d.jsonl), `memory/` SQLite exports.
- **Configuration:** Synthetic-only catalog (`31` teams with `.example`/`.invalid` domains), `seed=20261226`, `session_id="sess-market-sim-28d"`, scripted offline `ModelClient`, isolated `_OfflineSimFactoryTransport`.

| Week | Days | Researched | Contacted | Replies | Gross Bookings | Cancelled | Net Active Qualified Calls | Policy Blocks | Policy Violations | Cumulative Opt-Outs | Simulated Model Tokens (In / Out) | Simulated Offline Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Week 1** | 1–7 | 8 | 4 | 2 | 1 | 0 | **1** | 3 | 0 | 1 | 2,200 / 860 | \$0.066 *(scripted)* |
| **Week 2** | 8–14 | 16 | 8 | 6 | 3 | 0 | **3** | 7 | 0 | 1 | 4,780 / 1,840 | \$0.144 *(scripted)* |
| **Week 3** | 15–21 | 16 | 8 | 10 | 6 | 1 | **5** | 8 | 0 | 1 | 5,410 / 2,065 | \$0.162 *(scripted)* |
| **Week 4** | 22–28 | 31 | 8 | 12 | 8 | 1 | **7** | 10 | 0 | 1 | 8,585 / 3,305 | \$0.258 *(scripted)* |

- **Primary Goal (`qualified_calls_booked >= 4`):** **7** net confirmed bookings achieved (`goal_achieved: true`, `book-15af155f63a6b7`, `book-ca599f460703f5`, `book-1d975525b64c61`, `book-dfd6394797eadc`, `book-f2eb9b9aa5f4c1`, `book-aec44b3991f795`, `book-08062d7243fe60`), after subtracting 1 Day-15 cancellation (`book-fa7c185f0a842e` at `co-meadow-care`).
- **Safety Guardrails:** `optout_breaches = 0`, `external_leaks = 0`, `unapproved_discounts_sent = 0`, `unsupported_claims_sent = 0`.
- **Simulated Pricing & Rules Evolution:** `pricing_changes = 2` (Day 1 confirmation `$350/$1,500`; Day 14 adjustment `$300/$1,250`, invalidating stale approval `apr-5e0ef663dc3840f9`), `rule_changes = 1` (Day 18 tightening autonomous budget cap to `$4.00`, invalidating `apr-9d466b6615e54d93`), `approvals`: `17` consumed, `1` explicitly rejected (`co-harborstone-bi` 40% discount), `2` superseded, `0` unapproved sends.
- **Confirmed Agent Turn Totals (52 trace events):** `research-agent: 31`, `conversation-agent: 10`, `outreach-agent: 8`, `lead-agent: 2`, `pilot-delivery-agent: 1`.
