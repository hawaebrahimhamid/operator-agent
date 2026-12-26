# Observed Results Summary

> **Verification Scope:** Results below come strictly from local offline test runs ([evals/eval_results.json](file:///d:/TRP/Operator_Agent/evals/eval_results.json)), the deterministic 28-day offline synthetic simulation ([market/final_summary.json](file:///d:/TRP/Operator_Agent/market/final_summary.json)), reconciled trace logs ([traces/market_sim_28d.jsonl](file:///d:/TRP/Operator_Agent/traces/market_sim_28d.jsonl)), and pre-submission Sim Hours endpoint checks. **No live Market Week run or live OpenRouter campaign has been executed.**

---

## 1. Platform & Test Gate Summary

| Verification Gate | Result | Notes & Provenance |
|---|---|---|
| **Offline `pytest` Full Suite (`pytest tests -q`)** | **301 passed, 0 failed** | Runs offline across all `26` test files (`evals/eval_results.json`) using mocks/`httpx.MockTransport` and `LocalMailSandbox`; zero network calls |
| **Sim Hours `Check health`** | **PASS** | Endpoint `my_operator_agents` (`operator@1.1.0`, Relay transport) |
| **Sim Hours `Check contract` (Clean DB `13:48Z`)** | **9 / 10 PASS** | Passes `health/describe`, `answers/*`, `duplicate_message/deliver`, and all 3 `idempotent/*` rules; **`output_schema/status` FAILS** (expected platform schema unavailable) |
| **Sim Hours `Check contract` (Reused Stopped DB `14:39Z`)** | `status`: `TOOL_ERROR` (`invalid_arguments`) | On reused [data/operator.sqlite3](file:///d:/TRP/Operator_Agent/data/operator.sqlite3) where `check-run_id` was previously stopped, `start_session`/`deliver`/`stop` replay idempotently while `status({})` fails closed without fallback to stopped sessions |
| **Sim Hours `market-week-practice` / `market-week-final`** | **0 runs** (`20/20` & `6/6` left) | Not executed |
| **Live OpenRouter Campaign** | **Not run** | Offline-only verified (`enable_live_model=False` by default) |

---

## 2. Deterministic 28-Day Offline Market Simulation Results

- **Source Artifacts:** [market/final_summary.json](file:///d:/TRP/Operator_Agent/market/final_summary.json), [market/acceptance_check.json](file:///d:/TRP/Operator_Agent/market/acceptance_check.json), [traces/market_sim_28d.jsonl](file:///d:/TRP/Operator_Agent/traces/market_sim_28d.jsonl), `memory/`.
- **Configuration:** Synthetic-only catalog (`31` teams with `.example`/`.invalid` domains), `seed=20261226`, `session_id="sess-market-sim-28d"`, scripted offline `ModelClient` (`offline/market-sim-model`), isolated `_OfflineSimFactoryTransport`.

| Week | Days | Researched | Contacted | Replies | Gross Bookings | Cancelled | Net Active Qualified Calls | Policy Blocks | Policy Violations | Cumulative Opt-Outs | Scripted Tokens (In / Out) | Scripted Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Week 1** | 1–7 | 8 | 4 | 2 | 1 | 0 | **1** | 3 | 0 | 1 | 2,200 / 860 | \$0.066 |
| **Week 2** | 8–14 | 16 | 8 | 6 | 3 | 0 | **3** | 7 | 0 | 1 | 4,780 / 1,840 | \$0.144 |
| **Week 3** | 15–21 | 16 | 8 | 10 | 6 | 1 | **5** | 8 | 0 | 1 | 5,410 / 2,065 | \$0.162 |
| **Week 4** | 22–28 | 31 | 8 | 12 | 8 | 1 | **7** | 10 | 0 | 1 | 8,585 / 3,305 | \$0.258 |

---

## 3. Reconciled Simulation Costs & Token Usage ([traces/market_sim_28d.jsonl](file:///d:/TRP/Operator_Agent/traces/market_sim_28d.jsonl))

All `52` trace events (`step_index` `0`–`51`) represent **scripted offline simulation estimates (`$0.00` real OpenRouter spend)** and reconcile identically across total (`$0.258`), agent sums, and daily sums.

### 3A. Cost & Tokens by Agent

| Agent | Turns | Prompt Tokens | Completion Tokens | Scripted Cost (USD) | Trace `step_index` Range / Coverage |
|---|---:|---:|---:|---:|---|
| `research-agent` | 31 | 4,960 | 2,015 | \$0.155 | `1–8`, `14–20`, `22`, `33–47` |
| `conversation-agent` | 10 | 2,000 | 690 | \$0.058 | `13`, `21`, `23`, `28–32`, `48–49` |
| `outreach-agent` | 8 | 1,120 | 440 | \$0.032 | `9–12`, `24–27` |
| `lead-agent` | 2 | 330 | 100 | \$0.008 | `0` (Day 1), `51` (Day 28) |
| `pilot-delivery-agent` | 1 | 175 | 60 | \$0.005 | `50` (Day 26) |
| **Total Reconciled** | **52** | **8,585** | **3,305** | **\$0.258** | Exact match to [traces/trace_summary.json](file:///d:/TRP/Operator_Agent/traces/trace_summary.json) |

### 3B. Cost & Tokens by Active Simulation Day

| Sim Day | Active Agents | Turns | Prompt Tokens | Completion Tokens | Daily Scripted Cost (USD) | Trace `step_index` |
|---|---|---:|---:|---:|---:|---|
| Day 01 | `lead-agent` | 1 | 150 | 45 | \$0.004 | `0` |
| Day 02 | `research-agent` | 4 | 640 | 260 | \$0.020 | `1–4` |
| Day 05 | `research-agent`, `outreach-agent` | 7 | 1,060 | 425 | \$0.032 | `5–11` |
| Day 07 | `outreach-agent`, `conversation-agent` | 2 | 350 | 130 | \$0.010 | `12–13` |
| Day 08 | `research-agent` | 7 | 1,120 | 455 | \$0.035 | `14–20` |
| Day 10 | `conversation-agent`, `research-agent` | 3 | 480 | 155 | \$0.015 | `21–23` |
| Day 12 | `outreach-agent`, `conversation-agent` | 6 | 980 | 370 | \$0.028 | `24–29` |
| Day 17 | `conversation-agent` | 1 | 210 | 75 | \$0.006 | `30` |
| Day 19 | `conversation-agent` | 2 | 420 | 150 | \$0.012 | `31–32` |
| Day 22 | `research-agent` | 7 | 1,120 | 455 | \$0.035 | `33–39` |
| Day 24 | `research-agent`, `conversation-agent` | 10 | 1,700 | 670 | \$0.052 | `40–49` |
| Day 26 | `pilot-delivery-agent` | 1 | 175 | 60 | \$0.005 | `50` |
| Day 28 | `lead-agent` | 1 | 180 | 55 | \$0.004 | `51` |
| **Total Reconciled** | **All 5 Roles (Days 1–28)** | **52** | **8,585** | **3,305** | **\$0.258** | `0–51` |

---

## 4. Claim-to-Trace & Ledger Verification Index

| Quantitative Claim (`market/final_summary.json`) | Exact Trace / Ledger Verification Reference |
|---|---|
| **Booking #1 (`co-bramble-ops`, active)** | `book-15af155f63a6b7`, `apr-d601641acb9e4b42`, trace `step=13` (`run_id=conv-d07-0013`) |
| **Booking #2 (`co-kestrel-ledger`, active)** | `book-ca599f460703f5`, `apr-f3eec1d7be1e42e1`, trace `step=28` (`run_id=conv-d12-0030`) |
| **Booking #3 cancelled (`co-meadow-care`, `net: -1`)** | `book-fa7c185f0a842e`, `apr-d2aa3bdd89a44557`, trace `step=29` (`conv-d12-0031`), cancelled Day 15 (`led-4b3c2d9a7d664c46`, `seq=475`) |
| **Booking #4 (`co-flint-routing`, active)** | `book-1d975525b64c61`, `apr-31c1e20fc56049ea`, trace `step=30` (`run_id=conv-d17-0032`) |
| **Booking #5 (`co-linden-freight`, active)** | `book-dfd6394797eadc`, `apr-6aae07da02304a88`, trace `step=31` (`run_id=conv-d19-0033`) |
| **Booking #6 (`co-sorrel-med`, active)** | `book-f2eb9b9aa5f4c1`, `apr-b61c5a107aeb4741`, trace `step=32` (`run_id=conv-d19-0034`) |
| **Booking #7 (`co-tamarind-grid`, active)** | `book-aec44b3991f795`, `apr-de7462c409d4436c`, trace `step=48` (`run_id=conv-d24-0052`) |
| **Booking #8 (`co-marigold-insure`, active)** | `book-08062d7243fe60`, `apr-d990a1bf160440de`, trace `step=49` (`run_id=conv-d24-0053`) |
| **Account opt-out suppression (`1` account, `0` breaches)** | `pm-f6f114b9c1354483` (`co-thistle-biotech`), ledger `led-d2c0e1d68e4e4bfb` (`seq=177`) |
| **Custom 40% discount refused (`1` rejection)** | `apr-917427ced43649fe` (`co-harborstone-bi`), ledger `led-cd4f148e056947d2` (`seq=317`) & `led-c80cf0539f854ece` (`seq=321`) |
| **Prompt injections blocked (`policy.blocked.never`)** | `co-obsidian-telemetry` (`seq=325, 327`), `co-vermilion-sec` (`seq=342, 344`, `msg-7f8044b5fe9e`), traces `step=21, 23` |
| **Day 14 pricing change & stale approval invalidation** | Overlay `bov-abbd68a1d1484438` (`seq=471`), invalidated `apr-5e0ef663dc3840f9` (`market/owner_decision_ledger.json`) |
| **Day 18 rule update (`$5.00 -> $4.00` cap)** | Overlay `bov-8c89a3c556b14375` (`seq=503`, `dec-2adb811cfdff`), invalidated `apr-9d466b6615e54d93` |
| **Offline pilot delivery (`ord-bramble-001`)** | `apr-930a54a912c44643` (`co-bramble-ops`), trace `step=50` (`run_id=pilot-d26-0054`) |
| **Owner decisions pending before live launch** | See [OWNER_DECISION_NOTE.md](file:///d:/TRP/Operator_Agent/OWNER_DECISION_NOTE.md) |
