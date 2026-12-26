# Owner-Facing Decision Note (`owner-dev` — Hawa Ebrahim Hamid)

> **Purpose:** Actionable summary of what the Operator Agent has verified offline, exact commercial and operational gaps blocking live launch, and the explicit owner decisions required before executing `market-week-practice`, `market-week-final`, or a live OpenRouter campaign.

---

## 1. Current State Summary (Verified Facts Only)

- **Offline Engineering & Safety:** All `301` offline tests across `26` suites pass (`pytest tests -q`), enforcing Tier 1–4 policy gates, permanent opt-outs, kill switches, single-use HMAC approvals, prompt-injection isolation, and secret redaction.
- **28-Day Offline Simulation (`seed=20261226`, Synthetic Data Only):** Processed `31` fictional prospect teams (`0` real emails), achieved `7` net qualified calls booked (`target=4`, after `1` Day-15 cancellation), recorded `10` policy blocks with `0` policy violations, and incurred `$0.258` in *scripted* offline model simulation cost (`$0.00` real billing).
- **Sim Hours Endpoint (`my_operator_agents`, `operator@1.1.0`, Relay):**
  - `Check health`: **PASS**
  - `Check contract`: **9/10 PASS** on clean DB (`13:48Z`), with **`output_schema/status` FAIL** because the official `operator@1.1.0` `status` `output_schema` JSON is unavailable. Note also that repeat checks against an already-stopped `data/operator.sqlite3` return `TOOL_ERROR` (`invalid_arguments`) on `status` (`14:39Z`) due to the fail-closed rule prohibiting fallback to stopped sessions.
  - **Live Market Week Runs:** `0` practice runs (`20/20` left), `0` final runs (`6/6` left). Live OpenRouter LLM campaign: **not run**.

---

## 2. Five Decisions Needed from the Owner

| # | Decision Topic | Current State in Repo | Options & Trade-Offs | Recommended Owner Action |
|---|---|---|---|---|
| **1** | **Approve Product 1 Base Pricing (`verified-delivery-harness`)** | [registries/products/verified-delivery-harness.yaml](file:///d:/TRP/Operator_Agent/registries/products/verified-delivery-harness.yaml) sets `approval_status: pending_owner_confirmation`, `approved_price_usd: null`, `pilot_price_usd: null`. | **A:** Confirm fixed per-change & pilot USD pricing in a signed owner overlay / registry update so `outreach-agent` can quote standard prices autonomously (Tier 2).<br>**B:** Leave `pending_owner_confirmation`, forcing every price inquiry into Tier-3 manual approval. | **Approve standard unit & pilot pricing** via signed overlay before practice runs (retaining Tier-3 approval for custom discounts). |
| **2** | **Product 2 Status (`spec-readiness-audit`)** | [registries/products/spec-readiness-audit.yaml](file:///d:/TRP/Operator_Agent/registries/products/spec-readiness-audit.yaml) is `status: draft` and blocked from live outreach. | **A:** Keep `draft` for initial Market Week focus on `verified-delivery-harness`.<br>**B:** Sign/approve pricing and promote to `live` via registry edit (zero agent code changes required). | **Keep `draft` until `verified-delivery-harness` passes a live practice run**, then promote if audit demand warrants. |
| **3** | **Sim Hours `output_schema/status` & Reused DB Operations** | `9/10` passes (`output_schema/status` fails because official schema JSON is unavailable); reusing a previously stopped DB causes repeat `status` checks without `run_id` to fail closed. | **A:** Obtain the official `operator@1.1.0` `status` `output_schema` spec before further changes and always point fresh check/practice runs to a clean `OPERATOR_DATA_DIR`.<br>**B:** Run `market-week-practice` carefully on fresh DB state without guessing schemas. | **Obtain official `status` `output_schema` JSON first**; keep `data/` isolated per fresh run. |
| **4** | **Persist Daily LLM Spend Across Process Restarts** | Global (`DailyBudgetTracker`) and per-agent (`AgentDailyBudgetLedger`) enforce the `$5.00` cap (`$4.00` after Day 18 simulated rule update) in RAM only; restarts reset counters. | **A:** Back `DailyBudgetTracker` with SQLite WAL before enabling `enable_live_model=True` + `model_provider="openrouter"`.<br>**B:** Keep OpenRouter disabled offline (`enable_live_model=False`) until persistence is added. | **Keep `enable_live_model=False` in production until SQLite budget persistence is wired** or supervise live spend externally. |
| **5** | **Autonomous Practice vs Final Market Week Execution** | `20/20` practice attempts and `6/6` final attempts remain unused. | **A:** Run 1 supervised `market-week-practice` session (`enable_relay=True`, fresh DB) to observe live World MCP + Sim Hours `status`/`deliver` payloads.<br>**B:** Hold live runs until `status` `output_schema` is clarified. | **Use `market-week-practice` first** (never `market-week-final`) once platform schema questions are resolved. |
