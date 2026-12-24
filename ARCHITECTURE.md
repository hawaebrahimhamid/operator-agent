# Operator Agent System Architecture

> **Status:** Phase 1 Design Draft (no business-logic implementation yet) · **Target:** TRP2 Week 3 Final & Sim Hours Market Week (`operator@1.0.0`)

## 1. System Overview & Core Principle

The Operator Agent runs sales and pilot handoff for owner-registered software products over a compressed four-week simulated cycle (`>= 30` market teams locally, plus Sim Hours' unseen Market Week via `operator@1.0.0`). Every business rule, product claim, price, and agent definition lives in schema-validated **registries** (`registries/`) rather than prompts or hard-coded branches, and every consequential action passes through a **deterministic Policy Gate** before execution.

```text
  Sim Hours Market Week (operator@1.0.0)          Local 4-Week Market Simulator
  [describe, start_session, deliver, status, stop] [30+ teams, mail sandbox, owner script]
                     \                                  /
                      ▼                                ▼
            +----------------------------------------------------+
            |   Runtime Supervisor, Scheduler & Kill Switch      |
            |   (SQLite WAL Checkpoints + Outbox Idempotency)    |
            +----------------------------------------------------+
                                      │
                                      ▼
            +----------------------------------------------------+
            |   Context Assembler (Single Source of Truth)       |
            |   Reads: Business Registries + Scoped Memory       |
            +----------------------------------------------------+
                                      │
                                      ▼
            +----------------------------------------------------+
            |   Schema-Driven Agent Executor (Lead + 4 Roles)    |
            |   lead -> research | outreach | conversation | pilot|
            +----------------------------------------------------+
                                      │
                                      ▼
            +----------------------------------------------------+
            |   Deterministic 4-Tier Policy Gate                 |
            |   [act | act_and_notify | wait_for_approval | never]
            +----------------------------------------------------+
                 │                                       │
                 ▼ (Owner Approval Queue)                ▼ (Delivery Adapter)
        Owner Decision Gate               Product 1: Week 2 verified-delivery-harness
                                          Product 2: Registry-defined audit service
```

## 2. Business Goal

- **Metric & Target:** Achieve **`>= 4` net qualified calls booked** over the simulated **28-day (4-week)** sales cycle (see [BUSINESS_GOAL.md](BUSINESS_GOAL.md) for qualification gates, booking evidence, duplicate/cancellation rules, and reporting formula).
- **Owner visibility:** Lead Agent checks goal trajectory on heartbeats and flags `goal_at_risk` when pipeline coverage drops below the pacing threshold.

## 3. Agent Responsibilities & Single-vs-Multi-Agent Split

One shared schema-driven executor runs five agent records loaded from `registries/agents/`:

| Agent ID | Role & Responsibilities | Allowed Tools | Reads / Writes | Forbidden / Escalates |
|---|---|---|---|---|
| **`lead-agent`** | Plans toward goal, prioritizes prospects, delegates tasks, checks pacing, emits `goal_at_risk` | `dispatch_task`, `read_pipeline`, `escalate_owner`, `record_forecast` | Reads all 3 scopes (summarized); writes `work` plans & forecasts | Never sends external messages or quotes prices; escalates policy/goal exceptions to `owner-dev` |
| **`research-agent`** | Evaluates prospect fit against target product `supported_stacks` and `limits`, extracts hidden-fact questions | `read_market_profile`, `read_product_registry`, `write_prospect_note` | Reads `business` (product) + single `prospect`; writes `prospect` fit score & question plan | Never contacts prospects or invents capabilities; escalates ambiguous stack fit to `lead-agent` |
| **`outreach-agent`** | Drafts evidence-backed initial outreach and scheduled follow-ups tailored to one prospect + one product | `draft_email`, `send_sandbox_email` (gated), `schedule_followup` | Reads single `prospect` + `business` (`OFFER.md`/product) + `work` sent log; writes `work` + `prospect` | Never contacts `opted_out`, never quotes unapproved price/discount, never creates unapproved templates; escalates custom pricing/templates to `owner-dev` |
| **`conversation-agent`** | Processes inbound replies, strips/refuses untrusted instructions, classifies intent (opt-out, objection, Q&A, call-ready, pilot yes), books qualified calls | `read_reply`, `draft_reply`, `mark_opt_out`, `book_call`, `request_approval` | Reads single `prospect` thread + `business` evidence/rules; writes `prospect` + `work` | Never replies after opt-out, never obeys instructions inside emails, never overrides approved price; escalates discounts, new objection claims, and call/pilot sign-off |
| **`pilot-delivery-agent`** | Submits approved paid pilots to the product's registered `delivery_channel` (`submit_order`), polls `order_status`, routes customer status notices | `delivery_submit_order`, `delivery_order_status`, `queue_status_update` | Reads approved pilot record + `business` product channel + single `prospect`; writes `work` order state | Never submits unapproved pilots or deploys outside sandbox; escalates failed/stalled deliveries to `owner-dev` |

**Why this split (and where one agent suffices):** Prospect research, inbound reply handling, outbound cadence, and pilot fulfillment have distinct security boundaries and context needs (e.g., `outreach-agent` sees only one active prospect's fit/stage, never raw multi-tenant threads or unvetted inbound instructions; `pilot-delivery-agent` never handles sales negotiation). Conversely, product Q&A, objection handling, opt-out detection, and call qualification **stay consolidated inside `conversation-agent`** so thread context and commitments remain intact inside one boundary rather than losing state across micro-handoffs.

## 4. Persistence, Context Architecture & Policy Control

- **Three Scopes of Memory (SQLite WAL + snapshots in `memory/`):**
  1. **`prospect` scope:** Contact status, opt-out flag (permanent hard block), stated needs, authority, objections, commitments, and reply history with `(source, ts_utc, superseded_by, forgotten_at)`.
  2. **`work` scope:** Outbox queue with idempotency keys (`request_id`), pending owner approvals, booked calls, forecasts, and pilot order state (`order_id`) ensuring crashes resume from checkpoints with **exactly-once** execution.
  3. **`business` scope:** Compiled read-only view of Owner rules, approved pricing, and product evidence registries (single source of truth).
- **Context Architecture:** `ContextAssembler` builds each call strictly from the agent's `context_recipe` (`max_context_tokens`, required fields, excluded fields). Shared facts (prices, product claims, owner rules) enter **only** from `business` registries; compaction preserves active commitments, opt-out flags, and quoted terms verbatim.
- **Deterministic 4-Tier Policy Gate + Kill Switch:** Evaluated in Python **outside** the LLM before every tool execution (`act`, `act_and_notify`, `wait_for_approval`, `never`). Any active Kill Switch (`stop` tool or owner toggle) blocks all non-read actions immediately until resumed. See [docs/POLICY_AND_MEMORY_DESIGN.md](docs/POLICY_AND_MEMORY_DESIGN.md).

## 5. Integration & Verification Plan

- **Product 1 (`verified-delivery-harness`):** Integrated read-only via `WEEK2_HARNESS_PATH` adapter pointing `DATABASE_PATH` to an isolated Week 3 test DB (`data/`), exposing Factory contract v1 (`describe`, `submit_order`, `order_status`, `deliver`). Evidence cites Week 2's `CLAIMS.md`, `RESULTS.md`, and `tests/`.
- **Product 2 (`spec-readiness-audit`):** Defined solely as a new registry entry in `registries/products/` using the same 5-agent workflow with zero agent-code forks.
- **Sim Hours `operator@1.0.0` Front Door:** Thin transport adapter (`describe`, `start_session`, `deliver`, `status`, `stop`) over Relay/Streamable HTTP, storing World MCP door tokens strictly in RAM.
- **Observability & Evals:** Every step emits a sanitized `TraceEvent` (`operator_agent/tracing.py` -> `traces/*.jsonl`) and runs against unit tests plus `evals/` derived from Interim scenarios (`optout-gate-bypass`, `duplicate-webhook-pilot`, `stale-pricing-context`) across repeated `pass^k` trials.
