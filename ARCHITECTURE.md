# Operator Agent System Architecture

> **Status:** Implemented & Verified Offline (Phases 0–8, `Week2FactoryAdapter`, offline-by-default `OpenRouterModelClient`, and Sim Hours Relay runner) · Sim Hours `Check health` PASS, `Check contract` **9/10 PASS** (`output_schema/status` unverified), `0` live Market Week runs.

---

## 1. System Overview & Core Principle

The Operator Agent manages prospect qualification, compliant outreach, untrusted reply handling, owner approvals, and pilot delivery across a compressed 28-day cycle without hardcoding product specs, prices, or rules inside prompts. Every domain rule, product claim (`evidence_refs`), limitation, and agent policy lives in schema-validated registries (`registries/`) loaded into SQLite-backed `business` memory, and every tool call executes inside Python after passing deterministic policy and security checks.

```text
  Sim Hours Market Week (operator@1.1.0 Relay)      Offline 28-Day Market Simulator
  [describe, start_session, deliver, status, stop]  [31 synthetic teams, mail sandbox, owner script]
                       \                                   /
                        ▼                                 ▼
              +------------------------------------------------------+
              |  FastAPI Server, RelayWorker & Kill Switch           |
              |  (OperatorStore SQLite WAL Queue + RAM Secrets)      |
              +------------------------------------------------------+
                                        │
                                        ▼
              +------------------------------------------------------+
              |  ContextAssembler & Token Budget Guard               |
              |  (Reads compiled business bundle + scoped memory)    |
              +------------------------------------------------------+
                                        │
                                        ▼
              +------------------------------------------------------+
              |  Lead Agent + HandoffCoordinator -> 4 Specialists    |
              |  research | outreach | conversation | pilot_delivery |
              +------------------------------------------------------+
                                        │
                                        ▼
              +------------------------------------------------------+
              |  Deterministic 4-Tier PolicyEngine + ApprovalManager |
              |  [act | act_and_notify | wait_for_approval | never]  |
              +------------------------------------------------------+
                   │                                       │
                   ▼ (HMAC-Signed Owner Queue)             ▼ (Delivery Channel)
         OwnerDecisionProof Gate             Product 1: Week2FactoryAdapter (factory@1.0.0)
                                             Product 2: Registry-only swap (spec-readiness-audit)
```

---

## 2. Role Boundaries & Tooling

All five roles load configuration from `registries/agents/*.yaml` and execute through shared strict Pydantic validators (`ToolDispatcher` + `BasicAgentRunner` in [operator_agent/agents_base.py](file:///d:/TRP/Operator_Agent/operator_agent/agents_base.py)), coordinated solely by `lead-agent` via [HandoffCoordinator](file:///d:/TRP/Operator_Agent/operator_agent/handoffs.py):

| Agent ID (`registries/agents/`) | Registered Tools | Write Scopes | Security & Coordination Boundary |
|---|---|---|---|
| **`lead-agent`** ([lead_agent.py](file:///d:/TRP/Operator_Agent/operator_agent/lead_agent.py)) | `dispatch_task`, `read_pipeline`, `escalate_owner`, `record_forecast` | `work` | Plans toward `qualified_calls_booked >= 4`; never contacts prospects directly or views `untrusted_email_bodies` |
| **`research-agent`** ([research_agent.py](file:///d:/TRP/Operator_Agent/operator_agent/research_agent.py)) | `read_market_profile`, `read_product_registry`, `write_prospect_note` | `prospect` | Evaluates stack fit/authority against `product.unsupported_and_limits`; cannot write `work` or `business` memory directly |
| **`outreach-agent`** ([outreach_agent.py](file:///d:/TRP/Operator_Agent/operator_agent/outreach_agent.py)) | `draft_email`, `send_sandbox_email`, `schedule_followup` | `prospect`, `work` | Requires approved template SHA-256 + single-use Tier-3 approval (or Tier-2 pre-approved template), active opt-out check, and live product status |
| **`conversation-agent`** ([conversation_agent.py](file:///d:/TRP/Operator_Agent/operator_agent/conversation_agent.py)) | `read_reply`, `draft_reply`, `mark_opt_out`, `book_call`, `request_approval` | `prospect`, `work` | Treats inbound bodies as untrusted data (`untrusted: True`), enforces opt-outs permanently, escalates discounts, requires Tier-3 approval for `book_call` |
| **`pilot-delivery-agent`** ([pilot_delivery.py](file:///d:/TRP/Operator_Agent/operator_agent/pilot_delivery.py)) | `delivery_submit_order`, `delivery_order_status`, `queue_status_update` | `work` | Strips pricing negotiation drafts; enforces Tier-3 approval, `max_concurrent_pilots`, kill switches, and restart `order_status` reconciliation |

---

## 3. Persistence, Secrets, and Integrations

- **Three Scopes + Durable Ledger ([operator_agent/memory.py](file:///d:/TRP/Operator_Agent/operator_agent/memory.py)):** SQLite WAL tables (`prospect_memory`, `work_memory`, `business_memory`, immutable `event_ledger`, `task_checkpoints`, `outbox_actions`, `memory_compactions`) with `BEGIN IMMEDIATE` transactions, versioned replacement (`superseded_by`), and protected non-forgettable opt-outs/commitments. Snapshots from the 28-day simulation are exported in `memory/`.
- **RAM-Only Secrets & Scrubbing ([operator_agent/runtime_state.py](file:///d:/TRP/Operator_Agent/operator_agent/runtime_state.py), [operator_agent/config.py](file:///d:/TRP/Operator_Agent/operator_agent/config.py)):** Session bearer tokens, World MCP tokens, webhook secrets, and retired credentials remain strictly in RAM (`RuntimeStateRegistry`) and are stripped/redacted across logs, JSONL traces, SQLite persistence, and errors.
- **Factory v1 Channel ([operator_agent/week2_factory_adapter.py](file:///d:/TRP/Operator_Agent/operator_agent/week2_factory_adapter.py)):** Connects read-only to Week 2 `verified-delivery-harness` (`describe`, `submit_order`, `order_status`, `deliver`) strictly inside Test Mode (`enable_week2_factory=False` by default) with isolated `week2_db_path`.
- **LLM & Relay Adapters:** [operator_agent/model_client.py](file:///d:/TRP/Operator_Agent/operator_agent/model_client.py) (OpenRouter HTTP adapter, gated behind explicit `model_provider="openrouter"` and `enable_live_model=True`) and [operator_agent/relay.py](file:///d:/TRP/Operator_Agent/operator_agent/relay.py) / [operator_agent/relay_runner.py](file:///d:/TRP/Operator_Agent/operator_agent/relay_runner.py) (gated behind `enable_relay=True`, with deadline protection and SQLite inbox queue).

---

## 4. Runtime Handoff Evidence & Multi-Product Registry Parity

- **Lead-Owned Handoff Proof ([memory/work_memory.json](file:///d:/TRP/Operator_Agent/memory/work_memory.json), [memory/task_checkpoints.json](file:///d:/TRP/Operator_Agent/memory/task_checkpoints.json), [memory/event_ledger.json](file:///d:/TRP/Operator_Agent/memory/event_ledger.json)):**
  - Every specialist execution requires an explicit Lead `task_assignment` matching `task_checkpoints` (`50` durable tasks recorded in the 28-day offline simulation: `48` `completed`, `2` `waiting_approval` — specifically the Day 24 outreach tasks for `co-tamarind-grid` and `co-marigold-insure`, at `waiting_owner_approval`).
  - Specialist agents return validated Pydantic `HandoffEnvelope` outputs (`31` `research_handoff`, `8` `outreach_handoff`, `8` `conversation_handoff`, `1` `pilot_handoff`, `2` `task_failure_handoff` representing policy-gated specialist halts rather than `task_checkpoints.status == 'failed'`, with `48` `supervisor.handoff_envelope_validated` + `2` `supervisor.task_failure_handoff_recorded` ledger events) without ever chaining directly to another specialist ([tests/test_handoffs_step7.py](file:///d:/TRP/Operator_Agent/tests/test_handoffs_step7.py), `9` passed).
- **Same Agents Handle Both Products Purely via Registries ([tests/test_registries.py](file:///d:/TRP/Operator_Agent/tests/test_registries.py)):**
  - `test_real_registries_load_validate_and_preserve_unapproved_pricing_and_draft` asserts that none of the 5 agent YAML system prompts contain hardcoded product IDs (`verified-delivery-harness`, `spec-readiness-audit`), `factory@1.0.0`, or billing units.
  - `test_same_agents_handle_product_2_purely_via_registry_entry` activates Product 2 (`spec-readiness-audit`) solely by changing YAML metadata (`status: live`) and verifies all 5 agents (`lead-agent`, `research-agent`, `outreach-agent`, `conversation-agent`, `pilot-delivery-agent`) assemble Product 2 context and `factory@1.0.0` delivery bindings with **zero Python workflow changes**.
