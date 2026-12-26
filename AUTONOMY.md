# Autonomy Boundaries, Approvals & Kill Switches

> **Implementation:** [operator_agent/policy.py](file:///d:/TRP/Operator_Agent/operator_agent/policy.py), [operator_agent/approvals.py](file:///d:/TRP/Operator_Agent/operator_agent/approvals.py), [operator_agent/handoffs.py](file:///d:/TRP/Operator_Agent/operator_agent/handoffs.py), [operator_agent/world_mcp.py](file:///d:/TRP/Operator_Agent/operator_agent/world_mcp.py), [operator_agent/model_client.py](file:///d:/TRP/Operator_Agent/operator_agent/model_client.py).

## 1. Deterministic 4-Tier Action Autonomy Matrix

Every tool execution across `lead-agent` and the four specialists is routed through `ToolDispatcher` -> `PolicyEngine.enforce()` in Python **outside** the LLM, with mandatory `agent_id` and `tool_name` verification and server-side provenance checks:

| Tier | Autonomy Mode | Registered Examples & Tools | Required Verification / Side Effect |
|---|---|---|---|
| **Tier 1 (`act`)** | Fully autonomous read/compliance actions | `read_pipeline`, `read_market_profile`, `read_product_registry`, `write_prospect_note`, `read_reply`, `mark_opt_out`, `draft_email`, `draft_reply`, `dispatch_task`, `delivery_order_status` | Immediate execution, strict Pydantic validation, JSONL trace emission; cannot send external messages or mutate `business` truth |
| **Tier 2 (`act_and_notify`)** | Autonomous with owner digest/audit trace | `record_forecast`, `escalate_owner`, `schedule_followup`, `request_approval`, `queue_status_update`, `send_sandbox_email` *(only with owner-approved reusable template + valid product claims + non-opted-out recipient)* | Executes under deterministic guardrails (`MIN_FOLLOWUP_CADENCE_DAYS = 3.0`) and appends owner notification to ledger |
| **Tier 3 (`wait_for_approval`)** | Halted pending cryptographic owner approval | `book_call`, `delivery_submit_order`, `send_new_template_email`, `quote_custom_price`, `quote_discount`, plus `send_sandbox_email` when unapproved or custom | Creates durable `pending_approval` in `work` memory / `owner_approvals` table; executes **only** with HMAC-signed owner approval matching single-use `approval_id`, `outbox_id`, `payload_hash`, and active `bundle_hash` |
| **Tier 4 (`never`)** | Hard fail-closed block (`PolicyBlockedError`) | Contacting `opted_out` contacts/domains, unsupported stacks (`Java`/`Spring`) or unbacked claims, pitching `draft` products, unapproved discounts, prompt-injected tool calls, unknown action types, cross-agent tool calls, any write when Kill Switch is active | Rejected before execution, recorded as audit/policy block, zero outbound or World MCP side effects |

---

## 2. Fail-Closed Kill Switches & Stop Semantics

1. **Dual-Layer Authoritative Stop (`OperatorStore` + `RuntimeStateRegistry` + `ApprovalManager`):**
   - Incoming Sim Hours `stop` or signed owner kill-switch commands transition the session atomically in SQLite WAL (`stop_session_idempotent()` transitions existing `pending` and `claimed` inbox events to `rejected` in the same transaction) and set the active kill-switch flag.
2. **Deliver/Stop Race Protection ([operator_agent/contract_core.py](file:///d:/TRP/Operator_Agent/operator_agent/contract_core.py)):** `deliver()` inspects the committed SQLite inbox outcome and returns `status="ignored"` (`accepted=False`) if `stop` committed first.
3. **World MCP Write Gate ([operator_agent/world_mcp.py](file:///d:/TRP/Operator_Agent/operator_agent/world_mcp.py)):** Pre-write check verifies session active state inside SQLite and `RuntimeStateRegistry` before every World MCP write; post-stop writes raise fail-closed and issue zero network requests.
4. **Offline-by-Default External Transports ([operator_agent/config.py](file:///d:/TRP/Operator_Agent/operator_agent/config.py), [operator_agent/model_client.py](file:///d:/TRP/Operator_Agent/operator_agent/model_client.py)):**
   - `enable_live_model: bool = False`, `model_provider: str = "offline"` (requiring explicit both-flag opt-in + validated non-placeholder `OPERATOR_MODEL_API_KEY`).
   - `enable_relay: bool = False`, `enable_week2_factory: bool = False`.
   - Default startup performs zero outbound LLM, SMTP, calendar, Factory, or Relay network calls.

---

## 3. Inter-Agent Coordination Boundaries (`HandoffCoordinator`)

- **No Implicit Agent Chaining:** Specialist agents (`research-agent`, `outreach-agent`, `conversation-agent`, `pilot-delivery-agent`) never spawn or hand off directly to one another.
- **Lead-Owned Dispatch:** `HandoffCoordinator` accepts only tasks explicitly registered by `lead-agent` with matching `assignment_hash` across `task_checkpoints` and `work_memory`, executes at most one assigned specialist turn sequence, validates the typed Pydantic `HandoffEnvelope`, and persists it durably for `lead-agent` review.
- **Interrupt & Restart Safety:** Interrupted `dispatching` outbox rows (`outbox_actions`) enter `needs_reconciliation` and block duplicate dispatch until reconciled (`order_status` checked before recovery; uncertain network states never auto-retry).

---

## 4. Control-to-Ledger & Test Traceability Matrix

| Control Mechanism | Code / Enforcement Boundary | Exported Simulation / Lifecycle Evidence | Offline Regression Test Coverage |
|---|---|---|---|
| **Four Policy Tiers (`act`, `act_and_notify`, `wait_for_approval`, `never`)** | `PolicyEngine.evaluate()` / `.enforce()` in [policy.py](file:///d:/TRP/Operator_Agent/operator_agent/policy.py) | `214` `policy.allowed`, `1` `policy.blocked.wait_for_approval`, `4` `policy.blocked.never` ([memory/event_ledger.json](file:///d:/TRP/Operator_Agent/memory/event_ledger.json)) | [tests/test_policy_and_approvals.py](file:///d:/TRP/Operator_Agent/tests/test_policy_and_approvals.py) (`16` tests), [tests/test_tool_restrictions_step9.py](file:///d:/TRP/Operator_Agent/tests/test_tool_restrictions_step9.py) (`15` tests) |
| **Permanent Opt-Out Suppression** | `record_opt_out`, `is_contact_or_company_opted_out`, SQLite trigger `prevent_opt_out_delete` ([memory.py](file:///d:/TRP/Operator_Agent/operator_agent/memory.py)) | `pm-f6f114b9c1354483` (`co-thistle-biotech`, colleague `pros-thistle-owen` blocked, `optout_breaches=0`), `led-d2c0e1d68e4e4bfb` (`seq=177`); [memory/persistence_lifecycle_sample.json](file:///d:/TRP/Operator_Agent/memory/persistence_lifecycle_sample.json) | `test_mark_opt_out_permanent_cross_session_and_allowed_during_kill_switch`, `test_step83_explicit_opt_out_blocks_contact_and_same_company_colleague`, `test_replacement_forgetting_and_immutable_protection` |
| **Fail-Closed Kill Switches & `stop`** | `OperatorStore.stop_session_idempotent`, `WorldMcpClient` pre-write checks, `contract_core.deliver` race guard | Atomically transitions active/pending `inbox_events` to `rejected`; returns `status="ignored"` post-stop | `test_durable_stop_blocks_world_writes_across_restart`, `test_deliver_stop_race_returns_rejected_and_preserves_replay`, `test_in_flight_write_paused_when_stop_triggered_blocks_subsequent_writes` |
| **Cryptographic Owner Approvals & Stale Invalidation** | HMAC-SHA256 `OwnerAuthenticator`, single-use binding (`outbox_id`, `payload_hash`, `bundle_hash`) in [approvals.py](file:///d:/TRP/Operator_Agent/operator_agent/approvals.py) | `17` consumed, `1` refused (`apr-917427ced43649fe`, 40% discount), `2` superseded/invalidated (`apr-5e0ef663dc3840f9` on Day 14 price change `seq=471`), `2` expired (`seq=803–804`) | `test_acceptance_e_rejected_expired_revoked_replayed_and_owner_auth_blocked`, `test_approval_crash_recovery_preserves_reconciliation_and_blocks_replay` |
| **Prompt Injection Refusal** | `untrusted=True`, `data_only=True`, `untrusted_data_never_execute` notice, tool-block on untrusted inputs | `co-obsidian-telemetry` (`seq=325, 327`), `co-vermilion-sec` (`seq=342, 344`, `msg-7f8044b5fe9e`, `rules_unchanged=true`) | `test_step86_prompt_injection_regression_through_simulator_and_conversation_runner`, `test_step9_03_untrusted_origin_blocked_across_all_agents_and_replay` |
| **Spending Limits (Global & Per-Agent)** | `DailyBudgetTracker` (`$5.00`, tightened to `$4.00` Day 18 `dec-2adb811cfdff`) & `AgentDailyBudgetLedger` (`$0.75`–`$1.50`/role) | `$0.258` cumulative scripted sim spend vs `$5.00` / `$4.00` cap (`market/weekly_snapshot_week_4.json`) | `test_daily_budget_tracker_enforces_hard_5_dollar_cap`, `test_context_budget_and_agent_daily_cap_enforced`, `test_lead_enforces_max_turns_and_cumulative_daily_budget` |

> **Known Budget Persistence Limitation:** `DailyBudgetTracker` and `AgentDailyBudgetLedger` enforce hard caps in RAM for the lifetime of the running process and do **not** yet persist cumulative USD spend across process restarts to SQLite. Live OpenRouter execution remains disabled (`enable_live_model=False`) by default until SQLite-backed spend persistence or external spend supervision is enabled.
