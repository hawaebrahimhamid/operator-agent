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
