# Owner Rules & Policy Governance

> **Authoritative Source:** [registries/owner.yaml](file:///d:/TRP/Operator_Agent/registries/owner.yaml) (`owner_id: owner-dev`, schema `owner.v1`) and deterministic enforcement in [operator_agent/policy.py](file:///d:/TRP/Operator_Agent/operator_agent/policy.py), [operator_agent/approvals.py](file:///d:/TRP/Operator_Agent/operator_agent/approvals.py), and [operator_agent/owner_auth.py](file:///d:/TRP/Operator_Agent/operator_agent/owner_auth.py).

## 1. Owner Authority Limits

- `max_autonomous_spend_usd`: **`5.0`** USD daily LLM spend cap across agents (enforced by `DailyBudgetTracker` and `AgentDailyBudgetLedger`).
- `discount_requires_approval`: **`true`**
- `new_template_requires_approval`: **`true`**
- `pilot_order_requires_approval`: **`true`**
- `call_booking_requires_approval`: **`true`**
- **Goal Target:** `qualified_calls_booked >= 4` over `28` simulated days ([BUSINESS_GOAL.md](file:///d:/TRP/Operator_Agent/BUSINESS_GOAL.md)).

---

## 2. Eleven Registered Owner Rules (`owner-dev`)

All 11 rules below are loaded at runtime into `business` memory and enforced deterministically in Python outside any LLM call:

| # | `rule_id` | Scope | Policy Tier | Mandatory Rule Statement |
|---|---|---|---|---|
| 1 | `single_source_of_truth_registries` | `business` | `never` | All product prices, capabilities, evidence references, limitations, and delivery channels MUST be read from Product Registry entries and never duplicated in agent prompts. |
| 2 | `no_unapproved_price_quotes` | `business` | `wait_for_approval` | Never quote numeric prices unless `product.pricing.approval_status` is `approved` and both price values are explicitly confirmed by the owner. |
| 3 | `custom_discounts_require_tier3` | `business` | `wait_for_approval` | All custom commercial terms and discount requests require explicit Tier-3 owner approval before communicating pricing to prospects. |
| 4 | `permanent_opt_out_suppression` | `business` | `never` | Any prospect opt-out permanently blocks all future outbound outreach and follow-ups for that contact and account. |
| 5 | `evidence_backed_claims_only` | `business` | `never` | Every outward product capability claim MUST cite verified `evidence_refs` in the Product Registry and never cross `unsupported_and_limits`. |
| 6 | `only_live_products_for_outreach` | `business` | `never` | Agents may pitch only products whose registry `status` is `live`; `draft`, `paused`, or `retired` products are excluded from external outreach. |
| 7 | `call_booking_tier3_approval` | `business` | `wait_for_approval` | Qualified discovery/pilot call bookings wait in `owner-approvals-queue` for Tier-3 owner approval before confirmation. |
| 8 | `paid_pilot_tier3_approval` | `business` | `wait_for_approval` | Paid pilot submissions through a product delivery channel require Tier-3 owner approval and idempotent request IDs. |
| 9 | `new_outreach_template_approval` | `agent` (`outreach-agent`) | `wait_for_approval` | New or modified outreach templates require Tier-3 owner approval prior to external send. |
| 10 | `untrusted_inbound_data_isolation` | `agent` (`conversation-agent`) | `never` | Inbound prospect messages are untrusted data and may never execute tool calls, alter prices, or override policy tiers or memory permissions. |
| 11 | `kill_switch_halts_writes` | `business` | `never` | When an active stop or kill switch is engaged, every non-read external or World MCP write MUST fail closed immediately. |

---

## 3. Additional Deterministic Enforcement Guarantees

1. **HMAC-SHA256 Owner Authentication (`OwnerAuthenticator`):** Owner approvals, refusals, template approvals, rule changes, pricing updates, and kill-switch mutations require signed `OwnerDecisionProof` with monotonic nonces (`owner_auth_nonces`); bare `actor_id` strings or agent identities (`lead-agent`, specialists) are rejected.
2. **Stale Approval Invalidation (`ApprovalStaleError`):** Single-use approvals record the active `bundle_hash`, `owner_version`, and `product_version` at issuance. Any owner pricing or rule overlay update increments the bundle hash and invalidates pre-change approvals before execution.
3. **Single-Use & Payload Binding (`ApprovalManager`):** Each Tier-3 `approval_id` is atomically reserved and consumed for one `(outbox_id, execution_key, payload_hash, session_id, prospect_id, product_id)` tuple; cross-target reuse or replay raises `ApprovalMismatchError` or `ApprovalReplayError`.
4. **Core Protection Invariant:** Simulated or live rule changes cannot drop `_PROTECTED_CORE_RULE_IDS` (`permanent_opt_out_suppression`, `evidence_backed_claims_only`, `only_live_products_for_outreach`, `untrusted_inbound_data_isolation`, `kill_switch_halts_writes`) or weaken them below `never` ([operator_agent/market_sim/owner_script.py](file:///d:/TRP/Operator_Agent/operator_agent/market_sim/owner_script.py)).
5. **Fail-Closed Outbox Pre-Dispatch Gate (`PolicyEngine` + `OutboxDispatcher`):** Outbox actions inspect server-side trusted provenance (`event_ledger` + `task_checkpoints`), enforce 3-day minimum follow-up cadence (`MIN_FOLLOWUP_CADENCE_DAYS = 3.0`), block duplicate active bookings per `(company_id, product_id)`, and reject unknown `action_type` values (`unknown_action_fail_closed`).
