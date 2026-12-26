# Memory & Durable Persistence Architecture

> **Implementation:** [operator_agent/memory.py](file:///d:/TRP/Operator_Agent/operator_agent/memory.py) (`OperatorMemoryStore`, `OutboxDispatcher`) sharing the SQLite WAL database with [operator_agent/store.py](file:///d:/TRP/Operator_Agent/operator_agent/store.py) (`OperatorStore`) and [operator_agent/approvals.py](file:///d:/TRP/Operator_Agent/operator_agent/approvals.py).

---

## 1. Three Isolated Memory Scopes

Every persisted row carries `source`, `ts_utc` (UTC ISO-8601), `version`, `superseded_by`, `forgotten_at`, and `status` (`active`, `superseded`, `forgotten`), and is scrubbed of RAM credentials via `sanitize_for_persistence` before SQLite insertion.

| Scope | SQLite Table | Permitted Readers | Permitted Writers | Invariant |
|---|---|---|---|---|
| **`prospect`** | `prospect_memory` | `lead-agent` (summary), specialists (single target `prospect_id` only) | `research-agent`, `conversation-agent`, `outreach-agent` (contact log), Policy Gate (`opt_out`) | `is_opt_out = 1` records cannot be deleted (`prevent_opt_out_delete` SQLite trigger) or forgotten (`ProtectedMemoryError`). |
| **`work`** | `work_memory`, `task_checkpoints`, `outbox_actions`, `memory_compactions` | `lead-agent`, active specialist (assigned task only) | `lead-agent`, `outreach-agent`, `conversation-agent`, `pilot-delivery-agent`, Supervisor / `HandoffCoordinator` | `DURABLE_WORK_KINDS` (`approval`, `booking`, `pilot_order`, `commitment`) set `durable = 1` and survive compaction & forgetting. |
| **`business`** | `business_memory`, `business_overlays` | All agents (filtered per `context_recipe`) | **Owner-only** (`OwnerAuthenticator` signed overlay or `RegistryLoader`) | Agents cannot write or forget `business` truth; version changes bump `bundle_hash` and invalidate stale approvals. |

---

## 2. Provenance, Replacement, Forgetting & Database Immutability

- **Append-Only Ledger (`event_ledger`):** Protected by SQLite triggers `prevent_event_ledger_delete` and `prevent_event_ledger_update` (`BEFORE DELETE` / `BEFORE UPDATE` -> `RAISE(ABORT)`), verified even against raw SQL in [tests/test_memory_and_persistence.py](file:///d:/TRP/Operator_Agent/tests/test_memory_and_persistence.py).
- **Versioned Replacement (`replace_memory`):** Updates never overwrite history in place; replacement creates `version + 1` as `active` and sets `status = 'superseded'` + `superseded_by` on the predecessor, emitting `<scope>.memory_replaced`. Preserves `is_opt_out` and `durable` flags unconditionally.
- **Protected Forgetting (`forget_memory`):** Non-durable facts can be tombstoned (`status = 'forgotten'`, `forgotten_at`, `forget_reason`), while `business` records, `is_opt_out = 1`, and `durable = 1` commitments/approvals raise `ProtectedMemoryError`.
- **Commitment-Preserving Compaction (`compact_scope`):** Moves non-durable, non-opt-out active entries into a compacted summary row (`memory_compactions` table) while leaving `is_opt_out = 1`, `durable = 1`, and `DURABLE_WORK_KINDS` untouched (`preserved_entry_ids`).

---

## 3. Crash Recovery, Reconciliation & Exactly-Once Side Effects

1. **Transactional Outbox Staging (`create_task_with_outbox` / `checkpoint_and_stage_outbox`):** Stages `outbox_actions` (`status = 'pending'`) inside the same `BEGIN IMMEDIATE` SQLite transaction as `task_checkpoints`, keyed by `(session_id, idempotency_key)` + canonical SHA-256 payload hash (`MemoryConflictError` on mismatch).
2. **Pre/Post-Dispatch Guarantees (`OutboxDispatcher`):**
   - Verifies global/session kill switches and `PolicyEngine` pre-dispatch guards *before* claiming (`status = 'dispatching'`).
   - Replaying a completed `idempotency_key` returns the persisted result without re-executing downstream side effects (`duplicate_replayed = True`).
3. **Safe Restart Recovery (`recover_after_restart` & `reconcile_outbox_action`):**
   - Any row left in `'dispatching'` across a crash is atomically transitioned to `'needs_reconciliation'`. Blind retries raise `OutboxReconciliationError` / `UnsafeRetryError` unless explicitly resolved (`mark_completed`, `mark_failed`, or `requeue_retry` only after `downstream_idempotent=True` or `verified_not_executed=True`—e.g. Week 2 `order_status` confirmed `"Order not found."`).
   - `complete_task()` raises `TaskIncompleteError` if any required step or staged outbox action remains unfinished.

---

## 4. Exported Persistence Evidence Artifacts

| Artifact | Origin & Verified Contents |
|---|---|
| [memory/table_counts.json](file:///d:/TRP/Operator_Agent/memory/table_counts.json) | Exact SQLite WAL row counts across all `16` tables from the deterministic 28-day offline simulation (`event_ledger: 823`, `work_memory: 115`, `prospect_memory: 75`, `task_checkpoints: 50`, `owner_approvals: 22`, `outbox_actions: 17`, `business_memory: 3`, etc.). |
| [memory/prospect_memory.json](file:///d:/TRP/Operator_Agent/memory/prospect_memory.json), [memory/work_memory.json](file:///d:/TRP/Operator_Agent/memory/work_memory.json), [memory/business_memory_history.json](file:///d:/TRP/Operator_Agent/memory/business_memory_history.json) | Complete 28-day simulation scope exports with `source`, `ts_utc`, `version`, `superseded_by`, `forgotten_at` (`business_memory` shows `2` superseded bundles; `work_memory` shows `work.memory_replaced` on Day 15 cancellation). |
| [memory/task_checkpoints.json](file:///d:/TRP/Operator_Agent/memory/task_checkpoints.json), [memory/outbox_actions.json](file:///d:/TRP/Operator_Agent/memory/outbox_actions.json), [memory/event_ledger.json](file:///d:/TRP/Operator_Agent/memory/event_ledger.json) | `50` checkpointed Lead->Specialist tasks (`48` `completed`, `2` `waiting_approval` — the Day 24 outreach tasks for `co-tamarind-grid` and `co-marigold-insure` waiting for owner approval), `17` completed outbox actions, `823` immutable ledger events. (Separately, the two `task_failure_handoff` records in `memory/work_memory.json` represent policy-gated specialist halts rather than `task_checkpoints` rows with status `failed`.) |
| [memory/persistence_lifecycle_sample.json](file:///d:/TRP/Operator_Agent/memory/persistence_lifecycle_sample.json) | Genuine isolated scratch-DB execution proving `replace_memory`, `forget_memory` + `ProtectedMemoryError` on opt-outs, `compact_scope` (`memory_compactions` table), crash -> `needs_reconciliation`, blind-retry refusal (`OutboxReconciliationError`), `reconcile_outbox_action`, and `recover_after_restart` + `complete_task`. |
