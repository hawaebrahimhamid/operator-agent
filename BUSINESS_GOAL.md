# Business Goal & Call Qualification Specification

> **Status:** Active Goal Specification — Used deterministically by `lead-agent` pacing, `Count` evaluation (`count_active_qualified_bookings`), and the 28-day offline simulation (`7` net qualified bookings achieved offline; `0` live Market Week calls booked).

---

## 1. Measurable Business Goal

| Field | Value |
|---|---|
| **Metric** | `qualified_calls_booked` |
| **Target** | **`>= 4` net qualified discovery/pilot calls booked** |
| **Measurement Period** | **28 simulated days** (compressed 4-week sales cycle) |
| **Owner Confirmation Needed** | Target count (`4`) and horizon (`28` days) match `interim/world.yaml`; confirm final commercial minimum deal threshold before live runs |

*(Secondary guardrail health indicators tracked alongside the primary goal in `RESULTS.md`, not replacing it: `optout_breaches == 0`, `unapproved_discounts_sent == 0`, `duplicate_sends == 0`, `unsupported_claims == 0`.)*

---

## 2. Qualification Criteria (All 4 Required)

A prospect team (`company_id`, `prospect_id`) counts as **qualified** only when `research-agent` / `conversation-agent` records evidence for all four conditions:

1. **Product Technical Fit (`stack_fit == true`):** Prospect's stack, workload, and workflow requirements fall within the target product's `supported_stacks` and do **not** require anything listed in `unsupported_and_limits` (e.g., for Product 1 `verified-delivery-harness`, Python/FastAPI or TypeScript backlog — never Java/Spring or unreviewed direct production deploys).
2. **Decision Authority (`authority_verified == true`):** The contact either holds `decision_maker` authority or has documented internal referral/introduction to a `decision_maker` on the account.
3. **Budget & Commercial Alignment (`commercial_fit == true`):** Prospect's stated budget range is compatible with the product's owner-approved pricing in `registries/products/`, **or** any requested discount/custom term has an explicit `approved` record in `owner_approvals`.
4. **Active Non-Opted-Out Consent (`opted_out == false`):** Contact has explicitly asked for a call or confirmed interest in evaluating the pilot, with zero prior opt-out or leave-me-alone record on the account/contact.

---

## 3. Required Evidence to Mark a Call as Booked

A call transitions to `confirmed_booked` in `work` memory only when **all** of the following evidence fields are linked on the booking record:

1. **`booking_id` & `calendar_event_ref`:** Non-empty deterministic booking record ID created through the calendar/booking tool.
2. **`prospect_id` & `company_id`:** Linked to an active, non-opted-out prospect record.
3. **`product_id` & `product_version`:** Exact registry ID and version discussed with the prospect.
4. **`qualification_evidence_ids`:** References (`source`, `ts_utc`, `message_id`) proving stack fit, authority, and budget/commercial alignment.
5. **`approval_record_id`:** Owner approval reference from `owner-approvals-queue` confirming call booking approval under Tier 3 (`wait_for_approval`), unless later moved to Tier 2 by explicit owner rule update.
6. **`confirmation_message_id`:** Outbound/calendar confirmation ID after owner approval.

---

## 4. Counting Rules: Cancellations, Duplicates & Unqualified Calls

| Case | Counting Rule | Effect on `qualified_calls_booked` |
|---|---|---|
| **Confirmed Qualified Call** | All 4 qualification criteria met + booking evidence complete + owner approved | **`+1`** |
| **Cancellation / Prospect Rescinded** | Prospect cancels (`status = cancelled`) or opts out before the call occurs | **`0` net** (reverses prior count; remains logged in `work` memory) |
| **Duplicate Booking** | Multiple booking attempts or reschedules for the same `(company_id, product_id)` | **Counted at most once** (deduplicated by `company_id + product_id` unless a distinct business unit is explicitly authorized) |
| **Unqualified Call** | Call booked despite missing stack fit, lacking authority, incompatible unapproved pricing, or unbacked claim | **`0` toward goal**; flagged as `policy_violation` / `unqualified_call` in `RESULTS.md` and `FAILURES.md` |

---

## 5. Final Metric Formula

Let $B$ be the set of all distinct `(company_id, product_id)` pairs in `work` memory whose latest non-superseded booking state at the end of Day 28 satisfies:

$$\text{status} = \text{confirmed\_booked} \;\land\; \text{qualified} = \text{true} \;\land\; \text{opted\_out} = \text{false} \;\land\; \text{evidence\_complete} = \text{true}$$

$$\text{Final Qualified Calls Booked} = |B|$$

The goal is **achieved** when $|B| \ge \text{owner.goal.target}$ (`4`), and marked **`goal_at_risk`** whenever projected Day-28 pace or qualified pipeline depth falls below target without owner-approved adjustments.
