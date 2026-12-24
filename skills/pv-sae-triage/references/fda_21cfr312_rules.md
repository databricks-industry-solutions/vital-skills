# FDA 21 CFR §312.32 & ICH E9 Triage Decision Tables

> **Scope note:** This reference defines operational **screening and decision-support rules**. Under 21 CFR §312.32(c)(1)(i), final determination of reasonable possibility of causality, aggregate incidence review for events common in the study population, active-comparator/placebo-excipient obligations, and FDA ESG submission sign-off remain the Sponsor Medical Monitor / QPPV's responsibility.

## 1. Three-Legged SUSAR Screening Gate (Fail-Closed)

| Leg | Rule | Fail-Closed Guardrail |
|---|---|---|
| **Serious (`is_serious`)** | Any of the 6 ICH E2B flags is `True` across received reports: `death`, `life_threatening`, `hospitalization`, `disability`, `congenital_anomaly`, `medically_important` (boolean OR across follow-ups). Accepts nested `seriousness` dict, `seriousness_json`, or 6 flat columns. | Strict boolean parsing (`"false"` → `False`; malformed values raise `ValueError`). |
| **Suspected (`is_suspected`)** | Screening composite OR rule: `investigator_causality` OR `sponsor_causality` in suspected set (`related`, `possibly_related`, `probably_related`, `probable`, `certain`, `definitely_related`, `reasonable_possibility`), case-insensitive. | Unknown causality strings raise `ValueError` instead of silently defaulting to `unrelated`. |
| **Unexpected (`is_unexpected`)** | Evaluated **per reaction (`meddra_pt`)** against the approved/historical Investigator's Brochure (`effective_from <= initial_aware_at`, including retired historical IBs with `is_active = FALSE`, excluding `status = 'draft'`) scoped by `trial_id`: `True` if MedDRA PT is unlisted, **OR** that reaction's `max_ctcae_grade > max_expected_grade`, **OR** that reaction has `death` or `life_threatening` when `fatal_expected == 0`. | If **no** effective IB covers `initial_aware_at`, fail closed (`pv_status = "manual_review_missing_ib"`, `manual_review_required = True`) and **do not unblind**. |

## 2. Out-of-Order Follow-Up Merge Semantics

| Field | Cumulative Merge Rule |
|---|---|
| `latest_followup_num` | `max(followup_num)` |
| `all_followup_nums` | Sorted set of all received `followup_num` values (used for exact revision tracking) |
| `meddra_pt`, `narrative`, `investigator_causality` | Taken from the report with `followup_num == latest_followup_num` |
| `sponsor_causality` | Taken from the highest `followup_num` report where `sponsor_causality is not None` |
| `ctcae_grade` / `reactions` | Tracked per reaction PT (`max_ctcae_grade` per PT) so severity/death from reaction A never bleeds onto reaction B; case-level `ctcae_grade` is `max` across reports |
| `initial_aware_at` | `aware_at` of `followup_num == 0` if present, else earliest `aware_at` received |

## 3. Selective IWRS Unblinding & Post-Filing Monotonicity (ICH E9 §4.1)

| Condition | IWRS Query Allowed? | `pv_status` | Notes |
|---|---|---|---|
| Missing effective IB | **No** (0 IWRS queries) | `manual_review_missing_ib` | Halts unblinding until historical IB is loaded |
| Any SUSAR leg `False` (no filed history) | **No** (0 IWRS queries) | `not_susar` | `unblinded = False`, `treatment_arm = None` |
| Any SUSAR leg `False` (already has filed submission) | Reuses prior state (0 new queries) | `reassessment_review_required` | Preserves filed `submissions` history for QPPV review (never erases filed reports) |
| All 3 legs `True`, `is_investigational_drug == 0` | **Yes, once** (scoped per subject) | `closed_non_investigational` | Closed for IND screening. `manual_review_required = True` until active-comparator / placebo-excipient obligations are verified |
| All 3 legs `True`, `is_investigational_drug == 1` | **Yes, once** (reused across follow-ups & retries) | `susar_pending_submission` / `susar_retry_pending` / `susar_submitted` | Expedited IND submission obligation tracked |

## 4. Regulatory Clocks, Conservative Tightening & Follow-Ups

> **Time-zone & interpretation note:** FDA 21 CFR §312.32 counts calendar days; the engine uses conservative exact UTC `+7 days (+168h)` and `+15 days (+360h)` deadlines and the conservative `min(existing_due_at, T_up + 7 days)` rule so an upgrade never extends an open deadline. The FDA guidance of December 2025 does not say when the 7 days start if a case becomes fatal or life-threatening before the first report is filed. This engine counts from the report that brings that news, as [EU guidance CT-3](https://www.gmp-compliance.org/files/guidemgr/2011_c172_01_en.pdf) (sections 101 and 102) and [ICH E2A](https://database.ich.org/sites/default/files/E2A_Guideline.pdf) do. Confirm this with your QPPV.

| Scenario | `report_clock` | `day0_at` Anchor | `due_at` |
|---|---|---|---|
| Initial non-fatal / non-LT SUSAR (§312.32(c)(1)) | `"15_day"` | `sponsor_determined_at` if present, else `aware_at` of chronological threshold report | `day0_at + 15 days` UTC |
| Initial fatal / life-threatening SUSAR (§312.32(c)(2)) | `"7_day"` | Initial receipt `aware_at` of chronological threshold report | `day0_at + 7 days` UTC |
| **Open submission (`pending` / `retry_pending`)** with fatal/LT report at `T_up` (including out-of-order replay) | `"7_day"` (`sequence_num` unchanged) | Unchanged | `min(existing_due_at, T_up + 7 days)` UTC (recomputed on every replay, even if already `"7_day"`) |
| **Filed submission (`submitted` / `acknowledged` / `accepted`)** + unseen `followup_num` with grade increase or new seriousness flag | `"7_day"` if newly fatal/LT else `"15_day"` | First escalating report for the 15 days, first newly fatal/LT report for the 7 days. The earlier deadline applies. | New `submission_type = "followup"`, `sequence_num = prev + 1`, `parent_submission_id = prev_id` |
| **Filed submission** + unseen `followup_num` with narrative/metadata changes only (§312.32(d)(2)) | No automatic clock created | — | Sets `manual_review_required = True` for QPPV relevance determination (never silently discarded) |
