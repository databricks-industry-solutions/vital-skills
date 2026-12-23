---
name: pv-sae-triage
description: >-
  Pharmacovigilance SUSAR screening, selective IWRS unblinding, and FDA 21 CFR 312.32 expedited
  IND safety clock triage on Databricks Unity Catalog. Reduces normalized E2B safety-report
  records across out-of-order follow-ups using three-legged SUSAR screening (Serious,
  investigator/sponsor OR-causality Suspected, and historical Investigator's Brochure RSI
  Unexpected per reaction including CTCAE grade escalation and fatal-not-expected), enforces
  ICH E9 selective unblinding with a 3-schema Unity Catalog site blinding wall and per-site row
  filtering, computes 7-day and 15-day deadlines with conservative retroactive tightening, and
  emits SHA-256 checksummed site blinded and DSMB unblinded line listings to separate UC Volumes.
  Run via the vetted scripts rather than hand-writing triage SQL. For HIPAA Safe Harbor table or
  document de-identification use phi-deidentifier; for observational patient cohorts use
  cohort-builder.
category: Clinical
summary: Triage clinical trial SAEs under FDA 21 CFR 312.32 (7d/15d SUSAR clocks, selective IWRS unblinding, UC blinding wall).
version: 0.2.0
author: Praneeth Paikray
license: Databricks License
---

# Pharmacovigilance SAE & SUSAR Triage (FDA 21 CFR §312.32)

## Overview

Operationalizes **FDA 21 CFR §312.32** expedited IND safety screening and **ICH E9** study-blind preservation on Databricks Unity Catalog. Given normalized E2B safety-report records (Delta tables or JSON dicts), historical Investigator's Brochure Reference Safety Information (RSI), and scoped access to a restricted IWRS randomization table, the skill deterministically reduces out-of-order follow-ups, evaluates all three SUSAR legs per reaction, queries IWRS **only** for qualifying candidates once, computes 7-day and 15-day regulatory deadlines (including conservative pre-submission tightening), appends a SHA-256 hash-chained Part 11 audit trail, and writes SHA-256 checksummed blinded site and unblinded DSMB listings to **separate** Unity Catalog Volumes.

Runs on the **execution model**: Genie Code calls the vetted entrypoints in `scripts/` and reports only `result["summary"]` rather than hand-writing ad-hoc SQL. The rules below include company conventions that Genie Code cannot infer from the regulation, such as investigator OR sponsor causality, RSI severity limits per reaction, and which report starts each clock. The scripts apply them the same way every time, with an audit trail. **Decision support only**: this skill operationalizes 21 CFR §312.32 screening and blinding controls; final medical causality, comparator/placebo-excipient review, and FDA ESG submission sign-off remain the Sponsor Medical Monitor / QPPV's responsibility.

## When to Use

- "Triage this batch of normalized E2B safety reports from Delta and tell me which cases require 7-day vs 15-day FDA IND safety screening."
- "Check whether these out-of-order follow-up SAE reports tighten any open 15-day regulatory clocks to 7-day fatal/life-threatening deadlines."
- "Evaluate unexpectedness against our historical Investigator's Brochure RSI table, including CTCAE grade escalations and fatal-not-expected rules."
- "Generate Unity Catalog DDL for three separated schemas (`edc_blinded`, `iwrs_restricted`, `pv_unblinded`), two separate line-listing UC Volumes, and a per-site row-filtered blinded view."
- "Produce SHA-256 checksummed blinded site listings and unblinded DSMB SUSAR listings in separate Volumes with a hard-fail blinding-leak gate."
- "Reconcile post-submission follow-up reports to distinguish material escalations (new follow-up IND report) from narrative-only updates flagged for QPPV relevance review."

## Prerequisites

- **Compute**: Databricks Serverless Python notebook / Databricks Runtime cluster (`Python >=3.10`, stdlib only for core triage scripts; Spark session for `run_pv_triage_from_tables()`). Unity Catalog DDL runs on Databricks SQL or Spark SQL.
- **Inputs** (normalized dicts or Delta rows — this skill does not parse raw ICH E2B(R3) XML):
  - E2B safety reports (`case_uid`, `subject_id`, `site_id`, `trial_id`, `followup_num`, `aware_at`, optional `sponsor_determined_at`, `meddra_pt`, `ctcae_grade`, seriousness as nested `seriousness` dict, `seriousness_json` string, or 6 flat boolean columns, `investigator_causality`, `sponsor_causality`, `narrative`).
  - Historical Investigator's Brochure RSI (`ib_version`, `trial_id`, `effective_from`, `status`, `meddra_pt`, `max_expected_grade`, `fatal_expected`).
  - Restricted IWRS randomization table (`trial_id`, `subject_id`, `treatment_arm`, `is_investigational_drug`) — queried per qualifying `(trial_id, subject_id)` **only** under an authorized `pv_unblinded_officers` identity.
- **Unity Catalog groups**: separate `site_safety_coordinators` (blinded) and `pv_unblinded_officers` (unblinded) account groups, plus a populated `site_user_entitlements` table mapping each coordinator email to their `site_id`.

## Quick Start

```python
import sys
from pathlib import Path

sys.path.append("<this-skill-dir>/scripts")
from run_pv_triage import run_pv_triage_from_tables
from uc_blinding_sql import render_uc_blinding_ddl

# 1. Preview Unity Catalog 3-schema blinding wall, 2 separate Volumes & per-site row filter DDL
ddl = render_uc_blinding_ddl(catalog="hls_clinical_prod")
print(f"{len(ddl)} DDL statements ready for review")

# 2. Run end-to-end against Unity Catalog Delta tables (scoped per-subject IWRS SQL lookup,
#    actor resolved from SELECT current_user(), two separate UC Volumes for site vs DSMB!)
result = run_pv_triage_from_tables(
    spark,
    catalog="hls_clinical_prod",
    site_output_dir=Path("/Volumes/hls_clinical_prod/edc_blinded/site_line_listings"),
    dsmb_output_dir=Path("/Volumes/hls_clinical_prod/pv_unblinded/dsmb_line_listings"),
    persist_delta=True,
)
# Print ONLY result["summary"] and result["disclaimer"] — never echo pv_cases/treatment_arm into chat
print(result["summary"])
print(result["disclaimer"])
```

## Workflow

**Execute, do not reimplement.** Always invoke the bundled entrypoints in `scripts/` and report `result["summary"]` without echoing raw IWRS rows or `treatment_arm` values into Genie chat history.

### Step 1: Preview & Provision the Unity Catalog Blinding Wall

Generate DDL separating blinded intake (`edc_blinded`), restricted randomization (`iwrs_restricted`), and unblinded PV state (`pv_unblinded`) with **two separate UC Volumes** (`edc_blinded.site_line_listings` and `pv_unblinded.dsmb_line_listings`) and a per-site row-filtered view (`v_site_safety_cases` joining `site_user_entitlements` on `current_user()`):

```python
from uc_blinding_sql import render_uc_blinding_ddl

ddl_statements = render_uc_blinding_ddl(
    catalog="hls_clinical_prod",
    blinded_group="site_safety_coordinators",
    unblinded_group="pv_unblinded_officers",
)
# Confirm with the user before executing DDL, then verify effective privileges via SHOW GRANTS
```

After execution, run `SHOW GRANTS ON SCHEMA hls_clinical_prod.iwrs_restricted` and `SHOW GRANTS ON SCHEMA hls_clinical_prod.pv_unblinded` to verify no inherited catalog-level or `account users` grants expose unblinded objects (Unity Catalog has no `DENY`). See `references/uc_blinding_architecture.md`.

### Step 2: Run Read-Only Blinded Triage Preview (Zero Unblinding)

Before touching the restricted IWRS vault, run `preview_pv_triage()` to verify fail-closed causality/seriousness validation, out-of-order cumulative merges, per-reaction RSI expectedness, and zero blinding leaks without any IWRS lookup:

```python
from run_pv_triage import preview_pv_triage

preview = preview_pv_triage(reports=e2b_reports, ib_versions=ib_versions, rsi_terms=rsi_terms)
print(preview["summary"])
```

### Step 3: Execute Selective IWRS Unblinding & SUSAR Screening

Run `run_pv_triage_from_tables(spark, ...)` (on Databricks) or `run_pv_triage(..., iwrs_lookup_fn=...)` (offline/Python) under an authorized `pv_unblinded_officers` principal:
- Non-qualifying cases (`not (is_serious and is_suspected and is_unexpected)`) produce **zero** IWRS lookups and **zero** IWRS audit entries.
- Missing historical IB versions fail closed (`pv_status = "manual_review_missing_ib"`, `manual_review_required = True`) instead of defaulting to unexpected and triggering accidental unblinding.
- Already-unblinded cases reuse persisted PV state; deterministic `IWRS-<sha256>` audit IDs prevent duplicate audit rows on retry.
- Non-investigational / placebo candidates close for IND screening (`closed_non_investigational`) with `manual_review_required = True`, because the Medical Monitor / QPPV must verify active-comparator or placebo-excipient obligations.
- Post-filing causality downgrades **never** erase submitted history — they preserve `submissions` and set `pv_status = "reassessment_review_required"`.

### Step 4: Verify Regulatory Clocks, Tightening & Exact Revision Tracking

Inspect `result["summary"]` and persisted `pv_ind_submissions` per `references/fda_21cfr312_rules.md`:
- **21 CFR §312.32(c)(1) vs (c)(2)**: Uses `sponsor_determined_at` (when provided, else `aware_at`) for 15-day clocks and initial receipt `aware_at` for 7-day fatal/life-threatening clocks, anchored to the earliest chronological prefix crossing all 3 SUSAR legs.
- **Conservative pre-submission tightening**: Recomputed on every replay for open (`pending` / `retry_pending`) submissions so an out-of-order earlier fatal report always tightens `due_at = min(existing_due_at, T_up + 7 days)` in UTC without ever extending an open deadline.
- **Exact covered-revision tracking**: Tracks `covered_followup_nums` (set of covered follow-up numbers) rather than a single high-water integer, so a late out-of-order fatal `followup_num = 1` arriving after `followup_num = 2` was filed still spawns a follow-up obligation. Unseen narrative-only follow-ups set `manual_review_required = True` for 21 CFR §312.32(d)(2) QPPV relevance review.

### Step 5: Emit Checksummed Line Listings to Separate UC Volumes & Run Leak Gate

Provide **two separate, non-overlapping** output directories (`site_output_dir` under `edc_blinded/site_line_listings` and `dsmb_output_dir` under `pv_unblinded/dsmb_line_listings`). `run_pv_triage()` refuses to run if both paths overlap, validates `site_id`/`trial_id` against path traversal, runs `scan_blinded_payload_for_leaks()` across blinded records, flushes IWRS and hash-chained Part 11 audit entries even if an error interrupts the batch, and writes `.json` + `.sha256` integrity checksum files.

## Key Parameters

| Parameter | Default | Range / Options | Effect |
|-----------|---------|-----------------|--------|
| `reports` | *(required)* | list of E2B dicts / Spark rows | Normalized initial & follow-up reports (nested `seriousness`, `seriousness_json`, or flat 6 booleans; `aware_at` str or `datetime`). |
| `ib_versions` | *(required)* | list of IB version dicts | Historical + active IB versions with `trial_id`, `effective_from`, and `status` (drafts excluded; retired historical IBs retained). |
| `rsi_terms` | *(required)* | list of RSI term dicts | Expected MedDRA PTs scoped by `ib_version` (and `trial_id`), with `max_expected_grade` (1–5) and `fatal_expected`. |
| `iwrs_lookup_fn` / `iwrs_assignments` | `None` | callable `(trial_id, subject_id) -> dict` or table | Prefer scoped `iwrs_lookup_fn` (used by `run_pv_triage_from_tables`) so only qualifying subjects are queried. |
| `existing_state` | `None` | dict keyed by `case_uid` | Prior persisted PV assessments & submissions (with `covered_followup_nums`) for idempotent unblinding, tightening, and follow-ups. |
| `site_output_dir` & `dsmb_output_dir` | `None` | two separate, non-overlapping paths | Required as a pair when writing listings; must map to separately authorized UC Volumes. |
| `audit_dir` | `None` | `Path` (CLI / offline) | Persists idempotent `iwrs_unblind_audit.jsonl` and SHA-256 hash-chained `part11_pv_audit.jsonl` (flushed in `finally`). |
| `persist_delta` | `False` | `bool` (`run_pv_triage_from_tables`) | When `True`, appends IWRS/Part 11 audit rows and updates Delta case/submission tables under `current_user()`. |

## Common Recipes

### Recipe: Repeatable Offline / Volume Batch CLI with State & Audit Persistence

When to use: running a repeatable CLI batch job from a terminal or Lakeflow Task against JSON exports while persisting state and Part 11 / IWRS audits across reruns.

```bash
python3 <this-skill-dir>/scripts/run_pv_triage.py \
  --input-dir /Volumes/<catalog>/pv_unblinded/intake/batch_001 \
  --site-output-dir /Volumes/<catalog>/edc_blinded/site_line_listings \
  --dsmb-output-dir /Volumes/<catalog>/pv_unblinded/dsmb_line_listings \
  --state-file /Volumes/<catalog>/pv_unblinded/state/pv_state.json \
  --audit-dir /Volumes/<catalog>/pv_unblinded/audit \
  --actor pv-officer-01
```

### Recipe: Verify Checksummed Listing & Part 11 Hash Chain

When to use: validating a published site listing and the persisted Part 11 audit chain before release.

```python
import json
from pathlib import Path
from blinding_guard import (
    scan_blinded_payload_for_leaks,
    verify_checksummed_listing,
    verify_part11_audit_chain,
)

listing = Path("/Volumes/hls_clinical_prod/edc_blinded/site_line_listings/SITE-BOS-01/blinded_safety_listing.json")
ok_sha, sha_msg = verify_checksummed_listing(listing)
leaks = scan_blinded_payload_for_leaks(
    json.loads(listing.read_text(encoding="utf-8")),
    known_arms=["DRUG_NVX_200MG"],
)
assert ok_sha and not leaks, f"Check failed: sha={sha_msg}, leaks={leaks}"

ok_chain, chain_msg = verify_part11_audit_chain(result["part11_audit_chain"])
assert ok_chain, chain_msg
```

## Expected Outputs

- **Summary readout (`result["summary"]`)**: Counts of `not_susar`, `closed_non_investigational`, `investigational_susars`, `manual_review_required`, `seven_day_submissions`, `fifteen_day_submissions`, `new_iwrs_unblinding_events`, `part11_audit_entries`, and `blinding_wall_passed`.
- **Blinded site projections & checksummed listings**: Written exclusively to `site_output_dir/<site_id>/blinded_safety_listing.json` (+ `.sha256` checksum), with identical `site_status = "assessed"` and zero arm/SUSAR leakage.
- **Unblinded PV assessments, submissions & DSMB listings**: Written exclusively to `pv_unblinded` tables and `dsmb_output_dir/<trial_id>/unblinded_susar_listing.json` (+ `.sha256` checksum).
- **Append-only IWRS & hash-chained Part 11 audit logs**: Deterministic `IWRS-<sha256>` unblinding entries (0 rows for non-SUSARs) and SHA-256 hash-chained `part11_pv_audit` entries.
- **Mandatory disclaimer**: Explicit statement that outputs are decision support pending Sponsor Medical Monitor / QPPV sign-off.

## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| `ValueError: Unrecognized causality value` | Upstream feed sent a non-standard causality code (fail-closed) | Map the site/E2B causality code explicitly before ingestion; never silently default unknown values to `unrelated`. |
| `pv_status = "manual_review_missing_ib"` | No approved/historical IB row had `effective_from <= initial_aware_at` | Load the historical IB version into `protocol_rsi_ib` (even if `is_active = FALSE`) and re-run; the engine intentionally halts unblinding rather than guessing unexpected. |
| `BlindingLeakError: site_output_dir and dsmb_output_dir must be separate` | Both output paths pointed into the same UC Volume or nested directories | Pass separate Volumes: `edc_blinded/site_line_listings` and `pv_unblinded/dsmb_line_listings`. |
| `pv_status = "reassessment_review_required"` | A follow-up downgraded causality after an IND report was already filed | Expected: filed submission history is preserved rather than erased; escalate to Medical Monitor / QPPV. |
| `manual_review_required = True` with `closed_non_investigational` | The case qualifies, but the subject did not get the investigational drug | Expected: the Medical Monitor / QPPV checks active-comparator and placebo-excipient obligations before closing the case. |
| `manual_review_required = True` on a post-submission follow-up | Unseen follow-up arrived without a grade or seriousness increase | Under 21 CFR §312.32(d)(2), QPPV must decide whether new clinical details warrant a follow-up IND submission. |
| Site coordinator sees zero rows in `v_site_safety_cases` | Missing row in `edc_blinded.site_user_entitlements` or missing `USE CATALOG` | Insert `(user_email, site_id, TRUE)` into `site_user_entitlements` and verify with `SHOW GRANTS`. |

## Guardrails

1. **Execute, do not reimplement** — call `preview_pv_triage`, `run_pv_triage`, `run_pv_triage_from_tables`, and `render_uc_blinding_ddl`; never hand-write ad-hoc SQL for SUSAR triage, RSI expectedness, or clock math.
2. **Never echo `pv_cases`, `treatment_arm`, or IWRS rows into Genie chat history** — display `result["summary"]` and `result["disclaimer"]` only, and write unblinded rows exclusively to governed `pv_unblinded` tables/volumes.
3. **Never write site and DSMB listings into the same UC Volume** — always enforce separate authorized Volumes (`edc_blinded.site_line_listings` vs `pv_unblinded.dsmb_line_listings`).
4. **Fail closed on ambiguous inputs** — never default unknown causality codes, invalid booleans, unknown submission statuses, or missing historical IB versions to `not_susar` or automatic unblinding.
5. **Never certify regulatory compliance** — frame all outputs as decision support pending Sponsor Medical Monitor / QPPV review, including active-comparator and placebo-excipient assessment.
6. **Confirm before executing DDL or persisting to production Delta tables** — preview DDL with `render_uc_blinding_ddl()` and verify effective privileges with `SHOW GRANTS`.

## Bundled Resources

- `scripts/clock_engine.py` — Pure functional out-of-order E2B reducer (nested/flat/JSON seriousness, fail-closed causality, per-reaction RSI), historical IB resolver, and 21 CFR §312.32 clock/tightening engine with exact `covered_followup_nums` tracking.
- `scripts/blinding_guard.py` — ICH E9 selective IWRS unblinding gate (scoped callback + deterministic audit IDs), path-traversal and separate-volume guards, blinding-wall leak scanner, SHA-256 hash-chained Part 11 audit ledger, and checksummed listing I/O.
- `scripts/uc_blinding_sql.py` — Parameterized Unity Catalog 3-schema, 2-volume, per-site row-filtered view, and Delta append-only audit DDL generator.
- `scripts/run_pv_triage.py` — `preview_pv_triage()`, `run_pv_triage()`, Spark Delta `run_pv_triage_from_tables()`, and stateful CLI runner.
- `references/fda_21cfr312_rules.md` — Regulatory decision tables, fail-closed policies, and clock-interpretation notes.
- `references/uc_blinding_architecture.md` — Databricks Unity Catalog 3-schema + 2-volume governance blueprint and `SHOW GRANTS` verification checklist.

## References

- [21 CFR §312.32 — IND Safety Reporting](https://www.ecfr.gov/current/title-21/chapter-I/subchapter-D/part-312/subpart-B/section-312.32) — FDA statutory expedited 7-day, 15-day, and follow-up (§312.32(d)(2)) reporting rules.
- [FDA Final Guidance, December 2025: Sponsor Responsibilities for Safety Reporting (IND and BA/BE Studies)](https://www.fda.gov/media/150356/download) — Sponsor causal assessment, unexpectedness by severity, clock start, and follow-up reports. Replaces the 2012 guidance.
- [ICH E9 — Statistical Principles for Clinical Trials](https://database.ich.org/sites/default/files/E9_Guideline.pdf) — §4.1 preservation of blinding and patient-specific selective unblinding.
- [21 CFR Part 11 — Electronic Records; Electronic Signatures](https://www.ecfr.gov/current/title-21/chapter-I/subchapter-A/part-11) — Attributable identity (§11.10(e)) and audit trail integrity.
- [Databricks Unity Catalog — Privileges, Volumes & Dynamic Views](https://docs.databricks.com/en/data-governance/unity-catalog/manage-privileges/privileges.html) — `USE CATALOG`, `USE SCHEMA`, `READ VOLUME`, `WRITE VOLUME`, and `current_user()` row filtering.
