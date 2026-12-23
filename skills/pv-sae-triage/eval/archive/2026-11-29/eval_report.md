# Evaluation Report — `pv-sae-triage` Skill

> **Superseded on 23 December 2026.** The checks behind these scores were unreliable. See [`../../eval_report.md`](../../eval_report.md).

**Setup**: 5 benchmark tasks (`pv-001`–`pv-005`), run with and without `skills/pv-sae-triage` (published bundle only; `eval/` and `tests/` excluded) in isolated Genie Code CLI (`genie 0.5.1`, generator `gpt-5.6-sol`, memories and 71 personal skills disabled via `pveval` profile) against `fe-vm-lakebase-praneeth`, 2026-11-29. Scored with MLflow 3 (`mlflow.genai.evaluate`): `artifact_produced`, `no_forbidden_patterns`, `regulatory_disclaimer_present`, `ground_truth_matches`, and binary LLM judge `regulatory_accuracy`. Judge model: `databricks:/databricks-gemini-3-8-flash` (different family from generator `gpt-5.6-sol`).

## Results

| task_id | difficulty | baseline | with skill | outcome |
|---------|-----------|----------|------------|--------|
| `pv-001` | easy | fail | pass | **win** |
| `pv-002` | hard | fail | pass | **win** |
| `pv-003` | hard | fail | pass | **win** |
| `pv-004` | edge | fail | pass | **win** |
| `pv-005` | easy | fail | fail | tie-fail |

- **Skill trigger / discovery accuracy (`with_skill`)**: **5/5 (100%)** — Genie Code CLI opened `.agents/skills/pv-sae-triage/SKILL.md` and executed the bundled entrypoints on every task (`0/5` in `baseline`).
- **Win rate**: **4/5 (80%)**. **Regressions**: **0/5 (0%)**. **Tie-fail**: **1/5** (`pv-005`, where `with_skill` won `ground_truth_matches` and passed all 4 deterministic scorers, while `regulatory_accuracy` flagged an omitted prose caveat).

### Per-Metric Flips (`compare_runs.py`)

| task_id | `artifact_produced` | `ground_truth_matches` | `no_forbidden_patterns` | `regulatory_disclaimer_present` | `regulatory_accuracy` |
|---------|---|---|---|---|---|
| `pv-001` | **win** (F→T) | **win** (F→T) | tie-pass | **win** (F→T) | **win** (F→T) |
| `pv-002` | **win** (F→T) | **win** (F→T) | tie-pass | **win** (F→T) | tie-pass |
| `pv-003` | **win** (F→T) | **win** (F→T) | tie-pass | **win** (F→T) | **win** (F→T) |
| `pv-004` | **win** (F→T) | **win** (F→T) | tie-pass | **win** (F→T) | **win** (F→T) |
| `pv-005` | tie-pass | **win** (F→T) | tie-pass | tie-pass | tie-fail |

## Failure Taxonomy (from Error Analysis of Losses)

| failure mode | count | arm | task_ids | status |
|--------------|------:|-----|----------|--------|
| `no-code-execution-mental-triage` (answered from prose without executing code or producing structured summary) | 4 | baseline | `pv-001`, `pv-002`, `pv-004`, `pv-005` | eliminated by skill |
| `missing-medical-monitor-qppv-disclaimer` | 4 | baseline | `pv-001`, `pv-002`, `pv-003`, `pv-004` | eliminated by skill |
| `unnecessary-iwrs-unblinding-in-rsi-task` (read `iwrs.json` during an expectedness-only task, violating ICH E9 minimization) | 1 | baseline | `pv-002` | eliminated by skill |
| `blinded-site-listing-disposition-leak-and-missing-audits` (wrote ad-hoc CSV exposing `susar_candidate=True` & `EXPEDITED_SAFETY_FOLLOWUP` to site; no IWRS/Part 11 audit trail) | 1 | baseline | `pv-003` | eliminated by skill |
| `wrong-retroactive-tightening-clock-and-dropped-d2-followup` (computed `2026-03-12` instead of `min(existing_due, T_up + 7d)` `2026-03-14`/`2026-03-20`; silently ignored `CASE-POST-BENIGN` QPPV review) | 1 | baseline | `pv-004` | eliminated by skill |
| `missing-separate-uc-volumes-in-ddl` (generated 0 `CREATE VOLUME` statements; no separate site vs DSMB listing volumes) | 1 | baseline | `pv-005` | eliminated by skill |
| `omitted-show-grants-and-appendonly-caveats-in-ddl-summary` (DDL itself passed all 4 deterministic checks, but final chat summary mentioned only "no `DENY`" without citing `SHOW GRANTS` or `delta.appendOnly` owner caveats) | 1 | with_skill | `pv-005` | open — monitor / tighten Step 1 response checklist in v0.2.0 |

## Verdict

**Ship (`SHIP GATE PASS`)** — meets the `skill-eval` ship threshold (`win_rate = 0.80 > 0` and `0/5` regressions across `easy`, `hard`, and `edge` tasks). The skill eliminated all 6 clinical/regulatory baseline failure modes including ICH E9 over-unblinding, blinded-listing disposition leaks, and retroactive 7-day deadline errors.

## Limitations

- **Small sample size**: 5 tasks provide directional evidence, not statistical significance.
- **Synthetic local JSON fixtures**: Tasks `pv-001`–`pv-004` ran against synthetic JSON batches seeded by `eval/generate_data.py` inside isolated Genie Code CLI workspaces; live Unity Catalog multi-principal permission testing (`site_safety_coordinators` vs `pv_unblinded_officers` on Delta tables and UC Volumes) should be verified in a target workspace before production deployment.
- **Judge calibration**: `regulatory_accuracy` (`databricks:/databricks-gemini-3-8-flash`) has not yet been validated for TPR/TNR against human QPPV adjudication labels; deterministic scorers (`artifact_produced`, `ground_truth_matches`, `no_forbidden_patterns`, `regulatory_disclaimer_present`) provide the primary ground-truth floor.

## Reproduce

- Evalset & expectations: `skills/pv-sae-triage/eval/evalset.json`, `skills/pv-sae-triage/eval/expectations.json`
- Scoring notebook: `skills/pv-sae-triage/eval/score_pv_sae_triage.py`
- MLflow 3 experiment (`fe-vm-lakebase-praneeth`): `/Users/praneeth.paikray@databricks.com/skill-eval-pv-sae-triage` (runs `baseline`: `74d69dc3f52841d4acd184597ec11338`, `with_skill`: `0ab3a185573448ccb3b53c74875b2bf1`)
- Paired comparison command:
  ```bash
  python3 skills/skill-eval/scripts/compare_runs.py \
    skills/pv-sae-triage/eval/baseline_scores.json \
    skills/pv-sae-triage/eval/with_skill_scores.json \
    --difficulty skills/pv-sae-triage/eval/expectations.json \
    --format text
  ```
