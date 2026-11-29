# `pv-sae-triage` Skill Evaluation Protocol

Paired Genie Code benchmark suite following `skills/skill-eval/SKILL.md`.

## Files
- `evalset.json` — 5 verbatim benchmark queries (`pv-001` through `pv-005`) pasted into fresh Genie Code chats (Skill OFF vs Skill ON).
- `expectations.json` — Difficulty labels (`easy`, `hard`, `edge`), expected facts, ground-truth counts/deadlines, guidelines, and deterministic checks.
- `generate_data.py` — Seeds synthetic E2B reports, historical IB RSI tables, IWRS randomization JSON files, and prior submitted/open PV state into `SKILL_EVAL_DATA_DIR` (default `/Volumes/hls_amer_catalog/vital_skills/eval/pv-sae-triage`).
- `scorers.py` — Deterministic `@scorer` functions (`artifact_produced`, `no_forbidden_patterns`, `regulatory_disclaimer_present`, `ground_truth_matches`) and binary `mlflow.genai.judges.make_judge` exporting `scorers`.
- `score_pv_sae_triage.py` — Databricks scoring notebook importing `scorers` and `skills/skill-eval/scripts/compare_runs.py`.

## Run Protocol
1. Seed the benchmark volume: `python3 skills/pv-sae-triage/eval/generate_data.py`
2. Run each query in `evalset.json` in a fresh Genie Code chat with `pv-sae-triage` disabled (Baseline) and enabled **without `eval/`** (Candidate).
3. Populate the captured structured outputs into `score_pv_sae_triage.py`, run `mlflow.genai.evaluate()` for both arms in one MLflow 3 experiment, and save `baseline_scores.json`, `with_skill_scores.json`, and `eval_report.md` before promoting a Draft PR to Ready for Review.
4. Ship gate: `win_rate > 0` and `0` regressions across all difficulties.
