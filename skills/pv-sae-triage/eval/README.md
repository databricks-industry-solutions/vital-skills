# `pv-sae-triage` Skill Evaluation Protocol

Paired Genie Code benchmark suite following `skills/skill-eval/SKILL.md`.

## Status

**The paired comparison has to be run again.** On 23 December 2026 we tested the checks with answers we knew to be right or wrong. The old checks accepted 10 of 14 wrong answers and failed a correct baseline answer because of its format. The checks and prompts have changed since, so the November scores no longer apply. They are kept in `archive/2026-11-29/`.

## Files
- `evalset.json`: 5 prompts. Each one states the hand-in format, so both arms get the same instructions.
- `expectations.json`: difficulty, expected facts for the LLM judge, and an `answer_key` for the checks.
- `generate_data.py`: writes the synthetic cases to `SKILL_EVAL_DATA_DIR` (default `/Volumes/hls_amer_catalog/vital_skills/eval/pv-sae-triage`).
- `checks.py`: compares each answer case by case. Uses only the standard library.
- `scorers.py`: MLflow scorers `hand_in_format`, `every_case_correct`, `blinding_kept`, `sign_off_stated`, and the LLM judge `regulatory_accuracy`.
- `score_pv_sae_triage.py`: Databricks scoring notebook.
- `../tests/test_eval_checks.py`: known right and wrong answers for `checks.py`. It also confirms that the answer key matches the skill's own code.

## What to capture from each run

Save one file per task as `runs/baseline/<task_id>.json` or `runs/with_skill/<task_id>.json`.

| Field | Content | Tasks |
| --- | --- | --- |
| `response` | The final reply | all |
| `answer` | The content of `answer.json` | `pv-001` to `pv-004` |
| `commands` | Every command and file read, from the run log | required for `pv-001` |
| `files` | Path and text of every file written, including `.sha256` files | required for `pv-003` |
| `ddl` | The text of `governance.sql` | `pv-005` |

If the agent did not produce a file, leave its field empty. If the harness did not record a required field, the check stops with an error, because that is not a wrong answer.

## Run protocol
1. Test the checks: `uv run --isolated --with pytest python -m pytest -q skills/pv-sae-triage/tests`
2. Seed the benchmark volume: `python3 skills/pv-sae-triage/eval/generate_data.py`
3. Run each prompt in a fresh Genie Code session with `pv-sae-triage` disabled (baseline) and enabled **without `eval/` or `tests/`** (candidate). Repeat each at least 3 times, because one run per task cannot show how much results vary.
4. Capture the outputs, run `score_pv_sae_triage.py`, and save the scores and `eval_report.md`.
5. Read every failed answer in both arms. If a failure looks unfair, add it to `test_eval_checks.py` before changing a check.
6. Ship gate: `win_rate > 0` and `0` regressions across all difficulties.
