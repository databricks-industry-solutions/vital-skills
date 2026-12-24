# `pv-sae-triage` Skill Evaluation Protocol

Paired Genie Code benchmark suite following `skills/skill-eval/SKILL.md`.

## Status

Last run: 24 December 2026. The first 5 tasks are a tie. On 9 harder batches, Genie Code alone passed none, the skill passed 7 (9 after correcting one unclear rule), and one page of rules passed all 9. See [`eval_report.md`](eval_report.md) and [`hard/RESULTS.md`](hard/RESULTS.md). The November scores in `archive/2026-11-29/` are no longer valid.

## Files
- `evalset.json`: 5 prompts. Each one states the hand-in format, so both arms get the same instructions.
- `expectations.json`: difficulty, expected facts for the LLM judge, and an `answer_key` for the checks.
- `generate_data.py`: writes the synthetic cases to `SKILL_EVAL_DATA_DIR` (default `/Volumes/hls_amer_catalog/vital_skills/eval/pv-sae-triage`).
- `checks.py`: compares each answer case by case. Uses only the standard library.
- `scorers.py`: MLflow scorers `hand_in_format`, `every_case_correct`, `blinding_kept`, `sign_off_stated`, and the LLM judge `regulatory_accuracy`.
- `pv004_wording.json`: the three versions of the `pv-004` prompt that we compared.
- `hard/`: larger batches with known answers, their plan, runner, rules page and results.
- `RUN_PLAN.md`: how the result is judged, written before the runs.
- `run_tasks.py`: runs every task in Genie Code CLI and captures the outputs.
- `score_pv_sae_triage.py`: scores the captured runs with MLflow and compares the arms.
- `run_scores.json`: the verdict and reason for every run. `baseline_scores.json` and `with_skill_scores.json` hold the majority for each task.
- `../tests/test_eval_checks.py`: known right and wrong answers for `checks.py`. It also confirms that the answer key matches the skill's own code.

## What is captured from each run

`run_tasks.py` writes one file per run, such as `runs/baseline/pv-001-rep1.json`.

| Field | Content |
| --- | --- |
| `response` | The final reply |
| `answer` | The content of `answer.json` |
| `commands` | Every command the agent ran |
| `files` | Path and text of every file it wrote |
| `ddl` | The text of `governance.sql` |

If a check needs a field that was not recorded, it stops with an error, because that is not a wrong answer.

## Run protocol
1. Test the checks: `uv run --isolated --with pytest python -m pytest -q skills/pv-sae-triage/tests`
2. Update `RUN_PLAN.md` and commit it with the checks.
3. Run the tasks: `python3 skills/pv-sae-triage/eval/run_tasks.py --out ~/pv-eval/<date>`
4. Score them: `python skills/pv-sae-triage/eval/score_pv_sae_triage.py --runs ~/pv-eval/<date>/runs`
5. **Read every failed run in both arms, and look for wrong passes too.** If a verdict is unfair, add the answer to the tests, fix the check, and report both verdicts.
6. Ship gate: `win_rate > 0` and `0` regressions across all difficulties.
