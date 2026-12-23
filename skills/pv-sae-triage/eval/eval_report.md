# Evaluation Report: `pv-sae-triage` Skill

**Status: no current result. The paired comparison has to be run again.**

The report from 29 November 2026 said 0 of 5 tasks passed without the skill and 4 of 5 with it. That comparison does not hold, because the checks were not reliable. The report, scores and recorded outputs are in [`archive/2026-11-29/`](archive/2026-11-29/).

## What was wrong

| Problem | Example |
|---|---|
| A correct baseline answer failed | On `pv-002`, the baseline classified all four cases correctly and the LLM judge passed it. Three checks failed it because it did not use the skill's own output fields and did not include a disclaimer the prompt never asked for. |
| Wrong answers passed | The checks accepted 10 of 14 planted wrong answers. For example, naming the wrong case still gave the right count. |
| The prompt left out requirements | `pv-005` was graded on a per-site filter that its prompt did not mention. |

## What changed

- Each prompt states the hand-in format and every rule it is graded on, for both arms.
- `checks.py` compares every case, date, listing and grant. It does not rely on totals or on wording.
- Problems with blinding are scored on their own.
- `tests/test_eval_checks.py` keeps the known right and wrong answers, so a later change cannot bring these problems back unnoticed.

## How well the new checks work

We tested the checks in batches. Each batch was new to the checks when it was first graded, and we fixed the checks afterwards.

| Answers | Wrong verdicts at first |
|---|---|
| Batch 2: 15 valid, 12 wrong | 8 of 27 (3 valid answers failed, 5 wrong ones passed) |
| Batch 3: 7 valid, 9 wrong | 3 of 16 (all wrong answers that passed) |

All of these answers are now tests, and all get the right verdict. The current version has not faced a new batch, so expect some mistakes to remain. The same author wrote the answers and the checks. An independent batch was started and not completed.

## Limits

- The cases are synthetic, and there are only 5 tasks.
- `pv-004` depends on a company policy that is now stated in its prompt. A pharmacovigilance expert has not reviewed the answer key.
- The DDL check reads the SQL and does not run it. It can miss access that comes from outside the file, such as group membership or existing grants.
- The LLM judge has not been compared with human reviewers.
