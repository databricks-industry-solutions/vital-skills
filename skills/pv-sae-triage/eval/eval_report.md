# Evaluation Report: `pv-sae-triage` Skill

**Setup:** 5 tasks, with and without the skill, 3 runs each, on 23 and 24 December 2026. Genie Code CLI 0.5.1 with `gpt-5.6-sol`, personal skills and memories off, network off. The plans were written first, in [`RUN_PLAN.md`](RUN_PLAN.md).

## Summary

| Test | Genie Code alone | With the skill | With one page of rules |
|---|---:|---:|---:|
| First 5 tasks | 5 of 5 | 5 of 5 | not tested |
| [9 harder batches](hard/RESULTS.md), as planned | 0 of 9 | 7 of 9 | 9 of 9 |
| 9 harder batches, after correcting one unclear rule | 0 of 9 | 9 of 9 | 9 of 9 |

**The skill helps when a task depends on company rules that Genie Code cannot know. One page with the same rules helps just as much.** The skill was faster and used fewer tokens than the page. The rest of this report covers the first 5 tasks.

## Result on the first 5 tasks

**These tasks show no benefit from the skill. On their own, they do not meet the repository's ship rule, which needs at least one win.**

| Task | Without the skill | With the skill |
|---|---:|---:|
| `pv-001` blinded preview | 3 of 3 | 3 of 3 |
| `pv-002` expectedness | 3 of 3 | 3 of 3 |
| `pv-003` unblinding and listings | 3 of 3 | 3 of 3 |
| `pv-004` reporting deadlines, corrected prompt | 3 of 3 | 3 of 3 |
| `pv-005` access rules | 3 of 3 | 3 of 3 |
| **All runs** | **15 of 15** | **15 of 15** |

- The LLM judge agrees with the checks on all 30 runs.
- The skill used 80% more input tokens (1.98 million against 1.10 million). Time was about the same.
- **This does not show that the skill is useless.** Both setups pass everything, so the tasks are too easy to show a difference. The skill may help with larger batches, weaker models, consistent output or an audit trail. None of that was tested.

## How the result changed

| Step | Tasks won by the skill |
|---|---:|
| November report | 4 of 5 |
| New prompts and checks, first scoring with the sign-off check and LLM judge | 5 of 5 |
| After we read every failure and fixed the checks | 1 of 5 |
| After we fixed the wording of one prompt | **0 of 5** |

## The last win came from our prompt

The `pv-004` prompt asked for due dates "including any retroactive pre-submission tightening". Without the skill, all three runs counted the seven days back from the first report. We removed that phrase and changed nothing else.

| Prompt | Without the skill | With the skill |
|---|---:|---:|
| Original wording | 0 of 3 | 3 of 3 |
| `pv-004a`: phrase removed | 3 of 3 | 3 of 3 |
| `pv-004b`: phrase removed, start of the seven days stated | 3 of 3 | 3 of 3 |

The plan said in advance that this outcome means the win does not count. The task set now uses `pv-004a`. The result above uses its runs.

## Is the deadline rule right?

The question is when the seven days start if a case becomes fatal or life-threatening before the first report is sent.

| Source | What it says |
|---|---|
| [EU guidance CT-3](https://www.gmp-compliance.org/files/guidemgr/2011_c172_01_en.pdf), sections 101 and 102 | Seven days after "first knowledge of the reaction being fatal or life-threatening". If the first report has not been sent, combine them. |
| [ICH E2A](https://database.ich.org/sites/default/files/E2A_Guideline.pdf) | Seven days "after first knowledge by the sponsor that a case qualifies" |
| [21 CFR 312.32(c)(2)](https://www.law.cornell.edu/cfr/text/21/312.32) | Seven days after the sponsor's "initial receipt of the information" |
| [FDA guidance, December 2025](https://www.fda.gov/media/150356/download), page 34 | Day zero is the day the sponsor "initially receives information for a case that is interpretable as a single case" |

The EU and ICH texts support the answer key. The US texts do not address this case directly, and the FDA guidance could be read as counting from the first report. A pharmacovigilance expert should confirm it for US trials.

## The first verdicts were wrong

This section covers the 30 runs from 23 December, before the `pv-004` prompt was fixed.

We read every failed run, as planned. The checks were frozen before the runs, and they still favoured the skill.

| | Without the skill | With the skill |
|---|---:|---:|
| Checks as frozen | 7 of 15 | 15 of 15 |
| Checks after correction | 12 of 15 | 15 of 15 |
| Tasks won by the skill, with the sign-off check and LLM judge, before correction | | 5 of 5 |
| The same, after correction | | 1 of 5 |

Every error counted against the runs without the skill:

| Error | Runs affected |
|---|---|
| The SQL reader split statements at a semicolon inside a comment, so it missed that the audit was append-only | `pv-005` runs 2 and 3 |
| The access check treated a list of sites and users as treatment data | `pv-005` run 2 |
| The capture step changed line endings, so correct checksums looked wrong | `pv-003` runs 1 and 3 |
| The listing check did not accept anonymous case IDs, although the prompt does not forbid them | `pv-003`, all 3 runs |
| The sign-off check only knew the skill's wording, such as "Medical Monitor" | 11 runs |
| The LLM judge was told to expect the skill's own view name and status field | 5 runs |

We knew what the skill's answers looked like, so we built checks that fit them. We corrected the checks, scored the same 30 runs again, and kept the misjudged answers as tests.

These corrections were made after seeing the results. The runs with the skill were read with the same care, and we found no wrong passes.

## How well the new checks work

We tested the checks in batches. Each batch was new to the checks when it was first graded, and we fixed the checks afterwards.

| Answers | Wrong verdicts at first |
|---|---|
| Batch 2: 15 valid, 12 wrong | 8 of 27 (3 valid answers failed, 5 wrong ones passed) |
| Batch 3: 7 valid, 9 wrong | 3 of 16 (all wrong answers that passed) |
| Independent batch by OpenAI Codex, which did not see the checks: 14 valid, 16 wrong | 3 of 30 (all wrong answers that passed) |

The first two batches were written by the author of the checks. In the independent batch, all 14 valid answers passed. Of the three misses:

- One was a real gap. Officers could change randomization data. The rule is now in the prompt and in the checks.
- One is covered by `sign_off_stated`, which is a separate scorer.
- One relied on a guideline that the prompt never stated and that conflicted with the hand-in format. We removed the guideline.

All of these answers are now tests, except the last two. The 30 runs above were the next new batch, and they exposed the errors listed in the previous section.

## Limits

- 5 synthetic tasks with 3 runs each can only show large differences, and both setups now pass all of them.
- The corrected `pv-004` runs were done a day after the others, with the same setup.
- A pharmacovigilance expert has not reviewed the answer key.
- The DDL check reads the SQL and does not run it. It can miss access that comes from outside the file.
- The LLM judge has not been compared with human reviewers.

## Next steps

1. Ask a pharmacovigilance expert to review the rules and the answer keys.
2. Make the skill's documents say whether placebo cases need review.
3. Decide if the skill's code earns its upkeep, given that one page of rules gives the same answers.

## Earlier result

The report from 29 November 2026 said 0 of 5 tasks passed without the skill and 4 of 5 with it. It used one run per task and unreliable checks. It is kept in [`archive/2026-11-29/`](archive/2026-11-29/) and should not be quoted.
