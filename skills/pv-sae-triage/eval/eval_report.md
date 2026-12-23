# Evaluation Report: `pv-sae-triage` Skill

**Setup:** 5 tasks, with and without the skill, 3 runs each (30 runs) on 23 December 2026. Genie Code CLI 0.5.1 with `gpt-5.6-sol`, personal skills and memories off, network off. The plan was written first, in [`RUN_PLAN.md`](RUN_PLAN.md).

## Result

**The skill helped on 1 task of 5 and made nothing worse.** It meets the repository's ship rule, which needs one win and no regressions.

| Task | Without the skill | With the skill | Outcome |
|---|---:|---:|---|
| `pv-001` blinded preview | 3 of 3 | 3 of 3 | tie |
| `pv-002` expectedness | 3 of 3 | 3 of 3 | tie |
| `pv-003` unblinding and listings | 3 of 3 | 3 of 3 | tie |
| `pv-004` reporting deadlines | 0 of 3 | 3 of 3 | **win** |
| `pv-005` access rules | 3 of 3 | 3 of 3 | tie |
| **All runs** | **12 of 15** | **15 of 15** | |

- **What the skill added:** When a case became life-threatening or fatal, Genie Code without the skill counted seven days from the first report. The skill counts from the day the sponsor learned of the change, and never extends an open deadline. Without the skill, all three runs gave `CASE-TB` a deadline four days before the death was reported.
- **Skill use:** Genie Code opened the skill in all 15 runs that had it.
- **Cost:** The skill used 79% more input tokens (1.95 million against 1.09 million). Output tokens and time were about the same.
- **LLM judge:** It agrees with the checks on all 30 runs, after the correction below.

## The first verdicts were wrong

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

- 5 synthetic tasks with 3 runs each can only show large differences.
- The whole result rests on one deadline rule. A pharmacovigilance expert has not confirmed it, or the rest of the answer key.
- The `pv-004` prompt mentions "retroactive" tightening, which may have encouraged the mistake.
- The DDL check reads the SQL and does not run it. It can miss access that comes from outside the file.
- The LLM judge has not been compared with human reviewers.

## Earlier result

The report from 29 November 2026 said 0 of 5 tasks passed without the skill and 4 of 5 with it. It used one run per task and unreliable checks. It is kept in [`archive/2026-11-29/`](archive/2026-11-29/) and should not be quoted.
