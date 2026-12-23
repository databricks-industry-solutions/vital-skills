# Harder test: results

27 runs on 24 December 2026, following [PLAN.md](PLAN.md). 9 batches, 1,836 cases, each batch run once in each setup.

## Result

**Genie Code needs the company's rules. It does equally well with the skill or with one page of rules.**

| | Nothing | One page of rules | Skill |
| --- | ---: | ---: | ---: |
| Batches fully right, as planned | 0 of 9 | 9 of 9 | 7 of 9 |
| Cases right, as planned | 59% | 100% | 99% |
| Batches fully right, after correction | 0 of 9 | 9 of 9 | 9 of 9 |
| Input tokens | 3.75 million | 1.95 million | 1.50 million |
| Total time | 20 min | 12 min | 7 min |

- **The rules make the difference.** The skill passes where Genie Code alone fails, and so does the page.
- **The skill's code did not make the answers more accurate.** Genie Code wrote its own correct code from the page, all 9 times.
- **The skill was cheaper.** It used 23% fewer input tokens than the page and took 39% less time. On the first five tasks, it used 80% more tokens than nothing.

## The correction

All 16 skill errors were the same. In two batches, Genie Code marked placebo cases as needing review. The skill's own notes ask a person to check those cases, and the rules page says no review is needed. The two disagree, so we do not count that flag for placebo cases, in any setup. Since then, version 0.2.0 of the skill, the rules page and the case generator all say that these cases need review. The runs above used the earlier text, from commit `6df8452`. We did not run them again.

## Why Genie Code alone failed

Two thirds of its errors were only in `needs_review`, which is a company convention it could not know. If we ignore that flag completely, it still gets 0 of 9 batches fully right and 85% of cases.

The other errors we read were also mostly policy, for example:
- **Who decides if the drug is suspected.** Our rules accept the investigator or the sponsor. Genie Code often followed the sponsor. US rules put this decision with the sponsor, so its choice is reasonable.
- **What the latest report changes.** If a newer report says the drug is not suspected, our rules drop the case. Genie Code often still reported it.
- **When a follow-up clock starts.** Our rules use the date the sponsor made its decision. Genie Code used the date the report arrived.

So these runs do not show that Genie Code reasons badly. They show that it cannot guess company policy.

## A bug this test found

Before the runs, the batches exposed an error in the skill. If a filed case got worse and later became fatal, the skill counted seven days from the first update. We fixed it first. The old code would have failed all 6 `after_filing` and `everything` batches.

## Notes and limits

- The cases are synthetic, and the answer key follows our own rules. A drug safety expert has not reviewed them.
- The rules page was written from the skill's documents. It is a fair stand-in for the skill's knowledge, not an independent source.
- One run with nothing also opened a personal skill named `triage`. It is about sorting software issues and has nothing to do with drug safety. That batch failed like the other 8.
- The sign-in expired after 12 runs. We resumed as the plan allows. No finished run was repeated.
- Repeated or larger batches, weaker models and audit records were not tested.
