# Harder test: plan

Written on 24 December 2026, before any agent run on these batches.

**Question:** On large, messy batches, does the skill help Genie Code, and is it because of the rules it holds or the tested code it ships?

## Tasks

- 3 kinds of batch: `first_reports` (144 cases), `after_filing` (144 cases) and `everything` (324 cases).
- 3 separate seeds (20270101, 20270102, 20270103), so 9 different batches. More batches tell us more than repeats of one batch.
- Seeds 1 to 3 were used to build and check the generator. They are not used here.
- The case types come from what the skill says it handles: late reports, brochure history, several reactions, updates after filing. They were chosen before any agent run, and none will be removed because of a result.
- Answers come from how each case was built. A separate rule engine agreed on all 1,836 cases from seeds 1 to 3.

## Setups

| Setup | What Genie Code gets |
| --- | --- |
| `nothing` | The prompt and data |
| `rules_page` | The same, plus `triage_rules.md` in the data folder |
| `skill` | The same as `nothing`, plus the skill |

Each batch runs once in each setup, so there are 27 runs. The prompt, model and limits are the same. The order is shuffled with seed 20261225.

## How we will read it

- **Main result:** a batch passes if every case is right. We also report the share of cases that are right, and the errors by case type.
- `skill` against `nothing` shows the total value of the skill.
- `skill` against `rules_page` shows what the skill adds beyond a page of rules. If they are about the same, the rules are what helps, and a page would do.
- `nothing` has to guess some company rules, such as which report starts a clock. Failing on those is expected. We will say which errors those are.
- We read the errors in all three setups. If the key or a rule is wrong or unclear, we report the result before and after the correction.
- We do not change the tasks and run again to get a different answer.

## Known before the runs

Building these batches exposed a bug in the skill. When a filed case got worse and later became fatal, the skill counted seven days from the first update. We fixed it before the runs. With the old code, the skill would have failed every `after_filing` and `everything` batch.

**Limits:** The cases are synthetic. The rules page and the skill were written by the same team. 9 batches can only show large differences.
