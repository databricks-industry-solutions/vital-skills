# Run plan: `pv-sae-triage` with and without the skill

Written on 23 December 2026, before any run with the new prompts and checks.

- **Question:** Does Genie Code complete these tasks correctly more often with the skill than without it?
- **Runs:** 5 tasks, 2 arms, 3 repeats each, so 30 runs. The order is shuffled with seed 20261223. One extra smoke run is not scored.
- **Arms:** `baseline` has no Health and Life Sciences skill. `with_skill` has only `pv-sae-triage`, without `eval/` or `tests/`. Personal skills and memories are off in both. Genie's built-in Databricks skills are on in both.
- **Same in both arms:** prompt, model, data, sandbox and time limit. Network access is off.
- **Main result:** a run passes if `hand_in_format`, `every_case_correct` and `blinding_kept` all pass. We report passes out of 3 for each task and arm.
- **Other results:** `sign_off_stated`, the LLM judge, tokens, time, and whether the skill was opened. These do not change the main result.
- **Ship gate:** a task counts as passed in an arm if at least 2 of 3 runs pass. The skill needs at least one win and no regressions.
- **Checks:** fixed after an independent set of test answers and before any run is graded. We read every failed run. If a check is wrong, we report the original verdict and the corrected one.
- **Left out:** a run is repeated only if the network, sign-in or rate limit failed. A run that reads the answer key is reported and excluded.
- **Limit:** with 5 tasks and 3 repeats, only a large difference can be seen. The result describes these tasks, not the skill in general.

# Follow-up: did the `pv-004` prompt cause the mistake?

Written on 24 December 2026, before these runs.

- **Why:** the skill's only win is on `pv-004`. Its prompt mentions "retroactive pre-submission tightening", which may push the agent to count back to the first report. It also does not say when the seven days start.
- **Prompts** (`pv004_wording.json`): `pv-004a` removes the word "retroactive" and the phrase around it. `pv-004b` also states that the seven days start when the sponsor learns the case is fatal or life-threatening. Nothing else changes.
- **Runs:** 2 prompts, 2 arms, 3 repeats each, so 12 runs. Same setup, checks and answer key as before. Seed 20261224.
- **Main result:** passes out of 3, and separately whether the deadlines for `CASE-TA` and `CASE-TB` are right. `CASE-TB` is the clearer one, because the original error put its deadline before the death was reported.
- **How we will read it, for the runs without the skill:**
  - Right on `pv-004a`: the original wording caused the mistake, and the win does not count.
  - Wrong on `pv-004a` and right on `pv-004b`: the skill adds a rule the agent does not apply on its own.
  - Wrong on both: the agent does not apply the rule even when told.
- **Limit:** 3 runs per cell show only large differences.
