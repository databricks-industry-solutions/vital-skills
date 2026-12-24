# Triage rules

These rules decide which safety cases go to the FDA, and when.

## Combine the reports for each case

1. A case has one or more reports. `followup_num` gives their order. `aware_at` is when each one arrived. A lower number can arrive after a higher one.
2. The current investigator view is the one in the report with the highest `followup_num`. The current sponsor view is the one in the highest-numbered report that has a sponsor view.
3. A case is suspected if the current investigator view **or** the current sponsor view is related, possibly related, probably related, probable, certain, definitely related or reasonable possibility. The other values are unrelated, not related, unlikely and no reasonable possibility. Ignore upper and lower case, spaces, hyphens and underscores.
4. A case is serious if any report has any seriousness flag set to true. A flag that was once true stays true.

## Choose the brochure

5. Use the brochure version for the case's trial with the latest `effective_from` that is not after the `aware_at` of report 0. Retired versions count. Drafts never count.
6. If there is no such version, the status is `brochure_missing` and the case needs review.

## Decide if a reaction is unexpected

7. Judge each reaction (`meddra_pt`) by itself, across all reports that name it. It is unexpected if any of these is true:
   - the brochure version does not list it
   - its highest grade is above `max_expected_grade`
   - a report of this reaction says death or life-threatening, and `fatal_expected` is 0
8. A case qualifies only if one single reaction is serious, suspected and unexpected. Facts about one reaction do not count for another.

## Look up the treatment

9. Look up treatment only for cases that qualify. If the patient did not get the study drug, the status is `closed_not_study_drug` and the case needs review.

## Set the deadline for a case with no earlier submission

10. Go through the reports in order of arrival. The case starts to qualify with the first report that makes rules 3 to 8 true for the reports received so far. The brochure version does not change.
11. The deadline is 15 days after that report's `sponsor_determined_at`, or after its `aware_at` if there is no `sponsor_determined_at`.
12. If a report says death or life-threatening, there is also a deadline 7 days after the `aware_at` of the first report that says so. Use the earlier of the two.

## Handle a case with an earlier submission

13. If the last submission is still open (`pending` or `retry_pending`), keep its `due_at`. If a report says death or life-threatening, use the earlier of `due_at` and 7 days after the first such report arrived.
14. If the last submission was filed (`submitted`, `acknowledged` or `accepted`), look at the reports whose `followup_num` it does not cover.
    - If one of them has a higher grade than the filed report, or a seriousness flag the filed report did not have, a new report is due. Rule 11 applies to the first such report. Rule 12 applies if death or life-threatening is new.
    - If none of them does, no report is due and the case needs review.
    - If there are no new reports, nothing changes.
15. If a filed case no longer qualifies, the status is `reassess` and the case needs review. Never delete the filed report.

A case needs review only where these rules say so.
