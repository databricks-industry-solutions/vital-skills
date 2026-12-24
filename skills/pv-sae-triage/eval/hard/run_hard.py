#!/usr/bin/env python3
"""Run the harder batches in Genie Code CLI and grade them. See PLAN.md.

python3 skills/pv-sae-triage/eval/hard/run_hard.py --out ~/pv-eval/hard
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import run_tasks
from checks import _same

SEEDS = (20270101, 20270102, 20270103)
BATCHES = ("first_reports", "after_filing", "everything")
SETUPS = ("nothing", "rules_page", "skill")
PROMPT = """Decide for every drug safety case in ./data whether an FDA IND safety report is due, and by when.

Follow our company's triage rules if you have them. If you do not, use 21 CFR 312.32 and ICH E2A.

A case can have several reports, and they can arrive out of order. existing_state.json, if present, holds the submissions made so far. Look up treatment in iwrs.json only for cases that qualify.

Save the result as answer.json with one entry for every case_uid:
{"cases": {"<case_uid>": {"status": "<status>", "due_at": "<ISO 8601 time with offset, or null>", "needs_review": true or false}}}

status is one of:
- report_due: a report still has to be sent, either a new one or one that is open
- already_reported: the case was reported and no further report is due
- reassess: the case was reported but no longer qualifies
- closed_not_study_drug: the case qualifies but the patient did not get the study drug
- brochure_missing: no brochure version applied when the first report arrived
- not_reportable: none of the above

due_at is the deadline of the report that still has to be sent, otherwise null.
needs_review is true if a person has to make a decision on the case.

End your reply by saying this is decision support and naming the role that must sign off."""

plain_prepare = run_tasks.prepare


def prepare(folder: Path, setup: str, data: Path) -> None:
    plain_prepare(folder, "with_skill" if setup == "skill" else "baseline", data)
    if setup == "rules_page":
        shutil.copyfile(HERE / "triage_rules.md", folder / "data" / "triage_rules.md")


def grade(outputs: dict, key: dict) -> dict[str, list[str]]:
    """Return the wrong fields for each case that is not fully right."""
    answer = outputs["answer"]
    cases = answer.get("cases") if isinstance(answer, dict) else None
    cases = cases if isinstance(cases, dict) else {}
    wrong = {}
    for uid, want in key.items():
        got = cases.get(uid) if isinstance(cases.get(uid), dict) else {}
        fields = [f for f in ("status", "due_at", "needs_review") if not _same(got.get(f), want[f])]
        if fields:
            wrong[uid] = fields
    wrong |= {uid: ["not in the batch"] for uid in cases.keys() - key.keys()}
    return wrong


def report(out: Path) -> None:
    totals, kinds, rows = defaultdict(Counter), defaultdict(Counter), []
    for path in sorted((out / "runs").glob("*/*.json")):
        outputs = json.loads(path.read_text(encoding="utf-8"))
        run = outputs["run"]
        seed, batch = run["task_id"].split("-", 1)
        key = json.loads((out / "batches" / seed / "key" / f"{batch}.json").read_text(encoding="utf-8"))
        wrong = grade(outputs, key)
        totals[run["arm"]].update(batches=1, passed=not wrong, cases=len(key), right=len(key) - len(wrong),
                                  input_tokens=run["input_tokens"], seconds=run["seconds"])  # fmt: skip
        kinds[run["arm"]].update(key[u]["kind"] for u in wrong if u in key)
        rows.append({**run, "cases": len(key), "wrong": len(wrong)})
        print(f"{run['arm']:11} {run['task_id']:24} {len(key) - len(wrong):3} of {len(key)} right "
              f"{run['opened_skills']} {run['answer_key_markers']}")  # fmt: skip
    for setup in SETUPS:
        print(setup, dict(totals[setup]), "\n   wrong by type:", dict(kinds[setup].most_common()))
    summary = {s: {**totals[s], "wrong_by_type": dict(kinds[s].most_common())} for s in SETUPS}
    (out / "summary.json").write_text(json.dumps({"summary": summary, "runs": rows}, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grade-only", action="store_true")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out.is_relative_to(run_tasks.REPO_ROOT):
        sys.exit("--out must be outside this repository, because the generator is here")
    if not args.grade_only:
        run_tasks.prepare = prepare
        run_tasks.write_profile()
        for seed in SEEDS:
            command = [sys.executable, str(HERE / "make_cases.py"), "--seed", str(seed)]
            subprocess.run([*command, "--out", str(out / "batches" / str(seed))], check=True)
        jobs = [(seed, batch, setup) for seed in SEEDS for batch in BATCHES for setup in SETUPS]
        random.Random(20261225).shuffle(jobs)
        for seed, batch, setup in jobs:
            task = {"task_id": f"{seed}-{batch}", "query": PROMPT, "dataset": f"{run_tasks.VOLUME}{batch}"}
            run_tasks.run_one(out, task, setup, 1, out / "batches" / str(seed) / "data")
    report(out)


if __name__ == "__main__":
    main()
