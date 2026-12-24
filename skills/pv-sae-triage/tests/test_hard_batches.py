"""Run the skill's own code on generated batches whose answers are known from how each case was built."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_DIR / "scripts"))

from run_pv_triage import run_pv_triage

STATUS = {
    "not_susar": "not_reportable",
    "manual_review_missing_ib": "brochure_missing",
    "closed_non_investigational": "closed_not_study_drug",
    "susar_pending_submission": "report_due",
    "susar_retry_pending": "report_due",
    "susar_submitted": "already_reported",
    "reassessment_review_required": "reassess",
}


@pytest.fixture(scope="module")
def batches(tmp_path_factory):
    out = tmp_path_factory.mktemp("hard")
    script = SKILL_DIR / "eval" / "hard" / "make_cases.py"
    subprocess.run([sys.executable, str(script), "--seed", "1", "--out", str(out)], check=True)
    return out


@pytest.mark.parametrize("batch", ["first_reports", "after_filing", "everything"])
def test_skill_matches_known_answers(batches, batch):
    data = {p.stem: json.loads(p.read_text()) for p in (batches / "data" / batch).glob("*.json")}
    key = json.loads((batches / "key" / f"{batch}.json").read_text())
    result = run_pv_triage(
        reports=data["reports"],
        ib_versions=data["ib_versions"],
        rsi_terms=data["rsi_terms"],
        iwrs_assignments=data["iwrs"],
        existing_state=data.get("existing_state"),
    )
    wrong = []
    for case in result["pv_cases"]:
        want = key[case["case_uid"]]
        waiting = [s for s in case["submissions"] if s["status"] in ("pending", "retry_pending")]
        due = waiting[-1]["due_at"] if waiting else None
        same_due = due == want["due_at"] or (
            due and want["due_at"] and datetime.fromisoformat(due) == datetime.fromisoformat(want["due_at"])
        )
        got = (STATUS[case["pv_status"]], case["manual_review_required"])
        if got != (want["status"], want["needs_review"]) or not same_due:
            wrong.append((case["case_uid"], want["kind"], got, due, want))
    assert len(result["pv_cases"]) == len(key)
    assert not wrong, wrong[:3]
