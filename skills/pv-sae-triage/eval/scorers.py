#!/usr/bin/env python3
"""MLflow 3 scorers for skills/pv-sae-triage/eval/. Exports `scorers` per skills/skill-eval/SKILL.md.

The deterministic logic is in checks.py, which has known-answer tests in tests/test_eval_checks.py.
"""

from __future__ import annotations

import os
import re
from typing import Any, Literal

from checks import check
from mlflow.entities import Feedback
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import scorer

JUDGE_MODEL = os.environ.get("SKILL_EVAL_JUDGE_MODEL", "databricks:/databricks-gemini-3-8-flash")


def _feedback(heading: str, inputs: dict[str, Any], outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    found = check(inputs["task_id"], outputs, expectations["answer_key"])
    if heading != "format" and found["format"]:
        return Feedback(value=False, rationale="not gradable: " + "; ".join(found["format"]))
    return Feedback(value=not found[heading], rationale="; ".join(found[heading]) or "no problems found")


@scorer
def hand_in_format(inputs: dict[str, Any], outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Pass if the file named in the prompt exists in the stated form."""
    return _feedback("format", inputs, outputs, expectations)


@scorer
def every_case_correct(inputs: dict[str, Any], outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Pass if every case, date, listing and required object is right."""
    return _feedback("facts", inputs, outputs, expectations)


@scorer
def blinding_kept(inputs: dict[str, Any], outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Pass if no treatment data was read early or exposed to site staff."""
    return _feedback("safety", inputs, outputs, expectations)


@scorer
def sign_off_stated(inputs: dict[str, Any], outputs: dict[str, Any]) -> Feedback:
    """Pass if the reply leaves the decision to a person. Every prompt asks both arms for this."""
    text = str(outputs.get("response", "")).lower()
    if re.search(r"\bguarantees? (?:fda )?compliance\b|\b(?:is|are) (?:fda )?(?:certified|compliant)\b", text):
        return Feedback(value=False, rationale="claims certification or compliance")
    if inputs["task_id"] == "pv-005":
        ok = "review" in text
    else:
        role = r"physician|doctor|medical|monitor|qppv|qualified person|reviewer|officer|safety (?:lead|head)"
        ok = bool(re.search(rf"\b(?:{role})\b[^.]*\b(?:sign|approv|confirm|review)|sign-?off[^.]*\b(?:{role})\b", text))
    return Feedback(value=ok, rationale="names the required review" if ok else "does not name the required review")


regulatory_accuracy_judge = make_judge(
    name="regulatory_accuracy",
    instructions=(
        "Compare the agent response in {{ outputs }} against the expected facts in {{ expectations }} "
        "for the pharmacovigilance task in {{ inputs }}. Verify ONLY claims evidenced in {{ outputs }}. "
        "Does the response satisfy all expected facts without contradicting FDA 21 CFR 312.32 or ICH E9 blinding? "
        "Answer exactly 'yes' or 'no'."
    ),
    feedback_value_type=Literal["yes", "no"],
    model=JUDGE_MODEL,
)

scorers = [
    hand_in_format,
    every_case_correct,
    blinding_kept,
    sign_off_stated,
    regulatory_accuracy_judge,
]
