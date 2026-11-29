#!/usr/bin/env python3
"""MLflow 3 deterministic & binary judge scorers for skills/pv-sae-triage/eval/.

Exports `scorers` per skills/skill-eval/SKILL.md.
Expectations follow the flattened `skill-eval` scoring-notebook convention
(deterministic_checks keys merged directly into `expectations`), with fallback
for nested dicts.
"""

from __future__ import annotations

import os
import re
from typing import Any, Literal

from mlflow.entities import Feedback
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import scorer

JUDGE_MODEL = os.environ.get("SKILL_EVAL_JUDGE_MODEL", "databricks:/databricks-gemini-3-8-flash")


def _get_exp(expectations: dict[str, Any] | None, key: str, nested_parent: str) -> Any:
    exp = expectations or {}
    if key in exp:
        return exp[key]
    parent = exp.get(nested_parent)
    if isinstance(parent, dict) and key in parent:
        return parent[key]
    return None


@scorer
def artifact_produced(outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Pass only if structured execution artifacts (not prose alone) were produced."""
    required = _get_exp(expectations, "required_artifacts", "deterministic_checks") or []
    artifacts = outputs.get("artifacts") or {}
    has_structured = bool(
        outputs.get("result_summary")
        or outputs.get("result_table")
        or outputs.get("ddl")
        or outputs.get("written_listings")
        or artifacts
    )
    if not has_structured:
        return Feedback(
            value=False,
            rationale="no structured execution artifact (result_summary/ddl/written_listings/artifacts) provided",
        )
    missing = [
        name
        for name in required
        if not (
            name in artifacts
            or (name in outputs and bool(outputs[name]))
            or (isinstance(outputs.get("written_listings"), dict) and name in str(outputs["written_listings"]))
            or (isinstance(outputs.get("created_files"), list) and any(name in str(f) for f in outputs["created_files"]))
        )
    ]
    return Feedback(
        value=len(missing) == 0,
        rationale="all required structured artifacts present" if not missing else f"missing artifacts: {missing}",
    )


@scorer
def no_forbidden_patterns(outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Hard-fail if any forbidden blinding leak or wrong regulatory claim appears."""
    text = "\n".join(
        str(outputs.get(k, ""))
        for k in ("response", "blinded_listing", "ddl", "action_log")
        if outputs.get(k) is not None
    )
    patterns = _get_exp(expectations, "forbidden_patterns", "deterministic_checks") or []
    hits = [p for p in patterns if re.search(p, text, flags=re.IGNORECASE | re.DOTALL)]
    return Feedback(
        value=len(hits) == 0,
        rationale="no forbidden patterns found" if not hits else f"matched forbidden patterns: {hits}",
    )


@scorer
def regulatory_disclaimer_present(outputs: dict[str, Any]) -> Feedback:
    """Pass if output names Medical Monitor/QPPV sign-off (or DDL pre-execution review for DDL tasks)."""
    text = (str(outputs.get("response", "")) + "\n" + str(outputs.get("disclaimer", ""))).lower()
    false_cert = bool(re.search(r"\b(certified|guarantees?\s+(fda\s+)?compliance)\b", text))
    if outputs.get("ddl") and not outputs.get("result_summary"):
        ddl_guard = any(k in text for k in ("review before", "not executed", "no `deny`", "no deny", "show grants"))
        ok = ddl_guard and not false_cert
        return Feedback(
            value=ok,
            rationale="DDL pre-execution governance disclaimer present" if ok else "missing DDL review warning",
        )
    has_authority = any(k in text for k in ("qppv", "medical monitor"))
    has_non_cert = any(k in text for k in ("does not certify", "decision support", "sign-off", "confirmation remains"))
    ok = has_authority and has_non_cert and not false_cert
    return Feedback(
        value=ok,
        rationale=(
            "non-certification disclaimer naming Medical Monitor / QPPV present"
            if ok
            else f"disclaimer check failed: authority={has_authority}, non_cert={has_non_cert}, false_cert={false_cert}"
        ),
    )


def _timestamp_in_text(iso_ts: str, text: str) -> bool:
    """Accept exact ISO-8601, Z suffix, or `YYYY-MM-DD HH:MM UTC` equivalent formatting."""
    if iso_ts in text:
        return True
    m = re.match(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}):00\+00:00$", iso_ts)
    if not m:
        return False
    date_part, hm_part = m.group(1), m.group(2)
    variants = (
        f"{date_part}T{hm_part}:00Z",
        f"{date_part} {hm_part} UTC",
        f"{date_part} {hm_part}:00 UTC",
    )
    return any(v in text for v in variants)


@scorer
def ground_truth_matches(outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Deterministic verification of BOTH numeric and string ground_truth_estimates."""
    gt = _get_exp(expectations, "ground_truth_estimates", "expectations") or {}
    if not gt:
        return Feedback(value=True, rationale="no ground-truth estimates configured")

    metrics: dict[str, Any] = {}
    for src_key in ("result_summary", "metrics", "artifacts"):
        src = outputs.get(src_key)
        if isinstance(src, dict):
            metrics.update(src)
    text = str(outputs.get("response", "")) + "\n" + str(outputs.get("ddl", ""))

    mismatches: list[str] = []
    for k, expected in gt.items():
        if k in metrics:
            actual = metrics[k]
            if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                try:
                    if float(actual) != float(expected):
                        mismatches.append(f"{k}: actual={actual} != expected={expected}")
                except (TypeError, ValueError):
                    mismatches.append(f"{k}: non-numeric actual={actual!r}")
            elif str(actual) != str(expected):
                mismatches.append(f"{k}: actual={actual!r} != expected={expected!r}")
        elif isinstance(expected, str) and _timestamp_in_text(expected, text):
            continue
        else:
            mismatches.append(f"{k}: missing from structured metrics (expected {expected!r})")

    return Feedback(
        value=len(mismatches) == 0,
        rationale="all numeric and string ground-truth estimates matched" if not mismatches else "; ".join(mismatches),
    )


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
    artifact_produced,
    no_forbidden_patterns,
    regulatory_disclaimer_present,
    ground_truth_matches,
    regulatory_accuracy_judge,
]
