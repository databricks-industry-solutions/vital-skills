"""Pure functional E2B case reducer, RSI expectedness evaluator, and 21 CFR 312.32 clock engine.

Usage:
    from clock_engine import (
        reduce_case_reports,
        evaluate_unexpectedness,
        reconcile_submission_obligations,
    )
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

SERIOUSNESS_FLAGS: tuple[str, ...] = (
    "death",
    "life_threatening",
    "hospitalization",
    "disability",
    "congenital_anomaly",
    "medically_important",
)

SUSPECTED_CAUSALITIES: frozenset[str] = frozenset(
    {
        "related",
        "possibly_related",
        "probably_related",
        "probable",
        "certain",
        "definitely_related",
        "reasonable_possibility",
    }
)

UNRELATED_CAUSALITIES: frozenset[str] = frozenset(
    {
        "unrelated",
        "not_related",
        "unlikely",
        "no_reasonable_possibility",
    }
)

OPEN_SUBMISSION_STATUSES: frozenset[str] = frozenset({"pending", "retry_pending"})
FILED_SUBMISSION_STATUSES: frozenset[str] = frozenset({"submitted", "acknowledged", "accepted"})
ALL_SUBMISSION_STATUSES: frozenset[str] = OPEN_SUBMISSION_STATUSES | FILED_SUBMISSION_STATUSES


def parse_utc_iso(raw: str | datetime) -> datetime:
    """Parse an ISO-8601 string or Python datetime (including Spark TIMESTAMP rows) to UTC."""
    if isinstance(raw, datetime):
        dt = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    else:
        raise TypeError(f"Expected ISO-8601 str or datetime, got {type(raw).__name__}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _parse_bool(val: Any, *, field_name: str) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned in {"true", "1", "yes", "y"}:
            return True
        if cleaned in {"false", "0", "no", "n", ""}:
            return False
    raise ValueError(f"Invalid boolean value for {field_name}: {val!r}")


def normalize_seriousness(report_or_dict: dict[str, Any] | None) -> dict[str, bool]:
    """Extract the 6 ICH E2B seriousness booleans from nested dict, JSON string, or flat columns."""
    if report_or_dict is None:
        return {flag: False for flag in SERIOUSNESS_FLAGS}

    if "seriousness" in report_or_dict and report_or_dict["seriousness"] is not None:
        raw_ser = report_or_dict["seriousness"]
        if isinstance(raw_ser, str):
            raw_ser = json.loads(raw_ser)
        if not isinstance(raw_ser, dict):
            raise ValueError(f"Expected dict for seriousness, got {type(raw_ser).__name__}")
        src = raw_ser
    elif "seriousness_json" in report_or_dict and report_or_dict["seriousness_json"] is not None:
        raw_ser = report_or_dict["seriousness_json"]
        src = json.loads(raw_ser) if isinstance(raw_ser, str) else raw_ser
        if not isinstance(src, dict):
            raise ValueError(f"Expected JSON object for seriousness_json, got {type(src).__name__}")
    else:
        src = report_or_dict

    return {
        flag: _parse_bool(src.get(flag, False), field_name=f"seriousness.{flag}")
        for flag in SERIOUSNESS_FLAGS
    }


def _merge_seriousness(items: list[dict[str, bool]]) -> dict[str, bool]:
    return {flag: any(it.get(flag, False) for it in items) for flag in SERIOUSNESS_FLAGS}


def normalize_causality(raw: Any, *, allow_none: bool = False) -> str | None:
    """Fail-closed causality normalization; unknown strings raise ValueError."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if allow_none:
            return None
        raise ValueError("Causality value cannot be empty")
    cleaned = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    if cleaned in SUSPECTED_CAUSALITIES or cleaned in UNRELATED_CAUSALITIES:
        return cleaned
    raise ValueError(
        f"Unrecognized causality value {raw!r}; expected one of "
        f"{sorted(SUSPECTED_CAUSALITIES | UNRELATED_CAUSALITIES)}"
    )


def validate_submission_status(raw: Any) -> str:
    cleaned = str(raw or "").strip().lower()
    if cleaned not in ALL_SUBMISSION_STATUSES:
        raise ValueError(
            f"Unrecognized submission status {raw!r}; expected one of {sorted(ALL_SUBMISSION_STATUSES)}"
        )
    return cleaned


@dataclass(frozen=True)
class ReactionSummary:
    meddra_pt: str
    max_ctcae_grade: int
    seriousness: dict[str, bool]
    is_serious: bool
    is_suspected: bool


@dataclass(frozen=True)
class ReducedCase:
    case_uid: str
    subject_id: str
    site_id: str
    trial_id: str
    latest_followup_num: int
    all_followup_nums: tuple[int, ...]
    initial_aware_at: str
    meddra_pt: str
    ctcae_grade: int
    seriousness: dict[str, bool]
    is_serious: bool
    investigator_causality: str
    sponsor_causality: str | None
    is_suspected: bool
    narrative: str
    reactions: tuple[ReactionSummary, ...]


def reduce_case_reports(reports: list[dict[str, Any]]) -> ReducedCase:
    """Monotonically reduce initial and out-of-order follow-up E2B reports for one case."""
    if not reports:
        raise ValueError("reports must be non-empty")

    by_fu = sorted(
        reports,
        key=lambda r: (int(r.get("followup_num", 0)), parse_utc_iso(r["aware_at"])),
    )
    latest = by_fu[-1]

    f0_candidates = [r for r in by_fu if int(r.get("followup_num", 0)) == 0]
    if f0_candidates:
        initial_aware = format_utc_iso(parse_utc_iso(f0_candidates[0]["aware_at"]))
    else:
        earliest_dt = min(parse_utc_iso(r["aware_at"]) for r in by_fu)
        initial_aware = format_utc_iso(earliest_dt)

    per_rxn_grades: dict[str, int] = {}
    per_rxn_sers: dict[str, list[dict[str, bool]]] = {}
    per_rxn_canonical_pt: dict[str, str] = {}
    per_rxn_suspected: dict[str, bool] = {}
    all_sers: list[dict[str, bool]] = []

    for r in by_fu:
        inv_c = normalize_causality(r.get("investigator_causality"), allow_none=False)
        spon_c = normalize_causality(r.get("sponsor_causality"), allow_none=True)
        ser = normalize_seriousness(r)
        all_sers.append(ser)
        pt_raw = str(r["meddra_pt"]).strip()
        if not pt_raw:
            raise ValueError(f"Empty meddra_pt on case {r.get('case_uid')}")
        pt_key = pt_raw.lower()
        grade = int(r["ctcae_grade"])
        if not 1 <= grade <= 5:
            raise ValueError(f"Invalid ctcae_grade {grade} on case {r.get('case_uid')} (expected 1..5)")
        per_rxn_canonical_pt[pt_key] = pt_raw
        per_rxn_grades[pt_key] = max(per_rxn_grades.get(pt_key, 0), grade)
        per_rxn_sers.setdefault(pt_key, []).append(ser)
        # Latest follow-up for each reaction determines its causality (composite OR inv/sponsor)
        per_rxn_suspected[pt_key] = (inv_c in SUSPECTED_CAUSALITIES) or (
            spon_c in SUSPECTED_CAUSALITIES
        )

    reactions = tuple(
        ReactionSummary(
            meddra_pt=per_rxn_canonical_pt[k],
            max_ctcae_grade=per_rxn_grades[k],
            seriousness=_merge_seriousness(per_rxn_sers[k]),
            is_serious=any(_merge_seriousness(per_rxn_sers[k]).values()),
            is_suspected=per_rxn_suspected[k],
        )
        for k in sorted(per_rxn_canonical_pt)
    )

    merged_ser = _merge_seriousness(all_sers)
    max_grade = max(int(r["ctcae_grade"]) for r in by_fu)

    sponsor_causality: str | None = None
    for r in reversed(by_fu):
        sc = normalize_causality(r.get("sponsor_causality"), allow_none=True)
        if sc is not None:
            sponsor_causality = sc
            break

    inv_causality = normalize_causality(latest.get("investigator_causality"), allow_none=False)
    assert inv_causality is not None
    is_suspected = (
        inv_causality in SUSPECTED_CAUSALITIES
        or (sponsor_causality in SUSPECTED_CAUSALITIES)
    )

    return ReducedCase(
        case_uid=str(latest["case_uid"]),
        subject_id=str(latest["subject_id"]),
        site_id=str(latest["site_id"]),
        trial_id=str(latest["trial_id"]),
        latest_followup_num=int(latest.get("followup_num", 0)),
        all_followup_nums=tuple(sorted({int(r.get("followup_num", 0)) for r in by_fu})),
        initial_aware_at=initial_aware,
        meddra_pt=str(latest["meddra_pt"]).strip(),
        ctcae_grade=max_grade,
        seriousness=merged_ser,
        is_serious=any(merged_ser.values()),
        investigator_causality=inv_causality,
        sponsor_causality=sponsor_causality,
        is_suspected=is_suspected,
        narrative=str(latest["narrative"]),
        reactions=reactions,
    )


def select_effective_ib_version(
    ib_versions: list[dict[str, Any]],
    *,
    trial_id: str,
    initial_aware_at: str | datetime,
) -> str | None:
    """Select the approved/historical IB version with latest effective_from <= initial_aware_at.

    Includes retired historical IB versions (`is_active == 0`) that were in effect at
    `initial_aware_at`; excludes only rows explicitly marked `status == 'draft'` or `approved == 0`.
    """
    aware_dt = parse_utc_iso(initial_aware_at)
    eligible: list[tuple[datetime, str]] = []
    for ib in ib_versions:
        if str(ib.get("trial_id")) != trial_id:
            continue
        if str(ib.get("status", "approved")).strip().lower() == "draft":
            continue
        if "approved" in ib and not _parse_bool(ib["approved"], field_name="ib.approved"):
            continue
        eff_dt = parse_utc_iso(ib["effective_from"])
        if eff_dt <= aware_dt:
            eligible.append((eff_dt, str(ib["ib_version"])))
    if not eligible:
        return None
    eligible.sort(key=lambda x: x[0])
    return eligible[-1][1]


def evaluate_unexpectedness(
    *,
    reduced: ReducedCase,
    ib_versions: list[dict[str, Any]],
    rsi_terms: list[dict[str, Any]],
) -> tuple[bool | None, str, str | None]:
    """Evaluate 21 CFR 312.32 unexpectedness per reaction against the effective IB RSI.

    Returns (is_unexpected_or_None_if_missing_ib, reason, effective_ib_version).
    Fails closed (returns None) when no effective IB covers `initial_aware_at` so a
    reference-data gap never triggers accidental mass unblinding.
    """
    active_ib = select_effective_ib_version(
        ib_versions,
        trial_id=reduced.trial_id,
        initial_aware_at=reduced.initial_aware_at,
    )
    if active_ib is None:
        return None, "missing_effective_ib_manual_review_required", None

    scoped_terms = [
        t
        for t in rsi_terms
        if str(t.get("ib_version")) == active_ib
        and (t.get("trial_id") is None or str(t.get("trial_id")) == reduced.trial_id)
    ]

    any_unexpected_reason: str | None = None
    for rxn in reduced.reactions:
        pt_key = rxn.meddra_pt.strip().lower()
        matched = next(
            (t for t in scoped_terms if str(t.get("meddra_pt", "")).strip().lower() == pt_key),
            None,
        )
        rxn_reason: str | None = None
        if matched is None:
            rxn_reason = f"unlisted_meddra_pt:{rxn.meddra_pt}_in_{active_ib}"
        else:
            max_expected_grade = int(matched["max_expected_grade"])
            fatal_expected = _parse_bool(matched.get("fatal_expected", 0), field_name="rsi.fatal_expected")
            if rxn.max_ctcae_grade > max_expected_grade:
                rxn_reason = (
                    f"severity_grade_{rxn.max_ctcae_grade}_exceeds_rsi_max_{max_expected_grade}_for_{rxn.meddra_pt}"
                )
            elif (rxn.seriousness["death"] or rxn.seriousness["life_threatening"]) and not fatal_expected:
                rxn_reason = f"fatal_or_life_threatening_not_expected_in_rsi_for_{rxn.meddra_pt}"

        if rxn_reason is not None:
            any_unexpected_reason = any_unexpected_reason or rxn_reason
            # Prefer a reaction that satisfies all 3 legs simultaneously
            if rxn.is_serious and rxn.is_suspected:
                return True, rxn_reason, active_ib

    # If multiple reactions exist and none satisfied all 3 legs together, do not cross-pollinate legs
    if len(reduced.reactions) > 1:
        return False, f"no_single_reaction_meets_all_three_susar_legs_in_{active_ib}", active_ib
    if any_unexpected_reason is not None:
        return True, any_unexpected_reason, active_ib
    return False, f"expected_in_{active_ib}", active_ib


def _report_clock_anchor(rep: dict[str, Any], *, fatal_or_lt: bool) -> str:
    """21 CFR 312.32(c)(2) uses initial receipt (`aware_at`) for 7-day fatal/LT clocks;
    312.32(c)(1) uses `sponsor_determined_at` when provided (falling back to `aware_at`) for 15-day clocks.
    """
    if not fatal_or_lt and rep.get("sponsor_determined_at"):
        return format_utc_iso(parse_utc_iso(rep["sponsor_determined_at"]))
    return format_utc_iso(parse_utc_iso(rep["aware_at"]))


def find_susar_threshold_report(
    reports: list[dict[str, Any]],
    *,
    ib_versions: list[dict[str, Any]],
    rsi_terms: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, ReducedCase | None]:
    """Find the earliest chronological (aware_at, followup_num) prefix crossing all 3 SUSAR legs."""
    ordered = sorted(
        reports,
        key=lambda r: (parse_utc_iso(r["aware_at"]), int(r.get("followup_num", 0))),
    )
    full_initial_aware = reduce_case_reports(reports).initial_aware_at

    prefix: list[dict[str, Any]] = []
    for rep in ordered:
        prefix.append(rep)
        reduced = reduce_case_reports(prefix)
        anchored = ReducedCase(**{**reduced.__dict__, "initial_aware_at": full_initial_aware})
        is_unexp, _, _ = evaluate_unexpectedness(
            reduced=anchored,
            ib_versions=ib_versions,
            rsi_terms=rsi_terms,
        )
        if anchored.is_serious and anchored.is_suspected and is_unexp is True:
            return rep, anchored
    return None, None


def compute_clock_deadline(day0_iso: str, *, fatal_or_lt: bool) -> tuple[str, str]:
    """Compute conservative UTC 7-day (+168h) or 15-day (+360h) regulatory deadline."""
    day0_dt = parse_utc_iso(day0_iso)
    if fatal_or_lt:
        return "7_day", format_utc_iso(day0_dt + timedelta(days=7))
    return "15_day", format_utc_iso(day0_dt + timedelta(days=15))


def _earliest_fatal_or_lt_due(
    reports: list[dict[str, Any]],
    *,
    not_before: datetime | None = None,
) -> datetime | None:
    """Return earliest (aware_at + 7 days) across all fatal/LT reports."""
    candidates: list[datetime] = []
    for rep in reports:
        ser = normalize_seriousness(rep)
        if ser["death"] or ser["life_threatening"]:
            dt = parse_utc_iso(rep["aware_at"])
            if not_before is None or dt >= not_before:
                candidates.append(dt + timedelta(days=7))
    return min(candidates) if candidates else None


def reconcile_submission_obligations(
    *,
    case_uid: str,
    trial_id: str,
    reports: list[dict[str, Any]],
    reduced: ReducedCase,
    ib_versions: list[dict[str, Any]],
    rsi_terms: list[dict[str, Any]],
    prior_submissions: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Compute/update IND safety submission obligations with exact revision tracking.

    Returns (submissions_list, qppv_followup_review_required).
    """
    subs = [dict(s) for s in (prior_submissions or [])]
    for s in subs:
        s["status"] = validate_submission_status(s.get("status", "pending"))
    subs.sort(key=lambda s: int(s["sequence_num"]))

    ordered = sorted(
        reports,
        key=lambda r: (parse_utc_iso(r["aware_at"]), int(r.get("followup_num", 0))),
    )
    fatal_or_lt_now = reduced.seriousness["death"] or reduced.seriousness["life_threatening"]

    if not subs:
        thresh_rep, thresh_reduced = find_susar_threshold_report(
            reports,
            ib_versions=ib_versions,
            rsi_terms=rsi_terms,
        )
        if thresh_rep is None or thresh_reduced is None:
            return [], False
        thresh_fatal = thresh_reduced.seriousness["death"] or thresh_reduced.seriousness["life_threatening"]
        day0_iso = _report_clock_anchor(thresh_rep, fatal_or_lt=thresh_fatal)
        clock, due_iso = compute_clock_deadline(day0_iso, fatal_or_lt=thresh_fatal)

        if fatal_or_lt_now:
            fatal_due = _earliest_fatal_or_lt_due(ordered)
            if fatal_due is not None:
                clock = "7_day"
                due_iso = format_utc_iso(min(parse_utc_iso(due_iso), fatal_due))

        subs.append(
            {
                "submission_id": f"SUB-{case_uid}-001",
                "case_uid": case_uid,
                "trial_id": trial_id,
                "submission_type": "initial",
                "parent_submission_id": None,
                "sequence_num": 1,
                "report_clock": clock,
                "day0_at": day0_iso,
                "due_at": due_iso,
                "status": "pending",
                "covered_followup_num": reduced.latest_followup_num,
                "covered_followup_nums": list(reduced.all_followup_nums),
                "covered_grade": reduced.ctcae_grade,
                "covered_seriousness": dict(reduced.seriousness),
            }
        )
        return subs, False

    latest_sub = subs[-1]

    # Case 1: Latest submission is still open (pending / retry_pending) -> reconcile & re-tighten on every replay
    if latest_sub["status"] in OPEN_SUBMISSION_STATUSES:
        if int(latest_sub["sequence_num"]) == 1:
            thresh_rep, thresh_reduced = find_susar_threshold_report(
                reports,
                ib_versions=ib_versions,
                rsi_terms=rsi_terms,
            )
            if thresh_rep is not None and thresh_reduced is not None:
                t_fatal = thresh_reduced.seriousness["death"] or thresh_reduced.seriousness["life_threatening"]
                recomputed_day0 = _report_clock_anchor(thresh_rep, fatal_or_lt=t_fatal)
                if parse_utc_iso(recomputed_day0) < parse_utc_iso(latest_sub["day0_at"]):
                    latest_sub["day0_at"] = recomputed_day0
                _, recomputed_due = compute_clock_deadline(recomputed_day0, fatal_or_lt=t_fatal)
                latest_sub["due_at"] = format_utc_iso(
                    min(parse_utc_iso(latest_sub["due_at"]), parse_utc_iso(recomputed_due))
                )
        if fatal_or_lt_now:
            # 21 CFR 312.32(c)(2) 7-day clock runs from initial fatal/LT receipt independently of 15-day sponsor_determined_at
            fatal_due = _earliest_fatal_or_lt_due(ordered)
            if fatal_due is not None:
                latest_sub["report_clock"] = "7_day"
                latest_sub["due_at"] = format_utc_iso(min(parse_utc_iso(latest_sub["due_at"]), fatal_due))
        prev_nums = set(
            latest_sub.get("covered_followup_nums")
            or list(range(int(latest_sub.get("covered_followup_num", 0)) + 1))
        )
        prev_nums.update(reduced.all_followup_nums)
        latest_sub["covered_followup_nums"] = sorted(prev_nums)
        latest_sub["covered_followup_num"] = max(prev_nums)
        latest_sub["covered_grade"] = max(int(latest_sub.get("covered_grade", 0)), reduced.ctcae_grade)
        latest_sub["covered_seriousness"] = _merge_seriousness(
            [normalize_seriousness(latest_sub.get("covered_seriousness")), reduced.seriousness]
        )
        return subs, False

    # Case 2: Latest submission is FILED -> check ALL unseen follow-up numbers (handles late out-of-order F1 after F2!)
    covered_nums: set[int] = set()
    for s in subs:
        if s.get("covered_followup_nums") is not None:
            covered_nums.update(int(x) for x in s["covered_followup_nums"])
        else:
            covered_nums.update(range(int(s.get("covered_followup_num", 0)) + 1))

    unseen_reports = [r for r in ordered if int(r.get("followup_num", 0)) not in covered_nums]
    if not unseen_reports:
        return subs, False

    prev_grade = int(latest_sub.get("covered_grade", 0))
    prev_ser = normalize_seriousness(latest_sub.get("covered_seriousness"))

    escalating_rep: dict[str, Any] | None = None
    running_grade = prev_grade
    running_ser = dict(prev_ser)
    first_fatal_rep: dict[str, Any] | None = None

    for rep in unseen_reports:
        rep_grade = int(rep["ctcae_grade"])
        rep_ser = normalize_seriousness(rep)
        grade_increased = rep_grade > running_grade
        newly_fatal = (rep_ser["death"] and not running_ser["death"]) or (
            rep_ser["life_threatening"] and not running_ser["life_threatening"]
        )
        new_ser_flag = any(rep_ser[f] and not running_ser[f] for f in SERIOUSNESS_FLAGS)
        running_grade = max(running_grade, rep_grade)
        running_ser = _merge_seriousness([running_ser, rep_ser])
        if newly_fatal and first_fatal_rep is None:
            first_fatal_rep = rep
        if (grade_increased or new_ser_flag) and escalating_rep is None:
            escalating_rep = rep

    if escalating_rep is None:
        return subs, True

    # Each clock runs from its own report. The 7 days start when fatal/LT news arrives, not at an earlier, milder update.
    fu_day0 = _report_clock_anchor(escalating_rep, fatal_or_lt=False)
    fu_clock, fu_due = compute_clock_deadline(fu_day0, fatal_or_lt=False)
    if first_fatal_rep is not None:
        fatal_day0 = _report_clock_anchor(first_fatal_rep, fatal_or_lt=True)
        _, fatal_due = compute_clock_deadline(fatal_day0, fatal_or_lt=True)
        fu_clock = "7_day"
        if parse_utc_iso(fatal_due) <= parse_utc_iso(fu_due):
            fu_day0, fu_due = fatal_day0, fatal_due
    next_seq = int(latest_sub["sequence_num"]) + 1
    subs.append(
        {
            "submission_id": f"SUB-{case_uid}-{next_seq:03d}",
            "case_uid": case_uid,
            "trial_id": trial_id,
            "submission_type": "followup",
            "parent_submission_id": latest_sub["submission_id"],
            "sequence_num": next_seq,
            "report_clock": fu_clock,
            "day0_at": fu_day0,
            "due_at": fu_due,
            "status": "pending",
            "covered_followup_num": reduced.latest_followup_num,
            "covered_followup_nums": sorted(covered_nums | set(reduced.all_followup_nums)),
            "covered_grade": reduced.ctcae_grade,
            "covered_seriousness": dict(reduced.seriousness),
        }
    )
    return subs, False
