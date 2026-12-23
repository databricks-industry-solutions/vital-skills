#!/usr/bin/env python3
"""Top-level vetted entrypoints for FDA 21 CFR 312.32 SUSAR triage & ICH E9 blinding.

Usage (Python):
    from run_pv_triage import preview_pv_triage, run_pv_triage, run_pv_triage_from_tables

Usage (CLI):
    python3 scripts/run_pv_triage.py \
      --input-dir ./batch \
      --site-output-dir ./site_listings \
      --dsmb-output-dir ./dsmb_listings \
      --state-file ./pv_state.json \
      --audit-dir ./pv_audit \
      --actor pv-officer-01
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from blinding_guard import (
    BlindingLeakError,
    append_part11_audit_entry,
    scan_blinded_payload_for_leaks,
    selective_unblind_case,
    validate_path_segment,
    validate_separate_output_dirs,
    write_checksummed_listing,
)
from clock_engine import (
    FILED_SUBMISSION_STATUSES,
    evaluate_unexpectedness,
    reconcile_submission_obligations,
    reduce_case_reports,
    validate_submission_status,
)

REGULATORY_DISCLAIMER = (
    "Decision support only — processed against FDA 21 CFR 312.32 and ICH E9 operational rules. "
    "Automated triage does not certify regulatory compliance; final medical causality, "
    "expectedness confirmation, comparator/placebo-excipient evaluation, and FDA ESG "
    "submission sign-off remain the Sponsor Medical Monitor / QPPV's responsibility."
)


def _build_iwrs_lookup(
    iwrs_assignments: dict[tuple[str, str], dict[str, Any]] | list[dict[str, Any]] | None,
    iwrs_lookup_fn: Callable[[str, str], dict[str, Any] | None] | None,
) -> tuple[Callable[[str, str], dict[str, Any] | None], list[str]]:
    if iwrs_lookup_fn is not None:
        return iwrs_lookup_fn, []
    if iwrs_assignments is None:
        return lambda _t, _s: None, []
    if isinstance(iwrs_assignments, dict):
        table = iwrs_assignments
    else:
        table = {
            (str(row["trial_id"]), str(row["subject_id"])): dict(row)
            for row in iwrs_assignments
        }
    known_arms = sorted({str(v["treatment_arm"]) for v in table.values() if v.get("treatment_arm")})
    return (lambda trial_id, subject_id: table.get((trial_id, subject_id))), known_arms


def _group_by_case(reports: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rep in reports:
        grouped[str(rep["case_uid"])].append(rep)
    return dict(sorted(grouped.items()))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _persist_audit_files(
    audit_dir: Path,
    *,
    iwrs_audits: list[dict[str, Any]],
    part11_chain: list[dict[str, Any]],
) -> None:
    """Persist IWRS and Part 11 audit logs idempotently."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    iwrs_path = audit_dir / "iwrs_unblind_audit.jsonl"
    existing_iwrs = _read_jsonl(iwrs_path)
    seen_ids = {str(r["audit_id"]) for r in existing_iwrs}
    merged_iwrs = list(existing_iwrs)
    for row in iwrs_audits:
        if str(row["audit_id"]) not in seen_ids:
            merged_iwrs.append(row)
            seen_ids.add(str(row["audit_id"]))
    iwrs_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in merged_iwrs),
        encoding="utf-8",
    )

    p11_path = audit_dir / "part11_pv_audit.jsonl"
    p11_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in part11_chain),
        encoding="utf-8",
    )


def preview_pv_triage(
    *,
    reports: list[dict[str, Any]],
    ib_versions: list[dict[str, Any]],
    rsi_terms: list[dict[str, Any]],
    known_arms: list[str] | None = None,
) -> dict[str, Any]:
    """Read-only blinded 3-leg SUSAR preview (triggers ZERO IWRS unblinding queries)."""
    grouped = _group_by_case(reports)
    cases: list[dict[str, Any]] = []
    qualifying = 0
    manual_review = 0

    for case_uid, case_reports in grouped.items():
        reduced = reduce_case_reports(case_reports)
        is_unexp, reason, active_ib = evaluate_unexpectedness(
            reduced=reduced,
            ib_versions=ib_versions,
            rsi_terms=rsi_terms,
        )
        missing_ib = is_unexp is None
        qualifies = reduced.is_serious and reduced.is_suspected and (is_unexp is True)
        if qualifies:
            qualifying += 1
        if missing_ib:
            manual_review += 1
        cases.append(
            {
                "case_uid": case_uid,
                "subject_id": reduced.subject_id,
                "site_id": reduced.site_id,
                "trial_id": reduced.trial_id,
                "latest_followup_num": reduced.latest_followup_num,
                "meddra_pt": reduced.meddra_pt,
                "ctcae_grade": reduced.ctcae_grade,
                "is_serious": reduced.is_serious,
                "is_suspected": reduced.is_suspected,
                "is_unexpected": is_unexp,
                "expectedness_reason": reason,
                "active_ib_version": active_ib,
                "qualifies_for_selective_unblinding": qualifies,
                "manual_review_required": missing_ib,
            }
        )

    leaks = scan_blinded_payload_for_leaks(cases, known_arms=known_arms)
    if leaks:
        raise BlindingLeakError(f"Blinding wall violation detected in preview output: {leaks}")

    unexpected_cases = sum(1 for c in cases if c["is_unexpected"] is True)
    expected_cases = sum(1 for c in cases if c["is_unexpected"] is False)
    return {
        "mode": "read_only_blinded_preview",
        "iwrs_queries_executed": 0,
        "summary": {
            "total_cases": len(cases),
            "susar_candidates_requiring_unblinding": qualifying,
            "non_susar_cases": len(cases) - qualifying - manual_review,
            "unexpected_cases": unexpected_cases,
            "expected_cases": expected_cases,
            "manual_review_required": manual_review,
            "blinding_wall_passed": True,
        },
        "cases": cases,
        "disclaimer": REGULATORY_DISCLAIMER,
    }


def run_pv_triage(
    *,
    reports: list[dict[str, Any]],
    ib_versions: list[dict[str, Any]],
    rsi_terms: list[dict[str, Any]],
    iwrs_assignments: dict[tuple[str, str], dict[str, Any]] | list[dict[str, Any]] | None = None,
    iwrs_lookup_fn: Callable[[str, str], dict[str, Any] | None] | None = None,
    known_arms: list[str] | None = None,
    existing_state: dict[str, dict[str, Any]] | None = None,
    existing_part11_chain: list[dict[str, Any]] | None = None,
    site_output_dir: Path | str | None = None,
    dsmb_output_dir: Path | str | None = None,
    audit_dir: Path | str | None = None,
    audit_sink_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], None] | None = None,
    actor: str = "pv-triage-engine",
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Execute 21 CFR 312.32 screening, ICH E9 selective unblinding, clocks, Part 11 chain & leak gate.

    Requires separate `site_output_dir` and `dsmb_output_dir` whenever writing listings so
    site principals with READ VOLUME can never access arm-bearing DSMB listings.
    """
    if (site_output_dir is None) != (dsmb_output_dir is None):
        raise ValueError("Provide both site_output_dir and dsmb_output_dir, or neither.")
    site_root: Path | None = None
    dsmb_root: Path | None = None
    if site_output_dir is not None and dsmb_output_dir is not None:
        site_root, dsmb_root = validate_separate_output_dirs(site_output_dir, dsmb_output_dir)

    ts = generated_at or datetime.now(timezone.utc).isoformat()
    lookup_fn, derived_arms = _build_iwrs_lookup(iwrs_assignments, iwrs_lookup_fn)
    all_known_arms = sorted(set((known_arms or []) + derived_arms))
    prior_map = existing_state or {}
    part11_chain = [dict(e) for e in (existing_part11_chain or [])]

    grouped = _group_by_case(reports)
    blinded_cases: list[dict[str, Any]] = []
    pv_cases: list[dict[str, Any]] = []
    all_submissions: list[dict[str, Any]] = []
    new_iwrs_audits: list[dict[str, Any]] = []
    quarantined_cases: list[dict[str, Any]] = []

    try:
        for case_uid, case_reports in grouped.items():
            reduced = reduce_case_reports(case_reports)
            validate_path_segment(reduced.site_id, label="site_id")
            validate_path_segment(reduced.trial_id, label="trial_id")

            is_unexp, exp_reason, active_ib = evaluate_unexpectedness(
                reduced=reduced,
                ib_versions=ib_versions,
                rsi_terms=rsi_terms,
            )
            prior = prior_map.get(case_uid)
            prior_subs = [dict(s) for s in (prior or {}).get("submissions", [])]
            has_filed_history = any(
                validate_submission_status(s.get("status", "pending")) in FILED_SUBMISSION_STATUSES
                for s in prior_subs
            )

            missing_ib = is_unexp is None
            qualifies = reduced.is_serious and reduced.is_suspected and (is_unexp is True)

            unblinded, arm, is_drug, audit_row = selective_unblind_case(
                case_uid=case_uid,
                trial_id=reduced.trial_id,
                subject_id=reduced.subject_id,
                qualifies_susar=qualifies,
                iwrs_lookup_fn=lookup_fn,
                prior_case_state=prior,
                actor=actor,
                accessed_at=ts,
            )
            if audit_row is not None:
                new_iwrs_audits.append(audit_row)
                if arm:
                    all_known_arms = sorted(set(all_known_arms + [arm]))
                append_part11_audit_entry(
                    part11_chain,
                    actor=actor,
                    action="IWRS_SELECTIVE_UNBLIND",
                    resource_type="safety_case",
                    resource_ref=case_uid,
                    payload={"audit_id": audit_row["audit_id"], "trial_id": reduced.trial_id},
                    event_time=ts,
                )

            blinded_entry = {
                "case_uid": case_uid,
                "subject_id": reduced.subject_id,
                "site_id": reduced.site_id,
                "trial_id": reduced.trial_id,
                "site_status": "assessed",
                "latest_followup_num": reduced.latest_followup_num,
                "meddra_pt": reduced.meddra_pt,
                "ctcae_grade": reduced.ctcae_grade,
                "is_serious": reduced.is_serious,
                "seriousness": dict(reduced.seriousness),
                "investigator_causality": reduced.investigator_causality,
                "sponsor_causality": reduced.sponsor_causality,
                "narrative": reduced.narrative,
            }
            blinded_cases.append(blinded_entry)

            manual_review_required = False
            review_notes: list[str] = []

            if missing_ib:
                pv_status = "manual_review_missing_ib"
                manual_review_required = True
                review_notes.append("No approved/effective Investigator's Brochure found at initial_aware_at.")
                subs = prior_subs
            elif not qualifies:
                if has_filed_history:
                    pv_status = "reassessment_review_required"
                    manual_review_required = True
                    review_notes.append(
                        "Case previously had filed IND submission(s) and no longer meets 3-leg screen; "
                        "preserving submission history for Sponsor Medical Monitor / QPPV reassessment."
                    )
                    subs = prior_subs
                else:
                    pv_status = "not_susar"
                    subs = []
            elif not is_drug:
                pv_status = "closed_non_investigational"
                manual_review_required = True
                review_notes.append(
                    "Non-investigational arm candidate closed for IND screening; verify active-comparator "
                    "or placebo-excipient reporting obligations under protocol before final QPPV sign-off."
                )
                subs = prior_subs if has_filed_history else []
            else:
                subs, qppv_fu_review = reconcile_submission_obligations(
                    case_uid=case_uid,
                    trial_id=reduced.trial_id,
                    reports=case_reports,
                    reduced=reduced,
                    ib_versions=ib_versions,
                    rsi_terms=rsi_terms,
                    prior_submissions=prior_subs,
                )
                if not subs:
                    raise RuntimeError(
                        f"Invariant violation: investigational SUSAR {case_uid} produced zero submission obligations"
                    )
                if qppv_fu_review:
                    manual_review_required = True
                    review_notes.append(
                        "Unseen post-submission follow-up without grade/seriousness escalation: "
                        "flagged for 21 CFR 312.32(d)(2) QPPV relevance review."
                    )
                if all(s["status"] in FILED_SUBMISSION_STATUSES for s in subs):
                    pv_status = "susar_submitted"
                elif any(s["status"] == "retry_pending" for s in subs):
                    pv_status = "susar_retry_pending"
                else:
                    pv_status = "susar_pending_submission"

            latest_sub = subs[-1] if subs else None
            if pv_status.startswith("susar_") and (latest_sub is None or not latest_sub.get("due_at")):
                raise RuntimeError(f"Invariant violation: {case_uid} has {pv_status} without due_at")

            all_submissions.extend(subs)
            pv_cases.append(
                {
                    "case_uid": case_uid,
                    "subject_id": reduced.subject_id,
                    "trial_id": reduced.trial_id,
                    "site_id": reduced.site_id,
                    "pv_status": pv_status,
                    "is_serious": reduced.is_serious,
                    "is_suspected": reduced.is_suspected,
                    "is_unexpected": is_unexp,
                    "expectedness_reason": exp_reason,
                    "active_ib_version": active_ib,
                    "unblinded": unblinded,
                    "treatment_arm": arm if unblinded else None,
                    "is_investigational_drug": is_drug if unblinded else None,
                    "report_clock": latest_sub["report_clock"] if latest_sub else None,
                    "day0_at": latest_sub["day0_at"] if latest_sub else None,
                    "due_at": latest_sub["due_at"] if latest_sub else None,
                    "latest_followup_num": reduced.latest_followup_num,
                    "manual_review_required": manual_review_required,
                    "review_notes": review_notes,
                    "submissions": subs,
                }
            )
            append_part11_audit_entry(
                part11_chain,
                actor=actor,
                action="PV_CASE_TRIAGED",
                resource_type="safety_case",
                resource_ref=case_uid,
                payload={
                    "pv_status": pv_status,
                    "latest_followup_num": reduced.latest_followup_num,
                    "submission_count": len(subs),
                },
                event_time=ts,
            )

        for bc in blinded_cases:
            case_leaks = scan_blinded_payload_for_leaks(bc, known_arms=all_known_arms)
            if case_leaks:
                quarantined_cases.append({"case_uid": bc["case_uid"], "leaks": case_leaks})
        if quarantined_cases:
            raise BlindingLeakError(
                f"Blinding wall violation detected in blinded cases: {quarantined_cases}"
            )

        written_listings: dict[str, Any] = {"site": {}, "dsmb": {}}
        if site_root is not None and dsmb_root is not None:
            by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for bc in blinded_cases:
                by_site[bc["site_id"]].append(
                    {
                        "case_uid": bc["case_uid"],
                        "subject_id": bc["subject_id"],
                        "trial_id": bc["trial_id"],
                        "site_status": bc["site_status"],
                        "latest_followup_num": bc["latest_followup_num"],
                        "meddra_pt": bc["meddra_pt"],
                        "ctcae_grade": bc["ctcae_grade"],
                        "is_serious": bc["is_serious"],
                        "investigator_causality": bc["investigator_causality"],
                    }
                )
            for site_id, site_rows in sorted(by_site.items()):
                safe_site = validate_path_segment(site_id, label="site_id")
                site_payload = {
                    "site_id": safe_site,
                    "generated_at": ts,
                    "cases": sorted(site_rows, key=lambda c: c["case_uid"]),
                }
                site_leaks = scan_blinded_payload_for_leaks(site_payload, known_arms=all_known_arms)
                if site_leaks:
                    raise BlindingLeakError(f"Blinding leak in site listing {safe_site}: {site_leaks}")
                site_path = site_root / safe_site / "blinded_safety_listing.json"
                digest = write_checksummed_listing(site_path, site_payload)
                written_listings["site"][safe_site] = {"path": str(site_path), "sha256": digest}

            by_trial: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for pc in pv_cases:
                if pc["pv_status"].startswith("susar_") or pc["pv_status"] == "reassessment_review_required":
                    latest = pc["submissions"][-1] if pc["submissions"] else {}
                    by_trial[pc["trial_id"]].append(
                        {
                            "case_uid": pc["case_uid"],
                            "subject_id": pc["subject_id"],
                            "site_id": pc["site_id"],
                            "treatment_arm": pc["treatment_arm"],
                            "pv_status": pc["pv_status"],
                            "report_clock": pc["report_clock"],
                            "day0_at": pc["day0_at"],
                            "due_at": pc["due_at"],
                            "latest_submission_status": latest.get("status"),
                            "manual_review_required": pc["manual_review_required"],
                        }
                    )
            for trial_id, susar_rows in sorted(by_trial.items()):
                safe_trial = validate_path_segment(trial_id, label="trial_id")
                dsmb_payload = {
                    "trial_id": safe_trial,
                    "generated_at": ts,
                    "susar_cases": sorted(susar_rows, key=lambda c: c["case_uid"]),
                }
                dsmb_path = dsmb_root / safe_trial / "unblinded_susar_listing.json"
                digest = write_checksummed_listing(dsmb_path, dsmb_payload)
                written_listings["dsmb"][safe_trial] = {"path": str(dsmb_path), "sha256": digest}
    finally:
        # Always flush IWRS unblinding & Part 11 audit events already incurred, even if an error is raised
        if audit_dir is not None and (new_iwrs_audits or part11_chain):
            _persist_audit_files(
                Path(audit_dir),
                iwrs_audits=new_iwrs_audits,
                part11_chain=part11_chain,
            )
        if audit_sink_fn is not None and (new_iwrs_audits or part11_chain):
            audit_sink_fn(new_iwrs_audits, part11_chain)

    summary = {
        "total_cases": len(pv_cases),
        "not_susar": sum(1 for c in pv_cases if c["pv_status"] == "not_susar"),
        "closed_non_investigational": sum(
            1 for c in pv_cases if c["pv_status"] == "closed_non_investigational"
        ),
        "investigational_susars": sum(1 for c in pv_cases if c["pv_status"].startswith("susar_")),
        "manual_review_required": sum(1 for c in pv_cases if c["manual_review_required"]),
        "seven_day_submissions": sum(1 for s in all_submissions if s["report_clock"] == "7_day"),
        "fifteen_day_submissions": sum(1 for s in all_submissions if s["report_clock"] == "15_day"),
        "new_iwrs_unblinding_events": len(new_iwrs_audits),
        "part11_audit_entries": len(part11_chain),
        "blinding_wall_passed": True,
    }
    return {
        "summary": summary,
        "blinded_cases": blinded_cases,
        "pv_cases": pv_cases,
        "submissions": all_submissions,
        "new_iwrs_audits": new_iwrs_audits,
        "part11_audit_chain": part11_chain,
        "written_listings": written_listings,
        "disclaimer": REGULATORY_DISCLAIMER,
    }


def run_pv_triage_from_tables(
    spark: Any,
    *,
    catalog: str,
    blinded_schema: str = "edc_blinded",
    iwrs_schema: str = "iwrs_restricted",
    pv_schema: str = "pv_unblinded",
    site_output_dir: Path | str | None = None,
    dsmb_output_dir: Path | str | None = None,
    persist_delta: bool = False,
) -> dict[str, Any]:
    """Databricks Spark entrypoint: reads Delta tables, runs scoped IWRS lookups, and optionally writes back.

    Resolves actor identity from `SELECT current_user()` and queries
    `<catalog>.<iwrs_schema>.subject_randomization` strictly per qualifying `(trial_id, subject_id)`.
    """
    from uc_blinding_sql import _validate_ident

    cat = _validate_ident(catalog, "catalog")
    s_blind = _validate_ident(blinded_schema, "blinded_schema")
    s_iwrs = _validate_ident(iwrs_schema, "iwrs_schema")
    s_pv = _validate_ident(pv_schema, "pv_schema")

    actor = str(spark.sql("SELECT current_user()").first()[0])
    reports = [r.asDict(recursive=True) for r in spark.table(f"{cat}.{s_blind}.e2b_reports_raw").collect()]
    ib_versions = [r.asDict(recursive=True) for r in spark.table(f"{cat}.{s_blind}.protocol_rsi_ib").collect()]
    rsi_terms = [r.asDict(recursive=True) for r in spark.table(f"{cat}.{s_blind}.protocol_rsi_terms").collect()]

    prior_cases = {
        str(r["case_uid"]): dict(r.asDict(recursive=True), submissions=[])
        for r in spark.table(f"{cat}.{s_pv}.pv_case_assessments").collect()
    }
    for sub_row in spark.table(f"{cat}.{s_pv}.pv_ind_submissions").collect():
        sd = sub_row.asDict(recursive=True)
        sd["covered_followup_nums"] = json.loads(sd.pop("covered_followup_nums_json", "[]"))
        sd["covered_seriousness"] = json.loads(sd.pop("covered_seriousness_json", "{}"))
        if str(sd["case_uid"]) in prior_cases:
            prior_cases[str(sd["case_uid"])]["submissions"].append(sd)

    existing_chain = [
        r.asDict(recursive=True)
        for r in spark.table(f"{cat}.{s_pv}.part11_pv_audit").orderBy("seq_id").collect()
    ]
    prev_chain_len = len(existing_chain)

    def _scoped_iwrs_lookup(trial_id: str, subject_id: str) -> dict[str, Any] | None:
        rows = spark.sql(
            f"SELECT treatment_arm, is_investigational_drug "
            f"FROM {cat}.{s_iwrs}.subject_randomization "
            f"WHERE trial_id = :tid AND subject_id = :sid LIMIT 1",
            args={"tid": trial_id, "sid": subject_id},
        ).collect()
        return rows[0].asDict(recursive=True) if rows else None

    def _flush_delta_audits(
        iwrs_rows: list[dict[str, Any]],
        full_p11_chain: list[dict[str, Any]],
    ) -> None:
        if not persist_delta:
            return
        from clock_engine import parse_utc_iso

        if iwrs_rows:
            typed_iwrs = [
                {
                    "audit_id": str(r["audit_id"]),
                    "trial_id": str(r["trial_id"]),
                    "subject_id": str(r["subject_id"]),
                    "case_uid": str(r["case_uid"]),
                    "actor": str(r["actor"]),
                    "accessed_at": parse_utc_iso(r["accessed_at"]),
                }
                for r in iwrs_rows
            ]
            iwrs_schema_ddl = (
                "audit_id STRING, trial_id STRING, subject_id STRING, "
                "case_uid STRING, actor STRING, accessed_at TIMESTAMP"
            )
            spark.createDataFrame(typed_iwrs, schema=iwrs_schema_ddl).createOrReplaceTempView(
                "_pv_stage_iwrs_audit"
            )
            spark.sql(
                f"MERGE INTO {cat}.{s_iwrs}.iwrs_unblind_audit t "
                f"USING _pv_stage_iwrs_audit s ON t.audit_id = s.audit_id "
                f"WHEN NOT MATCHED THEN INSERT *"
            )
        new_p11 = full_p11_chain[prev_chain_len:]
        if new_p11:
            typed_p11 = [
                {
                    "seq_id": int(r["seq_id"]),
                    "event_time": parse_utc_iso(r["event_time"]),
                    "actor": str(r["actor"]),
                    "action": str(r["action"]),
                    "resource_type": str(r["resource_type"]),
                    "resource_ref": str(r["resource_ref"]),
                    "payload_json": str(r["payload_json"]),
                    "payload_hash": str(r["payload_hash"]),
                    "prev_hash": str(r["prev_hash"]),
                    "entry_hash": str(r["entry_hash"]),
                }
                for r in new_p11
            ]
            p11_schema_ddl = (
                "seq_id BIGINT, event_time TIMESTAMP, actor STRING, action STRING, "
                "resource_type STRING, resource_ref STRING, payload_json STRING, "
                "payload_hash STRING, prev_hash STRING, entry_hash STRING"
            )
            spark.createDataFrame(typed_p11, schema=p11_schema_ddl).createOrReplaceTempView(
                "_pv_stage_part11_audit"
            )
            spark.sql(
                f"MERGE INTO {cat}.{s_pv}.part11_pv_audit t "
                f"USING _pv_stage_part11_audit s ON t.seq_id = s.seq_id "
                f"WHEN NOT MATCHED THEN INSERT *"
            )

    result = run_pv_triage(
        reports=reports,
        ib_versions=ib_versions,
        rsi_terms=rsi_terms,
        iwrs_lookup_fn=_scoped_iwrs_lookup,
        existing_state=prior_cases,
        existing_part11_chain=existing_chain,
        site_output_dir=site_output_dir,
        dsmb_output_dir=dsmb_output_dir,
        audit_sink_fn=_flush_delta_audits if persist_delta else None,
        actor=actor,
    )

    if persist_delta:
        from clock_engine import parse_utc_iso

        ts_now = datetime.now(timezone.utc)
        if result["blinded_cases"]:
            blinded_rows = [
                {
                    "case_uid": str(bc["case_uid"]),
                    "subject_id": str(bc["subject_id"]),
                    "site_id": str(bc["site_id"]),
                    "trial_id": str(bc["trial_id"]),
                    "site_status": str(bc["site_status"]),
                    "latest_followup_num": int(bc["latest_followup_num"]),
                    "meddra_pt": str(bc["meddra_pt"]),
                    "ctcae_grade": int(bc["ctcae_grade"]),
                    "is_serious": bool(bc["is_serious"]),
                    "seriousness_json": json.dumps(bc["seriousness"], sort_keys=True),
                    "investigator_causality": str(bc["investigator_causality"]),
                    "sponsor_causality": bc.get("sponsor_causality"),
                    "narrative": str(bc["narrative"]),
                    "updated_at": ts_now,
                }
                for bc in result["blinded_cases"]
            ]
            blinded_ddl = (
                "case_uid STRING, subject_id STRING, site_id STRING, trial_id STRING, "
                "site_status STRING, latest_followup_num INT, meddra_pt STRING, ctcae_grade INT, "
                "is_serious BOOLEAN, seriousness_json STRING, investigator_causality STRING, "
                "sponsor_causality STRING, narrative STRING, updated_at TIMESTAMP"
            )
            spark.createDataFrame(blinded_rows, schema=blinded_ddl).createOrReplaceTempView(
                "_pv_stage_blinded"
            )
            spark.sql(
                f"MERGE INTO {cat}.{s_blind}.safety_cases_blinded t "
                f"USING _pv_stage_blinded s ON t.case_uid = s.case_uid "
                f"WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
            )
        if result["pv_cases"]:
            pv_rows = [
                {
                    "case_uid": str(pc["case_uid"]),
                    "subject_id": str(pc["subject_id"]),
                    "trial_id": str(pc["trial_id"]),
                    "site_id": str(pc["site_id"]),
                    "pv_status": str(pc["pv_status"]),
                    "is_serious": bool(pc["is_serious"]),
                    "is_suspected": bool(pc["is_suspected"]),
                    "is_unexpected": pc["is_unexpected"],
                    "unblinded": bool(pc["unblinded"]),
                    "treatment_arm": pc.get("treatment_arm"),
                    "is_investigational_drug": pc.get("is_investigational_drug"),
                    "report_clock": pc.get("report_clock"),
                    "day0_at": parse_utc_iso(pc["day0_at"]) if pc.get("day0_at") else None,
                    "due_at": parse_utc_iso(pc["due_at"]) if pc.get("due_at") else None,
                    "latest_followup_num": int(pc["latest_followup_num"]),
                    "manual_review_required": bool(pc["manual_review_required"]),
                    "updated_at": ts_now,
                }
                for pc in result["pv_cases"]
            ]
            pv_ddl = (
                "case_uid STRING, subject_id STRING, trial_id STRING, site_id STRING, "
                "pv_status STRING, is_serious BOOLEAN, is_suspected BOOLEAN, is_unexpected BOOLEAN, "
                "unblinded BOOLEAN, treatment_arm STRING, is_investigational_drug BOOLEAN, "
                "report_clock STRING, day0_at TIMESTAMP, due_at TIMESTAMP, "
                "latest_followup_num INT, manual_review_required BOOLEAN, updated_at TIMESTAMP"
            )
            spark.createDataFrame(pv_rows, schema=pv_ddl).createOrReplaceTempView(
                "_pv_stage_pv_cases"
            )
            spark.sql(
                f"MERGE INTO {cat}.{s_pv}.pv_case_assessments t "
                f"USING _pv_stage_pv_cases s ON t.case_uid = s.case_uid "
                f"WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
            )
        if result["submissions"]:
            sub_rows = [
                {
                    "submission_id": str(s["submission_id"]),
                    "case_uid": str(s["case_uid"]),
                    "trial_id": str(s["trial_id"]),
                    "submission_type": str(s["submission_type"]),
                    "parent_submission_id": s.get("parent_submission_id"),
                    "sequence_num": int(s["sequence_num"]),
                    "report_clock": str(s["report_clock"]),
                    "day0_at": parse_utc_iso(s["day0_at"]),
                    "due_at": parse_utc_iso(s["due_at"]),
                    "status": str(s["status"]),
                    "covered_followup_nums_json": json.dumps(s.get("covered_followup_nums", [])),
                    "covered_grade": int(s["covered_grade"]),
                    "covered_seriousness_json": json.dumps(s.get("covered_seriousness", {}), sort_keys=True),
                    "gateway_ack_id": s.get("gateway_ack_id"),
                    "submitted_at": parse_utc_iso(s["submitted_at"]) if s.get("submitted_at") else None,
                    "updated_at": ts_now,
                }
                for s in result["submissions"]
            ]
            sub_ddl = (
                "submission_id STRING, case_uid STRING, trial_id STRING, submission_type STRING, "
                "parent_submission_id STRING, sequence_num INT, report_clock STRING, "
                "day0_at TIMESTAMP, due_at TIMESTAMP, status STRING, "
                "covered_followup_nums_json STRING, covered_grade INT, covered_seriousness_json STRING, "
                "gateway_ack_id STRING, submitted_at TIMESTAMP, updated_at TIMESTAMP"
            )
            spark.createDataFrame(sub_rows, schema=sub_ddl).createOrReplaceTempView(
                "_pv_stage_submissions"
            )
            spark.sql(
                f"MERGE INTO {cat}.{s_pv}.pv_ind_submissions t "
                f"USING _pv_stage_submissions s ON t.submission_id = s.submission_id "
                f"WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
            )

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run FDA 21 CFR 312.32 SUSAR triage")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with reports.json, ib_versions.json, rsi_terms.json, iwrs.json")
    parser.add_argument("--site-output-dir", type=Path, default=None, help="Blinded site line-listing volume/directory (must be separate from --dsmb-output-dir)")
    parser.add_argument("--dsmb-output-dir", type=Path, default=None, help="Unblinded DSMB SUSAR line-listing volume/directory (must be separate from --site-output-dir)")
    parser.add_argument("--state-file", type=Path, default=None, help="Optional JSON file to read/persist pv_cases state across reruns")
    parser.add_argument("--audit-dir", type=Path, default=None, help="Optional directory to persist iwrs_unblind_audit.jsonl & part11_pv_audit.jsonl")
    parser.add_argument("--actor", default="pv-triage-cli", help="Actor identifier for IWRS & Part 11 audit entries")
    parser.add_argument("--preview-only", action="store_true", help="Run read-only blinded preview without IWRS unblinding")
    args = parser.parse_args(argv)

    reports = json.loads((args.input_dir / "reports.json").read_text(encoding="utf-8"))
    ib_versions = json.loads((args.input_dir / "ib_versions.json").read_text(encoding="utf-8"))
    rsi_terms = json.loads((args.input_dir / "rsi_terms.json").read_text(encoding="utf-8"))

    if args.preview_only:
        out = preview_pv_triage(reports=reports, ib_versions=ib_versions, rsi_terms=rsi_terms)
    else:
        iwrs = json.loads((args.input_dir / "iwrs.json").read_text(encoding="utf-8"))
        if args.state_file is not None and args.state_file.is_file():
            existing = json.loads(args.state_file.read_text(encoding="utf-8"))
        elif (args.input_dir / "existing_state.json").is_file():
            existing = json.loads((args.input_dir / "existing_state.json").read_text(encoding="utf-8"))
        else:
            existing = None
        existing_chain = (
            _read_jsonl(args.audit_dir / "part11_pv_audit.jsonl") if args.audit_dir is not None else None
        )
        out = run_pv_triage(
            reports=reports,
            ib_versions=ib_versions,
            rsi_terms=rsi_terms,
            iwrs_assignments=iwrs,
            existing_state=existing,
            existing_part11_chain=existing_chain,
            site_output_dir=args.site_output_dir,
            dsmb_output_dir=args.dsmb_output_dir,
            audit_dir=args.audit_dir,
            actor=args.actor,
        )
        if args.state_file is not None:
            args.state_file.parent.mkdir(parents=True, exist_ok=True)
            state_by_uid = {c["case_uid"]: c for c in out["pv_cases"]}
            args.state_file.write_text(
                json.dumps(state_by_uid, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    # Never echo treatment_arm or raw IWRS rows to stdout — print summary only
    print(json.dumps(out["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
