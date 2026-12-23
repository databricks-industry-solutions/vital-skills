"""Unit tests for skills/pv-sae-triage/scripts (21 CFR 312.32, ICH E9 blinding, Part 11, UC DDL)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from blinding_guard import (
    BlindingLeakError,
    scan_blinded_payload_for_leaks,
    verify_checksummed_listing,
    verify_part11_audit_chain,
)
from clock_engine import (
    normalize_causality,
    normalize_seriousness,
    parse_utc_iso,
    reduce_case_reports,
)
from run_pv_triage import main as cli_main
from run_pv_triage import preview_pv_triage, run_pv_triage, run_pv_triage_from_tables
from uc_blinding_sql import render_uc_blinding_ddl

# IB-v1 is historical (is_active=0) after IB-v2 was approved for July 2026
IB_VERSIONS = [
    {"ib_version": "IB-v1", "trial_id": "TRIAL-ONC-402", "effective_from": "2026-01-01T00:00:00+00:00", "status": "approved", "is_active": 0},
    {"ib_version": "IB-v2", "trial_id": "TRIAL-ONC-402", "effective_from": "2026-07-01T00:00:00+00:00", "status": "approved", "is_active": 1},
]

RSI_TERMS = [
    {"ib_version": "IB-v1", "trial_id": "TRIAL-ONC-402", "meddra_pt": "Neutropenia", "max_expected_grade": 3, "fatal_expected": 0},
    {"ib_version": "IB-v1", "trial_id": "TRIAL-ONC-402", "meddra_pt": "Nausea", "max_expected_grade": 2, "fatal_expected": 0},
    {"ib_version": "IB-v1", "trial_id": "TRIAL-ONC-402", "meddra_pt": "Infusion related reaction", "max_expected_grade": 3, "fatal_expected": 0},
    # Another trial with same ib_version label must NOT pollute TRIAL-ONC-402 lookup
    {"ib_version": "IB-v1", "trial_id": "TRIAL-OTHER-999", "meddra_pt": "Pneumonitis", "max_expected_grade": 4, "fatal_expected": 1},
    {"ib_version": "IB-v2", "trial_id": "TRIAL-ONC-402", "meddra_pt": "Pneumonitis", "max_expected_grade": 3, "fatal_expected": 0},
]

IWRS = [
    {"trial_id": "TRIAL-ONC-402", "subject_id": "SUBJ-01", "treatment_arm": "DRUG_NVX_200MG", "is_investigational_drug": 1},
    {"trial_id": "TRIAL-ONC-402", "subject_id": "SUBJ-02", "treatment_arm": "PLACEBO", "is_investigational_drug": 0},
]


def _rep(
    *,
    case_uid: str,
    subject_id: str = "SUBJ-01",
    site_id: str = "SITE-BOS-01",
    trial_id: str = "TRIAL-ONC-402",
    followup_num: int = 0,
    aware_at: str | datetime = "2026-03-01T10:00:00+00:00",
    sponsor_determined_at: str | None = None,
    meddra_pt: str = "Pneumonitis",
    ctcae_grade: int = 3,
    seriousness: dict | None = None,
    investigator_causality: str = "related",
    sponsor_causality: str | None = None,
    narrative: str = "Clinical narrative.",
) -> dict:
    row = {
        "case_uid": case_uid,
        "subject_id": subject_id,
        "site_id": site_id,
        "trial_id": trial_id,
        "followup_num": followup_num,
        "aware_at": aware_at,
        "meddra_pt": meddra_pt,
        "ctcae_grade": ctcae_grade,
        "seriousness": seriousness if seriousness is not None else {"hospitalization": True},
        "investigator_causality": investigator_causality,
        "sponsor_causality": sponsor_causality,
        "narrative": narrative,
    }
    if sponsor_determined_at is not None:
        row["sponsor_determined_at"] = sponsor_determined_at
    return row


def test_fail_closed_causality_flat_seriousness_and_spark_datetime() -> None:
    assert normalize_causality("Related") == "related"
    assert normalize_causality("Probably Related") == "probably_related"
    assert normalize_causality("Certain") == "certain"
    with pytest.raises(ValueError, match="Unrecognized causality"):
        normalize_causality("mystery_code")

    # Flat columns + string booleans ("false" MUST be False!) + JSON string
    flat = normalize_seriousness({"hospitalization": "true", "death": "false", "disability": 0})
    assert flat["hospitalization"] is True and flat["death"] is False and flat["disability"] is False
    from_json = normalize_seriousness({"seriousness_json": json.dumps({"life_threatening": True})})
    assert from_json["life_threatening"] is True and from_json["hospitalization"] is False
    with pytest.raises(ValueError, match="Invalid boolean"):
        normalize_seriousness({"death": "maybe"})

    # Spark TIMESTAMP returns Python datetime objects
    dt = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
    reduced = reduce_case_reports([_rep(case_uid="C-DT", aware_at=dt, investigator_causality="Probable")])
    assert reduced.is_suspected is True
    assert parse_utc_iso(reduced.initial_aware_at) == dt


def test_out_of_order_followup_monotonic_reduction_and_per_reaction_rsi() -> None:
    reports = [
        _rep(case_uid="C-OOO", followup_num=0, aware_at="2026-03-02T08:00:00+00:00", meddra_pt="Neutropenia", ctcae_grade=1, seriousness={}, narrative="Initial F0"),
        _rep(case_uid="C-OOO", followup_num=2, aware_at="2026-03-02T12:00:00+00:00", meddra_pt="Neutropenia", ctcae_grade=2, seriousness={"hospitalization": True}, narrative="Newest F2 authoritative"),
        _rep(case_uid="C-OOO", followup_num=1, aware_at="2026-03-02T10:00:00+00:00", meddra_pt="Neutropenia", ctcae_grade=3, seriousness={"medically_important": True}, narrative="Delayed F1 must not overwrite F2"),
    ]
    reduced = reduce_case_reports(reports)
    assert reduced.latest_followup_num == 2
    assert reduced.all_followup_nums == (0, 1, 2)
    assert reduced.narrative == "Newest F2 authoritative"
    assert reduced.ctcae_grade == 3
    assert reduced.seriousness["hospitalization"] is True and reduced.seriousness["medically_important"] is True

    # Multi-reaction case: Grade 3 Neutropenia (expected <=3) + Grade 2 Nausea (expected <=2) -> BOTH expected!
    # A naive case-level reducer would combine latest PT 'Nausea' with max grade 3 -> false unexpected!
    multi_rxn = run_pv_triage(
        reports=[
            _rep(case_uid="C-MULTI", followup_num=0, meddra_pt="Neutropenia", ctcae_grade=3, seriousness={"hospitalization": True}),
            _rep(case_uid="C-MULTI", followup_num=1, aware_at="2026-03-02T10:00:00+00:00", meddra_pt="Nausea", ctcae_grade=2, seriousness={"hospitalization": True}),
        ],
        ib_versions=IB_VERSIONS,
        rsi_terms=RSI_TERMS,
        iwrs_assignments=IWRS,
    )
    assert multi_rxn["pv_cases"][0]["pv_status"] == "not_susar"
    assert multi_rxn["new_iwrs_audits"] == []


def test_historical_ib_missing_ib_fail_closed_and_selective_unblinding(tmp_path: Path) -> None:
    site_dir = tmp_path / "site_vol"
    dsmb_dir = tmp_path / "dsmb_vol"
    audit_dir = tmp_path / "audit"

    reports = [
        _rep(case_uid="C-OR", meddra_pt="Myocarditis", investigator_causality="unrelated", sponsor_causality="possibly_related"),
        _rep(case_uid="C-UNREL", meddra_pt="Myocarditis", investigator_causality="unrelated", sponsor_causality="unrelated"),
        _rep(case_uid="C-EXP", meddra_pt="Neutropenia", ctcae_grade=3),
        _rep(case_uid="C-GRD", meddra_pt="Neutropenia", ctcae_grade=4),
        _rep(case_uid="C-LT", meddra_pt="Infusion related reaction", ctcae_grade=3, seriousness={"life_threatening": True}),
        # Pneumonitis is in IB-v1 ONLY for TRIAL-OTHER-999 and IB-v2 for TRIAL-ONC-402 -> unexpected under IB-v1!
        _rep(case_uid="C-IB", meddra_pt="Pneumonitis", ctcae_grade=3, narrative="Hospitalized in placebo-controlled Phase III study."),
        _rep(case_uid="C-PLB", subject_id="SUBJ-02", meddra_pt="Anaphylactic shock", ctcae_grade=4, seriousness={"life_threatening": True}),
        # Case prior to ANY effective IB (2025) -> fail closed, NO unblinding!
        _rep(case_uid="C-NOIB", aware_at="2025-12-15T00:00:00+00:00", meddra_pt="Pneumonitis", ctcae_grade=3),
    ]

    preview = preview_pv_triage(reports=reports, ib_versions=IB_VERSIONS, rsi_terms=RSI_TERMS)
    assert preview["iwrs_queries_executed"] == 0
    assert preview["summary"]["susar_candidates_requiring_unblinding"] == 5
    assert preview["summary"]["manual_review_required"] == 1

    queried_subjects: list[tuple[str, str]] = []
    iwrs_map = {(r["trial_id"], r["subject_id"]): r for r in IWRS}

    def scoped_lookup(tid: str, sid: str) -> dict | None:
        queried_subjects.append((tid, sid))
        return iwrs_map.get((tid, sid))

    res = run_pv_triage(
        reports=reports,
        ib_versions=IB_VERSIONS,
        rsi_terms=RSI_TERMS,
        iwrs_lookup_fn=scoped_lookup,
        site_output_dir=site_dir,
        dsmb_output_dir=dsmb_dir,
        audit_dir=audit_dir,
        actor="pv-01",
    )
    by_uid = {c["case_uid"]: c for c in res["pv_cases"]}

    assert by_uid["C-OR"]["pv_status"] == "susar_pending_submission"
    assert by_uid["C-UNREL"]["pv_status"] == "not_susar" and by_uid["C-UNREL"]["unblinded"] is False
    assert by_uid["C-EXP"]["pv_status"] == "not_susar" and by_uid["C-EXP"]["unblinded"] is False
    assert by_uid["C-NOIB"]["pv_status"] == "manual_review_missing_ib" and by_uid["C-NOIB"]["unblinded"] is False
    assert by_uid["C-IB"]["active_ib_version"] == "IB-v1" and by_uid["C-IB"]["is_unexpected"] is True
    assert by_uid["C-PLB"]["pv_status"] == "closed_non_investigational" and by_uid["C-PLB"]["submissions"] == []
    assert by_uid["C-PLB"]["manual_review_required"] is True

    # Scoped IWRS lookup invoked ONLY for the 5 qualifying cases (never C-UNREL, C-EXP, or C-NOIB)
    assert len(queried_subjects) == 5
    assert {a["case_uid"] for a in res["new_iwrs_audits"]} == {"C-OR", "C-GRD", "C-LT", "C-IB", "C-PLB"}
    assert verify_part11_audit_chain(res["part11_audit_chain"])[0] is True

    # Separate checksummed listings verify & tamper detection works
    site_listing = Path(res["written_listings"]["site"]["SITE-BOS-01"]["path"])
    dsmb_listing = Path(res["written_listings"]["dsmb"]["TRIAL-ONC-402"]["path"])
    assert site_listing.is_relative_to(site_dir)
    assert dsmb_listing.is_relative_to(dsmb_dir)
    assert verify_checksummed_listing(site_listing)[0] is True
    assert verify_checksummed_listing(dsmb_listing)[0] is True

    # Tampering breaks checksum verification
    orig = site_listing.read_text(encoding="utf-8")
    site_listing.write_text(orig + " ", encoding="utf-8")
    assert verify_checksummed_listing(site_listing)[0] is False
    site_listing.write_text(orig, encoding="utf-8")


def test_open_7day_retightening_late_f1_after_f2_and_post_filing_downgrade() -> None:
    # 1. Open 7_day submission MUST still re-tighten when an earlier out-of-order fatal report arrives!
    r_late = _rep(case_uid="C-RETIGHT", followup_num=1, aware_at="2026-03-13T10:00:00+00:00", seriousness={"death": True})
    s1 = run_pv_triage(reports=[r_late], ib_versions=IB_VERSIONS, rsi_terms=RSI_TERMS, iwrs_assignments=IWRS)
    assert parse_utc_iso(s1["submissions"][0]["due_at"]) == parse_utc_iso("2026-03-20T10:00:00+00:00")

    r_earlier = _rep(case_uid="C-RETIGHT", followup_num=0, aware_at="2026-03-07T10:00:00+00:00", seriousness={"life_threatening": True})
    s2 = run_pv_triage(
        reports=[r_late, r_earlier],
        ib_versions=IB_VERSIONS,
        rsi_terms=RSI_TERMS,
        iwrs_assignments=IWRS,
        existing_state={c["case_uid"]: c for c in s1["pv_cases"]},
    )
    assert parse_utc_iso(s2["submissions"][0]["due_at"]) == parse_utc_iso("2026-03-14T10:00:00+00:00")

    # 2. Late out-of-order fatal F1 arriving AFTER F2 was filed (status='acknowledged') MUST spawn follow-up!
    f0 = _rep(case_uid="C-LATEF1", followup_num=0, aware_at="2026-03-01T10:00:00+00:00", ctcae_grade=3)
    f2 = _rep(case_uid="C-LATEF1", followup_num=2, aware_at="2026-03-03T10:00:00+00:00", ctcae_grade=3)
    filed_state = run_pv_triage(reports=[f0, f2], ib_versions=IB_VERSIONS, rsi_terms=RSI_TERMS, iwrs_assignments=IWRS)
    pv_filed = filed_state["pv_cases"][0]
    pv_filed["submissions"][0]["status"] = "acknowledged"  # non-'submitted' filed synonym!

    f1_fatal = _rep(case_uid="C-LATEF1", followup_num=1, aware_at="2026-03-04T10:00:00+00:00", ctcae_grade=5, seriousness={"death": True})
    after_f1 = run_pv_triage(
        reports=[f0, f2, f1_fatal],
        ib_versions=IB_VERSIONS,
        rsi_terms=RSI_TERMS,
        iwrs_assignments=IWRS,
        existing_state={"C-LATEF1": pv_filed},
    )
    assert len(after_f1["submissions"]) == 2
    assert after_f1["submissions"][1]["submission_type"] == "followup"
    assert after_f1["submissions"][1]["report_clock"] == "7_day"

    # 3. Post-filing causality downgrade MUST preserve filed submissions and flag reassessment_review_required!
    f3_down = _rep(case_uid="C-LATEF1", followup_num=3, aware_at="2026-03-06T10:00:00+00:00", investigator_causality="unrelated", sponsor_causality="unrelated")
    downgraded = run_pv_triage(
        reports=[f0, f2, f3_down],
        ib_versions=IB_VERSIONS,
        rsi_terms=RSI_TERMS,
        iwrs_assignments=IWRS,
        existing_state={"C-LATEF1": pv_filed},
    )
    assert downgraded["pv_cases"][0]["pv_status"] == "reassessment_review_required"
    assert downgraded["pv_cases"][0]["manual_review_required"] is True
    assert len(downgraded["pv_cases"][0]["submissions"]) == 1

    # 4. Sponsor determination timestamp anchors 15-day clock under 312.32(c)(1)
    det = run_pv_triage(
        reports=[_rep(case_uid="C-DET", aware_at="2026-03-01T10:00:00+00:00", sponsor_determined_at="2026-03-04T10:00:00+00:00")],
        ib_versions=IB_VERSIONS,
        rsi_terms=RSI_TERMS,
        iwrs_assignments=IWRS,
    )
    assert parse_utc_iso(det["submissions"][0]["day0_at"]) == parse_utc_iso("2026-03-04T10:00:00+00:00")
    assert parse_utc_iso(det["submissions"][0]["due_at"]) == parse_utc_iso("2026-03-19T10:00:00+00:00")


def test_separate_volumes_path_traversal_audit_on_leak_and_cli_idempotency(tmp_path: Path) -> None:
    # Overlapping site_output_dir and dsmb_output_dir MUST raise BlindingLeakError
    with pytest.raises(BlindingLeakError, match="separate, non-overlapping"):
        run_pv_triage(
            reports=[_rep(case_uid="C-1")],
            ib_versions=IB_VERSIONS,
            rsi_terms=RSI_TERMS,
            iwrs_assignments=IWRS,
            site_output_dir=tmp_path / "shared",
            dsmb_output_dir=tmp_path / "shared" / "dsmb",
        )

    # Path traversal in site_id MUST raise ValueError
    with pytest.raises(ValueError, match="Unsafe path segment"):
        run_pv_triage(
            reports=[_rep(case_uid="C-TRAV", site_id="../../dsmb")],
            ib_versions=IB_VERSIONS,
            rsi_terms=RSI_TERMS,
            iwrs_assignments=IWRS,
        )

    # BlindingLeakError MUST STILL flush IWRS & Part 11 audits already incurred!
    leak_audit = tmp_path / "leak_audit"
    with pytest.raises(BlindingLeakError):
        run_pv_triage(
            reports=[_rep(case_uid="C-LEAK", narrative="Patient assigned to DRUG_NVX_200MG")],
            ib_versions=IB_VERSIONS,
            rsi_terms=RSI_TERMS,
            iwrs_assignments=IWRS,
            audit_dir=leak_audit,
        )
    iwrs_lines = (leak_audit / "iwrs_unblind_audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(iwrs_lines) == 1
    assert "C-LEAK" in iwrs_lines[0]

    # "placebo-controlled" is NOT a false leak, whereas standalone "PLACEBO" IS
    assert scan_blinded_payload_for_leaks({"note": "Double-blind placebo-controlled trial"}) == []
    assert "PLACEBO" in scan_blinded_payload_for_leaks({"note": "Patient received PLACEBO"})

    # CLI persists state & audit across reruns so second run produces 0 new IWRS unblinds
    batch = tmp_path / "batch"
    batch.mkdir()
    (batch / "reports.json").write_text(json.dumps([_rep(case_uid="C-CLI")]), encoding="utf-8")
    (batch / "ib_versions.json").write_text(json.dumps(IB_VERSIONS), encoding="utf-8")
    (batch / "rsi_terms.json").write_text(json.dumps(RSI_TERMS), encoding="utf-8")
    (batch / "iwrs.json").write_text(json.dumps(IWRS), encoding="utf-8")
    state_file = tmp_path / "state.json"
    cli_audit = tmp_path / "cli_audit"

    argv = [
        "--input-dir", str(batch),
        "--site-output-dir", str(tmp_path / "cli_site"),
        "--dsmb-output-dir", str(tmp_path / "cli_dsmb"),
        "--state-file", str(state_file),
        "--audit-dir", str(cli_audit),
    ]
    assert cli_main(argv) == 0
    assert state_file.is_file()
    assert len((cli_audit / "iwrs_unblind_audit.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    # Second run reuses state_file -> still exactly 1 IWRS audit row!
    assert cli_main(argv) == 0
    assert len((cli_audit / "iwrs_unblind_audit.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_uc_ddl_grants_volumes_and_per_site_row_filter() -> None:
    stmts = render_uc_blinding_ddl(catalog="hls_clinical_prod")
    joined = "\n".join(stmts)
    assert "CREATE VOLUME IF NOT EXISTS hls_clinical_prod.edc_blinded.site_line_listings" in joined
    assert "CREATE VOLUME IF NOT EXISTS hls_clinical_prod.pv_unblinded.dsmb_line_listings" in joined
    assert "GRANT USE CATALOG ON CATALOG hls_clinical_prod TO `site_safety_coordinators`" in joined
    assert "GRANT USE SCHEMA ON SCHEMA hls_clinical_prod.edc_blinded TO `site_safety_coordinators`" in joined
    assert "GRANT USAGE ON SCHEMA" not in joined
    assert "lower(ent.user_email) = lower(current_user())" in joined
    assert "GRANT SELECT, MODIFY ON TABLE hls_clinical_prod.iwrs_restricted.iwrs_unblind_audit TO `pv_unblinded_officers`" in joined
    assert "CREATE TABLE IF NOT EXISTS hls_clinical_prod.pv_unblinded.pv_ind_submissions" in joined
    assert "GRANT READ VOLUME ON VOLUME hls_clinical_prod.edc_blinded.site_line_listings TO `site_safety_coordinators`" not in joined

    with pytest.raises(ValueError):
        render_uc_blinding_ddl(catalog="bad; DROP TABLE x")


def test_round2_regressions_replay_determinism_uc_volume_multireaction_and_mock_spark() -> None:
    from blinding_guard import validate_separate_output_dirs

    # 1. Two subdirectories under the SAME Unity Catalog Volume MUST be rejected
    with pytest.raises(BlindingLeakError, match="same Unity Catalog Volume"):
        validate_separate_output_dirs(
            "/Volumes/hls_prod/edc_blinded/shared_vol/site",
            "/Volumes/hls_prod/edc_blinded/shared_vol/dsmb",
        )
    # Two distinct UC Volumes are accepted
    s_root, d_root = validate_separate_output_dirs(
        "/Volumes/hls_prod/edc_blinded/site_line_listings",
        "/Volumes/hls_prod/pv_unblinded/dsmb_line_listings",
    )
    assert s_root != d_root

    # 2. Multi-reaction cross-pollination MUST NOT trigger unblinding:
    #    Reaction A: serious, expected (Neutropenia Grade 3), unrelated
    #    Reaction B: non-serious, unexpected (Myocarditis Grade 1), related
    cross = run_pv_triage(
        reports=[
            _rep(case_uid="C-CROSS", followup_num=0, meddra_pt="Neutropenia", ctcae_grade=3, seriousness={"hospitalization": True}, investigator_causality="unrelated"),
            _rep(case_uid="C-CROSS", followup_num=1, aware_at="2026-03-02T10:00:00+00:00", meddra_pt="Myocarditis", ctcae_grade=1, seriousness={}, investigator_causality="related"),
        ],
        ib_versions=IB_VERSIONS,
        rsi_terms=RSI_TERMS,
        iwrs_assignments=IWRS,
    )
    assert cross["pv_cases"][0]["pv_status"] == "not_susar"
    assert cross["new_iwrs_audits"] == []

    # 3. Fatal receipt + later sponsor_determined_at: fresh run and restored-state replay MUST give identical deadline!
    r0_15d = _rep(case_uid="C-DETFAT", followup_num=0, aware_at="2026-03-01T10:00:00+00:00", sponsor_determined_at="2026-03-10T10:00:00+00:00", seriousness={"hospitalization": True})
    r1_fat = _rep(case_uid="C-DETFAT", followup_num=1, aware_at="2026-03-05T10:00:00+00:00", seriousness={"hospitalization": True, "death": True})
    fresh = run_pv_triage(reports=[r0_15d, r1_fat], ib_versions=IB_VERSIONS, rsi_terms=RSI_TERMS, iwrs_assignments=IWRS)
    step_a = run_pv_triage(reports=[r0_15d], ib_versions=IB_VERSIONS, rsi_terms=RSI_TERMS, iwrs_assignments=IWRS)
    replayed = run_pv_triage(
        reports=[r0_15d, r1_fat],
        ib_versions=IB_VERSIONS,
        rsi_terms=RSI_TERMS,
        iwrs_assignments=IWRS,
        existing_state={c["case_uid"]: c for c in step_a["pv_cases"]},
    )
    assert parse_utc_iso(fresh["submissions"][0]["due_at"]) == parse_utc_iso("2026-03-12T10:00:00+00:00")
    assert parse_utc_iso(replayed["submissions"][0]["due_at"]) == parse_utc_iso("2026-03-12T10:00:00+00:00")

    # 4. Part 11 chain round-tripped with Python datetime objects (as returned by Spark TIMESTAMP) still verifies!
    chain_as_dt = [
        {**row, "event_time": parse_utc_iso(row["event_time"])}
        for row in fresh["part11_audit_chain"]
    ]
    assert verify_part11_audit_chain(chain_as_dt)[0] is True

    # 5. Mock Spark test for run_pv_triage_from_tables: explicit DDL schemas, MERGE INTO, & audit flush on leak error
    class _FakeRow(dict):
        def asDict(self, recursive: bool = True) -> dict:
            return dict(self)

    class _FakeDF:
        def __init__(self, rows: list[dict], schema: str | None = None):
            self.rows = [_FakeRow(r) for r in rows]
            self.schema = schema

        def orderBy(self, col: str) -> _FakeDF:
            return _FakeDF(sorted(self.rows, key=lambda r: r[col]), self.schema)

        def collect(self) -> list[_FakeRow]:
            return list(self.rows)

        def first(self) -> tuple:
            return tuple(self.rows[0].values())

        def createOrReplaceTempView(self, name: str) -> None:
            created_views.append((name, self.schema, len(self.rows)))

    created_views: list[tuple[str, str | None, int]] = []
    executed_sql: list[str] = []

    class _FakeSpark:
        def __init__(self, report_rows: list[dict]):
            self.tables = {
                "hls_prod.edc_blinded.e2b_reports_raw": report_rows,
                "hls_prod.edc_blinded.protocol_rsi_ib": IB_VERSIONS,
                "hls_prod.edc_blinded.protocol_rsi_terms": RSI_TERMS,
                "hls_prod.pv_unblinded.pv_case_assessments": [],
                "hls_prod.pv_unblinded.pv_ind_submissions": [],
                "hls_prod.pv_unblinded.part11_pv_audit": [],
            }

        def table(self, name: str) -> _FakeDF:
            return _FakeDF(self.tables[name])

        def createDataFrame(self, rows: list[dict], schema: str | None = None) -> _FakeDF:
            assert schema is not None, "Must supply explicit schema DDL to avoid CANNOT_DETERMINE_TYPE"
            return _FakeDF(rows, schema=schema)

        def sql(self, query: str, args: dict | None = None) -> _FakeDF:
            executed_sql.append(query)
            if query.startswith("SELECT current_user()"):
                return _FakeDF([{"u": "pv.officer@pharma.example"}])
            if "subject_randomization" in query:
                assert args is not None
                hit = [r for r in IWRS if r["trial_id"] == args["tid"] and r["subject_id"] == args["sid"]]
                return _FakeDF(hit)
            return _FakeDF([])

    # Happy path with explicit schema + MERGE INTO (no overwrite)
    ok_res = run_pv_triage_from_tables(
        _FakeSpark([_rep(case_uid="C-SPK")]),
        catalog="hls_prod",
        persist_delta=True,
    )
    assert ok_res["summary"]["new_iwrs_unblinding_events"] == 1
    assert any("MERGE INTO hls_prod.iwrs_restricted.iwrs_unblind_audit" in q for q in executed_sql)
    assert any("MERGE INTO hls_prod.pv_unblinded.part11_pv_audit" in q for q in executed_sql)
    assert any("MERGE INTO hls_prod.pv_unblinded.pv_ind_submissions" in q for q in executed_sql)

    # Leak error path STILL flushes IWRS + Part 11 audits via MERGE INTO in finally!
    executed_sql.clear()
    with pytest.raises(BlindingLeakError):
        run_pv_triage_from_tables(
            _FakeSpark([_rep(case_uid="C-SPK-LEAK", narrative="Leaked DRUG_NVX_200MG in note")]),
            catalog="hls_prod",
            persist_delta=True,
        )
    assert any("MERGE INTO hls_prod.iwrs_restricted.iwrs_unblind_audit" in q for q in executed_sql)
    assert any("MERGE INTO hls_prod.pv_unblinded.part11_pv_audit" in q for q in executed_sql)
