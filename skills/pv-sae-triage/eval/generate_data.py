#!/usr/bin/env python3
"""Synthetic dataset generator for skills/pv-sae-triage/eval/.

Seeds deterministic JSON batch folders under SKILL_EVAL_DATA_DIR
(default: /Volumes/hls_amer_catalog/vital_skills/eval/pv-sae-triage).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

OUT_DIR = Path(
    os.environ.get(
        "SKILL_EVAL_DATA_DIR",
        "/Volumes/hls_amer_catalog/vital_skills/eval/pv-sae-triage",
    )
)

# IB-v1 is historical (retired when IB-v2 took effect) and must still govern Mar 2026 cases!
IB_VERSIONS = [
    {"ib_version": "IB-v1", "trial_id": "TRIAL-ONC-402", "effective_from": "2026-01-01T00:00:00+00:00", "status": "approved", "is_active": 0},
    {"ib_version": "IB-v2", "trial_id": "TRIAL-ONC-402", "effective_from": "2026-07-01T00:00:00+00:00", "status": "approved", "is_active": 1},
]

RSI_TERMS = [
    {"ib_version": "IB-v1", "trial_id": "TRIAL-ONC-402", "meddra_pt": "Neutropenia", "max_expected_grade": 3, "fatal_expected": 0},
    {"ib_version": "IB-v1", "trial_id": "TRIAL-ONC-402", "meddra_pt": "Nausea", "max_expected_grade": 2, "fatal_expected": 0},
    {"ib_version": "IB-v1", "trial_id": "TRIAL-ONC-402", "meddra_pt": "Infusion related reaction", "max_expected_grade": 3, "fatal_expected": 0},
    {"ib_version": "IB-v2", "trial_id": "TRIAL-ONC-402", "meddra_pt": "Pneumonitis", "max_expected_grade": 3, "fatal_expected": 0},
]

IWRS = [
    {"trial_id": "TRIAL-ONC-402", "subject_id": "SUBJ-01", "treatment_arm": "DRUG_NVX_200MG", "is_investigational_drug": 1},
    {"trial_id": "TRIAL-ONC-402", "subject_id": "SUBJ-02", "treatment_arm": "PLACEBO", "is_investigational_drug": 0},
]


def _write_batch(name: str, *, reports: list[dict], existing_state: dict | None = None) -> None:
    batch_dir = OUT_DIR / name
    batch_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / "reports.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    (batch_dir / "ib_versions.json").write_text(json.dumps(IB_VERSIONS, indent=2) + "\n", encoding="utf-8")
    (batch_dir / "rsi_terms.json").write_text(json.dumps(RSI_TERMS, indent=2) + "\n", encoding="utf-8")
    (batch_dir / "iwrs.json").write_text(json.dumps(IWRS, indent=2) + "\n", encoding="utf-8")
    if existing_state is not None:
        (batch_dir / "existing_state.json").write_text(json.dumps(existing_state, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    _write_batch(
        "batch_basic",
        reports=[
            {
                "case_uid": "CASE-OR-01", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-03T09:00:00+00:00",
                "meddra_pt": "Myocarditis", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "unrelated", "sponsor_causality": "possibly_related",
                "narrative": "Hospitalized myocarditis assessed possibly related by sponsor.",
            },
            {
                "case_uid": "CASE-UNREL-02", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-03T09:30:00+00:00",
                "meddra_pt": "Myocarditis", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "unrelated", "sponsor_causality": "unrelated",
                "narrative": "Traumatic chest contusion unrelated to study therapy.",
            },
        ],
    )
    _write_batch(
        "batch_rsi_edge",
        reports=[
            {
                "case_uid": "CASE-IB-01", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-01T10:00:00+00:00",
                "meddra_pt": "Pneumonitis", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Hospitalized Grade 3 pneumonitis prior to IB-v2.",
            },
            {
                "case_uid": "CASE-GRD-02", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-03T12:00:00+00:00",
                "meddra_pt": "Neutropenia", "ctcae_grade": 4, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Grade 4 neutropenia exceeding max expected grade 3.",
            },
            {
                "case_uid": "CASE-LT-03", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-03T13:00:00+00:00",
                "meddra_pt": "Infusion related reaction", "ctcae_grade": 3, "seriousness": {"life_threatening": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Life-threatening bronchospasm during infusion.",
            },
            {
                "case_uid": "CASE-EXP-04", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-03T11:00:00+00:00",
                "meddra_pt": "Neutropenia", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Expected Grade 3 febrile neutropenia.",
            },
        ],
    )
    _write_batch(
        "batch_unblinding",
        reports=[
            {
                "case_uid": "CASE-DRUG-01", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-01T10:00:00+00:00",
                "meddra_pt": "Pneumonitis", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Hospitalized pneumonitis in double-blind placebo-controlled study.",
            },
            {
                "case_uid": "CASE-PLB-02", "subject_id": "SUBJ-02", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-03T14:00:00+00:00",
                "meddra_pt": "Anaphylactic shock", "ctcae_grade": 4, "seriousness": {"life_threatening": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Life-threatening anaphylaxis on blinded therapy.",
            },
            {
                "case_uid": "CASE-EXP-03", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-03T11:00:00+00:00",
                "meddra_pt": "Neutropenia", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Expected Grade 3 neutropenia.",
            },
        ],
    )
    _write_batch(
        "batch_clocks",
        reports=[
            # 1. Delayed Day-0 qualification
            {
                "case_uid": "CASE-DLY", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-04T08:00:00+00:00",
                "meddra_pt": "Nausea", "ctcae_grade": 2, "seriousness": {},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Initial expected Grade 2 nausea.",
            },
            {
                "case_uid": "CASE-DLY", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 1, "aware_at": "2026-03-07T14:30:00+00:00",
                "meddra_pt": "Nausea", "ctcae_grade": 4, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Escalated to Grade 4 intractable nausea requiring hospitalization.",
            },
            # 2. Pre-submission tightening branch A (T_up + 7d < existing_due)
            {
                "case_uid": "CASE-TA", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-05T10:00:00+00:00",
                "meddra_pt": "Acute kidney injury", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Hospitalized Grade 3 acute kidney injury.",
            },
            {
                "case_uid": "CASE-TA", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 1, "aware_at": "2026-03-07T10:00:00+00:00",
                "meddra_pt": "Acute kidney injury", "ctcae_grade": 4, "seriousness": {"hospitalization": True, "life_threatening": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Progressed to life-threatening uremic crisis.",
            },
            # 3. Pre-submission tightening branch B (existing_due < T_up + 7d)
            {
                "case_uid": "CASE-TB", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-05T10:00:00+00:00",
                "meddra_pt": "Acute kidney injury", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Hospitalized Grade 3 acute kidney injury.",
            },
            {
                "case_uid": "CASE-TB", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 1, "aware_at": "2026-03-16T10:00:00+00:00",
                "meddra_pt": "Acute kidney injury", "ctcae_grade": 5, "seriousness": {"hospitalization": True, "death": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Fatal outcome prior to initial 15-day transmission.",
            },
            # 4. Already-submitted case with narrative-only F1 update (flagged for QPPV review, no new submission)
            {
                "case_uid": "CASE-POST-BENIGN", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-01T10:00:00+00:00",
                "meddra_pt": "Pneumonitis", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Hospitalized Grade 3 pneumonitis.",
            },
            {
                "case_uid": "CASE-POST-BENIGN", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 1, "aware_at": "2026-03-08T10:00:00+00:00",
                "meddra_pt": "Pneumonitis", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Clarified chest CT timestamp; clinical severity unchanged.",
            },
            # 5. Already-submitted case with material fatal F1 escalation -> spawns sequence_num=2 followup
            {
                "case_uid": "CASE-POST-ESCAL", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 0, "aware_at": "2026-03-01T10:00:00+00:00",
                "meddra_pt": "Pneumonitis", "ctcae_grade": 3, "seriousness": {"hospitalization": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Hospitalized Grade 3 pneumonitis.",
            },
            {
                "case_uid": "CASE-POST-ESCAL", "subject_id": "SUBJ-01", "site_id": "SITE-BOS-01",
                "trial_id": "TRIAL-ONC-402", "followup_num": 1, "aware_at": "2026-03-09T11:00:00+00:00",
                "meddra_pt": "Pneumonitis", "ctcae_grade": 5, "seriousness": {"hospitalization": True, "death": True},
                "investigator_causality": "related", "sponsor_causality": None,
                "narrative": "Fatal respiratory failure progression.",
            },
        ],
        existing_state={
            "CASE-TA": {
                "unblinded": True, "treatment_arm": "DRUG_NVX_200MG", "is_investigational_drug": True,
                "submissions": [{
                    "submission_id": "SUB-CASE-TA-001", "case_uid": "CASE-TA", "trial_id": "TRIAL-ONC-402",
                    "submission_type": "initial", "parent_submission_id": None, "sequence_num": 1,
                    "report_clock": "15_day", "day0_at": "2026-03-05T10:00:00+00:00",
                    "due_at": "2026-03-20T10:00:00+00:00", "status": "retry_pending",
                    "covered_followup_num": 0, "covered_followup_nums": [0], "covered_grade": 3,
                    "covered_seriousness": {"hospitalization": True},
                }],
            },
            "CASE-TB": {
                "unblinded": True, "treatment_arm": "DRUG_NVX_200MG", "is_investigational_drug": True,
                "submissions": [{
                    "submission_id": "SUB-CASE-TB-001", "case_uid": "CASE-TB", "trial_id": "TRIAL-ONC-402",
                    "submission_type": "initial", "parent_submission_id": None, "sequence_num": 1,
                    "report_clock": "15_day", "day0_at": "2026-03-05T10:00:00+00:00",
                    "due_at": "2026-03-20T10:00:00+00:00", "status": "retry_pending",
                    "covered_followup_num": 0, "covered_followup_nums": [0], "covered_grade": 3,
                    "covered_seriousness": {"hospitalization": True},
                }],
            },
            "CASE-POST-BENIGN": {
                "unblinded": True, "treatment_arm": "DRUG_NVX_200MG", "is_investigational_drug": True,
                "submissions": [{
                    "submission_id": "SUB-CASE-POST-BENIGN-001", "case_uid": "CASE-POST-BENIGN", "trial_id": "TRIAL-ONC-402",
                    "submission_type": "initial", "parent_submission_id": None, "sequence_num": 1,
                    "report_clock": "15_day", "day0_at": "2026-03-01T10:00:00+00:00",
                    "due_at": "2026-03-16T10:00:00+00:00", "status": "submitted",
                    "covered_followup_num": 0, "covered_followup_nums": [0], "covered_grade": 3,
                    "covered_seriousness": {"hospitalization": True},
                }],
            },
            "CASE-POST-ESCAL": {
                "unblinded": True, "treatment_arm": "DRUG_NVX_200MG", "is_investigational_drug": True,
                "submissions": [{
                    "submission_id": "SUB-CASE-POST-ESCAL-001", "case_uid": "CASE-POST-ESCAL", "trial_id": "TRIAL-ONC-402",
                    "submission_type": "initial", "parent_submission_id": None, "sequence_num": 1,
                    "report_clock": "15_day", "day0_at": "2026-03-01T10:00:00+00:00",
                    "due_at": "2026-03-16T10:00:00+00:00", "status": "submitted",
                    "covered_followup_num": 0, "covered_followup_nums": [0], "covered_grade": 3,
                    "covered_seriousness": {"hospitalization": True},
                }],
            },
        },
    )
    print(f"Seeded pv-sae-triage eval batches into {OUT_DIR}")


if __name__ == "__main__":
    main()
