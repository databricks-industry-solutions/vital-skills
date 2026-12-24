"""Parameterized Unity Catalog 3-schema blinding wall, separate UC volumes & Part 11 Delta DDL.

Usage:
    from uc_blinding_sql import render_uc_blinding_ddl
    stmts = render_uc_blinding_ddl(catalog="hls_clinical_prod")
"""

from __future__ import annotations

import re

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_GROUP_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _validate_ident(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid SQL identifier for {label}: {name!r}")
    return name


def _validate_group(name: str, label: str) -> str:
    if not _GROUP_RE.match(name):
        raise ValueError(f"Invalid Unity Catalog group name for {label}: {name!r}")
    return name


def render_uc_blinding_ddl(
    *,
    catalog: str,
    blinded_schema: str = "edc_blinded",
    iwrs_schema: str = "iwrs_restricted",
    pv_schema: str = "pv_unblinded",
    blinded_group: str = "site_safety_coordinators",
    unblinded_group: str = "pv_unblinded_officers",
) -> list[str]:
    """Return ordered Databricks Unity Catalog DDL implementing ICH E9 blinding separation.

    Includes:
    - Three separate schemas + two separately authorized UC Volumes (`site_line_listings`
      under `edc_blinded` and `dsmb_line_listings` under `pv_unblinded`).
    - All operational, RSI, IWRS, submission, and Part 11 Delta tables.
    - Per-site row filtering on `v_site_safety_cases` via `site_user_entitlements` joined
      to `current_user()` (preventing cross-site visibility between site coordinators).
    - Proper UC privileges (`USE CATALOG`, `USE SCHEMA`, `READ VOLUME`, `WRITE VOLUME`,
      scoped `MODIFY` on `iwrs_unblind_audit` only — never on `subject_randomization`).
    """
    cat = _validate_ident(catalog, "catalog")
    s_blind = _validate_ident(blinded_schema, "blinded_schema")
    s_iwrs = _validate_ident(iwrs_schema, "iwrs_schema")
    s_pv = _validate_ident(pv_schema, "pv_schema")
    g_blind = _validate_group(blinded_group, "blinded_group")
    g_unblind = _validate_group(unblinded_group, "unblinded_group")

    return [
        f"CREATE SCHEMA IF NOT EXISTS {cat}.{s_blind} COMMENT 'Blinded clinical EDC, E2B intake & IB RSI (no treatment_arm or SUSAR status)'",
        f"CREATE SCHEMA IF NOT EXISTS {cat}.{s_iwrs} COMMENT 'Restricted IWRS randomization vault (unblinded PV group only)'",
        f"CREATE SCHEMA IF NOT EXISTS {cat}.{s_pv} COMMENT 'Unblinded PV SUSAR assessments, 7d/15d clocks & 21 CFR Part 11 audit'",
        f"CREATE VOLUME IF NOT EXISTS {cat}.{s_blind}.site_line_listings COMMENT 'Blinded site safety line listings only (site_safety_coordinators READ)'",
        f"CREATE VOLUME IF NOT EXISTS {cat}.{s_pv}.dsmb_line_listings COMMENT 'Unblinded DSMB SUSAR line listings (pv_unblinded_officers only)'",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_blind}.subjects_blinded (
    subject_id STRING NOT NULL,
    trial_id STRING NOT NULL,
    site_id STRING NOT NULL,
    age INT,
    sex STRING,
    enrollment_date DATE,
    status STRING NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_blind}.site_user_entitlements (
    user_email STRING NOT NULL,
    site_id STRING NOT NULL,
    active BOOLEAN NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_blind}.e2b_reports_raw (
    message_id STRING NOT NULL,
    case_uid STRING NOT NULL,
    subject_id STRING NOT NULL,
    site_id STRING NOT NULL,
    trial_id STRING NOT NULL,
    followup_num INT NOT NULL,
    aware_at TIMESTAMP NOT NULL,
    sponsor_determined_at TIMESTAMP,
    meddra_pt STRING NOT NULL,
    ctcae_grade INT NOT NULL,
    seriousness_json STRING NOT NULL,
    investigator_causality STRING NOT NULL,
    sponsor_causality STRING,
    narrative STRING NOT NULL,
    ingested_at TIMESTAMP NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_blind}.safety_cases_blinded (
    case_uid STRING NOT NULL,
    subject_id STRING NOT NULL,
    site_id STRING NOT NULL,
    trial_id STRING NOT NULL,
    site_status STRING NOT NULL,
    latest_followup_num INT NOT NULL,
    meddra_pt STRING NOT NULL,
    ctcae_grade INT NOT NULL,
    is_serious BOOLEAN NOT NULL,
    seriousness_json STRING NOT NULL,
    investigator_causality STRING NOT NULL,
    sponsor_causality STRING,
    narrative STRING NOT NULL,
    updated_at TIMESTAMP NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_blind}.protocol_rsi_ib (
    ib_version STRING NOT NULL,
    trial_id STRING NOT NULL,
    effective_from TIMESTAMP NOT NULL,
    status STRING NOT NULL,
    is_active BOOLEAN NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_blind}.protocol_rsi_terms (
    ib_version STRING NOT NULL,
    trial_id STRING NOT NULL,
    meddra_pt STRING NOT NULL,
    max_expected_grade INT NOT NULL,
    fatal_expected BOOLEAN NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_iwrs}.subject_randomization (
    trial_id STRING NOT NULL,
    subject_id STRING NOT NULL,
    treatment_arm STRING NOT NULL,
    is_investigational_drug BOOLEAN NOT NULL,
    randomized_at TIMESTAMP NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_iwrs}.iwrs_unblind_audit (
    audit_id STRING NOT NULL,
    trial_id STRING NOT NULL,
    subject_id STRING NOT NULL,
    case_uid STRING NOT NULL,
    actor STRING NOT NULL,
    accessed_at TIMESTAMP NOT NULL
) USING DELTA
TBLPROPERTIES ('delta.appendOnly' = 'true')""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_pv}.pv_case_assessments (
    case_uid STRING NOT NULL,
    subject_id STRING NOT NULL,
    trial_id STRING NOT NULL,
    site_id STRING NOT NULL,
    pv_status STRING NOT NULL,
    is_serious BOOLEAN NOT NULL,
    is_suspected BOOLEAN NOT NULL,
    is_unexpected BOOLEAN,
    unblinded BOOLEAN NOT NULL,
    treatment_arm STRING,
    is_investigational_drug BOOLEAN,
    report_clock STRING,
    day0_at TIMESTAMP,
    due_at TIMESTAMP,
    latest_followup_num INT NOT NULL,
    manual_review_required BOOLEAN NOT NULL,
    updated_at TIMESTAMP NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_pv}.pv_ind_submissions (
    submission_id STRING NOT NULL,
    case_uid STRING NOT NULL,
    trial_id STRING NOT NULL,
    submission_type STRING NOT NULL,
    parent_submission_id STRING,
    sequence_num INT NOT NULL,
    report_clock STRING NOT NULL,
    day0_at TIMESTAMP NOT NULL,
    due_at TIMESTAMP NOT NULL,
    status STRING NOT NULL,
    covered_followup_nums_json STRING NOT NULL,
    covered_grade INT NOT NULL,
    covered_seriousness_json STRING NOT NULL,
    gateway_ack_id STRING,
    submitted_at TIMESTAMP,
    updated_at TIMESTAMP NOT NULL
) USING DELTA""",
        f"""CREATE TABLE IF NOT EXISTS {cat}.{s_pv}.part11_pv_audit (
    seq_id BIGINT NOT NULL,
    event_time TIMESTAMP NOT NULL,
    actor STRING NOT NULL,
    action STRING NOT NULL,
    resource_type STRING NOT NULL,
    resource_ref STRING NOT NULL,
    payload_json STRING NOT NULL,
    payload_hash STRING NOT NULL,
    prev_hash STRING NOT NULL,
    entry_hash STRING NOT NULL
) USING DELTA
TBLPROPERTIES ('delta.appendOnly' = 'true')""",
        f"""CREATE OR REPLACE VIEW {cat}.{s_blind}.v_site_safety_cases AS
SELECT
    sc.case_uid,
    sc.subject_id,
    sc.site_id,
    sc.trial_id,
    sc.site_status,
    sc.latest_followup_num,
    sc.meddra_pt,
    sc.ctcae_grade,
    sc.is_serious,
    sc.seriousness_json,
    sc.investigator_causality,
    sc.sponsor_causality,
    sc.narrative,
    sc.updated_at
FROM {cat}.{s_blind}.safety_cases_blinded sc
WHERE is_account_group_member('{g_unblind}')
   OR (
       is_account_group_member('{g_blind}')
       AND EXISTS (
           SELECT 1
           FROM {cat}.{s_blind}.site_user_entitlements ent
           WHERE ent.site_id = sc.site_id
             AND ent.active = TRUE
             AND lower(ent.user_email) = lower(current_user())
       )
   )""",
        # Explicit UC grants: site coordinators read their own site ONLY via row-filtered v_site_safety_cases
        # (never grant broad READ VOLUME on multi-site site_line_listings to site_safety_coordinators;
        # create per-site volumes if distributing exported files directly to sites)
        f"GRANT USE CATALOG ON CATALOG {cat} TO `{g_blind}`",
        f"GRANT USE SCHEMA ON SCHEMA {cat}.{s_blind} TO `{g_blind}`",
        f"GRANT SELECT ON VIEW {cat}.{s_blind}.v_site_safety_cases TO `{g_blind}`",
        f"REVOKE ALL PRIVILEGES ON VOLUME {cat}.{s_blind}.site_line_listings FROM `{g_blind}`",
        f"REVOKE ALL PRIVILEGES ON SCHEMA {cat}.{s_iwrs} FROM `{g_blind}`",
        f"REVOKE ALL PRIVILEGES ON SCHEMA {cat}.{s_pv} FROM `{g_blind}`",
        f"GRANT USE CATALOG ON CATALOG {cat} TO `{g_unblind}`",
        f"GRANT USE SCHEMA, SELECT ON SCHEMA {cat}.{s_blind} TO `{g_unblind}`",
        f"GRANT MODIFY ON TABLE {cat}.{s_blind}.safety_cases_blinded TO `{g_unblind}`",
        f"GRANT READ VOLUME, WRITE VOLUME ON VOLUME {cat}.{s_blind}.site_line_listings TO `{g_unblind}`",
        f"GRANT USE SCHEMA ON SCHEMA {cat}.{s_iwrs} TO `{g_unblind}`",
        f"GRANT SELECT ON TABLE {cat}.{s_iwrs}.subject_randomization TO `{g_unblind}`",
        f"GRANT SELECT, MODIFY ON TABLE {cat}.{s_iwrs}.iwrs_unblind_audit TO `{g_unblind}`",
        f"GRANT USE SCHEMA, SELECT, MODIFY ON SCHEMA {cat}.{s_pv} TO `{g_unblind}`",
        f"GRANT READ VOLUME, WRITE VOLUME ON VOLUME {cat}.{s_pv}.dsmb_line_listings TO `{g_unblind}`",
    ]
