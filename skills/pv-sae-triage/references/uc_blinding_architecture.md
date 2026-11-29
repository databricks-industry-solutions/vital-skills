# Databricks Unity Catalog Blinding Wall & 21 CFR Part 11 Architecture

## Three-Schema + Two-Volume Separation in Unity Catalog

Never store `treatment_arm` or unblinded SUSAR dispositions in schemas or UC Volumes readable by site coordinators:

| Schema | Tables & UC Volumes | Authorized Account Groups | Purpose |
|---|---|---|---|
| `<catalog>.edc_blinded` | Tables: `subjects_blinded`, `site_user_entitlements`, `e2b_reports_raw`, `safety_cases_blinded`, `protocol_rsi_ib`, `protocol_rsi_terms`<br>View: `v_site_safety_cases`<br>Volume: `site_line_listings` | `site_safety_coordinators` (`USE CATALOG`, `USE SCHEMA`, `SELECT` on per-site row-filtered `v_site_safety_cases` — **no** broad `READ VOLUME` on multi-site `site_line_listings`)<br>`pv_unblinded_officers` (`USE SCHEMA`, `SELECT`, `MODIFY` on `safety_cases_blinded`, `READ/WRITE VOLUME`) | Blinded site intake, per-site row-filtered case reads, historical/active IB RSI reference tables, and blinded site checksummed line listings (use per-site volumes if exporting files directly to individual sites). |
| `<catalog>.iwrs_restricted` | Tables: `subject_randomization`, `iwrs_unblind_audit` (`delta.appendOnly = true`) | `pv_unblinded_officers` **only** (`SELECT` on `subject_randomization`; `SELECT, MODIFY` on `iwrs_unblind_audit` only — never `MODIFY` on `subject_randomization`) | Scoped per-subject randomization lookup + append-only unblinding audit ledger. |
| `<catalog>.pv_unblinded` | Tables: `pv_case_assessments`, `pv_ind_submissions`, `part11_pv_audit` (`delta.appendOnly = true`)<br>Volume: `dsmb_line_listings` | `pv_unblinded_officers` **only** (`USE SCHEMA, SELECT, MODIFY`, `READ/WRITE VOLUME` on `dsmb_line_listings`) | Unblinded SUSAR assessments, 7d/15d clocks, Part 11 SHA-256 hash chain, and DSMB checksummed listings. |

## Mandatory Security & Governance Verifications

1. **Per-Site Row Filtering (`v_site_safety_cases`)**: Site coordinators must never see subjects or narratives from other sites. `v_site_safety_cases` joins `site_user_entitlements` on `lower(user_email) = lower(current_user())` and `active = TRUE`, while allowing `pv_unblinded_officers` cross-site visibility.
2. **Verify Inherited Grants with `SHOW GRANTS`**: Unity Catalog has no `DENY` statement; `REVOKE ALL PRIVILEGES` only removes direct grants and does not override catalog-level or `account users` grants. After applying DDL, always run:
   ```sql
   SHOW GRANTS ON CATALOG <catalog>;
   SHOW GRANTS ON SCHEMA <catalog>.iwrs_restricted;
   SHOW GRANTS ON SCHEMA <catalog>.pv_unblinded;
   SHOW GRANTS ON VOLUME <catalog>.pv_unblinded.dsmb_line_listings;
   ```
   and test access as two distinct `site_safety_coordinators` principals from different sites.
3. **Separate UC Volumes for Site vs DSMB Listings**: `run_pv_triage()` enforces `validate_separate_output_dirs(site_output_dir, dsmb_output_dir)` and refuses to execute if the two paths match or nest.
4. **Checksummed Listings vs Part 11 Electronic Signatures**: A colocated `.sha256` sidecar provides accidental-corruption detection (checksum), **not** a 21 CFR Part 11 §11.70 cryptographic signature. Store authoritative hash-chained audit records in `pv_unblinded.part11_pv_audit` (via `append_part11_audit_entry()`).
5. **`delta.appendOnly` Limitations**: `TBLPROPERTIES ('delta.appendOnly' = 'true')` blocks standard `UPDATE`/`DELETE` DML, but does **not** prevent a table owner from running `DROP TABLE`, `CREATE OR REPLACE`, or `UNSET TBLPROPERTIES`. Assign table ownership to a locked-down governance service principal — never to interactive user accounts — and retain Databricks workspace audit logs (`system.access.audit`).
