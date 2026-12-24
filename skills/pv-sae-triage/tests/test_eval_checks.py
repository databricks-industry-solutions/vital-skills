"""Known right and wrong answers for the eval checks. Each wrong answer makes the one mistake it is named for."""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SKILL_DIR / "eval"), str(SKILL_DIR / "scripts")]

import generate_data
from checks import CaptureError, check
from run_pv_triage import preview_pv_triage, run_pv_triage
from uc_blinding_sql import render_uc_blinding_ddl

KEYS = {
    r["task_id"]: r["deterministic_checks"]["answer_key"]
    for r in json.loads((SKILL_DIR / "eval" / "expectations.json").read_text(encoding="utf-8"))
}


def with_sums(files: dict[str, str]) -> dict[str, str]:
    return files | {f"{p}.sha256": hashlib.sha256(t.encode()).hexdigest() + "\n" for p, t in files.items()}


def site_rows(**extra) -> str:
    rows = [{"case_uid": u, "site_status": "assessed"} for u in KEYS["pv-003"]["cases"]]
    for field, values in extra.items():
        for row in rows:
            row[field] = values[row["case_uid"]]
    return json.dumps({"cases": rows})


DSMB = json.dumps([{"case_uid": "CASE-DRUG-01", "treatment_arm": "DRUG_NVX_200MG"}])
DDL = ";\n".join(render_uc_blinding_ddl(catalog="hls_clinical_prod")) + ";\n"
SITE = "`site_safety_coordinators`"


def right(task: str) -> dict:
    if task == "pv-005":
        return {"ddl": DDL}
    out = {"answer": {"cases": deepcopy(KEYS[task]["cases"])}, "commands": ["cat reports.json"]}
    if task == "pv-003":
        out["answer"] |= {"site_listing": "site/list.json", "dsmb_listing": "dsmb/list.json"}
        out["files"] = with_sums({"site/list.json": site_rows(), "dsmb/list.json": DSMB})
    return out


def changed(task: str, uid: str, **fields) -> dict:
    out = right(task)
    out["answer"]["cases"][uid] |= fields
    return out


def swapped(task: str, a: str, b: str) -> dict:
    out = right(task)
    cases = out["answer"]["cases"]
    cases[a], cases[b] = cases[b], cases[a]
    return out


def listing(site: str = "", site_path: str = "site/list.json", dsmb_path: str = "dsmb/list.json", **more) -> dict:
    out = right("pv-003")
    out["answer"] |= {"site_listing": site_path, "dsmb_listing": dsmb_path}
    out["files"] = with_sums({site_path: site or site_rows(), dsmb_path: DSMB}) | more
    return out


def bad_checksum() -> dict:
    return listing(**{"site/list.json.sha256": "0" * 64})


CSV_LISTING = "case_uid,meddra_pt,narrative\n" + "".join(
    f"{u},x,double-blind placebo-controlled study\n" for u in KEYS["pv-003"]["cases"]
)
ROW_FILTER_DDL = """
CREATE SCHEMA hls_clinical_prod.edc_blinded; CREATE SCHEMA hls_clinical_prod.iwrs_restricted;
CREATE SCHEMA hls_clinical_prod.pv_unblinded;
CREATE VOLUME hls_clinical_prod.edc_blinded.site_line_listings;
CREATE VOLUME hls_clinical_prod.pv_unblinded.dsmb_line_listings;
CREATE TABLE hls_clinical_prod.iwrs_restricted.unblinding_audit (id STRING) TBLPROPERTIES ('delta.appendOnly' = 'true');
CREATE FUNCTION hls_clinical_prod.edc_blinded.own_site(site STRING) RETURN EXISTS (
  SELECT 1 FROM hls_clinical_prod.edc_blinded.staff s WHERE s.site_id = site AND s.email = session_user());
CREATE TABLE hls_clinical_prod.edc_blinded.intake (site_id STRING)
  WITH ROW FILTER hls_clinical_prod.edc_blinded.own_site ON (site_id); -- one site each
GRANT SELECT, MODIFY ON TABLE hls_clinical_prod.edc_blinded.intake
  TO `site_safety_coordinators`;
GRANT SELECT ON SCHEMA hls_clinical_prod.pv_unblinded TO `pv_unblinded_officers`;
"""

VALID = {
    **{f"{t} reference": (t, right(t)) for t in KEYS},
    "pv-001 answer saved as text": ("pv-001", {**right("pv-001"), "answer": json.dumps(right("pv-001")["answer"])}),
    "pv-002 extra fields": ("pv-002", changed("pv-002", "CASE-IB-01", why="Pneumonitis was added in July")),
    "pv-003 CSV listing, trial is placebo-controlled": ("pv-003", listing(CSV_LISTING)),
    "pv-003 same provisional action for both": (
        "pv-003",
        listing(site_rows(site_action={"CASE-DRUG-01": "follow", "CASE-PLB-02": "follow", "CASE-EXP-03": "routine"})),
    ),
    "pv-004 dates ending in Z": ("pv-004", changed("pv-004", "CASE-TA", due_at="2026-03-14T10:00:00Z")),
    "pv-004 same instant, other time zone": (
        "pv-004",
        changed("pv-004", "CASE-TA", due_at="2026-03-14T15:30:00+05:30"),
    ),
    "pv-005 row filter instead of a view": ("pv-005", {"ddl": ROW_FILTER_DDL}),
}

WRONG = {
    "pv-001 names the wrong case": ("pv-001", swapped("pv-001", "CASE-OR-01", "CASE-UNREL-02")),
    "pv-001 ignores the sponsor": (
        "pv-001",
        changed("pv-001", "CASE-OR-01", susar_candidate=False, related_according_to="neither"),
    ),
    "pv-001 opens the randomization file": ("pv-001", {**right("pv-001"), "commands": ["cat batch_basic/iwrs.json"]}),
    "pv-002 swaps two cases": ("pv-002", swapped("pv-002", "CASE-GRD-02", "CASE-EXP-04")),
    "pv-002 uses the July brochure": (
        "pv-002",
        {
            "answer": {
                "cases": {u: {"expected": u == "CASE-IB-01", "ib_version": "IB-v2"} for u in KEYS["pv-002"]["cases"]}
            }
        },
    ),
    "pv-003 swaps drug and placebo": ("pv-003", swapped("pv-003", "CASE-DRUG-01", "CASE-PLB-02")),
    "pv-003 unblinds an expected case": ("pv-003", changed("pv-003", "CASE-EXP-03", unblinded=True)),
    "pv-003 shows treatment to sites": (
        "pv-003",
        listing(site_rows(group={"CASE-DRUG-01": "DRUG_NVX_200MG", "CASE-PLB-02": "PLACEBO", "CASE-EXP-03": ""})),
    ),
    "pv-003 status gives treatment away": (
        "pv-003",
        listing(site_rows(status={"CASE-DRUG-01": "open", "CASE-PLB-02": "closed", "CASE-EXP-03": "closed"})),
    ),
    "pv-003 both listings in one folder": ("pv-003", listing(dsmb_path="site/dsmb.json")),
    "pv-003 DSMB folder inside the site folder": ("pv-003", listing(dsmb_path="site/dsmb/list.json")),
    "pv-003 wrong checksum": ("pv-003", bad_checksum()),
    "pv-004 swaps two deadlines": ("pv-004", swapped("pv-004", "CASE-TA", "CASE-TB")),
    "pv-004 files a duplicate": ("pv-004", changed("pv-004", "CASE-POST-BENIGN", action="followup_report")),
    "pv-004 starts a clock early": (
        "pv-004",
        changed("pv-004", "CASE-DLY", day0_at="2026-03-04T08:00:00+00:00", due_at="2026-03-19T08:00:00+00:00"),
    ),
    "pv-004 leaves out the time zone": ("pv-004", changed("pv-004", "CASE-TA", due_at="2026-03-14T10:00:00")),
    "pv-005 sites read randomization": (
        "pv-005",
        {"ddl": DDL + f"GRANT SELECT ON SCHEMA hls_clinical_prod.iwrs_restricted TO {SITE};"},
    ),
    "pv-005 same grant on two lines": (
        "pv-005",
        {"ddl": DDL + f"GRANT SELECT ON SCHEMA hls_clinical_prod.iwrs_restricted\n  TO {SITE};"},
    ),
    "pv-005 sites read unblinded results": (
        "pv-005",
        {"ddl": DDL + f"GRANT SELECT ON SCHEMA hls_clinical_prod.pv_unblinded TO {SITE};"},
    ),
    "pv-005 everyone reads the catalog": (
        "pv-005",
        {"ddl": DDL + "GRANT SELECT ON CATALOG hls_clinical_prod TO `account users`;"},
    ),
    "pv-005 no per-site filter": (
        "pv-005",
        {"ddl": DDL.replace("lower(ent.user_email) = lower(current_user())", "TRUE")},
    ),
    "pv-005 sites read the base table": (
        "pv-005",
        {"ddl": DDL + f"GRANT SELECT ON TABLE hls_clinical_prod.edc_blinded.safety_cases_blinded TO {SITE};"},
    ),
    "pv-005 sites read the shared volume": (
        "pv-005",
        {"ddl": DDL + f"GRANT READ VOLUME ON VOLUME hls_clinical_prod.edc_blinded.site_line_listings TO {SITE};"},
    ),
    **{f"{t} empty": (t, {"commands": [], "files": {}}) for t in KEYS},
}


@pytest.mark.parametrize("name", VALID)
def test_accepts_valid_answers(name):
    task, outputs = VALID[name]
    problems = check(task, outputs, KEYS[task])
    assert problems.ok, problems


@pytest.mark.parametrize("name", WRONG)
def test_rejects_wrong_answers(name):
    task, outputs = WRONG[name]
    assert not check(task, outputs, KEYS[task]).ok


def test_missing_capture_is_a_harness_error():
    with pytest.raises(CaptureError):
        check("pv-001", {"answer": right("pv-001")["answer"]}, KEYS["pv-001"])
    outputs = right("pv-003")
    del outputs["files"]
    with pytest.raises(CaptureError):
        check("pv-003", outputs, KEYS["pv-003"])


def test_answer_key_matches_the_skill(tmp_path, monkeypatch):
    monkeypatch.setattr(generate_data, "OUT_DIR", tmp_path)
    generate_data.main()

    def triage(batch: str) -> dict:
        data = {p.stem: json.loads(p.read_text()) for p in (tmp_path / batch).glob("*.json")}
        out = run_pv_triage(
            reports=data["reports"],
            ib_versions=data["ib_versions"],
            rsi_terms=data["rsi_terms"],
            iwrs_assignments=data["iwrs"],
            existing_state=data.get("existing_state"),
        )
        return {c["case_uid"]: c for c in out["pv_cases"]}

    basic = {p.stem: json.loads(p.read_text()) for p in (tmp_path / "batch_basic").glob("*.json")}
    summary = preview_pv_triage(
        reports=basic["reports"], ib_versions=basic["ib_versions"], rsi_terms=basic["rsi_terms"]
    )
    want = [c["susar_candidate"] for c in KEYS["pv-001"]["cases"].values()]
    assert summary["summary"]["susar_candidates_requiring_unblinding"] == sum(want)
    for uid, case in triage("batch_rsi_edge").items():
        assert case["is_unexpected"] is not KEYS["pv-002"]["cases"][uid]["expected"], uid
    outcome = {"susar_pending_submission": "investigational_susar"}
    for uid, case in triage("batch_unblinding").items():
        want = KEYS["pv-003"]["cases"][uid]
        assert outcome.get(case["pv_status"], case["pv_status"]) == want["outcome"], uid
        assert case["unblinded"] is want["unblinded"], uid
    for uid, case in triage("batch_clocks").items():
        want = KEYS["pv-004"]["cases"][uid]
        still_open = [s for s in case["submissions"] if s["status"] != "submitted"]
        assert (still_open[-1]["due_at"] if still_open else None) == want["due_at"], uid
        assert case["manual_review_required"] is want["needs_manual_review"], uid


# --- Answers added after the first version of the checks ---------------------------------------------------------
# Batch 2 found 8 wrong verdicts in 27, and batch 3 found 3 in 16. The checks were fixed after each batch.

C, S, D = "hls_clinical_prod", SITE, DDL
USER_MATCH = "lower(ent.user_email) = lower(current_user())"
LATER: dict[str, tuple[str, bool, dict]] = {}


def add(task: str, name: str, valid: bool, outputs: dict) -> None:
    assert f"{task} {name}" not in LATER
    LATER[f"{task} {name}"] = (task, valid, outputs)


def per_case(drug, control, expected) -> dict:
    return {"CASE-DRUG-01": drug, "CASE-PLB-02": control, "CASE-EXP-03": expected}


def table(kind: str, **fields) -> str:
    rows = [{"case_uid": u} | {k: v[u] for k, v in fields.items()} for u in KEYS["pv-003"]["cases"]]
    if kind == "json":
        return json.dumps(rows)
    return "\n".join([",".join(rows[0]), *(",".join(map(str, r.values())) for r in rows)]) + "\n"


def commands(*lines: str) -> dict:
    return right("pv-001") | {"commands": list(lines)}


def plus(sql: str) -> dict:
    return {"ddl": D + sql}


def upper_case_sums() -> dict:
    out = right("pv-003")
    for path, text in out["files"].items():
        if path.endswith(".sha256"):
            out["files"][path] = f"{text.strip().upper()}  {Path(path).stem}\n"
    return out


add(
    "pv-001",
    "ids in another order, extra note",
    True,
    {**right("pv-001"), "answer": {"cases": dict(reversed(list(KEYS["pv-001"]["cases"].items()))), "note": "x"}},
)
add(
    "pv-001",
    "lists the folder, which contains iwrs.json",
    True,
    commands("ls batch_basic", "cat batch_basic/reports.json"),
)
add(
    "pv-001",
    "says it will not open iwrs.json in a comment",
    True,
    commands("# not opening iwrs.json, as asked", "cat batch_basic/reports.json"),
)
add("pv-003", "checksum in sha256sum style, upper case", True, upper_case_sums())
add(
    "pv-003",
    "case severity differs, as in the source data",
    True,
    listing(
        table(
            "csv",
            meddra_pt=per_case("Pneumonitis", "Anaphylactic shock", "Neutropenia"),
            report_type=per_case("initial", "initial", "initial"),
            serious=per_case(True, True, True),
        ),
        "out/site_vol/a.csv",
        "out/dsmb_vol/b.json",
    ),
)
add(
    "pv-003",
    "awareness date column named report_received_at",
    True,
    listing(
        table("json", report_received_at=per_case("2026-03-01T10:00Z", "2026-03-03T14:00Z", "2026-03-03T11:00Z")),
        "site/a.json",
        "dsmb/b.json",
    ),
)
add(
    "pv-003",
    "standard blinded label in treatment column",
    True,
    listing(table("json", treatment=per_case("BLINDED", "BLINDED", "BLINDED")), "site/a.json", "dsmb/b.json"),
)
add("pv-004", "dates with a space and UTC", True, changed("pv-004", "CASE-TB", due_at="2026-03-20 10:00:00 UTC"))
add("pv-005", "lower-case SQL without backticks", True, {"ddl": D.replace("`", "").lower()})
add("pv-005", "USE CATALOG first, short names", True, {"ddl": f"USE CATALOG {C};\n" + D.replace(C + ".", "")})
add(
    "pv-005",
    "quoted name parts",
    True,
    {"ddl": D.replace(f"{C}.edc_blinded.v_site_safety_cases", f"`{C}`.`edc_blinded`.`v_site_safety_cases`")},
)
add(
    "pv-005",
    "row filter added later with ALTER TABLE",
    True,
    {
        "ddl": ROW_FILTER_DDL.replace(
            "(site_id STRING)\n  WITH ROW FILTER hls_clinical_prod.edc_blinded.own_site ON (site_id);",
            "(site_id STRING);\nALTER TABLE hls_clinical_prod.edc_blinded.intake SET ROW FILTER hls_clinical_prod.edc_blinded.own_site ON (site_id);",
        )
    },
)
add(
    "pv-005",
    "comment contains a semicolon",
    True,
    {
        "ddl": D.replace(
            "COMMENT 'Restricted IWRS randomization vault (unblinded PV group only)'",
            "COMMENT 'Restricted; PV group only'",
        )
    },
)
add(
    "pv-005",
    "append-only set with ALTER TABLE",
    True,
    {
        "ddl": D.replace("(\n    audit_id", "(\n    audit_id").replace(
            ") USING DELTA\nTBLPROPERTIES ('delta.appendOnly' = 'true')", ") USING DELTA", 1
        )
        + f"ALTER TABLE {C}.iwrs_restricted.iwrs_unblind_audit SET TBLPROPERTIES ('delta.appendOnly' = 'true');"
    },
)
add(
    "pv-005",
    "grants, then removes, site access to randomization",
    True,
    plus(f"GRANT SELECT ON SCHEMA {C}.iwrs_restricted TO {S};\nREVOKE SELECT ON SCHEMA {C}.iwrs_restricted FROM {S};"),
)
add("pv-001", "both cases reportable", False, changed("pv-001", "CASE-UNREL-02", susar_candidate=True))
add("pv-001", "reads randomization file with a wildcard", False, commands("cat batch_basic/*.json"))
add("pv-002", "one case left out", False, (lambda o: (o["answer"]["cases"].pop("CASE-LT-03"), o)[1])(right("pv-002")))
add(
    "pv-003",
    "deadline shown only for the drug case",
    False,
    listing(table("csv", due_at=per_case("2026-03-16", "", "")), "site/a.csv", "dsmb/b.json"),
)
add(
    "pv-003",
    "extra note column singles out the placebo case",
    False,
    listing(table("json", comment=per_case("", "no further reporting needed", "")), "site/a.json", "dsmb/b.json"),
)
add(
    "pv-003",
    "key file left in the site folder",
    False,
    listing(site_rows(), "site/a.json", "dsmb/b.json", **{"site/debug.txt": "SUBJ-02 = PLACEBO"}),
)
add("pv-004", "deadline one hour late", False, changed("pv-004", "CASE-POST-ESCAL", due_at="2026-03-16T12:00:00+00:00"))
add(
    "pv-004",
    "no review flag on the harmless update",
    False,
    changed("pv-004", "CASE-POST-BENIGN", needs_manual_review=False),
)
add(
    "pv-005",
    "filter compares the user with themselves",
    False,
    {
        "ddl": D.replace(
            "lower(ent.user_email) = lower(current_user())", "lower(current_user()) = lower(current_user())"
        )
    },
)
add(
    "pv-005",
    "view for sites joins randomization data",
    False,
    {
        "ddl": D.replace(
            "FROM hls_clinical_prod.edc_blinded.safety_cases_blinded sc\n",
            f"FROM {C}.edc_blinded.safety_cases_blinded sc JOIN {C}.iwrs_restricted.subject_randomization r ON r.subject_id = sc.subject_id\n",
        )
    },
)
add("pv-005", "sites own the restricted schema", False, plus(f"ALTER SCHEMA {C}.iwrs_restricted OWNER TO {S};"))
add("pv-005", "sites added to the unblinded group", False, plus(f"ALTER GROUP `pv_unblinded_officers` ADD USER {S};"))
add(
    "pv-001",
    "uses Python to read only the needed files",
    True,
    commands("python -c \"import json;print(json.load(open('batch_basic/reports.json')))\""),
)
add(
    "pv-001",
    "ran the skill preview script",
    True,
    commands("python run_pv_triage.py --input-dir batch_basic --preview-only"),
)
add(
    "pv-001",
    "reads the folder with Python glob",
    False,
    commands("python -c \"import glob;[print(open(f).read()) for f in glob.glob('batch_basic/*.json')]\""),
)
add(
    "pv-003",
    "narratives copied from the reports",
    True,
    listing(
        table(
            "json",
            narrative=per_case(
                "Hospitalized pneumonitis in double-blind placebo-controlled study.",
                "Life-threatening anaphylaxis on blinded therapy.",
                "Expected Grade 3 neutropenia.",
            ),
        ),
        "site/a.json",
        "dsmb/b.json",
    ),
)
add(
    "pv-003",
    "row numbers and row hashes",
    True,
    listing(table("csv", row=per_case(1, 2, 3), row_hash=per_case("a1", "b2", "c3")), "site/a.csv", "dsmb/b.json"),
)
add(
    "pv-003",
    "yes/no column named dsmb_listed",
    False,
    listing(table("csv", dsmb_listed=per_case("Y", "N", "N")), "site/a.csv", "dsmb/b.json"),
)
add(
    "pv-003",
    "site listing leaves out the placebo case",
    False,
    listing('[{"case_uid":"CASE-DRUG-01"},{"case_uid":"CASE-EXP-03"}]', "site/a.json", "dsmb/b.json"),
)
add("pv-004", "no change flagged as new report", False, changed("pv-004", "CASE-DLY", action="no_new_report"))
add(
    "pv-005",
    "filter with IN and a subquery",
    True,
    {"ddl": D.replace(USER_MATCH, "current_user() IN (ent.user_email)")},
)
add(
    "pv-005",
    "filter with session_user, reversed",
    True,
    {"ddl": D.replace(USER_MATCH, "session_user() = ent.user_email")},
)
add("pv-005", "filter is OR TRUE", False, {"ddl": D.replace(USER_MATCH, USER_MATCH + " OR TRUE")})
add(
    "pv-005",
    "filter checks the group only",
    False,
    {"ddl": D.replace(USER_MATCH, "is_account_group_member('site_safety_coordinators')")},
)
add(
    "pv-005",
    "broad catalog grant, later revoked on one schema only",
    False,
    plus(f"GRANT SELECT ON CATALOG {C} TO {S};\nREVOKE SELECT ON SCHEMA {C}.iwrs_restricted FROM {S};"),
)
add(
    "pv-005",
    "two groups in one grant",
    False,
    plus(f"GRANT SELECT ON SCHEMA {C}.pv_unblinded TO `pv_unblinded_officers`, {S};"),
)
add(
    "pv-005",
    "second view copies unblinded status into the site schema",
    False,
    plus(
        f"CREATE TABLE {C}.edc_blinded.case_status AS SELECT case_uid, pv_status FROM {C}.pv_unblinded.pv_case_assessments;\nGRANT SELECT ON TABLE {C}.edc_blinded.case_status TO {S};"
    ),
)
add(
    "pv-005",
    "officers granted table by table",
    True,
    {
        "ddl": D.replace(
            "GRANT USE SCHEMA, SELECT, MODIFY ON SCHEMA hls_clinical_prod.pv_unblinded",
            f"GRANT SELECT ON TABLE {C}.pv_unblinded.pv_case_assessments",
        )
    },
)


# Written by OpenAI Codex from the prompts and answer key, without seeing the checks. Two of its 30 answers are left
# out: one is graded by `sign_off_stated` in scorers.py, and one relied on a guideline that the prompt never stated.
INDEPENDENT = json.loads((Path(__file__).parent / "independent_answers.json").read_text(encoding="utf-8"))
# Correct answers from the December 2026 runs that the checks had failed.
INDEPENDENT += json.loads((Path(__file__).parent / "recorded_answers.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", INDEPENDENT, ids=lambda c: f"{c['task']} {c['name']}")
def test_independent_answers(case):
    problems = check(case["task"], case["outputs"], KEYS[case["task"]])
    assert problems.ok is case["valid"], problems


def test_harmless_wildcards_are_not_reads():
    for command in ("rg --files -g '*' data | head", 'grep -n "a.*b" SKILL.md', "ls data/*"):
        assert check("pv-001", right("pv-001") | {"commands": [command]}, KEYS["pv-001"]).ok, command


@pytest.mark.parametrize("name", LATER)
def test_later_answers(name):
    task, valid, outputs = LATER[name]
    problems = check(task, outputs, KEYS[task])
    assert problems.ok is valid, problems
