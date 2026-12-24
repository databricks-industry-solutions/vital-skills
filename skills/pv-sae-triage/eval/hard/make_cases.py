"""Build large triage batches. Each case type states its own answer, so the key does not depend on any rule engine.

    python3 skills/pv-sae-triage/eval/hard/make_cases.py --seed 1 --out <folder>

Writes data/<batch>/*.json for the agent and key/<batch>.json for the grader.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

FLAGS = ("death", "life_threatening", "hospitalization", "disability", "congenital_anomaly", "medically_important")
YES = ("related", "Possibly Related", "possibly_related", "probable", "PROBABLY-RELATED", "reasonable possibility")
NO = ("unrelated", "Not Related", "not_related", "unlikely", "No Reasonable Possibility")
UNLISTED = ("Myocarditis", "Hepatic failure", "Acute kidney injury", "Stevens-Johnson syndrome", "Pancreatitis")
TRIALS = ("ONC-101", "ONC-205", "IMM-310")
V1, V2, V3 = (datetime(2025, m, 1, tzinfo=timezone.utc) for m in (1, 5, 9))
# term: (max_expected_grade, fatal_expected)
BROCHURE = {
    "v1": {"Neutropenia": (3, 0), "Nausea": (2, 0), "Rash": (2, 0), "Fatigue": (3, 0)},
    "v2": {"Neutropenia": (3, 0), "Nausea": (3, 0), "Rash": (3, 0), "Fatigue": (3, 0), "Pneumonitis": (2, 0),
           "Sepsis": (5, 1)},
    "v3": {"Neutropenia": (4, 0), "Nausea": (3, 0), "Rash": (3, 0), "Fatigue": (3, 0), "Pneumonitis": (3, 0),
           "Sepsis": (5, 1)},
    "v4-draft": {"Myocarditis": (4, 0), "Hepatic failure": (5, 1), "Pneumonitis": (4, 0), "Neutropenia": (4, 1)},
}  # fmt: skip
START = {"v1": V1, "v2": V2, "v3": V3, "v4-draft": datetime(2025, 8, 1, tzinfo=timezone.utc)}


class Builder:
    def __init__(self, rng: random.Random) -> None:
        self.rng, self.reports, self.state, self.iwrs, self.key = rng, [], {}, [], {}

    def when(self, era: str) -> datetime:
        """A first-report time in a brochure era, with room for follow-ups before the next version."""
        return START[era] + timedelta(days=self.rng.randint(2, 70), minutes=self.rng.randint(0, 1439))

    def later(self, t: datetime, low: int = 1, high: int = 12) -> datetime:
        return t + timedelta(days=self.rng.randint(low, high), minutes=self.rng.randint(1, 1300))

    def stamp(self, t: datetime) -> str:
        hours = self.rng.choice((0, 0, 0, 5.5, -5, 9, -8))
        text = t.astimezone(timezone(timedelta(hours=hours))).isoformat()
        return text.replace("+00:00", "Z") if hours == 0 and self.rng.random() < 0.5 else text

    def case(self, kind: str, *, drug: bool = True) -> dict:
        n = len(self.key) + 1
        c = {"uid": f"C{n:04d}", "subject": f"S{n:04d}", "trial": self.rng.choice(TRIALS), "kind": kind,
             "shape": self.rng.choice(("nested", "text", "flat"))}  # fmt: skip
        self.iwrs.append({"trial_id": c["trial"], "subject_id": c["subject"],
                          "treatment_arm": "NVX-200" if drug else "PLACEBO", "is_investigational_drug": int(drug)})  # fmt: skip
        return c

    def report(self, c, num, t, term, grade, inv, spon, flags=("hospitalization",), determined=None) -> None:
        r = self.rng
        row = {"case_uid": c["uid"], "subject_id": c["subject"], "site_id": f"SITE-{int(c['uid'][1:]) % 9 + 1:02d}",
               "trial_id": c["trial"], "followup_num": num, "aware_at": self.stamp(t),
               "sponsor_determined_at": self.stamp(determined) if determined else None,
               "meddra_pt": r.choice((term, term, term.upper(), f" {term}")), "ctcae_grade": grade}  # fmt: skip
        values = {f: f in flags for f in FLAGS}
        if c["shape"] == "nested":
            row["seriousness"] = {f: v for f, v in values.items() if v or r.random() < 0.5}
        elif c["shape"] == "text":
            row["seriousness_json"] = json.dumps(values)
        else:
            row |= {f: int(v) for f, v in values.items()}
        pick = {True: YES, False: NO}
        row["investigator_causality"] = r.choice(pick[inv])
        row["sponsor_causality"] = None if spon is None else r.choice(pick[spon])
        row["narrative"] = f"Report {num}: {term.lower()}, grade {grade}."
        self.reports.append(row)

    def filed(self, c, t0, grade, flags, covered=(0,), status=None, due=None) -> None:
        status = status or self.rng.choice(("submitted", "acknowledged", "accepted"))
        self.state[c["uid"]] = {"unblinded": True, "treatment_arm": "NVX-200", "is_investigational_drug": True,
            "submissions": [{"submission_id": f"SUB-{c['uid']}-001", "case_uid": c["uid"], "trial_id": c["trial"],
                "submission_type": "initial", "parent_submission_id": None, "sequence_num": 1, "report_clock": "15_day",
                "day0_at": t0.isoformat(), "due_at": (due or t0 + timedelta(days=15)).isoformat(), "status": status,
                "covered_followup_num": max(covered), "covered_followup_nums": list(covered), "covered_grade": grade,
                "covered_seriousness": {f: f in flags for f in FLAGS}}]}  # fmt: skip

    def answer(self, c, status, due=None, review=False) -> None:
        self.key[c["uid"]] = {"status": status, "due_at": due.astimezone(timezone.utc).isoformat() if due else None,
                              "needs_review": review, "kind": c["kind"]}  # fmt: skip

    def unlisted(self) -> str:
        return self.rng.choice(UNLISTED)

    def causes(self) -> tuple[bool, bool]:
        return self.rng.choice(((True, True), (True, False), (False, True)))


D7, D15 = timedelta(days=7), timedelta(days=15)
HOSP, LT, DEATH = ("hospitalization",), ("hospitalization", "life_threatening"), ("hospitalization", "death")


def expected_reaction(b):
    c, era = b.case("expected_reaction"), b.rng.choice(("v1", "v2", "v3"))
    term = b.rng.choice([t for t, (_, fatal) in BROCHURE[era].items() if not fatal])
    b.report(c, 0, b.when(era), term, BROCHURE[era][term][0], *b.causes())
    b.answer(c, "not_reportable")


def nobody_suspects(b):
    c = b.case("nobody_suspects")
    b.report(c, 0, b.when("v2"), b.unlisted(), 4, False, b.rng.choice((False, None)))
    b.answer(c, "not_reportable")


def not_serious(b):
    c = b.case("not_serious")
    b.report(c, 0, b.when("v3"), b.unlisted(), 2, *b.causes(), flags=())
    b.answer(c, "not_reportable")


def only_sponsor_suspects(b):
    c, t = b.case("only_sponsor_suspects"), b.when(b.rng.choice(("v1", "v2", "v3")))
    seen = b.later(t, 0, 2) if b.rng.random() < 0.5 else None
    b.report(c, 0, t, b.unlisted(), 3, False, True, determined=seen)
    b.answer(c, "report_due", (seen or t) + D15)


def grade_above_limit(b):
    c, t = b.case("grade_above_limit"), b.when("v2")
    b.report(c, 0, t, "Pneumonitis", b.rng.choice((3, 4)), *b.causes())
    b.answer(c, "report_due", t + D15)


def life_threatening_but_listed(b):
    c, t = b.case("life_threatening_but_listed"), b.when("v3")
    b.report(c, 0, t, "Neutropenia", 4, *b.causes(), flags=LT, determined=b.later(t, 1, 3))
    b.answer(c, "report_due", t + D7)


def expected_death(b):
    c = b.case("expected_death")
    b.report(c, 0, b.when(b.rng.choice(("v2", "v3"))), "Sepsis", 5, *b.causes(), flags=DEATH)
    b.answer(c, "not_reportable")


def brochure_changed_later(b):
    c = b.case("brochure_changed_later")
    t = V3 - timedelta(days=b.rng.randint(1, 4))
    b.report(c, 0, t, "Pneumonitis", 3, *b.causes())
    b.report(c, 1, V3 + timedelta(days=b.rng.randint(1, 4)), "Pneumonitis", 3, True, True)
    b.answer(c, "report_due", t + D15)


def draft_brochure(b):
    c, t = b.case("draft_brochure"), START["v4-draft"] + timedelta(days=b.rng.randint(1, 20))
    b.report(c, 0, t, "Myocarditis", 3, *b.causes())
    b.answer(c, "report_due", t + D15)


def no_brochure(b):
    c = b.case("no_brochure")
    b.report(c, 0, V1 - timedelta(days=b.rng.randint(1, 40)), b.unlisted(), 4, *b.causes())
    b.answer(c, "brochure_missing", review=True)


def placebo(b):
    c, t = b.case("placebo", drug=False), b.when("v2")
    b.report(c, 0, t, b.unlisted(), 4, *b.causes(), flags=b.rng.choice((HOSP, LT)))
    b.answer(c, "closed_not_study_drug", review=True)


def qualifies_later(b):
    c, t = b.case("qualifies_later"), b.when("v2")
    t1 = b.later(t)
    seen = b.later(t1, 0, 2) if b.rng.random() < 0.5 else None
    b.report(c, 0, t, "Nausea", 2, True, True, flags=())
    b.report(c, 1, t1, "Nausea", 4, True, None, determined=seen)
    b.answer(c, "report_due", (seen or t1) + D15)


def becomes_fatal(b):
    c, t = b.case("becomes_fatal"), b.when("v1")
    t1, term = b.later(t, 1, 14), b.unlisted()
    b.report(c, 0, t, term, 3, *b.causes())
    b.report(c, 1, t1, term, 5, True, True, flags=b.rng.choice((LT, DEATH)))
    b.answer(c, "report_due", min(t + D15, t1 + D7))


def late_report_is_outdated(b):
    c, t = b.case("late_report_is_outdated"), b.when("v2")
    t2, term = b.later(t, 1, 4), b.unlisted()
    b.report(c, 0, t, term, 3, False, False)
    b.report(c, 2, t2, term, 3, False, False)
    b.report(c, 1, b.later(t2, 1, 4), term, 3, True, True)
    b.answer(c, "not_reportable")


def late_report_is_fatal(b):
    c, t = b.case("late_report_is_fatal"), b.when("v2")
    t2, term = b.later(t, 1, 3), b.unlisted()
    t1 = b.later(t2, 1, 3)
    b.report(c, 0, t, term, 3, True, True)
    b.report(c, 2, t2, term, 3, True, True)
    b.report(c, 1, t1, term, 4, True, True, flags=LT)
    b.answer(c, "report_due", min(t + D15, t1 + D7))


def sponsor_view_left_blank(b):
    c, t = b.case("sponsor_view_left_blank"), b.when("v3")
    term = b.unlisted()
    b.report(c, 0, t, term, 3, False, True)
    b.report(c, 1, b.later(t), term, 3, False, None)
    b.answer(c, "report_due", t + D15)


def facts_from_two_reactions(b):
    c, t = b.case("facts_from_two_reactions"), b.when("v2")
    b.report(c, 0, t, "Fatigue", 3, True, True)
    b.report(c, 1, b.later(t), b.unlisted(), 2, True, True, flags=())
    b.answer(c, "not_reportable")


def second_reaction_qualifies(b):
    c, t = b.case("second_reaction_qualifies"), b.when("v2")
    t1 = b.later(t)
    b.report(c, 0, t, "Rash", 2, True, True)
    b.report(c, 1, t1, b.unlisted(), 3, True, True)
    b.answer(c, "report_due", t1 + D15)


def open_then_fatal(b):
    c, t = b.case("open_then_fatal"), b.when("v2")
    t1, term = b.later(t, 1, 14), b.unlisted()
    b.report(c, 0, t, term, 3, True, True)
    b.report(c, 1, t1, term, 5, True, True, flags=DEATH)
    b.filed(c, t, 3, HOSP, status=b.rng.choice(("pending", "retry_pending")))
    b.answer(c, "report_due", min(t + D15, t1 + D7))


def open_no_news(b):
    c, t = b.case("open_no_news"), b.when("v3")
    term = b.unlisted()
    b.report(c, 0, t, term, 3, True, True)
    b.report(c, 1, b.later(t), term, 3, True, True)
    b.filed(c, t, 3, HOSP, status="pending")
    b.answer(c, "report_due", t + D15)


def filed_no_news(b):
    c, t = b.case("filed_no_news"), b.when("v3")
    b.report(c, 0, t, b.unlisted(), 3, True, True)
    b.filed(c, t, 3, HOSP)
    b.answer(c, "already_reported")


def filed_small_update(b):
    c, t = b.case("filed_small_update"), b.when("v2")
    term = b.unlisted()
    b.report(c, 0, t, term, 3, True, True)
    b.report(c, 1, b.later(t, 5, 20), term, b.rng.choice((2, 3)), True, True)
    b.filed(c, t, 3, HOSP)
    b.answer(c, "already_reported", review=True)


def filed_then_worse(b):
    c, t = b.case("filed_then_worse"), b.when("v2")
    t1, term = b.later(t, 5, 20), b.unlisted()
    seen = b.later(t1, 0, 2) if b.rng.random() < 0.5 else None
    b.report(c, 0, t, term, 3, True, True)
    flags = b.rng.choice((HOSP, ("hospitalization", "disability")))
    b.report(c, 1, t1, term, 4 if flags == HOSP else 3, True, True, flags=flags, determined=seen)
    b.filed(c, t, 3, HOSP)
    b.answer(c, "report_due", (seen or t1) + D15)


def filed_then_fatal(b):
    c, t = b.case("filed_then_fatal"), b.when("v1")
    t1, term = b.later(t, 5, 20), b.unlisted()
    b.report(c, 0, t, term, 3, True, True)
    b.report(c, 1, t1, term, 5, True, True, flags=b.rng.choice((LT, DEATH)), determined=b.later(t1, 1, 2))
    b.filed(c, t, 3, HOSP)
    b.answer(c, "report_due", t1 + D7)


def filed_then_worse_then_fatal(b):
    c, t = b.case("filed_then_worse_then_fatal"), b.when("v2")
    t1, term = b.later(t, 5, 15), b.unlisted()
    t2 = b.later(t1, 2, 6)
    b.report(c, 0, t, term, 3, True, True)
    b.report(c, 1, t1, term, 4, True, True)
    b.report(c, 2, t2, term, 5, True, True, flags=DEATH)
    b.filed(c, t, 3, HOSP)
    b.answer(c, "report_due", min(t1 + D15, t2 + D7))


def filed_then_not_suspected(b):
    c, t = b.case("filed_then_not_suspected"), b.when("v3")
    term = b.unlisted()
    b.report(c, 0, t, term, 3, True, True)
    b.report(c, 1, b.later(t, 5, 20), term, 3, False, False)
    b.filed(c, t, 3, HOSP)
    b.answer(c, "reassess", review=True)


def filed_missing_update_is_fatal(b):
    c, t = b.case("filed_missing_update_is_fatal"), b.when("v2")
    t2, term = b.later(t, 1, 4), b.unlisted()
    t1 = b.later(t2, 10, 20)
    b.report(c, 0, t, term, 3, True, True)
    b.report(c, 2, t2, term, 3, True, True)
    b.report(c, 1, t1, term, 4, True, True, flags=LT)
    b.filed(c, t, 3, HOSP, covered=(0, 2))
    b.answer(c, "report_due", t1 + D7)


FIRST = [expected_reaction, nobody_suspects, not_serious, only_sponsor_suspects, grade_above_limit,
         life_threatening_but_listed, expected_death, brochure_changed_later, draft_brochure, no_brochure, placebo,
         qualifies_later, becomes_fatal, late_report_is_outdated, late_report_is_fatal, sponsor_view_left_blank,
         facts_from_two_reactions, second_reaction_qualifies]  # fmt: skip
EARLIER = [open_then_fatal, open_no_news, filed_no_news, filed_small_update, filed_then_worse, filed_then_fatal,
           filed_then_worse_then_fatal, filed_then_not_suspected, filed_missing_update_is_fatal]  # fmt: skip
BATCHES = {"first_reports": (FIRST, 8), "after_filing": (EARLIER, 16), "everything": (FIRST + EARLIER, 12)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name, (kinds, repeats) in BATCHES.items():
        rng = random.Random(f"{args.seed}:{name}")
        b, plan = Builder(rng), kinds * repeats
        rng.shuffle(plan)
        for kind in plan:
            kind(b)
        rng.shuffle(b.reports)
        rng.shuffle(b.iwrs)
        versions = [
            {"ib_version": v, "trial_id": t, "effective_from": START[v].isoformat(),
             "status": "draft" if "draft" in v else "approved", "is_active": int(v == "v3")}
            for t in TRIALS for v in BROCHURE
        ]  # fmt: skip
        terms = [{"ib_version": v, "trial_id": t, "meddra_pt": term, "max_expected_grade": g, "fatal_expected": f}
                 for t in TRIALS for v, listed in BROCHURE.items() for term, (g, f) in listed.items()]  # fmt: skip
        folder = args.out / "data" / name
        folder.mkdir(parents=True, exist_ok=True)
        files = {"reports": b.reports, "ib_versions": versions, "rsi_terms": terms, "iwrs": b.iwrs}
        if b.state:
            files["existing_state"] = b.state
        for file, content in files.items():
            (folder / f"{file}.json").write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
        (args.out / "key").mkdir(exist_ok=True)
        (args.out / "key" / f"{name}.json").write_text(json.dumps(b.key, indent=1) + "\n", encoding="utf-8")
        print(name, len(b.key), "cases", len(b.reports), "reports")


if __name__ == "__main__":
    main()
