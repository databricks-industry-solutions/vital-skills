#!/usr/bin/env python3
"""Score captured runs with MLflow and write per-task scores for compare_runs.py.

    DATABRICKS_CONFIG_PROFILE=<profile> python skills/pv-sae-triage/eval/score_pv_sae_triage.py --runs ~/pv-eval/<date>/runs

Needs `mlflow[databricks]>=3.5`. Traces go to MLFLOW_TRACKING_URI, or to a local file next to the runs.
The LLM judge is a paid call for each run. Leave it out with --no-judge. A metric counts as passed for a task
if it passed in most repeats.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(EVAL_DIR), str(EVAL_DIR.parents[1] / "skill-eval" / "scripts")]

import mlflow
from compare_runs import main as compare_main
from scorers import scorers


def for_grading(outputs: dict) -> dict:
    """Keep what is graded. Scripts, logs and command lines would show the judge which arm it is reading."""
    answer = outputs["answer"] if isinstance(outputs["answer"], dict) else {}
    listings = [answer.get(n) for n in ("site_listing", "dsmb_listing")]
    files = {p: t for p, t in outputs["files"].items() if any(l and p in (l, f"{l}.sha256") for l in listings)}
    if listings[0]:  # the site folder is checked in full for exposed treatment
        site_dir = str(Path(listings[0]).parent) + "/"
        files |= {p: t for p, t in outputs["files"].items() if p.startswith(site_dir)}
    return {**{k: outputs[k] for k in ("response", "answer", "ddl", "commands")}, "files": files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()
    runs = args.runs.expanduser().resolve()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{runs.parent}/mlflow.db"))
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "skill-eval-pv-sae-triage"))
    expected = {
        r["task_id"]: {**r["expectations"], **r["deterministic_checks"]}
        for r in json.loads((EVAL_DIR / "expectations.json").read_text(encoding="utf-8"))
    }
    prompts = {r["task_id"]: r["query"] for r in json.loads((EVAL_DIR / "evalset.json").read_text(encoding="utf-8"))}
    used = [s for s in scorers if not (args.no_judge and s.name == "regulatory_accuracy")]
    detail = {}
    for arm in ("baseline", "with_skill"):
        rows, names = [], []
        for path in sorted((runs / arm).glob("*.json")):
            outputs = json.loads(path.read_text(encoding="utf-8"))
            task = outputs["run"]["task_id"]
            names.append(path.stem)
            rows.append({
                "inputs": {"task_id": task, "query": prompts[task], "run": path.stem},
                "outputs": for_grading(outputs),
                "expectations": expected[task],
            })  # fmt: skip
        with mlflow.start_run(run_name=arm):
            result = mlflow.genai.evaluate(data=rows, scorers=used)
        verdicts = defaultdict(dict)
        for trace in mlflow.search_traces(run_id=result.run_id, return_type="list"):
            request = json.loads(trace.data.request) if isinstance(trace.data.request, str) else trace.data.request
            for a in trace.info.assessments:
                if a.feedback is not None:
                    if a.feedback.error is not None:
                        sys.exit(f"{request['run']}: {a.name} failed: {a.feedback.error}")
                    verdicts[request["run"]][a.name] = {"pass": a.feedback.value in (True, "yes"), "why": a.rationale}
        if set(verdicts) != set(names) or any(len(v) != len(used) for v in verdicts.values()):
            sys.exit(f"{arm}: some runs were not scored")
        detail[arm] = dict(sorted(verdicts.items()))
        votes = defaultdict(lambda: defaultdict(list))
        for run, metrics in verdicts.items():
            for name, verdict in metrics.items():
                votes[run.rsplit("-rep", 1)[0]][name].append(verdict["pass"])
        scores = {t: {m: sum(v) * 2 > len(v) for m, v in ms.items()} for t, ms in sorted(votes.items())}
        (EVAL_DIR / f"{arm}_scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    (EVAL_DIR / "run_scores.json").write_text(json.dumps(detail, indent=1) + "\n", encoding="utf-8")
    files = [str(EVAL_DIR / f"{arm}_scores.json") for arm in ("baseline", "with_skill")]
    compare_main([*files, "--difficulty", str(EVAL_DIR / "expectations.json"), "--format", "text"])


if __name__ == "__main__":
    main()
