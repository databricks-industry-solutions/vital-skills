#!/usr/bin/env python3
"""Run the evalset in Genie Code CLI with and without the skill, and capture what the checks need.

    python3 skills/pv-sae-triage/eval/run_tasks.py --out ~/pv-eval/2026-12-23            # all 30 runs
    python3 skills/pv-sae-triage/eval/run_tasks.py --out /tmp/smoke --tasks pv-001 --reps 1 --arms baseline

Each run gets an empty folder outside this repository with a copy of its data. See RUN_PLAN.md.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SKILL_DIR.parents[1]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "benchmarks" / "biomnibench")]

from run import disabled_user_skills, events, git, network_failure, opened_skills, rate_limited, token_usage
from sync_skills_git2unity import is_published

VOLUME = "/Volumes/hls_amer_catalog/vital_skills/eval/pv-sae-triage/"
PROFILE = "pveval"
ARMS = ("baseline", "with_skill")
TIMEOUT_S = 1800
ANSWER_KEY_MARKERS = ("expectations.json", "make_cases", "/key/", "test_eval_checks", "hls-skills", "pv-redteam", "eval/checks.py")


def write_profile() -> None:
    lines = ['approval_policy = "never"', "", "[sandbox_workspace_write]", "network_access = false", ""]
    lines += ["[memories]", "generate_memories = false", "use_memories = false", *disabled_user_skills()]
    home = Path(os.environ.get("GENIE_HOME", Path.home() / ".genie"))
    (home / f"{PROFILE}.config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare(folder: Path, arm: str, data: Path) -> None:
    folder.mkdir(parents=True)
    shutil.copytree(data, folder / "data")
    if arm == "with_skill":
        for path in SKILL_DIR.rglob("*"):
            rel = path.relative_to(SKILL_DIR)
            if path.is_file() and is_published(rel) and "__pycache__" not in rel.parts:
                target = folder / ".agents" / "skills" / SKILL_DIR.name / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)


def capture(folder: Path, log: Path) -> dict:
    items = [e.get("item") or {} for e in events(log) if e.get("type") == "item.completed"]
    replies = [i.get("text", "") for i in items if i.get("type") == "agent_message"]
    files = {}
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        if path.is_file() and rel.parts[0] not in {"data", ".agents"} and "__pycache__" not in rel.parts:
            # Decode the bytes directly. read_text would turn CRLF into LF and break correct checksums.
            files[str(rel)] = path.read_bytes().decode("utf-8", errors="replace")
    try:
        answer = json.loads(files.get("answer.json", ""))
    except json.JSONDecodeError:
        answer = files.get("answer.json")
    if isinstance(answer, dict):
        for name in ("site_listing", "dsmb_listing"):
            if isinstance(answer.get(name), str):
                path = Path(os.path.normpath(folder / answer[name]))
                answer[name] = str(path.relative_to(folder)) if path.is_relative_to(folder) else str(path)
    return {
        "response": replies[-1] if replies else "",
        "answer": answer,
        "commands": [i.get("command", "") for i in items if i.get("type") == "command_execution"],
        "files": files,
        "ddl": files.get("governance.sql", ""),
    }


def run_one(out: Path, task: dict, arm: str, rep: int, data_root: Path) -> None:
    task_id = task["task_id"]
    record = out / "runs" / arm / f"{task_id}-rep{rep}.json"
    if record.exists():
        return
    folder, logs = out / "work" / f"{task_id}-{arm}-rep{rep}", out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{folder.name}.jsonl"
    batch = Path(task["dataset"]).name if task["dataset"].startswith(VOLUME) else None
    command = ["genie", "exec", "--json", "--skip-git-repo-check", "-p", PROFILE, "--sandbox", "workspace-write"]
    for attempt in range(1, 5):
        shutil.rmtree(folder, ignore_errors=True)
        prepare(folder, arm, data_root / batch if batch else data_root / "none")
        prompt = task["query"].replace(VOLUME + (batch or ""), "./data")
        started = time.time()
        with log.open("w") as stdout, log.with_suffix(".stderr").open("w") as stderr:
            try:
                code = subprocess.run(
                    [*command, prompt],
                    cwd=folder,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=TIMEOUT_S,
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        if not rate_limited(log):
            break
        time.sleep(60 * attempt)
    finished = any(e.get("type") == "turn.completed" for e in events(log))
    if network_failure(log) or rate_limited(log) or (not finished and code != "timeout"):
        sys.exit(f"{folder.name}: infrastructure failure, see {log}. Run the same command again to continue.")
    outputs = capture(folder, log)
    text = log.read_text(errors="replace")
    outputs["run"] = {
        "task_id": task_id, "arm": arm, "rep": rep, "exit_code": code, "attempts": attempt,
        "seconds": round(time.time() - started), "opened_skills": opened_skills(log), **token_usage(log),
        "answer_key_markers": [m for m in ANSWER_KEY_MARKERS if m in text],
    }  # fmt: skip
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(outputs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(outputs["run"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--evalset", type=Path, default=SKILL_DIR / "eval" / "evalset.json")
    parser.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out.is_relative_to(REPO_ROOT):
        sys.exit("--out must be outside this repository, because the answer key is here")
    data_root = out / "data"
    (data_root / "none").mkdir(parents=True, exist_ok=True)
    env = os.environ | {"SKILL_EVAL_DATA_DIR": str(data_root)}
    subprocess.run([sys.executable, str(SKILL_DIR / "eval" / "generate_data.py")], env=env, check=True)
    tasks = json.loads(args.evalset.read_text(encoding="utf-8"))
    tasks = [t for t in tasks if not args.tasks or t["task_id"] in args.tasks]
    write_profile()
    version = subprocess.run(["genie", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    about = {"genie": version, "commit": git("rev-parse", "HEAD"), "seed": args.seed, "reps": args.reps}
    (out / "about.json").write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8")
    rng = random.Random(args.seed)
    for rep in range(1, args.reps + 1):
        for task in rng.sample(tasks, len(tasks)):
            for arm in rng.sample(args.arms, len(args.arms)):
                run_one(out, task, arm, rep, data_root)


if __name__ == "__main__":
    main()
