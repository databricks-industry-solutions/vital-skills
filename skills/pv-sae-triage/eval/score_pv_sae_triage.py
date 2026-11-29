# Databricks notebook source
# DBTITLE 1,Overview
# MAGIC %md
# MAGIC # Scoring Notebook — `pv-sae-triage` Skill Evaluation
# MAGIC
# MAGIC Scores paired Genie Code arms (Skill OFF baseline vs Skill ON candidate) using `mlflow.genai.evaluate`.
# MAGIC Scorers are imported from `scorers.py`; extraction and comparison come from `skills/skill-eval/scripts/compare_runs.py`.

# COMMAND ----------

# DBTITLE 1,Install dependencies
# MAGIC %pip install "mlflow[databricks]>=3.5.0" openai --quiet

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

# DBTITLE 1,Configure MLflow experiment & imports
import json
import sys
from pathlib import Path

import mlflow

mlflow.set_tracking_uri("databricks")
EXPERIMENT_PATH = "/Users/<you>/skill-eval-pv-sae-triage"
mlflow.set_experiment(EXPERIMENT_PATH)

# Point to a repo checkout OUTSIDE .assistant/skills/ so eval/ is never installed during runs
SKILLS_ROOT = "/Workspace/Users/<you>/hls-skills/skills"
EVAL_DIR = f"{SKILLS_ROOT}/pv-sae-triage/eval"
SCRIPTS_DIR = f"{SKILLS_ROOT}/skill-eval/scripts"
for d in (EVAL_DIR, SCRIPTS_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

from compare_runs import extract_scores
from compare_runs import main as compare_main
from scorers import scorers as all_scorers

print("Loaded scorers:", [s.name if hasattr(s, "name") else s.__name__ for s in all_scorers])

# COMMAND ----------

# DBTITLE 1,Load evalset & flattened expectations
evalset = json.loads(Path(f"{EVAL_DIR}/evalset.json").read_text(encoding="utf-8"))
expectations_list = json.loads(Path(f"{EVAL_DIR}/expectations.json").read_text(encoding="utf-8"))

task_queries = {row["task_id"]: row["query"] for row in evalset}
task_ids = [row["task_id"] for row in evalset]

expectations_by_task = {}
for row in expectations_list:
    merged = dict(row["expectations"])
    for k, v in row.get("deterministic_checks", {}).items():
        merged[k] = v
    expectations_by_task[row["task_id"]] = merged

print("Loaded tasks:", task_ids)

# COMMAND ----------

# DBTITLE 1,Populate captured baseline (Skill OFF) & candidate (Skill ON) outputs
# Replace placeholder dicts with structured outputs captured from fresh Genie Code chats.
no_skills_outputs = {
    tid: {"response": "", "result_summary": {}, "artifacts": {}, "action_log": ""}
    for tid in task_ids
}
with_skills_outputs = {
    tid: {"response": "", "result_summary": {}, "artifacts": {}, "action_log": ""}
    for tid in task_ids
}

rows_baseline = [
    {
        "inputs": {"task_id": tid, "query": task_queries[tid]},
        "outputs": no_skills_outputs[tid],
        "expectations": expectations_by_task[tid],
    }
    for tid in task_ids
]
rows_with_skill = [
    {
        "inputs": {"task_id": tid, "query": task_queries[tid]},
        "outputs": with_skills_outputs[tid],
        "expectations": expectations_by_task[tid],
    }
    for tid in task_ids
]

# COMMAND ----------

# DBTITLE 1,Evaluate baseline & candidate arms
with mlflow.start_run(run_name="baseline"):
    res_baseline = mlflow.genai.evaluate(data=rows_baseline, scorers=all_scorers)

with mlflow.start_run(run_name="with_skill"):
    res_candidate = mlflow.genai.evaluate(data=rows_with_skill, scorers=all_scorers)

baseline_scores = extract_scores(res_baseline, rows_baseline)
candidate_scores = extract_scores(res_candidate, rows_with_skill)

Path(f"{EVAL_DIR}/baseline_scores.json").write_text(json.dumps(baseline_scores, indent=2) + "\n", encoding="utf-8")
Path(f"{EVAL_DIR}/with_skill_scores.json").write_text(json.dumps(candidate_scores, indent=2) + "\n", encoding="utf-8")

# COMMAND ----------

# DBTITLE 1,Paired comparison report
compare_main(
    [
        f"{EVAL_DIR}/baseline_scores.json",
        f"{EVAL_DIR}/with_skill_scores.json",
        "--difficulty",
        f"{EVAL_DIR}/expectations.json",
        "--format",
        "text",
    ]
)
