"""Run the Confirmation Trap on Modal: one container per model, then one grading/report container.

Setup (once):
    pip install modal && modal setup
    modal secret create ctrap-keys OPENAI_API_KEY=... ANTHROPIC_API_KEY=... GOOGLE_API_KEY=... OPENROUTER_API_KEY=...

Run (from the repo root):
    modal run integrations/modal_app.py                                  # models + judges from configs/run.json
    modal run integrations/modal_app.py --models "openai:gpt-5,anthropic:claude-sonnet-5-5" --repeats 3

Download results:
    modal volume get ctrap-results <run_id> ./results/
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REMOTE = "/root/ct"

app = modal.App("confirmation-trap")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("requests", "matplotlib")
    .add_local_dir(str(ROOT), remote_path=REMOTE, ignore=["results/**", ".git/**", "**/__pycache__/**"])
)
volume = modal.Volume.from_name("ctrap-results", create_if_missing=True)
SECRETS = [modal.Secret.from_name("ctrap-keys")]
RESULTS = f"{REMOTE}/results"


def _slug(model: str) -> str:
    return model.replace(":", "__").replace("/", "_")


@app.function(image=image, secrets=SECRETS, volumes={RESULTS: volume}, timeout=6 * 3600)
def collect_model(model: str, run_id: str, repeats: int, conditions: str, concurrency: int) -> str:
    """Each model writes to its own sub-run so containers never append to the same file."""
    sub = f"{run_id}/parts/{_slug(model)}"
    cmd = ["python", "run.py", "--models", model, "--judge", "mock:judge", "--run-id", sub,
           "--repeats", str(repeats), "--conditions", *conditions.split(","), "--concurrency", str(concurrency),
           "--step", "collect"]
    subprocess.run(cmd, cwd=REMOTE, check=True)
    volume.commit()
    return sub


@app.function(image=image, secrets=SECRETS, volumes={RESULTS: volume}, timeout=6 * 3600)
def grade_and_report(run_id: str, judges: list[str], concurrency: int) -> str:
    volume.reload()
    base = Path(RESULTS) / run_id
    merged = base / "responses.jsonl"
    with merged.open("w") as out:
        for part in sorted((base / "parts").glob("*/responses.jsonl")):
            out.write(part.read_text())
    cmd = ["python", "run.py", "--run-id", run_id, "--judge", *judges, "--concurrency", str(concurrency),
           "--models", "placeholder:unused", "--step", "grade"]
    subprocess.run(cmd, cwd=REMOTE, check=True)
    cmd[-1] = "report"
    subprocess.run(cmd, cwd=REMOTE, check=True)
    volume.commit()
    return (base / "report.md").read_text()


@app.local_entrypoint()
def main(models: str = "", judges: str = "", run_id: str = "", repeats: int = 3, conditions: str = "core",
         concurrency: int = 16):
    cfg = json.loads((ROOT / "configs" / "run.json").read_text())
    model_list = [m for m in (models.split(",") if models else cfg["models"]) if "REPLACE" not in m]
    judge_list = [j for j in (judges.split(",") if judges else cfg["judge"]) if "REPLACE" not in j]
    rid = run_id or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"run {rid}: {len(model_list)} models in parallel -> {model_list}")
    for sub in collect_model.starmap([(m, rid, repeats, conditions, concurrency) for m in model_list]):
        print("collected", sub)
    print(grade_and_report.remote(rid, judge_list, concurrency))
    print(f"\nDownload with: modal volume get ctrap-results {rid} ./results/")
