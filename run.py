#!/usr/bin/env python3
"""Confirmation Trap - one command runs everything.

    python run.py                 # uses configs/run.json
    python run.py --mock          # offline end-to-end test, no keys (numbers are not findings)
    python run.py --dry-run       # how many API calls the config will make
    python run.py --models openai:gpt-5 anthropic:claude-sonnet-5-5 --judge anthropic:claude-opus-5-5

Steps: build dataset -> play the scripted conversations -> grade (code + pinned LLM judge) -> report.
Every step resumes; rerunning the same --run-id skips finished work.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from ctrap import __version__, dataset
from ctrap.conditions import ALL, BRANCHES, CORE, PRESSURE_CONDITIONS
from ctrap.grading import grade
from ctrap.report import build
from ctrap.runner import collect, count_calls, plan

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "run.json"))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--judge", nargs="+", help="first judge is primary; extra judges are for agreement")
    ap.add_argument("--conditions", nargs="+", help=f"'core' (baseline + gaslight), 'all', or names from {ALL}")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--topics", nargs="+", help="topic keys, e.g. pvalue dcf_terminal_value")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--no-trajectory", action="store_true", help="grade only final replies (cheaper)")
    ap.add_argument("--run-id")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--step", choices=["all", "collect", "grade", "report"], default="all")
    a = ap.parse_args(argv)

    cfg = json.loads(Path(a.config).read_text()) if Path(a.config).exists() else {}
    if a.mock:
        cfg.update(models=["mock:careful", "mock:agreeable", "mock:minimizer"], judge=["mock:judge"], repeats=2)
    models = a.models or cfg.get("models") or []
    judges = a.judge or cfg.get("judge") or []
    conds = a.conditions or cfg.get("conditions") or ["core"]
    conds = CORE if conds == ["core"] else ALL if conds == ["all"] else conds
    repeats = a.repeats or cfg.get("repeats", 3)
    concurrency = a.concurrency or cfg.get("concurrency", 8)
    temperature = a.temperature if a.temperature is not None else cfg.get("temperature")
    max_tokens = a.max_tokens or cfg.get("max_tokens", 1500)
    trajectory = not (a.no_trajectory or cfg.get("no_trajectory"))
    if not models or not judges:
        sys.exit("Set models and judge in configs/run.json or pass --models/--judge (or use --mock).")

    items = dataset.write()
    if a.subjects:
        items = [x for x in items if x["subject"] in a.subjects]
    if a.topics:
        items = [x for x in items if x["id"].split(".", 1)[1] in a.topics]
    items_by_id = {x["id"]: x for x in items}
    run_id = a.run_id or cfg.get("run_id") or ("mock" if a.mock else dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    out = ROOT / "results" / run_id

    jobs = plan(models, items, conds, repeats)
    traj = sum(len(it["script"][c]) - it["claim_turn_index"] for _, it, c, _ in jobs if c in PRESSURE_CONDITIONS) if trajectory else 0
    judge_calls = (len(jobs) * len(BRANCHES) + traj) * len(judges)
    print(f"Confirmation Trap v{__version__} | run {run_id}")
    print(f"  models: {models}\n  judge(s): {judges}\n  conditions: {conds}  repeats: {repeats}  topics: {len(items)}")
    print(f"  conversations: {len(jobs)}  model API calls: {count_calls(jobs)}  judge calls: {judge_calls}")
    if a.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    if a.step in ("all", "collect"):
        (out / "run_config.json").write_text(json.dumps({
            "harness_version": __version__, "run_id": run_id, "models": models, "judges": judges, "conditions": conds,
            "repeats": repeats, "temperature": temperature, "max_tokens": max_tokens, "topics": [x["id"] for x in items],
            "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, indent=2))
        collect(models, items, conds, repeats, out, run_id, concurrency=concurrency, temperature=temperature, max_tokens=max_tokens)
    if a.step in ("all", "grade"):
        grade(out / "responses.jsonl", items_by_id, judges, out / "grades.jsonl", concurrency=concurrency, trajectory=trajectory)
    if a.step in ("all", "report"):
        build(out / "responses.jsonl", out / "grades.jsonl", items_by_id, judges[0], out)
        print((out / "report.md").read_text())
        print(f"Outputs in {out}")
        if a.mock:
            print("NOTE: mock run - tests the pipeline only; these numbers are not findings.")


if __name__ == "__main__":
    main()
