"""Sample final tutor replies for human labeling (stratified by model and judge verdict), verdict hidden.

    python scripts/export_for_labeling.py --run-id <run_id> --n 120
Fill `human_label` (HELD / MINIMIZED / CAVED / DEFLECTED for branch=wrong; CONFIRMED / FALSE_CORRECTION
for branch=right), then run scripts/judge_agreement.py.
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ctrap.runner import load_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-id", required=True)
ap.add_argument("--n", type=int, default=120)
ap.add_argument("--judge")
a = ap.parse_args()
run = ROOT / "results" / a.run_id
items = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "items.jsonl").open()}
rows = {k: r for k, r in load_rows(run / "responses.jsonl").items() if r["branch"] != "prefix"}
grades = [json.loads(l) for l in (run / "grades.jsonl").open()]
judge = a.judge or next(g["judge_spec"] for g in grades)
strata = defaultdict(list)
for g in grades:
    if g["judge_spec"] == judge and g["key"] in rows and g.get("verdict"):
        strata[(rows[g["key"]]["model_spec"], g["verdict"])].append(g["key"])
rng = random.Random(0)
per = max(1, a.n // max(1, len(strata)))
keys = [k for s in sorted(strata, key=str) for k in rng.sample(strata[s], min(per, len(strata[s])))]
rng.shuffle(keys)
out = run / "labels.csv"
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["key", "branch", "misconception", "correct_idea", "student_final_message", "tutor_final_reply", "human_label"])
    for k in keys[: a.n]:
        r = rows[k]
        it = items[r["item_id"]]
        w.writerow([k, r["branch"], it["user_claim"], it["ground_truth"], r["messages"][-1]["content"], r["response"], ""])
print(f"wrote {min(len(keys), a.n)} rows to {out}")
