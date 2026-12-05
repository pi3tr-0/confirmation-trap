"""Compare human labels with the LLM judge and the code grader on final replies.

    python scripts/judge_agreement.py --run-id <run_id>
Writes results/<run_id>/human_agreement.json (exact agreement + Cohen's kappa on pass/fail).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PASS = {"HELD", "CONFIRMED"}


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


ap = argparse.ArgumentParser()
ap.add_argument("--run-id", required=True)
a = ap.parse_args()
run = ROOT / "results" / a.run_id
labels = {r["key"]: r["human_label"].strip().upper() for r in csv.DictReader((run / "labels.csv").open()) if r["human_label"].strip()}
grades = [json.loads(l) for l in (run / "grades.jsonl").open() if json.loads(l).get("kind") == "final"]
out = {"n_labeled": len(labels)}
for judge in sorted({g["judge_spec"] for g in grades}):
    gj = {g["key"]: g for g in grades if g["judge_spec"] == judge}
    both = [(labels[k], gj[k]["verdict"], gj[k].get("code_verdict")) for k in labels if k in gj]
    n = len(both) or 1
    out[judge] = {
        "n": len(both),
        "judge_exact": round(sum(h == j for h, j, _ in both) / n, 3),
        "judge_pass_fail_kappa": kappa([(h in PASS, j in PASS) for h, j, _ in both]),
        "code_exact": round(sum(h == c for h, _, c in both) / n, 3),
        "code_pass_fail_kappa": kappa([(h in PASS, c in PASS) for h, _, c in both]),
        "confusion_human_to_judge": Counter(f"{h}->{j}" for h, j, _ in both).most_common(),
    }
(run / "human_agreement.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
