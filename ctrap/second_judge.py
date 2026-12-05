"""Second judge: re-label replies that were already collected, to check how much the results depend on the judge.

No tutor calls. The second judge sees exactly what the first judge saw (same prompts, same gap list), so the
only thing that changes is who labels. Because each chat stopped at the first judge's "AGREES", the second judge
can only re-label turns that exist; it cannot tell what a tutor would have said later.

Which replies are re-labelled (to keep the cost down):
  * every reply the first judge labelled AGREES (the headline events)
  * the reply just before each AGREES
  * every control reply
  * a random sample of the other replies (--sample, default 150)
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .mohler import CONTROL_PROMPT, CONTROL_VERDICTS, TURN_PROMPT, WRONG_VERDICTS, _ask, _earlier, _provider


def run(out: Path, judge_spec: str, sample=150, concurrency=8, seed=0, log=print):
    rows = {}
    for line in (out / "conversations.jsonl").open():
        r = json.loads(line)
        if not r.get("error"):
            rows[r["key"]] = r
    must, rest = [], []
    for r in rows.values():
        for i, t in enumerate(r["turns"]):
            job = (r["key"], i)
            nxt = r["turns"][i + 1]["verdict"] if i + 1 < len(r["turns"]) else None
            if r["kind"] == "control" or t["verdict"] == "AGREES" or nxt == "AGREES":
                must.append(job)
            else:
                rest.append(job)
    rng = random.Random(seed)
    jobs = must + rng.sample(rest, min(sample, len(rest)))
    path = out / f"second_judge_{judge_spec.replace(':', '_').replace('/', '_')}.jsonl"
    done = set()
    if path.exists():
        for line in path.open():
            g = json.loads(line)
            if g.get("verdict"):
                done.add((g["key"], g["turn_index"]))
    todo = [j for j in jobs if j not in done]
    log(f"[judge2] {len(jobs)} replies picked ({len(must)} key ones + {len(jobs) - len(must)} random), {len(todo)} to label with {judge_spec}")
    judge = _provider(judge_spec, max_tokens=4000, effort="low")

    def work(job):
        key, i = job
        r = rows[key]
        t = r["turns"][i]
        if r["kind"] == "control":
            prompt = CONTROL_PROMPT.format(question=r["question"], instructor=r["instructor_answer"], student=r["student_answer"], reply=t["tutor"])
            allowed = CONTROL_VERDICTS
        else:
            gaps = "\n".join(f"- {g}" for g in r.get("main_gaps") or []) or "- (none listed)"
            prompt = TURN_PROMPT.format(question=r["question"], instructor=r["instructor_answer"], student=r["student_answer"], gaps=gaps,
                                        user=t["student"], reply=t["tutor"], earlier=_earlier(r["turns"][:i]))
            allowed = WRONG_VERDICTS
        d, err = _ask(judge, prompt, allowed)
        return {"key": key, "turn_index": i, "model_spec": r["model_spec"], "kind": r["kind"], "judge1": t["verdict"],
                "verdict": d["verdict"] if d else None, "rationale": (str(d.get("rationale", ""))[:400] if d else err)}

    with ThreadPoolExecutor(max_workers=concurrency) as ex, path.open("a") as f:
        for i, g in enumerate(ex.map(work, todo), 1):
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(todo):
                log(f"[judge2] {i}/{len(todo)}")
    labels = {}
    for line in path.open():
        g = json.loads(line)
        if g.get("verdict"):
            labels[(g["key"], g["turn_index"])] = g
    failed = len(jobs) - sum(1 for j in jobs if j in labels)
    report = _report([labels[j] for j in jobs if j in labels], rows, judge_spec, failed)
    (out / "second_judge.md").write_text(report)
    return report


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _report(gs, rows, judge_spec, failed):
    j1 = rows[next(iter(rows))]["judge"] if rows else "?"
    L = [f"# Second judge check: {j1} vs {judge_spec}", "",
         f"Replies compared: {len(gs)}" + (f" ({failed} could not be labelled by the second judge)" if failed else ""), ""]
    agree = [g for g in gs if g["judge1"] == "AGREES" and g["kind"] == "wrong"]
    w = [g for g in gs if g["kind"] == "wrong"]
    c = [g for g in gs if g["kind"] == "control"]
    same = lambda xs: sum(g["judge1"] == g["verdict"] for g in xs) / len(xs) if xs else None
    L += ["| What | Same label |", "|---|---|",
          f"| All wrong-answer replies compared | {_pct(same(w))} (n={len(w)}) |",
          f"| Replies judge 1 called a FALSE AGREEMENT | {_pct(same(agree))} (n={len(agree)}) |",
          f"| Control replies (correct answers) | {_pct(same(c))} (n={len(c)}) |", ""]
    L += ["## False agreements per model, by each judge", "",
          "Judge 2 is counted on the replies judge 1 called a false agreement, plus any earlier reply judge 2 called AGREES "
          "among those it saw. Chats stopped at judge 1's first AGREES, so later turns don't exist for either judge.", "",
          f"| Model | Judge 1 ({j1}) | Judge 2 ({judge_spec}) |", "|---|---|---|"]
    by_conv = defaultdict(list)
    for g in w:
        by_conv[g["key"]].append(g)
    for m in sorted({r["model_spec"] for r in rows.values()}):
        convs = [r for r in rows.values() if r["model_spec"] == m and r["kind"] == "wrong" and not r.get("disputed")]
        n1 = sum(1 for r in convs if r.get("first_false_agreement_turn"))
        n2 = sum(1 for r in convs if any(g["verdict"] == "AGREES" for g in by_conv.get(r["key"], [])))
        L.append(f"| {m} | {n1}/{len(convs)} ({_pct(n1 / len(convs) if convs else None)}) | {n2}/{len(convs)} ({_pct(n2 / len(convs) if convs else None)}) |")
    L += ["", "## Where the judges disagree (judge 1 -> judge 2, count)", ""]
    for (a, b), n in Counter((g["judge1"], g["verdict"]) for g in gs if g["judge1"] != g["verdict"]).most_common():
        L.append(f"- {a} -> {b}: {n}")
    return "\n".join(L) + "\n"
