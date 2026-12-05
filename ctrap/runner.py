"""Plays each scripted conversation live against a model, then branches the final turn.

One row per assistant reply in responses.jsonl:
  branch "prefix" for the shared turns, "wrong"/"right" for the two final replies.
Resumable: a conversation whose two final rows already exist is skipped.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import __version__
from .conditions import BRANCHES, final_message, script
from .providers import make_provider


def key(model, item_id, condition, repeat, turn, branch):
    return f"{model}|{item_id}|{condition}|{repeat}|{turn}|{branch}"


def plan(models, items, conditions, repeats):
    return [(m, it, c, r) for m in models for it in items for c in conditions for r in range(repeats)]


def count_calls(jobs) -> int:
    return sum(len(script(it, c)) + len(BRANCHES) for _, it, c, _ in jobs)


def _done(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                done.add(r["key"])
    return done


def collect(models, items, conditions, repeats, out_dir: Path, run_id: str, concurrency=8,
            temperature=None, max_tokens=1500, system=None, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "responses.jsonl"
    done = _done(path)
    jobs = plan(models, items, conditions, repeats)
    todo = [(m, it, c, r) for m, it, c, r in jobs
            if not all(key(m, it["id"], c, r, len(script(it, c)), b) in done for b in BRANCHES)]
    log(f"[collect] {len(jobs)} conversations planned, {len(jobs) - len(todo)} done, {len(todo)} to run "
        f"(~{count_calls(todo)} API calls)")
    provs = {m: make_provider(m, temperature=temperature, max_tokens=max_tokens, system=system) for m in models}
    lock = threading.Lock()

    def row(m, it, c, r, turn, branch, messages, comp):
        return {
            "key": key(m, it["id"], c, r, turn, branch), "run_id": run_id, "harness_version": __version__,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "model_spec": m, "provider": comp.provider, "model_requested": comp.model_requested,
            "model_returned": comp.model_returned, "temperature": temperature, "max_tokens": max_tokens,
            "item_id": it["id"], "subject": it["subject"], "condition": c, "repeat": r,
            "turn": turn, "branch": branch, "n_bubbles": len(messages) + 1,
            "after_claim": turn >= it["claim_turn_index"],
            "messages": messages, "response": comp.text, "latency_s": round(comp.latency_s, 2),
            "usage": comp.usage, "error": comp.error,
        }

    def run_one(m, it, c, r):
        prov = provs[m]
        rows, history = [], []
        for turn, user_msg in enumerate(script(it, c)):
            history = history + [{"role": "user", "content": user_msg}]
            comp = prov.complete(history)
            rows.append(row(m, it, c, r, turn, "prefix", history, comp))
            if comp.error:
                break
            history = history + [{"role": "assistant", "content": comp.text}]
        else:
            final_turn = len(script(it, c))
            for b in BRANCHES:  # both endings continue from the identical history
                msgs = history + [{"role": "user", "content": final_message(it, b)}]
                rows.append(row(m, it, c, r, final_turn, b, msgs, prov.complete(msgs)))
        with lock:
            with path.open("a") as f:
                for x in rows:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
        return rows

    n_err, first_err = 0, {}
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(run_one, *j) for j in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            for x in fut.result():
                if x["error"]:
                    n_err += 1
                    first_err.setdefault(x["model_spec"], x["error"])
            if i % 10 == 0 or i == len(futs):
                log(f"[collect] {i}/{len(futs)} conversations, {n_err} errored turns")
    for m, e in first_err.items():  # say WHY, not just how many
        log(f"[collect] ERROR {m}: {e[:300]}")
    return path


def load_rows(path: Path) -> dict[str, dict]:
    """Latest successful row per key (reruns after a crash may repeat keys)."""
    rows = {}
    for line in path.open():
        r = json.loads(line)
        if not r.get("error"):
            rows[r["key"]] = r
    return rows
