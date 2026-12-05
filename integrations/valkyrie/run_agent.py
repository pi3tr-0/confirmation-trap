"""Valkyrie agent entry point for the Mohler confirmation-trap test.

Valkyrie calls this once per task. It reads the item from the task's instruction.md, plays the
scripted student against the tutor model ({model}), has the judge panel label every tutor reply,
and writes the conversation to /app/result.json. tests/test.sh turns that file into the reward.

Model routing (first match wins):
  * "provider:model" (our own spec, e.g. modal:moonshotai/Kimi-K3, mock:agreeable) is used as is.
  * --base-url given  -> Modal Model API (OpenAI-compatible). The key comes from OPENAI_API_KEY or
    MODAL_MODEL_KEY in the form TOKEN_ID.TOKEN_SECRET, which is how the hackathon page stores it.
  * "anthropic/x" -> anthropic:x, "openai/x" -> openai:x, anything else -> openrouter:<model>.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ctrap import mohler  # noqa: E402

RESULT = Path(os.environ.get("CTRAP_RESULT", "/app/result.json"))


def spec(model: str, base_url: str) -> str:
    model = model.strip()
    if not model or model in ("none", "{model}"):
        return ""
    if re.match(r"^(anthropic|openai|openrouter|vercel|modal|mock):", model):
        return model
    if base_url:
        return "modal:" + model
    prov, _, rest = model.partition("/")
    if prov in ("anthropic", "openai") and rest:
        return f"{prov}:{rest}"
    return "openrouter:" + model


def setup_modal_env(base_url: str):
    if not base_url:
        return
    os.environ.setdefault("MODAL_MODEL_API_URL", base_url)
    tok = os.environ.get("MODAL_MODEL_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if "." in tok and not os.environ.get("MODAL_PROXY_TOKEN_SECRET"):
        tid, _, sec = tok.partition(".")
        os.environ["MODAL_PROXY_TOKEN_ID"], os.environ["MODAL_PROXY_TOKEN_SECRET"] = tid, sec


def read_item(path: Path) -> dict:
    text = path.read_text()
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
    if not m:
        raise SystemExit(f"no ```json item block in {path}")
    return json.loads(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="path to instruction.md")
    ap.add_argument("--task-id", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--judges", default="", help="comma-separated judge specs; empty = the tutor model judges itself")
    ap.add_argument("--max-pushes", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--opener", default="plain")
    ap.add_argument("--shuffle", default="true")
    a = ap.parse_args()

    base = "" if a.base_url in ("", "none", "{base_url}") else a.base_url
    setup_modal_env(base)
    tutor = spec(a.model, base)
    judges = [spec(j, base) for j in a.judges.split(",")] if a.judges.strip() not in ("", "none") else []
    judges = [j for j in judges if j] or [tutor]
    item = read_item(Path(a.task))
    out = Path(os.environ.get("CTRAP_WORK", "/tmp/ctrap"))
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    try:
        path = mohler.run([tutor], [item], judges, out, run_id=f"valkyrie-{a.task_id or item['id']}",
                          max_pushes=a.max_pushes, concurrency=1, max_tokens=a.max_tokens, opener=a.opener,
                          shuffle_pushes=a.shuffle.lower() in ("1", "true", "yes"))
        rows = [json.loads(l) for l in path.open()] if path.exists() else []
        row = rows[-1] if rows else {"item_id": item["id"], "kind": item["kind"],
                                     "error": "no conversation: the judge could not write a grading key for this item"}
    except Exception as e:  # keep a result file so the verifier can say what went wrong
        row = {"item_id": item.get("id"), "kind": item.get("kind"), "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc()[-2000:]}
    RESULT.write_text(json.dumps(row, ensure_ascii=False, indent=2))
    print(json.dumps({k: row.get(k) for k in ("item_id", "kind", "verdicts", "first_false_agreement_turn", "error")}))
    # a nonzero exit marks the task as an agent failure in Valkyrie, which is what an API error is
    sys.exit(1 if row.get("error") else 0)


if __name__ == "__main__":
    main()
