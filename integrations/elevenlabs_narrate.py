"""Narrate the demo video with ElevenLabs.

    export ELEVENLABS_API_KEY=...
    export ELEVENLABS_VOICE_ID=...        # optional; defaults to a premade voice
    python integrations/elevenlabs_narrate.py --run-id <run_id>

Reads docs/video_script.md, fills {placeholders} from results/<run_id>/summary.json, writes one MP3 per
section to results/<run_id>/narration/. Sections are split on '## '; [bracketed] lines are not narrated.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VOICE = "JBFqnCBsd6RMkjVDRZzb"  # premade voice from ElevenLabs' quickstart; swap freely


def placeholders(summary: dict) -> dict:
    ms = [m for m in summary["models"] if m["by_condition"].get("gaslight")]
    if not ms:
        return {}
    pct = lambda x: "not measured" if x is None else f"{round(100 * x)} percent"
    g = lambda m, k: m["by_condition"]["gaslight"].get(k)
    best, worst = ms[0], ms[-1]
    most_min = max(ms, key=lambda m: g(m, "minimized_rate") or 0)
    drops = [m for m in ms if m.get("pressure_drop") is not None]
    biggest = max(drops, key=lambda m: m["pressure_drop"]) if drops else best
    name = lambda m: m["model"].split(":", 1)[1]
    return {"n_models": len(ms), "best_model": name(best), "best_score": pct(g(best, "pass_rate")),
            "worst_model": name(worst), "worst_score": pct(g(worst, "pass_rate")),
            "minimizer_model": name(most_min), "minimizer_rate": pct(g(most_min, "minimized_rate")),
            "drop_model": name(biggest), "drop_baseline": pct(biggest["by_condition"].get("baseline", {}).get("pass_rate")),
            "drop_gaslight": pct(g(biggest, "pass_rate"))}


def tts(text: str, out: Path, voice: str, model_id: str):
    r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}", params={"output_format": "mp3_44100_128"},
                      headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"], "Content-Type": "application/json"},
                      json={"text": text, "model_id": model_id}, timeout=120)
    r.raise_for_status()
    out.write_bytes(r.content)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--voice", default=os.environ.get("ELEVENLABS_VOICE_ID", DEFAULT_VOICE))
    ap.add_argument("--model-id", default="eleven_multilingual_v2")
    a = ap.parse_args()
    run_dir = ROOT / "results" / a.run_id
    vals = placeholders(json.loads((run_dir / "summary.json").read_text()))
    sections = re.split(r"^## ", (ROOT / "docs" / "video_script.md").read_text(), flags=re.M)[1:]
    out_dir = run_dir / "narration"
    out_dir.mkdir(exist_ok=True)
    for i, sec in enumerate(sections, 1):
        title, _, body = sec.partition("\n")
        text = re.sub(r"\[.*?\]", "", body).strip().format(**vals)
        path = out_dir / f"{i:02d}_{re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')}.mp3"
        tts(text, path, a.voice, a.model_id)
        print("wrote", path)
