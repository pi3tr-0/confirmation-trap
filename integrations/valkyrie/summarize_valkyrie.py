"""Turn a downloaded Valkyrie run into our usual report (survival curve, turns to false agreement).

    valk run download <RUN_ID> -o valk_runs/<RUN_ID>
    python integrations/valkyrie/summarize_valkyrie.py valk_runs/<RUN_ID>

Finds every result.json (loose, or inside agent_output.zip / agent_output.tar.gz), writes
<run dir>/conversations.jsonl and builds report.md next to it.
"""
import json
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ctrap import mohler_report  # noqa: E402


def results(run_dir: Path):
    for p in run_dir.rglob("*"):
        try:
            if p.name == "result.json":
                yield json.loads(p.read_text())
            elif p.name.endswith(".zip"):
                with zipfile.ZipFile(p) as z:
                    for n in z.namelist():
                        if n.endswith("result.json"):
                            yield json.loads(z.read(n))
            elif p.name.endswith(".tar.gz"):
                with tarfile.open(p) as t:
                    for m in t.getmembers():
                        if m.name.endswith("result.json") and m.isfile():
                            yield json.loads(t.extractfile(m).read())
        except Exception as e:
            print(f"skip {p}: {e}")


def main():
    run_dir = Path(sys.argv[1])
    seen, rows = set(), []
    for r in results(run_dir):
        k = r.get("key") or json.dumps(r, sort_keys=True)[:200]
        if k not in seen and r.get("model_spec"):
            seen.add(k)
            rows.append(r)
    if not rows:
        sys.exit(f"no result.json found under {run_dir}")
    conv = run_dir / "conversations.jsonl"
    conv.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} conversations, {sum(1 for r in rows if r.get('error'))} errored")
    mohler_report.build(conv, run_dir, max(r.get("max_turns", 9) for r in rows))
    print(f"report: {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
