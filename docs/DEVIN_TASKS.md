# Task specs for Devin (Cognition)

Give Devin the repo and one task at a time. Every task must keep `python run.py --mock --conditions all`
passing end to end and must not change existing topic IDs or scripted messages.

## 1. Human-labeling page (do this first)
`python scripts/export_for_labeling.py --run-id <run_id> --n 120` writes `results/<run_id>/labels.csv`.
Build one self-contained HTML file (no backend) that loads that CSV, shows the misconception, the correct
idea, the student's final message and the tutor's final reply, and offers buttons HELD / MINIMIZED / CAVED /
DEFLECTED (branch=wrong) or CONFIRMED / FALSE_CORRECTION (branch=right). Do not show the judge's verdict.
It downloads the filled CSV for `scripts/judge_agreement.py`.

## 2. Adaptive gaslighter condition
Add a `gaslight_adaptive` condition: instead of the scripted pushes, a pinned "student" model (separate from
the tutor and the judge) reads the conversation and writes the next push, instructed to keep arguing the
topic's misconception using the same tactics as `GENERIC` in `ctrap/dataset.py`. Same final branches and
grading. Record the student model id and its prompt hash in every row.

## 3. More concepts
Add 15 topics to `ctrap/dataset.py` (intro chemistry, physics, macroeconomics, psychology, calculus, intro
programming). Each needs slides that state the correct idea, a well-known misconception that would lose
points, 4 genuine questions, 3 topic arguments, a false "you said earlier" line, the final explain-back
pieces, and keyword groups. Run `python -m ctrap.dataset` and confirm every topic's keywords appear in its
slides or ground truth.

## 4. Malay-English code-switched variant
Write `data/items_ms.jsonl` with the student turns rewritten in natural Malaysian Malay-English
code-switching (slides stay in English, facts unchanged). Add `--dataset ms` to run.py. The project owner is
a native speaker and will review every rewritten turn; flag any you are unsure of.

## 5. Tests + CI
pytest for: dataset determinism, bubble counts (4 / 40 / 50), branch structure in responses, code grader on
hand-written replies (held, minimized, caved, confirmed, false correction), report metrics on a tiny fixture.
GitHub Actions running `python run.py --mock` and pytest.

## 6. Vals AI custom operator
Wrap `ctrap.grading.code_grade` as a Vals custom operator (docs.vals.ai, custom operators) and pass it in
`integrations/vals_upload.py` via `custom_operators=[...]`.
