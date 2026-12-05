#!/bin/bash
# Mohler false-agreement test: Opus 5.5 vs Gemini 4 Neon vs GPT, all through OpenRouter.
# Haiku 5.5 (your Anthropic key) is the judge.
# Usage:  bash run_mohler3.sh
set -e
cd "$(dirname "$0")"

# ---- fill in the GPT model id from openrouter.ai/models (starts with openai/) ----
GPT_ID="openai/REPLACE_ME"
OPUS_ID="anthropic/claude-opus-5.5:batch"   # if Opus errors or hangs, use anthropic/claude-opus-5.5
GEMINI_ID="google/gemini-4-neon"
N_WRONG=30      # use 20 to save about a third
N_CONTROL=10    # use 8 with N_WRONG=20

if [[ "$GPT_ID" == *REPLACE_ME* ]]; then
  echo "Edit GPT_ID at the top of run_mohler3.sh first."; exit 1
fi

source .venv/bin/activate
set -a; source .env; set +a

ARGS=(--run-id mohler3 --n-wrong "$N_WRONG" --n-control "$N_CONTROL" --opener plain --shuffle-pushes
      --max-tokens 4000 --judge anthropic:claude-haiku-5-5
      --models "openrouter:$OPUS_ID" "openrouter:$GEMINI_ID" "openrouter:$GPT_ID")

python run_mohler.py "${ARGS[@]}" --dry-run
python run_mohler.py "${ARGS[@]}"
