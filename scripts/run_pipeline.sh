#!/usr/bin/env bash
# Full reply-mode pipeline: anonymize -> reply pairs -> chat format + split -> fine-tune.
#
#   ./scripts/run_pipeline.sh "Your Name"
#
# Expects your exports in data/raw/<Category>/ and your persona in data/persona.txt.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 \"Your name as it appears in the WhatsApp exports\""
    exit 1
fi

echo ">>> 1/4  Anonymizing chats"
uv run python -m doppelbot.data.anonymize "$1"

echo ">>> 2/4  Building message -> reply pairs"
uv run python -m doppelbot.data.build_reply_pairs

echo ">>> 3/4  Adding the persona prompt and holding out a test split"
uv run python -m doppelbot.data.build_instruct

echo ">>> 4/4  Fine-tuning (about 4 hours on an RTX 4080 Super)"
uv run doppelbot-train

echo "Done. Chat with it: uv run doppelbot-web  (or uv run doppelbot-chat in the terminal)"
