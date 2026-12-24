#!/usr/bin/env bash
# Conversation-mode pipeline for one two-person chat: windows -> chat format + split -> fine-tune.
#
#   ./scripts/run_conversation_pipeline.sh data/raw/chat.txt "Name A in export" "Name B in export" [LabelA LabelB]
#
# The optional labels replace the real names in the dataset (default: A and B).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$#" -ne 3 ] && [ "$#" -ne 5 ]; then
    echo "Usage: $0 CHAT_FILE \"Name A\" \"Name B\" [LabelA LabelB]"
    exit 1
fi
LABEL_A="${4:-A}"
LABEL_B="${5:-B}"

echo ">>> 1/3  Building conversation windows"
uv run python -m doppelbot.data.build_conversation_windows "$1" --speakers "$2" "$3" --labels "$LABEL_A" "$LABEL_B"

echo ">>> 2/3  Chat format and test split"
uv run python -m doppelbot.data.build_instruct --conversation

echo ">>> 3/3  Fine-tuning"
uv run doppelbot-train --conversation

echo "Done. Try it: uv run doppelbot-web --conversation"
