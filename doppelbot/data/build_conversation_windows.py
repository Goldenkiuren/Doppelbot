"""Step 2 (conversation mode): sliding windows over a two-person chat.

Instead of learning one person's replies, conversation mode learns the whole
dialogue: given the last N turns (default 3), predict the next turn, whoever
says it. Turns are written as "Name: text".

    uv run python -m doppelbot.data.build_conversation_windows chat1.txt chat2.txt \
        --speakers "Name in export A" "Name in export B" --labels A B

`--labels` replaces the real names in the training data (recommended).
Output: data/conversation/windows.jsonl with {"input", "output", "speakers", "lang"}.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

from .. import config
from ..whatsapp import clean_text, detect_language, merge_turns, parse_chat


def build(chats: list[Path], speakers: tuple[str, str], labels: tuple[str, str], window: int, out_file: Path) -> None:
    rename = dict(zip(speakers, labels))
    examples = []
    for path in chats:
        messages = []
        for message in parse_chat(path, authors=set(speakers)):
            message.text = clean_text(message.text)
            if message.text:
                message.author = rename[message.author]
                messages.append(message)

        turns = merge_turns(messages, max_gap=timedelta(minutes=config.CONVERSATION_MERGE_MINUTES))
        lang = detect_language([turn.text for turn in turns])  # picks the prompt language
        lines = [f"{turn.author}: {turn.text}" for turn in turns]
        for i in range(len(lines) - window):
            examples.append({
                "input": lines[i:i + window],
                "output": lines[i + window],
                "speakers": list(labels),
                "lang": lang,
            })
        print(f"{path.name}: {len(turns)} turns ({'English' if lang == 'en' else 'Portuguese'})")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    print(f"Windows written: {len(examples)} -> {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chats", nargs="+", type=Path, help="exported chats (.txt, or the .zip WhatsApp makes)")
    parser.add_argument("--speakers", nargs=2, required=True, metavar=("A", "B"),
                        help="the two names exactly as they appear in the export")
    parser.add_argument("--labels", nargs=2, metavar=("A", "B"),
                        help="names to use in the dataset instead (default: keep the real names)")
    parser.add_argument("--window", type=int, default=config.CONVERSATION_WINDOW)
    parser.add_argument("--out-file", type=Path, default=config.CONVERSATION_WINDOWS_FILE)
    args = parser.parse_args()
    build(args.chats, tuple(args.speakers), tuple(args.labels or args.speakers), args.window, args.out_file)


if __name__ == "__main__":
    main()
