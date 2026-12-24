"""Step 2 (reply mode): turn anonymized chats into (message -> your reply) pairs.

Consecutive messages from the same person are merged into one turn. Each time a
contact's turn is followed by yours, that is a pair, unless:
  - you took more than 5 hours to answer,
  - either side is empty after cleaning (media, deleted messages, calls, links, emoji),
  - the contact's turn is longer than 2000 characters, or
  - you were talking to Meta AI (an @-mention of a long number) and it answered.

Output: data/pairs.jsonl with {"input", "output", "category"} per line.
"""

import argparse
import json
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path

from .. import config
from ..whatsapp import Turn, clean_text, merge_turns, parse_chat

META_AI_MENTION = re.compile(r"@(\d{10,})")


def drop_meta_ai_exchanges(turns: list[Turn], contact: str, stats: Counter) -> list[Turn]:
    """Remove each turn of yours that mentions Meta AI, together with the reply after it."""
    kept = []
    skip_next = False
    for i, turn in enumerate(turns):
        if skip_next:
            skip_next = False
            continue
        next_turn = turns[i + 1] if i + 1 < len(turns) else None
        if (
            next_turn is not None
            and turn.author == config.SELF_LABEL
            and META_AI_MENTION.search(turn.text)
            and next_turn.author == contact
        ):
            stats["meta_ai_exchanges"] += 1
            skip_next = True
            continue
        kept.append(turn)
    return kept


def reply_pairs(turns: list[Turn], stats: Counter) -> list[dict]:
    pairs = []
    max_delay = timedelta(hours=config.MAX_REPLY_DELAY_HOURS)
    for previous, current in zip(turns, turns[1:]):
        if previous.author == config.SELF_LABEL or current.author != config.SELF_LABEL:
            continue
        stats["candidates"] += 1
        if current.timestamp - previous.timestamp > max_delay:
            stats["too_slow"] += 1
            continue
        message, reply = clean_text(previous.text), clean_text(current.text)
        if not message or not reply:
            stats["empty"] += 1
            continue
        if len(message) > config.MAX_INPUT_CHARS:
            stats["too_long"] += 1
            continue
        pairs.append({"input": message, "output": reply})
    return pairs


def build(in_dir: Path, out_file: Path) -> None:
    if not in_dir.is_dir():
        raise SystemExit(f"Input folder '{in_dir}' not found. Run doppelbot.data.anonymize first.")

    stats: Counter = Counter()
    dataset = []
    for category_dir in sorted(p for p in in_dir.iterdir() if p.is_dir()):
        category = category_dir.name
        for path in sorted(category_dir.glob("*.txt")):
            contact = path.stem
            messages = parse_chat(path, authors={config.SELF_LABEL, contact})
            turns = drop_meta_ai_exchanges(merge_turns(messages), contact, stats)
            pairs = reply_pairs(turns, stats)
            dataset.extend({**pair, "category": category} for pair in pairs)
            stats["files"] += 1

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for pair in dataset:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"Files read:                   {stats['files']}")
    print(f"Candidate pairs:              {stats['candidates']}")
    print(f"  dropped, reply > {config.MAX_REPLY_DELAY_HOURS}h:       {stats['too_slow']}")
    print(f"  dropped, empty after clean: {stats['empty']}")
    print(f"  dropped, input > {config.MAX_INPUT_CHARS} chars: {stats['too_long']}")
    print(f"Meta AI exchanges removed:    {stats['meta_ai_exchanges']}")
    print(f"Pairs written:                {len(dataset)} -> {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in-dir", type=Path, default=config.ANONYMIZED_CHATS_DIR)
    parser.add_argument("--out-file", type=Path, default=config.PAIRS_FILE)
    args = parser.parse_args()
    build(args.in_dir, args.out_file)


if __name__ == "__main__":
    main()
