"""Step 3: wrap the examples in chat messages and hold out a test split.

Reply mode (default): each pair becomes
    system    = your persona prompt, filled in for the pair's category
    user      = the contact's message
    assistant = your reply

Conversation mode (--conversation): each window becomes
    system    = the conversation-simulator prompt
    user      = the previous turns
    assistant = the next turn

A fixed-seed random 5% of the examples goes to the test file and is never
trained on; the evaluation scripts read it.
"""

import argparse
import json
import random
from pathlib import Path

from .. import config
from ..prompts import conversation_messages, load_persona, persona_prompt


def reply_example(pair: dict, persona_template: str) -> list[dict]:
    return [
        {"role": "system", "content": persona_prompt(persona_template, pair["category"])},
        {"role": "user", "content": pair["input"]},
        {"role": "assistant", "content": pair["output"]},
    ]


def conversation_example(window: dict) -> list[dict]:
    messages = conversation_messages(window["input"], tuple(window["speakers"]), window.get("lang", "pt"))
    return messages + [{"role": "assistant", "content": window["output"]}]


def write_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


def build(in_file: Path, train_file: Path, test_file: Path, persona: Path | None,
          test_fraction: float, seed: int) -> None:
    if not in_file.is_file():
        raise SystemExit(f"Input file '{in_file}' not found. Run step 2 first.")
    records = [json.loads(line) for line in in_file.open(encoding="utf-8") if line.strip()]

    if persona is None:
        examples = [{"messages": conversation_example(r)} for r in records]
    else:
        template = load_persona(persona)
        # The category rides along so the trained model can list the personas it knows; training ignores it.
        examples = [{"messages": reply_example(r, template), "category": r["category"]}
                    for r in records if r.get("input") and r.get("output")]

    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    test_ids = set(order[:round(len(examples) * test_fraction)])
    train = [e for i, e in enumerate(examples) if i not in test_ids]
    test = [e for i, e in enumerate(examples) if i in test_ids]

    # Short exchanges repeat ("kkk" -> "kkk"); a test example the model also
    # trained on would not be held out, so exact duplicates leave the test set.
    seen = {json.dumps(e["messages"], ensure_ascii=False) for e in train}
    held_out = [e for e in test if json.dumps(e["messages"], ensure_ascii=False) not in seen]

    write_jsonl(train_file, train)
    write_jsonl(test_file, held_out)
    print(f"{len(train)} training examples -> {train_file}")
    print(f"{len(held_out)} held-out test examples -> {test_file}"
          f" ({len(test) - len(held_out)} dropped as duplicates of training examples)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conversation", action="store_true", help="build conversation-mode examples")
    parser.add_argument("--persona", type=Path, default=config.PERSONA_FILE, help="persona prompt (reply mode)")
    parser.add_argument("--in-file", type=Path)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--test-file", type=Path)
    parser.add_argument("--test-fraction", type=float, default=config.TEST_FRACTION)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    if args.conversation:
        defaults = (config.CONVERSATION_WINDOWS_FILE, config.CONVERSATION_TRAIN_FILE, config.CONVERSATION_TEST_FILE)
        persona = None
    else:
        defaults = (config.PAIRS_FILE, config.TRAIN_FILE, config.TEST_FILE)
        persona = args.persona
    build(
        args.in_file or defaults[0],
        args.train_file or defaults[1],
        args.test_file or defaults[2],
        persona,
        args.test_fraction,
        args.seed,
    )


if __name__ == "__main__":
    main()
