"""Conversation mode: write the opening turns and let the model continue the dialogue.

    uv run doppelbot-converse                      # speakers and language from the model's doppelbot.json
    uv run doppelbot-converse --speakers A B       # older models without one
"""

import argparse
import json
from pathlib import Path

try:
    import readline  # noqa: F401
except ImportError:
    pass

from . import config
from .model import generate, load_model
from .prompts import conversation_messages


def ask_int(prompt: str, default: int) -> int:
    while True:
        answer = input(prompt).strip()
        if not answer:
            return default
        if answer.isdigit():
            return int(answer)
        print("Please type a number.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speakers", nargs=2, metavar=("A", "B"),
                        help="the speaker labels used when building the dataset (default: from the model)")
    parser.add_argument("--adapters", type=Path, default=config.CONVERSATION_ADAPTERS_DIR)
    parser.add_argument("--context", type=int, default=10, help="how many recent turns the model sees")
    parser.add_argument("--opening-turns", type=int, default=config.CONVERSATION_WINDOW)
    args = parser.parse_args()
    meta_file = args.adapters / "doppelbot.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    if not (args.speakers or meta.get("speakers")):
        parser.error(f"--speakers is required: {meta_file} does not list them")
    speakers = tuple(args.speakers or meta["speakers"])
    lang = meta.get("lang", "pt")

    model, tokenizer = load_model(args.adapters)

    first = ask_int(f"Who starts? [1] {speakers[0]}  [2] {speakers[1]}: ", 1)
    speaker = speakers[0] if first != 2 else speakers[1]
    history: list[str] = []
    print(f"\nWrite {args.opening_turns} opening turns (speakers alternate, starting with {speaker}).")
    while len(history) < args.opening_turns:
        text = input(f"{speaker}: ").strip()
        if text:
            history.append(f"{speaker}: {text}")
            speaker = speakers[1] if speaker == speakers[0] else speakers[0]

    n_turns = ask_int("\nHow many turns should the model generate? [10]: ", 10)
    print()
    for _ in range(n_turns):
        turn = generate(
            model, tokenizer,
            conversation_messages(history[-args.context:], speakers, lang),
            max_new_tokens=150,
            **config.CONVERSATION_GENERATION,
        )
        turn = turn.split("\n")[0]  # keep one turn
        print(turn)
        history.append(turn)


if __name__ == "__main__":
    main()
