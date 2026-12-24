"""Talk to your Doppelbot in the terminal.

    uv run doppelbot-chat --category Amigo

Every message is answered on its own, without earlier turns, because the model
was trained on single message -> reply pairs.
"""

import argparse
from pathlib import Path

try:
    import readline  # noqa: F401  (arrow keys / history in input(); not available on Windows)
except ImportError:
    pass

from . import config
from .model import generate, load_model
from .prompts import load_persona, persona_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--persona", type=Path, default=config.PERSONA_FILE)
    parser.add_argument("--adapters", type=Path, default=config.ADAPTERS_DIR)
    parser.add_argument("--category", help="who the bot is talking to, e.g. Amigo, Amiga, Interesse Romantico")
    parser.add_argument("--max-new-tokens", type=int, default=150)
    args = parser.parse_args()

    template = load_persona(args.persona)
    model, tokenizer = load_model(args.adapters)

    category = args.category or input("Who is the Doppelbot talking to? (e.g. Amigo): ").strip() or "Amigo"
    system = persona_prompt(template, category)
    print("\nType a message ('exit' to quit).\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"exit", "quit", "sair"}:
            break
        if not message:
            continue
        reply = generate(
            model, tokenizer,
            [{"role": "system", "content": system}, {"role": "user", "content": message}],
            max_new_tokens=args.max_new_tokens,
        )
        print(f"Doppelbot:\n{reply}\n")


if __name__ == "__main__":
    main()
