"""Ask a model the 120 IPIP-NEO items (Big Five) and save its answers for scoring.

    uv run python -m doppelbot.eval.personality_test --model doppelbot
    uv run python -m doppelbot.eval.personality_test --model base                   # plain Llama 3
    uv run python -m doppelbot.eval.personality_test --model base --with-persona    # Llama 3 + persona prompt

The third variant separates what fine-tuning adds from what the persona prompt
alone already does.
"""

import argparse
from pathlib import Path

import torch

from .. import config
from ..model import generate, load_model
from ..prompts import PERSONALITY_TEST_PREFIX, load_persona, persona_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["doppelbot", "base"], default="doppelbot")
    parser.add_argument("--with-persona", action="store_true", help="give the base model the persona prompt too")
    parser.add_argument("--adapters", type=Path, default=config.ADAPTERS_DIR)
    parser.add_argument("--persona", type=Path, default=config.PERSONA_FILE)
    parser.add_argument("--category", default="Amigo", help="persona category to use for the test")
    parser.add_argument("--items", type=Path, default=config.PERSONALITY_ITEMS_FILE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    use_persona = args.model == "doppelbot" or args.with_persona
    name = args.model + ("_persona" if args.model == "base" and args.with_persona else "")
    output = args.output or config.EVAL_DIR / f"personality_{name}.txt"

    items = [line.strip() for line in args.items.read_text(encoding="utf-8").splitlines() if line.strip()]
    system = persona_prompt(load_persona(args.persona), args.category) if use_persona else None
    model, tokenizer = load_model(args.adapters if args.model == "doppelbot" else None)
    torch.manual_seed(args.seed)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for number, item in enumerate(items, start=1):
            print(f"Item {number}/{len(items)}")
            messages = [{"role": "user", "content": PERSONALITY_TEST_PREFIX + item}]
            if system:
                messages.insert(0, {"role": "system", "content": system})
            answer = generate(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
            f.write(f"--- Item {number} ---\nStatement: {item}\nAnswer: {answer}\n\n")
    print(f"Answers saved to {output}")


if __name__ == "__main__":
    main()
