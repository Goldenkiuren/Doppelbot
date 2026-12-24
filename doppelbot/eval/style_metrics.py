"""Compare the bot's replies with the real ones on the held-out test split.

    uv run python -m doppelbot.eval.style_metrics --n 100

For each sampled test example the model gets exactly the prompt it was trained
with (persona system prompt + message) and its reply is compared with yours:
length, number of lines, lexical richness (type-token ratio) and semantic
similarity (cosine similarity of sentence embeddings).
"""

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import config
from ..model import generate, load_model

WORD_RE = re.compile(r"\w+")


def text_metrics(texts: list[str]) -> dict[str, float]:
    words_per_reply = [len(WORD_RE.findall(t)) for t in texts]
    lines_per_reply = [t.count("\n") + 1 for t in texts]
    words_per_line = [len(WORD_RE.findall(line)) for t in texts for line in t.split("\n") if line.strip()]
    all_words = WORD_RE.findall(" ".join(texts).lower())
    return {
        "Words per reply (mean)": np.mean(words_per_reply),
        "Words per reply (std)": np.std(words_per_reply),
        "Lines per reply (mean)": np.mean(lines_per_reply),
        "Lines per reply (std)": np.std(lines_per_reply),
        "Words per line (mean)": np.mean(words_per_line) if words_per_line else 0.0,
        "Type-token ratio": len(set(all_words)) / len(all_words) if all_words else 0.0,
    }


def semantic_similarity(references: list[str], predictions: list[str]) -> float:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(config.EMBEDDING_MODEL_ID)
    a = encoder.encode(references, normalize_embeddings=True)
    b = encoder.encode(predictions, normalize_embeddings=True)
    return float(np.mean(np.sum(a * b, axis=1)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100, help="number of test examples to sample")
    parser.add_argument("--test-file", type=Path, default=config.TEST_FILE)
    parser.add_argument("--adapters", type=Path, default=config.ADAPTERS_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.EVAL_DIR)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    if not args.test_file.is_file():
        raise SystemExit(f"Test file '{args.test_file}' not found. Run doppelbot.data.build_instruct first.")
    examples = [json.loads(line)["messages"] for line in args.test_file.open(encoding="utf-8")]
    sample = random.Random(args.seed).sample(examples, min(args.n, len(examples)))

    model, tokenizer = load_model(args.adapters)
    torch.manual_seed(args.seed)
    references, predictions = [], []
    for i, messages in enumerate(sample, start=1):
        print(f"Example {i}/{len(sample)}")
        references.append(messages[-1]["content"])
        predictions.append(generate(model, tokenizer, messages[:-1]))

    human, bot = text_metrics(references), text_metrics(predictions)
    table = pd.DataFrame({"Metric": list(human), "Human": list(human.values()), "Doppelbot": list(bot.values())}).round(4)
    similarity = semantic_similarity(references, predictions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "style_metrics.txt"
    report.write_text(
        f"Style metrics on {len(sample)} held-out examples (seed {args.seed})\n\n"
        f"{table.to_string(index=False)}\n\n"
        f"Mean cosine similarity, human vs. bot reply: {similarity:.4f}\n",
        encoding="utf-8",
    )
    with (args.output_dir / "style_samples.jsonl").open("w", encoding="utf-8") as f:
        for messages, prediction in zip(sample, predictions):
            f.write(json.dumps({
                "input": messages[-2]["content"],
                "human": messages[-1]["content"],
                "doppelbot": prediction,
            }, ensure_ascii=False) + "\n")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
