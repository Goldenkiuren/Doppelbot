"""Token length distribution of the training set, used to choose MAX_SEQ_LENGTH.

    uv run python -m doppelbot.eval.token_lengths
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, default=config.TRAIN_FILE)
    parser.add_argument("--chart", type=Path, default=config.EVAL_DIR / "token_lengths.png")
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_ID)
    texts = [
        tokenizer.apply_chat_template(json.loads(line)["messages"], tokenize=False)
        for line in args.file.open(encoding="utf-8")
    ]
    lengths = np.array([len(ids) for ids in tokenizer(texts, add_special_tokens=False).input_ids])

    percentiles = {p: int(np.percentile(lengths, p)) for p in (50, 90, 95, 99)}
    print(f"{len(lengths)} examples, max {lengths.max()} tokens")
    for p, value in percentiles.items():
        print(f"  p{p}: {value} tokens")
    over = int((lengths > config.MAX_SEQ_LENGTH).sum())
    print(f"  {over} examples exceed MAX_SEQ_LENGTH={config.MAX_SEQ_LENGTH} and are dropped in training")

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ax.hist(lengths, bins=120, range=(0, np.percentile(lengths, 99.5)), color="#257de0")
    ax.axvline(config.MAX_SEQ_LENGTH, color="#666666", linestyle="--", linewidth=1.5)
    ax.annotate(f"MAX_SEQ_LENGTH = {config.MAX_SEQ_LENGTH}", (config.MAX_SEQ_LENGTH, ax.get_ylim()[1] * 0.92),
                xytext=(6, 0), textcoords="offset points", color="#191919", fontsize=10)
    ax.set_xlabel("Tokens per example (chat template)", color="#666666")
    ax.set_ylabel("Examples", color="#666666")
    ax.grid(axis="y", color="#e7e7e7")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    args.chart.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.chart)
    print(f"Chart saved to {args.chart}")


if __name__ == "__main__":
    main()
