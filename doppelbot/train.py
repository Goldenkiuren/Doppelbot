"""Step 4: QLoRA fine-tuning of Llama 3 8B Instruct on the training split.

    uv run doppelbot-train                    # reply mode
    uv run doppelbot-train --conversation     # conversation mode
    uv run doppelbot-train --resume           # continue from the last checkpoint

Each example is rendered with Llama 3's own chat template, so training sees the
same format as chat and evaluation. The loss is computed only on the assistant's
turn (your reply plus <|eot_id|>), not on the persona prompt or the input.
"""

import argparse
import json
import time
from pathlib import Path

from . import config
from .prompts import conversation_window, read_conversation_system_prompt


def load_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_ID)
    tokenizer.pad_token = config.PAD_TOKEN
    tokenizer.padding_side = "right"
    return tokenizer


def prepare_dataset(train_file: Path, tokenizer, max_seq_length: int):
    """Render each conversation with the chat template; drop the ones that would be truncated."""
    from datasets import load_dataset

    dataset = load_dataset("json", data_files=str(train_file), split="train")

    def render(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        return {"text": text, "n_tokens": len(tokenizer(text, add_special_tokens=False).input_ids)}

    dataset = dataset.map(render, remove_columns=dataset.column_names)
    before = len(dataset)
    # A truncated example could lose its whole reply, leaving nothing to learn from.
    dataset = dataset.filter(lambda e: e["n_tokens"] <= max_seq_length)
    print(f"{len(dataset)} examples ({before - len(dataset)} dropped for exceeding {max_seq_length} tokens)")
    return dataset.remove_columns("n_tokens")


def completion_only_collator(tokenizer):
    from trl import DataCollatorForCompletionOnlyLM

    header_ids = tokenizer.encode(config.ASSISTANT_HEADER, add_special_tokens=False)
    return DataCollatorForCompletionOnlyLM(response_template=header_ids, tokenizer=tokenizer)


def train(train_file: Path, output_dir: Path, checkpoints_dir: Path, resume: bool, max_steps: int) -> None:
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    from transformers import AutoModelForCausalLM

    from .model import quantization_config

    if not train_file.is_file():
        raise SystemExit(f"Training file '{train_file}' not found. Run doppelbot.data.build_instruct first.")

    tokenizer = load_tokenizer()
    dataset = prepare_dataset(train_file, tokenizer, config.MAX_SEQ_LENGTH)

    print(f"Loading {config.BASE_MODEL_ID} in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_ID, quantization_config=quantization_config(), device_map="auto"
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        peft_config=LoraConfig(**config.LORA),
        data_collator=completion_only_collator(tokenizer),
        args=SFTConfig(
            output_dir=str(checkpoints_dir),
            dataset_text_field="text",
            max_seq_length=config.MAX_SEQ_LENGTH,
            packing=False,
            # The chat template already starts with <|begin_of_text|>.
            dataset_kwargs={"add_special_tokens": False},
            max_steps=max_steps,
            **config.TRAINING,
        ),
    )
    trainer.train(resume_from_checkpoint=resume or None)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Adapters saved to {output_dir}")


def write_metadata(output_dir: Path, train_file: Path, conversation: bool, label: str | None = None) -> None:
    """Save what doppelbot-web needs to set itself up: the mode, plus the personas it was trained
    on (reply mode) or the prompt language and the speaker labels (conversation mode)."""
    meta = {
        "mode": "conversation" if conversation else "reply",
        "label": label or time.strftime("%d/%m %H:%M"),  # shown in doppelbot-web's model menu
        "base_model": config.BASE_MODEL_ID,
    }
    if not conversation:  # the personas (chat categories) it was trained on
        with train_file.open(encoding="utf-8") as f:
            categories = {json.loads(line).get("category") for line in f if line.strip()}
        if None not in categories:
            meta["categories"] = sorted(categories)
    if conversation:
        with train_file.open(encoding="utf-8") as f:
            first = json.loads(f.readline())
        found = read_conversation_system_prompt(first["messages"][0]["content"])
        if found:
            meta["lang"], meta["speakers"] = found[0], list(found[1])
            window = conversation_window(first["messages"][1]["content"], found[1])
            if window:  # doppelbot-web and doppelbot-converse show the model this many turns
                meta["window"] = window
    (output_dir / "doppelbot.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conversation", action="store_true", help="train the conversation-mode model")
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoints-dir", type=Path)
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    parser.add_argument("--label", help="name shown in doppelbot-web's model menu (default: the date)")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early (for a quick smoke test)")
    args = parser.parse_args()

    if args.conversation:
        train_file, output_dir = config.CONVERSATION_TRAIN_FILE, config.CONVERSATION_ADAPTERS_DIR
        checkpoints = config.CHECKPOINTS_DIR / "conversation"
    else:
        train_file, output_dir = config.TRAIN_FILE, config.ADAPTERS_DIR
        checkpoints = config.CHECKPOINTS_DIR / "reply"
    train_file, output_dir = args.train_file or train_file, args.output_dir or output_dir
    train(train_file, output_dir, args.checkpoints_dir or checkpoints, args.resume, args.max_steps)
    write_metadata(output_dir, train_file, args.conversation, args.label)


if __name__ == "__main__":
    main()
