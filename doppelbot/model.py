"""Loading the 4-bit base model (optionally with LoRA adapters) and generating replies."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from . import config


def quantization_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_model(adapters: str | Path | None = None):
    """Return (model, tokenizer). With `adapters=None` you get the plain base model."""
    if adapters and not Path(adapters).is_dir():
        raise SystemExit(
            f"No adapters found at '{adapters}'. Train first (uv run doppelbot-train) "
            "or point --adapters to a folder of trained adapters."
        )
    print(f"Loading {config.BASE_MODEL_ID} in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_ID,
        quantization_config=quantization_config(),
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapters or config.BASE_MODEL_ID)
    if adapters:
        from peft import PeftModel

        print(f"Applying LoRA adapters from {adapters}...")
        model = PeftModel.from_pretrained(model, str(adapters))
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, messages: list[dict], max_new_tokens: int = 150, **sampling) -> str:
    """Generate the assistant's next turn for a chat-formatted list of messages."""
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    params = {**config.GENERATION, **sampling}
    end_of_turn = tokenizer.convert_tokens_to_ids(config.END_OF_TURN_TOKEN)
    with torch.no_grad():
        output = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            eos_token_id=[tokenizer.eos_token_id, end_of_turn],
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            **params,
        )
    return tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True).strip()
