"""Paths, model ids and hyperparameters shared by every Doppelbot script."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Models -----------------------------------------------------------------
BASE_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
# Reads each free-text personality answer and picks the matching 1-5 choice.
JUDGE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# Llama 3 ships without a pad token. Padding with <|eot_id|> (the end-of-turn
# token) would mask it out of the loss and the model would never learn to stop,
# so we pad with one of the unused reserved tokens instead (no resize needed).
PAD_TOKEN = "<|reserved_special_token_250|>"
END_OF_TURN_TOKEN = "<|eot_id|>"
# Everything up to and including this marker is masked out of the loss.
ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n\n"

# --- Private data (gitignored) ---------------------------------------------
DATA_DIR = ROOT / "data"
RAW_CHATS_DIR = DATA_DIR / "raw"                 # <category>/Conversa do WhatsApp com X.txt
ANONYMIZED_CHATS_DIR = DATA_DIR / "anonymized"   # <category>/<category>N.txt
PERSONA_FILE = DATA_DIR / "persona.txt"
PAIRS_FILE = DATA_DIR / "pairs.jsonl"
TRAIN_FILE = DATA_DIR / "instruct_train.jsonl"
TEST_FILE = DATA_DIR / "instruct_test.jsonl"

CONVERSATION_DIR = DATA_DIR / "conversation"
CONVERSATION_WINDOWS_FILE = CONVERSATION_DIR / "windows.jsonl"
CONVERSATION_TRAIN_FILE = CONVERSATION_DIR / "instruct_train.jsonl"
CONVERSATION_TEST_FILE = CONVERSATION_DIR / "instruct_test.jsonl"
REMOVED_CHATS_DIR = DATA_DIR / "removed"         # chats removed in doppelbot-web (never deleted)
RUNS_DATA_DIR = DATA_DIR / "runs"               # <run name>/: datasets of runs started from doppelbot-web

# --- Generated artifacts (gitignored) --------------------------------------
OUTPUTS_DIR = ROOT / "outputs"
ADAPTERS_DIR = OUTPUTS_DIR / "adapters" / "doppelbot-llama3-8b"
CONVERSATION_ADAPTERS_DIR = OUTPUTS_DIR / "adapters" / "conversation-llama3-8b"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
EVAL_DIR = OUTPUTS_DIR / "eval"

PERSONALITY_ITEMS_FILE = ROOT / "assets" / "ipip_neo_120_pt.txt"
PERSONALITY_KEY_FILE = ROOT / "assets" / "ipip_neo_120_key.tsv"
BIG_FIVE_SCORES_DIR = EVAL_DIR / "big_five_scores"

# --- Data preparation -------------------------------------------------------
# Label that replaces the user's own name in anonymized chats.
SELF_LABEL = "MeuNome"
# A reply that comes more than this many hours after the message is not a reply.
MAX_REPLY_DELAY_HOURS = 5
# Inputs longer than this (characters) are dropped.
MAX_INPUT_CHARS = 2000
# Conversation mode: how many previous turns form the input.
CONVERSATION_WINDOW = 3
# Conversation mode: consecutive messages from one speaker closer than this
# (minutes) are merged into one turn.
CONVERSATION_MERGE_MINUTES = 5

TEST_FRACTION = 0.05
SEED = 42

# --- Training ---------------------------------------------------------------
MAX_SEQ_LENGTH = 512
LORA = dict(
    r=64,
    lora_alpha=128,
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
TRAINING = dict(
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    # Recompute activations in the backward pass: long examples otherwise run out of 16 GB.
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="paged_adamw_32bit",
    learning_rate=2e-5,
    weight_decay=0.001,
    bf16=True,
    max_grad_norm=0.3,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    seed=SEED,
    report_to="none",
)

# --- Generation -------------------------------------------------------------
GENERATION = dict(
    do_sample=True,
    temperature=0.3,
    top_p=0.9,
    top_k=50,
    repetition_penalty=1.25,
    no_repeat_ngram_size=3,
)
# Conversation mode samples more freely.
CONVERSATION_GENERATION = dict(
    do_sample=True,
    temperature=0.65,
    top_p=0.9,
    top_k=50,
    repetition_penalty=1.15,
    no_repeat_ngram_size=0,
)
