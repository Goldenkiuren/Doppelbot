# Doppelbot

*[Leia em português](README.pt-BR.md)*

[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)](#requirements)
[![Llama 3 + QLoRA](https://img.shields.io/badge/model-Llama%203%208B%20%2B%20QLoRA-0467DF?logo=meta&logoColor=white)](#how-it-works)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Doppelbot fine-tunes Llama 3 8B Instruct on your WhatsApp conversations so that it answers
messages the way you do**: same length, same slang, same sense of humor. It trains on a single
16 GB consumer GPU with QLoRA, and you talk to it in a retro pixel chat window in the browser.
It also tests whether the model picks up your personality: you, your Doppelbot and plain
Llama 3 all take the same Big Five test, and the scores are compared.

![The Doppelbot chat window in use: switching the language, chatting as a friend, an unread reply in another chat, training a new model with its loss curve, switching to it, and conversation mode](assets/demo.gif)

<sub>Demo mode: canned replies, made-up chats and a simulated training run, sped up 3×. No model or GPU involved.</sub>

Built for the Natural Language Processing course at UFRGS (2025). Code by Augusto Mattei
Grohmann. Report by Augusto Mattei Grohmann, Rodrigo Brock, Artur Miozzo and João Pedro Alves
Liz; Augusto, Artur and João each trained a Doppelbot on their own chats for the experiments.

## How it works

```mermaid
flowchart LR
    A["WhatsApp exports<br/>one folder per relationship"] --> B[Anonymize]
    B --> C["Message → reply pairs<br/>filtering and cleaning"]
    C --> D["Llama 3 chat format<br/>persona system prompt"]
    D --> E["QLoRA fine-tuning<br/>loss on replies only"]
    E --> F[LoRA adapters]
    F --> G["Pixel chat window<br/>or terminal"]
    F --> H["Evaluation<br/>style + Big Five"]
```

1. **Anonymize.** Sender names become labels (`MeuNome`, `Amigo3`, ...). Chats live in
   folders by relationship (friend, romantic interest, ...), and the folder name becomes the
   example's *category*.
2. **Build pairs.** Consecutive messages from one person are merged into a turn. Every
   contact turn followed by one of yours becomes a training pair, unless the reply took more
   than 5 hours, the input is over 2,000 characters, or nothing is left after removing media,
   deleted messages, missed calls, links and emoji. Exchanges with Meta AI are dropped.
3. **Chat format.** Each pair becomes a Llama 3 conversation: a persona **system prompt**
   (who you are, how you write, and who you are talking to), the contact's message as
   **user**, and your reply as **assistant**. A fixed-seed 5% is held out for evaluation.
4. **Fine-tune.** QLoRA on all attention and MLP projections (r = 64, α = 128), one epoch.
   The loss covers only the reply and its end-of-turn token, about 9% of the tokens; the
   shared ~250-token system prompt is masked out.

Reference data: 103 chats → 32,938 pairs. One epoch takes about 6 hours on an RTX 4080 Super.

### Two modes

| | **Reply mode** (default) | **Conversation mode** |
|---|---|---|
| Learns | how *you* reply to a message | how a two-person dialogue continues |
| Input | one message from a contact | the last 3 turns, as `Name: text` |
| Output | your reply | the next turn, whoever says it (one or more messages) |
| Data | many chats, grouped by relationship | one or more chats between the same two people |
| Memory | none: each message is answered on its own | the last 3 turns, as in training |

### Evaluation

- **Style:** on held-out pairs, the bot's reply is compared with the real one: length, lines
  per reply, lexical richness (type-token ratio) and semantic similarity (MiniLM embeddings).
- **Personality:** the Doppelbot, plain Llama 3 and Llama 3 with the same persona prompt
  answer the 120 statements of the IPIP-NEO-120 Big Five test in free text. The third one
  separates what fine-tuning adds from what the prompt alone does.
- **Scoring:** a local judge model (Qwen2.5-7B-Instruct) maps each free-text answer to the
  closest of the test's five choices, and the IPIP-NEO-120 key turns the choices into facet
  scores (4–20). Each model is then compared with the person's own test result by the
  Euclidean distance over the five traits.

The judge was checked against hand scoring of 240 answers from an earlier training run:

| Answers from | Mean gap to hand score | Correlation | Distance to the human (hand → judge) |
|---|---|---|---|
| Doppelbot | 0.9 points | 0.93 | 7.00 → 6.87 |
| Llama 3 | 1.7 points | 0.90 | 10.55 → 8.72 |

Most judge errors come from double negatives in plain Llama 3's "as an AI, nothing bothers
me" answers. They make Llama 3 look closer to the human than it is, so they work against the
Doppelbot, not in its favor.

## Results

> [!NOTE]
> These results come from the **first version** of the project (2025, the course report).
> That version had four problems that the current code fixes:
> - training used a different chat format from the one the model was later prompted with;
> - the model never learned to end its reply, which explains the long replies below;
> - the loss included the system prompt;
> - the style test ran without the persona prompt, on examples seen in training, with no fixed seed.
>
> The current code has not been retrained on the full dataset, so the numbers describe the
> first version, not what the current code produces.

**Style**, on 100 replies: the author's real replies against the Doppelbot's.

| | Author | Doppelbot |
|---|---|---|
| Words per reply | 12.4 | 70.9 |
| Lines per reply | 1.95 | 4.29 |
| Words per line | 6.4 | 21.0 |
| Lexical richness (type-token ratio) | 0.38 | 0.22 |
| Semantic similarity to the real reply | | 0.32 |

**Personality**, with hand-scored answers: mean facet score per trait (4–20). The distance is
Euclidean over the five traits; lower means closer to the author.

| Trait | Author | Doppelbot | Llama 3 |
|---|---|---|---|
| Neuroticism | 14.7 | 15.2 | 6.3 |
| Openness | 16.7 | 12.5 | 13.7 |
| Conscientiousness | 14.0 | 11.8 | 16.0 |
| Agreeableness | 17.7 | 12.5 | 15.0 |
| Extraversion | 14.7 | 14.5 | 10.0 |
| **Distance to the author** | | **7.01** | **10.56** |

Fine-tuning brings the model's personality closer to the author's, mostly in neuroticism and
extraversion, while its replies run about six times longer than the author's. The Llama 3
baseline had no persona prompt, so this run does not separate what fine-tuning adds from what
the prompt alone does; the current evaluation adds Llama 3 with the persona prompt for that.

### An example

The same message sent to two models in reply mode. These are real outputs of the current code,
from a model trained on one friend's chat (about 5,000 examples). Replies are sampled, so they
vary from run to run.

**Message:** "viu que o show foi cancelado?" *(did you see the show got cancelled?)*

| Llama 3 with the persona prompt | Doppelbot trained on one friend's chat |
|---|---|
| "Ahhh! Sim, eu vi! Eu estava esperando para ver a próxima temporada desse show, mas parece que foi cortado pela rede... É sempre triste quando isso acontece. Mas vamos falar sobre algo melhor - você tem alguma sugestão de novo show ou série que devemos assistir?!" | "Sim"<br><br>"Não sei pq mas parece ser verdade" |
| *Ahhh! Yes, I saw it! I was waiting for the next season of that show, but it looks like the network cut it... It's always sad when that happens. But let's talk about something better - do you have any suggestion for a new show or series we should watch?!* | *Yes*<br><br>*Don't know why but it seems to be true* |

The Doppelbot answers in two short messages, while plain Llama 3 writes a paragraph and
changes the subject.

## Getting started

### Requirements

- **Python 3.10–3.12** and **[uv](https://docs.astral.sh/uv/)**.
- **NVIDIA GPU with 16 GB of VRAM** for training; chatting needs about 7 GB.
- **Access to [Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)**,
  a gated model: request access on Hugging Face, then `uv run huggingface-cli login`.
- **WhatsApp chats exported from Android or iPhone, in Portuguese or English.**

### Install

```bash
git clone https://github.com/Goldenkiuren/Doppelbot.git
cd Doppelbot
uv sync      # creates .venv with the pinned versions, including torch for CUDA 12.1
uv run python -m unittest discover tests    # optional: parser tests, no GPU needed
```

### Usage

**1. Export your chats.** In WhatsApp: *chat → More → Export chat → Without media*. Put the
files in one folder per relationship type, as they come: Android gives a `.txt`, iPhone a
`.zip`. The web app's *Training chats* screen does this for you (see step 4).

```
data/raw/
├── Amigo/
│   ├── Conversa do WhatsApp com Ana.txt
│   ├── WhatsApp Chat - Bruno.zip
│   └── ...
└── Interesse Romantico/
    └── ...
```

**2. Write your persona.** Copy `examples/persona.example.txt` (Portuguese) or
`examples/persona.example.en.txt` (English) to `data/persona.txt` and fill it in, in the
language of your chats. `{category}` is replaced by the folder name of each chat.

**3. Prepare the data and train.**

```bash
./scripts/run_pipeline.sh "Your Name As In The Exports"      # Windows: scripts\run_pipeline.bat
```

or step by step:

```bash
uv run python -m doppelbot.data.anonymize "Your Name"
uv run python -m doppelbot.data.build_reply_pairs
uv run python -m doppelbot.data.build_instruct
uv run doppelbot-train                     # --resume continues from the last checkpoint
```

**4. Talk to it.**

```bash
uv run doppelbot-web --name "Your Name"     # pixel chat window in the browser
uv run doppelbot-web --demo                 # canned replies and a fake training run: no model, no GPU
uv run doppelbot-chat --category Amigo      # or in the terminal
```

`doppelbot-web` opens `http://127.0.0.1:7860`, a WhatsApp-style window in Portuguese or English:

- **Personas.** Each category folder is a persona in the sidebar, and the Doppelbot answers the
  way it answers that kind of contact. A model only lists the personas it was trained on. Each
  chat keeps its messages until the page is closed.
- **Models.** A menu lists every trained model in `outputs/` plus plain Llama 3 for comparison.
  Nothing touches the GPU until you press *Load* or send a message; after that, switching
  models only swaps the LoRA adapters, so it takes seconds, and the chat marks where the new
  model takes over. *Free GPU* unloads it again.
- **Modes.** Tabs switch between reply mode and conversation mode. In conversation mode you play
  one side and the model the other; *Continue* lets the model write the next 1, 3, 5 or 10
  turns for both sides (*Stop* ends it early), and the turns it writes for you are labelled.
  Until a conversation model is trained, conversation mode uses a demo model with canned replies.
- **Training.** *Train a model* runs the whole pipeline for either mode (pick your name, or a
  chat and its two speakers), with live progress, time left and the loss curve. The run is a
  separate process: closing the window does not stop it, and *Stop* / *Resume* continue from
  the last checkpoint. Each run keeps its own datasets in `data/runs/<run>/`, so a new run
  never changes the data of one waiting to be resumed.
- **Training chats.** Lists the chats in `data/raw/` by category, with message counts and dates.
  Drop in an export (`.txt` or `.zip`) to see who is in it, how many messages and which
  language it has, then file it under an existing or a new category. Chats can also be moved
  between categories or removed; a removed file goes to `data/removed/`, nothing is deleted.
  Changes apply to the next training run, and a new category shows up as a persona right away.

The server only listens on your own machine.

**Conversation mode from the terminal:**

```bash
./scripts/run_conversation_pipeline.sh data/raw/chat.txt "Name A" "Name B"
uv run doppelbot-converse    # speakers and language come from the trained model
```

### Evaluate

```bash
uv run python -m doppelbot.eval.style_metrics
uv run python -m doppelbot.eval.personality_test                          # Doppelbot
uv run python -m doppelbot.eval.personality_test --model base             # plain Llama 3
uv run python -m doppelbot.eval.personality_test --model base --with-persona
uv run python -m doppelbot.eval.score_answers \
    Doppelbot=outputs/eval/personality_doppelbot.txt \
    "Llama 3=outputs/eval/personality_base.txt" \
    "Llama 3 + persona=outputs/eval/personality_base_persona.txt" \
    --human-from my_scores/ --human "Your Name"
uv run python -m doppelbot.eval.big_five outputs/eval/big_five_scores --human "Your Name"
```

Your own scores come from taking the test yourself, for example on
[bigfive-test.com](https://bigfive-test.com/pt-br), which uses the same items and key.
`my_scores/` holds one CSV per trait (`Neuroticismo.csv`, `Extroversão.csv`,
`Abertura à Experiência.csv`, `Afabilidade.csv`, `Consciência.csv`) with a `category` column of
facet names and a column with your scores.

## Project layout

```
doppelbot/
  config.py              paths, model ids, hyperparameters
  whatsapp.py            export parsing and text cleaning
  model.py, prompts.py   model loading, generation, prompts
  data/                  anonymize → build_reply_pairs / build_conversation_windows → build_instruct
  train.py               QLoRA fine-tuning
  web/                   browser app: chat, model switching, training, training chats (local server + pixel page)
  jobs.py                runs a training job in the background (used by the web app)
  chat.py, converse.py   terminal chat
  eval/                  style metrics, personality test, answer scoring, Big Five report
assets/                  IPIP-NEO-120 items (Portuguese) and scoring key
examples/                persona templates (Portuguese, English)
tests/                   parser and chat-library tests on made-up exports
scripts/                 end-to-end pipelines
```

## Limitations

- **No memory in reply mode.** The model was trained on single message → reply pairs, so it
  never sees earlier messages in the chat.
- **Short memory in conversation mode.** The model sees as many turns as its training examples
  had (3 by default, `--window` when building the data), and drifts in long conversations.
- **Anonymization covers sender names only.** Names and other details *inside* messages stay in
  the training data, so the adapters can reproduce them. Keep your adapters private.
- **Private data stays local.** `data/` and `outputs/` are gitignored: chats, the persona file,
  datasets and adapters never enter the repository.
- **Two languages.** Exports in other languages are read, but their system lines (deleted
  messages, missed calls, media placeholders) are not filtered out; the lists are in
  `doppelbot/whatsapp.py`. The personality test is in Portuguese only.
- **Date order can be ambiguous.** When no day in a chat is above 12, dates are read day
  first, or month first if the times use AM/PM (the US layout).
- **Consent.** Only use chats you have the right to use: the other side of each conversation
  did not sign up to train a model.

## License

The Doppelbot source code is released under the [MIT License](LICENSE). This repository
contains no model weights; the models it downloads have their own licenses:

| Model / data | License |
|---|---|
| [Meta Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | [Meta Llama 3 Community License](https://llama.meta.com/llama3/license/) |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (scoring judge) | Apache 2.0 |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (style metrics) | Apache 2.0 |
| IPIP-NEO-120 items | Public domain; scoring key from an MIT-licensed package credited in `assets/` |
