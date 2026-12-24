"""Score free-text answers to the IPIP-NEO-120 into Big Five facet scores.

    uv run python -m doppelbot.eval.score_answers \\
        Doppelbot=outputs/eval/personality_doppelbot.txt \\
        "Llama 3=outputs/eval/personality_base.txt" \\
        "Llama 3 + persona=outputs/eval/personality_base_persona.txt" \\
        --human-from path/to/your/scores --human "Your Name"

The models answer each statement in free text ("Sim, não sei exatamente pq mas
eu me preocupava bastante..."). A judge model (Qwen2.5-7B-Instruct, run
locally) reads the statement and the answer and picks one of the test's five
choices, from "Discordo totalmente" (1) to "Concordo totalmente" (5): the
choice with the highest next-token probability, so the result is deterministic.
The IPIP-NEO-120 key then turns the choices into facet scores: reverse-keyed
items are flipped (6 - choice) and each facet is the sum of its 4 items (4-20).

Each LABEL=FILE adds or replaces the column LABEL in one CSV per trait, in the
format `doppelbot.eval.big_five` reads. `--human-from` copies a person's own
scores (the same CSV format, e.g. from bigfive-test.com) into the same files.
Every judged choice is saved under choices/ for spot checks.
"""

import argparse
import csv
import re
from pathlib import Path

import pandas as pd
import torch

from .. import config
from .big_five import trait_from_filename

TRAIT_FILES = {
    "N": "Neuroticismo",
    "E": "Extroversão",
    "O": "Abertura à Experiência",
    "A": "Afabilidade",
    "C": "Consciência",
}
# Facet names in key order (facet 1-6), as bigfive-test.com shows them in Portuguese.
FACETS = {
    "N": ["Ansiedade", "Raiva", "Melancolia", "Autoconsciência", "Impulsividade", "Vulnerabilidade"],
    "E": ["Simpatia", "Sociabilidade", "Assertividade", "Atividade", "Busca de Sensações", "Emoções Positivas"],
    "O": ["Fantasia", "Estética", "Emotividade", "Aventura", "Intelecto", "Liberalismo"],
    "A": ["Confiança", "Moralidade", "Altruísmo", "Cooperação", "Modéstia", "Empatia"],
    "C": ["Autoeficácia", "Ordem", "Senso de Dever", "Realização-Esforço", "Autodisciplina", "Cautela"],
}
CHOICES = ["Discordo totalmente", "Discordo parcialmente", "Nem discordo, nem concordo",
           "Concordo parcialmente", "Concordo totalmente"]

JUDGE_SYSTEM = "Você avalia respostas a um questionário de personalidade. Responda apenas com um número de 1 a 5."
JUDGE_PROMPT = """Afirmação: "{statement}"

Resposta, em texto livre, de quem respondeu ao questionário:
\"\"\"
{answer}
\"\"\"

Com base nessa resposta, o quanto essa pessoa concorda com a afirmação?
{choices}

Número:"""

# Both the current format ("--- Item 1 --- / Statement: / Answer:") and the
# v1 format ("--- Pergunta 1 --- / Texto: / Resposta do Bot:").
BLOCK_RE = re.compile(r"^--- (?:Item|Pergunta) (\d+) ---[ \t]*$", re.M)
STATEMENT_RE = re.compile(r"^(?:Statement|Texto):[ \t]*")
ANSWER_RE = re.compile(r"^(?:Answer|Resposta[^:\n]*):[ \t]*")


def load_key(path: Path) -> list[dict]:
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    key = list(csv.DictReader(rows, delimiter="\t"))
    for row in key:
        row["item"], row["facet"] = int(row["item"]), int(row["facet"])
    return key


def parse_answers(path: Path) -> dict[int, tuple[str, str]]:
    """Return {item number: (statement, answer)}."""
    parts = BLOCK_RE.split(path.read_text(encoding="utf-8"))
    answers = {}
    for number, block in zip(parts[1::2], parts[2::2]):
        lines = block.strip("\n").splitlines()
        statement = STATEMENT_RE.sub("", lines[0]).strip()
        answer = ANSWER_RE.sub("", "\n".join(lines[1:]).strip()).strip()
        answers[int(number)] = (statement, answer)
    return answers


class Judge:
    def __init__(self, model_id: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from ..model import quantization_config

        print(f"Loading judge {model_id} in 4-bit...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=quantization_config(), device_map="auto", torch_dtype=torch.bfloat16
        )
        self.model.eval()
        self.choice_ids = [self.tokenizer.convert_tokens_to_ids(str(i)) for i in range(1, 6)]
        for i, token_id in enumerate(self.choice_ids, 1):
            if self.tokenizer.decode([token_id]) != str(i):
                raise SystemExit(f"'{i}' is not a single token for {model_id}; pick another judge model.")

    @torch.no_grad()
    def __call__(self, statement: str, answer: str) -> tuple[int, list[float]]:
        """Return (choice 1-5, probability of each choice)."""
        choices = "\n".join(f"{i} = {text}" for i, text in enumerate(CHOICES, 1))
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_PROMPT.format(statement=statement, answer=answer, choices=choices)},
        ]
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        logits = self.model(ids.to(self.model.device)).logits[0, -1, self.choice_ids].float()
        probs = logits.softmax(-1).tolist()
        return probs.index(max(probs)) + 1, probs


def score_file(judge: Judge, path: Path, key: list[dict], items: list[str], choices_out: Path) -> dict:
    """Judge every answer in `path`; return {domain: [facet 1..6 scores]}."""
    answers = parse_answers(path)
    missing = [row["item"] for row in key if row["item"] not in answers]
    if missing:
        raise SystemExit(f"{path}: no answer for items {missing[:10]}{'...' if len(missing) > 10 else ''}")

    facets = {domain: [0] * 6 for domain in FACETS}
    choices_out.parent.mkdir(parents=True, exist_ok=True)
    with choices_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["item", "domain", "facet", "keyed", "choice", "score", "confidence", "statement", "answer"])
        for row in key:
            statement, answer = answers[row["item"]]
            if statement != items[row["item"] - 1]:
                print(f"  warning: item {row['item']} statement differs from the item file: {statement!r}")
            choice, probs = judge(statement, answer)
            score = choice if row["keyed"] == "plus" else 6 - choice
            facets[row["domain"]][row["facet"] - 1] += score
            writer.writerow([row["item"], row["domain"], row["facet"], row["keyed"], choice, score,
                             f"{max(probs):.2f}", statement, answer.replace("\n", " / ")])
    return facets


def update_scores(scores_dir: Path, label: str, facets: dict) -> None:
    scores_dir.mkdir(parents=True, exist_ok=True)
    for domain, trait in TRAIT_FILES.items():
        path = scores_dir / f"{trait}.csv"
        if path.exists():
            table = pd.read_csv(path, encoding="utf-8-sig", index_col=0)
        else:
            table = pd.DataFrame(index=pd.Index(FACETS[domain], name="category"))
        table[label] = pd.Series(facets[domain], index=FACETS[domain])
        table.to_csv(path, encoding="utf-8")


def import_human(source: Path, human: str) -> dict:
    """Read a person's facet scores from CSVs in the same format (one file per trait)."""
    by_name = {name: domain for domain, name in TRAIT_FILES.items()}
    facets = {}
    for path in sorted(source.glob("*.csv")):
        trait = trait_from_filename(path, human)
        if trait not in by_name:
            raise SystemExit(f"Unknown trait '{trait}' in file name {path.name}")
        domain = by_name[trait]
        table = pd.read_csv(path, encoding="utf-8-sig", index_col=0)
        table.columns = [str(c).strip() for c in table.columns]
        if human not in table.columns:
            raise SystemExit(f"Column '{human}' not found in {path.name}: {list(table.columns)}")
        column = table[human].reindex(FACETS[domain])
        if column.isna().any():
            raise SystemExit(f"{path.name}: expected facets {FACETS[domain]}, found {list(table.index)}")
        facets[domain] = column.astype(int).tolist()
    if set(facets) != set(FACETS):
        raise SystemExit(f"Found traits {sorted(facets)} in {source}; expected all five.")
    return facets


def slug(label: str) -> str:
    return re.sub(r"[^\w]+", "_", label).strip("_").lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", nargs="*", metavar="LABEL=FILE", help="answers file written by personality_test")
    parser.add_argument("--scores-dir", type=Path, default=config.BIG_FIVE_SCORES_DIR)
    parser.add_argument("--human-from", type=Path, help="folder with the person's own scores, one CSV per trait")
    parser.add_argument("--human", help="the person's column name in --human-from")
    parser.add_argument("--judge", default=config.JUDGE_MODEL_ID)
    parser.add_argument("--key", type=Path, default=config.PERSONALITY_KEY_FILE)
    parser.add_argument("--items", type=Path, default=config.PERSONALITY_ITEMS_FILE)
    args = parser.parse_args()

    jobs = []
    for spec in args.answers:
        label, sep, file = spec.partition("=")
        if not sep or not label or not file:
            parser.error(f"expected LABEL=FILE, got '{spec}'")
        jobs.append((label.strip(), Path(file)))
    if not jobs and not args.human_from:
        parser.error("give at least one LABEL=FILE or --human-from")
    if bool(args.human_from) != bool(args.human):
        parser.error("--human-from and --human go together")

    if args.human_from:
        update_scores(args.scores_dir, args.human, import_human(args.human_from, args.human))
        print(f"Copied {args.human}'s scores from {args.human_from}")

    if jobs:
        key = load_key(args.key)
        items = [line.strip() for line in args.items.read_text(encoding="utf-8").splitlines() if line.strip()]
        judge = Judge(args.judge)
        for label, path in jobs:
            print(f"Scoring {label} ({path})")
            choices_out = args.scores_dir / "choices" / f"{slug(label)}.tsv"
            update_scores(args.scores_dir, label, score_file(judge, path, key, items, choices_out))
            print(f"  choices saved to {choices_out}")

    print(f"Scores written to {args.scores_dir}. Next: uv run python -m doppelbot.eval.big_five {args.scores_dir} --human NAME")


if __name__ == "__main__":
    main()
