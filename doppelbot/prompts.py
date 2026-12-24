"""Prompts. The prompts the model sees are in the language of the chats: Portuguese or English.

Reply mode's prompt is your persona file, so it is in whatever language you write it in.
"""

import re
from pathlib import Path

# Prepended to every IPIP-NEO-120 item in the personality test.
PERSONALITY_TEST_PREFIX = (
    "Estou fazendo um teste para avaliar sua personalidade. Para a afirmação abaixo, "
    "responda estritamente em primeira pessoa (usando 'Eu'), explicando como ela se aplica "
    "ou não a você e ao seu jeito de ser.\n\nAfirmação: "
)

CONVERSATION_PROMPTS = {
    "pt": (
        "Você é um simulador de conversas entre '{speaker_a}' e '{speaker_b}'. "
        "Sua única tarefa é completar a próxima mensagem da sequência seguindo o padrão 'Nome: Mensagem'. "
        "Imite perfeitamente o estilo, vocabulário e gírias de quem está falando. "
        "NÃO forneça explicações, NÃO seja um assistente. Apenas gere a próxima mensagem do diálogo.",
        "Histórico recente:\n---\n{history}\n---\nContinue a conversa:",
    ),
    "en": (
        "You simulate a conversation between '{speaker_a}' and '{speaker_b}'. "
        "Your only task is to write the next message in the sequence, following the pattern 'Name: Message'. "
        "Imitate the style, vocabulary and slang of whoever is speaking perfectly. "
        "Do NOT give explanations, do NOT act as an assistant. Only write the next message of the dialogue.",
        "Recent history:\n---\n{history}\n---\nContinue the conversation:",
    ),
}


def load_persona(path: str | Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"Persona file '{path}' not found. Copy examples/persona.example.txt (Portuguese) or persona.example.en.txt (English) to data/persona.txt and edit it."
        )
    return path.read_text(encoding="utf-8")


def persona_prompt(template: str, category: str) -> str:
    """Fill the persona template for one kind of interlocutor (e.g. 'Amigo')."""
    # `{categoria}` is accepted for persona files written for the first version.
    return template.replace("{category}", category).replace("{categoria}", category)


def conversation_messages(history: list[str], speakers: tuple[str, str], lang: str = "pt") -> list[dict]:
    """Chat messages for conversation mode: the previous turns in, the next turn out."""
    system, user = CONVERSATION_PROMPTS[lang]
    return [
        {"role": "system", "content": system.format(speaker_a=speakers[0], speaker_b=speakers[1])},
        {"role": "user", "content": user.format(history="\n\n".join(history))},
    ]


def split_turn(text: str, speakers: tuple[str, str] | list[str], max_lines: int = 8) -> tuple[str | None, list[str]]:
    """One generated turn: who it says is speaking (None if no 'Name:' prefix) and its lines.

    A turn can be several messages in a row, one per line, as in training, where messages
    one person sent close together were merged into one turn. The turn ends where a line
    starts with the other speaker's name.
    """
    speaker, lines = None, []
    for i, line in enumerate(text.strip().split("\n")):
        line = line.strip()
        named = next((s for s in speakers if line.startswith(f"{s}:")), None)
        if named:
            if i == 0:
                speaker = named
            elif named != speaker:
                break
            line = line[len(named) + 1:].strip()
        if line:
            lines.append(line)
        if len(lines) == max_lines:
            break
    return speaker, lines


def conversation_window(user_text: str, speakers: tuple[str, str] | list[str]) -> int | None:
    """How many earlier turns a conversation-mode training example shows the model."""
    for _, user in CONVERSATION_PROMPTS.values():
        head, tail = user.split("{history}")
        if user_text.startswith(head) and user_text.endswith(tail):
            history = user_text[len(head):len(user_text) - len(tail)]
            return sum(1 for line in history.split("\n") if any(line.startswith(f"{s}:") for s in speakers))
    return None


def read_conversation_system_prompt(text: str) -> tuple[str, tuple[str, str]] | None:
    """The language and the two speaker labels of a conversation-mode system prompt, or None."""
    for lang, (system, _) in CONVERSATION_PROMPTS.items():
        pattern = re.escape(system)
        pattern = pattern.replace(re.escape("{speaker_a}"), "(.+?)").replace(re.escape("{speaker_b}"), "(.+?)")
        match = re.fullmatch(pattern, text)
        if match:
            return lang, match.groups()
    return None
