"""Parsing and cleaning of WhatsApp chat exports.

Reads exports from Android and iPhone, in Portuguese or English, as a .txt or as the .zip
WhatsApp makes (the iPhone's `_chat.txt` inside it is found automatically):

    Android   25/06/2025 14:03 - Name: text          6/25/25, 2:03 PM - Name: text
    iPhone    [25/06/2025, 14:03:12] Name: text      [6/25/25, 2:03:12 PM] Name: text

The date order (day or month first) is worked out once per file: from a day above 12 when
there is one, otherwise day first unless the times use AM/PM (the US layout).
"""

import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import emoji

# Marks WhatsApp hides in the text (direction marks around names, numbers and its own notices),
# and the no-break spaces newer phones put before AM/PM.
_INVISIBLE = {ord(c): None for c in "\ufeff\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"}
_SPACES = {0x00A0: " ", 0x202F: " "}

# The start of a message: "date time - " (Android) or "[date time] " (iPhone).
HEADER_RE = re.compile(
    r"^(\[)?(\d{1,4})[./-](\d{1,2})[./-](\d{1,4}),? (?:às )?(\d{1,2})[:.](\d{2})(?:[:.](\d{2}))?"
    r"(?: ?([AaPp])\.? ?[Mm]\.?)?(?(1)\] | - )"
)
AUTHOR_RE = re.compile(r"([^:\n]+): ?(.*)", re.DOTALL)

MAX_CHAT_BYTES = 200 * 1024 * 1024  # a chat file inside a .zip, uncompressed

# File names WhatsApp gives exports; the rest of the name is the chat's name.
EXPORT_PREFIXES = ("Conversa do WhatsApp com ", "WhatsApp Chat with ", "WhatsApp Chat - ")

# A line containing any of these is dropped (lowercase).
DISCARD_KEYWORDS = [
    # Portuguese
    "ligação de voz perdida", "ligação de vídeo perdida", "ligação de vídeo em grupo perdida",
    "ligação de voz em grupo perdida", "mensagem apagada", "esta mensagem foi apagada", "apagou esta mensagem",
    "(arquivo anexado)",
    # English
    "missed voice call", "missed video call", "missed group voice call", "missed group video call",
    "this message was deleted", "you deleted this message", "(file attached)",
]
# A line starting with any of these is a notice WhatsApp wrote (iPhone credits them to a person).
NOTICE_PREFIXES = [
    "as mensagens e ligações são protegidas", "as mensagens e as chamadas são protegidas",
    "seu código de segurança", "você bloqueou esse contato", "você desbloqueou esse contato",
    "messages and calls are end-to-end encrypted", "your security code with",
    "you blocked this contact", "you unblocked this contact",
]
# iPhone writes a left-out attachment as its own line ("image omitted", "imagem ocultada").
OMITTED_LINE_RE = re.compile(
    r"(?:^|\s)<?(?:(?:image|video|audio|sticker|document|gif|contact card) omitted"
    r"|imagem ocultada|vídeo omitido|áudio ocultado|figurinha omitida|documento omitido|gif omitido)>?$"
)
# These markers are removed but the rest of the line is kept.
REMOVE_MARKERS = [
    "<Mídia oculta>", "<Arquivo de mídia oculto>", "<Mensagem editada>",
    "<Media omitted>", "<This message was edited>",
]
ATTACHMENT_TAG_RE = re.compile(r"<(?:attached|anexado): [^>]*>")
URL_RE = re.compile(r"https?://\S+")

_WORD_RE = re.compile(r"[a-zà-ú']+")
_PT_WORDS = {"não", "você", "que", "uma", "pra", "está", "isso", "tá", "mas", "com", "também", "muito"}
_EN_WORDS = {"the", "you", "and", "is", "that", "what", "it's", "don't", "this", "have", "with", "was"}


@dataclass
class Message:
    timestamp: datetime
    author: str
    text: str


@dataclass
class Turn:
    """Consecutive messages from one author, merged."""
    author: str
    text: str
    timestamp: datetime  # time of the last message in the turn


def normalize(text: str) -> str:
    """Unify line ends, drop invisible marks and turn no-break spaces into plain ones."""
    return text.replace("\r\n", "\n").replace("\r", "\n").translate({**_INVISIBLE, **_SPACES})


def read_export(path: str | Path) -> str:
    """The text of an export: a .txt, or the chat file inside WhatsApp's .zip."""
    path = Path(path)
    return export_text(path.name, path.read_bytes())


def export_text(name: str, data: bytes) -> str:
    """Like read_export, for an export's bytes (an upload): `name` says whether it is a .zip."""
    if Path(name).suffix.lower() != ".zip":
        return data.decode("utf-8-sig")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = [n for n in archive.namelist()
                 if n.lower().endswith(".txt") and not n.startswith("__MACOSX/") and "/._" not in f"/{n}"]
        chat = next((n for n in names if Path(n).name == "_chat.txt"), names[0] if len(names) == 1 else None)
        if chat is None:
            raise ValueError(f"{name}: no chat .txt found inside the zip")
        if archive.getinfo(chat).file_size > MAX_CHAT_BYTES:
            raise ValueError(f"{name}: the chat inside the zip is too large")
        return archive.read(chat).decode("utf-8-sig")


def chat_name(path: str | Path) -> str | None:
    """The chat's name from WhatsApp's file name ("WhatsApp Chat with Ana.txt" -> "Ana")."""
    stem = Path(path).stem
    return next((stem[len(p):] for p in EXPORT_PREFIXES if stem.startswith(p)), None)


def _date_order(headers: list[tuple]) -> str:
    """'ymd', 'dmy' or 'mdy' for the whole file."""
    if any(len(h[0]) == 4 for h in headers):
        return "ymd"
    if any(int(h[0]) > 12 for h in headers):
        return "dmy"
    if any(int(h[1]) > 12 for h in headers):
        return "mdy"
    return "mdy" if any(h[6] for h in headers) else "dmy"


def _timestamp(parts: tuple, order: str) -> datetime:
    a, b, c, hour, minute, second, ampm = parts
    year, month, day = {"ymd": (a, b, c), "dmy": (c, b, a), "mdy": (c, a, b)}[order]
    year, hour = int(year), int(hour)
    if year < 100:
        year += 2000
    if ampm:
        hour = hour % 12 + (12 if ampm.lower() == "p" else 0)
    return datetime(year, int(month), int(day), hour, int(minute), int(second or 0))


def parse_text(content: str, authors: set[str] | None = None) -> list[Message]:
    """Messages in an export's text. Notices without a sender are skipped, and so are
    messages from authors not in `authors`. A line without a header continues the message above."""
    entries: list[tuple[tuple, list[str]]] = []
    for line in normalize(content).split("\n"):
        match = HEADER_RE.match(line)
        if match:
            entries.append((match.groups()[1:], [line[match.end():]]))
        elif entries:
            entries[-1][1].append(line)
    if not entries:
        return []

    order = _date_order([parts for parts, _ in entries])
    messages = []
    for parts, lines in entries:
        found = AUTHOR_RE.fullmatch("\n".join(lines))
        if not found:
            continue  # a notice such as "Ana created group ..."
        author = found[1].strip().removeprefix("~ ").strip()  # newer iPhones write "~ Name" for unsaved contacts
        if authors is not None and author not in authors:
            continue
        try:
            timestamp = _timestamp(parts, order)
        except ValueError:
            continue
        messages.append(Message(timestamp, author, found[2].strip()))
    return messages


def parse_chat(path: str | Path, authors: set[str] | None = None) -> list[Message]:
    """Read an exported chat (.txt or .zip). Messages from authors not in `authors` are skipped."""
    return parse_text(read_export(path), authors)


def other_author(messages: list[Message], self_name: str, hint: str | None = None) -> str | None:
    """The contact in a one-to-one chat: `hint` (the name in the file name) if it wrote here,
    otherwise whoever wrote most apart from you."""
    counts = Counter(m.author for m in messages if m.author != self_name)
    if hint and hint in counts:
        return hint
    return counts.most_common(1)[0][0] if counts else None


def detect_language(texts: list[str]) -> str:
    """'pt' or 'en', from common words in the messages."""
    words = Counter(w for text in texts for w in _WORD_RE.findall(text.lower()))
    pt = sum(words[w] for w in _PT_WORDS)
    en = sum(words[w] for w in _EN_WORDS)
    return "en" if en > pt else "pt"


def merge_turns(messages: list[Message], max_gap: timedelta | None = None) -> list[Turn]:
    """Merge consecutive messages by the same author into turns.

    With `max_gap`, a pause longer than that starts a new turn even if the author is the same.
    """
    turns: list[Turn] = []
    for message in messages:
        last = turns[-1] if turns else None
        same_turn = (
            last is not None
            and last.author == message.author
            and (max_gap is None or message.timestamp - last.timestamp < max_gap)
        )
        if same_turn:
            last.text += "\n" + message.text
            last.timestamp = message.timestamp
        else:
            turns.append(Turn(message.author, message.text, message.timestamp))
    return turns


def clean_text(text: str) -> str:
    """Drop notices, links, media markers and emoji. Returns '' if nothing is left."""
    lines = []
    for line in normalize(text).split("\n"):
        line = line.strip()
        lower = line.lower()
        if not line or lower == "null":
            continue
        if any(keyword in lower for keyword in DISCARD_KEYWORDS):
            continue
        if any(lower.startswith(prefix) for prefix in NOTICE_PREFIXES) or OMITTED_LINE_RE.search(lower):
            continue
        for marker in REMOVE_MARKERS:
            line = line.replace(marker, "")
        line = ATTACHMENT_TAG_RE.sub("", line)
        line = URL_RE.sub("", line)
        line = emoji.replace_emoji(line, replace="")
        if line.strip():
            lines.append(line.strip())
    return "\n".join(lines)
