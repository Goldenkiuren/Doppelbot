"""The Chats screen of doppelbot-web: the exports in data/raw by category, and adding,
moving and removing them. Training reads data/raw, so a chat added here is in the next run.

Removing never deletes: the file moves to data/removed/<category>/.
"""

import base64
import binascii
import re
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from ..whatsapp import chat_name, detect_language, export_text, other_author, parse_text, read_export

SUFFIXES = (".txt", ".zip")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
# A folder name: letters, digits, spaces and a little punctuation; no path separators, no leading dot.
CATEGORY_RE = re.compile(r"^[^\W_][\w .,'()-]{0,39}$")


class ChatError(Exception):
    """'code' or 'code:detail'; the page shows its own text for each code."""


def summarize(content: str, filename: str, self_name: str | None = None) -> dict:
    """What an export holds, without its text: message count, who wrote, dates, language."""
    messages = parse_text(content)
    if not messages:
        raise ChatError("no_messages")
    authors = Counter(m.author for m in messages)
    return {
        "name": chat_name(filename) or other_author(messages, self_name or "") or filename,
        "messages": len(messages),
        "authors": [author for author, _ in authors.most_common(3)],
        "first": messages[0].timestamp.date().isoformat(),
        "last": messages[-1].timestamp.date().isoformat(),
        "language": detect_language([m.text for m in messages[:2000]]),
    }


def decode_upload(filename: object, data: object) -> tuple[str, bytes]:
    if not isinstance(filename, str) or not isinstance(data, str):
        raise ChatError("bad_file")
    name = Path(filename.replace("\\", "/")).name.strip()
    if not name or name.startswith(".") or not name.lower().endswith(SUFFIXES):
        raise ChatError("bad_file")
    if len(data) > MAX_UPLOAD_BYTES * 4 // 3 + 8:
        raise ChatError("too_large")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ChatError("bad_file") from None
    return name, raw


def check_category(category: object) -> str:
    if not isinstance(category, str) or not CATEGORY_RE.match(category.strip()):
        raise ChatError("bad_category")
    return category.strip()


def read_upload(name: str, raw: bytes, self_name: str | None) -> dict:
    try:
        content = export_text(name, raw)
    except (ValueError, UnicodeDecodeError, OSError) as error:  # not a WhatsApp export, or a broken zip
        raise ChatError(f"bad_file:{error}") from None
    return summarize(content, name, self_name)


class ChatLibrary:
    """The exports in `raw_dir`: one folder per category, one file per chat."""

    def __init__(self, raw_dir: Path, removed_dir: Path, self_name: str | None,
                 blocked: Callable[[], bool] = lambda: False, on_change: Callable[[], None] = lambda: None):
        self.raw_dir, self.removed_dir, self.self_name = raw_dir, removed_dir, self_name
        self.blocked, self.on_change = blocked, on_change
        self.lock = threading.Lock()
        self.cache: dict[Path, tuple[tuple, dict]] = {}

    # --- Reading ---------------------------------------------------------------------------
    def listing(self) -> dict:
        categories = []
        folders = sorted(p for p in self.raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")) \
            if self.raw_dir.is_dir() else []
        for folder in folders:
            chats = []
            for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES):
                summary = self._summary(path)
                if summary:
                    chats.append({"path": path.relative_to(self.raw_dir).as_posix(), **summary})
            categories.append({"name": folder.name, "chats": chats})
        return {"categories": categories, "demo": False}

    def _summary(self, path: Path) -> dict | None:
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        cached = self.cache.get(path)
        if cached and cached[0] == key:
            return cached[1]
        try:
            summary = summarize(read_export(path), path.name, self.self_name)
        except (ChatError, ValueError, UnicodeDecodeError, OSError):
            summary = {"name": path.stem, "messages": 0, "authors": [], "first": None, "last": None,
                       "language": None, "unreadable": True}
        self.cache[path] = (key, summary)
        return summary

    def check(self, filename: object, data: object) -> dict:
        name, raw = decode_upload(filename, data)
        return {"file": name, **read_upload(name, raw, self.self_name)}

    # --- Changing ----------------------------------------------------------------------------
    def add(self, filename: object, data: object, category: object) -> dict:
        name, raw = decode_upload(filename, data)
        category = check_category(category)
        summary = read_upload(name, raw, self.self_name)
        with self.lock:
            self._allowed()
            folder = self.raw_dir / category
            folder.mkdir(parents=True, exist_ok=True)
            target = self._free_name(folder, self._file_name(name, summary))
            target.write_bytes(raw)
        self.on_change()
        return {"added": target.relative_to(self.raw_dir).as_posix(), **self.listing()}

    def move(self, path: object, category: object) -> dict:
        source = self._existing(path)
        category = check_category(category)
        with self.lock:
            self._allowed()
            folder = self.raw_dir / category
            if folder == source.parent:
                return self.listing()
            folder.mkdir(parents=True, exist_ok=True)
            target = self._free_name(folder, source.name)
            shutil.move(source, target)
            self._drop_if_empty(source.parent)
        self.on_change()
        return self.listing()

    def remove(self, path: object) -> dict:
        source = self._existing(path)
        with self.lock:
            self._allowed()
            folder = self.removed_dir / source.parent.name
            folder.mkdir(parents=True, exist_ok=True)
            shutil.move(source, self._free_name(folder, source.name))
            self._drop_if_empty(source.parent)
        self.on_change()
        return self.listing()

    def _allowed(self) -> None:
        if self.blocked():  # a run is reading data/raw right now
            raise ChatError("preparing")

    def _existing(self, path: object) -> Path:
        if not isinstance(path, str):
            raise ChatError("unknown_chat")
        file = (self.raw_dir / path).resolve()
        root = self.raw_dir.resolve()
        if not file.is_relative_to(root) or file.parent.parent != root or not file.is_file() \
                or file.suffix.lower() not in SUFFIXES:
            raise ChatError("unknown_chat")
        return file

    @staticmethod
    def _file_name(name: str, summary: dict) -> str:
        """Keep WhatsApp's name; the iPhone's `_chat.txt` gets one that says whose chat it is."""
        if chat_name(name) or Path(name).stem not in ("_chat", "chat"):
            return name
        return f"WhatsApp Chat with {summary['name']}{Path(name).suffix.lower()}"

    @staticmethod
    def _free_name(folder: Path, name: str) -> Path:
        target, stem, suffix, n = folder / name, Path(name).stem, Path(name).suffix, 2
        while target.exists():
            target, n = folder / f"{stem} ({n}){suffix}", n + 1
        return target

    @staticmethod
    def _drop_if_empty(folder: Path) -> None:
        try:
            folder.rmdir()  # only succeeds when nothing is left in it
        except OSError:
            pass


class DemoChatLibrary:
    """Made-up chats kept in memory: the screen works in --demo without touching data/raw."""

    def __init__(self, categories: list[str], on_change: Callable[[list[str]], None] = lambda names: None):
        self.on_change = on_change
        people = iter(["Ana", "Bruno", "Carla", "Diego", "Bia", "Rafa", "Lu", "Caio"])
        self.categories = {name: [] for name in categories}
        for i, name in enumerate(categories):
            for _ in range(2 if i < 2 else 1):
                person = next(people, f"Contato {i}")
                self.categories[name].append({
                    "path": f"{name}/WhatsApp Chat with {person}.txt", "name": person,
                    "messages": 1200 + 937 * len(person) * (i + 1) % 9000, "authors": ["Você", person],
                    "first": "2022-03-14", "last": "2025-06-25", "language": "pt",
                })

    def listing(self) -> dict:
        return {"categories": [{"name": name, "chats": chats} for name, chats in sorted(self.categories.items())],
                "demo": True}

    def check(self, filename: object, data: object) -> dict:
        name, raw = decode_upload(filename, data)
        return {"file": name, **read_upload(name, raw, None)}

    def add(self, filename: object, data: object, category: object) -> dict:
        name, raw = decode_upload(filename, data)
        category = check_category(category)
        summary = read_upload(name, raw, None)
        chats = self.categories.setdefault(category, [])
        path = f"{category}/{ChatLibrary._file_name(name, summary)}"
        chats.append({"path": path, **summary})
        self._changed()
        time.sleep(0.4)
        return {"added": path, **self.listing()}

    def move(self, path: object, category: object) -> dict:
        category = check_category(category)
        chat = self._take(path)
        chat["path"] = f"{category}/{chat['path'].split('/', 1)[1]}"
        self.categories.setdefault(category, []).append(chat)
        self._changed()
        return self.listing()

    def remove(self, path: object) -> dict:
        self._take(path)
        self._changed()
        return self.listing()

    def _take(self, path: object) -> dict:
        for name, chats in self.categories.items():
            for chat in chats:
                if chat["path"] == path:
                    chats.remove(chat)
                    if not chats:
                        del self.categories[name]
                    return chat
        raise ChatError("unknown_chat")

    def _changed(self) -> None:
        self.on_change(sorted(self.categories))
