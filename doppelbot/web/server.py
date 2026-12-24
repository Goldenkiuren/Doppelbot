"""Chat with your Doppelbot in the browser: a retro pixel chat window instead of the terminal.

    uv run doppelbot-web                  # every trained model found in outputs/
    uv run doppelbot-web --demo           # canned replies and fake training: no model, no GPU

Opens http://127.0.0.1:7860 right away; the model is only loaded onto the GPU when you ask for it
(the "load" button, or your first message). Both modes and every model are chosen in the page:

- Reply mode: each chat category (the folder names in data/raw/) is a contact, and the
  Doppelbot answers the way it answers that kind of contact. Like the terminal chat, every
  message is answered on its own, without earlier messages.
- Conversation mode: you play one side of a two-person chat and the model plays the other.

Until a conversation model is trained, conversation mode offers a demo model with canned replies.
The page can also train new models (see training.py). The base model is loaded once; switching
between trained adapters only swaps the LoRA weights. The server only listens on this machine: the adapters were trained on private chats, so do not
expose it to a network.
"""

import argparse
import gc
import hashlib
import json
import random
import threading
import time
import webbrowser
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import config
from ..prompts import conversation_messages, load_persona, persona_prompt, split_turn
from .chats import MAX_UPLOAD_BYTES, ChatError, ChatLibrary, DemoChatLibrary
from .training import DemoTrainer, Trainer, TrainingError

STATIC_DIR = (Path(__file__).parent / "static").resolve()
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
}
MAX_BODY_BYTES = 200_000
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
METADATA_FILE = "doppelbot.json"  # written next to the adapters by doppelbot.train
DEMO_CATEGORIES = ["Amigo", "Amiga", "Família"]


@dataclass
class ModelSpec:
    id: str                       # used by the page and as the PEFT adapter name
    kind: str                     # "adapter", "base" or "demo"
    mode: str                     # "reply" or "conversation"
    label: str = ""               # short name shown in the page, e.g. "v1"
    speakers: list[str] | None = None
    lang: str = "pt"              # language of the conversation-mode prompt it was trained with
    categories: list[str] | None = None  # reply mode: the personas it was trained on (None: all)
    context: int = config.CONVERSATION_WINDOW  # conversation mode: how many recent turns it sees
    folder: str = ""              # adapters folder name, so the page can find the model a run made
    path: str | None = None

    def public(self) -> dict:
        data = asdict(self)
        data.pop("path")
        return data


# --- Finding models ---------------------------------------------------------------
def find_categories(explicit: list[str] | None, fallback: list[str]) -> list[str]:
    """Contacts for reply mode: the category folders of the user's chats."""
    if explicit:
        return explicit
    for folder in (config.RAW_CHATS_DIR, config.ANONYMIZED_CHATS_DIR):
        if folder.is_dir():
            names = sorted(p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
            if names:
                return names
    return fallback


def adapter_label(path: Path) -> str:
    """A short name for an adapters folder: outputs/v1/adapters -> 'v1', the default folders -> ''."""
    path = path.resolve()
    if path in (config.ADAPTERS_DIR.resolve(), config.CONVERSATION_ADAPTERS_DIR.resolve()):
        return ""
    try:
        parts = path.relative_to(config.ROOT).parts
    except ValueError:
        return path.name
    kept = [part for part in parts if part not in ("outputs", "adapters")]
    return "/".join(kept) or path.name


def read_metadata(path: Path) -> dict:
    try:
        return json.loads((path / METADATA_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def find_adapters(extra: list[Path], speakers: list[str] | None, context: int | None = None) -> list[ModelSpec]:
    """Adapters given with --adapters, then every adapters folder under outputs/ (checkpoints excluded)."""
    found = []
    if config.OUTPUTS_DIR.is_dir():
        found = [p.parent for p in sorted(config.OUTPUTS_DIR.rglob("adapter_config.json"))
                 if "checkpoints" not in p.relative_to(config.OUTPUTS_DIR).parts]
    specs, seen = [], set()
    for path in [*extra, *found]:
        if not (path / "adapter_config.json").is_file():
            raise SystemExit(f"No adapters found at '{path}'. Train first (uv run doppelbot-train).")
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        meta = read_metadata(path)
        mode = meta.get("mode") or ("conversation" if "conversation" in resolved.name else "reply")
        # Stable across rescans, and usable as a PEFT adapter name (no dots).
        model_id = "a" + hashlib.sha1(str(resolved).encode()).hexdigest()[:10]
        label = meta.get("label") or adapter_label(path)
        spec = ModelSpec(id=model_id, kind="adapter", mode=mode, label=label, folder=resolved.name, path=str(path))
        if mode == "conversation":
            spec.speakers = meta.get("speakers") or speakers
            spec.lang = meta.get("lang", "pt")
            # As many turns as it saw in training: more is input it never learned to read.
            spec.context = context or meta.get("window") or config.CONVERSATION_WINDOW
            if not spec.speakers:
                print(f"Skipping {path}: conversation adapters need --speakers A B (no {METADATA_FILE} found).")
                continue
        else:
            spec.categories = meta.get("categories")
        specs.append(spec)
    return specs


# --- Backends: what turns chat messages into text -----------------------------------
class GpuBusy(Exception):
    """The chat model can't use the GPU right now (a training run has it)."""


class ModelBackend:
    """The 4-bit base model, loaded on first use, with LoRA adapters swapped in on demand."""

    def __init__(self):
        self.lock = threading.Lock()  # one GPU: one load or generation at a time
        self.state = "unloaded"       # unloaded, loading, ready or error
        self.error = None
        self.blocked = None           # a function that says whether training has the GPU
        self.model = self.base = self.tokenizer = None
        self.loaded: set[str] = set()

    def _ensure_base(self) -> None:
        if self.blocked and self.blocked():
            raise GpuBusy("training")
        if self.state == "ready":
            return
        self.state, self.error = "loading", None
        try:
            from ..model import load_model

            self.base, self.tokenizer = load_model(None)
            self.model = self.base
            self.state = "ready"
        except BaseException as error:  # SystemExit included: show it in the page instead of dying
            self.state, self.error = "error", f"{type(error).__name__}: {error}"
            raise RuntimeError(self.error) from None

    def _activate(self, spec: ModelSpec):
        """Make `spec` the active model and return the context to generate in. Call with the lock held."""
        self._ensure_base()
        if spec.kind == "base":
            return self.model.disable_adapter() if self.loaded else nullcontext()
        if spec.id not in self.loaded:
            print(f"Loading adapters from {spec.path}...")
            if not self.loaded:
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(self.base, spec.path, adapter_name=spec.id)
            else:
                self.model.load_adapter(spec.path, adapter_name=spec.id)
            self.model.eval()
            self.loaded.add(spec.id)
        self.model.set_adapter(spec.id)
        return nullcontext()

    def prepare(self, spec: ModelSpec) -> None:
        with self.lock:
            self._activate(spec)

    def generate(self, spec: ModelSpec, messages: list[dict], max_new_tokens: int, **sampling) -> str:
        from ..model import generate

        with self.lock, self._activate(spec):
            return generate(self.model, self.tokenizer, messages, max_new_tokens=max_new_tokens, **sampling)

    def unload(self) -> None:
        """Free the GPU (before training, or when asked from the page)."""
        with self.lock:
            if self.state != "ready":
                return
            self.model = self.base = None
            self.loaded.clear()
            self.state = "unloaded"
            gc.collect()
            import torch

            torch.cuda.empty_cache()
            print("Model unloaded.")


DEMO_LINES = [
    "kkkkkkk", "sim sim", "pera aí", "nossa, sério?", "bora!", "tô de boa", "depois te falo",
    "aham", "que isso kkk", "mds", "faz sentido", "tranquilo", "ah não", "verdade", "hmmm",
    "tô chegando", "manda foto", "nem me fala", "pode crer", "aaa que legal",
]


class DemoBackend:
    """Canned replies after a short wait: tries the interface without a model or a GPU."""

    def prepare(self, spec: ModelSpec) -> None:
        time.sleep(0.6)

    def generate(self, spec: ModelSpec, messages: list[dict], max_new_tokens: int, **sampling) -> str:
        time.sleep(random.uniform(0.6, 1.6))
        count = random.choice([1, 1, 2, 3])
        return "\n".join(random.sample(DEMO_LINES, count))


# --- What the page talks to ---------------------------------------------------------
class Doppelbot:
    def __init__(self, args: argparse.Namespace, categories: list[str], persona_template: str):
        self.args = args
        self.categories = categories
        self.template = persona_template
        self.demo_backend = DemoBackend()
        self.extra_demo_models: list[ModelSpec] = []  # made by demo training runs
        if args.demo:
            self.backend = None
            self.chats = DemoChatLibrary(categories, on_change=self._demo_chats_changed)
            self.trainer = DemoTrainer(on_finished=self._demo_trained, chats=self.chats)
        else:
            self.backend = ModelBackend()
            self.trainer = Trainer(release_gpu=self.backend.unload, on_finished=lambda job: self.refresh_models())
            self.backend.blocked = self.trainer.busy
            self.chats = ChatLibrary(config.RAW_CHATS_DIR, config.REMOVED_CHATS_DIR, args.name,
                                     blocked=self.trainer.preparing, on_change=self._chats_changed)
        self.refresh_models()

    def refresh_models(self) -> None:
        args = self.args
        if args.demo:
            models = [
                ModelSpec(id="demo-reply", kind="demo", mode="reply"),
                ModelSpec(id="demo-conversation", kind="demo", mode="conversation",
                          speakers=args.speakers or ["A", "B"], context=args.context or config.CONVERSATION_WINDOW),
            ]
        else:
            models = find_adapters(args.adapters, args.speakers, args.context)
            models.append(ModelSpec(id="base", kind="base", mode="reply"))  # plain Llama 3 + persona, to compare
            if not any(spec.mode == "conversation" for spec in models):
                # Until a conversation model is trained, the mode can still be tried with canned replies.
                models.append(ModelSpec(id="demo-conversation", kind="demo", mode="conversation", speakers=["A", "B"]))
        self.models = {spec.id: spec for spec in [*models, *self.extra_demo_models]}

    def _demo_trained(self, job: dict) -> None:
        spec = ModelSpec(id=job["output"], kind="demo", mode=job["mode"], label=time.strftime("%H:%M"),
                         speakers=job.get("speakers") or None, folder=job["output"])
        if spec.mode == "conversation" and not spec.speakers:
            spec.speakers = ["A", "B"]
        self.extra_demo_models.append(spec)
        self.refresh_models()

    def _chats_changed(self) -> None:
        """A chat was added, moved or removed: new categories become personas, the form lists them."""
        self.trainer.chats_changed()
        if not self.args.categories:
            self.categories = find_categories(None, self.categories)

    def _demo_chats_changed(self, names: list[str]) -> None:
        if not self.args.categories and names:
            self.categories = names

    def backend_for(self, spec: ModelSpec):
        return self.demo_backend if spec.kind == "demo" else self.backend

    def info(self) -> dict:
        return {
            "demo": self.args.demo,
            "model_state": self.backend.state if self.backend else "none",
            "model_error": self.backend.error if self.backend else None,
            "bot_name": self.args.name,
            "characters": self.categories,
            "start_mode": "conversation" if self.args.conversation else "reply",
            "models": [spec.public() for spec in self.models.values()],
            "training": self.trainer.status(),
        }

    def reply(self, spec: ModelSpec, category: str, message: str) -> list[str]:
        """Reply mode: the Doppelbot's answer, one entry per line (each line is one chat message)."""
        messages = [
            {"role": "system", "content": persona_prompt(self.template, category)},
            {"role": "user", "content": message},
        ]
        text = self.backend_for(spec).generate(spec, messages, self.args.max_new_tokens)
        return [line.strip() for line in text.split("\n") if line.strip()]

    def next_turn(self, spec: ModelSpec, history: list[dict], speaker: str) -> list[str]:
        """Conversation mode: the next turn, spoken by `speaker`, one entry per message.

        `history` holds whole turns: consecutive messages by one speaker joined by newlines.
        """
        speakers = tuple(spec.speakers)
        turns = [f"{turn['speaker']}: {turn['text']}" for turn in history][-spec.context:]
        text = self.backend_for(spec).generate(
            spec, conversation_messages(turns, speakers, spec.lang), self.args.max_new_tokens, **config.CONVERSATION_GENERATION
        )
        return split_turn(text, speakers)[1]


class BadRequest(Exception):
    pass


def make_handler(bot: Doppelbot, port: int):
    allowed_hosts = {f"{host}:{port}" for host in LOCAL_HOSTS} | LOCAL_HOSTS

    class Handler(BaseHTTPRequestHandler):
        server_version = "Doppelbot"

        def log_message(self, format, *args):  # keep the terminal quiet
            pass

        def _host_ok(self) -> bool:
            # Rejects requests that reach this port under another host name (DNS rebinding).
            return self.headers.get("Host", "") in allowed_hosts

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json")

        def do_GET(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
            path = self.path.split("?", 1)[0]
            if path == "/api/info":
                return self._json(HTTPStatus.OK, bot.info())
            if path == "/api/train/options":
                return self._json(HTTPStatus.OK, bot.trainer.options())
            if path == "/api/chats":
                return self._json(HTTPStatus.OK, bot.chats.listing())
            file = (STATIC_DIR / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
            if not file.is_relative_to(STATIC_DIR) or not file.is_file() or file.suffix not in CONTENT_TYPES:
                return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            self._send(HTTPStatus.OK, file.read_bytes(), CONTENT_TYPES[file.suffix])

        def do_POST(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
            # Requiring JSON makes other web pages go through a CORS preflight, which this server never allows.
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "expected application/json"})
            length = int(self.headers.get("Content-Length") or 0)
            uploads = self.path.split("?", 1)[0] in ("/api/chats/check", "/api/chats/add")
            if length > (MAX_UPLOAD_BYTES * 4 // 3 + 4096 if uploads else MAX_BODY_BYTES):
                return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise BadRequest("expected a JSON object")
                path = self.path.split("?", 1)[0]
                if path == "/api/load":
                    spec = self._model(data)
                    bot.backend_for(spec).prepare(spec)
                    result = {"ok": True}
                elif path == "/api/unload":
                    if bot.backend:
                        bot.backend.unload()
                    result = {"ok": True}
                elif path == "/api/train/start":
                    bot.trainer.start(data)
                    result = bot.trainer.status()
                elif path == "/api/chats/check":
                    result = bot.chats.check(data.get("file"), data.get("data"))
                elif path == "/api/chats/add":
                    result = bot.chats.add(data.get("file"), data.get("data"), data.get("category"))
                elif path == "/api/chats/move":
                    result = bot.chats.move(data.get("path"), data.get("category"))
                elif path == "/api/chats/remove":
                    result = bot.chats.remove(data.get("path"))
                elif path == "/api/train/stop":
                    bot.trainer.stop()
                    result = bot.trainer.status()
                elif path == "/api/reply":
                    spec = self._model(data, "reply")
                    result = {"lines": bot.reply(spec, self._category(data), self._message(data.get("message")))}
                elif path == "/api/next":
                    spec = self._model(data, "conversation")
                    history, speaker = self._next_args(spec, data)
                    result = {"speaker": speaker, "lines": bot.next_turn(spec, history, speaker)}
                else:
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            except (BadRequest, json.JSONDecodeError) as error:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except GpuBusy:
                return self._json(HTTPStatus.CONFLICT, {"error": "the GPU is training", "code": "training"})
            except ChatError as error:  # the page shows these in its own words
                code, _, detail = str(error).partition(":")
                status = HTTPStatus.CONFLICT if code == "preparing" else HTTPStatus.BAD_REQUEST
                return self._json(status, {"error": str(error), "code": code, "detail": detail})
            except TrainingError as error:  # the page shows these in its own words
                code, _, detail = str(error).partition(":")
                return self._json(HTTPStatus.CONFLICT, {"error": str(error), "code": code, "detail": detail})
            except Exception as error:  # loading or generation failed: show it in the chat
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})
            self._json(HTTPStatus.OK, result)

        @staticmethod
        def _model(data: dict, mode: str | None = None) -> ModelSpec:
            spec = bot.models.get(data.get("model"))
            if spec is None or (mode and spec.mode != mode):
                raise BadRequest(f"unknown model {data.get('model')!r}")
            return spec

        @staticmethod
        def _message(value) -> str:
            if not isinstance(value, str) or not value.strip():
                raise BadRequest("empty message")
            if len(value) > config.MAX_INPUT_CHARS:
                raise BadRequest(f"message longer than {config.MAX_INPUT_CHARS} characters")
            return value.strip()

        @staticmethod
        def _category(data: dict) -> str:
            category = data.get("category")
            if category not in bot.categories:
                raise BadRequest(f"unknown character {category!r}")
            return category

        def _next_args(self, spec: ModelSpec, data: dict) -> tuple[list[dict], str]:
            history, speaker = data.get("history"), data.get("speaker")
            if speaker not in spec.speakers:
                raise BadRequest(f"unknown speaker {speaker!r}")
            if not isinstance(history, list) or not history:
                raise BadRequest("history must be a non-empty list")
            turns = []
            for turn in history[-100:]:
                if not isinstance(turn, dict) or turn.get("speaker") not in spec.speakers:
                    raise BadRequest("each turn needs a known speaker")
                text = self._message(turn.get("text"))
                if turns and turns[-1]["speaker"] == turn["speaker"]:  # messages in a row are one turn
                    turns[-1]["text"] += "\n" + text
                else:
                    turns.append({"speaker": turn["speaker"], "text": text})
            return turns[-spec.context:], speaker

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="canned replies and fake training: no model, no GPU")
    parser.add_argument("--adapters", type=Path, nargs="+", default=[],
                        help="adapters folders to list first (every folder under outputs/ is found anyway)")
    parser.add_argument("--conversation", action="store_true", help="open in conversation mode")
    parser.add_argument("--speakers", nargs=2, metavar=("A", "B"),
                        help="speaker labels for conversation adapters that have no doppelbot.json")
    parser.add_argument("--context", type=int,
                        help="conversation mode: how many recent turns it sees (default: as many as in training)")
    parser.add_argument("--categories", nargs="+", help="reply mode: contacts to offer (default: folders in data/raw)")
    parser.add_argument("--name", default="Doppelbot", help="the bot's name in reply mode")
    parser.add_argument("--persona", type=Path, default=config.PERSONA_FILE)
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = parser.parse_args()

    if args.demo:
        categories = find_categories(args.categories, DEMO_CATEGORIES)
        template = load_persona(args.persona) if args.persona.is_file() else ""
    else:
        categories = find_categories(args.categories, ["Amigo"])
        template = load_persona(args.persona)

    bot = Doppelbot(args, categories, template)
    print("Models (loaded onto the GPU only when you ask in the page):")
    for spec in bot.models.values():
        print(f"  {spec.mode:<13}{spec.path or spec.kind}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(bot, args.port))
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nDoppelbot is online at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye!")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
