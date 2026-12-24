"""Training from the web page: start, follow and stop a doppelbot.jobs run.

A job is one JSON file in outputs/jobs/ plus its log. The runner (doppelbot.jobs) owns the job
file while it runs; this module only creates it, starts the runner in its own session, reads
progress back from the log and sends SIGINT to stop it.
"""

import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter
from pathlib import Path

from .. import config

JOBS_DIR = config.OUTPUTS_DIR / "jobs"
# Runs started before the web page could train use the default folders.
LEGACY_OUTPUTS = {"reply": config.ADAPTERS_DIR, "conversation": config.CONVERSATION_ADAPTERS_DIR}
LABEL_RE = re.compile(r"^[^\n:]{1,30}$")
# The trainer's own progress bar starts with the percentage; the data bars start with a name ("Map:").
TRAIN_BAR_RE = re.compile(r"^\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+)")
LOSS_RE = re.compile(r"\{'loss': ([\d.]+),[^}]*'epoch': ([\d.]+)\}")


class TrainingError(Exception):
    """A request the page can fix (bad field, job already running, GPU busy)."""


def adapters_dir_for(name: str) -> Path:
    return LEGACY_OUTPUTS.get(name, config.OUTPUTS_DIR / "adapters" / name)


def gpu_users() -> list[str]:
    """Other processes on the GPU (this one excluded); empty if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    users = []
    for line in out.strip().splitlines():
        pid, memory, name = [part.strip() for part in line.split(",", 2)]
        if pid.isdigit() and int(pid) != os.getpid():
            users.append(f"{Path(name).name} (PID {pid}, {memory} MiB)")
    return users


def pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def chat_options() -> dict:
    """What the training form offers: the chats in data/raw and who wrote in them."""
    from ..whatsapp import parse_chat

    chats, presence = [], Counter()
    raw = config.RAW_CHATS_DIR
    exports = sorted(p for p in raw.rglob("*") if p.suffix.lower() in (".txt", ".zip")) if raw.is_dir() else []
    for path in exports:
        try:
            authors = Counter(message.author for message in parse_chat(path))
        except (OSError, UnicodeDecodeError, ValueError, zipfile.BadZipFile):
            continue
        if not authors:
            continue
        presence.update(authors.keys())
        chats.append({"path": path.relative_to(raw).as_posix(), "authors": [a for a, _ in authors.most_common(6)]})
    return {
        "persona": config.PERSONA_FILE.is_file(),
        "chats": chats,
        # You appear in every chat, so the most frequent author is most likely you.
        "reply_authors": [author for author, _ in presence.most_common(8)],
    }


def parse_log(text: str, total_hint: int | None = None) -> dict:
    """Progress of the training step from its log: step, total, times, loss curve and the last lines."""
    progress = {"step": None, "total": total_hint, "elapsed": None, "remaining": None}
    segments = re.split(r"[\r\n]", text)
    for segment in reversed(segments[-400:]):
        match = TRAIN_BAR_RE.match(segment)
        if match:
            progress.update(step=int(match[1]), total=int(match[2]), elapsed=match[3], remaining=match[4])
            break
    total = progress["total"]
    losses = [(round(float(epoch) * total) if total else i, float(loss))
              for i, (loss, epoch) in enumerate(LOSS_RE.findall(text))]
    tail = [line.split("\r")[-1].strip()[:200] for line in text.split("\n")[-40:]]
    progress["losses"] = losses
    progress["tail"] = [line for line in tail if line][-6:]
    return progress


class Trainer:
    """Starts doppelbot.jobs runs and reports on them."""

    def __init__(self, release_gpu, on_finished):
        self.release_gpu = release_gpu      # frees the chat model before training
        self.on_finished = on_finished      # called once when a run produced new adapters
        self.lock = threading.Lock()
        self.job_path: Path | None = None
        self.process: subprocess.Popen | None = None
        self.announced: set[str] = set()
        self._options = None
        self._log_cache = (None, None)
        self._newest_job()
        if self.job_path:  # a run from before this server started: its adapters are already listed
            self.announced.add(str(self.job_path))

    def _newest_job(self) -> None:
        """Follow the newest job file, so a run started from another window (or before) shows up too."""
        jobs = list(JOBS_DIR.glob("*.json")) if JOBS_DIR.is_dir() else []
        if jobs:
            self.job_path = max(jobs, key=lambda p: p.stat().st_ctime)

    # --- Reading state -------------------------------------------------------------
    def job(self) -> dict | None:
        self._newest_job()
        if not self.job_path or not self.job_path.is_file():
            return None
        try:
            job = json.loads(self.job_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if self.process is not None:
            self.process.poll()  # reap the runner once it exits
        state = job.get("state")
        if state == "running" and not pid_alive(job.get("pid")):
            job["state"] = "failed"  # the runner died without writing its final state
        elif state == "starting":
            exited = self.process is not None and self.process.returncode is not None
            if exited or (self.process is None and time.time() - job.get("created", 0) > 60):
                job["state"] = "failed"  # the runner never got going
        return job

    def busy(self) -> bool:
        job = self.job()
        return bool(job and job["state"] in ("starting", "running"))

    def preparing(self) -> bool:
        """A run is in its data steps, reading data/raw: the chats must not change under it."""
        job = self.job()
        if not job or job["state"] not in ("starting", "running"):
            return False
        steps, stage = job["steps"], job.get("stage", 0)
        return stage < len(steps) and steps[stage]["key"] != "train"

    def chats_changed(self) -> None:
        self._options = None  # the training form lists the chats again

    def options(self) -> dict:
        if self._options is None:
            self._options = chat_options()
        return self._options

    def resumable(self) -> list[dict]:
        """Checkpoint folders whose run never saved its final adapters."""
        job = self.job()
        active = job["checkpoints_dir"] if job and job["state"] in ("starting", "running") else None
        runs = []
        root = config.CHECKPOINTS_DIR
        for folder in sorted(root.iterdir()) if root.is_dir() else []:
            checkpoints = sorted(folder.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if not checkpoints or str(folder) == active:
                continue
            if (adapters_dir_for(folder.name) / "adapter_model.safetensors").is_file():
                continue
            try:
                trainer_state = json.loads((checkpoints[-1] / "trainer_state.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                trainer_state = {}
            runs.append({
                "name": folder.name,
                "mode": "conversation" if folder.name.startswith("conversation") else "reply",
                "step": trainer_state.get("global_step"),
                "total": trainer_state.get("max_steps"),
            })
        return runs

    def status(self) -> dict:
        job = self.job()
        if job is None:
            return {"job": None, "resumable": self.resumable()}
        log = Path(job["log"])
        progress = {"step": None, "total": None, "elapsed": None, "remaining": None, "losses": [], "tail": []}
        if log.is_file():
            stat = log.stat()
            key = (str(log), stat.st_size, stat.st_mtime)
            if self._log_cache[0] != key:
                self._log_cache = (key, parse_log(log.read_text(encoding="utf-8", errors="replace")))
            progress = self._log_cache[1]
        if job["state"] == "done" and str(self.job_path) not in self.announced:
            self.announced.add(str(self.job_path))
            self.on_finished(job)
        return {
            "job": {
                "name": job["name"], "mode": job["mode"], "state": job["state"],
                "stages": [step["key"] for step in job["steps"]], "stage": job.get("stage", 0),
                "started": job.get("started") or job.get("created"), "finished": job.get("finished"),
                "output": Path(job["output_dir"]).name,
                **progress,
            },
            "resumable": self.resumable(),
        }

    # --- Starting and stopping ---------------------------------------------------------
    def start(self, request: dict) -> None:
        with self.lock:
            if self.busy():
                raise TrainingError("busy")
            name, mode, steps, resume = self._plan(request)
            self.release_gpu()
            users = gpu_users()
            if users:
                raise TrainingError("gpu:" + "; ".join(users))
            self._launch(name, mode, steps, resume)

    def _plan(self, request: dict) -> tuple[str, str, list[dict], bool]:
        stamp = time.strftime("%Y%m%d-%H%M")
        if request.get("resume"):
            run = next((r for r in self.resumable() if r["name"] == request["resume"]), None)
            if run is None:
                raise TrainingError("unknown run")
            train = ["doppelbot.train", "--resume", *self._dirs(run["name"])]
            run_train_file = config.RUNS_DATA_DIR / run["name"] / "instruct_train.jsonl"
            if run_train_file.is_file():  # runs started from here keep their own dataset
                train += ["--train-file", str(run_train_file)]
            if run["mode"] == "conversation":
                train.insert(1, "--conversation")
            return run["name"], run["mode"], [{"key": "train", "args": train}], True

        options = self.options()
        mode = request.get("mode")
        label = request.get("label")
        if label is not None and not (isinstance(label, str) and LABEL_RE.match(label.strip())):
            raise TrainingError("label")
        label = label.strip() if label else None
        if mode == "reply":
            if not options["persona"]:
                raise TrainingError("persona")
            author = request.get("author")
            if author not in options["reply_authors"]:
                raise TrainingError("unknown author")
            chats = request.get("chats")  # optional: train on these chats only
            known = {c["path"] for c in options["chats"]}
            if chats is not None and (not isinstance(chats, list) or not chats or any(c not in known for c in chats)):
                raise TrainingError("unknown chat")
            name = f"reply-{stamp}"
            data = config.RUNS_DATA_DIR / name
            only = ["--only", *chats] if chats else []
            steps = [
                {"key": "anonymize", "args": ["doppelbot.data.anonymize", author,
                                              "--out-dir", str(data / "anonymized"), *only]},
                {"key": "pairs", "args": ["doppelbot.data.build_reply_pairs", "--in-dir", str(data / "anonymized"),
                                          "--out-file", str(data / "pairs.jsonl")]},
                {"key": "instruct", "args": ["doppelbot.data.build_instruct", "--in-file", str(data / "pairs.jsonl"),
                                             *self._split(data)]},
                {"key": "train", "args": ["doppelbot.train", *self._dirs(name), *self._train_args(data, label)]},
            ]
        elif mode == "conversation":
            chat = next((c for c in options["chats"] if c["path"] == request.get("chat")), None)
            speakers, labels = request.get("speakers"), request.get("labels")
            if chat is None:
                raise TrainingError("unknown chat")
            if (not isinstance(speakers, list) or len(speakers) != 2 or speakers[0] == speakers[1]
                    or any(s not in chat["authors"] for s in speakers)):
                raise TrainingError("speakers")
            if (not isinstance(labels, list) or len(labels) != 2 or labels[0].strip() == labels[1].strip()
                    or not all(isinstance(l, str) and LABEL_RE.match(l.strip()) for l in labels)):
                raise TrainingError("labels")
            labels = [label.strip() for label in labels]
            name = f"conversation-{stamp}"
            data = config.RUNS_DATA_DIR / name
            steps = [
                {"key": "windows", "args": ["doppelbot.data.build_conversation_windows",
                                            str(config.RAW_CHATS_DIR / chat["path"]),
                                            "--speakers", *speakers, "--labels", *labels,
                                            "--out-file", str(data / "windows.jsonl")]},
                {"key": "instruct", "args": ["doppelbot.data.build_instruct", "--conversation",
                                             "--in-file", str(data / "windows.jsonl"), *self._split(data)]},
                {"key": "train", "args": ["doppelbot.train", "--conversation", *self._dirs(name),
                                          *self._train_args(data, label)]},
            ]
        else:
            raise TrainingError("unknown mode")
        return name, mode, steps, False

    @staticmethod
    def _split(data: Path) -> list[str]:
        return ["--train-file", str(data / "instruct_train.jsonl"), "--test-file", str(data / "instruct_test.jsonl")]

    @staticmethod
    def _train_args(data: Path, label: str | None) -> list[str]:
        return ["--train-file", str(data / "instruct_train.jsonl"), *(["--label", label] if label else [])]

    @staticmethod
    def _dirs(name: str) -> list[str]:
        return ["--output-dir", str(adapters_dir_for(name)), "--checkpoints-dir", str(config.CHECKPOINTS_DIR / name)]

    def _launch(self, name: str, mode: str, steps: list[dict], resume: bool) -> None:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = JOBS_DIR / f"{name}--{stamp}.json"
        job = {
            "name": name, "mode": mode, "resume": resume, "steps": steps,
            "checkpoints_dir": str(config.CHECKPOINTS_DIR / name), "output_dir": str(adapters_dir_for(name)),
            "log": str(JOBS_DIR / f"{name}--{stamp}.log"), "cwd": str(config.ROOT),
            "state": "starting", "created": time.time(),
        }
        path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        # Its own session: closing the web server (or Ctrl+C in its terminal) does not stop training.
        self.process = subprocess.Popen(
            [sys.executable, "-m", "doppelbot.jobs", str(path)], cwd=config.ROOT, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.job_path = path

    def stop(self) -> None:
        job = self.job()
        if not job or job["state"] not in ("starting", "running"):
            raise TrainingError("not running")
        if pid_alive(job.get("pid")):
            os.kill(int(job["pid"]), signal.SIGINT)
        elif self.process and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)


class DemoTrainer:
    """A fake run of a few seconds, for trying the training screen without a GPU."""

    TOTAL = 120

    def __init__(self, on_finished, chats=None):
        self.on_finished = on_finished
        self.chats = chats  # a DemoChatLibrary: the form offers its made-up chats, never data/raw
        self.state = None
        self.stop_flag = threading.Event()
        self.runs = 0

    def busy(self) -> bool:
        return bool(self.state and self.state["state"] == "running")

    def options(self) -> dict:
        chats = [chat for category in self.chats.listing()["categories"] for chat in category["chats"]] \
            if self.chats else []
        return {"persona": True, "reply_authors": ["Você"],
                "chats": [{"path": c["path"], "authors": c["authors"]} for c in chats]
                or [{"path": "Amigo/Conversa de exemplo.txt", "authors": ["Ana", "Bruno"]}]}

    def preparing(self) -> bool:
        return bool(self.busy() and self.state["stages"][self.state["stage"]] != "train")

    def chats_changed(self) -> None:
        pass

    def status(self) -> dict:
        return {"job": dict(self.state) if self.state else None, "resumable": []}

    def start(self, request: dict) -> None:
        if self.busy():
            raise TrainingError("busy")
        mode = request.get("mode")
        if mode not in ("reply", "conversation"):
            raise TrainingError("unknown mode")
        stages = ["anonymize", "pairs", "instruct", "train"] if mode == "reply" else ["windows", "instruct", "train"]
        self.runs += 1
        self.stop_flag.clear()
        self.state = {
            "name": f"demo-{mode}-{self.runs}", "mode": mode, "state": "running", "stages": stages, "stage": 0,
            "started": time.time(), "finished": None, "step": None, "total": None, "elapsed": None,
            "remaining": None, "losses": [], "tail": ["(demo)"], "output": f"demo-trained-{self.runs}",
        }
        speakers = request.get("labels") if mode == "conversation" else None
        threading.Thread(target=self._run, args=(stages, speakers), daemon=True).start()

    def _run(self, stages: list[str], speakers) -> None:
        state = self.state
        for index, stage in enumerate(stages):
            state["stage"] = index
            state["tail"] = [f">>> {stage}"]
            if stage != "train":
                if self.stop_flag.wait(1.5):
                    break
                continue
            state["total"] = self.TOTAL
            for step in range(1, self.TOTAL + 1):
                if self.stop_flag.wait(0.1):
                    break
                left = (self.TOTAL - step) // 10
                state.update(step=step, elapsed=f"00:{step // 10:02d}", remaining=f"00:{left:02d}")
                if step % 10 == 0:
                    loss = 2.9 + 3.2 * math.exp(-step / 30) + random.uniform(-0.15, 0.15)
                    state["losses"] = [*state["losses"], (step, round(loss, 4))]
                    state["tail"] = [f"{{'loss': {loss:.4f}, 'epoch': {step / self.TOTAL:.2f}}}"]
        state["finished"] = time.time()
        state["state"] = "stopped" if self.stop_flag.is_set() else "done"
        if state["state"] == "done":
            self.on_finished({"mode": state["mode"], "speakers": speakers, "output": state["output"]})

    def stop(self) -> None:
        if not self.busy():
            raise TrainingError("not running")
        self.stop_flag.set()
