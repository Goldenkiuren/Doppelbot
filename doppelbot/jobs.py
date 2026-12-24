"""Run a training job (data preparation, then fine-tuning) described by a JSON file.

    uv run python -m doppelbot.jobs outputs/jobs/<name>.json

doppelbot-web writes the job file and starts this runner in its own session, so training
keeps going if the browser window or the web server is closed. The runner runs each step
as a subprocess, appends its output to the job's log and keeps the job file's status up to
date. SIGINT or SIGTERM stops the current step (training can then resume from its last
checkpoint).
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def write_job(path: Path, job: dict) -> None:
    """Write the job file atomically, so a reader never sees half of it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run(path: Path) -> int:
    job = json.loads(path.read_text(encoding="utf-8"))
    job.update(state="running", pid=os.getpid(), started=time.time(), finished=None, returncode=None)
    write_job(path, job)

    current: subprocess.Popen | None = None
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if current and current.poll() is None:
            current.send_signal(signal.SIGINT)  # lets the trainer exit cleanly

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}
    returncode = 1  # stays an error if the runner itself fails before a step finishes
    try:
        with open(job["log"], "a", encoding="utf-8") as log:
            for index, step in enumerate(job["steps"]):
                if stopping:
                    break
                job["stage"] = index
                write_job(path, job)
                log.write(f"\n>>> [{index + 1}/{len(job['steps'])}] {step['key']}: {' '.join(step['args'])}\n")
                log.flush()
                current = subprocess.Popen([sys.executable, "-m", *step["args"]], stdout=log,
                                           stderr=subprocess.STDOUT, env=env, cwd=job["cwd"])
                returncode = current.wait()  # the signal handler above runs while waiting
                if returncode != 0:
                    break
    finally:  # always leave a final state behind, so the page never waits forever
        job.update(finished=time.time(), returncode=returncode,
                   state="stopped" if stopping else "failed" if returncode != 0 else "done")
        write_job(path, job)
    return returncode


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(run(Path(sys.argv[1])))


if __name__ == "__main__":
    main()
