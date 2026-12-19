"""Training runs started from the Train page.

Each run is `python main.py train --task ... --model ...` in its own process, writing to a log file in
outputs/logs/. The process keeps going when the user switches pages; one run at a time.
The job lives in this module (imported once per app server), so every page and browser tab sees it.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import config

if str(config.ROOT) not in sys.path:
    sys.path.append(str(config.ROOT))
from main import TASKS  # noqa: E402  (the same task/model names as the command line)

LOG_DIR = config.ROOT / "outputs/logs"
_job = {}


def is_running():
    return bool(_job) and _job["proc"].poll() is None


def start(task, model, variants=None, overrides=None):
    """variants: ids of the models to train (e.g. ["mlp_tuned_pca"]), None for every model of the family;
    overrides: {family: {"PARAM_GRID...": {...text values...}, "N_ITER...": n}} for main.py --params."""
    if is_running():
        raise RuntimeError("A training run is already in progress.")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    log = LOG_DIR / f"train_{task}_{model}_{stamp}.log"
    cmd = [sys.executable, "-u", "main.py", "train", "--task", task, "--model", model]
    if variants:
        cmd += ["--variants", ",".join(variants)]
    if overrides:
        params = LOG_DIR / f"params_{task}_{model}_{stamp}.json"   # kept next to the log as a record of the run
        params.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
        cmd += ["--params", str(params.relative_to(config.ROOT))]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}
    handle = open(log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=config.ROOT, stdout=handle, stderr=subprocess.STDOUT, env=env)
    _job.clear()
    _job.update(proc=proc, handle=handle, log=log, task=task, model=model, variants=variants,
                command="python " + " ".join(cmd[2:]), started=time.time(), ended=None, stopped=False,
                reloaded=False)


def stop():
    """Stop the run and the worker processes it started (cross-validation runs folds in parallel)."""
    if not is_running():
        return
    proc = _job["proc"]
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
    proc.wait(timeout=30)
    _job["stopped"] = True


def status():
    """None if nothing was started, else the run's state, timing and command."""
    if not _job:
        return None
    code = _job["proc"].poll()
    if code is not None and _job["ended"] is None:
        _job["ended"] = time.time()
        _job["handle"].close()
    if code is None:
        state = "running"
    elif _job["stopped"]:
        state = "stopped"
    else:
        state = "finished" if code == 0 else "failed"
    return {"state": state, "returncode": code, "elapsed": (_job["ended"] or time.time()) - _job["started"],
            **{k: _job[k] for k in ("task", "model", "variants", "command", "log")}}


def mark_reloaded():
    """Returns True the first time it is called after a run ended (so caches are cleared once)."""
    if _job and _job["ended"] is not None and not _job["reloaded"]:
        _job["reloaded"] = True
        return True
    return False


def tail(path, lines=60):
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.replace("\r", "\n").splitlines()[-lines:])


def past_logs():
    return sorted(LOG_DIR.glob("train_*.log"), reverse=True) if LOG_DIR.exists() else []
