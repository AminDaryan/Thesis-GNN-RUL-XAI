"""Train every configuration of the sensor-set comparison, both sets, five seeds each, a few at a time.

Run from the clean clone. Each job is one call of scripts/train.py, named by
its variant and its sensor set; train.py names its own run folder. The
commands, logs and progress files go in one study folder under the clone's
reports/. Jobs whose progress file already holds a "done" event are skipped,
so the script can be started again after an interruption.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

CLONE = Path(r"D:\claude-scratch\sensor-set-study")
PYTHON = Path(r"D:\Main\University\Thesis\Code\Thesis GNN RUL XAI\.venv\Scripts\python.exe")
THREADS = "2"

# variant name -> arguments to train.py, besides the sensor set. The default
# and the two longest runs first, then the short ones, then the recurrent ones.
VARIANTS = {
    "default": [],
    "lstm_paper_procedure": ["--temporal", "lstm", "--config", "{all_engines}"],
    "complete": ["--graph", "complete"],
    "correlation": ["--graph", "correlation"],
    "random": ["--graph", "random"],
    "rewired": ["--graph", "rewired"],
    "nogcn": ["--spatial", "none"],
    "window_summary": ["--temporal", "window_summary"],
    "last_cycle_paper_procedure": ["--config", "{all_engines}"],
    "lstm": ["--temporal", "lstm"],
    "lstm_nogcn": ["--temporal", "lstm", "--spatial", "none"],
    "lstm_complete": ["--temporal", "lstm", "--graph", "complete"],
    "tcn16": ["--temporal", "tcn", "--temporal-hidden", "16"],
    "lstm_correlation": ["--temporal", "lstm", "--graph", "correlation"],
    "lstm_random": ["--temporal", "lstm", "--graph", "random"],
    "lstm_rewired": ["--temporal", "lstm", "--graph", "rewired"],
}
SETS = ("paper", "common")


def jobs(study: Path, only: list[str] | None) -> list[dict]:
    """Every (variant, set) pair, with its full command."""
    out = []
    for variant, extra in VARIANTS.items():
        if only and variant not in only:
            continue
        for sensor_set in SETS:
            name = f"{variant}__{sensor_set}"
            args = [a.replace("{all_engines}", str(study / "configs" / "fd001_all_engines.yaml")) for a in extra]
            if "--config" not in args:
                args = ["--config", str(CLONE / "config" / "fd001.yaml"), *args]
            command = [str(PYTHON), str(CLONE / "scripts" / "train.py"), *args,
                       "--sensor-set", sensor_set, "--seeds", "5", "--device", "cpu", "--quiet",
                       "--progress", str(study / "progress" / f"{name}.jsonl")]
            out.append({"job": name, "variant": variant, "sensor_set": sensor_set, "command": command})
    return out


def finished(study: Path, job: str) -> dict | None:
    """The done event of a job, if it has one."""
    path = study / "progress" / f"{job}.jsonl"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") == "done":
            return event
    return None


def run(study: Path, job: dict) -> tuple[str, int, float]:
    """One job, its output in its own log file."""
    started = time.time()
    environment = {**os.environ, "OMP_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS}
    # A job started again begins its progress file afresh, so a partial one is not read as its record.
    progress = study / "progress" / f"{job['job']}.jsonl"
    if progress.exists():
        progress.rename(progress.with_suffix(f".jsonl.interrupted-{int(started)}"))
    with (study / "logs" / f"{job['job']}.log").open("a", encoding="utf-8") as log:
        log.write(f"\n# started {datetime.now(timezone.utc).isoformat()}\n")
        log.flush()
        code = subprocess.run(job["command"], cwd=CLONE, env=environment, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    return job["job"], code, time.time() - started


def stay_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs; the request ends with the process."""
    if sys.platform == "win32":
        import ctypes

        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: the system stays awake, the display may still turn off.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main() -> int:
    stay_awake()
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", nargs="*", default=None)
    arguments = parser.parse_args()
    study = arguments.study
    for sub in ("configs", "logs", "progress"):
        (study / sub).mkdir(parents=True, exist_ok=True)
    all_engines = study / "configs" / "fd001_all_engines.yaml"
    if not all_engines.is_file():
        sys.path.insert(0, str(CLONE / "src"))
        from dataclasses import replace

        from thesis_gnn_rul_xai.config import load_config
        replace(load_config(CLONE / "config" / "fd001.yaml"), validation_fraction=0.0).save(all_engines)
    todo = jobs(study, arguments.only)
    with (study / "commands.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["job", "variant", "sensor_set", "command"])
        for job in todo:
            writer.writerow([job["job"], job["variant"], job["sensor_set"], subprocess.list2cmdline(job["command"])])
    pending = [job for job in todo if finished(study, job["job"]) is None]
    print(f"{len(todo)} jobs, {len(todo) - len(pending)} already done, {len(pending)} to run "
          f"on {arguments.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=arguments.workers) as pool:
        futures = [pool.submit(run, study, job) for job in pending]
        for future in as_completed(futures):
            name, code, seconds = future.result()
            done = finished(study, name)
            print(f"{datetime.now(timezone.utc):%H:%M:%S} {name}: exit {code} after {seconds / 60:.1f} min"
                  f" -> {done['directory'] if done else 'NO RUN WRITTEN'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
