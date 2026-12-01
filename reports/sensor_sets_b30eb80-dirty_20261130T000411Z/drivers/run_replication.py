"""Train the window summary with both sensor sets on twenty new seeds, 47 to 66, as analysis/replication_plan.md fixes.

Run from the same clone as run_study.py. The two jobs' commands, logs and
progress files go in replication/ inside the study folder; train.py names its
own run folders under the clone's reports/. A job whose progress file holds a
"done" event is skipped.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import run_study

CLONE = run_study.CLONE
PYTHON = run_study.PYTHON
FIRST_SEED = 47
SEEDS = 20


def main() -> int:
    run_study.stay_awake()
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    arguments = parser.parse_args()
    folder = arguments.study / "replication"
    for sub in ("configs", "logs", "progress"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    config = folder / "configs" / f"fd001_seed{FIRST_SEED}.yaml"
    if not config.is_file():
        sys.path.insert(0, str(CLONE / "src"))
        from thesis_gnn_rul_xai.config import load_config

        replace(load_config(CLONE / "config" / "fd001.yaml"), seed=FIRST_SEED).save(config)
    todo = []
    for sensor_set in run_study.SETS:
        name = f"window_summary_seeds{FIRST_SEED}to{FIRST_SEED + SEEDS - 1}__{sensor_set}"
        command = [str(PYTHON), str(CLONE / "scripts" / "train.py"), "--config", str(config),
                   "--temporal", "window_summary", "--sensor-set", sensor_set, "--seeds", str(SEEDS),
                   "--device", "cpu", "--quiet", "--progress", str(folder / "progress" / f"{name}.jsonl")]
        todo.append({"job": name, "variant": "window_summary_replication", "sensor_set": sensor_set,
                     "command": command})
    with (folder / "commands.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["job", "variant", "sensor_set", "command"])
        for job in todo:
            writer.writerow([job["job"], job["variant"], job["sensor_set"], subprocess.list2cmdline(job["command"])])
    pending = [job for job in todo if run_study.finished(folder, job["job"]) is None]
    print(f"{len(todo)} jobs, {len(pending)} to run", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_study.run, folder, job) for job in pending]
        for future in as_completed(futures):
            name, code, seconds = future.result()
            done = run_study.finished(folder, name)
            print(f"{datetime.now(timezone.utc):%H:%M:%S} {name}: exit {code} after {seconds / 60:.1f} min"
                  f" -> {done['directory'] if done else 'NO RUN WRITTEN'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
