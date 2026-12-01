"""Train the recurrent stage under the paper's procedure with both sensor sets on twenty new seeds, 47 to 66.

As analysis/replication_plan_lstm_paper_procedure.md fixes: four runs of five
seeds for each set, eight jobs at once, one thread each. Run from the same
clone as run_study.py. The commands, logs and progress files go in
replication_lstm_paper_procedure/ inside the study folder; train.py names its
own run folders under the clone's reports/. A job whose progress file holds a
"done" event is skipped.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import run_study

CLONE = run_study.CLONE
PYTHON = run_study.PYTHON
FIRST_SEEDS = (47, 52, 57, 62)
SEEDS_EACH = 5


def main() -> int:
    run_study.stay_awake()
    run_study.THREADS = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    arguments = parser.parse_args()
    folder = arguments.study / "replication_lstm_paper_procedure"
    for sub in ("configs", "logs", "progress"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    import sys

    sys.path.insert(0, str(CLONE / "src"))
    from thesis_gnn_rul_xai.config import load_config

    template = load_config(arguments.study / "configs" / "fd001_all_engines.yaml")
    todo = []
    for first in FIRST_SEEDS:
        config = folder / "configs" / f"fd001_all_engines_seed{first}.yaml"
        if not config.is_file():
            replace(template, seed=first).save(config)
        for sensor_set in run_study.SETS:
            name = f"lstm_paper_procedure_seeds{first}to{first + SEEDS_EACH - 1}__{sensor_set}"
            command = [str(PYTHON), str(CLONE / "scripts" / "train.py"), "--temporal", "lstm",
                       "--config", str(config), "--sensor-set", sensor_set, "--seeds", str(SEEDS_EACH),
                       "--device", "cpu", "--quiet", "--progress", str(folder / "progress" / f"{name}.jsonl")]
            todo.append({"job": name, "variant": "lstm_paper_procedure_replication", "sensor_set": sensor_set,
                         "command": command})
    with (folder / "commands.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["job", "variant", "sensor_set", "command"])
        for job in todo:
            writer.writerow([job["job"], job["variant"], job["sensor_set"], subprocess.list2cmdline(job["command"])])
    pending = [job for job in todo if run_study.finished(folder, job["job"]) is None]
    print(f"{len(todo)} jobs, {len(pending)} to run", flush=True)
    with ThreadPoolExecutor(max_workers=len(pending) or 1) as pool:
        futures = [pool.submit(run_study.run, folder, job) for job in pending]
        for future in as_completed(futures):
            name, code, seconds = future.result()
            done = run_study.finished(folder, name)
            print(f"{datetime.now(timezone.utc):%H:%M:%S} {name}: exit {code} after {seconds / 60:.1f} min"
                  f" -> {done['directory'] if done else 'NO RUN WRITTEN'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
