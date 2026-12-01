"""Explain the stored runs of the sensor-set comparison, one job at a time, from the frozen check clone.

Each job is one call of scripts/explain.py (one seed, one method, the last
window of every test engine) or of scripts/measure_walks.py (every seed of a
run). The output goes into each run's own folder, as those scripts write it.
A job whose output already exists is skipped, so the script can be started
again; its log line names what was written.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

CLONE = Path(r"D:\claude-scratch\sensor-set-check")
PYTHON = Path(r"D:\Main\University\Thesis\Code\Thesis GNN RUL XAI\.venv\Scripts\python.exe")
STUDY = Path(r"D:\claude-scratch\sensor-set-study\reports\sensor_sets_b30eb80-dirty_20261130T000411Z")
CHECK = Path(r"D:\claude-scratch\sensor-set-check\reports\sensor_sets_check_b30eb80-dirty_20261130T005440Z")
THREADS = "2"
SEEDS = (42, 43, 44, 45, 46)


def run_folder(study: Path, job: str) -> Path | None:
    """The run folder a finished training job wrote, or None while it trains."""
    path = study / "progress" / f"{job}.jsonl"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") == "done":
            return study.parent / Path(event["directory"]).name
    return None


def done_already(run: Path, method: str, seed: int | None) -> bool:
    """Whether this explanation was written before."""
    if method == "measure_walks":
        return (run / "walks").is_dir() and any((run / "walks").glob("*/summary.json"))
    folder = run / "explanations"
    return folder.is_dir() and any(folder.glob(f"{method}_test_seed{seed}_*/summary.json"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", nargs="+", required=True,
                        help="job:method[,method...] with job a training job of the study, e.g. default__paper:walks,shap,measure_walks")
    parser.add_argument("--check", action="store_true",
                        help="Run nothing; exit 0 if every explanation of the plan exists, 1 otherwise")
    arguments = parser.parse_args()
    if arguments.check:
        for item in arguments.plan:
            job, methods = item.split(":")
            run = run_folder(CHECK if job.endswith("__check") else STUDY, job)
            for method in methods.split(","):
                for seed in ((None,) if method == "measure_walks" else SEEDS):
                    if run is None or not done_already(run, method, seed):
                        return 1
        return 0
    environment = {**os.environ, "OMP_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS}
    log_path = STUDY / "logs" / "explanations.log"
    for item in arguments.plan:
        job, methods = item.split(":")
        study = CHECK if job.endswith("__check") else STUDY
        run = run_folder(study, job)
        if run is None:
            continue
        for method in methods.split(","):
            seeds = (None,) if method == "measure_walks" else SEEDS
            for seed in seeds:
                if done_already(run, method, seed):
                    continue
                if method == "measure_walks":
                    command = [str(PYTHON), str(CLONE / "scripts" / "measure_walks.py"), "--run", str(run), "--quiet"]
                else:
                    command = [str(PYTHON), str(CLONE / "scripts" / "explain.py"), "--run", str(run),
                               "--seed", str(seed), "--method", method, "--scope", "test",
                               "--device", "cpu", "--quiet"]
                started = time.time()
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\n# {datetime.now(timezone.utc).isoformat()} {job} {method} {seed}\n")
                    log.flush()
                    code = subprocess.run(command, cwd=CLONE, env=environment, stdout=log,
                                          stderr=subprocess.STDOUT).returncode
                print(f"{datetime.now(timezone.utc):%H:%M:%S} {job} {method} seed {seed}: exit {code} "
                      f"after {(time.time() - started) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
