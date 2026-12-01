"""The replication fixed in analysis/replication_plan.md: the window summary on seeds 47 to 66, usual set minus paper's.

Reads replication/progress/*.jsonl in the study folder, finds the two runs
(inside the study's runs/, else beside the study), and compares test RMSE
seed by seed with analyse_study.py's own functions: the paired t-test, the
95 % interval of the mean difference, d_z, how many seeds are lower, and the
interval over 20,000 resamplings of the test engines. Writes
analysis/replication.csv and prints one Markdown table row.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyse_study import DRAWS, RESAMPLING_SEED, locate, paired, predictions, resampled, results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    arguments = parser.parse_args()
    study = arguments.study
    runs: dict[str, Path] = {}
    for progress in sorted((study / "replication" / "progress").glob("*.jsonl")):
        sensor_set = progress.stem.split("__")[1]
        for line in progress.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") == "done":
                runs[sensor_set] = locate(study, Path(event["directory"]).name)
    if set(runs) != {"paper", "common"}:
        print("not finished:", sorted({"paper", "common"} - set(runs)))
        return 1
    first, second = results(runs["paper"]), results(runs["common"])
    entry = paired(first["rmse"], second["rmse"])
    seeds = sorted(set(first.index) & set(second.index))
    draws = np.random.default_rng(RESAMPLING_SEED).integers(0, 100, size=(DRAWS, 100))
    curves = {}
    for name, run in runs.items():
        truth, predicted = predictions(run, seeds)
        curves[name] = resampled(truth, predicted, draws)
    difference = curves["common"] - curves["paper"]
    entry.update(resampled_low=float(np.percentile(difference, 2.5)),
                 resampled_high=float(np.percentile(difference, 97.5)),
                 first_seed=min(seeds), last_seed=max(seeds),
                 paper_run=runs["paper"].name, other_run=runs["common"].name)
    pd.DataFrame([entry]).to_csv(study / "analysis" / "replication.csv", index=False)
    print("| Seeds | Paper's set | Usual set | Usual minus paper | 95 % interval | Seeds with the usual set lower "
          "| p | d_z | Resampled engines, 95 % |")
    print("|---|---|---|---|---|---|---|---|---|")
    print((f"| {min(seeds)} to {max(seeds)} | {entry['first_mean']:.3f} ± {entry['first_sd']:.3f} "
           f"| {entry['second_mean']:.3f} ± {entry['second_sd']:.3f} | {entry['difference']:+.3f} "
           f"| {entry['low']:+.3f} to {entry['high']:+.3f} | {entry['second_lower']} of {entry['seeds']} "
           f"| {entry['p']:.2g} | {entry['d_z']:+.2f} "
           f"| {entry['resampled_low']:+.2f} to {entry['resampled_high']:+.2f} |").replace("-", "−"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
