"""The second replication, fixed in analysis/replication_plan_lstm_paper_procedure.md: usual set minus paper's on seeds 47 to 66.

Reads <folder>/progress/*.jsonl in the study folder (by default
replication_lstm_paper_procedure/, where each set is four runs of five
seeds), joins each set's runs into one list of twenty seeds, and compares test
RMSE seed by seed with analyse_study.py's own functions: the paired t-test,
the 95 % interval of the mean difference, d_z, how many seeds are lower, and
the interval over 20,000 resamplings of the test engines. Writes
analysis/<folder>.csv (or --output) and prints one Markdown table row. Given
--folder replication --runs-per-set 1 --output elsewhere, it repeats the first
replication's figures, which is how it was checked before the second's runs
had finished.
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
    parser.add_argument("--folder", default="replication_lstm_paper_procedure")
    parser.add_argument("--runs-per-set", type=int, default=4)
    parser.add_argument("--output", type=Path, help="default: analysis/<folder>.csv in the study folder")
    arguments = parser.parse_args()
    study = arguments.study
    runs: dict[str, list[Path]] = {"paper": [], "common": []}
    for progress in sorted((study / arguments.folder / "progress").glob("*.jsonl")):
        sensor_set = progress.stem.split("__")[1]
        for line in progress.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") == "done":
                runs[sensor_set].append(locate(study, Path(event["directory"]).name))
    if any(len(found) != arguments.runs_per_set for found in runs.values()):
        print("not finished:", {name: len(found) for name, found in runs.items()})
        return 1
    tables = {name: pd.concat([results(run) for run in found]).sort_index() for name, found in runs.items()}
    for table in tables.values():
        assert table.index.is_unique, table.index
    entry = paired(tables["paper"]["rmse"], tables["common"]["rmse"])
    seeds = sorted(set(tables["paper"].index) & set(tables["common"].index))
    draws = np.random.default_rng(RESAMPLING_SEED).integers(0, 100, size=(DRAWS, 100))
    curves = {}
    for name, found in runs.items():
        truths, predicted = [], []
        for run in found:
            mine = [seed for seed in seeds if seed in set(results(run).index)]
            truth, values = predictions(run, mine)
            truths.append(truth)
            predicted.append(values)
        assert all(np.array_equal(truth, truths[0]) for truth in truths)
        curves[name] = resampled(truths[0], np.concatenate(predicted), draws)
    difference = curves["common"] - curves["paper"]
    entry.update(resampled_low=float(np.percentile(difference, 2.5)),
                 resampled_high=float(np.percentile(difference, 97.5)),
                 first_seed=min(seeds), last_seed=max(seeds),
                 paper_runs=";".join(run.name for run in runs["paper"]),
                 other_runs=";".join(run.name for run in runs["common"]))
    pd.DataFrame([entry]).to_csv(arguments.output or study / "analysis" / f"{arguments.folder}.csv", index=False)
    print("| Seeds | Paper's set | Usual set | Usual minus paper | 95 % interval | Seeds with the usual set lower "
          "| p | d_z | Resampled engines, 95 % |")
    print("|---|---|---|---|---|---|---|---|---|")
    print((f"| {min(seeds)} to {max(seeds)} | {entry['first_mean']:.3f} ± {entry['first_sd']:.3f} "
           f"| {entry['second_mean']:.3f} ± {entry['second_sd']:.3f} | {entry['difference']:+.3f} "
           f"| {entry['low']:+.3f} to {entry['high']:+.3f} | {entry['second_lower']} of {entry['seeds']} "
           f"| {entry['p']:.2g} | {entry['d_z']:+.2f} "
           f"| {entry['resampled_low']:+.2f} to {entry['resampled_high']:+.2f} |").replace("-", "−"))
    print(f"\nper seed, usual minus paper: {[round(x, 3) for x in entry['per_seed']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
