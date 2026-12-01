"""Test engine 25 under the window summary: what P15 hands over for it, and what replacing one sensor's readings does to the predictions.

Written after the replication's result and its split by engine had been read
(replication_engines.py), to test one explanation of them: that the paper
set's network predicts engine 25 early because of P15, the sensor the usual
set drops. For every seed of the window summary's runs (seeds 42 to 46 from
the study, 47 to 66 from the replication) it loads the trained network and the
data rebuilt as it saw them, replaces one sensor's 30 rescaled readings in
every test window as replace_sensor.py does (P15 held at its usual reading,
21.61, in the paper set's networks; NRc at the training windows' average in
the usual set's), and prints, averaged over the seeds: engine 25's prediction
before and after, the test RMSE before and after, and how many test engines'
predictions move. Then P15's three numbers for engine 25 (last reading,
average, change) against their spread over the training windows of seed 42,
and its readings in that window.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

# --code <folder> imports the package from that copy of the project (its src/)
# rather than the one installed, and must be read before the package is imported.
if "--code" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--code") + 1]) / "src"))

import numpy as np
import pandas as pd
import thesis_gnn_rul_xai
import torch
from thesis_gnn_rul_xai.data.loading import load_subset
from thesis_gnn_rul_xai.training.run import predict
from thesis_gnn_rul_xai.training.stored import load_seed, read_run
from thesis_gnn_rul_xai.utils.paths import raw_data_dir

from replace_sensor import replaced_features

ENGINE = 25


def summary_numbers(windows: np.ndarray) -> np.ndarray:
    """The window summary's three numbers for each window and sensor: last reading, average, change."""
    steps = np.arange(windows.shape[2], dtype=float)
    steps -= steps.mean()
    change = (windows * steps).sum(axis=2) / (steps * steps).sum() * (windows.shape[2] - 1)
    return np.stack([windows[:, :, -1], windows.mean(axis=2), change], axis=2)


def replaced(run_path: Path, sensor: str) -> pd.DataFrame:
    """Per seed: engine 25's prediction and the test RMSE, before and after the sensor's readings are replaced."""
    run = read_run(run_path)
    rows = []
    for seed in run.seeds:
        model, prepared = load_seed(run, seed)
        test = prepared.test
        before = predict(model, test)
        after = predict(model, replace(test, features=replaced_features(prepared, sensor)))
        truth = np.minimum(test.targets.astype(float), 125.0)
        stored = pd.read_csv(run.path / f"seed_{seed}" / "test_predictions.csv").set_index("unit")["predicted"]
        assert np.allclose(before, stored.loc[test.units].to_numpy(), atol=1e-3), (run.name, seed)
        at = int(np.flatnonzero(test.units == ENGINE)[0])
        rows.append({
            "seed": seed,
            "engine_before": float(before[at]),
            "engine_after": float(after[at]),
            "rmse_before": float(np.sqrt(((before - truth) ** 2).mean())),
            "rmse_after": float(np.sqrt(((after - truth) ** 2).mean())),
            "moved": int((np.abs(after - before) > 1e-3).sum()),
            "mse_change": float(((after - truth) ** 2).mean() - ((before - truth) ** 2).mean()),
            "mse_change_engine": float(((after[at] - truth[at]) ** 2 - (before[at] - truth[at]) ** 2) / len(truth)),
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--code", type=Path, help="a copy of the project to import the package from")
    arguments = parser.parse_args()
    study = arguments.study
    torch.set_num_threads(2)
    print(f"code: {Path(thesis_gnn_rul_xai.__file__).parents[2]}")
    runs = json.loads((study / "analysis" / "runs.json").read_text(encoding="utf-8"))
    replication = pd.read_csv(study / "analysis" / "replication.csv").iloc[0]

    def where(name: str) -> Path:
        for candidate in (study / "runs" / name, study.parent / "sensor_sets_runs" / name, study.parent / name):
            if (candidate / "results.csv").is_file():
                return candidate
        raise FileNotFoundError(name)

    pairs = {
        "42 to 46": (runs["window_summary__paper"], runs["window_summary__common"]),
        "47 to 66": (replication.paper_run, replication.other_run),
    }
    print()
    print("| Seeds | Set | Replaced | Engine 25 (remaining life 125), before | After "
          "| Test RMSE, before | After | Test engines whose prediction moves "
          "| Change in mean squared error | Engine 25's part of it |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, (paper, usual) in pairs.items():
        for name, set_label, replaced_by in ((paper, "paper's", "`P15` held at 21.61"),
                                             (usual, "usual", "`NRc` at its average")):
            table = replaced(where(name), replaced_by.split("`")[1])
            print(f"| {label} | {set_label} | {replaced_by} | {table.engine_before.mean():.1f} "
                  f"({table.engine_before.min():.1f} to {table.engine_before.max():.1f}) "
                  f"| {table.engine_after.mean():.1f} ({table.engine_after.min():.1f} to {table.engine_after.max():.1f}) "
                  f"| {table.rmse_before.mean():.3f} | {table.rmse_after.mean():.3f} "
                  f"| {table.moved.min()} to {table.moved.max()} | {table.mse_change.mean():+.2f} "
                  f"| {table.mse_change_engine.mean():+.2f} |".replace("-", "−"), flush=True)

    run = read_run(where(runs["window_summary__paper"]))
    _, prepared = load_seed(run, 42)
    index = list(prepared.sensor_symbols).index("P15")
    train = summary_numbers(prepared.train.features)[:, index, :]
    test = summary_numbers(prepared.test.features)[:, index, :]
    at = int(np.flatnonzero(prepared.test.units == ENGINE)[0])
    print()
    print("P15's three numbers, rescaled, seed 42: engine 25 against the training windows")
    for column, name in enumerate(("last reading", "average", "change")):
        share_below = float((train[:, column] < test[at, column]).mean())
        rank = int((test[:, column] < test[at, column]).sum())
        print(f"  {name:12s} engine 25 {test[at, column]:+.3f}; training windows 1st to 99th percentile "
              f"{np.percentile(train[:, column], 1):+.3f} to {np.percentile(train[:, column], 99):+.3f}; "
              f"share of training windows below it {share_below:.4f}; test engines below it {rank} of 99")
    rescaled = prepared.test.features[at, index, :]
    print(f"  its 30 rescaled readings: {np.array2string(rescaled, precision=2, max_line_width=200)}")
    data = load_subset("FD001", data_dir=raw_data_dir())
    engine = data.test[data.test.unit == ENGINE].sort_values("cycle").tail(30)
    print(f"  its 30 raw readings (sensor_6), cycles {int(engine.cycle.min())} to {int(engine.cycle.max())}: "
          f"{engine.sensor_6.tolist()}")
    counts = data.train.sensor_6.value_counts()
    print(f"  P15's values over the training rows: {counts.to_dict()} of {len(data.train)}")
    flips = data.test.groupby("unit").sensor_6.apply(lambda s: int((s.tail(30) < 21.605).sum()))
    print(f"  test engines with a reading of 21.60 among their last 30: {(flips > 0).sum()} of {len(flips)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
