"""What each run's test error becomes when the one sensor the two sets do not share has its readings replaced.

Written after the replication's result had been traced to one reading of P15
(engine25.py), to see in which configurations P15's readings cost the paper
set's networks anything. For every configuration trained with both sets and
every seed 42 to 46, it loads the trained network and the data rebuilt as it
saw them, replaces one sensor's 30 rescaled readings in every test window, and
predicts again:

- P15, in the paper set's networks, is held at its usual reading, 21.61, the
  value of 98 % of the training rows, smoothed and rescaled. A window with no
  reading of 21.60 near it is left exactly as it was, so only the windows a
  flip reaches change.
- NRc, in the usual set's networks, is replaced by the training windows'
  average at each of the 30 positions (the baseline of the Shapley values,
  assumption A-20); NRc has no usual reading to hold it at. This shows how
  much the usual set's networks use NRc.

Prints the test RMSE of each, averaged over the seeds, and the paired
difference between the usual set's networks and the paper set's with P15 held,
in the direction of the comparison of the sets (usual minus paper's). No bar:
these were not planned.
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
from scipy import stats
from thesis_gnn_rul_xai.training.run import predict
from thesis_gnn_rul_xai.training.stored import load_seed, read_run

from make_f26_tables import LABELS, ORDER, p_value

SEEDS = (42, 43, 44, 45, 46)
HOW = {"P15": "usual", "NRc": "average"}


def replaced_features(prepared, sensor: str) -> np.ndarray:
    """The test windows with one sensor's 30 readings replaced, as HOW says for that sensor."""
    index = list(prepared.sensor_symbols).index(sensor)
    train = prepared.train.features[:, index, :]
    features = prepared.test.features.copy()
    if HOW[sensor] == "usual":
        values, counts = np.unique(train.round(6), return_counts=True)
        features[:, index, :] = values[counts.argmax()]
    else:
        features[:, index, :] = train.mean(axis=0)
    return features


def errors(run_path: Path, sensor: str) -> pd.DataFrame:
    """Per seed: test RMSE as stored and with the sensor's readings replaced."""
    run = read_run(run_path)
    rows = []
    for seed in SEEDS:
        model, prepared = load_seed(run, seed)
        test = prepared.test
        truth = np.minimum(test.targets.astype(float), 125.0)
        before = predict(model, test)
        after = predict(model, replace(test, features=replaced_features(prepared, sensor)))
        stored = pd.read_csv(run.path / f"seed_{seed}" / "test_predictions.csv").set_index("unit")["predicted"]
        assert np.allclose(before, stored.loc[test.units].to_numpy(), atol=1e-3), (run.name, seed)
        rows.append({"seed": seed, "before": float(np.sqrt(((before - truth) ** 2).mean())),
                     "after": float(np.sqrt(((after - truth) ** 2).mean())),
                     "windows_changed": int((np.abs(after - before) > 1e-3).sum())})
    return pd.DataFrame(rows).set_index("seed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--code", type=Path, help="a copy of the project to import the package from")
    parser.add_argument("--variants", nargs="*", default=ORDER)
    arguments = parser.parse_args()
    study = arguments.study
    torch.set_num_threads(2)
    print(f"code: {Path(thesis_gnn_rul_xai.__file__).parents[2]}")
    runs = json.loads((study / "analysis" / "runs.json").read_text(encoding="utf-8"))

    def where(name: str) -> Path:
        for candidate in (study / "runs" / name, study.parent / "sensor_sets_runs" / name, study.parent / name):
            if (candidate / "results.csv").is_file():
                return candidate
        raise FileNotFoundError(name)

    print()
    print("| Configuration | Paper's set | `P15` held at 21.61 | Held minus as trained | Test engines it moves "
          "| Usual set | `NRc` at its average | Usual set minus held | Seeds the usual set is lower | p |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for variant in arguments.variants:
        if f"{variant}__paper" not in runs or f"{variant}__common" not in runs:
            continue
        paper = errors(where(runs[f"{variant}__paper"]), "P15")
        usual = errors(where(runs[f"{variant}__common"]), "NRc")
        difference = usual["before"] - paper["after"]
        p = stats.ttest_rel(usual["before"], paper["after"]).pvalue
        moved = f"{paper.windows_changed.min()} to {paper.windows_changed.max()}"
        cells = (f"| {paper.before.mean():.3f} | {paper.after.mean():.3f} "
                 f"| {(paper.after - paper.before).mean():+.3f} | {moved} "
                 f"| {usual.before.mean():.3f} | {usual.after.mean():.3f} | {difference.mean():+.3f} "
                 f"| {(difference < 0).sum()} of {len(difference)} | {p_value(p)} |").replace("-", "−")
        print(f"| {LABELS[variant]} {cells}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
