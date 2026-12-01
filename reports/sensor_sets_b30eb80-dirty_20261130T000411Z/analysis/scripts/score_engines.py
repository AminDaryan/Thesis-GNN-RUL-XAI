"""Which test engines carry the NASA score's differences between the two sets.

For each configuration whose NASA score differs between the sets by more than
200 (from analysis/set_effect.csv), the per-engine penalty of the score (the
package's own nasa_score, one engine at a time), averaged over the five seeds,
usual set minus paper's set. The score's difference is the sum of these over
the 100 engines. Prints, as a Markdown table, the two engines that add most,
what they add, what the other 98 add, and the errors of those two engines
(predicted minus true, positive is late) over the five seeds of each run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from thesis_gnn_rul_xai.evaluation.metrics import nasa_score

SEEDS = (42, 43, 44, 45, 46)
LABELS = {
    "complete": "Every pair of sensors joined",
    "correlation": "Graph drawn from correlations",
    "last_cycle_paper_procedure": "Last reading, the paper's procedure",
    "lstm_paper_procedure": "Recurrent stage, the paper's procedure",
}


def predictions(run: Path) -> pd.DataFrame:
    """Every seed's test predictions, one row per engine and seed."""
    return pd.concat(pd.read_csv(run / f"seed_{seed}" / "test_predictions.csv").assign(seed=seed) for seed in SEEDS)


def spread(values: pd.Series) -> str:
    """The lowest and highest of a few numbers, with a real minus sign."""
    return f"{values.min():.1f} to {values.max():.1f}".replace("-", "−")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=200.0)
    arguments = parser.parse_args()
    study = arguments.study
    runs = json.loads((study / "analysis" / "runs.json").read_text(encoding="utf-8"))
    effect = pd.read_csv(study / "analysis" / "set_effect.csv")
    score = effect[effect.measure == "score"].set_index("variant")["difference"]

    def folder(key: str) -> Path:
        for candidate in (study / "runs" / runs[key], study.parent / "sensor_sets_runs" / runs[key], study.parent / runs[key]):
            if candidate.is_dir():
                return candidate
        raise FileNotFoundError(runs[key])

    print("| Configuration | NASA score, usual minus paper | The two engines adding most (remaining life) "
          "| What they add | What the other 98 add | Their errors, usual set | Their errors, paper's set "
          "| Seeds with both later under the usual set |")
    print("|---|---|---|---|---|---|---|---|")
    for variant, difference in score.items():
        if abs(difference) <= arguments.threshold:
            continue
        penalty, error = {}, {}
        for name in ("paper", "common"):
            table = predictions(folder(f"{variant}__{name}"))
            table["penalty"] = [nasa_score([t], [p]) for t, p in zip(table.rul, table.predicted, strict=True)]
            table["error"] = table.predicted - table.rul
            penalty[name] = table.pivot(index="unit", columns="seed", values="penalty")
            error[name] = table.pivot(index="unit", columns="seed", values="error")
            label = table.groupby("unit").rul.first()
        contribution = penalty["common"].mean(axis=1) - penalty["paper"].mean(axis=1)
        # The prediction files keep five decimals, so the sum matches results.csv to about 1e-4.
        assert abs(contribution.sum() - difference) < 0.01, (variant, contribution.sum(), difference)
        top = contribution.sort_values(ascending=False).head(2)
        engines = " and ".join(f"{unit} ({label.loc[unit]:.0f})" for unit in top.index)
        adds = " and ".join(f"{value:+.1f}" for value in top) + f", {100 * top.sum() / difference:.0f} %"
        later = int((error["common"].loc[top.index] > error["paper"].loc[top.index]).all(axis=0).sum())
        print(f"| {LABELS.get(variant, variant)} | {difference:+.1f} | {engines} | {adds} "
              f"| {difference - top.sum():+.1f} | {spread(error['common'].loc[top.index].stack())} "
              f"| {spread(error['paper'].loc[top.index].stack())} | {later} of {error['common'].shape[1]} |"
              .replace("+-", "−").replace("| -", "| −"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
