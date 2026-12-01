"""Which test engines carry the window summary's difference between the sets, on the first five seeds and on the replication's twenty.

The mean squared error over the 100 test engines, averaged over a run's seeds,
splits exactly into one term per engine: that engine's squared error averaged
over the seeds, divided by 100. For each seed range (42 to 46, the study's
runs; 47 to 66, the replication's) this prints the usual set's terms minus the
paper set's: how many engines are lower with the usual set, what share of the
net difference the five engines that gain most carry, those engines and the
five that lose most with their remaining life and mean predictions; then how
alike the two seed ranges' per-engine differences are (Spearman's rank
correlation over the 100 engines).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyse_study import locate, predictions


def per_engine(study: Path, paper: str, usual: str, seeds: list[int]) -> pd.DataFrame:
    """One row per engine: remaining life, mean predictions and the squared-error term of each set."""
    truth, first = predictions(locate(study, paper), seeds)
    _, second = predictions(locate(study, usual), seeds)
    units = np.sort(pd.read_csv(locate(study, paper) / f"seed_{seeds[0]}" / "test_predictions.csv")["unit"].to_numpy())
    table = pd.DataFrame({
        "unit": units,
        "rul": truth,
        "paper_predicted": first.mean(axis=0),
        "usual_predicted": second.mean(axis=0),
        "paper_term": ((first - truth) ** 2).mean(axis=0) / len(truth),
        "usual_term": ((second - truth) ** 2).mean(axis=0) / len(truth),
    })
    table["difference"] = table.usual_term - table.paper_term
    return table


def report(name: str, table: pd.DataFrame) -> None:
    """The summary lines and the engines at both ends, as Markdown."""
    net = table.difference.sum()
    order = table.sort_values("difference")
    gains = order.head(5)
    print(f"### {name}")
    print()
    print(f"- mean squared error, averaged over seeds: paper's set {table.paper_term.sum():.2f}, "
          f"usual set {table.usual_term.sum():.2f}, difference {net:+.2f}")
    print(f"- engines lower with the usual set: {(table.difference < 0).sum()} of {len(table)}")
    print(f"- the five that gain most carry {gains.difference.sum():+.2f}, "
          f"{gains.difference.sum() / net:.2f} of the net difference; the other 95 carry "
          f"{net - gains.difference.sum():+.2f}")
    print()
    print("| Engine | Remaining life | Mean prediction, paper's set | Mean prediction, usual set | Term, usual minus paper |")
    print("|---|---|---|---|---|")
    for _, row in pd.concat([gains, order.tail(5)]).iterrows():
        print(f"| {int(row.unit)} | {row.rul:.0f} | {row.paper_predicted:.1f} | {row.usual_predicted:.1f} "
              f"| {row.difference:+.3f} |")
    print()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    arguments = parser.parse_args()
    study = arguments.study
    runs = json.loads((study / "analysis" / "runs.json").read_text(encoding="utf-8"))
    replication = pd.read_csv(study / "analysis" / "replication.csv").iloc[0]
    first = per_engine(study, runs["window_summary__paper"], runs["window_summary__common"], list(range(42, 47)))
    second = per_engine(study, replication.paper_run, replication.other_run,
                        list(range(int(replication.first_seed), int(replication.last_seed) + 1)))
    report("Seeds 42 to 46", first)
    report(f"Seeds {int(replication.first_seed)} to {int(replication.last_seed)}", second)
    assert (first.unit.to_numpy() == second.unit.to_numpy()).all()
    rho = stats.spearmanr(first.difference, second.difference)
    print(f"Per-engine differences, seeds 42 to 46 against the replication's: Spearman {rho.statistic:.3f} "
          f"(p {rho.pvalue:.2g}); five that gain most in both: "
          f"{sorted(set(first.nsmallest(5, 'difference').unit) & set(second.nsmallest(5, 'difference').unit))}")
    print()
    engine = int(first.loc[first.difference.idxmin(), "unit"])
    print(f"### Engine {engine} in every configuration, seeds 42 to 46: mean prediction, the lowest and highest seed in brackets")
    print()
    print("| Configuration | Paper's set | Usual set |")
    print("|---|---|---|")
    variants = sorted({key.split("__")[0] for key in runs if key.endswith("__paper")} &
                      {key.split("__")[0] for key in runs if key.endswith("__common")})
    for variant in variants:
        cells = []
        for sensor_set in ("paper", "common"):
            run = locate(study, runs[f"{variant}__{sensor_set}"])
            values = pd.Series([pd.read_csv(run / f"seed_{seed}" / "test_predictions.csv").set_index("unit")
                                .loc[engine, "predicted"] for seed in range(42, 47)])
            cells.append(f"{values.mean():.1f} ({values.min():.1f} to {values.max():.1f})")
        print(f"| {variant} | {cells[0]} | {cells[1]} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
