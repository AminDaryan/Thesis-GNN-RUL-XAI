"""Per network: how far the walks' order beats random orders, with each set, and the paired difference between the sets.

Written after the walk measurement's table had been read, to see whether a
change in the area of the adding or removing curve follows the walks' order or
moves the random orders' curve as well. No bar: not planned.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy import stats

from analyse_explanations import newest


def trained(run: Path) -> pd.DataFrame:
    """The walk measurement of a run's five trained networks, one row per seed."""
    table = pd.read_csv(newest(run / "walks", "*") / "per_seed.csv")
    return table[table.network == "trained"].set_index("seed").sort_index()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    study = parser.parse_args().study
    runs = json.loads((study / "analysis" / "runs.json").read_text(encoding="utf-8"))

    def folder(key: str) -> Path | None:
        name = runs.get(key)
        for candidate in ((study / "runs" / name, study.parent / "sensor_sets_runs" / name, study.parent / name) if name else ()):
            if candidate.is_dir():
                return candidate
        return None

    print("| Network | Curve | Walks beat random by, paper's set | Usual set | Usual minus paper's | p "
          "| Random orders' area, paper's set | Usual set |")
    print("|---|---|---|---|---|---|---|---|")
    for variant in ("default", "complete", "correlation", "window_summary", "lstm", "lstm_paper_procedure"):
        paper, usual = folder(f"{variant}__paper"), folder(f"{variant}__common")
        if paper is None or usual is None or newest(paper / "walks", "*") is None or newest(usual / "walks", "*") is None:
            continue
        a, b = trained(paper), trained(usual)
        for curve, walks, random, sign in (("adding", "aufc_activation_GNN-LRP, walks", "aufc_activation_random", 1),
                                          ("removing", "aufc_pruning_GNN-LRP, walks", "aufc_pruning_random", -1)):
            gap_a, gap_b = sign * (a[walks] - a[random]), sign * (b[walks] - b[random])
            p = stats.ttest_rel(gap_b, gap_a.loc[gap_b.index]).pvalue
            print(f"| {variant} | {curve} | {gap_a.mean():.3f} | {gap_b.mean():.3f} | {(gap_b - gap_a).mean():+.3f} "
                  f"| {p:.2g} | {a[random].mean():.3f} | {b[random].mean():.3f} |".replace("-", "−"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
