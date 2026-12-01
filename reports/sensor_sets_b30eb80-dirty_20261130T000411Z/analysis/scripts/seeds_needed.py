"""How many seeds a paired test would need to find each configuration's set difference, if it were the true one.

For every configuration in analysis/set_effect.csv (test RMSE), takes the
observed mean difference (common minus paper) and the standard deviation of
the five per-seed differences as if they were the true values, and finds the
smallest number of seeds n at which a two-sided paired t-test at the given
level rejects with probability at least 0.8 (noncentral t). A planning figure,
not a reading of the result: both inputs are themselves estimates from five
seeds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def power(n: int, effect: float, level: float) -> float:
    """Chance that a two-sided paired t-test on n pairs rejects at this level, for a standardised effect."""
    df = n - 1
    critical = stats.t.ppf(1 - level / 2, df)
    shift = effect * np.sqrt(n)
    return float(stats.nct.sf(critical, df, shift) + stats.nct.cdf(-critical, df, shift))


def needed(effect: float, level: float, target: float = 0.8, cap: int = 100_000) -> int:
    """The smallest number of pairs giving at least the target power."""
    n = 2
    while n < cap and power(n, effect, level) < target:
        n = n + 1 if n < 200 else int(n * 1.02) + 1
    return n


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    arguments = parser.parse_args()
    effect = pd.read_csv(arguments.study / "analysis" / "set_effect.csv")
    rmse = effect[effect.measure == "rmse"]
    print("| variant | difference | sd of differences | d_z | power at 0.05 with 5 | seeds for 0.8 at 0.05 | seeds for 0.8 at 0.05/16 |")
    print("|---|---|---|---|---|---|---|")
    for row in rmse.itertuples():
        d_z = abs(row.difference) / row.difference_sd
        print(f"| {row.variant} | {row.difference:+.3f} | {row.difference_sd:.3f} | {d_z:.2f} "
              f"| {power(5, d_z, 0.05):.2f} | {needed(d_z, 0.05)} | {needed(d_z, 0.05 / 16)} |")
    # The two replications, judged together at 0.05 / 2: their own differences and spreads taken as true.
    print()
    print("| replication | seeds | difference | sd of differences | d_z | power at 0.05/2 with these seeds "
          "| seeds for 0.8 at 0.05 | seeds for 0.8 at 0.05/2 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, label in (("replication.csv", "window_summary"),
                        ("replication_lstm_paper_procedure.csv", "lstm_paper_procedure")):
        path = arguments.study / "analysis" / name
        if not path.exists():
            continue
        row = pd.read_csv(path).iloc[0]
        d_z = abs(row.difference) / row.difference_sd
        seeds = int(row.seeds)
        print(f"| {label} | {seeds} | {row.difference:+.3f} | {row.difference_sd:.3f} | {d_z:.2f} "
              f"| {power(seeds, d_z, 0.05 / 2):.2f} | {needed(d_z, 0.05)} | {needed(d_z, 0.05 / 2)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
