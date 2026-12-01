"""How late each run predicts on average: the mean of predicted minus true remaining life over the 100 test engines.

For every configuration with both sets in analysis/runs.json, the mean signed
error per seed (positive is late), its mean over seeds for each set, the
usual set minus the paper's paired by seed, and how many engines are predicted
late, averaged over seeds. Prints a Markdown table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = (42, 43, 44, 45, 46)


def signed(run: Path) -> pd.DataFrame:
    """Per seed: the mean of predicted minus true over the test engines, and how many are late."""
    rows = {}
    for seed in SEEDS:
        table = pd.read_csv(run / f"seed_{seed}" / "test_predictions.csv")
        error = table.predicted - table.rul
        rows[seed] = {"bias": float(error.mean()), "late": int((error > 0).sum())}
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    arguments = parser.parse_args()
    study = arguments.study
    runs = json.loads((study / "analysis" / "runs.json").read_text(encoding="utf-8"))

    def folder(key: str) -> Path:
        for candidate in (study / "runs" / runs[key], study.parent / "sensor_sets_runs" / runs[key], study.parent / runs[key]):
            if candidate.is_dir():
                return candidate
        raise FileNotFoundError(runs[key])

    print("| Configuration | Mean error, paper's set | Mean error, usual set | Usual minus paper | p "
          "| Engines late, paper's set | Engines late, usual set |")
    print("|---|---|---|---|---|---|---|")
    variants = sorted({key.split("__")[0] for key in runs})
    for variant in variants:
        if f"{variant}__paper" not in runs or f"{variant}__common" not in runs:
            continue
        paper, usual = signed(folder(f"{variant}__paper")), signed(folder(f"{variant}__common"))
        d = usual.bias - paper.bias
        p = float(stats.ttest_rel(usual.bias, paper.bias).pvalue)
        print((f"| {variant} | {paper.bias.mean():+.2f} ± {paper.bias.std(ddof=1):.2f} "
               f"| {usual.bias.mean():+.2f} ± {usual.bias.std(ddof=1):.2f} | {d.mean():+.2f} | {p:.2g} "
               f"| {paper.late.mean():.1f} | {usual.late.mean():.1f} |").replace("-", "−"))
    return 0 if np.isfinite(0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
