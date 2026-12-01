"""How much the group totals the last-reading network's graph layers receive say about the label, for both sets.

With the last-reading stage, a group of sensors with identical rows in the
rescaled graph reaches the graph layers only as the sum of its members'
rescaled readings (finding F-18). This prints, for seed 42's training windows
of each set, each group total's Pearson correlation with the capped label, and
the share of the label's variance its 20 equal-count bins' means explain (a
correlation ratio: any function of the total alone, not only a straight line).
It needs the FD001 files and no trained network.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from thesis_gnn_rul_xai.config import load_config
from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
from thesis_gnn_rul_xai.utils.paths import project_root, raw_data_dir

ROOT = project_root()
GROUPS = {
    "paper": {"fan": ["P15", "Nf", "NRf", "BPR"], "core": ["Nc", "W31"]},
    "common": {"fan": ["Nf", "NRf", "BPR"], "core": ["NRc", "Nc", "W31"]},
}


def binned_share(total: np.ndarray, label: np.ndarray, bins: int = 20) -> float:
    """1 minus the label's spread within bins of the total over its spread overall."""
    groups = pd.qcut(total, bins, labels=False, duplicates="drop")
    means = pd.Series(label).groupby(groups).transform("mean").to_numpy()
    return float(1 - ((label - means) ** 2).sum() / ((label - label.mean()) ** 2).sum())


def main() -> int:
    base = load_config(ROOT / "config" / "fd001.yaml")
    for sensor_set, groups in GROUPS.items():
        prepared = run_preprocessing(replace(base, sensor_set=sensor_set), data_dir=raw_data_dir())
        symbols = list(prepared.sensor_symbols)
        # features: [windows, 14 sensors, 30 cycles]; the last cycle is the most recent reading.
        latest = prepared.train.features[:, :, -1]
        label = prepared.train.targets.astype(float)
        print(f"{sensor_set}: {latest.shape[0]} training windows, seed {prepared.config.seed}'s split")
        for name, members in groups.items():
            total = latest[:, [symbols.index(s) for s in members]].sum(axis=1)
            r = float(np.corrcoef(total, label)[0, 1])
            print(f"  {name} {'+'.join(members):<16} Pearson {r:+.4f}  r squared {r * r:.4f}  "
                  f"20 bins {binned_share(total, label):.4f}")
        for sensor in ("P15", "NRc", "Nc", "W31"):
            if sensor in symbols:
                reading = latest[:, symbols.index(sensor)]
                print(f"  {sensor:<4} alone          Pearson {np.corrcoef(reading, label)[0, 1]:+.4f}  "
                      f"20 bins {binned_share(reading, label):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
