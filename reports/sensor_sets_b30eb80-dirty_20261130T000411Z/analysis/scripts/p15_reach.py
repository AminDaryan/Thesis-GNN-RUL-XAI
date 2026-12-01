"""How many test windows holding P15 at its usual reading changes, and how far before a window a reading of 21.60 still reaches into it.

Written while checking a sentence of the replication's write-up: 22 test
engines have a 21.60 among their last 30 readings, but about 30 predictions
move when P15 is held. Loads seed 42 of the window summary's paper-set run
with the data rebuilt as it saw them, counts the test windows whose 30
rescaled P15 readings are not all the usual value, and for each such window
finds the last raw reading of 21.60 at or before the window's last cycle.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if "--code" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--code") + 1]) / "src"))

import numpy as np
from thesis_gnn_rul_xai.data.loading import load_subset
from thesis_gnn_rul_xai.training.stored import load_seed, read_run
from thesis_gnn_rul_xai.utils.paths import raw_data_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--code", type=Path)
    study = parser.parse_args().study
    runs = json.loads((study / "analysis" / "runs.json").read_text(encoding="utf-8"))
    name = runs["window_summary__paper"]
    path = next(c for c in (study / "runs" / name, study.parent / "sensor_sets_runs" / name, study.parent / name) if c.is_dir())
    _, prepared = load_seed(read_run(path), 42)
    index = list(prepared.sensor_symbols).index("P15")
    train = prepared.train.features[:, index, :]
    values, counts = np.unique(train.round(6), return_counts=True)
    usual = values[counts.argmax()]
    test = prepared.test.features[:, index, :]
    touched = np.abs(test - usual).max(axis=1) > 1e-6
    data = load_subset("FD001", data_dir=raw_data_dir())
    print(f"usual rescaled value {usual:+.4f}; test windows whose P15 readings are not all of it: {int(touched.sum())} of {len(test)}")
    distances = []
    for unit, hit in zip(prepared.test.units, touched):
        engine = data.test[data.test.unit == unit].sort_values("cycle")
        low = np.flatnonzero(engine.sensor_6.to_numpy() < 21.605)
        last = len(engine) - 1
        before = (last - low) if len(low) else np.array([])
        nearest = int(before.min()) if len(before) else None
        if hit:
            distances.append(nearest)
    distances = np.array(distances)
    print(f"of those, a 21.60 within the last 30 readings: {(distances < 30).sum()}; "
          f"further back: {(distances >= 30).sum()}, at {sorted(int(d) - 29 for d in distances[distances >= 30])} "
          f"cycles before the window's first")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
