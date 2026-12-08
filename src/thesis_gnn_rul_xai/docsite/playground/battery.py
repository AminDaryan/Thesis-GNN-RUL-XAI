"""The battery cells' answer key, set beside an explanation: each cell's curve, its true losses and what ended its life."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np


@lru_cache(maxsize=1)
def _cells(subset: str) -> Any:
    """The battery tables, read once."""
    from ...data.battery import load_battery_subset
    from ...utils.paths import raw_data_dir

    return load_battery_subset(subset, data_dir=raw_data_dir())


def cell_truth(subset: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """What the simulation did to each explained cell, or None while the battery tables are missing."""
    import pandas as pd

    from ...data.battery import CAUSES, LOSSES, cause_fingerprints
    from ...data.sensors import BATTERY_WINDOWS, CYCLE_COL, UNIT_COL

    try:
        data = _cells(subset)
    except FileNotFoundError:
        return None
    both = pd.concat([data.train, data.test], ignore_index=True)
    place = {(int(u), int(c)): i for i, (u, c) in enumerate(zip(both[UNIT_COL], both[CYCLE_COL], strict=True))}
    cells = data.cells.set_index(UNIT_COL)
    symbols = [w.symbol for w in BATTERY_WINDOWS]
    expected = cause_fingerprints(data)
    found: list[dict[str, Any] | None] = []
    for row in rows:
        at = place.get((int(row["unit"]), int(row["end_cycle"])))
        found.append(None if at is None else {
            # In hundredths of a percent of the fresh capacity, to keep the answer small.
            "curve": np.round(data.curves[at] / 5).astype(int).tolist(),
            "losses": [round(float(v), 2) for v in data.losses.loc[at, [*LOSSES, "capacity_loss"]]],
            "shifts": np.round(data.shifts[at].astype(float), 3).tolist(),
        })
    units = sorted({int(row["unit"]) for row in rows})
    return {
        "ranges": [{"symbol": w.symbol, "low": w.low, "high": w.high} for w in BATTERY_WINDOWS],
        "from": 2.75, "step": 0.01, "fresh": np.round(data.curves[0] / 5).astype(int).tolist(),
        "spread": dict(zip(symbols, data.train[symbols].to_numpy().std(axis=0).round(4).tolist(), strict=True)),
        "causes": list(CAUSES),
        "expected": {cause: {s: round(float(expected.loc[cause, s]), 3) for s in symbols} for cause in CAUSES},
        "cells": {str(u): {"split": str(cells.loc[u, "split"]), "life": float(cells.loc[u, "life"]),
                           "cause": str(cells.loc[u, "cause"]), "clear": bool(cells.loc[u, "clear"]),
                           "gains": [float(cells.loc[u, f"gain_{c}"]) for c in CAUSES]}
                  for u in units if u in cells.index},
        "rows": found,
    }
