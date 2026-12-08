"""Sets the explanations of a battery run beside what the simulation really did to each cell.

Read README.md in this folder, under "The answer key on the battery cells".
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..data.battery import CAUSES, BatteryData
from ..data.sensors import BATTERY_SENSOR_SYMBOLS, CYCLE_COL, UNIT_COL
from ..data.windowing import WindowedDataset

__all__ = ["agreement", "border_crossings", "cause_effects", "last_windows", "named_causes", "window_shifts"]


def last_windows(dataset: WindowedDataset) -> np.ndarray:
    """Where each cell's last window is, one index per cell, in the order of the cells."""
    order = np.lexsort((dataset.end_cycles, dataset.units))
    units = dataset.units[order]
    return order[np.append(units[1:] != units[:-1], True)]


def window_shifts(
    data: BatteryData, units: np.ndarray, end_cycles: np.ndarray, length: int, spread: np.ndarray,
) -> np.ndarray:
    """How far each cause moved each voltage range at every check-up of some windows.

    In the rescaled units the network reads. Returns (windows, ranges, check-ups, causes).
    """
    rows = pd.concat([data.train, data.test], ignore_index=True)[[UNIT_COL, CYCLE_COL]]
    place = pd.Series(np.arange(len(rows)), index=pd.MultiIndex.from_frame(rows))
    last = place.loc[list(zip(units.tolist(), end_cycles.tolist(), strict=True))].to_numpy()
    back = last[:, None] - np.arange(length)[::-1][None, :]
    return (data.shifts[back] / spread[None, None, :, None]).transpose(0, 2, 1, 3)


def border_crossings(data: BatteryData) -> pd.DataFrame:
    """How much charge each cause moved across each border between two ranges: one row per cause.

    In percent of the fresh capacity, averaged as the expected ranking is:
    over the training cells one cause clearly ended, at their last check-up.
    """
    train = data.train
    last = (train.groupby(UNIT_COL)[CYCLE_COL].transform("max") == train[CYCLE_COL]).to_numpy()
    cells = data.cells.set_index(UNIT_COL).loc[train[UNIT_COL]]
    crossed = np.abs(np.cumsum(data.shifts[:len(train)], axis=1)[:, :-1])
    names = [f"{low}|{high}" for low, high in pairwise(BATTERY_SENSOR_SYMBOLS)]
    return pd.DataFrame({
        cause: crossed[last & cells["clear"].to_numpy() & (cells["cause"] == cause).to_numpy()][:, :, k].mean(axis=0)
        for k, cause in enumerate(CAUSES)}, index=names).T


def cause_effects(
    predict: Callable[[np.ndarray], np.ndarray], features: np.ndarray, shifts: np.ndarray,
) -> np.ndarray:
    """How many cycles the prediction gains when one cause's share of the charge shifts is taken back.

    No explanation method is involved: this asks the network itself.
    """
    before = predict(features)
    return np.stack([predict((features - shifts[..., cause]).astype(np.float32)) - before
                     for cause in range(shifts.shape[-1])], axis=1)


def agreement(values: np.ndarray, expected: pd.DataFrame) -> np.ndarray:
    """Spearman's rank correlation of each row's ranking of the 14 ranges with each cause's expected one."""
    def standard(table: np.ndarray) -> np.ndarray:
        ranks = rankdata(table, axis=1)
        ranks = ranks - ranks.mean(axis=1, keepdims=True)
        size = np.linalg.norm(ranks, axis=1, keepdims=True)
        return np.divide(ranks, size, out=np.zeros_like(ranks), where=size > 0)

    wanted = expected.loc[list(CAUSES), list(BATTERY_SENSOR_SYMBOLS)].to_numpy()
    return standard(np.abs(values)) @ standard(wanted).T


def named_causes(scores: np.ndarray, true: np.ndarray) -> Mapping[str, float]:
    """How often the highest of three scores belongs to the true cause: per cause, and their plain average."""
    named = np.array(CAUSES)[scores.argmax(axis=1)]
    right = {cause: float((named[true == cause] == cause).mean()) for cause in CAUSES}
    return {**right, "average": float(np.mean(list(right.values())))}
