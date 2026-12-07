"""How far each N-CMAPSS sensor moves with the simulated wear, flight conditions held fixed: the answer key for the explanations.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..data.ncmapss import HEALTH_PARAMETERS
from ..data.sensors import NCMAPSS_FLIGHT_CONDITIONS, NCMAPSS_MEASUREMENTS

__all__ = [
    "CONDITIONS",
    "MEASURED",
    "moving_parameters",
    "sensor_response",
    "set_against_truth",
]

CONDITIONS: tuple[str, ...] = tuple(s.symbol for s in NCMAPSS_FLIGHT_CONDITIONS)
MEASURED: tuple[str, ...] = tuple(s.symbol for s in NCMAPSS_MEASUREMENTS)


def moving_parameters(health: pd.DataFrame) -> list[str]:
    """The health parameters that change at all in a sub-dataset, in the paper's order."""
    return [p for p in HEALTH_PARAMETERS if float(health[p].max() - health[p].min()) > 0.0]


def _conditions_design(flights: pd.DataFrame, degree: int) -> np.ndarray:
    """A constant, every product of the rescaled flight conditions up to degree, and one column per flight class but the first."""
    scaled = ((flights[list(CONDITIONS)] - flights[list(CONDITIONS)].mean())
              / flights[list(CONDITIONS)].std()).to_numpy()
    columns = [np.ones(len(flights))]
    for power in range(1, degree + 1):
        for combo in combinations_with_replacement(range(len(CONDITIONS)), power):
            columns.append(np.prod(scaled[:, list(combo)], axis=1))
    classes = sorted(flights["Fc"].unique())
    columns.extend((flights["Fc"] == c).to_numpy(float) for c in classes[1:])
    return np.column_stack(columns)


def sensor_response(
    flights: pd.DataFrame, health: pd.DataFrame, *, degree: int = 2
) -> pd.DataFrame:
    """One row per measured sensor: how far the wear moved it over the flights, in training spreads, and how cleanly."""
    joined = flights.merge(health, on=["unit", "cycle"], suffixes=("", "_health"))
    if len(joined) != len(flights):
        raise ValueError("every flight needs its row of health parameters, and only one.")
    moving = moving_parameters(joined)
    if not moving:
        raise ValueError("no health parameter changes in these flights, so there is no wear to measure.")
    # ASSUMPTION A-52: the flight conditions enter as every product of the four
    # up to degree 2, plus the flight class; the wear enters as a straight line
    # in each moving health parameter. The answer key is how far that wear
    # part moves the sensor across all flights, divided by the sensor's spread
    # over the training flights, which is the scale the network's rescaled
    # inputs have. Written up in docs/assumptions/A-52.md.
    base = _conditions_design(joined, degree)
    wear = joined[moving].to_numpy(float)
    design = np.column_stack([base, wear])
    training = (joined["split"] == "train").to_numpy() if "split" in joined else np.ones(len(joined), bool)
    rows = []
    for sensor in MEASURED:
        y = joined[sensor].to_numpy(float)
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        shift = wear @ beta[base.shape[1]:]
        with_wear = y - design @ beta
        without = y - base @ np.linalg.lstsq(base, y, rcond=None)[0]
        rows.append({
            "sensor": sensor,
            "wear_shift_sd": float((shift.max() - shift.min()) / y[training].std(ddof=1)),
            "wear_partial_r2": float(1.0 - (with_wear @ with_wear) / (without @ without)),
            **{f"per_0.01_{p}": float(0.01 * b) for p, b in zip(moving, beta[base.shape[1]:], strict=True)},
        })
    return pd.DataFrame(rows).sort_values("wear_shift_sd", ascending=False).reset_index(drop=True)


def set_against_truth(
    truth: pd.DataFrame, explanations: Mapping[str, Mapping[str, float]]
) -> pd.DataFrame:
    """Each explanation's per-sensor sizes beside the answer key, and how alike the two orders are over the 14 sensors."""
    table = truth.set_index("sensor")[["wear_shift_sd", "wear_partial_r2"]].copy()
    for name, values in explanations.items():
        table[name] = [abs(float(values[s])) for s in table.index]
    agreement = {
        name: float(spearmanr(table[name], table["wear_shift_sd"]).statistic) for name in explanations
    }
    table.attrs["spearman_with_wear_shift"] = agreement
    return table
