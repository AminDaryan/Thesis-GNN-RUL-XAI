"""The graph of a battery cell's 14 voltage windows: each window joined to the next one up and the next one down.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

import numpy as np

from ..data.sensors import BATTERY_SENSOR_SYMBOLS

__all__ = ["build_voltage_adjacency"]


def build_voltage_adjacency() -> tuple[np.ndarray, tuple[str, ...]]:
    """Join neighbouring voltage windows, 13 connections in one chain, and name each row."""
    # ASSUMPTION A-56: a window's charge is what lies on the charge curve between
    # two voltages, so when ageing shifts the curve, charge leaves one window
    # only across a boundary it shares with a neighbour. The graph joins exactly
    # those pairs. It says nothing about which loss moves which window, which is
    # what the explanations are checked against. Written up in
    # docs/assumptions/A-56.md.
    n = len(BATTERY_SENSOR_SYMBOLS)
    matrix = np.zeros((n, n), dtype=np.float32)
    for i in range(n - 1):
        matrix[i, i + 1] = matrix[i + 1, i] = 1.0
    return matrix, BATTERY_SENSOR_SYMBOLS
