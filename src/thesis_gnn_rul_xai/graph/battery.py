"""The two graphs of a battery cell: its three losses joined by the plating equations, and its 14 voltage windows in a chain.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

import numpy as np

from ..data.sensors import BATTERY_LOSS_SYMBOLS, BATTERY_SENSOR_SYMBOLS

__all__ = ["PLATING_LINKS", "build_plating_adjacency", "build_voltage_adjacency"]

# ASSUMPTION A-60: what each connection stands for in Equations A2 and A3 of
# Dubarry & Beck (2021). Lithium and the positive electrode share no term of
# their own there, so they are not joined. Written up in docs/assumptions/A-60.md.
PLATING_LINKS: dict[tuple[str, str], str] = {
    ("LLI", "LAMNE"): "lithium plates onto a shrunken negative electrode and is lost; "
                      "lithium already lost leaves room there and delays it",
    ("LAMPE", "LAMNE"): "the positive electrode's loss moves the point at which plating starts",
}


def build_plating_adjacency() -> tuple[np.ndarray, tuple[str, ...]]:
    """Join the negative electrode's loss to the other two, the pairs the plating equations tie, and name each row."""
    matrix = np.zeros((len(BATTERY_LOSS_SYMBOLS),) * 2, dtype=np.float32)
    for pair in PLATING_LINKS:
        i, j = (BATTERY_LOSS_SYMBOLS.index(symbol) for symbol in pair)
        matrix[i, j] = matrix[j, i] = 1.0
    return matrix, BATTERY_LOSS_SYMBOLS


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
