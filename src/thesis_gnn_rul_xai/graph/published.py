"""Sensor graphs that other published turbofan studies draw from engine physics, rebuilt on this project's sensors.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

import numpy as np

from ..data.sensors import sensor_symbols

__all__ = [
    "REN_PRIOR_ROWS",
    "ZHOU_COUPLINGS",
    "ZHOU_SHAFT_SPEEDS",
    "build_ren_prior_adjacency",
    "build_zhou_adjacency",
]

# Zhou et al. (2027), Eq. (5): the four shaft-speed variables.
ZHOU_SHAFT_SPEEDS: tuple[str, ...] = ("Nc", "Nf", "NRc", "NRf")

# Zhou et al. (2027), Eqs. (6), (8), (13), (15) and (16): each variable's
# coupling set, with the operating inputs and shaft speeds left out (they are
# handled by the rule in build_zhou_adjacency) and with only the members that
# are among the fifteen sensors either of this project's sets can hold. The
# stations C-MAPSS does not record (P21, P24, T48, P50) and the inlet T2, which
# neither set keeps, drop out.
ZHOU_COUPLINGS: dict[str, tuple[str, ...]] = {
    "T30": ("T24", "P30"),
    "Ps30": ("P30",),
    "P15": ("BPR",),
    "phi": ("Ps30",),
    "htBleed": ("T30", "P30", "Ps30"),
    "W31": ("T30", "P30", "Ps30"),
    "W32": ("T30", "P30", "Ps30"),
}

# Ren et al. (2026), Fig. 2: the pairs given the enhancement coefficient (dark
# cells) are 1, the pairs given the attenuation coefficient (light cells) 0,
# for the fifteen sensors either of this project's sets can hold. Read cell by
# cell from the figure rendered at scale 8; Fig. 3(b), the same matrix for
# FD001's fourteen, agrees in every cell. docs/assumptions/A-45.md says how.
_REN_ORDER = ("T24", "T30", "T50", "P15", "P30", "Nf", "Nc", "Ps30",
              "phi", "NRf", "NRc", "BPR", "htBleed", "W31", "W32")
REN_PRIOR_ROWS: dict[str, tuple[int, ...]] = {
    #           T24 T30 T50 P15 P30  Nf  Nc Ps30 phi NRf NRc BPR htB W31 W32
    "T24":     (0,  1,  0,  0,  0,  1,  1,  0,  1,  1,  1,  0,  1,  0,  0),
    "T30":     (1,  0,  1,  0,  0,  1,  1,  0,  1,  1,  1,  0,  1,  0,  0),
    "T50":     (0,  1,  0,  0,  0,  1,  1,  0,  1,  1,  1,  0,  0,  1,  1),
    "P15":     (0,  0,  0,  0,  0,  1,  1,  0,  1,  1,  1,  1,  0,  0,  0),
    "P30":     (0,  0,  0,  0,  0,  1,  1,  0,  1,  1,  1,  1,  0,  1,  1),
    "Nf":      (1,  1,  1,  1,  1,  0,  0,  1,  1,  1,  0,  1,  1,  1,  1),
    "Nc":      (1,  1,  1,  1,  1,  0,  0,  1,  1,  0,  1,  1,  1,  1,  1),
    "Ps30":    (0,  0,  0,  0,  0,  1,  1,  0,  1,  1,  1,  1,  0,  0,  0),
    "phi":     (1,  1,  1,  1,  1,  1,  1,  1,  0,  1,  1,  1,  1,  1,  1),
    "NRf":     (1,  1,  1,  1,  1,  1,  0,  1,  1,  0,  0,  1,  1,  1,  1),
    "NRc":     (1,  1,  1,  1,  1,  0,  1,  1,  1,  0,  0,  1,  1,  1,  1),
    "BPR":     (0,  0,  0,  1,  1,  1,  1,  1,  1,  1,  1,  0,  0,  0,  0),
    "htBleed": (1,  1,  0,  0,  0,  1,  1,  0,  1,  1,  1,  0,  0,  0,  0),
    "W31":     (0,  0,  1,  0,  1,  1,  1,  0,  1,  1,  1,  0,  0,  0,  0),
    "W32":     (0,  0,  1,  0,  1,  1,  1,  0,  1,  1,  1,  0,  0,  0,  0),
}


def build_zhou_adjacency(sensor_set: str = "paper") -> tuple[np.ndarray, tuple[str, ...]]:
    """Join the sensors of one set by the coupling rules of Zhou et al. (2027), Table 2 and Eqs. (2) to (16)."""
    symbols = sensor_symbols(sensor_set)
    position = {symbol: i for i, symbol in enumerate(symbols)}
    matrix = np.zeros((len(symbols), len(symbols)), dtype=np.float32)
    for i, first in enumerate(symbols):
        for second in symbols[i + 1:]:
            # ASSUMPTION A-45: a shaft speed is joined to every other sensor,
            # other shaft speeds included. Eq. (5)'s text joins the speeds "to
            # the remaining thermodynamic and mechanical response variables";
            # the speeds are read as mechanical responses, so Nc and Nf are
            # joined although no equation lists either in the other's set.
            joined = first in ZHOU_SHAFT_SPEEDS or second in ZHOU_SHAFT_SPEEDS
            # Eq. (2): joined when either variable is in the other's coupling set.
            joined = joined or second in ZHOU_COUPLINGS.get(first, ())
            joined = joined or first in ZHOU_COUPLINGS.get(second, ())
            if joined:
                matrix[position[first], position[second]] = 1.0
                matrix[position[second], position[first]] = 1.0
    return matrix, symbols


def build_ren_prior_adjacency(sensor_set: str = "paper") -> tuple[np.ndarray, tuple[str, ...]]:
    """Join the sensor pairs Ren et al. (2026, Fig. 2) mark as physically coupled, for one set."""
    symbols = sensor_symbols(sensor_set)
    # ASSUMPTION A-45: the pairs Ren et al. weight up are used as the graph's
    # connections. Ren et al. never use them that way: their connections come
    # from correlations in each window, and the prior only multiplies those by
    # 1.4 or 0.9.
    order = [_REN_ORDER.index(symbol) for symbol in symbols]
    full = np.array([REN_PRIOR_ROWS[symbol] for symbol in _REN_ORDER], dtype=np.float32)
    return full[np.ix_(order, order)], symbols
