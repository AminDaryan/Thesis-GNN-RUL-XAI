"""Sensor graphs that other published turbofan studies draw from engine physics, rebuilt on this project's sensors.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

import numpy as np

from ..data.sensors import sensor_symbols

__all__ = [
    "REN_PRIOR_ROWS",
    "ZHOU_COUPLINGS",
    "ZHOU_OPERATING_INPUTS",
    "ZHOU_PROCESSES",
    "ZHOU_SHAFT_SPEEDS",
    "build_ren_prior_adjacency",
    "build_zhou_adjacency",
    "zhou_process",
]

# Zhou et al. (2027), Table 2 (page 7): the five physical processes their rules
# join variables by, in the table's order.
ZHOU_PROCESSES: tuple[str, ...] = (
    "operating_condition",
    "mechanical_transmission",
    "temperature_evolution",
    "pressure_evolution",
    "bleed_air",
)

# Zhou et al. (2027), Eq. (3): the operating inputs. Its text keeps them apart
# from one another; Eq. (4) puts all of them in the coupling set of every other
# variable.
ZHOU_OPERATING_INPUTS: tuple[str, ...] = ("alt", "XM", "TRA", "Wf", "T2", "P2")

# Zhou et al. (2027), Eq. (5): the four shaft-speed variables.
ZHOU_SHAFT_SPEEDS: tuple[str, ...] = ("Nc", "Nf", "NRc", "NRf")

# Zhou et al. (2027), Eqs. (6), (8), (10), (13), (15) and (16): each variable's
# coupling set, in full, with the operating inputs and shaft speeds left out
# (the rules in build_zhou_adjacency handle them). Only the members among a
# run's sensors are used, so a C-MAPSS set never meets the stations it does not
# record (P21, P24, T40, T48, P40, P50) and N-CMAPSS never meets the ones it
# does not measure (P30, T40, BPR, phi, htBleed, W31, W32, NRc, NRf). T2, which
# Eq. (10) adds for the corrected speeds, is an operating input already.
ZHOU_COUPLINGS: dict[str, tuple[str, ...]] = {
    "T24": ("P21", "P24"),
    "T30": ("T24", "P24", "P30"),
    "T40": ("T30", "P30", "P40"),
    "T48": ("T40", "P40"),
    "T50": ("T48", "P50"),
    "P24": ("P21",),
    "P30": ("P24",),
    "Ps30": ("P30",),
    "P40": ("P30",),
    "P50": ("P40",),
    "P15": ("BPR",),
    "phi": ("Ps30",),
    "htBleed": ("T30", "P30", "Ps30"),
    "W31": ("T30", "P30", "Ps30"),
    "W32": ("T30", "P30", "Ps30"),
}

# The process each coupling set above is written under in Zhou et al. (2027,
# pages 5 and 6): Eq. (8), phi's, in "(2) mechanical-transmission couplings",
# which Table 2 sums up as "BPR and phi are connected according to their
# definitions"; Eq. (13) in "(3) temperature-evolution"; Eq. (15), P15's
# included, in "(4) pressure-evolution"; Eq. (16) in "(5) bleed-air".
_ZHOU_SET_PROCESS: dict[str, str] = {
    "T24": "temperature_evolution",
    "T30": "temperature_evolution",
    "T40": "temperature_evolution",
    "T48": "temperature_evolution",
    "T50": "temperature_evolution",
    "P24": "pressure_evolution",
    "P30": "pressure_evolution",
    "Ps30": "pressure_evolution",
    "P40": "pressure_evolution",
    "P50": "pressure_evolution",
    "P15": "pressure_evolution",
    "phi": "mechanical_transmission",
    "htBleed": "bleed_air",
    "W31": "bleed_air",
    "W32": "bleed_air",
}

# This project's name for a variable Zhou et al. (2027) name otherwise: the
# Mach number is "Mach" in N-CMAPSS's files (Arias Chao et al., 2021, Table 4)
# and "XM" in Zhou et al.'s Eq. (3).
_ZHOU_NAME: dict[str, str] = {"Mach": "XM"}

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


def zhou_process(first: str, second: str) -> str | None:
    """The process of Zhou et al. (2027, Table 2) whose rule joins two variables, or None when none does."""
    first, second = _ZHOU_NAME.get(first, first), _ZHOU_NAME.get(second, second)
    if first == second:
        raise ValueError(f"a variable is not joined to itself by any rule, got {first!r} twice.")
    inputs = (first in ZHOU_OPERATING_INPUTS) + (second in ZHOU_OPERATING_INPUTS)
    # ASSUMPTION A-50: on N-CMAPSS, an operating input of Eq. (3) is joined to
    # every node that is not one, and two operating inputs are never joined
    # (Eqs. 3 and 4). Wf and P2 are measured sensors in N-CMAPSS but operating
    # inputs in Eq. (3), so they follow this rule. No C-MAPSS sensor set holds
    # an operating input. Written up in docs/assumptions/A-50.md.
    if inputs == 2:
        return None
    # ASSUMPTION A-51: a pair joined by an operating input is an
    # operating-condition pair, although Eqs. (13), (15) and (16) list the
    # operating inputs in every coupling set as well: those sets restate rule
    # (1) of Eq. (4), and Table 2 puts the inputs' connections under the
    # operating condition alone. Written up in docs/assumptions/A-51.md.
    if inputs == 1:
        return "operating_condition"
    # ASSUMPTION A-45: a shaft speed is joined to every other sensor, other
    # shaft speeds included. Eq. (5)'s text joins the speeds "to the remaining
    # thermodynamic and mechanical response variables"; the speeds are read as
    # mechanical responses, so Nc and Nf are joined although no equation lists
    # either in the other's set. Such a pair is a mechanical-transmission pair,
    # the process Eq. (5) is written under (A-51, as above for the inputs).
    if first in ZHOU_SHAFT_SPEEDS or second in ZHOU_SHAFT_SPEEDS:
        return "mechanical_transmission"
    # Eq. (2): joined when either variable is in the other's coupling set, by
    # the process that set is written under.
    processes = {_ZHOU_SET_PROCESS[owner]
                 for owner, member in ((first, second), (second, first))
                 if member in ZHOU_COUPLINGS.get(owner, ())}
    if len(processes) > 1:
        raise AssertionError(f"{first}-{second} is in coupling sets of two processes, {sorted(processes)}.")
    return processes.pop() if processes else None


def build_zhou_adjacency(sensor_set: str = "paper") -> tuple[np.ndarray, tuple[str, ...]]:
    """Join the sensors of one set by the coupling rules of Zhou et al. (2027), Table 2 and Eqs. (2) to (16)."""
    symbols = sensor_symbols(sensor_set)
    matrix = np.zeros((len(symbols), len(symbols)), dtype=np.float32)
    for i, first in enumerate(symbols):
        for j in range(i + 1, len(symbols)):
            if zhou_process(first, symbols[j]) is not None:
                matrix[i, j] = matrix[j, i] = 1.0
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


# Checked when the module is imported: every coupling set is written under one
# of Table 2's processes, so no connection of the rules goes without one.
assert set(_ZHOU_SET_PROCESS) == set(ZHOU_COUPLINGS), "Every coupling set needs its process."
assert set(_ZHOU_SET_PROCESS.values()) <= set(ZHOU_PROCESSES), "A process must be one of Table 2's five."
