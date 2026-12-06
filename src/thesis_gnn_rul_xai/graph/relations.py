"""A label for each of the paper's 41 sensor connections: which of its five construction steps joins the pair. Not in the paper.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..data.sensors import PAPER_SENSOR_SYMBOLS
from .adjacency import PHYSICS_ADJACENCY_ROWS, connections_of

__all__ = [
    "EDGE_LABELS",
    "NO_RELATION",
    "RELATIONS",
    "RELATION_TYPES",
    "SELF_RELATION",
    "edge_label_record",
    "relation_table",
    "rgcn_refusal",
]

# The five steps by which Wen et al. (2026, Section 2.3.1, p. 5) join two
# sensors, in the paper's order. A label's number is its place here plus one.
RELATIONS: tuple[str, ...] = (
    "same_station",
    "speed_correction",
    "thermodynamic_process",
    "combustion_control",
    "cooling",
)

# A sensor's tie to itself is a kind of its own, with weights of its own, as in
# Schlichtkrull et al. (2018, Section 2.1). Its number is 0.
SELF_RELATION: int = 0

# The number of a pair the graph does not join.
NO_RELATION: int = -1

# How many weight matrices a labelled graph layer holds: one per step, one for self.
RELATION_TYPES: int = len(RELATIONS) + 1

# ASSUMPTION A-46: every connection of Table 3 gets the one step that joins it.
# "paper" marks a pair the paper names as an example of that step; "A-46" marks
# a pair it does not name, labelled by this project for the reason given above
# its group. A pair named under two steps takes the earlier one. The paper
# labels no connection itself. Written up in docs/assumptions/A-46.md.
EDGE_LABELS: dict[tuple[str, str], tuple[str, str]] = {
    # 1. Same station. The paper's example: P30 and Ps30, both at the HPC outlet.
    ("P30", "Ps30"): ("same_station", "paper"),
    # T30 is measured at the HPC outlet as well (Table 2).
    ("T30", "P30"): ("same_station", "A-46"),
    ("T30", "Ps30"): ("same_station", "A-46"),
    # 2. Speed correction. The paper's example: NRf derived from Nf and the
    # inlet temperature.
    ("Nf", "NRf"): ("speed_correction", "paper"),
    # 3. Thermodynamic process. The paper's examples: the temperature chain
    # T24 -> T30 -> T50, and pressure connections between P15, Nf, NRf and BPR
    # (of whose six pairs Nf-NRf is named in step 2 first).
    ("T24", "T30"): ("thermodynamic_process", "paper"),
    ("T30", "T50"): ("thermodynamic_process", "paper"),
    ("P15", "Nf"): ("thermodynamic_process", "paper"),
    ("P15", "NRf"): ("thermodynamic_process", "paper"),
    ("P15", "BPR"): ("thermodynamic_process", "paper"),
    ("Nf", "BPR"): ("thermodynamic_process", "paper"),
    ("NRf", "BPR"): ("thermodynamic_process", "paper"),
    # T24 is read at the LPC outlet. The LPC turns on one shaft with the fan and
    # delivers its air to the HPC (Saxena et al., 2008, Figs. 1 and 2): a link
    # along the gas path between the fan's sensors and the HPC's.
    ("T24", "P15"): ("thermodynamic_process", "A-46"),
    ("T24", "P30"): ("thermodynamic_process", "A-46"),
    ("T24", "Nf"): ("thermodynamic_process", "A-46"),
    ("T24", "Ps30"): ("thermodynamic_process", "A-46"),
    ("T24", "NRf"): ("thermodynamic_process", "A-46"),
    ("T24", "BPR"): ("thermodynamic_process", "A-46"),
    # The core shaft, whose speed is Nc, turns the HPC and is turned by the HPT.
    ("T30", "Nc"): ("thermodynamic_process", "A-46"),
    ("T50", "Nc"): ("thermodynamic_process", "A-46"),
    ("P30", "Nc"): ("thermodynamic_process", "A-46"),
    ("Nc", "Ps30"): ("thermodynamic_process", "A-46"),
    # The bleed and the two coolant flows are taken from that compressor.
    ("Nc", "htBleed"): ("thermodynamic_process", "A-46"),
    ("Nc", "W31"): ("thermodynamic_process", "A-46"),
    ("Nc", "W32"): ("thermodynamic_process", "A-46"),
    # 4. Combustion and control. The paper's example: phi influences T30, P30
    # and Ps30 and subsequently affects htBleed, W31 and W32 (phi-W32 is not a
    # connection of Table 3, finding F-07).
    ("T30", "phi"): ("combustion_control", "paper"),
    ("P30", "phi"): ("combustion_control", "paper"),
    ("Ps30", "phi"): ("combustion_control", "paper"),
    ("phi", "htBleed"): ("combustion_control", "paper"),
    ("phi", "W31"): ("combustion_control", "paper"),
    # The fuel burnt drives the HPT, and with it the core shaft.
    ("Nc", "phi"): ("combustion_control", "A-46"),
    # The "subsequently affecting" link: from the three sensors phi influences
    # to the bleed and the HPT coolant flow.
    ("T30", "htBleed"): ("combustion_control", "A-46"),
    ("T30", "W31"): ("combustion_control", "A-46"),
    ("P30", "htBleed"): ("combustion_control", "A-46"),
    ("P30", "W31"): ("combustion_control", "A-46"),
    ("Ps30", "htBleed"): ("combustion_control", "A-46"),
    ("Ps30", "W31"): ("combustion_control", "A-46"),
    # 5. Cooling. The paper's example: W31, W32 and htBleed, which keep the
    # turbine section thermally managed.
    ("htBleed", "W31"): ("cooling", "paper"),
    ("htBleed", "W32"): ("cooling", "paper"),
    ("W31", "W32"): ("cooling", "paper"),
    # T50 is read in that turbine section, at the LPT outlet.
    ("T50", "W31"): ("cooling", "A-46"),
    ("T50", "W32"): ("cooling", "A-46"),
}


def relation_table(symbols: Sequence[str]) -> np.ndarray:
    """The label number of every sensor pair in the order given: 0 on the diagonal, -1 where the graph has no connection."""
    symbols = list(symbols)
    unknown = [symbol for symbol in symbols if symbol not in PAPER_SENSOR_SYMBOLS]
    if unknown:
        raise ValueError(
            f"the connection labels cover the 14 sensors of the paper's Table 3; {unknown} "
            "is not among them, so its connections have no label (assumption A-46)."
        )
    if len(set(symbols)) != len(symbols):
        raise ValueError(f"each sensor may appear once, got {symbols}.")
    position = {symbol: index for index, symbol in enumerate(symbols)}
    table = np.full((len(symbols), len(symbols)), NO_RELATION, dtype=np.int64)
    np.fill_diagonal(table, SELF_RELATION)
    for (a, b), (relation, _) in EDGE_LABELS.items():
        if a in position and b in position:
            number = RELATIONS.index(relation) + 1
            table[position[a], position[b]] = table[position[b], position[a]] = number
    return table


def edge_label_record(symbols: Sequence[str]) -> list[list[str]]:
    """Every labelled connection among these sensors by name, with its step and where the label comes from, as a run records it."""
    chosen = set(symbols)
    return [[a, b, relation, source]
            for (a, b), (relation, source) in EDGE_LABELS.items()
            if a in chosen and b in chosen]


def rgcn_refusal(graph: str | None, sensor_set: str | None = "paper") -> str:
    """Why the labelled graph layers cannot run on this graph or sensor set, or an empty string when they can."""
    if sensor_set == "ncmapss":
        return ("The graph layers with labelled connections (R-GCN, assumption A-46) need the paper's 14 "
                "C-MAPSS sensors: the labels belong to the 41 connections of its Table 3, and no source "
                "gives labelled connections between the N-CMAPSS inputs (assumption A-47).")
    if (sensor_set or "paper") != "paper":
        return ("The graph layers with labelled connections (R-GCN, assumption A-46) need the paper's 14 "
                "sensors: the labels belong to the 41 connections of its Table 3, and the common sensor set "
                "puts NRc, a sensor that table does not have, in place of P15.")
    if (graph or "physics") != "physics":
        return ("The graph layers with labelled connections (R-GCN, assumption A-46) need the paper's physics "
                "graph: the labels belong to the 41 connections of its Table 3, and the "
                f"{graph} graph joins sensor pairs that have no label.")
    return ""


# Verified at import time, as Table 3 is in adjacency.py: a label on a pair the
# graph does not join, or a connection left without one, would give the
# labelled layers a graph other than the paper's.
_table3 = np.array([PHYSICS_ADJACENCY_ROWS[s] for s in PAPER_SENSOR_SYMBOLS], dtype=np.int64)
_joined = {(PAPER_SENSOR_SYMBOLS[i], PAPER_SENSOR_SYMBOLS[j]) for i, j in connections_of(_table3)}
assert set(EDGE_LABELS) == _joined, (
    "EDGE_LABELS must name every connection of Table 3 once, each written in sensor "
    f"order. Missing: {sorted(_joined - set(EDGE_LABELS))}; not in Table 3 or written "
    f"backwards: {sorted(set(EDGE_LABELS) - _joined)}."
)
assert {relation for relation, _ in EDGE_LABELS.values()} == set(RELATIONS), (
    "Every label must be one of the paper's five steps, and every step must label a connection."
)
assert {source for _, source in EDGE_LABELS.values()} == {"paper", "A-46"}, (
    "Every label comes from the paper's examples or from assumption A-46."
)
assert np.array_equal(relation_table(PAPER_SENSOR_SYMBOLS) > 0, _table3 > 0), (
    "The label table must join exactly the pairs Table 3 joins."
)
del _table3, _joined
