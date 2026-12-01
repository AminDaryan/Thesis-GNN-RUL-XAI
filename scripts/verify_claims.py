#!/usr/bin/env python3
"""
Recompute the tables of the assumptions log and check them against what is written
==================================================================================

Every numbered entry in the assumptions log (one file per entry, in
docs/assumptions/ and docs/findings/) quotes measurements. Those numbers go
stale silently: the architecture moves, or a default changes, and an entry
keeps asserting a figure nobody has recomputed since. That has happened here
more than once — A-03 kept recommending min-max after the default became
z-score, A-20 and F-05 described a scaling that had been replaced, and F-07
printed a count its own table contradicted.

This script recomputes what can be recomputed and prints each figure beside the
one recorded in the log, so drift is a failing check rather than something a
reader has to notice. It writes its results into ``reports/`` with the commit
that produced them, the same stamping ``scripts/train.py`` uses, so a
verification run is itself reproducible under working rule 3a.

Exit status is 1 if any claim disagrees with the log, so this can be a gate.

Examples
--------
Everything that needs no trained model — a few seconds::

    python scripts/verify_claims.py --fast

Everything, including the two checks that train a network — a few minutes::

    python scripts/verify_claims.py

One group only::

    python scripts/verify_claims.py --only graph sensors

What is deliberately not checked here
-------------------------------------
**A-01's calibration of Fig. 7.** The ceiling of 125 was established by
measuring the plateau of the paper's Fig. 7 against its own axis ticks, giving
125.2. That is a measurement on a rendered image, and automating it means
locating axis ticks by pixel search — fragile enough that a silent drift in the
answer is a real risk, which is the opposite of what this script is for. It was
done once, by hand, with the method written down in A-01. Redo it by hand.

A-08's ordering check measures the real FD002 engines, which genuinely have six
operating conditions. An earlier version of that entry used a constructed
signal with a known wear curve, which working rule 7 forbids here; the entry
now records the real-data figures this check reproduces, and keeps the
constructed ones only as history.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis_gnn_rul_xai.config import (
    PreprocessingConfig,
    load_config,
    settings_without_notes,
)
from thesis_gnn_rul_xai.data.loading import load_subset
from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
from thesis_gnn_rul_xai.data.sensors import (
    CYCLE_COL,
    PAPER_SENSOR_COLUMNS,
    SENSORS,
    UNIT_COL,
    detect_uninformative_sensors,
    symbol_to_column,
)
from thesis_gnn_rul_xai.data.smoothing import apply_ewma
from thesis_gnn_rul_xai.graph.adjacency import (
    PHYSICS_ADJACENCY_ROWS,
    adjacency_report,
    build_correlation_adjacency,
    build_physics_adjacency,
    normalize_adjacency,
    pairs_beyond_reach,
)
from thesis_gnn_rul_xai.utils.logging_setup import configure_logging
from thesis_gnn_rul_xai.utils.paths import raw_data_dir, reports_dir
from thesis_gnn_rul_xai.utils.provenance import current_commit, utc_stamp


@dataclass
class Claim:
    """One recomputed figure, beside the value its entry in docs/assumptions/ or docs/findings/ records."""

    entry: str
    claim: str
    recorded: object
    measured: object
    tolerance: float = 0.0
    note: str = ""

    @property
    def ok(self) -> bool | None:
        """True, False, or None when the log records nothing to compare against."""
        if self.recorded is None:
            return None
        if isinstance(self.recorded, (int, float)) and isinstance(
            self.measured, (int, float)
        ):
            return abs(float(self.recorded) - float(self.measured)) <= self.tolerance
        return str(self.recorded) == str(self.measured)


@dataclass
class Check:
    """A group of claims recomputed together, because they share their inputs."""

    name: str
    entries: str
    needs_data: bool
    needs_model: bool
    run: object
    claims: list[Claim] = field(default_factory=list)


# --- the checks that need nothing but the package ------------------------


def check_same_rows() -> list[Claim]:
    """F-18's groups of sensors whose rows of the rescaled paper graph are identical."""
    matrix, symbols = build_physics_adjacency()
    claims = []
    for method in ("row", "symmetric"):
        rescaled = normalize_adjacency(matrix, method=method)
        groups: dict[bytes, list[str]] = {}
        for index, symbol in enumerate(symbols):
            groups.setdefault(rescaled[index].tobytes(), []).append(symbol)
        found = "; ".join(", ".join(g) for g in groups.values() if len(g) > 1)
        claims.append(Claim("F-18", f"identical rows, {method} rescaling",
                            "P15, Nf, NRf, BPR; P30, Ps30; Nc, W31", found))
        claims.append(Claim("F-18", f"independent rows, {method} rescaling", 8,
                            int(np.linalg.matrix_rank(rescaled))))
    return claims



def check_graph() -> list[Claim]:
    """F-07's edge counts and the structural figures quoted beside them."""
    matrix, symbols = build_physics_adjacency()
    report = adjacency_report(matrix, symbols)

    def edge(a: str, b: str) -> bool:
        return PHYSICS_ADJACENCY_ROWS[a][symbols.index(b)] == 1

    required = (
        [("P30", "Ps30"), ("T30", "P30"), ("T30", "Ps30"), ("P15", "BPR"),
         ("W31", "W32")]
        + [("Nf", "NRf")]
        + [("T24", "T30"), ("T30", "T50")]
        + list(combinations(["P15", "Nf", "NRf", "BPR"], 2))
        + [("phi", x) for x in ("T30", "P30", "Ps30", "htBleed", "W31", "W32")]
        + [("W31", "W32"), ("W31", "htBleed"), ("W32", "htBleed")]
    )
    distinct = {frozenset(p) for p in required}
    missing = [f"{a}-{b}" for a, b in required if not edge(a, b)]

    return [
        Claim("F-07", "rule checks that hold",
              22, sum(edge(*p) for p in required)),
        Claim("F-07", "rule checks in total", 23, len(required)),
        Claim("F-07", "distinct edges that hold",
              19, sum(edge(*tuple(p)) for p in distinct)),
        Claim("F-07", "distinct edges in total", 20, len(distinct)),
        Claim("F-07", "the absent edge", "phi-W32", sorted(set(missing))[0]),
        Claim("F-07", "edges in the graph", 41, report["n_edges"]),
        Claim("F-07", "diameter", 4, report["diameter"]),
        Claim("F-07", "articulation points", "['T24']", str(report["articulation_points"])),
        Claim("F-07", "distance histogram",
              "{1: 41, 2: 25, 3: 21, 4: 4}", str(report["distance_histogram"])),
        Claim("F-07", "pairs beyond three layers",
              4, len(pairs_beyond_reach(matrix, symbols, n_layers=3))),
        Claim("F-07", "pairs beyond four layers",
              0, len(pairs_beyond_reach(matrix, symbols, n_layers=4))),
    ]


def check_starts() -> list[Claim]:
    """A-34's table: where the recurrent stage's forget gates start, for seeds 42 to 46."""
    try:
        import torch
    except ImportError:
        return [Claim("A-34", "starting values", None, "PyTorch is not installed")]

    from thesis_gnn_rul_xai.models.config import ModelConfig, build_model

    # Largest number in the cells; summed forget offsets, lowest and highest;
    # how many of the 448 are positive; forget gate at a zero reading, lowest,
    # average and highest.
    recorded = {
        42: (0.176776, -0.319376, 0.328242, 211, 0.420828, 0.499410, 0.581332),
        43: (0.176775, -0.339548, 0.330730, 219, 0.415919, 0.498105, 0.581937),
        44: (0.176776, -0.303028, 0.341626, 231, 0.424818, 0.499787, 0.584586),
        45: (0.176775, -0.345936, 0.338435, 197, 0.414368, 0.494837, 0.583810),
        46: (0.176776, -0.300566, 0.324980, 253, 0.425419, 0.504403, 0.580537),
    }
    graph = normalize_adjacency(build_physics_adjacency()[0], method="row")
    h = 32
    claims: list[Claim] = []
    gates = []
    for seed, row in recorded.items():
        torch.manual_seed(seed)  # as scripts/train.py does, just before build_model
        stage = build_model(graph, ModelConfig(temporal="lstm"),
                            window_size=30, rul_max=125).temporal
        largest = max(p.abs().max().item() for p in stage.cells.parameters())
        # PyTorch orders a cell's gates input, forget, cell, output.
        forget = torch.stack([c.bias_ih_l0[h:2 * h] + c.bias_hh_l0[h:2 * h]
                              for c in stage.cells]).detach()
        gate = torch.sigmoid(forget)
        gates.append(gate)
        measured = (round(largest, 6), round(forget.min().item(), 6),
                    round(forget.max().item(), 6), int((forget > 0).sum()),
                    round(gate.min().item(), 6), round(gate.mean().item(), 6),
                    round(gate.max().item(), 6))
        claims.append(Claim("A-34", f"seed {seed}: the table's row", str(row), str(measured)))
    every = torch.cat(gates)
    bound = 2.0 / np.sqrt(h)
    claims += [
        Claim("A-34", "forget gates per seed", 448, int(gates[0].numel())),
        Claim("A-34", "lowest forget gate, every seed", 0.414368,
              round(every.min().item(), 6)),
        Claim("A-34", "highest forget gate, every seed", 0.584586,
              round(every.max().item(), 6)),
        Claim("A-34", "lowest the rule allows", 0.412521,
              round(float(1.0 / (1.0 + np.exp(bound))), 6)),
        Claim("A-34", "highest the rule allows", 0.587479,
              round(float(1.0 / (1.0 + np.exp(-bound))), 6)),
    ]
    return claims


# --- the checks that need the NASA files ---------------------------------


def check_sensors() -> list[Claim]:
    """F-01 on P15, and A-10 on the seventh sensor the paper drops without naming."""
    data = load_subset("FD001", data_dir=raw_data_dir())
    train = data.train
    p15 = train[symbol_to_column("P15")]
    nf = train[symbol_to_column("Nf")]
    nrc = train[symbol_to_column("NRc")]
    detected = detect_uninformative_sensors(train)

    named_by_the_paper = ["T2", "P2", "epr", "farB", "Nf_dmd", "PCNfR_dmd"]

    # The paper's stated selection rule, run against the data. Among the
    # sensors that are not constant, which pairs reach its 0.95 threshold?
    varying = [s.symbol for s in SENSORS if train[s.column].nunique() > 1]
    correlations = train[[symbol_to_column(s) for s in varying]].corr().to_numpy()
    redundant = [
        (varying[i], varying[j], float(correlations[i, j]))
        for i, j in combinations(range(len(varying)), 2)
        if abs(correlations[i, j]) >= 0.95
    ]

    return [
        Claim("F-01", "training rows", 20631, len(train)),
        Claim("F-01", "distinct P15 values", 2, int(p15.nunique())),
        Claim("F-01", "the two P15 levels", "[21.6, 21.61]",
              str(sorted(round(float(v), 2) for v in p15.unique()))),
        Claim("F-01", "distinct Nf values", 53, int(nf.nunique())),
        Claim("F-01", "P15 relative range", 4.6e-4,
              float((p15.max() - p15.min()) / abs(p15.mean())), tolerance=1e-5),
        Claim("F-01", "Nf relative range", 2.8e-4,
              float((nf.max() - nf.min()) / abs(nf.mean())), tolerance=1e-5),
        Claim("A-10", "sensors the paper names as removed", 6, len(named_by_the_paper)),
        Claim("A-10", "sensors measured perfectly constant",
              str(sorted(named_by_the_paper)), str(detected["constant"])),
        Claim("A-10", "NRc is constant", False, int(nrc.nunique()) <= 1),
        Claim("A-10", "distinct NRc values", 6078, int(nrc.nunique())),
        # A-10's strongest evidence: the paper's own stated criterion -- drop a
        # sensor that is constant, or one of a pair correlated above 0.95 --
        # applied to FD001 leaves exactly one redundant pair, and it names NRc.
        Claim("A-10", "non-constant pairs with |r| >= 0.95", 1, len(redundant)),
        Claim("A-10", "the one redundant pair", "('Nc', 'NRc')",
              str(redundant[0][:2]) if redundant else "none"),
        Claim("A-10", "correlation of that pair", 0.9632,
              redundant[0][2] if redundant else 0.0, tolerance=1e-3),
    ]


def check_windows() -> list[Claim]:
    """A-23 on the engines too short to fill a window, across all four subsets."""
    claims: list[Claim] = []
    recorded = {"FD001": (31, 0), "FD002": (21, 6), "FD003": (38, 0), "FD004": (19, 11)}
    for subset, (shortest, under) in recorded.items():
        try:
            test = load_subset(subset, data_dir=raw_data_dir()).test
        except FileNotFoundError:
            continue
        lengths = test.groupby("unit")["cycle"].max()
        claims.append(
            Claim("A-23", f"{subset} shortest test history", shortest, int(lengths.min()))
        )
        claims.append(
            Claim("A-23", f"{subset} test engines under 30 cycles", under,
                  int((lengths < 30).sum()))
        )
    return claims


def check_correlation() -> list[Claim]:
    """A-27's tables: the graphs a correlation cut-off gives, and the 41-edge graph, for seed 42."""
    config = load_config(Path(__file__).resolve().parents[1] / "config" / "fd001.yaml")
    prepared = run_preprocessing(
        replace(config, graph="correlation"), data_dir=raw_data_dir(), keep_frames=True
    )
    frame = prepared.frames["train"]
    training = frame[frame[UNIT_COL].isin(np.unique(prepared.train.units))]
    columns = list(PAPER_SENSOR_COLUMNS)
    physics, symbols = build_physics_adjacency()

    def isolated(matrix: np.ndarray) -> str:
        return ", ".join(s for s, d in zip(symbols, matrix.sum(axis=1), strict=True) if d == 0)

    claims: list[Claim] = [
        Claim("A-27", "training engines, seed 42", 80, len(np.unique(prepared.train.units)))
    ]
    recorded_cuts = {0.5: (66, "P15, Nc"), 0.6: (66, "P15, Nc"), 0.7: (66, "P15, Nc"),
                     0.8: (62, "P15, Nc"), 0.85: (42, "P15, Nc"),
                     0.9: (12, "T24, T30, P15, Nc, htBleed"), 0.95: (0, ", ".join(symbols))}
    for cut, (edges, alone) in recorded_cuts.items():
        matrix, _ = build_correlation_adjacency(training, columns, threshold=cut)
        claims.append(Claim("A-27", f"edges at cut-off {cut}", edges, int(matrix.sum() // 2)))
        claims.append(Claim("A-27", f"joined to nothing at cut-off {cut}", alone, isolated(matrix)))

    strength = np.abs(np.nan_to_num(training[columns].corr().to_numpy()))
    graph = prepared.adjacency_raw
    upper = np.triu(np.ones_like(graph, dtype=bool), k=1)
    rescaled = normalize_adjacency(graph, method=config.adjacency_normalization)
    claims += [
        Claim("A-27", "41-edge graph: edges", 41, int(graph.sum() // 2)),
        Claim("A-27", "41-edge graph: weakest kept correlation", 0.8550,
              round(float(strength[upper & (graph == 1)].min()), 4), tolerance=5e-5),
        Claim("A-27", "41-edge graph: edges shared with Table 3", 17,
              int(((graph == 1) & (physics == 1)).sum() // 2)),
        Claim("A-27", "41-edge graph: joined to nothing", "P15, Nc", isolated(graph)),
        Claim("A-27", "41-edge graph: independent rows after rescaling", 10,
              int(np.linalg.matrix_rank(rescaled))),
        Claim("A-27", "Table 3: independent rows after rescaling", 8,
              int(np.linalg.matrix_rank(
                  normalize_adjacency(physics, method=config.adjacency_normalization)))),
    ]
    return claims


# Fig. 5 of Wen et al. (2026), page 8, as read off the page drawn at eight times its
# size on 2026-11-14: its 18 labels in order, and the values it prints below the
# diagonal, row by row. Five of them are printed as -0.00, which keeps a sign.
FIG5_LABELS = ["unit", "cycle", "op_setting_1", "op_setting_2",
               "T24", "T30", "T50", "P15", "P30", "Nf", "Nc", "Ps30", "phi", "NRf", "BPR", "htBleed",
               "W31", "W32"]
FIG5_PRINTED = [
    [0.08],
    [-0.02, -0.00],
    [-0.01, 0.02, 0.01],
    [0.01, 0.55, 0.01, 0.01],
    [0.01, 0.54, -0.01, 0.01, 0.60],
    [0.03, 0.62, 0.01, 0.01, 0.71, 0.68],
    [0.03, 0.11, -0.00, 0.01, 0.13, 0.12, 0.15],
    [-0.03, -0.60, -0.01, -0.02, -0.70, -0.66, -0.79, -0.16],
    [0.04, 0.48, -0.00, 0.01, 0.66, 0.60, 0.75, 0.15, -0.77],
    [-0.05, 0.44, -0.00, -0.01, 0.27, 0.32, 0.30, 0.02, -0.22, -0.03],
    [0.02, 0.63, 0.01, 0.01, 0.74, 0.70, 0.83, 0.16, -0.82, 0.78, 0.27],
    [-0.03, -0.61, -0.00, -0.01, -0.72, -0.68, -0.82, -0.16, 0.81, -0.79, -0.21, -0.85],
    [0.04, 0.48, 0.00, 0.02, 0.66, 0.60, 0.75, 0.16, -0.76, 0.83, -0.03, 0.78, -0.79],
    [0.02, 0.59, 0.01, 0.01, 0.68, 0.64, 0.76, 0.15, -0.75, 0.70, 0.29, 0.78, -0.77, 0.70],
    [0.01, 0.57, 0.00, 0.01, 0.63, 0.60, 0.70, 0.13, -0.69, 0.63, 0.34, 0.72, -0.70, 0.63, 0.67],
    [-0.02, -0.58, -0.01, -0.01, -0.66, -0.63, -0.75, -0.14, 0.74, -0.69, -0.29, -0.77, 0.75, -0.69,
     -0.71, -0.65],
    [-0.02, -0.59, -0.01, -0.01, -0.67, -0.63, -0.75, -0.14, 0.74, -0.69, -0.29, -0.77, 0.76, -0.69,
     -0.70, -0.66, 0.69],
]
FIG5_NEGATIVE_ZERO = {(2, 1), (7, 2), (9, 2), (10, 2), (12, 2)}


def _fig5_agreement(matrix: np.ndarray) -> tuple[int, int]:
    """How many of Fig. 5's printed values, and of its 91 sensor pairs, a correlation table reproduces."""
    agree = sensors = 0
    for row, printed_row in enumerate(FIG5_PRINTED, start=1):
        for column, printed in enumerate(printed_row):
            value = float(matrix[row, column])
            same = round(value, 2) == printed or (printed == 0.0 and abs(round(value, 2)) == 0.0)
            if (row, column) in FIG5_NEGATIVE_ZERO:
                same = same and value < 0
            agree += same
            sensors += same and column >= 4
    return agree, sensors


def check_noise() -> list[Claim]:
    """F-23: Fig. 5 is the raw rows' correlation table, and its sizes follow each sensor's scatter."""
    train = load_subset("FD001", data_dir=raw_data_dir()).train
    symbols = FIG5_LABELS[4:]
    columns = [symbol_to_column(symbol) for symbol in symbols]
    readings = train[columns].set_axis(symbols, axis=1)
    smoothed = apply_ewma(train, columns, alpha=0.5)[columns].set_axis(symbols, axis=1)
    kept = [UNIT_COL, CYCLE_COL, "op_setting_1", "op_setting_2"]
    raw_table = pd.concat([train[kept], readings], axis=1).corr().to_numpy()
    smooth_table = pd.concat([train[kept], smoothed], axis=1).corr().to_numpy()

    changes = readings.groupby(train[UNIT_COL]).diff().dropna()
    following = changes.groupby(train[UNIT_COL].loc[changes.index]).shift(1)
    step = changes.corrwith(following)
    share = 1 - changes.var() / 2 / readings.var()
    upper = np.triu_indices(len(symbols), 1)
    sizes = np.abs(readings.corr().to_numpy()[upper])
    change_sizes = np.abs(changes.corr().to_numpy()[upper])
    smooth_sizes = np.abs(smoothed.corr().to_numpy()[upper])

    pairs = list(combinations(symbols, 2))
    ratio = pd.Series({
        pair: abs(readings[pair[0]].corr(readings[pair[1]])) / np.sqrt(share[pair[0]] * share[pair[1]])
        for pair in pairs
    })
    plain = [pair for pair in pairs if "Nc" not in pair and "P15" not in pair]
    with_nc = [pair for pair in pairs if "Nc" in pair]
    lowest_20 = set(ratio[plain].nsmallest(20).index)
    fan_pairs = {pair for pair in plain if ("Nf" in pair) != ("NRf" in pair)}

    by_engine = readings.assign(unit=train[UNIT_COL]).groupby("unit")
    drift = by_engine.tail(20).groupby("unit").mean() - by_engine.head(20).groupby("unit").mean()
    nc_with_t50 = readings.assign(unit=train[UNIT_COL]).groupby("unit").apply(
        lambda engine: engine.Nc.corr(engine.T50))

    def r(first: str, second: str, table: pd.DataFrame = readings) -> float:
        return float(table[first].corr(table[second]))

    physics, physics_symbols = build_physics_adjacency()
    position = {symbol: index for index, symbol in enumerate(physics_symbols)}
    strongest = [pair for _, pair in sorted(zip(sizes, pairs, strict=True), reverse=True)[:41]]
    shared = sum(int(physics[position[a], position[b]] == 1) for a, b in strongest)
    joined = {symbol for pair in strongest for symbol in pair}
    alone = ", ".join(symbol for symbol in physics_symbols if symbol not in joined)

    raw_agree, raw_sensor_agree = _fig5_agreement(raw_table)
    _, smooth_sensor_agree = _fig5_agreement(smooth_table)
    tol = 5e-7
    return [
        Claim("F-23", "Fig. 5 values reproduced by the raw training rows", 153, raw_agree),
        Claim("F-23", "of them, pairs of sensors", 91, raw_sensor_agree),
        Claim("F-23", "pairs of sensors reproduced by the smoothed rows", 0, smooth_sensor_agree),
        Claim("F-23", "average size over 91 pairs, readings", 0.569119, float(sizes.mean()), tol),
        Claim("F-23", "average size over 91 pairs, flight-to-flight changes", 0.011354,
              float(change_sizes.mean()), tol),
        Claim("F-23", "largest size, flight-to-flight changes", 0.047887, float(change_sizes.max()), tol),
        Claim("F-23", "lowest correlation of one change with the next", -0.509910, float(step.min()), tol),
        Claim("F-23", "highest correlation of one change with the next", -0.486944, float(step.max()), tol),
        Claim("F-23", "smallest share of slow drift apart from P15 (T30)", 0.574262,
              float(share.drop("P15").min()), tol),
        Claim("F-23", "largest share of slow drift (Nc)", 0.964263, float(share.max()), tol),
        Claim("F-23", "share of slow drift, P15", 0.077210, float(share["P15"]), tol),
        Claim("F-23", "pairs with neither Nc nor P15", 66, len(plain)),
        Claim("F-23", "their smallest size / noise limit", 0.874844, float(ratio[plain].min()), tol),
        Claim("F-23", "their largest size / noise limit", 1.012246, float(ratio[plain].max()), tol),
        Claim("F-23", "the 20 lowest are the pairs joining Nf or NRf to the other ten", True,
              lowest_20 == fan_pairs),
        Claim("F-23", "those 20 all below 0.97", True, bool(ratio[sorted(fan_pairs)].max() < 0.97)),
        Claim("F-23", "pairs with Nc, smallest size / noise limit", 0.036129, float(ratio[with_nc].min()), tol),
        Claim("F-23", "pairs with Nc, largest size / noise limit", 0.434012, float(ratio[with_nc].max()), tol),
        Claim("F-23", "engines where Nc rises, first 20 against last 20", 71, int((drift.Nc > 0).sum())),
        Claim("F-23", "engines where Nc falls", 29, int((drift.Nc < 0).sum())),
        Claim("F-23", "Nc with T50 within an engine positive on exactly those", True,
              set(nc_with_t50.index[nc_with_t50 > 0]) == set(drift.index[drift.Nc > 0])),
        Claim("F-23", "T24 with T30", 0.602610, r("T24", "T30"), tol),
        Claim("F-23", "T24 with T50", 0.714949, r("T24", "T50"), tol),
        Claim("F-23", "T30 with T50", 0.678413, r("T30", "T50"), tol),
        Claim("F-23", "T50 with Ps30", 0.830136, r("T50", "Ps30"), tol),
        Claim("F-23", "T50 with phi", -0.815591, r("T50", "phi"), tol),
        Claim("F-23", "P15 with P30", -0.155720, r("P15", "P30"), tol),
        Claim("F-23", "P15 with Ps30", 0.160014, r("P15", "Ps30"), tol),
        Claim("F-23", "P30 with Ps30", -0.822805, r("P30", "Ps30"), tol),
        Claim("F-23", "Nf with Nc", -0.032091, r("Nf", "Nc"), tol),
        Claim("F-23", "Nc with NRf", -0.034763, r("Nc", "NRf"), tol),
        Claim("F-23", "Nf with NRf", 0.826084, r("Nf", "NRf"), tol),
        Claim("F-23", "T24 with T30, smoothed", 0.812857, r("T24", "T30", smoothed), tol),
        Claim("F-23", "average size over 91 pairs, smoothed", 0.693730, float(smooth_sizes.mean()), tol),
        Claim("F-23", "weakest of the 41 strongest pairs", 0.692893, float(np.sort(sizes)[::-1][40]), tol),
        Claim("F-23", "of the 41 strongest pairs, joined in Table 3 too", 18, shared),
        Claim("F-23", "of the 41 strongest pairs, sensors joined to nothing", "P15, Nc", alone),
    ]


def check_sensor_sets() -> list[Claim]:
    """F-26's figures that need no trained network: the groups' totals and the correlation graphs, seed 42."""
    config = load_config(Path(__file__).resolve().parents[1] / "config" / "fd001.yaml")
    groups = {
        "paper": {"fan": ["P15", "Nf", "NRf", "BPR"], "core": ["Nc", "W31"]},
        "common": {"fan": ["Nf", "NRf", "BPR"], "core": ["NRc", "Nc", "W31"]},
    }
    # (correlation with the capped label, share of its spread 20 bins account for)
    recorded = {("paper", "fan"): (-0.7252, 0.6038), ("common", "fan"): (-0.7555, 0.6052),
                ("paper", "core"): (0.2724, 0.2596), ("common", "core"): (-0.0181, 0.3144)}
    twelve = ["T24", "T30", "T50", "P30", "Nf", "Ps30", "phi", "NRf", "BPR", "htBleed", "W31", "W32"]

    def binned(values: np.ndarray, label: np.ndarray) -> float:
        """The share of the label's spread that the averages of 20 equal-sized bins of values account for."""
        bins = pd.qcut(values, 20, labels=False, duplicates="drop")
        means = pd.Series(label).groupby(bins).transform("mean").to_numpy()
        return round(float(1 - ((label - means) ** 2).sum() / ((label - label.mean()) ** 2).sum()), 4)

    claims: list[Claim] = []
    for sensor_set in ("paper", "common"):
        called = {"paper": "paper's set", "common": "usual set"}[sensor_set]
        prepared = run_preprocessing(replace(config, sensor_set=sensor_set, graph="correlation"),
                                     data_dir=raw_data_dir())
        symbols = list(prepared.sensor_symbols)
        # The graph layers of the last-reading network receive a group only as
        # the total of its members' most recent rescaled readings (F-18).
        latest = prepared.train.features[:, :, -1]
        label = prepared.train.targets.astype(float)
        for name, members in groups[sensor_set].items():
            total = latest[:, [symbols.index(s) for s in members]].sum(axis=1)
            r, share = recorded[(sensor_set, name)]
            claims.append(Claim("F-26", f"{name} total, {called}, with the label", r,
                                round(float(np.corrcoef(total, label)[0, 1]), 4), tolerance=1e-4))
            claims.append(Claim("F-26", f"{name} total, {called}, 20 bins", share,
                                binned(total, label), tolerance=1e-4))
        if sensor_set == "paper":
            w31, nc = latest[:, symbols.index("W31")], latest[:, symbols.index("Nc")]
            claims.append(Claim("F-26", "W31 alone, 20 bins", 0.6571, binned(w31, label), tolerance=1e-4))
            claims.append(Claim("F-26", "W31 with the label", 0.7913,
                                round(float(np.corrcoef(w31, label)[0, 1]), 4), tolerance=1e-4))
            claims.append(Claim("F-26", "Nc with the label", -0.4424,
                                round(float(np.corrcoef(nc, label)[0, 1]), 4), tolerance=1e-4))
        joined = (prepared.adjacency_raw - np.diag(np.diag(prepared.adjacency_raw))) > 0
        among = [symbols.index(s) for s in twelve]
        claims.append(Claim("F-26", f"correlation graph, {called}, joined to nothing",
                            {"paper": "P15, Nc", "common": "none"}[sensor_set],
                            ", ".join(s for s, row in zip(symbols, joined, strict=True) if not row.any()) or "none"))
        claims.append(Claim("F-26", f"correlation graph, {called}, among the twelve",
                            {"paper": 41, "common": 45}[sensor_set], int(joined[np.ix_(among, among)].sum() // 2)))
        if sensor_set == "common":
            claims.append(Claim("F-26", "correlation graph, usual set, NRc joined to", "Nc",
                                ", ".join(symbols[j] for j in np.flatnonzero(joined[symbols.index("NRc")]))))

    # P15's rare readings of 21.60 and test engine 25's last window, seed 42's rescaling.
    data = load_subset("FD001", data_dir=raw_data_dir())
    column = symbol_to_column("P15")
    claims.append(Claim("F-26", "training rows where P15 reads 21.60", "406 of 20631",
                        f"{int((data.train[column] < 21.605).sum())} of {len(data.train)}"))
    last30 = data.test.groupby(UNIT_COL)[column].apply(lambda readings: bool((readings.tail(30) < 21.605).any()))
    claims.append(Claim("F-26", "test engines with a 21.60 among their last 30 P15 readings", 22, int(last30.sum())))
    engine = data.test[data.test[UNIT_COL] == 25].sort_values(CYCLE_COL)[column].tail(30).to_numpy()
    claims.append(Claim("F-26", "engine 25's last 30 P15 readings: where the 21.60s are", "2",
                        ", ".join(str(i + 1) for i in np.flatnonzero(engine < 21.605))))
    prepared = run_preprocessing(replace(config, sensor_set="paper"), data_dir=raw_data_dir())
    index = list(prepared.sensor_symbols).index("P15")
    window = prepared.test.features[int(np.flatnonzero(prepared.test.units == 25)[0]), index, :]
    claims.append(Claim("F-26", "engine 25's first five rescaled P15 readings", "0.23, -5.46, -2.62, -1.20, -0.48",
                        ", ".join(f"{value:.2f}" for value in window[:5])))
    # The window summary's change across the window (models/temporal/), without PyTorch.
    steps = np.arange(window.size, dtype=float) - (window.size - 1) / 2
    changes = (prepared.train.features[:, index, :] * steps).sum(axis=1) / (steps * steps).sum() * (window.size - 1)
    change = float((window * steps).sum() / (steps * steps).sum() * (window.size - 1))
    claims.append(Claim("F-26", "engine 25's change of P15 across its window", 1.836, round(change, 3), tolerance=5e-4))
    claims.append(Claim("F-26", "training windows whose change of P15 is below engine 25's", 0.9525,
                        round(float((changes < change).mean()), 4), tolerance=5e-5))
    values, counts = np.unique(prepared.train.features[:, index, :].round(6), return_counts=True)
    touched = np.abs(prepared.test.features[:, index, :] - values[counts.argmax()]).max(axis=1) > 1e-6
    claims.append(Claim("F-26", "test windows a 21.60 reaches, through the smoothing", 33, int(touched.sum())))
    return claims


def check_labels() -> list[Claim]:
    """F-02 on how many test labels the ceiling touches, and F-03 on the shortest."""
    data = load_subset("FD001", data_dir=raw_data_dir())
    labels = data.test_rul
    lengths = data.test.groupby(UNIT_COL)[CYCLE_COL].max()
    return [
        Claim("F-02", "test engines", 100, len(labels)),
        Claim("F-02", "test labels above 125", 11, int((labels > 125).sum())),
        Claim("F-02", "largest test label", 145, int(labels.max())),
        Claim("F-03", "shortest test history", 31, int(lengths.min())),
        Claim("F-03", "test engines shorter than a 30-cycle window",
              0, int((lengths < 30).sum())),
    ]


def check_ordering() -> list[Claim]:
    """A-08's claim, tested on the real six-condition FD002 rather than a built signal."""
    data = load_subset("FD002", data_dir=raw_data_dir())
    frame = data.train.copy()
    columns = list(PAPER_SENSOR_COLUMNS)

    from thesis_gnn_rul_xai.data.normalization import (
        OperatingConditionEncoder,
        SensorNormalizer,
    )

    encoder = OperatingConditionEncoder().fit(frame)
    conditions = encoder.n_detected

    def wear_agreement(processed: pd.DataFrame) -> float:
        """Mean |correlation| of each scaled sensor with the remaining-life label."""
        rul = processed["rul"].to_numpy(dtype=float)
        scores = []
        for column in columns:
            values = processed[column].to_numpy(dtype=float)
            if values.std() <= 0:
                continue
            scores.append(abs(float(np.corrcoef(values, rul)[0, 1])))
        return float(np.mean(scores))

    def scale(f: pd.DataFrame) -> pd.DataFrame:
        f = encoder.transform(f)
        return SensorNormalizer(
            method="minmax_per_condition", columns=columns
        ).fit(f).transform(f)

    smoothed_then_scaled = scale(apply_ewma(frame, columns, alpha=0.5))
    scaled_then_smoothed = apply_ewma(scale(frame), columns, alpha=0.5)
    scaled_only = scale(frame)

    return [
        Claim("A-08", "operating conditions detected in FD002", 6, conditions),
        Claim("A-08", "smoothing then scaling, the paper's order (Fig. 1)",
              0.054, round(wear_agreement(smoothed_then_scaled), 3), tolerance=0.01),
        Claim("A-08", "scaling then smoothing, condition-aware",
              0.591, round(wear_agreement(scaled_then_smoothed), 3), tolerance=0.01),
        Claim("A-08", "scaling only, no smoothing",
              0.485, round(wear_agreement(scaled_only), 3), tolerance=0.01),
    ]


# --- the checks that need a trained network ------------------------------


# A-20 and F-05 were measured on 2026-08-31 with z-score scaling, row
# rescaling and no engines held back, and both entries say so. Neither named the
# learning-rate schedule, because it was the default of that date, and the
# default changed from "exponential" to "step" the next day. Reading today's
# defaults made both checks fail for a reason that had nothing to do with the
# code: all three of F-05's engines, 5, 25 and 82, are among the engines seed 42
# holds back since 2026-09-08, and the step schedule trains a different network. Trained with the old schedule, the code of
# 2026-09-14 reproduced all eighteen recorded figures exactly. So the settings
# are fixed here, and each entry now records its table under both schedules.
_SHAPLEY_SETTINGS = {
    "normalization": "zscore",
    "adjacency_normalization": "row",
    "validation_fraction": 0.0,
}
_SCHEDULES = ("exponential", "step")
_TRAINED: dict[tuple[str, str], tuple[object, object]] = {}


def _trained_model(config: PreprocessingConfig, lr_schedule: str):
    """Train seed 42 under the settings the Shapley entries record, once per schedule."""
    import torch

    from thesis_gnn_rul_xai.models import ESTGNN
    from thesis_gnn_rul_xai.models.temporal import build_temporal_stage
    from thesis_gnn_rul_xai.training import TrainingConfig, train

    config = replace(config, **_SHAPLEY_SETTINGS)
    key = (json.dumps(settings_without_notes(config.to_dict()), sort_keys=True, default=str),
           lr_schedule)
    if key in _TRAINED:
        return _TRAINED[key]

    print(f"    training seed 42: {lr_schedule} learning-rate schedule, "
          f"{config.normalization}, {config.adjacency_normalization}, nothing held back")
    prepared = run_preprocessing(config, data_dir=raw_data_dir(), keep_frames=True)
    torch.manual_seed(42)
    model = ESTGNN(
        prepared.adjacency_normalized,
        temporal=build_temporal_stage(
            "last_cycle",
            window_size=prepared.config.window_size,
            n_nodes=prepared.adjacency_normalized.shape[0],
        ),
        rul_max=config.rul_max,
    )
    train(model, prepared.train, None,
          TrainingConfig(seed=42, device="cpu", lr_schedule=lr_schedule))
    _TRAINED[key] = (model, prepared)
    return _TRAINED[key]


def check_baselines(config: PreprocessingConfig) -> list[Claim]:
    """A-20's table: what the choice of stand-in does to the ranking."""
    from scipy.stats import spearmanr

    from thesis_gnn_rul_xai.explain import mean_window_baseline, shap_values

    recorded = {
        "exponential": {"mean window": "['T50', 'Nc', 'W31', 'T24']",
                        "median window": "['T50', 'T24', 'W31', 'Nc']",
                        "all zeros": "['T50', 'Nc', 'W31', 'T24']",
                        "spearman median": 0.952, "spearman zeros": 0.996},
        "step": {"mean window": "['Nc', 'T50', 'W31', 'T24']",
                 "median window": "['T50', 'T24', 'W31', 'Nc']",
                 "all zeros": "['T50', 'Nc', 'W31', 'T24']",
                 "spearman median": 0.956, "spearman zeros": 0.965},
    }
    claims: list[Claim] = []
    for schedule in _SCHEDULES:
        model, prepared = _trained_model(config, schedule)
        symbols = list(prepared.sensor_symbols)
        windows = prepared.test.features[:20]

        mean_window = mean_window_baseline(prepared.train)
        baselines = {
            "mean window": mean_window,
            "median window": np.median(prepared.train.features, axis=0).astype(np.float32),
            "all zeros": np.zeros_like(mean_window),
        }
        importance = {
            name: np.abs(shap_values(model, windows, base)).mean(axis=0)
            for name, base in baselines.items()
        }
        reference = importance["mean window"]
        expected = recorded[schedule]
        for name, imp in importance.items():
            claims.append(Claim("A-20", f"top four, {name} [{schedule}]", expected[name],
                                str([symbols[i] for i in np.argsort(-imp)[:4]])))
        for name, label in (("median window", "median"), ("all zeros", "zeros")):
            rho = float(spearmanr(reference, importance[name]).statistic)
            claims.append(Claim("A-20", f"Spearman, {name} vs mean [{schedule}]",
                                expected[f"spearman {label}"], round(rho, 3), tolerance=0.02))
    return claims


def check_p15(config: PreprocessingConfig) -> list[Claim]:
    """F-05: where P15 ranks, what it is worth, and the quantisation behind it."""
    from thesis_gnn_rul_xai.explain import dynamic_shap, mean_window_baseline

    recorded_max = {
        "exponential": {5: 9.449, 25: 1.769, 82: 9.526},
        "step": {5: 6.814, 25: 1.675, 82: 6.287},
    }
    claims: list[Claim] = []
    for schedule in _SCHEDULES:
        model, prepared = _trained_model(config, schedule)
        symbols = list(prepared.sensor_symbols)
        baseline = mean_window_baseline(prepared.train)
        p15 = symbols.index("P15")
        for unit in (5, 25, 82):
            table = dynamic_shap(model, prepared.train, baseline, unit=unit, symbols=symbols)
            values = table[symbols].to_numpy()
            mean_abs = np.abs(values).mean(axis=0)
            rank = int(np.where(np.argsort(-mean_abs) == p15)[0][0]) + 1
            claims.append(Claim("F-05", f"engine {unit}: P15 rank of 14 [{schedule}]",
                                14, rank))
            claims.append(Claim("F-05", f"engine {unit}: largest |phi| for P15 [{schedule}]",
                                recorded_max[schedule][unit],
                                round(float(np.abs(values[:, p15]).max()), 3),
                                tolerance=0.2))

    raw = prepared.raw.train
    column = symbol_to_column("P15")
    recorded_changes = {5: 34, 25: 0, 82: 20}
    for unit in (5, 25, 82):
        series = raw.loc[raw[UNIT_COL] == unit, column].to_numpy()
        claims.append(Claim("F-05", f"engine {unit}: times P15 changes level",
                            recorded_changes[unit], int((np.diff(series) != 0).sum())))

    changes = np.array([
        int((np.diff(g[column].to_numpy()) != 0).sum())
        for _, g in raw.groupby(UNIT_COL)
    ])
    claims.append(Claim("F-05", "engines whose P15 never changes",
                        38, int((changes == 0).sum())))
    claims.append(Claim("F-05", "median level changes across engines",
                        2, int(np.median(changes))))

    # The spread of what reaches the graph layers, which under the default
    # stage is the last cycle of each window. Until 2026-09-09 the features
    # held only that cycle; since then they hold all thirty, and taking the
    # spread over `[:, i, :]` measured something else without complaint.
    spread = {s: float(prepared.train.features[:, symbols.index(s), -1].std())
              for s in ("P15", "Nc", "T50", "T24")}
    claims.append(Claim("F-05", "scaled spread of P15", 0.862,
                        round(spread["P15"], 3), tolerance=0.02))
    claims.append(Claim("F-05", "scaled spread of Nc", 1.053,
                        round(spread["Nc"], 3), tolerance=0.02))
    return claims


CHECKS = [
    Check("graph", "F-07", False, False, check_graph),
    Check("same_rows", "F-18", False, False, check_same_rows),
    Check("starts", "A-34", False, False, check_starts),
    Check("sensors", "F-01, A-10", True, False, check_sensors),
    Check("noise", "F-23", True, False, check_noise),
    Check("sensor_sets", "F-26", True, False, check_sensor_sets),
    Check("labels", "F-02, F-03", True, False, check_labels),
    Check("windows", "A-23", True, False, check_windows),
    Check("correlation", "A-27", True, False, check_correlation),
    Check("ordering", "A-08", True, False, check_ordering),
    Check("baselines", "A-20", True, True, check_baselines),
    Check("p15", "F-05", True, True, check_p15),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        choices=[c.name for c in CHECKS],
                        help="run only these checks")
    parser.add_argument("--fast", action="store_true",
                        help="skip the checks that train a network")
    parser.add_argument("--config", type=Path, default=None,
                        help="settings to measure under; defaults to config/fd001.yaml")
    parser.add_argument("--output", type=Path, default=None,
                        help="where to write the result; defaults under reports/")
    parser.add_argument("--quiet", action="store_true", help="warnings only")
    arguments = parser.parse_args(argv)

    import logging
    configure_logging(logging.WARNING if arguments.quiet else logging.INFO)

    root = Path(__file__).resolve().parents[1]
    config_path = arguments.config or (root / "config" / "fd001.yaml")
    config = load_config(config_path)

    selected = [c for c in CHECKS if not arguments.only or c.name in arguments.only]
    if arguments.fast:
        selected = [c for c in selected if not c.needs_model]

    # The same stamp scripts/train.py uses, untracked files counting towards
    # -dirty; utils/README.md explains why.
    commit = current_commit()
    stamp = utc_stamp()
    print(f"Verifying against {config_path.name} "
          f"({config.normalization}, {config.adjacency_normalization}, "
          f"validation_fraction={config.validation_fraction})")
    print(f"commit {commit}\n")

    rows: list[dict[str, object]] = []
    for check in selected:
        print(f"--- {check.name}  ({check.entries})")
        try:
            claims = (check.run(config) if check.needs_model else check.run())
        except FileNotFoundError as exc:
            print(f"    skipped: {exc}\n")
            continue
        for claim in claims:
            mark = {True: "ok  ", False: "FAIL", None: "--  "}[claim.ok]
            print(f"    {mark} {claim.entry:5s} {claim.claim:48s} "
                  f"recorded {claim.recorded!s:28s} measured {claim.measured}")
            rows.append({
                "check": check.name, "entry": claim.entry, "claim": claim.claim,
                "recorded": claim.recorded, "measured": claim.measured,
                "ok": claim.ok, "note": claim.note,
            })
        print()

    table = pd.DataFrame(rows)
    failed = int((table["ok"] == False).sum()) if len(table) else 0  # noqa: E712
    checked = int(table["ok"].notna().sum()) if len(table) else 0
    print(f"{checked} claim(s) checked against docs/assumptions/ and docs/findings/, {failed} disagree.")
    if len(table) - checked:
        print(f"{len(table) - checked} figure(s) reported with nothing recorded to "
              "compare against.")

    output = arguments.output or (reports_dir() / f"verification_{commit}_{stamp}")
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "claims.csv", index=False)
    (output / "summary.json").write_text(json.dumps({
        "commit": commit,
        "finished_utc": stamp,
        "config": str(config_path),
        "checks": [c.name for c in selected],
        "claims_checked": checked,
        "claims_failed": failed,
    }, indent=2), encoding="utf-8")
    print(f"\nWritten to {output}")

    if failed:
        print("\nA disagreement means either the code changed or the log is stale. "
              "Find out which before quoting either.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
