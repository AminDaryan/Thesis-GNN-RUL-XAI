"""The table of which sensors are wired to which, and the tools to inspect it.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd

from ..config import NRC_CONNECTIONS
from ..data.sensors import PAPER_SENSOR_SYMBOLS, sensor_symbols
from ..utils.logging_setup import get_logger

__all__ = [
    "PHYSICS_ADJACENCY_ROWS",
    "AdjacencyNormalization",
    "adjacency_report",
    "adjacency_to_frame",
    "build_correlation_adjacency",
    "build_fully_connected_adjacency",
    "build_physics_adjacency",
    "connections_of",
    "normalize_adjacency",
    "pairs_beyond_reach",
]

logger = get_logger(__name__)

# The two ways of rescaling the table before the network uses it. README.md.
AdjacencyNormalization = Literal["symmetric", "row"]

# Table 3 of Wen et al. (2026), copied out row by row. The row order is the
# sensor order in PAPER_SENSOR_SYMBOLS and must not change.
PHYSICS_ADJACENCY_ROWS: dict[str, tuple[int, ...]] = {
    #          T24 T30 T50 P15 P30  Nf  Nc Ps30 phi NRf BPR htB W31 W32
    "T24":     (0,  1,  0,  1,  1,  1,  0,  1,  0,  1,  1,  0,  0,  0),
    "T30":     (1,  0,  1,  0,  1,  0,  1,  1,  1,  0,  0,  1,  1,  0),
    "T50":     (0,  1,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  1,  1),
    "P15":     (1,  0,  0,  0,  0,  1,  0,  0,  0,  1,  1,  0,  0,  0),
    "P30":     (1,  1,  0,  0,  0,  0,  1,  1,  1,  0,  0,  1,  1,  0),
    "Nf":      (1,  0,  0,  1,  0,  0,  0,  0,  0,  1,  1,  0,  0,  0),
    "Nc":      (0,  1,  1,  0,  1,  0,  0,  1,  1,  0,  0,  1,  1,  1),
    "Ps30":    (1,  1,  0,  0,  1,  0,  1,  0,  1,  0,  0,  1,  1,  0),
    "phi":     (0,  1,  0,  0,  1,  0,  1,  1,  0,  0,  0,  1,  1,  0),
    "NRf":     (1,  0,  0,  1,  0,  1,  0,  0,  0,  0,  1,  0,  0,  0),
    "BPR":     (1,  0,  0,  1,  0,  1,  0,  0,  0,  1,  0,  0,  0,  0),
    "htBleed": (0,  1,  0,  0,  1,  0,  1,  1,  1,  0,  0,  0,  1,  1),
    "W31":     (0,  1,  1,  0,  1,  0,  1,  1,  1,  0,  0,  1,  0,  1),
    "W32":     (0,  0,  1,  0,  0,  0,  1,  0,  0,  0,  0,  1,  1,  0),
}


def build_physics_adjacency(
    sensor_set: str = "paper", nrc_connections: str = "like_nc"
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return the engineering sensor graph of one sensor set, and the sensor name of each row; by default Table 3."""
    matrix = np.array(
        [PHYSICS_ADJACENCY_ROWS[symbol] for symbol in PAPER_SENSOR_SYMBOLS],
        dtype=np.float32,
    )
    symbols = sensor_symbols(sensor_set)
    if nrc_connections not in NRC_CONNECTIONS:
        raise ValueError(
            f"nrc_connections must be one of {list(NRC_CONNECTIONS)}, got {nrc_connections!r}."
        )
    if sensor_set == "paper" and nrc_connections != "like_nc":
        raise ValueError(
            "nrc_connections applies to the common sensor set only: the paper's "
            "set has no NRc."
        )
    if sensor_set == "common":
        # ASSUMPTION A-44: NRc takes P15's row and column, and is joined to Nc
        # and to every sensor Nc is joined to; P15's four connections leave
        # with it. Table 3 has no row for NRc, because the paper drops that
        # sensor. The rule is the one Table 3 follows for the fan, whose
        # corrected speed NRf is joined to the physical speed Nf and to all of
        # Nf's neighbours. Written up in docs/assumptions/A-44.md.
        slot, core = symbols.index("NRc"), symbols.index("Nc")
        matrix[slot, :] = 0.0
        matrix[:, slot] = 0.0
        neighbours = matrix[core].copy()
        matrix[slot, :] = neighbours
        matrix[:, slot] = neighbours
        matrix[slot, core] = matrix[core, slot] = 1.0
        if nrc_connections == "like_nc_and_t24":
            # ASSUMPTION A-44: the check of that rule joins NRc to T24 as well.
            # In all four subsets NRc is Nc corrected by T24 against 518.67
            # degrees Rankine (finding F-25), the "inlet temperature
            # conditions" of the paper's second rule; Table 3 cannot show
            # whether the authors would join a corrected speed to its
            # temperature, because the fan's, T2, is not among its sensors.
            inlet = symbols.index("T24")
            matrix[slot, inlet] = matrix[inlet, slot] = 1.0
    return matrix, symbols


def build_fully_connected_adjacency(
    n_nodes: int = 14,
    *,
    sensor_set: str = "paper",
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return a graph where every sensor is connected to every other one.

    ASSUMPTION A-19: use this as the stand-in when the paper's experiment
    "without physics prior" is repeated. The paper never says what it put in
    place of its own graph there. Explained in README.md in this folder;
    written up in docs/assumptions/A-19.md.
    """
    matrix = np.ones((n_nodes, n_nodes), dtype=np.float32)
    np.fill_diagonal(matrix, 0.0)
    return matrix, sensor_symbols(sensor_set)[:n_nodes]


def build_correlation_adjacency(
    frame: pd.DataFrame,
    sensor_columns: Sequence[str],
    *,
    threshold: float | None = None,
    n_edges: int | None = None,
    symbols: Sequence[str] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Connect sensors whose readings move together. Pass training data only."""
    if (threshold is None) == (n_edges is None):
        raise ValueError("give exactly one of threshold and n_edges.")

    columns = list(sensor_columns)
    # A sensor that never changes has no correlation with anything; pandas
    # reports NaN, which is counted here as no relationship at all.
    strength = np.abs(np.nan_to_num(frame[columns].corr(method="pearson").to_numpy()))
    n_nodes = len(columns)
    matrix = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    if threshold is not None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")
        matrix[strength >= threshold] = 1.0
        np.fill_diagonal(matrix, 0.0)
        rule = f"threshold {threshold:.2f}"
    else:
        possible = n_nodes * (n_nodes - 1) // 2
        if not 0 <= n_edges <= possible:
            raise ValueError(
                f"n_edges must lie in [0, {possible}] for {n_nodes} sensors, got {n_edges}."
            )
        # ASSUMPTION A-27: keep the given number of most strongly correlated
        # pairs rather than every pair above a cut-off, so the data-driven graph
        # can be given exactly as many edges as the paper's own. Ties go to the
        # pair that comes first in sensor order.
        rows, cols = np.triu_indices(n_nodes, k=1)
        kept = np.argsort(-strength[rows, cols], kind="stable")[:n_edges]
        matrix[rows[kept], cols[kept]] = 1.0
        matrix[cols[kept], rows[kept]] = 1.0
        rule = f"the {n_edges} strongest pairs"

    labels = tuple(symbols) if symbols is not None else PAPER_SENSOR_SYMBOLS
    logger.info(
        "Built a correlation graph from %s: %d undirected edge(s).",
        rule, int(matrix.sum() // 2),
    )
    return matrix, labels


def normalize_adjacency(
    adjacency: np.ndarray,
    *,
    add_self_loops: bool = True,
    method: AdjacencyNormalization = "symmetric",
) -> np.ndarray:
    """Rescale the table so the network can use it. Adds each sensor to itself.

    ASSUMPTION A-21: choose between the two rescaling formulas below. The paper
    describes the step but never prints the formula, and both fit what it says.
    Explained in README.md in this folder; written up in docs/assumptions/A-21.md.
    """
    matrix = np.asarray(adjacency, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Adjacency must be square, got shape {matrix.shape}.")
    if not np.allclose(matrix, matrix.T):
        raise ValueError(
            "Adjacency must be symmetric. An asymmetric matrix would mean "
            "sensor i is a neighbour of j but not the other way round, which "
            "the symmetric normalisation formula does not support."
        )

    if add_self_loops:
        matrix = matrix + np.eye(matrix.shape[0])

    degrees = matrix.sum(axis=1)
    if np.any(degrees <= 0):
        isolated = np.where(degrees <= 0)[0].tolist()
        raise ValueError(
            f"Node(s) {isolated} have no connections at all, so the "
            "rescaling would divide by zero. Give them an edge, or a "
            "self-loop, meaning a connection from the node to itself."
        )

    if method == "symmetric":
        inverse_sqrt = np.diag(1.0 / np.sqrt(degrees))
        normalized = inverse_sqrt @ matrix @ inverse_sqrt
    elif method == "row":
        normalized = matrix / degrees[:, None]
    else:
        raise ValueError(
            f"method must be 'symmetric' or 'row', got {method!r}."
        )
    return normalized.astype(np.float32)


def to_networkx(
    adjacency: np.ndarray,
    symbols: Sequence[str],
) -> nx.Graph:
    """Hand the graph to the networkx library, with the sensors named."""
    matrix = np.asarray(adjacency, dtype=float).copy()
    np.fill_diagonal(matrix, 0.0)
    graph = nx.from_numpy_array(matrix)
    return nx.relabel_nodes(graph, dict(enumerate(symbols)))


def adjacency_report(
    adjacency: np.ndarray,
    symbols: Sequence[str],
) -> dict[str, object]:
    """Measure the shape of a graph. Returns a dictionary; README.md lists it."""
    matrix = np.asarray(adjacency)
    n_nodes = matrix.shape[0]
    degrees = matrix.sum(axis=1).astype(int)
    graph = to_networkx(matrix, symbols)

    connected = nx.is_connected(graph) if n_nodes else False
    n_possible = n_nodes * (n_nodes - 1)

    report: dict[str, object] = {
        "n_nodes": n_nodes,
        "n_edges": graph.number_of_edges(),
        "density": float(matrix.sum() / n_possible) if n_possible else 0.0,
        "is_symmetric": bool(np.allclose(matrix, matrix.T)),
        "has_self_loops": bool(np.any(np.diag(matrix) != 0)),
        "is_connected": connected,
        "degrees": dict(zip(symbols, degrees.tolist(), strict=True)),
        "isolated_nodes": [symbols[i] for i in np.flatnonzero(degrees == 0)],
        "articulation_points": sorted(nx.articulation_points(graph)),
    }

    if connected:
        lengths = dict(nx.all_pairs_shortest_path_length(graph))
        counts: dict[int, int] = {}
        for source, reachable in lengths.items():
            for target, distance in reachable.items():
                if source < target:
                    counts[distance] = counts.get(distance, 0) + 1
        report["diameter"] = nx.diameter(graph)
        report["distance_histogram"] = dict(sorted(counts.items()))
        report["algebraic_connectivity"] = float(nx.algebraic_connectivity(graph))
    else:
        report["diameter"] = None
        report["distance_histogram"] = None
        report["algebraic_connectivity"] = None

    return report


def connections_of(raw_adjacency: np.ndarray) -> list[tuple[int, int]]:
    """Return every connection once, as its lower and higher sensor positions."""
    matrix = np.asarray(raw_adjacency)
    rows, cols = np.nonzero(np.triu(matrix, k=1))
    return [(int(i), int(j)) for i, j in zip(rows, cols, strict=True)]


def pairs_beyond_reach(
    adjacency: np.ndarray,
    symbols: Sequence[str],
    n_layers: int,
) -> list[tuple[str, str, int]]:
    """Sensor pairs too far apart for this many layers to connect at all."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be at least 1, got {n_layers}.")

    graph = to_networkx(adjacency, symbols)
    out: list[tuple[str, str, int]] = []
    for source, reachable in nx.all_pairs_shortest_path_length(graph):
        for target, distance in reachable.items():
            if source < target and distance > n_layers:
                out.append((source, target, distance))
    return sorted(out, key=lambda item: (item[2], item[0], item[1]))


def adjacency_to_frame(
    adjacency: np.ndarray,
    symbols: Sequence[str],
) -> pd.DataFrame:
    """Return the matrix as a labelled table, for display in a notebook."""
    return pd.DataFrame(
        np.asarray(adjacency), index=list(symbols), columns=list(symbols)
    )


# Verified at import time. A silent transcription error in Table 3 would
# corrupt every downstream result while leaving the code apparently working,
# so it is checked here rather than left to a test that might not be run.
_matrix, _symbols = build_physics_adjacency()
assert _matrix.shape == (14, 14), "The physics graph must have 14 nodes."
assert np.allclose(_matrix, _matrix.T), (
    "The transcribed Table 3 is not symmetric: at least one edge was entered "
    "in one direction only. Check PHYSICS_ADJACENCY_ROWS against the paper."
)
assert np.all(np.diag(_matrix) == 0), "Table 3 has a zero diagonal."
assert adjacency_report(_matrix, _symbols)["is_connected"], (
    "The physics graph must be connected."
)
# The common set's graph is built from Table 3 by one rule, so it is checked
# the same way, and against what that rule must give (assumption A-44).
_common, _common_symbols = build_physics_adjacency("common")
assert np.allclose(_common, _common.T) and np.all(np.diag(_common) == 0), (
    "The common set's graph must be symmetric with a zero diagonal."
)
assert adjacency_report(_common, _common_symbols)["is_connected"], (
    "The common set's graph must be connected."
)
_nrc, _nc = _common_symbols.index("NRc"), _common_symbols.index("Nc")
_closed = _common + np.eye(14, dtype=np.float32)
assert np.array_equal(_closed[_nrc], _closed[_nc]), (
    "NRc must be joined to Nc and to exactly the sensors Nc is joined to."
)
# The check of that rule differs from it by the one connection NRc-T24.
_check = build_physics_adjacency("common", "like_nc_and_t24")[0]
assert np.all(_check >= _common) and sorted(
    {tuple(sorted(map(int, pair))) for pair in zip(*np.nonzero(_check != _common), strict=True)}
) == [(_common_symbols.index("T24"), _nrc)], (
    "The second way of joining NRc must add NRc-T24 and nothing else."
)
del _matrix, _symbols, _common, _common_symbols, _nrc, _nc, _closed, _check
