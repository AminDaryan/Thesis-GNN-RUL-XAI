"""The physical sensor graphs of Zhou et al. (2027) and Ren et al. (2026), rebuilt on this project's sensors.

src/thesis_gnn_rul_xai/graph/README.md explains both graphs; docs/assumptions/A-45.md
records how each was read from its paper.
"""

from __future__ import annotations

import numpy as np
import pytest

from thesis_gnn_rul_xai.config import SENSOR_GRAPHS, PreprocessingConfig
from thesis_gnn_rul_xai.data.sensors import sensor_symbols
from thesis_gnn_rul_xai.graph.adjacency import adjacency_report, build_physics_adjacency
from thesis_gnn_rul_xai.graph.published import (
    REN_PRIOR_ROWS,
    ZHOU_OPERATING_INPUTS,
    build_ren_prior_adjacency,
    build_zhou_adjacency,
)

BUILDERS = {"zhou": build_zhou_adjacency, "ren": build_ren_prior_adjacency}


def _pairs(matrix: np.ndarray, symbols: tuple[str, ...]) -> set[frozenset[str]]:
    """Every connection of a graph, as an unordered pair of sensor names."""
    rows, cols = np.nonzero(np.triu(matrix, k=1))
    return {frozenset((symbols[i], symbols[j])) for i, j in zip(rows, cols, strict=True)}


@pytest.mark.parametrize("kind", sorted(BUILDERS))
@pytest.mark.parametrize("sensor_set", ["paper", "common"])
def test_each_graph_is_symmetric_unweighted_in_one_piece_with_no_sensor_joined_to_itself(kind, sensor_set):
    matrix, symbols = BUILDERS[kind](sensor_set)
    assert symbols == sensor_symbols(sensor_set)
    assert matrix.shape == (14, 14) and matrix.dtype == np.float32
    assert set(np.unique(matrix)) <= {0.0, 1.0}
    assert np.array_equal(matrix, matrix.T)
    assert not np.diag(matrix).any()
    assert adjacency_report(matrix, symbols)["is_connected"] is True


def test_the_connection_counts_and_the_overlap_with_table_3():
    counts = {}
    for sensor_set in ("paper", "common"):
        table3 = build_physics_adjacency(sensor_set)[0]
        for kind, build in sorted(BUILDERS.items()):
            graph = build(sensor_set)[0]
            counts[sensor_set, kind] = (int(graph.sum() // 2), int((graph * table3).sum() // 2))
    assert counts == {
        ("paper", "ren"): (55, 27), ("paper", "zhou"): (50, 26),
        ("common", "ren"): (61, 33), ("common", "zhou"): (59, 32),
    }


def test_zhou_joins_each_shaft_speed_to_every_sensor_and_the_rest_by_their_coupling_sets():
    matrix, symbols = build_zhou_adjacency("paper")
    pairs = _pairs(matrix, symbols)
    speeds = {"Nc", "Nf", "NRf"}
    for speed in speeds:
        assert all(frozenset((speed, other)) in pairs for other in symbols if other != speed)
    # What is left after the speeds: Eqs. (8), (13), (15) and (16) on the paper's sensors.
    rest = {tuple(sorted(pair)) for pair in pairs if not pair & speeds}
    assert rest == {
        ("BPR", "P15"), ("Ps30", "phi"), ("T24", "T30"), ("P30", "T30"), ("P30", "Ps30"),
        ("T30", "htBleed"), ("P30", "htBleed"), ("Ps30", "htBleed"),
        ("T30", "W31"), ("P30", "W31"), ("Ps30", "W31"),
        ("T30", "W32"), ("P30", "W32"), ("Ps30", "W32"),
    }
    # 3 speeds x 11 other sensors, 3 pairs among the speeds, 14 left: 50.
    assert 3 * 11 + 3 + len(rest) == int(matrix.sum() // 2) == 50


def test_zhou_gives_t50_no_connection_but_the_speeds():
    # T50's coupling set (Eq. 13) is T48 and P50, neither recorded by C-MAPSS.
    matrix, symbols = build_zhou_adjacency("paper")
    row = matrix[symbols.index("T50")]
    assert sorted(symbols[i] for i in np.flatnonzero(row)) == ["NRf", "Nc", "Nf"]


def test_ren_matrix_as_read_from_the_figure_is_symmetric_and_has_61_pairs_on_fd001s_sensors():
    order = list(REN_PRIOR_ROWS)
    full = np.array([REN_PRIOR_ROWS[s] for s in order])
    assert np.array_equal(full, full.T) and not np.diag(full).any()
    # Fig. 3(b), drawn for the fourteen sensors Ren et al. keep on FD001, which
    # are this project's common set: 61 of its 91 pairs are dark.
    assert int(build_ren_prior_adjacency("common")[0].sum() // 2) == 61
    # Three of the pairs among the speeds are light, the rest of phi's row dark.
    pairs = _pairs(*build_ren_prior_adjacency("common"))
    assert {frozenset(p) for p in (("Nf", "Nc"), ("Nf", "NRc"), ("Nc", "NRf"))}.isdisjoint(pairs)
    assert all(frozenset(("phi", s)) in pairs for s in sensor_symbols("common") if s != "phi")


def test_the_configuration_offers_both_graphs():
    assert {"zhou", "ren"} <= set(SENSOR_GRAPHS)
    for kind in BUILDERS:
        assert PreprocessingConfig(graph=kind).graph == kind


@pytest.mark.parametrize("kind", sorted(BUILDERS))
def test_the_pipeline_hands_the_network_the_graph_it_names(kind, raw_dir):
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(
        PreprocessingConfig(graph=kind, window_size=20, validation_fraction=0.25, seed=42),
        data_dir=raw_dir,
    )
    np.testing.assert_array_equal(prepared.adjacency_raw, BUILDERS[kind]("paper")[0])
    assert prepared.diagnostics["graph_kind"] == kind
    assert prepared.diagnostics["graph_seed"] is None
    assert prepared.diagnostics["graph"]["n_edges"] == {"zhou": 50, "ren": 55}[kind]


def test_worked_example_one_sensor_row_under_each_graph():
    # T30's row, rescaled by row (assumption A-21): itself plus its neighbours,
    # each given an equal share. Table 3 and Zhou's rules both join T30 to 8
    # sensors, only 5 of them the same; Ren's figure to 7. So T30 keeps 1/9,
    # 1/9 and 1/8 of itself.
    from thesis_gnn_rul_xai.graph.adjacency import normalize_adjacency

    shares = {}
    for name, (matrix, symbols) in {
        "table3": build_physics_adjacency("paper"),
        "zhou": build_zhou_adjacency("paper"),
        "ren": build_ren_prior_adjacency("paper"),
    }.items():
        i = symbols.index("T30")
        neighbours = sorted(symbols[j] for j in np.flatnonzero(matrix[i]))
        row = normalize_adjacency(matrix, method="row")[i]
        shares[name] = (neighbours, round(float(row[i]), 4))
    assert shares["table3"] == (["Nc", "P30", "Ps30", "T24", "T50", "W31", "htBleed", "phi"], 0.1111)
    assert shares["zhou"] == (["NRf", "Nc", "Nf", "P30", "T24", "W31", "W32", "htBleed"], 0.1111)
    assert shares["ren"] == (["NRf", "Nc", "Nf", "T24", "T50", "htBleed", "phi"], 0.125)


# -- the same rules on N-CMAPSS's 18 inputs (assumption A-50) ------------------

def test_zhou_on_ncmapss_joins_the_operating_inputs_to_every_other_node_but_never_to_each_other():
    matrix, symbols = build_zhou_adjacency("ncmapss")
    assert symbols == sensor_symbols("ncmapss")
    assert matrix.shape == (18, 18) and np.array_equal(matrix, matrix.T)
    assert not np.diag(matrix).any()
    assert adjacency_report(matrix, symbols)["is_connected"] is True
    pairs = _pairs(matrix, symbols)
    # Eq. (3) of Zhou et al. (2027) names the Mach number XM; N-CMAPSS names it Mach.
    inputs = {"alt", "Mach", "TRA", "Wf", "T2", "P2"}
    assert {"Mach" if name == "XM" else name for name in ZHOU_OPERATING_INPUTS} == inputs
    for first in inputs:
        for second in symbols:
            if second != first:
                assert (frozenset((first, second)) in pairs) is (second not in inputs)


def test_zhou_on_ncmapss_joins_the_shaft_speeds_to_everything_and_the_gas_path_by_its_coupling_sets():
    matrix, symbols = build_zhou_adjacency("ncmapss")
    pairs = _pairs(matrix, symbols)
    for speed in ("Nf", "Nc"):
        assert all(frozenset((speed, other)) in pairs for other in symbols if other != speed)
    rest = {s for s in symbols if s not in {"alt", "Mach", "TRA", "Wf", "T2", "P2", "Nf", "Nc"}}
    among_rest = {pair for pair in pairs if pair <= rest}
    # Eqs. (13) and (15): only the members N-CMAPSS measures; the chains through
    # P30 and T40, which it does not measure, are cut.
    assert among_rest == {frozenset(pair) for pair in (
        ("T24", "P21"), ("T24", "P24"), ("T30", "T24"), ("T30", "P24"), ("T48", "P40"),
        ("T50", "T48"), ("T50", "P50"), ("P24", "P21"), ("P50", "P40"))}
    assert int(matrix.sum() // 2) == 6 * 12 + 2 * 10 + 1 + 9 == 102
