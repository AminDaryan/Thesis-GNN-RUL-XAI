"""The battery cells: the windows, the simulation's equations, which cells are kept, and the answer key."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis_gnn_rul_xai.config import PreprocessingConfig
from thesis_gnn_rul_xai.data import battery
from thesis_gnn_rul_xai.data.datasets import BATTERY, dataset_of_subset
from thesis_gnn_rul_xai.data.sensors import (
    BATTERY_LOSS_SYMBOLS,
    BATTERY_SENSOR_SYMBOLS,
    BATTERY_WINDOW_EDGES,
)
from thesis_gnn_rul_xai.data.windowing import WindowedDataset
from thesis_gnn_rul_xai.docsite import playground
from thesis_gnn_rul_xai.explain.battery_truth import (
    agreement,
    cause_effects,
    last_windows,
    named_causes,
)
from thesis_gnn_rul_xai.graph.adjacency import (
    build_fully_connected_adjacency,
    normalize_adjacency,
)
from thesis_gnn_rul_xai.graph.battery import (
    build_plating_adjacency,
    build_voltage_adjacency,
)

# The values the published file scans, and its own worked example: path 23,000.
PARAMETERS = {
    "p1": np.array([0.007, 0.01, 0.013, 0.017, 0.021, 0.027, 0.034, 0.048, 0.06]),
    "p2": np.array([1e6, 500, 300]), "p3": np.array([600, 1200, 1800]),
    "p4": np.array([0.001, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.0375, 0.05, 0.07]),
    "p5": np.array([1e6, 1000, 750]),
    "p6": np.array([0.001, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.0375, 0.05, 0.07]),
    "p7": np.array([1e6, 1000, 750]), "p8": np.array([100, 50, 0]),
}
EXAMPLE = np.array([[2, 1, 2, 2, 1, 9, 3, 2]])


def test_the_equations_reproduce_the_published_example():
    losses = battery.losses_over_time(EXAMPLE, np.array([0, 100, 200, 600]), PARAMETERS)[0]
    np.testing.assert_allclose(losses[:, 0], [0, 3.0434, 6.0966, 18.4404], atol=1e-3)
    np.testing.assert_allclose(losses[:, 1], [0, 0.5001, 1.0002, 3.0006], atol=1e-3)
    np.testing.assert_allclose(losses[:, 2], [0, 5.1426, 10.3056, 31.2255], atol=1e-3)


def test_a_cause_switched_off_is_gone_and_the_plating_goes_with_the_negative_electrode():
    without = battery.losses_over_time(EXAMPLE, np.array([600]), PARAMETERS, (True, True, False))[0, 0]
    assert without[2] == 0
    assert without[0] == pytest.approx(0.01 * 600, abs=1e-2)      # only its own lithium loss is left


def test_impossible_plating_has_no_equation():
    level3 = EXAMPLE.copy()
    level3[0, 7] = 3
    assert np.isnan(battery.losses_over_time(level3, np.array([600]), PARAMETERS)[0, 0, 0])


def test_the_windows_cover_the_whole_curve_and_add_up():
    charge = np.random.default_rng(0).integers(0, 400, size=(5, len(battery._FINE_EDGES) - 1))
    windows = battery.window_charges(charge)
    assert windows.shape == (5, 14) == (5, len(BATTERY_SENSOR_SYMBOLS))
    np.testing.assert_allclose(windows.sum(axis=1), charge.sum(axis=1) / 500, rtol=1e-6)
    assert (BATTERY_WINDOW_EDGES[0], BATTERY_WINDOW_EDGES[-1]) == (battery._FINE_EDGES[0], battery._FINE_EDGES[-1])


def test_a_curve_is_reduced_to_the_charge_between_voltages():
    voltage = np.full((1, 1001), np.nan, dtype=np.float32)
    voltage[0, :501] = np.linspace(3.0, 4.0, 501)                 # 50 % of the capacity, spread evenly over 1 V
    charge = battery._reduce_curves(voltage)[0] / 500
    assert charge.sum() == pytest.approx(50.0, abs=0.01)
    inside = charge[(battery._FINE_EDGES[:-1] > 3.0) & (battery._FINE_EDGES[1:] < 4.0)]
    np.testing.assert_allclose(inside, 0.5, atol=0.01)
    voltage[0, 100] = np.nan
    with pytest.raises(ValueError, match="gap"):
        battery._reduce_curves(voltage)


def test_the_graph_is_one_chain_of_neighbours():
    matrix, symbols = build_voltage_adjacency()
    assert symbols == BATTERY_SENSOR_SYMBOLS
    assert matrix.sum() == 26
    assert all(matrix[i, j] == (abs(i - j) == 1) for i in range(14) for j in range(14))


def test_the_three_losses_are_joined_as_the_plating_equations_join_them():
    matrix, symbols = build_plating_adjacency()
    assert symbols == BATTERY_LOSS_SYMBOLS == ("LLI", "LAMPE", "LAMNE")
    assert matrix.tolist() == [[0, 0, 1], [0, 0, 1], [1, 1, 0]]
    # Joining all three would leave one number for three nodes (A-60).
    assert np.linalg.matrix_rank(normalize_adjacency(matrix, method="row")) == 3
    everything, _ = build_fully_connected_adjacency(3)
    assert np.linalg.matrix_rank(normalize_adjacency(everything, method="row")) == 1


def test_a_cells_losses_follow_from_its_stored_parameters():
    values = {f"p{n}": PARAMETERS[f"p{n}"][EXAMPLE[0, n - 1] - 1] for n in range(1, 9)}
    cells = pd.DataFrame([{"unit": 7, **values}, {"unit": 9, **values, "p4": 0.07, "p8": 100}])
    units, cycles = np.array([9, 7, 7]), np.array([200, 600, 100])
    found = battery.cell_losses(cells, units, cycles)
    expected = battery.losses_over_time(EXAMPLE, np.array([100, 600]), PARAMETERS)[0]
    np.testing.assert_allclose(found[[2, 1]], expected)
    np.testing.assert_allclose(found[0, 1], 14.0, atol=1e-3)      # 200 cycles at 0.07 %
    assert battery.cell_losses(cells, units, cycles, (True, True, False))[:, 2].tolist() == [0, 0, 0]


def test_missing_files_say_where_to_get_them(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"data\.mendeley\.com/datasets/pb5xpv8z5r"):
        battery.find_battery_files(tmp_path)


def test_a_file_that_is_not_the_published_one_is_refused(tmp_path):
    path = tmp_path / battery.DUTY_FILE
    path.write_bytes(b"cut short")
    with pytest.raises(ValueError, match="not the published file"):
        battery._check_published({battery.DUTY_FILE: path})


def test_the_dataset_is_offered_with_its_own_settings():
    assert dataset_of_subset("NMC811") == "battery"
    config = PreprocessingConfig(subset="NMC811", sensor_set="battery", graph="voltage", **BATTERY.defaults)
    assert config.dataset == "battery"
    with pytest.raises(ValueError):
        PreprocessingConfig(subset="NMC811", sensor_set="battery", graph="physics")
    with pytest.raises(ValueError):
        PreprocessingConfig(subset="FD001", graph="voltage")
    # Each of the two sets of inputs takes its own graph only.
    assert PreprocessingConfig(subset="NMC811", sensor_set="losses", graph="plating", **BATTERY.defaults)
    for sensor_set, graph in (("losses", "voltage"), ("battery", "plating")):
        with pytest.raises(ValueError):
            PreprocessingConfig(subset="NMC811", sensor_set=sensor_set, graph=graph)
    offered = playground.options()["datasets"]["battery"]
    assert offered["defaults"] == {"window_size": 3, "smoothing": False, "rul_max": 2500}
    assert offered["spatials"] == ["gcn", "none"]
    assert (offered["nodes"], offered["graphs"]) == (3, ["plating", "complete"])
    settings = playground.validate_settings(
        {"dataset": "battery", "subset": "NMC811", "graph": "plating", "window_size": 3, "rul_max": 2500,
         "smoothing": False})
    steps = str(playground.stage_detail("temporal", settings))
    assert "engine" not in steps and "sensor " not in steps and "3 check-ups" in steps


def test_the_last_window_of_each_cell_is_found():
    windows = WindowedDataset(features=np.zeros((4, 14, 3), np.float32), targets=np.zeros(4),
                              units=np.array([7, 5, 7, 5]), end_cycles=np.array([800, 400, 600, 600]),
                              sensor_columns=BATTERY_SENSOR_SYMBOLS)
    assert last_windows(windows).tolist() == [3, 0]


def test_an_explanation_is_matched_to_the_cause_whose_order_it_has():
    rng = np.random.default_rng(1)
    expected = pd.DataFrame(rng.permuted(np.tile(np.arange(14.0), (3, 1)), axis=1), index=list(battery.CAUSES),
                            columns=list(BATTERY_SENSOR_SYMBOLS))
    scores = agreement(-expected.to_numpy() ** 2, expected)       # only the order of the sizes counts
    np.testing.assert_allclose(np.diag(scores), 1.0)
    assert named_causes(scores, np.array(battery.CAUSES))["average"] == 1.0


def test_the_cause_taken_out_is_the_one_the_network_acts_on():
    shifts = np.zeros((2, 14, 3, 3))
    shifts[:, 4, :, 1] = -1.0                                     # only the second cause moved range 4
    effects = cause_effects(lambda x: 10 * x[:, 4, -1], np.zeros((2, 14, 3), np.float32), shifts)
    np.testing.assert_allclose(effects, [[0, 10, 0], [0, 10, 0]])
