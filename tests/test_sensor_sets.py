"""The two sets of 14 sensors a run can be given: the paper's, and the usual one, NRc in P15's place.

src/thesis_gnn_rul_xai/data/sensors/README.md and src/thesis_gnn_rul_xai/graph/README.md
explain both sets and the common set's sensor graph; docs/assumptions/A-44.md
records the choices.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thesis_gnn_rul_xai.config import SENSOR_SETS, PreprocessingConfig, load_config
from thesis_gnn_rul_xai.data.sensors import (
    COMMON_SENSOR_SYMBOLS,
    PAPER_SENSOR_COLUMNS,
    PAPER_SENSOR_SYMBOLS,
    SENSOR_SET_SYMBOLS,
    sensor_columns,
    sensor_symbols,
)
from thesis_gnn_rul_xai.graph.adjacency import (
    PHYSICS_ADJACENCY_ROWS,
    adjacency_report,
    build_fully_connected_adjacency,
    build_physics_adjacency,
    normalize_adjacency,
)
from thesis_gnn_rul_xai.graph.controls import (
    build_random_adjacency,
    build_rewired_adjacency,
)

ROOT = Path(__file__).resolve().parents[1]


# --- the two sets -----------------------------------------------------------


def test_the_settings_and_the_sensor_lists_name_the_same_two_sets():
    # "ncmapss" is N-CMAPSS's 18 inputs (A-47), offered on N-CMAPSS only;
    # tests/test_ncmapss.py covers it. "losses" is a battery cell's three losses (A-59) and "battery" its 14
    # voltage ranges (A-54), covered by tests/test_battery.py. The two C-MAPSS
    # sets are these.
    assert tuple(SENSOR_SET_SYMBOLS) == SENSOR_SETS == ("paper", "common", "ncmapss", "battery", "losses")
    assert sensor_symbols() == sensor_symbols("paper") == PAPER_SENSOR_SYMBOLS
    assert sensor_symbols("common") == COMMON_SENSOR_SYMBOLS
    assert sensor_columns() == PAPER_SENSOR_COLUMNS


def test_the_common_set_is_the_papers_with_nrc_in_the_place_of_p15():
    differ = [i for i, (a, b) in enumerate(zip(PAPER_SENSOR_SYMBOLS, COMMON_SENSOR_SYMBOLS, strict=True))
              if a != b]
    assert differ == [3]
    assert (PAPER_SENSOR_SYMBOLS[3], COMMON_SENSOR_SYMBOLS[3]) == ("P15", "NRc")
    # As NASA numbers its sensors: the fourteen docs/findings/F-12.md lists for
    # the survey, HAGCN and AGCTE.
    numbers = sorted(int(column.removeprefix("sensor_")) for column in sensor_columns("common"))
    assert numbers == [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]


def test_a_set_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match="sensor_set must be one of"):
        sensor_symbols("usual")
    with pytest.raises(ValueError, match="sensor_set must be one of"):
        PreprocessingConfig(sensor_set="usual")


# --- the common set's sensor graph -------------------------------------------


def test_the_common_graph_is_table_3_less_p15s_connections_plus_nrc_joined_like_nc():
    paper, paper_symbols = build_physics_adjacency()
    common, symbols = build_physics_adjacency("common")
    assert symbols == COMMON_SENSOR_SYMBOLS
    # P15 leaves with its four connections ...
    assert int(paper.sum() // 2) == 41
    assert [paper_symbols[j] for j in np.flatnonzero(paper[3])] == ["T24", "Nf", "NRf", "BPR"]
    # ... and NRc arrives joined to Nc and to the eight sensors Table 3 joins Nc to.
    nc_neighbours = [s for s, joined in zip(PAPER_SENSOR_SYMBOLS, PHYSICS_ADJACENCY_ROWS["Nc"], strict=True)
                     if joined]
    assert nc_neighbours == ["T30", "T50", "P30", "Ps30", "phi", "htBleed", "W31", "W32"]
    assert [symbols[j] for j in np.flatnonzero(common[3])] == [
        "T30", "T50", "P30", "Nc", "Ps30", "phi", "htBleed", "W31", "W32"]
    assert int(common.sum() // 2) == 41 - 4 + 9 == 46
    # No connection between two sensors both sets keep is touched.
    shared = [i for i in range(14) if i != 3]
    np.testing.assert_array_equal(common[np.ix_(shared, shared)], paper[np.ix_(shared, shared)])
    report = adjacency_report(common, symbols)
    assert report["is_connected"] and report["is_symmetric"] and not report["has_self_loops"]


@pytest.mark.parametrize("method", ["row", "symmetric"])
def test_nrc_joins_nc_and_w31_in_a_group_the_graph_layers_cannot_tell_apart(method):
    """The rescaled rows that are identical: docs/findings/F-18.md's three groups, with NRc in Nc's and P15 gone."""
    def groups(sensor_set):
        matrix, symbols = build_physics_adjacency(sensor_set)
        rescaled = normalize_adjacency(matrix, method=method)
        rows: dict[bytes, list[str]] = {}
        for i, symbol in enumerate(symbols):
            rows.setdefault(rescaled[i].tobytes(), []).append(symbol)
        return sorted(sorted(group) for group in rows.values() if len(group) > 1)

    assert groups("paper") == [["BPR", "NRf", "Nf", "P15"], ["Nc", "W31"], ["P30", "Ps30"]]
    assert groups("common") == [["BPR", "NRf", "Nf"], ["NRc", "Nc", "W31"], ["P30", "Ps30"]]


def test_the_check_of_the_wiring_adds_nrc_t24_and_nothing_else():
    common, symbols = build_physics_adjacency("common")
    check, check_symbols = build_physics_adjacency("common", "like_nc_and_t24")
    assert check_symbols == symbols
    assert [symbols[j] for j in np.flatnonzero(check[3])] == [
        "T24", "T30", "T50", "P30", "Nc", "Ps30", "phi", "htBleed", "W31", "W32"]
    added = sorted({tuple(sorted((symbols[i], symbols[j]))) for i, j in zip(*np.nonzero(check != common), strict=True)})
    assert added == [("NRc", "T24")] and np.all(check >= common)
    assert int(check.sum() // 2) == 47
    # NRc no longer shares Nc's row, so it leaves the group Nc and W31 still form.
    rescaled = normalize_adjacency(check, method="row")
    rows: dict[bytes, list[str]] = {}
    for i, symbol in enumerate(symbols):
        rows.setdefault(rescaled[i].tobytes(), []).append(symbol)
    assert sorted(sorted(group) for group in rows.values() if len(group) > 1) == [
        ["BPR", "NRf", "Nf"], ["Nc", "W31"], ["P30", "Ps30"]]


def test_the_papers_set_has_no_nrc_to_join_to_t24():
    with pytest.raises(ValueError, match="common sensor set only"):
        PreprocessingConfig(nrc_connections="like_nc_and_t24")
    with pytest.raises(ValueError, match="common sensor set only"):
        build_physics_adjacency("paper", "like_nc_and_t24")
    with pytest.raises(ValueError, match="nrc_connections must be one of"):
        PreprocessingConfig(sensor_set="common", nrc_connections="like_t24")


@pytest.mark.parametrize("seed", range(42, 47))
def test_the_common_sets_control_graphs_keep_its_46_connections_and_name_its_sensors(seed):
    common, symbols = build_physics_adjacency("common")
    random_graph, random_symbols = build_random_adjacency(seed, sensor_set="common")
    rewired, rewired_symbols = build_rewired_adjacency(seed, sensor_set="common")
    assert random_symbols == rewired_symbols == symbols
    assert int(random_graph.sum() // 2) == int(rewired.sum() // 2) == 46
    # The rewiring keeps every sensor's number of connections in the common graph.
    np.testing.assert_array_equal(rewired.sum(axis=1), common.sum(axis=1))
    assert not np.array_equal(rewired, common)
    assert build_fully_connected_adjacency(sensor_set="common")[1] == symbols


# --- the setting --------------------------------------------------------------


def test_the_papers_set_is_left_out_of_the_saved_settings_so_old_digests_still_hold(tmp_path):
    default = PreprocessingConfig()
    assert "sensor_set" not in default.to_dict()
    assert default.digest() == "818b40"
    common = replace(default, sensor_set="common")
    assert common.to_dict()["sensor_set"] == "common"
    assert common.digest() == "29b2bf"
    common.save(tmp_path / "common.yaml")
    assert load_config(tmp_path / "common.yaml").sensor_set == "common"
    default.save(tmp_path / "paper.yaml")
    assert "sensor_set" not in (tmp_path / "paper.yaml").read_text(encoding="utf-8")
    assert load_config(tmp_path / "paper.yaml").sensor_set == "paper"
    # NRc's first way of being joined is not written either, so the first runs
    # on the common set keep their digest; the check's is written and has its own.
    assert "nrc_connections" not in common.to_dict()
    check = replace(common, nrc_connections="like_nc_and_t24")
    assert check.to_dict()["nrc_connections"] == "like_nc_and_t24"
    assert check.digest() == "9d9aba"
    check.save(tmp_path / "check.yaml")
    assert load_config(tmp_path / "check.yaml").nrc_connections == "like_nc_and_t24"
    assert load_config(tmp_path / "common.yaml").nrc_connections == "like_nc"


def test_a_search_for_one_set_never_returns_a_run_on_the_other(tmp_path):
    """Without the check in find_runs a common-set run matches a search for the paper's set on every written key."""
    pytest.importorskip("torch")
    from thesis_gnn_rul_xai.training import find_runs

    searches = {
        "paper_run": PreprocessingConfig(),
        "common_run": PreprocessingConfig(sensor_set="common"),
        "check_run": PreprocessingConfig(sensor_set="common", nrc_connections="like_nc_and_t24"),
    }
    for name, settings in searches.items():
        run = tmp_path / name
        run.mkdir()
        settings.save(run / "preprocessing_config.yaml")
        pd.DataFrame({"seed": [42], "rmse": [15.0]}).to_csv(run / "results.csv", index=False)
        (run / "summary.json").write_text(
            json.dumps({"seeds": 1, "finished_utc": "20261130T000000Z"}), encoding="utf-8")
    found = {name: [run.name for run in find_runs(root=tmp_path, preprocessing=settings)]
             for name, settings in searches.items()}
    assert found == {name: [name] for name in searches}
    assert len(find_runs(root=tmp_path)) == 3


# --- on the NASA files ---------------------------------------------------------


def test_the_pipeline_gives_the_common_set_nrc_and_leaves_every_shared_number_alone(raw_dir):
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    paper = run_preprocessing(PreprocessingConfig(), data_dir=raw_dir)
    common = run_preprocessing(PreprocessingConfig(sensor_set="common"), data_dir=raw_dir)
    assert common.sensor_symbols == COMMON_SENSOR_SYMBOLS
    assert tuple(common.train.sensor_columns) == sensor_columns("common")
    np.testing.assert_array_equal(common.adjacency_raw, build_physics_adjacency("common")[0])
    # The same engines, windows and labels; the thirteen shared sensors read
    # exactly the same numbers in the same places, and only place 3 differs.
    for split in ("train", "validation", "test"):
        before, after = getattr(paper, split), getattr(common, split)
        np.testing.assert_array_equal(before.units, after.units)
        np.testing.assert_array_equal(before.targets, after.targets)
        np.testing.assert_array_equal(np.delete(before.features, 3, axis=1),
                                      np.delete(after.features, 3, axis=1))
        assert not np.array_equal(before.features[:, 3], after.features[:, 3])
    assert paper.diagnostics["kept_but_uninformative"] == ["P15"]
    assert common.diagnostics["kept_but_uninformative"] == []
    assert (paper.diagnostics["sensor_set"], common.diagnostics["sensor_set"]) == ("paper", "common")


@pytest.mark.parametrize("graph", ["complete", "correlation", "random", "rewired"])
def test_every_graph_of_the_common_set_is_built_over_its_sensors(raw_dir, graph):
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(PreprocessingConfig(sensor_set="common", graph=graph), data_dir=raw_dir)
    assert prepared.sensor_symbols == COMMON_SENSOR_SYMBOLS
    # Every pair for the complete graph; the common graph's 46 for the other three.
    assert int(prepared.adjacency_raw.sum() // 2) == (91 if graph == "complete" else 46)


@pytest.mark.parametrize("graph", ["physics", "correlation", "random", "rewired"])
def test_the_wiring_check_gives_every_graph_that_counts_connections_its_47(raw_dir, graph):
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    settings = PreprocessingConfig(sensor_set="common", nrc_connections="like_nc_and_t24", graph=graph)
    prepared = run_preprocessing(settings, data_dir=raw_dir)
    assert prepared.sensor_symbols == COMMON_SENSOR_SYMBOLS
    assert int(prepared.adjacency_raw.sum() // 2) == 47
    if graph == "rewired":
        np.testing.assert_array_equal(
            prepared.adjacency_raw.sum(axis=1),
            build_physics_adjacency("common", "like_nc_and_t24")[0].sum(axis=1))


def test_the_control_graphs_given_the_engineering_graph_are_the_ones_drawn_without_it():
    """The pipeline now hands the controls its engineering graph; for the first wiring nothing it draws changes."""
    common = build_physics_adjacency("common")[0]
    for seed in range(42, 47):
        np.testing.assert_array_equal(
            build_random_adjacency(seed, n_edges=int(common.sum() // 2), sensor_set="common")[0],
            build_random_adjacency(seed, sensor_set="common")[0])
        np.testing.assert_array_equal(
            build_rewired_adjacency(seed, adjacency=common, sensor_set="common")[0],
            build_rewired_adjacency(seed, sensor_set="common")[0])


def test_the_training_script_records_the_set_and_its_sensors(raw_dir, tmp_path):
    """One pass on one seed: summary.json and every graph.json name NRc, and the settings saved say so."""
    pytest.importorskip("torch")
    finished = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train.py"), "--sensor-set", "common", "--epochs", "1",
         "--data-dir", str(raw_dir), "--device", "cpu", "--quiet", "--output", str(tmp_path / "run")],
        capture_output=True, text=True, timeout=600,
    )
    assert finished.returncode == 0, finished.stderr
    summary = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    assert summary["sensor_set"] == "common" == summary["preprocessing"]["sensor_set"]
    assert summary["nrc_connections"] == "like_nc" and "nrc_connections" not in summary["preprocessing"]
    assert summary["sensors"] == list(COMMON_SENSOR_SYMBOLS)
    assert load_config(tmp_path / "run" / "preprocessing_config.yaml").sensor_set == "common"
    graph = json.loads((tmp_path / "run" / "seed_42" / "graph.json").read_text(encoding="utf-8"))
    assert len(graph["connections"]) == 46 and ["NRc", "Nc"] in graph["connections"]
