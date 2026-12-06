"""N-CMAPSS: the reader, the pipeline that adapts to it, and the settings that refuse what it cannot take.

No real N-CMAPSS file is in this repository (data/raw/README.md). Most tests
here build a small file inside pytest's temporary folder, laid out as Table 3
of Arias Chao et al. (2021) names its keys, with invented numbers. It checks
that the code reads that layout correctly; it says nothing about engines, and
no number computed from it is a result. One test reads no file at all: it
checks what a missing h5py says. The last test reads the real DS01 file when it
is present and is skipped otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

h5py = pytest.importorskip("h5py")

from thesis_gnn_rul_xai.config import PreprocessingConfig  # noqa: E402
from thesis_gnn_rul_xai.data import ncmapss  # noqa: E402
from thesis_gnn_rul_xai.data.datasets import NCMAPSS, dataset_of_subset  # noqa: E402
from thesis_gnn_rul_xai.data.ncmapss import (  # noqa: E402
    AUXILIARY,
    HEALTH_PARAMETERS,
    find_subset_file,
    load_ncmapss_subset,
    read_flights,
)
from thesis_gnn_rul_xai.data.sensors import (  # noqa: E402
    NCMAPSS_FLIGHT_CONDITIONS,
    NCMAPSS_MEASUREMENTS,
    NCMAPSS_SENSOR_SYMBOLS,
)

W_SYMBOLS = [s.symbol for s in NCMAPSS_FLIGHT_CONDITIONS]
XS_SYMBOLS = [s.symbol for s in NCMAPSS_MEASUREMENTS]


def _write_file(path: Path, *, dev_units=(1, 2, 3, 4, 5, 6), test_units=(7, 8),
                xs_names: list[str] | None = None, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Write a small file in the Table 3 layout and return its rows as tables, for checking."""
    rng = np.random.default_rng(seed)
    # The measured sensors are stored in reverse order, so a reader that took
    # columns by position instead of by name would mix them up.
    xs_names = xs_names or XS_SYMBOLS[::-1]
    stored = {}
    with h5py.File(path, "w") as handle:
        for split, units in (("dev", dev_units), ("test", test_units)):
            rows = []
            for unit in units:
                flights = int(rng.integers(40, 50))
                for cycle in range(1, flights + 1):
                    for _ in range(int(rng.integers(3, 7))):
                        rows.append({
                            **{s: rng.normal() for s in W_SYMBOLS},
                            **{s: rng.normal() + 0.05 * cycle for s in XS_SYMBOLS},
                            **dict.fromkeys(HEALTH_PARAMETERS, -0.001 * cycle),
                            "unit": unit, "cycle": cycle, "Fc": 1 + unit % 3,
                            "hs": float(cycle < flights // 2), "rul": flights - cycle,
                        })
            table = pd.DataFrame(rows)
            stored[split] = table
            handle[f"W_{split}"] = table[W_SYMBOLS].to_numpy()
            handle[f"X_s_{split}"] = table[[s for s in xs_names if s in table]].to_numpy()
            handle[f"X_v_{split}"] = np.zeros((len(table), 14))
            handle[f"T_{split}"] = table[list(HEALTH_PARAMETERS)].to_numpy()
            handle[f"Y_{split}"] = table[["rul"]].to_numpy(dtype=float)
            handle[f"A_{split}"] = table[list(AUXILIARY)].to_numpy(dtype=float)
        handle["W_var"] = np.array([s.encode() for s in W_SYMBOLS])
        handle["X_s_var"] = np.array([s.encode() for s in xs_names])
        handle["X_v_var"] = np.array([f"v{i}".encode() for i in range(14)])
        handle["T_var"] = np.array([t.encode() for t in HEALTH_PARAMETERS])
        handle["A_var"] = np.array([a.encode() for a in AUXILIARY])
    return stored


@pytest.fixture
def raw_dir(tmp_path: Path) -> tuple[Path, dict[str, pd.DataFrame]]:
    folder = tmp_path / "raw" / "ncmapss"
    folder.mkdir(parents=True)
    stored = _write_file(folder / "N-CMAPSS_DS01-005.h5")
    return tmp_path / "raw", stored


# -- the reader ---------------------------------------------------------------

def test_each_flight_becomes_the_mean_of_its_samples(raw_dir):
    folder, stored = raw_dir
    development, test = read_flights(find_subset_file("DS01", folder))
    expected = stored["dev"].groupby(["unit", "cycle"])[[*W_SYMBOLS, *XS_SYMBOLS]].mean().reset_index()
    got = development.inputs.sort_values(["unit", "cycle"]).reset_index(drop=True)
    assert len(got) == len(expected)
    for symbol in (*W_SYMBOLS, *XS_SYMBOLS):
        np.testing.assert_allclose(got[symbol].to_numpy(), expected[symbol].to_numpy(), rtol=1e-12)
    first_label = stored["dev"].groupby(["unit", "cycle"])["rul"].first().to_numpy()
    np.testing.assert_array_equal(got["rul"].to_numpy(), first_label)
    assert set(test.inputs["unit"]) == {7, 8}


def test_the_answer_key_never_reaches_the_input_table(raw_dir):
    folder, _ = raw_dir
    data = load_ncmapss_subset("DS01", data_dir=folder)
    hidden = {*HEALTH_PARAMETERS, "hs", "Fc"}
    for table in (data.train, data.test):
        assert not hidden & set(table.columns)
        assert set(table.columns) == {"unit", "cycle", *W_SYMBOLS, *XS_SYMBOLS, "rul"}
    assert hidden <= set(data.health.columns)
    assert len(data.health) == len(data.train) + len(data.test)


def test_a_file_with_a_wrong_variable_name_is_refused(tmp_path):
    names = XS_SYMBOLS.copy()
    names[0] = "fuel_flow"
    path = tmp_path / "N-CMAPSS_DS01-005.h5"
    with h5py.File(path, "w") as handle:
        handle["W_var"] = np.array([s.encode() for s in W_SYMBOLS])
        handle["X_s_var"] = np.array([s.encode() for s in names])
        handle["T_var"] = np.array([t.encode() for t in HEALTH_PARAMETERS])
        handle["A_var"] = np.array([a.encode() for a in AUXILIARY])
    with pytest.raises(ValueError, match="X_s_var"):
        read_flights(path)


def test_the_result_does_not_depend_on_the_block_size(raw_dir, monkeypatch):
    folder, _ = raw_dir
    path = find_subset_file("DS01", folder)
    whole, _ = read_flights(path)
    # Blocks of 7 rows split almost every flight between two blocks.
    monkeypatch.setattr(ncmapss, "_BLOCK_ROWS", 7)
    blocked, _ = read_flights(path)
    pd.testing.assert_frame_equal(whole.inputs, blocked.inputs, rtol=1e-12)
    pd.testing.assert_frame_equal(whole.health, blocked.health, rtol=1e-12)


def test_the_cache_is_used_only_for_the_same_file(raw_dir, tmp_path, monkeypatch):
    folder, _ = raw_dir
    cache = tmp_path / "cache"
    first = load_ncmapss_subset("DS01", data_dir=folder, cache_dir=cache)
    assert list(cache.glob("*_source.json"))

    calls = []
    monkeypatch.setattr(ncmapss, "read_flights", lambda path: calls.append(path) or 1 / 0)
    again = load_ncmapss_subset("DS01", data_dir=folder, cache_dir=cache)
    assert not calls
    pd.testing.assert_frame_equal(first.train, again.train, check_dtype=False)

    # A changed file is read afresh.
    _write_file(find_subset_file("DS01", folder), seed=1)
    with pytest.raises(ZeroDivisionError):
        load_ncmapss_subset("DS01", data_dir=folder, cache_dir=cache)
    assert calls


def test_an_engine_in_both_splits_stops_the_load(tmp_path):
    _write_file(tmp_path / "N-CMAPSS_DS01-005.h5", dev_units=(1, 2), test_units=(2, 3))
    with pytest.raises(ValueError, match="both the development and the test split"):
        load_ncmapss_subset("DS01", data_dir=tmp_path)


def test_the_file_is_found_by_its_own_name_only(tmp_path):
    (tmp_path / "N-CMAPSS_DS08a-009.h5").touch()
    with pytest.raises(FileNotFoundError, match="phm-datasets"):
        find_subset_file("DS08b", tmp_path)
    assert find_subset_file("DS08a", tmp_path).name == "N-CMAPSS_DS08a-009.h5"
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "N-CMAPSS_DS08a-009.h5").touch()
    with pytest.raises(FileNotFoundError, match="More than one"):
        find_subset_file("DS08a", tmp_path)


# -- the pipeline -------------------------------------------------------------

@pytest.fixture
def prepared(raw_dir, tmp_path, monkeypatch):
    from thesis_gnn_rul_xai.data import pipeline

    folder, stored = raw_dir
    # The reader's cache goes to the temporary folder, never to data/processed/.
    monkeypatch.setattr(pipeline, "processed_data_dir", lambda: tmp_path / "processed")
    config = PreprocessingConfig(subset="DS01", sensor_set="ncmapss", graph="correlation",
                                 window_size=30)
    return pipeline.run_preprocessing(config, data_dir=folder), stored


def test_the_network_gets_the_18_inputs_in_order(prepared):
    data, _ = prepared
    assert data.sensor_symbols == NCMAPSS_SENSOR_SYMBOLS
    assert data.train.features.shape[1:] == (18, 30)
    assert data.adjacency_raw.shape == (18, 18)


def test_every_window_of_every_test_engine_is_scored(prepared):
    data, stored = prepared
    flights = stored["test"].groupby("unit")["cycle"].max()
    assert len(data.test) == int((flights - 30 + 1).clip(lower=0).sum())


def test_the_correlation_graph_has_the_paper_graphs_41_connections(prepared):
    data, _ = prepared
    assert int(data.adjacency_raw.sum() // 2) == 41
    assert data.diagnostics["dataset"] == "ncmapss"


def test_the_zhou_graph_reaches_the_network_on_ncmapss(raw_dir, tmp_path, monkeypatch):
    from thesis_gnn_rul_xai.data import pipeline
    from thesis_gnn_rul_xai.graph.published import build_zhou_adjacency

    folder, _ = raw_dir
    monkeypatch.setattr(pipeline, "processed_data_dir", lambda: tmp_path / "processed")
    config = PreprocessingConfig(subset="DS01", sensor_set="ncmapss", graph="zhou", window_size=30)
    data = pipeline.run_preprocessing(config, data_dir=folder)
    np.testing.assert_array_equal(data.adjacency_raw, build_zhou_adjacency("ncmapss")[0])
    assert data.diagnostics["graph"]["n_edges"] == 102
    assert data.diagnostics["graph_kind"] == "zhou"


def test_the_playground_offers_the_labelled_graph_layers_only_where_a_graph_carries_labels():
    from thesis_gnn_rul_xai.docsite.playground import commands

    datasets = commands.options()["datasets"]
    # The paper's physics graph carries labels on C-MAPSS (A-46) and the zhou
    # graph on both datasets (A-51), so both offer them.
    assert datasets["cmapss"]["spatials"] == ["gcn", "none", "rgcn"]
    assert datasets["ncmapss"]["spatials"] == ["gcn", "none", "rgcn"]
    assert (datasets["cmapss"]["nodes"], datasets["ncmapss"]["nodes"]) == (14, 18)


def test_the_playground_takes_labelled_graph_layers_on_ncmapss_with_the_zhou_graph_only():
    from thesis_gnn_rul_xai.docsite import playground

    base = {"dataset": "ncmapss", "subset": "DS01", "normalization": "zscore", "spatial": "rgcn"}
    assert playground.validate_settings({**base, "graph": "zhou"})["graph"] == "zhou"
    for graph in ("complete", "correlation"):
        with pytest.raises(playground.SettingsError, match="need the zhou graph"):
            playground.validate_settings({**base, "graph": graph})


def test_a_missing_h5py_names_the_python_to_install_it_into(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError) as refused:
        read_flights(tmp_path / "N-CMAPSS_DS02-006.h5")
    message = str(refused.value)
    assert sys.executable in message
    assert "-m pip install h5py" in message
    assert "data/processed/ncmapss/" in message


# -- the settings -------------------------------------------------------------

def test_the_subset_decides_the_dataset():
    assert dataset_of_subset("DS04") == "ncmapss"
    assert dataset_of_subset("FD001") == "cmapss"
    assert PreprocessingConfig(subset="DS01", sensor_set="ncmapss", graph="complete").dataset == "ncmapss"
    assert "dataset" not in PreprocessingConfig().to_dict()


@pytest.mark.parametrize("change", [
    {"graph": "physics"},
    {"sensor_set": "paper"},
    {"normalization": "minmax_per_condition"},
])
def test_settings_ncmapss_cannot_take_are_refused(change):
    settings = {"subset": "DS01", "sensor_set": "ncmapss", "graph": "complete", **change}
    with pytest.raises(ValueError, match="N-CMAPSS"):
        PreprocessingConfig(**settings)


def test_the_ncmapss_sensor_set_is_refused_on_cmapss():
    with pytest.raises(ValueError, match="C-MAPSS"):
        PreprocessingConfig(subset="FD001", sensor_set="ncmapss")


def test_the_playground_checks_dataset_and_subset_agree():
    from thesis_gnn_rul_xai.docsite import playground

    settings = playground.validate_settings({"dataset": "ncmapss", "subset": "DS01", "graph": "complete"})
    assert settings["dataset"] == "ncmapss"
    with pytest.raises(playground.SettingsError, match="not a sub-dataset"):
        playground.validate_settings({"dataset": "ncmapss", "subset": "FD001", "graph": "complete"})
    with pytest.raises(playground.SettingsError, match="N-CMAPSS cannot take"):
        playground.validate_settings({"dataset": "ncmapss", "subset": "DS01", "graph": "physics"})


def test_every_ncmapss_subset_is_offered_and_described():
    assert set(NCMAPSS.subsets) == set(ncmapss.SUBSET_DESCRIPTION)
    assert ncmapss.EXPECTED_UNITS["DS01"] == 10


# -- the real file, when it is there --------------------------------------------

def test_the_real_ds01_file_matches_the_dataset_paper():
    from thesis_gnn_rul_xai.utils.paths import raw_data_dir

    try:
        path = find_subset_file("DS01", raw_data_dir())
    except FileNotFoundError:
        pytest.skip("The real N-CMAPSS DS01 file is not in data/raw/ncmapss/.")
    if path.stat().st_size < 100_000_000:
        pytest.skip(f"{path.name} is too small to be NASA's file.")
    development, test = read_flights(path)
    # Table 2 of Arias Chao et al. (2021): DS01 holds 10 engines.
    assert development.inputs["unit"].nunique() + test.inputs["unit"].nunique() == 10
