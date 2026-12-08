"""The worked examples that need PyTorch. See test_examples.py for the rest.

These used to be doctests inside models/layers.py, models/estgnn.py and
explain/shap.py. They were moved here when the explanation was moved into the
folder README files. Without PyTorch installed they skip rather than fail.
"""

from __future__ import annotations

from math import comb, factorial

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from thesis_gnn_rul_xai.explain.shap import coalition_weights
from thesis_gnn_rul_xai.graph.adjacency import (
    build_physics_adjacency,
    normalize_adjacency,
)
from thesis_gnn_rul_xai.models import (
    ESTGNN,
    GraphConvolution,
    LastCycle,
    LSTMStage,
    MeanWindow,
    TCNStage,
    WindowSummary,
)

# --- models/layers.py ---------------------------------------------------


def test_example_architecture_overview_follows_a_real_fd001_window(raw_dir):
    """The illustrated sizes and learned counts agree with a real window's path."""
    import xml.etree.ElementTree as ET

    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.docsite.figures import render_figure

    config = PreprocessingConfig()
    prepared = run_preprocessing(config, data_dir=raw_dir)
    model = ESTGNN(prepared.adjacency_normalized, window_size=config.window_size)
    with torch.no_grad():
        numbers = model.temporal(torch.from_numpy(prepared.train.features[:1]))
        shapes = [tuple(numbers.shape[1:])]
        for layer in model.graph_layers:
            numbers = torch.relu(layer(numbers, model.adjacency))
            shapes.append(tuple(numbers.shape[1:]))
        numbers = numbers.flatten(start_dim=1)
        shapes.append(tuple(numbers.shape[1:]))
        numbers = torch.relu(model.fc1(numbers))
        shapes.append(tuple(numbers.shape[1:]))
        numbers = torch.sigmoid(model.fc2(numbers))
        shapes.append(tuple(numbers.shape[1:]))
    illustrated = ET.fromstring('<div>' + render_figure('architecture-overview') + '</div>')
    layers = illustrated.findall('.//*[@data-architecture-layer]')
    assert [layer.attrib['data-shape'] for layer in layers] == [
        '(' + ', '.join(map(str, shape)) + ')' for shape in shapes
    ]
    summary = model.layer_summary()
    expected_counts = [row['parameters'] for row in summary]
    assert [int(layer.attrib['data-parameters']) for layer in layers] == expected_counts
    assert sum(expected_counts) == model.count_parameters()
    assert shapes[3] == (14, 32) and shapes[4] == (14 * 32,)
    assert 'Only some entries' in ''.join(illustrated.itertext())
    matrix, symbols = build_physics_adjacency()
    expected_edges = {f'{symbols[a]} {symbols[b]}' for a in range(len(symbols))
                      for b in range(a + 1, len(symbols)) if matrix[a, b] or matrix[b, a]}
    for layer in layers[1:4]:
        assert {node.attrib['data-sensor'] for node in layer.findall('.//*[@data-sensor]')} == set(symbols)
        assert {edge.attrib['data-graph-edge'] for edge in layer.findall('.//*[@data-graph-edge]')} == expected_edges
        assert 'ReLU' in ''.join(layer.itertext())
    assert 'ReLU' in ''.join(layers[-2].itertext())
    assert 'Sigmoid' in ''.join(layers[-1].itertext())


def test_example_documentation_trace_reaches_the_saved_models_prediction():
    """The displayed arithmetic uses one real training window and the saved weights."""
    from thesis_gnn_rul_xai.docsite.worked_example import draw, trace

    try:
        example = trace()
    except FileNotFoundError:
        pytest.skip("The named stored run and FD001 files are required.")
    assert example["raw"][:3] == [641.82, 642.15, 642.35]
    assert example["last_cycle"] == 192
    assert (example["start"], example["end"]) == (1, 30)
    assert example["target"] == min(192 - example["end"], example["ceiling"])
    assert example["prediction"] == pytest.approx(example["reference"], abs=1e-6)
    assert example["steps"][0]["output"][0] == pytest.approx(example["scaled"][-1], abs=1e-6)
    assert len(example["steps"][5]["terms"]) == example["steps"][5]["input_shape"][-1]
    assert len(example["temporal_values"]) == 14
    for sensor in example["sensor_examples"]:
        alpha = sensor["alpha"]
        assert sensor["smoothed"][0] == sensor["raw"][0]
        for i in (1, 2):
            assert sensor["smoothed"][i] == pytest.approx(
                alpha * sensor["raw"][i] + (1 - alpha) * sensor["smoothed"][i - 1])
        assert sensor["scaled"] == pytest.approx(
            (np.array(sensor["smoothed"]) - sensor["mean"]) / sensor["spread"])
    for step in example["steps"]:
        for term in step["terms"]:
            assert term["product"] == pytest.approx(term["input"] * term["multiplier"], abs=1e-6)
        for addition in step["sums"]:
            for term in addition["terms"]:
                assert term["product"] == pytest.approx(term["input"] * term["multiplier"], abs=1e-6)
            assert sum(term["product"] for term in addition["terms"]) + addition["offset"] == pytest.approx(
                addition["total"], abs=2e-5)
    html = draw()
    assert example["run"] in html
    assert "Separate capped answer" in html


def test_example_engine_connections_come_from_the_selected_saved_network(tmp_path):
    """The correlation graph drawn over the engine equals the saved seed's matrix."""
    from pathlib import Path

    from thesis_gnn_rul_xai.data.sensors import PAPER_SENSOR_SYMBOLS
    from thesis_gnn_rul_xai.docsite.playground.runs import _explanation_edges

    root = Path(__file__).resolve().parents[1]
    saved = next(iter(sorted((root / "reports").glob("fd*correlation*/seed_*/model.pt"))), None)
    if saved is None:
        pytest.skip("A stored run on a correlation graph is needed for this example.")
    seed = int(saved.parent.name.removeprefix("seed_"))
    edges = _explanation_edges(saved.parents[1], {"seed": seed})
    matrix = torch.load(saved, map_location="cpu", weights_only=True)["adjacency"].numpy()
    symbols = PAPER_SENSOR_SYMBOLS
    expected = [[a, b] for i, a in enumerate(symbols) for j, b in enumerate(symbols)
                if i < j and (matrix[i, j] != 0 or matrix[j, i] != 0)]
    assert edges == expected
    physics, _ = build_physics_adjacency()
    assert any((matrix[i, j] != 0) != (physics[i, j] != 0)
               for i in range(len(symbols)) for j in range(i + 1, len(symbols)))
    assert _explanation_edges(tmp_path, {"seed": seed}) is None
    assert _explanation_edges(saved.parents[1], {}) is None


def test_example_graph_convolution():
    """Two sensors joined by one edge, with a weight of 1, so each ends up
    holding the average of the two: (2 + 4) / 2."""
    layer = GraphConvolution(1, 1)
    with torch.no_grad():
        layer.weight.fill_(1.0)

    adjacency = torch.tensor(normalize_adjacency([[0.0, 1.0], [1.0, 0.0]]))
    features = torch.tensor([[[2.0], [4.0]]])

    assert layer(features, adjacency).squeeze().tolist() == [3.0, 3.0]


# --- models/estgnn.py ---------------------------------------------------


def test_example_estgnn():
    """Build the network on the paper's own graph, push four examples through
    it, and confirm its count: Table 4's five weight matrices, 61,600, plus the
    129 offsets Equations 12 and 13 print for the two dense layers."""
    raw, _ = build_physics_adjacency()
    model = ESTGNN(normalize_adjacency(raw))

    batch = torch.zeros(4, 14, 1)

    assert model(batch).shape == torch.Size([4])
    assert sum(p.numel() for p in model.parameters()) == 61729

    # Table 4's five weight matrices, then the two offsets of Equations 12 and 13.
    sizes = {name: p.numel() for name, p in model.named_parameters()}
    weights = [sizes[f"graph_layers.{i}.weight"] for i in range(3)] + [sizes["fc1.weight"], sizes["fc2.weight"]]
    assert weights == [1 * 32, 32 * 64, 64 * 32, 448 * 128, 128 * 1] and sum(weights) == 61_600
    assert [sizes["fc1.bias"], sizes["fc2.bias"]] == [128, 1] and len(sizes) == 7
    assert 61_600 + 128 + 1 == 61_729


# --- models/config.py ---------------------------------------------------


def test_example_a_run_name_gets_six_characters_that_change_with_any_network_setting():
    """Why a run directory name ends in something like `net4e49f2`, and how it is made.

    The problem: two runs that differ only in, say, the width of the first fully
    connected layer must never get the same directory name, or the second would
    be mistaken for the first. Spelling every setting out in the name would make
    it hundreds of characters long.

    The answer is a short fingerprint of all the settings together, made in
    three steps:

    1. Write every setting of the network out as one line of text. A
       `ModelConfig` is the object holding those settings. The keys are put in
       alphabetical order so the same settings always give the same line,
       whatever order they were typed in.
    2. Feed that line to SHA-256, a standard function that turns any text into
       64 hexadecimal characters. The same text always gives the same 64; text
       that differs by one character gives 64 unrelated ones.
    3. Keep the first six.

    Below, the default settings give "4e49f2". Changing one setting, the first
    fully connected layer from 128 numbers wide to 64, gives "f98ee3": a
    different fingerprint, so a different directory.
    """
    import hashlib
    import json

    from thesis_gnn_rul_xai.models import ModelConfig

    default = ModelConfig()

    # Step 1: the settings as one line of text, keys in alphabetical order.
    text = json.dumps(default.to_dict(), sort_keys=True)
    assert text == (
        '{"fc_hidden": 128, "gcn_bias": false, "gcn_hidden": [32, 64, 32], '
        '"shared_across_sensors": false, "temporal": "last_cycle", '
        '"temporal_hidden": 32, "temporal_out_features": 1}'
    )

    # Steps 2 and 3: SHA-256 of that text, first six characters. digest() is
    # the method that does both, and it gives the same answer as doing it by hand.
    by_hand = hashlib.sha256(text.encode("utf-8")).hexdigest()[:6]
    assert by_hand == default.digest() == "4e49f2"

    # One setting changed, the fingerprint changed.
    assert ModelConfig(fc_hidden=64).digest() == "f98ee3"


def test_example_load_model_config_names_the_unknown_key(tmp_path):
    from thesis_gnn_rul_xai.models import ModelConfig, load_model_config

    saved = ModelConfig().save(tmp_path / "model_config.yaml")
    assert load_model_config(saved) == ModelConfig()

    (tmp_path / "bad.yaml").write_text("temporal: lstm\nhidden: 64\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Unknown model setting\(s\) in .*bad\.yaml: \['hidden'\]"):
        load_model_config(tmp_path / "bad.yaml")


def test_example_how_many_numbers_the_network_learns_with_each_temporal_stage():
    """The same graph layers, four different first stages, and what each costs.

    "Learns" means the numbers training adjusts: the entries of the weight
    matrices and biases. `count_parameters()` adds them up. Every model below is
    built on the paper's sensor graph, for windows of 30 cycles.

    The temporal stage sits in front of the graph layers and decides what each
    sensor hands to the first one, which is called W(1). W(1) is a table of
    multipliers with one row per number a sensor hands over and one column per
    output (32 columns, from Table 4). So it is 1 x 32 = 32 multipliers when
    each sensor hands over one number, and 30 x 32 = 960 when it hands over 30.

    - last_cycle keeps the most recent of the 30 readings. It learns nothing
      and hands over one number: 61,729 in all.
    - mean_window averages the 30 readings. It also learns nothing and hands
      over one number, so it is the same 61,729.
    - lstm is the paper's stage: 14 recurrent networks, one per sensor. Each
      has 4,480 learned numbers (its four gates each hold 32 weights for the
      input, 32 x 32 for the previous state and two sets of 32 biases:
      4 x 1,120). Then 33 more turn its 32 outputs into one number
      (32 weights and 1 bias). 61,729 + 14 x 4,480 + 33 = 124,482.
    - raw_window learns nothing but hands over all 30 readings, so W(1) grows
      from 32 multipliers to 960: 61,729 - 32 + 960 = 62,657.
    - window_summary learns nothing and hands over three numbers, so W(1) is
      3 x 32 = 96 multipliers: 61,729 - 32 + 96 = 61,793.
    """
    from thesis_gnn_rul_xai.models import ModelConfig, build_model

    graph = normalize_adjacency(build_physics_adjacency()[0], method="row")
    sizes = {
        stage: build_model(graph, ModelConfig(temporal=stage),
                           window_size=30, rul_max=125).count_parameters()
        for stage in ("last_cycle", "mean_window", "lstm", "raw_window", "window_summary")
    }

    assert sizes["last_cycle"] == 61_729
    assert sizes["mean_window"] == 61_729
    assert sizes["lstm"] == 61_729 + 14 * 4 * (32 + 32 * 32 + 32 + 32) + (32 + 1) == 124_482
    assert sizes["raw_window"] == 61_729 - 1 * 32 + 30 * 32 == 62_657
    assert sizes["window_summary"] == 61_729 - 1 * 32 + 3 * 32 == 61_793
    # The TCN (assumption A-43): width 16, the size partner of the LSTM at 32,
    # and the default width 32, which is not.
    tcn = {width: build_model(graph, ModelConfig(temporal="tcn", temporal_hidden=width),
                              window_size=30, rul_max=125).count_parameters()
           for width in (16, 32)}
    assert tcn[16] == 61_729 + 52_881 == 114_610
    assert tcn[32] == 61_729 + 206_113 == 267_842
    assert build_model(graph, ModelConfig(temporal="tcn"), window_size=30, rul_max=125).count_parameters() == 267_842


def test_example_without_graph_layers_the_fourteen_readings_go_straight_into_fc1(raw_dir):
    """What `ModelConfig(spatial="none")` builds, followed on a real FD001 window (assumption A-42).

    With the graph layers gone, nothing passes a number from one sensor to
    another. The default stage keeps each sensor's latest reading, so a window
    shaped (14 sensors, 30 cycles) becomes 14 numbers, a (14, 1) array; the
    flatten writes them out as one row of 14; FC-1 multiplies that row by a
    128 x 14 table of learned multipliers and adds 128 offsets; ReLU sets the
    negative results to zero; FC-2 turns the 128 into one number; the sigmoid
    squeezes it between 0 and 1; and times the ceiling of 125 it is in cycles.
    Done by hand below with NumPy, it gives the network's own prediction. The
    learned numbers are 14 x 128 + 128 = 2,048 in FC-1 and 128 + 1 = 129 in
    FC-2, 2,049 in all, against 61,729 with the graph layers.
    """
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.models import ModelConfig, build_model

    prepared = run_preprocessing(PreprocessingConfig(), data_dir=raw_dir)
    torch.manual_seed(0)
    model = build_model(prepared.adjacency_normalized, ModelConfig(spatial="none"),
                        window_size=30, rul_max=125).eval()
    window = prepared.test.features[0]                         # (14, 30), engine 1
    assert window.shape == (14, 30) and prepared.test.units[0] == 1

    latest = window[:, -1].astype(np.float64)                  # the flatten's 14 numbers
    w1 = model.fc1.weight.detach().double().numpy()            # (128, 14)
    b1 = model.fc1.bias.detach().double().numpy()              # (128,)
    w2 = model.fc2.weight.detach().double().numpy()[0]         # (128,)
    b2 = float(model.fc2.bias.detach().double())
    hidden = np.maximum(w1 @ latest + b1, 0.0)                 # FC-1, then ReLU
    by_hand = 125.0 / (1.0 + np.exp(-(w2 @ hidden + b2)))       # FC-2, sigmoid, cycles

    with torch.no_grad():
        network = float(model.predict_cycles(torch.from_numpy(window[None]))[0])
    assert by_hand == pytest.approx(network, abs=1e-4)
    assert w1.shape == (128, 14)
    assert model.count_parameters() == 14 * 128 + 128 + 128 + 1 == 2_049


def test_example_labelled_graph_layers_tell_p15_from_nf_on_a_real_fd001_window(raw_dir):
    """What `ModelConfig(spatial="rgcn")` does in its first graph layer, on a real FD001 window (assumption A-46).

    P15 and Nf are joined to the same sensors, T24, NRf, BPR and each other, so
    after rescaling by row both rows of the graph hold 0.2 in the same five
    places, and a graph layer of the paper gives the two the same outputs
    whatever it learns. The labelled layer reads each neighbour through the
    table of its kind of connection: P15 is joined to all four by the
    thermodynamic process, Nf to NRf by speed correction. So the first output
    is 0.2 x (0.2280 x -0.0032 + (-0.4272 - 0.2107 - 0.3687 - 0.9152) x 0.2129)
    = -0.0820 for P15 and 0.2 x (-0.2107 x -0.0032 + (-0.4272 + 0.2280 -
    0.9152) x 0.2129 + -0.3687 x 0.2341) = -0.0646 for Nf. With all six tables
    made equal the two are the same again, and equal to the paper's layer.
    models/README.md, "Graph layers with labelled connections", prints these
    numbers.
    """
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.graph.relations import relation_table
    from thesis_gnn_rul_xai.models import ModelConfig, build_model

    prepared = run_preprocessing(PreprocessingConfig(), data_dir=raw_dir)
    symbols = [str(s) for s in prepared.sensor_symbols]
    torch.manual_seed(0)
    model = build_model(prepared.adjacency_normalized, ModelConfig(spatial="rgcn"),
                        window_size=30, rul_max=125, sensor_symbols=symbols).eval()
    window = prepared.test.features[0]                         # (14, 30), engine 1
    assert window.shape == (14, 30) and prepared.test.units[0] == 1

    latest = window[:, -1].astype(np.float64)                  # what the default stage hands on
    graph = prepared.adjacency_normalized.astype(np.float64)
    labels = relation_table(symbols)
    tables = model.graph_layers[0].weight.detach().double().numpy()   # (6, 1, 32)
    at = {name: symbols.index(name) for name in ("P15", "Nf", "NRf", "BPR", "T24")}
    p15, nf = at["P15"], at["Nf"]
    assert np.array_equal(graph[p15], graph[nf])
    assert np.allclose(graph[p15, list(at.values())], 0.2)

    def by_hand(sensor):
        """Each neighbour's reading times its share of the graph, times the table of its label."""
        total = np.zeros(32)
        for other in range(14):
            if graph[sensor, other] != 0:
                total += graph[sensor, other] * latest[other] * tables[labels[sensor, other], 0]
        return total

    with torch.no_grad():
        first = model.graph_layers[0](model.temporal(torch.from_numpy(window[None])), model.adjacency)
    network = first[0].double().numpy()
    assert by_hand(p15) == pytest.approx(network[p15], abs=1e-6)
    assert by_hand(nf) == pytest.approx(network[nf], abs=1e-6)

    # The numbers the README prints, to four decimals.
    shown = [round(latest[at[s]], 4) for s in ("P15", "Nf", "NRf", "BPR", "T24")]
    assert shown == [0.2280, -0.2107, -0.3687, -0.9152, -0.4272]
    assert [round(tables[r, 0, 0], 4) for r in (0, 2, 3)] == [-0.0032, 0.2341, 0.2129]
    assert (labels[p15, at["NRf"]], labels[nf, at["NRf"]]) == (3, 2)
    assert (round(network[p15, 0], 4), round(network[nf, 0], 4)) == (-0.0820, -0.0646)
    assert round(sum(shown), 4) == -1.6938                     # the printed numbers' sum
    differ = ~np.isclose(network[p15], network[nf])
    after_relu = ~np.isclose(np.maximum(network[p15], 0), np.maximum(network[nf], 0))
    assert (int(differ.sum()), int(after_relu.sum())) == (32, 21)

    # Six equal tables: the paper's layer, and P15 and Nf alike again.
    with torch.no_grad():
        model.graph_layers[0].weight.copy_(model.graph_layers[0].weight[3:4].expand(6, -1, -1))
        tied = model.graph_layers[0](model.temporal(torch.from_numpy(window[None])), model.adjacency)[0]
        plain = GraphConvolution(1, 32)
        plain.weight.copy_(model.graph_layers[0].weight[3])
        paper = plain(model.temporal(torch.from_numpy(window[None])), model.adjacency)[0]
    assert torch.allclose(tied, paper, atol=1e-6)
    assert torch.allclose(tied[p15], tied[nf], atol=1e-6)


# --- explain/shap.py ----------------------------------------------------


def test_example_xai_overview_keeps_prediction_and_explanation_units_distinct(raw_dir, monkeypatch):
    """Recompute every visible cell and both reconstructions on the same real window."""
    from test_examples import _check_design_tutorial

    example = _check_design_tutorial("03_explainability.md", monkeypatch, minimum_tables=4)
    assert example["readings"].Cycle.tolist() == [96, 97, 98]
    assert example["window"].shape == (3, 3)
    assert example["reconstruction"].Unit.tolist() == ["cycles", "internal score"]
    assert example["shap_total"] == pytest.approx(example["predicted"], abs=1e-5)
    assert example["walk_total"] == pytest.approx(example["score"], abs=1e-6)
    assert example["phi"][1] > 0 > example["routes"][1]


def test_example_dynamic_shap_tutorial_traces_every_group_and_window(raw_dir, monkeypatch):
    """Verify all printed samples and complete group enumeration on real sensor histories."""
    from test_examples import _check_design_tutorial

    example = _check_design_tutorial("10_dynamic_shap.md", monkeypatch, minimum_tables=13)
    assert example["features"].shape == (3, 3)
    assert example["masked_windows"].shape == (8, 3, 3)
    np.testing.assert_array_equal(example["masked_windows"][0], example["baseline"])
    np.testing.assert_array_equal(example["masked_windows"][-1], example["features"])
    assert example["values"].shape == (3,)
    assert example["trajectory_features"].shape == (3, 3, 3)
    assert example["trajectory"]["end_cycle"].tolist() == [30, 31, 32]
    assert example["residual"] < 1e-4


def test_example_gnn_lrp_tutorial_traces_routes_and_checks_changed_graphs(raw_dir, monkeypatch):
    """Verify every printed route and each sensor-addition and removal result."""
    from test_examples import _check_design_tutorial

    example = _check_design_tutorial("11_gnn_lrp.md", monkeypatch, minimum_tables=13)
    assert example["window"].shape == (3, 3)
    assert len(example["walk_table"]) == 9
    assert len(example["subset_table"]) == 8
    np.testing.assert_allclose(example["walks"].relevance[0], example["manual_shares"], atol=1e-12)
    assert example["walks"].gamma == (0.0,)
    assert example["adding_order"] == [1, 0, 2]
    assert example["removing_order"] == [0, 1, 2]
    assert example["adding_curve"]["Sensors present"].tolist() == [
        "None", "T30", "T24, T30", "T24, T30, T50",
    ]
    assert example["removing_curve"]["Sensors present"].tolist() == [
        "T24, T30, T50", "T30, T50", "T50", "None",
    ]


def test_example_coalition_weights():
    """With three sensors, the empty group and the full group each count 1/3,
    and each single-sensor group counts 1/6."""
    assert coalition_weights(3).round(6).tolist() == [0.333333, 0.166667, 0.333333]


def test_example_occlusion_is_the_shapley_term_where_the_sensor_arrives_last():
    """Three sensors on a complete graph. Occlusion credits sensor 0 with
    f(all three) - f(sensors 1 and 2): the one term of the Shapley sum in which
    sensor 0 joins last. The Shapley value averages that term with the three
    others, weighted 1/3, 1/6, 1/6 and 1/3."""
    from thesis_gnn_rul_xai.explain import occlusion_values, shap_values
    from thesis_gnn_rul_xai.graph.adjacency import build_fully_connected_adjacency

    torch.manual_seed(1)
    complete, _ = build_fully_connected_adjacency(3)
    model = ESTGNN(normalize_adjacency(complete), window_size=4, rul_max=125)
    baseline = np.zeros((3, 4), dtype=np.float32)
    features = np.array(
        [[0.9, 0.8, 0.7, 0.6], [0.2, 0.4, 0.6, 0.8], [0.1, 0.2, 0.3, 0.4]],
        dtype=np.float32,
    )

    def f(*present: int) -> float:
        keep = np.isin(np.arange(3), present)[:, None]
        window = np.where(keep, features, baseline)[None]
        with torch.no_grad():
            return float(model.predict_cycles(torch.from_numpy(window))[0])

    assert coalition_weights(3).tolist() == pytest.approx([1 / 3, 1 / 6, 1 / 3])
    by_hand = (
        (f(0) - f()) / 3
        + (f(0, 1) - f(1)) / 6
        + (f(0, 2) - f(2)) / 6
        + (f(0, 1, 2) - f(1, 2)) / 3
    )
    assert occlusion_values(model, features, baseline)[0] == pytest.approx(
        f(0, 1, 2) - f(1, 2), abs=1e-4
    )
    assert shap_values(model, features, baseline)[0] == pytest.approx(by_hand, abs=1e-4)


def test_example_coalition_weights_add_up_to_one():
    """The weights cover every ordering of the sensors exactly once, so
    multiplying each by the number of groups of that size gives 1."""
    n = 14
    counts = np.array([comb(n - 1, size) for size in range(n)])
    assert round(float(np.sum(counts * coalition_weights(n))), 9) == 1.0
    assert coalition_weights(3)[0] == factorial(0) * factorial(2) / factorial(3)


# --- models/temporal/ ---------------------------------------------------


@pytest.fixture(scope="module")
def playground_temporal_example(raw_dir):
    """Load the tutorial's real FD001 engine-1 window and its T50 position."""
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(PreprocessingConfig(seed=42), data_dir=raw_dir)
    row = int(np.flatnonzero(prepared.train.units == 1)[0])
    assert prepared.train.end_cycles[row] == 30
    windows = torch.from_numpy(prepared.train.features[row:row + 1])
    sensor = list(prepared.sensor_symbols).index("T50")
    return windows, sensor


def _playground_temporal_stage(kind, shared=False, outputs=1):
    """Build the tutorial's untrained arithmetic demonstration on real readings."""
    stage = LSTMStage(window_size=30, n_nodes=14, hidden_size=1,
                      cell=kind, shared_across_sensors=shared, out_features=outputs)
    with torch.no_grad():
        for cell in stage.cells:
            cell.weight_ih_l0.fill_(0.2)
            cell.weight_hh_l0.fill_(0.1)
            cell.bias_ih_l0.zero_()
            cell.bias_hh_l0.zero_()
        stage.project.weight.fill_(0.5)
        stage.project.bias.fill_(0.1)
        if outputs == 2:
            stage.project.weight[1].fill_(-0.25)
            stage.project.bias[1].fill_(0.2)
    return stage


def test_example_playground_temporal_fixed_summaries(playground_temporal_example):
    """Check each displayed fixed summary against arithmetic on the real window."""
    from thesis_gnn_rul_xai.models.temporal import RawWindow

    windows, sensor = playground_temporal_example
    readings = windows[0, sensor]
    assert tuple(windows.shape) == (1, 14, 30)
    assert [round(float(x), 6) for x in readings[:3]] == [-0.99521, -0.8415, -0.700499]
    assert [round(float(x), 6) for x in windows[0, 0, :3]] == [-1.987346, -1.6039, -1.179785]
    assert [round(float(x), 6) for x in windows[0, 1, :3]] == [-0.146319, 0.060766, -0.209812]

    positions = torch.arange(30, dtype=windows.dtype) - 14.5
    terms = readings * positions
    numerator = terms.sum()
    denominator = positions.square().sum()
    slope = numerator / denominator
    assert [round(float(x), 6) for x in terms[:3]] == [14.430549, 11.360254, 8.756233]
    assert round(float(readings.sum()), 6) == -31.346590
    assert round(float(numerator), 6) == -27.887846
    assert float(denominator) == 2247.5
    assert round(float(slope), 9) == -0.012408385
    assert round(float(readings[-1] - readings[0]), 6) == -0.298558

    hand_slope = sum(float(t) * float(x) for t, x in zip(positions, readings, strict=True))
    hand_slope /= sum(float(t) ** 2 for t in positions)
    hand_summary = [float(readings[-1]), sum(map(float, readings)) / 30, hand_slope * 29]
    summary = WindowSummary(30)(windows)
    np.testing.assert_allclose(summary[0, sensor].numpy(), hand_summary, atol=1e-6)
    assert [round(float(x), 6) for x in summary[0, sensor]] == [-1.293769, -1.044886, -0.359843]
    torch.testing.assert_close(LastCycle(30)(windows), summary[:, :, :1])
    torch.testing.assert_close(MeanWindow(30)(windows), summary[:, :, 1:2])
    assert tuple(summary.shape) == (1, 14, 3)
    assert RawWindow(30)(windows) is windows
    print("Real T50 summaries:", [round(float(x), 6) for x in summary[0, sensor]])


@pytest.mark.parametrize("kind", ["lstm", "gru"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("outputs", [1, 2])
def test_example_playground_temporal_memory_and_projection(
    playground_temporal_example, kind, shared, outputs
):
    """Rebuild every memory update and projection independently on real T50 data."""
    windows, sensor = playground_temporal_example
    stage = _playground_temporal_stage(kind, shared, outputs)
    h = torch.zeros((), dtype=windows.dtype)
    c = torch.zeros((), dtype=windows.dtype)
    hidden_values, candidate_values, gates, cell_values = [], [], [], []
    for reading in windows[0, sensor]:
        gate = torch.sigmoid(0.2 * reading + 0.1 * h)
        if kind == "lstm":
            candidate = torch.tanh(0.2 * reading + 0.1 * h)
            c = gate * c + gate * candidate
            h = gate * torch.tanh(c)
        else:
            candidate = torch.tanh(0.2 * reading + gate * 0.1 * h)
            h = gate * h + (1 - gate) * candidate
        gates.append(float(gate))
        candidate_values.append(float(candidate))
        cell_values.append(float(c))
        hidden_values.append(h)

    with torch.no_grad():
        if shared:
            histories, _ = stage.cells[0](windows.reshape(14, 30, 1))
            history = histories[sensor, :, 0]
            assert tuple(histories.shape) == (14, 30, 1)
        else:
            histories, _ = stage.cells[sensor](windows[:, sensor, :, None])
            history = histories[0, :, 0]
            assert tuple(histories.shape) == (1, 30, 1)
        actual = stage(windows)
        repeated = stage(windows)
    torch.testing.assert_close(history, torch.stack(hidden_values), atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(actual, repeated)
    assert tuple(actual.shape) == (1, 14, outputs)
    expected = [0.5 * float(h) + 0.1]
    if outputs == 2:
        expected.append(-0.25 * float(h) + 0.2)
    np.testing.assert_allclose(actual[0, sensor].numpy(), expected, atol=1e-7)

    def rounded(values):
        """Match the six-decimal values printed by the tutorial."""
        return [round(float(x), 6) for x in values]
    if kind == "lstm":
        assert rounded(gates[:3]) == [0.450403, 0.457037, 0.463692]
        assert rounded(candidate_values[:3]) == [-0.196455, -0.170591, -0.144468]
        assert rounded(cell_values[:3]) == [-0.088484, -0.118407, -0.121893]
        assert rounded(history[:3]) == [-0.03975, -0.053865, -0.056243]
        assert round(float(history[-1]), 6) == -0.081576
        assert rounded(actual[0, sensor]) == [0.059212, 0.220394][:outputs]
        assert rounded(actual[0, :3, 0]) == [0.062085, 0.081797, 0.059212]
    else:
        assert rounded(gates[:3]) == [0.450403, 0.455345, 0.461487]
        assert rounded(candidate_values[:3]) == [-0.196455, -0.171505, -0.145636]
        assert rounded(history[:3]) == [-0.107971, -0.142575, -0.144224]
        assert round(float(history[-1]), 6) == -0.246909
        assert rounded(actual[0, sensor]) == [-0.023454, 0.261727][:outputs]
        assert rounded(actual[0, :3, 0]) == [-0.010399, 0.056611, -0.023454]
    print(kind, "shared" if shared else "dedicated", "T50 hidden:", round(float(h), 6),
          "graph input:", rounded(actual[0, sensor]))


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_example_playground_temporal_sharing_keeps_histories_separate(
    playground_temporal_example, kind
):
    """Verify separate sensor memories and the difference between shared and dedicated weights."""
    windows, sensor = playground_temporal_example
    dedicated = _playground_temporal_stage(kind)
    shared = _playground_temporal_stage(kind, shared=True)
    with torch.no_grad():
        before = dedicated(windows)
        torch.testing.assert_close(before, shared(windows))
        dedicated.cells[0].weight_ih_l0.fill_(0.3)
        after = dedicated(windows)
        assert not torch.allclose(after[:, 0], before[:, 0])
        torch.testing.assert_close(after[:, 1:], before[:, 1:])

        reverse_sensors = windows.flip(dims=(1,))
        torch.testing.assert_close(shared(reverse_sensors).flip(dims=(1,)), shared(windows))
        separate = [windows[:, node, :, None] for node in range(14)]
        flat = windows.reshape(14, 30, 1)
        assert len(separate) == 14
        assert tuple(separate[sensor].shape) == (1, 30, 1)
        torch.testing.assert_close(separate[sensor][0], flat[sensor])


@pytest.mark.parametrize("filename,minimum_tables", [
    ("09_temporal.md", 30), ("05_the_model.md", 28),
])
def test_example_design_model_tutorials(raw_dir, monkeypatch, filename, minimum_tables):
    """Execute every teaching step and check every displayed input, calculation and output."""
    from test_examples import _check_design_tutorial

    namespace = _check_design_tutorial(filename, monkeypatch, minimum_tables)
    if filename == "09_temporal.md":
        assert tuple(namespace["windows"].shape) == (1, 14, 4)
        assert namespace["source"].shape == (4, 15)
    else:
        assert tuple(namespace["window"].shape) == (1, 14, 30)
        with torch.no_grad():
            torch.testing.assert_close(namespace["cycles"], namespace["model"].predict_cycles(namespace["window"]))


def test_example_the_stage_decides_the_width_of_the_first_graph_matrix(raw_dir):
    """On the real FD001 windows: same data in, two different networks out.

    The pipeline hands over all 30 cycles. What reaches the graph layers, and
    therefore how wide W(1) is, is decided by the stage and nothing else --
    which is the whole point of A-07 living in the model.
    """
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(PreprocessingConfig(), data_dir=raw_dir)
    assert prepared.test.features.shape == (100, 14, 30)

    batch = torch.from_numpy(prepared.test.features[:8])
    graph = normalize_adjacency(build_physics_adjacency()[0], method="row")

    stand_in = ESTGNN(graph, temporal=LastCycle(30))
    assert stand_in.in_features == 1
    assert stand_in.count_parameters() == 61_729
    assert tuple(stand_in(batch).shape) == (8,)

    paper = ESTGNN(graph, temporal=LSTMStage(window_size=30, n_nodes=14,
                                             hidden_size=32))
    assert paper.in_features == 1
    # Fourteen dedicated cells at hidden size 32, plus the projection to one
    # number, on top of the same 61,729-parameter graph stage.
    assert paper.count_parameters() == 61_729 + 62_753
    assert tuple(paper(batch).shape) == (8,)


def test_example_window_summary_on_one_real_sensor_window(raw_dir):
    """T50 of engine 1 over its cycles 1 to 30: the three numbers, worked by hand.

    The readings are after smoothing and z-score scaling. The slope is the best
    straight line's rise per cycle, with the cycles numbered from the window's
    middle so that the average drops out: slope = sum(t * reading) / sum(t^2),
    where t runs -14.5, -13.5, ..., +14.5 and sum(t^2) = 2247.5. The change is the
    slope times the 29 cycles from the first reading to the last.
    """
    from dataclasses import replace

    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(replace(PreprocessingConfig(), seed=42), data_dir=raw_dir)
    first = int(np.where(prepared.train.units == 1)[0][0])
    sensor = list(prepared.sensor_symbols).index("T50")
    readings = prepared.train.features[first, sensor].astype(np.float64)
    assert prepared.train.end_cycles[first] == 30

    steps = [cycle - 14.5 for cycle in range(30)]
    assert sum(step * step for step in steps) == 2247.5
    slope = sum(step * reading for step, reading in zip(steps, readings, strict=True)) / 2247.5
    by_hand = [readings[-1], sum(readings) / 30, slope * 29]
    assert [round(value, 4) for value in by_hand] == [-1.2938, -1.0449, -0.3598]
    assert round(slope, 6) == -0.012408

    stage = WindowSummary(30)(torch.from_numpy(prepared.train.features[first:first + 1]))
    np.testing.assert_allclose(stage[0, sensor].numpy(), by_hand, atol=1e-5)


# --- explain/walks.py ---------------------------------------------------


def test_example_walks_on_three_real_sensors_worked_by_hand(raw_dir):
    """Test engine 5's last readings of T24, T30 and T50, split into walks by hand.

    The three sensors form a path in Table 3: T24 - T30 - T50, with no T24 - T50
    edge. Row rescaling with each sensor joined to itself gives the rows
    T24 [1/2, 1/2, 0], T30 [1/3, 1/3, 1/3], T50 [0, 1/2, 1/2]. One graph layer
    of width 1 with weight 1, then fc1 with weights [2, 1, -1] and constant 0.5,
    then fc2 with weight 1 and constant 0.

    The graph layer: T24 gets (-0.3734 + 0.1146) / 2 = -0.1294, below zero, so
    its ReLU passes nothing on. T30 gets (-0.3734 + 0.1146 + 0.8176) / 3 =
    0.1863 and T50 gets (0.1146 + 0.8176) / 2 = 0.4661. fc1 then gives
    2 x 0 + 1 x 0.1863 - 1 x 0.4661 + 0.5 = 0.2202, above zero, and that is the
    score. 125 / (1 + e^-0.2202) = 69.35 cycles; the true remaining life is 91.

    A walk here is one step, from a sensor to a sensor, and its share is the
    reading it starts from, times the graph's entry for the step, times what one
    unit at the arrival sensor is worth to the score (0 at T24, 1 at T30, -1 at
    T50). The five walks along an edge that exists, and the constant:

        T24 -> T30   -0.3734 x 1/3 x  1 = -0.1245
        T30 -> T30    0.1146 x 1/3 x  1 =  0.0382
        T50 -> T30    0.8176 x 1/3 x  1 =  0.2725
        T30 -> T50    0.1146 x 1/2 x -1 = -0.0573
        T50 -> T50    0.8176 x 1/2 x -1 = -0.4088
        constant      0.5 x 1           =  0.5
                                    total  0.2202

    T24 -> T24 carries 0 because T24's ReLU was off, and T24 -> T50 and
    T50 -> T24 carry 0 because the graph has no such edge. T24 still has a share,
    -0.1245, through the walk that leaves it.
    """
    from dataclasses import replace

    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.explain import node_relevance, walk_relevance

    prepared = run_preprocessing(replace(PreprocessingConfig(), seed=42), data_dir=raw_dir)
    row = int(np.where(prepared.test.units == 5)[0][0])
    chosen = [list(prepared.sensor_symbols).index(s) for s in ("T24", "T30", "T50")]
    window = prepared.test.features[row, chosen]
    assert [round(float(v), 4) for v in window[:, -1]] == [-0.3734, 0.1146, 0.8176]

    path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    model = ESTGNN(
        normalize_adjacency(path, method="row"), window_size=30, gcn_hidden=(1,), fc_hidden=1
    )
    with torch.no_grad():
        model.graph_layers[0].weight.fill_(1.0)
        model.fc1.weight.copy_(torch.tensor([[2.0, 1.0, -1.0]]))
        model.fc1.bias.fill_(0.5)
        model.fc2.weight.fill_(1.0)
        model.fc2.bias.fill_(0.0)

    result = walk_relevance(model, window)
    from_to = result.relevance[0]
    by_hand = [
        [0.0, -0.3734 / 3, 0.0],
        [0.0, 0.1146 / 3, -0.1146 / 2],
        [0.0, 0.8176 / 3, -0.8176 / 2],
    ]
    np.testing.assert_allclose(from_to, by_hand, atol=1e-4)
    assert float(result.constant[0]) == pytest.approx(0.5)
    assert round(float(result.score[0]), 4) == 0.2202
    assert round(float(result.predicted[0]), 2) == 69.35
    assert [round(float(v), 4) for v in node_relevance(result)[0]] == [-0.1245, -0.0191, -0.1363]


def test_example_removing_a_connection_by_hand_on_the_same_three_sensors(raw_dir):
    """The network of the walk example, with each of its two connections removed.

    Removing T24 - T30 deletes it from the raw graph and rescales: T24's row
    becomes [1, 0, 0] and T30's [0, 1/2, 1/2], so T30 now weighs T50 by 1/2
    instead of 1/3 -- a change to entries nobody removed. T24 gets -0.3734, still
    below zero; T30 and T50 both get (0.1146 + 0.8176) / 2 = 0.4661; fc1 gives
    2 x 0 + 0.4661 - 0.4661 + 0.5 = 0.5, a prediction of 125 / (1 + e^-0.5) =
    77.81 cycles. With the connection the prediction was 69.35, so the connection
    is worth 69.35 - 77.81 = -8.45 cycles.

    Removing T30 - T50 instead: T30 gets (-0.3734 + 0.1146) / 2 = -0.1294 and
    switches off, T50 keeps only its own 0.8176, fc1 gives -0.8176 + 0.5 = -0.3176
    and switches off, the score is fc2's constant 0, a prediction of 62.5 cycles.
    That connection is worth 69.35 - 62.5 = +6.85 cycles.
    """
    from dataclasses import replace

    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.explain import connection_removal

    prepared = run_preprocessing(replace(PreprocessingConfig(), seed=42), data_dir=raw_dir)
    row = int(np.where(prepared.test.units == 5)[0][0])
    chosen = [list(prepared.sensor_symbols).index(s) for s in ("T24", "T30", "T50")]
    window = prepared.test.features[row, chosen]

    path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    model = ESTGNN(
        normalize_adjacency(path, method="row"), window_size=30, gcn_hidden=(1,), fc_hidden=1
    )
    with torch.no_grad():
        model.graph_layers[0].weight.fill_(1.0)
        model.fc1.weight.copy_(torch.tensor([[2.0, 1.0, -1.0]]))
        model.fc1.bias.fill_(0.5)
        model.fc2.weight.fill_(1.0)
        model.fc2.bias.fill_(0.0)

    assert normalize_adjacency(np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]]), method="row")[
        1
    ].tolist() == [0.0, 0.5, 0.5]
    table = connection_removal(model, window, path, ["T24", "T30", "T50"], method="row")
    assert list(table.columns) == ["T24-T30", "T30-T50"]
    assert round(125 / (1 + np.exp(-0.5)), 2) == 77.81
    assert [round(float(v), 2) for v in table.iloc[0]] == [-8.45, 6.85]


# --- explain/flipping.py ------------------------------------------------


def test_example_node_flipping_by_hand_on_the_same_three_sensors(raw_dir):
    """The GNN-LRP paper's own check (its Section 4.1) on the walk example's network.

    What the walks say a set of sensors is worth is every walk lying wholly
    inside it: {T30} is worth T30 -> T30 = 0.0382, {T50} is worth T50 -> T50 =
    -0.4088, {T24} is worth nothing (its own walk carries 0). Adding sensors
    greedily (Equation 14) takes T30 first; then {T30, T24} is worth
    0.0382 - 0.1245 = -0.0862 and {T30, T50} is worth
    0.0382 + 0.2725 - 0.0573 - 0.4088 = -0.1554, so T24 comes second and T50 last.

    The network on each of those graphs, with the missing sensors' rows and
    columns of the rescaled graph set to zero: with no sensor, fc1 gives its
    constant 0.5, the score; with T30 alone, T30 holds 0.1146 / 3 = 0.0382 and
    the score is 0.5382; adding T24, T30 holds (-0.3734 + 0.1146) / 3 < 0 and
    switches off, the score is 0.5 again; with all three, 0.2202. The area under
    that curve is its mean, (0.5 + 0.5382 + 0.5 + 0.2202) / 4 = 0.4396.
    """
    from dataclasses import replace

    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.explain import (
        node_flipping,
        subgraph_relevance,
        walk_relevance,
    )

    prepared = run_preprocessing(replace(PreprocessingConfig(), seed=42), data_dir=raw_dir)
    row = int(np.where(prepared.test.units == 5)[0][0])
    chosen = [list(prepared.sensor_symbols).index(s) for s in ("T24", "T30", "T50")]
    window = prepared.test.features[row, chosen]

    path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    model = ESTGNN(
        normalize_adjacency(path, method="row"), window_size=30, gcn_hidden=(1,), fc_hidden=1
    )
    with torch.no_grad():
        model.graph_layers[0].weight.fill_(1.0)
        model.fc1.weight.copy_(torch.tensor([[2.0, 1.0, -1.0]]))
        model.fc1.bias.fill_(0.5)
        model.fc2.weight.fill_(1.0)
        model.fc2.bias.fill_(0.0)

    walks = walk_relevance(model, window)
    worth = {
        name: round(subgraph_relevance(walks.relevance[0], np.array(mask, dtype=bool)), 4)
        for name, mask in (("T24", [1, 0, 0]), ("T30", [0, 1, 0]), ("T50", [0, 0, 1]),
                           ("T24 T30", [1, 1, 0]), ("T30 T50", [0, 1, 1]))
    }
    assert worth == {"T24": 0.0, "T30": 0.0382, "T50": -0.4088,
                     "T24 T30": -0.0862, "T30 T50": -0.1554}

    table = node_flipping(model, window, {"GNN-LRP": walks}, random_orders=0)
    adding = table[(table["task"] == "activation") & (table["ranking"] == "GNN-LRP, walks")].iloc[0]
    assert adding["order"] == "1 0 2"
    curve = [round(float(adding[f"step_{k}"]), 4) for k in range(4)]
    assert curve == [0.5, 0.5382, 0.5, 0.2202]
    assert round(float(adding["aufc"]), 4) == 0.4396


# --- docs/resources/: the papers the project builds on ---------------


def test_example_lstm_resource_page(raw_dir, monkeypatch):
    """The LSTM page reproduces every printed cell; its hand-written cells match the papers' rules and nn.LSTM."""
    from test_examples import _check_design_tutorial

    page = _check_design_tutorial("lstm.md", monkeypatch, minimum_tables=11, folder="resources")
    # Eq. 2 on real readings: every product shrinks with q; the carousel's stays exactly 1.
    weak = page["products"](page["weak"])
    assert np.all(np.diff(weak) < 0) and weak[-1] < 1e-30
    np.testing.assert_array_equal(page["carousel"], np.ones(len(page["steps"])))
    # The 1997 cell keeps its whole state: s(192) = s(191) + input gate x squashed cell input.
    trace = page["trace_1997"].set_index("Quantity")
    assert trace.loc["Internal state s", "Cycle 192"] == pytest.approx(
        trace.loc["Internal state s", "Cycle 191"]
        + trace.loc["Input gate", "Cycle 192"] * trace.loc["Squashed cell input g", "Cycle 192"])
    # The 1997 rule (Eqs. 23, 27, 28) is automatic differentiation with the previous output detached.
    assert page["w_cell"].grad.item() == pytest.approx(page["rule_1997"].iloc[1, -1], abs=1e-12)
    # Gers et al.'s Eq. 15 equals the cut derivative, and the full derivative differs from both.
    values = page["derivatives"].iloc[:, 1].to_numpy()
    assert values[0] == pytest.approx(values[1], abs=1e-8)
    assert values[2] == pytest.approx(values[3], abs=1e-12) and values[1] - values[2] > 0.005
    # Without a forget gate the state rises at every engine boundary shown; with one it stays bounded.
    assert np.all(np.diff(page["stream_table"]["Internal state, no forget gate"]) > 0)
    assert np.abs(page["with_forget"]).max() < page["largest_add"] / (1 - page["keep"].max())
    # PyTorch's starting forget gates sit near 0.5, below Gers et al.'s first-block 0.62.
    start = page["starting"].set_index("Quantity")["Value"]
    assert 0.41 < start.iloc[2] < 0.5 < start.iloc[3] < 0.59 < start.iloc[4]


def test_reference_gnn_lrp_page_reproduces_every_walk_and_the_papers_procedure(raw_dir, monkeypatch):
    """The GNN-LRP resource page: the hand split, the paper's masked backward passes and the
    project's walk_relevance agree on every walk of a real FD001 window."""
    from test_examples import _check_design_tutorial

    page = _check_design_tutorial("gnn_lrp.md", monkeypatch, minimum_tables=16, folder="resources")
    assert page["end_cycle"] == 88
    assert len(page["walk_table"]) == 17
    assert page["along_connections"] == 5178
    # Gradient x entry per connection counts every walk once per layer: twice the score.
    assert page["edge_scores"]["Slope × entry"].sum() == pytest.approx(2 * page["score"], abs=1e-8)  # noqa: RUF001
    # Eq. 6 bag term equals the sum of its two walks (Proposition 2).
    assert page["bag_table"]["Value"].iloc[3] == pytest.approx(page["bag_table"]["Value"].iloc[6], abs=1e-8)
    assert page["project_check"]["Largest gap from the hand split"].max() < 1e-6
    np.testing.assert_allclose(page["gi"].sum(), page["score"], atol=1e-12)
    np.testing.assert_allclose(page["lrp"].sum(), page["score"], atol=1e-12)
    # At gamma 0 the walk estimate is the rerun network wherever no switch flips.
    table = page["subset_table"]
    no_flip = ~table["Sensors connected"].isin(["T50", "T30, T50"])
    np.testing.assert_allclose(
        table.loc[no_flip, "Walk estimate, GNN-GI"], table.loc[no_flip, "Network's score"], atol=1e-12
    )
    # Table 1's weight-sign gamma enlarges a negative share when the input is negative.
    two = page["two_numbers"]
    assert two["Share, Table 1's form"].iloc[3] < two["Contribution"].iloc[3] < 0


# --- models/temporal/README.md: the worked example ---------------------------


def test_example_temporal_readme_on_two_real_sensors(raw_dir, playground_temporal_example):
    """T24 and T50 of FD001 engine 1, cycles 1 to 4: every number the README prints, by hand."""
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(PreprocessingConfig(seed=42, window_size=4), data_dir=raw_dir)
    row = int(np.flatnonzero(prepared.train.units == 1)[0])
    assert prepared.train.end_cycles[row] == 4
    names = list(prepared.sensor_symbols)
    pair = [names.index("T24"), names.index("T50")]
    assert pair == [0, 2]
    windows = torch.from_numpy(prepared.train.features[row:row + 1, pair])
    assert tuple(windows.shape) == (1, 2, 4)
    readings = [[round(float(x), 6) for x in sensor] for sensor in windows[0]]
    assert readings == [[-1.987346, -1.6039, -1.179785, -0.967728],
                        [-0.99521, -0.8415, -0.700499, -0.770999]]
    # The same four readings open engine 1's thirty-cycle window.
    thirty, _ = playground_temporal_example
    torch.testing.assert_close(windows, thirty[:, pair, :4], atol=0.0, rtol=0.0)

    last = LastCycle(4)(windows)
    assert tuple(last.shape) == (1, 2, 1)
    assert [round(float(x), 6) for x in last[0, :, 0]] == [-0.967728, -0.770999]
    assert [round(float(x), 4) for x in last[0, :, 0]] == [-0.9677, -0.771]

    totals = [round(sum(sensor), 6) for sensor in readings]
    assert totals == [-5.738759, -3.308208]
    assert [round(total / 4, 6) for total in totals] == [-1.43469, -0.827052]
    mean = MeanWindow(4)(windows)
    assert tuple(mean.shape) == (1, 2, 1)
    assert [round(float(x), 6) for x in mean[0, :, 0]] == [-1.43469, -0.827052]
    assert [round(float(x), 4) for x in mean[0, :, 0]] == [-1.4347, -0.8271]
    # T24 rises through all four cycles; T50 peaks at cycle 3.
    assert readings[0] == sorted(readings[0])
    assert max(readings[1]) == readings[1][2]

    stage = LSTMStage(window_size=4, n_nodes=2, hidden_size=8)
    assert len(stage.cells) == 2
    assert tuple(stage(windows).shape) == (1, 2, 1)

    # Seed 42 keeps 80 of the 100 training engines; another seed keeps a
    # different 80, so the rescaled readings move, and under seeds 44 and 46
    # engine 1 is held back and the README's code finds no window for it.
    kept, held = np.unique(prepared.train.units), np.unique(prepared.validation.units)
    assert (len(kept), len(held), len(np.union1d(kept, held))) == (80, 20, 100)
    for seed, first in ((43, -2.032225), (44, None), (46, None)):
        other = run_preprocessing(PreprocessingConfig(seed=seed, window_size=4), data_dir=raw_dir)
        rows = np.flatnonzero(other.train.units == 1)
        if first is None:
            assert rows.size == 0 and 1 in other.validation.units
        else:
            assert round(float(other.train.features[rows[0], pair[0], 0]), 6) == first


def test_example_tcn_readme_on_real_windows(raw_dir, playground_temporal_example):
    """Every number the temporal README's TCN section prints, on FD001 engine 1 (assumption A-43)."""
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.models import tcn_receptive_field
    from thesis_gnn_rul_xai.models.temporal import _CausalConv

    prepared = run_preprocessing(PreprocessingConfig(seed=42, window_size=4), data_dir=raw_dir)
    row = int(np.flatnonzero(prepared.train.units == 1)[0])
    names = list(prepared.sensor_symbols)
    windows = torch.from_numpy(prepared.train.features[row:row + 1, [names.index("T24"), names.index("T50")]])
    x = [round(float(v), 6) for v in windows[0, 0]]
    assert x == [-1.987346, -1.6039, -1.179785, -0.967728]
    t24_alone = torch.from_numpy(prepared.train.features[row:row + 1, names.index("T24"):names.index("T24") + 1])
    assert tuple(t24_alone.shape) == (1, 1, 4)
    assert torch.equal(t24_alone, windows[:, :1, :])

    # One causal convolution, kernel 2, dilation 2, by hand and by the code.
    conv = _CausalConv(1, 1, kernel_size=2, dilation=2, groups=1)
    with torch.no_grad():
        conv.conv.weight[:] = torch.tensor([[[0.25, 0.75]]])
        conv.conv.bias.zero_()
        out = conv(windows[:, :1, :])
        padded = torch.nn.functional.pad(windows[:, :1, :], (2, 0))
    assert [round(float(v), 6) for v in padded[0, 0]] == [0.0, 0.0, *x]
    from decimal import Decimal

    d = [Decimal(f"{v:.6f}") for v in x]
    now, back = Decimal("0.75"), Decimal("0.25")
    assert (now * d[2], back * d[0]) == (Decimal("-0.88483875"), Decimal("-0.4968365"))
    assert (now * d[3], back * d[1]) == (Decimal("-0.725796"), Decimal("-0.400975"))
    by_hand = [now * d[0], now * d[1], now * d[2] + back * d[0], now * d[3] + back * d[1]]
    assert by_hand == [Decimal(v) for v in ("-1.4905095", "-1.202925", "-1.38167525", "-1.126771")]
    assert [round(float(v), 4) for v in out[0, 0]] == [-1.4905, -1.2029, -1.3817, -1.1268]
    assert all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(out[0, 0], by_hand, strict=True))
    # PyTorch's weight[..., 1] is the current cycle: cycle 1 has nothing two back.
    assert round(float(out[0, 0, 0]) / x[0], 6) == 0.75
    # "With k = 2 and d = 2 the filter at cycle 5 reads cycles 5 and 3."
    with torch.no_grad():
        ones = torch.ones(1, 1, 6)
        at_five = float(conv(ones)[0, 0, 4])
        reads = [c + 1 for c in range(6)
                 if float(conv(ones + torch.eye(6)[c].view(1, 1, 6))[0, 0, 4]) != at_five]
    assert reads == [3, 5]

    # One block with one number in and one out, multipliers set by hand: the
    # shortcut needs no conversion, and Equation 3 is done by hand on T24.
    from thesis_gnn_rul_xai.models.temporal import _TCNBlock

    block = _TCNBlock(1, 1, kernel_size=2, dilation=1, groups=1)
    assert isinstance(block.shortcut, torch.nn.Identity)
    with torch.no_grad():
        block.first.conv.weight[:] = torch.tensor([[[-0.25, -0.75]]])
        block.first.conv.bias.zero_()
        block.second.conv.weight[:] = torch.tensor([[[0.0, 1.0]]])
        block.second.conv.bias.zero_()
        o = block(windows[:, :1, :])
    previous = [Decimal(0), *d[:3]]
    first = [Decimal("-0.25") * p + Decimal("-0.75") * c for p, c in zip(previous, d, strict=True)]
    assert first == [Decimal(v) for v in ("1.4905095", "1.6997615", "1.28581375", "1.02074225")]
    assert (Decimal("-0.25") * d[0], Decimal("-0.75") * d[1]) == (Decimal("0.4968365"), Decimal("1.202925"))
    by_hand_o = [max(c + f, Decimal(0)) for c, f in zip(d, first, strict=True)]
    assert d[0] + first[0] == Decimal("-0.4968365")
    assert by_hand_o == [Decimal(0), Decimal("0.0958615"), Decimal("0.10602875"), Decimal("0.05301425")]
    assert [round(float(v), 4) for v in o[0, 0]] == [0.0, 0.0959, 0.1060, 0.0530]
    assert all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(o[0, 0], by_hand_o, strict=True))

    # The reach, by formula and on engine 1's real thirty-cycle window.
    assert tcn_receptive_field(2, 4) == 1 + 2 * 1 * (1 + 2 + 4 + 8) == 31
    assert tcn_receptive_field(2, 3) == 1 + 2 * 7 == 15
    thirty, _ = playground_temporal_example
    t24, t50 = names.index("T24"), names.index("T50")
    for levels, moving in ((3, list(range(16, 31))), (4, list(range(1, 31)))):
        torch.manual_seed(0)
        stage = TCNStage(window_size=30, n_nodes=14, channels=16, levels=levels)
        with torch.no_grad():
            base = stage(thirty)
            moved = []
            for cycle in range(30):
                nudged = thirty.clone()
                nudged[0, t24, cycle] += 1.0
                if float((stage(nudged) - base)[0, t24, 0]) != 0.0:
                    moved.append(cycle + 1)
        assert moved == moving

    # Causality of every block at every cycle: T24's cycle 20 moved, nothing
    # before cycle 20 moves, and only T24's own sixteen channels move at all.
    torch.manual_seed(0)
    stage = TCNStage(window_size=30, n_nodes=14, channels=16)
    with torch.no_grad():
        nudged = thirty.clone()
        nudged[0, t24, 19] += 1.0
        change = (stage.blocks(nudged) - stage.blocks(thirty))[0]
    assert int((change[:, :19] != 0).sum()) == 0
    assert (change != 0).any(dim=0).nonzero().flatten().add(1).tolist() == list(range(20, 31))
    assert (change != 0).any(dim=1).nonzero().flatten().tolist() == list(range(16))
    # And at every cycle, not only cycle 20: no output before a changed cycle moves.
    with torch.no_grad():
        base_blocks = stage.blocks(thirty)
        for cycle in range(30):
            nudged = thirty.clone()
            nudged[0, :, cycle] += 1.0
            assert int(((stage.blocks(nudged) - base_blocks)[0, :, :cycle] != 0).sum()) == 0

    # Independence: T50's whole window moved, the other thirteen outputs exactly unchanged.
    torch.manual_seed(0)
    stage = TCNStage(window_size=30, n_nodes=14, channels=16)
    assert stage.receptive_field == 31
    with torch.no_grad():
        base = stage(thirty)
        nudged = thirty.clone()
        nudged[0, t50, :] += 1.0
        change = (stage(nudged) - base)[0, :, 0]
        assert tuple(stage.blocks(thirty).shape) == (1, 224, 30)
        assert tuple(stage.blocks(thirty)[:, :, -1].shape) == (1, 224)
        assert tuple(stage.blocks(thirty)[:, :, -1].reshape(1, 14, 16).shape) == (1, 14, 16)
    assert float(change[t50]) != 0.0
    assert all(float(change[s]) == 0.0 for s in range(14) if s != t50)
    assert [name for name, c in zip(names, change.tolist(), strict=True) if c != 0.0] == ["T50"]
    assert tuple(base.shape) == (1, 14, 1)
    assert sum(p.numel() for p in stage.parameters()) == 52_881

    # The parts of one sensor's network at C = 16, then the width-1 case.
    def count(module):
        return sum(p.numel() for p in module.parameters())

    c = 16
    parts = [count(stage.blocks[0].first), count(stage.blocks[0].second),
             count(stage.blocks[0].shortcut), sum(count(m) for m in stage.blocks[1:])]
    assert parts == [14 * 3 * c, 14 * (2 * c**2 + c), 14 * 2 * c, 14 * 3 * (4 * c**2 + 2 * c)]
    assert parts == [14 * (c * 1 * 2 + c), 14 * (c * c * 2 + c), 14 * (c * 1 * 1 + c), 14 * 3 * 2 * (c * c * 2 + c)]
    assert count(stage.project) == c + 1 == 17
    narrow = TCNStage(window_size=30, n_nodes=14, channels=1)
    assert all(isinstance(b.shortcut, torch.nn.Identity) for b in narrow.blocks)
    assert count(narrow) == 14 * (14 * 1 + 10 * 1) + 1 + 1 == 338
    # The default width is 32, as the recurrent stages' hidden size is.
    assert TCNStage(window_size=30, n_nodes=14).channels == 32

    # The size table.
    for channels, total, lstm_hidden, lstm_total in ((8, 13_897, 16, 17_041), (16, 52_881, 32, 62_753),
                                                     (32, 206_113, 64, 240_193)):
        assert 14 * (14 * channels**2 + 12 * channels) + channels + 1 == total
        assert sum(p.numel() for p in TCNStage(window_size=30, n_nodes=14, channels=channels).parameters()) == total
        lstm = LSTMStage(window_size=30, n_nodes=14, hidden_size=lstm_hidden)
        assert sum(p.numel() for p in lstm.parameters()) == lstm_total
    assert [round(a / b, 3) for a, b in ((13_897, 17_041), (52_881, 62_753), (206_113, 240_193))] == [
        0.816, 0.843, 0.858]
    # "the TCN of a row 14 to 18 % smaller than the LSTM"
    assert [round(100 * (1 - a / b)) for a, b in ((13_897, 17_041), (52_881, 62_753), (206_113, 240_193))] == [
        18, 16, 14]


# --- the audit of 2026-09-08: what the graph layers can and cannot compute ---


def test_example_the_graph_layers_scale_with_their_input_and_keep_two_directions(raw_dir):
    """With no offset and one number per sensor, the graph layers only scale with their input (finding F-21)."""
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(PreprocessingConfig(), data_dir=raw_dir)
    torch.manual_seed(42)
    model = ESTGNN(prepared.adjacency_normalized, window_size=30).eval()
    x = torch.from_numpy(prepared.test.features.astype(np.float32))  # (100 engines, 14, 30)

    def graph_stage(inputs):
        hidden = model.temporal(inputs)
        for layer in model.graph_layers:
            hidden = torch.relu(layer(hidden, model.adjacency))
        return hidden

    with torch.no_grad():
        g = graph_stage(x)
        assert tuple(g.shape) == (100, 14, 32)
        for c in (0.5, 2.0):
            assert torch.allclose(graph_stage(c * x), c * g, atol=1e-6)
        assert not torch.allclose(graph_stage(-x), -g, atol=1e-3)

        # The first layer: one number s per sensor, times relu(w) or relu(-w).
        s = (model.adjacency @ model.temporal(x)).squeeze(-1)  # (100, 14)
        w = model.graph_layers[0].weight.reshape(-1)  # (32,)
        rays = torch.where(
            s[..., None] >= 0, s[..., None] * torch.relu(w), -s[..., None] * torch.relu(-w)
        )
        first = torch.relu(model.graph_layers[0](model.temporal(x), model.adjacency))
        assert torch.allclose(first, rays, atol=1e-6)
        assert 0 < int((s < 0).sum()) < s.numel()

        # The whole network does not scale, because its dense layers have offsets.
        assert not torch.allclose(model.predict_cycles(2 * x), 2 * model.predict_cycles(x))


def test_example_swapping_two_group_members_swaps_their_shapley_values(raw_dir):
    """P15 and Nf reach the network only as a sum, so swapping their displacements swaps their Shapley values (finding F-18)."""
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.explain.shap import mean_window_baseline, shap_values

    prepared = run_preprocessing(PreprocessingConfig(), data_dir=raw_dir)
    torch.manual_seed(42)
    model = ESTGNN(prepared.adjacency_normalized, window_size=30).eval()
    stand_in = mean_window_baseline(prepared.train)  # (14, 30), the average training window
    window = prepared.test.features[0].astype(np.float32)  # test engine 1, (14, 30)
    symbols = list(prepared.sensor_symbols)

    def swap(a, b):
        moved = window.copy()
        moved[a] = stand_in[a] + (window[b] - stand_in[b])
        moved[b] = stand_in[b] + (window[a] - stand_in[a])
        return moved

    i, j = symbols.index("P15"), symbols.index("Nf")
    # How far each last reading sits from its stand-in: the values in finding F-18.
    assert round(float(window[i, -1] - stand_in[i, -1]), 6) == 0.174072
    assert round(float(window[j, -1] - stand_in[j, -1]), 6) == -0.301754
    swapped = swap(i, j)

    with torch.no_grad():
        first = [
            torch.relu(model.graph_layers[0](model.temporal(torch.from_numpy(w[None])), model.adjacency))
            for w in (window, swapped, swap(symbols.index("T24"), symbols.index("T30")))
        ]
        before, after = model.predict_cycles(torch.from_numpy(np.stack([window, swapped])))
    # P15 and Nf share a row and a column of the rescaled graph: nothing moves.
    assert torch.allclose(first[0], first[1], atol=1e-6)
    assert abs(float(before) - float(after)) < 1e-4
    # T24 and T30 do not, so swapping theirs changes what the first layer hands on.
    assert float((first[2] - first[0]).abs().max()) > 1e-2

    phi_before = shap_values(model, window, stand_in)
    phi_after = shap_values(model, swapped, stand_in)
    np.testing.assert_allclose(phi_after[[i, j]], phi_before[[j, i]], atol=1e-6)
    others = [k for k in range(len(symbols)) if k not in (i, j)]
    np.testing.assert_allclose(phi_after[others], phi_before[others], atol=1e-6)
    assert abs(phi_before[i] - phi_before[j]) > 1e-3


# --- explain/seeds.py, and the temporal stage run once per window -------


_STORED_DEFAULT = "fd001_physics_row_cap_5seed_varsplit_cfgba82e3_f386291-dirty_20260914T150004Z"
_STORED_RECURRENT = "fd001_physics_row_cap_5seed_varsplit_lstm32_cfg72f506_f386291-dirty_20260914T134955Z"


def _stored_run(name):
    """One of the two stored runs explain/README.md quotes, or skip."""
    from pathlib import Path

    from thesis_gnn_rul_xai.training import read_run

    folder = Path(__file__).resolve().parents[1] / "reports" / name
    if not (folder / "seed_42" / "model.pt").is_file():
        pytest.skip(f"The stored run {name} is needed for this example; stored runs are not committed.")
    return read_run(folder)


def test_example_shap_for_each_seed_on_the_stored_default_run(raw_dir):
    """explain/README.md: seed 42 of the stored default run, held-back engine 5, its first window."""
    import dataclasses

    from thesis_gnn_rul_xai.explain import longest_engine, shap_for_each_seed

    run = _stored_run(_STORED_DEFAULT)
    (explained,) = list(shap_for_each_seed(run, seeds=[42], data_dir=raw_dir))
    assert explained.seed == 42
    held = explained.prepared.validation
    units, counts = np.unique(held.units, return_counts=True)
    assert len(units) == 20
    assert [(int(c), int(u)) for c, u in sorted(zip(counts, units, strict=True), reverse=True)[:3]] == [
        (240, 5), (201, 25), (185, 82)]
    assert longest_engine(held) == 5 and list(explained.tables) == [5]

    table = explained.tables[5]
    assert len(table) == 240
    assert round(explained.reference, 3) == 91.885
    first = table.iloc[0]
    assert (int(first["end_cycle"]), float(first["rul"])) == (30, 125.0)
    assert round(float(first["predicted"]), 3) == 121.628
    values = first[list(explained.prepared.sensor_symbols)].astype(float)
    largest = values.abs().sort_values(ascending=False).index[:4].tolist()
    assert largest == ["T30", "P15", "phi", "P30"]
    assert [round(values[s], 3) for s in largest] == [14.061, 10.703, -9.475, -9.235]
    assert round(values.sum(), 3) == 29.743
    assert values.sum() == pytest.approx(float(first["predicted"]) - explained.reference, abs=1e-4)

    # The test set keeps only each engine's last window: one row per named engine.
    (on_test,) = list(shap_for_each_seed(run, seeds=[42], split="test", units=[1, 2, 3], data_dir=raw_dir))
    rows = [on_test.tables[unit].iloc[0] for unit in (1, 2, 3)]
    assert [len(on_test.tables[unit]) for unit in (1, 2, 3)] == [1, 1, 1]
    assert [(int(r["end_cycle"]), float(r["rul"]), round(float(r["predicted"]), 3)) for r in rows] == [
        (31, 112.0, 108.619), (49, 98.0, 108.083), (126, 69.0, 59.271)]
    symbols = list(on_test.prepared.sensor_symbols)
    assert [round(float(r[symbols].astype(float).sum()), 3) for r in rows] == [16.733, 16.198, -32.615]
    # No engines named: each network is only loaded and checked, for a caller explaining other windows.
    (checked,) = list(shap_for_each_seed(run, seeds=[42], units=[], data_dir=raw_dir))
    assert checked.tables == {} and round(checked.reference, 3) == 91.885

    # A record that disagrees with the saved network is refused before anything is explained.
    altered = dataclasses.replace(run, results=run.results.assign(rmse=run.results["rmse"] + 0.01))
    with pytest.raises(ValueError, match="where the run recorded"):
        next(shap_for_each_seed(altered, seeds=[42], data_dir=raw_dir))
    with pytest.raises(ValueError, match="split must be one of"):
        next(shap_for_each_seed(run, split="everything"))
    with pytest.raises(ValueError, match="name the engines with units="):
        next(shap_for_each_seed(run, split="test"))
    with pytest.raises(ValueError, match="not \\[7\\]"):
        next(shap_for_each_seed(run, seeds=[7]))
    with pytest.raises(ValueError, match="split='train'"):
        longest_engine(held.subset_by_units([]))


def test_example_the_temporal_stage_runs_once_per_window_on_the_stored_recurrent_network(raw_dir):
    """explain/README.md: T50 and Nc of seed 42's recurrent network, engine 5's window ending at cycle 30."""
    from thesis_gnn_rul_xai.explain import mean_window_baseline
    from thesis_gnn_rul_xai.training import load_seed

    model, prepared = load_seed(_stored_run(_STORED_RECURRENT), 42, data_dir=raw_dir)
    stand_in_window = mean_window_baseline(prepared.train)
    held = prepared.validation
    rows = np.flatnonzero(held.units == 5)
    first = rows[np.argmin(held.end_cycles[rows])]
    assert held.end_cycles[first] == 30
    window = held.features[first]
    symbols = list(prepared.sensor_symbols)
    t50, nc = symbols.index("T50"), symbols.index("Nc")

    only_t50, all_but_t50 = stand_in_window.copy(), window.copy()
    only_t50[t50], all_but_t50[t50] = window[t50], stand_in_window[t50]
    with torch.no_grad():
        real, stand_in, kept, replaced = (
            model.temporal(torch.from_numpy(w[None]))[0, :, 0].numpy()
            for w in (window, stand_in_window, only_t50, all_but_t50)
        )
    assert [round(float(real[t50]), 4), round(float(real[nc]), 4)] == [0.8140, 0.2757]
    assert [round(float(stand_in[t50]), 4), round(float(stand_in[nc]), 4)] == [-0.0085, -0.0234]
    # Each sensor's recurrent network reads its own readings only, so a mixed
    # window hands over each sensor's real or stand-in number, unchanged.
    is_t50 = np.arange(len(symbols)) == t50
    np.testing.assert_array_equal(kept, np.where(is_t50, real, stand_in))
    np.testing.assert_array_equal(replaced, np.where(is_t50, stand_in, real))


def test_example_the_red_four_changes_almost_every_window_on_the_stored_default_network(raw_dir):
    """explain/README.md, the red-four trap: seed 42's first four windows of engine 5, T50 handed over, Table 12 recounted."""
    from itertools import pairwise

    from thesis_gnn_rul_xai.evaluation.published import (
        SHAP_TABLE_12,
        SHAP_TABLE_12_GRAPHS,
    )
    from thesis_gnn_rul_xai.explain import mean_window_baseline, shap_values
    from thesis_gnn_rul_xai.training import load_seed

    def red_four(values, symbols):
        order = sorted(range(len(symbols)), key=lambda i: -abs(values[i]))
        return [symbols[i] for i in order[:4]]

    model, prepared = load_seed(_stored_run(_STORED_DEFAULT), 42, data_dir=raw_dir)
    symbols = list(prepared.sensor_symbols)
    held = prepared.validation
    rows = np.flatnonzero(held.units == 5)
    rows = rows[np.argsort(held.end_cycles[rows])][:5]
    assert held.end_cycles[rows].tolist() == [30, 31, 32, 33, 34]
    values = shap_values(model, held.features[rows[:4]], mean_window_baseline(prepared.train))
    fours = [red_four(v, symbols) for v in values]
    assert [[(s, round(float(v[symbols.index(s)]), 2)) for s in four] for v, four in zip(values, fours, strict=True)] == [
        [("T30", 14.06), ("P15", 10.70), ("phi", -9.48), ("P30", -9.24)],
        [("T30", 13.24), ("htBleed", 11.28), ("W31", -11.11), ("Ps30", 10.20)],
        [("htBleed", 13.89), ("T30", 11.44), ("W31", -10.97), ("W32", -8.69)],
        [("T24", 12.95), ("htBleed", 12.90), ("W31", -11.84), ("Ps30", 10.00)],
    ]
    joined = [sorted(set(after) - set(before)) for before, after in pairwise(fours)]
    assert joined == [["Ps30", "W31", "htBleed"], ["W32"], ["Ps30", "T24"]]  # six joins in three steps

    # What the two temporal stages hand the graph layers for T50 on the same five windows.
    t50 = symbols.index("T50")
    recurrent, _ = load_seed(_stored_run(_STORED_RECURRENT), 42, data_dir=raw_dir)
    with torch.no_grad():
        windows = torch.from_numpy(held.features[rows])
        default_t50 = model.temporal(windows)[:, t50, 0].numpy()
        recurrent_t50 = recurrent.temporal(windows)[:, t50, 0].numpy()
    assert [round(float(v), 3) for v in default_t50] == [-1.444, -1.115, -1.266, -1.020, -1.515]
    assert [round(float(v), 3) for v in recurrent_t50] == [0.814, 0.786, 0.782, 0.756, 0.787]

    # The paper's Table 12 counted the same way: one join in its 12 steps, phi at graph 191.
    table = [[SHAP_TABLE_12[s][k] for s in symbols] for k in range(len(SHAP_TABLE_12_GRAPHS))]
    steps = [(k, k + 1) for start in (0, 5, 10) for k in range(start, start + 4)]
    entered = {SHAP_TABLE_12_GRAPHS[b]: sorted(set(red_four(table[b], symbols)) - set(red_four(table[a], symbols)))
               for a, b in steps}
    assert {graph: names for graph, names in entered.items() if names} == {191: ["phi"]}


# --- models/estgnn.py: the temporal stage folded into Table 4's Input row ---


def test_example_the_input_row_holds_the_temporal_stage():
    """models/README.md's table: the Input row of the default and of the paper's recurrent stage."""
    adjacency = normalize_adjacency(build_physics_adjacency()[0], method="row")
    default = ESTGNN(adjacency, temporal=LastCycle(30))
    recurrent = ESTGNN(adjacency, temporal=LSTMStage(window_size=30, n_nodes=14, hidden_size=32))
    plain, learned = default.layer_summary(), recurrent.layer_summary()

    first = {key: plain[0][key] for key in ("layer", "from", "in", "out", "parameters")}
    assert first == {"layer": "Input", "from": "", "in": "(B, 14, 30)", "out": "(B, 14, 1)", "parameters": 0}
    first = {key: learned[0][key] for key in ("layer", "from", "in", "out", "parameters")}
    assert first == {"layer": "Input", "from": "LSTM", "in": "(B, 14, 30)", "out": "(B, 14, 1)",
                     "parameters": 62_753}

    # Fourteen recurrent networks of 4,480 numbers, and the 32 multipliers and one offset after them.
    stage = recurrent.temporal
    per_sensor = [sum(p.numel() for p in cell.parameters()) for cell in stage.cells]
    assert per_sensor == [4_480] * 14 and sum(per_sensor) == 62_720
    # Four parts of 32 rows each: one multiplier for the reading, 32 for the 32 numbers passed on at the
    # cycle before (not the memory: the last test in this file shows that), two offsets.
    shapes = {name: tuple(p.shape) for name, p in stage.cells[0].named_parameters()}
    assert shapes == {"weight_ih_l0": (4 * 32, 1), "weight_hh_l0": (4 * 32, 32),
                      "bias_ih_l0": (4 * 32,), "bias_hh_l0": (4 * 32,)}
    assert 4 * (32 + 32 * 32 + 2 * 32) == 4_480
    assert sum(p.numel() for p in stage.project.parameters()) == 32 + 1
    assert 62_720 + 33 == 62_753

    # The six rows below the Input row are the same, and the seven add up to the whole network.
    assert plain[1:] == learned[1:] and len(plain) == len(learned) == 7
    assert sum(row["parameters"] for row in plain) == default.count_parameters() == 61_729
    assert sum(row["parameters"] for row in learned) == recurrent.count_parameters() == 61_729 + 62_753 == 124_482


# --- explain/shap.py: one row of dynamic_shap, a label and fourteen averages ---


def test_example_a_dynamic_shap_row_on_the_stored_default_run(raw_dir):
    """explain/README.md, Dynamic: the label is capped, and a Shapley value is not a single swap."""
    import dataclasses

    from thesis_gnn_rul_xai.explain.shap import dynamic_shap, mean_window_baseline
    from thesis_gnn_rul_xai.training import load_seed

    model, prepared = load_seed(_stored_run(_STORED_DEFAULT), 42, data_dir=raw_dir)
    held, symbols = prepared.validation, list(prepared.sensor_symbols)
    baseline = mean_window_baseline(prepared.train)
    rows = np.flatnonzero(held.units == 5)
    rows = rows[np.argsort(held.end_cycles[rows])]
    first = rows[:1]
    one = dataclasses.replace(held, features=held.features[first], targets=held.targets[first],
                              units=held.units[first], end_cycles=held.end_cycles[first])
    row = dynamic_shap(model, one, baseline, unit=5, symbols=symbols).iloc[0]

    # The row: cycle, label, prediction, stand-in's prediction, and fourteen values adding up to the gap.
    assert (int(row["end_cycle"]), float(row["rul"])) == (30, 125.0)
    assert (round(float(row["predicted"]), 3), round(float(row["baseline"]), 3)) == (121.628, 91.885)
    values = row[symbols].astype(float)
    assert round(float(row["predicted"]) - float(row["baseline"]), 3) == round(values.sum(), 3) == 29.743

    # T30 joining first (alone into the stand-in window) and last (the other thirteen real).
    def predict(window):
        with torch.no_grad():
            return float(model.predict_cycles(torch.from_numpy(window[None].astype(np.float32)))[0])

    real, t30 = held.features[first[0]], symbols.index("T30")
    alone, last = baseline.copy(), real.copy()
    alone[t30], last[t30] = real[t30], baseline[t30]
    assert round(predict(alone) - predict(baseline), 3) == 19.543
    assert round(predict(real) - predict(last), 3) == 2.132
    assert round(float(values["T30"]), 3) == 14.061

    # The label is capped at 125: engine 5 ran 269 cycles, and 114 of its 240 labels sit below the truth.
    raw = np.loadtxt(raw_dir / "train_FD001.txt")
    lasted = int(raw[raw[:, 0] == 5, 1].max())
    assert lasted == 269 and lasted - 30 == 239
    truth = lasted - held.end_cycles[rows]
    assert len(rows) == 240 and float(held.targets[rows].max()) == 125.0
    assert int(np.sum(held.targets[rows] != truth)) == 114


# --- docs/assumptions/A-36.md: PyTorch's GRU against Cho et al.'s Equation 8 ---


def test_example_pytorch_gru_multiplies_the_reset_gate_in_after_the_memory_multipliers(raw_dir):
    """T50's trained GRU, seed 42 of the stored GRU run, on held-back engine 5's last window."""
    from pathlib import Path

    from thesis_gnn_rul_xai.training import load_seed, read_run

    folder = (Path(__file__).resolve().parents[1] / "reports" / "sensitivity_fd65a3b-dirty_20260929T101059Z"
              / "runs" / "FD001" / "temporal_gru")
    if not (folder / "seed_42" / "model.pt").is_file():
        pytest.skip("The sensitivity study's stored GRU run is needed for this example; stored runs are not committed.")
    model, prepared = load_seed(read_run(folder), 42, data_dir=raw_dir)
    held = prepared.validation
    rows = np.flatnonzero(held.units == 5)
    last = rows[np.argmax(held.end_cycles[rows])]
    assert held.end_cycles[last] == 269
    t50 = list(prepared.sensor_symbols).index("T50")
    x = held.features[last][t50].astype(np.float64)        # T50's 30 readings, cycles 240 to 269
    assert [round(float(v), 6) for v in x[:2]] == [1.292245, 1.830854]

    cell = model.temporal.cells[t50]                       # T50's own GRU, 32 memory slots
    h_size = cell.hidden_size
    w_reading = cell.weight_ih_l0.detach().double().numpy()[:, 0]
    w_memory = cell.weight_hh_l0.detach().double().numpy()
    b_reading = cell.bias_ih_l0.detach().double().numpy()
    b_memory = cell.bias_hh_l0.detach().double().numpy()
    reset_part, update_part, proposal_part = (slice(i * h_size, (i + 1) * h_size) for i in range(3))

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    def memories(reset_after):
        h, out = np.zeros(h_size), []
        for reading in x:
            from_reading = w_reading * reading + b_reading
            from_memory = w_memory @ h + b_memory
            r = sigmoid(from_reading[reset_part] + from_memory[reset_part])
            z = sigmoid(from_reading[update_part] + from_memory[update_part])
            if reset_after:   # PyTorch: r times (U h + c)
                proposal = np.tanh(from_reading[proposal_part] + r * from_memory[proposal_part])
            else:             # Cho et al., Equation 8: U times (r times h)
                proposal = np.tanh(from_reading[proposal_part]
                                   + w_memory[proposal_part] @ (r * h) + b_memory[proposal_part])
            h = z * h + (1 - z) * proposal
            out.append(h)
        return np.array(out)

    with torch.no_grad():
        library, _ = cell(torch.from_numpy(x.astype(np.float32)).reshape(1, 30, 1))
    library = library[0].double().numpy()
    after, before = memories(True), memories(False)
    assert np.abs(after - library).max() < 1e-6
    assert round(float(np.abs(before - library).max()), 3) == 0.505
    w_project = model.temporal.project.weight.detach().double().numpy()[0]
    b_project = float(model.temporal.project.bias.detach())
    handed_on = [round(float(w_project @ m[-1] + b_project), 3) for m in (after, before)]
    assert handed_on == [2.072, 2.267]


# --- models/README.md: which of an LSTM's two carried lists its 1,024 multipliers act on ---


def test_example_the_lstm_multipliers_act_on_what_was_passed_on_not_on_the_memory(raw_dir):
    """models/README.md: with weight_hh zeroed, the numbers passed on at the start stop mattering; the memory does not."""
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(PreprocessingConfig(), data_dir=raw_dir)
    t30 = list(prepared.sensor_symbols).index("T30")
    window = torch.from_numpy(prepared.train.features[:1, t30, :, None].astype(np.float32))
    assert tuple(window.shape) == (1, 30, 1)   # one window, 30 cycles, one reading per cycle
    torch.manual_seed(0)
    cell = LSTMStage(window_size=30, n_nodes=14, hidden_size=32).cells[t30]
    assert tuple(cell.weight_hh_l0.shape) == (4 * 32, 32)   # the 4 x 1,024 multipliers

    zeros, ones = torch.zeros(1, 1, 32), torch.ones(1, 1, 32)
    with torch.no_grad():
        cell.weight_hh_l0.zero_()
        # The starting state is (what is passed on, the memory); change one at a time.
        start = cell(window, (zeros, zeros))[0]
        other_passed_on = cell(window, (ones, zeros))[0]
        other_memory = cell(window, (zeros, ones))[0]
    assert tuple(start.shape) == (1, 30, 32)   # what is passed on after each of the 30 cycles
    assert torch.equal(start, other_passed_on)   # at every cycle, to the last digit
    # After the first cycle the starting memory still shows; the forgetting part shrinks it every cycle after.
    assert float((start[0, 0] - other_memory[0, 0]).abs().max()) > 0.1


# --- scripts/train.py: the split a run records comes from the engines it held back ---


def test_example_the_split_a_run_records_comes_from_the_engines_it_held_back(raw_dir):
    """Audit item D-4: with no engine held back a run records "none" and `nosplit`, whatever --fixed-split said."""
    import importlib.util
    from dataclasses import replace
    from pathlib import Path

    from thesis_gnn_rul_xai.config import load_config
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_train_script", root / "scripts" / "train.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    # config/fd001.yaml holds a fifth of the 100 training engines back; under
    # seed 42 these 20, the list scripts/train.py writes into seed_42/split.json.
    config = load_config(root / "config" / "fd001.yaml")
    held = run_preprocessing(config, data_dir=raw_dir)
    engines = sorted(int(unit) for unit in set(held.validation.units.tolist()))
    assert engines == [3, 5, 19, 22, 25, 26, 28, 34, 43, 51, 52, 53, 57, 60, 62, 72, 82, 93, 98, 100]
    assert script.split_record([engines], fixed_split=False) == ("varies_with_seed", "varsplit")
    assert script.split_record([engines], fixed_split=True) == ("fixed", "fixedsplit")

    # With validation_fraction 0.0 every seed holds back an empty list.
    nothing = replace(config, validation_fraction=0.0)
    first = run_preprocessing(nothing, data_dir=raw_dir)
    assert len(first.validation) == 0
    assert script.split_record([[], [], [], [], []], fixed_split=False) == ("none", "nosplit")
    assert script.split_record([[]], fixed_split=True) == ("none", "nosplit")

    # On FD001, which has one operating condition, the seed then changes
    # nothing the preprocessing hands on, not even the scaling table. The next
    # example is a case where it does change the table. (Corrected 2026-10-03:
    # this comment said the FD001 case was why a run with nothing held back may
    # be rebuilt under each seed whatever it was prepared under.)
    second = run_preprocessing(replace(nothing, seed=43), data_dir=raw_dir)
    for name in ("train", "test"):
        a, b = getattr(first, name), getattr(second, name)
        assert np.array_equal(a.features, b.features) and np.array_equal(a.targets, b.targets)
    assert first.normalizer.statistics_.equals(second.normalizer.statistics_)


def test_example_with_nothing_held_back_every_seed_is_prepared_under_its_own_seed(raw_dir):
    """Audit item D-4: --fixed-split shares one preparation only when engines are held back."""
    import importlib.util
    from dataclasses import replace
    from pathlib import Path

    from thesis_gnn_rul_xai.config import load_config
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_train_script", root / "scripts" / "train.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    # Engines held back: --fixed-split prepares the data once, under the first
    # seed, holding back the same 20 engines for every seed.
    config = load_config(root / "config" / "fd001.yaml")
    shared = script.shared_preparation(config, True, raw_dir)
    assert sorted(set(shared.validation.units.tolist()))[:5] == [3, 5, 19, 22, 25]
    assert len(set(shared.validation.units.tolist())) == 20
    # None held back: nothing is shared, and each seed is prepared under itself,
    # exactly as a run recorded "none" is rebuilt.
    assert script.shared_preparation(replace(config, validation_fraction=0.0), True, raw_dir) is None
    assert script.shared_preparation(config, False, raw_dir) is None

    # Why it matters. FD002 has six operating conditions; under min-max scaling
    # per condition they are found by a clustering started from the seed, which
    # numbers them differently for each seed. The inputs come out the same to
    # the last digit, but the table of what was measured per condition does not.
    if not (raw_dir / "train_FD002.txt").is_file():
        pytest.skip("FD002 is not in data/raw")
    fd002 = replace(config, subset="FD002", validation_fraction=0.0,
                    normalization="minmax_per_condition")
    under_42 = run_preprocessing(replace(fd002, seed=42), data_dir=raw_dir)
    under_43 = run_preprocessing(replace(fd002, seed=43), data_dir=raw_dir)
    for name in ("train", "test"):
        a, b = getattr(under_42, name), getattr(under_43, name)
        assert np.array_equal(a.features, b.features) and np.array_equal(a.targets, b.targets)
    first_row = [table.statistics_.iloc[0] for table in (under_42.normalizer, under_43.normalizer)]
    # Condition 0, sensor 2: the rows of one flight condition under seed 42,
    # of another under seed 43.
    assert [(row["condition"], row["column"], int(row["n_rows"]), row["min"]) for row in first_row] == [
        (0, "sensor_2", 13458, pytest.approx(542.575)), (0, "sensor_2", 8122, pytest.approx(571.8475))]
    # So one seed's saved table is not the one a reload under another rebuilds.
    assert not under_42.normalizer.statistics_.equals(under_43.normalizer.statistics_)
