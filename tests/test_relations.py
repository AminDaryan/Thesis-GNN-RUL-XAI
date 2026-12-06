"""The labels on the paper's 41 connections, and the graph layers that give each label its own weights.

src/thesis_gnn_rul_xai/graph/README.md lists every label and where it comes
from; src/thesis_gnn_rul_xai/models/README.md explains the layers;
docs/assumptions/A-46.md records the choices. None of this is in the paper.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from thesis_gnn_rul_xai.data.sensors import PAPER_SENSOR_SYMBOLS
from thesis_gnn_rul_xai.graph import relations as relations_module
from thesis_gnn_rul_xai.graph.adjacency import (
    PHYSICS_ADJACENCY_ROWS,
    build_physics_adjacency,
    connections_of,
    normalize_adjacency,
)
from thesis_gnn_rul_xai.graph.relations import (
    EDGE_LABELS,
    NO_RELATION,
    RELATION_TYPES,
    RELATIONS,
    SELF_RELATION,
    edge_label_record,
    relation_table,
    rgcn_refusal,
)

TABLE_3 = np.array([PHYSICS_ADJACENCY_ROWS[s] for s in PAPER_SENSOR_SYMBOLS])

# The pairs Wen et al. (2026, Section 2.3.1, p. 5) name as examples of each
# step, copied from the paper's text here rather than from relations.py, so a
# label moved there by mistake is caught. phi-W32 is named under step 4 but is
# not a connection of Table 3 (finding F-07), and Nf-NRf, named under steps 2
# and 3, keeps step 2.
NAMED_BY_THE_PAPER = {
    ("P30", "Ps30"): "same_station",
    ("Nf", "NRf"): "speed_correction",
    ("T24", "T30"): "thermodynamic_process",
    ("T30", "T50"): "thermodynamic_process",
    ("P15", "Nf"): "thermodynamic_process",
    ("P15", "NRf"): "thermodynamic_process",
    ("P15", "BPR"): "thermodynamic_process",
    ("Nf", "BPR"): "thermodynamic_process",
    ("NRf", "BPR"): "thermodynamic_process",
    ("T30", "phi"): "combustion_control",
    ("P30", "phi"): "combustion_control",
    ("Ps30", "phi"): "combustion_control",
    ("phi", "htBleed"): "combustion_control",
    ("phi", "W31"): "combustion_control",
    ("htBleed", "W31"): "cooling",
    ("htBleed", "W32"): "cooling",
    ("W31", "W32"): "cooling",
}


def test_every_connection_of_table_3_has_one_label_and_nothing_else_has_one():
    """41 labels, one per connection of Table 3, each pair written in sensor order."""
    joined = {(PAPER_SENSOR_SYMBOLS[i], PAPER_SENSOR_SYMBOLS[j]) for i, j in connections_of(TABLE_3)}
    assert set(EDGE_LABELS) == joined
    assert len(EDGE_LABELS) == 41


def test_the_pairs_the_paper_names_get_the_step_that_names_them():
    """Seventeen labels come from the paper's examples; each is the step whose example names the pair."""
    from_the_paper = {pair: step for pair, (step, source) in EDGE_LABELS.items() if source == "paper"}
    assert from_the_paper == NAMED_BY_THE_PAPER
    assert ("phi", "W32") not in EDGE_LABELS and TABLE_3[
        PAPER_SENSOR_SYMBOLS.index("phi"), PAPER_SENSOR_SYMBOLS.index("W32")] == 0


def test_the_labels_add_up_by_step_and_by_source():
    """Same station 3, speed correction 1, thermodynamic process 20, combustion and control 12, cooling 5; 17 from the paper, 24 chosen."""
    by_step = Counter(step for step, _ in EDGE_LABELS.values())
    assert dict(by_step) == {"same_station": 3, "speed_correction": 1, "thermodynamic_process": 20,
                             "combustion_control": 12, "cooling": 5}
    by_source = Counter(source for _, source in EDGE_LABELS.values())
    assert dict(by_source) == {"paper": 17, "A-46": 24}
    chosen = Counter(step for step, source in EDGE_LABELS.values() if source == "A-46")
    assert dict(chosen) == {"same_station": 2, "thermodynamic_process": 13,
                            "combustion_control": 7, "cooling": 2}


def test_the_label_table_numbers_each_pair():
    """0 on the diagonal, 1 to 5 for the steps in the paper's order, -1 where Table 3 has a 0."""
    table = relation_table(PAPER_SENSOR_SYMBOLS)
    assert table.shape == (14, 14) and table.dtype == np.int64
    assert np.array_equal(table, table.T)
    assert (np.diag(table) == SELF_RELATION).all()
    assert np.array_equal(table > SELF_RELATION, TABLE_3 > 0)
    assert dict(Counter(table.ravel().tolist())) == {NO_RELATION: 100, 0: 14, 1: 6, 2: 2, 3: 40, 4: 24, 5: 10}
    assert RELATIONS.index("speed_correction") + 1 == 2 and RELATION_TYPES == 6


def test_p15_and_nf_share_a_row_of_the_graph_but_not_a_row_of_labels():
    """The worked example of graph/README.md, "A worked example: P15 and Nf"."""
    position = {s: i for i, s in enumerate(PAPER_SENSOR_SYMBOLS)}
    graph = normalize_adjacency(build_physics_adjacency()[0], method="row")
    p15, nf = position["P15"], position["Nf"]
    assert np.array_equal(graph[p15], graph[nf])
    columns = [position[s] for s in ("T24", "P15", "Nf", "NRf", "BPR")]
    assert np.allclose(graph[p15, columns], 0.2) and np.isclose(graph[p15].sum(), 1.0)
    table = relation_table(PAPER_SENSOR_SYMBOLS)
    assert table[p15, columns].tolist() == [3, 0, 3, 3, 3]
    assert table[nf, columns].tolist() == [3, 3, 0, 2, 3]
    others = [i for i in range(14) if i not in columns]
    assert (table[p15, others] == NO_RELATION).all() and (table[nf, others] == NO_RELATION).all()


def test_no_two_sensors_share_a_row_of_labels():
    """Table 3 with each sensor joined to itself has three groups of identical rows; the labels leave none."""
    plain = TABLE_3 + np.eye(14, dtype=TABLE_3.dtype)
    groups = Counter(row.tobytes() for row in plain)
    assert sorted(count for count in groups.values() if count > 1) == [2, 2, 4]
    table = relation_table(PAPER_SENSOR_SYMBOLS)
    assert len({row.tobytes() for row in table}) == 14


def test_the_label_table_follows_the_order_it_is_given_and_refuses_unknown_sensors():
    """Labels are looked up by name, so any order of the paper's sensors works; NRc has no row in Table 3."""
    reverse = list(reversed(PAPER_SENSOR_SYMBOLS))
    assert np.array_equal(relation_table(reverse), relation_table(PAPER_SENSOR_SYMBOLS)[::-1, ::-1])
    with pytest.raises(ValueError, match="NRc"):
        relation_table([*PAPER_SENSOR_SYMBOLS[:3], "NRc"])
    with pytest.raises(ValueError, match="once"):
        relation_table(["T24", "T24"])


def test_a_run_records_every_label_with_its_source():
    """What scripts/train.py writes into summary.json under edge_labels."""
    record = edge_label_record(PAPER_SENSOR_SYMBOLS)
    assert len(record) == 41
    assert ["P30", "Ps30", "same_station", "paper"] in record
    assert ["T50", "W32", "cooling", "A-46"] in record
    assert json.loads(json.dumps(record)) == record


def test_the_labels_run_on_the_papers_graph_and_on_zhous_graph_only():
    """The refusal sentence, empty where the labelled layers can run: Table 3 on the paper's sensors, Zhou's rules on any set."""
    assert rgcn_refusal("physics", "paper") == ""
    assert rgcn_refusal(None, None) == ""
    assert "NRc" in rgcn_refusal("physics", "common")
    for sensor_set in ("paper", "common", "ncmapss"):
        assert rgcn_refusal("zhou", sensor_set) == ""
    for graph in ("complete", "correlation", "random", "rewired", "ren"):
        refusal = rgcn_refusal(graph, "paper")
        assert f"the {graph} graph" in refusal and "A-46" in refusal and "A-51" in refusal
    for graph in ("complete", "correlation"):
        refusal = rgcn_refusal(graph, "ncmapss")
        assert f"the {graph} graph" in refusal and "need the zhou graph" in refusal and "A-51" in refusal


# --- Zhou et al. (2027)'s graph: each connection labelled by its process ----

# One pair for each way a process joins two variables, written from Zhou et al.
# (2027, pages 5 and 6) here rather than from published.py, so a process moved
# there by mistake is caught. Names are this project's: "Mach" is their "XM".
ZHOU_WRITTEN_UNDER = {
    ("Mach", "T24"): "operating_condition",      # Eq. (4): every input acts on every response
    ("Wf", "Nc"): "operating_condition",         # Wf is an input of Eq. (3), a speed a response
    ("T2", "P2"): None,                          # two inputs are never joined (after Eq. 3)
    ("Nf", "Nc"): "mechanical_transmission",     # Eq. (5), read as assumption A-45 reads it
    ("Nc", "Ps30"): "mechanical_transmission",
    ("phi", "Ps30"): "mechanical_transmission",  # Eq. (8), written under (2)
    ("T24", "P21"): "temperature_evolution",     # Eq. (13): C_T24 = {P21, P24, ...}
    ("T30", "T24"): "temperature_evolution",
    ("T48", "P40"): "temperature_evolution",
    ("T50", "P50"): "temperature_evolution",
    ("P24", "P21"): "pressure_evolution",        # Eq. (15): C_P24 = {P21, ...}
    ("P15", "BPR"): "pressure_evolution",        # Eq. (15): C_P15 = {BPR, ...}
    ("Ps30", "P30"): "pressure_evolution",
    ("htBleed", "T30"): "bleed_air",             # Eq. (16)
    ("W32", "Ps30"): "bleed_air",
    ("T24", "T50"): None,                        # in neither's coupling set
}


def test_each_pair_takes_the_process_its_rule_is_written_under():
    """The pairs above, both ways round."""
    from thesis_gnn_rul_xai.graph.published import zhou_process

    for (first, second), process in ZHOU_WRITTEN_UNDER.items():
        assert zhou_process(first, second) == process, (first, second)
        assert zhou_process(second, first) == process, (second, first)
    with pytest.raises(ValueError, match="itself"):
        zhou_process("T24", "T24")


def test_zhou_labels_on_ncmapss_count_by_process():
    """72 pairs from the 6 operating inputs to the 12 other inputs; 21 from the 2 speeds; 7 temperature and 2 pressure pairs; no bleed variable."""
    from thesis_gnn_rul_xai.data.sensors import NCMAPSS_SENSOR_SYMBOLS
    from thesis_gnn_rul_xai.graph.relations import ZHOU_RELATIONS

    record = edge_label_record(NCMAPSS_SENSOR_SYMBOLS, "zhou")
    assert dict(Counter(relation for _, _, relation, _ in record)) == {
        "operating_condition": 6 * 12, "mechanical_transmission": 11 + 10,
        "temperature_evolution": 7, "pressure_evolution": 2}
    gas_path = {tuple(sorted((a, b))): relation for a, b, relation, _ in record
                if relation in ("temperature_evolution", "pressure_evolution")}
    assert gas_path == {
        ("P21", "T24"): "temperature_evolution", ("P24", "T24"): "temperature_evolution",
        ("T24", "T30"): "temperature_evolution", ("P24", "T30"): "temperature_evolution",
        ("P40", "T48"): "temperature_evolution", ("T48", "T50"): "temperature_evolution",
        ("P50", "T50"): "temperature_evolution",
        ("P21", "P24"): "pressure_evolution", ("P40", "P50"): "pressure_evolution"}
    assert {source for _, _, _, source in record} == {"A-51"}
    table = relation_table(NCMAPSS_SENSOR_SYMBOLS, "zhou")
    assert ZHOU_RELATIONS.index("bleed_air") + 1 not in table


def test_zhou_labels_on_the_papers_sensors_count_by_process():
    """No operating input among C-MAPSS's sensors; the three speeds and phi-Ps30 37, bleed 9, and two each of temperature and pressure."""
    record = edge_label_record(PAPER_SENSOR_SYMBOLS, "zhou")
    assert len(record) == 50
    assert dict(Counter(relation for _, _, relation, _ in record)) == {
        "mechanical_transmission": 3 * 11 + 3 + 1, "temperature_evolution": 2,
        "pressure_evolution": 2, "bleed_air": 3 * 3}


def test_zhou_labels_follow_the_graph_on_every_sensor_set():
    """A label exactly where build_zhou_adjacency joins a pair, numbered 1 to 5 in the order of Table 2."""
    from thesis_gnn_rul_xai.data.sensors import SENSOR_SET_SYMBOLS
    from thesis_gnn_rul_xai.graph.published import build_zhou_adjacency
    from thesis_gnn_rul_xai.graph.relations import ZHOU_RELATIONS, relation_names

    assert relation_names("zhou") == ZHOU_RELATIONS == (
        "operating_condition", "mechanical_transmission", "temperature_evolution",
        "pressure_evolution", "bleed_air")
    assert relation_names("physics") == RELATIONS
    with pytest.raises(ValueError, match="carry labels"):
        relation_names("complete")
    for sensor_set, symbols in SENSOR_SET_SYMBOLS.items():
        table = relation_table(symbols, "zhou")
        assert np.array_equal(table > SELF_RELATION, build_zhou_adjacency(sensor_set)[0] > 0), sensor_set
        assert np.array_equal(table, table.T) and (np.diag(table) == SELF_RELATION).all()


# --- the layer and the network --------------------------------------------

torch = pytest.importorskip("torch")

from thesis_gnn_rul_xai.explain import (  # noqa: E402
    LABELLED_GRAPH_LAYERS,
    walk_relevance,
)
from thesis_gnn_rul_xai.explain.walks import indistinguishable_sensors  # noqa: E402
from thesis_gnn_rul_xai.models import (  # noqa: E402
    ESTGNN,
    GraphConvolution,
    ModelConfig,
    RelationalGraphConvolution,
    build_model,
)


def _graph() -> np.ndarray:
    return normalize_adjacency(build_physics_adjacency()[0], method="row")


def test_six_equal_tables_give_the_papers_layer_number_for_number():
    """The six parts of the graph add up to it, so equal tables reduce the labelled layer to the paper's."""
    graph = torch.as_tensor(_graph(), dtype=torch.float32)
    torch.manual_seed(0)
    plain = GraphConvolution(3, 5)
    labelled = RelationalGraphConvolution(3, 5, relation_table(PAPER_SENSOR_SYMBOLS))
    with torch.no_grad():
        labelled.weight.copy_(plain.weight.expand(RELATION_TYPES, -1, -1))
    features = torch.randn(4, 14, 3)
    assert torch.allclose(labelled(features, graph), plain(features, graph), atol=1e-6)


def test_on_ncmapss_the_bleed_air_multipliers_receive_nothing():
    """No N-CMAPSS input belongs to the bleed-air process, so its matrix gets no gradient and keeps its starting values."""
    from thesis_gnn_rul_xai.data.sensors import NCMAPSS_SENSOR_SYMBOLS
    from thesis_gnn_rul_xai.graph.published import build_zhou_adjacency
    from thesis_gnn_rul_xai.graph.relations import ZHOU_RELATIONS

    graph = torch.as_tensor(normalize_adjacency(build_zhou_adjacency("ncmapss")[0], method="row"),
                            dtype=torch.float32)
    torch.manual_seed(0)
    layer = RelationalGraphConvolution(3, 5, relation_table(NCMAPSS_SENSOR_SYMBOLS, "zhou"))
    layer(torch.randn(4, 18, 3), graph).square().sum().backward()
    by_kind = layer.weight.grad.abs().sum(dim=(1, 2))
    bleed = ZHOU_RELATIONS.index("bleed_air") + 1
    assert by_kind[bleed] == 0
    assert (by_kind[[k for k in range(RELATION_TYPES) if k != bleed]] > 0).all()


def test_the_labelled_layer_refuses_what_it_has_no_table_for():
    """A connection without a label, and label tables that are not square, symmetric or numbered 0 to 5."""
    table = relation_table(PAPER_SENSOR_SYMBOLS)
    layer = RelationalGraphConvolution(1, 2, table)
    complete = torch.full((14, 14), 1 / 14)
    with pytest.raises(ValueError, match="no label"):
        layer(torch.zeros(1, 14, 1), complete)
    with pytest.raises(ValueError, match="square"):
        RelationalGraphConvolution(1, 2, table[:3])
    lopsided = table.copy()
    lopsided[0, 5] = 4
    with pytest.raises(ValueError, match="symmetric"):
        RelationalGraphConvolution(1, 2, lopsided)
    no_self = table.copy()
    no_self[2, 2] = 1
    with pytest.raises(ValueError, match="itself"):
        RelationalGraphConvolution(1, 2, no_self)
    unknown = table.copy()
    unknown[0, 1] = unknown[1, 0] = RELATION_TYPES
    with pytest.raises(ValueError, match="between 1 and 5"):
        RelationalGraphConvolution(1, 2, unknown)


@pytest.mark.parametrize("temporal,plain,labelled", [("last_cycle", 61_729, 82_369), ("lstm", 124_482, 145_122)])
def test_how_many_numbers_each_network_learns(temporal, plain, labelled):
    """Six tables in each graph layer instead of one: 5 x (1 x 32 + 32 x 64 + 64 x 32) = 20,640 more."""
    counts = {}
    for spatial in ("gcn", "rgcn"):
        model = build_model(_graph(), ModelConfig(temporal=temporal, spatial=spatial), window_size=30,
                            rul_max=125, sensor_symbols=PAPER_SENSOR_SYMBOLS)
        counts[spatial] = model.count_parameters()
    assert counts == {"gcn": plain, "rgcn": labelled}
    assert labelled - plain == 5 * (1 * 32 + 32 * 64 + 64 * 32) == 20_640


def test_the_default_network_is_unchanged():
    """The paper's layers, its fingerprint and its record stay as they were before the option existed."""
    config = ModelConfig()
    assert config.digest() == "4e49f2" and "spatial" not in config.to_dict()
    model = build_model(_graph(), config, window_size=30, rul_max=125)
    assert all(type(layer) is GraphConvolution for layer in model.graph_layers)
    assert not any(key.endswith(".relations") for key in model.state_dict())
    assert [row["layer"] for row in model.layer_summary()][1:4] == ["GCN-1", "GCN-2", "GCN-3"]
    labelled = ModelConfig(spatial="rgcn")
    assert labelled.to_dict()["spatial"] == "rgcn" and labelled.digest() != config.digest()


def test_a_labelled_network_is_named_apart_and_carries_its_labels():
    """R-GCN rows in the layer table, and each layer's label grid saved with its weights."""
    model = build_model(_graph(), ModelConfig(spatial="rgcn"), window_size=30, rul_max=125,
                        sensor_symbols=PAPER_SENSOR_SYMBOLS)
    rows = model.layer_summary()
    assert [(row["layer"], row["type"], row["parameters"]) for row in rows[1:4]] == [
        ("R-GCN-1", "R-GCN", 192), ("R-GCN-2", "R-GCN", 12_288), ("R-GCN-3", "R-GCN", 12_288)]
    state = model.state_dict()
    for index in range(3):
        assert torch.equal(state[f"graph_layers.{index}.relations"],
                           torch.as_tensor(relation_table(PAPER_SENSOR_SYMBOLS)))


def test_a_labelled_network_on_ncmapss_carries_zhous_labels():
    """build_model with graph='zhou' puts Zhou's processes in every labelled layer; the paper's labels refuse these inputs."""
    from thesis_gnn_rul_xai.data.sensors import NCMAPSS_SENSOR_SYMBOLS
    from thesis_gnn_rul_xai.graph.published import build_zhou_adjacency

    graph = normalize_adjacency(build_zhou_adjacency("ncmapss")[0], method="row")
    model = build_model(graph, ModelConfig(spatial="rgcn"), window_size=30, rul_max=125,
                        sensor_symbols=NCMAPSS_SENSOR_SYMBOLS, graph="zhou")
    expected = torch.as_tensor(relation_table(NCMAPSS_SENSOR_SYMBOLS, "zhou"))
    for index in range(3):
        assert torch.equal(model.state_dict()[f"graph_layers.{index}.relations"], expected)
    with pytest.raises(ValueError, match="Table 3"):
        build_model(graph, ModelConfig(spatial="rgcn"), window_size=30, rul_max=125,
                    sensor_symbols=NCMAPSS_SENSOR_SYMBOLS)


def test_the_network_refuses_labels_it_cannot_use():
    """No names, labels on the paper's layers, and labels that do not match the graph."""
    with pytest.raises(ValueError, match="sensor_symbols"):
        build_model(_graph(), ModelConfig(spatial="rgcn"), window_size=30, rul_max=125)
    table = relation_table(PAPER_SENSOR_SYMBOLS)
    with pytest.raises(ValueError, match="nothing would read them"):
        ESTGNN(_graph(), relations=table)
    with pytest.raises(ValueError, match="needs a label"):
        ESTGNN(_graph(), spatial="rgcn")
    complete = np.full((14, 14), 1 / 14)
    with pytest.raises(ValueError, match="disagree"):
        ESTGNN(complete, spatial="rgcn", relations=table)


def test_walks_refuse_a_labelled_network_and_no_sensors_are_grouped():
    """The split into walks has no rule for these layers; the labels leave no two sensors alike."""
    model = build_model(_graph(), ModelConfig(spatial="rgcn"), window_size=1, rul_max=125,
                        sensor_symbols=PAPER_SENSOR_SYMBOLS)
    with pytest.raises(TypeError, match="rgcn"):
        walk_relevance(model, np.zeros((14, 1), dtype=np.float32))
    assert "A-46" in LABELLED_GRAPH_LAYERS
    assert indistinguishable_sensors(model, PAPER_SENSOR_SYMBOLS) == []
    plain = build_model(_graph(), ModelConfig(), window_size=1, rul_max=125)
    assert len(indistinguishable_sensors(plain, PAPER_SENSOR_SYMBOLS)) == 3


def test_a_stored_labelled_network_reloads_and_a_changed_label_is_refused(tmp_path, raw_dir, monkeypatch):
    """load_seed rebuilds the labels from the code and refuses the run when one has changed since training."""
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
    from thesis_gnn_rul_xai.training import load_seed, read_run

    settings = PreprocessingConfig(window_size=20, validation_fraction=0.25, seed=7)
    config = ModelConfig(spatial="rgcn")
    run = tmp_path / "fd001_physics_row_cap_1seed_varsplit_rgcn_test"
    (run / "seed_7").mkdir(parents=True)
    settings.save(run / "preprocessing_config.yaml")
    config.save(run / "model_config.yaml")
    pd.DataFrame({"seed": [7], "rmse": [20.0]}).to_csv(run / "results.csv", index=False)
    (run / "summary.json").write_text(json.dumps({
        "seeds": 1, "split": "varies_with_seed", "commit": "abc1234",
        "temporal_stage": "last_cycle", "model": config.to_dict(), "finished_utc": "20261205T000000Z",
    }), encoding="utf-8")
    prepared = run_preprocessing(replace(settings, seed=7), data_dir=raw_dir)
    torch.manual_seed(7)
    trained = build_model(prepared.adjacency_normalized, config, window_size=20, rul_max=125,
                          sensor_symbols=prepared.sensor_symbols)
    torch.save(trained.state_dict(), run / "seed_7" / "model.pt")

    model, _ = load_seed(read_run(run), 7, data_dir=raw_dir)
    for name, tensor in trained.state_dict().items():
        assert torch.equal(model.state_dict()[name], tensor), name

    monkeypatch.setitem(relations_module.EDGE_LABELS, ("T50", "W31"), ("thermodynamic_process", "A-46"))
    with pytest.raises(ValueError, match="T50-W31 cooling -> thermodynamic_process"):
        load_seed(read_run(run), 7, data_dir=raw_dir)
