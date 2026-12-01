"""Whether the usual set's 42 strongest pairs are the paper set's 41 strongest plus NRc–Nc, for seeds 42 to 46.

Builds the correlation graph as the pipeline does (training engines only, after
smoothing and rescaling, assumption A-27) but with a chosen number of
connections, for both sets, and compares the pairs. Needs the FD001 files and
no trained network.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from thesis_gnn_rul_xai.config import load_config
from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
from thesis_gnn_rul_xai.data.sensors import UNIT_COL, sensor_columns, sensor_symbols
from thesis_gnn_rul_xai.graph.adjacency import build_correlation_adjacency
from thesis_gnn_rul_xai.utils.paths import project_root, raw_data_dir


def pairs(sensor_set: str, seed: int, n_edges: int) -> set[frozenset[str]]:
    """The n_edges most strongly correlated pairs of this set's sensors on this seed's training engines."""
    base = load_config(project_root() / "config" / "fd001.yaml")
    prepared = run_preprocessing(replace(base, sensor_set=sensor_set, graph="correlation", seed=seed),
                                 data_dir=raw_data_dir(), keep_frames=True)
    train = prepared.frames["train"]
    rows = train[train[UNIT_COL].isin(np.unique(prepared.train.units))]
    symbols = sensor_symbols(sensor_set)
    matrix, _ = build_correlation_adjacency(rows, list(sensor_columns(sensor_set)), n_edges=n_edges, symbols=symbols)
    if n_edges == 41 and sensor_set == "paper":
        assert np.array_equal(matrix, prepared.adjacency_raw), "not the pipeline's own graph"
    if n_edges == 46 and sensor_set == "common":
        assert np.array_equal(matrix, prepared.adjacency_raw), "not the pipeline's own graph"
    i, j = np.nonzero(np.triu(matrix, k=1))
    return {frozenset((symbols[a], symbols[b])) for a, b in zip(i, j, strict=True)}


def main() -> int:
    for seed in (42, 43, 44, 45, 46):
        paper = pairs("paper", seed, 41)
        pairs("common", seed, 46)
        usual = pairs("common", seed, 42)
        extra = usual - paper
        print(f"seed {seed}: usual set's 42 minus paper's 41 = {sorted(tuple(sorted(p)) for p in extra)}; "
              f"paper's 41 all in it: {paper <= usual}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
