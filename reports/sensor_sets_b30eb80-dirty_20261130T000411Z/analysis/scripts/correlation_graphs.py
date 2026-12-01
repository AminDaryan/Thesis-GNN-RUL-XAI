"""The correlation graph each seed draws for both sets: islands, connections shared with the set's own graph, NRc's.

Each seed draws its correlation graph from its own training engines
(assumption A-27), so this builds it for seeds 42 to 46 and both sets and
prints what differs: which sensors are joined to nothing, which parts the graph
falls into, how many of its connections the set's engineering graph also has,
and how many connections join the twelve sensors both sets share and that are
in neither set's island. Needs the FD001 files and no trained network.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.sparse.csgraph import connected_components

from thesis_gnn_rul_xai.config import load_config
from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
from thesis_gnn_rul_xai.graph.adjacency import build_physics_adjacency
from thesis_gnn_rul_xai.utils.paths import project_root, raw_data_dir

TWELVE = ["T24", "T30", "T50", "P30", "Nf", "Ps30", "phi", "NRf", "BPR", "htBleed", "W31", "W32"]


def main() -> int:
    base = load_config(project_root() / "config" / "fd001.yaml")
    for sensor_set in ("paper", "common"):
        engineering, _ = build_physics_adjacency(sensor_set, "like_nc")
        for seed in (42, 43, 44, 45, 46):
            prepared = run_preprocessing(replace(base, sensor_set=sensor_set, graph="correlation", seed=seed),
                                         data_dir=raw_data_dir())
            symbols = list(prepared.sensor_symbols)
            raw = prepared.adjacency_raw
            joined = (raw - np.diag(np.diag(raw))) > 0
            count, labels = connected_components(joined, directed=False)
            parts = sorted(([symbols[i] for i in range(len(symbols)) if labels[i] == k] for k in range(count)), key=len)
            shared = int((joined & (engineering > 0)).sum() // 2)
            twelve = [symbols.index(s) for s in TWELVE]
            among_twelve = int(joined[np.ix_(twelve, twelve)].sum() // 2)
            alone = [s for s, row in zip(symbols, joined, strict=True) if not row.any()]
            nrc = [symbols[j] for j in np.flatnonzero(joined[symbols.index("NRc")])] if "NRc" in symbols else None
            print(f"{sensor_set} seed {seed}: {int(joined.sum() // 2)} connections, {shared} also in its own "
                  f"engineering graph, {among_twelve} among the twelve shared sensors; parts other than the "
                  f"largest {parts[:-1]}; joined to nothing {alone}; NRc joined to {nrc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
