#!/usr/bin/env python3
"""
Do the explanations of a battery run point to the true cause?
=============================================================

For every seed of a stored battery run, at the last window of every test cell
whose life one cause clearly ended (assumption A-58):

1. **The network itself.** One cause's share of the charge shifts is taken back
   out of the input. The cause that raises the predicted life most is the one
   the network acts on.
2. **Each explanation.** The 14 voltage ranges are ranked by exact Shapley
   values and by GNN-LRP's walks. The cause whose expected ranking agrees best
   is the one the explanation points to.
3. **Controls.** The same rankings of an untrained network, and a ranking that
   uses no network: how far each range is from its average. For the first
   question, an untrained network and the cause that cost the most capacity.

Shapley values are also measured against a fresh cell instead of the average
window, and the connections are set beside the charge that crossed each border.
Gradient boosting on the capacity alone, and on the same 42 numbers the network
reads, shows how much the shape of the curve adds.

The answer is written to ``battery_truth/`` in the run's folder::

    python scripts/battery_truth.py --run reports/<run directory>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis_gnn_rul_xai.data.battery import (
    CAUSES,
    cause_fingerprints,
    load_battery_subset,
)
from thesis_gnn_rul_xai.data.sensors import BATTERY_SENSOR_SYMBOLS, CYCLE_COL, UNIT_COL
from thesis_gnn_rul_xai.explain.battery_truth import (
    agreement,
    border_crossings,
    cause_effects,
    last_windows,
    named_causes,
    window_shifts,
)
from thesis_gnn_rul_xai.utils.logging_setup import configure_logging
from thesis_gnn_rul_xai.utils.paths import raw_data_dir
from thesis_gnn_rul_xai.utils.provenance import current_commit, utc_stamp


def main() -> int:
    parser = argparse.ArgumentParser(description="Test a battery run's explanations against the true causes.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--run", required=True, help="The run directory, or its name inside reports/")
    parser.add_argument("--data-dir", type=Path, default=None)
    arguments = parser.parse_args()
    configure_logging(logging.WARNING)

    import torch

    from thesis_gnn_rul_xai.explain import (
        connection_relevance,
        mean_window_baseline,
        node_relevance,
        shap_values,
        walk_relevance,
    )
    from thesis_gnn_rul_xai.models import build_model
    from thesis_gnn_rul_xai.training import load_seed, read_run

    run = read_run(arguments.run)
    if run.preprocessing.dataset != "battery":
        raise SystemExit(f"{run.name} is not a battery run.")
    data = load_battery_subset(run.preprocessing.subset, data_dir=arguments.data_dir or raw_data_dir())
    expected = cause_fingerprints(data)
    crossings = border_crossings(data)
    cells = data.cells.set_index(UNIT_COL)
    symbols = list(BATTERY_SENSOR_SYMBOLS)
    rows, matrices, per_cell, borders, errors = [], [], [], [], []
    for seed in run.seeds:
        started = time.perf_counter()
        model, prepared = load_seed(run, seed, data_dir=arguments.data_dir)
        model.eval()

        def predict(features: np.ndarray, network=model) -> np.ndarray:
            with torch.no_grad():
                return network.predict_cycles(torch.from_numpy(features)).numpy().astype(float)

        test = prepared.test
        statistics = prepared.normalizer.statistics_.set_index("column").loc[symbols]
        spread = (statistics["std"] if run.preprocessing.normalization == "zscore"
                  else statistics["max"] - statistics["min"]).to_numpy(float)
        # The network itself, over every window of the clear cells: by how far
        # the cell is from its end of life.
        clear = cells.loc[test.units, "clear"].to_numpy()
        true = cells.loc[test.units, "cause"].to_numpy()
        shifts = window_shifts(data, test.units, test.end_cycles, test.features.shape[2], spread)
        effects = cause_effects(predict, test.features, shifts)
        last = last_windows(test)
        last = last[clear[last]]
        early = np.flatnonzero(clear & (test.end_cycles == test.end_cycles.min()) & (test.targets >= 200))
        torch.manual_seed(seed)
        untrained = build_model(prepared.adjacency_normalized, run.model_config, window_size=test.features.shape[2],
                                rul_max=run.preprocessing.rul_max, sensor_symbols=prepared.sensor_symbols,
                                graph=run.preprocessing.graph).eval()
        for name, scores in {
            "network, cause taken out": effects,
            "untrained network, cause taken out": cause_effects(partial(predict, network=untrained),
                                                                test.features, shifts),
            "no network, cause that cost most capacity": -(shifts[:, :, -1] * spread[None, :, None]).sum(axis=1),
        }.items():
            for when, chosen in (("last", last), ("first, 200+ cycles left", early)):
                rows.append({"seed": seed, "ranking": name, "windows": when,
                             **named_causes(scores[chosen], true[chosen])})
        # The 14 charges add up to the capacity, so their weighted sum is the capacity plus a constant.
        seen = [prepared.train.features.astype(float), test.features.astype(float)]
        guesses = {"network": predict(test.features)}
        for name, (fitted, asked) in {
            "boosting, capacity at the three check-ups": [(x * spread[:, None]).sum(axis=1) for x in seen],
            "boosting, the network's 42 numbers": [x.reshape(len(x), -1) for x in seen],
        }.items():
            boosting = GradientBoostingRegressor(random_state=seed).fit(fitted, prepared.train.targets)
            guesses[name] = boosting.predict(asked)
        errors += [{"seed": seed, "model": name, "rmse": float(np.sqrt(np.mean((guess - test.targets) ** 2)))}
                   for name, guess in guesses.items()]

        baseline = mean_window_baseline(prepared.train)
        # A window with all three causes taken out is a fresh cell's.
        fresh = (test.features[last[0]] - shifts[last[0]].sum(axis=-1)).astype(np.float32)
        rankings = {
            "Shapley values": np.stack([shap_values(model, test.features[i], baseline) for i in last]),
            "Shapley values against a fresh cell": np.stack(
                [shap_values(model, test.features[i], fresh) for i in last]),
            "untrained network, Shapley values": np.stack(
                [shap_values(untrained, test.features[i], baseline) for i in last]),
            "no network, distance from average": test.features[last][:, :, -1] - baseline[None, :, -1],
        }
        if model.has_graph_layers:
            walks = walk_relevance(model, test.features[last])
            rankings["walks, starting range"] = node_relevance(walks)
            rankings["untrained network, walks"] = node_relevance(walk_relevance(untrained, test.features[last]))
            passed = connection_relevance(walks, symbols)
            both_ways = np.stack([passed[:, k, k + 1] + passed[:, k + 1, k] for k in range(len(symbols) - 1)], axis=1)
            for cause in CAUSES:
                mean = np.abs(both_ways[true[last] == cause]).mean(axis=0)
                borders.append({"seed": seed, "true_cause": cause,
                                **{c: float(spearmanr(mean, crossings.loc[c]).statistic) for c in CAUSES},
                                **dict(zip(crossings.columns, mean.round(5), strict=True))})
        for name, values in rankings.items():
            scores = agreement(values, expected)
            rows.append({"seed": seed, "ranking": name, "windows": "last", **named_causes(scores, true[last])})
            for cause in CAUSES:
                mean = np.abs(values[true[last] == cause]).mean(axis=0, keepdims=True)
                matrices.append({"seed": seed, "ranking": name, "true_cause": cause,
                                 **dict(zip(CAUSES, agreement(mean, expected)[0], strict=True)),
                                 "top5": " ".join(symbols[i] for i in np.argsort(-mean[0])[:5])})
        per_cell.append(pd.DataFrame({
            "seed": seed, UNIT_COL: test.units[last], CYCLE_COL: test.end_cycles[last], "cause": true[last],
            "rul": test.targets[last], **{f"effect_{c}": effects[last][:, k] for k, c in enumerate(CAUSES)}}))
        print(f"seed {seed}: {len(last)} cells in {time.perf_counter() - started:.0f} s", flush=True)

    table = pd.DataFrame(rows)
    matrix = pd.DataFrame(matrices)
    output = run.path / "battery_truth"
    output.mkdir(exist_ok=True)
    table.to_csv(output / "named_cause.csv", index=False)
    matrix.to_csv(output / "agreement.csv", index=False)
    pd.concat(per_cell).round(3).to_csv(output / "cells.csv", index=False)
    expected.round(4).to_csv(output / "expected.csv")
    crossings.round(3).to_csv(output / "expected_borders.csv")
    pd.DataFrame(errors).to_csv(output / "capacity_alone.csv", index=False)
    if borders:
        pd.DataFrame(borders).to_csv(output / "connections.csv", index=False)
    mean = table.groupby(["ranking", "windows"])[[*CAUSES, "average"]].agg(["mean", "std"])
    (output / "summary.json").write_text(json.dumps({
        "commit": current_commit(), "finished_utc": utc_stamp(), "run": run.name, "seeds": list(run.seeds),
        "chance": 1 / 3,
        "named_cause": [{"ranking": r, "windows": w, **{c: [float(v) for v in row[c]] for c in (*CAUSES, "average")}}
                        for (r, w), row in mean.iterrows()]}, indent=2), encoding="utf-8")
    print("\nHow often the true cause is named (chance 0.33), mean over seeds:")
    print(table.groupby(["ranking", "windows"])[[*CAUSES, "average"]].mean().round(2).to_string())
    print("\nAgreement of each group's average ranking with each cause's expected one, mean over seeds:")
    print(matrix.groupby(["ranking", "true_cause"])[list(CAUSES)].mean().round(2).to_string())
    print("\nTest RMSE in cycles:")
    print(pd.DataFrame(errors).groupby("model")["rmse"].agg(["mean", "std"]).round(1).to_string())
    if borders:
        print("\nConnections: agreement with the charge that crossed each border, mean over seeds:")
        print(pd.DataFrame(borders).groupby("true_cause")[list(CAUSES)].mean().round(2).to_string())
    print(f"\nSaved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
