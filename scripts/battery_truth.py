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

A run on the three losses (assumption A-59) is asked the same question at node
level: ``test_losses`` switches one cause off in the simulation's equations, and
lets each explanation name the loss that takes the most off the prediction.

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
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis_gnn_rul_xai.data.battery import (
    CAUSES,
    CHECKUP_EVERY,
    BatteryData,
    cause_fingerprints,
    cell_losses,
    load_battery_subset,
)
from thesis_gnn_rul_xai.data.sensors import (
    BATTERY_LOSS_SYMBOLS,
    BATTERY_SENSOR_SYMBOLS,
    CYCLE_COL,
    UNIT_COL,
)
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


def test_losses(run: Any, data: BatteryData, data_dir: Path | None) -> int:
    """Do the explanations of a network on the three losses name the one that ends the life? (A-59)"""
    import torch

    from thesis_gnn_rul_xai.explain import (
        connection_relevance,
        mean_window_baseline,
        node_relevance,
        shap_values,
        walk_relevance,
    )
    from thesis_gnn_rul_xai.models import build_model
    from thesis_gnn_rul_xai.training import load_seed

    symbols, cells = list(BATTERY_LOSS_SYMBOLS), data.cells.set_index(UNIT_COL)
    rows, nodes, links, errors = [], [], [], []
    for seed in run.seeds:
        model, prepared = load_seed(run, seed, data_dir=data_dir)
        test, length = prepared.test, prepared.test.features.shape[2]
        torch.manual_seed(seed)
        untrained = build_model(prepared.adjacency_normalized, run.model_config, window_size=length,
                                rul_max=run.preprocessing.rul_max, sensor_symbols=prepared.sensor_symbols,
                                graph=run.preprocessing.graph)
        networks = {"": model.eval(), "untrained network, ": untrained.eval()}
        statistics = prepared.normalizer.statistics_.set_index("column").loc[symbols]
        times = test.end_cycles[:, None] - CHECKUP_EVERY * np.arange(length)[::-1]

        def window(active, when=times, test=test, statistics=statistics) -> np.ndarray:
            """Every test window with some causes switched off, in the units the network reads."""
            losses = cell_losses(data.cells, np.repeat(test.units, when.shape[1]), when.ravel(), active)
            scaled = (losses - statistics["mean"].to_numpy()) / statistics["std"].to_numpy()
            return scaled.reshape(*when.shape, -1).transpose(0, 2, 1).astype(np.float32)

        def predict(network, features) -> np.ndarray:
            with torch.no_grad():
                return network.predict_cycles(torch.from_numpy(features)).numpy().astype(float)

        everything = (True, True, True)
        if np.abs(window(everything) - test.features).max() > 1e-3:
            raise ValueError("The test windows do not follow from the simulation's equations.")
        clear, true = (cells.loc[test.units, name].to_numpy() for name in ("clear", "cause"))
        last = last_windows(test)
        moments = {"last": last[clear[last]],
                   "first": np.flatnonzero(clear & (test.end_cycles == test.end_cycles.min()))}
        baseline = mean_window_baseline(prepared.train)
        fresh = np.repeat((-statistics["mean"] / statistics["std"]).to_numpy()[:, None], length, axis=1)
        # How strongly each node is named: the more it takes off the prediction, the higher.
        scores = {"no network, largest loss for its average": test.features[:, :, -1],
                  "no network, loss that cost most capacity": -window_shifts(
                      data, test.units, test.end_cycles, 1, np.ones(len(BATTERY_SENSOR_SYMBOLS)))[:, :, 0].sum(axis=1)}
        for name, network in networks.items():
            before = predict(network, test.features)
            scores[f"{name or 'network, '}cause switched off"] = np.stack(
                [predict(network, window(tuple(k != cause for k in range(3)))) - before for cause in range(3)], axis=1)
            for reference, start in (("", baseline), (" against a fresh cell", fresh.astype(np.float32))):
                scores[f"{name}Shapley values{reference}"] = -np.stack(
                    [shap_values(network, features, start) for features in test.features])
            if network.has_graph_layers:
                walks = walk_relevance(network, test.features)
                scores[f"{name}walks"] = -node_relevance(walks)
                passed = connection_relevance(walks, symbols)
                between = np.abs(passed[:, 0, 2] + passed[:, 2, 0])
                # Without the two electrodes' losses nothing plates, so the rest of LLI is plated lithium.
                own = cell_losses(data.cells, test.units, test.end_cycles, (True, False, False))[:, 0]
                plated = cell_losses(data.cells, test.units, test.end_cycles)[:, 0] - own > 0.01
                links.append({"seed": seed, "network": name or "trained", "cells_with_plating": int(plated[last].sum()),
                              "cells": len(last), "area_under_curve": roc_auc_score(plated[last], between[last])})
        for name, values in scores.items():
            for when, chosen in moments.items():
                rows.append({"seed": seed, "ranking": name, "windows": when,
                             **named_causes(values[chosen], true[chosen])})
            for cause in CAUSES:
                group = moments["last"][true[moments["last"]] == cause]
                nodes.append({"seed": seed, "ranking": name, "true_cause": cause,
                              **dict(zip(symbols, -values[group].mean(axis=0), strict=True))})
        seen = [part.features.reshape(len(part.features), -1) for part in (prepared.train, test)]
        boosting = GradientBoostingRegressor(random_state=seed).fit(seen[0], prepared.train.targets)
        for name, guess in (("network", predict(model, test.features)),
                            ("boosting, the network's 9 numbers", boosting.predict(seen[1]))):
            errors.append({"seed": seed, "model": name, "rmse": float(np.sqrt(np.mean((guess - test.targets) ** 2)))})
        print(f"seed {seed} done", flush=True)

    output = run.path / "battery_truth"
    output.mkdir(exist_ok=True)
    table, means, rmse = pd.DataFrame(rows), pd.DataFrame(nodes), pd.DataFrame(errors)
    for name, frame in (("named_cause", table), ("node_values", means), ("errors", rmse),
                        ("connection", pd.DataFrame(links))):
        frame.to_csv(output / f"{name}.csv", index=False)
    (output / "summary.json").write_text(json.dumps({
        "commit": current_commit(), "finished_utc": utc_stamp(), "run": run.name, "seeds": list(run.seeds),
        "chance": 1 / 3}, indent=2), encoding="utf-8")
    print("\nHow often the true cause is named (chance 0.33), mean over seeds:")
    print(table.groupby(["windows", "ranking"])[[*CAUSES, "average"]].mean().round(2).to_string())
    print("\nWhat each node adds to the prediction at the last window, mean over seeds:")
    print(means[means["ranking"].isin(["Shapley values", "walks"])]
          .groupby(["ranking", "true_cause"])[symbols].mean().round(2).to_string())
    print("\nTest RMSE in cycles:")
    print(rmse.groupby("model")["rmse"].agg(["mean", "std"]).round(1).to_string())
    if links:
        print("\nLLI-LAMNE connection, cells with plated lithium against the others:")
        print(pd.DataFrame(links).groupby("network")[["cells_with_plating", "cells", "area_under_curve"]]
              .mean().round(2).to_string())
    print(f"\nSaved to {output}")
    return 0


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
    if run.preprocessing.sensor_set == "losses":
        return test_losses(run, data, arguments.data_dir)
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
