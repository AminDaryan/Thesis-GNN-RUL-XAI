"""Measure how far each N-CMAPSS sensor moves with the simulated wear, and set a run's stored explanations beside it.

Read src/thesis_gnn_rul_xai/explain/README.md, section "The answer key on N-CMAPSS".

    python scripts/ground_truth.py --subset DS01
    python scripts/ground_truth.py --subset DS01 --run <a stored run's folder name>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from thesis_gnn_rul_xai.data.ncmapss import load_ncmapss_subset
from thesis_gnn_rul_xai.explain.ground_truth import (
    MEASURED,
    moving_parameters,
    sensor_response,
    set_against_truth,
)
from thesis_gnn_rul_xai.utils.paths import processed_data_dir, raw_data_dir, reports_dir
from thesis_gnn_rul_xai.utils.provenance import current_commit, utc_stamp


def explanation_sizes(folder: Path) -> dict[str, float] | None:
    """One stored explanation's size per measured sensor: mean |Shapley value|, or the walks' share by starting sensor."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    values = pd.read_csv(folder / "values.csv")
    if summary.get("method") == "shap" and set(MEASURED) <= set(values.columns):
        return {s: float(values[s].abs().mean()) for s in MEASURED}
    if summary.get("method") == "walks" and {f"start_{s}" for s in MEASURED} <= set(values.columns):
        return {s: float(values[f"start_{s}"].mean()) for s in MEASURED}
    return None


def main() -> int:
    """Write the answer key of one sub-dataset, and its comparison with a run's explanations when a run is named."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", default="DS01", help="An N-CMAPSS sub-dataset, DS01 to DS08e")
    parser.add_argument("--run", default=None, help="A stored run in reports/ whose explanations to compare")
    parser.add_argument("--data-dir", type=Path, default=None)
    arguments = parser.parse_args()

    # The tables a sub-dataset was reduced to once, as the pipeline keeps them, so h5py is not needed again.
    data = load_ncmapss_subset(arguments.subset, data_dir=arguments.data_dir or raw_data_dir(),
                               cache_dir=processed_data_dir() / "ncmapss")
    flights = pd.concat([data.train, data.test], ignore_index=True)
    truth = sensor_response(flights, data.health)
    commit = current_commit()
    folder = reports_dir() / f"ground_truth_{arguments.subset.lower()}_{commit}_{utc_stamp()}"
    folder.mkdir(parents=True, exist_ok=False)
    truth.to_csv(folder / "truth.csv", index=False)
    record: dict[str, object] = {"commit": commit, "subset": arguments.subset,
                                 "moving_health_parameters": moving_parameters(data.health),
                                 "flights": len(flights), "run": arguments.run, "spearman_with_wear_shift": {}}
    print(truth.round(4).to_string(index=False))

    if arguments.run:
        stored = sorted((reports_dir() / arguments.run / "explanations").glob("*/summary.json"))
        sizes = {path.parent.name: explanation_sizes(path.parent) for path in stored}
        sizes = {name: values for name, values in sizes.items() if values is not None}
        if not sizes:
            parser.error(f"{arguments.run} has no stored Shapley or walk explanation to compare.")
        table = set_against_truth(truth, sizes)
        table.to_csv(folder / "against_explanations.csv")
        record["spearman_with_wear_shift"] = table.attrs["spearman_with_wear_shift"]
        print(table.round(4).to_string())
        for name, value in record["spearman_with_wear_shift"].items():
            print(f"{name}: Spearman with the wear's shift over the 14 sensors {value:.3f}")
    (folder / "summary.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"Saved to {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
