"""Set the explanations of the paper's fourteen sensors beside the usual fourteen's, configuration by configuration.

Reads, for each configuration explained with both sets: the walk measurement
of scripts/measure_walks.py (per_seed.csv, connections.csv), the walk
explanations and the Shapley values of scripts/explain.py (one folder per
seed under explanations/). Writes Markdown and CSV tables to <study>/analysis/.

Every comparison is paired by seed: the same seed gives both sets the same
engines held back, the same windows and the same starting numbers at every
shared position.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = (42, 43, 44, 45, 46)
WALK_MEASURES = [
    ("stays_share_median", "Walks staying in their group, share"),
    ("constant_share_median", "Constant, share of the score's size"),
    ("cancellation_median", "Walk sizes / size of their sum"),
    ("gamma_agreement_0", "Connection ranking, authors' gamma vs 0"),
    ("removal_agreement", "Flow vs removal, rank correlation"),
    ("aufc_activation_GNN-LRP, walks", "Adding: walks"),
    ("aufc_activation_GNN-LRP, starting sensors", "Adding: starting sensors"),
    ("aufc_activation_random", "Adding: random"),
    ("aufc_pruning_GNN-LRP, walks", "Removing: walks"),
    ("aufc_pruning_GNN-LRP, starting sensors", "Removing: starting sensors"),
    ("aufc_pruning_random", "Removing: random"),
]


def newest(folder: Path, pattern: str) -> Path | None:
    """The newest folder matching pattern that holds a summary.json."""
    found = sorted(p for p in folder.glob(pattern) if (p / "summary.json").is_file())
    return found[-1] if found else None


def paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """b minus a, paired."""
    d = np.asarray(b, float) - np.asarray(a, float)
    if len(d) < 2 or np.isnan(d).any():
        return {"difference": float(np.nanmean(d)) if len(d) else float("nan"), "p": float("nan")}
    sd = d.std(ddof=1)
    return {"difference": float(d.mean()), "sd": float(sd),
            "p": float(stats.ttest_rel(b, a).pvalue) if sd > 0 else float("nan"),
            "d_z": float(d.mean() / sd) if sd > 0 else float("nan")}


def per_sensor(run: Path, method: str, column_prefix: str = "") -> pd.DataFrame:
    """Mean absolute value per sensor over the test windows, one row per seed."""
    rows = {}
    for seed in SEEDS:
        folder = newest(run / "explanations", f"{method}_test_seed{seed}_*")
        if folder is None:
            continue
        values = pd.read_csv(folder / "values.csv")
        # Every explanation writes one reading_<sensor> column per sensor, in the run's order.
        sensors = [c[len("reading_"):] for c in values.columns if c.startswith("reading_")]
        rows[seed] = {s: float(values[f"{column_prefix}{s}"].abs().mean()) for s in sensors}
    return pd.DataFrame.from_dict(rows, orient="index")


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman's rank correlation over the entries both have (a graph drawn per seed lacks some)."""
    shared = [i for i in a.index if i in b.index and pd.notna(a[i]) and pd.notna(b[i])]
    if len(shared) < 3:
        return float("nan")
    return float(stats.spearmanr(a.loc[shared], b.loc[shared]).statistic)


def ranking_agreement(paper: pd.DataFrame, common: pd.DataFrame) -> dict[str, float]:
    """How alike two sets' per-sensor rankings are, against how alike seeds within a set are."""
    shared = [s for s in paper.columns if s in common.columns]
    within = {name: [spearman(t.loc[x, shared], t.loc[y, shared]) for x, y in itertools.combinations(t.index, 2)]
              for name, t in (("paper", paper), ("common", common))}
    same_seed = [spearman(paper.loc[s, shared], common.loc[s, shared]) for s in paper.index if s in common.index]
    across = [spearman(paper.loc[x, shared], common.loc[y, shared]) for x in paper.index for y in common.index if x != y]
    # A graph drawn per seed has different connections on each seed, so the
    # same-seed comparisons may rank lists of different lengths.
    counts = [int((paper.loc[s, shared].notna() & common.loc[s, shared].notna()).sum())
              for s in paper.index if s in common.index]
    return {
        "sensors_compared": len(shared), "items_min": min(counts), "items_max": max(counts),
        "means": spearman(paper[shared].mean(), common[shared].mean()),
        "within_paper": float(np.nanmean(within["paper"])), "within_paper_min": float(np.nanmin(within["paper"])),
        "within_common": float(np.nanmean(within["common"])), "within_common_min": float(np.nanmin(within["common"])),
        "same_seed": float(np.nanmean(same_seed)), "same_seed_min": float(np.nanmin(same_seed)),
        "different_seeds": float(np.nanmean(across)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    arguments = parser.parse_args()
    study = arguments.study
    runs = json.loads((study / "analysis" / "runs.json").read_text(encoding="utf-8"))

    def folder(key: str) -> Path | None:
        name = runs.get(key)
        if name is None:
            return None
        for candidate in (study / "runs" / name, study.parent / "sensor_sets_runs" / name, study.parent / name):
            if candidate.is_dir():
                return candidate
        return None

    lines = ["# Explanations: the paper's fourteen sensors against the usual fourteen, FD001", ""]
    walk_rows = []
    agreement_rows = []
    group_rows = []
    # (variant, first arm, second arm): the set's comparisons, then the wiring check's.
    comparisons = [(v, "paper", "common") for v in
                   ("default", "window_summary", "correlation", "complete", "lstm", "lstm_paper_procedure")]
    comparisons += [("default", "common", "check"), ("lstm", "common", "check")]
    for variant, first, second in comparisons:
        paper, common = folder(f"{variant}__{first}"), folder(f"{variant}__{second}")
        if paper is None or common is None:
            continue
        measured = {}
        for name, run in (("paper", paper), ("common", common)):
            walks = newest(run / "walks", "*")
            if walks is None:
                break
            table = pd.read_csv(walks / "per_seed.csv")
            measured[name] = table[table.network == "trained"].set_index("seed").sort_index()
            measured[name + "_untrained"] = table[table.network == "untrained"].set_index("seed").sort_index()
            measured[name + "_connections"] = pd.read_csv(walks / "connections.csv")
        if "common" not in measured:
            continue
        lines += [f"## {variant}, {first} against {second}: the walk measurement (trained networks, mean ± sd over seeds)", "",
                  f"| Measure | {first} | {second} | {second} minus {first} | p |", "|---|---|---|---|---|"]
        for column, label in WALK_MEASURES:
            a, b = measured["paper"][column], measured["common"][column]
            test = paired(a.to_numpy(), b.loc[a.index].to_numpy())
            walk_rows.append({"variant": variant, "first": first, "second": second, "measure": column,
                              "paper_mean": a.mean(), "paper_sd": a.std(ddof=1),
                              "common_mean": b.mean(), "common_sd": b.std(ddof=1), **test})
            lines.append(f"| {label} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {b.mean():.3f} ± {b.std(ddof=1):.3f} "
                         f"| {test['difference']:+.3f} | {test['p']:.4f} |")
        # The paper's check, within each set: walks against random orders.
        lines += ["", "| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |",
                  "|---|---|---|"]
        for name in ("paper", "common"):
            t = measured[name]
            label = first if name == "paper" else second
            add = paired(t["aufc_activation_random"].to_numpy(), t["aufc_activation_GNN-LRP, walks"].to_numpy())
            rem = paired(t["aufc_pruning_GNN-LRP, walks"].to_numpy(), t["aufc_pruning_random"].to_numpy())
            better_add = int((t["aufc_activation_GNN-LRP, walks"] > t["aufc_activation_random"]).sum())
            better_rem = int((t["aufc_pruning_GNN-LRP, walks"] < t["aufc_pruning_random"]).sum())
            lines.append(f"| {label} | {add['difference']:+.3f}, p {add['p']:.4f} ({better_add}/5) "
                         f"| {rem['difference']:+.3f}, p {rem['p']:.4f} ({better_rem}/5) |")
        # Trained against untrained, within each set: what training changed.
        lines += ["", "| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |",
                  "|---|---|---|"]
        for name in ("paper", "common"):
            label = first if name == "paper" else second
            t, u = measured[name], measured[name + "_untrained"]
            s = paired(u["stays_share_median"].to_numpy(), t["stays_share_median"].to_numpy())
            c = paired(u["constant_share_median"].to_numpy(), t["constant_share_median"].to_numpy())
            lines.append(f"| {label} | {s['difference']:+.3f}, p {s['p']:.4f} | {c['difference']:+.3f}, p {c['p']:.4f} |")
        # The ranking of connections shared by both graphs.
        def flow_table(name: str, network: str) -> pd.DataFrame:
            c = measured[name + "_connections"]
            c = c[c.network == network]
            return c.pivot(index="seed", columns="connection", values="flow_gamma_authors")
        flows = {name: flow_table(name, "trained") for name in ("paper", "common")}
        agreement = ranking_agreement(flows["paper"], flows["common"])
        agreement_rows.append({"variant": variant, "first": first, "second": second, "kind": "connection flow", **agreement})
        # Flow against removal over only the connections both arms' graphs have on
        # that seed, so that the two agreements rank the same list. Added after the
        # walk measurement's results had been read.
        trained = {name: measured[name + "_connections"].query("network == 'trained'") for name in ("paper", "common")}
        on_shared = {"paper": {}, "common": {}}
        shared_counts = []
        for seed in sorted(set(trained["paper"].seed) & set(trained["common"].seed)):
            tables = {name: trained[name][trained[name].seed == seed].set_index("connection") for name in trained}
            both = sorted(set(tables["paper"].index) & set(tables["common"].index))
            shared_counts.append(len(both))
            for name, table in tables.items():
                on_shared[name][seed] = float(stats.spearmanr(table.loc[both, "flow_gamma_authors"],
                                                              table.loc[both, "removal_cycles"]).statistic)
        a, b = pd.Series(on_shared["paper"]), pd.Series(on_shared["common"])
        test = paired(a.to_numpy(), b.loc[a.index].to_numpy())
        walk_rows.append({"variant": variant, "first": first, "second": second,
                          "measure": "removal_agreement_shared_connections", "connections": len(both),
                          "connections_min": min(shared_counts), "connections_max": max(shared_counts),
                          "paper_mean": a.mean(), "paper_sd": a.std(ddof=1),
                          "common_mean": b.mean(), "common_sd": b.std(ddof=1), **test})
        lines += ["", f"Flow against removal over the {min(shared_counts)} to {max(shared_counts)} connections both graphs have on a seed: {first} "
                      f"{a.mean():.3f} ± {a.std(ddof=1):.3f}, {second} {b.mean():.3f} ± {b.std(ddof=1):.3f}, "
                      f"difference {test['difference']:+.3f}, p {test['p']:.5f} (after the results).", ""]
        lines += ["", f"Connections both graphs have: {agreement['sensors_compared']}. Spearman between the sets' mean "
                      f"flows {agreement['means']:.3f}; same seed, {first} against {second}, {agreement['same_seed']:.3f} "
                      f"(lowest {agreement['same_seed_min']:.3f}); between seeds within {first} "
                      f"{agreement['within_paper']:.3f} (lowest {agreement['within_paper_min']:.3f}), within {second} "
                      f"{agreement['within_common']:.3f} (lowest {agreement['within_common_min']:.3f}).", ""]
        # Where the flow goes, as a share of all of it, seed by seed: inside the fan's
        # sensors, inside the core's, and between T24 and the fan's.
        arms = {"paper": first, "common": second}
        def members(arm: str, group: str) -> list[str]:
            if group == "fan":
                return ["P15", "Nf", "NRf", "BPR"] if arm == "paper" else ["Nf", "NRf", "BPR"]
            return ["Nc", "W31"] if arm == "paper" else ["NRc", "Nc", "W31"]
        # The untrained networks, drawn from the same seeds, show how much of a
        # difference the graph alone makes before any training.
        lines += ["| Flow, share of all of it | Networks | " + f"{first} | {second} | {second} minus {first} | p |",
                  "|---|---|---|---|---|---|"]
        for label, pick in (
            ("inside the fan's sensors", lambda arm, k: set(k.split("-")) <= set(members(arm, "fan"))),
            ("inside the core's sensors", lambda arm, k: set(k.split("-")) <= set(members(arm, "core"))),
            ("between T24 and the fan's sensors",
             lambda arm, k: "T24" in k.split("-") and set(k.split("-")) - {"T24"} <= set(members(arm, "fan"))),
        ):
            for network in ("trained", "untrained"):
                shares = {}
                for name in ("paper", "common"):
                    table = flow_table(name, network)
                    chosen = [k for k in table.columns if pick(arms[name], k)]
                    shares[name] = (table[chosen].sum(axis=1) / table.sum(axis=1)).sort_index()
                test = paired(shares["paper"].to_numpy(), shares["common"].loc[shares["paper"].index].to_numpy())
                group_rows.append({"variant": variant, "first": first, "second": second, "flow": label,
                                   "network": network,
                                   "first_mean": shares["paper"].mean(), "first_sd": shares["paper"].std(ddof=1),
                                   "second_mean": shares["common"].mean(), "second_sd": shares["common"].std(ddof=1),
                                   **test})
                lines.append(f"| {label} | {network} | {shares['paper'].mean():.3f} ± {shares['paper'].std(ddof=1):.3f} "
                             f"| {shares['common'].mean():.3f} ± {shares['common'].std(ddof=1):.3f} "
                             f"| {test['difference']:+.3f} | {test['p']:.4f} |")
        lines.append("")
        top = {name: flows[name].mean().sort_values(ascending=False).head(8) for name in ("paper", "common")}
        lines += [f"| Rank | {first}: connection, mean flow | {second}: connection, mean flow |", "|---|---|---|"]
        for rank in range(8):
            p_name, p_value = top["paper"].index[rank], top["paper"].iloc[rank]
            c_name, c_value = top["common"].index[rank], top["common"].iloc[rank]
            lines.append(f"| {rank + 1} | {p_name} {p_value:.3f} | {c_name} {c_value:.3f} |")
        lines.append("")
    pd.DataFrame(walk_rows).to_csv(study / "analysis" / "walk_measures.csv", index=False)
    pd.DataFrame(group_rows).to_csv(study / "analysis" / "group_flows.csv", index=False)

    # Per-sensor shares: Shapley values (cycles) and where the walks start (score before the sigmoid).
    sensor_rows = []
    shap_comparisons = [(v, "paper", "common") for v in ("default", "lstm", "tcn16", "lstm_paper_procedure")]
    shap_comparisons += [("default", "common", "check"), ("lstm", "common", "check")]
    for variant, first, second in shap_comparisons:
        paper, common = folder(f"{variant}__{first}"), folder(f"{variant}__{second}")
        if paper is None or common is None:
            continue
        for method, prefix, unit in (("shap", "", "cycles"), ("walks", "start_", "score")):
            a, b = per_sensor(paper, method, prefix), per_sensor(common, method, prefix)
            if a.empty or b.empty:
                continue
            agreement = ranking_agreement(a, b)
            agreement_rows.append({"variant": variant, "first": first, "second": second, "kind": method, **agreement})
            lines += [f"## {variant}, {first} against {second}: {method}, mean size per sensor over the 100 test windows ({unit}), mean over {len(a)} and {len(b)} seeds", "",
                      f"Spearman over the {agreement['sensors_compared']} shared sensors: sets' means {agreement['means']:.3f}; "
                      f"same seed {agreement['same_seed']:.3f} (lowest {agreement['same_seed_min']:.3f}); within {first} "
                      f"{agreement['within_paper']:.3f} (lowest {agreement['within_paper_min']:.3f}); within {second} "
                      f"{agreement['within_common']:.3f} (lowest {agreement['within_common_min']:.3f}).", "",
                      f"| Sensor | {first} | rank | {second} | rank | {second} minus {first}, p |", "|---|---|---|---|---|---|"]
            mean_a, mean_b = a.mean(), b.mean()
            rank_a = mean_a.rank(ascending=False).astype(int)
            rank_b = mean_b.rank(ascending=False).astype(int)
            for sensor in list(dict.fromkeys([*a.columns, *b.columns])):
                in_a, in_b = sensor in a.columns, sensor in b.columns
                test = paired(a.loc[b.index, sensor].to_numpy(), b[sensor].to_numpy()) if in_a and in_b else {}
                sensor_rows.append({"variant": variant, "first": first, "second": second, "method": method, "sensor": sensor,
                                    "paper_mean": mean_a.get(sensor), "common_mean": mean_b.get(sensor), **test})
                lines.append(
                    f"| {sensor} | {mean_a[sensor]:.3f} ± {a[sensor].std(ddof=1):.3f} | {rank_a[sensor]} " if in_a else f"| {sensor} | — | — "
                )
                lines[-1] += (f"| {mean_b[sensor]:.3f} ± {b[sensor].std(ddof=1):.3f} | {rank_b[sensor]} " if in_b else "| — | — ")
                lines[-1] += (f"| {test['difference']:+.3f}, p {test['p']:.4f} |" if test else "| — |")
            totals = (a.sum(axis=1), b.sum(axis=1))
            lines += ["", f"Sum over the fourteen: {first} {totals[0].mean():.3f} ± {totals[0].std(ddof=1):.3f}, "
                          f"{second} {totals[1].mean():.3f} ± {totals[1].std(ddof=1):.3f}.", ""]
    pd.DataFrame(sensor_rows).to_csv(study / "analysis" / "sensor_shares.csv", index=False)
    pd.DataFrame(agreement_rows).to_csv(study / "analysis" / "ranking_agreement.csv", index=False)
    (study / "analysis" / "explanations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
