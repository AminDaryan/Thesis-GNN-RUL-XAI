"""Print the Markdown tables of finding F-26 from the analysis CSVs of the sensor-set study.

Reads <study>/analysis/{set_effect,ablations,wiring_check,walk_measures,sensor_shares,ranking_agreement}.csv
written by analyse_study.py and analyse_explanations.py, and prints each table
in the layout the finding uses, so no number in it is typed by hand.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

LABELS = {
    "default": "The default: last reading, Table 3's graph",
    "complete": "Every pair of sensors joined",
    "correlation": "Graph drawn from correlations",
    "random": "Random graph",
    "rewired": "Rewired graph",
    "nogcn": "No graph layers",
    "window_summary": "Window summary in place of the last reading",
    "tcn16": "Convolutional stage (TCN, width 16)",
    "lstm": "Recurrent stage (LSTM), best held-back pass",
    "lstm_complete": "Recurrent stage, every pair joined",
    "lstm_correlation": "Recurrent stage, graph drawn from correlations",
    "lstm_random": "Recurrent stage, random graph",
    "lstm_rewired": "Recurrent stage, rewired graph",
    "lstm_nogcn": "Recurrent stage, no graph layers",
    "last_cycle_paper_procedure": "Last reading, the paper's procedure",
    "lstm_paper_procedure": "Recurrent stage, the paper's procedure",
}
ORDER = list(LABELS)
# What a replacement or removal is measured against, in the ablation table's second column.
REFERENCES = {
    "default": "the default",
    "lstm": "the recurrent stage",
    "lstm_paper_procedure": "the recurrent stage, the paper's procedure",
    "last_cycle_paper_procedure": "the last reading, the paper's procedure",
}

WALK_LABELS = {
    "stays_share_median": "Share of the walks' size that never leaves its starting sensor's group",
    "constant_share_median": "Share of the score left in the dense layers' constant",
    "cancellation_median": "Walk sizes added up, over the size of their sum",
    "gamma_agreement_0": "Ranking of connections, the authors' setting against gradients times inputs",
    "removal_agreement": "Ranking of connections by flow against removing each",
    "aufc_activation_GNN-LRP, walks": "Adding sensors in the walks' order (higher is better)",
    "aufc_pruning_GNN-LRP, walks": "Removing sensors in the walks' order (lower is better)",
}
WALK_ORDER = list(WALK_LABELS)


def number(value: float, digits: int = 3, sign: bool = False) -> str:
    """A number as the documents print it: a real minus sign, a plus sign when asked."""
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace("-", "−")


def p_value(p: float, figures: int = 2) -> str:
    """Two significant figures by default, never in scientific notation."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    if p >= 0.01 and figures == 2:
        return f"{p:.3f}".rstrip("0").rstrip(".") if p < 1 else "1"
    exponent = math.floor(math.log10(p))
    return f"{p:.{figures - 1 - exponent}f}"


def set_effect(analysis: Path) -> str:
    """Table 1: test RMSE, usual minus paper, configuration by configuration."""
    table = pd.read_csv(analysis / "set_effect.csv")
    rmse = table[table.measure == "rmse"].set_index("variant")
    lines = [
        "| Configuration | Paper's set | Usual set | Usual minus paper | 95 % interval | Seeds with the usual set lower | p | d_z | Resampled engines, 95 % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for variant in [v for v in ORDER if v in rmse.index]:
        r = rmse.loc[variant]
        lines.append(
            f"| {LABELS[variant]} | {number(r.first_mean)} ± {number(r.first_sd)} "
            f"| {number(r.second_mean)} ± {number(r.second_sd)} | {number(r.difference, sign=True)} "
            f"| {number(r.low, sign=True)} to {number(r.high, sign=True)} | {int(r.second_lower)} of {int(r.seeds)} "
            f"| {p_value(r.p)} | {number(r.d_z, 2, sign=True)} "
            f"| {number(r.resampled_low, 2, sign=True)} to {number(r.resampled_high, 2, sign=True)} |"
        )
    return "\n".join(lines)


def other_measures(analysis: Path) -> str:
    """Table 2: the three other test measures and the held-back error, usual minus paper."""
    table = pd.read_csv(analysis / "set_effect.csv")
    lines = [
        "| Configuration | NASA score | R² | ASUE | Held-back RMSE |",
        "|---|---|---|---|---|",
    ]
    for variant in [v for v in ORDER if v in set(table.variant)]:
        cells = []
        for measure, digits in (("score", 1), ("r2", 3), ("asue", 3), ("validation_rmse", 3)):
            row = table[(table.variant == variant) & (table.measure == measure)]
            if row.empty:
                cells.append("— (none held back)")
                continue
            r = row.iloc[0]
            cells.append(f"{number(r.difference, digits, sign=True)} (p {p_value(r.p)})")
        lines.append(f"| {LABELS[variant]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ablations(analysis: Path) -> str:
    """Table 3: what each replacement or removal does with each set, and the difference."""
    table = pd.read_csv(analysis / "ablations.csv")
    lines = [
        "| Change | Against | With the paper's set | With the usual set | Usual minus paper | 95 % interval | p | Resampled engines, 95 % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (variant, reference), group in table.groupby(["variant", "reference"], sort=False):
        rows = group.set_index("sensor_set")
        if "common minus paper" not in rows.index:
            continue
        paper, common, both = rows.loc["paper"], rows.loc["common"], rows.loc["common minus paper"]
        lines.append(
            f"| {LABELS[variant]} | {REFERENCES.get(reference, LABELS[reference])} "
            f"| {number(paper.difference, sign=True)} (p {p_value(paper.p)}) "
            f"| {number(common.difference, sign=True)} (p {p_value(common.p)}) "
            f"| {number(both.difference, sign=True)} | {number(both.low, sign=True)} to {number(both.high, sign=True)} "
            # Three figures: one of these p lies a hair above its bar, 0.05 / 14.
            f"| {p_value(both.p, 3)} | {number(both.resampled_low, 2, sign=True)} to {number(both.resampled_high, 2, sign=True)} |"
        )
    return "\n".join(lines)


def wiring(analysis: Path) -> str:
    """Table 4: the check of NRc's wiring against the first wiring and against the paper's set."""
    path = analysis / "wiring_check.csv"
    if not path.is_file() or path.stat().st_size < 5:
        return "(the wiring check has not been run)"
    table = pd.read_csv(path)
    # The family of two is the test RMSE; the other measures stay in wiring_check.csv.
    table = table[table.measure == "rmse"]
    lines = [
        "| Configuration | Compared with | That run | `NRc` also joined to `T24` | Difference "
        "| Seeds with the check lower | p | Resampled engines, 95 % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        against = "the paper's set" if "check minus paper" in r.variant else "the usual set, first wiring"
        variant = r.variant.replace(" (check minus paper)", "")
        low = getattr(r, "resampled_low", float("nan"))
        resampled = "—" if pd.isna(low) else f"{number(low, 2, sign=True)} to {number(r.resampled_high, 2, sign=True)}"
        lines.append(
            f"| {LABELS.get(variant, variant)} | {against} | {number(r.first_mean)} ± {number(r.first_sd)} "
            f"| {number(r.second_mean)} ± {number(r.second_sd)} | {number(r.difference, sign=True)} "
            f"| {int(r.second_lower)} of {int(r.seeds)} | {p_value(r.p)} | {resampled} |"
        )
    return "\n".join(lines)


def walks(analysis: Path) -> str:
    """Table 5: the walk measurements, one column per configuration, paper → usual (p)."""
    table = pd.read_csv(analysis / "walk_measures.csv")
    table = table[(table["first"] == "paper") & (table["second"] == "common")]
    variants = [v for v in ORDER if v in set(table.variant)]
    lines = ["| Measure | " + " | ".join(LABELS[v] for v in variants) + " |",
             "|---" * (len(variants) + 1) + "|"]
    for measure in WALK_ORDER:
        cells = []
        for variant in variants:
            row = table[(table.variant == variant) & (table.measure == measure)]
            if row.empty:
                cells.append("—")
                continue
            r = row.iloc[0]
            # A measure fixed by the graph, the same on every seed of both sets, has no
            # difference to test: its p would come from rounding alone.
            defined = not (pd.isna(r.p) or (not pd.isna(r.sd) and r.sd < 1e-9))
            cells.append(f"{number(r.paper_mean)} → {number(r.common_mean)} (p {p_value(r.p) if defined else '—'})")
        lines.append(f"| {WALK_LABELS[measure]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def walk_family(analysis: Path) -> str:
    """How many walk measurements have a defined difference, and which clear the bar."""
    table = pd.read_csv(analysis / "walk_measures.csv")
    table = table[(table["first"] == "paper") & (table["second"] == "common") & table.measure.isin(WALK_ORDER)]
    defined = table[table.p.notna() & ~(table.sd < 1e-9)]
    bar = 0.05 / len(defined)
    lines = [f"{len(defined)} of {len(table)} measurements defined; bar 0.05 / {len(defined)} = {bar:.5f}. Below it:", ""]
    for r in defined[defined.p < bar].itertuples():
        lines.append(f"- {LABELS[r.variant]}: {WALK_LABELS[r.measure]}, {number(r.paper_mean)} → "
                     f"{number(r.common_mean)}, p {p_value(r.p)}")
    return "\n".join(lines)


def removal_on_shared(analysis: Path) -> str:
    """Flow against removal over only the connections both graphs have (computed after the results)."""
    table = pd.read_csv(analysis / "walk_measures.csv")
    table = table[table.measure == "removal_agreement_shared_connections"]
    lines = ["| Network | Compared | Connections | First | Second | Second minus first | p |",
             "|---|---|---|---|---|---|---|"]
    names = {"paper": "paper's set", "common": "usual set", "check": "NRc also joined to T24"}
    for r in table.itertuples():
        # A graph drawn per seed shares a different number of connections on each seed.
        count = (f"{int(r.connections_min)}" if r.connections_min == r.connections_max
                 else f"{int(r.connections_min)} to {int(r.connections_max)}")
        lines.append(f"| {LABELS[r.variant]} | {names[r.first]} against {names[r.second]} | {count} "
                     f"| {number(r.paper_mean)} ± {number(r.paper_sd)} | {number(r.common_mean)} ± {number(r.common_sd)} "
                     f"| {number(r.difference, sign=True)} | {p_value(r.p)} |")
    return "\n".join(lines)


def agreement(analysis: Path) -> str:
    """Table 6: how alike the two arms' rankings are, against seed-to-seed agreement within each arm."""
    table = pd.read_csv(analysis / "ranking_agreement.csv")
    kinds = {"shap": "Shapley values, per sensor", "walks": "Walks' starting sensors",
             "connection flow": "Flow along each connection"}
    # One network at a time, its Shapley values, then its walks' starts, then its flows; the check last.
    table["order"] = [(r["first"] == "common", ORDER.index(r.variant), list(kinds).index(r.kind))
                      for _, r in table.iterrows()]
    table = table.sort_values("order")
    lines = [
        "| Network | Compared | Ranking of | Items | Same seed, one run of each | Two seeds, within the first "
        "| Two seeds, within the second |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        compared = {"paper": "paper's set", "common": "usual set", "check": "usual set, NRc also joined to T24"}
        items = (f"{int(r.items_min)}" if r.items_min == r.items_max
                 else f"{int(r.items_min)} to {int(r.items_max)}")
        lines.append(
            f"| {LABELS.get(r.variant, r.variant)} | {compared[r.first]} against {compared[r.second]} | {kinds[r.kind]} "
            f"| {items} | {number(r.same_seed)} (lowest {number(r.same_seed_min)}) "
            f"| {number(r.within_paper)} (lowest {number(r.within_paper_min)}) "
            f"| {number(r.within_common)} (lowest {number(r.within_common_min)}) |"
        )
    return "\n".join(lines)


def shap(analysis: Path, variant: str, first: str = "paper", second: str = "common", method: str = "shap") -> str:
    """Table 7: mean size of each sensor's Shapley value, both arms, ranked."""
    table = pd.read_csv(analysis / "sensor_shares.csv")
    rows = table[(table.variant == variant) & (table["first"] == first) & (table["second"] == second)
                 & (table.method == method)].copy()
    if rows.empty:
        return f"(no {method} values for {variant})"
    rows["paper_rank"] = rows.paper_mean.rank(ascending=False)
    rows["common_rank"] = rows.common_mean.rank(ascending=False)
    rows = rows.sort_values("common_mean", ascending=False, na_position="last")
    unit = "cycles" if method == "shap" else "score"
    names = {"paper": "Paper's set", "common": "Usual set", "check": "NRc also joined to T24"}
    short = {"paper": "paper's", "common": "usual", "check": "check"}
    lines = [f"| Sensor | {names[first]}, {unit} (rank) | {names[second]}, {unit} (rank) "
             f"| {short[second].capitalize()} minus {short[first]} | p |",
             "|---|---|---|---|---|"]
    for r in rows.itertuples():
        a = "—" if pd.isna(r.paper_mean) else f"{number(r.paper_mean)} ({int(r.paper_rank)})"
        b = "—" if pd.isna(r.common_mean) else f"{number(r.common_mean)} ({int(r.common_rank)})"
        d = "—" if pd.isna(r.difference) else number(r.difference, sign=True)
        lines.append(f"| `{r.sensor}` | {a} | {b} | {d} | {p_value(r.p) if not pd.isna(r.p) else '—'} |")
    shared = rows.dropna(subset=["paper_mean", "common_mean"])
    if len(shared) < len(rows):
        assert len(shared) == 13, len(shared)
        lines.append(f"| The thirteen shared, added | {number(shared.paper_mean.sum())} "
                     f"| {number(shared.common_mean.sum())} "
                     f"| {number(shared.common_mean.sum() - shared.paper_mean.sum(), sign=True)} | |")
    lines.append(f"| All fourteen, added | {number(rows.paper_mean.sum())} | {number(rows.common_mean.sum())} | | |")
    return "\n".join(lines)


def group_flows(analysis: Path) -> str:
    """Table 8: the share of the walks' flow inside the fan's and the core's sensors, on Table 3's graphs."""
    table = pd.read_csv(analysis / "group_flows.csv")
    names = {"paper": "paper's set", "common": "usual set", "check": "NRc also joined to T24"}
    lines = ["| Network | Compared | Flow | Weights | First | Second | Second minus first | p |",
             "|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        # Only Table 3's graphs have the fan's and the core's sensors as groups.
        if r.variant not in ("default", "window_summary", "lstm", "lstm_paper_procedure"):
            continue
        lines.append(
            f"| {LABELS[r.variant]} | {names[r.first]} against {names[r.second]} | {r.flow} | {r.network} "
            f"| {number(r.first_mean)} ± {number(r.first_sd)} | {number(r.second_mean)} ± {number(r.second_sd)} "
            f"| {number(r.difference, sign=True)} | {p_value(r.p)} |"
        )
    return "\n".join(lines)


def expectation_check(analysis: Path, variant: str = "default") -> str:
    """The second expectation: where the check puts the Shapley values of the sensors whose group it changes."""
    table = pd.read_csv(analysis / "sensor_shares.csv")
    table = table[(table.variant == variant) & (table.method == "shap")]
    sets = table[(table["first"] == "paper") & (table["second"] == "common")].set_index("sensor")
    check = table[(table["first"] == "common") & (table["second"] == "check")].set_index("sensor")
    if sets.empty or check.empty:
        return f"(no Shapley values of the check for {variant})"
    lines = ["| Sensor | Paper's set | Usual set | NRc also joined to T24 | Check minus usual set | p "
             "| Part of the way back to the paper's set |", "|---|---|---|---|---|---|---|"]
    for sensor in ("Nc", "W31", "Nf", "NRf", "BPR", "NRc"):
        paper = sets.paper_mean.get(sensor)
        usual, moved = check.paper_mean.get(sensor), check.common_mean.get(sensor)
        back = "—" if paper is None or pd.isna(paper) else number((moved - usual) / (paper - usual), 2)
        lines.append(f"| `{sensor}` | {'—' if paper is None or pd.isna(paper) else number(paper)} | {number(usual)} "
                     f"| {number(moved)} | {number(check.difference.get(sensor), sign=True)} "
                     f"| {p_value(check.p.get(sensor))} | {back} |")
    return "\n".join(lines)


def replication(analysis: Path, name: str = "replication.csv") -> str:
    """A replication on seeds 47 to 66, as its plan in analysis/ fixes its test: replication.csv or replication_lstm_paper_procedure.csv."""
    path = analysis / name
    if not path.is_file():
        return "(the replication has not finished)"
    r = pd.read_csv(path).iloc[0]
    return "\n".join([
        "| Seeds | Paper's set | Usual set | Usual minus paper | 95 % interval | Seeds with the usual set lower "
        "| p | d_z | Resampled engines, 95 % |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| {int(r.first_seed)} to {int(r.last_seed)} | {number(r.first_mean)} ± {number(r.first_sd)} "
        f"| {number(r.second_mean)} ± {number(r.second_sd)} | {number(r.difference, sign=True)} "
        f"| {number(r.low, sign=True)} to {number(r.high, sign=True)} | {int(r.second_lower)} of {int(r.seeds)} "
        f"| {p_value(r.p)} | {number(r.d_z, 2, sign=True)} "
        f"| {number(r.resampled_low, 2, sign=True)} to {number(r.resampled_high, 2, sign=True)} |",
    ])


ALL_ENGINES = "--config <copy of config/fd001.yaml, validation_fraction: 0.0>"
ARGUMENTS = {
    "default": "",
    "complete": "--graph complete",
    "correlation": "--graph correlation",
    "random": "--graph random",
    "rewired": "--graph rewired",
    "nogcn": "--spatial none",
    "window_summary": "--temporal window_summary",
    "tcn16": "--temporal tcn --temporal-hidden 16",
    "lstm": "--temporal lstm",
    "lstm_complete": "--temporal lstm --graph complete",
    "lstm_correlation": "--temporal lstm --graph correlation",
    "lstm_random": "--temporal lstm --graph random",
    "lstm_rewired": "--temporal lstm --graph rewired",
    "lstm_nogcn": "--temporal lstm --spatial none",
    "last_cycle_paper_procedure": ALL_ENGINES,
    "lstm_paper_procedure": f"--temporal lstm {ALL_ENGINES}",
}
EXPLAINED = {
    "default": "Shapley values, walks, walk measurement",
    "lstm": "Shapley values, walks, walk measurement",
    "lstm_paper_procedure": "Shapley values, walks, walk measurement",
    "window_summary": "walk measurement",
    "complete": "walk measurement",
    "correlation": "walk measurement",
    "tcn16": "Shapley values",
}


def configurations() -> str:
    """The sixteen configurations: their arguments to train.py and which explanations were made."""
    lines = ["| Configuration | Arguments besides the set, the seeds and the device | Explained |", "|---|---|---|"]
    for variant in ORDER:
        arguments = f"`{ARGUMENTS[variant]}`" if ARGUMENTS[variant] else "none"
        lines.append(f"| {LABELS[variant]} | {arguments} | {EXPLAINED.get(variant, '—')} |")
    return "\n".join(lines)


def run_folders(analysis: Path) -> str:
    """Every run's folder name under runs/, by configuration and set."""
    import json

    runs = json.loads((analysis / "runs.json").read_text(encoding="utf-8"))
    lines = ["| Configuration | Paper's set | Usual set |", "|---|---|---|"]
    for variant in ORDER:
        paper = runs.get(f"{variant}__paper")
        common = runs.get(f"{variant}__common")
        lines.append(f"| {LABELS[variant]} | `{paper}` | `{common}` |" if paper and common
                     else f"| {LABELS[variant]} | {paper or '—'} | {common or '—'} |")
    replicated = analysis / "replication.csv"
    if replicated.is_file():
        r = pd.read_csv(replicated).iloc[0]
        lines.append(f"| {LABELS['window_summary']}, seeds {int(r.first_seed)} to {int(r.last_seed)} "
                     f"| `{r.paper_run}` | `{r.other_run}` |")
    second = analysis / "replication_lstm_paper_procedure.csv"
    if second.is_file():
        from analyse_study import locate, results

        r = pd.read_csv(second).iloc[0]
        for paper, common in zip(r.paper_runs.split(";"), r.other_runs.split(";")):
            seeds = list(results(locate(analysis.parent, paper)).index)
            assert seeds == list(results(locate(analysis.parent, common)).index), (paper, common)
            lines.append(f"| {LABELS['lstm_paper_procedure']}, seeds {min(seeds)} to {max(seeds)} "
                         f"| `{paper}` | `{common}` |")
    for variant in ("default", "lstm"):
        check = runs.get(f"{variant}__check")
        lines.append(f"| {LABELS[variant]}, `NRc` also joined to `T24` | — | `{check}` |" if check
                     else f"| {LABELS[variant]}, `NRc` also joined to `T24` | — | — |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    arguments = parser.parse_args()
    analysis = arguments.study / "analysis"
    sections = [("Configurations", configurations()), ("Runs", run_folders(analysis)),
                ("Test RMSE", set_effect(analysis)), ("Replication", replication(analysis)),
                ("Second replication", replication(analysis, "replication_lstm_paper_procedure.csv")),
                ("Other measures", other_measures(analysis)),
                ("Ablations", ablations(analysis)), ("Wiring", wiring(analysis)), ("Walks", walks(analysis)),
                ("Walk family", walk_family(analysis)), ("Flow against removal, shared connections",
                                                          removal_on_shared(analysis)),
                ("Agreement", agreement(analysis)), ("Group flows", group_flows(analysis))]
    for variant in ("default", "lstm", "tcn16", "lstm_paper_procedure"):
        sections.append((f"Shapley values, {variant}", shap(analysis, variant)))
    for variant in ("default", "lstm", "lstm_paper_procedure"):
        sections.append((f"Walk starts, {variant}", shap(analysis, variant, method="walks")))
    for variant in ("default", "lstm"):
        sections.append((f"Shapley values, {variant}, wiring check", shap(analysis, variant, "common", "check")))
        sections.append((f"Walk starts, {variant}, wiring check", shap(analysis, variant, "common", "check", "walks")))
        sections.append((f"Second expectation, {variant}", expectation_check(analysis, variant)))
    out = []
    for title, body in sections:
        out += [f"### {title}", "", body, ""]
    text = "\n".join(out)
    (analysis / "f26_tables.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
