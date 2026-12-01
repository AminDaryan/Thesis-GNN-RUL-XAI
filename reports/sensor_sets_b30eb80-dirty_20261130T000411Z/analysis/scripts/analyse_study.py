"""Compare the paper's fourteen sensors with the usual fourteen, configuration by configuration, paired by seed.

Reads the study folder written by run_study.py: each job's progress file names
the run folder train.py wrote. For every configuration it sets the common set's
run beside the paper set's, seed by seed; for every ablation it measures the
effect within each set and the difference of the two effects. Writes
comparison tables (Markdown and CSV) to <study>/analysis/.

Statistics, all on the test engines unless named otherwise:
- paired differences by seed (same seed: same engines held back, same
  windows, same starting numbers for every position);
- mean, standard deviation of the differences, paired t-test (two-sided),
  d_z = mean / sd of the differences, 95 % t-interval of the mean difference;
- an interval over resamplings of the 100 test engines (20,000 draws,
  generator seed 0, the convention of scripts/baselines.py): the RMSE of each
  seed on the resampled engines, averaged over seeds, for both runs on the same
  draws, and the 2.5 and 97.5 percentiles of the difference;
- the bar 0.05 / k of assumption A-37 for each family of comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DRAWS = 20_000
RESAMPLING_SEED = 0
MEASURES = ("rmse", "score", "r2", "asue", "validation_rmse")

# Every configuration, in the order the tables print them.
VARIANTS = [
    "default", "complete", "correlation", "random", "rewired", "nogcn",
    "window_summary", "tcn16", "lstm", "lstm_complete", "lstm_correlation",
    "lstm_random", "lstm_rewired", "lstm_nogcn",
    "last_cycle_paper_procedure", "lstm_paper_procedure",
]

LABELS = {
    "default": "Default: last reading, Table 3 graph",
    "complete": "Every pair of sensors joined",
    "correlation": "Correlation graph",
    "random": "Random graph",
    "rewired": "Rewired graph",
    "nogcn": "No graph layers",
    "window_summary": "Window summary stage",
    "tcn16": "TCN stage, width 16",
    "lstm": "LSTM stage, best pass restored",
    "lstm_complete": "LSTM, every pair joined",
    "lstm_correlation": "LSTM, correlation graph",
    "lstm_random": "LSTM, random graph",
    "lstm_rewired": "LSTM, rewired graph",
    "lstm_nogcn": "LSTM, no graph layers",
    "last_cycle_paper_procedure": "Last reading, paper's procedure",
    "lstm_paper_procedure": "LSTM, paper's procedure",
}

# (variant, its reference): what removing or replacing one part does.
ABLATIONS = [
    ("complete", "default"), ("correlation", "default"), ("random", "default"),
    ("rewired", "default"), ("nogcn", "default"), ("window_summary", "default"),
    ("tcn16", "default"), ("lstm", "default"),
    ("lstm_complete", "lstm"), ("lstm_correlation", "lstm"), ("lstm_random", "lstm"),
    ("lstm_rewired", "lstm"), ("lstm_nogcn", "lstm"),
    ("lstm_paper_procedure", "last_cycle_paper_procedure"),
]


def locate(study: Path, name: str) -> Path:
    """A run folder by name: inside the study's runs/, else beside the study."""
    for candidate in (study / "runs" / name, study.parent / "sensor_sets_runs" / name, study.parent / name):
        if (candidate / "results.csv").is_file():
            return candidate
    raise FileNotFoundError(name)


def runs_of(study: Path, extra: dict[str, str] | None = None) -> dict[tuple[str, str], Path]:
    """Every finished job of the study: (variant, set) -> run folder."""
    found: dict[tuple[str, str], Path] = {}
    # The check of NRc's wiring keeps its own progress files under check/.
    for progress in sorted([*(study / "progress").glob("*.jsonl"), *(study / "check" / "progress").glob("*.jsonl")]):
        variant, sensor_set = progress.stem.split("__")
        for line in progress.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") == "done":
                found[(variant, sensor_set)] = locate(study, Path(event["directory"]).name)
    for key, name in (extra or {}).items():
        variant, sensor_set = key.split("__")
        found[(variant, sensor_set)] = locate(study, name)
    return found


def results(folder: Path) -> pd.DataFrame:
    """results.csv indexed by seed."""
    return pd.read_csv(folder / "results.csv").set_index("seed").sort_index()


def predictions(folder: Path, seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """True and predicted RUL of the test engines, seeds by engines, in engine order."""
    truth, predicted = [], []
    for seed in seeds:
        table = pd.read_csv(folder / f"seed_{seed}" / "test_predictions.csv").sort_values("unit")
        truth.append(table["rul"].to_numpy(float))
        predicted.append(table["predicted"].to_numpy(float))
    truth_array = np.asarray(truth)
    assert np.allclose(truth_array, truth_array[0]), folder
    return truth_array[0], np.asarray(predicted)


def resampled(truth: np.ndarray, predicted: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """The RMSE averaged over seeds, once per resampling of the test engines."""
    squared = (predicted - truth[None, :]) ** 2
    return np.mean([np.sqrt(squared[s][draws].mean(axis=1)) for s in range(squared.shape[0])], axis=0)


def paired(first: pd.Series, second: pd.Series) -> dict[str, float]:
    """second minus first, paired by seed."""
    seeds = sorted(set(first.index) & set(second.index))
    a = first.loc[seeds].to_numpy(float)
    b = second.loc[seeds].to_numpy(float)
    if np.isnan(a).any() or np.isnan(b).any():
        return {}
    d = b - a
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    test = stats.ttest_rel(b, a)
    return {
        "seeds": n, "first_mean": float(a.mean()), "first_sd": float(a.std(ddof=1)),
        "second_mean": float(b.mean()), "second_sd": float(b.std(ddof=1)),
        "difference": mean, "difference_sd": sd, "low": mean - half, "high": mean + half,
        "t": float(test.statistic), "p": float(test.pvalue), "d_z": mean / sd if sd > 0 else float("nan"),
        "second_lower": int((d < 0).sum()),
        "per_seed": [float(x) for x in d],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--extra", nargs="*", default=[],
                        help="variant__set=run_folder_name for runs trained outside the driver")
    arguments = parser.parse_args()
    study = arguments.study
    extra = dict(item.split("=", 1) for item in arguments.extra)
    runs = runs_of(study, extra)
    out = study / "analysis"
    out.mkdir(exist_ok=True)
    draws = np.random.default_rng(RESAMPLING_SEED).integers(0, 100, size=(DRAWS, 100))

    loaded = {key: results(folder) for key, folder in runs.items()}
    curves: dict[tuple[str, str], np.ndarray] = {}
    for key, folder in runs.items():
        truth, predicted = predictions(folder, list(loaded[key].index))
        curves[key] = resampled(truth, predicted, draws)

    # 1. The set: common minus paper, configuration by configuration.
    rows = []
    variants = [v for v in VARIANTS if (v, "paper") in runs and (v, "common") in runs]
    extra_variants = sorted({v for v, _ in runs} - set(VARIANTS))
    for variant in variants + extra_variants:
        for sensor_set in ("common",):
            if (variant, "paper") not in runs or (variant, sensor_set) not in runs:
                continue
            for measure in MEASURES:
                entry = paired(loaded[(variant, "paper")][measure], loaded[(variant, sensor_set)][measure])
                if not entry:
                    continue
                entry.update(variant=variant, measure=measure,
                             paper_run=runs[(variant, "paper")].name,
                             other_run=runs[(variant, sensor_set)].name)
                if measure == "rmse":
                    difference = curves[(variant, sensor_set)] - curves[(variant, "paper")]
                    entry.update(resampled_low=float(np.percentile(difference, 2.5)),
                                 resampled_high=float(np.percentile(difference, 97.5)),
                                 resamples_lower=float((difference < 0).mean()))
                rows.append(entry)
    set_table = pd.DataFrame(rows)
    set_table.to_csv(out / "set_effect.csv", index=False)

    # Extra runs set beside a configuration of the common set (the wiring check).
    check_rows = []
    for variant, sensor_set in sorted(runs):
        if sensor_set != "check":
            continue
        for measure in MEASURES:
            entry = paired(loaded[(variant, "common")][measure], loaded[(variant, "check")][measure])
            if entry:
                entry.update(variant=variant, measure=measure)
                if measure == "rmse":
                    difference = curves[(variant, "check")] - curves[(variant, "common")]
                    entry.update(resampled_low=float(np.percentile(difference, 2.5)),
                                 resampled_high=float(np.percentile(difference, 97.5)))
                check_rows.append(entry)
            paper = paired(loaded[(variant, "paper")][measure], loaded[(variant, "check")][measure])
            if paper:
                paper.update(variant=variant + " (check minus paper)", measure=measure)
                check_rows.append(paper)
    pd.DataFrame(check_rows).to_csv(out / "wiring_check.csv", index=False)

    # 2. The ablations: within each set, and the difference between the sets.
    rows = []
    for variant, reference in ABLATIONS:
        for sensor_set in ("paper", "common"):
            if (variant, sensor_set) not in runs or (reference, sensor_set) not in runs:
                continue
            entry = paired(loaded[(reference, sensor_set)]["rmse"], loaded[(variant, sensor_set)]["rmse"])
            entry.update(variant=variant, reference=reference, sensor_set=sensor_set)
            difference = curves[(variant, sensor_set)] - curves[(reference, sensor_set)]
            entry.update(resampled_low=float(np.percentile(difference, 2.5)),
                         resampled_high=float(np.percentile(difference, 97.5)))
            rows.append(entry)
        if all((v, s) in runs for v in (variant, reference) for s in ("paper", "common")):
            seeds = sorted(set(loaded[(variant, "paper")].index))
            effect = {
                s: loaded[(variant, s)]["rmse"].loc[seeds] - loaded[(reference, s)]["rmse"].loc[seeds]
                for s in ("paper", "common")
            }
            entry = paired(effect["paper"], effect["common"])
            entry.update(variant=variant, reference=reference, sensor_set="common minus paper")
            interaction = ((curves[(variant, "common")] - curves[(reference, "common")])
                           - (curves[(variant, "paper")] - curves[(reference, "paper")]))
            entry.update(resampled_low=float(np.percentile(interaction, 2.5)),
                         resampled_high=float(np.percentile(interaction, 97.5)))
            rows.append(entry)
    ablation_table = pd.DataFrame(rows)
    ablation_table.to_csv(out / "ablations.csv", index=False)

    # 3. Markdown.
    k_set = len(variants)
    k_abl = sum(1 for v, r in ABLATIONS if all((x, s) in runs for x in (v, r) for s in ("paper", "common")))
    lines = [
        "# The paper's fourteen sensors against the usual fourteen, FD001",
        "",
        f"Runs: {len(runs)}. Each configuration five seeds, 42 to 46, paired by seed.",
        "",
        f"## The set, test RMSE: common minus paper (bar 0.05 / {k_set} = {0.05 / max(k_set, 1):.5f})",
        "",
        "| Configuration | Paper's set | Usual set | Usual minus paper | 95 % t-interval | Seeds lower | p | d_z | Resampled engines, 95 % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in set_table[set_table.measure == "rmse"].itertuples():
        lines.append(
            f"| {LABELS.get(row.variant, row.variant)} | {row.first_mean:.3f} ± {row.first_sd:.3f} "
            f"| {row.second_mean:.3f} ± {row.second_sd:.3f} | {row.difference:+.3f} "
            f"| [{row.low:+.3f}, {row.high:+.3f}] | {row.second_lower}/{row.seeds} | {row.p:.4f} "
            f"| {row.d_z:+.2f} | [{row.resampled_low:+.2f}, {row.resampled_high:+.2f}] |"
        )
    lines += ["", "## The set, other measures: common minus paper", "",
              "| Configuration | Measure | Paper's set | Usual set | Usual minus paper | p |",
              "|---|---|---|---|---|---|"]
    for row in set_table[set_table.measure != "rmse"].itertuples():
        lines.append(
            f"| {LABELS.get(row.variant, row.variant)} | {row.measure} | {row.first_mean:.3f} ± {row.first_sd:.3f} "
            f"| {row.second_mean:.3f} ± {row.second_sd:.3f} | {row.difference:+.3f} | {row.p:.4f} |"
        )
    lines += ["", f"## Ablations, test RMSE: variant minus reference (interaction bar 0.05 / {k_abl} = {0.05 / max(k_abl, 1):.5f})", "",
              "| Variant | Reference | Set | Effect | 95 % t-interval | Seeds lower | p | d_z | Resampled, 95 % |",
              "|---|---|---|---|---|---|---|---|---|"]
    for row in ablation_table.itertuples():
        lines.append(
            f"| {LABELS.get(row.variant, row.variant)} | {LABELS.get(row.reference, row.reference)} | {row.sensor_set} "
            f"| {row.difference:+.3f} | [{row.low:+.3f}, {row.high:+.3f}] | {row.second_lower}/{row.seeds} "
            f"| {row.p:.4f} | {row.d_z:+.2f} | [{row.resampled_low:+.2f}, {row.resampled_high:+.2f}] |"
        )
    if check_rows:
        lines += ["", "## The wiring check", "", "| Configuration | Measure | First | Second | Difference | p |",
                  "|---|---|---|---|---|---|"]
        for row in check_rows:
            lines.append(f"| {row['variant']} | {row['measure']} | {row['first_mean']:.3f} ± {row['first_sd']:.3f} "
                         f"| {row['second_mean']:.3f} ± {row['second_sd']:.3f} | {row['difference']:+.3f} | {row['p']:.4f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "runs.json").write_text(json.dumps({f"{v}__{s}": p.name for (v, s), p in sorted(runs.items())},
                                              indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
