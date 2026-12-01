"""Gather the sensor-set comparison under the project's reports/, copying, never overwriting a record.

Two folders, because a run nested inside the study folder would give file
paths longer than the 260 characters Windows allows:

  reports/sensor_sets_runs/<run folder>
                        every run the study's, the replications' and the
                        check's progress files name, as train.py wrote it
  reports/sensor_sets_b30eb80-dirty_20261130T000411Z/
                        the study's own configs/, logs/, progress/,
                        commands.csv and analysis/, and:
    replication/        the window summary's twenty-seed replication: its
                        configs/, logs/, progress/, commands.csv
                        (analysis/replication_plan.md)
    replication_lstm_paper_procedure/
                        the same for the recurrent stage under the paper's
                        procedure (analysis/replication_plan_lstm_paper_procedure.md)
    check/              the check's own configs/, logs/, progress/, commands.csv
    check/reproduction_seed42/
                        seed 42 of the usual set's last-reading run trained
                        again from the check's copy of the code, with its log,
                        under the name scripts/train.py would have given it
    drivers/            the scripts that trained and explained the runs, and
                        their own logs
    analysis/scripts/   the scripts that made the tables in analysis/, and
                        final_analysis.sh, which runs them in order and keeps
                        what each prints in analysis/printed/

The second replication finished after the rest had been gathered, so it is
gathered on its own with --second-replication, which copies only its folder,
its runs and its driver, and refreshes analysis/scripts/ (scripts, not
records, so they may be replaced). Run with --dry-run first: it prints what
would be copied and checks that no record's destination exists.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

STUDY = Path(r"D:\claude-scratch\sensor-set-study\reports\sensor_sets_b30eb80-dirty_20261130T000411Z")
CHECK = Path(r"D:\claude-scratch\sensor-set-check\reports\sensor_sets_check_b30eb80-dirty_20261130T005440Z")
DRIVERS = Path(r"D:\claude-scratch\driver")
REPRODUCTION = Path(r"D:\claude-scratch\repro")
SCRIPTS = Path(__file__).resolve().parent
TARGET_ROOT = Path(r"D:\Main\University\Thesis\Code\Thesis GNN RUL XAI\reports")
RUNS = TARGET_ROOT / "sensor_sets_runs"
ANALYSIS_SCRIPTS = ("analyse_study.py", "analyse_explanations.py", "analyse_replication.py",
                    "analyse_replication_pp.py", "make_f26_tables.py",
                    "score_engines.py", "bias.py", "group_totals.py", "correlation_graphs.py",
                    "correlation_one_apart.py", "seeds_needed.py", "replication_engines.py", "engine25.py",
                    "replace_sensor.py", "walks_vs_random.py", "p15_reach.py", "gather_study.py",
                    "final_analysis.sh")


def finished_runs(folder: Path, reports: Path) -> dict[str, Path]:
    """job -> the run folder under reports that its progress file in folder names, for every finished job."""
    found = {}
    for progress in sorted((folder / "progress").glob("*.jsonl")):
        for line in progress.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") == "done":
                found[progress.stem] = reports / Path(event["directory"]).name
    return found


def first_plan(target: Path) -> list[tuple[Path, Path]]:
    """Everything but the second replication."""
    plan: list[tuple[Path, Path]] = []
    for name in ("configs", "logs", "progress", "analysis", "replication"):
        plan.append((STUDY / name, target / name))
    plan.append((STUDY / "commands.csv", target / "commands.csv"))
    every_run = {**finished_runs(STUDY, STUDY.parent), **finished_runs(STUDY / "replication", STUDY.parent),
                 **finished_runs(CHECK, CHECK.parent)}
    for run in every_run.values():
        assert (run / "results.csv").is_file(), run
        plan.append((run, RUNS / run.name))
    for name in ("configs", "logs", "progress"):
        if (CHECK / name).exists():
            plan.append((CHECK / name, target / "check" / name))
    if (CHECK / "commands.csv").exists():
        plan.append((CHECK / "commands.csv", target / "check" / "commands.csv"))
    # Trained with --output under a descriptive name; gathered under the name
    # scripts/train.py gives a run, whose time is when the run was saved.
    plan.append((REPRODUCTION / "default_common_seed42_from_check_clone",
                 target / "check" / "reproduction_seed42"
                 / "fd001_common_physics_row_cap_1seed_varsplit_cfg29b2bf_b30eb80-dirty_20261130T013829Z"))
    plan.append((REPRODUCTION / "train.log", target / "check" / "reproduction_seed42" / "train.log"))
    for script in ("run_study.py", "run_check.py", "run_replication.py", "run_explanations.py", "explain_loop.sh",
                   "explain_loop_tcn.sh", "study_main.log", "check_main.log", "replication_main.log",
                   "explain_main.log", "explain_tcn.log"):
        plan.append((DRIVERS / script, target / "drivers" / script))
    for script in ANALYSIS_SCRIPTS:
        plan.append((SCRIPTS / script, target / "analysis" / "scripts" / script))
    return plan


def second_plan(target: Path) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """The second replication's records, and the analysis scripts to refresh."""
    folder = STUDY / "replication_lstm_paper_procedure"
    records = [(folder, target / folder.name)]
    runs = finished_runs(folder, STUDY.parent)
    assert len(runs) == 8, sorted(runs)
    for run in runs.values():
        assert (run / "results.csv").is_file(), run
        records.append((run, RUNS / run.name))
    for script in ("run_replication_pp.py", "replication_pp_main.log"):
        records.append((DRIVERS / script, target / "drivers" / script))
    scripts = [(SCRIPTS / script, target / "analysis" / "scripts" / script) for script in ANALYSIS_SCRIPTS]
    return records, scripts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--second-replication", action="store_true")
    arguments = parser.parse_args()
    target = TARGET_ROOT / STUDY.name
    if arguments.second_replication:
        plan, replaceable = second_plan(target)
    else:
        plan, replaceable = first_plan(target), []
    clashes = [destination for _, destination in plan if destination.exists()]
    missing = [source for source, _ in plan + replaceable if not source.exists()]
    print(f"{len(plan)} records, {sum(1 for _, d in plan if d.parent == RUNS)} runs into {RUNS}, the rest into "
          f"{target}; {len(replaceable)} scripts refreshed")
    if clashes or missing:
        print("refusing:", {"exists already": [str(c) for c in clashes], "missing": [str(m) for m in missing]})
        return 1
    if arguments.dry_run:
        for source, destination in plan + replaceable:
            print(f"  {source} -> {destination.relative_to(TARGET_ROOT)}")
        return 0
    for source, destination in plan:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)
    for source, destination in replaceable:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    print("copied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
