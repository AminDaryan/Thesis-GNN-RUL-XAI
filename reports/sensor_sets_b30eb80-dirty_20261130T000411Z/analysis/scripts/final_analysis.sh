#!/usr/bin/env bash
# Run every analysis script of the sensor-set study in the gathered folder, keeping what each prints.
# Uses the project's installed package; the scripts that load trained networks check
# that it reproduces every stored test prediction before they replace anything.
set -u
G="D:/Main/University/Thesis/Code/Thesis GNN RUL XAI/reports/sensor_sets_b30eb80-dirty_20261130T000411Z"
PY="D:/Main/University/Thesis/Code/Thesis GNN RUL XAI/.venv/Scripts/python.exe"
OUT="$G/analysis/printed"
ERR="C:/Users/AminD/AppData/Local/Temp/claude/2b054269370127a3/7662d37b-0a79-40ee-8cf3-58428e00909d/scratchpad/sensorset/final_err"
mkdir -p "$OUT" "$ERR"
export PYTHONIOENCODING=utf-8
cd "$G/analysis/scripts" || exit 1
run() {
  name=$1; shift
  start=$(date -u +%H:%M:%S)
  "$PY" "$@" > "$OUT/$name.md" 2> "$ERR/$name.err"
  echo "$start $name: exit $?"
}
run analyse_study analyse_study.py --study "$G"
run analyse_replication analyse_replication.py --study "$G"
run analyse_replication_pp analyse_replication_pp.py --study "$G"
run analyse_explanations analyse_explanations.py --study "$G"
run make_f26_tables make_f26_tables.py --study "$G"
run score_engines score_engines.py --study "$G"
run bias bias.py --study "$G"
run seeds_needed seeds_needed.py --study "$G"
run replication_engines replication_engines.py --study "$G"
run walks_vs_random walks_vs_random.py --study "$G"
run group_totals group_totals.py
run correlation_graphs correlation_graphs.py
run correlation_one_apart correlation_one_apart.py
run p15_reach p15_reach.py --study "$G"
run replace_sensor replace_sensor.py --study "$G"
run engine25 engine25.py --study "$G"
echo "all analyses run"
