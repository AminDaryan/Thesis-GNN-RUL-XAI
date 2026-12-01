#!/usr/bin/env bash
# Shapley values of the TCN runs of both sets, as soon as each is trained; stop once both exist.
PY="D:/Main/University/Thesis/Code/Thesis GNN RUL XAI/.venv/Scripts/python.exe"
PLAN="tcn16__paper:shap tcn16__common:shap"
cd /d/claude-scratch/driver || exit 1
while true; do
  "$PY" run_explanations.py --plan $PLAN
  if "$PY" run_explanations.py --check --plan $PLAN; then
    echo "all tcn explanations written"
    break
  fi
  sleep 300
done
