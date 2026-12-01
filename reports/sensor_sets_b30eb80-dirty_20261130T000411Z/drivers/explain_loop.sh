#!/usr/bin/env bash
# Explain each remaining run as soon as it is trained; stop once every explanation in the plan exists.
PY="D:/Main/University/Thesis/Code/Thesis GNN RUL XAI/.venv/Scripts/python.exe"
PLAN="lstm__paper:walks,measure_walks,shap lstm__common:walks,measure_walks,shap default__check:walks,measure_walks,shap lstm__check:walks,measure_walks,shap lstm_paper_procedure__paper:walks,measure_walks,shap lstm_paper_procedure__common:walks,measure_walks,shap"
cd /d/claude-scratch/driver || exit 1
while true; do
  "$PY" run_explanations.py --plan $PLAN
  if "$PY" run_explanations.py --check --plan $PLAN; then
    echo "all explanations written"
    break
  fi
  sleep 300
done
