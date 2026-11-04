#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$HOME/gx/logs"
exec 9>"$HOME/gx/logs/gpu.lock"
if ! flock -n 9; then
  .venv/bin/python scripts/fail_run.py "$2" 'GPU lock busy'
  exit 1
fi
if ! .venv/bin/gx-ops gpu-check; then
  .venv/bin/python scripts/fail_run.py "$2" 'GPU busy'
  exit 1
fi
if ! .venv/bin/gx-run --config "$1" --mlflow-run-id "$2" "${@:3}"; then
  .venv/bin/python scripts/fail_run.py "$2" 'Experiment failed'
  exit 1
fi
