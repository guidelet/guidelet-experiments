#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$HOME/gx/logs"
exec 9>"$HOME/gx/logs/gpu.lock"

prepare_serving_environment() {
  local cfg="$1"
  local run_id="$2"
  local error_handler="$3"

  export PATH="$HOME/.local/bin:$PATH"
  if ! docker info >/dev/null 2>&1; then
    if [[ "$error_handler" == "baseline" ]]; then
      .venv/bin/python -m gx.baseline.failure "$run_id" 'Docker unavailable or permission denied; administrator action required'
    else
      .venv/bin/python scripts/fail_run.py "$run_id" 'Docker unavailable or permission denied; administrator action required'
    fi
    exit 1
  fi
  if ! storage=$(.venv/bin/python -c 'import sys,yaml; data = yaml.safe_load(open(sys.argv[1])); print((data or {}).get("storage_root", ""))' "$cfg"); then
    if [[ "$error_handler" == "baseline" ]]; then
      .venv/bin/python -m gx.baseline.failure "$run_id" "Failed to parse YAML config: $cfg"
    else
      .venv/bin/python scripts/fail_run.py "$run_id" "Failed to parse YAML config: $cfg"
    fi
    exit 1
  fi
  if [[ -z "$storage" || "$storage" != /* ]]; then
    if [[ "$error_handler" == "baseline" ]]; then
      .venv/bin/python -m gx.baseline.failure "$run_id" 'Baseline storage_root must be absolute'
    else
      .venv/bin/python scripts/fail_run.py "$run_id" 'Module storage_root must be absolute'
    fi
    exit 1
  fi
  mkdir -p "$storage/tmp" "$storage/uv-cache" "$storage/huggingface"
  export UV_CACHE_DIR="$storage/uv-cache"
  export HF_HOME="$storage/huggingface"
  export TMPDIR="$storage/tmp"
  lock_sha=$(sha256sum serving/uv.lock | cut -d' ' -f1)
  export UV_PROJECT_ENVIRONMENT="$storage/serving-$lock_sha"
  export GX_BASELINE_SERVING_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
  if ! uv sync --project serving --frozen --no-dev; then
    if [[ "$error_handler" == "baseline" ]]; then
      .venv/bin/python -m gx.baseline.failure "$run_id" 'Baseline serving environment preparation failed'
    else
      .venv/bin/python scripts/fail_run.py "$run_id" 'Serving environment preparation failed'
    fi
    exit 1
  fi
  # vLLM JIT invokes ninja by name; uv sync does not activate the environment.
  export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
  if ! command -v ninja >/dev/null 2>&1; then
    if [[ "$error_handler" == "baseline" ]]; then
      .venv/bin/python -m gx.baseline.failure "$run_id" "Baseline serving ninja executable unavailable"
    else
      .venv/bin/python scripts/fail_run.py "$run_id" "Serving ninja executable unavailable"
    fi
    exit 1
  fi
  if ! docker build -t guidelet-judge:v1 bootstrap/judge; then
    if [[ "$error_handler" == "baseline" ]]; then
      .venv/bin/python -m gx.baseline.failure "$run_id" 'Baseline judge image build failed'
    else
      .venv/bin/python scripts/fail_run.py "$run_id" 'Judge image build failed'
    fi
    exit 1
  fi
}

kind=$(.venv/bin/gx-ops config-kind "$1")
if [[ "$kind" == "baseline-queue" ]]; then
  trap '.venv/bin/python -m gx.baseline.failure "$2" "Baseline shell preparation failed"' ERR
  # Wait for existing framework runs. Never terminate another job.
  flock 9
  prepare_serving_environment "$1" "$2" "baseline"
  if ! .venv/bin/python -m gx.baseline.queue --config "$1" --queue-run-id "$2"; then
    .venv/bin/python -m gx.baseline.failure "$2" 'Baseline queue failed; see MLflow REPORT_BASELINE.md'
    exit 1
  fi
  exit 0
fi

flock 9
if ! has_serving=$(.venv/bin/python -c 'import sys,yaml; data = yaml.safe_load(open(sys.argv[1])); print("True" if "serving" in (data or {}) else "False")' "$1"); then
  .venv/bin/python scripts/fail_run.py "$2" "Failed to parse YAML config: $1"
  exit 1
fi
if [[ "$has_serving" == "True" ]]; then
  prepare_serving_environment "$1" "$2" "module"
fi

if ! .venv/bin/gx-ops gpu-wait --config "$1"; then
  .venv/bin/python scripts/fail_run.py "$2" 'GPU scheduling infrastructure failed'
  exit 1
fi
if ! .venv/bin/gx-run --config "$1" --mlflow-run-id "$2" "${@:3}"; then
  .venv/bin/python scripts/fail_run.py "$2" 'Experiment failed'
  exit 1
fi
