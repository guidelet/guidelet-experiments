#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$HOME/gx/logs"
exec 9>"$HOME/gx/logs/gpu.lock"

fail_unit() {
  local run_id="$1"
  local error_handler="$2"
  local message="$3"
  if [[ "$error_handler" == "baseline" ]]; then
    .venv/bin/python -m gx.baseline.failure "$run_id" "$message"
  else
    .venv/bin/python scripts/fail_run.py "$run_id" "$message"
  fi
  exit 1
}

load_serving_plan() {
  local cfg="$1"
  local plan_out key value
  if ! plan_out=$(.venv/bin/gx-ops serving-env "$cfg"); then
    return 1
  fi
  GX_PLAN_KIND=""
  GX_PLAN_REQUIRES_SERVING="false"
  GX_PLAN_STORAGE_ROOT=""
  GX_PLAN_HF_HOME=""
  GX_PLAN_HF_HUB_CACHE=""
  GX_PLAN_HF_XET_CACHE=""
  GX_PLAN_TMPDIR=""
  GX_PLAN_UV_CACHE_DIR=""
  while IFS='=' read -r key value; do
    case "$key" in
      kind_name) GX_PLAN_KIND="$value" ;;
      requires_serving) GX_PLAN_REQUIRES_SERVING="$value" ;;
      storage_root) GX_PLAN_STORAGE_ROOT="$value" ;;
      hf_home) GX_PLAN_HF_HOME="$value" ;;
      hf_hub_cache) GX_PLAN_HF_HUB_CACHE="$value" ;;
      hf_xet_cache) GX_PLAN_HF_XET_CACHE="$value" ;;
      tmpdir) GX_PLAN_TMPDIR="$value" ;;
      uv_cache_dir) GX_PLAN_UV_CACHE_DIR="$value" ;;
    esac
  done <<< "$plan_out"
}

export_storage_cache_env() {
  mkdir -p "$GX_PLAN_TMPDIR" "$GX_PLAN_UV_CACHE_DIR" "$GX_PLAN_HF_HOME" "$GX_PLAN_HF_HUB_CACHE" "$GX_PLAN_HF_XET_CACHE"
  export UV_CACHE_DIR="$GX_PLAN_UV_CACHE_DIR"
  export HF_HOME="$GX_PLAN_HF_HOME"
  export HF_HUB_CACHE="$GX_PLAN_HF_HUB_CACHE"
  export HF_XET_CACHE="$GX_PLAN_HF_XET_CACHE"
  export TMPDIR="$GX_PLAN_TMPDIR"
}

prepare_serving_environment() {
  local cfg="$1"
  local run_id="$2"
  local error_handler="$3"

  export PATH="$HOME/.local/bin:$PATH"
  if ! docker info >/dev/null 2>&1; then
    fail_unit "$run_id" "$error_handler" 'Docker unavailable or permission denied; administrator action required'
  fi
  if [[ -z "$GX_PLAN_STORAGE_ROOT" || "$GX_PLAN_STORAGE_ROOT" != /* ]]; then
    if [[ "$error_handler" == "baseline" ]]; then
      fail_unit "$run_id" "$error_handler" 'Baseline storage_root must be absolute'
    else
      fail_unit "$run_id" "$error_handler" 'Module storage_root must be absolute'
    fi
  fi
  export_storage_cache_env
  lock_sha=$(sha256sum serving/uv.lock | cut -d' ' -f1)
  export UV_PROJECT_ENVIRONMENT="$GX_PLAN_STORAGE_ROOT/serving-$lock_sha"
  export GX_BASELINE_SERVING_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
  if ! uv sync --project serving --frozen --no-dev; then
    if [[ "$error_handler" == "baseline" ]]; then
      fail_unit "$run_id" "$error_handler" 'Baseline serving environment preparation failed'
    else
      fail_unit "$run_id" "$error_handler" 'Serving environment preparation failed'
    fi
  fi
  # vLLM JIT invokes ninja by name; uv sync does not activate the environment.
  export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
  if ! command -v ninja >/dev/null 2>&1; then
    if [[ "$error_handler" == "baseline" ]]; then
      fail_unit "$run_id" "$error_handler" 'Baseline serving ninja executable unavailable'
    else
      fail_unit "$run_id" "$error_handler" 'Serving ninja executable unavailable'
    fi
  fi
  if ! docker build -t guidelet-judge:v1 bootstrap/judge; then
    if [[ "$error_handler" == "baseline" ]]; then
      fail_unit "$run_id" "$error_handler" 'Baseline judge image build failed'
    else
      fail_unit "$run_id" "$error_handler" 'Judge image build failed'
    fi
  fi
}

kind=$(.venv/bin/gx-ops config-kind "$1")
if [[ "$kind" == "baseline-queue" ]]; then
  trap '.venv/bin/python -m gx.baseline.failure "$2" "Baseline shell preparation failed"' ERR
  # Wait for existing framework runs. Never terminate another job.
  flock 9
  if ! load_serving_plan "$1"; then
    fail_unit "$2" "baseline" "Failed to resolve serving plan: $1"
  fi
  prepare_serving_environment "$1" "$2" "baseline"
  if ! .venv/bin/python -m gx.baseline.queue --config "$1" --queue-run-id "$2"; then
    .venv/bin/python -m gx.baseline.failure "$2" 'Baseline queue failed; see MLflow REPORT_BASELINE.md'
    exit 1
  fi
  exit 0
fi

flock 9
if ! load_serving_plan "$1"; then
  .venv/bin/python scripts/fail_run.py "$2" "Failed to resolve serving plan: $1"
  exit 1
fi
if [[ "$GX_PLAN_REQUIRES_SERVING" == "true" ]]; then
  prepare_serving_environment "$1" "$2" "module"
elif [[ -n "$GX_PLAN_STORAGE_ROOT" ]]; then
  export_storage_cache_env
fi

if ! .venv/bin/gx-ops gpu-wait --config "$1"; then
  .venv/bin/python scripts/fail_run.py "$2" 'GPU scheduling infrastructure failed'
  exit 1
fi
if ! .venv/bin/gx-run --config "$1" --mlflow-run-id "$2" "${@:3}"; then
  .venv/bin/python scripts/fail_run.py "$2" 'Experiment failed'
  exit 1
fi
