#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
mode=$1
data=$2
if [[ "$mode" == train || "$mode" == smoke ]]; then
  for unit in vllm-qwen-lak.service vllm-gemma4.service; do
    if [[ "$(systemctl --user show "$unit" -p ActiveState --value)" != inactive ]]; then
      echo "GPU handoff is pending: $unit is not inactive" >&2
      exit 1
    fi
  done
else
  export CUDA_VISIBLE_DEVICES=
fi
while IFS= read -r -d '' entry; do
  IFS='=' read -r key _ <<< "$entry"
  case "$key" in *_NUM_THREADS|NUM_THREADS) unset "$key";; esac
done < <(env -0)
export PYTHONPATH="$repo/src"
export UV_PROJECT_ENVIRONMENT="$HOME/gx/repo/.venv"
export HF_HUB_OFFLINE=1
config=configs/finetune/qlora-c-ft.yaml
if [[ "$mode" == publish ]]; then
  unset HF_HUB_OFFLINE
  exec "$HOME/gx/repo/.venv/bin/python" -m gx.finetune publish --config "$config" --output-dir "$3"
fi
if [[ "$mode" == audit ]]; then
  exec "$HOME/.local/bin/uv" run --offline --frozen --no-sync --with transformers==5.19.0 \
    python -m gx.finetune audit --config "$config" --data-dir "$data"
elif [[ "$mode" == train ]]; then
  set -- train --config "$config" --data-dir "$data" --output-dir "$3" --smoke-plan "$4"
else
  set -- "$mode" --config "$config" --data-dir "$data" --output-dir "$3"
fi
exec "$HOME/.local/bin/uv" run --frozen --no-sync \
  --index https://download.pytorch.org/whl/cu129 \
  --with-requirements scripts/finetune/requirements-a6000.txt \
  python -m gx.finetune "$@"
