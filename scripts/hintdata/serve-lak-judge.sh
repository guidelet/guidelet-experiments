#!/usr/bin/env bash
set -euo pipefail

mode=$1
config=$2
if [[ "$mode" != check && "$mode" != serve ]]; then
  echo "Expected check or serve" >&2
  exit 2
fi
local_time=$(TZ=Asia/Bangkok date +%H%M)
if (( 10#$local_time >= 550 && 10#$local_time < 1200 )); then
  echo "Judge serving is outside the A6000 window" >&2
  exit 1
fi
bash "$(dirname "$0")/check-lak-teachers.sh"

settings=$(PYTHONPATH="$PWD/src" "$HOME/gx/repo/.venv/bin/python" - "$config" <<'PY'
import sys
from pathlib import Path
from gx.hintdata.judge.models import load_config

config = load_config(Path(sys.argv[1]))
print(config.model_id, config.revision, config.max_model_len, config.max_num_seqs,
      config.gpu_memory_utilization, config.base_url.port, config.serving_mode, config.base_url.host)
PY
)
read -r model revision context sequences utilization port serving_mode host <<< "$settings"
if [[ "$mode" == check ]]; then exit 0; fi
if [[ "$(systemctl --user show vllm-gemma4.service -p ActiveState --value)" != inactive ]]; then
  echo "Gemma must be inactive before judge serving" >&2
  exit 1
fi
gpu_memory=$(nvidia-smi --id=0 --query-gpu=memory.total,memory.free --format=csv,noheader,nounits)
if ! awk -F, -v ratio="$utilization" '{exit !($2 >= $1 * ratio)}' <<< "$gpu_memory"; then
  echo "GPU free memory is below the configured vLLM budget" >&2
  exit 1
fi
if [[ "$serving_mode" != vllm-mxfp4 ]]; then
  echo "Expected the local MXFP4 judge configuration" >&2
  exit 1
fi
: "${GX_JUDGE_HUB_CACHE:?Set the approved dedicated judge cache}"
export HF_HUB_CACHE="$GX_JUDGE_HUB_CACHE" HF_HUB_OFFLINE=1
export VLLM_API_KEY="$(cat /mnt/thanhkhoi/vllm-gemma4/api.key)"
test -n "$VLLM_API_KEY"
exec /mnt/thanhkhoi/vllm-gemma4/.venv/bin/vllm serve "$model" \
  --revision "$revision" --served-model-name "$model" \
  --host "$host" --port "$port" \
  --max-model-len "$context" --max-num-seqs "$sequences" \
  --gpu-memory-utilization "$utilization" \
  --attention-backend TRITON_ATTN --moe-backend marlin
