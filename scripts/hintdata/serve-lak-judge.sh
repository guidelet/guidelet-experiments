#!/usr/bin/env bash
set -euo pipefail

mode=$1
config=$2
if [[ "$mode" != check && "$mode" != serve ]]; then
  echo "Expected check or serve" >&2
  exit 2
fi
batch1=/mnt/thanhkhoi/gx-hintdata-2026-11-23/repo/runs/hintdata/m2-ft/manifest.json
batch2=/mnt/thanhkhoi/gx-hintdata-2026-11-23-batch2/repo/runs/hintdata/m2-ft-batch2/manifest.json
teacher1=/mnt/thanhkhoi/gx-teacher-2026-11-23/d23.1/output/teacher_manifest.json
teacher2=/mnt/thanhkhoi/gx-hintdata-2026-11-23-batch2/teacher-output/teacher_manifest.json
local_time=$(TZ=Asia/Bangkok date +%H%M)
if (( 10#$local_time >= 550 && 10#$local_time < 1200 )); then
  echo "Judge serving is outside the A6000 window" >&2
  exit 1
fi
for manifest in "$batch1" "$batch2" "$teacher1" "$teacher2"; do
  jq -e '.status == "complete"' "$manifest" >/dev/null
done
for unit in gx-teacher-20261123.service gx-teacher-batch2.service; do
  state=$(systemctl --user show "$unit" -p ActiveState --value)
  if [[ "$state" != inactive ]]; then
    echo "$unit must be inactive before judge serving" >&2
    exit 1
  fi
done

settings=$(PYTHONPATH="$PWD/src" "$HOME/gx/repo/.venv/bin/python" - "$config" <<'PY'
import sys
from pathlib import Path
from gx.hintdata.judge.models import load_config

config = load_config(Path(sys.argv[1]))
print(config.model_id, config.revision, config.max_model_len, config.max_num_seqs,
      config.gpu_memory_utilization, config.base_url.port)
PY
)
read -r model revision context sequences utilization port <<< "$settings"
if [[ "$mode" == check ]]; then exit 0; fi
if [[ "$(systemctl --user show vllm-gemma4.service -p ActiveState --value)" != inactive ]]; then
  echo "Gemma must be inactive before judge serving" >&2
  exit 1
fi
export HF_HUB_CACHE=/mnt/thanhkhoi/gx-baseline/huggingface/hub HF_HUB_OFFLINE=1
export VLLM_API_KEY="$(cat /mnt/thanhkhoi/vllm-gemma4/api.key)"
test -n "$VLLM_API_KEY"
exec /mnt/thanhkhoi/vllm-gemma4/.venv/bin/vllm serve "$model" \
  --revision "$revision" --served-model-name "$model" \
  --host "$(/usr/bin/tailscale ip -4)" --port "$port" \
  --max-model-len "$context" --max-num-seqs "$sequences" \
  --gpu-memory-utilization "$utilization" \
  --limit-mm-per-prompt '{"image":0,"video":0}'
