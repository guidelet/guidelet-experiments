#!/usr/bin/env bash
set -euo pipefail

for manifest in \
  /mnt/thanhkhoi/gx-hintdata-2026-11-23/repo/runs/hintdata/m2-ft/manifest.json \
  /mnt/thanhkhoi/gx-hintdata-2026-11-23-batch2/repo/runs/hintdata/m2-ft-batch2/manifest.json \
  /mnt/thanhkhoi/gx-teacher-2026-11-23/d23.1/output/teacher_manifest.json \
  /mnt/thanhkhoi/gx-hintdata-2026-11-23-batch2/teacher-output/teacher_manifest.json; do
  if [[ ! -r "$manifest" ]] || ! jq -e '.status == "complete"' "$manifest" >/dev/null; then
    echo "Waiting on complete manifest: $manifest"
    exit 1
  fi
done

for unit in gx-teacher-20261123.service gx-teacher-batch2.service; do
  state=$(systemctl --user show "$unit" -p ActiveState --value)
  if [[ "$state" != inactive ]]; then
    echo "Waiting for $unit to exit successfully ($state)"
    exit 1
  fi
done
