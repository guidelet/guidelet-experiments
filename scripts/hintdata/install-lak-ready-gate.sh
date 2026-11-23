#!/usr/bin/env bash
set -euo pipefail
umask 077

repo=$(realpath "$1")
root=$(dirname "$repo")
unit_dir="$HOME/.config/systemd/user"
install -d "$unit_dir"
cat > "$unit_dir/gx-lak-judge-ready.service" <<EOF
[Unit]
Description=Report when both M2 teacher batches are ready for LAK judging
ConditionPathExists=!$root/teachers-ready

[Service]
Type=oneshot
ExecCondition=/usr/bin/bash "$repo/scripts/hintdata/check-lak-teachers.sh"
ExecStart=/usr/bin/echo Both teachers finished. Ready for an operator GPU handoff.
ExecStart=/usr/bin/touch "$root/teachers-ready"
EOF
cat > "$unit_dir/gx-lak-judge-ready.timer" <<'EOF'
[Timer]
OnCalendar=*-*-* *:*:00 Asia/Bangkok
AccuracySec=5s
Persistent=true
Unit=gx-lak-judge-ready.service

[Install]
WantedBy=timers.target
EOF
systemd-analyze --user verify \
  "$unit_dir/gx-lak-judge-ready.service" "$unit_dir/gx-lak-judge-ready.timer"
systemctl --user daemon-reload
systemctl --user enable --now gx-lak-judge-ready.timer
systemctl --user start gx-lak-judge-ready.service
