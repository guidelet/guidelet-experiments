#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(realpath "$1")
data=$(realpath "$2")
out=$(realpath -m "$3")
plan=$(realpath "$4")
units="$HOME/.config/systemd/user"
install -d "$units"
cat > "$units/gx-m2-c-ft-resume.service" <<EOF
[Unit]
Description=Resume M2 C-ft if the operator has released the GPU

[Service]
Type=oneshot
ExecCondition=/usr/bin/bash -c "! systemctl --user is-active --quiet gx-m2-c-ft.service"
ExecStart=/usr/bin/systemd-run --user --collect --unit=gx-m2-c-ft --property=UMask=0077 --property=TimeoutStopSec=600 /usr/bin/bash "$repo/scripts/finetune/run-c-ft.sh" train "$data" "$out" "$plan"
EOF
cat > "$units/gx-m2-c-ft-resume.timer" <<'EOF'
[Timer]
OnCalendar=*-*-* 12:05:00 Asia/Bangkok
AccuracySec=5s
Persistent=true
Unit=gx-m2-c-ft-resume.service

[Install]
WantedBy=timers.target
EOF
systemd-analyze --user verify "$units"/gx-m2-c-ft-resume.{service,timer}
systemctl --user daemon-reload
systemctl --user enable --now gx-m2-c-ft-resume.timer
