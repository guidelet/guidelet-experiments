#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/gx-backup.service" <<EOF
[Unit]
Description=Guidelet MLflow metadata backup to private HF dataset
After=gx-mlflow.service
[Service]
Type=oneshot
Environment=HF_TOKEN_PATH=$HOME/.secrets/hf_token
Environment=MLFLOW_TRACKING_URI=http://127.0.0.1:5000
ExecStart=$HOME/gx/repo/.venv/bin/gx-backup --database $HOME/gx/data/mlflow/mlflow.db --runs $HOME/gx/runs
UMask=0077
EOF
cat > "$HOME/.config/systemd/user/gx-backup.timer" <<'EOF'
[Unit]
Description=Daily Guidelet metadata backup
[Timer]
OnCalendar=daily
Persistent=true
[Install]
WantedBy=timers.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now gx-backup.timer
systemctl --user list-timers gx-backup.timer --no-pager
