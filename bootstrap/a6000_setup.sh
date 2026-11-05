#!/usr/bin/env bash
# Run as thanhkhoi via SSH alias a6000; never run the complete script as root.
set -euo pipefail
[[ $EUID -ne 0 ]] || { echo 'Run as the runner user, not root'; exit 1; }
[[ $(uname -m) == x86_64 ]] || { echo 'Expected Linux x86_64'; exit 1; }
ROOT="$HOME/gx"
mkdir -p "$ROOT"/{repo,data/mlflow/artifacts,data/huggingface,runs,logs}
install -d -m 700 "$HOME/.secrets"
chmod 700 "$HOME/.secrets"
for cmd in curl git tar sha256sum systemctl loginctl nvidia-smi flock; do
  command -v "$cmd" >/dev/null || { echo "Missing prerequisite: $cmd"; exit 1; }
done
if [[ ! -x "$HOME/.local/bin/uv" ]]; then
  installer=$(mktemp)
  curl -fsSL https://astral.sh/uv/0.13.7/install.sh -o "$installer"
  sh "$installer"
  rm -f "$installer"
fi
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
# The checkout and uv.lock come from the reviewed branch used for bootstrap.
SCRIPT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ -f "$SCRIPT_ROOT/uv.lock" ]] || { echo 'Run from a complete repository checkout'; exit 1; }
# Install the server from the same lock; subsequent deploys use a separate venv.
UV_PROJECT_ENVIRONMENT="$ROOT/data/mlflow/venv" uv sync --project "$SCRIPT_ROOT" --frozen --no-dev
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/gx-mlflow.service" <<EOF
[Unit]
Description=Guidelet MLflow tracking server (loopback only)
After=network-online.target
[Service]
WorkingDirectory=$ROOT/data/mlflow
ExecStart=$ROOT/data/mlflow/venv/bin/mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///$ROOT/data/mlflow/mlflow.db --artifacts-destination $ROOT/data/mlflow/artifacts --serve-artifacts
Restart=on-failure
RestartSec=5
UMask=0077
[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now gx-mlflow.service
if [[ $(loginctl show-user "$USER" -p Linger --value) != yes ]]; then
  sudo loginctl enable-linger "$USER"
fi
echo '=== Checklist: MLflow, GPU, uv, linger (no Actions runner) ==='
curl --fail --retry 10 --retry-delay 2 --retry-connrefused http://127.0.0.1:5000/health
printf '\n'
nvidia-smi
uv --version
loginctl show-user "$USER" -p Linger
echo 'Bootstrap complete. No runs or data were deleted.'
