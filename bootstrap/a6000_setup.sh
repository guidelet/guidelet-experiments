#!/usr/bin/env bash
# Run interactively as thanhkhoi; never run the complete script as root.
set -euo pipefail
[[ $EUID -ne 0 ]] || { echo 'Run as the runner user, not root'; exit 1; }
[[ $(uname -m) == x86_64 ]] || { echo 'Expected Linux x86_64'; exit 1; }
REPO_URL=https://github.com/hauuto/guidelet-experiments
ROOT="$HOME/gx"
mkdir -p "$ROOT"/{repo,data/mlflow/artifacts,data/huggingface,runs,logs,runner}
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
cd "$ROOT/runner"
if [[ ! -f .runner ]]; then
  # Obtain a release and checksum together from GitHub's authenticated release metadata.
  metadata=$(mktemp)
  curl -fsSL https://api.github.com/repos/actions/runner/releases/latest -o "$metadata"
  readarray -t release < <(uv run --no-project --python 3.12 python - "$metadata" <<'PY'
import json, sys
assets = json.load(open(sys.argv[1]))['assets']
asset = next(a for a in assets if a['name'].startswith('actions-runner-linux-x64-')
             and a['name'].endswith('.tar.gz'))
digest = asset.get('digest', '')
if not digest.startswith('sha256:'):
    raise SystemExit('GitHub release has no SHA256 digest; stop and verify release manually')
print(asset['browser_download_url'])
print(digest.split(':')[1])
PY
  )
  rm -f "$metadata"
  [[ ${#release[@]} == 2 ]] || { echo 'Cannot verify runner download'; exit 1; }
  curl -fsSL "${release[0]}" -o runner.tar.gz
  printf '%s  runner.tar.gz\n' "${release[1]}" | sha256sum -c -
  tar xzf runner.tar.gz
  rm -f runner.tar.gz
  read -r -s -p 'Runner registration token (GitHub Settings > Actions > Runners): ' REG_TOKEN
  printf '\n'
  ./config.sh --unattended --url "$REPO_URL" --token "$REG_TOKEN" \
    --name "a6000-$USER" --labels a6000,gpu --work _work
  unset REG_TOKEN
fi
if [[ ! -f .service ]]; then
  sudo ./svc.sh install "$USER"
fi
sudo ./svc.sh start
echo '=== Checklist (runner online must also be confirmed in GitHub Settings) ==='
sudo ./svc.sh status
curl --fail --retry 10 --retry-delay 2 --retry-connrefused http://127.0.0.1:5000/health
printf '\n'
nvidia-smi
uv --version
loginctl show-user "$USER" -p Linger
echo 'Bootstrap complete. No runs or data were deleted.'
