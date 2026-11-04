# Operations log

Ngày theo yêu cầu vận hành: 2026-11-05 (Asia/Bangkok).
Chỉ ghi lệnh và kết quả; token/private key không xuất hiện trong log.
Không sửa source trực tiếp trên A6000. Merge chỉ sau lệnh `MERGE <PR>` của Hậu.

## Local preparation

- `git status --short --branch`; `git branch -avv`: cây sạch, ba nhánh cũ có remote.
- `gh auth status` (binary portable trong `.tools/gh`): chưa đăng nhập; Hậu sẽ đăng nhập.
- `git switch -c deploy-a6000 codex/v0-deploy`: thành công.
- `ssh-keygen -t ed25519 -C codex-guidelet-experiments -f ~/.ssh/guidelet_experiments_ed25519 -N ''`:
  tạo khóa riêng, không ghi đè khóa sẵn có; chỉ public key được hiển thị.
- Thêm alias `a6000` vào `~/.ssh/config`: host `113.171.83.34`, port `22789`,
  user `thanhkhoi`, đúng IdentityFile riêng, password auth tắt, host-key accept-new.
- `Get-Content ~/.ssh/guidelet_experiments_ed25519.pub`: public key đã gửi Hậu.
  Chờ Hậu thêm authorized_keys trước khi kết nối.

## A6000 (pending)

Chưa chạy SSH. Lệnh kiểm tra đầu tiên được yêu cầu:
`ssh a6000 'hostname && nvidia-smi -L'`.
Sau khi kết nối sẽ chạy bootstrap từ checkout repo đã review, hỏi token đăng ký runner
đúng lúc, kiểm MLflow `/health`, GPU và runner. Smoke chỉ qua workflow sau merge được phép.

## Deployment branch validation

- `uv lock`; `uv sync --frozen` (uv 0.13.7 portable, workspace cache): thêm mypy/types-PyYAML.
- `ruff check . --fix`; `ruff format src tests`: pass.
- `mypy --strict src`: success, 7 source files. SDK MLflow chỉ skip import ở adapter boundary.
  Lần chạy đầu theo toàn bộ cây SDK mất thời gian; đã dừng đúng tiến trình mypy của workspace
  và chuyển sang không kiểm nội bộ thư viện ngoài, không giảm strict của src/.
- `python -m pytest -q`: 11 passed in 3.27s (giữ các test deploy cũ, dùng fake command).


## Thay cơ chế deploy theo review

- Dừng hoàn toàn đăng ký Actions runner; chưa registration token nào được dùng.
- `gh api ...guidelet-data-system/contents/.github/workflows/deploy.yml`: đọc mẫu SSH hosted.
- `git worktree add .tools/deploy-review deploy-a6000`: sửa riêng đúng nhánh deploy.
- Tạo `.tools/a6000_deploy_ed25519` bằng ssh-keygen ed25519, comment guidelet-experiments-deploy.
  Key khác khóa SSH cá nhân. Chỉ public key gửi Hậu; private key không in log.
- `ssh-keygen -F '[113.171.83.34]:22789' -f ~/.ssh/known_hosts` ghi thẳng
  `.tools/a6000_deploy_known_hosts`; không in nội dung. Hậu tự dán environment secrets.
- Viết lại ba workflow ubuntu-latest + SSH/main/environment A6000; bootstrap bỏ runner.
  Source transfer Git bundle, known_hosts bắt buộc, input config base64 JSON → argv.


## Bootstrap SSH không runner đã hoàn tất

- `git bundle create .tools/deploy-a6000-ssh.bundle deploy-a6000`; `scp -P 22789 -i ~/.ssh/guidelet_experiments_ed25519 ... thanhkhoi@113.171.83.34:gx/bootstrap/deploy-a6000-ssh.bundle`.
- `ssh a6000 'git -C ~/gx/bootstrap/repo fetch ~/gx/bootstrap/deploy-a6000-ssh.bundle deploy-a6000 && git -C ~/gx/bootstrap/repo checkout --detach FETCH_HEAD && bash ~/gx/bootstrap/repo/bootstrap/a6000_setup.sh'`:
  commit 3ac86b9; uv 0.13.7, Python 3.12.16, 96 dependencies theo uv.lock. MLflow user service
  enabled/started; health cuối cùng OK sau startup retries; Linger=yes; A6000 49140 MiB, 440 MiB used,
  driver 580.178.04, CUDA 13.0. Không runner được cài/đăng ký. Không xóa runs/data.
- Hậu xác nhận authorized_keys deploy và 5 environment SSH secrets sẵn sàng.
- `ssh -p 22789 -i .tools/a6000_deploy_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=.tools/a6000_deploy_known_hosts thanhkhoi@113.171.83.34 'systemctl --user is-active gx-mlflow.service; curl -fsS http://127.0.0.1:5000/health; loginctl show-user thanhkhoi -p Linger; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader'`:
  kiểm health bằng đúng deploy key riêng, không fallback credential.
- Không dispatch deploy/experiment trước lệnh MERGE #1 của Hậu. Không PR nào đã merge.
