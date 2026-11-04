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

## SSH / GitHub verification after Hậu installed key and logged in

- `gh auth status`; `gh api repos/hauuto/guidelet-experiments --jq '{private,permissions}'`:
  tài khoản hauuto, private repo, admin=true; không lấy credential từ nguồn khác.
- `ssh -o BatchMode=yes -o ConnectTimeout=15 a6000 'hostname && nvidia-smi -L'`:
  megalab-HP-Z8-G4-Workstation; NVIDIA RTX A6000.
- `ssh a6000 'command -v git curl tar flock systemctl loginctl nvidia-smi; sudo -n true; systemctl --user is-active gx-mlflow.service; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader'`:
  đủ prerequisite, sudo cần mật khẩu, MLflow inactive; driver 580.178.04, total 49140 MiB, used 440 MiB.
- `ssh a6000 'loginctl show-user thanhkhoi -p Linger; systemctl --user show-environment; git ls-remote https://github.com/hauuto/guidelet-experiments.git HEAD </dev/null'`:
  Linger=no, user bus có /run/user/1001; private clone chưa có auth. Không đọc remote credential.
  Hậu báo đã chạy sudo enable-linger, sẽ kiểm lại. Bootstrap checkout sẽ nhận Git bundle,
  không copy token GitHub và không sửa source trên máy.
- `gh pr create --base main --head deploy-a6000 --body-file .tools/pr-deploy.md`: PR #1.
- `gh api repos/hauuto/guidelet-experiments/branches/main/protection`: ban đầu chưa bảo vệ.
- `gh api --method PUT repos/hauuto/guidelet-experiments/branches/main/protection --input .tools/main-protection.json`:
  bật required check cpu, strict=true, enforce_admins=true, cấm force-push/delete. Không merge.
- `gh pr checks 1`: cpu PASS, 19s, run 41911055781.
- Framework: `ruff check .`; `mypy --strict src tests/fakes.py tests/contracts.py`:
  success 22 files; `python -m pytest -q`: 31 passed in 3.54s (27 trường hợp cũ + 4 catalog).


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

## Final review validation and hosted SSH controls

- `gh secret list --env A6000`: chỉ đọc tên, xác nhận 5 A6000 SSH secrets và HF_TOKEN.
- `gh api .../environments/A6000`: ban đầu không giới hạn branch.
- `gh api --method PUT .../environments/A6000 --input .tools/environment-a6000.json`;
  `gh api --method POST .../deployment-branch-policies --input .tools/branch-main.json`:
  custom_branch_policies=true, chỉ branch main.
- `gh pr checks 1`: cpu PASS 21s, run 41913703852; `gh pr checks 2`: cpu PASS 21s,
  run 41914993713. Cả hai PR vẫn OPEN, base main và deploy-a6000 tương ứng.
- `git worktree add .tools/framework-review experiment-framework`; local merge deploy-a6000
  vào framework, rồi framework vào simulator: cập nhật ancestry, giữ SSH hosted workflows.
  Đây là tích hợp nhánh làm việc, không merge PR/main. `git merge-base --is-ancestor` xác nhận
  deploy-a6000 → experiment-framework → rl1-learner-simulator.
- `python .tools/local_objective_run.py`: run MLflow SQLite local ee11852a7b534872ad2f4bb88736efe5,
  source 9cf27fd, dirty=false, explicit tracking/hub publish=false. 3 seed, AUC .735232;
  objective lambda=.1 NONE .969136, heuristic .960497, random .780596, WHAT .590741.
  Không gọi HF/không chạy GPU hoặc experiment bằng SSH. Dữ liệu giả, không phải snapshot thật.
- `ruff check .`: pass; `mypy --strict src tests/fakes.py tests/contracts.py`: success 31 files;
  `python -m pytest -q`: 58 passed in 6.04s; `uv lock --check --offline`: 114 packages.
  Framework riêng: 34 tests pass in 3.54s, strict 22 files. Deploy riêng: 11 tests pass,
  strict 7 files. Lỗi Gymnasium type boundary đã sửa bằng generic/cast, không ignore_errors.
- `python .tools/review_audit.py`: giữ toàn bộ tên test cũ; SDK MLflow/HF chỉ import trong
  adapters; tests không còn monkeypatch/unittest.mock. `git check-ignore` xác nhận hai file
  private key/known_hosts ignored. Không in secret/private key/known_hosts vào log.
- Bước kế tiếp trong lần cập nhật này: push simulator mới, tạo PR base experiment-framework,
  rồi xóa đúng ba remote refs codex/v0-deploy, codex/v1-framework, codex/v2-rl1 theo yêu cầu.
  Kết quả sẽ ghi bên dưới sau khi lệnh thành công. Không tự merge PR.

## Publication completed / review checkpoint

- `git push -u origin rl1-learner-simulator`: thành công, thay thế toàn bộ lịch sử simulator cũ.
- `gh pr create --base experiment-framework --head rl1-learner-simulator --body-file .tools/pr-simulator.md`:
  https://github.com/hauuto/guidelet-experiments/pull/3. PR #1 và #2 đã cập nhật body có Rà design pattern.
- `git push origin --delete codex/v0-deploy codex/v1-framework codex/v2-rl1`: cả ba remote refs đã xóa.
- `git ls-remote --heads origin`: chỉ main, deploy-a6000, experiment-framework, rl1-learner-simulator;
  main vẫn 587a2f9 (đúng commit khởi tạo hai file). Không force-push hoặc xóa nhánh khác.
- `gh pr checks 3`: cpu PASS 53s, run 41915593687 (58 tests/strict CI). `gh pr view 1/2`:
  OPEN/CLEAN; #3 OPEN base experiment-framework. Không PR nào merge.
- `git status --short --branch`: sạch sau publication. Lần cập nhật log/report cuối này chỉ docs;
  sẽ push và chờ CI lại bằng `gh pr checks 3 --watch --interval 10`, không thêm code/model run.
- Smoke/deploy workflow production chỉ sau lệnh `MERGE #1` rõ ràng của Hậu; tiếp đó từng PR
  được review/MERGE theo thứ tự. HF thật và snapshot SHA vẫn chưa được tuyên bố đã có.
