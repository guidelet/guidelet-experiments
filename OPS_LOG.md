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


## Fix deployment bundle after PR #1 merged

- `git fetch origin --prune`; `gh pr list --state all`: main=e2f3ba7 chỉ có PR #1;
  PR #2 đã merge vào deploy-a6000, PR #3 vào experiment-framework (3203e6d).
  Các câu chờ merge #1 ở trên là lịch sử trước merge, không phải trạng thái hiện tại.
- `gh run list --workflow deploy.yml`: run 41976407693 failed trên main e2f3ba7.
- `git switch -c fix-deploy-bundle origin/main`: tạo nhánh sửa độc lập từ main.
- `rg 'bundle create|fetch-depth|bundle verify' .github scripts tests`: deploy.yml là workflow
  duy nhất tạo bundle. Thêm fetch-depth: 0 và git bundle verify ngay sau create/trước scp;
  không đổi SSH, secrets, GPU lock, checkout đích, detached run hoặc logic khác.
- `python -m pytest tests/test_bundle_transport.py -q`: 2 passed in 3.83s, Git thật:
  clone nông file:// depth 1 → bundle verify tại nguồn vẫn pass → fetch repo trống fail thiếu cha;
  clone đầy đủ → verify/fetch/cat-file parent/fsck pass. Test tự chạy trong CI pytest hiện có.
- `ruff check .`: pass; `mypy --strict src`: success 7 files; `python -m pytest -q`:
  13 passed in 6.68s; `uv lock --check --offline`: 110 packages, lock không thay đổi.
- Mở PR fix-deploy-bundle → main, chờ lệnh MERGE; không tự merge/dispatch.
  Sau merge: báo deploy push tự động và chạy lại workflow_dispatch theo yêu cầu.
  Chỉ sau đó mở experiment-framework → main (gồm #2/#3 đã review); nếu cần merge main vào
  experiment-framework để giải quyết xung đột, không force-push, không PR xếp chồng.
  Chỉ xóa ba remote nhánh tính năng sau khi cả hai PR vào main và deploy xanh.


## Framework + simulator PR into main (after bundle fix)

- `git fetch origin --prune`; `gh run list --workflow deploy.yml`:
  main a811895, deploy run 41977830246 SUCCESS. PR #4 đã được Hậu merge.
- `git -C .tools/framework-review merge --ff-only origin/experiment-framework`:
  cập nhật 3203e6d, gồm nội dung #2/#3 đã review (PR trước merge vào nhánh tính năng).
- `git -C .tools/framework-review merge --no-ff --no-commit origin/main`:
  chỉ xung đột OPS_LOG.md; giữ hai phần lịch sử. Source không xung đột,
  fetch-depth: 0 / bundle verify và regression tests từ main được giữ nguyên.
- PR mới sẽ base main; không force-push, không PR xếp chồng hoặc tự merge.
  Sau lệnh MERGE của Hậu và deploy xanh mới dispatch Run experiment A6000 với
  configs/codegen/smoke.yaml; kiểm MLflow A6000 + model artifact HF private và
  tracking.csv tại guidelet/experiment-runs; báo run_id và URL revision thật.
  Chỉ sau smoke thành công mới xóa remote deploy-a6000, experiment-framework,
  rl1-learner-simulator, fix-deploy-bundle; chưa xóa ở bước chuẩn bị PR.

- `uv sync --project .tools/framework-review --frozen`: venv riêng Python 3.12.3,
  cài 113 packages theo lock, resolved graph 114; không đổi dependency/uv.lock.
- Trong worktree framework: `ruff check .` PASS; `mypy --strict src tests/fakes.py
  tests/contracts.py` success 31 files; `python -m pytest -q` **60 passed in 18.26s**
  (58 framework/RL1 + 2 regression bundle); `uv lock --check --offline` resolved 114,
  exit 0. `bash -n bootstrap/a6000_setup.sh bootstrap/install_backup_timer.sh scripts/unit_run.sh`
  exit 0. Không model train/GPU/network HF trong tests.
- `git diff origin/main -- .github/workflows/deploy.yml tests/test_bundle_transport.py`:
  không khác main, giữ nguyên bản bundle full history đã deploy xanh.
- Chuẩn bị `gh pr create --base main --head experiment-framework`: mô tả ghi rõ gồm
  nội dung #2/#3 đã review, Rà design pattern, evidence và pending smoke thật.
  Chờ CI và lệnh MERGE; không merge PR hoặc chạy smoke trước approval.

## RL-1 snapshot upload — 2026-11-06 (Asia/Bangkok), blocked before upload

Branch: `rl1-snapshot-upload`, base `main` at `f2c1598`.
No changes to `/srv`, no access to `/srv/guidelet/app`, no GitHub credential copied to VPS.
HF token remains local in ignored `.tools/hf_token_vps`; this operation has not transmitted
it or created `~/.secrets/hf_token`. No upload, dataset revision or pinned config yet.

### Every SSH command and result

1. `ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'ls -la /srv/guidelet/snapshots/rl/v1/ /srv/guidelet/snapshots/rl/v1/*/ | head -50; cat /srv/guidelet/snapshots/rl/v1/manifest.json'`
   - First invocation inside sandbox: exit 1, `connect to host 103.116.52.193 port 53572: Permission denied`.
   - Same command with approved sandbox escalation: exit 0. Directory contains
     `events/part-00000.parquet` (100362732 bytes), `problems.parquet` (45540 bytes),
     `manifest.json` (162027 bytes). Full manifest was returned; tool display truncated it.
     The subsequent stdin script read and reported its relevant sections without truncation.
   - Snapshot version v1, source git SHA `800aa4a0178f115c7610a88a71fde9cdb5d4887a`,
     created `2026-10-14T09:17:22.950420+00:00`.
     Events SHA256 `98f6e3c87c60192698a3d414be77353df87d18f3a568b97e425c44703fd9a0d1`;
     problems SHA256 `842cfee675821c9382de95d0e3a80930a76711b7b706c177e9bd7a6351e5e5a2`
     (declared by manifest, not independently rehashed).
2. `ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'command -v python3 uv; python3 -c "import importlib.util; print({m: importlib.util.find_spec(m) is not None for m in [\"pyarrow\", \"pandas\", \"duckdb\"]})"'`
   - Exit 0: `/usr/bin/python3`; uv absent from PATH; pyarrow/pandas/duckdb all absent.
3. `ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'if test -x ~/.local/bin/uv; then ~/.local/bin/uv --version; else python3 -m pip --version; fi; test ! -e ~/gx-upload || ls -ld ~/gx-upload'`
   - Exit 0: pip 24.0, Python 3.12; no existing `~/gx-upload` reported.
4. `ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'python3 -m venv ~/gx-upload/inspect-env && ~/gx-upload/inspect-env/bin/python -m pip install pyarrow==23.0.1'`
   - Exit 0: installed pyarrow 23.0.1 in the separate inspection venv. Only home/cache
     preparation; application package/lockfile deployment has not started. Keep this directory.
5. `Get-Content -Raw .tools/inspect_rl1_snapshot.py | ssh -o BatchMode=yes -o ConnectTimeout=20 hau '~/gx-upload/inspect-env/bin/python -' | Tee-Object -FilePath .tools/rl1-inspection-result.txt`
   - Exit 0. Exact stdin Python (inspection only; never written on VPS):

```python
import json
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
root = Path('/srv/guidelet/snapshots/rl/v1')
m = json.loads((root / 'manifest.json').read_text())
print('manifest_keys', list(m))
print('manifest_metadata', json.dumps({k:v for k,v in m.items() if k not in {'sources','parameters','counts'}}, sort_keys=True))
print('parameters', json.dumps({k:v for k,v in m.get('parameters',{}).items() if not isinstance(v,list)}, sort_keys=True))
print('counts', json.dumps(m['counts'], sort_keys=True))
counts = Counter()
users = {}
for file in sorted((root / 'events').glob('part-*.parquet')):
    p = pq.ParquetFile(file)
    print('file', file.name, 'rows', p.metadata.num_rows, 'schema', str(p.schema_arrow))
    for batch in p.iter_batches(columns=['user_id','split']):
        for user, split in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
            counts[split] += 1
            users.setdefault(user,set()).add(split)
print('actual_split_counts', dict(counts))
print('users', len(users), 'users_in_multiple_splits', sum(len(v)>1 for v in users.values()))
p = pq.read_table(root / 'problems.parquet')
print('problems_rows', p.num_rows, 'schema', str(p.schema))
print('problem_null_counts', {c:p[c].null_count for c in p.column_names})
```

### Observed schema and reconciliation

Events: 1,800,511 rows in one part. Arrow schema:

```text
submission_id: string
user_id: string
problem_id: string
ts: timestamp[us, tz=UTC]
language: string
verdict: string
verdict_group: string
passed: int32
total: int32
cpu_ms: int32
mem_kb: int32
code_bytes: int32
code_hash: string
attempt_no: int64
is_first_ac: bool
solved_before: bool
dt_prev_same_problem_s: int64
dt_prev_any_s: int64
is_meaningful: bool
session_id: double
problem_level: string
split: string
```

Problems: 2,534 rows. Arrow schema and null counts:

| Column | Type | Null rows |
| --- | --- | ---: |
| problem_id | string | 0 |
| name | string | 56 |
| time_limit | string | 56 |
| memory_limit | string | 56 |
| rating | string | 2534 |
| user_count | int64 | 0 |
| submission_count | int64 | 0 |
| first_ac_rate | double | 9 |

| Split | Actual events | Manifest aggregate | Match |
| --- | ---: | ---: | --- |
| train | 1442545 | 1442545 | yes |
| val | 180896 | 180896 | yes |
| test | 177070 | 177070 | yes |
| Total | 1800511 | 1800511 | yes |

Manifest `counts.by_split_language_verdict_group` sums to those split totals;
`counts.events` and `reconciliation.snapshot` both equal 1800511.
28,846 distinct users; zero users in multiple splits. Existing split is retained:
manifest declares user buckets train 0–79, val 80–89, test 90–99, salt `guidelet-rl-v1`.

### Uploader/loader mismatch and decision required

- `gx.rl1.data.read_table` currently accepts a single .parquet/.csv file, not an events
  directory. Uploader default `attempts.parquet` is absent. Shared directory reading
  would be needed for uploader and loader (configured path `events`).
- `gx.rl1.upload.declared_rows` recognizes row_counts/tables/files, while this manifest
  uses counts/events, grouped split counts and outputs with SHA256/bytes. It has no
  explicit problems row count. A schema strategy must reconcile events/splits and
  validate output integrity rather than invent a declared problems count.
- Loader requires numeric finite `difficulty` for every problem. There is no difficulty
  column; `rating` is entirely null. Merely selecting `first_ac_rate` also fails because
  9 values are null, and its interpretation/transform is a scientific modeling decision.
  `problem_level` in events is a string, not an approved numeric difficulty definition.
- **Blocked:** Hậu must specify a complete difficulty source or approve a derivation
  (including direction/scale, handling missing values, and the data boundary used to
  estimate it). No rows were dropped or re-split; no difficulty values were guessed.
- After that decision: implement configurable mapping and part-directory support with
  real-schema small Parquet fixtures, strict typing and existing ports/adapters patterns;
  open code PR, wait for `MERGE`, deploy main by bundle, `uv sync --frozen`, upload and
  verify private HF revision, remove temporary VPS token, then PR the pinned config.

### Rà design pattern

This PR records the read-only inspection and blocker only; no application source changes.
Existing HF network calls remain in `HuggingFaceAdapter` behind the `Hub` port. Any follow-up
manifest strategies/configured mappings must preserve that boundary and strict typing.
No test run needed for this operations-log-only change. Local inspection script syntax
and split aggregates checked separately. No merge, deploy, experiment or HF request run.

## RL-1 difficulty decision implemented — 2026-11-06, PR #6 update

Hậu resolved the difficulty blocker in chat: estimate only from raw train events, unit
(user_id, problem_id), minimum attempt_no, fail_first iff verdict_group != AC; Beta(1,1)
prior from config, no-train prior mean 0.5 and difficulty_imputed=true. Earlier blocked
section remains historical evidence; the remaining gate is code review and `MERGE #6`.

### Implementation and Rà design pattern

- `DifficultyEstimator` Protocol, immutable `DifficultyResult`, pure
  `TrainFirstAttemptBeta` strategy and `DifficultyRegistry`, mirroring the policy registry.
  Alpha/beta are positive finite typed settings in `configs/rl1/upload.yaml`.
  Train selection precedes every aggregation; no use of rating/problem_level/first_ac_rate
  or val/test outcomes. Ambiguous minimum attempt numbers fail explicitly.
- problems staging output includes difficulty, difficulty_imputed, difficulty_n_pairs,
  difficulty_n_fail_first. Existing source difficulty is overwritten only in staging.
- Shared `read_table` supports sorted part-*.parquet directories, rejects empty or
  inconsistent partitions. Source-to-canonical column mappings live in YAML; mapped
  canonical tables are saved so the experiment loader needs no separate mapping logic.
- Source manifest strategies: legacy explicit table counts; actual v1 outputs verified
  by inventory/bytes/SHA256, events/reconciliation counts and exact grouped split counts.
  No fabricated problems row count: original file hash verifies it, observed count is
  recorded in the HF manifest. User split isolation is checked before any HF operation.
- Uploader stages selected inputs in a temporary directory and never writes source files.
  Original manifest is retained as snapshot_counts.json. Frozen HF manifest metadata
  contains formula/parameters/train-only provenance/imputed count/config/rows/users.
  Shared manifest generation and materialization hash and verify metadata with the files;
  legacy metadata-free manifests retain their existing format/hash.
- HF SDK remains solely in adapters behind the Hub port. The pipeline accepts the
  difficulty strategy by injection. No new dependencies or lockfile changes.
- Docs and snapshot config example now use events directory. Actual snapshot.yaml cannot
  be created until a real HF upload SHA is available; a follow-up PR will pin it.

### Validation

- `ruff check .`: PASS. Initial import/re-export/style findings corrected; no lint ignores.
- `mypy --strict src tests/fakes.py tests/contracts.py`: PASS, 33 source files. Initial
  annotations/pandas grouped-index typing corrected without skipping the new code.
- `python -m pytest tests/test_snapshot_upload.py tests/test_rl1.py tests/test_framework.py -q`:
  54 passed. Added 16 tests using generated Parquet with all actual VPS Arrow field types,
  two event parts and source v1 manifest structure; no real snapshot rows committed.
- Full `python -m pytest -q`: 74 passed, 2 pre-existing bundle tests blocked by sandbox
  git init (exit 128). Same two tests with sandbox escalation: 2 passed in 3.05s.
  All 76 cases therefore passed across those runs; no code change to bundle tests.
- After strengthening existing-column overwrite/source-manifest immutability assertions:
  `python -m pytest tests/test_snapshot_upload.py -q`: 16 passed in 2.19s.
- Tests cover minimum attempt across parts, pair rather than submission denominator,
  exclusion of all val/test outcomes (even changed/duplicated/shuffled), reproducibility,
  zero-train prior/imputation flag, configured prior, invalid prior, unknown strategy,
  ambiguous minima, original files/manifest unchanged, source hashes/bytes/inventory and
  grouped counts rejected before publication, configured column mapping saved for loader,
  round-trip HF materialization and tampered derivation metadata rejected.
- `uv lock --check --offline --python .venv/Scripts/python.exe` with
  UV_CACHE_DIR pointing to workspace `.tools/uv-cache`: PASS, resolved 114 packages.
  First invocation with default cache could not persist sandbox interpreter cache; stopped
  and used workspace cache instead. No lockfile modification.
- `python scripts/upload_rl_snapshot.py --help`: PASS (--source, --config).
- IDE build: success=true; IDE warns build messages have limited diagnostics. Python
  tests and strict mypy provide the substantive validation.
- `git diff --check`: PASS.

No SSH command was run during this implementation update. All prior SSH commands/results
are recorded above. No source has been sent to VPS, no HF request/upload made and no token
transferred. Keep ~/gx-upload inspection environment for the post-merge bundle deployment.
Wait for explicit `MERGE #6`, then deploy main by bundle and `uv sync --frozen`, run uploader
with staging outside /srv, verify private HF revision and counts, remove VPS token even on
failure, keep checkout, and open pinned configs/rl1/snapshot.yaml PR.

## RL-1 upload execution after explicit MERGE #6 — 2026-11-06 (Asia/Bangkok)

- Hậu authorized `MERGE #6`. Rechecked head 24f3212681fbcfaaaeb14ba8860fea20e7a547f2,
  hosted cpu SUCCESS (76 tests), base main; merged with matching-head squash.
- PR #6 MERGED; main SHA `bced6ea97e76437f4c7e3b8d6165dcaacbe0440d`.
- Local main fast-forwarded cleanly; new functional branch `rl1-snapshot-pin` for upload
  evidence and real pinned config. No automatic authorization inferred for merging this next PR.
- `git bundle create .tools/rl1-main.bundle main`; `git bundle verify .tools/rl1-main.bundle`:
  full-history bundle, verification successful. No GitHub credential sent to VPS.
- All following SSH commands/results are appended by the local ignored transport helper;
  secret input is never logged. Remote source only arrives as the reviewed main Git bundle.


### SSH: rl1-prepare.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
mkdir -p "$HOME/gx-upload/tmp"
printf '"'"'"'"'"'"'"'"'hostname='"'"'"'"'"'"'"'"'; hostname
printf '"'"'"'"'"'"'"'"'disk='"'"'"'"'"'"'"'"'; df -h "$HOME/gx-upload" | tail -1
if test -e "$HOME/gx-upload/repo"; then
  git -C "$HOME/gx-upload/repo" status --short
  test -z "$(git -C "$HOME/gx-upload/repo" status --porcelain)"
else
  git init "$HOME/gx-upload/repo"
fi
"$HOME/gx-upload/inspect-env/bin/python" -m pip install uv==0.13.7
"$HOME/gx-upload/inspect-env/bin/uv" --version
'"'"''
```

```text
hostname=ktoxz-education
disk=/dev/vda1        99G   61G   34G  65% /
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint:
hint: 	git config --global init.defaultBranch <name>
hint:
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint:
hint: 	git branch -m <name>
Initialized empty Git repository in /home/hau/gx-upload/repo/.git/
Collecting uv==0.13.7
  Downloading uv-0.13.7-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl.metadata (11 kB)
Downloading uv-0.13.7-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl (17.2 MB)

- Transfer: scp -o BatchMode=yes -o ConnectTimeout=20 .tools/rl1-main.bundle hau:gx-upload/main.bundle; exit code 0.
```
Local helper interruption: stdout encoding cp1252 could not render pip Unicode progress.
SSH output capture interrupted; remote install outcome not yet confirmed. No token was
involved. Fixed local transport stdout to UTF-8; checking uv before continuing. This was
a transport/logging failure, not an uploader attempt. No application source changed.


### SSH: rl1-confirm-uv.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
if test -x "$HOME/gx-upload/inspect-env/bin/uv"; then
  "$HOME/gx-upload/inspect-env/bin/uv" --version
else
  "$HOME/gx-upload/inspect-env/bin/python" -m pip install --progress-bar off uv==0.13.7
  "$HOME/gx-upload/inspect-env/bin/uv" --version
fi
'"'"''
```

```text
uv 0.13.7 (x86_64-unknown-linux-gnu)
```
Exit code: 0.


### SSH: rl1-deploy.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
cd "$HOME/gx-upload/repo"
test -z "$(git status --porcelain)"
git bundle verify "$HOME/gx-upload/main.bundle"
git fetch "$HOME/gx-upload/main.bundle" main
git checkout --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = bced6ea97e76437f4c7e3b8d6165dcaacbe0440d
printf '"'"'"'"'"'"'"'"'deployed_commit='"'"'"'"'"'"'"'"'; git rev-parse HEAD
"$HOME/gx-upload/inspect-env/bin/uv" sync --frozen
"$HOME/gx-upload/inspect-env/bin/uv" run --frozen python -c '"'"'"'"'"'"'"'"'import sys, pyarrow, pandas; print("python=" + sys.version.split()[0]); print("pyarrow=" + pyarrow.__version__); print("pandas=" + pandas.__version__)'"'"'"'"'"'"'"'"'
'"'"''
```

```text
The bundle contains this ref:
bced6ea97e76437f4c7e3b8d6165dcaacbe0440d refs/heads/main
The bundle records a complete history.
The bundle uses this hash algorithm: sha1
/home/hau/gx-upload/main.bundle is okay
From /home/hau/gx-upload/main.bundle
 * branch            main       -> FETCH_HEAD
HEAD is now at bced6ea feat: upload RL1 snapshot v1 with train-only Beta difficulty (#6)
deployed_commit=bced6ea97e76437f4c7e3b8d6165dcaacbe0440d
Using CPython 3.12.3 interpreter at: /usr/bin/python3.12
Creating virtual environment at: .venv
   Building guidelet-experiments @ file:///home/hau/gx-upload/repo
Downloading pyarrow (52.5MiB)
Downloading numpy (16.0MiB)
Downloading scipy (33.7MiB)
Downloading mlflow (12.0MiB)
Downloading pandas (11.5MiB)
Downloading ruff (10.1MiB)
Downloading matplotlib (9.4MiB)
Downloading scikit-learn (8.7MiB)
Downloading pillow (6.8MiB)
Downloading fonttools (5.2MiB)
Downloading sqlalchemy (4.5MiB)
Downloading aiohttp (1.8MiB)
Downloading pygments (1.2MiB)
Downloading pydantic-core (2.1MiB)
Downloading cryptography (4.5MiB)
Downloading hf-xet (4.1MiB)
Downloading mlflow-tracing (2.0MiB)
Downloading databricks-sdk (1.1MiB)
Downloading kiwisolver (1.4MiB)
Downloading mlflow-skinny (4.2MiB)
Downloading mypy (14.1MiB)
      Built guidelet-experiments @ file:///home/hau/gx-upload/repo
 Downloaded databricks-sdk
 Downloaded pygments
 Downloaded kiwisolver
 Downloaded aiohttp
 Downloaded mlflow-tracing
 Downloaded pydantic-core
 Downloaded hf-xet
 Downloaded mlflow-skinny
 Downloaded cryptography
 Downloaded sqlalchemy
 Downloaded fonttools
 Downloaded pillow
 Downloaded scikit-learn
 Downloaded matplotlib
 Downloaded ruff
 Downloaded pandas
 Downloaded mlflow
 Downloaded mypy
 Downloaded numpy
 Downloaded scipy
 Downloaded pyarrow
Prepared 110 packages in 1m 00s
Installed 110 packages in 654ms
 + aiohappyeyeballs==2.7.1
 + aiohttp==3.14.5
 + aiosignal==1.4.0
 + alembic==1.20.1
 + annotated-doc==0.0.5
 + annotated-types==0.8.0
 + anyio==4.16.0
 + attrs==26.1.0
 + blinker==1.9.0
 + cachetools==7.2.8
 + certifi==2026.10.23
 + cffi==2.1.1
 + charset-normalizer==3.5.2
 + click==8.5.0
 + cloudpickle==3.1.2
 + contourpy==1.4.0
 + cryptography==50.0.2
 + cycler==0.12.1
 + databricks-sdk==0.161.0
 + docker==7.2.0
 + farama-notifications==0.0.6
 + fastapi==0.162.0
 + filelock==4.2.9
 + flask==3.1.3
 + flask-cors==6.0.5
 + fonttools==4.68.0
 + frozenlist==1.8.0
 + fsspec==2026.9.0
 + gitdb==4.0.12
 + gitpython==3.2.1
 + google-auth==2.62.1
 + graphene==3.4.3
 + graphql-core==3.2.13
 + graphql-relay==3.2.0
 + guidelet-experiments==0.1.0 (from file:///home/hau/gx-upload/repo)
 + gunicorn==26.2.0
 + gymnasium==1.4.0
 + h11==0.16.0
 + hf-xet==1.8.0
 + httpcore==1.0.9
 + httpx==0.28.1
 + huey==3.5.4
 + huggingface-hub==1.33.0
 + idna==3.20
 + importlib-metadata==10.1.0
 + iniconfig==2.3.1
 + itsdangerous==2.2.0
 + jinja2==3.1.6
 + joblib==1.6.0
 + kiwisolver==1.5.1
 + librt==0.16.0
 + mako==1.4.3
 + markupsafe==3.0.4
 + matplotlib==3.11.2
 + mlflow==3.18.0
 + mlflow-skinny==3.18.0
 + mlflow-tracing==3.18.0
 + multidict==7.2.1
 + mypy==1.20.2
 + mypy-extensions==1.2.0
 + narwhals==2.28.0
 + numpy==2.5.4
 + opentelemetry-api==1.45.2
 + opentelemetry-proto==1.45.2
 + opentelemetry-sdk==1.45.2
 + opentelemetry-semantic-conventions==0.66b2
 + packaging==26.3
 + pandas==3.1.1
 + pandas-stubs==3.1.0.261029
 + pathspec==1.1.1
 + pillow==13.0.0
 + pluggy==1.7.0
 + prettytable==3.18.0
 + propcache==0.5.4
 + protobuf==7.36.2
 + pyarrow==26.0.1
 + pyasn1==0.6.5
 + pyasn1-modules==0.4.2
 + pycparser==3.12
 + pydantic==2.14.2
 + pydantic-core==2.50.2
 + pygments==2.21.0
 + pyparsing==3.3.3
 + pytest==9.2.0
 + python-dateutil==2.9.0.post0
 + python-dotenv==1.2.4
 + python-multipart==0.0.33
 + pyyaml==6.0.3
 + requests==2.34.2
 + ruff==0.17.3
 + scikit-learn==1.9.1
 + scipy==1.18.1
 + six==1.17.0
 + skops==0.16.0
 + smmap==5.0.3
 + sqlalchemy==2.1.8
 + sqlparse==0.6.1
 + starlette==1.10.0
 + threadpoolctl==3.7.0
 + tqdm==4.70.1
 + types-pyyaml==6.0.12.20261103
 + typing-extensions==4.16.0
 + typing-inspection==0.4.5
 + urllib3==2.8.0
 + uvicorn==0.54.0
 + wcwidth==0.9.4
 + werkzeug==3.1.9
 + xlsxwriter==3.3.1
 + yarl==1.25.1
 + zipp==4.1.2
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/home/hau/gx-upload/repo/.venv/lib/python3.12/site-packages/pyarrow/__init__.py", line 59, in <module>
    from pyarrow.lib import (BuildInfo, CppBuildInfo, RuntimeInfo, set_timezone_db_path,
  File "pyarrow/lib.pyx", line 25, in init pyarrow.lib
  File "/home/hau/gx-upload/repo/.venv/lib/python3.12/site-packages/numpy/__init__.py", line 109, in <module>
    from numpy.__config__ import show_config
  File "/home/hau/gx-upload/repo/.venv/lib/python3.12/site-packages/numpy/__config__.py", line 4, in <module>
    from numpy._core._multiarray_umath import (
  File "/home/hau/gx-upload/repo/.venv/lib/python3.12/site-packages/numpy/_core/__init__.py", line 24, in <module>
    from . import multiarray
  File "/home/hau/gx-upload/repo/.venv/lib/python3.12/site-packages/numpy/_core/multiarray.py", line 11, in <module>
    from . import _multiarray_umath, overrides
RuntimeError: NumPy was built with baseline optimizations:
(X86_V2) but your machine doesn't support:
(X86_V2).
```
Exit code: 1.


### SSH: rl1-cpu-preflight.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
printf '"'"'"'"'"'"'"'"'memory\n'"'"'"'"'"'"'"'"'; free -h
printf '"'"'"'"'"'"'"'"'cpu\n'"'"'"'"'"'"'"'"'; lscpu | head -25
printf '"'"'"'"'"'"'"'"'build_tools\n'"'"'"'"'"'"'"'"'; command -v cc c++ gcc g++ pkg-config ninja make || true
"$HOME/gx-upload/inspect-env/bin/uv" sync --help | grep -A 4 -E '"'"'"'"'"'"'"'"'no-binary-package|config-settings-package|reinstall-package'"'"'"'"'"'"'"'"'
'"'"''
```

```text
memory
               total        used        free      shared  buff/cache   available
Mem:           3.8Gi       1.5Gi       141Mi        51Mi       2.5Gi       2.3Gi
Swap:          2.0Gi       1.1Gi       889Mi
cpu
Architecture:                            x86_64
CPU op-mode(s):                          32-bit, 64-bit
Address sizes:                           46 bits physical, 48 bits virtual
Byte Order:                              Little Endian
CPU(s):                                  2
On-line CPU(s) list:                     0,1
Vendor ID:                               GenuineIntel
Model name:                              QEMU Virtual CPU version 2.5+
CPU family:                              6
Model:                                   13
Thread(s) per core:                      1
Core(s) per socket:                      1
Socket(s):                               2
Stepping:                                3
BogoMIPS:                                4399.99
Flags:                                   fpu de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pse36 clflush mmx fxsr sse sse2 syscall nx lm rep_good nopl xtopology cpuid tsc_known_freq pni cx16 x2apic hypervisor lahf_lm pti
Hypervisor vendor:                       KVM
Virtualization type:                     full
L1d cache:                               64 KiB (2 instances)
L1i cache:                               64 KiB (2 instances)
L2 cache:                                8 MiB (2 instances)
L3 cache:                                32 MiB (2 instances)
NUMA node(s):                            1
NUMA node0 CPU(s):                       0,1
Vulnerability Gather data sampling:      Not affected
build_tools
/usr/bin/cc
/usr/bin/c++
/usr/bin/gcc
/usr/bin/g++
/usr/bin/make
      --reinstall-package <REINSTALL_PACKAGE>
          Reinstall a specific package, regardless of whether it's already installed. Implies
          `--refresh-package`
      --link-mode <LINK_MODE>
          The method to use when installing packages from the global cache [env: UV_LINK_MODE=]
--
      --config-settings-package <CONFIG_SETTINGS_PACKAGE>
          Settings to pass to the PEP 517 build backend for a specific package, specified as
          `PACKAGE:KEY=VALUE` pairs
      --no-build-isolation
          Disable isolation when building source distributions [env: UV_NO_BUILD_ISOLATION=]
--
      --no-binary-package <NO_BINARY_PACKAGE>
          Don't install pre-built wheels for a specific package [env: `UV_NO_BINARY_PACKAGE`=]
      --require-build-hashes
          Require hashes for all build dependencies
      --no-require-build-hashes
```
Exit code: 0.

Environment compatibility finding: frozen install succeeded but NumPy 2.5.4 wheel import
failed because VPS QEMU CPU lacks X86_V2. No uploader attempt and no token transfer yet.
Preparation path: build the exact locked NumPy sdist with baseline/dispatch disabled,
no external BLAS requirement, one build job and nice +10; do not change package versions,
lockfile or application code. CPU build options follow NumPy official documentation:
https://numpy.org/doc/stable/reference/simd/build-options.html .


### SSH: rl1-build-numpy.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
cd "$HOME/gx-upload/repo"
export TMPDIR="$HOME/gx-upload/tmp"
export UV_CONCURRENT_BUILDS=1
export UV_CONCURRENT_INSTALLS=1
nice -n 10 "$HOME/gx-upload/inspect-env/bin/uv" sync --frozen --no-binary-package numpy --reinstall-package numpy --config-settings-package numpy:setup-args=-Dcpu-baseline=none --config-settings-package numpy:setup-args=-Dcpu-dispatch=none --config-settings-package numpy:setup-args=-Dallow-noblas=true --config-settings-package numpy:compile-args=-j1
"$HOME/gx-upload/repo/.venv/bin/python" -c '"'"'"'"'"'"'"'"'import numpy, pyarrow, pandas; print("numpy=" + numpy.__version__); print("pyarrow=" + pyarrow.__version__); print("pandas=" + pandas.__version__); print("numpy_smoke=" + str(numpy.array([1,2,3]).sum()))'"'"'"'"'"'"'"'"'
'"'"''
```

```text
   Building numpy==2.5.4
      Built numpy==2.5.4
Prepared 1 package in 17m 01s
Uninstalled 1 package in 55ms
Installed 1 package in 46ms
 ~ numpy==2.5.4
numpy=2.5.4
pyarrow=26.0.1
pandas=3.1.1
numpy_smoke=6
```
Exit code: 0.


### SSH: rl1-build-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF ~ /^(uv|ninja|cc1|cc1plus|c\+\+|gcc|g\+\+|ld)$/ {print}'"'"'"'"'"'"'"'"'
free -h
'"'"''
```

```text
    PID ELAPSED %CPU   RSS COMMAND
1529002     182  2.6 37808 uv
1529585     145  0.1  5312 ninja
1530571       3 97.6 91232 cc1
               total        used        free      shared  buff/cache   available
Mem:           3.8Gi       1.6Gi       346Mi        51Mi       2.2Gi       2.2Gi
Swap:          2.0Gi       1.1Gi       890Mi
```
Exit code: 0.


### SSH: rl1-build-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF ~ /^(uv|ninja|cc1|cc1plus|c\+\+|gcc|g\+\+|ld)$/ {print}'"'"'"'"'"'"'"'"'
free -h
'"'"''
```

```text
    PID ELAPSED %CPU   RSS COMMAND
1529002     364  1.3 37808 uv
1529585     328  0.0  5456 ninja
1531577       3 99.1 74800 cc1
               total        used        free      shared  buff/cache   available
Mem:           3.8Gi       1.6Gi       474Mi        51Mi       2.1Gi       2.2Gi
Swap:          2.0Gi       1.1Gi       890Mi
```
Exit code: 0.


### SSH: rl1-build-progress.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
for build_pid in $(pgrep -u "$(id -u)" -x ninja); do
  build_dir=$(readlink "/proc/$build_pid/cwd")
  case "$build_dir" in
    "$HOME"/.cache/uv/*|"$HOME"/gx-upload/tmp/*)
      printf '"'"'"'"'"'"'"'"'completed_build_entries='"'"'"'"'"'"'"'"'; wc -l < "$build_dir/.ninja_log"
      tail -3 "$build_dir/.ninja_log" | cut -f4
      ;;
  esac
done
'"'"''
```

```text
completed_build_entries=242
numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so.p/src_common_npy_cpu_features.c.o
numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so.p/src_common_npy_cpu_dispatch.c.o
numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so.p/src_common_npy_sort.c.o
```
Exit code: 0.


### SSH: rl1-build-progress.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
for build_pid in $(pgrep -u "$(id -u)" -x ninja); do
  build_dir=$(readlink "/proc/$build_pid/cwd")
  case "$build_dir" in
    "$HOME"/.cache/uv/*|"$HOME"/gx-upload/tmp/*)
      printf '"'"'"'"'"'"'"'"'completed_build_entries='"'"'"'"'"'"'"'"'; wc -l < "$build_dir/.ninja_log"
      tail -3 "$build_dir/.ninja_log" | cut -f4
      ;;
  esac
done
'"'"''
```

```text
completed_build_entries=262
numpy/_core/_simd.cpython-312-x86_64-linux-gnu.so.p/src__simd__simd.c.o
numpy/fft/_pocketfft_umath.cpython-312-x86_64-linux-gnu.so.p/_pocketfft_umath.cpp.o
numpy/linalg/lapack_lite.cpython-312-x86_64-linux-gnu.so.p/lapack_litemodule.c.o
```
Exit code: 0.


### SSH: rl1-build-progress.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
for build_pid in $(pgrep -u "$(id -u)" -x ninja); do
  build_dir=$(readlink "/proc/$build_pid/cwd")
  case "$build_dir" in
    "$HOME"/.cache/uv/*|"$HOME"/gx-upload/tmp/*)
      printf '"'"'"'"'"'"'"'"'completed_build_entries='"'"'"'"'"'"'"'"'; wc -l < "$build_dir/.ninja_log"
      tail -3 "$build_dir/.ninja_log" | cut -f4
      ;;
  esac
done
'"'"''
```

```text
completed_build_entries=266
numpy/linalg/lapack_lite.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_f2c.c.o
numpy/linalg/lapack_lite.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_f2c_c_lapack.c.o
numpy/linalg/lapack_lite.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_f2c_d_lapack.c.o
```
Exit code: 0.


### SSH: rl1-build-progress.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
for build_pid in $(pgrep -u "$(id -u)" -x ninja); do
  build_dir=$(readlink "/proc/$build_pid/cwd")
  case "$build_dir" in
    "$HOME"/.cache/uv/*|"$HOME"/gx-upload/tmp/*)
      printf '"'"'"'"'"'"'"'"'completed_build_entries='"'"'"'"'"'"'"'"'; wc -l < "$build_dir/.ninja_log"
      tail -3 "$build_dir/.ninja_log" | cut -f4
      ;;
  esac
done
'"'"''
```

```text
completed_build_entries=275
numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_python_xerbla.c.o
numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_f2c.c.o
numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_f2c_c_lapack.c.o
```
Exit code: 0.


### SSH: rl1-build-progress.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
for build_pid in $(pgrep -u "$(id -u)" -x ninja); do
  build_dir=$(readlink "/proc/$build_pid/cwd")
  case "$build_dir" in
    "$HOME"/.cache/uv/*|"$HOME"/gx-upload/tmp/*)
      printf '"'"'"'"'"'"'"'"'completed_build_entries='"'"'"'"'"'"'"'"'; wc -l < "$build_dir/.ninja_log"
      tail -3 "$build_dir/.ninja_log" | cut -f4
      ;;
  esac
done
'"'"''
```

```text
completed_build_entries=278
numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_f2c_d_lapack.c.o
numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_f2c_s_lapack.c.o
numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so.p/lapack_lite_f2c_z_lapack.c.o
```
Exit code: 0.


### SSH: rl1-build-progress.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
for build_pid in $(pgrep -u "$(id -u)" -x ninja); do
  build_dir=$(readlink "/proc/$build_pid/cwd")
  case "$build_dir" in
    "$HOME"/.cache/uv/*|"$HOME"/gx-upload/tmp/*)
      printf '"'"'"'"'"'"'"'"'completed_build_entries='"'"'"'"'"'"'"'"'; wc -l < "$build_dir/.ninja_log"
      printf "declared_ninja_rules="; grep -c "^build " "$build_dir/build.ninja"
      tail -3 "$build_dir/.ninja_log" | cut -f4
      ;;
  esac
done
'"'"''
```

```text
completed_build_entries=294
declared_ninja_rules=373
numpy/random/_sfc64.cpython-312-x86_64-linux-gnu.so.p/meson-generated__sfc64.pyx.c.o
numpy/random/_sfc64.cpython-312-x86_64-linux-gnu.so.p/src_sfc64_sfc64.c.o
numpy/random/bit_generator.cpython-312-x86_64-linux-gnu.so.p/meson-generated_bit_generator.pyx.c.o
```
Exit code: 0.


NumPy source build succeeded: exact locked 2.5.4, pyarrow 26.0.1, pandas 3.1.1;
NumPy numeric smoke sum=6. Build observation SSH records above ran read-only while the
single build was active and were appended here after its complete log to avoid interleaving.
Runtime commands use the synchronized venv Python directly, preserving the compatible
source-built artifact; package versions/uv.lock/application source remain unchanged.


### SSH: rl1-import-preflight.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
unset PYTHONOPTIMIZE PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
cd "$HOME/gx-upload/repo"
"$HOME/gx-upload/repo/.venv/bin/python" -c '"'"'"'"'"'"'"'"'import numpy, pandas, pyarrow; import gx.composition; from gx.rl1.upload import upload_snapshot; print("uploader_import_ok=true"); print("numpy=" + numpy.__version__); print("pandas=" + pandas.__version__); print("pyarrow=" + pyarrow.__version__)'"'"'"'"'"'"'"'"'
printf '"'"'"'"'"'"'"'"'token_file_absent='"'"'"'"'"'"'"'"'; if test ! -e "$HOME/.secrets/hf_token" && test ! -L "$HOME/.secrets/hf_token"; then echo true; else echo false; exit 1; fi
printf '"'"'"'"'"'"'"'"'checkout_clean='"'"'"'"'"'"'"'"'; test -z "$(git status --porcelain)"; echo true
'"'"''
```

```text
uploader_import_ok=true
numpy=2.5.4
pandas=3.1.1
pyarrow=26.0.1
token_file_absent=true
checkout_clean=true
```
Exit code: 0.


### SSH: rl1-upload-and-verify.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -euo pipefail
unset PYTHONOPTIMIZE PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
token_file="$HOME/.secrets/hf_token"
test ! -e "$token_file"
test ! -L "$token_file"
umask 077
mkdir -p "$HOME/.secrets"
cleanup() {
  upload_exit=$?
  trap - EXIT
  rm -f -- "$token_file"
  if test ! -e "$token_file" && test ! -L "$token_file"; then
    printf '"'"'"'"'"'"'"'"'token_deleted=true\n'"'"'"'"'"'"'"'"'
  else
    printf '"'"'"'"'"'"'"'"'token_deleted=false\n'"'"'"'"'"'"'"'"'
    exit 1
  fi
  exit "$upload_exit"
}
trap cleanup EXIT
trap '"'"'"'"'"'"'"'"'exit 130'"'"'"'"'"'"'"'"' INT
trap '"'"'"'"'"'"'"'"'exit 143'"'"'"'"'"'"'"'"' HUP TERM
cat > "$token_file"
chmod 600 "$token_file"
test -s "$token_file"
printf '"'"'"'"'"'"'"'"'token_mode='"'"'"'"'"'"'"'"'; stat -c '"'"'"'"'"'"'"'"'%a'"'"'"'"'"'"'"'"' "$token_file"
unset HF_TOKEN
export HF_TOKEN_PATH="$token_file"
export HF_HOME="$HOME/gx-upload/hf-home"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TMPDIR="$HOME/gx-upload/tmp"
cd "$HOME/gx-upload/repo"
test "$(git rev-parse HEAD)" = bced6ea97e76437f4c7e3b8d6165dcaacbe0440d
test -z "$(git status --porcelain)"
"$HOME/gx-upload/repo/.venv/bin/python" scripts/upload_rl_snapshot.py --source /srv/guidelet/snapshots/rl/v1/ --config configs/rl1/upload.yaml | tee "$HOME/gx-upload/upload-result.txt"
"$HOME/gx-upload/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_VERIFY_PY'"'"'"'"'"'"'"'"' | tee "$HOME/gx-upload/verification-result.txt"
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi

from gx.composition import default_hub
from gx.config import Dataset
from gx.data import materialize, sha256_file
from gx.hub import hf_token
from gx.rl1.data import read_table, validate

repo = '"'"'"'"'"'"'"'"'guidelet/rl1-snapshot-v1'"'"'"'"'"'"'"'"'
source = Path('"'"'"'"'"'"'"'"'/srv/guidelet/snapshots/rl/v1'"'"'"'"'"'"'"'"')
result = (Path.home() / '"'"'"'"'"'"'"'"'gx-upload/upload-result.txt'"'"'"'"'"'"'"'"').read_text()
revisions = re.findall(r'"'"'"'"'"'"'"'"'^revision=([0-9a-f]{40})$'"'"'"'"'"'"'"'"', result, flags=re.MULTILINE)
assert len(revisions) == 1, '"'"'"'"'"'"'"'"'Missing or ambiguous upload revision'"'"'"'"'"'"'"'"'
revision = revisions[0]
info = HfApi(token=hf_token()).repo_info(repo_id=repo, repo_type='"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"', revision=revision)
assert info.private is True and info.sha == revision, '"'"'"'"'"'"'"'"'Private/revision verification failed'"'"'"'"'"'"'"'"'
path, _ = materialize(Dataset(source='"'"'"'"'"'"'"'"'hf'"'"'"'"'"'"'"'"', repo=repo, revision=revision), default_hub())
manifest = json.loads((path / '"'"'"'"'"'"'"'"'manifest.json'"'"'"'"'"'"'"'"').read_text())
original = json.loads((source / '"'"'"'"'"'"'"'"'manifest.json'"'"'"'"'"'"'"'"').read_text())
assert json.loads((path / '"'"'"'"'"'"'"'"'snapshot_counts.json'"'"'"'"'"'"'"'"').read_text()) == original
for output in original['"'"'"'"'"'"'"'"'outputs'"'"'"'"'"'"'"'"']:
    assert sha256_file(source / output['"'"'"'"'"'"'"'"'path'"'"'"'"'"'"'"'"']) == output['"'"'"'"'"'"'"'"'sha256'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'Source changed'"'"'"'"'"'"'"'"'
    if output['"'"'"'"'"'"'"'"'path'"'"'"'"'"'"'"'"'].startswith('"'"'"'"'"'"'"'"'events/'"'"'"'"'"'"'"'"'):
        assert sha256_file(path / output['"'"'"'"'"'"'"'"'path'"'"'"'"'"'"'"'"']) == output['"'"'"'"'"'"'"'"'sha256'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'Events changed during upload'"'"'"'"'"'"'"'"'
events = read_table(path / '"'"'"'"'"'"'"'"'events'"'"'"'"'"'"'"'"')
problems = read_table(path / '"'"'"'"'"'"'"'"'problems.parquet'"'"'"'"'"'"'"'"')
validate(events, problems)
actual_counts = {str(k): int(v) for k, v in events.groupby('"'"'"'"'"'"'"'"'split'"'"'"'"'"'"'"'"').size().items()}
expected_counts = {}
for row in original['"'"'"'"'"'"'"'"'counts'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'by_split_language_verdict_group'"'"'"'"'"'"'"'"']:
    expected_counts[row['"'"'"'"'"'"'"'"'split'"'"'"'"'"'"'"'"']] = expected_counts.get(row['"'"'"'"'"'"'"'"'split'"'"'"'"'"'"'"'"'], 0) + row['"'"'"'"'"'"'"'"'rows'"'"'"'"'"'"'"'"']
assert actual_counts == expected_counts
metadata = manifest['"'"'"'"'"'"'"'"'metadata'"'"'"'"'"'"'"'"']
assert metadata['"'"'"'"'"'"'"'"'row_counts'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'by_split'"'"'"'"'"'"'"'"'] == actual_counts
assert metadata['"'"'"'"'"'"'"'"'row_counts'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'events'"'"'"'"'"'"'"'"'] == len(events) == original['"'"'"'"'"'"'"'"'counts'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'events'"'"'"'"'"'"'"'"']
assert metadata['"'"'"'"'"'"'"'"'row_counts'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'problems'"'"'"'"'"'"'"'"'] == len(problems)
users = int(events.user_id.nunique())
leakage = int((events.groupby('"'"'"'"'"'"'"'"'user_id'"'"'"'"'"'"'"'"').split.nunique() > 1).sum())
assert leakage == 0 and users == original['"'"'"'"'"'"'"'"'counts'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'users'"'"'"'"'"'"'"'"'] == metadata['"'"'"'"'"'"'"'"'users'"'"'"'"'"'"'"'"']
train = events.loc[events.split == '"'"'"'"'"'"'"'"'train'"'"'"'"'"'"'"'"', ['"'"'"'"'"'"'"'"'user_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'problem_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'attempt_no'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'verdict_group'"'"'"'"'"'"'"'"']].copy()
del events
# Independent audit using idxmin rather than estimator'"'"'"'"'"'"'"'"'s transform-min selection.
first = train.loc[train.groupby(['"'"'"'"'"'"'"'"'user_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'problem_id'"'"'"'"'"'"'"'"']).attempt_no.idxmin()].copy()
first['"'"'"'"'"'"'"'"'failure'"'"'"'"'"'"'"'"'] = first.verdict_group != '"'"'"'"'"'"'"'"'AC'"'"'"'"'"'"'"'"'
counts = first.groupby('"'"'"'"'"'"'"'"'problem_id'"'"'"'"'"'"'"'"').agg(n_pairs=('"'"'"'"'"'"'"'"'failure'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'size'"'"'"'"'"'"'"'"'), n_fail_first=('"'"'"'"'"'"'"'"'failure'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'sum'"'"'"'"'"'"'"'"'))
pairs = problems.problem_id.map(counts.n_pairs).fillna(0).astype('"'"'"'"'"'"'"'"'int64'"'"'"'"'"'"'"'"')
failures = problems.problem_id.map(counts.n_fail_first).fillna(0).astype('"'"'"'"'"'"'"'"'int64'"'"'"'"'"'"'"'"')
difficulty = metadata['"'"'"'"'"'"'"'"'difficulty'"'"'"'"'"'"'"'"']
assert difficulty['"'"'"'"'"'"'"'"'alpha'"'"'"'"'"'"'"'"'] == difficulty['"'"'"'"'"'"'"'"'beta'"'"'"'"'"'"'"'"'] == 1
assert difficulty['"'"'"'"'"'"'"'"'source_split'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'train'"'"'"'"'"'"'"'"'
assert difficulty['"'"'"'"'"'"'"'"'formula'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'(n_fail_first + alpha) / (n_pairs + alpha + beta)'"'"'"'"'"'"'"'"'
np.testing.assert_allclose(problems.difficulty, (failures + 1) / (pairs + 2), rtol=0, atol=0)
assert problems.difficulty_imputed.tolist() == (pairs == 0).tolist()
assert problems.difficulty_n_pairs.tolist() == pairs.tolist()
assert problems.difficulty_n_fail_first.tolist() == failures.tolist()
imputed = int((pairs == 0).sum())
assert difficulty['"'"'"'"'"'"'"'"'imputed_problems'"'"'"'"'"'"'"'"'] == imputed
assert difficulty['"'"'"'"'"'"'"'"'train_pairs'"'"'"'"'"'"'"'"'] == len(first)
print(json.dumps(dict(
    verified_revision=revision, dataset_url=f'"'"'"'"'"'"'"'"'https://huggingface.co/datasets/{repo}/tree/{revision}'"'"'"'"'"'"'"'"',
    repo_private=True, actual_split_rows=actual_counts, manifest_split_rows=expected_counts,
    users=users, users_in_multiple_splits=leakage, problems=len(problems),
    difficulty_imputed_problems=imputed, train_pairs=len(first),
    difficulty_min=float(problems.difficulty.min()), difficulty_max=float(problems.difficulty.max()),
    source_outputs_unchanged=True, frozen_manifest_verified=True,
    independent_difficulty_recomputation_verified=True,
), sort_keys=True))
RL1_VERIFY_PY
test ! -e "$HF_HOME/token"
'"'"''
```
Token stdin: supplied from ignored local file; content never logged.

```text
token_mode=600
{"difficulty": {"alpha": 1.0, "beta": 1.0, "fail_first": "first verdict_group != AC", "first_attempt": "minimum attempt_no; ambiguous minima rejected", "formula": "(n_fail_first + alpha) / (n_pairs + alpha + beta)", "imputed_problems": 21, "imputed_value": 0.5, "scale": "0-1; higher is harder", "source_split": "train", "strategy": "train-first-attempt-beta", "train_pairs": 634763, "unit": "(user_id, problem_id)"}, "row_counts": {"by_split": {"test": 177070, "train": 1442545, "val": 180896}, "events": 1800511, "problems": 2534}, "source_manifest": "snapshot_counts.json", "upload_config": {"attempt_columns": {}, "attempts_file": "events", "difficulty": {"alpha": 1.0, "beta": 1.0, "name": "train-first-attempt-beta"}, "problem_columns": {}, "problems_file": "problems.parquet"}, "users": 28846, "users_in_multiple_splits": 0}
revision=1d0ac361ed52887ed863234c00b390dc7a4dcd13
url=https://huggingface.co/datasets/guidelet/rl1-snapshot-v1/tree/1d0ac361ed52887ed863234c00b390dc7a4dcd13
{"actual_split_rows": {"test": 177070, "train": 1442545, "val": 180896}, "dataset_url": "https://huggingface.co/datasets/guidelet/rl1-snapshot-v1/tree/1d0ac361ed52887ed863234c00b390dc7a4dcd13", "difficulty_imputed_problems": 21, "difficulty_max": 0.9090909090909091, "difficulty_min": 0.004132231404958678, "frozen_manifest_verified": true, "independent_difficulty_recomputation_verified": true, "manifest_split_rows": {"test": 177070, "train": 1442545, "val": 180896}, "problems": 2534, "repo_private": true, "source_outputs_unchanged": true, "train_pairs": 634763, "users": 28846, "users_in_multiple_splits": 0, "verified_revision": "1d0ac361ed52887ed863234c00b390dc7a4dcd13"}
token_deleted=true
```
Exit code: 0.


### SSH: rl1-upload-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF ~ /^(python|python3|python3.12)$/ {print}'"'"'"'"'"'"'"'"'
free -h
if test -f "$HOME/gx-upload/upload-result.txt"; then
  printf '"'"'"'"'"'"'"'"'upload_stdout_bytes='"'"'"'"'"'"'"'"'; wc -c < "$HOME/gx-upload/upload-result.txt"
  tail -3 "$HOME/gx-upload/upload-result.txt"
fi
'"'"''
```

```text
    PID ELAPSED %CPU   RSS COMMAND
1535636     110 30.5 782404 python
               total        used        free      shared  buff/cache   available
Mem:           3.8Gi       2.2Gi       491Mi        51Mi       1.4Gi       1.6Gi
Swap:          2.0Gi       1.1Gi       890Mi
upload_stdout_bytes=0
```
Exit code: 0.



### SSH: rl1-cleanup-check.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 hau 'bash -c '"'"'set -eu
printf '"'"'"'"'"'"'"'"'token_absent='"'"'"'"'"'"'"'"'; test ! -e "$HOME/.secrets/hf_token" && test ! -L "$HOME/.secrets/hf_token"; echo true
printf '"'"'"'"'"'"'"'"'hf_cached_token_absent='"'"'"'"'"'"'"'"'; test ! -e "$HOME/gx-upload/hf-home/token"; echo true
printf '"'"'"'"'"'"'"'"'checkout_retained='"'"'"'"'"'"'"'"'; test -d "$HOME/gx-upload/repo/.git"; echo true
printf '"'"'"'"'"'"'"'"'checkout_commit='"'"'"'"'"'"'"'"'; git -C "$HOME/gx-upload/repo" rev-parse HEAD
printf '"'"'"'"'"'"'"'"'checkout_clean='"'"'"'"'"'"'"'"'; test -z "$(git -C "$HOME/gx-upload/repo" status --porcelain)"; echo true
printf '"'"'"'"'"'"'"'"'no_git_remote_credentials='"'"'"'"'"'"'"'"'; test -z "$(git -C "$HOME/gx-upload/repo" remote)"; echo true
'"'"''
```

```text
token_absent=true
hf_cached_token_absent=true
checkout_retained=true
checkout_commit=bced6ea97e76437f4c7e3b8d6165dcaacbe0440d
checkout_clean=true
no_git_remote_credentials=true
```
Exit code: 0.

## RL-1 snapshot upload completed — pinned-config PR gate

### Verified result

- Main deployed to VPS: `bced6ea97e76437f4c7e3b8d6165dcaacbe0440d` (merged PR #6).
  Automatic A6000 deploy also SUCCESS:
  https://github.com/hauuto/guidelet-experiments/actions/runs/42081091848 .
- Uploader: one actual upload attempt, SUCCESS. HF dataset private=true, verified at
  revision `1d0ac361ed52887ed863234c00b390dc7a4dcd13`:
  https://huggingface.co/datasets/guidelet/rl1-snapshot-v1/tree/1d0ac361ed52887ed863234c00b390dc7a4dcd13 .
- Readback used HfApi repo_info at the exact revision and the production materialize/loader
  path. Frozen manifest (including metadata digest) verified after download.
- Actual vs original source manifest:

| Split | Actual uploaded/read-back rows | Manifest rows | Result |
| --- | ---: | ---: | --- |
| train | 1442545 | 1442545 | match |
| val | 180896 | 180896 | match |
| test | 177070 | 177070 | match |
| Total | 1800511 | 1800511 | match |

- 28,846 users, zero users in multiple splits; 2,534 problems.
- Difficulty: TrainFirstAttemptBeta, alpha=beta=1, raw train only, 634,763 user/problem
  first-attempt pairs. 21 problems imputed to 0.5 with true flag. Difficulty range
  0.004132231404958678 to 0.9090909090909091. Formula and parameters in HF manifest.
- Independent audit used groupby idxmin rather than the estimator's transform-min path;
  all difficulty values, pair/failure counts and imputation flags matched exactly.
- All original output hashes still equal source manifest. Uploaded event bytes equal the
  original event hash; derived problems live only in the uploaded staging copy. Source
  manifest equals uploaded snapshot_counts.json as JSON. No /srv writes or app access.
- Token permission was 600. EXIT trap printed token_deleted=true; a separate SSH check
  confirmed ~/.secrets/hf_token absent (also not a dangling symlink), HF cache token absent,
  ~/gx-upload/repo retained, correct commit, clean checkout and no Git remotes/credentials.
  Local ignored token file was retained; its contents are not part of this log or PR.

### Final PR / Rà design pattern

- Created configs/rl1/snapshot.yaml from the merged example with the verified immutable
  revision, events directory and the existing reviewed RL-1 baseline settings.
- Updated model documentation to distinguish the verified real dataset from historical
  synthetic model results. No training, experiment dispatch or model metrics produced.
- This final change is config/docs/operations evidence only; application ports/adapters,
  DifficultyEstimator strategies/registry and strict types remain exactly the merged code.
- Remaining human decision: review and `MERGE` the pinned-config PR. Do not auto-merge it
  based on MERGE #6, which authorized only the uploader implementation PR.

Final local validation: pinned config parsed by load_config with exact repo/revision/events
path; PASS. Secret-content scan against OPS_LOG: PASS (token value never printed).
Captured command-output trailing whitespace normalized for git diff --check: PASS.
IDE config build returned success=true with its usual limited diagnostics notice.
No new application tests for this config/docs-only PR; hosted CI will run existing suite.

## RL-1 real baseline execution after MERGE #7 — 2026-11-06 (Asia/Bangkok)

Hậu explicitly authorized MERGE #7 and the next real RL-1 workflow run, 4 policies × 3 seeds.
Main merge SHA: 404463f547239088f5c437fc07693668c46ddd9b.
Deploy workflow 42088646996 SUCCESS; dispatch run-experiment.yml on main with
config=configs/rl1/snapshot.yaml, allow_dirty=false → workflow 42088803168.
Source/config not edited on A6000; launch only through the reviewed workflow.

Reporting decisions fixed before results: objective main lambda=0.1; lambda 0/0.05/0.1/0.2
is sensitivity analysis only, never choose lambda by best outcome. ac_logit and
meaningful_rate are assumed simulator effects, not estimated hint effects from real data.
Report sensitivity_scales 0/0.5/1/2 and whether outcomes/rankings change; retain limitations
of conditional test personas, selection/censoring and Poisson assumptions.
Hậu will create the RL-1 tab when numbers are available; do not create/overwrite it early.


### SSH: rl1-real-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-6df9f6aa0e234c75b314d78e83693827.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
journalctl --user -u gx-6df9f6aa0e234c75b314d78e83693827.service -n 18 --no-pager
"$HOME/gx/repo/.venv/bin/python" -c '"'"'"'"'"'"'"'"'import json,urllib.request; d=json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id=6df9f6aa0e234c75b314d78e83693827"))["run"]; print(json.dumps({"run_id":d["info"]["run_id"],"status":d["info"]["status"],"metrics":d["data"].get("metrics",[]),"tags":d["data"].get("tags",[])},sort_keys=True))'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=274030
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
Thg 11 06 01:55:02 megalab-HP-Z8-G4-Workstation systemd[1161]: Starting /usr/bin/bash /home/thanhkhoi/gx/runs/.sources/6df9f6aa0e234c75b314d78e83693827/scripts/unit_run.sh configs/rl1/snapshot.yaml 6df9f6aa0e234c75b314d78e83693827...
Thg 11 06 01:55:02 megalab-HP-Z8-G4-Workstation systemd[1161]: Started /usr/bin/bash /home/thanhkhoi/gx/runs/.sources/6df9f6aa0e234c75b314d78e83693827/scripts/unit_run.sh configs/rl1/snapshot.yaml 6df9f6aa0e234c75b314d78e83693827.
Thg 11 06 01:55:15 megalab-HP-Z8-G4-Workstation bash[274111]: [372B blob data]
{"metrics": [], "run_id": "6df9f6aa0e234c75b314d78e83693827", "status": "RUNNING", "tags": [{"key": "module", "value": "rl1"}, {"key": "config", "value": "configs/rl1/snapshot.yaml"}, {"key": "dirty", "value": "false"}, {"key": "mlflow.runName", "value": "gregarious-crow-392"}, {"key": "gx_run_id", "value": "20261105_snapshot-baselines_37d1ce"}]}
```
Exit code: 0.


### SSH: rl1-real-compact-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-6df9f6aa0e234c75b314d78e83693827.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF ~ /^(gx-run|python|python3|python3.12)$/ {print}'"'"'"'"'"'"'"'"'
"$HOME/gx/repo/.venv/bin/python" -c '"'"'"'"'"'"'"'"'import json,urllib.request; r=json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id=6df9f6aa0e234c75b314d78e83693827"))["run"]; print(json.dumps({"run_id":r["info"]["run_id"],"status":r["info"]["status"],"metrics":r["data"].get("metrics",[])},sort_keys=True))'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=274030
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
    PID ELAPSED %CPU   RSS COMMAND
   2086   29481  0.1 25816 python
   2087   29481  0.0 232160 python
   2088   29481  0.0 14108 python
   2089   29481  0.2 255540 python
   2090   29481  0.2 254840 python
   2091   29481  0.2 255864 python
   2092   29481  0.2 255348 python
   2991   29478  0.1 232504 python
   2993   29478  0.1 232364 python
   2997   29478  0.1 232596 python
   3001   29478  0.1 232348 python
   3003   29478  0.1 232160 python
   3005   29478  0.1 232244 python
   3009   29478  0.1 232304 python
   3011   29478  0.1 237708 python
 274111     100 3077 2440344 gx-run
{"metrics": [], "run_id": "6df9f6aa0e234c75b314d78e83693827", "status": "RUNNING"}
```
Exit code: 0.


### SSH: rl1-real-compact-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-6df9f6aa0e234c75b314d78e83693827.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF ~ /^(gx-run|python|python3|python3.12)$/ {print}'"'"'"'"'"'"'"'"'
"$HOME/gx/repo/.venv/bin/python" -c '"'"'"'"'"'"'"'"'import json,urllib.request; r=json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id=6df9f6aa0e234c75b314d78e83693827"))["run"]; print(json.dumps({"run_id":r["info"]["run_id"],"status":r["info"]["status"],"metrics":r["data"].get("metrics",[])},sort_keys=True))'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=274030
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
    PID ELAPSED %CPU   RSS COMMAND
   2086   29573  0.1 25816 python
   2087   29573  0.0 232160 python
   2088   29573  0.0 14108 python
   2089   29573  0.2 255540 python
   2090   29573  0.2 254840 python
   2091   29573  0.2 255996 python
   2092   29573  0.2 255424 python
   2991   29570  0.1 232504 python
   2993   29570  0.1 232364 python
   2997   29570  0.1 232596 python
   3001   29570  0.1 232348 python
   3003   29570  0.1 232160 python
   3005   29570  0.1 232244 python
   3009   29570  0.1 232304 python
   3011   29570  0.1 237708 python
 274111     192 3021 2445504 gx-run
{"metrics": [], "run_id": "6df9f6aa0e234c75b314d78e83693827", "status": "FAILED"}
```
Exit code: 0.


### SSH: rl1-real-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-6df9f6aa0e234c75b314d78e83693827.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
journalctl --user -u gx-6df9f6aa0e234c75b314d78e83693827.service -n 18 --no-pager
"$HOME/gx/repo/.venv/bin/python" -c '"'"'"'"'"'"'"'"'import json,urllib.request; d=json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id=6df9f6aa0e234c75b314d78e83693827"))["run"]; print(json.dumps({"run_id":d["info"]["run_id"],"status":d["info"]["status"],"metrics":d["data"].get("metrics",[]),"tags":d["data"].get("tags",[])},sort_keys=True))'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=274030
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
Thg 11 06 01:55:02 megalab-HP-Z8-G4-Workstation systemd[1161]: Starting /usr/bin/bash /home/thanhkhoi/gx/runs/.sources/6df9f6aa0e234c75b314d78e83693827/scripts/unit_run.sh configs/rl1/snapshot.yaml 6df9f6aa0e234c75b314d78e83693827...
Thg 11 06 01:55:02 megalab-HP-Z8-G4-Workstation systemd[1161]: Started /usr/bin/bash /home/thanhkhoi/gx/runs/.sources/6df9f6aa0e234c75b314d78e83693827/scripts/unit_run.sh configs/rl1/snapshot.yaml 6df9f6aa0e234c75b314d78e83693827.
Thg 11 06 01:55:15 megalab-HP-Z8-G4-Workstation bash[274111]: [372B blob data]
{"metrics": [], "run_id": "6df9f6aa0e234c75b314d78e83693827", "status": "FAILED", "tags": [{"key": "module", "value": "rl1"}, {"key": "config", "value": "configs/rl1/snapshot.yaml"}, {"key": "dirty", "value": "false"}, {"key": "mlflow.runName", "value": "gregarious-crow-392"}, {"key": "gx_run_id", "value": "20261105_snapshot-baselines_37d1ce"}]}
```
Exit code: 0.


### SSH: rl1-real-failure.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_FAILURE_PY'"'"'"'"'"'"'"'"'
import json
from pathlib import Path
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1/20261105_snapshot-baselines_37d1ce'"'"'"'"'"'"'"'"'
print('"'"'"'"'"'"'"'"'run_directory_exists='"'"'"'"'"'"'"'"' + str(root.is_dir()))
for name in ['"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"']:
    path = root / name
    if path.exists():
        print(name + '"'"'"'"'"'"'"'"'='"'"'"'"'"'"'"'"' + path.read_text())
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
print(json.dumps({'"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'dataset_revision'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'mlflow_run_id'"'"'"'"'"'"'"'"']}))
RL1_FAILURE_PY
'"'"''
```

```text
run_directory_exists=True
failed.json={
  "type": "RuntimeError",
  "message": "Logistic learner fit failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"
}
tracking.json={
  "revision": "7dcdafef288e913fe4dbae102c0e0f5d40abdb52",
  "url": "https://huggingface.co/datasets/guidelet/experiment-runs/blob/7dcdafef288e913fe4dbae102c0e0f5d40abdb52/tracking.csv"
}
{"commit": "404463f547239088f5c437fc07693668c46ddd9b", "dataset_revision": "1d0ac361ed52887ed863234c00b390dc7a4dcd13", "objective_lambda": 0.1, "run_id": "6df9f6aa0e234c75b314d78e83693827"}
```
Exit code: 0.


### SSH: rl1-real-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-6df9f6aa0e234c75b314d78e83693827.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
journalctl --user -u gx-6df9f6aa0e234c75b314d78e83693827.service -n 18 --no-pager
"$HOME/gx/repo/.venv/bin/python" -c '"'"'"'"'"'"'"'"'import json,urllib.request; d=json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id=6df9f6aa0e234c75b314d78e83693827"))["run"]; print(json.dumps({"run_id":d["info"]["run_id"],"status":d["info"]["status"],"metrics":d["data"].get("metrics",[]),"tags":d["data"].get("tags",[])},sort_keys=True))'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=0
Result=exit-code
ExecMainStatus=1
ActiveState=failed
SubState=failed
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:   File "/home/thanhkhoi/gx/runs/.sources/6df9f6aa0e234c75b314d78e83693827/src/gx/run.py", line 83, in run
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:     metrics, artifact = self.work(config, dataset, directory, tracker)
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:   File "/home/thanhkhoi/gx/runs/.sources/6df9f6aa0e234c75b314d78e83693827/src/gx/rl1/experiment.py", line 166, in work
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:     return run_experiment(config, dataset, directory, tracker, storage=self.services.storage)
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:   File "/home/thanhkhoi/gx/runs/.sources/6df9f6aa0e234c75b314d78e83693827/src/gx/rl1/experiment.py", line 50, in run_experiment
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:     model = fit(train)
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:             ^^^^^^^^^^
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:   File "/home/thanhkhoi/gx/runs/.sources/6df9f6aa0e234c75b314d78e83693827/src/gx/rl1/model.py", line 80, in fit
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]:     raise RuntimeError(f"Logistic learner fit failed: {result.message}")
Thg 11 06 01:58:30 megalab-HP-Z8-G4-Workstation bash[274111]: RuntimeError: Logistic learner fit failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
Thg 11 06 01:58:32 megalab-HP-Z8-G4-Workstation bash[276030]: 🏃 View run gregarious-crow-392 at: http://127.0.0.1:5000/#/experiments/2/runs/6df9f6aa0e234c75b314d78e83693827
Thg 11 06 01:58:32 megalab-HP-Z8-G4-Workstation bash[276030]: 🧪 View experiment at: http://127.0.0.1:5000/#/experiments/2
Thg 11 06 01:58:32 megalab-HP-Z8-G4-Workstation systemd[1161]: gx-6df9f6aa0e234c75b314d78e83693827.service: Main process exited, code=exited, status=1/FAILURE
Thg 11 06 01:58:32 megalab-HP-Z8-G4-Workstation systemd[1161]: gx-6df9f6aa0e234c75b314d78e83693827.service: Failed with result 'exit-code'.
Thg 11 06 01:58:32 megalab-HP-Z8-G4-Workstation systemd[1161]: gx-6df9f6aa0e234c75b314d78e83693827.service: Consumed 1h 36min 58.295s CPU time.
{"metrics": [], "run_id": "6df9f6aa0e234c75b314d78e83693827", "status": "FAILED", "tags": [{"key": "module", "value": "rl1"}, {"key": "config", "value": "configs/rl1/snapshot.yaml"}, {"key": "dirty", "value": "false"}, {"key": "mlflow.runName", "value": "gregarious-crow-392"}, {"key": "gx_run_id", "value": "20261105_snapshot-baselines_37d1ce"}, {"key": "failure", "value": "Experiment failed"}]}
```
Exit code: 0.


### SSH: rl1-failed-tracking-verify.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_TRACKING_VERIFY'"'"'"'"'"'"'"'"'
import csv
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
repo = '"'"'"'"'"'"'"'"'guidelet/experiment-runs'"'"'"'"'"'"'"'"'
revision = '"'"'"'"'"'"'"'"'7dcdafef288e913fe4dbae102c0e0f5d40abdb52'"'"'"'"'"'"'"'"'
run_id = '"'"'"'"'"'"'"'"'6df9f6aa0e234c75b314d78e83693827'"'"'"'"'"'"'"'"'
token = (Path.home() / '"'"'"'"'"'"'"'"'.secrets/hf_token'"'"'"'"'"'"'"'"').read_text().strip()
assert HfApi(token=token).repo_info(repo, repo_type='"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"', revision=revision).private
path = hf_hub_download(repo, '"'"'"'"'"'"'"'"'tracking.csv'"'"'"'"'"'"'"'"', repo_type='"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"', revision=revision, token=token)
with open(path, encoding='"'"'"'"'"'"'"'"'utf-8'"'"'"'"'"'"'"'"', newline='"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"') as stream:
    matches = [r for r in csv.DictReader(stream) if r['"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"'] == run_id]
assert len(matches) == 1
row = matches[0]
assert row['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'FAILED'"'"'"'"'"'"'"'"' and row['"'"'"'"'"'"'"'"'module'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"'
assert row['"'"'"'"'"'"'"'"'git_commit'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'404463f547239088f5c437fc07693668c46ddd9b'"'"'"'"'"'"'"'"'
assert not row['"'"'"'"'"'"'"'"'hf_url'"'"'"'"'"'"'"'"'] and json.loads(row['"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"']) == {}
config = json.loads(row['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"'])
assert config['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
assert config['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == 0.1
print(json.dumps({'"'"'"'"'"'"'"'"'verified_failed_tracking_row'"'"'"'"'"'"'"'"':run_id, '"'"'"'"'"'"'"'"'matching_rows'"'"'"'"'"'"'"'"':len(matches), '"'"'"'"'"'"'"'"'private'"'"'"'"'"'"'"'"':True, '"'"'"'"'"'"'"'"'tracking_revision'"'"'"'"'"'"'"'"':revision, '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':{}, '"'"'"'"'"'"'"'"'model_published'"'"'"'"'"'"'"'"':False}))
RL1_TRACKING_VERIFY
'"'"''
```

```text
{"verified_failed_tracking_row": "6df9f6aa0e234c75b314d78e83693827", "matching_rows": 1, "private": true, "tracking_revision": "7dcdafef288e913fe4dbae102c0e0f5d40abdb52", "metrics": {}, "model_published": false}
```
Exit code: 0.

### Outcome and reviewed fix gate

- Workflow 42088803168 launch SUCCESS is not the experiment outcome. Detached unit
  gx-6df9f6aa0e234c75b314d78e83693827 ended FAILED, ExecMainStatus=1, MainPID=0;
  MLflow FAILED with empty metrics, failure before any policy/seed evaluation.
- failed.json: RuntimeError, `Logistic learner fit failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`.
  Main's logistic optimizer hard-codes maxiter=500. No convergence result was accepted.
- Readback independently verified exactly one private HF tracking row FAILED at
  7dcdafef288e913fe4dbae102c0e0f5d40abdb52, correct source SHA, pinned snapshot revision,
  lambda=0.1, empty metrics and no published model URL. No Sheet numbers fabricated.
- Actual experiment attempts in this turn: 1. No retry dispatched. Source changes below
  exist only on a local functional PR branch and await explicit MERGE.

Rà design pattern for fix:
- LearnerFitConfig is a frozen/strict Pydantic config DTO, passed from RL1 experiment to
  pure fit function. Default budget remains 500; real-snapshot YAML/example propose 2000
  via logistic_max_iterations. Loss, bounds, regularization, ftol, splits, lambda and hint
  assumptions remain unchanged. A larger budget is not a claim of real-data convergence.
- LearnerFitError carries typed diagnostic JSON; existing Storage/Tracking ports persist
  fit_diagnostics.json on failure before rethrowing, and successful model/artifacts retain
  logistic/Poisson diagnostics. Existing lifecycle still marks failure; no remote SDK added
  to model code and no source edited on A6000.
- docs/reports/rl1_real_baseline.md records the failure, fixed primary lambda decision,
  normative penalty interpretation, assumed simulator effects and future sensitivity plan.
  No policy or sensitivity result exists yet. Hậu will create the Sheet tab once numbers exist.

Validation:
- `ruff check .` PASS; `mypy --strict src tests/fakes.py tests/contracts.py` PASS (33 files).
- `pytest tests/test_rl1.py -q`: 29 passed; full `pytest -q` with permitted Git temp operations:
  83 passed in 11.18s. Seven added cases test actual optimizer budget exhaustion, recovery
  on the same generated data without changing fitted coefficients, diagnostic persistence
  before evaluation, and invalid config budgets. No monkeypatch or SDK imports added.
- Retry config validation PASS: exact dataset SHA, objective_lambda=0.1, proposed 2000 budget.
- IDE build success=true with limited diagnostics notice; substantive Python checks above.
- No new dependencies/uv.lock changes. `git diff --check` PASS before PR.
- Remaining gate: review/merge optimizer-budget PR, deploy green, then rerun through workflow;
  inspect convergence diagnostics before accepting 4×3 policy results and sensitivity.

## RL-1 retry after MERGE #8 — 2026-11-06 (Asia/Bangkok)

Hậu explicitly authorized MERGE #8. Verified required cpu check success on head
63658397e53afb60bd2e42f083429b189a423e2b, merged with matching-head squash.
Main merge SHA 70081cf4d1b44ccd895d5f287341f91cef5af6eb. GitHub responses initially
slow; read-only PR lookup confirmed MERGED before proceeding, no duplicate merge sent.
Deploy workflow 42094891772 SUCCESS at exact main SHA. Local main fast-forwarded cleanly.
Dispatched run-experiment.yml on main with config=configs/rl1/snapshot.yaml,
allow_dirty=false → workflow 42095116972. Working branch rl1-fit-retry-diagnostics.

Retry rules fixed before run: logistic budget 2000, ftol remains 1e-10, same loss,
regularization, bounds, train split, dataset revision, primary lambda=0.1 and simulator
assumptions. If 2000 does not converge, do not increase iterations again. Read diagnostics
and report evidence before any new optimization change; any ftol/scaling change requires
a separate code PR and MERGE. No scheduled wait for 14:00; proceed by run state.


### SSH: rl1-retry-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-a46442aa0d0844dba0cc9f6df38b46cb.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_RETRY_STATUS'"'"'"'"'"'"'"'"'
import json
import re
import urllib.request
from pathlib import Path

run_id = '"'"'"'"'"'"'"'"'a46442aa0d0844dba0cc9f6df38b46cb'"'"'"'"'"'"'"'"'
r = json.load(urllib.request.urlopen('"'"'"'"'"'"'"'"'http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id='"'"'"'"'"'"'"'"' + run_id))['"'"'"'"'"'"'"'"'run'"'"'"'"'"'"'"'"']
tags = {v['"'"'"'"'"'"'"'"'key'"'"'"'"'"'"'"'"']: v['"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"'] for v in r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'tags'"'"'"'"'"'"'"'"', [])}
name = tags.get('"'"'"'"'"'"'"'"'gx_run_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"')
assert re.fullmatch(r'"'"'"'"'"'"'"'"'[a-zA-Z0-9_-]+'"'"'"'"'"'"'"'"', name), '"'"'"'"'"'"'"'"'Missing/invalid run directory tag'"'"'"'"'"'"'"'"'
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1'"'"'"'"'"'"'"'"' / name
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
assert meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'70081cf4d1b44ccd895d5f287341f91cef5af6eb'"'"'"'"'"'"'"'"'
assert meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'] is False
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'learner_fit'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"'] == 2000
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == 0.1
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
print(json.dumps({'"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':run_id, '"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'info'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'run_directory'"'"'"'"'"'"'"'"':str(root),
                  '"'"'"'"'"'"'"'"'source_commit'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"':2000,
                  '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"',[])}, sort_keys=True))
for name in ['"'"'"'"'"'"'"'"'fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'artifact/fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"']:
    path = root / name
    if path.exists():
        print(name + '"'"'"'"'"'"'"'"'='"'"'"'"'"'"'"'"' + path.read_text())
RL1_RETRY_STATUS
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF == "gx-run" {print}'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=297559
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
{"dirty": false, "logistic_max_iterations": 2000, "metrics": [], "run_directory": "/home/thanhkhoi/gx/runs/rl1/20261105_snapshot-baselines_ffe21f", "run_id": "a46442aa0d0844dba0cc9f6df38b46cb", "source_commit": "70081cf4d1b44ccd895d5f287341f91cef5af6eb", "status": "RUNNING"}
    PID ELAPSED %CPU   RSS COMMAND
 297638     130 3353 2537068 gx-run
```
Exit code: 0.


### SSH: rl1-retry-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-a46442aa0d0844dba0cc9f6df38b46cb.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_RETRY_STATUS'"'"'"'"'"'"'"'"'
import json
import re
import urllib.request
from pathlib import Path

run_id = '"'"'"'"'"'"'"'"'a46442aa0d0844dba0cc9f6df38b46cb'"'"'"'"'"'"'"'"'
r = json.load(urllib.request.urlopen('"'"'"'"'"'"'"'"'http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id='"'"'"'"'"'"'"'"' + run_id))['"'"'"'"'"'"'"'"'run'"'"'"'"'"'"'"'"']
tags = {v['"'"'"'"'"'"'"'"'key'"'"'"'"'"'"'"'"']: v['"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"'] for v in r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'tags'"'"'"'"'"'"'"'"', [])}
name = tags.get('"'"'"'"'"'"'"'"'gx_run_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"')
assert re.fullmatch(r'"'"'"'"'"'"'"'"'[a-zA-Z0-9_-]+'"'"'"'"'"'"'"'"', name), '"'"'"'"'"'"'"'"'Missing/invalid run directory tag'"'"'"'"'"'"'"'"'
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1'"'"'"'"'"'"'"'"' / name
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
assert meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'70081cf4d1b44ccd895d5f287341f91cef5af6eb'"'"'"'"'"'"'"'"'
assert meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'] is False
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'learner_fit'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"'] == 2000
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == 0.1
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
print(json.dumps({'"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':run_id, '"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'info'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'run_directory'"'"'"'"'"'"'"'"':str(root),
                  '"'"'"'"'"'"'"'"'source_commit'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"':2000,
                  '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"',[])}, sort_keys=True))
for name in ['"'"'"'"'"'"'"'"'fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'artifact/fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"']:
    path = root / name
    if path.exists():
        print(name + '"'"'"'"'"'"'"'"'='"'"'"'"'"'"'"'"' + path.read_text())
RL1_RETRY_STATUS
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF == "gx-run" {print}'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=297559
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
{"dirty": false, "logistic_max_iterations": 2000, "metrics": [], "run_directory": "/home/thanhkhoi/gx/runs/rl1/20261105_snapshot-baselines_ffe21f", "run_id": "a46442aa0d0844dba0cc9f6df38b46cb", "source_commit": "70081cf4d1b44ccd895d5f287341f91cef5af6eb", "status": "RUNNING"}
    PID ELAPSED %CPU   RSS COMMAND
 297638     261 3600 2539988 gx-run
```
Exit code: 0.


### SSH: rl1-retry-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-a46442aa0d0844dba0cc9f6df38b46cb.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_RETRY_STATUS'"'"'"'"'"'"'"'"'
import json
import re
import urllib.request
from pathlib import Path

run_id = '"'"'"'"'"'"'"'"'a46442aa0d0844dba0cc9f6df38b46cb'"'"'"'"'"'"'"'"'
r = json.load(urllib.request.urlopen('"'"'"'"'"'"'"'"'http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id='"'"'"'"'"'"'"'"' + run_id))['"'"'"'"'"'"'"'"'run'"'"'"'"'"'"'"'"']
tags = {v['"'"'"'"'"'"'"'"'key'"'"'"'"'"'"'"'"']: v['"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"'] for v in r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'tags'"'"'"'"'"'"'"'"', [])}
name = tags.get('"'"'"'"'"'"'"'"'gx_run_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"')
assert re.fullmatch(r'"'"'"'"'"'"'"'"'[a-zA-Z0-9_-]+'"'"'"'"'"'"'"'"', name), '"'"'"'"'"'"'"'"'Missing/invalid run directory tag'"'"'"'"'"'"'"'"'
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1'"'"'"'"'"'"'"'"' / name
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
assert meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'70081cf4d1b44ccd895d5f287341f91cef5af6eb'"'"'"'"'"'"'"'"'
assert meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'] is False
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'learner_fit'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"'] == 2000
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == 0.1
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
print(json.dumps({'"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':run_id, '"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'info'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'run_directory'"'"'"'"'"'"'"'"':str(root),
                  '"'"'"'"'"'"'"'"'source_commit'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"':2000,
                  '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"',[])}, sort_keys=True))
for name in ['"'"'"'"'"'"'"'"'fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'artifact/fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"']:
    path = root / name
    if path.exists():
        print(name + '"'"'"'"'"'"'"'"'='"'"'"'"'"'"'"'"' + path.read_text())
RL1_RETRY_STATUS
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF == "gx-run" {print}'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=297559
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
{"dirty": false, "logistic_max_iterations": 2000, "metrics": [], "run_directory": "/home/thanhkhoi/gx/runs/rl1/20261105_snapshot-baselines_ffe21f", "run_id": "a46442aa0d0844dba0cc9f6df38b46cb", "source_commit": "70081cf4d1b44ccd895d5f287341f91cef5af6eb", "status": "RUNNING"}
    PID ELAPSED %CPU   RSS COMMAND
 297638     350 3621 2583676 gx-run
```
Exit code: 0.


### SSH: rl1-retry-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-a46442aa0d0844dba0cc9f6df38b46cb.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_RETRY_STATUS'"'"'"'"'"'"'"'"'
import json
import re
import urllib.request
from pathlib import Path

run_id = '"'"'"'"'"'"'"'"'a46442aa0d0844dba0cc9f6df38b46cb'"'"'"'"'"'"'"'"'
r = json.load(urllib.request.urlopen('"'"'"'"'"'"'"'"'http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id='"'"'"'"'"'"'"'"' + run_id))['"'"'"'"'"'"'"'"'run'"'"'"'"'"'"'"'"']
tags = {v['"'"'"'"'"'"'"'"'key'"'"'"'"'"'"'"'"']: v['"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"'] for v in r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'tags'"'"'"'"'"'"'"'"', [])}
name = tags.get('"'"'"'"'"'"'"'"'gx_run_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"')
assert re.fullmatch(r'"'"'"'"'"'"'"'"'[a-zA-Z0-9_-]+'"'"'"'"'"'"'"'"', name), '"'"'"'"'"'"'"'"'Missing/invalid run directory tag'"'"'"'"'"'"'"'"'
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1'"'"'"'"'"'"'"'"' / name
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
assert meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'70081cf4d1b44ccd895d5f287341f91cef5af6eb'"'"'"'"'"'"'"'"'
assert meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'] is False
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'learner_fit'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"'] == 2000
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == 0.1
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
print(json.dumps({'"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':run_id, '"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'info'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'run_directory'"'"'"'"'"'"'"'"':str(root),
                  '"'"'"'"'"'"'"'"'source_commit'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"':2000,
                  '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"',[])}, sort_keys=True))
for name in ['"'"'"'"'"'"'"'"'fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'artifact/fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"']:
    path = root / name
    if path.exists():
        print(name + '"'"'"'"'"'"'"'"'='"'"'"'"'"'"'"'"' + path.read_text())
RL1_RETRY_STATUS
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF == "gx-run" {print}'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=297559
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
{"dirty": false, "logistic_max_iterations": 2000, "metrics": [], "run_directory": "/home/thanhkhoi/gx/runs/rl1/20261105_snapshot-baselines_ffe21f", "run_id": "a46442aa0d0844dba0cc9f6df38b46cb", "source_commit": "70081cf4d1b44ccd895d5f287341f91cef5af6eb", "status": "RUNNING"}
    PID ELAPSED %CPU   RSS COMMAND
 297638     479 2673 2342092 gx-run
```
Exit code: 0.


### SSH: rl1-retry-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-a46442aa0d0844dba0cc9f6df38b46cb.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_RETRY_STATUS'"'"'"'"'"'"'"'"'
import json
import re
import urllib.request
from pathlib import Path

run_id = '"'"'"'"'"'"'"'"'a46442aa0d0844dba0cc9f6df38b46cb'"'"'"'"'"'"'"'"'
r = json.load(urllib.request.urlopen('"'"'"'"'"'"'"'"'http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id='"'"'"'"'"'"'"'"' + run_id))['"'"'"'"'"'"'"'"'run'"'"'"'"'"'"'"'"']
tags = {v['"'"'"'"'"'"'"'"'key'"'"'"'"'"'"'"'"']: v['"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"'] for v in r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'tags'"'"'"'"'"'"'"'"', [])}
name = tags.get('"'"'"'"'"'"'"'"'gx_run_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"')
assert re.fullmatch(r'"'"'"'"'"'"'"'"'[a-zA-Z0-9_-]+'"'"'"'"'"'"'"'"', name), '"'"'"'"'"'"'"'"'Missing/invalid run directory tag'"'"'"'"'"'"'"'"'
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1'"'"'"'"'"'"'"'"' / name
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
assert meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'70081cf4d1b44ccd895d5f287341f91cef5af6eb'"'"'"'"'"'"'"'"'
assert meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'] is False
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'learner_fit'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"'] == 2000
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == 0.1
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
print(json.dumps({'"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':run_id, '"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'info'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'run_directory'"'"'"'"'"'"'"'"':str(root),
                  '"'"'"'"'"'"'"'"'source_commit'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"':2000,
                  '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"',[])}, sort_keys=True))
for name in ['"'"'"'"'"'"'"'"'fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'artifact/fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"']:
    path = root / name
    if path.exists():
        print(name + '"'"'"'"'"'"'"'"'='"'"'"'"'"'"'"'"' + path.read_text())
RL1_RETRY_STATUS
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF == "gx-run" {print}'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=297559
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
{"dirty": false, "logistic_max_iterations": 2000, "metrics": [], "run_directory": "/home/thanhkhoi/gx/runs/rl1/20261105_snapshot-baselines_ffe21f", "run_id": "a46442aa0d0844dba0cc9f6df38b46cb", "source_commit": "70081cf4d1b44ccd895d5f287341f91cef5af6eb", "status": "RUNNING"}
    PID ELAPSED %CPU   RSS COMMAND
 297638     583 2214 2367168 gx-run
```
Exit code: 0.


### SSH: rl1-retry-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-a46442aa0d0844dba0cc9f6df38b46cb.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_RETRY_STATUS'"'"'"'"'"'"'"'"'
import json
import re
import urllib.request
from pathlib import Path

run_id = '"'"'"'"'"'"'"'"'a46442aa0d0844dba0cc9f6df38b46cb'"'"'"'"'"'"'"'"'
r = json.load(urllib.request.urlopen('"'"'"'"'"'"'"'"'http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id='"'"'"'"'"'"'"'"' + run_id))['"'"'"'"'"'"'"'"'run'"'"'"'"'"'"'"'"']
tags = {v['"'"'"'"'"'"'"'"'key'"'"'"'"'"'"'"'"']: v['"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"'] for v in r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'tags'"'"'"'"'"'"'"'"', [])}
name = tags.get('"'"'"'"'"'"'"'"'gx_run_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"')
assert re.fullmatch(r'"'"'"'"'"'"'"'"'[a-zA-Z0-9_-]+'"'"'"'"'"'"'"'"', name), '"'"'"'"'"'"'"'"'Missing/invalid run directory tag'"'"'"'"'"'"'"'"'
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1'"'"'"'"'"'"'"'"' / name
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
assert meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'70081cf4d1b44ccd895d5f287341f91cef5af6eb'"'"'"'"'"'"'"'"'
assert meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'] is False
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'learner_fit'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"'] == 2000
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == 0.1
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
print(json.dumps({'"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':run_id, '"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'info'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'run_directory'"'"'"'"'"'"'"'"':str(root),
                  '"'"'"'"'"'"'"'"'source_commit'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"':2000,
                  '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"',[])}, sort_keys=True))
for name in ['"'"'"'"'"'"'"'"'fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'artifact/fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"']:
    path = root / name
    if path.exists():
        print(name + '"'"'"'"'"'"'"'"'='"'"'"'"'"'"'"'"' + path.read_text())
RL1_RETRY_STATUS
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF == "gx-run" {print}'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=297559
Result=success
ExecMainStatus=0
ActiveState=active
SubState=running
{"dirty": false, "logistic_max_iterations": 2000, "metrics": [], "run_directory": "/home/thanhkhoi/gx/runs/rl1/20261105_snapshot-baselines_ffe21f", "run_id": "a46442aa0d0844dba0cc9f6df38b46cb", "source_commit": "70081cf4d1b44ccd895d5f287341f91cef5af6eb", "status": "RUNNING"}
    PID ELAPSED %CPU   RSS COMMAND
 297638     673 1931 2390500 gx-run
```
Exit code: 0.


### SSH: rl1-retry-status.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user show gx-a46442aa0d0844dba0cc9f6df38b46cb.service -p ActiveState -p SubState -p Result -p MainPID -p ExecMainStatus
"$HOME/gx/repo/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_RETRY_STATUS'"'"'"'"'"'"'"'"'
import json
import re
import urllib.request
from pathlib import Path

run_id = '"'"'"'"'"'"'"'"'a46442aa0d0844dba0cc9f6df38b46cb'"'"'"'"'"'"'"'"'
r = json.load(urllib.request.urlopen('"'"'"'"'"'"'"'"'http://127.0.0.1:5000/api/2.0/mlflow/runs/get?run_id='"'"'"'"'"'"'"'"' + run_id))['"'"'"'"'"'"'"'"'run'"'"'"'"'"'"'"'"']
tags = {v['"'"'"'"'"'"'"'"'key'"'"'"'"'"'"'"'"']: v['"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"'] for v in r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'tags'"'"'"'"'"'"'"'"', [])}
name = tags.get('"'"'"'"'"'"'"'"'gx_run_id'"'"'"'"'"'"'"'"', '"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"')
assert re.fullmatch(r'"'"'"'"'"'"'"'"'[a-zA-Z0-9_-]+'"'"'"'"'"'"'"'"', name), '"'"'"'"'"'"'"'"'Missing/invalid run directory tag'"'"'"'"'"'"'"'"'
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1'"'"'"'"'"'"'"'"' / name
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
assert meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'70081cf4d1b44ccd895d5f287341f91cef5af6eb'"'"'"'"'"'"'"'"'
assert meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'] is False
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'learner_fit'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"'] == 2000
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == 0.1
assert meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
print(json.dumps({'"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':run_id, '"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'info'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'run_directory'"'"'"'"'"'"'"'"':str(root),
                  '"'"'"'"'"'"'"'"'source_commit'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"':meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'], '"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"':2000,
                  '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':r['"'"'"'"'"'"'"'"'data'"'"'"'"'"'"'"'"'].get('"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"',[])}, sort_keys=True))
for name in ['"'"'"'"'"'"'"'"'fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'artifact/fit_diagnostics.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"']:
    path = root / name
    if path.exists():
        print(name + '"'"'"'"'"'"'"'"'='"'"'"'"'"'"'"'"' + path.read_text())
RL1_RETRY_STATUS
ps -u "$(id -u)" -o pid,etimes,pcpu,rss,comm | awk '"'"'"'"'"'"'"'"'NR == 1 || $NF == "gx-run" {print}'"'"'"'"'"'"'"'"'
'"'"''
```

```text
MainPID=0
Result=success
ExecMainStatus=0
ActiveState=active
SubState=exited
{"dirty": false, "logistic_max_iterations": 2000, "metrics": [{"key": "val_log_likelihood", "step": 0, "timestamp": 1793907949688, "value": -0.6602820738222327}, {"key": "val_rows", "step": 0, "timestamp": 1793907949718, "value": 150402.0}, {"key": "val_auc", "step": 0, "timestamp": 1793907949789, "value": 0.6756155336541028}, {"key": "train_rows", "step": 0, "timestamp": 1793907949858, "value": 1187326.0}, {"key": "test_personas", "step": 0, "timestamp": 1793907949925, "value": 2888.0}, {"key": "train_dropout_observed", "step": 0, "timestamp": 1793907949994, "value": 0.03413242422762508}, {"key": "sensitivity_ranking_changed", "step": 0, "timestamp": 1793907950062, "value": 1.0}, {"key": "NONE.ac_rate.mean", "step": 0, "timestamp": 1793907950131, "value": 0.9230917205293937}, {"key": "NONE.ac_rate.std", "step": 0, "timestamp": 1793907950201, "value": 0.0010724345848542448}, {"key": "NONE.dropout_rate.mean", "step": 0, "timestamp": 1793907950269, "value": 0.07690827947060634}, {"key": "NONE.dropout_rate.std", "step": 0, "timestamp": 1793907950337, "value": 0.0010724345848542925}, {"key": "NONE.mean_hint.mean", "step": 0, "timestamp": 1793907950404, "value": 0.0}, {"key": "NONE.mean_hint.std", "step": 0, "timestamp": 1793907950474, "value": 0.0}, {"key": "NONE.meaningful_to_ac.mean", "step": 0, "timestamp": 1793907950542, "value": 0.978863153411255}, {"key": "NONE.meaningful_to_ac.std", "step": 0, "timestamp": 1793907950612, "value": 0.010107265300159108}, {"key": "NONE.objective.mean", "step": 0, "timestamp": 1793907950681, "value": 0.9230917205293937}, {"key": "NONE.objective.std", "step": 0, "timestamp": 1793907950750, "value": 0.0010724345848542448}, {"key": "random.ac_rate.mean", "step": 0, "timestamp": 1793907950820, "value": 0.9491959064327485}, {"key": "random.ac_rate.std", "step": 0, "timestamp": 1793907950888, "value": 0.0010832493248153826}, {"key": "random.dropout_rate.mean", "step": 0, "timestamp": 1793907950956, "value": 0.05080409356725146}, {"key": "random.dropout_rate.std", "step": 0, "timestamp": 1793907951026, "value": 0.0010832493248154117}, {"key": "random.mean_hint.mean", "step": 0, "timestamp": 1793907951093, "value": 1.9996686542055697}, {"key": "random.mean_hint.std", "step": 0, "timestamp": 1793907951163, "value": 0.007268397680668096}, {"key": "random.meaningful_to_ac.mean", "step": 0, "timestamp": 1793907951233, "value": 0.7771280777510589}, {"key": "random.meaningful_to_ac.std", "step": 0, "timestamp": 1793907951301, "value": 0.008209391305064762}, {"key": "random.objective.mean", "step": 0, "timestamp": 1793907951371, "value": 0.7492290410121916}, {"key": "random.objective.std", "step": 0, "timestamp": 1793907951439, "value": 0.0016716068546143775}, {"key": "heuristic.ac_rate.mean", "step": 0, "timestamp": 1793907951507, "value": 0.9365958756540474}, {"key": "heuristic.ac_rate.std", "step": 0, "timestamp": 1793907951576, "value": 0.0005664216629861313}, {"key": "heuristic.dropout_rate.mean", "step": 0, "timestamp": 1793907951643, "value": 0.06340412434595259}, {"key": "heuristic.dropout_rate.std", "step": 0, "timestamp": 1793907951712, "value": 0.0005664216629861313}, {"key": "heuristic.mean_hint.mean", "step": 0, "timestamp": 1793907951780, "value": 0.1763930402513666}, {"key": "heuristic.mean_hint.std", "step": 0, "timestamp": 1793907951849, "value": 0.004264437261915091}, {"key": "heuristic.meaningful_to_ac.mean", "step": 0, "timestamp": 1793907951918, "value": 1.031299009115978}, {"key": "heuristic.meaningful_to_ac.std", "step": 0, "timestamp": 1793907951986, "value": 0.010417709740397442}, {"key": "heuristic.objective.mean", "step": 0, "timestamp": 1793907952055, "value": 0.9189565716289106}, {"key": "heuristic.objective.std", "step": 0, "timestamp": 1793907952124, "value": 0.000542590371062914}, {"key": "WHAT.ac_rate.mean", "step": 0, "timestamp": 1793907952192, "value": 0.9669898430286242}, {"key": "WHAT.ac_rate.std", "step": 0, "timestamp": 1793907952259, "value": 0.0010062093590814144}, {"key": "WHAT.dropout_rate.mean", "step": 0, "timestamp": 1793907952334, "value": 0.033010156971375805}, {"key": "WHAT.dropout_rate.std", "step": 0, "timestamp": 1793907952394, "value": 0.001006209359081412}, {"key": "WHAT.mean_hint.mean", "step": 0, "timestamp": 1793907952454, "value": 4.0}, {"key": "WHAT.mean_hint.std", "step": 0, "timestamp": 1793907952513, "value": 0.0}, {"key": "WHAT.meaningful_to_ac.mean", "step": 0, "timestamp": 1793907952572, "value": 0.5546645678450843}, {"key": "WHAT.meaningful_to_ac.std", "step": 0, "timestamp": 1793907952629, "value": 0.003484371461234367}, {"key": "WHAT.objective.mean", "step": 0, "timestamp": 1793907952690, "value": 0.5669898430286242}, {"key": "WHAT.objective.std", "step": 0, "timestamp": 1793907952750, "value": 0.0010062093590814144}], "run_directory": "/home/thanhkhoi/gx/runs/rl1/20261105_snapshot-baselines_ffe21f", "run_id": "a46442aa0d0844dba0cc9f6df38b46cb", "source_commit": "70081cf4d1b44ccd895d5f287341f91cef5af6eb", "status": "FINISHED"}
artifact/fit_diagnostics.json={
  "logistic": {
    "success": true,
    "message": "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
    "iterations": 1067,
    "function_evaluations": 1185,
    "loss": 628358.7629489363,
    "raw_gradient_inf": 51561.06164774439,
    "max_iterations": 2000,
    "ftol": 1e-10
  },
  "poisson": {
    "success": true,
    "message": "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
    "iterations": 7,
    "function_evaluations": 9,
    "loss": 617943.2668757827,
    "raw_gradient_inf": 9.130710759563954e-05
  }
}
finished.json={
  "status": "FINISHED"
}
tracking.json={
  "revision": "958a7f8d93db9104ae9e0c49c84e40456c5ea6a6",
  "url": "https://huggingface.co/datasets/guidelet/experiment-runs/blob/958a7f8d93db9104ae9e0c49c84e40456c5ea6a6/tracking.csv"
}
    PID ELAPSED %CPU   RSS COMMAND
```
Exit code: 0.


### SSH: rl1-retry-success-verify.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
unset HF_TOKEN PYTHONOPTIMIZE
export HF_HOME="$HOME/gx/data/huggingface"
export HF_TOKEN_PATH="$HOME/.secrets/hf_token"
"$HOME/gx/runs/.sources/a46442aa0d0844dba0cc9f6df38b46cb/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_SUCCESS_VERIFY'"'"'"'"'"'"'"'"'
import csv
import json
import math
import re
from itertools import product
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from mlflow import MlflowClient
from gx.data import sha256_file

run_id = '"'"'"'"'"'"'"'"'a46442aa0d0844dba0cc9f6df38b46cb'"'"'"'"'"'"'"'"'
commit = '"'"'"'"'"'"'"'"'70081cf4d1b44ccd895d5f287341f91cef5af6eb'"'"'"'"'"'"'"'"'
root = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1/20261105_snapshot-baselines_ffe21f'"'"'"'"'"'"'"'"'
artifact = root / '"'"'"'"'"'"'"'"'artifact'"'"'"'"'"'"'"'"'
client = MlflowClient(tracking_uri='"'"'"'"'"'"'"'"'http://127.0.0.1:5000'"'"'"'"'"'"'"'"')
run = client.get_run(run_id)
assert run.info.status == '"'"'"'"'"'"'"'"'FINISHED'"'"'"'"'"'"'"'"'
assert (root / '"'"'"'"'"'"'"'"'finished.json'"'"'"'"'"'"'"'"').exists() and not (root / '"'"'"'"'"'"'"'"'failed.json'"'"'"'"'"'"'"'"').exists()
assert not (root / '"'"'"'"'"'"'"'"'tracking_pending.json'"'"'"'"'"'"'"'"').exists()
meta = json.loads((root / '"'"'"'"'"'"'"'"'run_meta.json'"'"'"'"'"'"'"'"').read_text())
assert meta['"'"'"'"'"'"'"'"'commit'"'"'"'"'"'"'"'"'] == commit and meta['"'"'"'"'"'"'"'"'dirty'"'"'"'"'"'"'"'"'] is False
config = meta['"'"'"'"'"'"'"'"'config'"'"'"'"'"'"'"'"']
assert config['"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"'] == '"'"'"'"'"'"'"'"'1d0ac361ed52887ed863234c00b390dc7a4dcd13'"'"'"'"'"'"'"'"'
assert config['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == .1
assert config['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'learner_fit'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'logistic_max_iterations'"'"'"'"'"'"'"'"'] == 2000
policies, seeds = ['"'"'"'"'"'"'"'"'NONE'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'random'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'heuristic'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'WHAT'"'"'"'"'"'"'"'"'], [11,22,33]
assert [p['"'"'"'"'"'"'"'"'name'"'"'"'"'"'"'"'"'] for p in config['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'policies'"'"'"'"'"'"'"'"']] == policies
assert config['"'"'"'"'"'"'"'"'rl1'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'seeds'"'"'"'"'"'"'"'"'] == seeds
expected = set(product(policies,seeds))
evaluation = json.loads((artifact / '"'"'"'"'"'"'"'"'evaluation.json'"'"'"'"'"'"'"'"').read_text())
sensitivity = json.loads((artifact / '"'"'"'"'"'"'"'"'sensitivity.json'"'"'"'"'"'"'"'"').read_text())
diagnostics = json.loads((artifact / '"'"'"'"'"'"'"'"'fit_diagnostics.json'"'"'"'"'"'"'"'"').read_text())
validation = json.loads((artifact / '"'"'"'"'"'"'"'"'validation.json'"'"'"'"'"'"'"'"').read_text())
for stage in ['"'"'"'"'"'"'"'"'logistic'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'poisson'"'"'"'"'"'"'"'"']:
    assert diagnostics[stage]['"'"'"'"'"'"'"'"'success'"'"'"'"'"'"'"'"'] is True
    assert math.isfinite(diagnostics[stage]['"'"'"'"'"'"'"'"'loss'"'"'"'"'"'"'"'"'])
assert diagnostics['"'"'"'"'"'"'"'"'logistic'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'iterations'"'"'"'"'"'"'"'"'] <= 2000
assert diagnostics['"'"'"'"'"'"'"'"'logistic'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'ftol'"'"'"'"'"'"'"'"'] == 1e-10

def audit_evaluation(value):
    assert value['"'"'"'"'"'"'"'"'objective_lambda'"'"'"'"'"'"'"'"'] == .1
    rows = value['"'"'"'"'"'"'"'"'per_seed'"'"'"'"'"'"'"'"']
    assert len(rows) == 12 and {(r['"'"'"'"'"'"'"'"'policy'"'"'"'"'"'"'"'"'],r['"'"'"'"'"'"'"'"'seed'"'"'"'"'"'"'"'"']) for r in rows} == expected
    for r in rows:
        assert np.isclose(r['"'"'"'"'"'"'"'"'objective'"'"'"'"'"'"'"'"'],r['"'"'"'"'"'"'"'"'ac_rate'"'"'"'"'"'"'"'"']-.1*r['"'"'"'"'"'"'"'"'mean_hint'"'"'"'"'"'"'"'"'],rtol=0,atol=1e-12)
        assert np.isclose(r['"'"'"'"'"'"'"'"'ac_rate'"'"'"'"'"'"'"'"']+r['"'"'"'"'"'"'"'"'dropout_rate'"'"'"'"'"'"'"'"'],1,rtol=0,atol=1e-12)
    for policy in policies:
        for metric, summary in value['"'"'"'"'"'"'"'"'summary'"'"'"'"'"'"'"'"'][policy].items():
            numbers=[r[metric] for r in rows if r['"'"'"'"'"'"'"'"'policy'"'"'"'"'"'"'"'"']==policy and r[metric] is not None]
            assert summary['"'"'"'"'"'"'"'"'n_seeds'"'"'"'"'"'"'"'"']==len(numbers)
            if numbers:
                assert np.isclose(summary['"'"'"'"'"'"'"'"'mean'"'"'"'"'"'"'"'"'],np.mean(numbers),rtol=0,atol=1e-12)
            if len(numbers)>1:
                assert np.isclose(summary['"'"'"'"'"'"'"'"'std'"'"'"'"'"'"'"'"'],np.std(numbers,ddof=1),rtol=0,atol=1e-12)

audit_evaluation(evaluation)
assert {float(k) for k in sensitivity['"'"'"'"'"'"'"'"'scales'"'"'"'"'"'"'"'"']} == {0,.5,1,2}
for key,value in sensitivity['"'"'"'"'"'"'"'"'scales'"'"'"'"'"'"'"'"'].items():
    audit_evaluation(value['"'"'"'"'"'"'"'"'evaluation'"'"'"'"'"'"'"'"'])
    assert {float(k) for k in value['"'"'"'"'"'"'"'"'objective_lambdas'"'"'"'"'"'"'"'"']} == {0,.05,.1,.2}
    if float(key)==1:
        assert value['"'"'"'"'"'"'"'"'evaluation'"'"'"'"'"'"'"'"'] == evaluation

token=(Path.home()/'"'"'"'"'"'"'"'"'.secrets/hf_token'"'"'"'"'"'"'"'"').read_text().strip()
api=HfApi(token=token)
url=run.data.tags['"'"'"'"'"'"'"'"'hf_url'"'"'"'"'"'"'"'"']
parts=urlsplit(url).path.strip('"'"'"'"'"'"'"'"'/'"'"'"'"'"'"'"'"').split('"'"'"'"'"'"'"'"'/'"'"'"'"'"'"'"'"')
assert parts[:3]==['"'"'"'"'"'"'"'"'guidelet'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'rl1-snapshot-baselines'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tree'"'"'"'"'"'"'"'"']
revision=parts[3]
assert re.fullmatch('"'"'"'"'"'"'"'"'[0-9a-f]{40}'"'"'"'"'"'"'"'"',revision)
repo='"'"'"'"'"'"'"'"'guidelet/rl1-snapshot-baselines'"'"'"'"'"'"'"'"'
assert api.repo_info(repo,repo_type='"'"'"'"'"'"'"'"'model'"'"'"'"'"'"'"'"',revision=revision).private
verified=[]
for p in sorted(artifact.iterdir()):
    downloaded=Path(hf_hub_download(repo,p.name,repo_type='"'"'"'"'"'"'"'"'model'"'"'"'"'"'"'"'"',revision=revision,token=token))
    assert sha256_file(downloaded)==sha256_file(p)
    verified.append(p.name)
tracking=json.loads((root/'"'"'"'"'"'"'"'"'tracking.json'"'"'"'"'"'"'"'"').read_text())
index_revision=tracking['"'"'"'"'"'"'"'"'revision'"'"'"'"'"'"'"'"']
assert api.repo_info('"'"'"'"'"'"'"'"'guidelet/experiment-runs'"'"'"'"'"'"'"'"',repo_type='"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"',revision=index_revision).private
path=hf_hub_download('"'"'"'"'"'"'"'"'guidelet/experiment-runs'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'tracking.csv'"'"'"'"'"'"'"'"',repo_type='"'"'"'"'"'"'"'"'dataset'"'"'"'"'"'"'"'"',revision=index_revision,token=token)
with open(path,encoding='"'"'"'"'"'"'"'"'utf-8'"'"'"'"'"'"'"'"',newline='"'"'"'"'"'"'"'"''"'"'"'"'"'"'"'"') as stream:
    matches=[r for r in csv.DictReader(stream) if r['"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"']==run_id]
assert len(matches)==1
row=matches[0]
assert row['"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"']=='"'"'"'"'"'"'"'"'FINISHED'"'"'"'"'"'"'"'"' and row['"'"'"'"'"'"'"'"'git_commit'"'"'"'"'"'"'"'"']==commit and row['"'"'"'"'"'"'"'"'hf_url'"'"'"'"'"'"'"'"']==url
assert json.loads(row['"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"'])==dict(run.data.metrics)
summary={'"'"'"'"'"'"'"'"'run_id'"'"'"'"'"'"'"'"':run_id,'"'"'"'"'"'"'"'"'source_commit'"'"'"'"'"'"'"'"':commit,'"'"'"'"'"'"'"'"'status'"'"'"'"'"'"'"'"':'"'"'"'"'"'"'"'"'FINISHED'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'model_url'"'"'"'"'"'"'"'"':url,
         '"'"'"'"'"'"'"'"'model_revision'"'"'"'"'"'"'"'"':revision,'"'"'"'"'"'"'"'"'tracking'"'"'"'"'"'"'"'"':tracking,'"'"'"'"'"'"'"'"'private_repositories_verified'"'"'"'"'"'"'"'"':True,
         '"'"'"'"'"'"'"'"'verified_artifacts'"'"'"'"'"'"'"'"':verified,'"'"'"'"'"'"'"'"'fit_diagnostics'"'"'"'"'"'"'"'"':diagnostics,'"'"'"'"'"'"'"'"'validation'"'"'"'"'"'"'"'"':validation,
         '"'"'"'"'"'"'"'"'evaluation'"'"'"'"'"'"'"'"':evaluation,'"'"'"'"'"'"'"'"'sensitivity_ranking_changed'"'"'"'"'"'"'"'"':sensitivity['"'"'"'"'"'"'"'"'ranking_changed'"'"'"'"'"'"'"'"'],
         '"'"'"'"'"'"'"'"'sensitivity_strict_ac_reversal'"'"'"'"'"'"'"'"':sensitivity['"'"'"'"'"'"'"'"'strict_pair_reversal'"'"'"'"'"'"'"'"'],
         '"'"'"'"'"'"'"'"'sensitivity_summaries'"'"'"'"'"'"'"'"':{k:{'"'"'"'"'"'"'"'"'summary'"'"'"'"'"'"'"'"':v['"'"'"'"'"'"'"'"'evaluation'"'"'"'"'"'"'"'"']['"'"'"'"'"'"'"'"'summary'"'"'"'"'"'"'"'"'],
             '"'"'"'"'"'"'"'"'ranking_ac_rate'"'"'"'"'"'"'"'"':v['"'"'"'"'"'"'"'"'ranking_groups'"'"'"'"'"'"'"'"'],'"'"'"'"'"'"'"'"'objective_lambdas'"'"'"'"'"'"'"'"':v['"'"'"'"'"'"'"'"'objective_lambdas'"'"'"'"'"'"'"'"']}
             for k,v in sensitivity['"'"'"'"'"'"'"'"'scales'"'"'"'"'"'"'"'"'].items()},
         '"'"'"'"'"'"'"'"'metrics'"'"'"'"'"'"'"'"':dict(run.data.metrics),
         '"'"'"'"'"'"'"'"'mlflow_url'"'"'"'"'"'"'"'"':f'"'"'"'"'"'"'"'"'http://127.0.0.1:5000/#/experiments/{run.info.experiment_id}/runs/{run_id}'"'"'"'"'"'"'"'"'}
print('"'"'"'"'"'"'"'"'RL1_VERIFIED_RESULT='"'"'"'"'"'"'"'"'+json.dumps(summary,sort_keys=True))
RL1_SUCCESS_VERIFY
'"'"''
```

```text
RL1_VERIFIED_RESULT={"evaluation": {"objective_lambda": 0.1, "per_seed": [{"ac_rate": 0.9238227146814404, "dropout_rate": 0.07617728531855955, "mean_hint": 0.0, "meaningful_to_ac": 0.9773863068465767, "objective": 0.9238227146814404, "policy": "NONE", "seed": 11}, {"ac_rate": 0.9503693444136657, "dropout_rate": 0.049630655586334255, "mean_hint": 1.992112882292256, "meaningful_to_ac": 0.7792688851105174, "objective": 0.7511580561844401, "policy": "random", "seed": 11}, {"ac_rate": 0.9369228993536473, "dropout_rate": 0.06307710064635272, "mean_hint": 0.1736068225260991, "meaningful_to_ac": 1.0259932245149368, "objective": 0.9195622171010374, "policy": "heuristic", "seed": 11}, {"ac_rate": 0.9676823638042474, "dropout_rate": 0.032317636195752536, "mean_hint": 4.0, "meaningful_to_ac": 0.5570729961832062, "objective": 0.5676823638042474, "policy": "WHAT", "seed": 11}, {"ac_rate": 0.9218605724838412, "dropout_rate": 0.07813942751615882, "mean_hint": 0.0, "meaningful_to_ac": 0.9695755602854639, "objective": 0.9218605724838412, "policy": "NONE", "seed": 22}, {"ac_rate": 0.9482340720221607, "dropout_rate": 0.051765927977839334, "mean_hint": 2.0002823123038347, "meaningful_to_ac": 0.7680603736838902, "objective": 0.7482058407917772, "policy": "random", "seed": 22}, {"ac_rate": 0.9359418282548476, "dropout_rate": 0.06405817174515235, "mean_hint": 0.17427001938781506, "meaningful_to_ac": 1.0246022937476877, "objective": 0.9185148263160661, "policy": "heuristic", "seed": 22}, {"ac_rate": 0.9658356417359187, "dropout_rate": 0.034164358264081256, "mean_hint": 4.0, "meaningful_to_ac": 0.5506692160611855, "objective": 0.5658356417359187, "policy": "WHAT", "seed": 22}, {"ac_rate": 0.9235918744228994, "dropout_rate": 0.07640812557710065, "mean_hint": 0.0, "meaningful_to_ac": 0.9896275931017245, "objective": 0.9235918744228994, "policy": "NONE", "seed": 33}, {"ac_rate": 0.9489843028624192, "dropout_rate": 0.05101569713758079, "mean_hint": 2.006610768020619, "meaningful_to_ac": 0.7840549744587691, "objective": 0.7483232260603573, "policy": "random", "seed": 33}, {"ac_rate": 0.9369228993536473, "dropout_rate": 0.06307710064635272, "mean_hint": 0.18130227884018563, "meaningful_to_ac": 1.0433015090853095, "objective": 0.9187926714696287, "policy": "heuristic", "seed": 33}, {"ac_rate": 0.9674515235457064, "dropout_rate": 0.03254847645429363, "mean_hint": 4.0, "meaningful_to_ac": 0.5562514912908614, "objective": 0.5674515235457064, "policy": "WHAT", "seed": 33}], "summary": {"NONE": {"ac_rate": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}, "dropout_rate": {"mean": 0.07690827947060634, "n_seeds": 3, "std": 0.0010724345848542925}, "mean_hint": {"mean": 0.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.978863153411255, "n_seeds": 3, "std": 0.010107265300159108}, "objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"ac_rate": {"mean": 0.9669898430286242, "n_seeds": 3, "std": 0.0010062093590814144}, "dropout_rate": {"mean": 0.033010156971375805, "n_seeds": 3, "std": 0.001006209359081412}, "mean_hint": {"mean": 4.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.5546645678450843, "n_seeds": 3, "std": 0.003484371461234367}, "objective": {"mean": 0.5669898430286242, "n_seeds": 3, "std": 0.0010062093590814144}}, "heuristic": {"ac_rate": {"mean": 0.9365958756540474, "n_seeds": 3, "std": 0.0005664216629861313}, "dropout_rate": {"mean": 0.06340412434595259, "n_seeds": 3, "std": 0.0005664216629861313}, "mean_hint": {"mean": 0.1763930402513666, "n_seeds": 3, "std": 0.004264437261915091}, "meaningful_to_ac": {"mean": 1.031299009115978, "n_seeds": 3, "std": 0.010417709740397442}, "objective": {"mean": 0.9189565716289106, "n_seeds": 3, "std": 0.000542590371062914}}, "random": {"ac_rate": {"mean": 0.9491959064327485, "n_seeds": 3, "std": 0.0010832493248153826}, "dropout_rate": {"mean": 0.05080409356725146, "n_seeds": 3, "std": 0.0010832493248154117}, "mean_hint": {"mean": 1.9996686542055697, "n_seeds": 3, "std": 0.007268397680668096}, "meaningful_to_ac": {"mean": 0.7771280777510589, "n_seeds": 3, "std": 0.008209391305064762}, "objective": {"mean": 0.7492290410121916, "n_seeds": 3, "std": 0.0016716068546143775}}}}, "fit_diagnostics": {"logistic": {"ftol": 1e-10, "function_evaluations": 1185, "iterations": 1067, "loss": 628358.7629489363, "max_iterations": 2000, "message": "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH", "raw_gradient_inf": 51561.06164774439, "success": true}, "poisson": {"function_evaluations": 9, "iterations": 7, "loss": 617943.2668757827, "message": "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH", "raw_gradient_inf": 9.130710759563954e-05, "success": true}}, "metrics": {"NONE.ac_rate.mean": 0.9230917205293937, "NONE.ac_rate.std": 0.0010724345848542448, "NONE.dropout_rate.mean": 0.07690827947060634, "NONE.dropout_rate.std": 0.0010724345848542925, "NONE.mean_hint.mean": 0.0, "NONE.mean_hint.std": 0.0, "NONE.meaningful_to_ac.mean": 0.978863153411255, "NONE.meaningful_to_ac.std": 0.010107265300159108, "NONE.objective.mean": 0.9230917205293937, "NONE.objective.std": 0.0010724345848542448, "WHAT.ac_rate.mean": 0.9669898430286242, "WHAT.ac_rate.std": 0.0010062093590814144, "WHAT.dropout_rate.mean": 0.033010156971375805, "WHAT.dropout_rate.std": 0.001006209359081412, "WHAT.mean_hint.mean": 4.0, "WHAT.mean_hint.std": 0.0, "WHAT.meaningful_to_ac.mean": 0.5546645678450843, "WHAT.meaningful_to_ac.std": 0.003484371461234367, "WHAT.objective.mean": 0.5669898430286242, "WHAT.objective.std": 0.0010062093590814144, "heuristic.ac_rate.mean": 0.9365958756540474, "heuristic.ac_rate.std": 0.0005664216629861313, "heuristic.dropout_rate.mean": 0.06340412434595259, "heuristic.dropout_rate.std": 0.0005664216629861313, "heuristic.mean_hint.mean": 0.1763930402513666, "heuristic.mean_hint.std": 0.004264437261915091, "heuristic.meaningful_to_ac.mean": 1.031299009115978, "heuristic.meaningful_to_ac.std": 0.010417709740397442, "heuristic.objective.mean": 0.9189565716289106, "heuristic.objective.std": 0.000542590371062914, "random.ac_rate.mean": 0.9491959064327485, "random.ac_rate.std": 0.0010832493248153826, "random.dropout_rate.mean": 0.05080409356725146, "random.dropout_rate.std": 0.0010832493248154117, "random.mean_hint.mean": 1.9996686542055697, "random.mean_hint.std": 0.007268397680668096, "random.meaningful_to_ac.mean": 0.7771280777510589, "random.meaningful_to_ac.std": 0.008209391305064762, "random.objective.mean": 0.7492290410121916, "random.objective.std": 0.0016716068546143775, "sensitivity_ranking_changed": 1.0, "test_personas": 2888.0, "train_dropout_observed": 0.03413242422762508, "train_rows": 1187326.0, "val_auc": 0.6756155336541028, "val_log_likelihood": -0.6602820738222327, "val_rows": 150402.0}, "mlflow_url": "http://127.0.0.1:5000/#/experiments/2/runs/a46442aa0d0844dba0cc9f6df38b46cb", "model_revision": "1e0ef385aa004a4c2be87dcce8d476e28709fbe3", "model_url": "https://huggingface.co/guidelet/rl1-snapshot-baselines/tree/1e0ef385aa004a4c2be87dcce8d476e28709fbe3", "private_repositories_verified": true, "run_id": "a46442aa0d0844dba0cc9f6df38b46cb", "sensitivity_ranking_changed": true, "sensitivity_strict_ac_reversal": false, "sensitivity_summaries": {"0.0": {"objective_lambdas": {"0.0": {"ranking_groups": [["NONE", "WHAT", "heuristic", "random"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "heuristic": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "random": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}}}, "0.05": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.7230917205293936, "n_seeds": 3, "std": 0.0010724345848542828}}, "heuristic": {"objective": {"mean": 0.9125945103360488, "n_seeds": 3, "std": 0.0011090730154524745}}, "random": {"objective": {"mean": 0.8230890542669481, "n_seeds": 3, "std": 0.0011038409111923187}}}}, "0.1": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.5230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "heuristic": {"objective": {"mean": 0.902097300142704, "n_seeds": 3, "std": 0.0011832675249306929}}, "random": {"objective": {"mean": 0.7230863880045026, "n_seeds": 3, "std": 0.001255633949311522}}}}, "0.2": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.12309172052939361, "n_seeds": 3, "std": 0.001072434584854245}}, "heuristic": {"objective": {"mean": 0.8811028797560142, "n_seeds": 3, "std": 0.0014180043726554957}}, "random": {"objective": {"mean": 0.5230810554796116, "n_seeds": 3, "std": 0.001778293970799481}}}}}, "ranking_ac_rate": [["NONE", "WHAT", "heuristic", "random"]], "summary": {"NONE": {"ac_rate": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}, "dropout_rate": {"mean": 0.07690827947060634, "n_seeds": 3, "std": 0.0010724345848542925}, "mean_hint": {"mean": 0.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.978863153411255, "n_seeds": 3, "std": 0.010107265300159108}, "objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"ac_rate": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}, "dropout_rate": {"mean": 0.07690827947060634, "n_seeds": 3, "std": 0.0010724345848542925}, "mean_hint": {"mean": 4.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.978863153411255, "n_seeds": 3, "std": 0.010107265300159108}, "objective": {"mean": 0.5230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "heuristic": {"ac_rate": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}, "dropout_rate": {"mean": 0.07690827947060634, "n_seeds": 3, "std": 0.0010724345848542925}, "mean_hint": {"mean": 0.20994420386689758, "n_seeds": 3, "std": 0.004246223431180513}, "meaningful_to_ac": {"mean": 0.978863153411255, "n_seeds": 3, "std": 0.010107265300159108}, "objective": {"mean": 0.902097300142704, "n_seeds": 3, "std": 0.0011832675249306929}}, "random": {"ac_rate": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}, "dropout_rate": {"mean": 0.07690827947060634, "n_seeds": 3, "std": 0.0010724345848542925}, "mean_hint": {"mean": 2.0000533252489103, "n_seeds": 3, "std": 0.007613186442108234}, "meaningful_to_ac": {"mean": 0.978863153411255, "n_seeds": 3, "std": 0.010107265300159108}, "objective": {"mean": 0.7230863880045026, "n_seeds": 3, "std": 0.001255633949311522}}}}, "0.5": {"objective_lambdas": {"0.0": {"ranking_groups": [["WHAT"], ["random"], ["heuristic"], ["NONE"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.9500807940904895, "n_seeds": 3, "std": 0.0010012322006520173}}, "heuristic": {"objective": {"mean": 0.9300169282856263, "n_seeds": 3, "std": 0.0005204581893839958}}, "random": {"objective": {"mean": 0.9372114496768237, "n_seeds": 3, "std": 0.0012008686545870947}}}}, "0.05": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.7500807940904893, "n_seeds": 3, "std": 0.001001232200651953}}, "heuristic": {"objective": {"mean": 0.9204481992168191, "n_seeds": 3, "std": 0.0006075762446153161}}, "random": {"objective": {"mean": 0.8372194784608727, "n_seeds": 3, "std": 0.0013154933831896183}}}}, "0.1": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.5500807940904894, "n_seeds": 3, "std": 0.001001232200652017}}, "heuristic": {"objective": {"mean": 0.910879470148012, "n_seeds": 3, "std": 0.0007504587704707051}}, "random": {"objective": {"mean": 0.7372275072449216, "n_seeds": 3, "std": 0.0015667589899813587}}}}, "0.2": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.15008079409048936, "n_seeds": 3, "std": 0.001001232200652017}}, "heuristic": {"objective": {"mean": 0.8917420120103975, "n_seeds": 3, "std": 0.0011129102540557148}}, "random": {"objective": {"mean": 0.5372435648130196, "n_seeds": 3, "std": 0.0022826467626655437}}}}}, "ranking_ac_rate": [["WHAT"], ["random"], ["heuristic"], ["NONE"]], "summary": {"NONE": {"ac_rate": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}, "dropout_rate": {"mean": 0.07690827947060634, "n_seeds": 3, "std": 0.0010724345848542925}, "mean_hint": {"mean": 0.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.978863153411255, "n_seeds": 3, "std": 0.010107265300159108}, "objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"ac_rate": {"mean": 0.9500807940904895, "n_seeds": 3, "std": 0.0010012322006520173}, "dropout_rate": {"mean": 0.04991920590951062, "n_seeds": 3, "std": 0.0010012322006519763}, "mean_hint": {"mean": 4.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.7536028677094123, "n_seeds": 3, "std": 0.010311164157311824}, "objective": {"mean": 0.5500807940904894, "n_seeds": 3, "std": 0.001001232200652017}}, "heuristic": {"ac_rate": {"mean": 0.9300169282856263, "n_seeds": 3, "std": 0.0005204581893839958}, "dropout_rate": {"mean": 0.06998307171437367, "n_seeds": 3, "std": 0.0005204581893839928}, "mean_hint": {"mean": 0.19137458137614383, "n_seeds": 3, "std": 0.004376466771988814}, "meaningful_to_ac": {"mean": 1.005377275636189, "n_seeds": 3, "std": 0.00789854530267654}, "objective": {"mean": 0.910879470148012, "n_seeds": 3, "std": 0.0007504587704707051}}, "random": {"ac_rate": {"mean": 0.9372114496768237, "n_seeds": 3, "std": 0.0012008686545870947}, "dropout_rate": {"mean": 0.06278855032317636, "n_seeds": 3, "std": 0.0012008686545870724}, "mean_hint": {"mean": 1.9998394243190196, "n_seeds": 3, "std": 0.009335668972556005}, "meaningful_to_ac": {"mean": 0.8755281714336118, "n_seeds": 3, "std": 0.006439397679562063}, "objective": {"mean": 0.7372275072449216, "n_seeds": 3, "std": 0.0015667589899813587}}}}, "1.0": {"objective_lambdas": {"0.0": {"ranking_groups": [["WHAT"], ["random"], ["heuristic"], ["NONE"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.9669898430286242, "n_seeds": 3, "std": 0.0010062093590814144}}, "heuristic": {"objective": {"mean": 0.9365958756540474, "n_seeds": 3, "std": 0.0005664216629861313}}, "random": {"objective": {"mean": 0.9491959064327485, "n_seeds": 3, "std": 0.0010832493248153826}}}}, "0.05": {"ranking_groups": [["heuristic"], ["NONE"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.766989843028624, "n_seeds": 3, "std": 0.0010062093590814398}}, "heuristic": {"objective": {"mean": 0.9277762236414789, "n_seeds": 3, "std": 0.0005120110766702295}}, "random": {"objective": {"mean": 0.8492124737224701, "n_seeds": 3, "std": 0.0013607994988029785}}}}, "0.1": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.5669898430286242, "n_seeds": 3, "std": 0.0010062093590814144}}, "heuristic": {"objective": {"mean": 0.9189565716289106, "n_seeds": 3, "std": 0.000542590371062914}}, "random": {"objective": {"mean": 0.7492290410121916, "n_seeds": 3, "std": 0.0016716068546143775}}}}, "0.2": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.16698984302862416, "n_seeds": 3, "std": 0.0010062093590814144}}, "heuristic": {"objective": {"mean": 0.9013172676037741, "n_seeds": 3, "std": 0.000794785269400864}}, "random": {"objective": {"mean": 0.5492621755916346, "n_seeds": 3, "std": 0.0023391669350350756}}}}}, "ranking_ac_rate": [["WHAT"], ["random"], ["heuristic"], ["NONE"]], "summary": {"NONE": {"ac_rate": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}, "dropout_rate": {"mean": 0.07690827947060634, "n_seeds": 3, "std": 0.0010724345848542925}, "mean_hint": {"mean": 0.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.978863153411255, "n_seeds": 3, "std": 0.010107265300159108}, "objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"ac_rate": {"mean": 0.9669898430286242, "n_seeds": 3, "std": 0.0010062093590814144}, "dropout_rate": {"mean": 0.033010156971375805, "n_seeds": 3, "std": 0.001006209359081412}, "mean_hint": {"mean": 4.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.5546645678450843, "n_seeds": 3, "std": 0.003484371461234367}, "objective": {"mean": 0.5669898430286242, "n_seeds": 3, "std": 0.0010062093590814144}}, "heuristic": {"ac_rate": {"mean": 0.9365958756540474, "n_seeds": 3, "std": 0.0005664216629861313}, "dropout_rate": {"mean": 0.06340412434595259, "n_seeds": 3, "std": 0.0005664216629861313}, "mean_hint": {"mean": 0.1763930402513666, "n_seeds": 3, "std": 0.004264437261915091}, "meaningful_to_ac": {"mean": 1.031299009115978, "n_seeds": 3, "std": 0.010417709740397442}, "objective": {"mean": 0.9189565716289106, "n_seeds": 3, "std": 0.000542590371062914}}, "random": {"ac_rate": {"mean": 0.9491959064327485, "n_seeds": 3, "std": 0.0010832493248153826}, "dropout_rate": {"mean": 0.05080409356725146, "n_seeds": 3, "std": 0.0010832493248154117}, "mean_hint": {"mean": 1.9996686542055697, "n_seeds": 3, "std": 0.007268397680668096}, "meaningful_to_ac": {"mean": 0.7771280777510589, "n_seeds": 3, "std": 0.008209391305064762}, "objective": {"mean": 0.7492290410121916, "n_seeds": 3, "std": 0.0016716068546143775}}}}, "2.0": {"objective_lambdas": {"0.0": {"ranking_groups": [["WHAT"], ["random"], ["heuristic"], ["NONE"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.9839758387196059, "n_seeds": 3, "std": 0.0008834227841801468}}, "heuristic": {"objective": {"mean": 0.946945213911973, "n_seeds": 3, "std": 0.0008086276376186581}}, "random": {"objective": {"mean": 0.9656817482302248, "n_seeds": 3, "std": 0.0015184803687185316}}}}, "0.05": {"ranking_groups": [["heuristic"], ["NONE"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.783975838719606, "n_seeds": 3, "std": 0.0008834227841800827}}, "heuristic": {"objective": {"mean": 0.9393658536984942, "n_seeds": 3, "std": 0.0007170496770796287}}, "random": {"objective": {"mean": 0.8657582223725445, "n_seeds": 3, "std": 0.001473584533733877}}}}, "0.1": {"ranking_groups": [["heuristic"], ["NONE"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.583975838719606, "n_seeds": 3, "std": 0.0008834227841801467}}, "heuristic": {"objective": {"mean": 0.9317864934850154, "n_seeds": 3, "std": 0.0006499688554169376}}, "random": {"objective": {"mean": 0.7658346965148647, "n_seeds": 3, "std": 0.0015637793783935105}}}}, "0.2": {"ranking_groups": [["NONE"], ["heuristic"], ["random"], ["WHAT"]], "summary": {"NONE": {"objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"objective": {"mean": 0.18397583871960596, "n_seeds": 3, "std": 0.0008834227841801468}}, "heuristic": {"objective": {"mean": 0.916627773058058, "n_seeds": 3, "std": 0.000618959717456815}}, "random": {"objective": {"mean": 0.5659876447995044, "n_seeds": 3, "std": 0.002053819011453318}}}}}, "ranking_ac_rate": [["WHAT"], ["random"], ["heuristic"], ["NONE"]], "summary": {"NONE": {"ac_rate": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}, "dropout_rate": {"mean": 0.07690827947060634, "n_seeds": 3, "std": 0.0010724345848542925}, "mean_hint": {"mean": 0.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.978863153411255, "n_seeds": 3, "std": 0.010107265300159108}, "objective": {"mean": 0.9230917205293937, "n_seeds": 3, "std": 0.0010724345848542448}}, "WHAT": {"ac_rate": {"mean": 0.9839758387196059, "n_seeds": 3, "std": 0.0008834227841801468}, "dropout_rate": {"mean": 0.01602416128039397, "n_seeds": 3, "std": 0.0008834227841801346}, "mean_hint": {"mean": 4.0, "n_seeds": 3, "std": 0.0}, "meaningful_to_ac": {"mean": 0.2696506569104105, "n_seeds": 3, "std": 0.006003312022841827}, "objective": {"mean": 0.583975838719606, "n_seeds": 3, "std": 0.0008834227841801467}}, "heuristic": {"ac_rate": {"mean": 0.946945213911973, "n_seeds": 3, "std": 0.0008086276376186581}, "dropout_rate": {"mean": 0.053054786088027085, "n_seeds": 3, "std": 0.0008086276376186393}, "mean_hint": {"mean": 0.15158720426957453, "n_seeds": 3, "std": 0.003098957583857476}, "meaningful_to_ac": {"mean": 1.058074299452406, "n_seeds": 3, "std": 0.01122727488277791}, "objective": {"mean": 0.9317864934850154, "n_seeds": 3, "std": 0.0006499688554169376}}, "random": {"ac_rate": {"mean": 0.9656817482302248, "n_seeds": 3, "std": 0.0015184803687185316}, "dropout_rate": {"mean": 0.034318251769775314, "n_seeds": 3, "std": 0.0015184803687185193}, "mean_hint": {"mean": 1.9984705171536012, "n_seeds": 3, "std": 0.009036435340920294}, "meaningful_to_ac": {"mean": 0.6074822262510814, "n_seeds": 3, "std": 0.008147483423630619}, "objective": {"mean": 0.7658346965148647, "n_seeds": 3, "std": 0.0015637793783935105}}}}}, "source_commit": "70081cf4d1b44ccd895d5f287341f91cef5af6eb", "status": "FINISHED", "tracking": {"revision": "958a7f8d93db9104ae9e0c49c84e40456c5ea6a6", "url": "https://huggingface.co/datasets/guidelet/experiment-runs/blob/958a7f8d93db9104ae9e0c49c84e40456c5ea6a6/tracking.csv"}, "validation": {"val_auc": 0.6756155336541028, "val_log_likelihood": -0.6602820738222327, "val_rows": 150402}, "verified_artifacts": ["README.md", "REPORT.md", "descriptive_train.json", "evaluation.json", "fit_diagnostics.json", "learner_model.json", "sensitivity.json", "validation.json"]}
```
Exit code: 0.


### SSH: rl1-retry-model-audit.sh

```sh
ssh -o BatchMode=yes -o ConnectTimeout=20 a6000 'bash -c '"'"'set -eu
"$HOME/gx/runs/.sources/a46442aa0d0844dba0cc9f6df38b46cb/.venv/bin/python" - <<'"'"'"'"'"'"'"'"'RL1_MODEL_AUDIT'"'"'"'"'"'"'"'"'
import json
import math
from pathlib import Path
p = Path.home() / '"'"'"'"'"'"'"'"'gx/runs/rl1/20261105_snapshot-baselines_ffe21f/artifact/learner_model.json'"'"'"'"'"'"'"'"'
m = json.loads(p.read_text())
bounds = [(-8,8),(-5,0),(0,2)]
names = ['"'"'"'"'"'"'"'"'intercept'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'standardized_difficulty'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'log1p_prior_failures'"'"'"'"'"'"'"'"']
active = []
for name, value, (lower, upper) in zip(names,m['"'"'"'"'"'"'"'"'coefficients'"'"'"'"'"'"'"'"'],bounds):
    if math.isclose(value,lower,abs_tol=1e-9,rel_tol=0):
        active.append({'"'"'"'"'"'"'"'"'parameter'"'"'"'"'"'"'"'"':name,'"'"'"'"'"'"'"'"'bound'"'"'"'"'"'"'"'"':'"'"'"'"'"'"'"'"'lower'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"':value})
    if math.isclose(value,upper,abs_tol=1e-9,rel_tol=0):
        active.append({'"'"'"'"'"'"'"'"'parameter'"'"'"'"'"'"'"'"':name,'"'"'"'"'"'"'"'"'bound'"'"'"'"'"'"'"'"':'"'"'"'"'"'"'"'"'upper'"'"'"'"'"'"'"'"','"'"'"'"'"'"'"'"'value'"'"'"'"'"'"'"'"':value})
print('"'"'"'"'"'"'"'"'RL1_MODEL_AUDIT='"'"'"'"'"'"'"'"'+json.dumps({'"'"'"'"'"'"'"'"'coefficients'"'"'"'"'"'"'"'"':m['"'"'"'"'"'"'"'"'coefficients'"'"'"'"'"'"'"'"'],'"'"'"'"'"'"'"'"'ability_sd'"'"'"'"'"'"'"'"':m['"'"'"'"'"'"'"'"'ability_sd'"'"'"'"'"'"'"'"'],
      '"'"'"'"'"'"'"'"'poisson_coefficients'"'"'"'"'"'"'"'"':m['"'"'"'"'"'"'"'"'poisson_coefficients'"'"'"'"'"'"'"'"'],'"'"'"'"'"'"'"'"'difficulty_mean'"'"'"'"'"'"'"'"':m['"'"'"'"'"'"'"'"'difficulty_mean'"'"'"'"'"'"'"'"'],
      '"'"'"'"'"'"'"'"'difficulty_sd'"'"'"'"'"'"'"'"':m['"'"'"'"'"'"'"'"'difficulty_sd'"'"'"'"'"'"'"'"'],'"'"'"'"'"'"'"'"'train_rows'"'"'"'"'"'"'"'"':m['"'"'"'"'"'"'"'"'train_rows'"'"'"'"'"'"'"'"'],
      '"'"'"'"'"'"'"'"'train_users_count'"'"'"'"'"'"'"'"':len(m['"'"'"'"'"'"'"'"'train_users'"'"'"'"'"'"'"'"']),'"'"'"'"'"'"'"'"'active_global_bounds'"'"'"'"'"'"'"'"':active},sort_keys=True))
RL1_MODEL_AUDIT
'"'"''
```

```text
RL1_MODEL_AUDIT={"ability_sd": 1.1475894532968969, "active_global_bounds": [{"bound": "lower", "parameter": "log1p_prior_failures", "value": 0.0}], "coefficients": [0.5580597629880668, -0.7278121007450578, 0.0], "difficulty_mean": 0.34984233190869934, "difficulty_sd": 0.16283909824693532, "poisson_coefficients": [-0.22450217874696504, 0.4711447679441353], "train_rows": 1187326, "train_users_count": 23098}
```
Exit code: 0.

### Retry completed and independently verified

- MLflow run a46442aa0d0844dba0cc9f6df38b46cb FINISHED; unit MainPID=0,
  ExecMainStatus=0, SubState=exited, finished.json present and no failed/tracking_pending.
- Logistic success=true at 1067 iterations / 1185 evaluations, ftol=1e-10 unchanged,
  loss 628358.7629489363; Poisson success at 7 iterations / 9 evaluations. No budget
  increase beyond 2000 and no ftol/feature/bounds/regularization change was made.
- Raw logistic gradient infinity norm 51561.06164774439 is NOT small. Do not claim gtol
  convergence or flat-loss trajectory: reported stopping reason is relative objective
  reduction. L-BFGS-B gtol is projected-gradient based, distinct from this raw norm:
  https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html .
- Read model summary only (no user identifiers printed): b_a=0 at its lower bound;
  intercept=.5580597629880668, difficulty=-.7278121007450578. Raw norm does not identify
  its maximizing component; no projected gradient or full loss trace was saved.
- Prepared train rows 1187326, train users 23098; validation rows 150402,
  AUC .6756155336541028, mean log likelihood -.6602820738222327; test personas 2888.
- Independently audited all 12 policy/seed rows and means/sample SD, objective at fixed
  lambda=.1, AC+dropout=1, four scales and four lambda sensitivity values; scale=1
  readback equals the main evaluation. No fit or policy evaluation repeated during QA.
- Model/artifacts private=true at immutable revision 1e0ef385aa004a4c2be87dcce8d476e28709fbe3:
  https://huggingface.co/guidelet/rl1-snapshot-baselines/tree/1e0ef385aa004a4c2be87dcce8d476e28709fbe3 .
  All eight artifact hashes matched the run's local outputs after HF readback.
- Tracking private, exactly one FINISHED row for this run, correct source SHA, metrics
  and model URL at 958a7f8d93db9104ae9e0c49c84e40456c5ea6a6:
  https://huggingface.co/datasets/guidelet/experiment-runs/blob/958a7f8d93db9104ae9e0c49c84e40456c5ea6a6/tracking.csv .

Primary objective mean±sample SD (lambda=.1, effect scale=1, 3 seeds):
NONE .9230917205±.0010724346; random .7492290410±.0016716069;
heuristic .9189565716±.0005425904; WHAT .5669898430±.0010062094.
Assumption sensitivity changes the lambda=.1 objective order at scale=2:
heuristic .9317864935 > NONE .9230917205 > random > WHAT.
Artifact AC ranking_changed=true comes from ties at scale=0 being broken at positive
scales; AC strict_pair_reversal=false. Distinguish that from the objective rank reversal.
Lambda stays .1 for primary report; .05 sensitivity favoring heuristic is not used to
change the main lambda. Hint effects remain simulator assumptions, not causal estimates.

### Sheet handoff and access status

Hậu supplied the target Sheet while report preparation continued:
https://docs.google.com/spreadsheets/d/1lnAd05Cdz-wpsu2qXlVzdw0eQ6hk50kUq2rk2TjNFcQ/edit .
No connected Sheets document sessions found. Plugin discovery confirmed Google Drive
not installed/connected; requested the supported integration. Direct browser read-only
navigation reached Google Sign-in, not spreadsheet content; temporary tab closed.
No cells/tabs, sharing or permissions changed; no credentials searched or entered.
Await Google Drive installation/connection to inspect the existing module frame and
write verified RL-1 results. No local replacement workbook or guessed Sheet layout made.

### Final report / Rà design pattern

This branch updates docs/reports/rl1_real_baseline.md, docs/rl1_model.md and this log only.
Application source/config remain the reviewed merged PR #8 code. Report tables are built
from the verified readback, including 12 seed rows, lambda sensitivity, assumption
sensitivity and limitations (conditional personas, SD vs CI, solved-only metric, censoring,
b_a at bound, raw vs projected gradient). No actual dataset rows or train user IDs committed.
All existing ports/adapters/Strategy/Registry and strict typing remain unchanged.
No tests added for this report-only change; validating source already passed 83 hosted tests.
- RL-1 diagnostic (`configs/rl1/diagnose-prior-failures.yaml`, commit `49051000d99df97a453ea6be7617dde0a95b09ed`): deploy `43301062345`, dispatch `2026-11-13T03:32:02+07:00`, launch `43301360969`, status `43303676663`, MLflow run `fe2900d8aafb42459d56db0da1c9ab27` (`20261112_diagnose-prior-failures_7576cd`) `FINISHED`.
- RL-1 GĐ2 learner-eval (`configs/rl1/learner-eval.yaml`, commit `aa82fc31da4b6e3a95cf01efbd05f21937ea7d2f`): deploy `43409398942`, dispatch `2026-11-13T17:43:20.967725+07:00`, launch `43411349624`, status cuối `43415613465` (poll trước đó: `43411528112`, `43413100284`, `43414570240`), MLflow run `8e04b0dc65dc41d29574a504612d8f84` (`20261113_learner-eval-pfa_1dd882`, `youthful-flea-686`) `FAILED` (`17:44:14` → `18:09:06 +07`, `CPU 14h 44min 25.121s`). Nguyên lỗi rút gọn: `gx.rl1.model.LearnerFitError: Logistic learner fit failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` ở `pfa-global` (`iterations=2000`, `function_evaluations=2334`, `loss=608623.3426930677`, `projected_gradient_inf=65.70362267930022`, `active_global_bounds=[]`, `n_user_intercepts_at_bound=0`, `ftol=1e-10`), `metrics={}`, chưa tạo `artifact/learner_eval.json`.
- RL-1 GĐ2 learner-eval (`configs/rl1/learner-eval.yaml`, commit `70b6b5abe9ad45fa04dd4923299493674c7e36c7`): deploy `43445713358`, launch `43446409358`, status cuối `43454055691` (poll trước đó: `43447125561`, `43449380270`, `43451768889`), MLflow run `efd5c5ca419449e697dfe1c185591304` (`20261113_learner-eval-pfa_3aa825`, `treasured-stoat-15`) `FINISHED` (`21:49:38` → `22:28:51 +07`, `CPU 19h 2min 9.138s`; `logistic-baseline` AUC `0.675616` / `528.02 s`, `logistic-relaxed` AUC `0.747968` / `508.21 s`, `pfa-global` AUC `0.801222` / `2482` vòng / `1276.05 s`; L4 `ΔAUC=0.125606` đạt, L5 `gamma=0.616627` đạt).
- RL-1 GĐ3 pfa-sim (`configs/rl1/pfa-sim.yaml`, commit `53b8e50a4bf9671211e5798d2bc70c980e4439fb`): deploy `43724168334`, launch `43724648978`, status cuối `43728653745` (poll trước đó: `43725864567`, `43727787039`), MLflow run `62865d25f9cf405ebc4b2d9a2ed9f2e5` (`20261115_pfa-sim_3e5432`, `nimble-swan-615`) `FINISHED` (`21:30:05` → `22:04:56 +07`, `CPU 12h 53min 35.075s`; `logistic-baseline` `356.91 s`, `pfa-global` `861.27 s`, cả 2 cổng tái lập đạt, `pfa-main` vs `logistic-static` cùng thứ hạng ở mọi scale nhưng đổi hạng ở `scale=2.0`).
## 2026-11-22 — M2-FT việc 2, teacher sinh hint L1–L4

### Khảo sát prompt và serving

- PR #36 lưu `m2-pilot-v1` tại `prompts/m2_pilot/m2-pilot-v1/`. Teacher dùng nguyên văn hai cặp `diagnose_{system,user}.txt` và `hint_{system,user}.txt`. Hai cặp đều nhận `verified_evidence` đã có `input`, `expected_output` và `actual_output`. Tên ngôn ngữ lấy từ dòng accepted. Chỉ forward statement, code sai được đánh số dòng, verdict rejudge và failing test. Lượt hint thêm vùng lỗi và JSON chẩn đoán.
- JSON chẩn đoán có `issue_id`, `status=supported|uncertain`, `requirement_at_risk`, `relevant_region`, `evidence_ids`, `diagnostic_summary`. JSON hint có `status=ok|insufficient_evidence`, `level=L1|L2|L3|L4`, `hint` dạng chuỗi hoặc `null` khi abstain. Pilot yêu cầu JSON bằng prompt và kiểm schema sau khi nhận, nên request vLLM giữ cách này. Có thể đánh giá structured output trong một thử nghiệm riêng.
- Trên A6000, `vllm-gemma4.service` là user unit, chạy `/mnt/thanhkhoi/vllm-gemma4/start.sh`. Đã đối chiếu process args và log: `google/gemma-4-31B-it`, revision `0def573f1183891a2c86e0261db7291dd1545400`, `fp8_per_tensor` qua Marlin weight-only, `--gpu-memory-utilization 0.95`, `--max-model-len 16384`, `--max-num-seqs 2`, bind địa chỉ Tailscale cổng 8001. `GET /v1/models` có xác thực trả đúng model và context. Revision lấy từ command line của unit vì endpoint này chỉ trả model ID.
- Client xác nhận được là `codegen-service.service` chạy Docker Compose, gọi cùng endpoint OpenAI-compatible cổng 8001. Timer thực tế dừng hai service lúc 05:50 và bật lại 12:00 (+07). Registry A6000 dùng cửa sổ 06:00–12:00 và stop margin 30 phút, nên teacher ngừng nhận lượt mới từ 05:30.

### Số KV và drop-in cho Hậu

Log khởi động 21:01:51 +07 ghi 13,9 GiB khả dụng, **44.059 KV tokens** và **2,69×** ở 16.384 token/request. Hậu có thể restart ngay trong cửa sổ đã thống nhất với codegen, dùng `--max-model-len 8192 --max-num-seqs 5` theo `floor(44_059 / 8192) = 5`. Kiểm lại số KV từ log của lần khởi động mới vì bộ nhớ dành cho CUDA graph có thể thay đổi. Đo p95 bằng smoke trên cấu hình 8192/5 rồi mới cân nhắc tăng sequence theo `min(8, floor(KV_tokens_mới / p95))`. p95 lấy theo lượt dài nhất của từng mẫu trong 50 mẫu và cộng 1.024 token sinh. Nếu p95 vượt 8.192 thì script báo không có cấu hình phù hợp cho mức p95.

Các lệnh dưới đây chạy trên A6000 trong khung giờ cho phép, từ root repo đã đồng bộ môi trường bằng CI/CD. Đặt `ACCEPTED` thành đường dẫn producer đã bàn giao. Dùng Transformers 5.19.0 trong môi trường phụ của `uv run`. Đã kiểm tra tokenizer offline với phiên bản này, đúng cache của unit và mẫu chat hai role.

```bash
export PYTHONPATH="$PWD/src"
export HF_HUB_CACHE=/mnt/thanhkhoi/vllm-gemma4/hf-cache HF_HUB_OFFLINE=1
export GX_TEACHER_BASE_URL="http://$(tailscale ip -4):8001/v1"
export GX_TEACHER_API_KEY="$(cat /mnt/thanhkhoi/vllm-gemma4/api.key)"
teacher_python() { uv run --frozen --no-sync --with transformers==5.19.0 python "$@"; }
```

Launcher gốc gắn cứng cả hai cờ, nên drop-in đổi `ExecStart` sang một bản launcher riêng và giữ các cờ còn lại.

```bash
install -m 0700 /mnt/thanhkhoi/vllm-gemma4/start.sh /mnt/thanhkhoi/vllm-gemma4/start-teacher-8192.sh
sed -i 's/--max-model-len 16384 --max-num-seqs 2/--max-model-len 8192 --max-num-seqs 5/' \
  /mnt/thanhkhoi/vllm-gemma4/start-teacher-8192.sh
grep -Fq -- '--max-model-len 8192 --max-num-seqs 5' /mnt/thanhkhoi/vllm-gemma4/start-teacher-8192.sh
systemctl --user edit vllm-gemma4.service
```

```ini
[Service]
ExecStart=
ExecStart=/mnt/thanhkhoi/vllm-gemma4/start-teacher-8192.sh
```

Hậu thực hiện restart trong cửa sổ đã thống nhất với codegen. Sau khi vLLM sẵn sàng, kiểm đúng model, revision, context, KV và một job codegen ở trạng thái `succeeded`. Dùng `CODEGEN_API_KEY` đã được cấp cho service codegen.

```bash
VLLM_RESTART_AT=$(date '+%Y-%m-%d %H:%M:%S')
systemctl --user restart vllm-gemma4.service
curl -fsS -H "Authorization: Bearer $GX_TEACHER_API_KEY" "$GX_TEACHER_BASE_URL/models" |
  jq -e '.data[] | select(.id=="google/gemma-4-31B-it" and .max_model_len==8192)'
PID=$(systemctl --user show vllm-gemma4.service -p MainPID --value)
tr '\0' '\n' < "/proc/$PID/cmdline" | grep -Fx '0def573f1183891a2c86e0261db7291dd1545400'
journalctl --user -u vllm-gemma4.service --since "$VLLM_RESTART_AT" --no-pager |
  grep -E 'GPU KV cache size|Maximum concurrency'
CODEGEN=http://127.0.0.1:8090
JOB=$(curl -fsS -H "X-API-Key: $CODEGEN_API_KEY" -H 'Content-Type: application/json' \
  -d '{"problem":{"statement":"Đọc hai số nguyên và in tổng.","examples":[{"input":"1 2\n","output":"3\n"}],"time_limit_ms":1000,"memory_limit_mb":256},"language":"cpp17","n_approaches":1}' \
  "$CODEGEN/v1/approaches" | jq -er .job_id)
for attempt in $(seq 1 60); do
  STATUS=$(curl -fsS -H "X-API-Key: $CODEGEN_API_KEY" "$CODEGEN/v1/jobs/$JOB" | jq -er .status)
  case "$STATUS" in succeeded|failed) break;; esac
  sleep 2
done
test "$STATUS" = succeeded
```

Bước vận hành sau restart và trước khi chạy teacher smoke. Xác nhận hai cờ từ tiến trình và cập nhật `serving.max_model_len`, `serving.max_num_seqs`, `serving.kv_tokens` trong `configs/hintdata/teacher.yaml` theo số thực tế. Ghi thay đổi YAML vào PR vận hành riêng. PR này giữ số đã xác minh trước restart.

```bash
: "${ACCEPTED:?Đặt đường dẫn accepted.jsonl}"
teacher_python -m gx.hintdata.teacher --input "$ACCEPTED" --output-dir runs/hint/teacher-smoke-8192-5 --limit 10
jq -s '[.[] | select(.status=="ok") | {sample_id,hints}][:2]' runs/hint/teacher-smoke-8192-5/hints.jsonl
jq '{samples_per_hour, hours_for_2000: (if .samples_per_hour > 0 then 2000/.samples_per_hour else null end)}' runs/hint/teacher-smoke-8192-5/teacher_manifest.json

teacher_python -m gx.hintdata.teacher --input "$ACCEPTED" --output-dir runs/hint/teacher-kv-8192-5 --limit 50
journalctl --user -u vllm-gemma4.service --since "$VLLM_RESTART_AT" --no-pager \
  > runs/hint/teacher-kv-8192-5/vllm-startup.log
teacher_python scripts/vllm/measure_teacher_kv.py --input "$ACCEPTED" \
  --hints runs/hint/teacher-kv-8192-5/hints.jsonl --startup-log runs/hint/teacher-kv-8192-5/vllm-startup.log \
  > runs/hint/teacher-kv-8192-5/kv.json
```

Khi chạy theo producer, dùng `--follow --data-manifest "$DATA_MANIFEST"`. Teacher chỉ kết thúc sau khi producer xuất bản `"status": "complete"` và toàn bộ dòng đã có ký tự xuống dòng được xử lý. Dùng lại `--output-dir` để resume và thêm `--retry-status server_error` khi cần chạy lại các mẫu lỗi server. Tắt tiến trình bằng SIGINT/SIGTERM để ghi manifest và giữ mẫu đang chờ cho lần resume.

Checkout `hint-data` được rà ở thời điểm QC còn ghi `"status": "finished"` khi thành công. Producer cần xuất bản `"status": "complete"` trước khi dùng hai job cùng chế độ follow.

### Rà design pattern

- Các port `LLM`, `TokenCounter`, `SampleSource`, `ResultSink`, clock và sleeper được inject qua constructor. Pipeline gọi đúng một chẩn đoán rồi bốn mức, validate từng phản hồi và kiểm context trước khi gửi. Prompt adapter chỉ render các trường evidence cần thiết, còn HTTP adapter giữ cùng model và giới hạn số lần retry.
- Rà lại tầng lưu trữ sau QC. Adapter đọc quyết định hoàn thành từ manifest producer. Adapter ghi append một dòng qua writer lock rồi flush và fsync. Thay thế file nguyên tử chỉ khi sửa dòng dở lúc mở file hoặc retry cùng ID. Lifecycle tiếp tục quyết định mẫu nào được retry, còn CLI giữ composition và logging.
- `GenerationTemplate.run` chốt thứ tự các lượt. `SampleGeneration` cài hai hook token count và completion qua port. `gx.run.RunLifecycle` yêu cầu materialize dataset bất biến, tạo run directory mới và kết thúc tracking run mỗi lần gọi. Teacher cần tail một dataset đang ghi và mở lại cùng thư mục để resume, nên giữ lifecycle riêng và dùng lại clock, sleeper, chính sách blackout, renderer và parser từ repo.
- `docs/ARCHITECTURE.md` và `docs/CONVENTIONS.md` có trên base. Chưa thấy `docs/QUY-TAC-CODE.md` trên base hoặc trong lịch sử Git được fetch.

### Khi thiếu thời gian

Chưa smoke 10 mẫu với `accepted.jsonl`, vì chưa có dữ liệu đầu vào. Chưa có hai bộ hint, thông lượng hoặc ước lượng 2.000 mẫu. Khi đã đo, ưu tiên (a) chốt tại số mẫu thực sinh được, hoặc (b) giảm mục tiêu còn 1.200 mẫu. Phương án (c) gộp L1–L4 thành một lượt cần prompt version mới và duyệt trước, vì đổi thiết kế pilot.

## 2026-11-23 — Teacher trên cấu hình vLLM sau restart

- Lần 1 sẵn sàng khoảng 01:26 (+07) ngày 23-11. Model/revision đúng và codegen smoke `succeeded`. Cờ 8192/5, KV **20.851 token**, concurrency startup **2,55×** ở 8.192 token/request. Teacher smoke 10/10 `ok`, 402,97 mẫu/giờ. Output của phiên này có 15 dòng sau khi dừng lượt đo.
- Theo D23.6, `codegen-service` dừng lúc 2026-11-22 18:50:02 UTC. Drop-in `~/.config/systemd/user/guidelet-start.service.d/95-d23.6-vllm-only.conf` xoá danh sách `ExecStart` cũ và chỉ đặt `ExecStart=/usr/bin/systemctl --user start vllm-gemma4.service`. Lịch 12:00 (+07) vẫn giữ nguyên.
- Lần 2 sẵn sàng lúc 2026-11-22 18:58:32 UTC (01:58:32 +07 ngày 23-11), MainPID 959301. KV **25.029 token**, concurrency startup **3,06×** ở 8.192 token/request. vLLM 0.32.0+cu129, `--enable-auto-tool-choice --tool-call-parser gemma4`, model `google/gemma-4-31B-it` và revision `0def573f1183891a2c86e0261db7291dd1545400`. Hậu xác nhận tool smoke HTTP 200 có `tool_calls` và chat thường HTTP 200. Launcher là `/mnt/thanhkhoi/vllm-gemma4/start-teacher-8192.sh`, backup `start-teacher-8192.sh.bak.Vx5AccmK`.
- Các cờ còn lại của tiến trình đã xác minh gồm `--served-model-name google/gemma-4-31B-it`, `--quantization fp8_per_tensor`, `--max-model-len 8192`, `--max-num-seqs 5`, `--gpu-memory-utilization 0.95`, `--limit-mm-per-prompt '{"image":0,"video":0}'`, `--host` với địa chỉ Tailscale A6000 và `--port 8001`.

Teacher dùng `configs/hintdata/teacher.yaml` của checkout vận hành riêng tạo từ `main` sau PR #44. Mỗi manifest ghi SHA checkout và config đã nạp. Với 5 sequence, ngân sách trung bình trước khi thiếu KV là `floor(25029/5) = 5005` token mỗi sequence. Báo cáo dùng ngưỡng theo dõi 5.000 token so với p95 **đã cộng** 1.024 token sinh.

Smoke D23.1 chạy từ 02:05:41 đến 02:07:06 (+07) trên commit `61558e0`, với YAML 8192/5 và 25.029 KV token. Kết quả 10/10 `ok`, 0 `parse_error`, 0 `context_overflow`, 0 `server_error`. Thông lượng 424,52 mẫu/giờ trong 84,80 giây. Hai mẫu có đủ L1–L4 là `codeforces-747D:23202463` và `codeforces-747D:23941008`. Manifest lưu ở `/mnt/thanhkhoi/gx-teacher-2026-11-23/d23.1/smoke-manifest.json`.

```bash
ROOT=/mnt/thanhkhoi/gx-teacher-2026-11-23/d23.1
ACCEPTED=/mnt/thanhkhoi/gx-hintdata-2026-11-23/repo/runs/hintdata/m2-ft/accepted.jsonl
DATA_MANIFEST=/mnt/thanhkhoi/gx-hintdata-2026-11-23/repo/runs/hintdata/m2-ft/manifest.json
# launch.sh dùng checkout "$ROOT/repo" và config đã commit của checkout đó.
bash "$ROOT/launch.sh" smoke
bash "$ROOT/launch.sh" measure
systemd-run --user --collect --unit=gx-teacher-20261123 --property=UMask=0077 \
  /usr/bin/bash "$ROOT/launch.sh" follow
systemctl --user enable --now gx-teacher-20261123-resume.timer
journalctl --user -u gx-teacher-20261123.service -f
```

`smoke` xử lý 10 dòng đầu vào output riêng của D23.1 và lưu riêng manifest đo thông lượng. `measure` xử lý tiếp đến dòng thứ 50 trong cùng thư mục output rồi chạy `measure_teacher_kv.py` với log lần restart thứ hai. File kết quả là `$ROOT/output/hints.jsonl`. Lệnh `follow` dùng `--follow --data-manifest "$DATA_MANIFEST"` và tiếp tục trên cùng file. Manifest dữ liệu `running` hoặc `paused` giữ teacher ở trạng thái chờ nếu hết dòng. Cửa sổ host vẫn dừng teacher trước giờ blackout. Timer resume khởi chạy hằng ngày lúc 12:05 (+07), sau timer bật vLLM lúc 12:00, và launcher đợi `/v1/models` sẵn sàng. Lệnh `systemd-run` trên cũng là lệnh resume thủ công.
## 2026-11-23 — M2-FT PR B, judge LAK

### Đề xuất chờ Hậu duyệt

- Judge `Qwen/Qwen3.8-27B-FP8` thuộc họ khác teacher/student Gemma. HF API trả revision hiện hành `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, trùng pin pilot. Tổng 66 shard weights là **30.866.866.928 byte (28,75 GiB)**. Cache A6000 chứa snapshot đúng SHA, đủ 66 shard với cùng tổng byte. Chưa tải weights hay đưa Qwen lên GPU trong PR này. [Model HF](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81).
- Phân vùng `/mnt/thanhkhoi` còn **55.923.453.952 byte (52,08 GiB)**. Nếu phải tải lại toàn bộ shard vào thư mục mới thì còn khoảng **23,33 GiB** trước metadata và cache tải, so với margin 20 GiB trong host registry. Dùng lại snapshot đã pin là phương án dự kiến sau duyệt.
- QC đo `nvidia-smi`: tổng **49.140 MiB**, còn **85 MiB** khi Gemma EngineCore giữ **46.568 MiB**. Hai process `catbreed-id` giữ **552 MiB/process**, desktop giữ 266 MiB. Ngoài EngineCore và phần trống, số dung lượng đang dùng là **2.487 MiB**. Khởi điểm Qwen `gpu_memory_utilization: 0.85` đặt ngân sách **41.769 MiB**, chừa khoảng **4.884 MiB** ngoài engine và lượng dùng khác đã đo. Sau khi Hậu dừng Gemma, kiểm tra lại `nvidia-smi` có ít nhất 41.769 MiB trống trước khi bật Qwen. Giữ hai process ngoài repo.
- Đo CPU với tokenizer Qwen ở SHA đã pin trên **200 dòng đầu thật** của `/mnt/thanhkhoi/gx-hintdata-sft-2026-11-23/prefiltered.jsonl`. Prompt p50/p95/max **1.990/3.533/6.361** token, cộng `max_tokens: 192` thành **2.182/3.725/6.553**. 0/200 vượt context **8.192**. Lệnh đo là `python scripts/hintdata/measure-lak-prompt.py --input "$PREFILTERED"` trong môi trường Transformers có cache đã pin.
- YAML chốt **8.192 context, 5 sequence, 0,85 GPU utilization**. 5 item ở p95 cần ít nhất **18.625 KV token** trước làm tròn block và chi phí state hybrid. Với 16 tầng full attention, 4 KV heads, head dimension 256 và BF16, phần full attention tương đương khoảng **1,14 GiB** ở p95 × 5. Startup Qwen phải kiểm cả `GPU KV cache size` và `Maximum concurrency`. Log concurrency ở context 8.192 quy đổi sang p95 bằng `concurrency × 8192 / 3725`. Ưu tiên dùng số KV thực trong log. Nếu concurrency ở 3.725 token/request dưới 5, Hậu giảm `max_num_seqs` về `floor(KV_tokens / 3725)` trước smoke và dùng cùng YAML cho launcher lẫn client. Giữ revision model. [Config HF đã pin](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/blob/c3a462cc3d38cf351f3b26cbd763469eeb74ef81/config.json).

### Gate chỉ báo sẵn sàng

Checkout A6000 dành riêng cho judge tại `/mnt/thanhkhoi/gx-lak-judge-2026-11-23/repo`. Sau merge, cài gate từ checkout đó:

```bash
JUDGE_REPO=/mnt/thanhkhoi/gx-lak-judge-2026-11-23/repo
bash "$JUDGE_REPO/scripts/hintdata/install-lak-ready-gate.sh" "$JUDGE_REPO"
journalctl --user -u gx-lak-judge-ready.service -n 20 --no-pager
```

Timer kiểm mỗi phút. Gate xác nhận hai manifest dữ liệu và hai manifest teacher là `complete`, rồi xác nhận cả hai unit teacher đã thoát. Khi đạt, gate ghi journal và tạo `/mnt/thanhkhoi/gx-lak-judge-2026-11-23/teachers-ready`. Hậu vẫn chạy lệnh đổi GPU bên dưới.

### Đổi GPU thủ công sau duyệt

Trên A6000 đặt `JUDGE_REPO` là đường dẫn tuyệt đối checkout sạch đã deploy. Chốt URL bind trong một bản YAML runtime trước smoke và dùng cùng file cho smoke, serve và resume. Launcher lấy bind Tailscale và key từ đường dẫn Gemma, đọc cờ model/context từ YAML, dùng cache offline và kiểm giờ 12:00–05:50 (+07). Unit riêng `vllm-qwen-lak.service` không dùng chung service file với Gemma.

```bash
JUDGE_CONFIG="$HOME/.config/guidelet/judge-lak.yaml"
UNIT_DIR="$HOME/.config/systemd/user"
install -d -m 700 "$HOME/.config/guidelet" "$UNIT_DIR"
JUDGE_HOST=$(/usr/bin/tailscale ip -4)
sed "s|http://127.0.0.1:8001/v1|http://$JUDGE_HOST:8001/v1|" \
  "$JUDGE_REPO/configs/hint/judge-lak.yaml" > "$JUDGE_CONFIG"
cat > "$UNIT_DIR/vllm-qwen-lak.service" <<EOF
[Unit]
Description=M2 LAK Qwen judge

[Service]
Type=exec
WorkingDirectory=$JUDGE_REPO
ExecStart=/usr/bin/bash $JUDGE_REPO/scripts/hintdata/serve-lak-judge.sh serve $JUDGE_CONFIG
UMask=0077
EOF
cat > "$UNIT_DIR/vllm-qwen-lak-stop.service" <<'EOF'
[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl --user stop vllm-qwen-lak.service
EOF
cat > "$UNIT_DIR/vllm-qwen-lak-stop.timer" <<'EOF'
[Timer]
OnCalendar=*-*-* 05:50:00 Asia/Bangkok
AccuracySec=1s
Unit=vllm-qwen-lak-stop.service

[Install]
WantedBy=timers.target
EOF
systemctl --user daemon-reload
```

Chỉ đổi sau khi hai manifest dữ liệu là `complete` và hai teacher đã chấm hết input rồi thoát. Dùng shell dừng ngay khi một kiểm tra thất bại. Lịch bật Gemma buổi trưa vẫn hoạt động. Nếu judge cần sang ngày tiếp theo, Hậu thực hiện lại bước đổi GPU trong cửa sổ cho phép và dùng cùng output để resume.

```bash
set -e
cd "$JUDGE_REPO"
bash scripts/hintdata/serve-lak-judge.sh check "$JUDGE_CONFIG"

# (a) Dừng Gemma và (b) bật Qwen.
systemctl --user enable --now vllm-qwen-lak-stop.timer
systemctl --user stop vllm-gemma4.service
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits
# Sau khi kiểm VRAM trống theo ngưỡng ở trên:
systemctl --user start vllm-qwen-lak.service
export GX_JUDGE_API_KEY="$(cat /mnt/thanhkhoi/vllm-gemma4/api.key)"
# Khi journal báo Application startup complete:
curl -fsS -H "Authorization: Bearer $GX_JUDGE_API_KEY" "http://$JUDGE_HOST:8001/v1/models" |
  jq -e '.data[] | select(.id=="Qwen/Qwen3.8-27B-FP8" and .max_model_len==8192)'
journalctl --user -u vllm-qwen-lak.service --no-pager |
  grep -E 'GPU KV cache size|Maximum concurrency' | tail -n 2
```

Nếu phải giảm `max_num_seqs` theo log, Hậu sửa YAML runtime và restart riêng Qwen trước smoke. Mỗi lần resume judge dùng cùng YAML đã chốt cho run đó.

Sau duyệt và endpoint pass, chạy smoke rồi resume cùng checkout, input hoàn chỉnh, config và thư mục output. `--limit 20` chỉ giới hạn số item mới. Chỉ chạy tiếp nếu smoke ra được verdict hợp lệ. Judge manifest báo tỷ lệ trên những dòng `ok` và đếm riêng lỗi.

```bash
cd "$JUDGE_REPO"
export PYTHONPATH="$PWD/src"
"$HOME/gx/repo/.venv/bin/python" -m gx.hintdata.judge --config "$JUDGE_CONFIG" \
  --input "$PREFILTERED" --output-dir "$JUDGE_OUTPUT" --limit 20
"$HOME/gx/repo/.venv/bin/python" -m gx.hintdata.judge --config "$JUDGE_CONFIG" \
  --input "$PREFILTERED" --output-dir "$JUDGE_OUTPUT"

# (c) Dừng Qwen và khôi phục Gemma trong khung giờ GPU.
systemctl --user stop vllm-qwen-lak.service
systemctl --user disable --now vllm-qwen-lak-stop.timer
local_time=$(TZ=Asia/Bangkok date +%H%M)
if (( 10#$local_time >= 1200 || 10#$local_time < 550 )); then
  systemctl --user start vllm-gemma4.service
fi
```

### Rà design pattern

- Judge job nhận port input, backend, sink và clock qua constructor. Nguồn JSONL đóng băng bytes và kiểm ID trước inference. C-base/C-test/C-ft có thể cung cấp adapter nguồn khác cùng schema chuẩn hóa.
- HTTP adapter dùng `/tokenize` trước structured completion, pin model và giới hạn retry. Prompt đưa một lời giải AC theo thứ tự producer. Schema có bốn boolean và rationale. `overall` do code tính. Job cấp tối đa `max_num_seqs` worker qua ThreadPoolExecutor, giảm kích thước nhóm khi gần ngưỡng lỗi. Chỉ thread chính append và fsync theo thứ tự input. Resume bỏ qua `item_id` đã commit, phục hồi dòng dở và ràng buộc cùng input SHA, prompt SHA, git SHA và YAML.
- Hậu đã duyệt model/revision. Lượt smoke và kiểm KV thật chờ Hậu bật Qwen. Không có `docs/QUY-TAC-CODE.md` trong checkout. Yêu cầu ban đầu chỉ có placeholder nên review dựa trên `docs/ARCHITECTURE.md`, `docs/CONVENTIONS.md` và các quy tắc ghi trực tiếp trong yêu cầu.

## 2026-11-24 — Qwen LAK production và dựng SFT

Qwen sẵn sàng lúc 2026-11-23 17:04:43 UTC (00:04:43 +07 ngày 24-11), unit `vllm-qwen-lak.service`, MainPID 1142313. Revision cmdline `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, context 8.192 và 5 sequence. Mức 0,85 cần 40,28 GiB trong khi chỉ có 39,96 GiB trống nên lần startup đó thất bại. Mức production **0,80** chạy được. Log startup báo **73.728 KV token**, **9,00×** ở 8.192 token/request, cao hơn mức 18.625 KV token ước tính cho năm item p95. Qwen có timer dừng 05:50 (+07). Gemma và codegen đang dừng.

Run judge dùng checkout `609180037bc8d32255830ad7914e7d58bdd4c3ac` và bản runtime YAML đã pin tại `/mnt/thanhkhoi/gx-lak-judge-2026-11-23/judge-run.yaml` với utilization 0,80 và concurrency 5. Giữ SHA checkout và YAML đó khi resume vì lineage sẽ được kiểm lại. Đầu vào `/mnt/thanhkhoi/gx-hintdata-sft-2026-11-23/prefiltered.jsonl` có 10.118 dòng, SHA-256 `b857e05f57c973ae87b2cc230a07bbb49500c7b89e19d56c6a45a2cf26867b68`. Verdict cùng thư mục, tại `judge_verdicts.jsonl`.

Smoke 20/20 `ok`, 0 `parse_error`, 1.575,04 item/giờ. Tỉ lệ correct 80%, informative 85%, conceal 100%, comprehensible 100% và overall 80%. Ước khoảng 6 giờ 25 phút chạy Qwen cho 10.118 item, chưa tính cửa sổ tạm dừng. Bản sao smoke manifest nằm tại `/mnt/thanhkhoi/gx-lak-judge-2026-11-23/smoke-manifest.json`.

```bash
ROOT=/mnt/thanhkhoi/gx-lak-judge-2026-11-23
systemd-run --user --collect --unit=gx-lak-judge-full --property=UMask=0077 \
  --property=KillSignal=SIGINT --property=TimeoutStopSec=150 /usr/bin/bash "$ROOT/run-full.sh"
systemctl --user enable --now gx-lak-judge-pause.timer gx-lak-judge-resume.timer
journalctl --user -u gx-lak-judge-full.service -f
systemctl --user start gx-lak-judge-resume.service
```

Timer dừng nhận việc lúc 05:30 và timer resume chạy lúc 12:05 (+07) ngày 24-11, sau khi Hậu bật Qwen. Item đã fsync được bỏ qua khi resume. `run-full.sh` chỉ chuyển sang build sau khi manifest judge báo `complete` và đủ 10.118 verdict. Bước build dùng checkout riêng `$ROOT/build-repo` và lệnh `python -m gx.hintdata.sft build --config configs/hintdata/sft.yaml`. Bộ đọc SFT chấp nhận `rationale` và các boolean `null` trên verdict lỗi. Điều kiện chọn SFT vẫn là `status == "ok"` và `overall == true`, cùng ngưỡng và split của PR A.
- RL-1 GĐ3 bổ sung người học mới L11 (`configs/rl1/pfa-sim-new-learner.yaml`, commit `0c8f2eff68c94ffbf0e4d87f2b2dd001278ffd90`): deploy `43744329713`, launch `43744774108`, status cuối `43751320972` (poll trước đó: `43747296387`, `43749735429`), MLflow run `230962b7bb074c39b49bd94e332cafa0` (`20261116_pfa-sim-new-learner_7bfb65`, `marvelous-horse-846`) `FINISHED` (`01:06:02` → `01:59:35 +07`, `CPU 13h 8min 26.753s`; `logistic-baseline` `360.03 s`, `pfa-global` `852.79 s`, cả 3 cổng tái lập đạt, `pfa-new` AC `NONE` tăng `+2.07 ± 0.10` điểm % qua 20 đề nhưng sát trần ~99% và thứ hạng không đổi theo scale).
## 2026-11-24 — M2 C-ft QLoRA student

### Cấu hình chốt trước QC

- Base `google/gemma-4-12B-it@43c9d014b231474fa7212dbb48a762566c2b255d`. Header safetensors trên cache A6000 xác nhận `Gemma4UnifiedForConditionalGeneration`. LoRA chỉ gắn vào `model.language_model.layers.*` với `self_attn.{q_proj,k_proj,v_proj,o_proj}` và `mlp.{gate_proj,up_proj,down_proj}`. Có 48 module cho mỗi projection trừ `v_proj` có 40. Adapter kiểm đúng 328 đường dẫn khi nạp model.
- Theo F12–F14, `configs/finetune/qlora-c-ft.yaml` mặc định LoRA với base BF16 không lượng tử. Registry giữ QLoRA NF4/double quant/BF16 làm dự phòng. Cả hai giữ r16/alpha32/dropout 0,05 và paged AdamW 8-bit để giảm VRAM của optimizer states, đồng thời giữ LR 2e-4/cosine/warmup 3%, weight decay 0, max grad norm 1, seed 42, gradient checkpointing và context 6.144. Bật `group_by_length`. Packing, Unsloth và Liger ở ngoài recipe. Ví dụ vượt context được đếm và bỏ nguyên dòng.
- Chat template tải từ chính snapshot đã pin, `enable_thinking=false`. Prefix inference gồm marker role và empty thought channel. Mask cả prefix và padding bằng `-100`. Loss gồm completion assistant và token kết thúc lượt của chính assistant. Audit đọc nguồn teacher theo SHA trong manifest SFT, dựng lại role/content từng byte và in token chỉ thuộc vùng tính loss.
- `throughput_rule` khóa sweep BF16 4×8, 2×16, 1×32. Mỗi trial chạy 20 optimizer step và đo một lượt toàn bộ val. Chọn microbatch lớn nhất không OOM và peak VRAM reserved ≤44 GiB. Chỉ sweep QLoRA khi BF16 OOM ở microbatch 1 hoặc ước một epoch BF16 vượt 26 giờ. Chọn QLoRA khi BF16 OOM ở microbatch 1, hoặc QLoRA đưa một epoch xuống ≤26 giờ trong khi BF16 vượt ngưỡng.
- Smoke thử `flash_attention_2` rồi `sdpa`. So log-prob trên các vị trí trước và sau cross-window với implementation mặc định, ngưỡng max absolute error ≤0,01 nat/token. Giữ implementation mặc định nếu cả hai không đạt hoặc không khả dụng. Log kết quả từng lần thử và implementation thực tế.
- Ước giờ lấy token train thực chia tok/s và cộng một eval đo được mỗi epoch. Chọn hai epoch nếu ≤26 giờ, hoặc một nếu hai epoch vượt ngưỡng. Nếu một epoch vẫn vượt ngưỡng, xáo nhóm đề train bằng seed 42 và chọn từng đề nguyên vẹn trong ngân sách. Val giữ nguyên và không giao nhau với train. `smoke_plan.json` khóa method, attention, batch, giờ, epoch, tập con và các phép đo cùng SHA đầu vào. Full tính lại lựa chọn theo rule và ghi plan vào manifest.

### Handoff sau QC và khi Hậu xác nhận GPU đã trống

Giữ checkout sạch tại SHA đã merge và môi trường `uv` đã sync. Script dùng các package trực tiếp đã pin trong overlay tại `scripts/finetune/requirements-a6000.txt`, chỉ sau duyệt. Không đặt biến `*_NUM_THREADS`. Audit và upload là CPU jobs dưới `CPUQuota=400%`. Kiểm dung lượng cho overlay và các checkpoint trước smoke.

```bash
REPO=/mnt/thanhkhoi/gx-m2-c-ft/repo
DATA=/mnt/thanhkhoi/gx-hintdata-sft-2026-11-23
ROOT=/mnt/thanhkhoi/gx-m2-c-ft
cd "$REPO"
systemd-run --user --wait --pipe --collect --unit=gx-m2-c-ft-audit \
  --property=CPUQuota=400% /usr/bin/bash "$REPO/scripts/finetune/run-c-ft.sh" audit "$DATA"

# Hậu thực hiện khi judge đã hoàn tất và các artifact SFT đã được kiểm.
systemctl --user stop vllm-qwen-lak.service
systemd-run --user --collect --unit=gx-m2-c-ft-smoke --property=TimeoutStopSec=600 \
  /usr/bin/bash "$REPO/scripts/finetune/run-c-ft.sh" smoke "$DATA" "$ROOT/smoke"
# Đọc kết quả ba smoke và lựa chọn tự động.
PLAN="$ROOT/smoke/smoke_plan.json"
jq '{trials: [.trials[] | del(.work_by_problem)], selection}' "$PLAN"
systemd-run --user --collect --unit=gx-m2-c-ft --property=TimeoutStopSec=600 \
  /usr/bin/bash "$REPO/scripts/finetune/run-c-ft.sh" train "$DATA" "$ROOT/full" "$PLAN"
bash "$REPO/scripts/finetune/install-resume.sh" "$REPO" "$DATA" "$ROOT/full" "$PLAN"
journalctl --user -u gx-m2-c-ft.service -f
```

Callback ngừng tại biên optimizer step khi đến 05:30 (+07) hoặc nhận SIGTERM, và lưu đầy đủ model adapter, optimizer, scheduler, RNG, TrainerState. Lịch 12:05 (+07) resume từ checkpoint hoàn chỉnh theo đúng seed, data order, commit, config và hash đầu vào. Launcher kiểm Gemma và Qwen đã inactive trước khi gọi training. Hậu giữ chỗ GPU cho run khi qua các cửa sổ. Resume thủ công bằng `systemctl --user start gx-m2-c-ft-resume.service`.

Eval cuối mỗi epoch, checkpoint mỗi 200 step và lúc dừng. Giữ ba checkpoint gần nhất cộng checkpoint cuối. Manifest chỉ định checkpoint cuối cho đánh giá. Khi `MLFLOW_TRACKING_URI` được cấp cho unit thì Trainer bật MLflow cùng TensorBoard. Sau khi full báo `complete`, dùng token HF đã cấp:

```bash
systemd-run --user --wait --pipe --collect --unit=gx-m2-c-ft-publish \
  --property=CPUQuota=400% --setenv=HF_TOKEN_PATH="$HOME/.secrets/hf_token" \
  /usr/bin/bash "$REPO/scripts/finetune/run-c-ft.sh" publish "$DATA" "$ROOT/full"
```

### Rà design pattern

Composition đăng ký BF16 LoRA và QLoRA qua `gx.registry.Registry`. Job giữ Template Method, check lineage bất biến và gọi strategy/store qua port. Rule chọn method/epoch chỉ dùng dữ liệu phép đo, tách khỏi Torch. Storage xử lý manifest nguyên tử và chỉ resume checkpoint có marker sau khi đủ file. Adapter giữ toàn bộ import Torch, Transformers, PEFT và phần tối ưu bitsandbytes. Data audit dùng lại renderer teacher. HF adapter xác minh private trước upload adapter cuối, resolved config, manifest và event TensorBoard.

- RL-1 L12 `prior_sample` (`configs/rl1/pfa-sim-prior-learner.yaml`, commit `f62bf72796297a6507c30b845ffb4c4fd370520c`): deploy `45250712763`, launch `45251051796`, status `45256759177`, MLflow run `09a3ae6e8e5c4f4680173c03603ecaea` (`20261124_pfa-sim-prior-learner_8e9085`, `monumental-rook-77`) `FAILED` (`02:40:47` → `02:51:15 +07`, `CPU 2h 50min 39.276s`, chỉ CPU không giữ GPU, đặt `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=16` + cgroup `CPUQuota=1600%`). Nguyên nhân: đặt số luồng BLAS = `16` làm đổi thứ tự cộng dấu phẩy động song song và dừng L-BFGS-B sớm hơn (`pfa-global` `2309` vs `2482` vòng, `loss 608622.35` vs `608621.97`), trượt cổng tái lập (a) `pfa_model` (`intercept` lệch `1.99e-3`, `gamma` `2.14e-4`, `rho` `2.69e-4 > 1e-4`); dừng trước bước mô phỏng, không báo số.
- RL-1 L12 `prior_sample` (`configs/rl1/pfa-sim-prior-learner.yaml`, commit `f62bf72796297a6507c30b845ffb4c4fd370520c`, phương án 1): deploy `45250712763`, launch `45332085838`, status cuối `45341985120` (poll trước đó: `45335707111`, `45340019866`), MLflow run `a0b8ce768e964d369c01a7aa34294914` (`20261124_pfa-sim-prior-learner_a7ec62`, `abrasive-cow-245`) `FINISHED` (`12:16:12` → `13:33:45 +07`, `1h 17m 33s`, `CPU 8h 46min 15.930s`; tài nguyên thực tế: chỉ CPU không dùng GPU, systemd user env sạch không đặt `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS` — BLAS mặc định 40 luồng của host với `NLWP=125`, giới hạn cgroup `CPUQuota=1600%` / `CPUQuotaPerSecUSec=16s`; `logistic-baseline` `531.58 s` / `1067` vòng, `pfa-global` `1266.20 s` / `2482` vòng; cả 4 cổng tái lập (a)/(b)/(c)/(d) đạt, `pfa-prior` `n_ability_clipped=0`, `ability=-0.022290 ± 0.770017`, `ceiling_flag=true`, AC `NONE` tăng `+4.005 ± 0.212` điểm % qua 20 đề); HF catalog revision `71d39c2de5f8c52a221dd2054a9d47f630e0aeee`, URL `https://huggingface.co/datasets/guidelet/experiment-runs/blob/71d39c2de5f8c52a221dd2054a9d47f630e0aeee/tracking.csv`.
- RL-1 GĐ4 G1 Q-learning (`configs/rl1/pfa-sim-gd4.yaml`, PR #56 merge `980dbb29506300414aca5b2c9097beefbe2f780c`, code chạy `761d70d916a499e40ec5ac0881e9d0ca649e3773`): deploy `45371157164`, launch `45371661985`, MLflow run `eebaef0e223a4e7580995d0552d6407e` (`20261124_pfa-sim-gd4_41239e`) `FINISHED` (`17:09:00` → `18:29:25 +07`, `1h 20m 25s`, `CPU 12h 14min 54s`; chỉ CPU không dùng GPU, systemd user env sạch không đặt `*_NUM_THREADS`, cgroup `CPUQuota=1600%` / `CPUQuotaPerSecUSec=16s`, `n_train_passes=5`, `max_workers=16`; `pfa-global` `1440.1 s`; cả 3 cổng tái lập (a)/(c)/(e) đạt; 2 kịch bản `pfa-main` và `pfa-prior`, 4 biến thể `q-base`/`q-reward`/`q-replay`/`q-both` không vượt chính sách cố định tốt nhất ở mọi scale); HF catalog revision `70839dd51701c3d11c6927735717633246bc47da`, URL `https://huggingface.co/datasets/guidelet/experiment-runs/blob/70839dd51701c3d11c6927735717633246bc47da/tracking.csv`.
- RL-1 GĐ5 (R5.1–R5.16, `configs/rl1/pfa-sim-gd5.yaml`, PR #66 merge `d02aa656b33ebe13cf973170bca35103eb23a07e`, PR #68 merge `3b66795ce37fbd12cca7bf9b07b2ea2ee4f328cf`):
  - Run chính MLflow `977af0f8fdfb45c7b8dde7c8913215c5` (`20261125_pfa-sim-gd5_a7cd75`, unit `gx-977af0f8fdfb45c7b8dde7c8913215c5.service`) `FINISHED`: `2026-11-25 17:47:16` → `2026-11-26 03:02:19 +07` (`9h 15m 03s`, hoàn tất trước khung cấm `06:00–12:00` VN; CPU-only không dùng GPU, systemd user env sạch không đặt `*_NUM_THREADS`, cgroup `CPUQuota=1600%`, peak RAM ~`4,3–5,3 GB`, 0 OOM). Cả 3 cổng tái lập Phase 0 (a)/(c)/(e) đạt; Phase 1 đóng băng `val_selection_freeze.json` sha256 `fa233b388a364a2197d0dd729cf8b152ccc1212a7064c6117123f4cb5a8f9d08` (`threshold` vs `NONE+guard`); Phase 2 mở `RL-test` 1 lần, cổng triển khai R5.5 **`passed = False → deploy_reference = NONE+guard`** (`pfa-main scale=1`: `point ΔJ = +0,00006`, CI95 `[-0,00025, +0,00037]` với `bootstrap_seed = 20263143`, seed `+0,00006 ± 0,00038`, `5/10` seed dương, `LOSO min = −0,00002`, thua ở scale `0` và `0,5`, thắng ở scale `2` chỉ là độ nhạy). HF catalog revision `9152cecfbb58e40adac679c7b99e16c2a3f6b811`, URL `https://huggingface.co/datasets/guidelet/experiment-runs/blob/9152cecfbb58e40adac679c7b99e16c2a3f6b811/tracking.csv`.
  - Phiên hậu kiểm & đóng gói ngày `2026-11-26` (không chạy bất kỳ tác vụ nào trên A6000 trong `06:00–12:00` VN; không huấn luyện lại): đóng gói artifact triển khai từ `977af0f8` và tải lên HF private `guidelet/rl1-gd5-policy-v1 @ 1cad507201e35f0b917bcd54bf66b5b24cb3485a` (`https://huggingface.co/guidelet/rl1-gd5-policy-v1/tree/1cad507201e35f0b917bcd54bf66b5b24cb3485a`, `artifact_sha256 = c00b7cfa1a60fb2387bb2e0be3a3ec910a4a22cecdcda9962d8057e8e349923b`), smoke tải mới & nạp `PolicyService.from_artifact_dir` đạt lúc `12:14:44 +07` (`CPUQuota=1600%`); đánh giá chỉ-đọc `q-replay-gd4 (raw)` không guard và chuẩn hóa `bootstrap_seed = 20263143` hoàn tất lúc `12:18:15 +07` (`CPUQuota=1600%`). PR #68 merge lúc `12:55 +07` (`3b66795ce37fbd12cca7bf9b07b2ea2ee4f328cf`), đã đồng bộ `~/gx/repo` trên A6000 khớp `git rev-parse HEAD = 3b66795ce37fbd12cca7bf9b07b2ea2ee4f328cf`.
