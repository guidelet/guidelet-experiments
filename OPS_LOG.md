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
