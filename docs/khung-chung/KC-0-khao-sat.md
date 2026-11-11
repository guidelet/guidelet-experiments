# KC-0 — Khảo sát khung chung (không sửa code)

Mốc khảo sát: `origin/main` = `044b2872e90948450eed72fbcb6cec27e40b4818`. Nhánh: `survey-shared-framework`.
Mọi đường dẫn tính từ gốc repo. Báo cáo chỉ ghi điều đã đọc hoặc đã chạy.

## 1. Kiến trúc hiện tại

### 1.1 Cây `src/gx`

| Lớp | File | Vai trò |
|---|---|---|
| Ports | `src/gx/ports.py:21-92` | `TrackingStore`, `Tracking`, `TrackingFactory`, `Hub`, `Storage`, `Runtime`, `CommandRunner` (Protocol) |
| Ports (baseline) | `src/gx/baseline/types.py:105-114` | `Judge`, `Inference`, `LanguageDetector` |
| Adapters | `src/gx/adapters/mlflow.py`, `huggingface.py`, `baseline_hf.py`, `baseline.py` (vLLM HTTP, Docker judge, Lingua), `baseline_serving.py`, `gpu.py`, `runtime.py`, `storage.py`, `commands.py`, `owned_process.py`, `spreadsheet.py` | Mọi SDK ngoài |
| Composition root | `src/gx/composition.py:17-53` | Chọn MLflow + HF + Local*; `baseline_executor` |
| Lifecycle | `src/gx/run.py:38-122` | Template Method `RunLifecycle.run`; `SmokeRun`, `RL1Run`, `CodegenRun`/`HintRun` |
| Registry/Strategy | `src/gx/baseline/types.py:117-130` `BackendRegistry`; `src/gx/rl1/policies.py:47-81` `PolicyRegistry` (+ entry points); `src/gx/rl1/difficulty.py:79-101` `DifficultyRegistry` | Đăng ký theo tên, chặn trùng |
| Executor chọn theo `kind` | `src/gx/run.py:149-154` | dict cứng `{"smoke","rl1"}` + nhánh `if kind == "baseline"` |
| Catalog | `src/gx/catalog.py:91-119` | Chỉ mục run trên HF `tracking.csv`, có optimistic concurrency |
| Queue/GPU | `src/gx/baseline/queue.py`, `src/gx/gpu.py` | Hàng đợi baseline, `GpuScheduler`, resume theo `resume_from` |
| Publish báo cáo | `src/gx/baseline/publish.py:15-77` | Commit + push `REPORT_BASELINE.md` lên nhánh báo cáo |

### 1.2 Entrypoint và config

| Loại | Vị trí |
|---|---|
| Script | `pyproject.toml:8-15`: `gx-run`, `gx-ops`, `gx-push`, `gx-manifest`, `gx-freeze`, `gx-backup`, `gx-report` |
| Không có script | `gx.baseline.publish:main` (`src/gx/baseline/publish.py:80`), `gx.baseline.queue` — gọi bằng `python -m` |
| Workflow | `.github/workflows/ci.yml`, `deploy.yml` (push main), `run-experiment.yml` (dispatch → `gx-ops launch`, dòng 61), `run-status.yml` (dòng 49) |
| YAML | `configs/baseline/queue.yaml`, `configs/codegen/smoke.yaml`, `configs/rl1/{snapshot,synthetic,upload}.yaml` |

### 1.3 Điểm cần chú ý

| Loại | Vị trí | Ghi chú |
|---|---|---|
| SDK ngoài adapter | `src/gx/ops.py:7,48-146` | `subprocess` gọi trực tiếp git/systemctl/sg (không qua `CommandRunner`) |
| SDK ngoài adapter | `src/gx/ops.py:11`, `src/gx/composition.py:7` | Import `MlflowTrackingStore` (composition root thì hợp lệ; `ops.py` thì không) |
| SDK ngoài adapter | `src/gx/baseline/queue.py:30-32` | Queue gọi `default_services()`, `hf_token()` → dính composition |
| Hard-code host | `src/gx/adapters/baseline.py:36` | `http://127.0.0.1:8765/v1/chat/completions` |
| Hard-code host | `src/gx/adapters/baseline_serving.py:99,130,172` | `127.0.0.1:8765` |
| Hard-code host | `src/gx/ops.py:140`; `.github/workflows/run-experiment.yml:53` | MLflow `http://127.0.0.1:5000` |
| Hard-code đường dẫn | `src/gx/baseline/queue.py:50` | `/mnt/thanhkhoi/gx-baseline` |
| Hard-code đường dẫn | `src/gx/ops.py:123` | `~/gx/data/huggingface` |
| Hard-code repo/nhánh | `src/gx/catalog.py:93` `guidelet/experiment-runs`; `src/gx/run.py:92` `guidelet/{module}-{name}`; `src/gx/baseline/queue.py:57-59` và `publish.py:84` nhánh `gpu-shared-scheduling` |
| Hard-code model | `src/gx/baseline/report.py:40-42` | Văn bản nhắc OlympicCoder |
| `typing.Any` | `src/gx/ports.py:5,7` (`Json = dict[str, Any]`) | Lan khắp code qua `Json` |
| `typing.Any` | `src/gx/adapters/baseline.py:13,161` | |
| `typing.Any` | `src/gx/adapters/baseline_hf.py:6,19,48` | `client: Any` |
| `typing.Any` | `src/gx/adapters/huggingface.py:5,15,20` | `client: Any`, trả `Any` |
| `typing.Any` | `src/gx/adapters/mlflow.py:5,14,17,69,78` | `client: Any`, `run: Any` |
| `type: ignore` | — | Không tìm thấy trong `src/` |
| `except` trống / nuốt lỗi | — | Không có `except:` trống. `except Exception` rộng: `src/gx/run.py:113` (ghi `tracking_pending.json`, raise nếu run thành công), `src/gx/baseline/queue.py:246` (bọc rồi raise), `src/gx/adapters/baseline_hf.py:45` (đổi thành `LicenseBlocked`) |

## 2. Đề xuất refactor R-REF (không đổi hành vi, CHƯA làm)

| # | File | Thay đổi | Lý do | Rủi ro |
|---|---|---|---|---|
| R1 | `src/gx/ops.py` | Đưa git/systemctl qua `CommandRunner` | Port hoá, test được bằng fake | Thấp; cần test lệnh y hệt |
| R2 | `src/gx/adapters/baseline.py`, `baseline_serving.py` | Host/port vLLM thành tham số (mặc định giữ `127.0.0.1:8765`) | Chuẩn bị host registry | Thấp |
| R3 | `src/gx/baseline/queue.py:50`, `ops.py:123,140` | Đường dẫn/URI vào config, mặc định giữ nguyên | Bỏ hard-code máy | Thấp; YAML cũ phải parse như cũ |
| R4 | `src/gx/run.py:149-154` | Một `ExecutorRegistry` thay dict + `if baseline` | Thống nhất registry | Thấp–trung bình (import lười) |
| R5 | `src/gx/adapters/{mlflow,huggingface,baseline_hf}.py` | `client: Any` → Protocol hẹp | Giảm `Any` | Thấp; mypy strict bắt lỗi |
| R6 | `src/gx/baseline/queue.py:30-32` | Inject services thay vì gọi `default_services()` | Tách composition | Trung bình (đường chạy A6000) |
| R7 | `publish.py:84`, `queue.py:57` | Bỏ mặc định `gpu-shared-scheduling`, bắt buộc khai báo | Tránh ghi nhầm nhánh tính năng | Trung bình — **đổi hành vi CLI**, cần Hậu duyệt |

## 3. Khoảng trống so với GĐ1–GĐ3

| Mục | Trạng thái | Bằng chứng |
|---|---|---|
| Tracking port | Có một phần | `TrackingStore` chỉ có MLflow (`adapters/mlflow.py`); chưa có Composite, TensorBoard; HF chỉ qua `RunCatalog` (`catalog.py`), không phải adapter tracking |
| Host registry | Chưa có | Host cứng 127.0.0.1 (mục 1.3); SSH host nằm trong secrets workflow |
| Khung giờ cấm | Chưa có | Không thấy code/config giờ cấm |
| Hợp đồng resume | Có một phần | `queue.py:54,62-77` resume baseline theo `resume_from`; `run.py` có `--mlflow-run-id` nhưng không có hợp đồng chung |
| Runner module | Có một phần | `RunLifecycle` (`run.py:38`), nhưng chọn executor bằng dict cứng (`run.py:149`) |
| Model registry | Có một phần | `BackendRegistry` cho backend; danh sách model chỉ trong `configs/baseline/queue.yaml` |
| Metric registry | Chưa có | Metric là `dict[str, float]` tự do (`ports.py:8`) |
| Sweep | Chưa có | Có `sensitivity_scales`, `objective_lambdas` trong `config.py` cho RL1, không có sweep chung |
| Bảng xếp hạng | Có một phần | `tracking.csv` trên HF + `REPORT_BASELINE.md` (bảng M1/M2); chưa có leaderboard chung |

## 4. Phân chia KC-1 → KC-5 đề xuất

| KC | Phạm vi | File dự kiến | Test thêm | Điều kiện DUYỆT |
|---|---|---|---|---|
| KC-1 | R-REF R1–R5 (không đổi hành vi) | `ops.py`, `adapters/*`, `run.py`, `queue.py` (chỉ tham số hoá) | Fake `CommandRunner` cho ops; test mặc định host/path không đổi | 3 lệnh kiểm xanh, số test ≥ baseline, diff < 600 dòng |
| KC-2 | Tracking: `CompositeTracking` + adapter TensorBoard + HF | `ports.py`, `adapters/tensorboard.py`, `adapters/hf_tracking.py`, `composition.py`, `pyproject.toml` | Contract test chung cho mọi `TrackingStore` (`tests/contracts.py`) | MLflow vẫn mặc định; Composite lỗi một nhánh có chính sách rõ |
| KC-3 | Host registry + khung giờ cấm | `src/gx/hosts.py`, `configs/hosts.yaml`, `gpu.py` | Test giờ cấm theo múi giờ, host không tồn tại | Không chạm workflow/secrets |
| KC-4 | Hợp đồng resume + runner module + model/metric registry | `run.py`, `src/gx/registry.py`, `baseline/queue.py` | Test resume idempotent, trùng tên registry | Resume baseline cũ vẫn chạy |
| KC-5 | Sweep + bảng xếp hạng | `src/gx/sweep.py`, `src/gx/leaderboard.py`, `report.py` | Test sinh tổ hợp, xếp hạng ổn định | Chỉ đọc catalog, không ghi nhánh git |

## 5. Baseline test

Chạy trên `044b287`, `uv 0.13.7`, Windows:

| Lệnh | Kết quả |
|---|---|
| `uv run ruff check .` | `All checks passed!` |
| `uv run mypy --strict src tests/fakes.py ...` (đúng danh sách CI, `.github/workflows/ci.yml:17`) | `Success: no issues found in 54 source files` |
| `uv run pytest -q` | **122 passed**, 0 skipped, 0 failed, **10.48s** |

Sau khi chạy, `git status` không có file tracked nào bị đổi (kể cả `uv.lock`).

## 6. Nhánh `gpu-shared-scheduling`

7 commit trên `origin/main..origin/gpu-shared-scheduling`:

```
97ad872 report: baseline state:blocked (be4bdb36)
8d38391 Record native sampler resume waiting for GPU capacity
345894f report: baseline state:blocked (cd95a0bd)
61c1e54 Record frozen queue resume and preparation-only failures
5bfacd6 report: baseline model:3 (04f85d22)
b17dffb report: baseline model:2 (04f85d22)
f448c21 report: baseline model:1 (04f85d22)
```

`git diff --stat origin/main...origin/gpu-shared-scheduling`:

```
 REPORT_BASELINE.md | 61 +++++++++++++++++++++++++++++++++++++++++++++++-------
 1 file changed, 53 insertions(+), 8 deletions(-)
```

Nội dung khác biệt:
- Trạng thái `Chờ merge/deploy...` → `blocked`; khối cấu hình đóng băng `{}` → revision HF của `open-r1/codeforces`, `guidelet/eval-codegen-v1@c68defd`, `guidelet/eval-hint-v1@7c93f21`.
- Thêm cột "Ghi chú" cho bảng M1/M2 và TSV.
- "Model bỏ qua / bị chặn": 2 dòng `KV_CACHE_INSUFFICIENT` (Qwen/Qwen2.5-Coder-7B-Instruct và Hạ tầng/dataset, `vllm-attempt-1.log`).
- "Lịch sử trước khi sửa môi trường": 3 dòng SKIPPED (lỗi ninja, `vllm-attempt-2.log`) và 1 dòng BLOCKED `MODEL_FAILURE` (codegen Qwen2.5-Coder-7B).
- Queue run ID (8 ký tự đầu): `04f85d22`, `cd95a0bd`, `be4bdb36`.

Ai ghi commit "report: baseline ...":
- **Không phải workflow GitHub.** `.github/workflows/*` không có `git commit`/`git push` (`run-experiment.yml:13-14` chỉ `contents: read`).
- Commit sinh bởi `src/gx/baseline/publish.py:48-61` (message dòng 54, push `HEAD:refs/heads/{branch}` dòng 61), chạy bởi monitor trên máy chạy với credential git cục bộ (docstring dòng 1-5).
- Lý do vào nhánh tính năng: mặc định `--branch gpu-shared-scheduling` (`publish.py:84`), `report_branch` mặc định (`src/gx/baseline/queue.py:57-59`) và khai báo trong `configs/baseline/queue.yaml:139`. Code chủ động cấm `main`/`master` (`publish.py:18-19`).
- 2 commit "Record ..." (`8d38391`, `61c1e54`) không mang tiền tố đó; nguồn chưa xác minh.

> **Cần sửa ở KC sau (KC-0 không sửa):** nhánh đích mặc định của `publish_reports` đang hard-code `gpu-shared-scheduling` tại `src/gx/baseline/publish.py:84`, `src/gx/baseline/queue.py:57-59`, `configs/baseline/queue.yaml:139`.

Worktree và `.gitignore`:
- `.tools/` đã được ignore: `.gitignore:18: .tools/`.
- `git worktree list` (không gỡ worktree nào):

```
D:/Github/guidelet-experiments                                 044b287 [survey-shared-framework]
D:/Github/guidelet-experiments/.tools/baseline-codegen-hint    c10ec77 [baseline-codegen-hint]
D:/Github/guidelet-experiments/.tools/baseline-native-sampler  a047e8d [baseline-native-sampler]
D:/Github/guidelet-experiments/.tools/baseline-serving-path    3891085 [baseline-serving-path]
D:/Github/guidelet-experiments/.tools/deploy-review            a3ef7fd [deploy-a6000]
D:/Github/guidelet-experiments/.tools/framework-review         d1cc3b6 [experiment-framework]
D:/Github/guidelet-experiments/.tools/gpu-shared-scheduling    97ad872 [gpu-shared-scheduling]
```

Muốn xóa nhánh nào đang gắn worktree thì phải gỡ worktree đó trước.

Phương án (KHÔNG tự thực hiện):

| PA | Cách làm | Ưu | Nhược |
|---|---|---|---|
| (a) | PR riêng đưa `REPORT_BASELINE.md` bản nhánh vào main | Main phản ánh trạng thái mới nhất | Main chứa trạng thái `blocked` tạm thời; publish sau vẫn ghi vào nhánh tính năng |
| (b) | Lưu bản nhánh thành `docs/reports/baseline-<ngày>-blocked.md`, giữ `REPORT_BASELINE.md` main | Giữ lịch sử, không ghi đè | Hai nguồn sự thật; cần quy ước tên |
| (c) | Giữ nhánh, không đưa vào | Không đụng main | Thông tin KV cache/ninja chỉ nằm trên nhánh, dễ thất lạc |

Nhánh có thể xóa (chỉ liệt kê, không xóa):
- Remote đã merge vào `origin/main`: `origin/baseline-codegen-hint`, `origin/baseline-serving-path`.
- Local không còn remote (cần Hậu xác nhận đã merge/bỏ): `codex/v0-deploy`, `codex/v1-framework`, `codex/v2-rl1`, `deploy-a6000`, `experiment-framework`, `fix-deploy-bundle`, `rl1-learner-simulator`.

## 7. Câu hỏi mở cho Hậu

1. Chọn phương án (a)/(b)/(c) cho `REPORT_BASELINE.md` bản `gpu-shared-scheduling`?
2. Nhánh đích báo cáo về sau: giữ `gpu-shared-scheduling` hay nhánh báo cáo riêng (R7 đổi mặc định)?
3. Tracking Composite: lỗi TensorBoard/HF làm hỏng run hay chỉ cảnh báo (như `tracking_pending.json`)?
4. Khung giờ cấm: theo múi giờ nào, cấu hình theo host hay toàn cục?
5. Có cho phép xóa các nhánh liệt kê ở mục 6 không (Hậu tự xóa)?

