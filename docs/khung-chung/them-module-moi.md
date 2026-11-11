# Hướng dẫn thêm module mới vào khung chung (`gx.framework`)

Tài liệu này mô tả đầy đủ quy trình mở rộng khung thực nghiệm chung (`src/gx/framework/`) cho một module mới (ví dụ `m1`, `m2`, `m3`), gồm 6 mục:
1. Thêm metric chất lượng (Strategy, đăng ký `MetricRegistry`, khai báo YAML)
2. Thêm benchmark (định dạng dữ liệu, adapter, cách ghi revision)
3. Thêm metric performance và dùng lại metric chung
4. Thêm model vào `configs/models.yaml` và chạy sweep
5. Lệnh chạy smoke, lệnh mở TensorBoard, nơi xem kết quả trên Hugging Face, bật sink bằng biến môi trường
6. Quy định dùng chung máy chủ A6000 (khung giờ cấm, lề dừng, cô lập process, chạy qua workflow)

---

## Kiến trúc & hướng phụ thuộc

```
src/gx/modules/<tên>/__init__.py   --->   src/gx/framework/ (runner, models, metrics, sweep, leaderboard)
              ^                                         ^
              |                                         |
              +--------- src/gx/composition.py ---------+
                                    |
                                    v
                          src/gx/adapters/*
```

- **Khung chung (`src/gx/framework/`)**: Không bao giờ import từ `src/gx/modules/` hay `src/gx/adapters/`.
- **Module (`src/gx/modules/<tên>/__init__.py`)**: Định nghĩa `ModuleSpec` và hàm `register(registry: ModuleRegistry) -> None`.
- **Composition Root (`src/gx/composition.py`)**: Nạp danh sách module được bật qua `load_module_registry(enabled_modules)` và nối với các adapter thật (`src/gx/adapters/`).

---

## 1. Thêm metric chất lượng

### 1.1 Vị trí code metric riêng của module

Khung chung (`src/gx/framework/metrics.py`) chỉ giữ các metric hiệu năng chung (`mean_seconds`, `mean_output_tokens`, `mean_tokens`, `peak_vram_mib`) và các công cụ thống kê (`wilson` tại `src/gx/framework/stats.py`, `paired_bootstrap_ci` tại `src/gx/framework/leaderboard.py`).

Mọi metric chất lượng đặc thù của từng module phải được đặt tại module tương ứng:
- Ví dụ M1: `src/gx/modules/m1/metrics.py` (chứa `CodegenQualityMetric`, `compute_codegen_metrics`, `register_m1_metrics`).
- Baseline: `src/gx/baseline/metrics.py` (chứa `HintQualityMetric`, `compute_hint_metrics`, `register_baseline_metrics`).

### 1.2 Giao diện `MetricStrategy` (`src/gx/framework/metrics.py`)

Mọi metric trong khung đều tuân theo Protocol `MetricStrategy`:

```python
from collections.abc import Sequence
from gx.framework.metrics import MetricKind, MetricRegistry, MetricSpec
from gx.ports import Json, Metrics


class CustomQualityMetric:
    name = "custom_accuracy"
    kind: MetricKind = "quality"

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("custom_accuracy requires at least one row")
        passed = sum(float(r.get("score", 0.0)) >= self.threshold for r in rows)
        return {
            "custom_accuracy_count": float(passed),
            "custom_accuracy": passed / len(rows),
        }
```

### 1.3 Đăng ký vào `MetricRegistry`

Đăng ký qua `Registry[T]` dùng chung (`MetricRegistry` kế thừa `Registry[MetricFactory]` tại `src/gx/framework/metrics.py`):

```python
def register_custom_metrics(registry: MetricRegistry) -> None:
    registry.register(
        "custom_accuracy",
        lambda spec: CustomQualityMetric(
            threshold=float(spec.parameters.get("threshold", 0.5))
        ),
    )
```

### 1.4 Khai báo trong YAML và khi nào chỉ cần sửa YAML

- **Khi chỉ cần sửa YAML (không cần viết code mới)**:
  - Khi dùng lại các `MetricStrategy` đã đăng ký sẵn trong `default_metric_registry()` (`codegen_quality`, `pass_at_1`, `hint_quality`, `mean_seconds`, `mean_output_tokens`, `mean_tokens`, `peak_vram_mib`), hoặc chỉ thay đổi tham số `parameters` của một Strategy đã hỗ trợ tham số hóa qua `MetricSpec`.
  - Ví dụ trong file cấu hình run (`configs/m1/smoke.yaml`):
    ```yaml
    metrics:
      - codegen_quality
      - mean_output_tokens
      - mean_seconds
      - peak_vram_mib
    ```
  - Hoặc danh sách `MetricSpec` có tham số (đọc qua `load_metric_specs(path)`):
    ```yaml
    metrics:
      - name: custom_accuracy
        parameters:
          threshold: 0.75
    ```
- **Khi cần viết lớp Strategy mới**: Khi module có công thức chấm đặc thù mới chưa có trong `MetricRegistry`.

---

## 2. Thêm benchmark

### 2.1 Định dạng dữ liệu và tính bất biến

- Mọi dataset đánh giá chính thức phải được đóng băng (freeze) lên Hugging Face private dataset repo (ví dụ `guidelet/eval-codegen-v1`, `guidelet/eval-hint-v1`) kèm `manifest.json` chứa danh sách file, kích thước và `sha256` (`src/gx/data.py`).
- Mọi tham chiếu dataset trong cấu hình bắt buộc ghi đầy đủ **revision 40 ký tự hex SHA** (`dataset_revision` trong `ModuleRunSpec` hoặc `dataset.revision` trong `ExperimentConfig`). Tuyệt đối không dùng tên nhánh động như `main`.

### 2.2 Adapter nguồn dữ liệu và đăng ký vào `ModuleSpec`

1. Nếu benchmark lấy từ nguồn ngoài mới (ví dụ LeetCode B2 hoặc dữ liệu M3), cài đặt port đọc dữ liệu trong module và đặt phần gọi SDK/HTTP/file định dạng riêng ở `src/gx/adapters/`, sau đó tiêm qua `src/gx/composition.py`.
2. Đóng băng snapshot bằng CLI:
   ```bash
   uv run gx-freeze <thư_mục_snapshot> --repo guidelet/<tên_benchmark>
   ```
   Lệnh trả về `revision=<40-hex-sha>` và `url=...`.
3. Khai báo tên benchmark trong `ModuleSpec.benchmarks` tại `src/gx/modules/<tên>/__init__.py`:
   ```python
   ModuleSpec(
       name="m1",
       owner="Hậu",
       benchmarks=("eval-codegen-v1",),
       metrics=("codegen_quality", "pass_at_1", "mean_output_tokens", "mean_seconds", "peak_vram_mib"),
       primary_metric="pass_at_1",
       executor_factory=...,
   )
   ```
   Nếu `ModuleRunSpec.benchmark` không nằm trong `ModuleSpec.benchmarks`, `ModuleRunner.run()` sẽ từ chối ngay trước khi chạy.

---

## 3. Thêm metric performance và dùng metric chung

### 3.1 Các metric performance dùng chung trong khung (`src/gx/framework/metrics.py`)

Khung cung cấp sẵn các `MetricStrategy` có `kind = "performance"`:
- `mean_seconds` (bí danh `latency`): thời gian phản hồi trung bình mỗi đề (`seconds`).
- `mean_output_tokens` (bí danh `tokens`): số token sinh trung bình mỗi đề (`tokens`, kiểu `int` chia tổng số đề).
- `mean_tokens`: số token trung bình kiểu `float`.
- `peak_vram_mib` (bí danh `peak_vram`): đỉnh VRAM (MiB) cao nhất quan sát được qua các đề (`peak_vram_mib`).

### 3.2 Tự động phân loại `quality.json` và `performance.json` khi đồng bộ Hugging Face

- Khi `build_composite_store()` trong `src/gx/composition.py` khởi tạo `HuggingFaceTrackingSink`, nó truyền `metric_kinds=metrics_reg.kind_lookup()` từ `MetricRegistry` vào `HuggingFaceTrackingSink` (`src/gx/adapters/hf_tracking.py`).
- Mọi metric có `kind == "performance"` trong `MetricRegistry` tự động được tách vào `metrics/performance.json`; các metric chất lượng (`kind == "quality"`) nằm trong `metrics/quality.json`.
- Nếu cần thêm một metric hiệu năng mới, chỉ cần đặt `kind: MetricKind = "performance"` trên lớp Strategy và đăng ký vào `MetricRegistry`.

---

## 4. Thêm model và chạy sweep

### 4.1 Đăng ký model vào `configs/models.yaml` (`src/gx/framework/models.py`)

Hiện tại `configs/models.yaml` để `models: []`. Chỉ thêm model vào `configs/models.yaml` khi đã có revision 40-hex do Hậu cung cấp (tuyệt đối không bịa SHA hay dùng nhánh động như `main`).

Mỗi mục trong `configs/models.yaml` được kiểm tra nghiêm ngặt bởi `ModelEntry` (`StrictModel`):
- `model_id`: định danh repo/model (không rỗng).
- `revision`: bắt buộc là chuỗi **40 ký tự hex thường** (`^[0-9a-f]{40}$`).
- `serving_mode`: chế độ phục vụ (ví dụ `vllm`, `snapshot`, `synthetic`, `none`).
- `quantization`: bắt buộc khai báo tường minh (`bitsandbytes`, `fp8`, hoặc `none` khi đã chốt không lượng tử hóa). Trường này không có giá trị mặc định trong code và tuyệt đối không được điền "none" khi chưa chốt.
- `license_gate`: `bool` hoặc chuỗi mô tả trạng thái điều khoản license.

Ví dụ mẫu khi thêm model mới (các trường chưa chốt ghi rõ `"<chưa chốt>"`):

```yaml
models:
  - model_id: <org/model-name>
    revision: <40_hex_sha_do_Hậu_cung_cấp>
    serving_mode: vllm
    quantization: <chưa chốt>  # bắt buộc khai báo khi chốt: bitsandbytes | fp8 | none
    license_gate: false
```

### 4.2 Tham số sinh (`generation`) và tính bắt buộc

Code nghiệp vụ tuyệt đối không chứa giá trị mặc định cho tham số sinh (`temperature`, `top_p`, `max_tokens`, `seed`). Module executor đọc trực tiếp từ mục `generation` của file cấu hình run (`ModuleRunSpec`). Thiếu bất kỳ khóa nào hoặc giá trị để trống/chưa chốt, runner sẽ báo lỗi rõ ràng ngay lập tức. Trong file cấu hình mẫu (`configs/m1/smoke.yaml`), các giá trị này để trống với ghi chú `# chưa chốt`.

### 4.3 Khai báo và chạy Sweep (`src/gx/framework/sweep.py`)

Sweep đọc danh sách `models` (từ `ModelRegistry`) nhân tích Đề-các với lưới tham số `grid`, sinh danh sách `ModuleRunSpec` có `sweep_run_id` ổn định (`canonical_hash` 12 ký tự đầu của nội dung cấu hình), chạy tuần tự qua `ModuleRunner` và tự động bỏ qua các tổ hợp đã `FINISHED` khi resume (`JsonStateStore`):

```yaml
module: m1
name_prefix: m1-grid
run_kind: exploratory
prompt_version: m1-v1
benchmark: eval-codegen-v1
dataset_repo: guidelet/eval-codegen-v1
dataset_revision: c68defd4142fc5461199e1179f2559b4ae47b1ec
seed: 42
models:
  - open-r1/codeforces
grid:
  temperature: [<chưa chốt>]
  max_tokens: [<chưa chốt>]
generation:
  top_p: <chưa chốt>
metrics:
  - codegen_quality
  - mean_seconds
enabled_modules:
  - m1
```

> **Lưu ý về thẻ bắt buộc (`RequiredRunTags`)**: Mọi run đi qua `ModuleRunner` bắt buộc có đủ 6 trường `model_id`, `revision` (40 hex), `serving_mode`, `prompt_version`, `module`, `run_kind` (`smoke` | `exploratory` | `baseline` | `finetune`). Thiếu bất kỳ trường nào thì `validate_required_tags()` báo lỗi `ValueError` ngay trước khi chạy.

> **Lưu ý về Bảng xếp hạng (`src/gx/framework/leaderboard.py`)**:
> - Chỉ nhận các run có `status == "FINISHED"` và `run_kind` thuộc `{"baseline", "finetune"}` (tự động loại `smoke` và `exploratory`).
> - Chỉ xếp chung các run có **cùng tập dữ liệu** (`dataset_repo` + `dataset_revision`) và **cùng tham số sinh** (`generation_signature`).
> - So sánh với mốc tham chiếu bằng **khoảng tin cậy 95% bootstrap ghép cặp 10.000 lần** (`paired_bootstrap_ci`, seed cố định `42`) trên chênh lệch metric chính theo từng đề; kết luận `"tốt hơn rõ rệt"` khi khoảng không chứa `0` (`ci_low > 0`), không áp ngưỡng chênh lệch tối thiểu. Cột `Latency (s/đề)` tách riêng.

---

## 5. Lệnh chạy smoke, mở TensorBoard, xem kết quả trên HF và biến môi trường

### 5.1 Chạy smoke cục bộ

- Chạy smoke qua entrypoint `gx-run`:
  ```bash
  uv run gx-run --config configs/codegen/smoke.yaml --allow-dirty
  ```
- Hoặc nạp cấu hình smoke của module M1 (`configs/m1/smoke.yaml`, số đề cấu hình qua `max_problems`) và chạy qua `ModuleRunner`:
  ```python
  from gx.composition import default_services, load_module_registry
  from gx.framework.models import load_model_registry
  from gx.framework.runner import ModuleRunner, load_module_run_spec

  spec = load_module_run_spec("configs/m1/smoke.yaml")
  models = load_model_registry("configs/models.yaml")
  model_entry = models.get(spec.model_id)
  modules = load_module_registry(spec.enabled_modules)
  runner = ModuleRunner(default_services(), modules)
  runner.run(
      spec,
      resolved_revision=model_entry.revision,
      resolved_serving_mode=model_entry.serving_mode,
  )
  ```

### 5.2 Bật các nhánh tracking phụ (TensorBoard & Hugging Face) bằng biến môi trường

`MLflow` (`MlflowTrackingStore`) luôn là store chính. Hai nhánh phụ (`TensorBoardSink` và `HuggingFaceTrackingSink`) được cấu hình qua biến môi trường đọc bởi `tracking_config_from_env()` trong `src/gx/composition.py`:

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `MLFLOW_TRACKING_URI` | *(bắt buộc khi chạy thật)* | URI của MLflow store chính |
| `GX_RUNS_DIR` | `runs` | Thư mục gốc lưu dữ liệu run cục bộ |
| `GX_TRACKING_TENSORBOARD` | `false` (`0`) | Đặt `1` / `true` để bật ghi event TensorBoard tại `<runs_dir>/<run_id>/runs/` |
| `GX_TRACKING_HF_SYNC` | `false` (`0`) | Đặt `1` / `true` để bật đồng bộ lên Hugging Face private repo |
| `GX_TRACKING_HF_SYNC_EVERY` | `0` | Số lần gọi `metrics()` giữa mỗi lần đồng bộ HF (`0` = chỉ đẩy khi `terminate`) |
| `GX_TRACKING_HF_MAX_RETRIES` | `3` | Số lần thử lại tối đa khi đồng bộ HF gặp lỗi mạng tạm thời |
| `GX_TRACKING_PERFORMANCE_KEYS` | `""` | Danh sách key performance bổ sung (phân cách bằng dấu phẩy), cộng thêm vào các key `kind == "performance"` từ `MetricRegistry` |

Nếu TensorBoard hoặc HF lỗi, `CompositeTrackingStore` (`src/gx/tracking_composite.py`) chỉ ghi cảnh báo (`logging.warning`) và lưu tác vụ chưa đẩy vào `<runs_dir>/tracking_sinks_pending.json` để đẩy bù ở lần sau, không làm hỏng run.

### 5.3 Mở TensorBoard và nơi xem kết quả trên Hugging Face

- **Mở TensorBoard**:
  ```bash
  uv run tensorboard --logdir runs/<run_id>/runs
  ```
- **Nơi xem kết quả trên Hugging Face**:
  - **Chỉ mục toàn bộ các run (`RunCatalog`)**: Dataset private `guidelet/experiment-runs` (file `tracking.csv`). Có thể xuất ra báo cáo/bảng tính qua `uv run gx-report --output report.xlsx` (hoặc đồng bộ các mục chờ bằng `uv run gx-report --sync`).
  - **Chi tiết từng run từ `HuggingFaceTrackingSink`**: Repo private `guidelet/<module>-<name>` (do `run_repo_name(module, name)` trong `src/gx/hub.py` định nghĩa), trên nhánh cố định `tracking-<run_id>`, gồm:
    - `runs/`: thư mục chứa file event TensorBoard (`events.out.tfevents.*`)
    - `metrics/quality.json`: các metric chất lượng (`kind == "quality"`)
    - `metrics/performance.json`: các metric hiệu năng (`kind == "performance"`)
    - `config.yaml`: cấu hình của run
    Tag `hf_tracking_commit` trên MLflow lưu commit SHA tương ứng của nhánh `tracking-<run_id>`.

---

## 6. Quy định dùng chung máy chủ A6000

1. **Khung giờ cấm (`configs/hosts.yaml` & `src/gx/hosts.py`)**:
   - Múi giờ chuẩn: `Asia/Ho_Chi_Minh`.
   - Trên host `a6000`, khung giờ cấm cố định là **06:00–12:00** mỗi ngày.
   - `gx-ops launch` (`src/gx/ops.py`) kiểm tra `BlackoutPolicy.is_blocked(host, now)` trước khi khởi chạy; nếu đang trong khung cấm sẽ từ chối ngay (trừ khi có cờ khẩn cấp `--ignore-blackout`).
2. **Lề dừng tự động (`stop_margin_minutes` & `BlackoutGuard` tại `src/gx/resume.py`)**:
   - Mỗi host cấu hình `stop_margin_minutes` trong `configs/hosts.yaml` (giá trị chính thức: `<chưa chốt>`, hiện đặt dự kiến trong `configs/hosts.yaml`).
   - Ở mỗi ranh giới đơn vị công việc (mỗi đề hoặc mỗi lô theo `checkpoint_every`, cũng như trong vòng chờ GPU trước khi nạp model), `BlackoutGuard.checkpoint(save, release, reload)` kiểm tra `now >= deadline(host) - stop_margin_minutes`.
   - Khi chạm lề dừng: lưu trạng thái nguyên tử (`JsonStateStore` / `atomic_write_json`), giải phóng hoàn toàn GPU/model đang giữ (`release`), gắn tag `pause_state=paused` và `paused_until=<ISO>` vào `TrackingStore`, ngủ tới `next_allowed(host)` (12:00 `Asia/Ho_Chi_Minh`), kiểm tra lại đồng hồ rồi mới nạp lại (`reload`) và gắn `pause_state=resumed`.
   - Không bao giờ ngắt giữa chừng một lần sinh hoặc một lượt chấm của đề đang chạy.
3. **Không động vào process của người khác**:
   - Tuyệt đối không gửi tín hiệu (`kill`, `SIGTERM`, `SIGKILL`) hoặc can thiệp vào bất kỳ PID nào không do chính phiên hiện tại tạo ra (`src/gx/adapters/owned_process.py`).
   - Ngân sách VRAM (`vram_budget_gb`: `<chưa chốt>`, lượng tử hóa: `<chưa chốt>`, tham số sinh: `<chưa chốt>`) phải được khai báo tường minh trong YAML; `GpuScheduler` chỉ đọc `nvidia-smi` và `ps` ở chế độ chỉ đọc để chờ đủ VRAM trống và chờ các PID trong `wait_for_pids` kết thúc.
4. **Chỉ chạy qua GitHub Actions workflow**:
   - Không chạy thực nghiệm thủ công qua SSH trực tiếp vào A6000.
   - Mọi thực nghiệm trên A6000 phải được đẩy qua PR, duyệt merge vào `main`, deploy qua `.github/workflows/deploy.yml` và khởi chạy qua `.github/workflows/run-experiment.yml` (`gx-ops launch`), kiểm tra trạng thái qua `.github/workflows/run-status.yml` (`gx-ops status`).

