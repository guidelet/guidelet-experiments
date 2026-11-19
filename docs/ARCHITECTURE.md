# Kiến trúc và rà design pattern

## Dependency inversion / Adapter

`gx.ports` sở hữu Protocol Tracking, TrackingFactory, TrackingStore, Hub, Storage,
Runtime và CommandRunner. Domain/run/catalog chỉ dùng contract. Production composition
ở `gx.composition`: MlflowTrackingStore, HuggingFaceAdapter, LocalStorage, LocalRuntime,
SubprocessRunner. SDK MLflow/HF chỉ được import trong adapters/, không trong lifecycle,
catalog, backup, data hoặc CLI logic. JSON mở dùng Json=dict[str,Any] có chủ đích tại
serialization/SDK boundary; dữ liệu nghiệp vụ có config Pydantic và dataclass RunRecord.

Tracker là facade cài Tracking, dùng TrackingStore thay vì global fluent MLflow state.
Các adapter có dependency injection ở SDK boundary; không tìm token từ nguồn khác.
FakeStore/FakeHub/FakeStorage/FakeRuntime cài cùng interface. FakeStorage ghi trong thư mục
test cô lập để kiểm artifact thực; không patch module, SDK hoặc môi trường process.
`tests/contracts.py` kiểm structural conformance bằng mypy cùng source trong CI.

## Template Method

`RunLifecycle.run` được đánh dấu final, kiểm config/dirty/dataset → tạo run mới → lineage
→ work hook → metrics/artifacts → hub → terminate → catalog → completion event.
SmokeRun chỉ cài work; subclass executor không lặp lại lifecycle. Nếu execution lỗi,
ghi failed event và terminate FAILED; nếu catalog lỗi, thêm tracking_pending, không sửa
file có sẵn. Parent kiểm trước work. Có recovery CSV/XLSX từ cả MLflow lẫn HF qua gx-report.
Tạo máy/lineage trước mở tracker để tránh bỏ lại tracker RUNNING khi thu thông tin máy lỗi.

## Storage / concurrency

LocalStorage mở JSON/text bằng x, mkdir exist_ok=False; không dùng update/overwrite cho
run artifacts. HF catalog là index dẫn xuất có một dòng/run, optimistic concurrency theo
parent_commit. Conflict phải đọc lại và merge theo run ID; không blind overwrite CSV.
Metadata JSON MLflow là nguồn phục dựng; output report mới không ghi đè output cũ.

## Strategy / Registry

NonePolicy, RandomPolicy, HeuristicPolicy, WhatPolicy đều cài Policy Protocol (static contracts).
PolicyRegistry tạo từ PolicySpec trong YAML, không switch if/elif theo tên policy. Thêm policy
bằng registry.register hoặc package entry point group gx.rl1.policies, không sửa class/factory cũ.
Không import module tùy ý từ YAML. Test custom Strategy đăng ký mới kiểm đường mở rộng.
Policy không biết MLflow, HF hoặc storage. RL1Run chỉ override work của RunLifecycle.
Gymnasium boundary dùng generic obs/action và cast Space đã có validation runtime;
không ignore_errors/exclude src, không nới strict để bỏ lỗi. Pandas dùng stubs khóa trong uv.lock.
Objective là AC_rate−lambda×mean_hint; sensitivity lambda tính paired per-seed, không lấy
SD AC trừ SD hint. Giữ common random numbers; thêm objective không đổi simulator cũ.

### Strategy / Registry ở Judge (`src/gx/modules/judge/`)

- Port `Rubric` (`src/gx/modules/judge/ports.py`) định nghĩa hợp đồng chiến lược chấm:
  `rubric_id`, `prompt_version`, `criteria`, `json_schema()`, `prompt_hash()`,
  `build_messages(item) -> list[ChatMessage]` và `parse(raw, item) -> JudgeVerdict`
  (ném `JudgeParseError`, ghi nhận bản thô, không sửa ngầm).
- `RubricRegistry` kế thừa `Registry[Rubric]` (`src/gx/modules/judge/rubrics.py`), đăng ký theo
  `rubric_id` (tương tự `PolicyRegistry`, không switch `if/elif`). Cài sẵn `BaremV14Rubric`
  (`rubric_id="barem-v1.4"`, trích mục Template, B1, B2, B3, Bảng tra ký hiệu đề; không đưa B4);
  điểm mở rộng `lak-hint` để mở rộng sau mà không sửa code cũ.
- Domain (`models.py`, `ports.py`, `rubrics.py`, `engine.py`) thuần nghiệp vụ, không import
  vLLM, HTTP, file, CSV hay YAML. Mọi I/O (`JsonlItemSource`, `HumanLabelCsv`, `FileJudgeResultSink`,
  `FilePauseSignal`, `ManagedVllmJudgeClient` tái sử dụng `ManagedVllm`/`stop_owned_process`,
  `NvidiaVramVerifier`) nằm trong `adapters.py` và được lắp ráp tại `gx.composition`.
- `JudgeRun` chỉ override `work` của `RunLifecycle` (Template Method) và dùng `CompositeTrackingStore`,
  `JsonStateStore`, `BlackoutGuard` đã có để pause/resume theo ranh giới bài và khung giờ cấm.

## Rà và kiểm bắt buộc

- `mypy --strict src tests/fakes.py tests/contracts.py`, không ignore_errors/exclude src.
- Chỉ không theo nội bộ SDK ngoài (MLflow/HF/XLSX, SciPy/sklearn thiếu stubs); không giảm strict ứng dụng.
- Tests cũ giữ các trường hợp kiểm, đổi dependency patch sang fake structural interface.
- Tests catalog kiểm parent/delta, run uniqueness, CAS conflict và rebuild từ hai nguồn/XLSX.
- GitHub main đã bật required check cpu, strict up-to-date và enforce_admins; CI lỗi chặn merge.
- Merge vẫn cần Hậu gửi MERGE <PR>; chưa PR nào được tự merge.
