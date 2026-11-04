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

## Strategy (PR simulator kế tiếp)

Mỗi policy sẽ cài Policy Protocol; Registry tạo từ YAML/entry point, không nhánh if/elif
trong factory. Không đặt SDK tracking/hub hoặc filesystem IO trong policy.

## Rà và kiểm bắt buộc

- `mypy --strict src tests/fakes.py tests/contracts.py`, không ignore_errors/exclude src.
- Chỉ không theo nội bộ các SDK ngoài ở adapter boundary (MLflow/HF/XLSX); không giảm strict ứng dụng.
- Tests cũ giữ các trường hợp kiểm, đổi dependency patch sang fake structural interface.
- Tests catalog kiểm parent/delta, run uniqueness, CAS conflict và rebuild từ hai nguồn/XLSX.
- GitHub main đã bật required check cpu, strict up-to-date và enforce_admins; CI lỗi chặn merge.
- Merge vẫn cần Hậu gửi MERGE <PR>; chưa PR nào được tự merge.
