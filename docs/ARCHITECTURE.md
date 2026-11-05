# Kiến trúc

Dependency direction: application → `gx.ports` ← infrastructure adapters.
`TrackingStore`, `CommandRunner` là structural `typing.Protocol`.
`MlflowTrackingStore`, `SubprocessRunner` thực thi contract; SDK MLflow chỉ ở `adapters/mlflow.py`.
Tests GPU dùng FakeCommands cùng contract, không patch SDK hoặc subprocess.
Framework kế tiếp mở rộng ports tracking/hub/storage, Template Method lifecycle và Strategy policies.

`mypy --strict src` kiểm toàn bộ source, không bỏ qua module ứng dụng.
Chỉ import SDK MLflow được coi dynamic ở adapter boundary vì SDK kéo cây import rất lớn;
không dùng `ignore_errors` hoặc bỏ strict cho code ứng dụng.
CI/cpu phải là required status check trong bảo vệ main; cấu hình GitHub được kiểm khi đăng nhập.
Merge cần lệnh `MERGE <PR>` của Hậu, đúng thứ tự deploy → framework → simulator.
