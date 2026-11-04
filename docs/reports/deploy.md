# Deploy A6000 — chờ review/merge và smoke thật

PR: https://github.com/hauuto/guidelet-experiments/pull/1

Đã đổi hoàn toàn sang ubuntu-latest + SSH/environment A6000 theo mẫu guidelet-data-system.
Bootstrap chỉ thư mục/uv/Python/MLflow/linger, không Actions runner hoặc registration token.
Workflow deploy chuyển Git bundle đúng SHA, kiểm GPU/test và ghi DEPLOYED_COMMIT;
launch tạo systemd unit tách job, giữ GPU lock, source riêng; status đọc unit/log/metrics.
Main guard, pinned known_hosts, secret chỉ file mode 600/stdin; không sửa source trực tiếp remote.

Rà design pattern: TrackingStore/CommandRunner Protocol; MLflow/Subprocess Adapter;
fake command tests, src đầy đủ type hints và mypy strict trong required CI/cpu.
Validation: 11 tests pass in 3.30s; mypy strict 7 source files; ruff pass;
5 YAML parsed, 9 shell bodies và bootstrap bash -n pass; tất cả jobs ubuntu-latest.

Đã SSH kiểm GPU A6000/driver 580.178.04; Hậu bật linger. Deploy public key đã gửi;
private key và known_hosts chỉ ở .tools ignored, Hậu tự dán 5 environment secrets SSH.
Bootstrap mới đã chạy thành công: uv 0.13.7, Python 3.12.16, MLflow health OK, linger=yes.
Deploy/smoke qua workflow và HF URL thật còn chờ MERGE #1. Không merge nếu Hậu chưa MERGE #1.
OPS_LOG.md có lệnh vận hành; không có token/private key trong commit/log.
