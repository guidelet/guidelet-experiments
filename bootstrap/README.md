# Bootstrap A6000 qua SSH

Không dùng GitHub self-hosted runner. Cơ chế tương tự guidelet-data-system: Actions chạy
ubuntu-latest, dùng environment A6000 và SSH key riêng; source được chuyển dưới dạng Git bundle.
Không cần credential GitHub trên A6000. Không sửa code trực tiếp trên máy.

Bootstrap một lần bằng SSH alias a6000 từ checkout repo (Git bundle đúng commit):
`ssh a6000 'bash ~/gx/bootstrap/repo/bootstrap/a6000_setup.sh'`.
Script idempotent tạo ~/gx/{repo,data,runs,logs}, .secrets mode 700, uv/Python 3.12,
MLflow systemd user service bind 127.0.0.1:5000, SQLite+artifacts dưới ~/gx/data/mlflow.
Nếu Linger=no cần quản trị `sudo loginctl enable-linger thanhkhoi`; hiện Hậu đã bật.
Không cài/đăng ký/chạy Actions runner, không cần registration token hoặc sudo service runner.
Mọi lệnh và kết quả vận hành ghi OPS_LOG.md.

Environment A6000 chỉ cho branch main, secrets:
- A6000_SSH_KEY: private key deploy riêng, khác khóa SSH cá nhân/agent.
- A6000_KNOWN_HOSTS: host keys đã xác minh, không dùng StrictHostKeyChecking=no.
- A6000_HOST, A6000_PORT, A6000_USER: endpoint SSH.
- HF_TOKEN: token HF đã cấp, chỉ truyền stdin SSH tới ~/.secrets/hf_token mode 600.

Hậu tự dán private key/known_hosts từ file ignored .tools/; không in vào log/repo.
Main có required CI/cpu (bao gồm strict mypy) và chỉ merge khi Hậu gửi MERGE <PR>.
Deploy checkout đúng github.sha từ Git bundle; uv sync --frozen, GPU check, CPU tests,
ghi DEPLOYED_COMMIT sau thành công. Không xóa runs/data.

Dispatch run-experiment.yml từ main với configs/codegen/smoke.yaml sau deploy.
Input YAML truyền base64 JSON, parse thành argv trên máy, không nội suy thành shell code.
Job launch systemd-run --user rồi kết thúc; unit giữ lock GPU suốt run, source/venv riêng.
run-status.yml in unit state, 100 dòng log và metrics MLflow. Tất cả job dùng ubuntu-latest,
environment A6000 và guard main; không có workflow PR chạy SSH.

Xem UI: ssh -N -L 5000:127.0.0.1:5000 a6000, mở http://127.0.0.1:5000.
SSH được phép bootstrap/health; experiment chỉ qua workflow sau merge được phép.
