# A6000 bootstrap (Hậu/Khôi chạy một lần)

SSH được phép để bootstrap, đăng ký runner và kiểm health/GPU; mọi lệnh ghi trong OPS_LOG.md.
Không sửa source trực tiếp trên A6000; thực nghiệm chạy qua workflow sau merge được Hậu cho phép.
Máy Linux x86_64, user `thanhkhoi`, có Git/curl/tar/flock/systemd và driver NVIDIA.
Cần quyền sudo cho đăng ký service runner và `loginctl enable-linger`; không chạy script bằng root.
Nếu runner thiếu thư viện hệ thống, dùng hướng dẫn GitHub để quản trị viên cài prerequisite;
script dừng thay vì tự thay đổi hệ thống ngoài phạm vi.

1. Trên GitHub bảo vệ `main`, yêu cầu PR review. Trong environment **A6000**, đặt
   deployment branches chỉ **Selected branches: main** và secret `HF_TOKEN`.
   Đây là cổng kiểm soát phía GitHub, cần thiết vì guard trong YAML có thể bị sửa trên nhánh khác.
   Chỉ cho repo private này dùng runner. Không thêm workflow `pull_request_target`.
2. Checkout nhánh bootstrap đã review trên máy, chạy `bash bootstrap/a6000_setup.sh`.
   Script chỉ ghi thư mục bootstrap/service, không xóa `~/gx/data` hoặc `~/gx/runs`.
   Token đăng ký runner lấy ở Settings → Actions → Runners → New self-hosted runner;
   nhập tương tác khi được hỏi, không phải PAT/HF token. Không bật shell tracing.
3. Script tải runner mới nhất có digest SHA256, xác minh trước giải nén. Kiểm tra
   runner **online**, label `a6000,gpu` trong GitHub, `/health`, GPU, uv và Linger=yes.
   Runner bật cập nhật tự động sau cấu hình (xem ghi chú bên dưới).
4. Merge PR rồi xem `deploy.yml`. Deploy tạo checkout `~/gx/repo`, sync đúng lock,
   kiểm GPU và ghi `DEPLOYED_COMMIT` sau khi các bước thành công.
5. Dispatch `run-experiment.yml` từ **main**, config `configs/codegen/smoke.yaml`.
   Job trả MLflow run ID, unit, URL rồi kết thúc; unit giữ lock GPU suốt lần chạy.
   Dispatch `run-status.yml` với ID để xem trạng thái, 100 dòng log và metrics.

MLflow bind loopback; laptop xem bằng `ssh -N -L 5000:127.0.0.1:5000 thanhkhoi@A6000`
rồi mở http://127.0.0.1:5000. Tunnel dùng xem UI; bootstrap/health được phép qua SSH, experiment chỉ chạy qua workflow.
MLflow SQLite và artifacts ở `~/gx/data/mlflow`; HF cache `~/gx/data/huggingface`.
Runner service là system service theo hướng dẫn GitHub, MLflow là user service với linger.
Chạy lại bootstrap không đăng ký thêm runner, không tạo lại venv nếu lock không đổi.

Mỗi run chụp source đã deploy vào `~/gx/runs/.sources/<mlflow_run_id>` và có venv riêng.
Vì vậy deploy tiếp theo không đổi code/dependency của run đang chạy. Dữ liệu và artifacts không
được đưa lên Git. Không chạy config ngoài `configs/`. `allow_dirty` chỉ nhận tracked changes;
file mới chưa commit bị từ chối (framework kiểm tra tiếp). Không coi smoke v0 là nghiệm thu v1.

Nguồn: [runner](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners),
[uv](https://docs.astral.sh/uv/getting-started/installation/),
[MLflow](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/).
