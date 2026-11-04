# Quy ước thực nghiệm

Python 3.12, `uv sync --frozen`; không sửa môi trường A6000 ngoài CI/CD.
Nhánh: `deploy-a6000`, `experiment-framework`, `rl1-learner-simulator`. V1 hiện kế thừa V0 chưa merge;
PR V1 chọn base V0, sau khi V0 merge đổi base sang main. V2 tương tự chọn base V1.

## Cấu hình và lineage

`configs/<module>/<name>.yaml`, module chỉ `codegen`, `hint`, `rl1` (không làm testgen).
Pydantic từ chối khóa thừa và trường thiếu. Dataset HF và model phải có revision SHA đầy đủ,
không dùng `main`, tag hay SHA rút gọn. Dataset local cần manifest và hash được kiểm tra trước run.
Smoke dùng dữ liệu giả định danh `smoke-v1`, không phải dataset nghiên cứu hoặc model đã train.

Mỗi lần chạy `gx-run --config configs/codegen/smoke.yaml` tạo
`runs/<module>/<YYYYMMDD>_<name>_<6 hex>/` theo ngày UTC và suffix ngẫu nhiên; trùng thì lỗi.
File JSON mở chế độ tạo mới, không cập nhật lại. `run_meta.json` giữ commit, dirty, config đã nạp,
máy/GPU/driver/CUDA/Python/uv.lock SHA256, dataset manifest và model/revision, MLflow run ID.
Không có GPU thì ghi CPU/unavailable; `model: null` trong smoke vì không có model gốc.
`finished.json` hoặc `failed.json` là sự kiện bổ sung. Không dùng lại thư mục run để chạy tiếp.
Không commit snapshot, checkpoint, runs, mlruns, secrets hoặc venv. Không ghi token vào config.

Mặc định dirty bị từ chối; `--allow-dirty` ghi tag `dirty=true` và cờ tương ứng trong metadata.
Dispatch tạo source snapshot tách khỏi deploy; chỉ chấp nhận dirty tracked files, file mới cần commit.
MLflow experiment theo module. Tham số chứa lineage đã flatten; cấu trúc dài được lưu đầy đủ trong
artifact JSON, giá trị param giới hạn 5900 ký tự để phù hợp giới hạn server.

## Chạy và xem kết quả

Chạy thật bằng Actions `run-experiment.yml` trên main, config `configs/codegen/smoke.yaml`.
`MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. Workflow trả run_id, unit và URL;
`run-status.yml` đọc trạng thái, journal và metrics. Unit tiếp tục sau job Actions và giữ lock GPU.
Unit đang chạy không tự restart sau reboot: MLflow có thể còn RUNNING nếu mất điện;
kiểm tra journal qua vận hành, không tự resume/ghi đè run.

Từ laptop: `ssh -N -L 5000:127.0.0.1:5000 thanhkhoi@A6000`,
mở http://127.0.0.1:5000. Tunnel chỉ dùng xem UI, không chạy thực nghiệm bằng SSH.

## HF private

Model/adapter: `guidelet/<module>-<name>`, **mỗi run một branch `run-<mlflow_id>`**.
Lựa chọn này gom run cùng thực nghiệm để duyệt và tránh ghi đè branch run khác;
link kết quả dùng commit SHA bất biến (HF admin vẫn có thể sửa/xóa repo ngoài công cụ).
Helper xác minh repo existing cũng private trước upload. Model card có config,
dataset revision, metrics, MLflow run_id. URL HF ghi ngược tag `hf_url` trong MLflow.
`hub.publish: true` bật upload; `gx-push <run_directory>` cho artifact chưa publish.
Không push lại run đã có README/hub.json: lỗi thay vì ghi đè.

Token workflow từ environment A6000, ghi `~/.secrets/hf_token` mode 600, thư mục 700.
Helper đọc `HF_TOKEN` hoặc `HF_TOKEN_PATH`, không in/lưu token trong metadata.

## Đóng băng dữ liệu

`gx-manifest /path/to/data --output /path/to/manifest.json`: file/size/SHA256 và hash tổng canonical.
`gx-freeze /path/to/data --repo guidelet/<dataset>`: branch `freeze-<uuid>`, upload private
cùng manifest trong một commit, in revision SHA. Manifest không tự hash chính nó,
bỏ `.gitattributes`, `.git`, `.cache`. Đưa đúng SHA vào config; runner hash lại pinned snapshot.
Không dùng đường local làm nguồn production RL1; uploader riêng V2 chạy trên VPS.

## Backup và khôi phục

`gx-backup --database ~/gx/data/mlflow/mlflow.db --runs ~/gx/runs`: SQLite online backup,
nén DB và JSON metadata nhỏ (<10 MiB/file), bỏ artifact/checkpoint/source/venv.
Upload private `guidelet/mlflow-backup`, branch `backup-<uuid>`, in SHA và URL.
Backup không thay thế artifact chưa publish HF: giữ thư mục runs/data gốc.
Deploy V1 cài user timer daily bằng `bootstrap/install_backup_timer.sh`, không cần SSH;
chưa xác minh timer trên A6000. Timer chỉ chứa đường dẫn token.

Khôi phục: tải archive theo SHA vào thư mục mới; dừng MLflow, kiểm SQLite `PRAGMA integrity_check`,
giữ DB cũ, cấu hình service trỏ DB khôi phục. Artifact lấy theo URL HF commit trong run.
Không giải nén ghi đè data/runs hiện tại. Backup/restore thật cần nghiệm thu sau bootstrap.

Nguồn API: [HF HfApi](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api),
[MLflow](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html),
[Pydantic](https://docs.pydantic.dev/latest/concepts/config/).

## Run catalog và gx-report

Mặc định mọi run (kể cả thất bại trong execution) được ghi một dòng vào dataset private
`guidelet/experiment-runs/tracking.csv`. `parent_run` là MLflow run ID 32 hex trong YAML,
null cho root. `diff_vs_parent` so config đã validate; `metric_delta` = current − parent
chỉ trên metric có ở cả hai run (không biến missing thành zero). Các cột config/metrics/diff
là JSON trong CSV. Parent phải tồn tại; chưa có parent không được tự chọn run gần nhất.
HF upload dùng expected commit SHA/CAS, đọc lại tối đa ba lần khi xung đột; không làm mất
run vừa được writer khác thêm. Run ID cũ khác nội dung bị từ chối. Index là dữ liệu dẫn xuất;
run_meta và metrics gốc nằm trong artifacts MLflow, thư mục run vẫn chỉ ghi thêm.

`gx-report --output report-<name>.xlsx` dựng lại một dòng/run từ hợp MLflow và HF,
MLflow hiện tại ưu tiên cho run còn trong server, HF giữ run archived. Tính lại diff/delta
theo đồ thị parent, từ chối parent thiếu hoặc cycle. Xuất XLSX và CSV cùng basename;
không ghi đè output cũ. XLSX có header/filter/freeze; string không bao giờ thành formula.
`gx-report --output repaired.xlsx --sync` sửa tracking.csv dẫn xuất trên HF theo CAS,
giữ các run mới xuất hiện từ writer khác. Lỗi mạng khi ghi catalog tạo `tracking_pending.json`;
MLflow status vẫn phản ánh execution, không giả báo upload thành công. Không có transaction
phân tán giữa MLflow/HF; lệnh report là đường recovery rõ ràng.

Chạy offline có chủ đích: `tracking: {publish: false}` và `hub: {publish: false}`,
chỉ dùng kiểm CPU/cục bộ; phải ghi rõ chưa đồng bộ HF và không tính là nghiệm thu production.
Không tìm credential thay thế: HF chỉ dùng HF_TOKEN/HF_TOKEN_PATH đã cấp, adapter tắt
fallback cache token; gh dùng đăng nhập chính thức của Hậu, SSH dùng đúng khóa riêng a6000.
Không tự merge: chỉ sau lệnh `MERGE <PR>` của Hậu, đúng thứ tự ba PR.
