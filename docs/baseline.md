# Baseline M1 / M2

Một dispatch `Run experiment A6000`, input `configs/baseline/queue.yaml`, chạy cả 11 mục
theo thứ tự YAML. Chỉ dispatch trên main sau khi PR được Hậu merge và Deploy A6000 xanh.
Không chạy thực nghiệm thủ công bằng SSH. Không sửa `src/gx/rl1/`.

Unit lấy GPU lock bằng blocking flock, rồi chờ GPU rảnh. Không dừng job khác.
User manager A6000 hiện vẫn giữ nhóm cũ; baseline dùng `sg docker -c` để nhận quyền docker
đã cấp, không restart manager hay unit RL-1. Cache HF, uv và venv serving theo hash lock
nằm ở `/mnt/thanhkhoi/gx-baseline` (phân vùng còn 363 GiB khi kiểm tra); không dùng root
partition chỉ còn 7.3 GiB cho weights/torch. Không thay môi trường đang chạy của RL-1.

## Đóng băng và judge

Queue kiểm tra AC/WA C++17/Python cùng CE/TLE/RE trên fixture trước khi chuẩn bị dữ liệu.
CI chạy cùng smoke trên Docker thật. Nguồn được resolve SHA trước khi đọc parquet.
`verifiable` vẫn phải lọc `official_tests_complete=true`, có test, executable, stdio,
không interactive và không generated_checker, vì checker yêu cầu là so token.
M1 lấy 14/14/12 theo rating bằng seed 42. M2 lấy 36 WA, 2 TLE, 2 RE từ
`selected_incorrect`, mỗi đề một submission; verdict được judge lại, lưu test sai đầu tiên.
Nguồn accepted cũng được judge AC trước khi dùng làm tham chiếu. Không đủ mẫu thì báo chặn,
không nới điều kiện hoặc tin nhãn nguồn. Contest ID, timestamp, ngày ISO, source split và
hai source revisions được lưu trong selection.json của snapshot.

Hai snapshot private `guidelet/eval-codegen-v1`, `guidelet/eval-hint-v1` phải upload xong
trước model đầu tiên. Mỗi config run chỉ tham chiếu immutable SHA; manifest được framework
xác minh lại. Các model trùng repo trong queue dùng lại SHA đã resolve lần đầu.

Docker không mạng, root filesystem read-only, bỏ capabilities, no-new-privileges, giới hạn
pids/CPU. Compile C++17 có 2048 MiB/60 giây riêng. Runtime đặt RLIMIT_AS đúng memory limit
của đề, CPU/wall limit theo đề; container có thêm 64 MiB cho tiến trình điều phối.
Mỗi test dùng working directory mới; stdout bị chặn ở 1 MiB. CRLF chuẩn hóa, so token.
Timeout phía Docker CLI dọn đúng container có tên UUID do adapter vừa tạo. Image ID bất biến
được ghi vào lineage, ngoài tag cấu hình. Chưa đối chiếu judge Codeforces thật.

## Serving và kết quả

`serving/uv.lock` khóa riêng vLLM 0.21.0, bitsandbytes, torch và phụ thuộc Linux x86_64.
Model dùng chat template sẵn có qua OpenAI chat endpoint, generation config vLLM mặc định
bị thay bằng các tham số chung trong run config. Bind 127.0.0.1:8765, một model một lúc,
max model length 32768, một request đang chạy. Không bật trust_remote_code.
Model 32B cuối dùng bitsandbytes 4-bit từ đúng repo gốc; không đổi model hay thử biến thể thứ ba.
Adapter được resolve từ adapter_config/card và pin cả base SHA; repo đã merged thì phục vụ
full weights và ghi weight_format, không tự giả lập adapter.

Gating kiểm tra quyền đã cấp bằng auth_check trước tải weights, không tự nhận điều khoản.
NVIDIA card ghi NVIDIA Open Model License Agreement nhưng LICENSE ghi Apache-2.0;
lưu cả governing/additional terms, URL và LICENSE tại model SHA. Không dùng token từ cache
đăng nhập khác; chỉ HF_TOKEN/HF_TOKEN_PATH của framework, không in token.

Mỗi model một run trong codegen-baseline/hint-baseline. Hai lần thử nằm bên trong lifecycle
của cùng run. Chỉ lỗi load/generation được thử lại; dataset/judge/tracking/infrastructure error
báo chặn để tránh tạo số sai. Sau hai lỗi model, ghi SKIPPED rồi chạy mục tiếp theo.
Chuẩn bị môi trường/tải weights không tính vào thời gian/đề. Python bổ sung là tùy ngân sách,
chưa bật vì chưa có hạn mức; toàn bộ M1 chính chạy C++17.

M1 lưu raw response/reasoning, chỉ parse code trong phần cuối; parse lỗi nằm trong mẫu số 40,
không biến thành CE. M2 chỉ chấm nội dung trả lời cuối; các chỉ số tự động là heuristic,
nhận diện tiếng Việt bằng Lingua. Mỗi hint run lưu manual-10.json lấy mẫu seed 42.
VRAM lấy mẫu nvidia-smi mỗi 0.2 giây, gồm cả nạp model/KV cache; có thể bỏ lỡ spike ngắn.

Sau từng model, queue atomically thay `~/gx/runs/baseline/<queue_run_id>/REPORT_BASELINE.md`
và queue-state.json, upload ngay vào artifact MLflow của queue. Mỗi model vẫn vào tracking.csv
bằng RunCatalog của framework. Bản report có mẫu số, Wilson 95%, ba nhóm rating và TSV.
`Run status A6000` với queue run_id in report tích lũy; các file 10 mẫu cũng nằm trong queue
artifacts. Shell preparation thất bại vẫn tạo report chặn. Report ở root repo là trạng thái
chuẩn bị, được đồng bộ số thật sau khi workflow chạy; không có kết quả giả.

## Rà design pattern

- Inference là Protocol, VllmInference/ManagedVllm là Strategy, BackendRegistry chọn factory.
  Thêm model bằng YAML; không thêm nhánh điều kiện trong scoring/executor.
- Judge là Protocol và DockerJudge Adapter. DatasetSource, LanguageDetector cũng có port.
- CodegenRun và HintRun kế thừa final RunLifecycle.run, chỉ cài work. Retry ở work giữ một
  MLflow run/model, không sao chép lifecycle/catalog. Hai executor dùng cùng lifecycle lineage.
- SDK HF/parquet/Lingua/vLLM và subprocess thuộc adapters; queue/composition là composition
  root. Strict config từ chối extra keys và revision thiếu SHA, không nới mypy ứng dụng.
- Fake tests kiểm retry đúng hai lần, lỗi parse, lifecycle/catalog, freeze hai dataset private,
  không tin verdict nguồn, gating trước download, chỉ số hint, 10 mẫu và report tích lũy.

Kiểm tra: `uv run ruff check .`; `uv run mypy --strict src tests/fakes.py tests/contracts.py
tests/test_baseline.py`; `uv run pytest -q`; Docker smoke và serving lock check trong CI.

Nguồn: [Codeforces dataset](https://huggingface.co/datasets/open-r1/codeforces),
[submissions](https://huggingface.co/datasets/open-r1/codeforces-submissions),
[NVIDIA model card](https://huggingface.co/nvidia/OpenCodeReasoning-Nemotron-1.1-14B),
[NVIDIA LICENSE](https://huggingface.co/nvidia/OpenCodeReasoning-Nemotron-1.1-14B/blob/main/LICENSE),
[vLLM server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/).
