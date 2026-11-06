# Chạy baseline khi dùng chung A6000

Nhánh chức năng/report: `gpu-shared-scheduling`, PR base main. Không sửa RL-1.
Không gửi signal hoặc can thiệp job fine-tune PID 534953; không truy cập thư mục
`/data/thanhkhoi/ftg-finetune`. Scheduler không có port điều khiển process.

Deploy chỉ sync lock, kiểm tra CPU và ghi DEPLOYED_COMMIT; không gọi gpu_check.
Dispatch validate config rồi tạo unit tách rời, không exit vì GPU đang bận.
Unit chờ lock của các run framework. Queue baseline chuẩn bị dữ liệu bằng CPU,
sau đó mỗi model chờ theo ngân sách VRAM ngay trước run và trước mỗi lần nạp server.
Thiếu VRAM thì poll mỗi 10 giây, không timeout theo mốc giờ và không exit 1.

## Ngân sách và thứ tự

`vram_budget_gb` dùng GiB (1024 MiB). Read-only NvidiaGpuMonitor trả total/free
memory, compute PIDs; Budget policy chỉ so free với budget, không từ chối vì
có process lạ. `wait_for_pids` dành cho các run lớn: chỉ đọc PID liveness bằng
ps để bao phủ cả pha CPU/checkpoint khi job chưa kết thúc nhưng không có CUDA
context. Không dùng kill(pid, 0), không đọc arguments/cwd/files của job đó.

Tám mục đầu khai báo 17 GiB, `gpu_memory_utilization: 0.35` trên tổng VRAM A6000
(khoảng 16.8 GiB executor), `max_num_seqs: 1`, `max_model_len: 32768`:

1. M1 Qwen2.5-Coder-7B
2. M2 cùng Qwen, giữ nguyên server/PID
3. M1 OlympicCoder-7B
4. M2 Qwen3.5-9B
5. M2 Gemma E4B
6. M2 adaptive tutor 1.5B
7. M2 PACT tutor 7B
8. M1 Qwen3.5-9B

NVIDIA 14B, DeepCoder 14B và OlympicCoder-32B 4-bit theo sau, ngân sách 44 GiB,
utilization 0.9 và wait_for_pids=[534953]. Chỉ nạp khi PID đã kết thúc và free
đủ ngân sách; process lạ khác không tự bị loại nếu vẫn đủ free VRAM.
Kiểm tra utilization×total không vượt budget trước khi khởi tạo server.

M2 giữ server Qwen đã nạp nên không yêu cầu thêm một reservation 17 GiB nữa.
Snapshot VRAM free của M2 vẫn được ghi đúng lúc bắt đầu module, có thể nhỏ hơn
17 GiB vì phần GPU của server đã nằm trong reservation hiện hữu.

M1 giữ max_tokens=16384, M2=1024 và generation params cũ. Không tự giảm tokens,
đổi lượng tử hóa hay thử biến thể để né thiếu KV cache. Lỗi được phân loại
GPU_OOM/KV_CACHE_INSUFFICIENT/MODEL_FAILURE, lưu log riêng. ManagedVllm chỉ dừng
process group do nó tạo bằng start_new_session; có guard từ chối signal vào
PID GPU có sẵn. Mỗi model tối đa hai lần theo retry bên trong RunLifecycle rồi skip.

## Lineage và báo cáo

Mỗi model vẫn một MLflow run và tracking.csv. Config/meta/tags/metrics ghi
gpu_shared=true, budget, GPU free lúc đầu run, compute PIDs, session/PID reuse.
Mỗi lần load còn có gpu-load-attempt-N.json ghi free memory thực tế tại lúc load.
VRAM đỉnh lấy mẫu chỉ các GPU process thuộc session của server mình, không cộng
28.5 GB của job Khôi vào kết quả. Budget 0 trong config framework cũ biểu thị
run CPU không đặt reservation GPU; baseline queue bắt buộc ngân sách dương/model.

Sau từng model, queue ghi REPORT_BASELINE.md cùng snapshot bất biến
REPORT_BASELINE-NN.md và upload MLflow. Monitor có sẵn thu đúng các snapshot đó,
chạy local `python -m gx.baseline.publish --state ... --reports ...` tại worktree
gpu-shared-scheduling, dùng credential Git chính thức đã đăng nhập. Mỗi snapshot
được commit/push riêng, chỉ REPORT_BASELINE.md, không push main và không force.
Push lỗi có thể retry commit sẵn có; marker local ngăn commit/push lặp.
Không sao chép GitHub token sang A6000. Monitor xử lý khi phát hiện event mới;
snapshot trên server được tạo ngay sau model, không chờ hết queue.

Report giữ khối Dòng cho Sheet, thêm VRAM trống đầu run và ghi rõ thời gian/đề
được đo khi dùng chung GPU, không so sánh tốc độ với run riêng GPU.
Dataset/source SHA, mẫu M1/M2, prompt và judge giữ nguyên; không sửa eval revision
đã đóng băng. Mẫu M2 chỉ thu về các phản hồi đã được yêu cầu, không push raw dataset.

## Rà design pattern và kiểm tra

GpuMonitor/Sleeper là Protocol, NvidiaGpuMonitor/SystemSleeper là Adapter.
GpuScheduler dùng capacity policy thuần dữ liệu, inject fake monitor/sleeper.
Inference vẫn Strategy+Registry, ServingSessions quản lý reuse, executor vẫn
RunLifecycle. OwnedProcess và callback signal fake kiểm chỉ dừng group của mình.
Publisher dùng CommandRunner và fake Git, không thay đổi SDK/auth boundary.

Fake tests: đủ VRAM với process lạ, thiếu rồi đủ (không exit), PID còn sống dù
tạm không có CUDA context, cleanup OOM không signal PID protected, đo VRAM riêng,
phân loại KV cache mà không giảm tokens, đúng thứ tự/reuse và report push từng model.
CI còn ruff, mypy strict, toàn bộ CPU tests, Docker judge và serving lock.

Nguồn memory policy vLLM: https://docs.vllm.ai/en/stable/cli/serve/

OOM: cleanup server do baseline sở hữu, ghi lỗi và chuyển model kế ngay; không retry OOM.

Qwen3.5-9B dùng --quantization fp8, W8A16 Marlin trên Ampere theo vLLM0.21.0; không dùng --load-format fp8. VRAM thực được đọc bằng nvidia-smi trong callback ngay trước mỗi Popen load, cả retry. Nếu runtime không hỗ trợ FP8, chuyển model về nhóm chờ GPU trống, không nạp BF16 trong budget17GiB.
Nguồn: https://docs.vllm.ai/en/v0.21.0/features/quantization/fp8/


## Khôi phục sau lỗi môi trường

`resume_from` trỏ queue cũ, dùng đúng repo/revision eval đã đóng băng, kiểm seed/source SHA trước khi chạy; không tạo revision eval mới. Model FINISHED được giữ kết quả và bỏ qua khi chạy; các mục chưa xong chạy theo thứ tự config, Qwen M1/M2 đầu tiên rồi OlympicCoder. Lịch sử lỗi chuẩn bị ninja giữ riêng, không coi là pass@1=0/lộ code=0. Model-lock có sẵn được dùng lại.

Trước full evaluation mỗi model, smoke dùng đúng đề đầu tiên của frozen snapshot và cùng generation settings. Phản hồi đó được đưa vào lượt chấm đầu, không sinh thêm mẫu. Smoke lỗi môi trường sẽ BLOCK queue trước khi skip dây chuyền; OOM vẫn cleanup server mình và chuyển model kế theo quy tắc hiện hành. Report ghi smoke passed và response_reused; không đổi max_tokens/context.

Sau uv sync, unit thêm bin của serving env vào PATH để vLLM JIT tìm được ninja, đồng thời kiểm command -v ninja trước khi vào queue.


## Sampler trên máy không có CUDA toolkit tương ứng

A6000 có nvcc11.5 trong /usr/bin, nhưng serving lock dùng torch2.11/CUDA13. FlashInfer JIT sampling fail ở startup. Mỗi entry ghi sampler_backend=pytorch; Adapter chỉ đặt VLLM_USE_FLASHINFER_SAMPLER=0 trong env của Popen mình tạo, không đổi env toàn máy hay cài toolkit hệ thống. vLLM0.21 hỗ trợ cờ này và cũng dùng native sampler khi request có seed. Giữ nguyên temperature/top_p/seed/max_tokens/model/eval. Ghi sampler vào settings và Ghi chú, không so tốc độ shared với exclusive. Smoke một đề vẫn phải qua trước evaluation; chưa có bằng chứng GPU smoke thành công cho đến khi workflow chạy sau MERGE.

Nguồn: https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/sample/ops/topk_topp_sampler.py
