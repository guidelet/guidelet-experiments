# guidelet-experiments

Thực nghiệm khóa luận: framework, baseline, fine-tune, RL

## Module Judge (`src/gx/modules/judge/`)

Chấm chất lượng mã nguồn tự động theo **Barem v1.4** (`prompts/judge/barem-v1.4/`, chỉ chấm `B1`, `B2`, `B3`, không dùng mặt nạ người chấm) bằng vLLM trực tiếp trên A6000.

- **Cấu hình judge (`configs/judge/`)**:
  - `configs/judge/qwen3_8_27b_fp8.yaml`: `Qwen/Qwen3.8-27B-FP8` @ `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` (`serving_mode: "fp8 (vllm)"`).
  - `configs/judge/gemma_4_26b_a4b.yaml`: `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` @ `ed35d7abe5d940da41b4ff06eb482feb0be8cb44` (`serving_mode: "fp8-dynamic (compressed-tensors)"`, base `google/gemma-4-26B-A4B-it` @ `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`).
  - `configs/judge/smoke_qwen3_8_27b_fp8.yaml`: cấu hình smoke 5 bài `CAL-0-v2` (`tests/fixtures/judge/cal0_v2_smoke_5.jsonl`).
- **Lệnh CLI (`gx-judge`)**:
  - `uv run gx-judge run --config <yaml> --items <bundle.jsonl> [--limit N] [--sets CAL-0-v2]`
  - `uv run gx-judge pause --run <id>` (gắn cờ dừng tại ranh giới bài, dừng vLLM do chính job khởi chạy và xác nhận giải phóng VRAM)
  - `uv run gx-judge resume --run <id> [--retry-failed]` (kiểm tra khớp `config_hash`, bỏ qua bài `ok`, chỉ chạy lại `failed` khi truyền `--retry-failed`)
  - `uv run gx-judge status --run <id>`
- **Chạy smoke A6000 (T6)**: theo `docs/CONVENTIONS.md` và cấu hình workflow `run-experiment.yml` (chỉ chạy trên `main`), smoke 5 bài `CAL-0-v2` kèm `pause`/`resume` được dispatch sau khi PR 1 merge vào `main` ngoài khung giờ cấm `06:00–12:00` (`Asia/Ho_Chi_Minh`).
