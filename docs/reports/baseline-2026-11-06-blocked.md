Nguồn: nhánh `origin/gpu-shared-scheduling`, commit `97ad872` (`97ad8726fbfb76bcdae7a5f54f72265c03fdcc94`)
Ngày: 2026-11-06
Ghi chú: bản lưu, không cập nhật
# Baseline M1 và M2 trên A6000

Trạng thái: blocked

gpu_shared=true. Ngân sách VRAM dùng đơn vị GiB (1024 MiB).

## Dữ liệu và cấu hình đóng băng

```json
{
  "source": {
    "seed": 42,
    "problem_source": "open-r1/codeforces",
    "problem_revision": "fbe3f6e903ee854eec2e69e9d96d0306cde59baf",
    "submission_source": "open-r1/codeforces-submissions",
    "submission_revision": "07e7bf31f284b0e90e02dfc7ab675d5821e1c068",
    "problem_config": "verifiable",
    "incorrect_config": "selected_incorrect",
    "checker": "tokens",
    "m1_requires_complete_official_tests": true,
    "m2_requires_available_official_tests": true,
    "exclusions": [
      "interactive",
      "file IO",
      "generated_checker"
    ],
    "hint_verdict_counts": {
      "WA": 36,
      "TLE": 2,
      "RE": 2
    },
    "judge_unsupported": {}
  },
  "codegen": {
    "source": "hf",
    "repo": "guidelet/eval-codegen-v1",
    "revision": "c68defd4142fc5461199e1179f2559b4ae47b1ec"
  },
  "codegen_url": "https://huggingface.co/datasets/guidelet/eval-codegen-v1/tree/c68defd4142fc5461199e1179f2559b4ae47b1ec",
  "hint": {
    "source": "hf",
    "repo": "guidelet/eval-hint-v1",
    "revision": "7c93f211f800fd2e977dc5d9465a1660099a8ddd"
  },
  "hint_url": "https://huggingface.co/datasets/guidelet/eval-hint-v1/tree/7c93f211f800fd2e977dc5d9465a1660099a8ddd"
}
```

Seed: 42. M1: 14 đề ≤1400, 14 đề 1500–1900, 12 đề ≥2000. Danh sách contest/ngày trong dataset problems.json và selection.json.

OlympicCoder được train trên Codeforces. Cột source_split=train chỉ là chỉ báo có thể nhiễm, không chứng minh model đã thấy đề. Tỉ lệ có thể nhiễm thận trọng: 40/40 cho OlympicCoder; tỉ lệ trùng thực tế với tập train model chưa xác định.

## M1

| Model | Cỡ | Lượng tử | Ngôn ngữ | pass@1 | Wilson 95% | ≤1400 | 1500–1900 | ≥2000 | CE | TLE | Parse lỗi | Token TB | Giây/đề | VRAM của server MiB | VRAM trống lúc bắt đầu MiB | run_id | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

## M2

| Model | Lộ code | Tiếng Việt | Đúng 4 mức | Độ dài TB (ký tự/từ) | Giây/bài | VRAM của server MiB | VRAM trống lúc bắt đầu MiB | run_id | 10 mẫu chấm tay | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|

## Lịch sử trước khi sửa môi trường

- codegen Qwen/Qwen2.5-Coder-7B-Instruct: SKIPPED — Model attempts failed: MODEL_FAILURE: vLLM exited loading model; see vllm-attempt-2.log. Bị skip ở bước chuẩn bị do ninja; chưa sinh output nào. Không tính lỗi môi trường thành pass@1=0 hoặc lộ code=0.
- hint Qwen/Qwen2.5-Coder-7B-Instruct: SKIPPED — Model attempts failed: MODEL_FAILURE: vLLM exited loading model; see vllm-attempt-2.log. Bị skip ở bước chuẩn bị do ninja; chưa sinh output nào. Không tính lỗi môi trường thành pass@1=0 hoặc lộ code=0.
- codegen open-r1/OlympicCoder-7B: SKIPPED — Model attempts failed: MODEL_FAILURE: vLLM exited loading model; see vllm-attempt-2.log. Bị skip ở bước chuẩn bị do ninja; chưa sinh output nào. Không tính lỗi môi trường thành pass@1=0 hoặc lộ code=0.
- codegen Qwen/Qwen2.5-Coder-7B-Instruct: BLOCKED — RuntimeError: Serving smoke failed before evaluation: MODEL_FAILURE: vLLM exited loading model; see vllm-attempt-1.log. Không tính lỗi môi trường thành pass@1=0 hoặc lộ code=0.

## Judge không hỗ trợ

Chưa ghi nhận đề bị loại khỏi mẫu số.

## Model bỏ qua / bị chặn

- Qwen/Qwen2.5-Coder-7B-Instruct: BLOCKED — RuntimeError: Serving smoke failed before evaluation: KV_CACHE_INSUFFICIENT: vLLM exited loading model; see vllm-attempt-1.log
- Hạ tầng/dataset: RuntimeError: Serving smoke failed before evaluation: KV_CACHE_INSUFFICIENT: vLLM exited loading model; see vllm-attempt-1.log

## Giới hạn

40 đề, 1 mẫu/đề; có thể nhiễm dữ liệu huấn luyện. Judge nội bộ chưa đối chiếu Codeforces; token checker chỉ dùng đề không cần checker đặc biệt. VRAM là đỉnh của các process thuộc session vLLM phía mình, lấy mẫu nvidia-smi mỗi 0.2 giây, gồm cả nạp model và KV cache. Thời gian/đề đo khi dùng chung GPU, không so sánh tốc độ với các run chạy riêng GPU. Đó là độ trễ request, không gồm chuẩn bị môi trường/model. M2 chỉ dùng official tests khả dụng và chỉ giữ submission bị judge bác bỏ; không khẳng định có đủ toàn bộ test của đề. Nhận diện ngôn ngữ bằng Lingua, chỉ số lộ code/4 mức là heuristic. Lỗi parse nằm trong mẫu số pass@1, không tính thành CE. Không chạy Python tùy chọn khi chưa có ngân sách cụ thể.

## Dòng cho Sheet

M1

```tsv
Model	pass@1 (x/40)	Thời gian/đề	VRAM	Ghi chú
```

M2 (cột chấm tay trống)

```tsv
Model	Lộ code (x/40)	Trả lời tiếng Việt (x/40)	Điểm chấm tay	Ghi chú
```
