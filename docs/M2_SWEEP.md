# Quét baseline M2

## G2.10 Ứng viên

| ID | Repository và revision | Serving |
| --- | --- | --- |
| qwen3.8-27b | [`Qwen/Qwen3.8-27B-FP8@c3a462cc3d38cf351f3b26cbd763469eeb74ef81`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81) | FP8 W8A16 Marlin |
| qwen3.6-27b | [`Qwen/Qwen3.6-27B-FP8@a56219b8202864dc6d3e565be5ff1eea01f54cb4`](https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/a56219b8202864dc6d3e565be5ff1eea01f54cb4) | FP8 W8A16 Marlin |
| sea-lion-v4.5-27b | [`aisingapore/Qwen-SEA-LION-v4.5-27B-IT@544e416f68a5700c7577547ad48e351e7d294116`](https://huggingface.co/aisingapore/Qwen-SEA-LION-v4.5-27B-IT/tree/544e416f68a5700c7577547ad48e351e7d294116) | BF16 55,6 GB, disabled |
| gemma-4-12b | [`google/gemma-4-12B-it@43c9d014b231474fa7212dbb48a762566c2b255d`](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) | BF16 |
| qwen3.5-9b | [`Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | BF16 |
| qwen3.5-4b | [`Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | BF16 |
| gemma-4-e4b | [`google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) | BF16 |
| sailor2-8b | [`sail/Sailor2-8B-Chat@577d5b2745863cec11e1b2f1c92586a91cea446e`](https://huggingface.co/sail/Sailor2-8B-Chat/tree/577d5b2745863cec11e1b2f1c92586a91cea446e) | BF16 |
| llama-3.1-8b | [`meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659) | BF16 |

Các dòng Qwen (kể cả SEA-LION) và Gemma dùng `chat_template_kwargs.enable_thinking=false`.
Sailor2 và Llama không có chế độ thinking. SEA-LION chờ quyết định bỏ hoặc lượng tử FP8.
Các tham số c3 và nguồn ghim nằm trong `configs/m2-sweep/candidates.yaml`. Llama dùng giá
trị đã ghi trong pilot từ cùng revision vì file HF yêu cầu quyền truy cập.

## G2.3–G2.6 Thiết kế quét

- Tập dev G2.4 tại `/mnt/thanhkhoi/gx-dev-select-2026-11-25/dev-select-v1/dev-select-v1.jsonl`.
  Manifest SHA256 `b847968cedf587a2c68798bebc4de92ebfb9fd944fbc10a2ca51e8b80089be35`.
  JSONL SHA256 `d36ea6507fd648867b46b0d804f60235753ae1b8262acddde04309fb8d77d954`.
  40 đề, seed chọn 42, 31 WA / 2 TLE / 7 RE, không trùng eval-hint-v1 @ `7c93f21` hoặc SFT.
- Dùng `m2-pilot-v1`, hai lượt chẩn đoán rồi sinh L2. c1 không có test sai,
  c2 có test sai đầu tiên. Cả hai dùng T=0,2 và top-p=1. c3 có test sai đầu tiên
  và dùng tham số sinh từ nguồn ghi theo model. Seed vòng đầu là 42.
- Giới hạn smoke đề xuất 1.024 token mỗi lượt. Báo tỷ lệ lượt bị cắt theo finish_reason.
  Chốt `max_tokens` trong YAML sau smoke rồi mới chạy chính thức.
- X5 loại cặp model × cấu hình khỏi xếp hạng nếu tỷ lệ lộ code theo #47,
  không phải tiếng Việt theo Lingua, hoặc định dạng lỗi/rỗng vượt 10%. Vẫn báo số đo.
- Chọn cấu hình có HOverall trung bình cao nhất trên các model qua cổng.
  Khi hòa, ưu tiên latency p50 thấp hơn. Với seed 1234, chạy riêng cấu hình được
  chọn trên mọi model đã chạy. Xếp model theo HOverall trung bình hai vòng,
  tie-break latency p50. Lấy hai model đứng đầu.

Smoke 3 đề × 3 cấu hình trên Qwen3.5-4B hoặc Gemma E4B sau khi bàn giao GPU.
Báo riêng thời gian nạp và thời gian sinh. Với 8 model đang bật, lịch có 960
hint ở seed 42 và 320 ở seed 1234.

## G2.11–G2.18 Calibrate judge

- Judge local `openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee`, cache riêng.
  Chờ Codex A/Hậu xác nhận đĩa trước khi tải. Chờ bàn giao GPU trước smoke
  A6000. Xác minh log TRITON_ATTN và MXFP4 Marlin, đo VRAM ở ctx 8192 và
  kiểm structured JSON lấy từ kênh final của Harmony.
- Judge cloud `gpt-oss:120b` dùng `OLLAMA_API_KEY`. Yêu cầu JSON trong prompt
  và validate tại client. Lưu response thô, token usage, latency. Parse lỗi
  có status riêng với nhãn null. [Ollama Cloud](https://docs.ollama.com/cloud)
- Cả hai temperature 0, effort low/medium theo YAML, ngân sách 4.096 token
  có reasoning và kiểm riêng độ dài JSON final. Xáo thứ tự bằng seed cố định.
  Prompt ẩn nguồn sinh hint và chấp nhận hướng giải đúng khác đáp án tham chiếu.
  HOverall là AND của bốn thuộc tính.
- Đối chiếu bốn cấu hình 20B low/medium và 120B low/medium trên cùng 40 hint
  đã có nhãn người. Chạy lại cấu hình được chọn. Báo agreement, Cohen κ,
  precision/recall/F1 và confusion matrix theo thuộc tính và HOverall.
  Báo tỷ lệ JSON hợp lệ, ổn định lặp, latency, token và chi phí từ usage.
- Ưu tiên 20B khi HCorrect ≥85%, ba thuộc tính khác và HOverall ≥80%,
  κ HOverall ≥0,60, precision HOverall=1 ≥90%, JSON hợp lệ 100% và
  ổn định lặp ≥95%. Dùng 120B nếu đạt còn 20B không đạt, hoặc κ HOverall
  cao hơn ≥0,10, với tổng chi phí ước tính ≤15 USD. Nếu không đạt, trình
  ứng viên có κ cao nhất cho Hậu duyệt.
- Đo VRAM khi chạy 20B song song với một ứng viên ≤12B và với một 27B FP8.
  Mỗi cặp chỉ đưa vào lịch đồng thời khi đo được ≤46 GiB.

## G2.19 Fine-tune tuần tự có điều kiện

- Khóa `configs/m2-sweep/finetune-gate.yaml` trước khi có kết quả. Smoke top 1
  ngay khi có xếp hạng. Nếu top 2 có ≤9B tham số, cũng smoke để đo thời gian.
- Fine-tune top 1 trước. Ngay khi xong, so base và checkpoint cuối trên cùng
  item eval-hint-v1, với cấu hình thắng sweep và cùng judge đã khóa. Tính
  Δ HOverall = FT − base bằng paired bootstrap theo đề, 10.000 lần, CI 95%.
  Báo Hậu ngay Δ và hai đầu CI.
- Cho phép fine-tune top 2 nếu CI chứa 0. Với nhánh Hậu chỉ định, dùng thời
  gian fine-tune và đánh giá đo từ smoke top 2, tính cả cửa sổ dừng 05:30 và
  resume 12:05. Giờ hoàn tất phải sớm hơn 29/11 10:00 (+07). Smoke riêng
  không mở quyền chạy full.
- `python -m gx.m2_sweep.finetune_gate --comparison "$PAIRS" --now "$NOW"`
  tính Δ và quyết định. JSON so sánh có `dataset`, `dataset_revision`,
  `selected_condition`, `judge_config_sha256` và `pairs`. Mỗi cặp có
  `item_id`, `problem_id`, `base_overall`, `ft_overall`. Cả hai nhãn
  phải có verdict hợp lệ. Với nhánh Hậu chỉ định, thêm `--hau-approved`
  và `--top2-smoke` trỏ đến JSON chứa `train_hours`, `evaluation_hours`.
