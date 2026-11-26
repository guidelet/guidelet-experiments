# Giải thích hint L2 của M2

XAI đo ảnh hưởng của năm nhóm đoạn văn bản trong prompt L2 của model được nhận
(`statement`, `code`, `test`, `level`, `diagnosis`) trên 36 đề chính thức
`guidelet/eval-hint-v1@71e7e7fb008439351a322fdcfbef957c1539dffd` (`v1.1-crlf`,
đã loại 4 đề `AC`: `494/B`, `762/B`, `804/B`, `835/B`; vẫn whitelist bản gốc 40 đề
`7c93f211f800fd2e977dc5d9465a1660099a8ddd` với `exclude_ac` và `expected_items`).
Trạng thái người học không có trong prompt. Đối tượng của phép chấm là
các ID token nội dung `hint` trong JSON gốc. Tiền tố JSON được giữ nguyên.
Nếu một token đi qua ranh giới dấu ngoặc kép và nội dung, token đó được
tính khi nó giao với nội dung. JSON lỗi, cắt và trường hint rỗng hoặc null
được thống kê riêng qua trạng thái `span_error` và lý do.

- Bản xếp hạng chính thay nội dung nhóm bằng placeholder. Điểm có dấu là
  log-prob trung bình (nat/token) trên prompt đầy đủ trừ điểm sau can thiệp.
  Chẩn đoán được sinh và lưu một lần cho mỗi đề. Can thiệp `diagnosis` thay
  đồng thời nội dung `target_issue` (`issue_id: relevant_region`) và trường
  JSON `diagnostic_record`, giữ nguyên nhãn thẻ.
- Đối chứng gradient × input tính trên main input embedding với adapter bật.
  Token được gán theo số ký tự giao lớn nhất vào vùng nội dung, ưu tiên vùng
  bên trái khi hòa. Ghi tổng dương, tổng âm, tổng có dấu và trung bình theo token.
- Đánh giá faithfulness để trống nội dung của cả 32 tập giữ lại và tính
  comprehensiveness, sufficiency, deletion, insertion và AUC trên các bước
  xếp hạng. Baseline ngẫu nhiên là trung bình chính xác theo kích thước tập,
  tương đương trung bình theo hoán vị. Comprehensiveness@2 dùng đủ 10 cặp.
  So sánh paired bootstrap 95% dùng 10.000 lần lấy mẫu theo đề có thể chấm.
  Báo riêng hiệu ứng ẩn cả `code` và `diagnosis` và chênh lệch với từng nhóm.
- Cấp code giữ chẩn đoán cố định. Mỗi dòng là một ứng viên đến ngưỡng 24.
  Với `L` dòng và `n = min(L, 24)`, đơn vị thứ `i` có các dòng
  từ `floor(i × L/n) + 1` đến `floor((i+1) × L/n)`, tính từ `i = 0`.
  Khi xếp hạng dùng comment cấu hình theo ngôn ngữ. Khi đánh giá xóa nội
  dung sau nhãn số dòng và giữ newline. Deletion@1/@3 dùng tối đa sáu tập
  khác nhau, gần số token xóa nhất, phá hòa theo seed và lặp tập nếu số tập
  khả dụng nhỏ hơn sáu. Báo số token xóa thực tế cho từng tập.
- Plausibility chỉ dùng nhãn kiện toàn trước khi xem attribution.
  Báo Hit@1, Hit@3 với Wilson 95%, MRR và mức kỳ vọng ngẫu nhiên. Với
  occlusion trên đoạn, không suy diễn một thứ tự dòng bên trong đoạn.
  Mẫu thiếu nhãn, không định vị được hoặc thiếu xếp hạng có số đếm riêng.

Nguồn phương pháp
[ContextCite (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/adbea136219b64db96a9941e4249a857-Abstract.html),
[Captum LLM Attribution](https://captum.ai/api/llm_attr.html),
[Ancona và cộng sự (ICLR 2018)](https://openreview.net/forum?id=Sy21R9JAW),
[ERASER (ACL 2020)](https://aclanthology.org/2020.acl-main.408/).

## Giới hạn CPU trên A6000

Chạy chuẩn bị, đề xuất nhãn, client chấm lại, bootstrap và xuất report trong
systemd user scope có `CPUQuota`. Đặt `XAI_CPU_QUOTA_PERCENT` bằng ngân sách
được giao, dạng số và không kèm dấu phần trăm. 100% tương đương thời gian của
một CPU logic. Dùng cgroup để giới hạn CPU và để nguyên cấu hình số luồng
của thư viện. Scope kế thừa môi trường của shell, gồm khóa Testgen khi cần.
[systemd.resource-control](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html#CPUQuota=)

```bash
xai_cpu() {
  systemd-run --user --scope --property="CPUQuota=${XAI_CPU_QUOTA_PERCENT:?Điền ngân sách CPU}%" -- "$@"
}
```

Chạy từ gốc repo. Lệnh độc lập dùng wrapper để xác minh quota từ `cpu.max`
và ghi `cpu_quota_percent` vào manifest riêng cho mỗi bước. Ví dụ với client
chấm lại XAI dùng `TestgenHttpJudge` và `TESTGEN_API_KEY` đã có trong môi trường:

```bash
xai_cpu uv run --frozen python -m gx.adapters.xai_cpu \
  --manifest runs/xai/accepted-full/rejudge.manifest.json -- \
  uv run --frozen python runs/xai/collect_label_evidence.py
```

Ví dụ giả định script chấm lại đã được đặt tại đường dẫn trên. Quota này
giới hạn client và tiến trình con trong scope. Nếu Testgen chạy như dịch
vụ riêng trên A6000, áp dụng `CPUQuota` cho unit thực thi phía máy chấm
theo ngân sách của dịch vụ. Quota của scope client chỉ bao phủ client.

## Chuẩn bị trên CPU

1. Dùng snapshot đã xác minh manifest ở revision trên. Chép các tệp
   `artifact/evidence/*.json` của lượt rejudge M2 tương ứng hoặc chuẩn bị các
   bản ghi `ProblemEvidence` cho đủ 40 đề. So SHA256 của `problems.json` với
   manifest đóng băng và điền vào bản sao của `configs/xai/prepare.yaml`.
2. Từ gốc repo, chạy lệnh chuẩn bị bên dưới.
   Lệnh xuất `items.jsonl` và log SHA256. Điền hash và đường dẫn vào hai bản
   cấu hình chạy. Giữ các bản YAML đã giải trong `runs/xai/`.
3. Chạy lệnh đề xuất bên dưới.
   Đầu ra nằm tại `runs/xai/accepted-full/bug_lines.proposed.jsonl` với cấu hình mẫu.
   Công cụ dùng diff tĩnh và test sai, không chạy bài nộp hay đọc attribution.
   Hậu hoặc Khôi lưu `bug_lines.jsonl` gồm `item_id`, `lines` và
   `status` (`confirmed` hoặc `unlocatable`). Điền cùng đường dẫn nhãn vào cả
   hai YAML trước khi smoke. Mỗi `item_id` là ID từ snapshot.

```bash
xai_cpu uv run --frozen python -m gx.adapters.xai_cpu \
  --manifest runs/xai/prepare.manifest.json -- \
  uv run --frozen gx-xai prepare --config runs/xai/prepare.yaml
xai_cpu uv run --frozen python -m gx.adapters.xai_cpu \
  --manifest runs/xai/accepted-full/propose.manifest.json -- \
  uv run --frozen gx-xai propose --config runs/xai/accepted-full.yaml
```

Khi chạy trên máy phát triển bên ngoài A6000, có thể gọi trực tiếp lệnh sau `--`.

Smoke và kiểm hồi quy offline trên model causal LM nhỏ có delta low-rank:

```bash
uv run --frozen pytest -q tests/xai
```

## Chạy sau khi Hậu xác nhận model được nhận đã chốt

Theo G2.8 (25/11/2026), chốt model được nhận sau quét baseline chín ứng viên
và fine-tune top 1/top 2. Sao chép `configs/xai/accepted-smoke.yaml` và
`configs/xai/accepted-full.yaml` vào `runs/xai/`. Điền `model.model_id`,
`model.revision` (SHA đầy đủ của checkpoint base dùng để fine-tune) và
`model.adapter` (thư mục PEFT của model được nhận). Các trường này để trống
trong mẫu và được kiểm trước khi nạp model. Điền `labels` bằng đường dẫn tới
bộ nhãn Hậu/Khôi đã chốt. Bộ đề và nhãn dòng lỗi dùng chung cho các model.

Registry hiện có chọn backend Transformers. Backend lấy lớp sinh từ kiến trúc
của checkpoint đã pin, dùng chat template của tokenizer cùng revision và
truyền `enable_thinking=false`. Cờ này có tác dụng với template Qwen có hỗ trợ.
Template Llama 3.1 và Sailor2 dùng định dạng gốc. Gradient đi qua main input
embedding của model đang bật PEFT. Dùng môi trường PyTorch, PEFT, Accelerate
và Transformers hỗ trợ kiến trúc của checkpoint. Các test ngoại tuyến trong
`tests/xai/test_transformers_cpu.py` tạo model nhỏ và LoRA ngẫu nhiên tại chỗ
khi các thư viện CPU đã được cài. NF4 cần bitsandbytes.
[Qwen3](https://huggingface.co/Qwen/Qwen3-8B) · [Sailor2](https://huggingface.co/sail/Sailor2-8B-Chat) · [Gemma 4 Unified](https://github.com/huggingface/transformers/blob/v5.15.0/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py)

Chọn dtype và lượng tử hóa trước khi sinh hint. Nếu thử NF4 mà backward lỗi,
khóa lại cả hai YAML ở bf16, chọn thư mục output mới, sinh lại hint và chạy lại
smoke, rồi tính lại cả hai phương pháp bằng bf16.


Dùng cùng GPU lock của repo và đặt thời điểm chạy ngoài 06:00–12:00 giờ Việt Nam.
Ví dụ dưới đây giả định môi trường `.venv-xai` do CI/CD chuẩn bị và worktree sạch.
Lệnh `flock -n` trả lỗi nếu GPU đang được một lượt khác giữ. Chỉ thực hiện bước
full sau khi đọc `smoke_plan.json`.

```bash
xai_cpu flock -n "$HOME/gx/logs/gpu.lock" .venv-xai/bin/gx-xai run --config runs/xai/accepted-smoke.yaml
xai_cpu flock -n "$HOME/gx/logs/gpu.lock" .venv-xai/bin/gx-xai run --config runs/xai/accepted-full.yaml
```

Smoke đo thời gian, peak VRAM đã cấp phát và số forward trên mẫu ngắn, trung bình
và dài (xếp theo chiều dài prompt chẩn đoán), kiểm sai số log-prob với forward
từng bước và gradient hữu hạn khác 0. Ước lượng gồm ba lượt đo và dùng lượt
chậm nhất để ngoại suy 40 đề. Nếu ước lượng cả hai cấp vượt 2 GPU giờ, full bỏ
cấp code và giữ đủ cấp nhóm. Nếu chỉ cấp nhóm đã vượt 2 GPU giờ, full dừng trước
khi nạp model. Giá trị GPU giờ thực nghiệm phải lấy từ smoke trên A6000.

Lệnh full tiếp tục theo `item_id` khi dùng lại đúng thư mục và cấu hình.
Các checkpoint lưu lượt chẩn đoán, hai dãy ID gốc, kết quả nhóm và cấp code.
Nếu nhập hint của model được nhận, `original_hints` trỏ tới JSONL theo schema
`Originals` với token ID của hai lượt, fingerprint runtime và SHA256 của
prompt L2 chính xác. Để `null` để sinh greedy với adapter đang chạy.

Kết quả gồm `manifest.json`, `report.json` và `groups.csv`. Report lưu
bảng đủ tổ hợp từng đề, ba minh họa heatmap ký tự, plausibility và quyết định
ngân sách. Manifest ghi SHA của git, nội dung input và adapter, cấu hình
đã giải, định danh model, số mẫu mỗi bước và `cpu_quota_percent` đọc từ cgroup.
Bootstrap và xuất report chạy trong cùng scope của lệnh `gx-xai run`.

### Đề xuất dòng lỗi trực tiếp từ snapshot

Công cụ chỉ dùng diff khi `SequenceMatcher` trên các dòng đã strip đạt ngưỡng
`proposal.similarity_threshold` (mặc định 0,6). Với lời giải tham chiếu khác
nhiều, công cụ chỉ lấy dòng khớp token đầu ra sai hoặc biến/hằng có trong
input của test sai. Ưu tiên đầu ra sai, sau đó là số token đầu vào khớp.
`proposal.max_lines` giới hạn tối đa 5 dòng. Mỗi đề có `method`, `ratio`
và `reason`. Trường hợp thiếu ứng viên mang trạng thái `needs_manual`.

Nếu chỉ có snapshot đã đóng băng, đặt `snapshot` trong bản sao YAML mẫu rồi chạy:

```bash
xai_cpu uv run --frozen python -m gx.adapters.xai_cpu \
  --manifest runs/xai/accepted-full/propose-snapshot.manifest.json -- \
  uv run --frozen gx-xai propose-snapshot --config runs/xai/propose-snapshot.yaml
```

Chế độ này dùng test sai và lời giải AC từ snapshot, ghi `actual_output: null`.
Khi có đầu ra quan sát từ rejudge đã lưu, dùng lệnh `propose` với YAML của XAI.
