# Followups và nghiệm thu còn lại

- Chờ Hậu review và gửi MERGE từng PR theo thứ tự deploy-a6000 → experiment-framework →
  rl1-learner-simulator. Không tự merge; chưa dispatch smoke trước merge được phép.
- Sau merge: kiểm deploy/launch/status qua Actions SSH, HF smoke artifact, catalog
  guidelet/experiment-runs, backup và timer thật. Bootstrap/MLflow health/GPU đã kiểm.
- Chờ snapshot HF revision SHA từ VPS và xác minh schema/provenance difficulty train-only;
  số liệu hiện tại chỉ synthetic. CodeNet không cho phép suy tác động nhân quả của hint.
- RL-1 v2 (chẩn đoán `b_a` qua `gx-run`, quyết định L7):
  - Đã tham số hóa bounds (`intercept_bounds`, `b_d_bounds`, `b_a_bounds`, `ability_bounds`) và `ftol` trong `LearnerFitConfig` (`src/gx/config.py`, `src/gx/rl1/model.py`); behavior mặc định của `kind: rl1` giữ nguyên hoàn toàn (R1).
  - Đã đăng ký `kind: rl1-diagnostic` (`RL1DiagnosticRun`, logic tại `src/gx/rl1/diagnostics.py`, config `configs/rl1/diagnose-prior-failures.yaml`). Sau khi smoke M1 xong, dispatch `run-experiment.yml` ngoài khung blackout 05:30–12:00 giờ VN để lấy số đo `b_a` nới + Wald CI trước khi chốt Giai đoạn 2 (`PFA` / trạng thái kiến thức động).
- Executor baseline/SFT/RL2 codegen/hint ngoài gói này; không train model lớn/chính sách RL thật.
- Module Judge (`src/gx/modules/judge/`):
  - **PR 1 hậu-merge (T6 smoke A6000)**: workflow `deploy.yml`/`run-experiment.yml` khóa trên `main` và `docs/CONVENTIONS.md` cấm SSH thủ công, nên sau khi PR 1 merge vào `main` cần dispatch `configs/judge/smoke_qwen3_8_27b_fp8.yaml` (5 bài `CAL-0-v2`, ngoài khung 06:00–12:00 VN), kiểm tra `pause`/`resume` giữa chừng và đính `nvidia-smi` trước/sau pause cùng log vào comment PR / báo cáo phiên.
  - **Gemma 4 FP8 trên Ampere A6000**: `configs/judge/gemma_4_26b_a4b.yaml` dùng `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`compressed-tensors`, `vllm==0.21.0`). Nếu smoke gặp lỗi trên Ampere thì dừng và báo (không fallback model tự động theo E3); bản dự phòng đã duyệt trước là `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` chỉ dùng khi có lệnh điều phối.
  - **`lak-hint` rubric strategy (A10)**: `Rubric` / `RubricRegistry` đã chừa chỗ mở rộng; không cài `lak-hint` trong PR 1.
  - **PR 2 (đo độ đồng thuận κ)**: dùng `HumanLabelCsv` (lọc `v1.4`) và output JSONL từ PR 1 để tính κ giữa LLM judge và người chấm trên `CAL-C-v1`.
  - **PR 3 (gán nhãn hàng loạt & ghi về data system)**: chạy quy mô đầy đủ trên 2 judge và đồng bộ kết quả về `guidelet-data-system` qua API đã chốt.
