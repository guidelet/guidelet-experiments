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
- M2-FT: bổ sung tài liệu quy tắc code chuẩn khi có bản `claude/QUY-TAC-CODE.md`.
