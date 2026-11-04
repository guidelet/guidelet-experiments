# Followups và nghiệm thu còn lại

- Chờ Hậu review và gửi MERGE từng PR theo thứ tự deploy-a6000 → experiment-framework →
  rl1-learner-simulator. Không tự merge; chưa dispatch smoke trước merge được phép.
- Sau merge: kiểm deploy/launch/status qua Actions SSH, HF smoke artifact, catalog
  guidelet/experiment-runs, backup và timer thật. Bootstrap/MLflow health/GPU đã kiểm.
- Chờ snapshot HF revision SHA từ VPS và xác minh schema/provenance difficulty train-only;
  số liệu hiện tại chỉ synthetic. CodeNet không cho phép suy tác động nhân quả của hint.
- Executor baseline/SFT/RL2 codegen/hint ngoài gói này; không train model lớn/chính sách RL thật.
