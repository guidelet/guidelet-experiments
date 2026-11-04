# Followups ngoài phạm vi hoặc cần người vận hành

- Chờ Hậu/Khôi bootstrap A6000 và giới hạn environment A6000 chỉ main; chưa xác minh
  runner online, MLflow /health, GPU, deploy và smoke thật. SSH bootstrap/health đã được cho phép; chờ authorized_keys và token runner.
- GitHub CLI portable đã cài nhưng chưa đăng nhập. Dùng link tạo PR thủ công;
  chưa thể xác minh CI qua API. Không lấy credential từ Git helper.
- Snapshot RL chưa có revision SHA: chờ Hậu chạy uploader trên VPS.
- Xác minh schema/tên file và provenance độ khó upstream khi có snapshot; nếu độ khó
  dùng val/test thì cần bản tính từ train trước nghiệm thu. Không suy ra hiệu ứng gợi ý từ CodeNet.
- Baseline/SFT/RL2 của codegen/hint là executor tương lai; gói này chỉ hiện thực smoke và RL1 heuristic,
  không train model lớn hoặc chính sách RL thật.
