# Followups ngoài phạm vi hoặc cần người vận hành

- Chờ Hậu/Khôi bootstrap A6000 và giới hạn environment A6000 chỉ main; chưa xác minh
  runner online, MLflow /health, GPU, deploy và smoke thật. SSH bootstrap/health đã được cho phép; chờ authorized_keys và token runner.
- GitHub CLI portable đã cài nhưng chưa đăng nhập. Dùng link tạo PR thủ công;
  chưa thể xác minh CI qua API. Không lấy credential từ Git helper.
- Snapshot RL chưa có revision SHA: chờ Hậu chạy uploader trên VPS.

- Cập nhật: bỏ self-hosted runner theo review; chờ Hậu thêm deploy public key và 5 environment secrets SSH. Không cần registration token.
