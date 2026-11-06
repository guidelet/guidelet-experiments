# Baseline M1 và M2 trên A6000

Trạng thái: Chờ merge/deploy gpu-shared-scheduling; chưa model nào chạy

gpu_shared=true. Ngân sách VRAM dùng đơn vị GiB (1024 MiB).

## Dữ liệu và cấu hình đóng băng

```json
{}
```

Seed: 42. M1: 14 đề ≤1400, 14 đề 1500–1900, 12 đề ≥2000. Danh sách contest/ngày trong dataset problems.json và selection.json.

OlympicCoder được train trên Codeforces. Cột source_split=train chỉ là chỉ báo có thể nhiễm, không chứng minh model đã thấy đề. Tỉ lệ có thể nhiễm thận trọng: 40/40 cho OlympicCoder; tỉ lệ trùng thực tế với tập train model chưa xác định.

## M1

| Model | Cỡ | Lượng tử | Ngôn ngữ | pass@1 | Wilson 95% | ≤1400 | 1500–1900 | ≥2000 | CE | TLE | Parse lỗi | Token TB | Giây/đề | VRAM của server MiB | VRAM trống lúc bắt đầu MiB | run_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

## M2

| Model | Lộ code | Tiếng Việt | Đúng 4 mức | Độ dài TB (ký tự/từ) | Giây/bài | VRAM của server MiB | VRAM trống lúc bắt đầu MiB | run_id | 10 mẫu chấm tay |
|---|---|---|---|---|---|---|---|---|---|

## Judge không hỗ trợ

Chưa ghi nhận đề bị loại khỏi mẫu số.

## Model bỏ qua / bị chặn


## Giới hạn

40 đề, 1 mẫu/đề; có thể nhiễm dữ liệu huấn luyện. Judge nội bộ chưa đối chiếu Codeforces; token checker chỉ dùng đề không cần checker đặc biệt. VRAM là đỉnh của các process thuộc session vLLM phía mình, lấy mẫu nvidia-smi mỗi 0.2 giây, gồm cả nạp model và KV cache. Thời gian/đề đo khi dùng chung GPU, không so sánh tốc độ với các run chạy riêng GPU. Đó là độ trễ request, không gồm chuẩn bị môi trường/model. M2 chỉ dùng official tests khả dụng và chỉ giữ submission bị judge bác bỏ; không khẳng định có đủ toàn bộ test của đề. Nhận diện ngôn ngữ bằng Lingua, chỉ số lộ code/4 mức là heuristic. Lỗi parse nằm trong mẫu số pass@1, không tính thành CE. Không chạy Python tùy chọn khi chưa có ngân sách cụ thể.

## Dòng cho Sheet

M1

```tsv
Model	pass@1 (x/40)	Thời gian/đề	VRAM
```

M2 (cột chấm tay trống)

```tsv
Model	Lộ code (x/40)	Trả lời tiếng Việt (x/40)	Điểm chấm tay
```
