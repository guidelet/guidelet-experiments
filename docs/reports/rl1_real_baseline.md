# RL-1 trên snapshot thật — báo cáo baseline

Trạng thái: **FAILED ở bước fit logistic learner**; chưa chạy policy evaluation, chưa có số liệu để điền tab RL-1.

## Quyết định trước khi xem kết quả

- Objective chính: `AC_rate − 0.1 × mean_hint_level`, theo config và quyết định của Hậu.
  λ=0.1 cố định cho báo cáo chính; quét λ={0,0.05,0.1,0.2} chỉ là phân tích độ nhạy.
  Không chọn lại λ theo chính sách hay kết quả thuận lợi nhất.
- Ý nghĩa quy đổi của giá trị đã chọn: tăng một đơn vị mức gợi ý trung bình/decision
  phải bù bằng 0.1 AC_rate (10 điểm phần trăm) để objective không giảm. Đây là đánh đổi
  chuẩn tắc giữa thành công và mức hỗ trợ, hướng tới tránh hỗ trợ quá mức; không phải hệ
  số được dữ liệu xác nhận hay một ước lượng hiệu quả sư phạm.
- `ac_logit=[0,0.15,0.35,0.6,0.9]` và `meaningful_rate=[1,1.05,1.1,1.15,1.2]`
  là giả định simulator, không phải tác động gợi ý ước lượng từ snapshot thật.
  Báo cáo sensitivity_scales={0,0.5,1,2}, cả giá trị và thay đổi thứ hạng/objective.

## Lineage

- Main/source: `404463f547239088f5c437fc07693668c46ddd9b` (PR #7 đã merge).
- Dataset private: `guidelet/rl1-snapshot-v1` @ `1d0ac361ed52887ed863234c00b390dc7a4dcd13`.
- Config: `configs/rl1/snapshot.yaml`; NONE/random/heuristic(k=2)/WHAT × seeds 11/22/33.
- Workflow: https://github.com/hauuto/guidelet-experiments/actions/runs/42088803168 .
- MLflow run_id: `6df9f6aa0e234c75b314d78e83693827`, dirty=false.

## Giới hạn diễn giải

Dữ liệu thật dùng để fit mô hình người học trên train và kiểm định trên val. Đánh giá policy
vẫn là mô phỏng có điều kiện trên persona suy ra từ test, không phải thử nghiệm sư phạm
hay off-policy evaluation của tác động gợi ý thật. Không train chính sách RL. Cần giữ rõ
selection/censoring, Poisson assumption, giả định hint và khả năng SD giữa ba seed chưa
phản ánh đầy đủ bất định mô hình/dữ liệu. AC/dropout là outcome trong giới hạn simulator;
meaningful_to_ac chỉ trên các đề giải được. Mean ± sample SD giữa ba seed, không phải CI.


## Kết quả vận hành lần đầu

Workflow launch thành công, nhưng detached MLflow/systemd run thất bại:
`Logistic learner fit failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`.
Code main giới hạn L-BFGS-B ở 500 iterations; không nghiệm thu nghiệm chưa hội tụ.
Systemd unit đã kết thúc exit=1, MLflow FAILED, metrics rỗng. Không có 12 dòng policy/seed,
không có kết quả sensitivity để diễn giải hay chọn lambda. Không tạo số liệu thay thế.

Tracking row FAILED đã lưu trong private dataset experiment-runs:
[tracking.csv tại revision 7dcdafef288e913fe4dbae102c0e0f5d40abdb52](https://huggingface.co/datasets/guidelet/experiment-runs/blob/7dcdafef288e913fe4dbae102c0e0f5d40abdb52/tracking.csv).

## Bản sửa chờ review

Đưa giới hạn logistic iterations vào config typed; config snapshot thật đề xuất 2000,
giữ default 500 cho caller/config cũ. Giữ nguyên loss, regularization, bounds và ftol;
không sửa lambda hay giả định hint. Bổ sung artifacts chẩn đoán hội tụ khi thành công/lỗi.
Chưa biết 2000 có đủ cho dữ liệu thật: chỉ được xác nhận sau khi run mới hội tụ.

Chờ MERGE PR sửa rồi deploy main xanh và dispatch lại qua workflow. Nếu cùng hướng sửa
thất bại hai lần thì dừng và báo theo quy tắc vận hành; chưa chạy lại trong lần chuẩn bị này.
Sau khi có số: báo bảng 4 policy mean ± sample SD (3 seed), giữ chi tiết 12 policy/seed,
quét lambda và effect scales là sensitivity riêng, rồi điền tab RL-1 Hậu tạo theo khung Sheet.
