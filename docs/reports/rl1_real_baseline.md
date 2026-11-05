# RL-1 trên snapshot thật — kết quả baseline

**Run đã FINISHED và được xác minh độc lập**: 4 chính sách × 3 seed, cùng các lượt sensitivity.
Kết quả policy dưới đây là **mô phỏng dùng mô hình fit từ dữ liệu thật**, không phải thử nghiệm tác động gợi ý trên người học thật.

## Lineage và hai lần chạy

| Lần | Run ID | Source commit | Budget logistic | Kết quả |
|---|---|---|---:|---|
| Đầu | `6df9f6aa0e234c75b314d78e83693827` | `404463f` | 500 | FAILED: iteration limit, chưa evaluation |
| Retry | `a46442aa0d0844dba0cc9f6df38b46cb` | `70081cf` | 2000 | FINISHED, logistic hội tụ ở 1067 iterations |

- PR #8 được Hậu MERGE; source đầy đủ: `70081cf4d1b44ccd895d5f287341f91cef5af6eb`, dirty=false.
- [Deploy xanh](https://github.com/hauuto/guidelet-experiments/actions/runs/42094891772); [launch workflow](https://github.com/hauuto/guidelet-experiments/actions/runs/42095116972). Launch xanh được kiểm tra riêng với kết quả detached run.
- [Snapshot private @ 1d0ac361](https://huggingface.co/datasets/guidelet/rl1-snapshot-v1/tree/1d0ac361ed52887ed863234c00b390dc7a4dcd13): 1.800.511 events; train/val/test nguyên gốc = 1.442.545 / 180.896 / 177.070; 2.534 problems, 28.846 users, không user giao split.
- [Model/artifacts private @ 1e0ef385](https://huggingface.co/guidelet/rl1-snapshot-baselines/tree/1e0ef385aa004a4c2be87dcce8d476e28709fbe3). Revision đầy đủ: `1e0ef385aa004a4c2be87dcce8d476e28709fbe3`.
- [tracking.csv FINISHED đã xác minh](https://huggingface.co/datasets/guidelet/experiment-runs/blob/958a7f8d93db9104ae9e0c49c84e40456c5ea6a6/tracking.csv), đúng một row cho retry. Giữ row FAILED trước đó làm lịch sử.

## Quyết định chốt trước khi xem kết quả

Objective chính là `AC_rate − 0.1 × mean_hint_level`. **λ=0.1 cố định**; λ={0,0.05,0.1,0.2} chỉ là sensitivity, không chọn lại theo kết quả đẹp nhất.
Một đơn vị mức hint trung bình/decision được quy đổi thành 0.1 AC_rate (10 điểm phần trăm). Đây là đánh đổi chuẩn tắc giữa thành công và mức hỗ trợ, hướng tới tránh hỗ trợ quá mức; không phải hệ số được dữ liệu xác nhận về hiệu quả sư phạm.
`ac_logit=[0,0.15,0.35,0.6,0.9]`, `meaningful_rate=[1,1.05,1.1,1.15,1.2]` là **giả định simulator**, không được ước lượng như tác động nhân quả từ snapshot.

## Hội tụ và dữ liệu thực sự dùng để fit

| Optimizer | Iterations | Function evaluations | Loss cuối | Raw gradient ∞ | Tiêu chí dừng được báo |
|---|---:|---:|---:|---:|---|
| logistic | 1067 | 1185 | 628358.76294894 | 51561.062 | Relative reduction of objective |
| poisson | 7 | 9 | 617943.26687578 | 9.1307108e-05 | Relative reduction of objective |

Logistic `success=true`, ftol giữ **1e-10**, budget giữ 2000; Poisson cũng success=true. Không tăng budget thêm, không nới tolerance và không chạy lại để chọn kết quả thuận lợi.
Raw gradient logistic **51561.06165 không nhỏ**. Không diễn giải thành đạt gtol hay mọi hướng gradient đều nhỏ. Theo [SciPy L-BFGS-B](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html), ftol dùng giảm objective tương đối, còn gtol dùng **projected gradient** dưới bounds; hai đại lượng khác nhau.
Fit báo thành công theo tiêu chí giảm loss tương đối đã cấu hình. Artifact không lưu projected gradient hay loss trajectory, nên không khẳng định độc lập rằng loss đã phẳng qua nhiều bước hoặc chỉ ra thành phần nào tạo raw gradient lớn nhất.
Hệ số `log1p_prior_failures` **b_a=0.0 tại cận dưới** của [0,2]; các hệ số global còn lại là intercept=0.55805976, difficulty=-0.72781210. Điều này cần được giữ trong diễn giải: mô hình này không fit ra hệ số learning dương theo prior failures. Không thay bounds sau khi xem kết quả.
Sau prepare/lọc trước fit: **1.187.326 train rows**, 23.098 train users (khác số raw train events). Validation 150.402 rows: AUC **0.675616**, mean log-likelihood **-0.660282**. Test personas: **2.888**; 6 đề/persona/seed, 17.328 đề mô phỏng cho mỗi policy/seed.

## Kết quả chính — λ=0.1, effect scale=1

Mean ± **sample SD giữa 3 seed** 11/22/33, không phải confidence interval. AC/dropout ở phần trăm; SD tương ứng là điểm phần trăm. Các metric khác giữ đơn vị gốc.

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (chỉ solved) | Objective λ=0.1 |
|---|---:|---:|---:|---:|---:|
| NONE | 92.309 ± 0.107 | 7.691 ± 0.107 | 0.00000 ± 0.00000 | 0.97886 ± 0.01011 | 0.92309 ± 0.00107 |
| random | 94.920 ± 0.108 | 5.080 ± 0.108 | 1.99967 ± 0.00727 | 0.77713 ± 0.00821 | 0.74923 ± 0.00167 |
| heuristic | 93.660 ± 0.057 | 6.340 ± 0.057 | 0.17639 ± 0.00426 | 1.03130 ± 0.01042 | 0.91896 ± 0.00054 |
| WHAT | 96.699 ± 0.101 | 3.301 ± 0.101 | 4.00000 ± 0.00000 | 0.55466 ± 0.00348 | 0.56699 ± 0.00101 |

Ở bộ giả định chính, mean objective xếp NONE > heuristic > random > WHAT. WHAT có AC rate cao hơn nhưng chịu chi phí hint; không diễn giải AC rate đơn lẻ là thắng theo objective. Không tuyên bố khác biệt có ý nghĩa thống kê chỉ từ SD của ba seed.

## Sensitivity λ — giữ effect scale=1

| λ (chỉ sensitivity) | Thứ tự mean objective |
|---:|---|
| 0.0 | WHAT > random > heuristic > NONE |
| 0.05 | heuristic > NONE > random > WHAT |
| 0.1 | NONE > heuristic > random > WHAT |
| 0.2 | NONE > heuristic > random > WHAT |

Kết quả quét không thay λ chính 0.1; việc heuristic đứng trên NONE ở λ=0.05 không phải lý do đổi λ.

## Sensitivity giả định hint — giữ λ=0.1

| Effect scale | NONE objective | random objective | heuristic objective | WHAT objective | Thứ tự mean objective |
|---:|---:|---:|---:|---:|---|
| 0.0 | 0.92309 ± 0.00107 | 0.72309 ± 0.00126 | 0.90210 ± 0.00118 | 0.52309 ± 0.00107 | NONE > heuristic > random > WHAT |
| 0.5 | 0.92309 ± 0.00107 | 0.73723 ± 0.00157 | 0.91088 ± 0.00075 | 0.55008 ± 0.00100 | NONE > heuristic > random > WHAT |
| 1.0 | 0.92309 ± 0.00107 | 0.74923 ± 0.00167 | 0.91896 ± 0.00054 | 0.56699 ± 0.00101 | NONE > heuristic > random > WHAT |
| 2.0 | 0.92309 ± 0.00107 | 0.76583 ± 0.00156 | 0.93179 ± 0.00065 | 0.58398 ± 0.00088 | heuristic > NONE > random > WHAT |

**Thứ hạng objective có đảo:** scale=2 đưa heuristic lên trên NONE tại cùng λ=0.1. Do đó kết luận chọn policy nhạy với giả định simulator; không coi NONE là tốt nhất trong mọi giả định.

| Effect scale | Thứ tự mean AC rate |
|---:|---|
| 0.0 | NONE = WHAT = heuristic = random |
| 0.5 | WHAT > random > heuristic > NONE |
| 1.0 | WHAT > random > heuristic > NONE |
| 2.0 | WHAT > random > heuristic > NONE |

`ranking_changed=true` trong artifact là cờ cho **AC-rate ranking**: scale=0 tạo đồng hạng, các scale dương phá đồng hạng. `strict_pair_reversal=false` cho AC rate: không có đảo chiều cặp strict giữa các scale. Cần phân biệt điều này với **đảo chiều objective NONE/heuristic** ở scale=2.

## Chi tiết 12 policy × seed (effect scale=1, λ=0.1)

| Policy | Seed | AC rate | Dropout | Mean hint | Meaningful-to-AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|---:|
| NONE | 11 | 0.92382271 | 0.07617729 | 0.00000000 | 0.97738631 | 0.92382271 |
| random | 11 | 0.95036934 | 0.04963066 | 1.99211288 | 0.77926889 | 0.75115806 |
| heuristic | 11 | 0.93692290 | 0.06307710 | 0.17360682 | 1.02599322 | 0.91956222 |
| WHAT | 11 | 0.96768236 | 0.03231764 | 4.00000000 | 0.55707300 | 0.56768236 |
| NONE | 22 | 0.92186057 | 0.07813943 | 0.00000000 | 0.96957556 | 0.92186057 |
| random | 22 | 0.94823407 | 0.05176593 | 2.00028231 | 0.76806037 | 0.74820584 |
| heuristic | 22 | 0.93594183 | 0.06405817 | 0.17427002 | 1.02460229 | 0.91851483 |
| WHAT | 22 | 0.96583564 | 0.03416436 | 4.00000000 | 0.55066922 | 0.56583564 |
| NONE | 33 | 0.92359187 | 0.07640813 | 0.00000000 | 0.98962759 | 0.92359187 |
| random | 33 | 0.94898430 | 0.05101570 | 2.00661077 | 0.78405497 | 0.74832323 |
| heuristic | 33 | 0.93692290 | 0.06307710 | 0.18130228 | 1.04330151 | 0.91879267 |
| WHAT | 33 | 0.96745152 | 0.03254848 | 4.00000000 | 0.55625149 | 0.56745152 |

## Giới hạn và trạng thái Sheet

- Policy evaluation vẫn là mô phỏng có điều kiện trên personas suy từ test, global model fit trên train được giữ cố định; không phải đánh giá generalization độc lập hay off-policy evaluation trên reward thật.
- Hint effects chưa quan sát/ước lượng từ dữ liệu thật. Sensitivity cho thấy lựa chọn policy có thể đổi khi thay giả định.
- b_a chạm cận 0, Poisson assumption, selection/censoring và bất định mô hình cần được nêu; sample SD của ba seed không bao phủ toàn bộ bất định đó.
- Dropout là không AC trong giới hạn simulator, không suy ra người học thật quyết định bỏ học. Meaningful-to-AC chỉ trên solved nên không so sánh như cùng một tập đề được giải ở mọi policy.
- Chưa train chính sách RL hay kiểm định tác động sư phạm; đây là baseline so sánh bốn policy cố định.
- Số liệu đã sẵn sàng cho tab RL-1. Hậu đã gửi [Sheet đích](https://docs.google.com/spreadsheets/d/1lnAd05Cdz-wpsu2qXlVzdw0eQ6hk50kUq2rk2TjNFcQ/edit). Chưa có Google Drive/Sheets kết nối; mở link chỉ tới Google Sign-in nên chưa đọc được tab/module mẫu và chưa ghi Sheet. Đã yêu cầu kết nối, giữ khung hiện có khi có quyền truy cập.

## Xác minh

Đã đọc lại model/artifacts trên HF private và đối chiếu hash với artifacts của run; xác minh tracking row FINISHED, source/dataset SHA, dirty=false, mean/sample SD/objective độc lập từ 12 rows, sensitivity đủ 4 scales × 4 λ và scale=1 khớp main evaluation. OPS_LOG.md chứa mọi lệnh SSH và kết quả. Không refit trong bước xác minh.
