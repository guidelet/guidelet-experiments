# RL-1: mô hình người học và giới hạn

Snapshot thật đã upload private, revision được pin trong `configs/rl1/snapshot.yaml`.
Run baseline thật đã FINISHED sau khi logistic hội tụ ở 1067 iterations, ftol=1e-10 giữ
nguyên; xem `docs/reports/rl1_real_baseline.md` để phân biệt kết quả thật với các PR dữ liệu
giả trước đó. Policy evaluation vẫn là mô phỏng. Không train chính sách RL, không dùng GPU
cho tính toán mô hình này. Testgen không nằm trong gói.

## Dữ liệu và split

Nguồn production duy nhất: dataset private `guidelet/rl1-snapshot-v1` theo commit SHA đầy đủ.
`configs/rl1/snapshot.yaml` pin SHA đã xác minh; `.yaml.example` giữ placeholder cho snapshot mới.
Snapshot thật dùng `events/part-*.parquet`, `problems.parquet`; loader đọc các part theo tên
đã sắp xếp, yêu cầu cùng schema. Uploader cấu hình đường dẫn và ánh xạ tên cột nguồn → tên
chuẩn trong `configs/rl1/upload.yaml`; bảng đơn CSV/Parquet vẫn được hỗ trợ.

Difficulty được dẫn xuất bằng Strategy `DifficultyEstimator`, cài đặt `TrainFirstAttemptBeta`
qua `DifficultyRegistry`. Chỉ chọn `split=train`, trên mỗi cặp `(user_id,problem_id)` chọn
`attempt_no` nhỏ nhất; `fail_first = verdict_group != AC`. Không lọc meaningful/solved trước
bước này, không dùng `rating`, `problem_level`, `first_ac_rate` hay outcome val/test.
Nếu minimum attempt_no trùng trên cùng cặp, dừng thay vì phụ thuộc thứ tự dòng.

`difficulty = (n_fail_first + alpha) / (n_pairs + alpha + beta)`, mặc định alpha=beta=1
trong YAML, dương và hữu hạn. Thang 0–1, cao là khó. Đề không có cặp train nhận
`alpha/(alpha+beta)` (mặc định 0.5) và `difficulty_imputed=true`. Lưu cùng problems các cột
`difficulty`, `difficulty_imputed`, `difficulty_n_pairs`, `difficulty_n_fail_first`.
Các cột difficulty có sẵn luôn bị ghi đè trong bản staging, không sửa nguồn.

Kiểm user không giao nhau giữa train/val/test, đủ schema, boolean, verdict và difficulty hữu hạn.
Loại các lần nộp sau khi đã AC; giữ failure có ý nghĩa và first AC. **AC không nhất thiết có
`is_meaningful=true`**, nên không lọc mất AC. Target là xác suất AC của lần nộp tiếp theo trong
chuỗi quan sát rút gọn này, không phải tất cả lần gõ/nộp code; khác biệt chọn mẫu là một hạn chế.
`prior_failures` chỉ đếm failure có ý nghĩa trước outcome hiện tại, không dùng outcome tương lai.

Thống kê mô tả dùng **chỉ train** trước lọc meaningful: phân bố meaningful failures trước first AC
theo problem_level, tỷ lệ chuỗi chưa có AC, các phân vị thời gian giữa hai lần nộp.
“Bỏ cuộc quan sát” chỉ nghĩa snapshot kết thúc chưa AC, có right censoring; không suy ra ý định bỏ học.

## Lựa chọn mô hình

Mô hình logistic có random intercept theo user, đơn giản để giải thích và kiểm toán:

`logit P(AC next) = b0 + user_ability + b_d * standardized_difficulty + b_a * log(1 + prior_failures)`.

Fit penalized maximum likelihood trên **chỉ train** bằng L-BFGS-B, analytic gradient.
Ability có penalty Gaussian unit variance; hệ số chung penalty 0.01; ràng buộc `b_d ≤ 0`,
`0 ≤ b_a ≤ 2`. Difficulty mean/std lấy từ train. Đây là đường baseline dễ kiểm tra,
không triển khai particle filter/MPC của mô hình gốc; không khẳng định tái lập bài Chung và cs.
Độ lệch chuẩn ability lấy từ các MAP offsets train (floor 0.1), có thể đánh giá thấp bất định.

Số meaningful failures mỗi user/problem/session khớp Poisson log-linear theo difficulty trên train.
Trong simulator mỗi decision là một cửa sổ quan sát giả định; số opportunity lấy từ Poisson này,
cho phép 0. Giả định quy đổi session sang cửa sổ decision **chưa được hiệu chỉnh thực nghiệm**.
Failure là meaningful, successful AC kết thúc và không cộng vào meaningful failures theo schema.
Poisson có thể không phù hợp overdispersion, dữ liệu censored và submission phụ thuộc nhau.

Val: user mới, tích phân xấp xỉ Gaussian ability prior train bằng 31 điểm quantile, báo mean
Bernoulli log-likelihood và AUC nếu có cả hai lớp. Không fit offset từ nhãn val, không chọn siêu tham số bằng test.

Test: đóng băng mọi hệ số chung; suy ra MAP ability và effort có shrinkage từ lịch sử **test** để
tạo persona mô phỏng, như yêu cầu đánh giá trên người học khớp từ test. Đây là đánh giá mô phỏng
**có điều kiện trên test**, không phải dự báo tổng quát hóa độc lập hoặc off-policy evaluation
trên reward thật. Profile test không quay lại train hoặc validation.

## Trạng thái, hành động, kết thúc

Trạng thái ẩn gồm ability persona, tốc độ học `b_a`, effort Poisson và số failures đã tích lũy.
Quan sát chỉ gồm chỉ số đề, số meaningful failures hiện tại, AC gần nhất và số failure mới.
Episode gồm một persona làm chuỗi đề lấy từ phân bố đề test, mặc định 6 đề. Mỗi đề kết thúc AC,
10 meaningful failures hoặc 15 decisions; chuyển đề đặt lại failure/hint. Episode hết chuỗi thì terminated.
`reset(seed)`/`step(action)` theo Gymnasium; step trả `(obs,reward,terminated,truncated,info)`.
Reward hiện chỉ diagnostic AC=1, không dùng tối ưu hay tuyên bố trade-off giáo dục đã được chốt.

Không gian hành động **tạm giả định**, cấu hình xác nhận thứ tự:
`NONE, WHY, HOW, WHERE, WHAT`; WHAT là thay đổi bằng lời, không phát code. Simulator chỉ dùng chỉ số mức,
không tự sinh nội dung gợi ý. Policy NONE, random uniform, WHAT, heuristic `min(4, failures//k)`.
Heuristic dùng số failure của đề hiện tại, tăng một mức mỗi k failures quan sát được,
AC hoặc bỏ đề thì về NONE. Một batch có thể vượt nhiều ngưỡng trước decision tiếp theo.

## Hiệu ứng gợi ý và độ nhạy

CodeNet không có dữ liệu cấp gợi ý: **không học được tác động nhân quả của gợi ý**.
YAML giả định cộng logit AC `[0,.15,.35,.6,.9]`, nhân Poisson `[1,1.05,1.1,1.15,1.2]`.
Độ nhạy scale `[0,.5,1,2]`: logit nhân scale, rate thành `1+scale*(multiplier-1)`.
Schema cho scale [0,3], từ chối nonfinite/nonpositive rates; có thể cấu hình hiệu ứng âm
để kiểm giả thuyết ngược. Không diễn giải WHAT tốt hơn là bằng chứng gợi ý cụ thể hữu ích.

Mỗi policy chạy >=3 seed distinct. Common random numbers theo persona/problem/decision và
trial index giữ cùng nguồn ngẫu nhiên giữa chính sách/scales, RNG riêng cho policy random.
Báo mean ± **sample SD giữa seed**, không phải confidence interval giữa người học:
AC rate / đề, meaningful failures tới AC (chỉ solved, có selection bias), mức hint trung bình
/ decision (0..4, tính cả decision không có attempt), dropout / đề. Objective bổ sung theo yêu cầu review ở mục dưới; sensitivity xếp theo AC riêng, báo đồng thời chi phí. Scale 0 có thể hòa hạng;
thứ tự hiển thị hòa theo alphabet, thay đổi hạng nhỏ có thể do Monte Carlo noise.

## Uploader và cách chạy

Chỉ sau lệnh `MERGE` cho PR code: chuyển main bằng Git bundle vào checkout riêng
`~/gx-upload/`, cài theo lockfile. `/srv` chỉ đọc; không dùng checkout production app.

```bash
uv sync --frozen
# Token được truyền qua stdin vào ~/.secrets/hf_token (600); không log giá trị.
# Tạo staging ngoài /srv, giữ nguyên checkout riêng cho lần sau.
mkdir -p ~/gx-upload/tmp
export TMPDIR="$HOME/gx-upload/tmp"
uv run python scripts/upload_rl_snapshot.py --source /srv/guidelet/snapshots/rl/v1/ \
  --config configs/rl1/upload.yaml
```

Strategy manifest v1 kiểm `outputs` (đúng tập file, byte size và SHA256), `counts.events`,
`reconciliation`, toàn bộ counts theo split/language/verdict_group. V1 không khai báo số dòng
problems: xác thực file gốc bằng hash, ghi số dòng quan sát vào manifest HF. Strategy cũ
vẫn kiểm row counts ở `row_counts`/`tables`/`files` theo filename/stem.

Chỉ làm việc trên bản staging: kiểm manifest nguồn, dẫn xuất difficulty, kiểm schema và
user isolation, rồi publish qua Hub port/HuggingFaceAdapter (private bắt buộc). Giữ manifest
nguồn trong `snapshot_counts.json`. Manifest HF mới chứa `metadata.difficulty` (công thức,
tham số, source split, số đề imputed), upload config, số dòng từng split và số users.
Hash manifest bao gồm metadata và file inventory; loader xác thực được cả định dạng cũ lẫn mới.
Uploader in metadata và revision SHA. Cần RAM đọc hai bảng và dung lượng tạm cho staging;
chi tiết lần upload và xác minh snapshot thật nằm trong `OPS_LOG.md`.

Sau upload, xác minh repo private/revision và manifest ở revision đó, rồi xóa
`~/.secrets/hf_token` kể cả khi upload lỗi; không xóa `~/gx-upload`.

Điền SHA thật vào config, commit qua PR, merge rồi dispatch `run-experiment.yml` với config đó.
Mọi run RL1 qua `gx-run`, experiment MLflow `rl1`, báo cáo/model/evaluation/sensitivity là artifacts.
`configs/rl1/synthetic.yaml` dùng để kiểm CPU khi chờ snapshot, không thay cho nghiệm thu dữ liệu thật.

API: [Gymnasium Env](https://gymnasium.farama.org/api/env/),
[SciPy minimize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html).


## Objective và policy Strategy sau review

`objective = AC_rate − lambda × mean_hint_level`, lambda cấu hình `objective_lambda`,
giá trị chính **0.1**, chốt trước khi xem kết quả. Mean hint là mức trung bình / decision (0..4), cùng định nghĩa metric cũ;
không chia lại cho 4. `objective_lambdas: [0,0.05,0.1,0.2]` là phân tích bắt buộc.
Phần quét chỉ là phân tích độ nhạy, không chọn lại lambda theo kết quả đẹp nhất.
Từng seed tính objective từ cặp AC/hint của seed đó rồi mới mean ± sample SD, giữ covariance.
Không phải tối ưu chính sách RL. Lambda thay trade-off giáo dục do người thiết kế chọn,
không được suy ra từ CodeNet. Các hệ số hint vẫn là giả định; bảng xếp hạng objective cần
được đọc cùng AC/dropout/cost và toàn bộ sensitivity hint-scale × lambda.

`policies` trong YAML là danh sách PolicySpec `{name,parameters}`. Registry resolve strategy
từ tên; 4 class độc lập NonePolicy/RandomPolicy/HeuristicPolicy/WhatPolicy cài Policy Protocol.
Thêm policy mới bằng registration ở composition hoặc package entry point gx.rl1.policies,
không sửa policy/factory cũ. Heuristic k có thể cấu hình theo strategy; seed tách với env RNG.
Framework run lifecycle không lặp trong RL1; RL1Run chỉ cài work hook.

## Ngân sách hội tụ mô hình người học

`rl1.learner_fit.logistic_max_iterations` kiểm soát giới hạn iterations L-BFGS-B cho logistic
learner, số nguyên 1–10000, mặc định giữ 500. Config snapshot thật đặt 2000 sau khi lần chạy
đầu bị chặn ở 500. Đây là ngân sách optimizer, không thay mô hình/loss, regularization,
bounds, train split hoặc `ftol=1e-10`; không dùng để chọn policy/lambda theo kết quả test.
Retry thật `a46442aa0d0844dba0cc9f6df38b46cb` đã hội tụ logistic ở 1067 iterations
và Poisson ở 7 iterations; xác minh artifacts/tracking FINISHED trên HF private.
Không tăng budget tiếp và không nới ftol. Diagnostics vẫn phải được đọc theo đúng
tiêu chí dừng được báo; raw gradient lớn không đồng nghĩa projected gradient lớn.

Hết ngân sách vẫn là lỗi, không nhận nghiệm chưa hội tụ. `fit_diagnostics.json` lưu
success/message, iterations, số lần đánh giá hàm, loss và raw gradient infinity norm;
raw gradient không phải projected gradient và không thay tiêu chí hội tụ của L-BFGS-B.
Khi fit lỗi, diagnostics được lưu vào MLflow trước khi ném lại exception; khi thành công,
logistic/Poisson diagnostics đi cùng learner model và artifacts. Run failed trước evaluation
không có số liệu policy để đưa vào Sheet.
