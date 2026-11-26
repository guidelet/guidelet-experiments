# Báo cáo khảo sát mô hình người học (RL-1 v2 — Giai đoạn 1)

> **Lineage & Bối cảnh chốt (không mở lại):**
> - [Số đo trong repo] Baseline RL-1: MLflow run `a46442aa0d0844dba0cc9f6df38b46cb` (commit `70081cf4d1b44ccd895d5f287341f91cef5af6eb`, dirty=false), snapshot `guidelet/rl1-snapshot-v1` @ `1d0ac361ed52887ed863234c00b390dc7a4dcd13`.
> - [Số đo trong repo] Kết quả baseline (objective $\lambda = 0{,}1$, effect scale = 1, 3 seed 11/22/33): NONE $0{,}9231 \pm 0{,}0011$; heuristic $0{,}9190 \pm 0{,}0005$; random $0{,}7492 \pm 0{,}0017$; WHAT $0{,}5670 \pm 0{,}0010$. Validation AUC $0{,}6756$ (làm tròn $0{,}676$), validation log-likelihood $-0{,}6603$.
> - [Số đo trong repo] Tham số học $b_a = 0{,}0$ tại cận dưới của khoảng $[0, 2]$; tác động gợi ý trong simulator hiện tại là giả định; thứ hạng objective đảo chiều ở effect scale = 2 (heuristic $0{,}9318 >$ NONE $0{,}9231$).
> - Thứ tự công việc đã chốt: (1) nâng mô hình người học để trạng thái kiến thức thay đổi theo thời gian $\rightarrow$ (2) chạy lại RL-1 $\rightarrow$ (3) reward + replay buffer. Giai đoạn 1 chỉ thực hiện bước (1) ở mức độ khảo sát và phân tích, không sửa `src/` hoặc `configs/`.

---

## A. Mô hình người học hiện tại

### 1. Mô tả chi tiết theo mã nguồn hiện hành

#### a. Công thức toán học và các biến
[Có nguồn: `docs/rl1_model.md:43`, mã nguồn `src/gx/rl1/model.py:58-79`]

Mô hình dự đoán xác suất giải đúng (Accepted - AC) ở lần nộp kế tiếp là mô hình Logistic Regression có random intercept theo người dùng (user ability) và penalized likelihood:

$$\text{logit}(P(\text{AC next})) = b_0 + u_i + b_d \cdot \frac{d_j - \bar{d}}{\sigma_d} + b_a \cdot \log(1 + \text{prior\_failures})$$

Trong đó:
- $b_0$: Hệ số chặn toàn cục (global intercept), được ước lượng trên toàn bộ tập train (`src/gx/rl1/model.py:58-64`).
- $u_i$: Random intercept đặc trưng cho năng lực (ability) của người dùng $i$ (`src/gx/rl1/model.py:69, 76`).
- $d_j$: Độ khó của bài toán $j$ (`src/gx/rl1/data.py:74-76`), được tính từ trước theo Strategy `TrainFirstAttemptBeta` chỉ trên tập train (`src/gx/rl1/difficulty.py:25-75`):
  $$d_j = \frac{n_{\text{fail\_first}} + \alpha}{n_{\text{pairs}} + \alpha + \beta} \quad (\alpha = \beta = 1)$$
- $\bar{d}, \sigma_d$: Trung bình và độ lệch chuẩn của $d_j$ trên tập train (`src/gx/rl1/model.py:152-153`).
- $\text{prior\_failures}$: Số lần nộp thất bại có ý nghĩa trước lần nộp hiện tại trên bài toán $j$ (`src/gx/rl1/data.py:83-85`).
- $b_d$: Hệ số độ khó chuẩn hóa (standardized difficulty).
- $b_a$: Hệ số tốc độ học theo số lần thất bại trước đó ($\log(1 + \text{prior\_failures})$).

Mô hình bổ trợ Poisson (`src/gx/rl1/model.py:104-142`):
Khớp số lần nộp failure có ý nghĩa trong một session theo độ khó chuẩn hóa: $\log(\lambda) = w_0 + w_1 \cdot \frac{d_j - \bar{d}}{\sigma_d}$.

#### b. Cách tính `prior_failures` (phạm vi đếm và điều kiện reset)
[Mã nguồn: `src/gx/rl1/data.py:72-88`]
- Chuẩn bị dữ liệu (`src/gx/rl1/data.py:77-85`):
  1. Dữ liệu được sắp xếp ổn định theo `["user_id", "problem_id", "ts", "attempt_no"]` (`line 77`).
  2. Lọc bỏ các lần nộp sau khi đã AC: `~frame.solved_before` (`line 78`).
  3. Giữ các lần nộp có ý nghĩa hoặc là first AC: `frame.is_meaningful | frame.is_first_ac` (`line 80`).
  4. Gán nhãn $ac = 1$ nếu `verdict_group == "AC"` (`line 81`).
  5. Đánh dấu failure: `failure = (is_meaningful & (ac == 0))` (`line 82`).
  6. Tính số lần thất bại trước:
     ```python
     frame["prior_failures"] = (
         frame.groupby(["user_id", "problem_id"]).failure.cumsum() - frame.failure
     )
     ```
     (`src/gx/rl1/data.py:83-85`)
- **Phạm vi đếm:** Chỉ đếm số lần thất bại có ý nghĩa (`failure == 1`) **trong cùng một cặp `(user_id, problem_id)`**.
- **Khi nào reset:** `prior_failures` được reset về 0 ngay khi người dùng chuyển sang `problem_id` mới (do nhóm theo `groupby(["user_id", "problem_id"])`). Số lần thất bại hoặc thành công ở các bài toán trước hoàn toàn không được tích lũy sang bài toán tiếp theo.

#### c. Ability tĩnh hay động
- **Trong quá trình huấn luyện (`src/gx/rl1/model.py:52-101`):**
  $u_i$ là một giá trị vô hướng (scalar) tĩnh cố định cho mỗi user $i$ trong suốt toàn bộ lịch sử nộp bài của họ ở tập train.
- **Trong quá trình đánh giá validation (`src/gx/rl1/model.py:170-189`):**
  Tập validation bao gồm các user hoàn toàn mới (`line 173-174`). Mô hình không tối ưu $u_i$ trên validation, mà tích phân xấp xỉ (marginalize) theo phân bố tiên nghiệm Gaussian của ability train:
  $$u \sim \mathcal{N}(0, \sigma_{\text{ability}}^2)$$
  sử dụng 31 điểm phân vị Gaussian (`norm.ppf((np.arange(31) + 0.5) / 31) * model.ability_sd`, `line 176`).
- **Trong quá trình tạo Persona mô phỏng cho tập Test (`src/gx/rl1/model.py:192-224`):**
  Mỗi user thuộc tập test được tính một giá trị MAP ability tĩnh $u \in [-5, 5]$ (`line 203-212`) và nỗ lực tĩnh `effort` $\in [0{,}25; 4]$ (`line 214-222`) dựa trên toàn bộ lịch sử test.
- **Trong Simulator (`LearnerEnv`, `src/gx/rl1/env.py:17-125`):**
  Persona giữ nguyên $u_{\text{profile}}$ cố định không đổi trong toàn bộ episode (mặc định 6 đề).
- **Kết luận:** Ability hoàn toàn là **biến tĩnh (static)**, không có bất kỳ cơ chế cập nhật động nào trong quá trình người học tương tác.

#### d. Ràng buộc (Bounds) và hàm mục tiêu tối ưu
[Mã nguồn: `src/gx/rl1/model.py:68-88`]
- Hàm mất mát penalized negative log-likelihood:
  $$\mathcal{L}(b, u) = \sum_{k} \left[ \log(1 + e^{\text{logits}_k}) - y_k \cdot \text{logits}_k \right] + 0{,}5 \sum_{i} u_i^2 + 0{,}005 \sum_{m=0}^2 b_m^2$$
  (`line 71-72`).
- Thuật toán tối ưu: L-BFGS-B với gradient giải tích (`line 73-85`).
- Ràng buộc tham số (`src/gx/rl1/model.py:86`):
  - $b_0 \in [-8, 8]$
  - $b_d \in [-5, 0]$ (ràng buộc không dương: đề khó hơn thì xác suất AC không được tăng)
  - $b_a \in [0, 2]$ (ràng buộc không âm: nhiều lần thử sai hơn thì xác suất AC không được giảm)
  - $u_i \in [-5, 5]$ cho từng user.
- Ngân sách tối ưu: `ftol = 1e-10`, `maxiter = 2000` (`configs/rl1/snapshot.yaml:19`).

#### e. Dữ liệu fit và đánh giá validation
[Mã nguồn: `src/gx/rl1/model.py:148-189`, `docs/reports/rl1_real_baseline.md:25-36`]
- **Dữ liệu fit:** Chỉ dùng split `train` (`src/gx/rl1/model.py:148-149`).
  - [Số đo trong repo] Số dòng train sau prepare: 1.187.326 dòng, 23.098 user (từ tổng số 1.442.545 raw train events).
- **Đánh giá validation:**
  - [Số đo trong repo] 150.402 dòng validation (từ 180.896 raw val events). Số lượng validation user: chưa có trong artifact `validation.json`.
  - Metric:
    - `val_log_likelihood`: Trung bình Bernoulli log-likelihood = $-0{,}660282$.
    - `val_auc`: Diện tích dưới đường cong ROC = $0{,}675616$ (xấp xỉ $0{,}676$).

---

### 2. Các điểm khiến người học ảo không có trạng thái kiến thức thay đổi theo thời gian

Dựa trên cấu trúc mã nguồn của `src/gx/rl1/env.py` và `src/gx/rl1/model.py`, người học ảo hiện tại hoàn toàn vô cảm với tiến trình học tập do các nguyên nhân sau:

1. **Xuyên đề (Across problems): Trạng thái bị tẩy xóa hoàn toàn khi chuyển bài**
   - Trong `LearnerEnv.step` (`src/gx/rl1/env.py:120-122`):
     ```python
     if finished:
         self.problem += 1
         self.failures = self.decisions = 0
     ```
   - Khi một đề kết thúc (dù giải thành công AC, hay bỏ cuộc do quá 10 failures hoặc 15 decisions), biến `failures` và `decisions` bị reset hoàn toàn về 0.
   - Năng lực người học `self.profile["ability"]` không hề được cập nhật. Kết quả là khi bước sang đề thứ 2, thứ 3... người học ảo quay trở lại trạng thái ban đầu giống hệt như chưa từng giải bài nào trước đó.

2. **Trong một đề (Within a problem): Tham số học $b_a = 0{,}0$ triệt tiêu tiến bộ**
   - Về mặt lý thuyết, công thức logit có thành phần $b_a \cdot \log(1 + \text{prior\_failures})$ (`src/gx/rl1/env.py:102`). Nếu $b_a > 0$, mỗi lần thử sai sẽ làm tăng nhẹ xác suất AC ở lần kế tiếp (thể hiện sự mò mẫm có học hỏi).
   - Tuy nhiên, trong run baseline thực tế `a46442aa0d0844dba0cc9f6df38b46cb`, mô hình hội tụ với **$b_a = 0{,}0$ ngay tại cận dưới của khoảng $[0, 2]$** (`OPS_LOG.md:2061`).
   - Vì $b_a = 0{,}0$, đại lượng $b_a \cdot \log(1 + \text{failures}) = 0{,}0 \times \dots = 0$ tại mọi bước!
   - Hệ quả: Xác suất giải đúng ở lần nộp thứ 1, thứ 2, thứ 5 hay thứ 10 là **hoàn toàn như nhau** (nếu không có hành động cấp gợi ý `hint_logit`). Người học ảo không hề thông minh hơn hay tiến bộ hơn sau các lần nộp bài sai trong cùng một bài toán.

3. **Không ghi nhận lịch sử thành công (Successes are not accumulated)**
   - Mô hình chỉ đếm số lần thất bại (`prior_failures`). Khi người học AC, bài toán kết thúc ngay lập tức và thành công đó không bao giờ được lưu vào bất kỳ biến trạng thái nào để hỗ trợ các bài toán tương tự về sau.

---

## B. Vì sao $b_a = 0$ — Chẩn đoán bằng số (chỉ trên split train)

### 1. Phân tích hiện tượng và các giả thuyết kỹ thuật

Hiện tượng $b_a = 0{,}0$ chạm cận dưới $[0, 2]$ có thể bắt nguồn từ 3 nhóm nguyên nhân độc lập hoặc kết hợp:

1. **Do đặc tả biến (Feature specification) [Suy luận]:**
   - Biến $\log(1 + \text{prior\_failures})$ được kỳ vọng mang dấu dương ($b_a > 0$) với giả định rằng "thử sai giúp học sinh tiến bộ".
   - Tuy nhiên, trong lập trình thực tế, học sinh làm đúng ngay lần đầu thường là những học sinh giỏi hoặc gặp bài dễ. Ngược lại, những học sinh phải nộp đi nộp lại nhiều lần ($\ge 5-10$ lần) thường là những người đang bị bế tắc (stuck/bug), thiếu kỹ năng hoặc chọn thuật toán sai cơ bản.
   - Khi đó, trong dữ liệu thực, xác suất AC ở lần nộp thứ $k$ khi $k$ lớn có thể **thấp hơn** xác suất AC ở lần nộp đầu tiên. Khi bị ép vào ràng buộc $b_a \ge 0$, optimizer buộc phải ghì $b_a$ về cận dưới $0{,}0$ để tránh làm tăng hàm mất mát.
2. **Do chọn mẫu (Sample selection) [Suy luận]:**
   - Dữ liệu train đã lọc qua `prepare()`: loại bỏ mọi submission sau first AC, chỉ giữ meaningful failures và first AC (`src/gx/rl1/data.py:78-80`).
   - Những chuỗi nộp dài không AC kết thúc bằng việc bỏ cuộc (right censoring) chiếm tỉ lệ nhất định trong tập train. Tác động của nhóm bỏ cuộc này kéo tụt tỷ lệ AC của các nhóm `prior_failures` cao.
3. **Do ràng buộc tối ưu (Optimization bounds) [Suy luận]:**
   - Ràng buộc $b_a \in [0, 2]$ là một tiên nghiệm (prior assumption) chủ quan được áp đặt trong code (`src/gx/rl1/model.py:86`). Nếu bản chất thực của dữ liệu có độ dốc âm ($b_a < 0$), ràng buộc này sẽ tạo ra active bound tại $0{,}0$.

---

### 2. Thiết kế chẩn đoán qua `gx-run` (`kind: rl1-diagnostic`)

Logic chẩn đoán đã được chuyển từ script độc lập vào domain module `src/gx/rl1/diagnostics.py`, kết hợp tham số hóa bounds trong `LearnerFitConfig` (`src/gx/config.py`, `src/gx/rl1/model.py`) và executor `RL1DiagnosticRun` (`src/gx/rl1/experiment.py`, đăng ký trong `default_executor_registry` qua `gx.composition`) cùng cấu hình chốt trước khi chạy tại `configs/rl1/diagnose-prior-failures.yaml`. Toàn bộ chẩn đoán chỉ chạy trên split `train` và giải quyết 2 bài toán:

#### Bước 1: Thống kê mô tả phi tham số theo nhóm `prior_failures`
- Gom cụm các lần nộp trên tập `train` theo các nhóm `prior_failures`: `0`, `1`, `2`, `3–4`, `5–9`, `≥10`.
- Với mỗi nhóm, tính:
  - Tổng số dòng quan sát ($N$).
  - Số lần đạt AC ($N_{\text{AC}}$).
  - Tỷ lệ AC thực tế: $P(\text{AC}) = N_{\text{AC}} / N$.
  - Khoảng tin cậy Wilson 95% chính xác bằng hàm `wilson` từ `src/gx/framework/stats.py`.

#### Bước 2: So sánh hai lượt `model.fit()` ($[0, 2]$ vs $[-2, 2]$) kèm suy luận Wald qua bù Schur
- **Tối ưu hóa L-BFGS-B hai lượt qua `run_prior_failures_diagnostic` + `src/gx/rl1/model.py:fit()` (một đường chạy duy nhất, không sao chép hàm mục tiêu, đo thời gian qua `services.clock`):**
  - Lượt 1 (Mặc định / Ràng buộc): `b_a_bounds = [0, 2]`, các bound khác mặc định (`intercept = [-8, 8]`, `b_d = [-5, 0]`, `ability = [-5, 5]`), `logistic_max_iterations = 2000`, `ftol = 1e-10`. Ghi `bounds` vào `fit_diagnostics["logistic"]`, báo cáo hệ số, số lần lặp, loss, raw gradient norm $\|\nabla \mathcal{L}\|_\infty$, projected gradient norm $\|g_{\text{proj}}\|_\infty$ (Byrd et al., 1995; Lin, 2007), các cờ chạm cận tham số chung (`intercept_at_bound`, `b_d_at_bound`, `b_a_at_bound` với $|x - \text{cận}| < 10^{-5}$), cùng tổng số user (`n_users`), số user chạm cận (`n_user_intercepts_at_bound`) và tỷ lệ trên tổng user (`user_intercepts_at_bound_ratio`).
  - Lượt 2 (Nới lỏng): chỉ đổi `b_a_bounds = [-2, 2]`, giữ nguyên mọi cấu hình khác và ghi đầy đủ chẩn đoán như lượt 1.
- **Khoảng tin cậy 95% Wald từ ma trận thông tin quan sát qua bù Schur:**
  - [Có nguồn: Boyd & Vandenberghe, 2004, Appendix A.5.5; Wood, 2017, Generalized Additive Models, 2nd ed.]
  - Vì intercept của 23.098 user độc lập với nhau khi biết tham số chung $\beta = [b_0, b_d, b_a]^T$, ma trận Hessian $H = \nabla^2 \mathcal{L}$ có dạng khối:
    $$H = \begin{bmatrix} H_{\beta\beta} & H_{\beta u} \\ H_{\beta u}^T & H_{uu} \end{bmatrix}$$
    với $H_{uu} \in \mathbb{R}^{U \times U}$ là ma trận đường chéo chính: $(H_{uu})_{ii} = \sum_{k \in \text{user } i} w_k + 1{,}0$ (với $w_k = p_k(1 - p_k)$).
  - **[Suy luận] Xử lý intercept user chạm cận `ability_bounds` (ràng buộc chủ động):** Khi một intercept $\hat{u}_i$ chạm cận $[-5, 5]$ (sai khác $< 10^{-5}$), tọa độ $u_i$ bị ghim bởi ràng buộc hộp nên xem như cố định ($\Delta u_i = 0$, không đóng góp biến thiên bậc hai tự do). Trong `schur_wald_covariance` (`src/gx/rl1/model.py`), tập các user chạm cận này được loại khỏi khối $H_{uu}$ và $H_{\beta u}$ (chỉ giữ tập user tự do $u_{\text{free}}$), trong khi toàn bộ quan sát vẫn nằm trong $H_{\beta\beta}$ do $\beta$ tự do:
    $$\text{Cov}(\hat{\beta}) = \left( H_{\beta\beta} - H_{\beta u_{\text{free}}} H_{u_{\text{free}} u_{\text{free}}}^{-1} H_{\beta u_{\text{free}}}^T \right)^{-1} \in \mathbb{R}^{3 \times 3}$$
    Nếu mọi user đều chạm cận ($u_{\text{free}} = \emptyset$), $\text{Cov}(\hat{\beta}) = H_{\beta\beta}^{-1}$.
  - **Kiểm tra tính hợp lệ của phân phối tiệm cận Wald:**
    - Nếu **bất kỳ tham số chung nào** (`intercept`, `b_d`, hoặc `b_a`) chạm cận tối ưu (`intercept_at_bound`, `b_d_at_bound`, hoặc `b_a_at_bound`), nghiệm nằm trên biên miền khả thi của $\beta$, vi phạm giả định điểm dừng trong (interior stationary point) cho chuẩn hóa tiệm cận đồng thời của $\hat{\beta}$. Khi đó, `build_wald_inference` đánh dấu `valid = False`, **không báo khoảng tin cậy Wald** (`b_a_wald_ci_95 = None`, `se = None`) và ghi rõ tên tham số chạm cận trong `invalidation_reason`.
    - Chỉ khi cả ba tham số chung nằm hoàn toàn trong lòng miền ràng buộc: tính $\text{SE}(\hat{b}_a) = \sqrt{\text{Cov}(\hat{\beta})_{33}}$ và báo khoảng tin cậy Wald 95%: $[\hat{b}_a - 1{,}96 \cdot \text{SE}(\hat{b}_a), \hat{b}_a + 1{,}96 \cdot \text{SE}(\hat{b}_a)]$.
- **Tracking & Artifact (`RL1DiagnosticRun`):**
  - Ghi tag MLflow `run_kind = rl1-diagnostic` (tự động loại khỏi bảng xếp hạng vì `ELIGIBLE_RUN_KINDS = {"baseline", "finetune"}` không đổi).
  - Lưu `artifact/diagnostics.json` gồm bảng 6 nhóm, hai lượt fit (đo thời gian bằng `services.clock`), kết quả Wald CI, cờ chạm cận tham số chung, `n_user_intercepts_at_bound`, `user_intercepts_at_bound_ratio`, `bounds`, `git_sha`, `dataset_revision`, kết quả diễn giải tự động, và log các metric chính lên MLflow tracking.

---

### 3. Quy tắc diễn giải chẩn đoán (chốt trước khi chạy — X5)

Quy tắc diễn giải được ghi cố định trong docstring của `src/gx/rl1/diagnostics.py` và áp dụng ngay sau khi có kết quả từ `configs/rl1/diagnose-prior-failures.yaml`:

- **`b_a` nới $< 0$ và CI 95% không chứa $0$:** Số lần sai trước trong cùng đề đi kèm $P(\text{AC})$ thấp hơn; ràng buộc $[0, 2]$ là nguyên nhân dẫn tới $b_a = 0$.
- **CI 95% chứa $0$:** Không có bằng chứng về hướng tác động; $b_a = 0$ không do ràng buộc.
- **`b_a` nới $> 0$ và CI 95% không chứa $0$:** Mâu thuẫn với baseline; dừng và báo ngay, không diễn giải thêm.
- **Nếu `b_a` nới chạm cận $[-2, 2]$:** CI Wald không hợp lệ do vi phạm điểm dừng trong; không báo CI, kiểm tra lại đặc tả biến/bounds trước khi kết luận.

> **Lưu ý nhân quả:** Mọi diễn giải về cơ chế gây ra độ dốc (như chọn mẫu / right censoring do bỏ cuộc, hoặc độ khó riêng chưa quan sát được của từng người học trên từng bài) chỉ mang tính **`[Suy luận]`**, không suy thành quan hệ nhân quả trực tiếp. Đây cũng là run chẩn đoán, **không dùng để so sánh ngưỡng L4**.

---

### 4. Kế hoạch chạy chẩn đoán, ước lượng tài nguyên và khung Blackout

- **[Suy luận] Ước lượng tài nguyên (chưa đo trên dữ liệu snapshot thật):**
  - RAM ước lượng: Khoảng **3{,}5 GB – 5{,}5 GB RAM** đỉnh khi L-BFGS-B xử lý $1{,}19$ triệu dòng và 23.098 biến intercept.
  - Thời gian ước lượng: Khoảng **15 – 25 phút CPU** cho cả 2 lượt fit (~8–13 phút mỗi lượt với `maxiter = 2000`, `ftol = 1e-10`) kèm tính bù Schur.
- **Đường chạy qua `run-experiment.yml` / `gx-ops launch` (quyết định L7):**
  - Không chạy local (tránh cần token HF ngoài GitHub secret, tuân thủ C2).
  - Không dispatch workflow thuộc nhóm `a6000-control` và không SSH lên A6000 khi phiên smoke M1 đang diễn ra.
  - Lệnh dispatch dự kiến sau khi smoke M1 hoàn tất:
    `gh workflow run run-experiment.yml -f config=configs/rl1/diagnose-prior-failures.yaml`
- **Khung blackout `06:00–12:00` (`Asia/Ho_Chi_Minh`) và khả năng pause/resume:**
  - Khi launch, `gx-ops launch` kiểm tra `BlackoutPolicy.is_blocked` trên host `a6000` (`configs/hosts.yaml`, cấm `[06:00, 12:00)`).
  - Bên trong `RL1DiagnosticRun`, `BlackoutGuard.checkpoint` (nếu cấu hình `GX_HOST` / guard) chỉ dừng an toàn tại **ranh giới giữa hai lượt fit** (lưu `bounded_fit_state.json` qua `JsonStateStore` rồi chờ hết khung cấm để chạy lượt nới lỏng).
  - Tuy nhiên, bản thân một lần gọi `scipy.optimize.minimize(..., method="L-BFGS-B")` **không thể dừng và resume giữa chừng** trong lòng hàm C/Fortran (~8–13 phút/lượt). Do đó cần xếp lịch dispatch **ngoài khung 05:30–12:00 giờ Việt Nam** (nên trước 05:00 hoặc sau 12:00) để cả 2 lượt fit hoàn tất gọn trước biên an toàn `stop_margin_minutes: 30`.
- **Trạng thái:** *Đã chạy hoàn tất trên A6000 (`FINISHED`, MLflow run `fe2900d8aafb42459d56db0da1c9ab27`); số liệu đo được ghi tại mục B.5 bên dưới.*

---

### 5. Kết quả chẩn đoán thực nghiệm trên split `train` (`diagnostics.json`)

- **`[Số đo trong repo]` Lineage chạy thật:**
  - **MLflow run:** `fe2900d8aafb42459d56db0da1c9ab27` (`gx_run_id: 20261112_diagnose-prior-failures_7576cd`, `run_kind: rl1-diagnostic`, `status: FINISHED`, `dirty: false`).
  - **Git commit nguồn:** `49051000d99df97a453ea6be7617dde0a95b09ed` (`4905100`).
  - **Snapshot:** `guidelet/rl1-snapshot-v1` @ `1d0ac361ed52887ed863234c00b390dc7a4dcd13` (`@1d0ac361`), `seed: 42`.
  - **Tập `train` sau `prepare()`:** `train_rows = 1.187.326`, `train_users = 23.098`, `difficulty_mean = 0.34984233190869934`, `difficulty_sd = 0.16283909824693532`.
  - **Workflows:** Deploy A6000 `43301062345`, dispatch `run-experiment.yml` `43301360969` (`2026-11-13T03:32:02+07:00`), `run-status.yml` `43303676663`.

#### a. Bảng 6 nhóm `prior_failures` (`train`, tổng `1.187.326` dòng)

| Nhóm `prior_failures` | `n_rows` | `n_ac` | `ac_rate` | Khoảng tin cậy Wilson 95% |
| --- | ---: | ---: | ---: | --- |
| `0` | 634,763 | 441,152 | `0.694986947884486` | `[0.6938531360799243, 0.6961183996592479]` |
| `1` | 185,469 | 74,337 | `0.40080552545169273` | `[0.39857730264660907, 0.40303785723021124]` |
| `2` | 106,718 | 35,808 | `0.335538522086246` | `[0.3327115599078225, 0.3383773238653804]` |
| `3-4` | 114,070 | 32,880 | `0.28824406066450425` | `[0.2856227254307283, 0.29087965774325]` |
| `5-9` | 96,141 | 21,773 | `0.22646945631936427` | `[0.2238347354204081, 0.22912603499672662]` |
| `>=10` | 50,165 | 7,147 | `0.14246984949666103` | `[0.13943854164441657, 0.14555590995272802]` |

#### b. Bảng hai lượt `fit` (`diagnostics.json`)

*(Các bound giữ cố định giữa hai lượt: `intercept = [-8.0, 8.0]`, `b_d = [-5.0, 0.0]`, `ability = [-5.0, 5.0]`, `max_iterations = 2000`, `ftol = 1e-10`.)*

| Đại lượng | Lượt Bounded (`b_a in [0.0, 2.0]`) | Lượt Relaxed (`b_a in [-2.0, 2.0]`) |
| --- | --- | --- |
| `intercept` | `0.5580597629880668` | `0.8017558276695705` |
| `standardized_difficulty` (`b_d`) | `-0.7278121007450578` | `-0.6241981958198303` |
| `log1p_prior_failures` (`b_a`) | `0.0` | `-0.49372664595576365` |
| `ability_sd` | `1.1475894532968969` | `1.0395333557353243` |
| `fit_time_seconds` | `425.833025` | `364.944944` |
| `success` | `true` | `true` |
| `message` | `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` | `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` |
| `iterations` / `function_evaluations` | `1067` / `1185` | `1021` / `1144` |
| `loss` | `628358.7629489363` | `615842.7567734771` |
| `raw_gradient_inf` | `51561.06164774439` | `1.1798954643036774` |
| `projected_gradient_inf` | `2.5442788261664964` | `1.1798954643036774` |
| `intercept_at_bound` | `false` | `false` |
| `b_d_at_bound` | `false` | `false` |
| `b_a_at_bound` | `true` | `false` |
| `n_user_intercepts_at_bound` / `n_users` (`ratio`) | `0` / `23098` (`0.0`) | `0` / `23098` (`0.0`) |

#### c. Suy luận Wald (lượt relaxed) và kết luận
- **Wald SE (bù Schur):** `valid = true`, `invalidation_reason = null`.
  - `se.intercept = 0.008565530259621104`
  - `se.standardized_difficulty = 0.0027818429796532674`
  - `se.log1p_prior_failures` ($\text{SE}(\hat{b}_a)$) `= 0.00319313059201732`
- **Wald CI 95% của `b_a`:** `[-0.49998506691405065, -0.48746822499747666]`.
- **`interpretation.outcome`:** `negative_bound_constrained` — *"`b_a` nới $< 0$ và CI không chứa $0$: số lần sai trước trong cùng đề đi kèm $P(\text{AC})$ thấp hơn; ràng buộc $[0, 2]$ là nguyên nhân `b_a = 0`."*
- **Đối chiếu với baseline `a46442aa` và gradient thô (`[Số đo trong repo]`):**
  - Lượt bounded (`[0.0, 2.0]`) tái lập đúng kết quả của baseline `a46442aa0d0844dba0cc9f6df38b46cb`: cùng `intercept = 0.5580597629880668`, `b_d = -0.7278121007450578`, `b_a = 0.0`, `1067` iterations (`1185` function evaluations) và `loss = 628358.7629489363`.
  - Gradient thô `51.561` (`51561.06164774439`) của baseline / lượt bounded đến từ `b_a` bị chặn tại cận dưới `0,0`; khi chiếu lên miền ràng buộc, `projected_gradient_inf` của lượt bounded là `2,54` (`2.5442788261664964`).
- **Lưu ý diễn giải (`[Suy luận]`):**
  - `[Suy luận]` `b_a` âm (`-0.49372664595576365`) nhiều khả năng do chọn mẫu, không phải tác động nhân quả của việc làm sai. (`causal_note` trong `diagnostics.json`: *"`[Suy luận]` Mọi giải thích về cơ chế gây ra độ dốc (chọn mẫu / right censoring, hoặc độ khó riêng chưa quan sát được của người học) chỉ là suy luận, không phải kết luận nhân quả."*)
  - `[Suy luận]` Wald CI có thể hẹp hơn thực tế vì phép tính bù Schur chỉ tính bất định thông qua intercept người học.
  - `[Suy luận]` Cả hai lượt fit đều dừng theo `ftol` (`CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH`), với `projected_gradient_inf` của lượt relaxed là `1,18` (`1.1798954643036774`).

---

## C. Khảo sát 2–3 mô hình trạng thái kiến thức đã công bố

Để giải quyết triệt để vấn đề mô hình người học không có trạng thái thời gian, nhóm nghiên cứu khảo sát 4 họ mô hình Knowledge Tracing tiêu biểu trong tài liệu học thuật:

```
+----------------------------------------------------------------------------------------------------+
|                                    BẢN ĐỒ CÁC HỌ MÔ HÌNH KT                                        |
+----------------------------------------------------------------------------------------------------+
| 1. BKT (Corbett & Anderson, 1994)        | 2. PFA / AFM (Pavlik et al., 2009; Cen et al., 2006)    |
| - HMM 2 trạng thái (Ẩn, Binary)          | - Logistic mở rộng / GLM (Hiện, Số lần thành công/thử)  |
| - Giải thích cao, cần Q-matrix / KC      | - Kế thừa trực tiếp mã nguồn hiện có, chi phí CPU thấp  |
+------------------------------------------+---------------------------------------------------------+
| 3. Dynamic IRT / Elo (Pelánek, 2016)     | 4. DKT / Code-DKT (Piech et al., 2015; Shi et al., 2022)|
| - Cập nhật ability liên tục qua rating   | - Mạng nơ-ron hồi quy RNN/LSTM (Vector ẩn liên tục)     |
| - Trực quan, không bắt buộc KC           | - Độ phức tạp cao, hộp đen, chi phí GPU lớn             |
+----------------------------------------------------------------------------------------------------+
```

---

### Bảng 1: BKT (Bayesian Knowledge Tracing)

| Mục | Nội dung |
|---|---|
| **Nguồn** | [Có nguồn] Corbett, A. T., & Anderson, J. R. (1994). "Knowledge tracing: Modeling the acquisition of procedural knowledge." *User Modeling and User-Adapted Interaction (UMUAI)*, 4(4), 253–278. DOI: [10.1007/BF01099821](https://doi.org/10.1007/BF01099821). |
| **Trạng thái kiến thức** | Biến nhị phân ẩn $L_t \in \{0, 1\}$ (chưa nắm vững / đã nắm vững kỹ năng). Biến quan sát là xác suất $P(L_t)$. Cập nhật sau mỗi lần nộp $Y_t \in \{0, 1\}$ qua định lý Bayes:<br>- Nếu đúng ($Y_t = 1$): $P(L_t \mid Y_t=1) = \frac{P(L_t)(1 - P(S))}{P(L_t)(1 - P(S)) + (1 - P(L_t))P(G)}$<br>- Nếu sai ($Y_t = 0$): $P(L_t \mid Y_t=0) = \frac{P(L_t)P(S)}{P(L_t)P(S) + (1 - P(L_t))(1 - P(G))}$<br>- Chuyển tiếp thời gian: $P(L_{t+1}) = P(L_t \mid Y_t) + (1 - P(L_t \mid Y_t)) P(T)$. |
| **Dữ liệu cần** | Chuỗi sự kiện `user_id`, `problem_id`, `ts`, `verdict_group == "AC"`. **Bắt buộc phải có ánh xạ đề $\rightarrow$ kỹ năng (Knowledge Component - KC)**.<br>Trong snapshot CodeNet hiện tại, không có nhãn KC chính thức, chỉ có `problem_level` (easy/medium/hard) hoặc tiền tố bài toán (ví dụ ITP1, ALDS1). Nếu dùng `problem_level` làm KC: quá thô (chỉ có 3 KC). Nếu mỗi đề là 1 KC: BKT không truyền được tri thức xuyên đề. |
| **Tham số "học"** | Xác suất chuyển tiếp trạng thái học $P(T) = P(L_{t+1}=1 \mid L_t=0)$. Ràng buộc: $0 \le P(T) \le 1$. Để tránh hiện tượng suy biến (parameter degeneracy), Baker et al. (2008) đề xuất ràng buộc $P(G) \le 0{,}3$ và $P(S) \le 0{,}3$. |
| **Kiểm định** | Metric chuẩn: AUC ROC và RMSE / Log-loss dự đoán lần nộp kế tiếp. Nguồn: Corbett & Anderson (1994); Baker et al. (2008). Giao thức kiểm tra: User-stratified split (tách người học độc lập) như snapshot hiện tại. |
| **Dùng làm simulator** | Rất tự nhiên: Tại mỗi bước $t$, lấy mẫu trạng thái $L_t \sim \text{Bernoulli}(P(L_t))$. Sinh kết quả nộp bài $Y_t$: nếu $L_t=1$, xác suất đúng là $1 - P(S)$; nếu $L_t=0$, xác suất đúng là $P(G)$.<br>**Tích hợp gợi ý:** Gợi ý can thiệp trực tiếp vào xác suất học: $P(T \mid \text{hint}) > P(T \mid \text{no hint})$, hoặc tạm thời làm giảm xác suất sơ suất $P(S)$. |
| **Chi phí** | Rất thấp. Huấn luyện bằng thuật toán EM (Baum-Welch) hoặc L-BFGS độc lập cho từng KC trên CPU. Thời gian fit ước tính: **dưới 1 phút** trên $1{,}19$ triệu dòng. Thư viện chuẩn: `pyBKT` (BSD-3-Clause) hoặc tự cài đặt HMM bằng NumPy. |
| **Khả giải thích** | Rất cao. Mô hình chuẩn mực, kinh điển trong khoa học nhận thức và giáo dục thông minh (Intelligent Tutoring Systems). Rất dễ trình bày và thuyết phục hội đồng. |
| **Rủi ro** | (1) Thiếu bản đồ KC (Q-matrix) chuẩn trong dữ liệu CodeNet; (2) Giả định không quên (no forgetting) khiến mô hình không phản ánh sự sa sút nếu học sinh thử sai quá nhiều; (3) Không mô hình hóa được sự khác biệt năng lực riêng lẻ giữa các học sinh (trừ biến thể Individualized BKT). |

---

### Bảng 2: PFA (Performance Factors Analysis) / Dynamic Logistic KT

| Mục | Nội dung |
|---|---|
| **Nguồn** | [Có nguồn] Pavlik, P. I., Cen, H., & Koedinger, K. R. (2009). "Performance Factors Analysis – A New Alternative to Knowledge Tracing." *Proceedings of the 14th International Conference on Artificial Intelligence in Education (AIED 2009)*, Frontiers in Artificial Intelligence and Applications, vol. 200, pp. 531–538. IOS Press.<br>*(Lưu ý phân biệt với Additive Factors Model / Learning Factors Analysis của Cen, Koedinger, & Junker, 2006, Proc. ITS, DOI: [10.1007/11774303_17](https://doi.org/10.1007/11774303_17))*. |
| **Trạng thái kiến thức** | Trạng thái kiến thức được phản ánh trực tiếp qua số lần thành công tích lũy $s_{i,k}$ và số lần thất bại tích lũy $f_{i,k}$ của người dùng $i$ trên kỹ năng $k$ trước thời điểm hiện tại:<br>$$\text{logit}(P(Y=1)) = \mu + \theta_i + \sum_{k \in \text{KC}(j)} (\beta_k + \gamma_k s_{i,k} + \rho_k f_{i,k})$$<br>Cập nhật: Sau mỗi lần nộp bài, $s_{i,k}$ tăng 1 nếu AC, hoặc $f_{i,k}$ tăng 1 nếu sai. Trạng thái này tích lũy liên tục cả trong một đề lẫn xuyên qua các đề. |
| **Dữ liệu cần** | Cột trong snapshot: `user_id`, `problem_id`, `ts`, `attempt_no`, `is_first_ac`, `verdict_group`, `is_meaningful`. **Đáp ứng 100% dữ liệu hiện có trong snapshot**, không làm mất dòng nào.<br>Nếu không có nhãn KC chi tiết: Xem chi tiết phân rã ở Mục E. |
| **Tham số "học"** | $\gamma_k$ (hệ số học từ thành công) và $\rho_k$ (hệ số học từ thất bại). Người học có học nếu $\gamma_k > 0$ và/hoặc $\rho_k > 0$. Có thể để không ràng buộc dấu để kiểm định xem thất bại có thực sự mang lại bài học tích cực hay không. |
| **Kiểm định** | Metric chuẩn: AUC ROC và Negative Log-Likelihood (Log-Loss). Nguồn: Pavlik et al. (2009); Gervet et al. (2020, JEDM). Giao thức: User-stratified test/validation split. |
| **Dùng làm simulator** | **Tương thích tuyệt đối với kiến trúc `LearnerEnv` hiện tại**: Persona lưu trữ bộ đếm $(s_i, f_i, f_{ij})$. Tại mỗi bước quyết định, tính xác suất AC từ hàm sigmoid, sinh kết quả nộp bài, và cập nhật tăng bộ đếm tương ứng. Khi chuyển đề, $f_{ij}$ reset về 0 nhưng $s_i$ và $f_i$ xuyên đề được giữ nguyên!<br>**Tích hợp gợi ý:** Tác động gợi ý cộng vào logit như hiện tại, hoặc điều chỉnh trọng số học của lần thử sai đó ($\rho \cdot \text{multiplier}_{\text{hint}}$). |
| **Chi phí** | Cực kỳ thấp. Bản chất là Regularized Logistic Regression / Generalized Linear Model (GLM). Tối ưu bằng L-BFGS-B (SciPy) có sẵn trong repo. Thời gian fit: **khoảng 3 – 8 phút** trên CPU cho $1{,}19$ triệu dòng. |
| **Khả giải thích** | Rất cao. Là mô hình hồi quy tuyến tính mở rộng, từng hệ số $\gamma, \rho$ đều có ý nghĩa định lượng trực tiếp về tỉ số chênh (odds ratio) và kiểm định giả thuyết thống kê rõ ràng ($p$-value, CI). |
| **Rủi ro** | Giả định tuyến tính trên thang đo logit; hiệu ứng học tập có thể bị bão hòa khi số lần làm bài quá lớn nếu không sử dụng biến đổi logarit ($\log(1 + s)$ hoặc $\log(1 + f)$). |

---

### Bảng 3: Dynamic IRT / Elo Rating System

| Mục | Nội dung |
|---|---|
| **Nguồn** | [Có nguồn] Pelánek, R. (2016). "Applications of the Elo rating system in education." *Computers & Education*, 98, 169–179. DOI: [10.1016/j.compedu.2016.03.017](https://doi.org/10.1016/j.compedu.2016.03.017). Mở rộng từ Item Response Theory (IRT) và Elo (1978). |
| **Trạng thái kiến thức** | Trạng thái kiến thức là một giá trị thực liên tục $\theta_i^{(t)}$ (năng lực động của người học). Xác suất giải đúng bài toán có độ khó $d_j$: $P(Y_t = 1) = \sigma(\theta_i^{(t)} - d_j)$.<br>Cập nhật sau mỗi quan sát $Y_t \in \{0, 1\}$:<br>$$\theta_i^{(t+1)} = \theta_i^{(t)} + K \cdot (Y_t - P(Y_t = 1 \mid \theta_i^{(t)}, d_j))$$<br>Nếu đúng: $\theta$ tăng; nếu sai: $\theta$ giảm (hoặc có thể chia thành $K^+$ cho đúng và $K^-$ cho sai). Trạng thái $\theta_i$ cập nhật liên tục sau từng lần nộp bài. |
| **Dữ liệu cần** | Chỉ cần chuỗi tương tác thời gian `user_id`, `problem_id`, `ts`, `verdict_group == "AC"`. **Đáp ứng 100% cột trong snapshot**, không mất dòng nào, **hoàn toàn không cần ánh xạ KC**. |
| **Tham số "học"** | Hệ số tốc độ cập nhật $K > 0$ (learning/update factor). Có thể cấu hình hệ số suy giảm theo thời gian (time decay) hoặc hàm giảm $K(n)$ theo số lượng bài đã làm. |
| **Kiểm định** | Metric chuẩn: AUC ROC, RMSE và Mean Absolute Error (MAE). Nguồn: Pelánek (2016). Giao thức: Dự đoán online trên chuỗi kiểm thử được chia theo user. |
| **Dùng làm simulator** | Rất thuận tiện: Tại mỗi lượt làm bài, sinh $Y_t \sim \text{Bernoulli}(\sigma(\theta_t - d_j))$, sau đó áp dụng công thức cập nhật Elo để cập nhật ngay $\theta_{t+1}$.<br>**Tích hợp gợi ý:** Gợi ý có thể tạm thời cộng thêm một lượng $\Delta_{\text{hint}}$ vào năng lực hiệu dụng tại bước đó, hoặc bảo vệ $\theta$ không bị tụt khi thử sai. |
| **Chi phí** | Siêu nhẹ. Thuật toán cập nhật tuần tự (online streaming update). Ước tính thời gian chạy qua $1{,}19$ triệu dòng train: **khoảng 15 – 30 giây** trên CPU. |
| **Khả giải thích** | Rất trực quan và phổ biến. Rất dễ liên hệ với các hệ thống xếp hạng kỹ năng lập trình thực tế (như Codeforces Rating, LeetCode Contest Rating). |
| **Rủi ro** | Trong bối cảnh sinh viên lập trình thử sai liên tục trên một đề, việc phạt giảm $\theta$ sau mỗi lần nộp lỗi có thể khiến điểm năng lực bị sụt giảm quá mức trước khi đạt AC. |

---

### Bảng 4: DKT (Deep Knowledge Tracing) & Biến thể cho lập trình (Code-DKT)

| Mục | Nội dung |
|---|---|
| **Nguồn** | [Có nguồn] Piech, C., Bassen, J., Huang, J., Ganguli, S., Sahami, M., Guibas, L. J., & Sohl-Dickstein, J. (2015). "Deep Knowledge Tracing." *Advances in Neural Information Processing Systems (NeurIPS 2015)*, 28, pp. 505–513. [arXiv:1506.05908](https://arxiv.org/abs/1506.05908).<br>Biến thể lập trình (Code-DKT): Shi, Y., Chi, M., Barnes, T., & Price, T. W. (2022). "Code-DKT: A Code-based Knowledge Tracing Model for Programming Tasks." *Proceedings of the 15th International Conference on Educational Data Mining (EDM 2022)*, pp. 50–61. DOI: [10.5281/zenodo.6853105](https://doi.org/10.5281/zenodo.6853105); [arXiv:2206.03545](https://arxiv.org/abs/2206.03545); URL Proceedings: [EDM 2022 Paper #5](https://educationaldatamining.org/EDM2022/proceedings/2022.EDM-long-papers.5/index.html). |
| **Trạng thái kiến thức** | Trạng thái kiến thức là một vector ẩn liên tục đa chiều $h_t \in \mathbb{R}^d$ của mạng hồi quy LSTM/GRU:<br>$$h_t = \tanh(W_{hx} x_t + W_{hh} h_{t-1} + b_h)$$<br>$$y_t = \sigma(W_{yh} h_t + b_y)$$<br>với $x_t$ là vector nhúng (embedding) của cặp (bài toán, kết quả nộp bài) ở bước $t$. Trong Code-DKT (Shi et al., 2022), $x_t$ được mở rộng bằng cách trích xuất cây cú pháp trừu tượng (AST) của mã nguồn. |
| **Dữ liệu cần** | Chuỗi tuần tự $(problem\_id_t, ac_t)$. Với Code-DKT, bắt buộc phải có nội dung mã nguồn (source code) đầy đủ để trích xuất AST. Snapshot hiện tại chỉ lưu trữ `code_hash`, do đó không đủ dữ liệu để chạy Code-DKT. |
| **Tham số "học"** | Toàn bộ ma trận trọng số $W_{hx}, W_{hh}, W_{yh}$ của mạng nơ-ron. Không có một tham số vô hướng đơn lẻ nào đại diện cho tốc độ học. |
| **Kiểm định** | Metric chuẩn: AUC ROC và Accuracy / NLL. Nguồn: Piech et al. (2015); Shi et al. (2022). |
| **Dùng làm simulator** | Có thể dùng làm autoregressive simulator (sinh $y_t$, cập nhật $h_t$), tuy nhiên dễ gặp hiện tượng tích lũy sai số (drift) khi sinh các chuỗi dài; việc can thiệp tác động gợi ý theo lý thuyết giáo dục vào vector ẩn $h_t$ rất phức tạp và thiếu cơ sở lý thuyết rõ ràng. |
| **Chi phí** | Cao. Yêu cầu GPU hoặc CPU đa lõi mạnh, sử dụng thư viện PyTorch/TensorFlow. [Suy luận] Thời gian huấn luyện ước tính: **30 – 60 phút trên GPU A6000**, hoặc nhiều giờ trên CPU (chưa đo thực tế). |
| **Khả giải thích** | Kém (hộp đen). Rất khó giải thích cho hội đồng về mặt sư phạm xem học sinh tiến bộ thế nào từ các trọng số mạng nơ-ron. |
| **Rủi ro** | Đòi hỏi tài nguyên GPU, có nguy cơ xung đột với các job GPU khác (như serving baseline); dễ quá khớp (overfitting) trên tập dữ liệu học sinh lập trình. |

---

### Phân tích nghiên cứu so sánh quy mô lớn (Gervet và cộng sự, 2020)

[Có nguồn: Gervet et al., 2020, JEDM]
Công trình thực nghiệm toàn diện công bố trên *Journal of Educational Data Mining*:
> **Gervet, T., Koedinger, K., Schneider, J., & Mitchell, T. (2020). "When is Deep Learning the Best Approach to Knowledge Tracing?"** *Journal of Educational Data Mining (JEDM)*, 12(3), pp. 31–54. DOI: [10.5281/zenodo.4143614](https://doi.org/10.5281/zenodo.4143614).

Nghiên cứu thực hiện đối sánh thực nghiệm độc lập giữa các họ mô hình (DKT, DKVMN, BKT, PFA, AFM) trên 9 tập dữ liệu giáo dục chuẩn có quy mô khác nhau. Trích dẫn trung thực kết luận của bài báo (Mục 1 & Mục 6 "Discussion", tr. 1, 26–31):
1. **Mô hình học sâu (Deep Learning) vượt trội khi nào:**
   - Deep learning là lựa chọn tối ưu khi thỏa mãn hai điều kiện: (1) có khối lượng dữ liệu huấn luyện lớn (large amount of training data) và (2) thông tin chuỗi thời gian chính xác (precise temporal ordering) đóng vai trò cốt lõi trong việc dự báo hành vi của người học.
2. **Mô hình hồi quy Logistic (với đặc trưng trích xuất) vượt trội khi nào:**
   - Ngược lại, trên các tập dữ liệu có quy mô vừa (moderate size), hoặc các tập dữ liệu đặc trưng bởi số lượng tương tác rất lớn trên mỗi người học (large number of interactions per student), mô hình hồi quy Logistic với các đặc trưng lịch sử phù hợp (như số lần thành công/thất bại tích lũy) thường đạt hiệu năng tương đương hoặc vượt trội hơn các mô hình học sâu.
   - BKT nhìn chung có hiệu năng dự báo thấp hơn cả Logistic Regression lẫn Deep Learning trên phần lớn các tập dữ liệu thực tế được đánh giá.
3. **Đối chiếu với snapshot của chúng ta:**
   - Tập train của chúng ta có **$1{,}187$ triệu dòng** (từ $1{,}44$ triệu raw train events), rơi vào **nhóm dữ liệu quy mô lớn (large-scale)**.
   - Đồng thời, dữ liệu lập trình của sinh viên đặc trưng bởi số lượng lần thử sai dày đặc trên từng bài toán của mỗi cá nhân. Do đó, mô hình PFA mở rộng (với đặc trưng thành công/thất bại tích lũy và độ khó chuẩn hóa) là một đường cơ sở rất mạnh, hội tụ lồi toàn cục chỉ trong vài phút CPU, và quan trọng nhất: cho phép bóc tách tường minh các hệ số học tập ($\gamma, \rho$) để phục vụ giải thích sư phạm và tích hợp trực tiếp vào Simulator Gymnasium hiện có.

---

## D. Câu hỏi treo: Thang C

### 1. Bản chất của Thang C trong Barem đánh giá

Theo định nghĩa chuyên môn của nhóm nghiên cứu:
- **Thang C** là thang chẩn đoán trình độ lập trình gồm 5 mức **L1 – L5** trong Barem đánh giá của nhóm, được tổng hợp từ 5 tín hiệu thành phần **S1 – S5**:
  - **S1:** Cách tiếp cận bài toán được chọn (thuật toán/giải thuật).
  - **S2:** Khái niệm lập trình dùng được (cấu trúc dữ liệu, kỹ thuật).
  - **S3:** So sánh độ phức tạp thời gian/bộ nhớ với cách tham chiếu chuẩn.
  - **S4:** Loại kết quả chấm (verdict) của lần nộp bài.
  - **S5:** Cấu trúc mã nguồn từ Thang B (phân tích tĩnh/AST).

---

### 2. Hiện trạng dữ liệu trong Snapshot hiện tại

- **(a) Độ phủ hiện tại trong snapshot:** **0%** số dòng và **0%** người dùng.
- **(b) Khả năng tính toán từ snapshot hiện có:**
  - **Tín hiệu tính được trực tiếp:** Chỉ có **S4** là sẵn có trong snapshot thông qua trường `verdict_group` (`AC`, `ERR`, `TLE_MLE`, `CE`) và `verdict` chi tiết.
  - **Tín hiệu cần thêm dữ liệu:** Các tín hiệu **S1, S2, S3, S5** bắt buộc phải phân tích trực tiếp nội dung mã nguồn (source code) và cần nhãn đối sánh từ Thang A/B. Snapshot hiện tại chỉ lưu trữ băm mã nguồn (`code_hash: string`) và kích thước (`code_bytes: int32`), hoàn toàn không lưu trữ nội dung code thực tế. Do đó, Thang C không thể tính toán được từ snapshot hiện tại.

---

### 3. Giao thức kiểm định: "Thang C có tăng giá trị dự báo không?"

[Đề xuất] Nếu trong tương lai nhóm nhận được tập dữ liệu bổ sung có gắn nhãn trình độ Thang C (L1–L5), giao thức kiểm định sẽ được thực hiện nghiêm ngặt như sau:
- **Thiết kế đối chứng (Ablation study):**
  - Mô hình M0 (Baseline): Mô hình người học chuẩn (không có biến Thang C).
  - Mô hình M1 (Thang C): Cùng kiến trúc mô hình với M0, chỉ bổ sung đặc trưng Thang C (mã hóa one-hot hoặc ordinal integer cho các mức L1–L5).
- **Giao thức chia mẫu:** Sử dụng **cùng split chia theo user** hiện tại (`train` / `val` / `test`), đảm bảo hoàn toàn không có user leakage.
- **Metric đánh giá:** Validation AUC ROC và Mean Bernoulli Log-Likelihood (Log-Loss).
- **Ngưỡng chấp nhận đặt trước [Đề xuất - Chờ chốt]:**
  1. $\Delta \text{AUC}_{\text{val}} = \text{AUC}(M1) - \text{AUC}(M0) \ge +0{,}010$ (tăng tối thiểu 1 điểm phần trăm AUC).
  2. Khoảng tin cậy 95% Paired Cluster Bootstrap theo user ($B = 1000$) của $\Delta \text{AUC}_{\text{val}}$ nằm hoàn toàn ở miền dương (cận dưới $> 0$).
  3. Log-loss trên tập val giảm có ý nghĩa thống kê.

---

### 4. Hai phương án xử lý (Không tự ý lựa chọn)

- **Phương án 1 (Dùng làm đặc trưng trên tập con có nhãn):** Trích xuất tập con các bài toán/lần nộp có đầy đủ nhãn Thang C để huấn luyện mô hình chuyên biệt hoặc mô hình phụ trợ (auxiliary head).
- **Phương án 2 (Ghi nhận là hướng phát triển tương lai):** Ghi nhận Thang C vào báo cáo kiến trúc như một hướng mở rộng khi pipeline phân tích AST và gán nhãn Barem tự động được triển khai đồng bộ lên toàn bộ kho dữ liệu.

---

## E. Đề xuất mô hình và Kế hoạch giai đoạn 2 (Chưa chốt)

### 1. Đề xuất mô hình khuyến nghị & dự phòng

- **Mô hình khuyến nghị: PFA mở rộng (Performance Factors Analysis / Dynamic Logistic KT)**
  - *Lý do:* Kế thừa trực tiếp hạ tầng L-BFGS-B trên CPU hiện có, hội tụ ổn định trong vài phút, tích hợp tự nhiên vào Simulator `LearnerEnv`, giải thích rõ ràng từng tham số.
- **Mô hình dự phòng: Dynamic IRT / Elo Rating System**
  - *Lý do:* Khái niệm cập nhật động năng lực $\theta_t$ liên tục, trực quan, không cần nhãn KC.

---

### 2. Làm rõ cách định nghĩa Knowledge Component (KC) cho PFA khi thiếu nhãn chuyên gia

Trong bối cảnh dữ liệu CodeNet không có nhãn KC sư phạm chính thức, nhóm khảo sát phân tích 4 phương án định nghĩa KC:

| Phương án định nghĩa KC | Cơ chế gán | Tỷ lệ dòng phủ | Ưu điểm | Nhược điểm |
|---|---|---:|---|---|
| **1. Một KC toàn cục (Global KC)** | Toàn bộ bài toán lập trình chung 1 KC | **100%** | Đơn giản nhất; không làm mất dòng nào; đo lường năng lực lập trình tổng quát. | Không phân biệt được kỹ năng chuyên biệt (ví dụ đồ thị vs xâu chuỗi). |
| **2. Theo chương trình (Curriculum chapters)** | Theo tiền tố khóa học AIZU (ví dụ `ITP1`, `ALDS1`) | **[Suy luận] ~60–75%** *(ước lượng)* | Gắn liền với cấu trúc sư phạm chuẩn của giáo trình lập trình. | Các bài contest tự do hoặc bài ngoài giáo trình không có tiền tố chương sẽ bị thiếu nhãn. |
| **3. Theo `problem_level`** | Phân loại theo 3 mức độ: `easy`, `medium`, `hard` có sẵn trong snapshot | **100%** | Có sẵn 100% trong snapshot; phản ánh bậc nhận thức và độ khó bài toán. | Phân loại độ khó không hoàn toàn đồng nhất với phân loại kỹ năng kiến thức. |
| **4. Mỗi đề một item (Item-level KC)** | Mỗi `problem_id` là một KC độc lập (2.534 KC) | **100%** | Phản ánh chính xác từng bài toán cụ thể. | Quá nhiều tham số (hơn 5.000 hệ số); không truyền được kinh nghiệm sang bài toán mới chưa gặp. |

- **[Đề xuất của nhóm khảo sát]:** Đề xuất áp dụng **Phương án kết hợp (Hybrid KC)**:
  - Khung chính dùng **Phương án 1 (Global)** kết hợp với **Phương án 3 (`problem_level`)**:
    - $s_i$: Tổng số bài toán đã AC trước đó của user $i$ xuyên đề (kinh nghiệm thành công toàn cục).
    - $f_i$: Tổng số lần thử sai trước đó của user $i$ xuyên đề (kinh nghiệm thất bại toàn cục).
    - $f_{ij}$: Số lần thử sai trong chính bài toán $j$ hiện tại (kinh nghiệm cục bộ trong đề).
  - **Quy tắc tính toán thời gian:** Các bộ đếm $s_i, f_i, f_{ij}$ được tính strictly causal: **chỉ sử dụng các sự kiện xảy ra trước thời điểm dự đoán ($t' < t$)**, tuyệt đối không dùng outcome của lần nộp hiện tại hoặc tương lai.

---

### 3. Kế hoạch kiểm định Giai đoạn 2 (Nêu trước khi chạy - X5)

- **Bộ dữ liệu kiểm định:** Snapshot thật `guidelet/rl1-snapshot-v1` @ `1d0ac361...` (giữ nguyên).
- **Mô hình baseline đối chứng:**
  - [Số đo trong repo] Mô hình Logistic hiện tại từ run `a46442aa0d0844dba0cc9f6df38b46cb`.
  - [Số đo trong repo] Baseline metric: Validation AUC = $0{,}675616$ (làm tròn $0{,}676$), Validation Log-Likelihood = $-0{,}660282$ trên 150.402 dòng validation (số user validation: chưa có trong artifact `validation.json`).
- **Metric chính:** Validation AUC ROC và Mean Bernoulli Log-Likelihood.
  - [Có nguồn: Corbett & Anderson, 1994; Gervet et al., 2020, JEDM].
- **[Đề xuất] Ngưỡng "Tốt hơn rõ rệt" (Chờ chốt):**
  1. Hiệu số $\Delta \text{AUC} = \text{AUC}_{\text{v2}} - \text{AUC}_{\text{baseline}} \ge +0{,}010$ (tăng tối thiểu 1 điểm phần trăm AUC).
  2. Khoảng tin cậy 95% Bootstrap ghép cặp theo cụm user (Paired cluster bootstrap by `user_id`, cố định $B = 1000$ lần lặp, seed 42) của $\Delta \text{AUC}$ có **cận dưới $> 0$** (không chứa 0).
- **Tiêu chí "Người học ảo có học" (Learning verification):**
  - Hệ số học tập xuyên đề ($\gamma$ của số lần AC hoặc $\rho$ của số lần thử) khác 0 có ý nghĩa thống kê trên tập train: Khoảng tin cậy 95% Wald (hoặc bootstrap) của hệ số này trên train không chứa giá trị 0.
- **Hạt giống (Seed) và số lần Bootstrap:**
  - Hạt giống cố định: `seed = 42`.
  - Số lần lặp Bootstrap cho kiểm định mô hình giai đoạn 2: $B = 1000$ lần.

---

### 4. Thay đổi kiến trúc mã nguồn dự kiến ở Giai đoạn 2 (Chỉ mô tả, không code)

Tuân thủ nguyên tắc kiến trúc Dependency Inversion (A4, Strategy + Registry):
1. **Định nghĩa Protocol mô hình người học (`src/gx/rl1/model.py`):**
   - Tạo `LearnerEstimator(Protocol)` với phương thức `fit(frame: pd.DataFrame, settings: LearnerConfig) -> LearnerModel`.
   - Tạo `LearnerModel(Protocol)` cung cấp phương thức `predict_proba(frame: pd.DataFrame) -> NDArray[np.float64]` và `step_update(state: LearnerState, outcome: StepOutcome) -> LearnerState`.
2. **Xây dựng `LearnerRegistry` (`src/gx/rl1/registry.py`):**
   - Đăng ký các Strategy độc lập: `StaticLogisticLearner` (mô hình v1 hiện tại), `PfaLearner` (mô hình khuyến nghị v2), `DynamicEloLearner` (mô hình dự phòng).
   - Chọn Strategy thông qua cấu hình YAML mà không sửa code (`configs/rl1/snapshot.yaml`):
     ```yaml
     rl1:
       learner:
         name: pfa
         parameters:
           accumulate_across_problems: true
           b_a_bounds: [-2.0, 2.0]
     ```
3. **Cập nhật `LearnerEnv` (`src/gx/rl1/env.py`):**
   - Thay thế các biến vô hướng tĩnh trong Persona bằng đối tượng trạng thái `LearnerState`.
   - Sau mỗi bước `step()`, ủy quyền cho mô hình người học cập nhật trạng thái (`learner.update_state(...)`). Khi kết thúc đề, chỉ reset các biến cục bộ của bài toán, giữ lại các biến kinh nghiệm tích lũy xuyên đề.
4. **Giữ nguyên Lifecycle:** `RunLifecycle` và `RL1Run` hoàn toàn không bị ảnh hưởng, đảm bảo an toàn hệ thống.

---

## F. Bảng tổng hợp minh chứng và nguồn trích dẫn

| Ký hiệu | Loại thông tin | Nội dung / Nguồn trích dẫn |
|---|---|---|
| `[Số đo trong repo]` | Dữ liệu repo | MLflow run `a46442aa0d0844dba0cc9f6df38b46cb`, commit `70081cf`, revision `1e0ef385aa004a4c2be87dcce8d476e28709fbe3`, snapshot `1d0ac361ed52887ed863234c00b390dc7a4dcd13`. |
| `[Có nguồn]` | BKT | Corbett, A. T., & Anderson, J. R. (1994). "Knowledge tracing: Modeling the acquisition of procedural knowledge." *UMUAI*, 4(4), 253–278. DOI: [10.1007/BF01099821](https://doi.org/10.1007/BF01099821). |
| `[Có nguồn]` | AFM / LFA | Cen, H., Koedinger, K. R., & Junker, B. (2006). "Learning Factors Analysis – A General Method for Cognitive Model Evaluation and Improvement." *Proc. 8th International Conference on Intelligent Tutoring Systems (ITS 2006)*, LNCS 4053, pp. 164–175. DOI: [10.1007/11774303_17](https://doi.org/10.1007/11774303_17). |
| `[Có nguồn]` | PFA | Pavlik, P. I., Cen, H., & Koedinger, K. R. (2009). "Performance Factors Analysis–A New Alternative to Knowledge Tracing." *Proc. AIED 2009*, Frontiers in Artificial Intelligence and Applications, vol. 200, pp. 531–538. IOS Press. |
| `[Có nguồn]` | Dynamic Elo | Pelánek, R. (2016). "Applications of the Elo rating system in education." *Computers & Education*, 98, 169–179. DOI: [10.1016/j.compedu.2016.03.017](https://doi.org/10.1016/j.compedu.2016.03.017). |
| `[Có nguồn]` | DKT | Piech, C., Bassen, J., Huang, J., Ganguli, S., Sahami, M., Guibas, L. J., & Sohl-Dickstein, J. (2015). "Deep Knowledge Tracing." *NeurIPS 2015*, 28, pp. 505–513. [arXiv:1506.05908](https://arxiv.org/abs/1506.05908). |
| `[Có nguồn]` | Code-DKT | Shi, Y., Chi, M., Barnes, T., & Price, T. W. (2022). "Code-DKT: A Code-based Knowledge Tracing Model for Programming Tasks." *Proceedings of the 15th International Conference on Educational Data Mining (EDM 2022)*, pp. 50–61. DOI: [10.5281/zenodo.6853105](https://doi.org/10.5281/zenodo.6853105); [arXiv:2206.03545](https://arxiv.org/abs/2206.03545); URL Proceedings: [EDM 2022 Paper #5](https://educationaldatamining.org/EDM2022/proceedings/2022.EDM-long-papers.5/index.html). |
| `[Có nguồn]` | So sánh KT | Gervet, T., Koedinger, K., Schneider, J., & Mitchell, T. (2020). "When is Deep Learning the Best Approach to Knowledge Tracing?" *Journal of Educational Data Mining (JEDM)*, 12(3), pp. 31–54. DOI: [10.5281/zenodo.4143614](https://doi.org/10.5281/zenodo.4143614). |
| `[Có nguồn]` | Wilson CI | Wilson, E. B. (1927). "Probable Inference, the Law of Succession, and Statistical Inference." *JASA*, 22(158), pp. 209–212. DOI: [10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953). |
| `[Có nguồn]` | Bù Schur | Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization*, Appendix A.5.5, Cambridge University Press. Wood, S. N. (2017). *Generalized Additive Models: An Introduction with R*, 2nd ed., CRC Press. |
| `[Có nguồn]` | Projected Gradient | Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995). *SIAM Journal on Scientific Computing*, 16(5), 1190–1208. Lin, C.-J. (2007). *Neural Computation*, 19(10), 2756–2779. |
| `[Suy luận]` | Diễn giải kỹ thuật | Suy luận về hiện tượng $b_a=0$ do chọn mẫu (bỏ cuộc/right censoring) và do học sinh gặp bài khó thử sai nhiều lần mà không đạt AC; ước lượng RAM và thời gian chẩn đoán (chưa đo trên dữ liệu snapshot thật); ước lượng độ phủ KC theo chương (~60–75%) và thời gian huấn luyện DKT (30–60 phút). |
| `[Đề xuất]` | Kế hoạch tương lai | Đề xuất PFA mở rộng, kế hoạch kiểm định giai đoạn 2, ngưỡng chênh lệch $\Delta \text{AUC} \ge +0{,}010$ (chờ chốt) và kiến trúc Strategy Registry. |


---

## G. Thiết kế kiểm định GĐ2 — Mô hình PFA mở rộng (chốt trước khi chạy, X5)

*Trạng thái: Đã khóa thiết kế và cấu hình trong `configs/rl1/learner-eval.yaml` trước khi chạy kiểm định thực nghiệm trên snapshot (chưa có kết quả số ở bước này).*

### G.1 Quyết định kiến trúc mô hình và đặc trưng (L1, L2)

1. **Lựa chọn mô hình (`L1`, theo Gervet và cs. 2020)**: GĐ2 mở rộng mô hình `LearnerModel` bằng **Performance Factors Analysis (PFA) mở rộng** (`pfa-global`, Pavlik, Cen & Koedinger 2009) và **không cài DKT**. Theo tổng quan thực nghiệm của Gervet và cs. (2020), DKT chỉ phát huy ưu thế rõ khi chuỗi dài trên tập dữ liệu rất lớn, trong khi trên bài toán có cấu trúc thực hành rõ với yêu cầu giải thích cơ chế học và chi phí huấn luyện thấp, các mô hình hồi quy nhân tố (PFA/IRT) đạt hiệu năng cạnh tranh hơn hoặc tương đương nhưng giữ nguyên khả năng kiểm định từng hệ số.
2. **Dạng mô hình `pfa-global`**:
   $$\operatorname{logit} P(\text{AC}_t) = b_0 + u_{\text{user}} + b_d \cdot \text{difficulty}_{\text{std}} + \gamma \log(1 + s) + \rho \log(1 + f_{\text{cross}}) + b_w \log(1 + f_{\text{within}})$$
   - $s$: số đề **khác nhau** user đã AC trước thời điểm $t$ (tín hiệu thành công xuyên đề).
   - $f_{\text{cross}}$: số lần sai **có ý nghĩa** (`is_meaningful == True` và verdict không AC) của user trên **các đề khác** trước thời điểm $t$.
   - $f_{\text{within}}$: số lần sai **có ý nghĩa** trên **đề hiện tại** trước thời điểm $t$ (trùng với `prior_failures` ở GĐ1, bảo toàn thứ tự chuẩn hóa `["user_id", "problem_id", "ts", "attempt_no"]`).
   - Intercept cá nhân $u_{\text{user}}$ được giữ nguyên như GĐ1 (penalty Gaussian theo phương sai $\sigma_{\text{ability}}^2$, bounds `ability_bounds = [-5, 5]`). Khi đánh giá trên `val` gồm user mới chưa có trong `train`, xác suất dự đoán được tích phân theo phân phối chuẩn $\mathcal{N}(0, \sigma_{\text{ability}}^2)$ bằng cầu phương Gauss-Hermite (`validate_model`).
   - Các hệ số $\gamma, \rho, b_w$ không ràng buộc dấu: `bounds = [-2, 2]` trong config; độ khó chuẩn hóa giữ `b_d_bounds = [-5, 0]`.
3. **Tính nhân quả theo thời gian và quy tắc hòa `ts`**:
   - Mọi đặc trưng được tính trên bảng đã qua `prepare()` mà không thêm hay đòi hỏi cột `submission_id`.
   - Với $s$ và $f_{\text{cross}}$, chỉ đếm các sự kiện có dấu thời gian **nhỏ hơn hẳn** thời điểm hiện tại (`ts < ts_current`). Hai sự kiện trên hai đề khác nhau có cùng `ts` không đếm lẫn nhau vào lịch sử xuyên đề.
   - Run kiểm định thống kê và báo cáo rõ số dòng (cùng tỷ lệ) gặp hòa `ts` trên đề khác ở cả `train` và `val` trong `artifact/learner_eval.json`.
4. **Lý do bỏ ablation KC theo chương (`pfa-chapter`, `L2`)**:
   - Kiểm tra trước trên snapshot `guidelet/rl1-snapshot-v1 @ 1d0ac361` cho thấy `problems.parquet` **không chứa cột thông tin chương** (độ phủ nhãn chương = $0\%$). Theo nguyên tắc không tự suy nhãn từ prefix `problem_id` (`ITP1`/`ALDS1`), GĐ2 loại bỏ `pfa-chapter` khỏi cấu hình chạy `configs/rl1/learner-eval.yaml` và giữ đúng 3 mô hình `[logistic-baseline, logistic-relaxed, pfa-global]`. Ablation theo chương được ghi nhận là hướng mở rộng tương lai nếu bổ sung metadata chương ở phiên bản snapshot sau.

### G.2 Tiêu chí kiểm định đã chốt trước khi chạy (L3, L4, L5, L8)

Toàn bộ ngưỡng và tham số tối ưu được khóa trước trong `configs/rl1/learner-eval.yaml` (`dataset`: `guidelet/rl1-snapshot-v1 @ 1d0ac361ed52887ed863234c00b390dc7a4dcd13`, `seed = 42`, `logistic_max_iterations = 2000`, `ftol = 1e-10`). Mô hình fit trên `train`, tính metric trên `val`; **tuyệt đối không dùng `test`**.

1. **Metric (`L3`) & kiểm tái lập baseline**:
   - Metric chính là $\text{AUC}_{\text{val}}$; log-likelihood trên `val` là metric phụ để báo cáo.
   - `logistic-baseline` ($b_a \in [0, 2]$) phải tái lập kết quả baseline `a46442aa0d0844dba0cc9f6df38b46cb` ($\text{AUC}_{\text{val}} = 0.675616$, $[b_0, b_d, b_a] = [0.558060, -0.727812, 0.0]$ trong ngưỡng dung sai); nếu lệch, run lập tức ghi artifact trạng thái `FAILED` và dừng lỗi.
2. **Baseline phụ (`L8`)**:
   - `logistic-relaxed` ($b_a \in [-2, 2]$) được fit và đưa vào bảng so sánh AUC / bootstrap **chỉ để báo cáo**, không thay thế `logistic-baseline` trong phán quyết L4.
3. **Ngưỡng vượt trội `L4` & ngoại lệ so với B9**:
   - `pfa-global` được coi là **"tốt hơn rõ rệt"** `logistic-baseline` khi thỏa ĐỒNG THỜI:
     1. $\Delta\text{AUC}_{\text{val}} = \text{AUC}_{\text{val}}(\text{pfa-global}) - \text{AUC}_{\text{val}}(\text{logistic-baseline}) \ge 0.010$; và
     2. Cận dưới khoảng tin cậy $95\%$ từ **bootstrap ghép cặp theo cụm `user_id` trên split `val`** ($B = 1000$ lần lặp, `seed = 42`) lớn hơn $0$.
   - *Ngoại lệ có chủ đích so với quy tắc B9*: Quy tắc chung B9 cho bảng xếp hạng dùng bootstrap theo ID đề với $B = 10\,000$. Kiểm định L4 bootstrap ghép cặp theo cụm `user_id` ($B = 1000$) trên `val` vì các lần nộp của cùng một người học tương quan lẫn nhau; ghép cặp trên cùng tập cụm ở mỗi lần lặp bảo đảm tái lập sai số chuẩn của hiệu $\Delta\text{AUC}_{\text{val}}$.
4. **Ngưỡng học được `L5` ("người học ảo có học")**:
   - Kiểm định trên hệ số $\gamma$ (thành công xuyên đề) của `pfa-global` khi mô hình **vẫn giữ nguyên intercept $u_{\text{user}}$**.
   - Dùng khoảng tin cậy Wald $95\%$ có **bù Schur** trên Hessian phạt tại nghiệm (loại các $u_{\text{user}}$ chạm cận khỏi khối thông tin user, nhất quán với `diagnostics.py`).
   - Điều kiện CI hợp lệ: **không có tham số chung nào (`intercept`, `b_d`, `gamma`, `rho`, `b_w`) chạm cận**. Nếu chạm cận hoặc Hessian bù không xác định dương, CI bị hủy và verdict L5 là **"không xác định"** (không coi là đạt). Nếu CI hợp lệ, L5 đạt khi cận dưới $> 0$.
   - Các hệ số thất bại ($\rho$ và $b_w$) chỉ báo cáo để mô tả, không đưa vào tiêu chí đỗ L5.
5. **Diễn giải bắt buộc cho hệ số thất bại âm**:
   - Giá trị âm của hệ số đếm thất bại (như $b_a \approx -0.494$ ở cấu hình nới lỏng GĐ1, hay trường hợp $\rho < 0$ hoặc $b_w < 0$ ở PFA) phản ánh **sai lệch chọn mẫu / right censoring** trong dữ liệu quan sát (các đề hoặc phiên khó hơn tập trung nhiều lần nộp sai trước khi AC hoặc bỏ cuộc), **không** mang nghĩa "làm sai khiến năng lực người học giảm đi".

### G.3 Tài liệu tham khảo bổ sung cho GĐ2 (Đối chiếu nguồn)

| Tác giả | Tên | Venue | DOI | URL đã xác minh |
| --- | --- | --- | --- | --- |
| Pavlik Jr., P. I.; Cen, H.; Koedinger, K. R. (2009) | *Performance Factors Analysis – A New Alternative to Knowledge Tracing* | AIED 2009 (*Frontiers in Artificial Intelligence and Applications*, vol. 200, pp. 531–538) | `10.3233/978-1-60750-028-5-531` | https://ebooks.iospress.nl/doi/10.3233/978-1-60750-028-5-531 |
| Gervet, T.; Koedinger, K.; Schneider, J.; Mitchell, T. (2020) | *When is Deep Learning the Best Approach to Knowledge Tracing?* | *JEDM* 12(3), pp. 31–54 | `10.5281/zenodo.4143614` | https://zenodo.org/records/4143614 |
| Hanley, J. A.; McNeil, B. J. (1982) | *The meaning and use of the area under a receiver operating characteristic (ROC) curve* | *Radiology* 143(1), pp. 29–36 | `10.1148/radiology.143.1.7063747` | https://pubmed.ncbi.nlm.nih.gov/7063747/ |
| Field, C. A.; Welsh, A. H. (2007) | *Bootstrapping clustered data* | *JRSS Series B* 69(3), pp. 369–390 | `10.1111/j.1467-9868.2007.00593.x` | https://ideas.repec.org/a/bla/jorssb/v69y2007i3p369-390.html |
| Davison, A. C.; Hinkley, D. V. (1997) | *Bootstrap Methods and Their Application* | Cambridge University Press | `10.1017/CBO9780511802843` | chưa xác minh (trang Cambridge Core `429 Too Many Requests` / không kết nối được Chrome DevTools) |

### G.4 Kết quả kiểm định thực nghiệm GĐ2 (`learner_eval.json`)

- **`[Số đo trong repo]` Lần chạy đầu (`8e04b0dc`, `FAILED`) và điều chỉnh ngân sách vòng lặp (PR #34):**
  - Run đầu tiên trên commit `aa82fc31da4b6e3a95cf01efbd05f21937ea7d2f` (`aa82fc3`, PR #33; Deploy `43409398942`, dispatch `43411349624`, `run-status.yml` cuối `43415613465`) cho MLflow run `8e04b0dc65dc41d29574a504612d8f84` (`20261113_learner-eval-pfa_1dd882`, `17:44:14` → `18:09:06 +07`, `CPU 14h 44min 25.121s`) đã **`FAILED`** khi fit `pfa-global` do chạm giới hạn vòng lặp: `LearnerFitError: Logistic learner fit failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` ở `iterations = 2000` (`function_evaluations = 2334`, `loss = 608623.3426930677`, `projected_gradient_inf = 65.70362267930022`, `active_global_bounds = []`, `n_user_intercepts_at_bound = 0`, `ftol = 1e-10`), `metrics = {}` (chưa có bất kỳ metric nào được tính và chưa tạo `artifact/learner_eval.json`).
  - Do `pfa-global` mới chỉ thiếu ngân sách vòng lặp tối ưu (không có tham số nào chạm cận) trước khi tính bất kỳ metric nào, **PR #34** (`70b6b5a`, chỉ sửa `configs/rl1/learner-eval.yaml` và `OPS_LOG.md`) tăng `pfa-global.fit.logistic_max_iterations` từ `2000` lên `10000` (tiền lệ baseline RL-1 trước đó từng tăng `500 → 2000`), giữ nguyên `ftol = 1e-10`, toàn bộ bounds, `logistic-baseline` (`2000` vòng), `logistic-relaxed` (`2000` vòng), các ngưỡng L4/L5/L8 và cấu hình bootstrap.

- **`[Số đo trong repo]` Lineage lần chạy đạt (`efd5c5ca419449e697dfe1c185591304`, `FINISHED`):**
  - **MLflow run:** `efd5c5ca419449e697dfe1c185591304` (`gx_run_id: 20261113_learner-eval-pfa_3aa825`, `mlflow.runName: treasured-stoat-15`, `run_kind: rl1-learner-eval`, `status: FINISHED`, `dirty: false`).
  - **Git commit nguồn:** `70b6b5abe9ad45fa04dd4923299493674c7e36c7` (`70b6b5a`, PR #34).
  - **Snapshot:** `guidelet/rl1-snapshot-v1` @ `1d0ac361ed52887ed863234c00b390dc7a4dcd13` (`@1d0ac361`), `seed: 42`.
  - **Workflows & thời gian unit:** Deploy A6000 `43445713358`, launch `43446409358` (`21:48:32 +07` kiểm giờ VN), `run-status.yml` cuối `43454055691` (poll trước đó: `43447125561`, `43449380270`, `43451768889`); unit chạy `2026-11-13 21:49:38 +07` → `2026-11-13 22:28:51 +07` (`CPU: 19h 2min 9.138s`).
  - **Dữ liệu sau `prepare()` & số dòng hòa `ts` khác đề:**
    - `train`: `1.187.326` dòng (`23.098` users); số dòng hòa `ts` khác đề = `18` (`share = 1.5160116092800125e-05`).
    - `val`: `150.402` dòng (`2.860` users); số dòng hòa `ts` khác đề = `0` (`share = 0.0`).
    - Ablation `pfa-chapter` bỏ qua theo L2 (`problems.parquet` không có cột nhãn chương, độ phủ `0%`).

#### a. Bảng 3 mô hình trên `train` / `val` (`learner_eval.json`)

| Mô hình | $\text{AUC}_{\text{val}}$ | Log-likelihood `val` | `loss` (`train`) | Vòng (`iterations` / `evals`) | `projected_gradient_inf` | Cờ chạm cận (`active_global_bounds` / `users_at_bounds`) | `ability_sd` | `fit_time_seconds` |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `logistic-baseline` ($b_a \in [0, 2]$) | `0.6756155336541028` | `-0.6602820738222327` | `628358.7629489363` | `1067` / `1185` (`converged: true`) | `2.5442788261664964` (`raw: 51561.06164774439`) | `log1p_prior_failures = 0.0` (`lower`) / `0` (`0.0`) | `1.1475894532968969` | `528.023427` |
| `logistic-relaxed` ($b_a \in [-2, 2]$, chỉ báo cáo) | `0.7479683847823575` | `-0.62057912512247` | `615842.7567734771` | `1021` / `1144` (`converged: true`) | `1.1798954643036774` (`raw: 1.1798954643036774`) | Không (`[]`) / `0` (`0.0`) | `1.0395333557353243` | `508.214307` |
| `pfa-global` ($\gamma, \rho, b_w \in [-2, 2]$) | `0.8012215502199195` | `-0.5666217972346584` | `608621.9653860076` | `2482` / `2904` (`converged: true`) | `2.951719295183458` (`raw: 2.951719295183458`) | Không (`[]`) / `0` (`0.0`) | `0.7663500216489939` | `1276.04627` |

*(Cả 3 mô hình dừng với `solver_message = CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` tại `ftol = 1e-10`, `poisson_coefficients = [-0.22450217874696504, 0.4711447679441353]`.)*

#### b. Hệ số, SE và CI 95% của `pfa-global` (`ci_valid = true`)

| Tham số | Ước lượng (`coefficients`) | $\text{SE}$ (Wald bù Schur) | Khoảng tin cậy $95\%$ (`ci_95`) | Chạm cận |
| --- | ---: | ---: | --- | --- |
| `intercept` ($b_0$) | `0.337609409509109` | `0.009808042705892712` | `[0.3183859990467285, 0.3568328199714895]` | `false` |
| `standardized_difficulty` ($b_d$) | `-0.6331095877860705` | `0.002814159362458685` | `[-0.6386252387832457, -0.6275939367888953]` | `false` |
| `gamma` ($\gamma$) | `0.61662694985739` | `0.005278223938240298` | `[0.6062818210361018, 0.6269720786786781]` | `false` |
| `rho` ($\rho$) | `-0.473383350000025` | `0.00462556199181186` | `[-0.4824492849122336, -0.46431741508781643]` | `false` |
| `b_w` ($b_w$) | `-0.47654791118450407` | `0.003203331648815062` | `[-0.4828263258467189, -0.4702694965222892]` | `false` |

*(Ghi chú mô hình đối chiếu: `logistic-baseline` có `intercept = 0.5580597629880668`, `b_d = -0.7278121007450578`, `b_a = 0.0`, `ci_valid = false` do `log1p_prior_failures` chạm cận dưới; `logistic-relaxed` có `intercept = 0.8017558276695705` (`SE = 0.008565530259621104`, CI `[0.7849676968522251, 0.818543958486916]`), `b_d = -0.6241981958198303` (`SE = 0.0027818429796532674`, CI `[-0.6296505078705963, -0.6187458837690643]`), `b_a = -0.49372664595576365` (`SE = 0.00319313059201732`, CI `[-0.49998506691405065, -0.48746822499747666]`), `ci_valid = true`.)*

#### c. Kiểm tái lập, so sánh $\Delta\text{AUC}$ (L4, L8) và tiêu chí học L5
- **Kiểm tái lập `logistic-baseline`** (so với `a46442aa0d0844dba0cc9f6df38b46cb`): **`passed = true`** (`val_auc_diff = 0.0` với `actual_val_auc = 0.6756155336541028`, tolerance `1e-5`; sai lệch 3 hệ số `coeff_diffs` đều `0.0`, tolerance `1e-4`; `failure_reasons = []`).
- **So sánh chính L4 (`pfa-global` vs `logistic-baseline`, bootstrap ghép cặp theo cụm `user_id` trên `val`, $B = 1000$, `seed = 42` — ngoại lệ có chủ đích so với B9):**
  - $\Delta\text{AUC}_{\text{val}} = 0.1256060165658167$ (ngưỡng `min_delta_auc = 0.01`), $\Delta\text{log-likelihood} = 0.09366027658757425$.
  - Bootstrap: `mean_delta = 0.1256314564978849`, `se = 0.005861698943844481`, CI $95\% = [0.11446476025606914, 0.1370601986825874]$.
  - **Verdict L4:** **`passed = true`** (đạt đồng thời $\Delta\text{AUC}_{\text{val}} \ge 0.010$ và cận dưới CI $> 0$).
- **So sánh phụ L8 (`pfa-global` vs `logistic-relaxed`, chỉ để báo cáo):**
  - $\Delta\text{AUC}_{\text{val}} = 0.05325316543756198$, $\Delta\text{log-likelihood} = 0.0539573278878116$.
  - Bootstrap ($B = 1000$, `seed = 42`, cụm `user_id`): `mean_delta = 0.0532830226366453`, `se = 0.002789691805424413`, CI $95\% = [0.04820719661470646, 0.05868232835983247]$.
- **Tiêu chí học L5 ($\gamma$ của `pfa-global`, giữ nguyên intercept $u_{\text{user}}$):**
  - $\hat{\gamma} = 0.61662694985739$, $\text{SE}(\hat{\gamma}) = 0.005278223938240298$, CI $95\% = [0.6062818210361018, 0.6269720786786781]$ (`ci_valid = true`, `invalidation_reason = null`).
  - **Verdict L5:** **`đạt`** (`passed = true`, cận dưới $> 0$).

#### d. Diễn giải `[Suy luận]`
- `[Suy luận]` $\rho, b_w$ âm phản ánh chọn mẫu / right censoring, không có nghĩa sai làm giảm năng lực.
- `[Suy luận]` $\gamma$ có thể vẫn hấp thụ một phần năng lực sẵn có vì intercept user bị co về $0$ (penalty Gaussian); L5 đạt theo quy tắc chốt trước, diễn giải là "gợi ý có hiệu ứng học", không phải "chứng minh".
- `[Suy luận]` Trên `val`, intercept người học mới được tích phân theo prior, nên $s, f_{\text{cross}}$ còn đóng vai trò ước lượng năng lực trực tuyến; $\Delta\text{AUC}$ không thuần là hiệu ứng học.

---

## H. Thiết kế mô phỏng GĐ3 — Nối PFA vào simulator (chốt trước khi chạy, X5)

*Trạng thái: Đã khóa thiết kế và cấu hình trong `configs/rl1/pfa-sim.yaml` (run `kind: rl1-pfa-sim`, không đưa vào leaderboard) trước khi chạy mô phỏng trên snapshot (chưa có kết quả số của GĐ3 ở bước này).*

### H.1 Quyết định thiết kế đã chốt (L9, L10)

1. **Động lực mô phỏng chính và nhánh sensitivity (`L9`):**
   - **Kịch bản chính (`pfa-main`)** chỉ dùng hệ số thành công xuyên đề $\gamma$ và độ khó chuẩn hóa $b_d$ (cùng $b_0$, $u_{\text{persona}}$, và tác động gợi ý `hint_logit`); đặt $\rho = b_w = 0$ khi suy `u_persona` trên `test` lẫn khi mô phỏng.
   - **Kịch bản sensitivity (`pfa-full`)** giữ đầy đủ cặp $(\rho, b_w)$ đã ước lượng ở GĐ2 trong cả bước suy `u_persona` và bước mô phỏng.
   - **Kịch bản đối chứng (`logistic-static`)** giữ nguyên mô hình GĐ1 (`logistic-baseline`, `dynamics: logistic-static`) để kiểm tái lập và làm mốc so sánh.
   - **Diễn giải bắt buộc:** giá trị âm của $\rho$ (`-0.473383`) và $b_w$ (`-0.476548`) phản ánh **sai lệch chọn mẫu / right censoring** trong dữ liệu quan sát, **không** có nghĩa làm sai làm giảm năng lực.
   - Giữ nguyên toàn bộ thiết lập episode của baseline: $\lambda = 0.1$ làm mục tiêu chính, 4 chính sách `NONE`, `random`, `heuristic` (`k = 2`), `WHAT`, 3 hạt giống `[11, 22, 33]`, `6` đề/episode, `max_meaningful_failures = 10`, `max_decisions_per_problem = 15`.
2. **Tác động gợi ý (`L10`):**
   - Tác động của gợi ý trong simulator tiếp tục là **giả định tường minh trong config**, không phải ước lượng nhân quả từ dữ liệu thật: cộng trực tiếp `ac_logit = [0, 0.15, 0.35, 0.6, 0.9]` vào logit AC và nhân tốc độ nộp `meaningful_rate = [1, 1.05, 1.1, 1.15, 1.2]` giống hệt baseline để so sánh đối xứng.
   - Gợi ý **không** tác động trực tiếp vào bộ đếm trạng thái $s$ hay $f$.
   - Quét sensitivity `effect_scale` trên lưới `[0, 0.5, 1, 2]` (mức `0` là kiểm âm không có tác động gợi ý) và $\lambda \in \{0, 0.05, 0.1, 0.2\}$.

### H.2 Kiến trúc Simulator, trạng thái đầu episode và suy `u_persona`

1. **Strategy + Registry cho động lực simulator (`src/gx/rl1/env.py`):**
   - Tách động lực trong `LearnerEnv` thành `SimulatorDynamicsStrategy` + `DynamicsRegistry`: `"logistic-static"` (mặc định, giữ nguyên kết quả GĐ1 và `configs/rl1/snapshot.yaml`, không sửa kiểm kết quả trong `tests/test_rl1.py` theo R1) và `"pfa"`. Cả `LogisticStaticDynamics.validate_model()` (khớp đủ 3 `LOGISTIC_FEATURE_NAMES`), `PfaDynamics.validate_model()` (khớp đủ 5 `PFA_FEATURE_NAMES`), lẫn validator Pydantic trong `src/gx/config.py` (`logistic` ↔ `logistic-static`, `pfa` ↔ `pfa`) đều chặn tổ hợp lệch ngay khi nạp config.
   - Ghi chú lịch sử: trước PR này, `RL1Run` với `learner = "pfa"` dùng simulator `"logistic-static"` sẽ đọc hệ số thứ 3 ($\gamma$) như $b_a$ nhân $\log(1 + f_{\text{within}})$; chưa có run thật nào dùng tổ hợp đó (GĐ2 dùng `kind: rl1-learner-eval`, không chạy simulator).
   - Khi chạy `"pfa"`, trạng thái persona gồm $(s, f_{\text{cross}}, f_{\text{within}})$ với xác suất nộp:
     $$\operatorname{logit} P(\text{AC}) = b_0 + u_{\text{persona}} + b_d \cdot \text{difficulty}_{\text{std}} + \gamma \log(1 + s) + \rho \log(1 + f_{\text{cross}}) + b_w \log(1 + f_{\text{within}}) + \text{hint\_logit}$$
   - Khi một đề kết thúc: nếu AC thì $s \leftarrow s + 1$; luôn cập nhật $f_{\text{cross}} \leftarrow f_{\text{cross}} + \text{số lần sai có ý nghĩa của đề đó}$ và đặt lại $f_{\text{within}} \leftarrow 0$. Khi gọi `reset()` cho episode mới, $(s, f_{\text{cross}})$ trở lại đúng trạng thái đầu episode của persona. Giữ nguyên common random numbers trên `poisson_uniforms`, `success_uniforms` và `problem_difficulties`.
2. **Trạng thái đầu episode và tính nhất quán của `u_persona`:**
   - $(s, f_{\text{cross}})$ đầu episode của mỗi persona không đặt về `0` mà lấy đúng giá trị tại **sự kiện cuối theo thời gian `ts`** của persona đó trong lịch sử `test`, tính bằng `src/gx/rl1/features.py` dưới quy tắc nhân quả chặt `ts < ts_current` (`terminal_pfa_state_by_user`), vì `u_persona` được ước lượng có điều kiện trên đúng các đặc trưng lịch sử đó.
   - `u_persona` của từng kịch bản được suy từ `test` bằng **đúng vector hệ số dùng để mô phỏng** của kịch bản đó (riêng `pfa-main` suy `u_persona` với vector $\rho = b_w = 0$, không lấy `u_persona` của `pfa-full` rồi thay vào mô phỏng `rho = b_w = 0`).

### H.3 Cổng tái lập, metric, số đo động lực và quy tắc đọc thứ hạng

1. **Cấu hình khóa trước (`configs/rl1/pfa-sim.yaml`, snapshot `guidelet/rl1-snapshot-v1 @ 1d0ac361`, `seed = 42`):**
   - Fit trên `train`: `logistic-baseline` (`2000` vòng) và `pfa-global` (`10000` vòng), cùng `bounds` và `ftol = 1e-10` như `configs/rl1/learner-eval.yaml`.
   - **Hai cổng tái lập bắt buộc** (lệch ngưỡng là đánh dấu run `FAILED` và dừng ngay):
     - **Cổng (a):** 5 hệ số của `pfa-global` khớp kết quả GĐ2 (`MLflow efd5c5ca419449e697dfe1c185591304`) trong sai số `1e-4`.
     - **Cổng (b):** kịch bản `logistic-static` tại `scale = 1.0`, $\lambda = 0.1$ tái lập objective mean của run baseline `a46442aa` (`NONE = 0.92309`, `heuristic = 0.91896`, `random = 0.74923`, `WHAT = 0.56699`) trong sai số `1e-5` trên mean.
2. **Metric & quy tắc đọc thứ hạng (`X5`, `L10`):**
   - Không thêm metric mới: giữ nguyên `AC rate`, `dropout`, `mean hint`, `meaningful-to-AC (solved)`, và `objective = AC − λ·mean_hint`, báo cáo `mean ± sample SD` giữa 3 seed (`11, 22, 33`). Không tuyên bố ý nghĩa thống kê chỉ từ SD của 3 seed.
   - **Thứ hạng và cờ đổi hạng:** báo cáo thứ hạng mean objective cho từng cặp `(kịch bản, scale)` và hai nhóm cờ: (i) đổi thứ hạng giữa các `effect_scale` trong từng kịch bản, và (ii) khác biệt thứ hạng giữa `pfa-main` và `logistic-static`. Theo L10, kết luận chính sách tốt nhất chỉ hợp lệ khi thứ hạng ổn định; nếu có đổi hạng theo `scale` hoặc giữa `pfa-main` với `logistic-static`, báo cáo phải nêu rõ sự phụ thuộc đó thay vì chọn một kịch bản thuận lợi.
   - **Số đo động lực trong episode:** báo cáo thêm `AC rate` theo thứ tự đề `1…6` trong episode (`mean ± sample SD` qua 3 seed) cho từng kịch bản để quan sát trực tiếp xu hướng học qua episode dưới tác động của $\gamma$ (đặc biệt trên chính sách `NONE`).
   - Toàn bộ đầu ra lưu trong `artifact/pfa_sim.json` và bảng markdown `artifact/REPORT.md`, kèm checkpoint giữa các bước qua `BlackoutGuard` / `JsonStateStore`.

### H.4 Kết quả kiểm định GĐ3 (Artifact `pfa_sim.json`, MLflow `62865d25f9cf405ebc4b2d9a2ed9f2e5`)

- **Metadata chạy:** MLflow run `62865d25f9cf405ebc4b2d9a2ed9f2e5` (`20261115_pfa-sim_3e5432`, `nimble-swan-615`), git `53b8e50a4bf9671211e5798d2bc70c980e4439fb`, snapshot `guidelet/rl1-snapshot-v1 @ 1d0ac361ed52887ed863234c00b390dc7a4dcd13`, `seed = 42`, `tracking.csv` revision `fe4e4a3c63b30d705de289dbc300f3d57e8047f6`, trạng thái **`FINISHED`**.
- **Thời gian:** toàn bộ job trên A6000 chạy `21:30:05` → `22:04:56 +07` (`34m 51s`, xuất artifact xong lúc `22:04:49 +07`, `CPU 12h 53min 35.075s`); fit `logistic-baseline` `356.910183 s` (`1067` vòng, `loss = 628358.762949`, `projected_gradient_inf = 2.544279`, `b_a = 0.0` chạm cận dưới); fit `pfa-global` `861.268117 s` (`2482` vòng, `loss = 608621.965386`, `projected_gradient_inf = 2.951719`, không tham số nào chạm cận); phần còn lại (~`873 s`) cho nạp dữ liệu (`train = 1,187,326` dòng / `23,098` user, `val = 150,402` dòng / `2,860` user, `test = 146,306` dòng / `2,888` user), suy persona và mô phỏng 3 kịch bản × 4 `scale` × 4 chính sách × 3 seed + đồng bộ (JSON không tách thời gian riêng từng kịch bản).

#### a. Hai cổng tái lập (`reproducibility_gates`)
- **Cổng (a) `pfa_model` vs GĐ2 (`efd5c5ca419449e697dfe1c185591304`, sai số `1e-4`):** **`passed = true`**, sai lệch tuyệt đối trên cả 5 hệ số đều bằng `0.0` (`intercept = 0.337609409509109`, `standardized_difficulty = -0.6331095877860705`, `gamma = 0.61662694985739`, `rho = -0.473383350000025`, `b_w = -0.47654791118450407`).
- **Cổng (b) `logistic_static_sim` (`logistic-static`, `scale = 1.0`, $\lambda = 0.1$ vs `a46442aa0d0844dba0cc9f6df38b46cb`, sai số `1e-5` trên mean):** **`passed = true`**:
  - `NONE`: `0.92309172` vs `0.92309` (`Δ = 1.7205e-6`, `SD = 0.00107243`)
  - `heuristic`: `0.91895657` vs `0.91896` (`Δ = 3.4284e-6`, `SD = 0.00054259`)
  - `random`: `0.74922904` vs `0.74923` (`Δ = 9.5899e-7`, `SD = 0.00167161`)
  - `WHAT`: `0.56698984` vs `0.56699` (`Δ = 1.5697e-7`, `SD = 0.00100621`)

#### b. Hệ số và thống kê persona từng kịch bản (`n_personas = 2888`, `effort = 1.021121 ± 0.871988`)
| Kịch bản | `dynamics` | `model` | Hệ số dùng trong suy persona & mô phỏng | Thống kê persona (`test`) |
|---|---|---|---|---|
| `logistic-static` | `logistic-static` | `logistic-baseline` | `intercept = 0.558060`, `b_d = -0.727812`, `b_a = 0.0` | `ability = 0.034068 ± 1.232774` |
| `pfa-main` | `pfa` | `pfa-global` | `intercept = 0.337609`, `b_d = -0.633110`, `gamma = 0.616627`, `rho = 0.0`, `b_w = 0.0` | `ability = -0.572827 ± 1.228699`, `initial_s_mean = 25.711565` (max `1428`), `initial_f_cross_mean = 23.063019` (max `1768`) |
| `pfa-full` | `pfa` | `pfa-global` | `intercept = 0.337609`, `b_d = -0.633110`, `gamma = 0.616627`, `rho = -0.473383`, `b_w = -0.476548` | `ability = -0.051881 ± 0.628125`, `initial_s_mean = 25.711565` (max `1428`), `initial_f_cross_mean = 23.063019` (max `1768`) |

#### c. Kết quả chính 3 kịch bản ở `scale = 1.0`, $\lambda = 0.1$ (`mean ± sample SD`, 3 seed `11/22/33`)

**1) `logistic-static`:**

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|
| `NONE` | `92.309 ± 0.107` | `7.691 ± 0.107` | `0.00000 ± 0.00000` | `0.97886 ± 0.01011` | `0.92309 ± 0.00107` |
| `random` | `94.920 ± 0.108` | `5.080 ± 0.108` | `1.99967 ± 0.00727` | `0.77713 ± 0.00821` | `0.74923 ± 0.00167` |
| `heuristic` | `93.660 ± 0.057` | `6.340 ± 0.057` | `0.17639 ± 0.00426` | `1.03130 ± 0.01042` | `0.91896 ± 0.00054` |
| `WHAT` | `96.699 ± 0.101` | `3.301 ± 0.101` | `4.00000 ± 0.00000` | `0.55466 ± 0.00348` | `0.56699 ± 0.00101` |

**2) `pfa-main`:**

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|
| `NONE` | `95.856 ± 0.146` | `4.144 ± 0.146` | `0.00000 ± 0.00000` | `0.58051 ± 0.00858` | `0.95856 ± 0.00146` |
| `random` | `97.003 ± 0.030` | `2.997 ± 0.030` | `1.99981 ± 0.00856` | `0.42740 ± 0.00248` | `0.77005 ± 0.00102` |
| `heuristic` | `96.197 ± 0.080` | `3.803 ± 0.080` | `0.06476 ± 0.00060` | `0.58914 ± 0.00431` | `0.95549 ± 0.00085` |
| `WHAT` | `97.807 ± 0.066` | `2.193 ± 0.066` | `4.00000 ± 0.00000` | `0.27425 ± 0.00163` | `0.57807 ± 0.00066` |

**3) `pfa-full`:**

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|
| `NONE` | `91.172 ± 0.184` | `8.828 ± 0.184` | `0.00000 ± 0.00000` | `0.78222 ± 0.01364` | `0.91172 ± 0.00184` |
| `random` | `94.673 ± 0.139` | `5.327 ± 0.139` | `1.99903 ± 0.00674` | `0.60484 ± 0.01635` | `0.74683 ± 0.00115` |
| `heuristic` | `92.821 ± 0.110` | `7.179 ± 0.110` | `0.19088 ± 0.00176` | `0.84916 ± 0.00784` | `0.90912 ± 0.00095` |
| `WHAT` | `96.768 ± 0.122` | `3.232 ± 0.122` | `4.00000 ± 0.00000` | `0.39456 ± 0.00457` | `0.56768 ± 0.00122` |

#### d. Ma trận thứ hạng objective `scale × λ` và các cờ đổi hạng
Cả 3 kịch bản (`logistic-static`, `pfa-main`, `pfa-full`) cho thứ hạng mean objective giống hệt nhau tại mọi cặp `(scale, λ)`:

| `scale` | $\lambda = 0.0$ | $\lambda = 0.05$ | $\lambda = 0.1$ | $\lambda = 0.2$ |
|---:|---|---|---|---|
| `0.0` | `NONE = WHAT = heuristic = random` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `0.5` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `1.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `2.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` |

- **Các cờ ($\lambda = 0.1$):**
  - `objective_ranking_changed_across_scales`: `{"logistic-static": true, "pfa-main": true, "pfa-full": true}`
  - `objective_strict_pair_reversal_across_scales`: `{"logistic-static": true, "pfa-main": true, "pfa-full": true}`
  - `pfa_main_vs_logistic_static`: `at_main_scale = false`, `any_scale_differs = false`

#### e. AC rate (%) theo thứ tự đề `1…6` (`scale = 1.0`, `mean ± sample SD`, 3 seed)
| Kịch bản | Policy | Đề 1 | Đề 2 | Đề 3 | Đề 4 | Đề 5 | Đề 6 | Δ(Đề cuối − Đề 1) điểm % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `logistic-static` | `NONE` | `92.336 ± 0.280` | `92.255 ± 0.470` | `92.024 ± 0.505` | `92.602 ± 0.381` | `92.405 ± 0.355` | `92.232 ± 0.478` | `-0.104 ± 0.466` |
| `logistic-static` | `random` | `95.037 ± 0.497` | `94.875 ± 0.120` | `94.795 ± 0.433` | `94.898 ± 0.370` | `95.083 ± 0.125` | `94.829 ± 0.290` | `-0.208 ± 0.399` |
| `logistic-static` | `heuristic` | `93.848 ± 0.441` | `93.571 ± 0.290` | `93.306 ± 0.471` | `93.906 ± 0.346` | `93.733 ± 0.351` | `93.594 ± 0.208` | `-0.254 ± 0.473` |
| `logistic-static` | `WHAT` | `96.780 ± 0.408` | `96.722 ± 0.178` | `96.595 ± 0.106` | `96.745 ± 0.183` | `96.768 ± 0.156` | `96.584 ± 0.539` | `-0.196 ± 0.851` |
| `pfa-main` | `NONE` | `95.325 ± 0.524` | `95.614 ± 0.122` | `95.683 ± 0.386` | `96.249 ± 0.164` | `96.133 ± 0.322` | `96.133 ± 0.246` | `0.808 ± 0.659` |
| `pfa-main` | `random` | `96.722 ± 0.427` | `96.803 ± 0.178` | `96.872 ± 0.209` | `97.230 ± 0.283` | `97.265 ± 0.240` | `97.126 ± 0.183` | `0.404 ± 0.554` |
| `pfa-main` | `heuristic` | `95.914 ± 0.533` | `95.960 ± 0.072` | `96.006 ± 0.223` | `96.526 ± 0.197` | `96.364 ± 0.366` | `96.410 ± 0.144` | `0.496 ± 0.624` |
| `pfa-main` | `WHAT` | `97.772 ± 0.260` | `97.726 ± 0.231` | `97.645 ± 0.035` | `97.992 ± 0.183` | `97.853 ± 0.208` | `97.853 ± 0.416` | `0.081 ± 0.654` |
| `pfa-full` | `NONE` | `91.459 ± 0.694` | `90.813 ± 0.436` | `90.847 ± 0.246` | `91.240 ± 0.481` | `91.263 ± 0.740` | `91.413 ± 0.434` | `-0.046 ± 0.661` |
| `pfa-full` | `random` | `94.587 ± 0.560` | `94.460 ± 0.125` | `94.725 ± 0.174` | `94.587 ± 0.605` | `94.795 ± 0.380` | `94.887 ± 0.438` | `0.300 ± 0.433` |
| `pfa-full` | `heuristic` | `92.936 ± 0.432` | `92.729 ± 0.261` | `92.371 ± 0.401` | `93.006 ± 0.572` | `92.982 ± 0.447` | `92.902 ± 0.283` | `-0.035 ± 0.399` |
| `pfa-full` | `WHAT` | `96.676 ± 0.211` | `96.664 ± 0.100` | `96.641 ± 0.092` | `96.872 ± 0.433` | `96.895 ± 0.236` | `96.861 ± 0.383` | `0.185 ± 0.586` |

#### f. Kết luận
- Theo L10: thứ hạng objective của `pfa-main` giống `logistic-static` ở mọi scale; thứ hạng đổi giữa các effect scale (`heuristic > NONE` ở scale 2, λ 0,1), nên kết luận chọn chính sách phụ thuộc giả định tác động gợi ý.
- Người học ảo trong `pfa-main` có AC tăng theo thứ tự đề (`NONE` +0,8 điểm %, SD 0,66 giữa seed); mức tăng nhỏ so với nhiễu.
- `[Suy luận]` Mức tăng nhỏ chủ yếu vì persona bắt đầu với `s` trung bình 25,7; thêm một đề giải được làm `log1p(s)` thay đổi ít.
- `[Suy luận]` `ability` persona `pfa-main` thấp hơn `pfa-full` vì intercept bù cho `ρ = b_w = 0` khi suy persona theo từng kịch bản.
- `ρ`, `b_w` âm phản ánh chọn mẫu, không phải sai làm giảm năng lực.
- So sánh dựa trên SD giữa 3 seed, không phải khoảng tin cậy; không tuyên bố ý nghĩa thống kê.

---

## I. Giai đoạn 4 (L11): Kịch bản sensitivity "người học mới" — Thiết kế khóa trước (`configs/rl1/pfa-sim-new-learner.yaml`)

> **Bối cảnh & trạng thái:** Chốt thiết kế và quy tắc đọc kết quả **trước khi dispatch chạy A6000** (theo X5). Không sửa `configs/rl1/pfa-sim.yaml`; toàn bộ giữ nguyên snapshot `guidelet/rl1-snapshot-v1 @ 1d0ac361ed52887ed863234c00b390dc7a4dcd13`, `seed = 42`, seeds `11/22/33`, L9 ($\rho = b_w = 0$ trong động lực chính), L10 (`ac_logit`, `meaningful_rate`, `sensitivity_scales = [0, 0.5, 1, 2]`), $\lambda = 0{,}1$ và 4 chính sách `NONE`, `random`, `heuristic (k = 2)`, `WHAT`.

### I.1 Động cơ và hai trục Strategy mới (`InitialStateStrategy`, `PersonaSourceStrategy`)

Trong GĐ3 (`62865d25`), người học ảo của `pfa-main` bắt đầu với trung bình $s_0 = 25{,}71$ (`max = 1428`) từ lịch sử `test`, nên $\log(1 + s)$ biến thiên rất ít trong 6 đề (`Δ(Đề 6 − Đề 1) = +0,808 ± 0,659` điểm % ở `NONE`). GĐ4 bổ sung nhánh sensitivity **"người học mới" (L11)** theo 2 Strategy + Registry:

1. **`InitialStateStrategy` / `InitialStateRegistry` (`src/gx/rl1/initial_state.py`, `src/gx/rl1/env.py`):**
   - `"history_terminal"` (mặc định, bảo toàn nguyên vẹn GĐ3 và `kind: rl1`): khởi tạo $(s, f_{\text{cross}})$ tại sự kiện cuối theo `ts` trong lịch sử `test`.
   - `"zero"`: đặt $s = 0, f_{\text{cross}} = 0$ tại mỗi lần `LearnerEnv.reset()`. Chỉ hợp lệ với `dynamics: pfa` (chặn ngay ở validator Pydantic trên `PfaSimScenarioConfig` và `InitialStateStrategy.validate_dynamics_name`).
2. **`PersonaSourceStrategy` / `PersonaSourceRegistry` (`src/gx/rl1/model.py`, `src/gx/rl1/features.py`):**
   - `"full_history"` (mặc định, bảo toàn nguyên vẹn GĐ1–GĐ3): ước lượng `u_persona` và `effort` trên toàn bộ lịch sử `test` của từng người dùng.
   - `"first_problem"`: chỉ dùng cho kịch bản `initial_state = "zero"` (chặn ở Pydantic + domain). Với mỗi user `test`, lấy các lần nộp thuộc **đề đầu tiên theo `ts`** tại đó $(s, f_{\text{cross}}) = (0, 0)$ theo định nghĩa nhân quả (`first_problem_row_mask`); ước lượng MAP `u_persona` trên cửa sổ này bằng **đúng vector hệ số của kịch bản** ($\rho = b_w = 0$) và prior $\mathcal{N}(0, \text{ability\_sd}_{\text{train}}^2)$, đồng thời ước lượng `effort` bằng đúng công thức shrinkage trên chính cửa sổ đó. Nếu user không có lần nộp hợp lệ nào ở đề đầu thì loại và ghi rõ vào `n_excluded_personas`.
3. **Ghi đè độ dài episode theo kịch bản (`problems_per_episode`):**
   - `PfaSimScenarioConfig.problems_per_episode` mặc định `None` (kế thừa `rl1.problems_per_episode = 6`), cho phép nâng lên `20` ở các kịch bản đối chứng dài 20 đề mà không làm thay đổi hành vi của các kịch bản 6 đề hay `RL1Run`.

### I.2 Bốn kịch bản và các giả định tường minh

| Kịch bản | `dynamics` | `model` | Đề/ep | `initial_state` | `persona_source` | Vai trò & ghi chú |
|---|---|---|---:|---|---|---|
| `logistic-static` | `logistic-static` | `logistic-baseline` | `6` | `history_terminal` | `full_history` | Control GĐ1/GĐ3 + giữ cổng tái lập (b) |
| `pfa-main` | `pfa` | `pfa-global` ($\rho=b_w=0$) | `6` | `history_terminal` | `full_history` | Đối chứng chính GĐ3 + cổng tái lập (c) |
| `logistic-static-20` | `logistic-static` | `logistic-baseline` | `20` | `history_terminal` | `full_history` | Đối chứng cùng độ dài episode 20 đề |
| `pfa-new` | `pfa` | `pfa-global` ($\rho=b_w=0$) | `20` | `zero` | `first_problem` | Sensitivity "người học mới" (L11) |

- **Các giả định bắt buộc nêu rõ:**
  - *Ability người học mới lấy từ đề đầu tiên của user `test` là giả định*, không dùng nguyên `u_persona` trên toàn lịch sử `test` và không phải phân phối dân số mới đo bên ngoài.
  - *`20` đề/episode là lựa chọn mô phỏng*, không ước lượng từ dữ liệu.
  - Tác động gợi ý (`ac_logit`, `meaningful_rate`) giữ nguyên giả định tường minh theo L10, không tác động trực tiếp vào $s$ hay $f$.

### I.3 Cổng tái lập và quy tắc đọc kết quả (X5)

1. **Ba cổng tái lập bắt buộc (`FAILED` và dừng ngay nếu bất kỳ cổng nào lệch ngưỡng):**
   - **Cổng (a) `pfa_model`:** 5 hệ số `pfa-global` khớp GĐ2 (`efd5c5ca419449e697dfe1c185591304`) trong `1e-4`.
   - **Cổng (b) `logistic_static_sim`:** `logistic-static` (`scale = 1`, $\lambda = 0{,}1$) khớp `a46442aa0d0844dba0cc9f6df38b46cb` (`NONE = 0.92309`, `heuristic = 0.91896`, `random = 0.74923`, `WHAT = 0.56699`) trong `1e-5`.
   - **Cổng (c) `pfa_main_sim`:** `pfa-main` (`scale = 1`, $\lambda = 0{,}1$) khớp GĐ3 (`62865d25f9cf405ebc4b2d9a2ed9f2e5`: `NONE = 0.95856`, `heuristic = 0.95549`, `random = 0.77005`, `WHAT = 0.57807`) trong `1e-5`.
2. **Quy tắc đọc kết quả (không dùng ngưỡng mới, không thêm metric mới):**
   - Báo cáo thống kê persona của `pfa-new` (`n_personas`, `n_excluded`, `ability` và `effort` `mean ± SD`) và đối chiếu với `pfa-main`.
   - Báo cáo bảng 5 metric (`AC`, `dropout`, `mean hint`, `meaningful-to-AC`, `objective`) của cả 4 kịch bản ở `scale = 1`, $\lambda = 0{,}1$, kèm ma trận thứ hạng `scenario × scale × λ` và cờ đổi hạng giữa các `effect scale`.
   - So sánh thứ hạng `objective` của `pfa-new` với `pfa-main` và với `logistic-static-20` tại từng `(scale, λ)`.
   - Theo dõi đường cong `AC%` theo thứ tự đề `1…6` (kịch bản 6 đề) và `1…20` (kịch bản 20 đề), kèm $\Delta(\text{đề cuối} - \text{đề } 1)$ cho từng chính sách.
   - Mọi kết luận phải nêu rõ thứ hạng chính sách phụ thuộc giả định độ lớn tác động gợi ý (L10), và mọi so sánh chỉ dựa trên `mean ± sample SD` giữa 3 seed, **không tuyên bố ý nghĩa thống kê**.

### I.4 Kết quả kiểm định kịch bản người học mới (Artifact `pfa_sim.json`, MLflow `230962b7bb074c39b49bd94e332cafa0`)

- **Metadata chạy:** MLflow run `230962b7bb074c39b49bd94e332cafa0` (`20261116_pfa-sim-new-learner_7bfb65`, `marvelous-horse-846`), git `0c8f2eff68c94ffbf0e4d87f2b2dd001278ffd90`, snapshot `guidelet/rl1-snapshot-v1 @ 1d0ac361ed52887ed863234c00b390dc7a4dcd13`, `seed = 42`, trạng thái **`FINISHED`**.
- **Thời gian:** toàn bộ job trên A6000 chạy `01:06:02` → `01:59:35 +07` (`53m 33s` wall-clock, `CPU 13h 8min 26.753s`); fit `logistic-baseline` `360.032594 s` (`1067` vòng, `loss = 628358.762949`, `projected_gradient_inf = 2.544279`); fit `pfa-global` `852.791559 s` (`2482` vòng, `loss = 608621.965386`, `projected_gradient_inf = 2.951719`); phần còn lại (~`2000 s` / ~`33m 20s`, JSON không tách thời gian từng kịch bản) cho nạp dữ liệu (`train = 1,187,326` dòng / `23,098` user, `val = 150,402` dòng / `2,860` user, `test = 146,306` dòng / `2,888` user), suy persona, mô phỏng 4 kịch bản × 4 `scale` × 4 chính sách × 3 seed và ghi artifact.

#### a. Ba cổng tái lập (`reproducibility_gates`)
- **Cổng (a) `pfa_model` vs GĐ2 (`efd5c5ca419449e697dfe1c185591304`, sai số `1e-4`):** **`passed = true`**, sai lệch tuyệt đối trên cả 5 hệ số đều bằng `0.0` (`intercept = 0.337609409509109`, `standardized_difficulty = -0.6331095877860705`, `gamma = 0.61662694985739`, `rho = -0.473383350000025`, `b_w = -0.47654791118450407`).
- **Cổng (b) `logistic_static_sim` (`logistic-static`, `scale = 1.0`, $\lambda = 0.1$ vs `a46442aa0d0844dba0cc9f6df38b46cb`, sai số `1e-5`):** **`passed = true`**:
  - `NONE`: `0.92309172` vs `0.92309` (`Δ = 1.7205e-6`, `SD = 0.00107243`)
  - `heuristic`: `0.91895657` vs `0.91896` (`Δ = 3.4284e-6`, `SD = 0.00054259`)
  - `random`: `0.74922904` vs `0.74923` (`Δ = 9.5899e-7`, `SD = 0.00167161`)
  - `WHAT`: `0.56698984` vs `0.56699` (`Δ = 1.5697e-7`, `SD = 0.00100621`)
- **Cổng (c) `pfa_main_sim` (`pfa-main`, `scale = 1.0`, $\lambda = 0.1$ vs `62865d25f9cf405ebc4b2d9a2ed9f2e5`, sai số `1e-5`):** **`passed = true`**:
  - `NONE`: `0.95856417` vs `0.95856` (`Δ = 4.1736e-6`, `SD = 0.00146338`)
  - `heuristic`: `0.95549293` vs `0.95549` (`Δ = 2.9308e-6`, `SD = 0.00084922`)
  - `random`: `0.77004793` vs `0.77005` (`Δ = 2.0702e-6`, `SD = 0.00101768`)
  - `WHAT`: `0.57807018` vs `0.57807` (`Δ = 1.7544e-7`, `SD = 0.00065546`)

#### b. Thống kê persona (`pfa-new` vs `pfa-main` và các kịch bản đối chứng)
| Kịch bản | Đề/ep | `initial_state` | `persona_source` | Personas | Bị loại | `ability` (`mean ± SD`) | `effort` (`mean ± SD`) | `s₀` mean | `f_cross,0` mean |
|---|---:|---|---|---:|---:|---|---|---:|---:|
| `logistic-static` | `6` | `history_terminal` | `full_history` | `2888` | `0` | `0.034068 ± 1.232774` | `1.021121 ± 0.871988` | `N/A` | `N/A` |
| `pfa-main` | `6` | `history_terminal` | `full_history` | `2888` | `0` | `-0.572827 ± 1.228699` | `1.021121 ± 0.871988` | `25.711565` | `23.063019` |
| `logistic-static-20` | `20` | `history_terminal` | `full_history` | `2888` | `0` | `0.034068 ± 1.232774` | `1.021121 ± 0.871988` | `N/A` | `N/A` |
| `pfa-new` | `20` | `zero` | `first_problem` | `2888` | `0` | `-0.036864 ± 0.390696` | `1.000454 ± 0.671233` | `0.000000` | `0.000000` |

- Chênh lệch `pfa-new` vs `pfa-main`: `ability_mean_diff = +0.535963`, `effort_mean_diff = -0.020666` (`n_personas = 2888`, `n_excluded = 0` ở cả hai kịch bản).

#### c. Kết quả chính 4 kịch bản ở `scale = 1.0`, $\lambda = 0.1$ (`mean ± sample SD`, 3 seed `11/22/33`)

**1) `logistic-static` (6 đề):**

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|
| `NONE` | `92.309 ± 0.107` | `7.691 ± 0.107` | `0.00000 ± 0.00000` | `0.97886 ± 0.01011` | `0.92309 ± 0.00107` |
| `random` | `94.920 ± 0.108` | `5.080 ± 0.108` | `1.99967 ± 0.00727` | `0.77713 ± 0.00821` | `0.74923 ± 0.00167` |
| `heuristic` | `93.660 ± 0.057` | `6.340 ± 0.057` | `0.17639 ± 0.00426` | `1.03130 ± 0.01042` | `0.91896 ± 0.00054` |
| `WHAT` | `96.699 ± 0.101` | `3.301 ± 0.101` | `4.00000 ± 0.00000` | `0.55466 ± 0.00348` | `0.56699 ± 0.00101` |

**2) `pfa-main` (6 đề):**

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|
| `NONE` | `95.856 ± 0.146` | `4.144 ± 0.146` | `0.00000 ± 0.00000` | `0.58051 ± 0.00858` | `0.95856 ± 0.00146` |
| `random` | `97.003 ± 0.030` | `2.997 ± 0.030` | `1.99981 ± 0.00856` | `0.42740 ± 0.00248` | `0.77005 ± 0.00102` |
| `heuristic` | `96.197 ± 0.080` | `3.803 ± 0.080` | `0.06476 ± 0.00060` | `0.58914 ± 0.00431` | `0.95549 ± 0.00085` |
| `WHAT` | `97.807 ± 0.066` | `2.193 ± 0.066` | `4.00000 ± 0.00000` | `0.27425 ± 0.00163` | `0.57807 ± 0.00066` |

**3) `logistic-static-20` (20 đề):**

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|
| `NONE` | `92.274 ± 0.123` | `7.726 ± 0.123` | `0.00000 ± 0.00000` | `0.97819 ± 0.00061` | `0.92274 ± 0.00123` |
| `random` | `94.916 ± 0.097` | `5.084 ± 0.097` | `2.00189 ± 0.00415` | `0.77069 ± 0.00312` | `0.74897 ± 0.00065` |
| `heuristic` | `93.628 ± 0.128` | `6.372 ± 0.128` | `0.17523 ± 0.00008` | `1.02865 ± 0.00041` | `0.91876 ± 0.00128` |
| `WHAT` | `96.769 ± 0.058` | `3.231 ± 0.058` | `4.00000 ± 0.00000` | `0.55320 ± 0.00286` | `0.56769 ± 0.00058` |

**4) `pfa-new` (20 đề, `zero`, `first_problem`):**

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|
| `NONE` | `99.107 ± 0.026` | `0.893 ± 0.026` | `0.00000 ± 0.00000` | `0.35449 ± 0.00154` | `0.99107 ± 0.00026` |
| `random` | `99.490 ± 0.029` | `0.510 ± 0.029` | `2.00076 ± 0.00325` | `0.25212 ± 0.00219` | `0.79483 ± 0.00021` |
| `heuristic` | `99.196 ± 0.037` | `0.804 ± 0.037` | `0.04094 ± 0.00074` | `0.35374 ± 0.00219` | `0.98786 ± 0.00044` |
| `WHAT` | `99.710 ± 0.018` | `0.290 ± 0.018` | `4.00000 ± 0.00000` | `0.15363 ± 0.00043` | `0.59710 ± 0.00018` |

#### d. Ma trận thứ hạng objective `scenario × scale × λ`, cờ đổi hạng và 2 cặp so sánh

| Kịch bản | `scale` | $\lambda = 0.0$ | $\lambda = 0.05$ | $\lambda = 0.1$ | $\lambda = 0.2$ |
|---|---:|---|---|---|---|
| `logistic-static` | `0.0` | `NONE = WHAT = heuristic = random` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `logistic-static` | `0.5` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `logistic-static` | `1.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `logistic-static` | `2.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-main` | `0.0` | `NONE = WHAT = heuristic = random` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-main` | `0.5` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-main` | `1.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-main` | `2.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `logistic-static-20` | `0.0` | `NONE = WHAT = heuristic = random` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `logistic-static-20` | `0.5` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `logistic-static-20` | `1.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `logistic-static-20` | `2.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-new` | `0.0` | `NONE = WHAT = heuristic = random` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-new` | `0.5` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-new` | `1.0` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-new` | `2.0` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |

- **Các cờ đổi hạng:**
  - `objective_ranking_changed_across_scales` ($\lambda = 0.1$): `{"logistic-static": true, "pfa-main": true, "logistic-static-20": true, "pfa-new": false}`
  - `objective_strict_pair_reversal_across_scales` ($\lambda = 0.1$): `{"logistic-static": true, "pfa-main": true, "logistic-static-20": true, "pfa-new": false}`
  - Theo từng $\lambda$ (`0.0` / `0.05` / `0.1` / `0.2`): `logistic-static`, `pfa-main`, `logistic-static-20` đều `true / true / true / false`; `pfa-new` là `true / false / false / false`.
- **Hai cặp so sánh (`ranking_comparisons`):**
  - **`pfa-new_vs_pfa-main`:** `at_main_scale_lambda = false`, `at_main_lambda_any_scale_differs = true`, `any_scale_lambda_differs = true`. Khác thứ hạng tại `(1.0, 0.05)`, `(2.0, 0.05)`, `(2.0, 0.1)` (`pfa-new`: `NONE > heuristic > random > WHAT`; `pfa-main`: `heuristic > NONE > random > WHAT`).
  - **`pfa-new_vs_logistic-static-20`:** `at_main_scale_lambda = false`, `at_main_lambda_any_scale_differs = true`, `any_scale_lambda_differs = true`. Khác thứ hạng tại `(1.0, 0.05)`, `(2.0, 0.05)`, `(2.0, 0.1)` (`pfa-new`: `NONE > heuristic > random > WHAT`; `logistic-static-20`: `heuristic > NONE > random > WHAT`).

#### e. AC rate (%) theo thứ tự đề (`1…6` và `1…20`, `scale = 1.0`, `mean ± sample SD`, 3 seed)

**Kịch bản 6 đề (`Đề 1…6`):**

| Kịch bản | Policy | Đề 1 | Đề 2 | Đề 3 | Đề 4 | Đề 5 | Đề 6 | Δ(Đề cuối − Đề 1) điểm % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `logistic-static` | `NONE` | `92.336 ± 0.280` | `92.255 ± 0.470` | `92.024 ± 0.505` | `92.602 ± 0.381` | `92.405 ± 0.355` | `92.232 ± 0.478` | `-0.104 ± 0.466` |
| `logistic-static` | `random` | `95.037 ± 0.497` | `94.875 ± 0.120` | `94.795 ± 0.433` | `94.898 ± 0.370` | `95.083 ± 0.125` | `94.829 ± 0.290` | `-0.208 ± 0.399` |
| `logistic-static` | `heuristic` | `93.848 ± 0.441` | `93.571 ± 0.290` | `93.306 ± 0.471` | `93.906 ± 0.346` | `93.733 ± 0.351` | `93.594 ± 0.208` | `-0.254 ± 0.473` |
| `logistic-static` | `WHAT` | `96.780 ± 0.408` | `96.722 ± 0.178` | `96.595 ± 0.106` | `96.745 ± 0.183` | `96.768 ± 0.156` | `96.584 ± 0.539` | `-0.196 ± 0.851` |
| `pfa-main` | `NONE` | `95.325 ± 0.524` | `95.614 ± 0.122` | `95.683 ± 0.386` | `96.249 ± 0.164` | `96.133 ± 0.322` | `96.133 ± 0.246` | `0.808 ± 0.659` |
| `pfa-main` | `random` | `96.722 ± 0.427` | `96.803 ± 0.178` | `96.872 ± 0.209` | `97.230 ± 0.283` | `97.265 ± 0.240` | `97.126 ± 0.183` | `0.404 ± 0.554` |
| `pfa-main` | `heuristic` | `95.914 ± 0.533` | `95.960 ± 0.072` | `96.006 ± 0.223` | `96.526 ± 0.197` | `96.364 ± 0.366` | `96.410 ± 0.144` | `0.496 ± 0.624` |
| `pfa-main` | `WHAT` | `97.772 ± 0.260` | `97.726 ± 0.231` | `97.645 ± 0.035` | `97.992 ± 0.183` | `97.853 ± 0.208` | `97.853 ± 0.416` | `0.081 ± 0.654` |

**Kịch bản 20 đề (`Đề 1…20`):**

| Kịch bản | Policy | Đề 1 | Đề 2 | Đề 3 | Đề 4 | Đề 5 | Đề 6 | Đề 7 | Đề 8 | Đề 9 | Đề 10 | Đề 11 | Đề 12 | Đề 13 | Đề 14 | Đề 15 | Đề 16 | Đề 17 | Đề 18 | Đề 19 | Đề 20 | Δ(Đề cuối − Đề 1) điểm % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic-static-20` | `NONE` | `92.221 ± 0.423` | `92.325 ± 0.688` | `91.551 ± 0.975` | `92.290 ± 0.404` | `92.094 ± 0.612` | `92.567 ± 0.100` | `91.874 ± 0.413` | `92.221 ± 0.288` | `92.659 ± 0.700` | `91.644 ± 0.413` | `91.967 ± 0.421` | `92.798 ± 0.692` | `92.117 ± 0.223` | `92.475 ± 0.380` | `92.128 ± 1.368` | `92.463 ± 0.641` | `92.509 ± 0.620` | `92.925 ± 0.288` | `92.382 ± 0.421` | `92.267 ± 0.643` | `0.046 ± 1.060` |
| `logistic-static-20` | `random` | `95.002 ± 0.203` | `94.679 ± 0.350` | `94.356 ± 0.784` | `94.875 ± 0.499` | `94.864 ± 0.373` | `95.129 ± 0.461` | `94.679 ± 0.288` | `94.760 ± 0.100` | `95.025 ± 0.320` | `94.541 ± 0.322` | `94.748 ± 0.370` | `95.325 ± 0.330` | `95.014 ± 0.351` | `94.968 ± 0.131` | `94.968 ± 1.042` | `94.991 ± 0.485` | `95.210 ± 0.890` | `95.383 ± 0.140` | `94.829 ± 0.053` | `94.979 ± 0.366` | `-0.023 ± 0.561` |
| `logistic-static-20` | `heuristic` | `93.687 ± 0.350` | `93.583 ± 0.571` | `92.844 ± 0.989` | `93.490 ± 0.442` | `93.617 ± 0.703` | `93.860 ± 0.246` | `93.329 ± 0.336` | `93.548 ± 0.367` | `93.837 ± 0.576` | `93.098 ± 0.250` | `93.375 ± 0.441` | `94.160 ± 0.862` | `93.536 ± 0.260` | `93.675 ± 0.225` | `93.640 ± 1.220` | `93.871 ± 0.421` | `93.952 ± 0.490` | `94.287 ± 0.120` | `93.560 ± 0.420` | `93.617 ± 0.805` | `-0.069 ± 1.153` |
| `logistic-static-20` | `WHAT` | `96.999 ± 0.231` | `96.399 ± 0.250` | `96.387 ± 0.650` | `96.607 ± 0.261` | `96.849 ± 0.069` | `96.918 ± 0.270` | `96.791 ± 0.225` | `96.641 ± 0.261` | `96.803 ± 0.231` | `96.468 ± 0.296` | `96.872 ± 0.191` | `96.953 ± 0.317` | `96.711 ± 0.261` | `96.780 ± 0.242` | `96.780 ± 0.510` | `96.734 ± 0.250` | `97.045 ± 0.364` | `97.045 ± 0.106` | `96.803 ± 0.260` | `96.803 ± 0.461` | `-0.196 ± 0.688` |
| `pfa-new` | `NONE` | `97.357 ± 0.156` | `98.361 ± 0.111` | `98.500 ± 0.197` | `98.823 ± 0.242` | `99.111 ± 0.144` | `99.204 ± 0.173` | `99.273 ± 0.151` | `99.354 ± 0.100` | `99.400 ± 0.111` | `99.100 ± 0.092` | `99.146 ± 0.174` | `99.400 ± 0.164` | `99.319 ± 0.072` | `99.273 ± 0.242` | `99.388 ± 0.131` | `99.469 ± 0.144` | `99.469 ± 0.140` | `99.377 ± 0.035` | `99.400 ± 0.053` | `99.423 ± 0.080` | `2.066 ± 0.100` |
| `pfa-new` | `random` | `98.869 ± 0.160` | `99.123 ± 0.040` | `99.157 ± 0.310` | `99.354 ± 0.087` | `99.446 ± 0.092` | `99.596 ± 0.131` | `99.527 ± 0.174` | `99.608 ± 0.106` | `99.665 ± 0.100` | `99.342 ± 0.000` | `99.504 ± 0.080` | `99.711 ± 0.072` | `99.619 ± 0.035` | `99.561 ± 0.072` | `99.608 ± 0.140` | `99.619 ± 0.151` | `99.642 ± 0.072` | `99.584 ± 0.035` | `99.665 ± 0.040` | `99.608 ± 0.080` | `0.739 ± 0.212` |
| `pfa-new` | `heuristic` | `98.072 ± 0.100` | `98.661 ± 0.020` | `98.707 ± 0.310` | `98.938 ± 0.243` | `99.227 ± 0.131` | `99.250 ± 0.144` | `99.319 ± 0.131` | `99.400 ± 0.111` | `99.446 ± 0.173` | `99.111 ± 0.072` | `99.146 ± 0.174` | `99.423 ± 0.171` | `99.331 ± 0.053` | `99.273 ± 0.242` | `99.388 ± 0.131` | `99.492 ± 0.164` | `99.492 ± 0.144` | `99.377 ± 0.035` | `99.423 ± 0.040` | `99.434 ± 0.100` | `1.362 ± 0.100` |
| `pfa-new` | `WHAT` | `99.504 ± 0.174` | `99.642 ± 0.072` | `99.608 ± 0.156` | `99.677 ± 0.122` | `99.700 ± 0.072` | `99.711 ± 0.144` | `99.769 ± 0.122` | `99.746 ± 0.122` | `99.758 ± 0.035` | `99.538 ± 0.087` | `99.711 ± 0.053` | `99.804 ± 0.087` | `99.781 ± 0.020` | `99.711 ± 0.080` | `99.735 ± 0.072` | `99.758 ± 0.151` | `99.723 ± 0.092` | `99.804 ± 0.080` | `99.746 ± 0.040` | `99.769 ± 0.164` | `0.265 ± 0.336` |

#### f. Kết luận
- pfa-new: AC tăng theo thứ tự đề (NONE +2,07 điểm %, SD 0,10 giữa seed), lớn hơn pfa-main (+0,81, SD 0,66).
- Thứ hạng của 3 kịch bản đối chứng đổi giữa các effect scale (heuristic > NONE ở scale 2, λ 0,1); pfa-new không đổi; pfa-new khác 2 đối chứng ở (1; 0,05), (2; 0,05), (2; 0,1).
- [Suy luận] pfa-new ở gần trần (AC ≈ 99% mọi chính sách) vì ability ước lượng MAP từ đề đầu tiên bị co mạnh về 0 (SD 0,39 so với 1,23 ở pfa-main), gần như không có persona năng lực thấp. Thứ hạng ổn định của pfa-new có thể do hiệu ứng trần; không dùng để kết luận chọn chính sách.
- Ability từ đề đầu tiên và 20 đề/episode là giả định mô phỏng. ρ, b_w âm phản ánh chọn mẫu. So sánh dựa trên SD 3 seed, không tuyên bố ý nghĩa thống kê.

---

## J. Kịch bản người học mới L12 (`persona_source: prior_sample`, `configs/rl1/pfa-sim-prior-learner.yaml`)

- **Metadata chạy:** MLflow run `a0b8ce768e964d369c01a7aa34294914` (`20261124_pfa-sim-prior-learner_a7ec62`, `abrasive-cow-245`), git `f62bf72796297a6507c30b845ffb4c4fd370520c`, snapshot `guidelet/rl1-snapshot-v1 @ 1d0ac361ed52887ed863234c00b390dc7a4dcd13`, `seed = 42`, trạng thái **`FINISHED`**.
- **HF Catalog (`tracking.json`):** revision `71d39c2de5f8c52a221dd2054a9d47f630e0aeee`, URL https://huggingface.co/datasets/guidelet/experiment-runs/blob/71d39c2de5f8c52a221dd2054a9d47f630e0aeee/tracking.csv.
- **Thời gian & tài nguyên:** `12:16:12` → `13:33:45 +07` (`1h 17m 33s`, `CPU 8h 46m 16s`; CPU-only không dùng GPU, BLAS mặc định, cgroup `CPUQuota=1600%`; `logistic-baseline` `531.58 s` / `1067` vòng, `pfa-global` `1266.20 s` / `2482` vòng). Run trước đó `09a3ae6e8e5c4f4680173c03603ecaea` `FAILED` ở cổng (a) do đặt `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=16`.

### J.1 Bốn cổng tái lập (`reproducibility_gates`)
- **Cổng (a) `pfa_model` vs `efd5c5ca419449e697dfe1c185591304` (`tol 1e-4`):** **`passed = true`**, `|diff| = 0.0` trên cả 5 hệ số.
- **Cổng (b) `logistic_static_sim` vs `a46442aa0d0844dba0cc9f6df38b46cb` (`tol 1e-5`):** **`passed = true`**, max `|diff| = 3.43e-6` (`heuristic`).
- **Cổng (c) `pfa_main_sim` vs `62865d25f9cf405ebc4b2d9a2ed9f2e5` (`tol 1e-5`):** **`passed = true`**, max `|diff| = 4.17e-6` (`NONE`).
- **Cổng (d) `pfa_new_sim` vs `230962b7bb074c39b49bd94e332cafa0` (`tol 1e-5`):** **`passed = true`**, max `|diff| = 2.82e-6` (`WHAT`).

### J.2 Thống kê persona và cờ trần (`n_personas = 2888`, `n_excluded = 0`)
| Kịch bản | Đề/ep | `initial_state` | `persona_source` | Clipped | `ability` (`mean ± SD`) | `effort` (`mean ± SD`) | `s₀` mean | Cờ trần (`scale=1`, `AC ≥ 97%`) |
|---|---:|---|---|---:|---|---|---:|---|
| `logistic-static` | `6` | `history_terminal` | `full_history` | `0` | `0.034068 ± 1.232774` | `1.021121 ± 0.871988` | `N/A` | `false` (`min AC = 92.309%`) |
| `pfa-main` | `6` | `history_terminal` | `full_history` | `0` | `-0.572827 ± 1.228699` | `1.021121 ± 0.871988` | `25.711565` | `false` (`min AC = 95.856%`) |
| `logistic-static-20` | `20` | `history_terminal` | `full_history` | `0` | `0.034068 ± 1.232774` | `1.021121 ± 0.871988` | `N/A` | `false` (`min AC = 92.274%`) |
| `pfa-new` | `20` | `zero` | `first_problem` | `0` | `-0.036864 ± 0.390696` | `1.000454 ± 0.671233` | `0.000000` | `true` (`min AC = 99.107%`) |
| `pfa-prior` | `20` | `zero` | `prior_sample` (`seed=42`) | `0` | `-0.022290 ± 0.770017` | `1.000454 ± 0.671233` | `0.000000` | `true` (`min AC = 98.677%`) |

### J.3 Kết quả chính `pfa-prior` ở `scale = 1.0`, $\lambda = 0.1$ (`mean ± sample SD`, 3 seed `11/22/33`)
*(4 kịch bản đối chứng `logistic-static`, `pfa-main`, `logistic-static-20`, `pfa-new` khớp nguyên trạng như mục I.4.c.)*

| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |
|---|---:|---:|---:|---:|---:|
| `NONE` | `98.677 ± 0.048` | `1.323 ± 0.048` | `0.00000 ± 0.00000` | `0.39918 ± 0.00110` | `0.98677 ± 0.00048` |
| `random` | `99.302 ± 0.034` | `0.698 ± 0.034` | `2.00004 ± 0.00413` | `0.28663 ± 0.00231` | `0.79302 ± 0.00065` |
| `heuristic` | `98.940 ± 0.059` | `1.060 ± 0.059` | `0.08008 ± 0.00240` | `0.40335 ± 0.00045` | `0.98139 ± 0.00081` |
| `WHAT` | `99.649 ± 0.048` | `0.351 ± 0.048` | `4.00000 ± 0.00000` | `0.17934 ± 0.00034` | `0.59649 ± 0.00048` |

### J.4 Ma trận thứ hạng `pfa-prior` (`scale × λ`), cờ đổi hạng và 3 cặp so sánh
| Kịch bản | `scale` | $\lambda = 0.0$ | $\lambda = 0.05$ | $\lambda = 0.1$ | $\lambda = 0.2$ |
|---|---:|---|---|---|---|
| `pfa-prior` | `0.0` | `NONE = WHAT = heuristic = random` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-prior` | `0.5` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-prior` | `1.0` | `WHAT > random > heuristic > NONE` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |
| `pfa-prior` | `2.0` | `WHAT > random > heuristic > NONE` | `heuristic > NONE > random > WHAT` | `NONE > heuristic > random > WHAT` | `NONE > heuristic > random > WHAT` |

- **Cờ đổi hạng ($\lambda = 0.1$):** `pfa-prior` không đổi hạng theo `scale` (`false`; chỉ đổi ở $\lambda = 0.05$ khi `scale = 2.0`: `heuristic > NONE`).
- **Ba cặp so sánh (`ranking_comparisons`):**
  - `pfa-prior_vs_pfa-main`: khác tại `(1.0, 0.05)` và `(2.0, 0.1)`.
  - `pfa-prior_vs_logistic-static-20`: khác tại `(1.0, 0.05)` và `(2.0, 0.1)`.
  - `pfa-prior_vs_pfa-new`: khác tại `(2.0, 0.05)`.

### J.5 AC rate (%) theo thứ tự đề `1…20` của `pfa-prior` (`scale = 1.0`, `mean ± sample SD`, 3 seed)
| Kịch bản | Policy | Đề 1 | Đề 2 | Đề 3 | Đề 4 | Đề 5 | Đề 6 | Đề 7 | Đề 8 | Đề 9 | Đề 10 | Đề 11 | Đề 12 | Đề 13 | Đề 14 | Đề 15 | Đề 16 | Đề 17 | Đề 18 | Đề 19 | Đề 20 | Δ(Đề cuối − Đề 1) điểm % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pfa-prior` | `NONE` | `95.325 ± 0.104` | `97.357 ± 0.144` | `97.461 ± 0.470` | `98.292 ± 0.203` | `98.511 ± 0.120` | `98.811 ± 0.223` | `98.915 ± 0.072` | `99.169 ± 0.092` | `99.042 ± 0.171` | `98.753 ± 0.139` | `98.904 ± 0.156` | `99.111 ± 0.178` | `99.181 ± 0.020` | `99.181 ± 0.282` | `99.169 ± 0.092` | `99.377 ± 0.069` | `99.284 ± 0.072` | `99.192 ± 0.087` | `99.169 ± 0.092` | `99.331 ± 0.111` | `4.005 ± 0.212` |
| `pfa-prior` | `random` | `97.692 ± 0.280` | `98.661 ± 0.243` | `98.742 ± 0.401` | `99.146 ± 0.020` | `99.284 ± 0.072` | `99.411 ± 0.120` | `99.423 ± 0.111` | `99.504 ± 0.080` | `99.573 ± 0.072` | `99.181 ± 0.072` | `99.354 ± 0.072` | `99.631 ± 0.040` | `99.515 ± 0.125` | `99.538 ± 0.122` | `99.561 ± 0.156` | `99.596 ± 0.072` | `99.515 ± 0.060` | `99.538 ± 0.020` | `99.596 ± 0.080` | `99.584 ± 0.151` | `1.893 ± 0.389` |
| `pfa-prior` | `heuristic` | `96.664 ± 0.087` | `98.049 ± 0.164` | `98.188 ± 0.360` | `98.661 ± 0.255` | `98.880 ± 0.053` | `99.054 ± 0.209` | `99.123 ± 0.053` | `99.261 ± 0.106` | `99.250 ± 0.255` | `98.915 ± 0.106` | `99.030 ± 0.159` | `99.284 ± 0.212` | `99.250 ± 0.053` | `99.227 ± 0.290` | `99.261 ± 0.106` | `99.469 ± 0.122` | `99.331 ± 0.080` | `99.273 ± 0.035` | `99.261 ± 0.087` | `99.365 ± 0.087` | `2.701 ± 0.173` |
| `pfa-prior` | `WHAT` | `99.100 ± 0.242` | `99.469 ± 0.144` | `99.538 ± 0.174` | `99.665 ± 0.160` | `99.608 ± 0.072` | `99.619 ± 0.125` | `99.746 ± 0.140` | `99.677 ± 0.111` | `99.746 ± 0.087` | `99.504 ± 0.072` | `99.665 ± 0.080` | `99.781 ± 0.106` | `99.711 ± 0.053` | `99.688 ± 0.120` | `99.711 ± 0.020` | `99.758 ± 0.151` | `99.723 ± 0.092` | `99.792 ± 0.060` | `99.723 ± 0.069` | `99.758 ± 0.151` | `0.658 ± 0.341` |

---

## K. Giai đoạn 4 (G1): Q-learning dạng bảng với thưởng tiến bộ học và FIFO replay buffer (`configs/rl1/pfa-sim-gd4.yaml`)

- **Metadata chạy:** MLflow run `eebaef0e223a4e7580995d0552d6407e` (`20261124_pfa-sim-gd4_41239e`), PR #56 merge `980dbb29506300414aca5b2c9097beefbe2f780c`, code chạy thực tế `761d70d916a499e40ec5ac0881e9d0ca649e3773` (commit PR #57 ngay sau `980dbb29`, không sửa mã RL-1), deploy `45371157164`, launch `45371661985`, snapshot `guidelet/rl1-snapshot-v1 @ 1d0ac361ed52887ed863234c00b390dc7a4dcd13`, `seed = 42`, trạng thái **`FINISHED`**.
- **HF Catalog (`tracking.json`):** revision `70839dd51701c3d11c6927735717633246bc47da`, URL https://huggingface.co/datasets/guidelet/experiment-runs/blob/70839dd51701c3d11c6927735717633246bc47da/tracking.csv.
- **Thời gian & tài nguyên:** `17:09:00` → `18:29:25 +07` (`1h 20m 25s`, `CPU 12h 14m 54s`; CPU-only không dùng GPU, BLAS mặc định, cgroup `CPUQuota=1600%` / `CPUQuotaPerSecUSec=16s`; fit `pfa-global` `1440.1 s`; `n_train_passes = 5`, `max_workers = 16`).
- **Thiết kế đã khóa (X5):** Q-learning dạng bảng 5 hành động trên observation sẵn có `(meaningful_failures, last_ac, last_meaningful_failures, problem_index)` (`α = 0.1`, `discount = 0.95`, `ε` giảm tuyến tính `1.0 → 0.05` trong 50% bước đầu, `Q` khởi tạo `0`); 4 biến thể ablation 2×2: `q-base` (`r = 1[AC] − 0.1·hint_level`, `replay = none`), `q-reward` (thưởng tiến bộ học Clement et al. 2015 `F = κ·(Φ(s′) − Φ(s))`, `Φ = γ_PFA·log1p(s)`, `κ = 1.0`, không nhân `discount`, không đặt `Φ` cuối `= 0` — không phải shaping bất biến chính sách theo Ng et al. 1999 vì tác tử không quan sát `s`), `q-replay` (FIFO vòng `capacity = 50000`, `batch_size = 32`, `warmup_steps = 1000`), `q-both`. Huấn luyện trên `val` (`2860` user, tách biệt hoàn toàn với `train`/`test`; `train_persona_sample_seed = 43` cho `pfa-prior`), đánh giá greedy trên `test` (`2888` user, `persona_sample_seed = 42`) qua vòng `evaluate()` sẵn có.

### K.1 Ba cổng tái lập (`reproducibility_gates`, fail-fast trước khi huấn luyện Q-learning)
| Cổng | Đối chiếu | Ngưỡng | Kết quả | Max `\|diff\|` |
|---|---|---:|---|---:|
| (a) `pfa_model` (`pfa-global`) | `efd5c5ca419449e697dfe1c185591304` | `1e-4` | **PASS** | `0.0` (cả 5 hệ số) |
| (c) `pfa_main_sim` (4 chính sách cố định, scale 1, λ 0.1) | `62865d25f9cf405ebc4b2d9a2ed9f2e5` | `1e-5` | **PASS** | `4.17e-6` (`NONE`) |
| (e) `pfa_prior_sim` (4 chính sách cố định, scale 1, λ 0.1) | `a0b8ce768e964d369c01a7aa34294914` | `1e-5` | **PASS** | `2.92e-6` (`NONE`) |

### K.2 Kết quả 8 chính sách × 4 scale ($\lambda = 0.1$, `mean ± sample SD` qua 3 seed `11/22/33`)

#### 1) Kịch bản `pfa-main` (6 đề/ep, `ceiling_flag_fixed = false`, `ceiling_flag_all = false`, `min_fixed_AC_scale1 = 95.856%`)

| Scale | Policy | Objective | AC (%) | Mean hint / decision |
|---:|---|---:|---:|---:|
| `0.0` | `NONE` | `0.95856 ± 0.00146` | `95.856 ± 0.146` | `0.00000 ± 0.00000` |
| `0.0` | `heuristic` | `0.95119 ± 0.00157` | `95.856 ± 0.146` | `0.07377 ± 0.00114` |
| `0.0` | `q-replay` | `0.94725 ± 0.01204` | `95.856 ± 0.146` | `0.11312 ± 0.10626` |
| `0.0` | `q-base` | `0.94432 ± 0.00946` | `95.856 ± 0.146` | `0.14249 ± 0.09569` |
| `0.0` | `q-reward` | `0.93950 ± 0.00821` | `95.856 ± 0.146` | `0.19063 ± 0.08449` |
| `0.0` | `q-both` | `0.93511 ± 0.01116` | `95.856 ± 0.146` | `0.23453 ± 0.10787` |
| `0.0` | `random` | `0.75864 ± 0.00184` | `95.856 ± 0.146` | `1.99924 ± 0.01055` |
| `0.0` | `WHAT` | `0.55856 ± 0.00146` | `95.856 ± 0.146` | `4.00000 ± 0.00000` |
| `0.5` | `NONE` | `0.95856 ± 0.00146` | `95.856 ± 0.146` | `0.00000 ± 0.00000` |
| `0.5` | `heuristic` | `0.95358 ± 0.00063` | `96.049 ± 0.067` | `0.06904 ± 0.00044` |
| `0.5` | `q-replay` | `0.94818 ± 0.00517` | `95.972 ± 0.135` | `0.11543 ± 0.06508` |
| `0.5` | `q-both` | `0.93608 ± 0.00749` | `96.005 ± 0.142` | `0.23962 ± 0.07725` |
| `0.5` | `q-base` | `0.93186 ± 0.01956` | `96.041 ± 0.150` | `0.28549 ± 0.20835` |
| `0.5` | `q-reward` | `0.91655 ± 0.03953` | `96.087 ± 0.174` | `0.44318 ± 0.41020` |
| `0.5` | `random` | `0.76497 ± 0.00129` | `96.489 ± 0.070` | `1.99924 ± 0.00991` |
| `0.5` | `WHAT` | `0.57095 ± 0.00080` | `97.095 ± 0.080` | `4.00000 ± 0.00000` |
| `1.0` | `NONE` | `0.95856 ± 0.00146` | `95.856 ± 0.146` | `0.00000 ± 0.00000` |
| `1.0` | `heuristic` | `0.95549 ± 0.00085` | `96.197 ± 0.080` | `0.06476 ± 0.00060` |
| `1.0` | `q-replay` | `0.94277 ± 0.00589` | `96.158 ± 0.093` | `0.18811 ± 0.05133` |
| `1.0` | `q-base` | `0.93830 ± 0.00811` | `96.232 ± 0.147` | `0.24015 ± 0.09215` |
| `1.0` | `q-both` | `0.93495 ± 0.02245` | `96.180 ± 0.210` | `0.26850 ± 0.24399` |
| `1.0` | `q-reward` | `0.92570 ± 0.01781` | `96.270 ± 0.173` | `0.36999 ± 0.19446` |
| `1.0` | `random` | `0.77005 ± 0.00102` | `97.003 ± 0.030` | `1.99981 ± 0.00856` |
| `1.0` | `WHAT` | `0.57807 ± 0.00066` | `97.807 ± 0.066` | `4.00000 ± 0.00000` |
| `2.0` | `heuristic` | `0.95870 ± 0.00073` | `96.451 ± 0.082` | `0.05807 ± 0.00120` |
| `2.0` | `NONE` | `0.95856 ± 0.00146` | `95.856 ± 0.146` | `0.00000 ± 0.00000` |
| `2.0` | `q-both` | `0.94165 ± 0.01187` | `96.382 ± 0.174` | `0.22168 ± 0.13608` |
| `2.0` | `q-replay` | `0.94023 ± 0.02102` | `96.414 ± 0.231` | `0.23914 ± 0.22924` |
| `2.0` | `q-reward` | `0.93021 ± 0.00429` | `96.559 ± 0.109` | `0.35378 ± 0.04812` |
| `2.0` | `q-base` | `0.92761 ± 0.02262` | `96.580 ± 0.274` | `0.38186 ± 0.25361` |
| `2.0` | `random` | `0.77702 ± 0.00095` | `97.697 ± 0.082` | `1.99954 ± 0.01049` |
| `2.0` | `WHAT` | `0.58613 ± 0.00104` | `98.613 ± 0.104` | `4.00000 ± 0.00000` |

#### 2) Kịch bản `pfa-prior` (20 đề/ep, `ceiling_flag_fixed = true`, `ceiling_flag_all = true`, `min_fixed_AC_scale1 = 98.677%`)

| Scale | Policy | Objective | AC (%) | Mean hint / decision |
|---:|---|---:|---:|---:|
| `0.0` | `NONE` | `0.98677 ± 0.00048` | `98.677 ± 0.048` | `0.00000 ± 0.00000` |
| `0.0` | `heuristic` | `0.97719 ± 0.00062` | `98.677 ± 0.048` | `0.09574 ± 0.00197` |
| `0.0` | `q-base` | `0.95589 ± 0.00598` | `98.677 ± 0.048` | `0.30877 ± 0.05895` |
| `0.0` | `q-replay` | `0.95227 ± 0.01272` | `98.677 ± 0.048` | `0.34495 ± 0.12421` |
| `0.0` | `q-both` | `0.94990 ± 0.00702` | `98.677 ± 0.048` | `0.36862 ± 0.06558` |
| `0.0` | `q-reward` | `0.94756 ± 0.01079` | `98.677 ± 0.048` | `0.39205 ± 0.11097` |
| `0.0` | `random` | `0.78667 ± 0.00086` | `98.677 ± 0.048` | `2.00101 ± 0.00435` |
| `0.0` | `WHAT` | `0.58677 ± 0.00048` | `98.677 ± 0.048` | `4.00000 ± 0.00000` |
| `0.5` | `NONE` | `0.98677 ± 0.00048` | `98.677 ± 0.048` | `0.00000 ± 0.00000` |
| `0.5` | `heuristic` | `0.97953 ± 0.00077` | `98.827 ± 0.053` | `0.08743 ± 0.00259` |
| `0.5` | `q-reward` | `0.94664 ± 0.01189` | `98.841 ± 0.059` | `0.41770 ± 0.12384` |
| `0.5` | `q-base` | `0.94340 ± 0.00590` | `98.833 ± 0.050` | `0.44929 ± 0.06396` |
| `0.5` | `q-both` | `0.93741 ± 0.01066` | `98.827 ± 0.056` | `0.50857 ± 0.10468` |
| `0.5` | `q-replay` | `0.93717 ± 0.00781` | `98.800 ± 0.056` | `0.50828 ± 0.07365` |
| `0.5` | `random` | `0.79046 ± 0.00072` | `99.050 ± 0.035` | `2.00038 ± 0.00410` |
| `0.5` | `WHAT` | `0.59344 ± 0.00048` | `99.344 ± 0.048` | `4.00000 ± 0.00000` |
| `1.0` | `NONE` | `0.98677 ± 0.00048` | `98.677 ± 0.048` | `0.00000 ± 0.00000` |
| `1.0` | `heuristic` | `0.98139 ± 0.00081` | `98.940 ± 0.059` | `0.08008 ± 0.00240` |
| `1.0` | `q-base` | `0.93966 ± 0.01448` | `99.009 ± 0.049` | `0.50436 ± 0.14698` |
| `1.0` | `q-both` | `0.93920 ± 0.00290` | `98.959 ± 0.069` | `0.50393 ± 0.03379` |
| `1.0` | `q-replay` | `0.93652 ± 0.00249` | `98.988 ± 0.043` | `0.53362 ± 0.02122` |
| `1.0` | `q-reward` | `0.92928 ± 0.01213` | `99.020 ± 0.056` | `0.60912 ± 0.12056` |
| `1.0` | `random` | `0.79302 ± 0.00065` | `99.302 ± 0.034` | `2.00004 ± 0.00413` |
| `1.0` | `WHAT` | `0.59649 ± 0.00048` | `99.649 ± 0.048` | `4.00000 ± 0.00000` |
| `2.0` | `NONE` | `0.98677 ± 0.00048` | `98.677 ± 0.048` | `0.00000 ± 0.00000` |
| `2.0` | `heuristic` | `0.98400 ± 0.00081` | `99.082 ± 0.070` | `0.06821 ± 0.00146` |
| `2.0` | `q-replay` | `0.93863 ± 0.00773` | `99.185 ± 0.065` | `0.53221 ± 0.08273` |
| `2.0` | `q-both` | `0.92543 ± 0.00260` | `99.243 ± 0.057` | `0.67000 ± 0.02913` |
| `2.0` | `q-base` | `0.92220 ± 0.00714` | `99.283 ± 0.054` | `0.70630 ± 0.07578` |
| `2.0` | `q-reward` | `0.90643 ± 0.01352` | `99.356 ± 0.053` | `0.87133 ± 0.14027` |
| `2.0` | `random` | `0.79607 ± 0.00074` | `99.610 ± 0.038` | `2.00031 ± 0.00374` |
| `2.0` | `WHAT` | `0.59866 ± 0.00019` | `99.866 ± 0.019` | `4.00000 ± 0.00000` |

### K.3 Δ Ablation tại $\lambda = 0.1$ (paired `mean ± sample SD` qua 3 seed)

#### 1) `pfa-main` (chưa chạm trần — cơ sở chính cho kết luận G1)

| Scale | Variant | Δ obj vs `q-base` | Δ AC vs `q-base` | Best fixed | Δ obj vs best fixed | Δ AC vs best fixed |
|---:|---|---:|---:|---|---:|---:|
| `0.0` | `q-base` | baseline | `0` | `NONE` | `-0.01425 ± 0.00957` | `+0.000%` |
| `0.0` | `q-reward` | `-0.00481 ± 0.00143` | `+0.000%` | `NONE` | `-0.01906 ± 0.00845` | `+0.000%` |
| `0.0` | `q-replay` | `+0.00294 ± 0.01700` | `+0.000%` | `NONE` | `-0.01131 ± 0.01063` | `+0.000%` |
| `0.0` | `q-both` | `-0.00920 ± 0.00370` | `+0.000%` | `NONE` | `-0.02345 ± 0.01079` | `+0.000%` |
| `0.5` | `q-base` | baseline | `0` | `NONE` | `-0.02670 ± 0.02035` | `+0.185%` |
| `0.5` | `q-reward` | `-0.01531 ± 0.02155` | `+0.046%` | `NONE` | `-0.04201 ± 0.04063` | `+0.231%` |
| `0.5` | `q-replay` | `+0.01631 ± 0.01702` | `-0.069%` | `NONE` | `-0.01039 ± 0.00663` | `+0.115%` |
| `0.5` | `q-both` | `+0.00422 ± 0.01511` | `-0.037%` | `NONE` | `-0.02248 ± 0.00730` | `+0.148%` |
| `1.0` | `q-base` | baseline | `0` | `NONE` | `-0.02026 ± 0.00917` | `+0.375%` |
| `1.0` | `q-reward` | `-0.01260 ± 0.00972` | `+0.038%` | `NONE` | `-0.03286 ± 0.01877` | `+0.414%` |
| `1.0` | `q-replay` | `+0.00447 ± 0.01088` | `-0.073%` | `NONE` | `-0.01579 ± 0.00471` | `+0.302%` |
| `1.0` | `q-both` | `-0.00335 ± 0.01474` | `-0.052%` | `NONE` | `-0.02362 ± 0.02370` | `+0.323%` |
| `2.0` | `q-base` | baseline | `0` | `heuristic` | `-0.03109 ± 0.02328` | `+0.129%` |
| `2.0` | `q-reward` | `+0.00260 ± 0.01973` | `-0.021%` | `heuristic` | `-0.02849 ± 0.00460` | `+0.108%` |
| `2.0` | `q-replay` | `+0.01262 ± 0.03376` | `-0.165%` | `heuristic` | `-0.01847 ± 0.02121` | `-0.037%` |
| `2.0` | `q-both` | `+0.01404 ± 0.01140` | `-0.198%` | `heuristic` | `-0.01705 ± 0.01258` | `-0.069%` |

#### 2) `pfa-prior` (chạm trần `ceiling_flag = true`)

| Scale | Variant | Δ obj vs `q-base` | Δ AC vs `q-base` | Best fixed | Δ obj vs best fixed | Δ AC vs best fixed |
|---:|---|---:|---:|---|---:|---:|
| `0.0` | `q-base` | baseline | `0` | `NONE` | `-0.03088 ± 0.00590` | `+0.000%` |
| `0.0` | `q-reward` | `-0.00833 ± 0.00833` | `+0.000%` | `NONE` | `-0.03921 ± 0.01110` | `+0.000%` |
| `0.0` | `q-replay` | `-0.00362 ± 0.00794` | `+0.000%` | `NONE` | `-0.03450 ± 0.01242` | `+0.000%` |
| `0.0` | `q-both` | `-0.00598 ± 0.00693` | `+0.000%` | `NONE` | `-0.03686 ± 0.00656` | `+0.000%` |
| `0.5` | `q-base` | baseline | `0` | `NONE` | `-0.04337 ± 0.00637` | `+0.156%` |
| `0.5` | `q-reward` | `+0.00324 ± 0.00608` | `+0.008%` | `NONE` | `-0.04012 ± 0.01235` | `+0.164%` |
| `0.5` | `q-replay` | `-0.00623 ± 0.01318` | `-0.033%` | `NONE` | `-0.04960 ± 0.00746` | `+0.123%` |
| `0.5` | `q-both` | `-0.00599 ± 0.01627` | `-0.006%` | `NONE` | `-0.04936 ± 0.01026` | `+0.150%` |
| `1.0` | `q-base` | baseline | `0` | `NONE` | `-0.04711 ± 0.01421` | `+0.332%` |
| `1.0` | `q-reward` | `-0.01037 ± 0.02514` | `+0.010%` | `NONE` | `-0.05748 ± 0.01211` | `+0.343%` |
| `1.0` | `q-replay` | `-0.00313 ± 0.01370` | `-0.021%` | `NONE` | `-0.05025 ± 0.00202` | `+0.312%` |
| `1.0` | `q-both` | `-0.00045 ± 0.01189` | `-0.050%` | `NONE` | `-0.04757 ± 0.00285` | `+0.283%` |
| `2.0` | `q-base` | baseline | `0` | `NONE` | `-0.06457 ± 0.00719` | `+0.607%` |
| `2.0` | `q-reward` | `-0.01578 ± 0.01396` | `+0.073%` | `NONE` | `-0.08034 ± 0.01399` | `+0.679%` |
| `2.0` | `q-replay` | `+0.01643 ± 0.01293` | `-0.098%` | `NONE` | `-0.04814 ± 0.00812` | `+0.508%` |
| `2.0` | `q-both` | `+0.00323 ± 0.00455` | `-0.040%` | `NONE` | `-0.06133 ± 0.00271` | `+0.567%` |

### K.4 Thứ hạng theo scale ($\lambda = 0.1$) và đường cong học theo pass (`scale = 1.0`)
- **Cờ đổi hạng ($\lambda = 0.1$):** `pfa-main = true`, `pfa-prior = true` (`strict_pair_reversal = true` ở cả hai kịch bản).
- **Cờ trần (`scale = 1`, `AC ≥ 97%`):** `pfa-main = false`, `pfa-prior = true`.
- **Thứ hạng `pfa-main` ($\lambda = 0.1$):**
  - `scale = 0.0`: `NONE > heuristic > q-replay > q-base > q-reward > q-both > random > WHAT`
  - `scale = 0.5`: `NONE > heuristic > q-replay > q-both > q-base > q-reward > random > WHAT`
  - `scale = 1.0`: `NONE > heuristic > q-replay > q-base > q-both > q-reward > random > WHAT`
  - `scale = 2.0`: `heuristic > NONE > q-both > q-replay > q-reward > q-base > random > WHAT`
- **Thứ hạng `pfa-prior` ($\lambda = 0.1$):**
  - `scale = 0.0`: `NONE > heuristic > q-base > q-replay > q-both > q-reward > random > WHAT`
  - `scale = 0.5`: `NONE > heuristic > q-reward > q-base > q-both > q-replay > random > WHAT`
  - `scale = 1.0`: `NONE > heuristic > q-base > q-both > q-replay > q-reward > random > WHAT`
  - `scale = 2.0`: `NONE > heuristic > q-replay > q-both > q-base > q-reward > random > WHAT`

**Đường cong học `val_greedy_objective` trên `val` (`scale = 1.0`, `mean ± sample SD` 3 seed):**

| Kịch bản | Variant | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Pass 5 |
|---|---|---:|---:|---:|---:|---:|
| `pfa-main` | `q-base` | `0.91890 ± 0.00880` | `0.93907 ± 0.00093` | `0.93942 ± 0.00598` | `0.92952 ± 0.01729` | `0.93580 ± 0.01214` |
| `pfa-main` | `q-reward` | `0.90205 ± 0.01245` | `0.91840 ± 0.01630` | `0.94199 ± 0.00417` | `0.94605 ± 0.00605` | `0.92388 ± 0.02132` |
| `pfa-main` | `q-replay` | `0.93468 ± 0.00830` | `0.93818 ± 0.00635` | `0.93202 ± 0.01282` | `0.93456 ± 0.00221` | `0.94024 ± 0.00493` |
| `pfa-main` | `q-both` | `0.93788 ± 0.00882` | `0.93122 ± 0.00477` | `0.94589 ± 0.00597` | `0.93733 ± 0.01517` | `0.93271 ± 0.02606` |
| `pfa-prior` | `q-base` | `0.91660 ± 0.00705` | `0.92191 ± 0.01331` | `0.93649 ± 0.00591` | `0.93970 ± 0.00570` | `0.94184 ± 0.01342` |
| `pfa-prior` | `q-reward` | `0.90963 ± 0.00222` | `0.90275 ± 0.01274` | `0.92227 ± 0.01390` | `0.93319 ± 0.00470` | `0.93142 ± 0.01227` |
| `pfa-prior` | `q-replay` | `0.93687 ± 0.00670` | `0.94378 ± 0.00851` | `0.95150 ± 0.01355` | `0.93344 ± 0.00593` | `0.93837 ± 0.00139` |
| `pfa-prior` | `q-both` | `0.95319 ± 0.00448` | `0.93425 ± 0.00417` | `0.94130 ± 0.00801` | `0.93242 ± 0.01370` | `0.94143 ± 0.00250` |

### K.5 Kết luận
- Q-learning không vượt chính sách cố định tốt nhất ở cả 2 kịch bản.
- Replay có Δ dương nhưng trong khoảng SD giữa 3 seed.
- Reward tiến bộ học không cải thiện.
- `pfa-prior` chạm trần.
- Thứ hạng phụ thuộc giả định độ lớn tác động gợi ý.
- Không tuyên bố ý nghĩa thống kê.

---

## L. Giai đoạn 5 (R5.1–R5.16): Bộ ước lượng năng lực trực tuyến, đánh giá ghép cặp CRN, cổng triển khai R5.5 và `PolicyService` (`configs/rl1/pfa-sim-gd5.yaml`)

> **Kết luận chính (dựa trên 3 nguồn bất định R5.15 & SD giữa 10 seed):**
> Không có bằng chứng trong simulator rằng bất kỳ chính sách học nào vượt đối chứng `NONE+guard` dưới hàm mục tiêu `AC − 0,1·mean_hint` (`pfa-main scale = 1,0`: ứng viên `threshold` đạt `ΔJ = +0,00006 ± 0,00038` giữa 10 seed, `5/10` seed dương, `LOSO min = −0,00002`, CI95 persona `[-0,00025, +0,00037]`; đổi dấu qua `effect scale`: `−0,00495` ở scale `0`, `−0,00211` ở scale `0,5`, `+0,00299` ở scale `2`). **Cổng triển khai R5.5: `passed = False → deploy_reference = NONE+guard`.** Chưa kiểm trên sinh viên thật.

- **Metadata chạy & artifact:**
  - MLflow run chính: `977af0f8fdfb45c7b8dde7c8913215c5` (`20261125_pfa-sim-gd5_a7cd75`, `FINISHED`), commit chạy `d02aa656b33ebe13cf973170bca35103eb23a07e` (PR #66), commit merge `PolicyService` `3b66795ce37fbd12cca7bf9b07b2ea2ee4f328cf` (PR #68), snapshot `guidelet/rl1-snapshot-v1 @ 1d0ac361ed52887ed863234c00b390dc7a4dcd13`.
  - HF Catalog (`tracking.csv`): revision `9152cecfbb58e40adac679c7b99e16c2a3f6b811`, URL https://huggingface.co/datasets/guidelet/experiment-runs/blob/9152cecfbb58e40adac679c7b99e16c2a3f6b811/tracking.csv.
  - HF Policy Artifact (private): `guidelet/rl1-gd5-policy-v1 @ 1cad507201e35f0b917bcd54bf66b5b24cb3485a`, URL https://huggingface.co/guidelet/rl1-gd5-policy-v1/tree/1cad507201e35f0b917bcd54bf66b5b24cb3485a, `artifact_sha256 = c00b7cfa1a60fb2387bb2e0be3a3ec910a4a22cecdcda9962d8057e8e349923b`.
  - `val_selection_freeze.json` sha256: `fa233b388a364a2197d0dd729cf8b152ccc1212a7064c6117123f4cb5a8f9d08`; `bin_spec_sha256`: `72f12fd3051ab4e864d9e33e842aef5f4775ed58012fd2c7abfdfa1b7d54fc9f`.
  - Thời gian & tài nguyên: `2026-11-25 17:47:16 → 2026-11-26 03:02:19 +07` (`9h 15m 03s`), CPU-only, `CPUQuota=1600%`, BLAS mặc định (không đặt `*_NUM_THREADS`), không chạy trong khung cấm `06:00–12:00` VN.

### L.1 Thiết kế đã khóa (X5) và cổng tái lập Phase 0

- **Tách dữ liệu & ước lượng nhân quả (R5.2, A1, A3):** tách `val` (`2.860` user) thành `RL-train` (`1.430`) và `RL-val` (`1.430`) bằng SHA-256 (`val_split_seed = 20261125`), giữ nguyên `RL-test` (`2.888` user) chỉ mở 1 lần sau khi đóng băng `val_selection_freeze.json`. Bộ ước lượng năng lực MAP trực tuyến (Newton-bisection) chỉ nhận ngữ cảnh nhân quả và loại quan sát có gợi ý (A3).
- **Chính sách, reward R1, tiêu chí dừng R5.12 và guard:** so sánh `threshold`, `linucb` (14 đặc trưng trực tuyến), `q-ext-const`, `q-ext-decay` (144 trạng thái `OnlineBinSpec`, reward R1, `discount = 1,0`), cùng 2 đối chứng `q-replay-gd4` và `q-gd4-reward` (144 trạng thái, reward GĐ4, `discount = 0,95`). Tiêu chí dừng thống nhất: `min_passes = 5`, `max_passes = 10`, `window = 3`, biên độ objective val `≤ 0,002` và bất đồng argmax trên tập cố định `X_ref` `≤ 2%`. Giới hạn sư phạm áp cho mọi chính sách: `hint_level ≤ meaningful_failures`, `P(AC | không gợi ý) ≥ 0,85 → hint_level ≤ 1`.
- **Cổng tái lập Phase 0 (`reproducibility_gates`):** (a) `pfa_model` vs `efd5c5ca`: **PASS** (`max |diff| = 0,0`); (c) `pfa_main_sim` vs `62865d25`: **PASS** (`max |diff| = 4,17e-6`); (e) `pfa_prior_sim` vs `a0b8ce76`: **PASS** (`max |diff| = 2,92e-6`).
- **Đóng băng Phase 1 (`RL-val`):** chọn `threshold` (`p_ac_threshold = 0,5`, `min_failures_to_hint = 3`, `max_hint_level = 4`, val `0,95730 ± 0,00200`) và đối chứng `NONE+guard` (val `0,95711 ± 0,00234`). Kiểm chứng xếp hạng R1 đạt `aligned = true` ở cả 2 kịch bản (`d̄_ref = 3,54450` trên `pfa-main`, `2,81743` trên `pfa-prior`). Ablation R5.3a (`linucb` trên `RL-val`): `online-diff-only` `0,95392 ± 0,00419` > `online-ability-only` `0,95354 ± 0,00474` > `online-no-ability-no-diff` `0,95263 ± 0,00535`.

### L.2 Cổng triển khai R5.5 và kết quả `RL-test` (`scale = 1,0`, 10 seed, `bootstrap_seed = 20263143`)

- **Cổng R5.5 (`passed = False → deploy_reference = NONE+guard`):**
  - ĐK (1) `CI95_low > 0` tại `pfa-main scale = 1`: **FAIL** (`−0,00025`).
  - ĐK (2) không thua quá `1 × SD_val` ở scale khác theo cách (ii): **FAIL** ở `scale = 0` (`−0,00495 < −0,00037`) và `scale = 0,5` (`−0,00211 < −0,00067`); PASS ở `scale = 2` (`+0,00299`).
  - ĐK (3) `0` vi phạm sư phạm: **PASS** (`0`).
  - ĐK (4) `≥ 8/10` seed dương và `LOSO min > 0`: **FAIL** (`5/10` seed dương, `LOSO min = −0,00002`).

**Bảng A — `pfa-main` (`scale = 1,0`, 10 seed, đối chứng `NONE+guard = 0,95876 ± 0,00156`, trùng tuyệt đối `NONE (raw)`):**

| Chính sách | Mode | Mean Obj ± Seed SD | Point ΔJ | CI 95% ΔJ (persona) | Seed ΔJ (mean ± SD) | Seed > 0 | LOSO min | Vi phạm |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `threshold` | `pi_deploy` | `0,95882 ± 0,00126` | `+0,00006` | `[-0,00025, +0,00037]` | `+0,00006 ± 0,00038` | `5/10` | `-0,00002` | `0` |
| `q-replay-gd4` | `pi_deploy` | `0,95676 ± 0,00176` | `-0,00201` | `[-0,00222, -0,00178]` | `-0,00200 ± 0,00090` | `0/10` | `-0,00216` | `0` |
| `heuristic+guard` | `pi_deploy` | `0,95595 ± 0,00131` | `-0,00281` | `[-0,00314, -0,00248]` | `-0,00281 ± 0,00045` | `0/10` | `-0,00290` | `0` |
| `q-gd4-reward` | `pi_deploy` | `0,95525 ± 0,00167` | `-0,00351` | `[-0,00377, -0,00324]` | `-0,00351 ± 0,00059` | `0/10` | `-0,00362` | `0` |
| `linucb` | `pi_deploy` | `0,95508 ± 0,00309` | `-0,00367` | `[-0,00395, -0,00339]` | `-0,00368 ± 0,00357` | `2/10` | `-0,00414` | `0` |
| `q-ext-decay` | `pi_deploy` | `0,95371 ± 0,00180` | `-0,00505` | `[-0,00536, -0,00474]` | `-0,00505 ± 0,00062` | `0/10` | `-0,00516` | `0` |
| `q-ext-const` | `pi_deploy` | `0,95274 ± 0,00118` | `-0,00602` | `[-0,00637, -0,00567]` | `-0,00603 ± 0,00105` | `0/10` | `-0,00631` | `0` |
| `random+guard` | `pi_deploy` | `0,95193 ± 0,00125` | `-0,00683` | `[-0,00720, -0,00645]` | `-0,00683 ± 0,00047` | `0/10` | `-0,00691` | `0` |
| `WHAT+guard` | `pi_deploy` | `0,94587 ± 0,00121` | `-0,01289` | `[-0,01347, -0,01231]` | `-0,01289 ± 0,00048` | `0/10` | `-0,01298` | `0` |
| `q-replay-gd4 (raw)` | `raw` | `0,93431 ± 0,00990` | `-0,02440` | `[-0,02475, -0,02405]` | `-0,02445 ± 0,01017` | `0/10` | `-0,02599` | `116.645` |

**Bảng B — `pfa-prior` (`scale = 1,0`, 10 seed, chạm trần `AC = 98,72%`, đối chứng `NONE+guard = 0,98719 ± 0,00044`, trùng tuyệt đối `NONE (raw)`):**

> *Lưu ý:* `threshold` ở `pfa-prior` được chọn riêng trên `RL-val` của `pfa-prior` (`p_ac_threshold = 0,5`, `min_failures_to_hint = 3`, `max_hint_level = 1`, khác `pfa-main` có `max_hint_level = 4`). Tệp `val_selection_freeze.json` (`sha256 = fa233b388a364a2197d0dd729cf8b152ccc1212a7064c6117123f4cb5a8f9d08`) **không** chứa lựa chọn `threshold` của `pfa-prior` (chỉ đóng băng ứng viên trên kịch bản chính `pfa-main` và ghi `d_bar_ref_by_scenario["pfa-prior"] = 2,81743`). **Cổng triển khai R5.5 chỉ định nghĩa và đánh giá trên `pfa-main`.**

| Chính sách | Mode | Mean Obj ± Seed SD | Point ΔJ | CI 95% ΔJ (persona) | Seed ΔJ (mean ± SD) | Seed > 0 | LOSO min | Vi phạm |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `threshold` | `pi_deploy` | `0,98558 ± 0,00047` | `-0,00161` | `[-0,00174, -0,00149]` | `-0,00161 ± 0,00016` | `0/10` | `-0,00164` | `0` |
| `linucb` | `pi_deploy` | `0,98190 ± 0,00478` | `-0,00527` | `[-0,00550, -0,00504]` | `-0,00529 ± 0,00512` | `0/10` | `-0,00588` | `0` |
| `heuristic+guard` | `pi_deploy` | `0,98182 ± 0,00054` | `-0,00537` | `[-0,00562, -0,00511]` | `-0,00537 ± 0,00031` | `0/10` | `-0,00541` | `0` |
| `q-replay-gd4` | `pi_deploy` | `0,98125 ± 0,00088` | `-0,00594` | `[-0,00617, -0,00571]` | `-0,00594 ± 0,00078` | `0/10` | `-0,00614` | `0` |
| `q-ext-decay` | `pi_deploy` | `0,97836 ± 0,00128` | `-0,00883` | `[-0,00908, -0,00858]` | `-0,00883 ± 0,00132` | `0/10` | `-0,00904` | `0` |
| `q-ext-const` | `pi_deploy` | `0,97803 ± 0,00219` | `-0,00916` | `[-0,00946, -0,00886]` | `-0,00916 ± 0,00212` | `0/10` | `-0,00954` | `0` |
| `random+guard` | `pi_deploy` | `0,97741 ± 0,00049` | `-0,00978` | `[-0,01009, -0,00948]` | `-0,00979 ± 0,00026` | `0/10` | `-0,00982` | `0` |
| `WHAT+guard` | `pi_deploy` | `0,96922 ± 0,00052` | `-0,01797` | `[-0,01847, -0,01747]` | `-0,01797 ± 0,00040` | `0/10` | `-0,01802` | `0` |
| `q-replay-gd4 (raw)` | `raw` | `0,93174 ± 0,01327` | `-0,05534` | `[-0,05561, -0,05508]` | `-0,05545 ± 0,01322` | `0/10` | `-0,05782` | `493.594` |

### L.3 Độ nhạy theo `effect scale` (Bảng C), `PolicyService` và giới hạn

- **Độ nhạy theo scale (cách (ii) giữ cố định chính sách từ `scale = 1`, `pfa-main`):** `threshold` đạt `0,95381 ± 0,00173` (`scale 0`), `0,95665 ± 0,00140` (`scale 0,5`), `0,95882 ± 0,00126` (`scale 1`), `0,96175 ± 0,00120` (`scale 2`) so với `NONE+guard` `0,95876 ± 0,00156`. Việc `threshold` thắng ở `scale = 2` (`+0,00299 ± 0,00047`) và thua ở `scale = 0 / 0,5` là **độ nhạy theo giả định simulator, không phải kết luận chọn chính sách**. Chi tiết cả cách (ii) và cách (i) huấn luyện lại từng scale được ghi tại `docs/reports/Bao-cao-phien-RL1-GD5-2026-11-26.md`.
- **`PolicyService` (PR #68, commit `3b66795`):** mặc định `NONE+guard` (nhánh `reference` luôn trả mức `0`, không fallback heuristic), nhánh thí nghiệm `threshold` tắt mặc định và gắn nhãn `"chưa đạt cổng R5.5"`, guard áp cho mọi chính sách, chỉ quyết định gợi ý chủ động khi nộp sai (yêu cầu người học tự bấm bỏ qua chính sách, không bị chặn), log quyết định JSONL R5.10 tách riêng (bắt buộc `timestamp_utc`, không sửa DB KtoxzJudge).
- **Giới hạn bắt buộc:**
  1. `oracle-diagnostic` là tham lam 1 bước (`0,95876` ở `scale ≤ 1`, tụt xuống `0,94949` ở `scale = 2`), **không phải cận trên objective theo episode** và không dùng để kết luận dư địa.
  2. Kết quả âm mang nghĩa *"gợi ý không bù chi phí `0,1·mức` trong cấu trúc simulator hiện tại, không mô hình hóa hiệu ứng học lâu dài trực tiếp từ gợi ý"* (`profile["ability"]` cố định, `hint_logit` chỉ áp 1 bước Poisson với `ac_logit` giả định trong `configs/rl1/pfa-sim-gd5.yaml`, `ρ = b_w = 0`, A3 loại quan sát có gợi ý; kênh gián tiếp qua cứu dropout → `s + 1` với `s_0 = 25,71` từ mục I.4.b / J.2 và `γ = 0,6166` trong `src/gx/rl1/env.py:149` chỉ cộng `≈ 0,02 logit` ở `pfa-main`).
  3. Toàn bộ `q-ext-const`, `q-ext-decay`, `q-gd4-reward` (`10/10` seed) **chưa thỏa tiêu chí dừng trong 10 pass** (`budget_exhausted`; không dùng "hội tụ").
  4. GĐ4 dùng `discount = 0,95`; phát hiện lệch reward R5.9 (`audit_r59.py`) chỉ là giả thuyết (*hypothesis*), chưa gán nguyên nhân.
  5. `pfa-main` suy persona từ chính lịch sử mà estimator nhận nên không suy ra cá nhân hóa cho người học mới; `pfa-prior` là ca người học mới nhưng chạm trần `AC = 98,7%`.
  6. Chênh lệch `+0,02245` (`pfa-main`) và `+0,04951` (`pfa-prior`) trên `q-replay-gd4` là kết quả áp guard lúc đánh giá trên bảng Q huấn luyện không guard.
  7. `d̄_ref` bản chính lấy trung bình 10 seed (`3,5445` / `2,8174`), còn SMOKE chạy 1 seed (`3,563` / `2,8423`).
  8. Nit giữ nguyên để bảo toàn tái lập CRN của `977af0f8`: `crn_choice_index` hiện dùng `Generator.integers` (ưu tiên `floor(u·n)` ở lần sau).




