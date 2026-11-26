# Tích hợp `PolicyService` (RL-1 GĐ5) với `HintGateway`

Tài liệu đặc tả giao tiếp JSON, cấu hình triển khai, giới hạn sư phạm, và log quyết định tách riêng cho mô-đun RL-1 (`src/gx/rl1/policy_service.py`, `src/gx/rl1/packaging.py`).

## 1. Phạm vi và nguyên tắc tách luồng (R5.6)

- **`PolicyService` chỉ quyết định mức gợi ý chủ động** khi hệ thống nhận sự kiện nộp bài sai (`request_origin = "proactive_on_failure"`).
- **Yêu cầu gợi ý do người học tự gửi (`request_origin = "student_requested"`) KHÔNG đi qua chính sách và KHÔNG bị chặn**: `PolicyService` bỏ qua lựa chọn chính sách (`bypassed_policy = true`, `policy_applied = false`) và trả đúng `requested_hint_level`.
- **Mặc định triển khai:** `policy.default: none_guard` (`NONE+guard`, đối chứng mặc định theo quyết định cổng R5.5 `passed = False → deploy_reference`). Nhánh `reference` **luôn trả `executed_action = 0` mà không cần ngữ cảnh đặc trưng và không bao giờ fallback sang `heuristic+guard`** (kể cả khi `HintGateway` gửi thiếu `difficulty_std`, estimator lỗi, hoặc ngữ cảnh ngoài miền).
- **Nhánh thí nghiệm `threshold`:** tắt mặc định (`experiment.threshold_enabled: false`). Khi bật, **bắt buộc** khai báo tường minh `experiment.assignment_probability` trong `(0, 1]` (không có giá trị mặc định ngầm), gán nhánh tất định ở mức người học theo `u = SHA-256(learner_id | assignment_salt) / 2^64 ∈ [0, 1)`, và gắn nhãn `"chưa đạt cổng R5.5"` trong mọi phản hồi & log.
- **LinUCB / Q-ext:** không nằm trong đường triển khai. 30 file trọng số `scale = 1,0` chỉ phục vụ phân tích offline (`load_offline_analysis_weight_file`).
- **Giới hạn sư phạm áp cho mọi nhánh (cả `reference` và `threshold_experiment`):**
  1. `hint_level <= meaningful_failures` (nộp lần đầu khi chưa sai có nghĩa thì không đẩy gợi ý chủ động);
  2. Khi `P(AC | không gợi ý) >= 0,85` thì kẹp `hint_level <= 1`;
  3. Riêng nhánh `threshold_experiment` (R5.16): khi thiếu đặc trưng / NaN / ngoài miền / lỗi estimator hoặc chính sách → fallback về `heuristic+guard` (`k = 2`) và ghi rõ `fallback_reason`. Nhánh `reference` (`NONE+guard`) luôn giữ mức `0`.
- **Chạy thuần CPU** (không cần GPU), không sửa lược đồ cơ sở dữ liệu của `KtoxzJudge`.

## 2. Cấu hình dịch vụ

```yaml
policy:
  default: none_guard
experiment:
  threshold_enabled: false          # mặc định tắt
  assignment_probability: null      # bắt buộc đặt tường minh trong (0, 1] khi threshold_enabled: true
  assignment_salt: rl1-gd5-threshold-exp-v1
expected_freeze_sha256: fa233b388a364a2197d0dd729cf8b152ccc1212a7064c6117123f4cb5a8f9d08
expected_artifact_sha256: c00b7cfa1a60fb2387bb2e0be3a3ec910a4a22cecdcda9962d8057e8e349923b
```

Artifact triển khai bản `rl1-gd5-v1` (repo HF private):
- Repo & revision: `guidelet/rl1-gd5-policy-v1` @ `1cad507201e35f0b917bcd54bf66b5b24cb3485a` (`https://huggingface.co/guidelet/rl1-gd5-policy-v1/tree/1cad507201e35f0b917bcd54bf66b5b24cb3485a`)
- `artifact_sha256`: `c00b7cfa1a60fb2387bb2e0be3a3ec910a4a22cecdcda9962d8057e8e349923b`
- `val_selection_freeze_sha256`: `fa233b388a364a2197d0dd729cf8b152ccc1212a7064c6117123f4cb5a8f9d08`

Khi khởi tạo (`PolicyService.from_artifact_dir`), dịch vụ xác minh SHA-256 của `deployment_artifact.json`, `val_selection_freeze.json`, `manifest.json` và đối khớp tham số `threshold` với `val_selection_freeze.json`. Sai hash → từ chối nạp (`ValueError`).

## 3. Giao ước JSON `HintGateway ↔ PolicyService`

### Request (JSON)
```json
{
  "learner_id": "u_12345",
  "problem_id": "p_0042",
  "request_origin": "proactive_on_failure",
  "requested_hint_level": null,
  "difficulty_std": 0.42,
  "meaningful_failures": 3,
  "episode_solved_count": 2,
  "problem_index": 2,
  "problems_per_episode": 6,
  "cross_successes": 5,
  "cross_failures": 4,
  "prior_observations": []
}
```

### Response (JSON)
```json
{
  "policy_applied": true,
  "bypassed_policy": false,
  "bypass_reason": null,
  "executed_action": 1,
  "proposed_action": 1,
  "action_scores": null,
  "action_probabilities": [0.0, 1.0, 0.0, 0.0, 0.0],
  "propensity": 0.2,
  "arm": "threshold_experiment",
  "gate_label": "chưa đạt cổng R5.5",
  "policy_name": "threshold",
  "policy_version": "rl1-gd5-v1",
  "artifact_sha256": "<64-hex>",
  "assignment_probability": 0.2,
  "assignment_salt": "rl1-gd5-threshold-exp-v1",
  "assignment_u": 0.137421,
  "fallback_reason": null,
  "pedagogical_clamped": false,
  "eligible_actions": [0, 1, 2, 3]
}
```

## 4. Log quyết định tách riêng & Propensity (R5.10)

- Ghi nối tiếp (append-only) ra tệp JSONL độc lập (`JsonlDecisionLogSink`, ví dụ `rl1_policy_decisions.jsonl`), **không thay đổi schema DB KtoxzJudge**.
- **Bắt buộc dấu thời gian (`timestamp_utc`):** khi bật `decision_log`, bắt buộc tiêm `clock` (cổng `gx.ports.Clock`, ví dụ `SystemClock` tại composition root) hoặc truyền `request.timestamp_utc` không rỗng; thiếu cả hai sẽ raise `ValueError` (không ghi `timestamp_utc = null`).
- Mỗi bản ghi lưu đủ: `timestamp_utc`, `action_scores`, `action_probabilities`, `proposed_action`, `executed_action`, `propensity`, `arm`, `gate_label`, `policy_version`, `artifact_sha256`, `assignment_probability`, `assignment_salt`, `assignment_u`, `fallback_reason`, `pedagogical_clamped`.
- **Định nghĩa Propensity:**
  `propensity = P(arm) × P(executed_action | arm, x)`
  trong đó khi guard kẹp hành động, `P(executed_action = a | arm, x)` bằng tổng xác suất của mọi `proposed_action` ánh xạ về `a`.
  - Khi tắt thí nghiệm: `P(arm = reference) = 1` → `propensity = 1,0`.
  - Khi bật thí nghiệm với xác suất `p ∈ (0, 1]`: nhánh `reference` có `propensity = 1 − p`; nhánh `threshold_experiment` có `propensity = p` (cả hai chính sách đều tất định nên `P(executed_action | arm, x) = 1`).
- **Quy tắc lọc bắt buộc khi phân tích ngoại tuyến (A/B & OPE):**
  - **Tách các dòng fallback:** mọi bản ghi nhánh `threshold_experiment` có `fallback_reason != null` phản ánh hành động của **`heuristic+guard`**, KHÔNG phải `threshold`; phải tách riêng khỏi tập phân tích `threshold`.
  - **Loại dòng `student_requested`:** mọi bản ghi `request_origin = "student_requested"` (`policy_applied = false`, `bypassed_policy = true`) ghi `propensity = 1,0` chỉ với nghĩa *"không do chính sách quyết định"* và **phải loại khỏi phân tích off-policy (OPE)**.
- **Lưu ý về đánh giá ngoại tuyến (OPE) — Sachdeva, Su & Joachims (2020):**
  Log thu từ chính sách tất định (khi `threshold_enabled = false`, hoặc khi hai nhánh cùng chọn một hành động cho một ngữ cảnh) bị thiếu độ phủ hỗ trợ (*deficient support*, xác suất chọn các hành động khác bằng 0), nên **không đủ điều kiện để ước lượng OPE không chệch** theo IPS/DR trên dữ liệu log đó mà không có khám phá ngẫu nhiên.
