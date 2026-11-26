# Báo cáo phiên RL-1 Giai đoạn 5 (GĐ5 — 26/11/2026)

> **Kết luận chính (dựa trên 3 nguồn bất định R5.15 & SD giữa 10 seed):**
> **Không có bằng chứng trong simulator rằng bất kỳ chính sách học nào vượt đối chứng `NONE+guard` dưới hàm mục tiêu `AC − 0,1·mean_hint`** (`pfa-main scale = 1,0`: ứng viên `threshold` đạt `ΔJ = +0,00006 ± 0,00038` giữa 10 seed, `5/10` seed dương `< 8/10`, `LOSO min = −0,00002`, CI95 persona `[-0,00025, +0,00037]`; đổi dấu theo `effect scale`: `-0,00495` ở scale `0`, `-0,00211` ở scale `0,5`, `+0,00299` ở scale `2`). **Cổng triển khai R5.5: `passed = False → deploy_reference = NONE+guard`.** Toàn bộ kết quả đánh giá trong simulator với tác động gợi ý giả định (giới hạn 2 mục L.3, `ac_logit` trong `configs/rl1/pfa-sim-gd5.yaml`); **chưa kiểm trên sinh viên thật**.

---

## 1. Lineage, tài nguyên và artifact

| Hạng mục | Giá trị xác minh |
|---|---|
| **MLflow `run_id` (run chính GĐ5)** | `977af0f8fdfb45c7b8dde7c8913215c5` (`20261125_pfa-sim-gd5_a7cd75`, trạng thái `FINISHED`) |
| **Commit chạy thực nghiệm** | `d02aa656b33ebe13cf973170bca35103eb23a07e` (PR #66, sạch `dirty=false`) |
| **Commit merge PR #68 (`PolicyService`)** | `3b66795ce37fbd12cca7bf9b07b2ea2ee4f328cf` (đã đồng bộ `~/gx/repo` trên A6000) |
| **Dataset snapshot** | `guidelet/rl1-snapshot-v1` @ `1d0ac361ed52887ed863234c00b390dc7a4dcd13` (`train = 1.187.326` dòng / `23.098` user; `val = 150.402` / `2.860` user tách `RL-train 1.430` + `RL-val 1.430`; `test = 146.306` / `2.888` user) |
| **HF Catalog (`tracking.csv`)** | revision `9152cecfbb58e40adac679c7b99e16c2a3f6b811` — https://huggingface.co/datasets/guidelet/experiment-runs/blob/9152cecfbb58e40adac679c7b99e16c2a3f6b811/tracking.csv |
| **HF Policy Artifact (private)** | `guidelet/rl1-gd5-policy-v1` @ `1cad507201e35f0b917bcd54bf66b5b24cb3485a` — https://huggingface.co/guidelet/rl1-gd5-policy-v1/tree/1cad507201e35f0b917bcd54bf66b5b24cb3485a |
| **`artifact_sha256`** | `c00b7cfa1a60fb2387bb2e0be3a3ec910a4a22cecdcda9962d8057e8e349923b` |
| **`val_selection_freeze.json` sha256** | `fa233b388a364a2197d0dd729cf8b152ccc1212a7064c6117123f4cb5a8f9d08` |
| **`bin_spec_sha256` (144 trạng thái)** | `72f12fd3051ab4e864d9e33e842aef5f4775ed58012fd2c7abfdfa1b7d54fc9f` |
| **Thời gian & máy A6000** | Run chính `2026-11-25 17:47:16 +07 → 2026-11-26 03:02:19 +07` (`9h 15m 03s`), CPU-only, `CPUQuota=1600%`, không đặt `*_NUM_THREADS`, không chạy khung `06:00–12:00` VN. Smoke tải HF (`12:14:44 +07`) và đánh giá bổ sung chỉ-đọc `q-replay-gd4 (raw)` (`12:18:15 +07`) đều chạy sau `12:00` VN. |

---

## 2. Cổng tái lập Phase 0 và đóng băng Phase 1 (trước khi mở `RL-test`)

### 2.1 Ba cổng tái lập chế độ cũ (`reproducibility_gates`, fail-fast)

| Cổng | Đối chiếu | Ngưỡng | Kết quả | Max `\|diff\|` |
|---|---|---:|---|---:|
| (a) `pfa_model` (`pfa-global`) | `efd5c5ca419449e697dfe1c185591304` | `1e-4` | **PASS** | `0,0` (cả 5 hệ số) |
| (c) `pfa_main_sim` (4 chính sách cố định, scale 1, λ 0,1) | `62865d25f9cf405ebc4b2d9a2ed9f2e5` | `1e-5` | **PASS** | `4,17e-6` (`NONE`) |
| (e) `pfa_prior_sim` (4 chính sách cố định, scale 1, λ 0,1) | `a0b8ce768e964d369c01a7aa34294914` | `1e-5` | **PASS** | `2,92e-6` (`NONE`) |

### 2.2 Đóng băng Phase 1 trên `RL-train` / `RL-val` (`val_selection_freeze.json`)

- **Ứng viên học được chọn trên `RL-val` (`pfa-main scale = 1,0`):** **`threshold`** (`p_ac_threshold = 0,5`, `min_failures_to_hint = 3`, `max_hint_level = 4`; val `0,95730 ± 0,00200`).
- **Đối chứng cố định có guard được chọn trên `RL-val`:** **`NONE+guard`** (val `0,95711 ± 0,00234`).
- **Ngưỡng đóng băng ĐK (2) (`val_seed_delta_sd_by_scale`, cách (ii) trên `RL-val`):** `scale 0 → 0,00037`; `scale 0,5 → 0,00067`; `scale 1 → 0,00050`; `scale 2 → 0,00055`.
- **Kiểm chứng xếp hạng reward R1 (`validate_r1_ranking_alignment`):** `aligned = true` trên cả `pfa-main` (`d̄_ref = 3,54450`) và `pfa-prior` (`d̄_ref = 2,81743`) — thứ hạng 8 chính sách theo R1 khớp tuyệt đối thứ hạng theo objective.
- **Ablation đặc trưng R5.3a trên `RL-val` (`linucb`):** `online-diff-only` (`0,95392 ± 0,00419`) > `online-ability-only` (`0,95354 ± 0,00474`) > `online-no-ability-no-diff` (`0,95263 ± 0,00535`).
- **Lưới `alpha_ucb` LinUCB trên `RL-val`:** `alpha = 0,05` tốt nhất trên cả `pfa-main` (`0,95370 ± 0,00395`) và `pfa-prior` (`0,98287 ± 0,00505`).

---

## 3. Cổng triển khai R5.5 và 3 nguồn bất định R5.15 (`RL-test`, mở đúng 1 lần)

- **Quyết định cổng R5.5:** **`passed = False → deploy_reference = NONE+guard`**.

| Điều kiện R5.5 | Ngưỡng chốt trước (đóng băng) | Giá trị trên `RL-test` | Kết quả |
|---|---|---|---|
| (1) CI95 cận dưới ΔJ > 0 tại `pfa-main scale = 1` | `CI95_low > 0` (`bootstrap_seed = 20263143`) | `CI95_low = −0,00025` (`[-0,00025, +0,00037]`) | **FAIL** |
| (2) Không thua > `1 × SD_val` ở scale khác (cách (ii)) | `scale 0 ≥ −0,00037`; `scale 0,5 ≥ −0,00067`; `scale 2 ≥ −0,00055` | `scale 0: −0,00495` (FAIL); `scale 0,5: −0,00211` (FAIL); `scale 2: +0,00299` (PASS) | **FAIL** |
| (3) Tuân thủ giới hạn sư phạm | `0` vi phạm | `0` vi phạm | **PASS** |
| (4) Không phụ thuộc 1 seed ngoại lai | `≥ 8/10` seed dương và `LOSO min > 0` | `5/10` seed dương; `LOSO min = −0,00002` | **FAIL** |

**Tóm tắt 3 nguồn bất định R5.15 (`threshold` vs `NONE+guard`, `pfa-main`):**
1. **Bất định lấy mẫu giữa persona (`N = 2.888`, 5.000× paired cluster bootstrap, `bootstrap_seed = 20263143`, `scale = 1`):** `point ΔJ = +0,00006`, CI95 `[-0,00025, +0,00037]`, SE `0,00016`, `ΔAC = +0,00408` (`[+0,00366, +0,00451]`), `Δmean_hint = +0,04024` (`[+0,03755, +0,04313]`). *CI bootstrap 95% chỉ phản ánh bất định lấy mẫu giữa persona trong simulator; KHÔNG diễn giải là độ ổn định qua seed huấn luyện hay hiệu quả trên sinh viên thật.*
2. **Bất định giữa 10 seed (`[11..110]`, `scale = 1`):** `mean ΔJ ± seed SD = +0,00006 ± 0,00038`, `5/10` seed dương, `LOSO min = −0,00002`.
3. **Độ nhạy theo giả định `effect scale` (cách (ii)):** đổi dấu qua scale (`delta_sign_changes_across_scales = true`: `−0,00495 ± 0,00028` tại `0`, `−0,00211 ± 0,00038` tại `0,5`, `+0,00006 ± 0,00038` tại `1`, `+0,00299 ± 0,00047` tại `2`).

---

## 4. Bảng kết quả chính (`RL-test`, `scale = 1,0`, 10 seed, `bootstrap_seed = 20263143`)

> Mọi hàng so sánh ghép cặp CRN với đối chứng `NONE+guard` bằng cùng `bootstrap_seed = 20263143` (5.000× cluster bootstrap theo persona). `NONE (raw)` trùng khớp tuyệt đối với `NONE+guard` trên cả 10 seed (`pfa-main`: `0,95876 ± 0,00156`; `pfa-prior`: `0,98719 ± 0,00044`).

### Bảng A — Kịch bản chính `pfa-main` (6 đề/episode; `NONE+guard = 0,95876 ± 0,00156`, `AC = 0,95876`, `mean_hint = 0`)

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

*Tham chiếu thô khác trên `pfa-main` (`scale = 1,0`): `linucb (raw)` `0,75358 ± 0,10100` (`419.040` vi phạm); `q-ext-const (raw)` `0,95231 ± 0,00111` (`1.673` vi phạm); `q-ext-decay (raw)` `0,95335 ± 0,00175` (`1.230` vi phạm); `oracle-diagnostic` `0,95876 ± 0,00156` (tham lam 1 bước, `mean_hint = 0`, KHÔNG phải cận trên).*

### Bảng B — Kịch bản người học mới `pfa-prior` (20 đề/episode, chạm trần `AC = 98,72%`; `NONE+guard = 0,98719 ± 0,00044`)

> **Lưu ý về lựa chọn `threshold` trên `pfa-prior` và phạm vi cổng R5.5:** `threshold` ở `pfa-prior` được chọn riêng trên `RL-val` của `pfa-prior` với tham số **`p_ac_threshold = 0,5`, `min_failures_to_hint = 3`, `max_hint_level = 1`** (khác `pfa-main` có `max_hint_level = 4`). Tệp đóng băng `val_selection_freeze.json` (`sha256 = fa233b388a364a2197d0dd729cf8b152ccc1212a7064c6117123f4cb5a8f9d08`) **KHÔNG** chứa lựa chọn `threshold` của `pfa-prior` (chỉ khóa ứng viên trên kịch bản chính `pfa-main` và lưu `d_bar_ref_by_scenario["pfa-prior"] = 2,81743`). **Cổng triển khai R5.5 chỉ định nghĩa và đánh giá trên `pfa-main`**; `pfa-prior` chỉ là kịch bản phụ cho người học mới.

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

*Tham chiếu thô khác trên `pfa-prior` (`scale = 1,0`): `linucb (raw)` `0,83598 ± 0,15326` (`743.056` vi phạm); `q-ext-const (raw)` `0,97728 ± 0,00234` (`7.387` vi phạm); `q-ext-decay (raw)` `0,97772 ± 0,00140` (`6.913` vi phạm); `oracle-diagnostic` `0,98719 ± 0,00044`.*

---

## 5. Bảng C — Độ nhạy theo `effect scale` (`[0; 0,5; 1; 2]`, 10 seed)

> **Lưu ý đọc bảng C:** Trên `pfa-main`, `threshold` thắng `NONE+guard` ở `scale = 2` (`+0,00299 ± 0,00047`, `10/10` seed dương), nhưng thua ở `scale = 0` (`-0,00495 ± 0,00028`) và `scale = 0,5` (`-0,00211 ± 0,00038`). **Đây là độ nhạy theo giả định độ lớn tác động gợi ý của simulator (giới hạn 2 mục L.3, `ac_logit` trong `configs/rl1/pfa-sim-gd5.yaml`), KHÔNG phải kết luận chọn chính sách.**

### C.1 Cách (ii) — Giữ cố định chính sách đã huấn luyện/chọn ở `scale = 1,0` (dùng cho cổng R5.5)

**`pfa-main` (`mean Obj ± seed SD`):**

| Scale | `NONE+guard` | `threshold` | `heuristic+guard` | `q-replay-gd4` | `linucb` | `q-ext-decay` | `q-ext-const` | `oracle-diagnostic` (1-step) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0,0` | `0,95876 ± 0,00156` | `0,95381 ± 0,00173` | `0,95140 ± 0,00171` | `0,95470 ± 0,00202` | `0,95213 ± 0,00417` | `0,95033 ± 0,00191` | `0,94877 ± 0,00183` | `0,95876 ± 0,00156` |
| `0,5` | `0,95876 ± 0,00156` | `0,95665 ± 0,00140` | `0,95398 ± 0,00141` | `0,95584 ± 0,00191` | `0,95383 ± 0,00343` | `0,95231 ± 0,00178` | `0,95094 ± 0,00146` | `0,95876 ± 0,00156` |
| `1,0` | `0,95876 ± 0,00156` | `0,95882 ± 0,00126` | `0,95595 ± 0,00131` | `0,95676 ± 0,00176` | `0,95508 ± 0,00309` | `0,95371 ± 0,00180` | `0,95274 ± 0,00118` | `0,95876 ± 0,00156` |
| `2,0` | `0,95876 ± 0,00156` | `0,96175 ± 0,00120` | `0,95890 ± 0,00122` | `0,95821 ± 0,00161` | `0,95683 ± 0,00243` | `0,95591 ± 0,00193` | `0,95536 ± 0,00121` | `0,94949 ± 0,00114` |

**`pfa-prior` (`mean Obj ± seed SD`, chạm trần `AC = 98,72%`):**

| Scale | `NONE+guard` | `threshold` | `heuristic+guard` | `q-replay-gd4` | `linucb` | `q-ext-decay` | `q-ext-const` | `oracle-diagnostic` (1-step) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0,0` | `0,98719 ± 0,00044` | `0,98452 ± 0,00049` | `0,97773 ± 0,00058` | `0,97885 ± 0,00105` | `0,98003 ± 0,00568` | `0,97453 ± 0,00157` | `0,97465 ± 0,00279` | `0,98719 ± 0,00044` |
| `0,5` | `0,98719 ± 0,00044` | `0,98505 ± 0,00049` | `0,98003 ± 0,00058` | `0,98011 ± 0,00095` | `0,98104 ± 0,00519` | `0,97661 ± 0,00137` | `0,97655 ± 0,00240` | `0,98719 ± 0,00044` |
| `1,0` | `0,98719 ± 0,00044` | `0,98558 ± 0,00047` | `0,98182 ± 0,00054` | `0,98125 ± 0,00088` | `0,98190 ± 0,00478` | `0,97836 ± 0,00128` | `0,97803 ± 0,00219` | `0,98719 ± 0,00044` |
| `2,0` | `0,98719 ± 0,00044` | `0,98646 ± 0,00048` | `0,98424 ± 0,00036` | `0,98311 ± 0,00064` | `0,98314 ± 0,00415` | `0,98073 ± 0,00126` | `0,98033 ± 0,00182` | `0,97845 ± 0,00045` |

### C.2 Cách (i) — Huấn luyện lại riêng từng scale (chỉ để đối chiếu phương pháp với GĐ4, KHÔNG dùng cho cổng R5.5)

| Kịch bản | Scale | `linucb` | `q-replay-gd4` | `q-ext-decay` | `q-ext-const` |
|---|---:|---:|---:|---:|---:|
| `pfa-main` | `0,0` | `0,95757 ± 0,00206` | `0,95567 ± 0,00179` | `0,95064 ± 0,00199` | `0,94905 ± 0,00236` |
| `pfa-main` | `0,5` | `0,95622 ± 0,00346` | `0,95598 ± 0,00147` | `0,95146 ± 0,00195` | `0,95125 ± 0,00109` |
| `pfa-main` | `2,0` | `0,95632 ± 0,00357` | `0,95817 ± 0,00141` | `0,95626 ± 0,00204` | `0,95579 ± 0,00226` |
| `pfa-prior` | `0,0` | `0,98660 ± 0,00086` | `0,98046 ± 0,00069` | `0,97592 ± 0,00234` | `0,97525 ± 0,00170` |
| `pfa-prior` | `0,5` | `0,98646 ± 0,00071` | `0,98098 ± 0,00127` | `0,97705 ± 0,00138` | `0,97655 ± 0,00186` |
| `pfa-prior` | `2,0` | `0,97939 ± 0,00302` | `0,98250 ± 0,00062` | `0,98076 ± 0,00074` | `0,98117 ± 0,00130` |

---

## 6. Kết quả audit R5.9 (chỉ-đọc từ artifact GĐ4 `eebaef0e`, không huấn luyện)

Đầu ra trực tiếp từ `audit_r59.py` trên `pfa_sim.json` của GĐ4 (`q-base`, `discount γ = 0,95`, `λ = 0,1`):

| Kịch bản | Scale | Steps/pass | `d̄` (bước/đề) | `λ_eff` (không chiết khấu) | `V_rem(đề 1)` | Thưởng rút ngắn 1 bước (đề 1) | Thưởng rút ngắn 1 bước (giữa ep) | GĐ4 test `q-base` mean hint | GĐ4 test `q-base` obj |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pfa-main` (`P = 6`) | `0,0` | `60.742` | `3,540` | `0,354` | `3,00` | `0,200` | `0,126` | `0,1425` | `0,94432` |
| `pfa-main` (`P = 6`) | `0,5` | `59.488` | `3,467` | `0,347` | `3,03` | `0,201` | `0,127` | `0,2855` | `0,93186` |
| `pfa-main` (`P = 6`) | `1,0` | `58.242` | `3,394` | `0,339` | `3,06` | `0,203` | `0,127` | `0,2401` | `0,93830` |
| `pfa-main` (`P = 6`) | `2,0` | `56.012` | `3,264` | `0,326` | `3,11` | `0,206` | `0,128` | `0,3819` | `0,92761` |
| `pfa-prior` (`P = 20`) | `0,0` | `161.161` | `2,817` | `0,282` | `6,02` | `0,351` | `0,284` | `0,3088` | `0,95589` |
| `pfa-prior` (`P = 20`) | `0,5` | `156.316` | `2,733` | `0,273` | `6,18` | `0,359` | `0,288` | `0,4493` | `0,94340` |
| `pfa-prior` (`P = 20`) | `1,0` | `151.385` | `2,647` | `0,265` | `6,36` | `0,368` | `0,293` | `0,5044` | `0,93966` |
| `pfa-prior` (`P = 20`) | `2,0` | `141.529` | `2,474` | `0,247` | `6,73` | `0,386` | `0,302` | `0,7063` | `0,92220` |

*Diễn giải cẩn trọng:* Việc phạt tích lũy theo bước `λ·hint` cộng với `discount = 0,95` tạo động lực rút ngắn số bước để kéo các đề sau lại gần là **giả thuyết (hypothesis) về lệch reward R5.9, chưa gán nguyên nhân tuyệt đối** — thực tế trên `pfa-main` GĐ5 (cùng không gian 144 trạng thái), đối chứng `q-gd4-reward` (`λ·hint`, `discount = 0,95`: `0,95525 ± 0,00167`) còn cao hơn `q-ext-const` (R1, `discount = 1,0`: `0,95274 ± 0,00118`).

---

## 7. Triển khai `PolicyService` và giới hạn sư phạm (PR #68, commit `3b66795`)

- **Mặc định triển khai:** `policy.default: none_guard` (`NONE+guard` — đối chứng mặc định theo cổng R5.5). Nhánh `reference` luôn trả `executed_action = 0` không phụ thuộc đặc trưng ngữ cảnh và **không bao giờ fallback sang `heuristic+guard`** khi thiếu `difficulty_std`, NaN, lỗi estimator hay ngữ cảnh ngoài miền.
- **Nhánh thí nghiệm `threshold`:** tắt mặc định (`experiment.threshold_enabled: false`), gắn nhãn **`"chưa đạt cổng R5.5"`**. Khi bật bắt buộc khai báo tường minh `assignment_probability ∈ (0, 1]`, gán nhánh tất định ở mức người học theo `SHA-256(learner_id | salt)`.
- **Tách luồng chủ động vs người học tự bấm:** `PolicyService` **chỉ quyết định gợi ý CHỦ ĐỘNG khi người học nộp sai (`proactive_on_failure`)**. Yêu cầu gợi ý do người học tự gửi (`student_requested`) bỏ qua hoàn toàn chính sách (`bypassed_policy = true`, `policy_applied = false`) và **không bao giờ bị chặn**.
- **Giới hạn sư phạm áp cho mọi chính sách:** `hint_level <= meaningful_failures`; nếu `P(AC | không gợi ý) >= 0,85` thì kẹp `hint_level <= 1`; riêng nhánh `threshold_experiment` fallback về `heuristic+guard` khi lỗi/thiếu ngữ cảnh (ghi rõ `fallback_reason`).
- **Log quyết định R5.10 tách riêng:** ghi append-only ra tệp JSONL độc lập (không sửa schema DB KtoxzJudge), bắt buộc có `timestamp_utc` từ cổng `Clock` hoặc `request.timestamp_utc`. Khi phân tích ngoại tuyến phải tách riêng các dòng `threshold_experiment` có `fallback_reason != null` và loại các dòng `student_requested` (`propensity = 1,0` chỉ có nghĩa "không do chính sách quyết định").
- **30 file trọng số `scale = 1,0` (LinUCB / Q-ext):** chỉ phục vụ phân tích offline (`load_offline_analysis_weight_file`), tách biệt hoàn toàn với artifact triển khai HF private (`guidelet/rl1-gd5-policy-v1` @ `1cad507201e35f0b917bcd54bf66b5b24cb3485a`).

---

## 8. Giới hạn bắt buộc và ghi chú kỹ thuật

1. **`oracle-diagnostic` là tham lam 1 bước, KHÔNG phải cận trên objective theo episode:** `DiagnosticGreedyOraclePolicy` chọn $\arg\max_a [p_{\text{AC}}(\theta_{\text{true}}, x, a) - 0{,}1\cdot a]$. Do $\sigma'(z) \le 0{,}25$ và `ac_logit = [0; 0,15; 0,35; 0,60; 0,90]`, tại `scale ≤ 1` mọi mức $a \ge 1$ có $\max \Delta p_{\text{AC}} < 0{,}1\cdot a$ nên oracle 1 bước luôn chọn `0` (`0,95876`, thấp hơn `threshold = 0,95882`); tại `scale = 2`, oracle 1 bước gợi ý quá mức và tụt xuống `0,94949 < NONE+guard (0,95876) < threshold (0,96175)`. Tuyệt đối không dùng oracle để kết luận còn hay hết dư địa.
2. **Giới hạn cấu trúc của simulator về hiệu ứng gợi ý lâu dài:** Trong `src/gx/rl1/env.py`, `profile["ability"]` bất biến suốt episode, `hint_logit` chỉ có hiệu lực trong đúng 1 bước quyết định Poisson rồi mất đi (`ac_logit` giả định trong `configs/rl1/pfa-sim-gd5.yaml`), `ρ = b_w = 0`, và estimator trực tuyến loại quan sát có gợi ý (A3). Kênh gián tiếp duy nhất qua nhiều đề là cứu một đề lẽ ra dropout thành AC để tăng `s → s + 1`: với `s_0 = 25,71` (mean `s_0 = 25,711565` của 2.888 persona `test` trong `pfa-main`, nguồn mục I.4.b / J.2 của `rl1_learner_model_survey.md`) và `γ = 0,6166` trong `src/gx/rl1/env.py:149` (`γ·ln(1 + s)`), độ tăng logit khi `s_0 → s_0 + 1` là `0,6166 × ln((s_0 + 2)/(s_0 + 1)) = 0,6166 × ln(27,71/26,71) ≈ 0,02 logit` (tính theo `γ·ln((s_0 + 1)/s_0)` cũng `≈ 0,02 logit`; tỷ lệ dropout nền chỉ `4,1%`). Vì vậy kết quả âm mang nghĩa ***"gợi ý không bù chi phí `0,1·mức` trong cấu trúc simulator hiện tại, không mô hình hóa hiệu ứng học lâu dài trực tiếp từ gợi ý"*** — không loại trừ lợi ích học lâu dài trên sinh viên thật ngoài simulator.
3. **Trạng thái dừng của `q-ext-*`:** Toàn bộ `10/10` seed của `q-ext-const`, `q-ext-decay`, và `q-gd4-reward` **chưa thỏa tiêu chí dừng trong 10 pass** (`budget_exhausted`; không dùng từ "hội tụ" / "converged"). Chỉ `linucb` thỏa tiêu chí dừng `X_ref` (`5–8` pass trên `10/10` seed).
4. **Đối chứng reward GĐ4 & R5.9:** GĐ4 dùng `discount = 0,95` (GĐ5 dùng `1,0`); phân tích lệch reward R5.9 chỉ là giả thuyết (*hypothesis*), chưa gán nguyên nhân tuyệt đối.
5. **Giới hạn suy luận giữa `pfa-main` và `pfa-prior`:** Ở `pfa-main`, persona suy từ đúng lịch sử `history_terminal` mà estimator trực tuyến nhận ngay từ bước 0, nên năng lực gần như đã biết trước — **không suy ra khả năng cá nhân hóa cho người học mới**. `pfa-prior` đại diện người học mới nhưng chạm trần **`AC = 98,7%`** nên dư địa cải thiện rất thấp.
6. **Tác động guard trên `q-replay-gd4`:** Mức cải thiện `+0,02245` (`pfa-main`) và `+0,04951` (`pfa-prior`) so với `q-replay-gd4 (raw)` là kết quả **áp guard lúc đánh giá** trên các bảng Q đã huấn luyện không guard trong run `977af0f8` (không phải huấn luyện có guard).
7. **Khác biệt `d̄_ref` giữa bản chính và SMOKE:** Bản chính lấy trung bình 10 seed (`3,5445` cho `pfa-main`, `2,8174` cho `pfa-prior`); SMOKE trước đó chỉ chạy 1 seed (`seed = 11`: `3,563` và `2,8423`).
8. **Nit kỹ thuật giữ nguyên (không sửa mã để không làm lệch tái lập CRN của `977af0f8`):** `crn_choice_index` trong `src/gx/rl1/crn.py` hiện dùng `Generator.integers`; ưu tiên chuyển sang `floor(u·n)` ở lần tái thiết kế sau.

---

## 9. Dòng bổ sung cho Google Sheet — Tab 9 (sẵn sàng dán; chưa có kết nối Google Sheets trong môi trường)

| Ngày | Giai đoạn | MLflow `run_id` | Commit chạy / Commit merge PR #68 | Kịch bản chính | Kết luận cổng R5.5 | Chính sách triển khai | ΔJ `threshold` vs `NONE+guard` (`scale = 1`, `seed = 20263143`) | HF Catalog (`tracking.csv`) | HF Policy Artifact (private) | `artifact_sha256` | `val_selection_freeze.json` sha256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `2026-11-26` | `RL-1 GĐ5` | `977af0f8fdfb45c7b8dde7c8913215c5` | `d02aa65` / `3b66795` | `pfa-main` (+ `pfa-prior` trần 98,7%) | `passed = False → deploy_reference` | `NONE+guard` (mặc định); `threshold` thí nghiệm tắt (`chưa đạt cổng R5.5`) | `point +0,00006`; CI95 `[-0,00025, +0,00037]`; seed `+0,00006 ± 0,00038` (`5/10` dương, `LOSO min −0,00002`) | `guidelet/experiment-runs @ 9152cecf` | `guidelet/rl1-gd5-policy-v1 @ 1cad507201e35f0b917bcd54bf66b5b24cb3485a` | `c00b7cfa1a60fb2387bb2e0be3a3ec910a4a22cecdcda9962d8057e8e349923b` | `fa233b388a364a2197d0dd729cf8b152ccc1212a7064c6117123f4cb5a8f9d08` |
