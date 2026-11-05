# RL-1 simulator — chờ review/merge và snapshot thật

PR: https://github.com/hauuto/guidelet-experiments/pull/3 (base experiment-framework #2).
Nhánh tạo từ framework và đã đồng bộ deploy SSH (#1).

Đã làm: Policy Protocol và bốn Strategy độc lập, Registry từ YAML/entry point;
RL1Run work hook trong Template Method; mọi src có type hints, mypy strict trong CI;
objective=AC_rate−lambda×mean_hint, mặc định .1, sensitivity [0,.05,.1,.2] trên paired seed;
giữ schema/split/model/Gymnasium và 49 trường hợp test trước refactor. Có docs architecture/design audit.

Rà design pattern: không SDK MLflow/HF ngoài adapters; policy không biết tracking/storage;
fake cùng Protocol thay monkeypatch; thêm strategy bằng registration không sửa factory cũ.
Đã tự sửa type boundary Gymnasium bằng generic/cast có kiểm runtime, không ignore_errors src.

Bằng chứng model: local MLflow run_id `ee11852a7b534872ad2f4bb88736efe5`, source `9cf27fddd64bee93363c10315fa0d2efa7302bac`,
dirty=false, tracking/hub publish=false. 3 seed, 18 personas, 703 train rows; val AUC .735232,
log-likelihood −.601344. Objective lambda=.1 mean±SD: NONE .969136±.019275,
heuristic .960497±.010132, random .780596±.015831, WHAT .590741±.009259.
Lambda=0 ưu tiên WHAT; lambda=.05/.1/.2 ưu tiên NONE trong dữ liệu giả này. Bảng đầy đủ REPORT.md,
docs/results/rl1_objective_sensitivity.csv; không coi giả định hint là kết quả nhân quả CodeNet.

Chuẩn bị: Python 3.12, pandas-stubs, Gymnasium/scipy/sklearn và lockfile; không train model lớn/RL policy.
Bootstrap A6000 đã health OK qua SSH, không còn self-hosted runner, secrets SSH đã được Hậu cấp.

Validation cuối: 58 test pass in 6.04s (49 cũ + 9 mới), strict mypy success 31 files,
ruff pass, lock check 114 packages. CI cpu đã PASS 53s (run 41915593687).
Chưa xác minh: production run/HF catalog/backup
chờ MERGE đúng thứ tự; snapshot SHA còn chờ uploader VPS. Không tự merge.
