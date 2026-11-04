# Framework — chờ review/merge và nghiệm thu HF thật

PR: https://github.com/hauuto/guidelet-experiments/pull/2 (base deploy-a6000 #1).

Ports Tracking/Hub/Storage/Runtime và MLflow/HF/LocalStorage adapters; run lifecycle Template
Method final, append-only artifacts. Catalog private guidelet/experiment-runs/tracking.csv,
mỗi run một dòng: parent_run, diff_vs_parent, metric_delta cùng config/metrics/status/lineage.
CAS chống mất cập nhật; conflict đọc/merge lại; pending marker + gx-report để recovery.
gx-report union MLflow/HF, rebuild đồ thị parent, xuất XLSX/CSV không overwrite/formula injection.
docs/ARCHITECTURE.md và conventions giải thích dependency/giới hạn transaction.

Rà design pattern: core không import SDK MLflow/HF; adapters implement structural Protocol;
fake cùng interface, không monkeypatch; Template Method không lặp lifecycle trong executor.
Strict mypy toàn src và fake contracts, không ignore_errors/exclude src.

Validation sau tích hợp SSH deploy: 34 tests passed in 3.54s, strict mypy success 22 files
(20 src + 2 fake/contract), ruff pass. Giữ 27 trường hợp cũ, thêm 7 test catalog/CAS/parent/
XLSX/template failure/public-repo guard/aborted-run recovery. Không tuyên bố mock là HF thật.

Chuẩn bị: Python 3.12/uv.lock, xlsxwriter 3.3.1; MLflow A6000 bootstrap qua SSH đã health OK,
linger=yes, environment main-only, deploy key riêng. Không còn Actions self-hosted runner.

Chưa làm: HF catalog/smoke/backup thật và timer trên deployed framework cần MERGE #1 rồi #2
được Hậu cho phép; chưa có HF revision/run A6000 tương ứng. Không tự merge.
