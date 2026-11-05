"""Persist a reviewable report even if shell environment preparation fails."""

import json
import os
import sys
from pathlib import Path

from gx.baseline.report import save_report
from gx.ports import Json, TrackingStore


def record_failure(store: TrackingStore, run_id: str, runs: Path, reason: str) -> None:
    folder = runs / "baseline" / run_id
    state_path = folder / "queue-state.json"
    state: Json = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {
            "queue_run_id": run_id,
            "results": [],
            "status": "blocked",
        }
    )
    state.setdefault("error", reason)
    save_report(folder, state)
    store.tag(run_id, "baseline_report", str(folder / "REPORT_BASELINE.md"))
    store.tag(run_id, "failure", reason)
    for name in ["REPORT_BASELINE.md", "queue-state.json"]:
        store.artifact(run_id, folder / name)
    store.terminate(run_id, failed=True)


def main() -> None:
    from gx.composition import default_store

    record_failure(default_store(), sys.argv[1], Path(os.environ["GX_RUNS_DIR"]), sys.argv[2])


if __name__ == "__main__":
    main()
