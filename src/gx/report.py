"""Regenerate tracking.csv and a spreadsheet from MLflow and HF, by run ID."""

import argparse
import json
from pathlib import Path

from gx.catalog import make_record, records_csv
from gx.ports import Hub, Json, MetadataUnavailable, SpreadsheetExporter, TrackingStore


def rebuild(
    store: TrackingStore, hub: Hub, repo: str = "guidelet/experiment-runs"
) -> dict[str, Json]:
    rows = dict(hub.read_records(repo).records)
    live = {run.run_id: run for run in store.list_runs()}
    visiting: set[str] = set()
    done: set[str] = set()

    def resolve(run_id: str) -> Json:
        if run_id in done or run_id not in live:
            if run_id not in rows:
                raise ValueError(f"Missing parent run {run_id} in MLflow and HF")
            return rows[run_id]
        if run_id in visiting:
            raise ValueError("Cycle in parent_run lineage")
        visiting.add(run_id)
        run = live[run_id]
        try:
            meta = store.metadata(run_id)
        except MetadataUnavailable:
            # Keep every prepared/aborted run visible without inventing absent lineage.
            rows[run_id] = {
                "run_id": run_id,
                "module": run.tags.get("module", "unavailable"),
                "name": "unavailable",
                "parent_run": "",
                "diff_vs_parent": {},
                "metric_delta": {},
                "config": {"metadata_unavailable": True},
                "metrics": run.metrics,
                "status": run.status,
                "hf_url": run.tags.get("hf_url", ""),
                "created_at": "",
                "git_commit": "",
            }
            visiting.remove(run_id)
            done.add(run_id)
            return rows[run_id]
        parent_id = meta["config"].get("parent_run")
        parent = resolve(parent_id) if parent_id else None
        rows[run_id] = make_record(
            meta, run.metrics, run.status, parent, run.tags.get("hf_url", "")
        )
        visiting.remove(run_id)
        done.add(run_id)
        return rows[run_id]

    for run_id in sorted(live):
        resolve(run_id)
    return rows


def export(
    rows: dict[str, Json],
    output: Path,
    spreadsheet: SpreadsheetExporter | None = None,
) -> None:
    if spreadsheet is None:
        from gx.composition import default_spreadsheet_exporter

        spreadsheet = default_spreadsheet_exporter()
    if output.suffix != ".xlsx":
        raise ValueError("Output must end in .xlsx")
    csv_path = output.with_suffix(".csv")
    if output.exists() or csv_path.exists():
        raise FileExistsError("Report output exists; choose a new path")
    spreadsheet(rows, output)
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(records_csv(rows))


def main() -> None:
    from gx.composition import default_hub, default_spreadsheet_exporter, default_store

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--sync", action="store_true", help="Repair HF derived tracking.csv with CAS"
    )
    args = parser.parse_args()
    hub, store = default_hub(), default_store()
    rows = rebuild(store, hub)
    export(rows, Path(args.output), spreadsheet=default_spreadsheet_exporter())
    if args.sync:
        snapshot = hub.read_records("guidelet/experiment-runs")
        # Refuse to erase a concurrent writer's new run. Rebuild once from this read.
        rows = rebuild(store, hub)
        snapshot = hub.read_records("guidelet/experiment-runs")
        merged = {**snapshot.records, **rows}
        result = hub.write_records("guidelet/experiment-runs", merged, snapshot.revision)
        print(f"tracking_revision={result.revision}\ntracking_url={result.url}")
    print(json.dumps({"rows": len(rows), "xlsx": args.output}))
