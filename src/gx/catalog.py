"""Rebuildable run index: one row/run, parent config diff and numeric metric delta."""

import csv
import io
import json

from gx.ports import ConcurrentUpdate, Hub, Json, Metrics, Publication, TrackingStore

COLUMNS = [
    "run_id",
    "module",
    "name",
    "parent_run",
    "diff_vs_parent",
    "metric_delta",
    "config",
    "metrics",
    "status",
    "hf_url",
    "created_at",
    "git_commit",
]
JSON_COLUMNS = {"diff_vs_parent", "metric_delta", "config", "metrics"}


def records_csv(records: dict[str, Json]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS)
    writer.writeheader()
    for key in sorted(records):
        value = records[key]
        writer.writerow(
            {
                name: json.dumps(value.get(name, {}), sort_keys=True, ensure_ascii=False)
                if name in JSON_COLUMNS
                else value.get(name, "")
                for name in COLUMNS
            }
        )
    return stream.getvalue()


def parse_csv(value: str) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for row in csv.DictReader(io.StringIO(value)):
        record: Json = dict(row)
        for key in JSON_COLUMNS:
            record[key] = json.loads(row[key])
        if record["run_id"] in result:
            raise ValueError("Duplicate run ID in HF tracking.csv")
        result[str(record["run_id"])] = record
    return result


def config_diff(before: Json, after: Json) -> Json:
    result: Json = {}
    for key in sorted(before.keys() | after.keys()):
        left, right = before.get(key), after.get(key)
        if isinstance(left, dict) and isinstance(right, dict):
            for child, change in config_diff(left, right).items():
                result[f"{key}.{child}"] = change
        elif left != right or (key in before) != (key in after):
            result[key] = {"before": left, "after": right}
    return result


def make_record(
    meta: Json, metrics: Metrics, status: str, parent: Json | None = None, hf_url: str = ""
) -> Json:
    parent_metrics = parent["metrics"] if parent else {}
    return {
        "run_id": meta["mlflow_run_id"],
        "module": meta["config"]["module"],
        "name": meta["config"]["name"],
        "parent_run": meta["config"].get("parent_run") or "",
        "diff_vs_parent": config_diff(parent["config"] if parent else {}, meta["config"]),
        "metric_delta": {
            key: float(value) - float(parent_metrics[key])
            for key, value in metrics.items()
            if key in parent_metrics
        },
        "config": meta["config"],
        "metrics": metrics,
        "status": status,
        "hf_url": hf_url,
        "created_at": meta["created_at"],
        "git_commit": meta["commit"],
    }


class RunCatalog:
    def __init__(
        self, hub: Hub, store: TrackingStore, repo: str = "guidelet/experiment-runs"
    ) -> None:
        self.hub, self.store, self.repo = hub, store, repo

    def parent(self, run_id: str, records: dict[str, Json]) -> Json:
        if run_id in records:
            return records[run_id]
        run = self.store.get(run_id)
        meta = self.store.metadata(run_id)
        return make_record(meta, run.metrics, run.status, hf_url=run.tags.get("hf_url", ""))

    def record(self, meta: Json, metrics: Metrics, status: str, hf_url: str = "") -> Publication:
        for attempt in range(3):
            snapshot = self.hub.read_records(self.repo)
            parent_id = meta["config"].get("parent_run")
            parent = self.parent(parent_id, snapshot.records) if parent_id else None
            row = make_record(meta, metrics, status, parent, hf_url)
            existing = snapshot.records.get(str(row["run_id"]))
            if existing is not None and existing != row:
                raise ValueError("Refusing to replace an existing immutable run record")
            records = {**snapshot.records, str(row["run_id"]): row}
            try:
                return self.hub.write_records(self.repo, records, snapshot.revision)
            except ConcurrentUpdate:
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")
