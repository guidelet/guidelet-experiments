"""Source manifest validation strategies, before any HF operation."""

from pathlib import Path
from typing import Protocol

import pandas as pd

from gx.data import sha256_file
from gx.ports import Json


def declared_rows(manifest: Json, filename: str) -> int:
    candidates: list[object] = []
    for key in ["row_counts", "tables", "files"]:
        entries = manifest.get(key, {})
        if isinstance(entries, dict):
            candidates.extend(v for k, v in entries.items() if k in {filename, Path(filename).stem})
        elif isinstance(entries, list):
            candidates.extend(
                v
                for v in entries
                if isinstance(v, dict) and v.get("file", v.get("path")) == filename
            )
    for candidate in candidates:
        if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate >= 0:
            return candidate
        if isinstance(candidate, dict):
            value = candidate.get("rows", candidate.get("row_count"))
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
    raise ValueError(f"No explicit integer row count for {filename} in manifest.json")


class SnapshotManifest(Protocol):
    def verify(
        self, root: Path, manifest: Json, tables: dict[str, pd.DataFrame], events_name: str
    ) -> None: ...


class TableCountsManifest:
    def verify(
        self, root: Path, manifest: Json, tables: dict[str, pd.DataFrame], events_name: str
    ) -> None:
        for name, table in tables.items():
            expected = declared_rows(manifest, name)
            if len(table) != expected:
                raise ValueError(
                    f"Row count mismatch for {name}: expected {expected}, got {len(table)}"
                )


class EventOutputsManifest:
    def verify(
        self, root: Path, manifest: Json, tables: dict[str, pd.DataFrame], events_name: str
    ) -> None:
        # V1 has no problems row count: verify both original outputs by bytes and SHA256.
        expected_paths = set()
        outputs = manifest.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            raise ValueError("Missing manifest outputs")
        for output in outputs:
            name = output["path"]
            path = root / name
            if (
                Path(name).is_absolute()
                or ".." in Path(name).parts
                or name in expected_paths
                or not path.is_file()
                or path.stat().st_size != output["bytes"]
                or sha256_file(path) != output["sha256"]
            ):
                raise ValueError(f"Manifest output integrity mismatch: {name}")
            expected_paths.add(name)
        actual_paths = {
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        }
        if expected_paths != actual_paths:
            raise ValueError("Manifest outputs do not match selected snapshot files")
        events = tables[events_name]
        counts = manifest["counts"]
        reconciliation = manifest["reconciliation"]
        if (
            type(counts["events"]) is not int
            or counts["events"] != len(events)
            or reconciliation["equal"] is not True
            or reconciliation["snapshot"] != len(events)
            or reconciliation["source"] != len(events) + reconciliation["excluded"]
        ):
            raise ValueError("Row count mismatch in events/reconciliation")
        declared: dict[tuple[str, str, str], int] = {}
        for row in counts["by_split_language_verdict_group"]:
            key = (row["split"], row["language"], row["verdict_group"])
            if key in declared or type(row["rows"]) is not int or row["rows"] < 0:
                raise ValueError("Invalid grouped manifest counts")
            declared[key] = row["rows"]
        grouped = events.groupby(
            ["split", "language", "verdict_group"], dropna=False, observed=True
        ).size()
        actual = {
            (str(row["split"]), str(row["language"]), str(row["verdict_group"])): int(row["rows"])
            for row in grouped.reset_index(name="rows").to_dict("records")
        }
        if declared != actual:
            raise ValueError("Row count mismatch by split/language/verdict_group")


def manifest_strategy(manifest: Json) -> SnapshotManifest:
    if manifest.get("snapshot_version") == "v1" and "outputs" in manifest:
        return EventOutputsManifest()
    return TableCountsManifest()
