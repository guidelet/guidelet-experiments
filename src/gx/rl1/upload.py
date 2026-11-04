"""VPS uploader; verifies manifest row counts before any network upload."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from gx.hub import freeze_dataset
from gx.rl1.data import read_table, validate


def declared_rows(manifest, filename):
    candidates = []
    for key in ["row_counts", "tables", "files"]:
        entries = manifest.get(key, {})
        if isinstance(entries, dict):
            for name, value in entries.items():
                if name in {filename, Path(filename).stem}:
                    candidates.append(value)
        elif isinstance(entries, list):
            candidates.extend(
                v
                for v in entries
                if isinstance(v, dict) and v.get("file", v.get("path")) == filename
            )
    for candidate in candidates:
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return candidate
        if isinstance(candidate, dict):
            value = candidate.get("rows", candidate.get("row_count"))
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    raise ValueError(
        f"No explicit integer row count for {filename} in manifest.json; stop, adapt schema explicitly"
    )


def upload_snapshot(
    source,
    attempts_file="attempts.parquet",
    problems_file="problems.parquet",
    difficulty_column="difficulty",
    api=None,
):
    source = Path(source).resolve()
    for name in [attempts_file, problems_file]:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Snapshot filenames must be relative paths")
    manifest = json.loads((source / "manifest.json").read_text("utf-8"))
    attempts, problems = read_table(source / attempts_file), read_table(source / problems_file)
    for name, table in [(attempts_file, attempts), (problems_file, problems)]:
        expected = declared_rows(manifest, name)
        if len(table) != expected:
            raise ValueError(
                f"Row count mismatch for {name}: expected {expected}, got {len(table)}"
            )
    problems = problems.rename(columns={difficulty_column: "difficulty"})
    validate(attempts, problems)
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "snapshot"
        shutil.copytree(source, target)
        # Keep original manifest counts as an audit artifact; freeze writes hash manifest.
        (target / "snapshot_counts.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        if difficulty_column != "difficulty":
            output = target / problems_file
            if output.suffix == ".parquet":
                problems.to_parquet(output, index=False)
            else:
                problems.to_csv(output, index=False)
        return freeze_dataset(target, "guidelet/rl1-snapshot-v1", api)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/srv/guidelet/snapshots/rl/v1/")
    parser.add_argument("--attempts-file", default="attempts.parquet")
    parser.add_argument("--problems-file", default="problems.parquet")
    parser.add_argument("--difficulty-column", default="difficulty")
    args = parser.parse_args()
    revision, url = upload_snapshot(
        args.source, args.attempts_file, args.problems_file, args.difficulty_column
    )
    print(f"revision={revision}\nurl={url}")
