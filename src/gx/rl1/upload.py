"""Stage, verify and derive snapshot data without mutating the source directory."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from gx.config import SnapshotUploadConfig
from gx.hub import freeze_dataset
from gx.ports import Hub
from gx.rl1.data import read_table, validate
from gx.rl1.difficulty import DifficultyEstimator, default_difficulty_registry
from gx.rl1.manifests import manifest_strategy


def mapped_columns(table: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    if set(columns) - set(table.columns):
        raise ValueError("Configured source columns are missing")
    result = table.rename(columns=columns)
    if result.columns.duplicated().any():
        raise ValueError("Column mapping creates duplicate names")
    return result


def stage_snapshot(source: Path, target: Path, settings: SnapshotUploadConfig) -> None:
    # Copy only selected tables/parts and original manifest. Reject symlinks and escapes.
    selected = [source / "manifest.json"]
    for name in [settings.attempts_file, settings.problems_file]:
        path = source / name
        selected.extend(sorted(path.glob("part-*.parquet")) if path.is_dir() else [path])
    for path in selected:
        relative = path.relative_to(source)
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(source)
            or any(parent.is_symlink() for parent in path.parents if parent != source)
        ):
            raise ValueError(f"Invalid snapshot source path: {relative}")
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output)


def write_table(table: pd.DataFrame, path: Path) -> None:
    if path.is_dir():
        parts = sorted(path.glob("part-*.parquet"))
        offset = 0
        for part in parts:
            count = len(pd.read_parquet(part, columns=[]))
            table.iloc[offset : offset + count].to_parquet(part, index=False)
            offset += count
        if offset != len(table):
            raise ValueError("Mapped event partition row count changed")
    elif path.suffix == ".parquet":
        table.to_parquet(path, index=False)
    elif path.suffix == ".csv":
        table.to_csv(path, index=False)
    else:
        raise ValueError("Unsupported snapshot output format")


def upload_snapshot(
    source: Path,
    *,
    hub: Hub,
    settings: SnapshotUploadConfig | None = None,
    estimator: DifficultyEstimator | None = None,
) -> tuple[str, str]:
    settings = settings or SnapshotUploadConfig()
    source = Path(source).resolve()
    estimator = estimator or default_difficulty_registry().create(settings.difficulty)
    with tempfile.TemporaryDirectory(prefix="gx-rl1-upload-") as temp:
        target = Path(temp) / "snapshot"
        stage_snapshot(source, target, settings)
        manifest = json.loads((target / "manifest.json").read_text("utf-8"))
        attempts = mapped_columns(
            read_table(target / settings.attempts_file), settings.attempt_columns
        )
        problems = mapped_columns(
            read_table(target / settings.problems_file), settings.problem_columns
        )
        manifest_strategy(manifest).verify(
            target,
            manifest,
            {settings.attempts_file: attempts, settings.problems_file: problems},
            settings.attempts_file,
        )
        # Always overwrite any pre-existing difficulty; never use held-out summary columns.
        derived = estimator.estimate(attempts, problems)
        validate(attempts, derived.problems)
        write_table(derived.problems, target / settings.problems_file)
        if settings.attempt_columns:
            write_table(attempts, target / settings.attempts_file)
        (target / "snapshot_counts.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        metadata = {
            "difficulty": derived.metadata,
            "upload_config": settings.model_dump(),
            "row_counts": {
                "events": len(attempts),
                "problems": len(derived.problems),
                "by_split": {
                    str(split): int(count)
                    for split, count in attempts.groupby("split").size().items()
                },
            },
            "users": int(attempts.user_id.nunique()),
            "users_in_multiple_splits": 0,  # validate() above rejects any leakage.
            "source_manifest": "snapshot_counts.json",
        }
        print(json.dumps(metadata, sort_keys=True))
        return freeze_dataset(target, "guidelet/rl1-snapshot-v1", hub, metadata=metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/srv/guidelet/snapshots/rl/v1/")
    parser.add_argument("--config", default="configs/rl1/upload.yaml")
    args = parser.parse_args()
    settings = SnapshotUploadConfig.model_validate(
        yaml.safe_load(Path(args.config).read_text("utf-8"))
    )
    from gx.composition import default_hub

    revision, url = upload_snapshot(Path(args.source), hub=default_hub(), settings=settings)
    print(f"revision={revision}\nurl={url}")
