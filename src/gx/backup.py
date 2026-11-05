"""Online SQLite backup + small run metadata, excluding heavyweight artifacts."""

import argparse
import sqlite3
import tarfile
import tempfile
import uuid
from contextlib import closing
from pathlib import Path

from gx.hub import upload_private
from gx.ports import Hub


def backup(database: Path, runs: Path, hub: Hub) -> tuple[str, str]:
    database = Path(database).resolve()
    if not database.is_file():
        raise ValueError("MLflow SQLite database not found")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        copy = folder / "mlflow.db"
        with (
            closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(copy)) as target,
        ):
            source.backup(target)
        archive = folder / "metadata.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            stream.add(copy, arcname="mlflow.db")
            root = Path(runs).resolve()
            for path in sorted(root.glob("*/*/*.json")):
                if path.relative_to(root).parts[0] not in {"codegen", "hint", "rl1"}:
                    continue
                if path.is_symlink():
                    raise ValueError("Metadata symlinks are forbidden")
                if path.stat().st_size < 10 * 1024 * 1024:
                    stream.add(path, arcname="runs/" + path.relative_to(root).as_posix())
        copy.unlink()
        return upload_private(
            folder, "guidelet/mlflow-backup", "dataset", f"backup-{uuid.uuid4().hex}", hub
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True)
    parser.add_argument("--runs", default=str(Path.home() / "gx/runs"))
    args = parser.parse_args()
    from gx.composition import default_hub

    revision, url = backup(Path(args.database), Path(args.runs), default_hub())
    print(f"revision={revision}\nurl={url}")
