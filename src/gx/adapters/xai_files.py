"""Input validation, checkpoint files, hashes and atomic outputs."""

import csv
import json
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from gx.validation import StrictModel
from gx.xai.config import Originals


def file_sha(path: Path) -> str:
    """Return SHA256 for an input file."""
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def tree_sha(root: Path) -> str:
    """Hash names and contents of the complete adapter directory."""
    if not (root / "adapter_config.json").is_file() or not any(root.glob("adapter_model.*")):
        raise ValueError(f"Missing PEFT adapter configuration or weights at {root}")
    digest = sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            name = path.relative_to(root).as_posix()
            digest.update(f"{name}\0{file_sha(path)}\n".encode())
    return digest.hexdigest()


def revision() -> tuple[str, bool]:
    """Read commit ID and worktree status from the launch directory."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=15)
    status = subprocess.check_output(["git", "status", "--porcelain"], text=True, timeout=15)
    return commit.strip(), bool(status.strip())


def read_rows[T: StrictModel](path: Path, model: type[T]) -> Iterator[T]:
    """Load a JSONL file, validating each nonempty record."""
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield model.model_validate_json(line)


def unique[T: StrictModel](rows: Iterator[T], key: str = "item_id") -> dict[str, T]:
    """Index validated input records and reject duplicates."""
    result: dict[str, T] = {}
    for row in rows:
        item_id = str(getattr(row, key))
        if item_id in result:
            raise ValueError(f"Duplicate item_id {item_id}")
        result[item_id] = row
    return result


def atomic_text(path: Path, content: str) -> None:
    """Commit a complete text file by same-directory atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8", newline=""
    ) as pending:
        temporary = Path(pending.name)
        pending.write(content)
        pending.flush()
        os.fsync(pending.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    """Write a deterministic UTF-8 JSON artifact."""
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fields: Sequence[str]) -> None:
    """Write group summary CSV with the supplied schema."""
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


class FileCheckpoints:
    """One writer per output directory, with atomic per-item checkpoints."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Prevent concurrent writes and report an existing writer."""
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / ".writer"
        with lock.open("a+b") as stream:
            stream.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def bind(self, fingerprint: str) -> None:
        """Bind an output directory to an immutable set of run inputs."""
        path = self.root / "fingerprint.txt"
        if path.exists():
            if path.read_text(encoding="utf-8") != fingerprint:
                raise ValueError("Output belongs to different experiment inputs")
        else:
            atomic_text(path, fingerprint)

    def _path(self, phase: str, item_id: str) -> Path:
        name = sha256(item_id.encode()).hexdigest()
        return self.root / "items" / phase / f"{name}.json"

    def read(self, phase: str, item_id: str) -> str | None:
        """Return a complete item checkpoint, if present."""
        path = self._path(phase, item_id)
        return path.read_text(encoding="utf-8") if path.exists() else None

    def write(self, phase: str, item_id: str, data: str) -> None:
        """Commit an item checkpoint once."""
        path = self._path(phase, item_id)
        if path.exists():
            raise ValueError(f"Existing {phase} checkpoint for {item_id}")
        atomic_text(path, data)

    def get_original(self, item_id: str) -> Originals | None:
        """Read and validate captured original turn tokens."""
        text = self.read("originals", item_id)
        return None if text is None else Originals.model_validate_json(text)

    def save_original(self, original: Originals) -> None:
        """Checkpoint both original generations before attribution."""
        self.write("originals", original.item_id, original.model_dump_json())
