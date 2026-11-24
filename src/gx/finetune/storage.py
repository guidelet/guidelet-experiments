import json
from pathlib import Path
from typing import cast

from gx.hintdata.teacher.adapters import atomic_write

from .checkpoints import resume_checkpoint


def read_json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_bytes()))


class LocalRunStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def begin(self, lineage: dict[str, object], started_at: str) -> str:
        path = self.root / "training_run.json"
        if path.exists():
            record = read_json(path)
            if record["lineage"] != lineage:
                raise ValueError("Resume requires identical SHA, SFT, mode, and resolved config")
            return str(record["started_at"])
        if any(path.name != ".training.lock" for path in self.root.iterdir()):
            raise ValueError("New training run directory must be empty")
        atomic_write(path, (json.dumps({"lineage": lineage, "started_at": started_at}), "\n"))
        return started_at

    def latest(self) -> dict[str, object] | None:
        path = self.root / "training_manifest.json"
        return read_json(path) if path.exists() else None

    def checkpoint(self) -> Path | None:
        return resume_checkpoint(self.root / "checkpoints")

    def record(self, report: dict[str, object]) -> None:
        atomic_write(self.root / "training_manifest.json", (json.dumps(report, indent=2), "\n"))
