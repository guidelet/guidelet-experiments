import json
import os
import re
from pathlib import Path

from gx.hintdata.teacher.adapters import atomic_write

REQUIRED = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
)
MARKER = "gx_checkpoint.complete"


def is_committed(path: Path) -> bool:
    marker = path / MARKER
    return marker.is_file() and marker.read_bytes() == b"complete\n"


def checkpoint_step(path: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    if match is None or not path.is_dir():
        return 0
    step = int(match[1])
    if not all((path / name).is_file() and (path / name).stat().st_size for name in REQUIRED):
        return 0
    state = json.loads((path / "trainer_state.json").read_bytes())
    return step if state.get("global_step") == step else 0


def resume_checkpoint(root: Path) -> Path | None:
    found: list[tuple[int, Path]] = []
    for path in root.glob("checkpoint-*"):
        if not is_committed(path):
            continue
        step = checkpoint_step(path)
        if not step:
            raise ValueError(f"Marked checkpoint is invalid: {path}")
        found.append((step, path))
    return max(found)[1] if found else None


def mark_checkpoint(path: Path, expected_step: int) -> None:
    if checkpoint_step(path) != expected_step:
        raise RuntimeError(f"Expected full Trainer state in {path}")
    for name in REQUIRED:
        with (path / name).open("rb+") as file:
            os.fsync(file.fileno())
    atomic_write(path / MARKER, ("complete\n",))
