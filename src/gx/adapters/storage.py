import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from gx.config import ExperimentConfig
from gx.hosts import HostSpec, localize, resolve_host_spec
from gx.ports import Clock, Json


class LocalStorage:
    def mkdir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=False)

    def write_json(self, path: Path, value: Json) -> None:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)

    def read_json(self, path: Path) -> Json:
        value: Json = json.loads(path.read_text(encoding="utf-8"))
        return value

    def write_text(self, path: Path, value: str) -> None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(value)

    def exists(self, path: Path) -> bool:
        return path.exists()


def create_directory(
    root: str | Path,
    config: ExperimentConfig,
    clock: Clock,
    host: HostSpec | None = None,
    suffix: str | None = None,
    now: datetime | None = None,
) -> Path:
    current_time = now if now is not None else clock.now()
    active_host = host if host is not None else resolve_host_spec(None)
    date = localize(current_time, active_host.timezone).strftime("%Y%m%d")
    path = Path(root) / config.module / f"{date}_{config.name}_{suffix or uuid.uuid4().hex[:6]}"
    LocalStorage().mkdir(path)
    return path


def disk_free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free
