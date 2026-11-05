import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from gx.config import ExperimentConfig
from gx.ports import Json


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
    suffix: str | None = None,
    now: datetime | None = None,
) -> Path:
    date = (now or datetime.now(UTC)).strftime("%Y%m%d")
    path = Path(root) / config.module / f"{date}_{config.name}_{suffix or uuid.uuid4().hex[:6]}"
    LocalStorage().mkdir(path)
    return path
