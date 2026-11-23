import hashlib
import json
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Self

from gx.hintdata.regrade.local import _atomic_write, json_line
from gx.ports import Json

from .pipeline import Cache


@dataclass(frozen=True)
class Snapshot:
    path: Path
    data: bytes

    @classmethod
    def read(cls, path: Path, size: int | None = None, *, live: bool = False) -> "Snapshot":
        with path.open("rb") as file:
            data = file.read() if size is None else file.read(size)
        if size is not None and len(data) != size:
            raise ValueError(f"Input shortened: {path}")
        if live:
            data = data[: data.rfind(b"\n") + 1]
        return cls(path, data)

    def metadata(self) -> Json:
        return {
            "path": str(self.path.resolve()),
            "bytes": len(self.data),
            "sha256": hashlib.sha256(self.data).hexdigest(),
        }

    def lines(self) -> Iterator[bytes]:
        if self.data and not self.data.endswith(b"\n"):
            raise ValueError(f"Unterminated JSONL: {self.path}")
        yield from self.data.splitlines()


class Checkpoint(Cache):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[str, Json] = {}
        self.file: BinaryIO | None = None

    def __enter__(self) -> Self:
        if self.path.exists():
            snapshot = Snapshot.read(self.path, live=True)
            if self.path.stat().st_size != len(snapshot.data):
                _atomic_write(self.path, snapshot.data)
            for line in snapshot.lines():
                row = json.loads(line)
                key: str = row["key"]
                if key in self.rows:
                    raise ValueError(f"Duplicate checkpoint key: {key}")
                self.rows[key] = row
        self.file = self.path.open("ab", buffering=0)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None

    def get(self, key: str, digest: str, compute: Callable[[], Json]) -> Json:
        if key in self.rows:
            previous = self.rows[key]
            if previous["digest"] != digest:
                raise ValueError(f"Input or configuration changed at checkpoint key {key}")
            result: Json = previous["result"]
            return result
        if self.file is None:
            raise RuntimeError("Checkpoint is closed")
        result = compute()
        row = {"key": key, "digest": digest, "result": result}
        data = json_line(row)
        offset = self.file.tell()
        try:
            if self.file.write(data) != len(data):
                raise OSError("Incomplete checkpoint write")
            os.fsync(self.file.fileno())
        except BaseException:
            self.file.truncate(offset)
            os.fsync(self.file.fileno())
            raise
        self.rows[key] = row
        return result


def publish(path: Path, data: bytes) -> Json:
    if not path.exists() or path.read_bytes() != data:
        _atomic_write(path, data)
    return Snapshot(path, data).metadata()
