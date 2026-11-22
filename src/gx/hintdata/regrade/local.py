"""Local JSONL adapters and official test loading."""

import hashlib
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from gx.baseline.datasets import DatasetSource
from gx.baseline.types import Problem, TestCase
from gx.hintdata.regrade import Exclusions
from gx.hintdata.sampling import Submission
from gx.hintdata.sampling.ids import codeforces_id
from gx.ports import Json


def json_line(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


class Export:
    def __init__(self, path: Path, manifest: Path, source: str) -> None:
        self.path = path
        self.manifest = manifest
        self.source = source

    def load(self) -> tuple[str, list[Submission]]:
        metadata = json.loads(self.manifest.read_bytes())
        if metadata["schema_version"] != "finetune-v1":
            raise ValueError("Expected finetune-v1 export")
        rows = []
        count = 0
        with self.path.open("rb") as file:
            sha = hashlib.file_digest(file, "sha256").hexdigest()
            if sha != metadata["sha256"]:
                raise ValueError("Export SHA-256 mismatch")
            file.seek(0)
            for line in file:
                count += 1
                row = json.loads(line)
                if row["source"] == self.source:
                    rows.append(Submission.model_validate(row))

        if count != metadata["row_count"]:
            raise ValueError("Export row count mismatch")
        return sha, rows


class ResultExclusions:
    def __init__(self, directories: tuple[Path, ...]) -> None:
        self.directories = directories

    def load(self) -> Exclusions:
        keys: set[tuple[str, str]] = set()
        files: list[dict[str, str]] = []
        for directory in self.directories:
            manifest = directory / "manifest.json"
            before = manifest.read_bytes()
            if json.loads(before)["status"] != "complete":
                raise ValueError(f"Exclusion run must be complete: {manifest}")
            for name in ("accepted.jsonl", "rejected.jsonl"):
                path = (directory / name).resolve()
                data = path.read_bytes()
                if data and not data.endswith(b"\n"):
                    raise ValueError(f"Incomplete exclusion file: {path}")
                for line in data.splitlines():
                    row = json.loads(line)
                    problem, submission = row["problem_id"], row["source_submission_id"]
                    if not isinstance(problem, str) or not isinstance(submission, str):
                        raise TypeError(f"Invalid exclusion key in {path}")
                    keys.add((problem, submission))
                files.append({"path": str(path), "sha256": hashlib.sha256(data).hexdigest()})
            if manifest.read_bytes() != before:
                raise ValueError(f"Exclusion manifest changed while reading: {manifest}")
        return Exclusions(keys, files)


class OpenR1:
    def __init__(self, source: DatasetSource, revision: str) -> None:
        self.source = source
        self.revision = revision

    def load(self, problem_ids: set[str]) -> dict[str, Problem]:
        problems: dict[str, Problem] = {}
        export_ids = {codeforces_id(problem_id): problem_id for problem_id in problem_ids}
        if len(export_ids) != len(problem_ids):
            raise ValueError("Multiple export IDs identify the same Codeforces problem")
        for split in ("train", "test"):
            for row in self.source.rows(
                "open-r1/codeforces", self.revision, f"verifiable/{split}-"
            ):
                problem_id = export_ids.get(codeforces_id(str(row["id"])))
                if problem_id is None or not row.get("official_tests"):
                    continue
                if problem_id in problems:
                    raise ValueError(f"Duplicate official test suite for {problem_id}")
                token_checker = (
                    row.get("input_mode") == "stdio"
                    and not row.get("interaction_format")
                    and not row.get("generated_checker")
                )
                problems[problem_id] = Problem(
                    id=problem_id,
                    contest_id=str(row["contest_id"]),
                    contest_start=int(row["contest_start"]),
                    rating=int(row.get("rating") or 0),
                    statement="",
                    time_limit=float(row["time_limit"]),
                    memory_limit=int(row["memory_limit"]),
                    tests=[TestCase.model_validate(test) for test in row["official_tests"]],
                    source_split=split,
                    checker_type="tokens" if token_checker else "unsupported",
                    official_tests_complete=bool(row.get("official_tests_complete")),
                )
        return problems


def _atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=".regrade-", delete=False) as temp:
        temporary = Path(temp.name)
        try:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _writer_lock(path: Path) -> Iterator[None]:
    with path.open("a+b") as lock:
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class JsonlResults:
    def __init__(self, root: Path) -> None:
        self.root = root

    @contextmanager
    def lock(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with _writer_lock(self.root / ".writer.lock"):
            yield

    def queue(self, rows: list[Submission]) -> str:
        data = b"".join(
            json_line(
                {
                    "queue_rank": rank,
                    "problem_id": row.problem_id,
                    "source_submission_id": row.source_submission_id,
                    "language": row.language,
                }
            )
            for rank, row in enumerate(rows, 1)
        )
        path = self.root / "queue.jsonl"
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("Existing candidate queue differs")
        else:
            _atomic_write(path, data)
        return hashlib.sha256(data).hexdigest()

    def completed(self) -> Iterator[Json]:
        for name in ("accepted.jsonl", "rejected.jsonl"):
            with (self.root / name).open("a+b") as file:
                file.seek(0)
                while True:
                    offset = file.tell()
                    line = file.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        self._truncate(file, offset)
                        break
                    row = json.loads(line)
                    if ("reason" in row) != (name == "rejected.jsonl"):
                        raise ValueError(f"Unexpected result in {name}")
                    yield row

    def append(self, row: Json) -> None:
        name = "rejected.jsonl" if "reason" in row else "accepted.jsonl"
        with (self.root / name).open("ab", buffering=0) as file:
            offset = file.tell()
            data = json_line(row)
            try:
                if file.write(data) != len(data):
                    raise OSError("Incomplete JSONL append")
                file.flush()
                os.fsync(file.fileno())
            except BaseException:
                self._truncate(file, offset)
                raise

    def manifest(self, data: Json) -> None:
        _atomic_write(self.root / "manifest.json", json_line(data))

    @staticmethod
    def _truncate(file: BinaryIO, offset: int) -> None:
        file.truncate(offset)
        file.flush()
        os.fsync(file.fileno())
