import copy
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from gx.adapters.storage import LocalStorage
from gx.ports import (
    ConcurrentUpdate,
    HubSnapshot,
    Json,
    MetadataUnavailable,
    Metrics,
    Publication,
    RunRecord,
    Tracking,
)
from gx.run import Services
from gx.tracking import Tracker


class FakeStore:
    def __init__(self) -> None:
        self.runs: dict[str, RunRecord] = {}
        self.meta: dict[str, Json] = {}
        self.artifacts: list[Path] = []

    def create(self, module: str, tags: dict[str, str]) -> RunRecord:
        idx = len(self.runs) + 1
        run = RunRecord(f"{idx:08x}{idx:024x}", module, tags=dict(tags))
        self.runs[run.run_id] = run
        return run

    def get(self, run_id: str) -> RunRecord:
        return self.runs[run_id]

    def terminate(self, run_id: str, failed: bool = False) -> None:
        self.runs[run_id] = replace(self.runs[run_id], status="FAILED" if failed else "FINISHED")

    def params(self, run_id: str, values: dict[str, str]) -> None:
        self.runs[run_id].params.update(values)

    def metrics(self, run_id: str, values: Metrics) -> None:
        self.runs[run_id].metrics.update(values)

    def tag(self, run_id: str, key: str, value: str) -> None:
        self.runs[run_id].tags[key] = value

    def artifact(self, run_id: str, path: Path) -> None:
        self.artifacts.append(path)
        if path.name == "run_meta.json":
            self.meta[run_id] = json.loads(path.read_text(encoding="utf-8"))

    def list_runs(self) -> list[RunRecord]:
        return list(self.runs.values())

    def metadata(self, run_id: str) -> Json:
        if run_id not in self.meta:
            raise MetadataUnavailable(run_id)
        return copy.deepcopy(self.meta[run_id])


class FakeHub:
    def __init__(self) -> None:
        self.records: dict[str, Json] = {}
        self.revision: str | None = None
        self.files: dict[str, bytes] = {}
        self.public = False
        self.conflicts = 0
        self.publications: list[tuple[str, str, str]] = []
        self.branch_commits: dict[str, list[str]] = {}
        self.snapshot_path = Path("unused")

    def publish(
        self, folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str
    ) -> Publication:
        if self.public:
            raise ValueError("Refusing upload to public repo")
        self.files = {
            p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob("*")
            if p.is_file()
        }
        self.publications.append((repo, repo_type, branch))
        return Publication("b" * 40, f"https://huggingface.co/{repo}/tree/{'b' * 40}")

    def sync_branch(
        self, folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str
    ) -> Publication:
        if self.public:
            raise ValueError("Refusing upload to public repo")
        self.files = {
            p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob("*")
            if p.is_file()
        }
        self.publications.append((repo, repo_type, branch))
        commits = self.branch_commits.setdefault(branch, [])
        rev = f"{len(commits) + 1:040x}"
        commits.append(rev)
        return Publication(rev, f"https://huggingface.co/{repo}/tree/{rev}")

    def snapshot(self, repo: str, revision: str) -> Path:
        return self.snapshot_path

    def read_records(self, repo: str) -> HubSnapshot:
        return HubSnapshot(copy.deepcopy(self.records), self.revision)

    def write_records(
        self, repo: str, records: dict[str, Json], expected_revision: str | None
    ) -> Publication:
        if self.conflicts:
            self.conflicts -= 1
            raise ConcurrentUpdate("Injected concurrent update")
        if self.revision != expected_revision:
            raise ConcurrentUpdate("Revision mismatch")
        self.records = copy.deepcopy(records)
        self.revision = f"{int(self.revision or '0', 16) + 1:040x}"
        return Publication(
            self.revision,
            f"https://huggingface.co/datasets/{repo}/blob/{self.revision}/tracking.csv",
        )


class FakeRuntime:
    def __init__(self, dirty: bool = False) -> None:
        self.dirty = dirty

    def git_state(self, root: Path) -> Json:
        return {"commit": "a" * 40, "dirty": self.dirty}

    def machine_info(self, root: Path) -> Json:
        return {
            "hostname": "cpu",
            "gpu_and_driver": "CPU",
            "cuda": "CPU",
            "python": "3.12",
            "uv_lock_sha256": "d" * 64,
        }


class FakeStorage:
    """Recording fake backed by an isolated test directory for artifact inspection."""

    def __init__(self) -> None:
        self.local = LocalStorage()
        self.writes: list[Path] = []

    def mkdir(self, path: Path) -> None:
        self.local.mkdir(path)

    def write_json(self, path: Path, value: Json) -> None:
        self.writes.append(path)
        self.local.write_json(path, value)

    def read_json(self, path: Path) -> Json:
        return self.local.read_json(path)

    def write_text(self, path: Path, value: str) -> None:
        self.writes.append(path)
        self.local.write_text(path, value)

    def exists(self, path: Path) -> bool:
        return self.local.exists(path)


def services(root: Path, dirty: bool = False) -> tuple[Services, FakeStore, FakeHub]:
    store, hub = FakeStore(), FakeHub()

    def tracking(module: str, run_id: str | None = None) -> Tracking:
        return Tracker(module, store, run_id)

    clock = FakeClock()
    sleeper = FakeSleeper(clock)
    return (
        Services(
            tracking,
            store,
            hub,
            FakeStorage(),
            FakeRuntime(dirty),
            root,
            root / "runs",
            clock,
            sleeper,
        ),
        store,
        hub,
    )


class FakeClock:
    def __init__(self, current: datetime | None = None) -> None:
        self.current: datetime = current or datetime(2026, 11, 11, 0, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self.current

    def set(self, value: datetime) -> None:
        self.current = value


class FakeSleeper:
    def __init__(self, clock: FakeClock | None = None) -> None:
        self.clock = clock
        self.calls: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.calls.append(seconds)
        if self.clock is not None:
            self.clock.set(self.clock.now() + timedelta(seconds=seconds))
