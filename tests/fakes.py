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
    def __init__(
        self,
        models_path: str | Path = Path("configs/models.yaml"),
        forbidden_models: set[str] | None = None,
    ) -> None:
        self.records: dict[str, Json] = {}
        self.revision: str | None = None
        self.files: dict[str, bytes] = {}
        self.public = False
        self.conflicts = 0
        self.publications: list[tuple[str, str, str]] = []
        self.branch_commits: dict[str, list[str]] = {}
        self.snapshot_path = Path("unused")
        self.models_path = Path(models_path)
        self.forbidden_models = forbidden_models
        self.snapshot_calls: list[tuple[str, str]] = []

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
        self.snapshot_calls.append((repo, revision))
        if self.forbidden_models and repo in self.forbidden_models:
            raise ValueError(
                f"FakeHub.snapshot called for model repo {repo!r}; "
                "models must be downloaded via ModelSource, not Hub.snapshot"
            )
        if self.models_path.is_file():
            from gx.framework.models import load_model_registry

            try:
                models = load_model_registry(self.models_path)
                if repo in models:
                    raise ValueError(
                        f"FakeHub.snapshot called for model repo {repo!r}; "
                        "models must be downloaded via ModelSource, not Hub.snapshot"
                    )
            except Exception as error:
                if isinstance(error, ValueError) and "FakeHub.snapshot called for model repo" in str(error):
                    raise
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


class FakeModelSource:
    def __init__(
        self,
        base_path: Path | None = None,
        adapter_path: Path | None = None,
        models: dict[str, Json] | None = None,
    ) -> None:
        self.base_path = base_path if base_path is not None else Path("unused_model_base")
        self.adapter_path = adapter_path
        self.models = models or {}
        self.resolved_calls: list[str] = []
        self.resolved_revisions: list[tuple[str, str]] = []
        self.download_calls: list[Json] = []

    def resolve(self, repo: str, revision: str) -> Json:
        self.resolved_calls.append(repo)
        self.resolved_revisions.append((repo, revision))
        if repo in self.models:
            return copy.deepcopy(self.models[repo])
        return {
            "repo": repo,
            "revision": revision,
            "license_record": {
                "repo": repo,
                "revision": revision,
                "gated": "False",
                "license": "apache-2.0",
                "card_url": f"https://huggingface.co/{repo}/blob/{revision}/README.md",
            },
        }

    def download(self, resolved: Json) -> tuple[Path, Path | None]:
        self.download_calls.append(copy.deepcopy(resolved))
        return self.base_path, self.adapter_path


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
