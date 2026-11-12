"""Application-owned contracts. External SDKs are confined to adapters.

Port placement convention:
- Shared cross-module ports live here in `gx.ports`.
- Module-specific ports live in their owning domain module (e.g. `gx.baseline.types`,
  `gx.baseline.datasets`, `gx.rl1.policies`, `gx.rl1.difficulty`).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from gx.baseline.types import Inference

Json = dict[str, Any]
Metrics = dict[str, float]


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    experiment_id: str
    status: str = "RUNNING"
    params: dict[str, str] = field(default_factory=dict)
    metrics: Metrics = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)


class TrackingStore(Protocol):
    def create(self, module: str, tags: dict[str, str]) -> RunRecord: ...
    def get(self, run_id: str) -> RunRecord: ...
    def terminate(self, run_id: str, failed: bool = False) -> None: ...
    def params(self, run_id: str, values: dict[str, str]) -> None: ...
    def metrics(self, run_id: str, values: Metrics) -> None: ...
    def tag(self, run_id: str, key: str, value: str) -> None: ...
    def artifact(self, run_id: str, path: Path) -> None: ...
    def list_runs(self) -> list[RunRecord]: ...
    def metadata(self, run_id: str) -> Json: ...


class TrackingSink(Protocol):
    def params(self, run_id: str, values: dict[str, str]) -> None: ...
    def metrics(self, run_id: str, values: Metrics) -> None: ...
    def tag(self, run_id: str, key: str, value: str) -> None: ...
    def artifact(self, run_id: str, path: Path) -> None: ...
    def terminate(self, run_id: str, failed: bool = False) -> None: ...


class Tracking(Protocol):
    @property
    def run_id(self) -> str: ...
    def lineage(self, meta: Json, directory: Path) -> None: ...
    def metrics(self, values: Metrics) -> None: ...
    def artifact(self, path: Path) -> None: ...
    def hub_url(self, url: str) -> None: ...
    def finish(self, failed: bool = False) -> None: ...


class TrackingFactory(Protocol):
    def __call__(self, module: str, run_id: str | None = None) -> Tracking: ...


@dataclass(frozen=True)
class Publication:
    revision: str
    url: str


@dataclass(frozen=True)
class HubSnapshot:
    records: dict[str, Json]
    revision: str | None


class ConcurrentUpdate(RuntimeError):
    """The remote index changed after the caller read it."""


class MetadataUnavailable(FileNotFoundError):
    """A prepared/aborted run has not produced its lineage artifact yet."""


class Hub(Protocol):
    def publish(
        self, folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str
    ) -> Publication: ...
    def sync_branch(
        self, folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str
    ) -> Publication: ...
    def snapshot(self, repo: str, revision: str) -> Path: ...
    def read_records(self, repo: str) -> HubSnapshot: ...
    def write_records(
        self, repo: str, records: dict[str, Json], expected_revision: str | None
    ) -> Publication: ...


class Storage(Protocol):
    def mkdir(self, path: Path) -> None: ...
    def write_json(self, path: Path, value: Json) -> None: ...
    def read_json(self, path: Path) -> Json: ...
    def write_text(self, path: Path, value: str) -> None: ...
    def exists(self, path: Path) -> bool: ...


class Runtime(Protocol):
    def git_state(self, root: Path) -> Json: ...
    def machine_info(self, root: Path) -> Json: ...


class CommandRunner(Protocol):
    def output(self, args: list[str], cwd: Path | None = None) -> str: ...
    def run_unchecked(
        self, args: list[str], cwd: Path | None = None
    ) -> tuple[int, str]: ...


class Clock(Protocol):
    def now(self) -> datetime: ...


class Sleeper(Protocol):
    def sleep(self, seconds: float) -> None: ...


@dataclass(frozen=True)
class GpuSnapshot:
    name: str
    total_mib: float
    free_mib: float
    compute_pids: tuple[int, ...] = ()
    watched_alive_pids: tuple[int, ...] = ()


class GpuMonitor(Protocol):
    def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot: ...


class ResumableState(Protocol):
    def save_state(self, state: Json) -> None: ...
    def load_state(self) -> Json: ...
    def is_unit_completed(self, unit_id: str) -> bool: ...
    def mark_unit_completed(self, unit_id: str, result: Json) -> None: ...


@runtime_checkable
class ModelServer(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class ServingInference(ModelServer, Inference, Protocol):
    pass


class ModelSource(Protocol):
    def resolve(self, repo: str) -> Json: ...
    def download(self, resolved: Json) -> tuple[Path, Path | None]: ...


SpreadsheetExporter = Callable[[dict[str, Json], Path], None]
