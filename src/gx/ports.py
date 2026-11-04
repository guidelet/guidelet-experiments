"""Application-owned contracts. External SDKs are confined to adapters."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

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


class CommandRunner(Protocol):
    def output(self, args: list[str], cwd: Path | None = None) -> str: ...
