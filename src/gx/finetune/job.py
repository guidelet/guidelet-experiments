from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, final

from gx.ports import Clock

from .domain import Dataset, Example, TrainingConfig


@dataclass(frozen=True)
class TrainingRequest:
    config: TrainingConfig
    data: Dataset
    root: Path
    checkpoint: Path | None
    smoke: bool
    should_pause: Callable[[], bool]
    previous: dict[str, object] | None = None
    attention_implementation: str | None = None


@dataclass(frozen=True)
class TrainingResult:
    complete: bool
    metrics: dict[str, object]


class TrialOOM(RuntimeError):
    """A CUDA OOM from the training adapter."""


class TrainingStrategy(Protocol):
    def audit(self, config: TrainingConfig, example: Example) -> dict[str, object]: ...
    def train(self, request: TrainingRequest) -> TrainingResult: ...


class RunStore(Protocol):
    def begin(self, lineage: dict[str, object], started_at: str) -> str: ...
    def latest(self) -> dict[str, object] | None: ...
    def checkpoint(self) -> Path | None: ...
    def record(self, report: dict[str, object]) -> None: ...


class TrainingJob:
    """Fixed training lifecycle around an injected training strategy and run store."""

    def __init__(self, strategy: TrainingStrategy, store: RunStore, clock: Clock) -> None:
        self.strategy = strategy
        self.store = store
        self.clock = clock

    @final
    def run(
        self,
        config: TrainingConfig,
        data: Dataset,
        root: Path,
        git_sha: str,
        smoke: bool,
        should_pause: Callable[[], bool],
        smoke_plan: dict[str, object] | None = None,
        attention_implementation: str | None = None,
    ) -> dict[str, object]:
        lineage: dict[str, object] = {
            "git_sha": git_sha,
            "config": config.model_dump(mode="json"),
            "optimizer": config.optimizer,
            "model_id": config.model_id,
            "revision": config.revision,
            "sft_sha256": data.sha256,
            "judge": data.judge.model_dump(),
            "teacher": data.source_manifest.get("teacher"),
            "examples_by_type": data.counts(),
            "mode": "smoke" if smoke else "full",
        }
        if smoke_plan is not None:
            lineage["smoke_plan"] = smoke_plan
        started = self.clock.now()
        started_at = self.store.begin(lineage, started.isoformat())
        previous = self.store.latest()
        if previous and previous["status"] in ("complete", "smoke_complete"):
            return previous
        checkpoint = self.store.checkpoint()
        request = TrainingRequest(
            config, data, root, checkpoint, smoke, should_pause, previous, attention_implementation
        )
        report: dict[str, object] = {
            **lineage,
            "started_at": started_at,
            "resumed_from": checkpoint.name if checkpoint else None,
            "status": "failed",
        }
        if previous and smoke:
            for key in (
                "tokens_seen",
                "smoke_train_seconds",
                "peak_vram_reserved_bytes",
                "attention_implementation",
            ):
                if key in previous:
                    report[key] = previous[key]
        try:
            if should_pause():
                report["status"] = "paused"
            else:
                result = self.strategy.train(request)
                report.update(result.metrics)
                for name in ("peak_vram_allocated_bytes", "peak_vram_reserved_bytes"):
                    before = previous.get(name) if previous else None
                    after = report.get(name)
                    if isinstance(before, int):
                        report[name] = max(before, after) if isinstance(after, int) else before
                report["status"] = (
                    ("smoke_complete" if smoke else "complete") if result.complete else "paused"
                )
        finally:
            ended = self.clock.now()
            report["ended_at"] = ended.isoformat()
            report["segment_seconds"] = (ended - started).total_seconds()
            past = previous.get("elapsed_seconds", 0) if previous else 0
            report["elapsed_seconds"] = (ended - started).total_seconds() + (
                past if isinstance(past, (int, float)) else 0
            )
            self.store.record(report)
        return report
