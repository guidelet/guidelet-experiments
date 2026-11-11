"""Template Method lifecycle. All infrastructure is injected through ports."""

import argparse
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import final

from gx.catalog import RunCatalog
from gx.config import ExperimentConfig, load_config
from gx.data import materialize
from gx.hub import push_model, run_repo_name
from gx.ports import (
    Clock,
    Hub,
    Json,
    Metrics,
    Runtime,
    Sleeper,
    Storage,
    Tracking,
    TrackingFactory,
    TrackingStore,
)
from gx.registry import Registry

__all__ = [
    "ExecutorFactory",
    "ExecutorRegistry",
    "RunLifecycle",
    "Services",
    "SmokeRun",
    "create_directory",
    "default_executor_registry",
    "execute",
    "write_json",
]


@dataclass(frozen=True)
class Services:
    tracking: TrackingFactory
    store: TrackingStore
    hub: Hub
    storage: Storage
    runtime: Runtime
    root: Path
    runs: Path
    clock: Clock
    sleeper: Sleeper | None = None


def create_directory(
    root: str | Path,
    config: ExperimentConfig,
    suffix: str | None = None,
    now: datetime | None = None,
    storage: Storage | None = None,
    clock: Clock | None = None,
) -> Path:
    if storage is None:
        from gx.composition import default_storage

        storage = default_storage()
    if now is None:
        if clock is None:
            from gx.composition import default_clock

            clock = default_clock()
        now = clock.now()
    date = now.strftime("%Y%m%d")
    path = Path(root) / config.module / f"{date}_{config.name}_{suffix or uuid.uuid4().hex[:6]}"
    storage.mkdir(path)
    return path


def write_json(path: Path, value: Json, storage: Storage | None = None) -> None:
    if storage is None:
        from gx.composition import default_storage

        storage = default_storage()
    storage.write_json(path, value)


class RunLifecycle(ABC):
    def __init__(self, services: Services) -> None:
        self.services = services

    @abstractmethod
    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]: ...

    @final
    def run(
        self, config_path: str | Path, allow_dirty: bool = False, mlflow_run_id: str | None = None
    ) -> tuple[Path, Metrics]:
        s = self.services
        config = load_config(config_path)
        state = s.runtime.git_state(s.root)
        if state["dirty"] and not allow_dirty:
            raise RuntimeError("Working tree is dirty; use --allow-dirty to record dirty=true")
        dataset, dataset_meta = materialize(
            config.dataset, s.hub, {"generator": f"{config.kind}-v1", "seed": config.seed}
        )
        name = f"{s.clock.now():%Y%m%d}_{config.name}_{uuid.uuid4().hex[:6]}"
        directory = s.runs / config.module / name
        s.storage.mkdir(directory)
        s.storage.write_json(directory / "config.json", config.model_dump())
        machine = s.runtime.machine_info(s.root)
        tracker = s.tracking(config.module, mlflow_run_id)
        meta = {
            **state,
            "created_at": s.clock.now().isoformat(),
            "config": config.model_dump(),
            "machine": machine,
            "dataset": dataset_meta,
            "model": config.model.model_dump() if config.model else None,
            "mlflow_run_id": tracker.run_id,
            "gpu_shared": config.gpu.gpu_shared,
            "gpu_free_at_start_mib": config.baseline.gpu_free_at_start_mib
            if config.baseline
            else None,
        }
        metrics: Metrics = {}
        url = ""
        failed = False
        try:
            s.storage.write_json(directory / "run_meta.json", meta)
            tracker.lineage(meta, directory)
            if config.parent_run:
                # Validate parent before doing any training work.
                s.store.get(config.parent_run)
            metrics, artifact = self.work(config, dataset, directory, tracker)
            tracker.metrics(metrics)
            s.storage.write_json(directory / "metrics.json", metrics)
            tracker.artifact(directory / "metrics.json")
            if config.hub.publish:
                repo = config.hub.repo or run_repo_name(config.module, config.name)
                revision, url = push_model(artifact, repo, tracker.run_id, meta, metrics, s.hub)
                s.storage.write_json(directory / "hub.json", {"revision": revision, "url": url})
                tracker.hub_url(url)
        except BaseException as error:
            failed = True
            s.storage.write_json(
                directory / "failed.json", {"type": type(error).__name__, "message": str(error)}
            )
            raise
        finally:
            tracker.finish(failed)
            if config.tracking.publish:
                try:
                    publication = RunCatalog(s.hub, s.store).record(
                        meta, metrics, "FAILED" if failed else "FINISHED", url
                    )
                    s.storage.write_json(
                        directory / "tracking.json",
                        {"revision": publication.revision, "url": publication.url},
                    )
                except Exception as error:
                    s.storage.write_json(
                        directory / "tracking_pending.json",
                        {"error": str(error), "recover": "gx-report --sync"},
                    )
                    if not failed:
                        raise
        s.storage.write_json(directory / "finished.json", {"status": "FINISHED"})
        print(f"run_id={tracker.run_id}\ndirectory={directory}")
        return directory, metrics


class SmokeRun(RunLifecycle):
    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        artifact = directory / "artifact"
        self.services.storage.mkdir(artifact)
        metrics = {"smoke_ok": 1.0}
        self.services.storage.write_json(artifact / "smoke.json", metrics)
        return metrics, artifact


ExecutorFactory = Callable[[ExperimentConfig, Services], RunLifecycle]


class ExecutorRegistry(Registry[ExecutorFactory]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda kind: ValueError(f"Duplicate executor: {kind}"),
            unknown_error=lambda kind: ValueError(f"Unknown executor: {kind}"),
        )

    @property
    def factories(self) -> dict[str, ExecutorFactory]:
        return self.entries

    def create(self, config: ExperimentConfig, services: Services) -> RunLifecycle:
        return self.get(config.kind)(config, services)


def _rl1_executor(config: ExperimentConfig, services: Services) -> RunLifecycle:
    from gx.rl1.experiment import RL1Run

    return RL1Run(services)


def _baseline_executor(config: ExperimentConfig, services: Services) -> RunLifecycle:
    from gx.composition import baseline_executor

    return baseline_executor(config, services)


def default_executor_registry() -> ExecutorRegistry:
    registry = ExecutorRegistry()
    registry.register("smoke", lambda config, services: SmokeRun(services))
    registry.register("rl1", _rl1_executor)
    registry.register("baseline", _baseline_executor)
    return registry


def execute(
    config_path: str | Path,
    allow_dirty: bool = False,
    mlflow_run_id: str | None = None,
    services: Services | None = None,
    registry: ExecutorRegistry | None = None,
) -> tuple[Path, Metrics]:
    from gx.config import classify_config

    kind = classify_config(config_path)
    if kind == "module":
        from gx.composition import run_module_spec
        from gx.framework.runner import load_module_run_spec

        spec = load_module_run_spec(config_path)
        return run_module_spec(
            spec, services=services, allow_dirty=allow_dirty, mlflow_run_id=mlflow_run_id
        )
    if kind == "baseline-queue":
        raise ValueError("baseline-queue must be run with gx.baseline.queue")
    if services is None:
        from gx.composition import default_services

        services = default_services()
    config = load_config(config_path)
    executors = registry if registry is not None else default_executor_registry()
    return executors.create(config, services).run(config_path, allow_dirty, mlflow_run_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--mlflow-run-id")
    args = parser.parse_args()
    execute(args.config, args.allow_dirty, args.mlflow_run_id)


if __name__ == "__main__":
    main()
