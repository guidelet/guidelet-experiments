"""Smoke module: synthetic work-unit executor for verifying pause/resume and blackout contracts."""

from collections.abc import Callable, Sequence
from pathlib import Path

from gx.framework.runner import ModuleRegistry, ModuleRunSpec, ModuleSpec
from gx.ports import GpuSnapshot, Json, Metrics, Sleeper, Tracking
from gx.run import Services

__all__ = [
    "PauseResumeSmokeExecutor",
    "make_smoke_spec",
    "register",
]


class PauseResumeSmokeExecutor:
    """Synthetic executor that executes N units, sleeping S seconds per unit."""

    def __init__(
        self,
        services: Services,
        sleeper: Sleeper,
    ) -> None:
        self.services = services
        self.sleeper = sleeper

    def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]:
        if "num_units" not in spec.parameters or spec.parameters["num_units"] is None:
            raise ValueError("Missing required parameter 'num_units' in smoke config")
        raw_units = spec.parameters["num_units"]
        if not isinstance(raw_units, (int, float, str)):
            raise TypeError(f"Invalid 'num_units' parameter: {raw_units!r}")
        n = int(raw_units)
        if spec.max_problems is not None:
            n = min(n, spec.max_problems)
        return [{"id": f"unit-{idx:04d}", "index": idx} for idx in range(n)]

    def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json:
        if "sleep_seconds" not in spec.parameters or spec.parameters["sleep_seconds"] is None:
            raise ValueError("Missing required parameter 'sleep_seconds' in smoke config")
        raw_sleep = spec.parameters["sleep_seconds"]
        if not isinstance(raw_sleep, (int, float, str)):
            raise TypeError(f"Invalid 'sleep_seconds' parameter: {raw_sleep!r}")
        s = float(raw_sleep)
        if s > 0:
            self.sleeper.sleep(s)
        return {"id": unit["id"], "index": unit["index"], "status": "OK"}

    def compute_metrics(
        self,
        rows: Sequence[Json],
        spec: ModuleRunSpec,
        directory: Path,
        tracker: Tracking,
        gpu_snapshot: GpuSnapshot | None = None,
    ) -> Metrics:
        return {
            "units_completed": float(len(rows)),
            "smoke_ok": 1.0,
        }


def make_smoke_spec(
    executor_factory: Callable[[ModuleRunSpec, Services], PauseResumeSmokeExecutor] | None = None,
) -> ModuleSpec:
    def _default_factory(spec: ModuleRunSpec, services: Services) -> PauseResumeSmokeExecutor:
        return PauseResumeSmokeExecutor(services, services.sleeper)

    return ModuleSpec(
        name="smoke",
        owner="Hậu",
        benchmarks=("smoke-units",),
        metrics=("units_completed", "smoke_ok"),
        primary_metric="units_completed",
        executor_factory=executor_factory if executor_factory is not None else _default_factory,
        requires_model=False,
    )


def register(
    registry: ModuleRegistry,
    executor_factory: Callable[[ModuleRunSpec, Services], PauseResumeSmokeExecutor] | None = None,
) -> None:
    registry.register_spec(make_smoke_spec(executor_factory))

