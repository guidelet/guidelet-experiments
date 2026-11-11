"""Smoke module: synthetic work-unit executor for verifying pause/resume and blackout contracts."""

from collections.abc import Callable, Sequence
from pathlib import Path

from gx.framework.runner import ModuleRegistry, ModuleRunSpec, ModuleSpec
from gx.ports import Json, Metrics, Sleeper, Tracking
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
        sleeper: Sleeper | None = None,
    ) -> None:
        self.services = services
        self.sleeper = sleeper if sleeper is not None else services.sleeper

    def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]:
        num_units_raw = spec.parameters.get("num_units", spec.parameters.get("n", 5))
        n = int(num_units_raw if num_units_raw is not None else 5)
        if spec.max_problems is not None:
            n = min(n, spec.max_problems)
        return [{"id": f"unit-{idx:04d}", "index": idx} for idx in range(n)]

    def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json:
        sleep_raw = spec.parameters.get("sleep_seconds", spec.parameters.get("s", 1.0))
        s = float(sleep_raw if sleep_raw is not None else 1.0)
        if s > 0 and self.sleeper is not None:
            self.sleeper.sleep(s)
        return {"id": unit["id"], "index": unit["index"], "status": "OK"}

    def compute_metrics(
        self, rows: Sequence[Json], spec: ModuleRunSpec, directory: Path, tracker: Tracking
    ) -> Metrics:
        return {
            "units_completed": float(len(rows)),
            "smoke_ok": 1.0,
        }


def make_smoke_spec(
    executor_factory: Callable[[ModuleRunSpec, Services], PauseResumeSmokeExecutor] | None = None,
) -> ModuleSpec:
    def _default_factory(spec: ModuleRunSpec, services: Services) -> PauseResumeSmokeExecutor:
        from gx.composition import default_sleeper

        sleeper = services.sleeper if services.sleeper is not None else default_sleeper()
        return PauseResumeSmokeExecutor(services, sleeper=sleeper)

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
