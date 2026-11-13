"""Module M3 skeleton: stops cleanly at the adapter boundary with a clear error message."""

from collections.abc import Sequence
from pathlib import Path

from gx.framework.runner import ModuleRegistry, ModuleRunSpec, ModuleSpec
from gx.ports import GpuSnapshot, Json, Metrics, Tracking

__all__ = [
    "M3MissingAdapterExecutor",
    "make_m3_spec",
    "register",
]


class M3MissingAdapterExecutor:
    """Placeholder executor for M3 proving the framework stops at the missing adapter boundary."""

    def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]:
        raise RuntimeError("adapter M3 chưa có")

    def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json:
        raise RuntimeError("adapter M3 chưa có")

    def compute_metrics(
        self,
        rows: Sequence[Json],
        spec: ModuleRunSpec,
        directory: Path,
        tracker: Tracking,
        gpu_snapshot: GpuSnapshot | None = None,
    ) -> Metrics:
        raise RuntimeError("adapter M3 chưa có")


def make_m3_spec() -> ModuleSpec:
    return ModuleSpec(
        name="m3",
        owner="Khôi",
        benchmarks=("m3-placeholder",),
        metrics=(),
        primary_metric="m3_primary",
        executor_factory=lambda _spec, _services: M3MissingAdapterExecutor(),
    )


def register(registry: ModuleRegistry) -> None:
    registry.register_spec(make_m3_spec())
