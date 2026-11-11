"""Capacity scheduling only observes the GPU; it has no process-control port."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Protocol

from pydantic import Field

from gx.validation import StrictModel


class GpuBudget(StrictModel):
    # Named GB in YAML; interpreted as GiB (1024 MiB), as documented in the report.
    vram_budget_gb: float = Field(ge=0, le=48, allow_inf_nan=False)
    gpu_shared: bool = True
    wait_for_pids: list[Annotated[int, Field(gt=0, strict=True)]] = Field(default_factory=list)

    @property
    def required_mib(self) -> int:
        return math.ceil(self.vram_budget_gb * 1024)


@dataclass(frozen=True)
class GpuSnapshot:
    name: str
    total_mib: float
    free_mib: float
    compute_pids: tuple[int, ...] = ()
    watched_alive_pids: tuple[int, ...] = ()


class GpuMonitor(Protocol):
    def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot: ...


class Sleeper(Protocol):
    def sleep(self, seconds: float) -> None: ...


def capacity_available(snapshot: GpuSnapshot, budget: GpuBudget) -> bool:
    if (
        not all(math.isfinite(value) for value in [snapshot.total_mib, snapshot.free_mib])
        or not 0 <= snapshot.free_mib <= snapshot.total_mib
    ):
        raise RuntimeError("Invalid GPU memory reading")
    if budget.required_mib > snapshot.total_mib:
        raise ValueError("Declared VRAM budget exceeds device capacity")
    return snapshot.free_mib >= budget.required_mib and not set(budget.wait_for_pids).intersection(
        (*snapshot.compute_pids, *snapshot.watched_alive_pids)
    )


class GpuScheduler:
    def __init__(
        self,
        monitor: GpuMonitor,
        sleeper: Sleeper,
        poll_seconds: float = 10,
        on_status: Callable[[GpuSnapshot, GpuBudget, bool], None] | None = None,
        before_poll: Callable[[], bool] | None = None,
    ) -> None:
        self.monitor, self.sleeper = monitor, sleeper
        self.poll_seconds, self.on_status = poll_seconds, on_status
        self.before_poll = before_poll

    def wait(self, budget: GpuBudget, before_poll: Callable[[], bool] | None = None) -> GpuSnapshot:
        guard = before_poll or self.before_poll
        while True:
            if guard is not None and guard():
                continue
            snapshot = self.monitor.snapshot(tuple(budget.wait_for_pids))
            ready = capacity_available(snapshot, budget)
            if self.on_status is not None:
                self.on_status(snapshot, budget, ready)
            if ready:
                if guard is not None and guard():
                    continue
                return snapshot
            self.sleeper.sleep(self.poll_seconds)
