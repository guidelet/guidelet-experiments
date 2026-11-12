"""Atomic resumable state persistence and blackout pause/resume guard at work-unit boundaries."""

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from gx.hosts import BlackoutPolicy, HostSpec, RelativeBlackoutPolicy
from gx.ports import Clock, Json, Sleeper, TrackingStore

__all__ = [
    "MAX_CHECKPOINT_LOOPS",
    "BlackoutGuard",
    "JsonStateStore",
    "RelativeBlackoutPolicy",
    "atomic_write_json",
]

MAX_CHECKPOINT_LOOPS = 100


def atomic_write_json(path: Path, data: Json) -> None:
    """Write `data` to a temporary file and atomically replace `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp")
    content = json.dumps(data, ensure_ascii=False, indent=2)
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


class JsonStateStore:
    """File-backed implementation of `ResumableState` using atomic writes."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def save_state(self, state: Json) -> None:
        atomic_write_json(self.path, state)

    def load_state(self) -> Json:
        if not self.path.exists():
            return {"results": []}
        data: Json = json.loads(self.path.read_text(encoding="utf-8"))
        return data

    def is_unit_completed(self, unit_id: str) -> bool:
        state = self.load_state()
        for row in state.get("results", []):
            uid = row.get("unit_id") or f"{row.get('module')}:{row.get('model')}"
            if uid == unit_id and row.get("status") == "FINISHED":
                return True
        return False

    def mark_unit_completed(self, unit_id: str, result: Json) -> None:
        if self.is_unit_completed(unit_id):
            return
        state = self.load_state()
        results: list[Json] = list(state.get("results", []))
        results.append({**result, "unit_id": unit_id, "status": "FINISHED"})
        state["results"] = results
        self.save_state(state)


class BlackoutGuard:
    """Pause and resume work at unit boundaries when approaching a host blackout window."""

    def __init__(
        self,
        host: HostSpec,
        policy: BlackoutPolicy,
        clock: Clock,
        sleeper: Sleeper,
        tracking: TrackingStore | None = None,
        run_id: str | None = None,
        max_loops: int = MAX_CHECKPOINT_LOOPS,
    ) -> None:
        self.host = host
        self.policy = policy
        self.clock = clock
        self.sleeper = sleeper
        self.tracking = tracking
        self.run_id = run_id
        self.max_loops = max_loops

    def _allowed_after_stop(self, now: datetime) -> datetime | None:
        if not self.policy.should_stop(self.host, now):
            return None
        dl = self.policy.deadline(self.host, now)
        assert dl is not None
        local_now = now.astimezone(ZoneInfo(self.host.timezone))
        probe = max(local_now, dl)
        return self.policy.next_allowed(self.host, probe)

    def should_pause(self, now: datetime | None = None) -> bool:
        current = now if now is not None else self.clock.now()
        return self.policy.should_stop(self.host, current)

    def checkpoint(
        self,
        save: Callable[[], None],
        release: Callable[[], None],
        reload: Callable[[], None],
    ) -> bool:
        """Check deadline at a boundary; if within `stop_margin_minutes`, pause until `next_allowed`."""
        allowed_at = self._allowed_after_stop(self.clock.now())
        if allowed_at is None:
            return False
        save()
        release()
        loops = 0
        while allowed_at is not None:
            loops += 1
            if loops > self.max_loops:
                raise RuntimeError(
                    f"BlackoutGuard exceeded {self.max_loops} sleep iterations waiting for host '{self.host.name}'"
                )
            if self.tracking is not None and self.run_id is not None:
                self.tracking.tag(self.run_id, "pause_state", "paused")
                self.tracking.tag(self.run_id, "paused_until", allowed_at.isoformat())
            local_now = self.clock.now().astimezone(ZoneInfo(self.host.timezone))
            wait_seconds = max(0.0, (allowed_at - local_now).total_seconds())
            if wait_seconds > 0:
                self.sleeper.sleep(wait_seconds)
            allowed_at = self._allowed_after_stop(self.clock.now())
        reload()
        if self.tracking is not None and self.run_id is not None:
            self.tracking.tag(self.run_id, "pause_state", "resumed")
        return True

