"""Atomic resumable state persistence and blackout pause/resume guard at work-unit boundaries."""

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from gx.gpu import Sleeper
from gx.hosts import BlackoutPolicy, HostSpec, _intervals_around
from gx.ports import Clock, Json, TrackingStore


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
    ) -> None:
        self.host = host
        self.policy = policy
        self.clock = clock
        self.sleeper = sleeper
        self.tracking = tracking
        self.run_id = run_id

    def _window_to_wait(self, now: datetime) -> tuple[datetime, datetime] | None:
        if not self.host.blackout_windows:
            return None
        local_now = now.astimezone(ZoneInfo(self.host.timezone))
        margin = timedelta(minutes=self.host.stop_margin_minutes)
        for s_dt, e_dt in _intervals_around(self.host, local_now):
            if s_dt <= local_now < e_dt:
                return s_dt, e_dt
            if s_dt > local_now >= s_dt - margin:
                return s_dt, e_dt
        return None

    def should_pause(self, now: datetime | None = None) -> bool:
        current = now if now is not None else self.clock.now()
        return self._window_to_wait(current) is not None

    def checkpoint(
        self,
        save: Callable[[], None],
        release: Callable[[], None],
        reload: Callable[[], None],
    ) -> bool:
        """Check deadline at a work-unit boundary; if within `stop_margin_minutes`, pause until `next_allowed`."""
        now = self.clock.now()
        win = self._window_to_wait(now)
        if win is None:
            return False
        _, allowed_at = win
        save()
        release()
        if self.tracking is not None and self.run_id is not None:
            self.tracking.tag(self.run_id, "pause_state", "paused")
            self.tracking.tag(self.run_id, "paused_until", allowed_at.isoformat())
        local_now = now.astimezone(ZoneInfo(self.host.timezone))
        wait_seconds = max(0.0, (allowed_at - local_now).total_seconds())
        if wait_seconds > 0:
            self.sleeper.sleep(wait_seconds)
        reload()
        if self.tracking is not None and self.run_id is not None:
            self.tracking.tag(self.run_id, "pause_state", "resumed")
        return True
