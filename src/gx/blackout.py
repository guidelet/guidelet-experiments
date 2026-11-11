"""Atomic resumable state persistence and blackout pause/resume guard at work-unit boundaries."""

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from gx.config import BlackoutOverride
from gx.hosts import BlackoutPolicy, HostSpec, _localize, _resolve_host
from gx.ports import Clock, Json, Sleeper, TrackingStore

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


class RelativeBlackoutPolicy(BlackoutPolicy):
    """Combines a base host BlackoutPolicy with a relative run-specific blackout override.

    The override interval [start_dt, end_dt) is relative to start_time.
    Both the real host blackout windows and the override window are evaluated in parallel.
    """

    def __init__(
        self,
        base_policy: BlackoutPolicy,
        override: BlackoutOverride,
        start_time: datetime,
    ) -> None:
        super().__init__(base_policy.registry)
        self.base_policy = base_policy
        self.override = override
        self.start_time = start_time

    def _override_window(self, host_tz: str) -> tuple[datetime, datetime, timedelta]:
        local_start = _localize(self.start_time, host_tz)
        s_dt = local_start + timedelta(minutes=self.override.start_after_minutes)
        e_dt = s_dt + timedelta(minutes=self.override.duration_minutes)
        margin = timedelta(minutes=self.override.stop_margin_minutes)
        return s_dt, e_dt, margin

    def is_blocked(self, host: HostSpec | str, now: datetime) -> bool:
        if self.base_policy.is_blocked(host, now):
            return True
        spec = _resolve_host(host, self.base_policy.registry)
        s_dt, e_dt, _ = self._override_window(spec.timezone)
        local_now = _localize(now, spec.timezone)
        return s_dt <= local_now < e_dt

    def should_stop(
        self, host: HostSpec | str, now: datetime, margin_minutes: int | None = None
    ) -> bool:
        if self.base_policy.should_stop(host, now, margin_minutes):
            return True
        spec = _resolve_host(host, self.base_policy.registry)
        s_dt, e_dt, default_margin = self._override_window(spec.timezone)
        margin = (
            default_margin
            if margin_minutes is None
            else timedelta(minutes=margin_minutes)
        )
        local_now = _localize(now, spec.timezone)
        return (local_now >= s_dt - margin) and (local_now < e_dt)

    def deadline(self, host: HostSpec | str, now: datetime) -> datetime | None:
        spec = _resolve_host(host, self.base_policy.registry)
        local_now = _localize(now, spec.timezone)
        s_dt, e_dt, _ = self._override_window(spec.timezone)
        base_dl = self.base_policy.deadline(host, now)

        override_dl: datetime | None = None
        if local_now < e_dt:
            override_dl = s_dt

        if base_dl is None:
            return override_dl
        if override_dl is None:
            return base_dl
        return min(base_dl, override_dl)

    def next_allowed(self, host: HostSpec | str, now: datetime) -> datetime:
        spec = _resolve_host(host, self.base_policy.registry)
        local_now = _localize(now, spec.timezone)
        s_dt, e_dt, _ = self._override_window(spec.timezone)
        base_allowed = self.base_policy.next_allowed(host, now)

        override_allowed = e_dt if (s_dt <= local_now < e_dt) else local_now
        cand = max(base_allowed, override_allowed)
        return self.base_policy.next_allowed(host, cand)

