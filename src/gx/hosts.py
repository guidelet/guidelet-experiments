"""Logical host registry and per-host blackout window strategy.

Never store real IP addresses, SSH usernames, or ports in host definitions.
"""

from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import Field, model_validator

from gx.registry import Registry
from gx.validation import StrictModel

DEFAULT_HOSTS_PATH = Path("configs/hosts.yaml")
DEFAULT_TIMEZONE = "Asia/Ho_Chi_Minh"


# --- Host & Blackout Domain Models ---
def _parse_hhmm(value: str) -> time:
    parts = value.split(":")
    if len(parts) not in {2, 3} or not all(p.isdigit() for p in parts):
        raise ValueError(f"Expected HH:MM or HH:MM:SS time string, got {value!r}")
    hour, minute = int(parts[0]), int(parts[1])
    return time(hour=hour, minute=minute, second=int(parts[2]) if len(parts) == 3 else 0)


class BlackoutWindow(StrictModel):
    """Half-open daily local-time blackout interval `[start, end)`."""

    start: str
    end: str

    @model_validator(mode="after")
    def valid_window(self) -> Self:
        if _parse_hhmm(self.start) == _parse_hhmm(self.end):
            raise ValueError("Blackout window start and end must differ")
        return self

    @property
    def start_time(self) -> time:
        return _parse_hhmm(self.start)

    @property
    def end_time(self) -> time:
        return _parse_hhmm(self.end)


class HostSpec(StrictModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,39}$")
    timezone: str = DEFAULT_TIMEZONE
    blackout_windows: list[BlackoutWindow] = Field(default_factory=list)
    stop_margin_minutes: int = Field(default=0, ge=0, le=720)

    @model_validator(mode="after")
    def valid_timezone(self) -> Self:
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, KeyError, ValueError) as error:
            raise ValueError(f"Invalid IANA timezone: {self.timezone}") from error
        return self


class HostsFile(StrictModel):
    hosts: list[HostSpec]


# --- Host Registry & YAML Loader ---
class HostRegistry:
    def __init__(self) -> None:
        self._registry: Registry[HostSpec] = Registry(
            duplicate_error=lambda name: ValueError(f"Duplicate host in registry: {name}"),
            unknown_error=lambda name: KeyError(f"Unknown host: {name}"),
        )

    def register(self, spec: HostSpec) -> None:
        self._registry.register(spec.name, spec)

    def get(self, name: str) -> HostSpec:
        return self._registry.get(name)

    def names(self) -> list[str]:
        return self._registry.names()


def load_host_registry(path: str | Path = DEFAULT_HOSTS_PATH) -> HostRegistry:
    parsed = HostsFile.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    registry = HostRegistry()
    for spec in parsed.hosts:
        registry.register(spec)
    return registry


def _resolve_host(host: HostSpec | str, registry: HostRegistry | None = None) -> HostSpec:
    if isinstance(host, HostSpec):
        return host
    return (registry or load_host_registry()).get(host)


# --- Blackout Policy Evaluation ---
def _localize(now: datetime, tz_name: str) -> datetime:
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        raise ValueError("Clock datetime must be timezone-aware")
    return now.astimezone(ZoneInfo(tz_name))


def _intervals_around(spec: HostSpec, local_now: datetime) -> list[tuple[datetime, datetime]]:
    """Generate sorted merged half-open `[start_dt, end_dt)` intervals around `local_now`."""
    tz, base_date = ZoneInfo(spec.timezone), local_now.date()
    raw: list[tuple[datetime, datetime]] = []
    for day_offset in (-1, 0, 1, 2):
        day = base_date + timedelta(days=day_offset)
        for win in spec.blackout_windows:
            s_dt = datetime.combine(day, win.start_time, tzinfo=tz)
            end_day = day if win.start_time < win.end_time else day + timedelta(days=1)
            raw.append((s_dt, datetime.combine(end_day, win.end_time, tzinfo=tz)))
    raw.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[datetime, datetime]] = []
    for s_dt, e_dt in raw:
        if merged and s_dt <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_dt))
        else:
            merged.append((s_dt, e_dt))
    return merged


class BlackoutPolicy:
    """Strategy evaluating per-host blackout windows `[start, end)` in the host's timezone."""

    def __init__(self, registry: HostRegistry | None = None) -> None:
        self.registry = registry

    def is_blocked(self, host: HostSpec | str, now: datetime) -> bool:
        spec = _resolve_host(host, self.registry)
        if not spec.blackout_windows:
            return False
        local_now = _localize(now, spec.timezone)
        return any(s <= local_now < e for s, e in _intervals_around(spec, local_now))

    def next_allowed(self, host: HostSpec | str, now: datetime) -> datetime:
        spec = _resolve_host(host, self.registry)
        local_now = _localize(now, spec.timezone)
        for s, e in _intervals_around(spec, local_now) if spec.blackout_windows else ():
            if s <= local_now < e:
                return e
        return local_now

    def deadline(self, host: HostSpec | str, now: datetime) -> datetime | None:
        spec = _resolve_host(host, self.registry)
        if not spec.blackout_windows:
            return None
        local_now = _localize(now, spec.timezone)
        for s, e in _intervals_around(spec, local_now):
            if s <= local_now < e or s > local_now:
                return s
        return None

    def should_stop(
        self, host: HostSpec | str, now: datetime, margin_minutes: int | None = None
    ) -> bool:
        spec = _resolve_host(host, self.registry)
        dl = self.deadline(spec, now)
        if dl is None:
            return False
        local_now = _localize(now, spec.timezone)
        margin = spec.stop_margin_minutes if margin_minutes is None else margin_minutes
        return local_now >= dl - timedelta(minutes=margin)


def is_blocked(
    host: HostSpec | str, now: datetime, registry: HostRegistry | None = None
) -> bool:
    return BlackoutPolicy(registry).is_blocked(host, now)


def next_allowed(
    host: HostSpec | str, now: datetime, registry: HostRegistry | None = None
) -> datetime:
    return BlackoutPolicy(registry).next_allowed(host, now)


def deadline(
    host: HostSpec | str, now: datetime, registry: HostRegistry | None = None
) -> datetime | None:
    return BlackoutPolicy(registry).deadline(host, now)


def should_stop(
    host: HostSpec | str,
    now: datetime,
    margin_minutes: int | None = None,
    registry: HostRegistry | None = None,
) -> bool:
    return BlackoutPolicy(registry).should_stop(host, now, margin_minutes)
