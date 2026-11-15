import io
import logging
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

from gx.adapters.clock import SystemClock
from gx.hosts import (
    BlackoutPolicy,
    BlackoutWindow,
    HostRegistry,
    HostSpec,
    deadline,
    is_blocked,
    load_host_registry,
    next_allowed,
)
from gx.ops import OpsServices, launch
from gx.ports import Clock
from tests.fakes import FakeClock, FakeStore

HCM = ZoneInfo("Asia/Ho_Chi_Minh")


class FakeLaunchCommands:
    def __init__(self) -> None:
        self.outputs = iter(["", "", "a" * 40 + "\n", "", ""])
        self.calls: list[tuple[list[str], Path | None]] = []

    def output(self, args: list[str], cwd: Path | None = None) -> str:
        self.calls.append((args, cwd))
        if len(args) >= 3 and args[:2] == ["git", "archive"]:
            archive_path = Path(args[2].removeprefix("--output="))
            with tarfile.open(archive_path, mode="w") as archive:
                data = b"kind: smoke\n"
                info = tarfile.TarInfo("README.md")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            return ""
        return next(self.outputs, "")

    def run_unchecked(self, args: list[str], cwd: Path | None = None) -> tuple[int, str]:
        self.calls.append((args, cwd))
        return 0, ""


def test_clock_port_satisfied_by_system_and_fake() -> None:
    sys_clock: Clock = SystemClock()
    fake_clock: Clock = FakeClock(datetime(2026, 11, 11, 13, 0, tzinfo=HCM))
    assert sys_clock.now().tzinfo is not None
    assert fake_clock.now() == datetime(2026, 11, 11, 13, 0, tzinfo=HCM)


def test_a6000_boundaries_next_allowed_and_deadline() -> None:
    reg = load_host_registry()
    policy = BlackoutPolicy(reg)

    assert not policy.is_blocked("a6000", datetime(2026, 11, 11, 5, 59, 59, tzinfo=HCM))
    assert policy.is_blocked("a6000", datetime(2026, 11, 11, 6, 0, 0, tzinfo=HCM))
    assert policy.is_blocked("a6000", datetime(2026, 11, 11, 11, 59, 59, tzinfo=HCM))
    assert not policy.is_blocked("a6000", datetime(2026, 11, 11, 12, 0, 0, tzinfo=HCM))

    t_0730 = datetime(2026, 11, 11, 7, 30, 0, tzinfo=HCM)
    assert next_allowed("a6000", t_0730, reg) == datetime(2026, 11, 11, 12, 0, 0, tzinfo=HCM)

    t_2300 = datetime(2026, 11, 11, 23, 0, 0, tzinfo=HCM)
    assert deadline("a6000", t_2300, reg) == datetime(2026, 11, 12, 6, 0, 0, tzinfo=HCM)

    t_0800 = datetime(2026, 11, 11, 8, 0, 0, tzinfo=HCM)
    in_window_deadline = deadline("a6000", t_0800, reg)
    assert in_window_deadline == datetime(2026, 11, 11, 6, 0, 0, tzinfo=HCM)
    assert in_window_deadline is not None and in_window_deadline <= t_0800


def test_cross_midnight_multiple_windows_and_utc_conversion() -> None:
    overnight = HostSpec(
        name="night-box",
        timezone="Asia/Ho_Chi_Minh",
        disk_margin_gb=5,
        blackout_windows=[BlackoutWindow(start="22:00", end="02:00")],
    )
    assert not is_blocked(overnight, datetime(2026, 11, 11, 21, 59, 59, tzinfo=HCM))
    assert is_blocked(overnight, datetime(2026, 11, 11, 22, 0, 0, tzinfo=HCM))
    assert is_blocked(overnight, datetime(2026, 11, 12, 1, 30, 0, tzinfo=HCM))
    assert not is_blocked(overnight, datetime(2026, 11, 12, 2, 0, 0, tzinfo=HCM))
    assert next_allowed(overnight, datetime(2026, 11, 11, 23, 15, 0, tzinfo=HCM)) == datetime(
        2026, 11, 12, 2, 0, 0, tzinfo=HCM
    )
    assert next_allowed(overnight, datetime(2026, 11, 12, 1, 15, 0, tzinfo=HCM)) == datetime(
        2026, 11, 12, 2, 0, 0, tzinfo=HCM
    )

    dual = HostSpec(
        name="dual-box",
        timezone="Asia/Ho_Chi_Minh",
        disk_margin_gb=5,
        blackout_windows=[
            BlackoutWindow(start="06:00", end="09:00"),
            BlackoutWindow(start="14:00", end="16:00"),
        ],
    )
    assert is_blocked(dual, datetime(2026, 11, 11, 7, 0, tzinfo=HCM))
    assert not is_blocked(dual, datetime(2026, 11, 11, 10, 0, tzinfo=HCM))
    assert deadline(dual, datetime(2026, 11, 11, 10, 0, tzinfo=HCM)) == datetime(
        2026, 11, 11, 14, 0, tzinfo=HCM
    )
    assert is_blocked(dual, datetime(2026, 11, 11, 15, 0, tzinfo=HCM))
    assert next_allowed(dual, datetime(2026, 11, 11, 15, 0, tzinfo=HCM)) == datetime(
        2026, 11, 11, 16, 0, tzinfo=HCM
    )

    # 00:30 UTC == 07:30 Asia/Ho_Chi_Minh (inside 06:00-12:00 blackout on a6000)
    reg = load_host_registry()
    utc_blocked = datetime(2026, 11, 11, 0, 30, 0, tzinfo=UTC)
    assert is_blocked("a6000", utc_blocked, reg)
    assert next_allowed("a6000", utc_blocked, reg) == datetime(2026, 11, 11, 12, 0, 0, tzinfo=HCM)
    # 05:00 UTC == 12:00 Asia/Ho_Chi_Minh (allowed)
    assert not is_blocked("a6000", datetime(2026, 11, 11, 5, 0, 0, tzinfo=UTC), reg)


def test_host_without_blackout_and_registry_validation() -> None:
    reg = load_host_registry()
    t_any = datetime(2026, 11, 11, 8, 0, 0, tzinfo=HCM)
    assert not is_blocked("local", t_any, reg)
    assert deadline("local", t_any, reg) is None
    assert next_allowed("local", t_any, reg) == t_any

    custom = HostRegistry()
    spec = HostSpec(name="a6000", disk_margin_gb=20)
    custom.register(spec)
    with pytest.raises(ValueError, match="Duplicate host"):
        custom.register(spec)
    with pytest.raises(KeyError, match="Unknown host"):
        custom.get("nonexistent-host")
    assert reg.names() == ["a6000", "local"]
    assert reg.get("a6000").disk_margin_gb == 20
    assert reg.get("local").disk_margin_gb == 5


def test_ops_launch_blackout_blocks_allows_and_warns_on_ignore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    repo = tmp_path / "repo"
    config_file = repo / "configs/codegen/smoke.yaml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        yaml.safe_dump(
            {
                "module": "codegen",
                "name": "smoke",
                "kind": "smoke",
                "dataset": {"source": "synthetic"},
            }
        ),
        encoding="utf-8",
    )

    store = FakeStore()
    blocked_clock = FakeClock(datetime(2026, 11, 11, 8, 0, 0, tzinfo=HCM))
    blocked_cmds = FakeLaunchCommands()
    with pytest.raises(RuntimeError, match="next_allowed=2026-11-11T12:00:00\\+07:00"):
        launch(
            repo,
            "configs/codegen/smoke.yaml",
            ops_services=OpsServices(commands=blocked_cmds, clock=blocked_clock, tracking=store),
        )
    assert blocked_cmds.calls == []
    assert store.list_runs() == []

    allowed_clock = FakeClock(datetime(2026, 11, 11, 12, 0, 0, tzinfo=HCM))
    allowed_cmds = FakeLaunchCommands()
    launch(
        repo,
        "configs/codegen/smoke.yaml",
        ops_services=OpsServices(commands=allowed_cmds, clock=allowed_clock, tracking=store),
    )
    assert len(allowed_cmds.calls) == 6
    assert len(store.list_runs()) == 1

    ignore_cmds = FakeLaunchCommands()
    with caplog.at_level(logging.WARNING):
        launch(
            repo,
            "configs/codegen/smoke.yaml",
            ops_services=OpsServices(commands=ignore_cmds, clock=blocked_clock, tracking=store),
            ignore_blackout=True,
        )
    assert len(ignore_cmds.calls) == 6
    assert len(store.list_runs()) == 2
    assert any("--ignore-blackout" in rec.message for rec in caplog.records)

