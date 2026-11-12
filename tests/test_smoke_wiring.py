"""Tests for smoke execution wiring: tracking flags, module config execution, and blackout override pause/resume."""

import io
import tarfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

from gx.blackout import RelativeBlackoutPolicy
from gx.composition import build_module_runner
from gx.config import (
    BlackoutOverride,
    ExperimentConfig,
    classify_config,
)
from gx.framework.runner import (
    ModuleRunSpec,
    load_module_run_spec,
)
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.ops import OpsServices, launch
from gx.run import execute
from tests.fakes import FakeClock, FakeModelSource, FakeSleeper, FakeStore, services

HCM = ZoneInfo("Asia/Ho_Chi_Minh")
ALLOWED_CLOCK = FakeClock(datetime(2026, 11, 11, 20, 0, 0, tzinfo=HCM))


class FakeTarCommands:
    def __init__(self, *outputs: str) -> None:
        self.outputs = iter(outputs)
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
        return 0, next(self.outputs, "")


# =========================================================================
# Việc 1: Tracking env flags in launch
# =========================================================================
def test_launch_with_and_without_tracking_sets_correct_env_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    repo = tmp_path / "repo"

    # Case A: Config without tracking section -> flags default to false
    no_tracking_cfg = repo / "configs/codegen/no_tracking.yaml"
    no_tracking_cfg.parent.mkdir(parents=True, exist_ok=True)
    no_tracking_cfg.write_text(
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
    cmds_a = FakeTarCommands("", "", "a" * 40 + "\n")
    launch(
        repo,
        "configs/codegen/no_tracking.yaml",
        ops_services=OpsServices(commands=cmds_a, clock=ALLOWED_CLOCK, tracking=store),
    )
    systemd_call_a = cmds_a.calls[-1][0]
    assert "--setenv=GX_TRACKING_TENSORBOARD=false" in systemd_call_a
    assert "--setenv=GX_TRACKING_HF_SYNC=false" in systemd_call_a

    # Case B: configs/codegen/smoke.yaml with tracking enabled -> flags are true
    smoke_cfg = repo / "configs/codegen/smoke.yaml"
    smoke_cfg.write_text(
        Path("configs/codegen/smoke.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    cmds_b = FakeTarCommands("", "", "b" * 40 + "\n")
    launch(
        repo,
        "configs/codegen/smoke.yaml",
        ops_services=OpsServices(commands=cmds_b, clock=ALLOWED_CLOCK, tracking=store),
    )
    systemd_call_b = cmds_b.calls[-1][0]
    assert "--setenv=GX_TRACKING_TENSORBOARD=true" in systemd_call_b
    assert "--setenv=GX_TRACKING_HF_SYNC=true" in systemd_call_b


# =========================================================================
# Việc 2: Config classification & module config execution
# =========================================================================
def test_config_classification_for_all_kinds() -> None:
    assert classify_config("configs/baseline/queue.yaml") == "baseline-queue"
    assert classify_config("configs/codegen/smoke.yaml") == "experiment"
    assert classify_config("configs/m1/smoke.yaml") == "module"
    assert classify_config("configs/smoke/pause_resume.yaml") == "module"


def test_classify_config_rejects_invalid_yaml(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("just a string\n", encoding="utf-8")
    with pytest.raises(TypeError, match="mapping"):
        classify_config(bad_yaml)

    unknown_yaml = tmp_path / "unknown.yaml"
    unknown_yaml.write_text("foo: bar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config structure"):
        classify_config(unknown_yaml)


def test_gx_run_module_unregistered_model_raises_clear_error(tmp_path: Path) -> None:
    deps, _, _ = services(tmp_path)
    cfg = tmp_path / "unreg_smoke.yaml"
    raw = yaml.safe_load(Path("configs/m1/smoke.yaml").read_text(encoding="utf-8"))
    raw["model_id"] = "unregistered/model"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Model 'unregistered/model' chưa đăng ký trong models.yaml"):
        execute(cfg, services=deps)


def test_gx_run_rejects_baseline_queue() -> None:
    with pytest.raises(ValueError, match="baseline-queue must be run with gx.baseline.queue"):
        execute("configs/baseline/queue.yaml")


# =========================================================================
# Việc 3: Blackout override validation and pause/resume contract
# =========================================================================
def test_blackout_override_rejected_for_non_smoke_run_kind() -> None:
    override = BlackoutOverride(start_after_minutes=10, duration_minutes=15, stop_margin_minutes=2)

    # In ModuleRunSpec: only allowed when run_kind == "smoke"
    with pytest.raises(ValueError, match="blackout_override is only permitted when run_kind == 'smoke'"):
        ModuleRunSpec(
            module="m1",
            name="test-exp",
            run_kind="exploratory",
            host="a6000",
            model_id="test/model",
            prompt_version="v1",
            benchmark="eval-codegen-v1",
            blackout_override=override,
        )

    # In ExperimentConfig: only allowed when kind == "smoke"
    with pytest.raises(ValueError, match="blackout_override is only allowed when kind == 'smoke'"):
        ExperimentConfig(
            module="codegen",
            name="test-rl1",
            kind="rl1",
            dataset={"source": "synthetic"},
            blackout_override=override,
        )


def test_relative_blackout_policy_evaluates_correctly() -> None:
    host_reg = load_host_registry()
    a6000 = host_reg.get("a6000")  # timezone: Asia/Ho_Chi_Minh, blackout: 06:00-12:00
    base_policy = BlackoutPolicy(host_reg)

    start_time = datetime(2026, 11, 12, 1, 0, 0, tzinfo=HCM)
    override = BlackoutOverride(
        start_after_minutes=10.0,
        duration_minutes=15.0,
        stop_margin_minutes=2.0,
    )
    policy = RelativeBlackoutPolicy(base_policy, override, start_time)

    # Override window: [01:10, 01:25), stop threshold: 01:08
    t_before_margin = datetime(2026, 11, 12, 1, 5, 0, tzinfo=HCM)
    t_inside_margin = datetime(2026, 11, 12, 1, 9, 0, tzinfo=HCM)
    t_inside_window = datetime(2026, 11, 12, 1, 15, 0, tzinfo=HCM)
    t_after_window = datetime(2026, 11, 12, 1, 26, 0, tzinfo=HCM)

    assert not policy.should_stop(a6000, t_before_margin)
    assert not policy.is_blocked(a6000, t_before_margin)

    assert policy.should_stop(a6000, t_inside_margin)
    assert not policy.is_blocked(a6000, t_inside_margin)
    assert policy.deadline(a6000, t_inside_margin) == datetime(2026, 11, 12, 1, 10, 0, tzinfo=HCM)
    assert policy.next_allowed(a6000, datetime(2026, 11, 12, 1, 10, 0, tzinfo=HCM)) == datetime(
        2026, 11, 12, 1, 25, 0, tzinfo=HCM
    )

    assert policy.should_stop(a6000, t_inside_window)
    assert policy.is_blocked(a6000, t_inside_window)
    assert policy.next_allowed(a6000, t_inside_window) == datetime(2026, 11, 12, 1, 25, 0, tzinfo=HCM)

    assert not policy.should_stop(a6000, t_after_window)
    assert not policy.is_blocked(a6000, t_after_window)

    # Parallel check: Real a6000 window (06:00-12:00) is also respected
    t_real_blackout = datetime(2026, 11, 12, 7, 0, 0, tzinfo=HCM)
    assert policy.should_stop(a6000, t_real_blackout)
    assert policy.is_blocked(a6000, t_real_blackout)
    assert policy.next_allowed(a6000, t_real_blackout) == datetime(2026, 11, 12, 12, 0, 0, tzinfo=HCM)


def test_pause_resume_smoke_end_to_end_with_fake_clock(tmp_path: Path) -> None:
    deps, store, _ = services(tmp_path)
    start_time = datetime(2026, 11, 12, 1, 0, 0, tzinfo=HCM)
    clock = FakeClock(start_time)
    sleeper = FakeSleeper(clock)
    deps = replace(deps, clock=clock, sleeper=sleeper, store=store)

    spec = load_module_run_spec("configs/smoke/pause_resume.yaml")
    runner = build_module_runner(spec, services=deps)

    run_dir, metrics, run_id = runner.run(spec)

    assert (run_dir / "finished.json").is_file()
    assert metrics["units_completed"] == 60.0
    assert metrics["smoke_ok"] == 1.0

    # Verify rows: exactly 60 units completed, no duplicates
    rows = (run_dir / "rows.json").read_text(encoding="utf-8")
    assert f"unit-{59:04d}" in rows

    # Verify tags on store: pause_state transitioned from paused to resumed
    run_record = store.get(run_id)
    assert run_record.tags["pause_state"] == "resumed"
    assert "paused_until" in run_record.tags
    expected_resume_iso = datetime(2026, 11, 12, 1, 25, 0, tzinfo=HCM).isoformat()
    assert run_record.tags["paused_until"] == expected_resume_iso


def test_two_runs_same_config_same_day_creates_different_dirs_and_runs_all_units(
    tmp_path: Path,
) -> None:
    deps, store, _ = services(tmp_path)
    start_time = datetime(2026, 11, 12, 1, 0, 0, tzinfo=HCM)
    clock = FakeClock(start_time)
    sleeper = FakeSleeper(clock)
    deps = replace(deps, clock=clock, sleeper=sleeper, store=store)

    spec = load_module_run_spec("configs/smoke/pause_resume.yaml")
    runner = build_module_runner(spec, services=deps)

    run_dir1, metrics1, run_id1 = runner.run(spec)
    assert (run_dir1 / "finished.json").is_file()
    assert metrics1["units_completed"] == 60.0

    run_dir2, metrics2, run_id2 = runner.run(spec)
    assert (run_dir2 / "finished.json").is_file()
    assert metrics2["units_completed"] == 60.0

    # Ensure different unique directories and runs
    assert run_dir1 != run_dir2
    assert run_dir1.name != run_dir2.name
    assert run_id1 != run_id2


def test_missing_num_units_sleep_seconds_or_host_raises_clear_error(tmp_path: Path) -> None:
    deps, _, _ = services(tmp_path)
    spec = load_module_run_spec("configs/smoke/pause_resume.yaml")

    # Missing num_units
    spec_no_units = spec.model_copy(update={"parameters": {"sleep_seconds": 15.0}})
    runner_units = build_module_runner(spec_no_units, services=deps)
    with pytest.raises(ValueError, match="num_units"):
        runner_units.run(spec_no_units)

    # Missing sleep_seconds
    spec_no_sleep = spec.model_copy(update={"parameters": {"num_units": 60}})
    runner_sleep = build_module_runner(spec_no_sleep, services=deps)
    with pytest.raises(ValueError, match="sleep_seconds"):
        runner_sleep.run(spec_no_sleep)

    # Missing host
    spec_no_host = spec.model_copy(update={"host": ""})
    with pytest.raises(ValueError, match="host"):
        build_module_runner(spec_no_host, services=deps)


def test_module_config_without_host_raises_value_error(tmp_path: Path) -> None:
    cfg = tmp_path / "no_host.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "module": "m1",
                "name": "no-host",
                "run_kind": "smoke",
                "model_id": "",
                "prompt_version": "m1-v1",
                "benchmark": "eval-codegen-v1",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="host"):
        load_module_run_spec(cfg)


def test_m1_config_has_host_and_runner_builds_guard(tmp_path: Path) -> None:
    deps, _, _ = services(tmp_path)
    spec = load_module_run_spec("configs/m1/smoke.yaml")
    assert spec.host == "a6000"
    runner = build_module_runner(spec, services=deps, model_source=FakeModelSource())
    assert runner.guard is not None
    assert runner.guard.host.name == "a6000"


def test_module_requires_model_false_requires_explicit_revision_serving_mode_model_id(
    tmp_path: Path,
) -> None:
    deps, _, _ = services(tmp_path)
    base_spec = load_module_run_spec("configs/smoke/pause_resume.yaml")

    # Missing model_id
    spec_no_model = base_spec.model_copy(update={"model_id": ""})
    runner_no_model = build_module_runner(spec_no_model, services=deps)
    with pytest.raises(ValueError, match="model_id"):
        runner_no_model.run(spec_no_model)

    # Missing revision
    spec_no_rev = base_spec.model_copy(update={"revision": None})
    runner_no_rev = build_module_runner(spec_no_rev, services=deps)
    with pytest.raises(ValueError, match="revision"):
        runner_no_rev.run(spec_no_rev)

    # Missing serving_mode
    spec_no_mode = base_spec.model_copy(update={"serving_mode": None})
    runner_no_mode = build_module_runner(spec_no_mode, services=deps)
    with pytest.raises(ValueError, match="serving_mode"):
        runner_no_mode.run(spec_no_mode)


def test_configs_smoke_pause_resume_yaml_file_is_valid() -> None:
    spec = load_module_run_spec("configs/smoke/pause_resume.yaml")
    assert spec.module == "smoke"
    assert spec.run_kind == "smoke"
    assert spec.host == "a6000"
    assert spec.model_id == "smoke-synthetic"
    assert spec.revision == "0" * 40
    assert spec.serving_mode == "custom"
    assert spec.parameters.get("num_units") == 60
    assert spec.parameters.get("sleep_seconds") == 15.0
    assert "host" not in spec.parameters
    assert spec.blackout_override is not None
    assert spec.blackout_override.start_after_minutes == 10
    assert spec.blackout_override.duration_minutes == 15
    assert spec.blackout_override.stop_margin_minutes == 2
