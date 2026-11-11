"""Tests for smoke execution wiring: tracking flags, module config execution, and blackout override pause/resume."""

import io
import tarfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

from gx.blackout import BlackoutGuard, BlackoutOverride, JsonStateStore, RelativeBlackoutPolicy
from gx.composition import build_module_runner
from gx.config import (
    ExperimentConfig,
    classify_config,
)
from gx.framework.runner import (
    ModuleRunSpec,
    load_module_run_spec,
)
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.ops import launch
from gx.run import execute
from tests.fakes import FakeClock, FakeSleeper, FakeStore, services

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
        tracking=store,
        commands=cmds_a,
        clock=ALLOWED_CLOCK,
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
        tracking=store,
        commands=cmds_b,
        clock=ALLOWED_CLOCK,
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
    # m1/smoke.yaml has model_id: "" which is not registered in configs/models.yaml
    deps, _, _ = services(tmp_path)
    with pytest.raises(ValueError, match="Model '' chưa đăng ký trong models.yaml"):
        execute("configs/m1/smoke.yaml", services=deps)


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
    host_reg = load_host_registry()
    a6000 = host_reg.get("a6000")

    # Spec: 4 units, each takes 2.0 seconds.
    # Override: starts at +6s (01:00:06), lasts 12s (until 01:00:18), margin 3s (threshold 01:00:03).
    # Unit 0: starts at 01:00:00 -> finishes at 01:00:02. Checkpoint at 01:00:00 does not stop.
    # Unit 1: starts at 01:00:02 -> finishes at 01:00:04. Checkpoint at 01:00:02 does not stop.
    # Unit 2: checkpoint at 01:00:04 -> inside stop margin! Pauses until 01:00:18.
    #         FakeSleeper sleeps 14s, clock advances to 01:00:18. Resumes!
    #         Unit 2 finishes at 01:00:20.
    # Unit 3: starts at 01:00:20 -> finishes at 01:00:22.
    spec = ModuleRunSpec(
        module="smoke",
        name="pause-resume",
        run_kind="smoke",
        prompt_version="smoke-v1",
        benchmark="smoke-units",
        model_id="synthetic",
        revision="0" * 40,
        serving_mode="synthetic",
        parameters={"num_units": 4, "sleep_seconds": 2.0},
        checkpoint_every=1,
        enabled_modules=["smoke"],
        publish_catalog=False,
        blackout_override=BlackoutOverride(
            start_after_minutes=0.1,  # 6 seconds
            duration_minutes=0.2,     # 12 seconds
            stop_margin_minutes=0.05, # 3 seconds
        ),
    )

    override_policy = RelativeBlackoutPolicy(
        BlackoutPolicy(host_reg), spec.blackout_override, start_time
    )
    guard = BlackoutGuard(
        a6000,
        override_policy,
        clock,
        sleeper,
        tracking=store,
    )

    deps = replace(deps, clock=clock, sleeper=sleeper, store=store)
    runner = build_module_runner(spec, services=deps)
    runner.guard = guard

    run_dir, metrics, run_id = runner.run(spec)

    assert (run_dir / "finished.json").is_file()
    assert metrics["units_completed"] == 4.0
    assert metrics["smoke_ok"] == 1.0

    # Verify tags on store: pause_state transitioned from paused to resumed
    run_record = store.get(run_id)
    assert run_record.tags["pause_state"] == "resumed"
    assert "paused_until" in run_record.tags
    expected_resume_iso = datetime(2026, 11, 12, 1, 0, 18, tzinfo=HCM).isoformat()
    assert run_record.tags["paused_until"] == expected_resume_iso

    # Verify resume idempotency: re-running with existing state store does not re-execute units
    state_store = JsonStateStore(run_dir / "resume_state.json")
    for i in range(4):
        assert state_store.is_unit_completed(f"unit-{i:04d}")

    # Reset sleeper call count
    sleeper.calls.clear()
    _run_dir2, metrics2, _ = runner.run(spec, run_dir=run_dir, state_store=state_store)
    assert metrics2["units_completed"] == 4.0
    # No additional sleep calls occurred because all units were loaded from state
    assert len(sleeper.calls) == 0


def test_configs_smoke_pause_resume_yaml_file_is_valid() -> None:
    spec = load_module_run_spec("configs/smoke/pause_resume.yaml")
    assert spec.module == "smoke"
    assert spec.run_kind == "smoke"
    assert spec.blackout_override is not None
    assert spec.blackout_override.start_after_minutes == 10
    assert spec.blackout_override.duration_minutes == 15
    assert spec.blackout_override.stop_margin_minutes == 2
