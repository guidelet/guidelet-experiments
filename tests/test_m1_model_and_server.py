"""Tests for M1 model registry, generation config, GPU budget, and server lifecycle."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml
from pydantic import ValidationError

from gx.baseline.types import Completion, Generation
from gx.blackout import BlackoutGuard, RelativeBlackoutPolicy
from gx.config import BlackoutOverride, resolve_config_strategy
from gx.framework.metrics import default_metric_registry
from gx.framework.models import ModelEntry, load_model_registry
from gx.framework.runner import (
    ModuleRegistry,
    ModuleRunner,
    load_module_run_spec,
)
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.modules.m1 import M1ModuleExecutor, _parse_generation
from gx.modules.m1 import register as register_m1
from gx.modules.m1.metrics import register_m1_metrics
from gx.ports import GpuSnapshot
from tests.fakes import FakeClock, FakeModelSource, FakeSleeper, services
from tests.test_kc5_framework import FakeM1Inference, FakeM1Judge, make_fake_problems

HCM = ZoneInfo("Asia/Ho_Chi_Minh")


class FakeModelServer:
    def __init__(self) -> None:
        self.started_count = 0
        self.stopped_count = 0
        self.closed_count = 0
        self.is_running = False
        self.log: list[str] = []

    @property
    def start_gpu_snapshot(self) -> GpuSnapshot | None:
        return GpuSnapshot("Fake GPU", 49140.0, 42000.0, ())

    def start(self) -> None:
        self.started_count += 1
        self.is_running = True
        self.log.append("start")

    def stop(self) -> None:
        self.stopped_count += 1
        self.is_running = False
        self.log.append("stop")

    def close(self) -> None:
        self.closed_count += 1
        self.stop()
        self.log.append("close")


# =========================================================================
# Việc 1: Model registry & ModelEntry fields
# =========================================================================
def test_models_registry_reads_model_and_validates_fields(tmp_path: Path) -> None:
    registry = load_model_registry("configs/models.yaml")
    assert "Qwen/Qwen2.5-Coder-7B-Instruct" in registry.names()
    entry = registry.get("Qwen/Qwen2.5-Coder-7B-Instruct")
    assert entry.revision == "c03e6d358207e414f1eca0bb1891e29f1db0e242"
    assert entry.quantization == "none"
    assert entry.dtype == "bfloat16"
    assert entry.serving_mode == "vllm"

    # Missing dtype -> ValidationError
    with pytest.raises(ValidationError):
        ModelEntry(
            model_id="org/m",
            revision="a" * 40,
            serving_mode="vllm",
            quantization="none",
        )  # type: ignore[call-arg]

    # Invalid dtype -> ValidationError
    with pytest.raises(ValidationError):
        ModelEntry(
            model_id="org/m",
            revision="a" * 40,
            serving_mode="vllm",
            quantization="none",
            dtype="int8",  # type: ignore[arg-type]
        )

    # Missing quantization -> ValidationError
    with pytest.raises(ValidationError):
        ModelEntry(
            model_id="org/m",
            revision="a" * 40,
            serving_mode="vllm",
            dtype="bfloat16",
        )  # type: ignore[call-arg]

    # Invalid revision (not 40 hex) -> ValueError
    with pytest.raises(ValueError, match="40-character"):
        ModelEntry(
            model_id="org/m",
            revision="not-a-40-hex-revision",
            serving_mode="vllm",
            quantization="none",
            dtype="bfloat16",
        )


# =========================================================================
# Việc 2: Smoke spec generation config
# =========================================================================
def test_smoke_spec_loads_full_generation_and_rejects_missing_keys(tmp_path: Path) -> None:
    spec = load_module_run_spec("configs/m1/smoke.yaml")
    assert spec.model_id == "Qwen/Qwen2.5-Coder-7B-Instruct"
    gen = _parse_generation(spec)
    assert gen.temperature == 0.7
    assert gen.top_p == 0.8
    assert gen.top_k == 20
    assert gen.repetition_penalty == 1.1
    assert gen.max_tokens == 4096
    assert gen.seed == 42

    # Reject missing or empty generation keys
    for key in ("temperature", "top_p", "top_k", "repetition_penalty", "max_tokens", "seed"):
        bad_gen = dict(spec.generation)
        del bad_gen[key]
        bad_spec = spec.model_copy(update={"generation": bad_gen})
        with pytest.raises(ValueError, match="Missing or undecided generation parameter"):
            _parse_generation(bad_spec)


# =========================================================================
# Việc 3: GPU budget for module config
# =========================================================================
def test_gpu_budget_required_for_module_and_gpu_wait_resolves_budget(tmp_path: Path) -> None:
    # requires_model=True missing gpu -> clear error when building runner or checking budget
    no_gpu_cfg = tmp_path / "no_gpu.yaml"
    raw = yaml.safe_load(Path("configs/m1/smoke.yaml").read_text(encoding="utf-8"))
    del raw["gpu"]
    no_gpu_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    deps, _, _ = services(tmp_path)
    spec_no_gpu = load_module_run_spec(no_gpu_cfg)
    from gx.composition import build_module_runner

    with pytest.raises(ValueError, match="Missing required 'gpu' budget"):
        build_module_runner(spec_no_gpu, services=deps)

    # requires_model=False (smoke) without gpu -> succeeds
    smoke_spec = load_module_run_spec("configs/smoke/pause_resume.yaml")
    assert smoke_spec.gpu is None

    # ModuleConfigStrategy.gpu_budget returns declared budget
    from gx.composition import resolve_config_strategy_with_modules

    strategy_m1, path_m1, raw_m1 = resolve_config_strategy_with_modules("configs/m1/smoke.yaml")
    budget_m1 = strategy_m1.gpu_budget(path_m1, raw_m1)
    assert budget_m1.vram_budget_gb == 17.0

    # ModuleConfigStrategy.gpu_budget raises when required model has no gpu budget
    strategy_no_gpu, path_no_gpu, raw_no_gpu = resolve_config_strategy_with_modules(no_gpu_cfg)
    with pytest.raises(ValueError, match="requires model but has no 'gpu' budget"):
        strategy_no_gpu.gpu_budget(path_no_gpu, raw_no_gpu)

    # ModuleConfigStrategy.gpu_budget returns 0 for smoke without gpu
    strategy_smoke, path_smoke, raw_smoke = resolve_config_strategy_with_modules(
        "configs/smoke/pause_resume.yaml"
    )
    budget_smoke = strategy_smoke.gpu_budget(path_smoke, raw_smoke)
    assert budget_smoke.vram_budget_gb == 0


# =========================================================================
# Việc 4: Serving validation, lifecycle, and wrap_runner
# =========================================================================
def test_missing_serving_keys_or_storage_root_raises_error(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_serving.yaml"
    raw = yaml.safe_load(Path("configs/m1/smoke.yaml").read_text(encoding="utf-8"))
    deps, _, _ = services(tmp_path)
    from gx.composition import build_module_runner

    # Missing serving key in spec.serving checked at build_module_runner
    for key in ("gpu_memory_utilization", "max_num_seqs", "max_model_len", "sampler_backend"):
        broken = dict(raw)
        broken["serving"] = dict(raw["serving"])
        del broken["serving"][key]
        bad_cfg.write_text(yaml.safe_dump(broken), encoding="utf-8")
        spec_bad = load_module_run_spec(bad_cfg)
        with pytest.raises(ValueError, match="Missing required serving key"):
            build_module_runner(spec_bad, services=deps)

    # Non-absolute storage_root
    broken_root = dict(raw)
    broken_root["storage_root"] = "relative/path"
    bad_cfg.write_text(yaml.safe_dump(broken_root), encoding="utf-8")
    spec_broken = load_module_run_spec(bad_cfg)
    with pytest.raises(ValueError, match="absolute 'storage_root'"):
        build_module_runner(spec_broken, services=deps)


def test_server_lifecycle_starts_before_units_and_stops_at_finish(tmp_path: Path) -> None:
    deps, _store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "smoke_dataset_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    fake_problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in fake_problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    fake_server = FakeModelServer()
    spec = load_module_run_spec("configs/m1/smoke.yaml")
    spec = spec.model_copy(update={"dataset_path": str(snapshot_dir), "max_problems": 2})

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    mod_reg = ModuleRegistry()
    register_m1(
        mod_reg,
        executor_factory=lambda _spec, svc: M1ModuleExecutor(
            svc, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg
        ),
    )
    models = load_model_registry("configs/models.yaml")

    runner = ModuleRunner(deps, mod_reg, models=models, server=fake_server)
    assert fake_server.started_count == 0
    assert fake_server.stopped_count == 0
    assert fake_server.closed_count == 0

    run_dir, _metrics, _ = runner.run(spec)
    assert fake_server.started_count == 1
    assert fake_server.stopped_count == 1
    assert fake_server.closed_count == 1
    assert fake_server.log == ["start", "stop", "close"]
    assert not fake_server.is_running
    assert (run_dir / "finished.json").is_file()
    assert not fake_server.is_running
    assert (run_dir / "finished.json").is_file()


def test_server_lifecycle_pause_stops_server_and_resume_restarts(tmp_path: Path) -> None:
    deps, store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "smoke_dataset_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    fake_problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in fake_problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    start_time = datetime(2026, 11, 12, 1, 0, 0, tzinfo=HCM)
    clock = FakeClock(start_time)
    sleeper = FakeSleeper(clock)
    from dataclasses import replace

    deps = replace(deps, clock=clock, sleeper=sleeper, store=store)

    host_reg = load_host_registry()
    a6000 = host_reg.get("a6000")
    base_policy = BlackoutPolicy(host_reg)
    override = BlackoutOverride(start_after_minutes=10, duration_minutes=15, stop_margin_minutes=2)
    policy = RelativeBlackoutPolicy(base_policy, override, start_time)
    guard = BlackoutGuard(a6000, policy, clock, sleeper, tracking=store)

    fake_server = FakeModelServer()
    spec = load_module_run_spec("configs/m1/smoke.yaml")
    spec = spec.model_copy(
        update={
            "dataset_path": str(snapshot_dir),
            "max_problems": 4,
            "checkpoint_every": 2,
            "blackout_override": override,
        }
    )

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    mod_reg = ModuleRegistry()

    # Step clock forward at unit 2 to trigger pause
    unit_counter = 0

    class PausingInference(FakeM1Inference):
        def generate(self, prompt: str, settings: Generation) -> Completion:
            nonlocal unit_counter
            unit_counter += 1
            if unit_counter == 2:
                from datetime import timedelta

                clock.set(clock.now() + timedelta(minutes=10))  # advance 10 mins into pause window
            return super().generate(prompt, settings)

    register_m1(
        mod_reg,
        executor_factory=lambda _spec, svc: M1ModuleExecutor(
            svc, PausingInference(), FakeM1Judge(), metric_registry=metric_reg
        ),
    )
    models = load_model_registry("configs/models.yaml")

    runner = ModuleRunner(deps, mod_reg, models=models, guard=guard, server=fake_server)
    run_dir, _, _ = runner.run(spec)

    # Started once at beginning, stopped at pause, restarted at reload, closed at finish
    assert fake_server.started_count == 2
    assert fake_server.stopped_count == 2
    assert fake_server.closed_count == 1
    assert fake_server.log == ["start", "stop", "start", "stop", "close"]
    assert not fake_server.is_running
    assert (run_dir / "finished.json").is_file()


def test_server_start_timeout_stops_process_and_marks_tracker_failed(tmp_path: Path) -> None:
    deps, store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "smoke_dataset_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    fake_problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in fake_problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    class TimeoutFakeServer:
        def __init__(self) -> None:
            self.process_stopped = False
            self.closed = False

        @property
        def start_gpu_snapshot(self) -> GpuSnapshot | None:
            return None

        def start(self) -> None:
            # Simulate timeout in start: process stopped and ModelFailure raised
            self.stop()
            raise RuntimeError("vLLM model load exceeded 1800 seconds")

        def stop(self) -> None:
            self.process_stopped = True

        def close(self) -> None:
            self.closed = True
            self.stop()

    fake_server = TimeoutFakeServer()
    spec = load_module_run_spec("configs/m1/smoke.yaml")
    spec = spec.model_copy(update={"dataset_path": str(snapshot_dir), "max_problems": 2})

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    mod_reg = ModuleRegistry()
    register_m1(
        mod_reg,
        executor_factory=lambda _spec, svc: M1ModuleExecutor(
            svc, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg
        ),
    )
    models = load_model_registry("configs/models.yaml")
    runner = ModuleRunner(deps, mod_reg, models=models, server=fake_server)

    with pytest.raises(RuntimeError, match="exceeded 1800 seconds"):
        runner.run(spec)

    assert fake_server.process_stopped is True
    assert fake_server.closed is True
    runs = store.list_runs()
    assert len(runs) >= 1
    assert runs[-1].status == "FAILED"


def test_m1_executor_uses_server_for_generation_and_records_peak_vram(tmp_path: Path) -> None:
    deps, _store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "smoke_dataset_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    fake_problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in fake_problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    class GeneratingFakeServer:
        def __init__(self) -> None:
            self.generate_calls = 0

        @property
        def start_gpu_snapshot(self) -> GpuSnapshot | None:
            return GpuSnapshot("Fake GPU", 49140.0, 42000.0, ())

        def start(self) -> None: ...
        def stop(self) -> None: ...
        def close(self) -> None: ...

        def generate(self, prompt: str, settings: Generation) -> Completion:
            self.generate_calls += 1
            return Completion(
                text="print('hello')\n",
                tokens=8,
                seconds=0.2,
                peak_vram_mib=16384.0,
            )

    server = GeneratingFakeServer()
    from gx.ports import ServingInference

    assert isinstance(server, ServingInference)
    spec = load_module_run_spec("configs/m1/smoke.yaml")
    spec = spec.model_copy(update={"dataset_path": str(snapshot_dir), "max_problems": 2})

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    mod_reg = ModuleRegistry()
    from gx.composition import m1_module_executor

    register_m1(
        mod_reg,
        executor_factory=lambda spec, svc, srv=None: m1_module_executor(
            spec, svc, server=srv, judge=FakeM1Judge()
        ),
    )
    models = load_model_registry("configs/models.yaml")

    runner = ModuleRunner(deps, mod_reg, models=models, server=server)
    run_dir, metrics, _ = runner.run(spec)

    assert server.generate_calls == 2
    assert metrics["peak_vram_mib"] == 16384.0
    rows_data = json.loads((run_dir / "rows.json").read_text(encoding="utf-8"))
    for row in rows_data["rows"]:
        assert row["peak_vram_mib"] == 16384.0


def test_wrap_runner_bọc_sg_docker_cho_config_co_serving() -> None:
    strategy_m1, _, _ = resolve_config_strategy("configs/m1/smoke.yaml")
    cmd_m1 = strategy_m1.wrap_runner(
        ["bash", "scripts/unit_run.sh", "configs/m1/smoke.yaml", "run123"]
    )
    assert cmd_m1[0] == "sg"
    assert cmd_m1[1] == "docker"
    assert cmd_m1[2] == "-c"
    assert "bash scripts/unit_run.sh configs/m1/smoke.yaml run123" in cmd_m1[3]

    # Smoke config lacks 'serving' -> returns command untouched
    strategy_smoke, _, _ = resolve_config_strategy("configs/smoke/pause_resume.yaml")
    cmd_smoke = strategy_smoke.wrap_runner(
        ["bash", "scripts/unit_run.sh", "configs/smoke/pause_resume.yaml", "run456"]
    )
    assert cmd_smoke == ["bash", "scripts/unit_run.sh", "configs/smoke/pause_resume.yaml", "run456"]


def test_build_module_runner_downloads_via_model_source_and_not_hub_snapshot(tmp_path: Path) -> None:
    from gx.adapters.baseline_serving import ManagedVllm
    from gx.composition import build_module_runner

    deps, _, hub = services(tmp_path)
    model_dir = tmp_path / "downloaded_weights"
    model_dir.mkdir(parents=True, exist_ok=True)
    fake_source = FakeModelSource(base_path=model_dir)

    spec = load_module_run_spec("configs/m1/smoke.yaml")
    runner = build_module_runner(spec, services=deps, model_source=fake_source)

    # Verify ModelSource was invoked with model_id and pinned revision
    assert fake_source.resolved_calls == ["Qwen/Qwen2.5-Coder-7B-Instruct"]
    assert len(fake_source.download_calls) == 1
    downloaded = fake_source.download_calls[0]
    assert downloaded["repo"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert downloaded["revision"] == "c03e6d358207e414f1eca0bb1891e29f1db0e242"

    # Hub.snapshot was NOT called for model
    assert all(repo != "Qwen/Qwen2.5-Coder-7B-Instruct" for repo, _ in hub.snapshot_calls)

    # Server was created with the downloaded model base
    assert isinstance(runner.server, ManagedVllm)
    assert runner.server.base == model_dir
    assert runner.server.adapter is None


def test_fake_hub_snapshot_rejects_registered_model(tmp_path: Path) -> None:
    _, _, hub = services(tmp_path)
    with pytest.raises(ValueError, match="FakeHub.snapshot called for model repo"):
        hub.snapshot("Qwen/Qwen2.5-Coder-7B-Instruct", "c03e6d358207e414f1eca0bb1891e29f1db0e242")


def test_m1_dataset_repo_uses_hub_snapshot(tmp_path: Path) -> None:
    deps, _, hub = services(tmp_path)
    snapshot_dir = tmp_path / "dataset_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    fake_problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in fake_problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    spec = load_module_run_spec("configs/m1/smoke.yaml")
    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    executor = M1ModuleExecutor(
        deps, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg
    )
    units = executor.load_units(spec, tmp_path / "run")
    assert len(units) == 3
    # Hub.snapshot WAS called for dataset
    assert ("guidelet/eval-codegen-v1", "c68defd4142fc5461199e1179f2559b4ae47b1ec") in hub.snapshot_calls

