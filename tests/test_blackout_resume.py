import json
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import ClassVar
from zoneinfo import ZoneInfo

import pytest
import yaml

import gx.baseline.queue as queue_mod
from gx.baseline.queue import BaselineQueueServices, run_queue
from gx.baseline.types import Completion, Generation, Judgment, Language, Problem
from gx.baseline.types import TestCase as OfficialTest
from gx.blackout import BlackoutGuard, JsonStateStore, atomic_write_json
from gx.gpu import GpuBudget, GpuMonitor, GpuScheduler, GpuSnapshot
from gx.hosts import BlackoutPolicy, load_host_registry, should_stop
from gx.ports import Json, ResumableState
from gx.run import Services
from tests.fakes import FakeClock, FakeSleeper, services

HCM = ZoneInfo("Asia/Ho_Chi_Minh")


class FakeDetector:
    def vietnamese(self, text: str) -> bool:
        return True


class FakeManagedVllm:
    closed_count: ClassVar[int] = 0
    active_instances: ClassVar[list["FakeManagedVllm"]] = []
    executed_models: ClassVar[list[str]] = []
    finish_times: ClassVar[dict[str, datetime]] = {}
    clock: ClassVar[FakeClock | None] = None

    def __init__(
        self,
        resolved: Json,
        base: Path,
        adapter: Path | None,
        folder: Path,
        serving: Json,
        quantization: str,
        wait_for_capacity: Callable[[], GpuSnapshot] | None = None,
    ) -> None:
        self.repo = str(resolved["repo"])
        self.session_id = f"sess-{self.repo}"
        self.server_pid: int | None = 700001
        self._log_paths: list[Path] = []
        self.before_load = wait_for_capacity
        self.closed = False
        self._primed = False
        FakeManagedVllm.active_instances.append(self)

    @property
    def log_paths(self) -> tuple[Path, ...]:
        return tuple(self._log_paths)

    def begin_phase(self, folder: Path) -> None:
        return None

    def generate(self, prompt: str, settings: Generation) -> Completion:
        if not self._primed:
            self._primed = True
            if self.before_load is not None:
                self.before_load()
            if self.closed:
                raise RuntimeError("Cannot start vLLM on a closed session")
            FakeManagedVllm.executed_models.append(self.repo)
            if FakeManagedVllm.clock is not None and self.repo in FakeManagedVllm.finish_times:
                FakeManagedVllm.clock.set(FakeManagedVllm.finish_times[self.repo])
        payload = json.dumps(
            {"approach": "a", "idea": "i", "complexity": "O(1)", "concepts": [], "code": "AC"}
        )
        return Completion(payload, 32, 0.1, "", 2048)

    def close(self) -> None:
        self.closed = True
        FakeManagedVllm.closed_count += 1
        self.server_pid = None


class FakeBaselineHF:
    def __init__(self, token: str | None = None, *_args: object, **_kwargs: object) -> None:
        self.token = token

    def revision(self, repo: str) -> str:
        return "a" * 40

    def latest_revision(self, repo: str) -> str:
        return "c" * 40

    def rows(self, repo: str, revision: str, prefix: str) -> Iterator[Json]:
        return iter(())

    def resolve(self, repo: str, revision: str) -> Json:
        return {
            "repo": repo,
            "revision": revision,
            "license_record": {"license": "apache-2.0"},
        }

    def download(self, resolved: Json) -> tuple[Path, Path | None]:
        return Path("fake-model-dir"), None


class FakeDockerJudge:
    image_id = "sha256:fakejudge"

    def __init__(self, config: object = None) -> None:
        return None

    def evaluate(self, problem: Problem, code: str, language: Language) -> Judgment:
        return Judgment("AC", None)


class FakeGpuMonitor:
    def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
        return GpuSnapshot("RTX A6000", 49140, 45000, ())


def _make_queue_services(
    deps: Services,
    clock: FakeClock,
    sleeper: FakeSleeper,
    gpu_monitor: GpuMonitor | None = None,
) -> BaselineQueueServices:
    reg = load_host_registry()
    return BaselineQueueServices(
        services=deps,
        source=FakeBaselineHF("fake-token"),
        judge=FakeDockerJudge(),
        detector=FakeDetector(),
        gpu_monitor=gpu_monitor or FakeGpuMonitor(),
        sleeper=sleeper,
        clock=clock,
        host_registry=reg,
        serving_factory=FakeManagedVllm,
        guard_factory=lambda host, c, sl, tr, rid: BlackoutGuard(
            reg.get(host), BlackoutPolicy(reg), c, sl, tracking=tr, run_id=rid
        ),
    )


def _setup_queue_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Services, FakeClock, FakeSleeper]:
    deps, _store, hub = services(tmp_path)
    data_dir = tmp_path / "frozen_dataset"
    data_dir.mkdir(parents=True, exist_ok=True)
    problems = [
        Problem(
            id=f"{i}/A",
            contest_id=str(i),
            contest_start=1700000000,
            rating=800 if i < 14 else (1700 if i < 28 else 2200),
            statement="sum",
            time_limit=1.0,
            memory_limit=64,
            tests=[OfficialTest(input="1 2\n", output="3\n")],
            source_split="train",
        ).model_dump()
        for i in range(40)
    ]
    (data_dir / "problems.json").write_text(json.dumps(problems), encoding="utf-8")
    hub.snapshot_path = data_dir

    def fake_freeze(*args: object, **kwargs: object) -> Json:
        return {
            "source": {
                "seed": 42,
                "problem_source": "open-r1/verifiable-coding-problems-python_decontaminated",
                "problem_revision": "a" * 40,
                "submission_source": "MatrixStudio/Codeforces-Python-Submissions",
                "submission_revision": "b" * 40,
            },
            "codegen": {"source": "hf", "repo": "guidelet/eval-codegen", "revision": "d" * 40},
            "hint": {"source": "hf", "repo": "guidelet/eval-hint", "revision": "e" * 40},
        }

    monkeypatch.setattr(queue_mod, "judge_smoke", lambda judge: None)
    monkeypatch.setattr(queue_mod, "freeze_evaluations", fake_freeze)

    clock = FakeClock(datetime(2026, 11, 11, 5, 0, 0, tzinfo=HCM))
    sleeper = FakeSleeper(clock)
    FakeManagedVllm.closed_count = 0
    FakeManagedVllm.active_instances = []
    FakeManagedVllm.executed_models = []
    FakeManagedVllm.finish_times = {}
    FakeManagedVllm.clock = clock
    return deps, clock, sleeper


def _write_queue_config(
    tmp_path: Path, models: list[str], host: str = "a6000", resume_from: str | None = None
) -> Path:
    cfg: Json = {
        "kind": "baseline-queue",
        "seed": 42,
        "host": host,
        "report_branch": "baseline-reports",
        "source_revisions": {
            "open-r1/verifiable-coding-problems-python_decontaminated": "a" * 40,
            "MatrixStudio/Codeforces-Python-Submissions": "b" * 40,
        },
        "models": [
            {
                "module": "codegen",
                "repo": m,
                "size": "7B",
                "vram_budget_gb": 17,
                "serving": {"gpu_memory_utilization": 0.35, "max_num_seqs": 1},
            }
            for m in models
        ],
    }
    if resume_from is not None:
        cfg["resume_from"] = resume_from
    path = tmp_path / f"queue-{host}-{resume_from or 'fresh'}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_resumable_state_contract_and_atomic_write_preserves_old_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = tmp_path / "queue-state.json"
    store: ResumableState = JsonStateStore(state_path)
    assert not store.is_unit_completed("codegen:m1")
    store.mark_unit_completed("codegen:m1", {"module": "codegen", "model": "m1", "priority": 1})
    assert store.is_unit_completed("codegen:m1")
    store.mark_unit_completed("codegen:m1", {"module": "codegen", "model": "m1", "priority": 1})
    assert len(store.load_state()["results"]) == 1

    original = state_path.read_text(encoding="utf-8")

    def boom_replace(self: Path, target: Path) -> Path:
        raise OSError("simulated crash mid-write")

    monkeypatch.setattr(Path, "replace", boom_replace)
    with pytest.raises(OSError, match="simulated crash"):
        atomic_write_json(state_path, {"results": [{"corrupted": True}]})
    assert state_path.read_text(encoding="utf-8") == original


def test_queue_three_models_pauses_at_0535_releases_gpu_sleeps_until_1200_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deps, clock, sleeper = _setup_queue_env(tmp_path, monkeypatch)
    FakeManagedVllm.finish_times = {
        "org/m1": datetime(2026, 11, 11, 5, 20, 0, tzinfo=HCM),
        "org/m2": datetime(2026, 11, 11, 5, 35, 0, tzinfo=HCM),
        "org/m3": datetime(2026, 11, 11, 12, 15, 0, tzinfo=HCM),
    }
    config_path = _write_queue_config(tmp_path, ["org/m1", "org/m2", "org/m3"], host="a6000")
    reg = load_host_registry()
    queue_run = deps.store.create("baseline-queue", {})
    paused_tags_observed: list[dict[str, str]] = []
    orig_sleep = sleeper.sleep

    def recording_sleep(seconds: float) -> None:
        paused_tags_observed.append(dict(deps.store.get(queue_run.run_id).tags))
        orig_sleep(seconds)

    monkeypatch.setattr(sleeper, "sleep", recording_sleep)
    guard = BlackoutGuard(
        reg.get("a6000"),
        BlackoutPolicy(reg),
        clock,
        sleeper,
        tracking=deps.store,
        run_id=queue_run.run_id,
    )

    run_queue(
        config_path,
        queue_run.run_id,
        clock=clock,
        guard=guard,
        queue_services=_make_queue_services(deps, clock, sleeper),
    )

    assert sleeper.calls == [23100.0]
    assert len(paused_tags_observed) == 1
    assert paused_tags_observed[0]["pause_state"] == "paused"
    assert paused_tags_observed[0]["paused_until"] == "2026-11-11T12:00:00+07:00"
    assert deps.store.get(queue_run.run_id).tags["pause_state"] == "resumed"
    assert FakeManagedVllm.executed_models == ["org/m1", "org/m2", "org/m3"]
    assert FakeManagedVllm.closed_count >= 1
    saved = json.loads(
        (deps.runs / "baseline" / queue_run.run_id / "queue-state.json").read_text(encoding="utf-8")
    )
    assert [r["model"] for r in saved["results"]] == ["org/m1", "org/m2", "org/m3"]


def test_host_without_blackout_never_pauses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deps, clock, sleeper = _setup_queue_env(tmp_path, monkeypatch)
    clock.set(datetime(2026, 11, 11, 8, 0, 0, tzinfo=HCM))
    config_path = _write_queue_config(tmp_path, ["org/m1", "org/m2"], host="local")
    reg = load_host_registry()
    queue_run = deps.store.create("baseline-queue", {})
    guard = BlackoutGuard(
        reg.get("local"),
        BlackoutPolicy(reg),
        clock,
        sleeper,
        tracking=deps.store,
        run_id=queue_run.run_id,
    )
    run_queue(
        config_path,
        queue_run.run_id,
        clock=clock,
        guard=guard,
        queue_services=_make_queue_services(deps, clock, sleeper),
    )
    assert sleeper.calls == []
    assert FakeManagedVllm.executed_models == ["org/m1", "org/m2"]


def test_manual_resume_from_saved_state_only_runs_unfinished_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deps, clock, sleeper = _setup_queue_env(tmp_path, monkeypatch)
    first_run = deps.store.create("baseline-queue", {})
    first_cfg = _write_queue_config(tmp_path, ["org/m1", "org/m2"], host="local")
    reg = load_host_registry()
    guard1 = BlackoutGuard(reg.get("local"), BlackoutPolicy(reg), clock, sleeper)
    q_services = _make_queue_services(deps, clock, sleeper)
    run_queue(first_cfg, first_run.run_id, clock=clock, guard=guard1, queue_services=q_services)
    assert FakeManagedVllm.executed_models == ["org/m1", "org/m2"]

    FakeManagedVllm.executed_models = []
    second_run = deps.store.create("baseline-queue", {})
    resume_cfg = _write_queue_config(
        tmp_path, ["org/m1", "org/m2", "org/m3"], host="local", resume_from=first_run.run_id
    )
    guard2 = BlackoutGuard(reg.get("local"), BlackoutPolicy(reg), clock, sleeper)
    run_queue(resume_cfg, second_run.run_id, clock=clock, guard=guard2, queue_services=q_services)

    assert FakeManagedVllm.executed_models == ["org/m3"]
    second_folder = deps.runs / "baseline" / second_run.run_id
    state = json.loads((second_folder / "queue-state.json").read_text(encoding="utf-8"))
    assert [r["model"] for r in state["results"]] == ["org/m1", "org/m2", "org/m3"]
    assert (second_folder / "REPORT_BASELINE-01.md").is_file()
    assert (second_folder / "REPORT_BASELINE-02.md").is_file()
    assert (second_folder / "REPORT_BASELINE-03.md").is_file()


def test_gpu_busy_until_0540_pauses_until_1200_before_loading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deps, clock, sleeper = _setup_queue_env(tmp_path, monkeypatch)
    clock.set(datetime(2026, 11, 11, 4, 0, 0, tzinfo=HCM))

    class BusyUntil0540Monitor:
        def __init__(self) -> None:
            self.calls = 0

        def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
            self.calls += 1
            if self.calls == 1:
                clock.set(datetime(2026, 11, 11, 5, 40, 0, tzinfo=HCM))
                return GpuSnapshot("RTX A6000", 49140, 4000, ())
            return GpuSnapshot("RTX A6000", 49140, 45000, ())

    load_times: list[datetime] = []
    orig_generate = FakeManagedVllm.generate

    def record_load(self: FakeManagedVllm, prompt: str, settings: Generation) -> Completion:
        if not self._primed:
            load_times.append(clock.now())
        return orig_generate(self, prompt, settings)

    monkeypatch.setattr(FakeManagedVllm, "generate", record_load)
    config_path = _write_queue_config(tmp_path, ["org/m1"], host="a6000")
    reg = load_host_registry()
    queue_run = deps.store.create("baseline-queue", {})
    guard = BlackoutGuard(
        reg.get("a6000"),
        BlackoutPolicy(reg),
        clock,
        sleeper,
        tracking=deps.store,
        run_id=queue_run.run_id,
    )
    run_queue(
        config_path,
        queue_run.run_id,
        clock=clock,
        guard=guard,
        queue_services=_make_queue_services(deps, clock, sleeper, BusyUntil0540Monitor()),
    )
    # Must NOT load at 05:40; must pause until 12:00 first
    assert load_times == [datetime(2026, 11, 11, 12, 0, 0, tzinfo=HCM)]
    assert any(s >= 20000 for s in sleeper.calls)


def test_short_sleeper_loops_until_1200_and_exceeding_max_loops_raises() -> None:
    reg = load_host_registry()
    policy = BlackoutPolicy(reg)
    a6000 = reg.get("a6000")

    assert not should_stop(a6000, datetime(2026, 11, 11, 5, 29, 59, tzinfo=HCM), registry=reg)
    assert should_stop(a6000, datetime(2026, 11, 11, 5, 30, 0, tzinfo=HCM), registry=reg)
    assert should_stop(a6000, datetime(2026, 11, 11, 9, 0, 0, tzinfo=HCM), registry=reg)
    assert not should_stop("local", datetime(2026, 11, 11, 9, 0, 0, tzinfo=HCM), registry=reg)

    clock = FakeClock(datetime(2026, 11, 11, 5, 35, 0, tzinfo=HCM))

    class PartialSleeper:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def sleep(self, seconds: float) -> None:
            self.calls.append(seconds)
            if len(self.calls) == 1:
                clock.set(datetime(2026, 11, 11, 9, 0, 0, tzinfo=HCM))
            else:
                clock.set(clock.now() + timedelta(seconds=seconds))

    partial_sleeper = PartialSleeper()
    guard = BlackoutGuard(a6000, policy, clock, partial_sleeper)
    events: list[tuple[str, datetime]] = []
    assert guard.checkpoint(
        lambda: events.append(("save", clock.now())),
        lambda: events.append(("release", clock.now())),
        lambda: events.append(("reload", clock.now())),
    )
    assert len(partial_sleeper.calls) == 2
    assert clock.now() == datetime(2026, 11, 11, 12, 0, 0, tzinfo=HCM)
    assert events[-1] == ("reload", datetime(2026, 11, 11, 12, 0, 0, tzinfo=HCM))

    stuck_clock = FakeClock(datetime(2026, 11, 11, 8, 0, 0, tzinfo=HCM))
    noop_sleeper = FakeSleeper(None)  # Does not advance clock
    limited_guard = BlackoutGuard(a6000, policy, stuck_clock, noop_sleeper, max_loops=3)
    with pytest.raises(RuntimeError, match="exceeded 3 sleep iterations"):
        limited_guard.checkpoint(lambda: None, lambda: None, lambda: None)
    assert len(noop_sleeper.calls) == 3


def test_wait_discards_stale_snapshot_after_pause_and_before_load_pause_leaves_no_orphan_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gx.composition as comp_mod
    from gx.composition import default_baseline_queue_services

    reg = load_host_registry()
    policy = BlackoutPolicy(reg)
    a6000 = reg.get("a6000")
    clock = FakeClock(datetime(2026, 11, 11, 5, 20, 0, tzinfo=HCM))
    sleeper = FakeSleeper(clock)

    deps_comp, _, _ = services(tmp_path)
    monkeypatch.setattr(comp_mod, "default_services", lambda: deps_comp)
    monkeypatch.setattr(comp_mod, "hf_token", lambda: "fake-token")
    monkeypatch.setattr(comp_mod, "default_gpu_monitor", lambda commands=None: FakeGpuMonitor())
    monkeypatch.setattr(comp_mod, "default_sleeper", lambda: sleeper)
    import gx.adapters.baseline as bl_adapter_mod
    import gx.adapters.baseline_hf as bl_hf_mod

    monkeypatch.setattr(bl_hf_mod, "BaselineHF", FakeBaselineHF)
    monkeypatch.setattr(bl_adapter_mod, "DockerJudge", FakeDockerJudge)
    monkeypatch.setattr(bl_adapter_mod, "LinguaDetector", FakeDetector)
    built_qs = default_baseline_queue_services(
        clock=clock, storage_root=str(tmp_path / "storage"), host="a6000"
    )
    assert built_qs.services is deps_comp and built_qs.clock is clock

    class StaleAfterPauseMonitor:
        def __init__(self) -> None:
            self.calls = 0

        def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
            self.calls += 1
            if self.calls == 1:
                # Ready before pause, but clock reaches 05:35 before wait() returns
                clock.set(datetime(2026, 11, 11, 5, 35, 0, tzinfo=HCM))
                return GpuSnapshot("RTX A6000", 49140, 44000, ())
            if self.calls == 2:
                # Immediately after pause at 12:00, GPU has insufficient VRAM
                return GpuSnapshot("RTX A6000", 49140, 4000, ())
            return GpuSnapshot("RTX A6000", 49140, 46000, ())

    monitor = StaleAfterPauseMonitor()
    guard = BlackoutGuard(a6000, policy, clock, sleeper)
    sched = GpuScheduler(
        monitor,
        sleeper,
        poll_seconds=10,
        before_poll=lambda: guard.checkpoint(lambda: None, lambda: None, lambda: None),
    )
    snap = sched.wait(GpuBudget(vram_budget_gb=17))
    # Must NOT return the stale 44000 MiB snapshot from call 1; must wait until call 3 (46000 MiB)
    assert monitor.calls == 3 and snap.free_mib == 46000
    assert sleeper.calls == [23100.0, 10.0]

    # B1c: pause occurs specifically inside ManagedVllm.before_load (not in outer scheduler.wait)
    deps, q_clock, q_sleeper = _setup_queue_env(tmp_path, monkeypatch)
    q_clock.set(datetime(2026, 11, 11, 5, 20, 0, tzinfo=HCM))

    class PauseOnSecondWaitMonitor:
        def __init__(self) -> None:
            self.calls = 0

        def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
            self.calls += 1
            if self.calls == 2:
                # Inside before_load: clock enters stop margin (05:35)
                q_clock.set(datetime(2026, 11, 11, 5, 35, 0, tzinfo=HCM))
            return GpuSnapshot("RTX A6000", 49140, 45000, ())

    cfg = _write_queue_config(tmp_path, ["org/m1"], host="a6000")
    q_run = deps.store.create("baseline-queue", {})
    q_guard = BlackoutGuard(
        a6000, policy, q_clock, q_sleeper, tracking=deps.store, run_id=q_run.run_id
    )
    run_queue(
        cfg,
        q_run.run_id,
        clock=q_clock,
        guard=q_guard,
        queue_services=_make_queue_services(deps, q_clock, q_sleeper, PauseOnSecondWaitMonitor()),
    )
    assert q_sleeper.calls == [23100.0]
    assert FakeManagedVllm.executed_models == ["org/m1"]
    assert len(FakeManagedVllm.active_instances) == 1
    assert all(inst.server_pid is None for inst in FakeManagedVllm.active_instances)
