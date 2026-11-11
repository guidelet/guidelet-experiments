import subprocess
from pathlib import Path

import pytest
import yaml

from gx.adapters.baseline_serving import classify_failure, own_vram_mib
from gx.adapters.gpu import NvidiaGpuMonitor
from gx.adapters.owned_process import stop_owned_process
from gx.baseline.queue import QueueConfig
from gx.gpu import GpuBudget, GpuScheduler, GpuSnapshot, capacity_available


class FakeMonitor:
    def __init__(self, snapshots: list[GpuSnapshot]) -> None:
        self.values = iter(snapshots)
        self.calls = 0

    def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
        self.calls += 1
        return next(self.values)


class FakeSleeper:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.calls.append(seconds)


def test_enough_free_with_unknown_process_does_not_wait() -> None:
    snapshot = GpuSnapshot("RTX A6000", 49140, 20289, (534953,))
    sleeper = FakeSleeper()
    actual = GpuScheduler(FakeMonitor([snapshot]), sleeper).wait(GpuBudget(vram_budget_gb=17))
    assert actual == snapshot and sleeper.calls == []


def test_insufficient_memory_queues_until_free_without_exit_or_signals() -> None:
    low = GpuSnapshot("RTX A6000", 49140, 16000, (534953, 999))
    enough = GpuSnapshot("RTX A6000", 49140, 20289, (534953,))
    sleeper = FakeSleeper()
    monitor = FakeMonitor([low, low, enough])
    assert GpuScheduler(monitor, sleeper).wait(GpuBudget(vram_budget_gb=17)) == enough
    assert sleeper.calls == [10, 10] and monitor.calls == 3


def test_large_model_waits_for_protected_job_to_finish_even_if_capacity_available() -> None:
    busy = GpuSnapshot("RTX A6000", 49140, 46000, (), (534953,))
    done = GpuSnapshot("RTX A6000", 49140, 46000, (999,))
    sleeper = FakeSleeper()
    assert (
        GpuScheduler(FakeMonitor([busy, done]), sleeper).wait(
            GpuBudget(vram_budget_gb=44, wait_for_pids=[534953])
        )
        == done
    )
    assert sleeper.calls == [10]


def test_vram_metric_excludes_foreign_processes() -> None:
    output = "534953, 28510\n600001, 10000\n600002, 7000\n999, 100\n"
    assert own_vram_mib(output, {600001, 600002}) == 17000


class FakeCommands:
    def __init__(self) -> None:
        self.values = iter(["RTX A6000, 49140, 46000", "999", "534953"])
        self.calls: list[list[str]] = []

    def output(self, args: list[str], cwd: Path | None = None) -> str:
        self.calls.append(args)
        return next(self.values)

    def run_unchecked(self, args: list[str], cwd: Path | None = None) -> tuple[int, str]:
        return 0, self.output(args, cwd)


def test_pid_liveness_is_read_only_and_not_confused_with_gpu_context() -> None:
    commands = FakeCommands()
    snapshot = NvidiaGpuMonitor(commands).snapshot((534953,))
    assert snapshot.compute_pids == (999,)
    assert snapshot.watched_alive_pids == (534953,)
    assert not capacity_available(snapshot, GpuBudget(vram_budget_gb=44, wait_for_pids=[534953]))
    assert [call[0] for call in commands.calls] == ["nvidia-smi", "nvidia-smi", "ps"]


@pytest.mark.parametrize(
    "message,kind",
    [
        ("torch.OutOfMemoryError: CUDA out of memory", "GPU_OOM"),
        ("No available memory for the cache blocks", "KV_CACHE_INSUFFICIENT"),
        ("KV cache is insufficient for max model length", "KV_CACHE_INSUFFICIENT"),
        ("KV cache initialized; unsupported operator", "MODEL_FAILURE"),
    ],
)
def test_load_failure_reason_preserved_without_reducing_tokens(message: str, kind: str) -> None:
    assert classify_failure(message) == kind


class FakeProcess:
    def __init__(self, pid: int, timeout: bool = False) -> None:
        self.pid, self.timeout = pid, timeout

    def wait(self, timeout: float | None = None) -> int:
        if self.timeout and timeout is not None:
            raise subprocess.TimeoutExpired("owned-server", timeout)
        return 0


def test_oom_cleanup_only_signals_our_group_and_never_protected_pid() -> None:
    signals: list[tuple[int, str]] = []
    stop_owned_process(
        FakeProcess(600001, timeout=True),
        {534953},
        lambda pid: signals.append((pid, "TERM")),
        lambda pid: signals.append((pid, "KILL")),
    )
    assert signals == [(600001, "TERM"), (600001, "KILL")]
    signals.clear()
    with pytest.raises(RuntimeError):
        stop_owned_process(
            FakeProcess(534953),
            {534953},
            lambda pid: signals.append((pid, "TERM")),
            lambda pid: signals.append((pid, "KILL")),
        )
    assert signals == []


def test_shared_queue_budgets_and_large_job_guard() -> None:
    config = QueueConfig.model_validate(
        yaml.safe_load(Path("configs/baseline/queue.yaml").read_text(encoding="utf-8"))
    )
    for entry in config.models[:8]:
        assert entry.gpu_shared and entry.vram_budget_gb == 17
        assert entry.serving["gpu_memory_utilization"] == 0.35
        assert entry.serving["max_num_seqs"] == 1
        assert float(entry.serving["gpu_memory_utilization"]) * 49140 <= entry.required_mib
    assert all(e.quantization == "fp8" for e in config.models if e.repo == "Qwen/Qwen3.5-9B")
    for entry in config.models[8:]:
        assert entry.wait_for_pids == [534953] and entry.vram_budget_gb == 44
    deploy = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")
    assert "gpu-check" not in deploy


def test_native_sampler_only_changes_owned_child_environment() -> None:
    from gx.adapters.baseline_serving import serving_process_env

    inherited = {"PATH": "/usr/bin", "VLLM_USE_FLASHINFER_SAMPLER": "1"}
    child = serving_process_env({"sampler_backend": "pytorch"}, inherited)
    assert child["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert inherited["VLLM_USE_FLASHINFER_SAMPLER"] == "1"
    assert child["PATH"] == inherited["PATH"]
    assert serving_process_env({}, inherited) == inherited
    queue = QueueConfig.model_validate(
        yaml.safe_load(Path("configs/baseline/queue.yaml").read_text(encoding="utf-8"))
    )
    assert all(e.serving["sampler_backend"] == "pytorch" for e in queue.models)
