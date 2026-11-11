"""Workflow-only sequential queue. Freeze both datasets before the first model."""

import argparse
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, Protocol, cast

import yaml
from pydantic import Field

from gx.baseline.datasets import DatasetSource, freeze_evaluations
from gx.baseline.experiment import CodegenRun, HintRun, load_problems
from gx.baseline.report import render_report, save_report
from gx.baseline.scoring import prompt
from gx.baseline.serving import (
    ServingSession,
    ServingSessions,
    SmokeInference,
    compatible_neighbors,
    session_key,
)
from gx.baseline.types import (
    BackendRegistry,
    Generation,
    Judge,
    JudgeConfig,
    Language,
    LanguageDetector,
    LicenseBlocked,
    ModelFailure,
    Problem,
    TestCase,
)
from gx.blackout import BlackoutGuard
from gx.gpu import GpuBudget, GpuMonitor, GpuScheduler, GpuSnapshot, Sleeper
from gx.hosts import HostRegistry
from gx.ports import Clock, Json, TrackingStore
from gx.run import Services
from gx.validation import StrictModel

DEFAULT_STORAGE_ROOT = "/mnt/thanhkhoi/gx-baseline"


class BaselineSource(DatasetSource, Protocol):
    def resolve(self, repo: str) -> Json: ...
    def download(self, resolved: Json) -> tuple[Path, Path | None]: ...


ServingFactory = Callable[
    [Json, Path, Path | None, Path, Json, str, Callable[[], GpuSnapshot]],
    ServingSession,
]
GuardFactory = Callable[[str, Clock, Sleeper, TrackingStore, str], BlackoutGuard]


@dataclass(frozen=True)
class BaselineQueueServices:
    services: Services
    source: BaselineSource
    judge: Judge
    detector: LanguageDetector
    gpu_monitor: GpuMonitor
    sleeper: Sleeper
    clock: Clock
    host_registry: HostRegistry
    serving_factory: ServingFactory
    guard_factory: GuardFactory


class QueueEntry(GpuBudget):
    vram_budget_gb: float = Field(gt=0, le=48, allow_inf_nan=False)
    module: Literal["codegen", "hint"]
    repo: str
    size: str
    backend: str = "vllm"
    quantization: Literal["none", "bitsandbytes", "fp8"] = "none"
    serving: dict[str, str | int | float | bool] = Field(default_factory=dict)


class QueueConfig(StrictModel):
    kind: Literal["baseline-queue"]
    seed: int = 42
    host: str = "a6000"
    storage_root: str = DEFAULT_STORAGE_ROOT
    source_revisions: dict[str, Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]] = Field(
        default_factory=dict
    )
    resume_from: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    models: list[QueueEntry] = Field(min_length=1)
    report_branch: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*$")


def resume_datasets(previous: Json, config: QueueConfig) -> Json:
    datasets: Json = previous["datasets"]
    lineage = datasets["source"]
    if lineage["seed"] != config.seed:
        raise ValueError("Resume seed differs from frozen evaluation")
    for repo_key, revision_key in [
        ("problem_source", "problem_revision"),
        ("submission_source", "submission_revision"),
    ]:
        if config.source_revisions.get(lineage[repo_key]) != lineage[revision_key]:
            raise ValueError("Resume source revision differs from frozen evaluation")
    for module in ["codegen", "hint"]:
        value = datasets[module]
        if not isinstance(value.get("revision"), str) or len(value["revision"]) != 40:
            raise ValueError("Resume requires frozen dataset revisions")
    return datasets


def judge_smoke(judge: Judge) -> None:
    problem = Problem(
        id="judge-self-test",
        contest_id="fixture",
        contest_start=0,
        rating=800,
        statement="sum",
        time_limit=0.5,
        memory_limit=64,
        tests=[TestCase(input="2 3\r\n", output="5\n")],
        source_split="fixture",
    )
    examples = [
        ("cpp", "#include <iostream>\nint main(){int a,b;std::cin>>a>>b;std::cout<<a+b;}", "AC"),
        (
            "cpp",
            "#include <iostream>\n#ifndef ONLINE_JUDGE\n#error Missing judge macro\n#endif\nint main(){int a,b;std::cin>>a>>b;std::cout<<a+b;}",
            "AC",
        ),
        ("cpp", "#include <iostream>\nint main(){std::cout<<0;}", "WA"),
        ("cpp", "not valid c++", "CE"),
        ("python", "a,b=map(int,input().split());print(a+b)", "AC"),
        ("python", "print(0)", "WA"),
        ("python", "while True: pass", "TLE"),
        ("python", "raise RuntimeError()", "RE"),
    ]
    for language, code, expected in examples:
        result = judge.evaluate(problem, code, cast(Language, language))
        if result.verdict != expected:
            raise RuntimeError(f"Judge self-test {language}: {result.verdict} != {expected}")
    # Real official answers can exceed 1 MiB (1263/C reaches 3.8 MB).
    large = problem.model_copy(update={"tests": [TestCase(input="", output="x" * 1100000)]})
    code = (
        "#include <iostream>\n#include <string>\nint main(){std::cout<<std::string(1100000,'x');}"
    )
    if judge.evaluate(large, code, "cpp").verdict != "AC":
        raise RuntimeError("Judge self-test: valid output above 1 MiB was truncated")


def _prepare_datasets_and_locks(
    config: QueueConfig, queue_run_id: str, folder: Path, state: Json,
    queue_services: BaselineQueueServices, checkpoint: Callable[[], None],
) -> tuple[Json, dict[str, Json], dict[str, tuple[Path, Path | None]]]:
    services, control = queue_services.services, queue_services.services.store
    source, judge = queue_services.source, queue_services.judge
    judge_smoke(judge)
    previous: Json = {}
    previous_folder = services.runs / "baseline" / (config.resume_from or queue_run_id)
    if config.resume_from:
        previous = json.loads((previous_folder / "queue-state.json").read_text(encoding="utf-8"))
        datasets = resume_datasets(previous, config)
        for old in previous.get("results", []):
            logs = list((previous_folder / f"model-{old['priority']:02}").glob("vllm-attempt-*.log"))
            old["preparation_only"] = bool(logs) and all(
                "No such file or directory: 'ninja'" in log.read_text(encoding="utf-8", errors="replace")
                for log in logs
            )
        state.update(
            previous_queue_run_id=config.resume_from,
            previous_results=previous.get("previous_results", []) + previous.get("results", []),
        )
        state["results"] = [r for r in previous.get("results", []) if r["status"] == "FINISHED"]
        for r in state["results"]:
            old_report = previous_folder / f"REPORT_BASELINE-{int(r['priority']):02}.md"
            new_report = folder / old_report.name
            if old_report.is_file() and not new_report.exists():
                shutil.copy2(old_report, new_report)
                control.artifact(queue_run_id, new_report)
    else:
        datasets = freeze_evaluations(
            source, services.hub, judge, folder / "datasets", config.seed, config.source_revisions
        )
    state.update(status="running", datasets=datasets, judge_image_id=judge.image_id)
    checkpoint()
    model_locks: dict[str, Json] = {}
    for old in state.get("previous_results", []):
        origin = previous_folder
        if old not in previous.get("results", []) and previous.get("previous_queue_run_id"):
            origin = services.runs / "baseline" / previous["previous_queue_run_id"]
        lock = origin / f"model-{old['priority']:02}" / "model-lock.json"
        if lock.exists():
            model_locks[old["model"]] = json.loads(lock.read_text(encoding="utf-8"))
    return datasets, model_locks, {}


def _prepare_model_weights(
    entry: QueueEntry, model_folder: Path, row: Json, state: Json, source: BaselineSource,
    model_locks: dict[str, Json], downloads: dict[str, tuple[Path, Path | None]],
    checkpoint: Callable[[], None],
) -> tuple[Json, str, Path, Path | None]:
    try:
        if entry.repo not in model_locks:
            model_locks[entry.repo] = source.resolve(entry.repo)
        resolved = model_locks[entry.repo]
        key = session_key(entry.model_dump(), resolved)
        (model_folder / "model-lock.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        # Cache/download preparation does not consume experiment/model retry attempts.
        if key not in downloads:
            downloads[key] = source.download(resolved)
        base, adapter = downloads[key]
        return resolved, key, base, adapter
    except LicenseBlocked as error:
        row.update(status="BLOCKED_LICENSE", reason=str(error))
        state["results"].append(row)
        state["status"] = "blocked_license"
        checkpoint()
        raise
    except Exception as error:
        # Metadata/download errors are infrastructure, not a reason to silently skip a model.
        raise RuntimeError(f"Model preparation blocked for {entry.repo}: {type(error).__name__}") from error


def _write_model_run_config(
    index: int, entry: QueueEntry, config: QueueConfig, datasets: Json, resolved: Json,
    adapter: Path | None, inference: ServingSession, row: Json, snapshot: GpuSnapshot,
    judge_image_id: str, model_folder: Path,
) -> tuple[Path, Generation]:
    generation = Generation(
        temperature=0.6 if entry.module == "codegen" else 0.3,
        max_tokens=16384 if entry.module == "codegen" else 1024,
        seed=config.seed,
    )
    settings: Json = {
        "backend": entry.backend, "size": entry.size, "language": "cpp",
        "quantization": entry.quantization, "generation": generation.model_dump(),
        "judge": config.judge.model_dump(), "serving": entry.serving,
        "serving_session_id": inference.session_id, "server_reused": row["server_reused"],
        "server_pid_at_phase_start": inference.server_pid, "gpu_shared": entry.gpu_shared,
        "gpu_free_at_start_mib": snapshot.free_mib,
        "gpu_compute_pids_at_start": list(snapshot.compute_pids),
        "license_record": {**resolved["license_record"], "judge_image_id": judge_image_id},
    }
    if adapter:
        settings.update(base_repo=resolved["base_repo"], base_revision=resolved["base_revision"])
        settings["license_record"]["base_license"] = json.dumps(resolved["base_license"])
    run_config = {
        "module": entry.module, "kind": "baseline", "name": f"baseline-{index:02}",
        "seed": config.seed, "dataset": datasets[entry.module],
        "model": {"repo": entry.repo, "revision": resolved["revision"]},
        "baseline": settings, "gpu": entry.model_dump(include=set(GpuBudget.model_fields)),
        "hub": {"publish": False},
    }
    path = model_folder / "run.yaml"
    path.write_text(yaml.safe_dump(run_config), encoding="utf-8")
    return path, generation


def _execute_model_eval(
    index: int, entry: QueueEntry, config: QueueConfig, queue_run_id: str, run_id: str,
    path: Path, generation: Generation, datasets: Json, inference: ServingSession,
    smoke: SmokeInference, row: Json, state: Json, folder: Path, model_folder: Path,
    sessions: ServingSessions, queue_services: BaselineQueueServices,
) -> None:
    services, control = queue_services.services, queue_services.services.store
    registry = BackendRegistry()
    registry.register_instance("vllm", smoke)
    backend = registry.create(entry.backend, entry.repo)
    try:
        frozen = services.hub.snapshot(datasets[entry.module]["repo"], datasets[entry.module]["revision"])
        first = load_problems(frozen)[0]
        try:
            smoke.prime(prompt(first, entry.module, "cpp"), generation)
        except ModelFailure as error:
            if str(error).startswith("GPU_OOM:"):
                raise
            raise RuntimeError(f"Serving smoke failed before evaluation: {error}") from error
        row["serving_smoke"] = "passed; first response reused in evaluation"
        smoke_file = model_folder / "serving-smoke.json"
        smoke_file.write_text(
            json.dumps({"status": "passed", "frozen_revision": datasets[entry.module]["revision"], "response_reused": True}),
            encoding="utf-8",
        )
        control.artifact(run_id, smoke_file)
        executor = (
            CodegenRun(services, backend, queue_services.judge)
            if entry.module == "codegen"
            else HintRun(services, backend, queue_services.detector)
        )
        directory, metrics = executor.run(path, mlflow_run_id=run_id)
        samples = list(directory.glob("attempt-*/artifact/manual-10.json"))
        manual = ""
        if samples:
            target = folder / f"manual-{index:02}.json"
            shutil.copy2(samples[-1], target)
            control.artifact(queue_run_id, target)
            manual = str(target)
        row.update(
            status="FINISHED", metrics=metrics, directory=str(directory),
            manual_samples=manual, server_pid=inference.server_pid,
        )
    except ModelFailure as error:
        row.update(status="SKIPPED", reason=f"Model attempts failed: {error}")
    except BaseException as error:
        control.terminate(run_id, failed=True)
        row.update(status="BLOCKED", reason=f"{type(error).__name__}: {error}", generated_outputs=0)
        state["results"].append(row)
        raise
    finally:
        keep = (
            row.get("status") == "FINISHED"
            and index < len(config.models)
            and compatible_neighbors(entry.model_dump(), config.models[index].model_dump())
        )
        sessions.release(keep=keep)
        for log in inference.log_paths:
            control.artifact(run_id, log)


def _run_single_model(
    index: int, entry: QueueEntry, config: QueueConfig, queue_run_id: str, folder: Path,
    state: Json, datasets: Json, model_locks: dict[str, Json],
    downloads: dict[str, tuple[Path, Path | None]], sessions: ServingSessions,
    scheduler: GpuScheduler, queue_services: BaselineQueueServices,
    checkpoint: Callable[[], None], guard_boundary: Callable[[], bool],
    guard_before_load: Callable[[], bool],
) -> None:
    if any(r["module"] == entry.module and r["model"] == entry.repo for r in state["results"]):
        return
    guard_boundary()
    control = queue_services.services.store
    model_folder = folder / f"model-{index:02}"
    model_folder.mkdir()
    row: Json = {
        "priority": index, "module": entry.module, "model": entry.repo, "size": entry.size,
        "quantization": entry.quantization, "sampler_backend": entry.serving.get("sampler_backend", "auto"),
        "language": "cpp",
    }
    state["current_model"], state["current_priority"] = entry.repo, index
    checkpoint()
    resolved, key, base, adapter = _prepare_model_weights(
        entry, model_folder, row, state, queue_services.source, model_locks, downloads, checkpoint
    )
    snapshot = scheduler.monitor.snapshot() if sessions.can_reuse(key) else scheduler.wait(entry)
    if float(entry.serving.get("gpu_memory_utilization", 0.9)) * snapshot.total_mib > entry.required_mib:
        raise ValueError("Serving memory utilization exceeds declared VRAM budget")
    before_load = partial(scheduler.wait, entry, before_poll=guard_before_load)
    inference, reused = sessions.acquire(
        key,
        partial(queue_services.serving_factory, resolved, base, adapter, model_folder, entry.serving, entry.quantization, before_load),
    )
    inference.begin_phase(model_folder)
    row.update(
        serving_session_id=inference.session_id, server_reused=reused and inference.server_pid is not None,
        server_pid_at_phase_start=inference.server_pid, gpu_shared=entry.gpu_shared, gpu_free_at_start_mib=snapshot.free_mib,
    )
    path, generation = _write_model_run_config(
        index, entry, config, datasets, resolved, adapter, inference, row, snapshot, queue_services.judge.image_id, model_folder,
    )
    run = control.create(
        f"{entry.module}-baseline",
        {
            "module": entry.module, "baseline_priority": str(index), "queue_run_id": queue_run_id,
            "gpu_shared": str(entry.gpu_shared).lower(), "gpu_free_at_start_mib": str(snapshot.free_mib),
        },
    )
    row["run_id"] = run.run_id
    _execute_model_eval(
        index, entry, config, queue_run_id, run.run_id, path, generation, datasets,
        inference, SmokeInference(inference), row, state, folder, model_folder, sessions, queue_services,
    )
    state["results"].append(row)
    report = folder / f"REPORT_BASELINE-{index:02}.md"
    with report.open("x", encoding="utf-8") as stream:
        stream.write(render_report(state))
    checkpoint()
    control.artifact(queue_run_id, report)


def _make_queue_callbacks(
    folder: Path, state: Json, control: TrackingStore, queue_run_id: str,
    sessions: ServingSessions, guard: BlackoutGuard,
) -> tuple[
    Callable[[], None], Callable[[GpuSnapshot, GpuBudget, bool], None],
    Callable[[], bool], Callable[[], bool],
]:
    def checkpoint() -> None:
        save_report(folder, state)
        control.artifact(queue_run_id, folder / "REPORT_BASELINE.md")
        control.artifact(queue_run_id, folder / "queue-state.json")
        print(f"baseline_status={state['status']} completed_entries={len(state['results'])}", flush=True)

    def gpu_status(snapshot: GpuSnapshot, budget: GpuBudget, ready: bool) -> None:
        previous = state.get("status")
        state["status"] = "running" if ready else "waiting_for_gpu"
        state["gpu_schedule"] = {
            "budget_gb": budget.vram_budget_gb, "free_mib": snapshot.free_mib,
            "ready": ready, "wait_for_pids": budget.wait_for_pids,
        }
        if previous != state["status"]:
            checkpoint()

    def reload_state() -> None:
        saved: Json = json.loads((folder / "queue-state.json").read_text(encoding="utf-8"))
        state.clear()
        state.update(saved, status="running")

    def guard_boundary() -> bool:
        return guard.checkpoint(checkpoint, sessions.close, reload_state)

    def guard_before_load() -> bool:
        return guard.checkpoint(checkpoint, lambda: None, reload_state)

    return checkpoint, gpu_status, guard_boundary, guard_before_load


def run_queue(
    config_path: Path, queue_run_id: str, *, clock: Clock | None = None,
    guard: BlackoutGuard | None = None, queue_services: BaselineQueueServices | None = None,
) -> None:
    config = QueueConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if queue_services is None:
        from gx.composition import default_baseline_queue_services

        queue_services = default_baseline_queue_services(config.judge, clock=clock)
    services, control = queue_services.services, queue_services.services.store
    folder = services.runs / "baseline" / queue_run_id
    folder.mkdir(parents=True, exist_ok=False)
    control.tag(queue_run_id, "baseline_report", str(folder / "REPORT_BASELINE.md"))
    state: Json = {
        "status": "preparing", "queue_run_id": queue_run_id, "results": [],
        "report_branch": config.report_branch, "gpu_shared": True,
    }
    sleeper = queue_services.sleeper
    active_clock = clock if clock is not None else queue_services.clock
    active_guard = guard or queue_services.guard_factory(
        config.host, active_clock, sleeper, control, queue_run_id
    )
    sessions = ServingSessions()
    checkpoint, gpu_status, guard_boundary, guard_before_load = _make_queue_callbacks(
        folder, state, control, queue_run_id, sessions, active_guard
    )
    checkpoint()
    scheduler = GpuScheduler(
        queue_services.gpu_monitor, sleeper, on_status=gpu_status, before_poll=guard_boundary
    )
    failed = True
    try:
        datasets, model_locks, downloads = _prepare_datasets_and_locks(
            config, queue_run_id, folder, state, queue_services, checkpoint
        )
        for index, entry in enumerate(config.models, 1):
            _run_single_model(
                index, entry, config, queue_run_id, folder, state, datasets, model_locks,
                downloads, sessions, scheduler, queue_services, checkpoint, guard_boundary, guard_before_load,
            )
        state["status"], failed = "completed", False
    except BaseException as error:
        state["status"] = "blocked" if state["status"] != "blocked_license" else state["status"]
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            sessions.close()
        finally:
            try:
                checkpoint()
            finally:
                control.terminate(queue_run_id, failed=failed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--queue-run-id", required=True)
    args = parser.parse_args()
    run_queue(args.config, args.queue_run_id)


if __name__ == "__main__":
    main()
