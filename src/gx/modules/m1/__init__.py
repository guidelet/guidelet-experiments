"""Module M1 (codegen): reuses baseline scoring/judge and MetricRegistry via the shared framework."""

from collections.abc import Callable, Sequence
from pathlib import Path

from gx.baseline.experiment import load_problems
from gx.baseline.scoring import parse_code, prompt, rating_group
from gx.baseline.types import (
    Completion,
    Generation,
    Inference,
    Judge,
    Judgment,
    Language,
    Problem,
    parse_strict_generation,
)
from gx.framework.metrics import MetricRegistry
from gx.framework.paths import safe_filename_component
from gx.framework.runner import ModuleRegistry, ModuleRunSpec, ModuleSpec
from gx.modules.m1.metrics import compute_codegen_metrics
from gx.ports import GpuMonitor, GpuSnapshot, Json, Metrics, ModelServer, Tracking
from gx.run import Services

__all__ = [
    "M1ModuleExecutor",
    "make_m1_spec",
    "register",
]


def _parse_generation(spec: ModuleRunSpec) -> Generation:
    return parse_strict_generation(spec.generation, context="spec.generation")


def _build_unit_row(
    problem: Problem, response: Completion, judgment: Judgment | None
) -> Json:
    return {
        "id": problem.id,
        "rating_group": rating_group(problem.rating),
        "verdict": (
            "JUDGE_UNSUPPORTED"
            if not problem.judge_supported
            else judgment.verdict
            if judgment
            else "PARSE_ERROR"
        ),
        "checker_type": problem.checker_type,
        "judge_reason": problem.judge_reason,
        "tokens": response.tokens,
        "seconds": response.seconds,
        "peak_vram_mib": response.peak_vram_mib,
        "response": response.text,
        "reasoning": response.reasoning,
        "failing_test": judgment.failing_test.model_dump()
        if judgment and judgment.failing_test
        else None,
    }


class M1ModuleExecutor:
    """Executes M1 codegen problems using injected `Inference`, `Judge`, and `MetricRegistry`."""

    def __init__(
        self,
        services: Services,
        inference: Inference,
        judge: Judge,
        metric_registry: MetricRegistry,
        gpu_monitor: GpuMonitor | None = None,
    ) -> None:
        self.services = services
        self.inference = inference
        self.judge = judge
        self.metric_registry = metric_registry
        self.gpu_monitor = gpu_monitor

    def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]:
        limit = spec.max_problems
        if spec.dataset_path:
            dataset_dir = Path(spec.dataset_path)
        elif spec.dataset_repo and spec.dataset_revision:
            dataset_dir = self.services.hub.snapshot(spec.dataset_repo, spec.dataset_revision)
        else:
            raise ValueError(
                "Module M1 requires dataset_path or (dataset_repo and dataset_revision)"
            )

        problems_file = dataset_dir / "problems.json"
        if not problems_file.is_file():
            raise FileNotFoundError(
                f"Missing problems.json in dataset snapshot: {problems_file}"
            )

        problems = load_problems(dataset_dir)
        if limit is not None:
            problems = problems[:limit]
        return [p.model_dump() for p in problems]

    def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json:
        problem = Problem.model_validate(unit)
        lang_raw = str(spec.parameters.get("language", "cpp"))
        language: Language = "python" if lang_raw == "python" else "cpp"
        gen = _parse_generation(spec)
        response = self.inference.generate(prompt(problem, "codegen", language), gen)
        code = parse_code(response.text, language)
        judgment = (
            self.judge.evaluate(problem, code, language)
            if code and problem.judge_supported
            else None
        )
        row = _build_unit_row(problem, response, judgment)
        artifact = directory / "artifact"
        if not self.services.storage.exists(artifact):
            self.services.storage.mkdir(artifact)
        safe_id = safe_filename_component(problem.id)
        self.services.storage.write_json(artifact / f"response-{safe_id}.json", row)
        return row

    def compute_metrics(
        self,
        rows: Sequence[Json],
        spec: ModuleRunSpec,
        directory: Path,
        tracker: Tracking,
        gpu_snapshot: GpuSnapshot | None = None,
    ) -> Metrics:
        if spec.gpu is None:
            raise ValueError("Module M1 requires 'gpu' budget in spec to record GPU metrics")
        snapshot = gpu_snapshot
        if snapshot is None and isinstance(self.inference, ModelServer):
            snapshot = self.inference.start_gpu_snapshot
        if snapshot is None and self.gpu_monitor is not None:
            snapshot = self.gpu_monitor.snapshot(tuple(spec.gpu.wait_for_pids))
        if snapshot is None:
            raise RuntimeError("Module M1 requires start GPU snapshot (via ModelServer or GpuMonitor)")
        return compute_codegen_metrics(
            rows,
            self.metric_registry,
            gpu_shared=spec.gpu.gpu_shared,
            gpu_free_at_start_mib=snapshot.free_mib,
        )


def make_m1_spec(
    executor_factory: Callable[..., M1ModuleExecutor] | None = None,
) -> ModuleSpec:
    def _default_factory(
        spec: ModuleRunSpec, services: Services, server: object = None
    ) -> M1ModuleExecutor:
        from gx.composition import m1_module_executor

        return m1_module_executor(spec, services, server=server)  # type: ignore[arg-type]

    return ModuleSpec(
        name="m1",
        owner="Hậu",
        benchmarks=("eval-codegen-v1",),
        metrics=("codegen_quality", "pass_at_1", "mean_output_tokens", "mean_seconds", "peak_vram_mib"),
        primary_metric="pass_at_1",
        executor_factory=executor_factory if executor_factory is not None else _default_factory,
    )


def register(
    registry: ModuleRegistry,
    executor_factory: Callable[..., M1ModuleExecutor] | None = None,
) -> None:
    registry.register_spec(make_m1_spec(executor_factory))
