"""Module M1 (codegen): reuses baseline scoring/judge and MetricRegistry via the shared framework."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from gx.baseline.scoring import parse_code, prompt, rating_group
from gx.baseline.types import Generation, Inference, Judge, Language, Problem, TestCase
from gx.framework.metrics import MetricRegistry, compute_codegen_metrics, default_metric_registry
from gx.framework.runner import ModuleRegistry, ModuleRunSpec, ModuleSpec
from gx.ports import Json, Metrics, Tracking
from gx.run import Services

__all__ = [
    "M1ModuleExecutor",
    "make_m1_spec",
    "register",
]


def _default_synthetic_problems(count: int) -> list[Problem]:
    return [
        Problem(
            id=f"m1-smoke-{idx:02d}",
            contest_id="smoke",
            contest_start=0,
            rating=800 if idx % 3 == 0 else (1600 if idx % 3 == 1 else 2100),
            statement=f"Read two integers and print their sum (problem {idx}).",
            time_limit=1.0,
            memory_limit=256,
            tests=[TestCase(input="2 3\n", output="5\n")],
            source_split="test",
        )
        for idx in range(1, count + 1)
    ]


class M1ModuleExecutor:
    """Executes M1 codegen problems using injected `Inference` and `Judge` ports."""

    def __init__(
        self,
        services: Services,
        inference: Inference,
        judge: Judge,
        metric_registry: MetricRegistry | None = None,
    ) -> None:
        self.services = services
        self.inference = inference
        self.judge = judge
        self.metric_registry = metric_registry or default_metric_registry()

    def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]:
        limit = spec.max_problems or 3
        if spec.dataset_path:
            raw = json.loads((Path(spec.dataset_path) / "problems.json").read_text(encoding="utf-8"))
            problems = [Problem.model_validate(item) for item in raw][:limit]
        elif spec.dataset_repo and spec.dataset_revision:
            snap = self.services.hub.snapshot(spec.dataset_repo, spec.dataset_revision)
            pfile = snap / "problems.json"
            if pfile.is_file():
                raw = json.loads(pfile.read_text(encoding="utf-8"))
                problems = [Problem.model_validate(item) for item in raw][:limit]
            else:
                problems = _default_synthetic_problems(limit)
        else:
            problems = _default_synthetic_problems(limit)
        return [p.model_dump() for p in problems]

    def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json:
        problem = Problem.model_validate(unit)
        lang_raw = str(spec.parameters.get("language", "cpp"))
        language: Language = "python" if lang_raw == "python" else "cpp"
        gen = Generation(
            temperature=float(spec.generation.get("temperature", 0.0)),
            top_p=float(spec.generation.get("top_p", 0.95)),
            max_tokens=int(spec.generation.get("max_tokens", 512)),
            seed=int(spec.generation.get("seed", spec.seed)),
        )
        response = self.inference.generate(prompt(problem, "codegen", language), gen)
        code = parse_code(response.text, language)
        judgment = (
            self.judge.evaluate(problem, code, language)
            if code and problem.judge_supported
            else None
        )
        row: Json = {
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
        artifact = directory / "artifact"
        if not self.services.storage.exists(artifact):
            self.services.storage.mkdir(artifact)
        self.services.storage.write_json(artifact / f"response-{problem.id}.json", row)
        return row

    def compute_metrics(
        self, rows: Sequence[Json], spec: ModuleRunSpec, directory: Path, tracker: Tracking
    ) -> Metrics:
        return compute_codegen_metrics(rows, registry=self.metric_registry)


def make_m1_spec(
    executor_factory: Callable[[ModuleRunSpec, Services], M1ModuleExecutor] | None = None,
) -> ModuleSpec:
    def _default_factory(spec: ModuleRunSpec, services: Services) -> M1ModuleExecutor:
        from gx.composition import m1_module_executor

        return m1_module_executor(spec, services)

    return ModuleSpec(
        name="m1",
        owner="Hậu",
        benchmarks=("eval-codegen-v1",),
        metrics=("codegen_quality", "pass_at_1", "mean_output_tokens", "mean_seconds", "peak_vram_mib"),
        primary_metric="pass_at_1",
        executor_factory=executor_factory or _default_factory,
    )


def register(
    registry: ModuleRegistry,
    executor_factory: Callable[[ModuleRunSpec, Services], M1ModuleExecutor] | None = None,
) -> None:
    registry.register_spec(make_m1_spec(executor_factory))
