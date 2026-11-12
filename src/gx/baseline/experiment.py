"""One RunLifecycle per module; inference/judge/detector are injected ports."""

import json
import random
from collections.abc import Callable
from pathlib import Path

from gx.baseline.scoring import hint_scores, parse_code, prompt, rating_group, wilson
from gx.baseline.types import (
    BaselineSettings,
    Inference,
    Judge,
    LanguageDetector,
    ModelFailure,
    Problem,
)
from gx.config import ExperimentConfig
from gx.ports import Json, Metrics, Storage, Tracking
from gx.run import RunLifecycle, Services


def retry_work(
    evaluate: Callable[[ExperimentConfig, Path | None, Path, Tracking], tuple[Metrics, Path]],
    config: ExperimentConfig,
    dataset: Path | None,
    directory: Path,
    tracker: Tracking,
    storage: Storage,
) -> tuple[Metrics, Path]:
    for attempt in [1, 2]:
        target = directory / f"attempt-{attempt}"
        storage.mkdir(target)
        try:
            return evaluate(config, dataset, target, tracker)
        except ModelFailure as error:
            failure = target / "model_failure.json"
            storage.write_json(failure, {"attempt": attempt, "error": str(error)})
            tracker.artifact(failure)
            if attempt == 2 or str(error).startswith("GPU_OOM:"):
                raise
    raise AssertionError("unreachable")


def _compute_codegen_metrics(rows: list[Json], settings: BaselineSettings) -> Metrics:
    eligible = [row for row in rows if row["verdict"] != "JUDGE_UNSUPPORTED"]
    if not eligible:
        raise RuntimeError("No judge-supported M1 samples")
    metrics: Metrics = {
        "n": float(len(eligible)),
        "gpu_shared": float(settings.gpu_shared),
        "gpu_free_at_start_mib": settings.gpu_free_at_start_mib,
        "requested_n": float(len(rows)),
        "judge_unsupported_count": float(len(rows) - len(eligible)),
        "peak_vram_mib": max(float(r["peak_vram_mib"]) for r in rows),
    }
    for verdict in ["AC", "WA", "CE", "TLE", "RE", "PARSE_ERROR"]:
        count = sum(r["verdict"] == verdict for r in eligible)
        metrics[f"{verdict.lower()}_count"] = float(count)
        metrics[f"{verdict.lower()}_rate"] = count / len(eligible)
    metrics["pass_at_1"] = metrics["ac_rate"]
    lo, hi = wilson(int(metrics["ac_count"]), len(eligible))
    metrics.update(wilson_low=lo, wilson_high=hi)
    for group in ["low", "mid", "high"]:
        selected = [r for r in eligible if r["rating_group"] == group]
        metrics[f"{group}_n"] = float(len(selected))
        metrics[f"{group}_ac"] = float(sum(r["verdict"] == "AC" for r in selected))
    metrics["mean_output_tokens"] = sum(r["tokens"] for r in rows) / len(rows)
    metrics["mean_seconds"] = sum(r["seconds"] for r in rows) / len(rows)
    return metrics


class CodegenRun(RunLifecycle):
    def __init__(self, services: Services, inference: Inference, judge: Judge) -> None:
        super().__init__(services)
        self.inference, self.judge = inference, judge

    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        return retry_work(self.evaluate, config, dataset, directory, tracker, self.services.storage)

    def _evaluate_problem(self, problem: Problem, settings: BaselineSettings) -> Json:
        response = self.inference.generate(
            prompt(problem, "codegen", settings.language), settings.generation
        )
        code = parse_code(response.text, settings.language)
        judgment = (
            self.judge.evaluate(problem, code, settings.language)
            if code and problem.judge_supported
            else None
        )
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

    def evaluate(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        assert dataset is not None and config.baseline is not None
        problems = load_problems(dataset)
        artifact = directory / "artifact"
        self.services.storage.mkdir(artifact)
        rows: list[Json] = []
        settings = config.baseline
        for i, problem in enumerate(problems):
            row = self._evaluate_problem(problem, settings)
            path = artifact / f"{directory.name}-response-{i:02}.json"
            self.services.storage.write_json(path, row)
            tracker.artifact(path)
            rows.append(row)
        metrics = _compute_codegen_metrics(rows, settings)
        summary_path = artifact / f"{directory.name}-summary.json"
        self.services.storage.write_json(summary_path, {"metrics": metrics})
        tracker.artifact(summary_path)
        return metrics, artifact


class HintRun(RunLifecycle):
    def __init__(
        self, services: Services, inference: Inference, detector: LanguageDetector
    ) -> None:
        super().__init__(services)
        self.inference, self.detector = inference, detector

    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        return retry_work(self.evaluate, config, dataset, directory, tracker, self.services.storage)

    def evaluate(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        assert dataset is not None and config.baseline is not None
        problems = load_problems(dataset)
        artifact = directory / "artifact"
        self.services.storage.mkdir(artifact)
        rows: list[Json] = []
        for i, problem in enumerate(problems):
            response = self.inference.generate(
                prompt(problem, "hint", problem.language), config.baseline.generation
            )
            # Hidden reasoning remains in logs, but is never passed to the student/scorers.
            final = response.text.rsplit("</think>", 1)[-1].strip()
            row = {
                "id": problem.id,
                "submission_id": problem.submission_id,
                "response": final,
                "raw_response": response.text,
                "reasoning": response.reasoning,
                "tokens": response.tokens,
                "seconds": response.seconds,
                "peak_vram_mib": response.peak_vram_mib,
                **hint_scores(final, problem.accepted_code, self.detector),
            }
            self.services.storage.write_json(
                artifact / f"{directory.name}-response-{i:02}.json", row
            )
            tracker.artifact(artifact / f"{directory.name}-response-{i:02}.json")
            rows.append(row)
        sample = random.Random(config.seed).sample(rows, 10)
        self.services.storage.write_json(
            artifact / "manual-10.json", {"seed": config.seed, "responses": sample}
        )
        tracker.artifact(artifact / "manual-10.json")
        metrics: Metrics = {
            "n": float(len(rows)),
            "gpu_shared": float(config.baseline.gpu_shared),
            "gpu_free_at_start_mib": config.baseline.gpu_free_at_start_mib,
            "peak_vram_mib": max(float(r["peak_vram_mib"]) for r in rows),
        }
        for key in ["leaks_code", "vietnamese", "four_levels"]:
            metrics[f"{key}_count"] = sum(float(r[key]) for r in rows)
            metrics[f"{key}_rate"] = metrics[f"{key}_count"] / len(rows)
        for key in ["length_chars", "length_words", "seconds", "tokens"]:
            metrics[f"mean_{key}"] = sum(float(r[key]) for r in rows) / len(rows)
        self.services.storage.write_json(
            artifact / f"{directory.name}-summary.json", {"metrics": metrics}
        )
        tracker.artifact(artifact / f"{directory.name}-summary.json")
        return metrics, artifact


def load_problems(dataset: Path) -> list[Problem]:
    values = json.loads((dataset / "problems.json").read_text(encoding="utf-8"))
    problems = [Problem.model_validate(value) for value in values]
    if len(problems) != 40 or len({p.submission_id or p.id for p in problems}) != 40:
        raise ValueError("Evaluation snapshot must contain 40 distinct records")
    return problems
