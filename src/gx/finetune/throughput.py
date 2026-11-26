import random
from dataclasses import replace
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from gx.hintdata.sampling.ids import codeforces_id
from gx.validation import StrictModel

from .domain import Dataset, StrategyName, TrainingConfig


class SmokeTrial(StrictModel):
    strategy: StrategyName
    micro_batch: PositiveInt
    status: Literal["ok", "oom"]
    tokens_per_second: PositiveFloat | None = None
    peak_vram_reserved_bytes: PositiveInt | None = None
    eval_seconds: PositiveFloat | None = None
    attention_implementation: str | None = None
    attention_checks: list[dict[str, object]] = Field(default_factory=list)
    work_by_problem: dict[str, tuple[PositiveInt, PositiveInt]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_measurements(self) -> Self:
        if self.status == "ok" and (
            self.tokens_per_second is None
            or self.peak_vram_reserved_bytes is None
            or self.eval_seconds is None
            or not self.work_by_problem
            or not self.attention_implementation
        ):
            raise ValueError(
                "Completed smoke trials require measured training, eval, VRAM and attention"
            )
        return self


class Selection(StrictModel):
    strategy: StrategyName
    attention_implementation: str
    micro_batch: PositiveInt
    gradient_accumulation: PositiveInt
    epochs: Literal[1, 2]
    problems: list[str] | None
    estimated_hours: PositiveFloat
    smoke_tokens_per_second: PositiveFloat
    smoke_peak_vram_reserved_bytes: PositiveInt
    eval_seconds_per_epoch: PositiveFloat


class SmokePlan(StrictModel):
    git_sha: str
    sft_sha256: dict[str, str]
    recipe: TrainingConfig
    trials: list[SmokeTrial]
    selection: Selection


def estimate_hours(tokens: int, epochs: int, tok_s: float, eval_seconds: float) -> float:
    return epochs * (tokens / tok_s + eval_seconds) / 3600


def _best(config: TrainingConfig, trials: list[SmokeTrial]) -> SmokeTrial | None:
    return next(
        (
            row
            for row in trials
            if row.status == "ok"
            and row.peak_vram_reserved_bytes is not None
            and row.peak_vram_reserved_bytes <= config.throughput_rule.max_reserved_gib * 1024**3
        ),
        None,
    )


def _one_epoch(row: SmokeTrial) -> float:
    assert row.tokens_per_second is not None and row.eval_seconds is not None
    return estimate_hours(
        sum(tokens for tokens, _ in row.work_by_problem.values()),
        1,
        row.tokens_per_second,
        row.eval_seconds,
    )


def needs_qlora(config: TrainingConfig, primary: list[SmokeTrial]) -> bool:
    if config.strategy == config.throughput_rule.fallback_strategy:
        return False
    best = _best(config, primary)
    return any(row.micro_batch == 1 and row.status == "oom" for row in primary) or (
        config.throughput_rule.fallback_on_slow
        and best is not None
        and _one_epoch(best) > config.throughput_rule.max_hours
    )


def choose(config: TrainingConfig, trials: list[SmokeTrial], validation: set[str]) -> Selection:
    rule = config.throughput_rule
    width = len(rule.micro_batches)
    primary = trials[:width]
    fallback = trials[width:]
    expected: list[tuple[StrategyName, int]] = [
        (config.strategy, batch) for batch in rule.micro_batches
    ]
    if needs_qlora(config, primary):
        expected.extend((rule.fallback_strategy, batch) for batch in rule.micro_batches)
    if [(row.strategy, row.micro_batch) for row in trials] != expected:
        raise ValueError("Smoke trials do not match the locked method and candidate order")
    if any(validation.intersection(row.work_by_problem) for row in trials):
        raise ValueError("Smoke training problems overlap validation")
    best = _best(config, primary)
    backup = _best(config, fallback)
    primary_oom = primary[-1].status == "oom"
    if backup is not None and (primary_oom or _one_epoch(backup) <= rule.max_hours):
        best = backup
    if best is None or (fallback and primary_oom and backup is None):
        raise ValueError("No applicable smoke microbatch met the VRAM limit")
    return _fit_budget(config, best)


def _fit_budget(config: TrainingConfig, trial: SmokeTrial) -> Selection:
    assert trial.tokens_per_second is not None and trial.eval_seconds is not None
    assert trial.attention_implementation is not None
    assert trial.peak_vram_reserved_bytes is not None
    tok_s, evaluation = trial.tokens_per_second, trial.eval_seconds
    groups = trial.work_by_problem
    total_tokens = sum(tokens for tokens, _ in groups.values())
    common = {
        "strategy": trial.strategy,
        "attention_implementation": trial.attention_implementation,
        "micro_batch": trial.micro_batch,
        "gradient_accumulation": 32 // trial.micro_batch,
        "smoke_tokens_per_second": tok_s,
        "smoke_peak_vram_reserved_bytes": trial.peak_vram_reserved_bytes,
        "eval_seconds_per_epoch": evaluation,
    }
    cap = config.throughput_rule.max_hours
    for epochs in (2, 1):
        estimate = estimate_hours(total_tokens, epochs, tok_s, evaluation)
        if estimate <= cap:
            return Selection.model_validate(
                {**common, "epochs": epochs, "problems": None, "estimated_hours": estimate}
            )

    problems = sorted(groups)
    random.Random(config.throughput_rule.subset_seed).shuffle(problems)
    selected: list[str] = []
    tokens = 0
    estimate = 0.0
    for problem in problems:
        next_tokens, _ = groups[problem]
        candidate = estimate_hours(tokens + next_tokens, 1, tok_s, evaluation)
        if candidate > cap:
            continue
        tokens += next_tokens
        estimate = candidate
        selected.append(problem)
    if not selected:
        raise ValueError("No complete training problem fits one epoch within the time budget")
    return Selection.model_validate(
        {**common, "epochs": 1, "problems": selected, "estimated_hours": estimate}
    )


def validation_problems(data: Dataset) -> set[str]:
    return {codeforces_id(example.problem_id) for example in data.val}


def resolve_plan(
    path: Path,
    config: TrainingConfig,
    dataset: Dataset,
    git_sha: str,
) -> tuple[TrainingConfig, Dataset, SmokePlan]:
    plan = SmokePlan.model_validate_json(path.read_bytes(), strict=True)
    if plan.git_sha != git_sha or plan.sft_sha256 != dataset.sha256 or plan.recipe != config:
        raise ValueError("Smoke plan does not match the training checkout, recipe or data")
    if plan.selection != choose(config, plan.trials, validation_problems(dataset)):
        raise ValueError("Smoke plan selection disagrees with the locked throughput rule")
    choice = plan.selection
    resolved = config.model_copy(
        update={
            "strategy": choice.strategy,
            "micro_batch": choice.micro_batch,
            "gradient_accumulation": choice.gradient_accumulation,
            "epochs": choice.epochs,
        }
    )
    if choice.problems is not None:
        kept = set(choice.problems)
        dataset = replace(
            dataset, train=[row for row in dataset.train if codeforces_id(row.problem_id) in kept]
        )
    return resolved, dataset, plan
