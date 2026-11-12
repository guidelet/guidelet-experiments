"""Validated experiment configs; mutable dataset references are forbidden."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, Self

import yaml
from pydantic import Field, model_validator

from gx.baseline.types import BaselineSettings
from gx.gpu import GpuBudget
from gx.ports import Json, Metrics
from gx.registry import Registry
from gx.validation import SHA, StrictModel

if TYPE_CHECKING:
    from gx.run import ExecutorRegistry, Services


class DifficultySpec(StrictModel):
    name: str = "train-first-attempt-beta"
    alpha: float = Field(default=1, gt=0, allow_inf_nan=False)
    beta: float = Field(default=1, gt=0, allow_inf_nan=False)


class SnapshotUploadConfig(StrictModel):
    attempts_file: str = "events"
    problems_file: str = "problems.parquet"
    attempt_columns: dict[str, str] = Field(default_factory=dict)
    problem_columns: dict[str, str] = Field(default_factory=dict)
    difficulty: DifficultySpec = Field(default_factory=DifficultySpec)

    @model_validator(mode="after")
    def relative_paths(self) -> Self:
        for name in [self.attempts_file, self.problems_file]:
            if not name or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Snapshot file paths must be relative without traversal")
        attempts, problems = Path(self.attempts_file), Path(self.problems_file)
        if (
            attempts == problems
            or attempts in problems.parents
            or problems in attempts.parents
            or "manifest.json" in {attempts.parts[0], problems.parts[0]}
            or "snapshot_counts.json" in {attempts.parts[0], problems.parts[0]}
        ):
            raise ValueError("Snapshot table paths overlap each other or reserved manifests")
        return self


class Dataset(StrictModel):
    source: Literal["synthetic", "local", "hf"]
    repo: str | None = None
    revision: str | None = None
    path: str | None = None
    manifest: str | None = None

    @model_validator(mode="after")
    def immutable_reference(self) -> Self:
        if self.source == "hf" and (
            not self.repo or not self.revision or not SHA.fullmatch(self.revision)
        ):
            raise ValueError("HF datasets require repo and a full 40-character revision SHA")
        if self.source == "local" and (not self.path or not self.manifest):
            raise ValueError("Local datasets require path and manifest")
        return self


class Model(StrictModel):
    repo: str
    revision: str

    @model_validator(mode="after")
    def immutable_reference(self) -> Self:
        if not SHA.fullmatch(self.revision):
            raise ValueError("Base model revision must be a full SHA")
        return self


class Hub(StrictModel):
    publish: bool = False
    repo: str | None = None


class HintEffects(StrictModel):
    # Assumptions, not learned effects: CodeNet has no hint assignment/outcomes.
    ac_logit: list[float] = Field(default_factory=lambda: [0, 0.15, 0.35, 0.6, 0.9])
    meaningful_rate: list[float] = Field(default_factory=lambda: [1, 1.05, 1.1, 1.15, 1.2])
    sensitivity_scales: list[float] = Field(default_factory=lambda: [0, 0.5, 1, 2])

    @model_validator(mode="after")
    def valid_effects(self) -> Self:
        if len(self.ac_logit) != 5 or len(self.meaningful_rate) != 5:
            raise ValueError("Exactly five hint effects required")
        import math

        if not all(math.isfinite(v) for v in self.ac_logit + self.meaningful_rate):
            raise ValueError("Effects must be finite")
        if self.ac_logit[0] != 0 or self.meaningful_rate[0] != 1:
            raise ValueError("NONE effects must be zero logit and unit rate")
        if any(v <= 0 for v in self.meaningful_rate):
            raise ValueError("Meaningful rates must be positive")
        if len(self.sensitivity_scales) < 2 or any(
            not math.isfinite(v) or v < 0 or v > 3 for v in self.sensitivity_scales
        ):
            raise ValueError("Provide >=2 finite sensitivity scales in [0,3]")
        if any(1 + s * (v - 1) <= 0 for s in self.sensitivity_scales for v in self.meaningful_rate):
            raise ValueError("Sensitivity produces a nonpositive Poisson rate")
        return self


class PolicySpec(StrictModel):
    name: str = Field(min_length=1)
    parameters: dict[str, int | float | str | bool] = Field(default_factory=dict)


class LearnerFitConfig(StrictModel):
    logistic_max_iterations: int = Field(default=500, ge=1, le=10000, strict=True)


class RL1(StrictModel):
    actions: list[str] = Field(default_factory=lambda: ["NONE", "WHY", "HOW", "WHERE", "WHAT"])
    seeds: list[int] = Field(default_factory=lambda: [11, 22, 33])
    policies: list[PolicySpec] = Field(
        default_factory=lambda: [
            PolicySpec(name=name) for name in ["NONE", "random", "heuristic", "WHAT"]
        ]
    )
    objective_lambda: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    objective_lambdas: list[float] = Field(default_factory=lambda: [0, 0.05, 0.1, 0.2])
    heuristic_k: int = Field(default=2, ge=1)
    problems_per_episode: int = Field(default=6, ge=1, le=100)
    max_meaningful_failures: int = Field(default=10, ge=1, le=100)
    max_decisions_per_problem: int = Field(default=15, ge=1, le=100)
    attempts_file: str = "attempts.parquet"
    problems_file: str = "problems.parquet"
    hints: HintEffects = Field(default_factory=HintEffects)
    learner_fit: LearnerFitConfig = Field(default_factory=LearnerFitConfig)

    @model_validator(mode="after")
    def valid_actions_seeds(self) -> Self:
        if self.actions != ["NONE", "WHY", "HOW", "WHERE", "WHAT"]:
            raise ValueError("Provisional action ordering must be NONE/WHY/HOW/WHERE/WHAT")
        if (
            len(set(self.seeds)) < 3
            or len(set(self.seeds)) != len(self.seeds)
            or any(v < 0 for v in self.seeds)
        ):
            raise ValueError("Evaluation requires at least three distinct nonnegative seeds")
        import math

        if len({p.name for p in self.policies}) != len(self.policies) or not self.policies:
            raise ValueError("Policy names must be nonempty and unique")
        if not {0, 0.05, 0.1, 0.2} <= set(self.objective_lambdas) or any(
            not math.isfinite(v) or v < 0 for v in self.objective_lambdas
        ):
            raise ValueError(
                "Lambda sensitivity must include 0, .05, .1, .2 and finite nonnegative values"
            )
        for name in [self.attempts_file, self.problems_file]:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Snapshot file paths must be relative without traversal")
        return self


class BlackoutOverride(StrictModel):
    start_after_minutes: float = Field(ge=0)
    duration_minutes: float = Field(gt=0)
    stop_margin_minutes: float = Field(default=0, ge=0)


class TrackingConfig(StrictModel):
    publish: bool = True
    tensorboard: bool = False
    hf_sync: bool = False
    hf_sync_every: int = Field(default=0, ge=0)
    hf_max_retries: int = Field(default=3, ge=1, le=20)
    performance_keys: list[str] = Field(default_factory=list)


class ExperimentConfig(StrictModel):
    module: Literal["codegen", "hint", "rl1"]
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    kind: Literal["smoke", "rl1", "baseline"]
    parent_run: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    seed: int = Field(default=42, ge=0)
    dataset: Dataset
    model: Model | None = None
    hub: Hub = Field(default_factory=Hub)
    rl1: RL1 | None = None
    baseline: BaselineSettings | None = None
    gpu: GpuBudget = Field(default_factory=lambda: GpuBudget(vram_budget_gb=0))
    blackout_override: BlackoutOverride | None = None

    @model_validator(mode="after")
    def rl1_config(self) -> Self:
        if self.blackout_override is not None and self.kind != "smoke":
            raise ValueError("blackout_override is only allowed when kind == 'smoke'")
        if self.kind == "baseline":
            if (
                self.module not in {"codegen", "hint"}
                or self.baseline is None
                or self.model is None
            ):
                raise ValueError("Baseline requires codegen/hint, settings and pinned model")
            if self.dataset.source != "hf":
                raise ValueError("Baseline requires a frozen HF evaluation dataset")
        if self.kind == "rl1":
            if self.module != "rl1" or self.rl1 is None:
                raise ValueError("RL1 kind requires module rl1 and rl1 settings")
            if self.dataset.source == "local":
                raise ValueError("RL1 production data must come from a pinned HF snapshot")
        return self


def load_config(path: str | Path) -> ExperimentConfig:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(value)


class ConfigStrategy(Protocol):
    @property
    def kind_name(self) -> str: ...
    def matches(self, raw: Json) -> bool: ...
    def experiment_name(self, path: Path, raw: Json) -> str: ...
    def tracking(self, path: Path, raw: Json) -> TrackingConfig: ...
    def gpu_budget(self, path: Path, raw: Json) -> GpuBudget: ...
    def wrap_runner(self, runner: list[str]) -> list[str]: ...
    def execute(
        self,
        config_path: str | Path,
        allow_dirty: bool = False,
        mlflow_run_id: str | None = None,
        services: "Services | None" = None,
        registry: "ExecutorRegistry | None" = None,
    ) -> tuple[Path, Metrics]: ...


class BaselineQueueConfigStrategy:
    kind_name = "baseline-queue"

    def matches(self, raw: Json) -> bool:
        return raw.get("kind") == "baseline-queue"

    def experiment_name(self, path: Path, raw: Json) -> str:
        from gx.baseline.queue import QueueConfig

        QueueConfig.model_validate(raw)
        return "baseline-queue"

    def tracking(self, path: Path, raw: Json) -> TrackingConfig:
        return TrackingConfig(publish=False, tensorboard=False, hf_sync=False)

    def gpu_budget(self, path: Path, raw: Json) -> GpuBudget:
        return GpuBudget(vram_budget_gb=0)

    def wrap_runner(self, runner: list[str]) -> list[str]:
        import shlex

        return ["sg", "docker", "-c", shlex.join(runner)]

    def execute(
        self,
        config_path: str | Path,
        allow_dirty: bool = False,
        mlflow_run_id: str | None = None,
        services: "Services | None" = None,
        registry: "ExecutorRegistry | None" = None,
    ) -> tuple[Path, Metrics]:
        raise ValueError("baseline-queue must be run with gx.baseline.queue")


class ModuleConfigStrategy:
    kind_name = "module"

    def matches(self, raw: Json) -> bool:
        return "run_kind" in raw

    def experiment_name(self, path: Path, raw: Json) -> str:
        from gx.framework.runner import load_module_run_spec

        return load_module_run_spec(path).module

    def tracking(self, path: Path, raw: Json) -> TrackingConfig:
        from gx.framework.runner import load_module_run_spec

        return load_module_run_spec(path).tracking

    def gpu_budget(self, path: Path, raw: Json) -> GpuBudget:
        return GpuBudget(vram_budget_gb=0)

    def wrap_runner(self, runner: list[str]) -> list[str]:
        return runner

    def execute(
        self,
        config_path: str | Path,
        allow_dirty: bool = False,
        mlflow_run_id: str | None = None,
        services: "Services | None" = None,
        registry: "ExecutorRegistry | None" = None,
    ) -> tuple[Path, Metrics]:
        from gx.composition import run_module_spec
        from gx.framework.runner import load_module_run_spec

        spec = load_module_run_spec(config_path)
        return run_module_spec(
            spec, services=services, allow_dirty=allow_dirty, mlflow_run_id=mlflow_run_id
        )


class ExperimentConfigStrategy:
    kind_name = "experiment"

    def matches(self, raw: Json) -> bool:
        return "kind" in raw and raw.get("kind") != "baseline-queue"

    def experiment_name(self, path: Path, raw: Json) -> str:
        return load_config(path).module

    def tracking(self, path: Path, raw: Json) -> TrackingConfig:
        return load_config(path).tracking

    def gpu_budget(self, path: Path, raw: Json) -> GpuBudget:
        return load_config(path).gpu

    def wrap_runner(self, runner: list[str]) -> list[str]:
        return runner

    def execute(
        self,
        config_path: str | Path,
        allow_dirty: bool = False,
        mlflow_run_id: str | None = None,
        services: "Services | None" = None,
        registry: "ExecutorRegistry | None" = None,
    ) -> tuple[Path, Metrics]:
        from gx.composition import default_services
        from gx.run import default_executor_registry

        config = load_config(config_path)
        svc = services if services is not None else default_services()
        executors = registry if registry is not None else default_executor_registry()
        return executors.create(config, svc).run(config_path, allow_dirty, mlflow_run_id)


class ConfigKindRegistry(Registry[ConfigStrategy]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate config kind: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown config kind: {name}"),
        )

    def classify(self, raw: Json) -> ConfigStrategy:
        for entry in self.entries.values():
            if entry.matches(raw):
                return entry
        raise ValueError("Unknown config structure")


def default_config_kind_registry() -> ConfigKindRegistry:
    registry = ConfigKindRegistry()
    registry.register("baseline-queue", BaselineQueueConfigStrategy())
    registry.register("module", ModuleConfigStrategy())
    registry.register("experiment", ExperimentConfigStrategy())
    return registry


def resolve_config_strategy(
    path: str | Path,
    registry: ConfigKindRegistry | None = None,
) -> tuple[ConfigStrategy, Path, Json]:
    p = Path(path)
    loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Config YAML must be a mapping")
    raw: Json = loaded
    reg = registry if registry is not None else default_config_kind_registry()
    return reg.classify(raw), p, raw


def classify_config(path: str | Path, registry: ConfigKindRegistry | None = None) -> str:
    strategy, _, _ = resolve_config_strategy(path, registry)
    return strategy.kind_name
