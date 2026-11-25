"""Validated experiment configs; mutable dataset references are forbidden."""

import math
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, Self

import yaml
from pydantic import AfterValidator, BeforeValidator, Field, model_validator

from gx.baseline.types import BaselineSettings
from gx.gpu import GpuBudget
from gx.ports import Json
from gx.registry import Registry
from gx.validation import SHA, StrictModel

if TYPE_CHECKING:
    from gx.framework.runner import ModuleRegistry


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


def _reject_bool_scalar(value: object) -> object:
    if type(value) is bool:
        raise ValueError("Numeric setting must be a finite float, not bool")
    return value


def _reject_bool_bounds(value: object) -> object:
    if not isinstance(value, (list, tuple)):
        return value
    if any(type(item) is bool for item in value):
        raise ValueError("Bounds must be finite numbers, not bool")
    return value


def _validate_finite_bounds(value: tuple[float, float]) -> tuple[float, float]:
    lo, hi = value
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"Bounds must be finite numbers, got {value!r}")
    if lo >= hi:
        raise ValueError(f"Bounds require lower < upper, got ({lo}, {hi})")
    return (lo, hi)


FiniteBounds = Annotated[
    tuple[float, float],
    BeforeValidator(_reject_bool_bounds),
    AfterValidator(_validate_finite_bounds),
]


class LearnerFitConfig(StrictModel):
    logistic_max_iterations: int = Field(default=500, ge=1, le=10000, strict=True)
    ftol: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=1e-10, gt=0, allow_inf_nan=False
    )
    intercept_bounds: FiniteBounds = (-8.0, 8.0)
    b_d_bounds: FiniteBounds = (-5.0, 0.0)
    b_a_bounds: FiniteBounds = (0.0, 2.0)
    gamma_bounds: FiniteBounds = (-2.0, 2.0)
    rho_bounds: FiniteBounds = (-2.0, 2.0)
    b_w_bounds: FiniteBounds = (-2.0, 2.0)
    ability_bounds: FiniteBounds = (-5.0, 5.0)


class LearnerSpec(StrictModel):
    name: str = Field(default="logistic", min_length=1)


class SimulatorSpec(StrictModel):
    name: str = Field(default="logistic-static", min_length=1)


LEARNER_SIMULATOR_PAIRS: dict[str, str] = {
    "logistic": "logistic-static",
    "pfa": "pfa",
}
SIMULATOR_LEARNER_PAIRS: dict[str, str] = {
    simulator: learner for learner, simulator in LEARNER_SIMULATOR_PAIRS.items()
}


def _validate_learner_simulator_pair(learner: str, simulator: str, *, context: str) -> None:
    expected_sim = LEARNER_SIMULATOR_PAIRS.get(learner)
    if expected_sim is not None and simulator != expected_sim:
        raise ValueError(
            f"{context}: learner {learner!r} requires simulator {expected_sim!r}, got {simulator!r}"
        )
    expected_learner = SIMULATOR_LEARNER_PAIRS.get(simulator)
    if expected_learner is not None and learner != expected_learner:
        raise ValueError(
            f"{context}: simulator {simulator!r} requires learner {expected_learner!r}, got {learner!r}"
        )


class LearnerEvalModelConfig(StrictModel):
    label: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    learner: str = Field(min_length=1)
    fit: LearnerFitConfig
    report_only: bool = False


class ClusterBootstrapConfig(StrictModel):
    paired: Literal[True]
    cluster_by: Literal["user_id"]
    split: Literal["val"]
    resamples: int = Field(ge=10, le=100000, strict=True)
    seed: int = Field(ge=0, strict=True)
    chunk_size: int = Field(default=100, ge=1, le=10000, strict=True)


class ThresholdComparisonConfig(StrictModel):
    candidate_model: str = Field(min_length=1)
    baseline_model: str = Field(min_length=1)
    report_models: list[str] = Field(default_factory=list)
    min_delta_auc: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        gt=0.0, allow_inf_nan=False
    )
    ci_level: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        gt=0.0, lt=1.0, allow_inf_nan=False
    )
    bootstrap: ClusterBootstrapConfig


class LearningCriterionConfig(StrictModel):
    model: str = Field(min_length=1)
    parameter: str = Field(min_length=1)
    ci_level: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        gt=0.0, lt=1.0, allow_inf_nan=False
    )
    min_lower_bound: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        allow_inf_nan=False
    )


FiniteFloat = Annotated[
    float,
    BeforeValidator(_reject_bool_scalar),
    Field(allow_inf_nan=False),
]


class BaselineReproducibilityConfig(StrictModel):
    model: str = Field(min_length=1)
    expected_run_id: str = Field(min_length=1)
    expected_val_auc: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        gt=0.0, lt=1.0, allow_inf_nan=False
    )
    val_auc_tolerance: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        gt=0.0, allow_inf_nan=False
    )
    expected_coefficients: dict[str, FiniteFloat] = Field(min_length=1)
    coefficient_tolerance: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        gt=0.0, allow_inf_nan=False
    )


class RL1LearnerEvalConfig(StrictModel):
    models: list[LearnerEvalModelConfig] = Field(min_length=2)
    primary_comparison: ThresholdComparisonConfig
    learning_criterion: LearningCriterionConfig
    reproducibility: BaselineReproducibilityConfig | None = None

    @model_validator(mode="after")
    def validate_model_references(self) -> Self:
        labels = [m.label for m in self.models]
        if len(set(labels)) != len(labels):
            raise ValueError("Learner eval model labels must be unique")
        known = set(labels)
        pc = self.primary_comparison
        for name in [
            pc.candidate_model,
            pc.baseline_model,
            *pc.report_models,
            self.learning_criterion.model,
        ]:
            if name not in known:
                raise ValueError(f"Unknown learner eval model reference: {name!r}")
        if pc.candidate_model == pc.baseline_model:
            raise ValueError("candidate_model and baseline_model must differ")
        if len(set(pc.report_models)) != len(pc.report_models):
            raise ValueError("report_models must be unique")
        if pc.candidate_model in pc.report_models or pc.baseline_model in pc.report_models:
            raise ValueError("report_models cannot duplicate candidate_model or baseline_model")
        if self.reproducibility is not None and self.reproducibility.model not in known:
            raise ValueError(
                f"Unknown reproducibility model reference: {self.reproducibility.model!r}"
            )
        return self


class RL1DiagnosticConfig(StrictModel):
    relaxed_b_a_bounds: FiniteBounds = (-2.0, 2.0)


class PfaSimModelRefConfig(StrictModel):
    label: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    learner: str = Field(min_length=1)
    fit: LearnerFitConfig


class PfaSimScenarioConfig(StrictModel):
    label: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    model: str = Field(min_length=1)
    dynamics: str = Field(min_length=1)
    coefficient_overrides: dict[str, FiniteFloat] = Field(default_factory=dict)
    role: Literal["control", "primary", "sensitivity"] = "sensitivity"
    problems_per_episode: int | None = Field(default=None, ge=1, le=100, strict=True)
    initial_state: Literal["history_terminal", "zero"] = "history_terminal"
    persona_source: Literal["full_history", "first_problem", "prior_sample"] = "full_history"
    persona_sample_seed: int | None = Field(default=None, ge=0, strict=True)
    train_persona_sample_seed: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_initial_state_and_persona_source(self) -> Self:
        if self.initial_state == "zero" and self.dynamics != "pfa":
            raise ValueError(
                f"Scenario {self.label!r}: initial_state 'zero' requires dynamics 'pfa', "
                f"got {self.dynamics!r}"
            )
        if self.persona_source == "first_problem" and self.initial_state != "zero":
            raise ValueError(
                f"Scenario {self.label!r}: persona_source 'first_problem' requires "
                f"initial_state 'zero', got {self.initial_state!r}"
            )
        if self.persona_source == "prior_sample":
            if self.dynamics != "pfa":
                raise ValueError(
                    f"Scenario {self.label!r}: persona_source 'prior_sample' requires "
                    f"dynamics 'pfa', got {self.dynamics!r}"
                )
            if self.initial_state != "zero":
                raise ValueError(
                    f"Scenario {self.label!r}: persona_source 'prior_sample' requires "
                    f"initial_state 'zero', got {self.initial_state!r}"
                )
            if self.persona_sample_seed is None:
                raise ValueError(
                    f"Scenario {self.label!r}: persona_source 'prior_sample' requires "
                    "persona_sample_seed"
                )
            if (
                self.train_persona_sample_seed is not None
                and self.train_persona_sample_seed == self.persona_sample_seed
            ):
                raise ValueError(
                    f"Scenario {self.label!r}: train_persona_sample_seed must differ from "
                    f"persona_sample_seed ({self.persona_sample_seed})"
                )
        else:
            if self.persona_sample_seed is not None:
                raise ValueError(
                    f"Scenario {self.label!r}: persona_sample_seed is only allowed when "
                    f"persona_source == 'prior_sample', got {self.persona_source!r}"
                )
            if self.train_persona_sample_seed is not None:
                raise ValueError(
                    f"Scenario {self.label!r}: train_persona_sample_seed is only allowed when "
                    f"persona_source == 'prior_sample', got {self.persona_source!r}"
                )
        return self


class OnlineAbilityConfig(StrictModel):
    hint_observation_policy: Literal["exclude_hinted"] = "exclude_hinted"
    newton_tol: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=1e-10, gt=0.0, le=1e-3, allow_inf_nan=False
    )
    newton_max_iterations: int = Field(default=50, ge=5, le=500, strict=True)
    feature_builder: Literal[
        "online-pfa-v1",
        "online-ability-only",
        "online-diff-only",
        "online-no-ability-no-diff",
    ] = "online-pfa-v1"
    val_split_seed: int = Field(default=20261125, ge=0, strict=True)


class OnlineBinSpecConfig(StrictModel):
    ability_edges: list[FiniteFloat] = Field(min_length=1)
    difficulty_edges: list[FiniteFloat] = Field(min_length=1)
    n_failure_bins: int = Field(default=4, ge=4, le=4, strict=True)
    n_progress_bins: int = Field(default=3, ge=2, le=10, strict=True)
    source_split: Literal["rl_train"] = "rl_train"
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_edges_and_sha256(self) -> Self:
        from gx.rl1.feature_builder import bin_spec_sha256

        for label, edges in (
            ("ability_edges", self.ability_edges),
            ("difficulty_edges", self.difficulty_edges),
        ):
            for left, right in pairwise(edges):
                if left >= right:
                    raise ValueError(f"{label} must be strictly increasing, got {edges!r}")
        computed = bin_spec_sha256(
            ability_edges=self.ability_edges,
            difficulty_edges=self.difficulty_edges,
            n_failure_bins=self.n_failure_bins,
            n_progress_bins=self.n_progress_bins,
            source_split=self.source_split,
        )
        if computed != self.sha256:
            raise ValueError(
                f"OnlineBinSpecConfig sha256 mismatch: expected {self.sha256!r}, got {computed!r}"
            )
        return self


class PairedEvalConfig(StrictModel):
    rng_mode: Literal["legacy", "crn"] = "crn"
    val_split_seed: int = Field(default=20261125, ge=0, strict=True)
    bootstrap_n_resamples: int = Field(default=5000, ge=100, le=50000, strict=True)
    bootstrap_seed: int = Field(default=20261125, ge=0, strict=True)
    min_personas_per_split: int = Field(default=500, ge=1, strict=True)


class PedagogicalGuardConfig(StrictModel):
    enabled: bool = True
    cap_by_meaningful_failures: bool = True
    high_ac_threshold: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.85, ge=0.0, le=1.0, allow_inf_nan=False
    )
    high_ac_max_hint: int = Field(default=1, ge=0, le=4, strict=True)
    heuristic_k: int = Field(default=2, ge=1, strict=True)


class StoppingCriterionConfig(StrictModel):
    min_passes: int = Field(default=3, ge=1, le=50, strict=True)
    max_passes: int = Field(default=10, ge=1, le=50, strict=True)
    window: int = Field(default=3, ge=2, le=20, strict=True)
    val_obj_range_tol: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.002, gt=0.0, le=0.5, allow_inf_nan=False
    )
    x_ref_argmax_change_tol: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.02, gt=0.0, le=1.0, allow_inf_nan=False
    )
    x_ref_policy: Literal["NONE"] = "NONE"
    x_ref_split: Literal["rl_val"] = "rl_val"
    q_min_visitation: int = Field(default=20, ge=1, strict=True)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.max_passes < self.min_passes:
            raise ValueError(
                f"max_passes ({self.max_passes}) must be >= min_passes ({self.min_passes})"
            )
        if self.window > self.max_passes:
            raise ValueError(f"window ({self.window}) cannot exceed max_passes ({self.max_passes})")
        return self


class DeploymentGateConfig(StrictModel):
    min_ci95_low_main_scale: FiniteFloat = 0.0
    max_other_scale_loss_sd_mult: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=1.0, gt=0.0, le=10.0, allow_inf_nan=False
    )
    require_zero_pedagogical_violations: bool = True
    min_positive_seed_fraction: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.8, gt=0.0, le=1.0, allow_inf_nan=False
    )
    require_loso_positive: bool = True
    other_scale_eval_mode: Literal["method_ii_fixed_policy_from_main_scale"] = (
        "method_ii_fixed_policy_from_main_scale"
    )


class LinUCBConfig(StrictModel):
    alpha_ucb_grid: list[Annotated[float, BeforeValidator(_reject_bool_scalar)]] = Field(
        default_factory=lambda: [0.05, 0.1, 0.25, 0.5, 1.0], min_length=1
    )
    feature_builder: Literal[
        "online-pfa-v1",
        "online-ability-only",
        "online-diff-only",
        "online-no-ability-no-diff",
    ] = "online-pfa-v1"

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        import math

        if any(not math.isfinite(a) or a < 0.0 for a in self.alpha_ucb_grid):
            raise ValueError("alpha_ucb_grid entries must be finite and >= 0")
        return self


class ThresholdGridConfig(StrictModel):
    p_ac_thresholds: list[FiniteFloat] = Field(
        default_factory=lambda: [0.5, 0.65, 0.75, 0.85], min_length=1
    )
    min_failures_grid: list[int] = Field(default_factory=lambda: [1, 2, 3], min_length=1)
    max_hint_levels: list[int] = Field(default_factory=lambda: [1, 2, 4], min_length=1)

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        if any(not (0.0 <= p <= 1.0) for p in self.p_ac_thresholds):
            raise ValueError("p_ac_thresholds must lie in [0, 1]")
        if any(f < 0 for f in self.min_failures_grid):
            raise ValueError("min_failures_grid entries must be >= 0")
        if any(not (1 <= h <= 4) for h in self.max_hint_levels):
            raise ValueError("max_hint_levels entries must lie in [1, 4]")
        return self


class RL1TrainedPolicyVariantConfig(StrictModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    reward: Literal["objective", "pfa-progress-shaping"]
    shaping_kappa: Annotated[float, BeforeValidator(_reject_bool_scalar)] | None = Field(
        default=None, ge=0.0, allow_inf_nan=False
    )
    replay: Literal["none", "fifo"]
    replay_capacity: int | None = Field(default=None, ge=1, strict=True)
    replay_batch_size: int | None = Field(default=None, ge=1, strict=True)
    replay_warmup_steps: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_variant(self) -> Self:
        if self.reward == "pfa-progress-shaping":
            if self.shaping_kappa is None:
                raise ValueError(
                    f"Variant {self.name!r}: reward 'pfa-progress-shaping' requires shaping_kappa"
                )
        elif self.shaping_kappa is not None:
            raise ValueError(
                f"Variant {self.name!r}: shaping_kappa is only allowed with 'pfa-progress-shaping'"
            )
        if self.replay == "fifo":
            if (
                self.replay_capacity is None
                or self.replay_batch_size is None
                or self.replay_warmup_steps is None
            ):
                raise ValueError(
                    f"Variant {self.name!r}: replay 'fifo' requires replay_capacity, "
                    "replay_batch_size, and replay_warmup_steps"
                )
            if self.replay_capacity < self.replay_batch_size:
                raise ValueError(
                    f"Variant {self.name!r}: replay_capacity ({self.replay_capacity}) must be "
                    f">= replay_batch_size ({self.replay_batch_size})"
                )
        elif any(
            v is not None
            for v in (self.replay_capacity, self.replay_batch_size, self.replay_warmup_steps)
        ):
            raise ValueError(
                f"Variant {self.name!r}: replay 'none' forbids replay_capacity/batch_size/warmup_steps"
            )
        return self


class RL1QTrainingConfig(StrictModel):
    alpha: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.1, gt=0.0, le=1.0, allow_inf_nan=False
    )
    discount: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.95, ge=0.0, lt=1.0, allow_inf_nan=False
    )
    epsilon_start: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=1.0, ge=0.0, le=1.0, allow_inf_nan=False
    )
    epsilon_end: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.05, ge=0.0, le=1.0, allow_inf_nan=False
    )
    epsilon_decay_fraction: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.5, gt=0.0, le=1.0, allow_inf_nan=False
    )
    n_train_passes: int = Field(default=1, ge=1, le=50, strict=True)
    eval_val_curve: bool = True
    max_workers: int = Field(default=1, ge=1, le=64, strict=True)
    baseline_variant: str = Field(default="q-base", min_length=1)
    variants: list[RL1TrainedPolicyVariantConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_training(self) -> Self:
        if self.epsilon_start < self.epsilon_end:
            raise ValueError(
                f"epsilon_start ({self.epsilon_start}) must be >= epsilon_end ({self.epsilon_end})"
            )
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise ValueError("Trained Q-learning variant names must be unique")
        if self.baseline_variant not in names:
            raise ValueError(
                f"baseline_variant {self.baseline_variant!r} must be listed in q_training.variants"
            )
        return self


class PfaModelReproducibilityConfig(StrictModel):
    model: str = Field(min_length=1)
    expected_run_id: str = Field(min_length=1)
    expected_coefficients: dict[str, FiniteFloat] = Field(min_length=1)
    coefficient_tolerance: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        gt=0.0, allow_inf_nan=False
    )


class ScenarioSimReproducibilityConfig(StrictModel):
    scenario: str = Field(min_length=1)
    expected_run_id: str = Field(min_length=1)
    scale: FiniteFloat = 1.0
    objective_lambda: FiniteFloat = 0.1
    expected_objectives: dict[str, FiniteFloat] = Field(min_length=4)
    expected_objective_sds: dict[str, FiniteFloat] = Field(default_factory=dict)
    mean_tolerance: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        gt=0.0, allow_inf_nan=False
    )


LogisticStaticSimReproducibilityConfig = ScenarioSimReproducibilityConfig


class PfaSimReproducibilityConfig(StrictModel):
    pfa_model: PfaModelReproducibilityConfig
    logistic_static_sim: ScenarioSimReproducibilityConfig | None = None
    pfa_main_sim: ScenarioSimReproducibilityConfig | None = None
    pfa_new_sim: ScenarioSimReproducibilityConfig | None = None
    pfa_prior_sim: ScenarioSimReproducibilityConfig | None = None

    def scenario_gates(self) -> list[tuple[str, str, ScenarioSimReproducibilityConfig]]:
        gates: list[tuple[str, str, ScenarioSimReproducibilityConfig]] = []
        if self.logistic_static_sim is not None:
            gates.append(
                (
                    "logistic_static_sim",
                    "Logistic-static simulation reproducibility gate (b)",
                    self.logistic_static_sim,
                )
            )
        if self.pfa_main_sim is not None:
            gates.append(
                (
                    "pfa_main_sim",
                    "PFA-main simulation reproducibility gate (c)",
                    self.pfa_main_sim,
                )
            )
        if self.pfa_new_sim is not None:
            gates.append(
                (
                    "pfa_new_sim",
                    "PFA-new simulation reproducibility gate (d)",
                    self.pfa_new_sim,
                )
            )
        if self.pfa_prior_sim is not None:
            gates.append(
                (
                    "pfa_prior_sim",
                    "PFA-prior simulation reproducibility gate (e)",
                    self.pfa_prior_sim,
                )
            )
        return gates

    @model_validator(mode="after")
    def require_at_least_one_scenario_gate(self) -> Self:
        if not self.scenario_gates():
            raise ValueError("PfaSimReproducibilityConfig requires at least one scenario gate")
        return self


class PfaSimRankingPairConfig(StrictModel):
    left_scenario: str = Field(min_length=1)
    right_scenario: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_distinct_scenarios(self) -> Self:
        if self.left_scenario == self.right_scenario:
            raise ValueError("Ranking comparison pair requires two distinct scenario labels")
        return self


class RL1PfaSimConfig(StrictModel):
    models: list[PfaSimModelRefConfig] = Field(min_length=1)
    scenarios: list[PfaSimScenarioConfig] = Field(min_length=2)
    control_scenario: str = Field(min_length=1)
    primary_scenario: str = Field(min_length=1)
    sensitivity_scenarios: list[str] = Field(default_factory=list)
    ranking_comparisons: list[PfaSimRankingPairConfig] = Field(default_factory=list)
    reproducibility: PfaSimReproducibilityConfig | None = None
    q_training: RL1QTrainingConfig | None = None

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        model_labels = [m.label for m in self.models]
        if len(set(model_labels)) != len(model_labels):
            raise ValueError("PFA sim model labels must be unique")
        scenario_labels = [s.label for s in self.scenarios]
        if len(set(scenario_labels)) != len(scenario_labels):
            raise ValueError("PFA sim scenario labels must be unique")
        models_by_label = {m.label: m for m in self.models}
        known_scenarios = set(scenario_labels)
        for scenario in self.scenarios:
            model_spec = models_by_label.get(scenario.model)
            if model_spec is None:
                raise ValueError(
                    f"Scenario {scenario.label!r} references unknown model {scenario.model!r}"
                )
            _validate_learner_simulator_pair(
                model_spec.learner,
                scenario.dynamics,
                context=f"PFA sim scenario {scenario.label!r}",
            )
        ordered = [self.control_scenario, self.primary_scenario, *self.sensitivity_scenarios]
        if len(set(ordered)) != len(ordered):
            raise ValueError(
                "control_scenario, primary_scenario, sensitivity_scenarios must be distinct"
            )
        for name in ordered:
            if name not in known_scenarios:
                raise ValueError(f"Unknown PFA sim scenario reference: {name!r}")
        for pair in self.ranking_comparisons:
            for side in (pair.left_scenario, pair.right_scenario):
                if side not in known_scenarios:
                    raise ValueError(f"Unknown scenario in ranking_comparisons: {side!r}")
        if self.reproducibility is not None:
            if self.reproducibility.pfa_model.model not in models_by_label:
                raise ValueError(
                    f"Unknown reproducibility model: {self.reproducibility.pfa_model.model!r}"
                )
            for _, _, gate in self.reproducibility.scenario_gates():
                if gate.scenario not in known_scenarios:
                    raise ValueError(f"Unknown reproducibility scenario: {gate.scenario!r}")
        if self.q_training is not None:
            uses_pfa_shaping = any(
                v.reward == "pfa-progress-shaping" for v in self.q_training.variants
            )
            for scenario in self.scenarios:
                model_spec = models_by_label[scenario.model]
                if uses_pfa_shaping and (scenario.dynamics != "pfa" or model_spec.learner != "pfa"):
                    raise ValueError(
                        f"Scenario {scenario.label!r}: reward 'pfa-progress-shaping' requires "
                        f"PFA dynamics and PFA learner model, got dynamics={scenario.dynamics!r}, "
                        f"learner={model_spec.learner!r}"
                    )
                if (
                    scenario.persona_source == "prior_sample"
                    and scenario.train_persona_sample_seed is None
                ):
                    raise ValueError(
                        f"Scenario {scenario.label!r}: q_training with persona_source "
                        "'prior_sample' requires train_persona_sample_seed"
                    )
        return self


def _default_lr_strategies() -> list[Literal["constant", "visit-decay"]]:
    return ["constant", "visit-decay"]


class ExtendedQConfig(StrictModel):
    discount: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=1.0, gt=0.0, le=1.0, allow_inf_nan=False
    )
    lr_strategies: list[Literal["constant", "visit-decay"]] = Field(
        default_factory=_default_lr_strategies, min_length=1
    )
    epsilon_start: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=1.0, ge=0.0, le=1.0, allow_inf_nan=False
    )
    epsilon_end: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.05, ge=0.0, le=1.0, allow_inf_nan=False
    )
    epsilon_decay_fraction: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.5, gt=0.0, le=1.0, allow_inf_nan=False
    )
    replay_capacity: int = Field(default=50000, ge=1, strict=True)
    replay_batch_size: int = Field(default=32, ge=1, strict=True)
    replay_warmup_steps: int = Field(default=1000, ge=0, strict=True)
    run_gd4_reward_control: bool = True
    gd4_reward_discount: Annotated[float, BeforeValidator(_reject_bool_scalar)] = Field(
        default=0.95, ge=0.0, lt=1.0, allow_inf_nan=False
    )
    run_gd4_replay_baseline: bool = True
    gd4_replay_passes: int = Field(default=5, ge=1, le=50, strict=True)

    @model_validator(mode="after")
    def validate_q_extended(self) -> Self:
        if self.epsilon_start < self.epsilon_end:
            raise ValueError("epsilon_start must be >= epsilon_end")
        if self.replay_capacity < self.replay_batch_size:
            raise ValueError("replay_capacity must be >= replay_batch_size")
        if len(set(self.lr_strategies)) != len(self.lr_strategies):
            raise ValueError("lr_strategies entries must be unique")
        return self


class RL1Gd5Config(StrictModel):
    models: list[PfaSimModelRefConfig] = Field(min_length=1)
    scenarios: list[PfaSimScenarioConfig] = Field(min_length=1)
    primary_scenario: str = Field(default="pfa-main", min_length=1)
    secondary_scenarios: list[str] = Field(default_factory=lambda: ["pfa-prior"])
    reproducibility: PfaSimReproducibilityConfig | None = None
    reproducibility_seeds: list[int] = Field(default_factory=lambda: [11, 22, 33], min_length=3)
    eval_seeds: list[int] = Field(
        default_factory=lambda: [11, 22, 33, 44, 55, 66, 77, 88, 99, 110], min_length=5
    )
    scales: list[FiniteFloat] = Field(default_factory=lambda: [0.0, 0.5, 1.0, 2.0], min_length=2)
    online_ability: OnlineAbilityConfig = Field(default_factory=OnlineAbilityConfig)
    paired_eval: PairedEvalConfig = Field(default_factory=PairedEvalConfig)
    pedagogical_guard: PedagogicalGuardConfig = Field(default_factory=PedagogicalGuardConfig)
    stopping: StoppingCriterionConfig = Field(default_factory=StoppingCriterionConfig)
    deployment_gate: DeploymentGateConfig = Field(default_factory=DeploymentGateConfig)
    linucb: LinUCBConfig = Field(default_factory=LinUCBConfig)
    threshold_grid: ThresholdGridConfig = Field(default_factory=ThresholdGridConfig)
    q_extended: ExtendedQConfig = Field(default_factory=ExtendedQConfig)
    run_feature_ablation: bool = True
    run_diagnostic_oracle: bool = True
    run_method_i_retrained_comparison: bool = True
    max_workers: int = Field(default=12, ge=1, le=64, strict=True)

    @model_validator(mode="after")
    def validate_gd5(self) -> Self:
        model_labels = [m.label for m in self.models]
        if len(set(model_labels)) != len(model_labels):
            raise ValueError("GD5 model labels must be unique")
        scenario_labels = [s.label for s in self.scenarios]
        if len(set(scenario_labels)) != len(scenario_labels):
            raise ValueError("GD5 scenario labels must be unique")
        known_models = set(model_labels)
        known_scenarios = set(scenario_labels)
        for scenario in self.scenarios:
            if scenario.model not in known_models:
                raise ValueError(
                    f"GD5 scenario {scenario.label!r} references unknown model {scenario.model!r}"
                )
        if self.primary_scenario not in known_scenarios:
            raise ValueError(f"GD5 unknown primary_scenario: {self.primary_scenario!r}")
        for sec in self.secondary_scenarios:
            if sec not in known_scenarios or sec == self.primary_scenario:
                raise ValueError(f"GD5 invalid secondary_scenario: {sec!r}")
        if len(set(self.eval_seeds)) != len(self.eval_seeds) or any(s < 0 for s in self.eval_seeds):
            raise ValueError("GD5 eval_seeds must be distinct nonnegative integers")
        if len(set(self.reproducibility_seeds)) != len(self.reproducibility_seeds) or any(
            s < 0 for s in self.reproducibility_seeds
        ):
            raise ValueError("GD5 reproducibility_seeds must be distinct nonnegative integers")
        scale_set = {float(s) for s in self.scales}
        if len(scale_set) != len(self.scales) or any(s < 0.0 for s in scale_set):
            raise ValueError("GD5 scales must be distinct nonnegative finite floats")
        if 0.0 not in scale_set or 1.0 not in scale_set:
            raise ValueError("GD5 scales must include both 0.0 (control, R5.4) and 1.0 (primary)")
        if self.reproducibility is not None:
            if self.reproducibility.pfa_model.model not in known_models:
                raise ValueError(
                    f"Unknown GD5 reproducibility model: {self.reproducibility.pfa_model.model!r}"
                )
            for _, _, gate in self.reproducibility.scenario_gates():
                if gate.scenario not in known_scenarios:
                    raise ValueError(f"Unknown GD5 reproducibility scenario: {gate.scenario!r}")
        return self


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
    learner: LearnerSpec = Field(default_factory=LearnerSpec)
    simulator: SimulatorSpec = Field(default_factory=SimulatorSpec)
    learner_fit: LearnerFitConfig = Field(default_factory=LearnerFitConfig)
    diagnostic: RL1DiagnosticConfig = Field(default_factory=RL1DiagnosticConfig)
    learner_eval: RL1LearnerEvalConfig | None = None
    pfa_sim: RL1PfaSimConfig | None = None
    gd5: RL1Gd5Config | None = None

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
        _validate_learner_simulator_pair(
            self.learner.name,
            self.simulator.name,
            context="RL1 config",
        )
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
    kind: Literal[
        "smoke",
        "rl1",
        "rl1-diagnostic",
        "rl1-learner-eval",
        "rl1-pfa-sim",
        "rl1-gd5",
        "baseline",
    ]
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
        if self.kind in {"rl1", "rl1-diagnostic", "rl1-learner-eval", "rl1-pfa-sim", "rl1-gd5"}:
            if self.module != "rl1" or self.rl1 is None:
                raise ValueError(f"Kind {self.kind!r} requires module rl1 and rl1 settings")
            if self.dataset.source == "local":
                raise ValueError("RL1 production data must come from a pinned HF snapshot")
        if self.kind == "rl1-gd5":
            assert self.rl1 is not None
            if self.rl1.gd5 is None:
                raise ValueError("Kind 'rl1-gd5' requires rl1.gd5 settings")
            if self.dataset.source == "hf" and self.rl1.gd5.reproducibility is None:
                raise ValueError("HF 'rl1-gd5' requires rl1.gd5.reproducibility baseline gates")
        if self.kind == "rl1-learner-eval":
            assert self.rl1 is not None
            if self.rl1.learner_eval is None:
                raise ValueError("Kind 'rl1-learner-eval' requires rl1.learner_eval settings")
            if self.dataset.source == "hf" and self.rl1.learner_eval.reproducibility is None:
                raise ValueError(
                    "HF 'rl1-learner-eval' requires rl1.learner_eval.reproducibility baseline guard"
                )
        if self.kind == "rl1-pfa-sim":
            assert self.rl1 is not None
            if self.rl1.pfa_sim is None:
                raise ValueError("Kind 'rl1-pfa-sim' requires rl1.pfa_sim settings")
            if self.dataset.source == "hf" and self.rl1.pfa_sim.reproducibility is None:
                raise ValueError(
                    "HF 'rl1-pfa-sim' requires rl1.pfa_sim.reproducibility baseline gates"
                )
            if self.rl1.pfa_sim.q_training is not None:
                fixed_names = {p.name for p in self.rl1.policies}
                trained_names = {v.name for v in self.rl1.pfa_sim.q_training.variants}
                overlap = fixed_names & trained_names
                if overlap:
                    raise ValueError(
                        "q_training variant names cannot collide with fixed rl1.policies: "
                        f"{sorted(overlap)}"
                    )
            repro = self.rl1.pfa_sim.reproducibility
            if repro is not None:
                policy_names = {p.name for p in self.rl1.policies}
                for _, _, sim_gate in repro.scenario_gates():
                    if sim_gate.scale not in self.rl1.hints.sensitivity_scales:
                        raise ValueError(
                            "Reproducibility check scale must be in sensitivity_scales"
                        )
                    if sim_gate.objective_lambda not in self.rl1.objective_lambdas:
                        raise ValueError(
                            "Reproducibility check lambda must be in objective_lambdas"
                        )
                    missing_policies = policy_names - set(sim_gate.expected_objectives)
                    if missing_policies:
                        raise ValueError(
                            "Reproducibility expected_objectives missing policies: "
                            f"{sorted(missing_policies)}"
                        )
        return self


def load_config(path: str | Path) -> ExperimentConfig:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(value)


class ConfigStrategy(Protocol):
    @property
    def kind_name(self) -> str: ...
    @property
    def requires_module_registry(self) -> bool: ...
    @property
    def requires_serving_env(self) -> bool: ...
    def required_module_name(self, raw: Json) -> str | None: ...
    def matches(self, raw: Json) -> bool: ...
    def experiment_name(self, path: Path, raw: Json) -> str: ...
    def tracking(self, path: Path, raw: Json) -> TrackingConfig: ...
    def gpu_budget(self, path: Path, raw: Json) -> GpuBudget: ...
    def storage_root(self, path: Path, raw: Json) -> str | None: ...
    def wrap_runner(self, runner: list[str]) -> list[str]: ...


class BaselineQueueConfigStrategy:
    kind_name = "baseline-queue"
    requires_module_registry = False

    @property
    def requires_serving_env(self) -> bool:
        return True

    def required_module_name(self, raw: Json) -> str | None:
        return None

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

    def storage_root(self, path: Path, raw: Json) -> str | None:
        from gx.baseline.queue import QueueConfig

        return QueueConfig.model_validate(raw).storage_root

    def wrap_runner(self, runner: list[str]) -> list[str]:
        import shlex

        return ["sg", "docker", "-c", shlex.join(runner)]


class ModuleConfigStrategy:
    kind_name = "module"
    requires_module_registry = True

    def required_module_name(self, raw: Json) -> str | None:
        name = str(raw.get("module", "")).strip()
        return name or None

    def __init__(
        self,
        raw: Json | None = None,
        *,
        requires_model: bool | None = None,
        module_registry: "ModuleRegistry | None" = None,
    ) -> None:
        self.raw = raw if raw is not None else {}
        self.requires_model = requires_model
        self.module_registry = module_registry

    def _has_serving(self) -> bool:
        has_model_serving = isinstance(self.raw.get("models"), list) and any(
            isinstance(item, dict) and "serving" in item for item in self.raw["models"]
        )
        return "serving" in self.raw or has_model_serving

    @property
    def requires_serving_env(self) -> bool:
        return self._has_serving()

    def matches(self, raw: Json) -> bool:
        return "run_kind" in raw

    def experiment_name(self, path: Path, raw: Json) -> str:
        from gx.framework.runner import load_module_run_spec

        return load_module_run_spec(path).module

    def tracking(self, path: Path, raw: Json) -> TrackingConfig:
        from gx.framework.runner import load_module_run_spec

        return load_module_run_spec(path).tracking

    def gpu_budget(self, path: Path, raw: Json) -> GpuBudget:
        from gx.framework.runner import load_module_run_spec

        spec = load_module_run_spec(path)
        requires_model = self.requires_model
        if requires_model is None and self.module_registry is not None:
            requires_model = self.module_registry.get(spec.module).requires_model
        if requires_model is False:
            return GpuBudget(vram_budget_gb=0)
        if spec.gpu is not None:
            return spec.gpu
        if spec.models:
            budgets = [m.gpu for m in spec.models if m.gpu is not None]
            if len(budgets) == len(spec.models):
                return max(budgets, key=lambda b: b.required_mib)
            raise ValueError(
                f"Module {spec.module!r} requires 'gpu' budget for every model in 'models'"
            )
        raise ValueError(f"Module {spec.module!r} requires model but has no 'gpu' budget")

    def storage_root(self, path: Path, raw: Json) -> str | None:
        from gx.framework.runner import load_module_run_spec

        spec = load_module_run_spec(path)
        if spec.storage_root is not None and spec.storage_root.strip():
            return spec.storage_root.strip()
        if self._has_serving():
            raise ValueError(f"Module {spec.module!r} requires 'storage_root'")
        return None

    def wrap_runner(self, runner: list[str]) -> list[str]:
        import shlex

        if self._has_serving():
            return ["sg", "docker", "-c", shlex.join(runner)]
        return runner


class ExperimentConfigStrategy:
    kind_name = "experiment"
    requires_module_registry = False

    @property
    def requires_serving_env(self) -> bool:
        return False

    def required_module_name(self, raw: Json) -> str | None:
        return None

    def matches(self, raw: Json) -> bool:
        return "kind" in raw and raw.get("kind") != "baseline-queue"

    def experiment_name(self, path: Path, raw: Json) -> str:
        return load_config(path).module

    def tracking(self, path: Path, raw: Json) -> TrackingConfig:
        return load_config(path).tracking

    def gpu_budget(self, path: Path, raw: Json) -> GpuBudget:
        return load_config(path).gpu

    def storage_root(self, path: Path, raw: Json) -> str | None:
        return None

    def wrap_runner(self, runner: list[str]) -> list[str]:
        return runner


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
    *,
    requires_model: bool | None = None,
    module_registry: "ModuleRegistry | None" = None,
) -> tuple[ConfigStrategy, Path, Json]:
    p = Path(path)
    loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Config YAML must be a mapping")
    raw: Json = loaded
    reg = registry if registry is not None else default_config_kind_registry()
    strategy = reg.classify(raw)
    if isinstance(strategy, ModuleConfigStrategy):
        strategy = ModuleConfigStrategy(
            raw=raw,
            requires_model=requires_model,
            module_registry=module_registry,
        )
    return strategy, p, raw


def classify_config(path: str | Path, registry: ConfigKindRegistry | None = None) -> str:
    strategy, _, _ = resolve_config_strategy(path, registry)
    return strategy.kind_name
