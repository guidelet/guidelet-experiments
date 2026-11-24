"""Causal online feature builders, Strategy+Registry, and quantile BinSpec for RL-1 Stage 5 (R5.2).

Does NOT modify Stage 4's observation_to_state / StateIndexer encoder in q_learning.py.
Never accepts or reads true persona ability.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from gx.ports import Json
from gx.registry import Registry
from gx.rl1.online_ability import AbilityEstimate, OnlineAbilityEstimator

MAX_ONLINE_FEATURE_DIM = 15
FAILURE_BIN_LABELS: tuple[str, ...] = ("0", "1", "2-3", ">=4")


@dataclass(frozen=True)
class OnlineFeatureContext:
    """Strictly causal observables at decision step t (never contains true persona ability)."""

    ability: AbilityEstimate
    difficulty_std: float
    p_ac_no_hint: float
    meaningful_failures: int
    episode_solved_count: int
    problem_index: int
    problems_per_episode: int
    cross_successes: int

    def __post_init__(self) -> None:
        for field_name, val in (
            ("theta_hat", self.ability.theta_hat),
            ("laplace_sd", self.ability.laplace_sd),
            ("difficulty_std", self.difficulty_std),
            ("p_ac_no_hint", self.p_ac_no_hint),
        ):
            if not np.isfinite(val):
                raise ValueError(f"OnlineFeatureContext.{field_name} must be finite, got {val!r}")
        if not (0.0 <= self.p_ac_no_hint <= 1.0):
            raise ValueError(
                f"OnlineFeatureContext.p_ac_no_hint must be in [0, 1], got {self.p_ac_no_hint!r}"
            )
        if self.ability.laplace_sd <= 0.0:
            raise ValueError(
                f"OnlineFeatureContext.ability.laplace_sd must be > 0, got {self.ability.laplace_sd!r}"
            )
        if (
            self.meaningful_failures < 0
            or self.episode_solved_count < 0
            or self.problem_index < 0
            or self.cross_successes < 0
        ):
            raise ValueError("OnlineFeatureContext integer counts must be nonnegative")
        if self.problems_per_episode < 1:
            raise ValueError(
                f"problems_per_episode must be >= 1, got {self.problems_per_episode!r}"
            )


def build_online_context_from_step(
    *,
    estimator: OnlineAbilityEstimator,
    difficulty_std: float,
    meaningful_failures: int,
    episode_solved_count: int,
    problem_index: int,
    problems_per_episode: int,
    cross_successes: int,
    cross_failures: int,
) -> OnlineFeatureContext:
    """Assemble causal OnlineFeatureContext at step t without touching true persona ability."""
    est = estimator.estimate()
    p_ac = estimator.predict_ac_no_hint(
        difficulty_std=difficulty_std,
        cross_successes=cross_successes,
        cross_failures=cross_failures,
        within_failures=meaningful_failures,
    )
    return OnlineFeatureContext(
        ability=est,
        difficulty_std=float(difficulty_std),
        p_ac_no_hint=p_ac,
        meaningful_failures=int(meaningful_failures),
        episode_solved_count=int(episode_solved_count),
        problem_index=int(problem_index),
        problems_per_episode=int(problems_per_episode),
        cross_successes=int(cross_successes),
    )


@dataclass(frozen=True)
class FeatureVector:
    """Validated finite continuous feature vector (<= 15 dimensions) with schema metadata."""

    schema_version: str
    names: tuple[str, ...]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.values.ndim != 1 or self.values.shape[0] != len(self.names):
            raise ValueError("FeatureVector values must be 1D with length matching names")
        if len(self.names) == 0 or len(self.names) > MAX_ONLINE_FEATURE_DIM:
            raise ValueError(
                f"FeatureVector dimension must be in [1, {MAX_ONLINE_FEATURE_DIM}], "
                f"got {len(self.names)}"
            )
        if not np.all(np.isfinite(self.values)):
            raise ValueError("FeatureVector contains non-finite values")


class FeatureBuilderStrategy(Protocol):
    """Strategy transforming causal OnlineFeatureContext into a bounded FeatureVector."""

    @property
    def name(self) -> str: ...

    @property
    def feature_names(self) -> tuple[str, ...]: ...

    def build(self, ctx: OnlineFeatureContext) -> FeatureVector: ...


def _base_feature_map(ctx: OnlineFeatureContext) -> dict[str, float]:
    # Uncertainty feature choice (R5.2): Laplace SD (not raw n_obs) because it measures posterior
    # uncertainty of theta_hat directly via Fisher information sum(p*(1-p)) + 1/sigma_train^2,
    # distinguishing informative (p~0.5) from saturated (p~0.99) observations in logit units.
    progress = float(min(ctx.problem_index, ctx.problems_per_episode)) / float(
        ctx.problems_per_episode
    )
    theta = float(ctx.ability.theta_hat)
    diff = float(ctx.difficulty_std)
    return {
        "bias": 1.0,
        "theta_hat": theta,
        "difficulty_std": diff,
        "p_ac_no_hint": float(ctx.p_ac_no_hint),
        "log1p_failures": float(np.log1p(ctx.meaningful_failures)),
        "log1p_episode_solved": float(np.log1p(ctx.episode_solved_count)),
        "uncertainty_laplace_sd": float(ctx.ability.laplace_sd),
        "progress": progress,
        "theta_x_difficulty": float(theta * diff),
    }


class _SubsetFeatureBuilder:
    """Reusable strategy building a validated named subset of causal online features."""

    def __init__(self, name: str, feature_names: tuple[str, ...]) -> None:
        if len(feature_names) == 0 or len(feature_names) > MAX_ONLINE_FEATURE_DIM:
            raise ValueError(
                f"Feature builder {name!r} dim must be in [1, {MAX_ONLINE_FEATURE_DIM}]"
            )
        self._name = name
        self._feature_names = feature_names

    @property
    def name(self) -> str:
        return self._name

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    def build(self, ctx: OnlineFeatureContext) -> FeatureVector:
        fmap = _base_feature_map(ctx)
        arr = np.asarray([fmap[k] for k in self._feature_names], dtype=np.float64)
        return FeatureVector(schema_version=self._name, names=self._feature_names, values=arr)


ONLINE_PFA_V1_NAMES: tuple[str, ...] = (
    "bias",
    "theta_hat",
    "difficulty_std",
    "p_ac_no_hint",
    "log1p_failures",
    "log1p_episode_solved",
    "uncertainty_laplace_sd",
    "progress",
    "theta_x_difficulty",
)
ONLINE_ABILITY_ONLY_NAMES: tuple[str, ...] = (
    "bias",
    "theta_hat",
    "p_ac_no_hint",
    "log1p_failures",
    "log1p_episode_solved",
    "uncertainty_laplace_sd",
    "progress",
)
ONLINE_DIFF_ONLY_NAMES: tuple[str, ...] = (
    "bias",
    "difficulty_std",
    "p_ac_no_hint",
    "log1p_failures",
    "log1p_episode_solved",
    "uncertainty_laplace_sd",
    "progress",
)
ONLINE_NO_ABILITY_NO_DIFF_NAMES: tuple[str, ...] = (
    "bias",
    "p_ac_no_hint",
    "log1p_failures",
    "log1p_episode_solved",
    "uncertainty_laplace_sd",
    "progress",
)


class FeatureBuilderRegistry(Registry[FeatureBuilderStrategy]):
    """Registry mapping online feature builder schema names to strategies."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate feature builder: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown feature builder: {name}"),
        )

    def register_strategy(self, strategy: FeatureBuilderStrategy) -> None:
        self.register(strategy.name, strategy)


def default_feature_builder_registry() -> FeatureBuilderRegistry:
    """Create default FeatureBuilderRegistry with full v1 and R5.3a ablation schemas."""
    registry = FeatureBuilderRegistry()
    registry.register_strategy(_SubsetFeatureBuilder("online-pfa-v1", ONLINE_PFA_V1_NAMES))
    registry.register_strategy(
        _SubsetFeatureBuilder("online-ability-only", ONLINE_ABILITY_ONLY_NAMES)
    )
    registry.register_strategy(_SubsetFeatureBuilder("online-diff-only", ONLINE_DIFF_ONLY_NAMES))
    registry.register_strategy(
        _SubsetFeatureBuilder("online-no-ability-no-diff", ONLINE_NO_ABILITY_NO_DIFF_NAMES)
    )
    return registry


def failure_bin(meaningful_failures: int) -> int:
    """Map meaningful_failures to 4 fixed bins: {0}->0, {1}->1, {2,3}->2, {>=4}->3."""
    if meaningful_failures < 0:
        raise ValueError(f"meaningful_failures must be >= 0, got {meaningful_failures!r}")
    if meaningful_failures == 0:
        return 0
    if meaningful_failures == 1:
        return 1
    if meaningful_failures <= 3:
        return 2
    return 3


def progress_bin(problem_index: int, problems_per_episode: int, n_bins: int = 3) -> int:
    """Map episode progress problem_index / problems_per_episode into [0, n_bins - 1]."""
    if problem_index < 0 or problems_per_episode < 1 or n_bins < 1:
        raise ValueError(
            f"Invalid progress_bin inputs: problem_index={problem_index!r}, "
            f"problems_per_episode={problems_per_episode!r}, n_bins={n_bins!r}"
        )
    frac = min(float(problem_index) / float(problems_per_episode), 1.0)
    idx = int(frac * n_bins)
    return min(idx, n_bins - 1)


def _validate_strictly_increasing_edges(edges: Sequence[float], label: str) -> tuple[float, ...]:
    if len(edges) == 0:
        raise ValueError(f"{label} edges must be non-empty")
    vals = tuple(float(e) for e in edges)
    if not all(np.isfinite(e) for e in vals):
        raise ValueError(f"{label} edges must be finite, got {vals!r}")
    for left, right in pairwise(vals):
        if left >= right:
            raise ValueError(f"{label} edges must be strictly increasing, got {vals!r}")
    return vals


def fit_quantile_edges(values: Sequence[float], n_bins: int, *, label: str = "quantile") -> tuple[float, ...]:
    """Compute strictly increasing quantile bin edges (n_bins - 1 thresholds) on RL-train."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins!r}")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < n_bins:
        raise ValueError(f"Need at least {n_bins} finite values to fit {label} bins, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in {label} bin fitting input")
    probs = [float(k) / float(n_bins) for k in range(1, n_bins)]
    raw_edges = [float(v) for v in np.quantile(arr, probs)]
    return _validate_strictly_increasing_edges(raw_edges, label)


def digitize_bin(value: float, edges: Sequence[float]) -> int:
    """Assign value to bin index using half-open intervals [e_{i-1}, e_i) (right=False)."""
    if not np.isfinite(value):
        raise ValueError(f"Cannot bin non-finite value {value!r}")
    validated = _validate_strictly_increasing_edges(edges, "bin")
    idx = 0
    for edge in validated:
        if float(value) >= edge:
            idx += 1
        else:
            break
    return idx


def bin_spec_sha256(
    *,
    ability_edges: Sequence[float],
    difficulty_edges: Sequence[float],
    n_failure_bins: int,
    n_progress_bins: int,
    source_split: str,
) -> str:
    """Compute canonical SHA-256 hex digest of an OnlineBinSpec payload."""
    payload = {
        "ability_edges": [float(e) for e in ability_edges],
        "difficulty_edges": [float(e) for e in difficulty_edges],
        "n_failure_bins": int(n_failure_bins),
        "n_progress_bins": int(n_progress_bins),
        "source_split": str(source_split),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class OnlineBinSpec:
    """Frozen RL-train quantile bin specification with SHA-256 integrity verification."""

    ability_edges: tuple[float, ...]
    difficulty_edges: tuple[float, ...]
    n_failure_bins: int = 4
    n_progress_bins: int = 3
    source_split: str = "rl_train"

    def __post_init__(self) -> None:
        _validate_strictly_increasing_edges(self.ability_edges, "ability")
        _validate_strictly_increasing_edges(self.difficulty_edges, "difficulty")
        if self.n_failure_bins != 4:
            raise ValueError(
                f"OnlineBinSpec currently defines 4 failure bins {{0,1,2-3,>=4}}, got {self.n_failure_bins}"
            )
        if self.n_progress_bins < 2:
            raise ValueError(f"n_progress_bins must be >= 2, got {self.n_progress_bins}")

    @property
    def n_ability_bins(self) -> int:
        return len(self.ability_edges) + 1

    @property
    def n_difficulty_bins(self) -> int:
        return len(self.difficulty_edges) + 1

    @property
    def n_states(self) -> int:
        return (
            self.n_ability_bins
            * self.n_difficulty_bins
            * self.n_failure_bins
            * self.n_progress_bins
        )

    def sha256(self) -> str:
        return bin_spec_sha256(
            ability_edges=self.ability_edges,
            difficulty_edges=self.difficulty_edges,
            n_failure_bins=self.n_failure_bins,
            n_progress_bins=self.n_progress_bins,
            source_split=self.source_split,
        )

    def state_bins(
        self,
        *,
        theta_hat: float,
        difficulty_std: float,
        meaningful_failures: int,
        problem_index: int,
        problems_per_episode: int,
    ) -> tuple[int, int, int, int]:
        return (
            digitize_bin(theta_hat, self.ability_edges),
            digitize_bin(difficulty_std, self.difficulty_edges),
            failure_bin(meaningful_failures),
            progress_bin(problem_index, problems_per_episode, self.n_progress_bins),
        )

    def to_dict(self) -> Json:
        return {
            "ability_edges": [float(e) for e in self.ability_edges],
            "difficulty_edges": [float(e) for e in self.difficulty_edges],
            "n_failure_bins": self.n_failure_bins,
            "n_progress_bins": self.n_progress_bins,
            "source_split": self.source_split,
            "sha256": self.sha256(),
        }

    @classmethod
    def fit_from_rl_train(
        cls,
        *,
        ability_values: Sequence[float],
        difficulty_std_values: Sequence[float],
        n_ability_bins: int = 4,
        n_difficulty_bins: int = 3,
        n_progress_bins: int = 3,
    ) -> OnlineBinSpec:
        return cls(
            ability_edges=fit_quantile_edges(ability_values, n_ability_bins, label="ability"),
            difficulty_edges=fit_quantile_edges(
                difficulty_std_values, n_difficulty_bins, label="difficulty"
            ),
            n_failure_bins=4,
            n_progress_bins=n_progress_bins,
            source_split="rl_train",
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OnlineBinSpec:
        spec = cls(
            ability_edges=tuple(float(v) for v in data["ability_edges"]),
            difficulty_edges=tuple(float(v) for v in data["difficulty_edges"]),
            n_failure_bins=int(data.get("n_failure_bins", 4)),
            n_progress_bins=int(data.get("n_progress_bins", 3)),
            source_split=str(data.get("source_split", "rl_train")),
        )
        expected_sha = data.get("sha256")
        if expected_sha is not None and str(expected_sha) != spec.sha256():
            raise ValueError(
                f"OnlineBinSpec sha256 mismatch: expected {expected_sha!r}, computed {spec.sha256()!r}"
            )
        return spec
