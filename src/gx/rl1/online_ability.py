"""Causal online 1-parameter MAP ability estimator for extended PFA (R5.2).

Uses locked extended PFA ("PFA mở rộng") dynamics coefficients from the scenario
artifact and prior N(0, ability_sd_train^2) from the fitted LearnerModel.
Never reads true persona ability; strictly uses observations up to step t.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit

from gx.registry import Registry
from gx.rl1.features import compute_pfa_features
from gx.rl1.model import PFA_FEATURE_NAMES, LearnerModel

DEFAULT_NEWTON_TOL = 1e-10
DEFAULT_NEWTON_MAX_ITER = 50


class AbilityEstimationError(RuntimeError):
    """Raised when online 1D Newton MAP estimation fails to converge or hits invalid numerics."""


@dataclass(frozen=True)
class SubmissionObservation:
    """Single causal Bernoulli submission observation under extended PFA."""

    ac: int
    difficulty_std: float
    prior_cross_successes: int
    prior_cross_failures: int
    prior_within_failures: int
    hint_level: int = 0

    def __post_init__(self) -> None:
        if self.ac not in (0, 1):
            raise ValueError(f"SubmissionObservation.ac must be 0 or 1, got {self.ac!r}")
        if not np.isfinite(self.difficulty_std):
            raise ValueError(
                f"SubmissionObservation.difficulty_std must be finite, got {self.difficulty_std!r}"
            )
        if (
            self.prior_cross_successes < 0
            or self.prior_cross_failures < 0
            or self.prior_within_failures < 0
        ):
            raise ValueError("SubmissionObservation prior counts must be nonnegative")
        if self.hint_level < 0:
            raise ValueError(
                f"SubmissionObservation.hint_level must be nonnegative, got {self.hint_level!r}"
            )


@dataclass(frozen=True)
class AbilityEstimate:
    """Online MAP ability estimate, Laplace uncertainty SD, and solver diagnostics."""

    theta_hat: float
    laplace_sd: float
    n_obs: int
    n_excluded_hinted: int
    iterations: int
    grad_abs: float


@dataclass(frozen=True)
class ExtendedPfaParams:
    """Validated locked coefficients and prior scale of an extended PFA scenario model."""

    intercept: float
    b_d: float
    gamma: float
    rho: float
    b_w: float
    ability_sd: float
    difficulty_mean: float
    difficulty_sd: float


def extended_pfa_params_from_model(model: LearnerModel) -> ExtendedPfaParams:
    """Extract and strictly validate extended PFA parameters and train ability prior SD (E3)."""
    if model.learner_name != "pfa":
        raise ValueError(
            f"OnlineAbilityEstimator requires an extended PFA ('pfa') model, got {model.learner_name!r}"
        )
    if tuple(model.feature_names) != PFA_FEATURE_NAMES:
        raise ValueError(
            f"Extended PFA model feature_names mismatch: expected {PFA_FEATURE_NAMES}, "
            f"got {tuple(model.feature_names)}"
        )
    coeffs = [float(c) for c in model.coefficients]
    if len(coeffs) != len(PFA_FEATURE_NAMES) or not all(np.isfinite(c) for c in coeffs):
        raise ValueError("Extended PFA model coefficients must be 5 finite numbers")
    ability_sd = float(model.ability_sd)
    if not np.isfinite(ability_sd) or ability_sd <= 0.0:
        raise ValueError(
            f"Extended PFA artifact ability_sd must be finite and > 0 (E3), got {model.ability_sd!r}"
        )
    diff_mean = float(model.difficulty_mean)
    diff_sd = float(model.difficulty_sd)
    if not np.isfinite(diff_mean) or not np.isfinite(diff_sd) or diff_sd <= 0.0:
        raise ValueError(
            f"Extended PFA difficulty standardization invalid: mean={diff_mean!r}, sd={diff_sd!r}"
        )
    return ExtendedPfaParams(
        intercept=coeffs[0],
        b_d=coeffs[1],
        gamma=coeffs[2],
        rho=coeffs[3],
        b_w=coeffs[4],
        ability_sd=ability_sd,
        difficulty_mean=diff_mean,
        difficulty_sd=diff_sd,
    )


def assert_estimator_matches_env_model(
    estimator: OnlineAbilityEstimator,
    env_model: LearnerModel,
    *,
    tol: float = 1e-12,
) -> None:
    """Fail-loud guard asserting OnlineAbilityEstimator coefficients match env.model exactly (A2/E3)."""
    env_params = extended_pfa_params_from_model(env_model)
    est_params = estimator.params
    checks = (
        ("intercept", est_params.intercept, env_params.intercept),
        ("b_d", est_params.b_d, env_params.b_d),
        ("gamma", est_params.gamma, env_params.gamma),
        ("rho", est_params.rho, env_params.rho),
        ("b_w", est_params.b_w, env_params.b_w),
        ("ability_sd", est_params.ability_sd, env_params.ability_sd),
        ("difficulty_mean", est_params.difficulty_mean, env_params.difficulty_mean),
        ("difficulty_sd", est_params.difficulty_sd, env_params.difficulty_sd),
    )
    mismatches = [
        f"{name}: estimator={est_val:.10g} != env.model={env_val:.10g}"
        for name, est_val, env_val in checks
        if abs(est_val - env_val) > tol
    ]
    if mismatches:
        raise ValueError(
            "OnlineAbilityEstimator parameters do not match env.model (refusing silent mismatch): "
            + "; ".join(mismatches)
        )


def build_base_estimators_by_user(
    model: LearnerModel,
    history_observations_by_user: Mapping[str, Sequence[SubmissionObservation]] | None,
) -> dict[str, OnlineAbilityEstimator]:
    """Pre-compute per-user pre-episode OnlineAbilityEstimator cache for fast exact cloning."""
    if not history_observations_by_user:
        return {}
    return {
        str(uid): OnlineAbilityEstimator(model, initial_observations=obs)
        for uid, obs in history_observations_by_user.items()
    }


def extended_pfa_base_logit(params: ExtendedPfaParams, obs: SubmissionObservation) -> float:
    """Compute fixed-effect extended PFA logit c_k without ability offset or hint effect."""
    return float(
        params.intercept
        + params.b_d * float(obs.difficulty_std)
        + params.gamma * float(np.log1p(obs.prior_cross_successes))
        + params.rho * float(np.log1p(obs.prior_cross_failures))
        + params.b_w * float(np.log1p(obs.prior_within_failures))
    )


def predict_ac_no_hint(
    params: ExtendedPfaParams,
    theta_hat: float,
    *,
    difficulty_std: float,
    cross_successes: int,
    cross_failures: int,
    within_failures: int,
) -> float:
    """Predict P(AC | no hint) under extended PFA at estimated ability theta_hat."""
    if not np.isfinite(theta_hat) or not np.isfinite(difficulty_std):
        raise ValueError("theta_hat and difficulty_std must be finite")
    if cross_successes < 0 or cross_failures < 0 or within_failures < 0:
        raise ValueError("PFA counts must be nonnegative")
    logit = (
        params.intercept
        + float(theta_hat)
        + params.b_d * float(difficulty_std)
        + params.gamma * float(np.log1p(cross_successes))
        + params.rho * float(np.log1p(cross_failures))
        + params.b_w * float(np.log1p(within_failures))
    )
    return float(expit(logit))


class HintObservationStrategy(Protocol):
    """Strategy deciding whether an observation with hint_level enters the MAP likelihood."""

    @property
    def name(self) -> str: ...

    def include_in_likelihood(self, obs: SubmissionObservation) -> bool: ...


class ExcludeHintedObservationStrategy:
    """Default (A3): exclude any observation with hint_level > 0 from ability likelihood."""

    @property
    def name(self) -> str:
        return "exclude_hinted"

    def include_in_likelihood(self, obs: SubmissionObservation) -> bool:
        return obs.hint_level == 0


class HintObservationRegistry(Registry[HintObservationStrategy]):
    """Registry mapping hint observation filter names to strategies."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate hint observation policy: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown hint observation policy: {name}"),
        )

    def register_strategy(self, strategy: HintObservationStrategy) -> None:
        self.register(strategy.name, strategy)


def default_hint_observation_registry() -> HintObservationRegistry:
    """Create default HintObservationRegistry with 'exclude_hinted' (assumption A3)."""
    registry = HintObservationRegistry()
    registry.register_strategy(ExcludeHintedObservationStrategy())
    return registry


def solve_map_ability_newton(
    base_logits: NDArray[np.float64],
    outcomes: NDArray[np.float64],
    prior_sd: float,
    *,
    tol: float = DEFAULT_NEWTON_TOL,
    max_iterations: int = DEFAULT_NEWTON_MAX_ITER,
    n_excluded_hinted: int = 0,
    initial_theta: float = 0.0,
) -> AbilityEstimate:
    """Deterministic safeguarded 1D Newton-bisection MAP solver for strictly concave log-posterior.

    Uses monotonicity of the strictly decreasing gradient g(theta) = sum(y - p) - theta/var to
    maintain a valid bracket [lo, hi] without float64 summation cancellation in log-posterior.
    Raises AbilityEstimationError if non-finite values occur or fails to converge (E3).
    """
    if not np.isfinite(prior_sd) or prior_sd <= 0.0:
        raise ValueError(f"prior_sd must be finite and > 0, got {prior_sd!r}")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"Newton tolerance must be finite and > 0, got {tol!r}")
    if max_iterations < 1:
        raise ValueError(f"Newton max_iterations must be >= 1, got {max_iterations!r}")
    if base_logits.shape != outcomes.shape or base_logits.ndim != 1:
        raise ValueError("base_logits and outcomes must be 1D arrays with identical shape")

    n_obs = int(base_logits.shape[0])
    if n_obs == 0:
        return AbilityEstimate(
            theta_hat=0.0,
            laplace_sd=float(prior_sd),
            n_obs=0,
            n_excluded_hinted=n_excluded_hinted,
            iterations=0,
            grad_abs=0.0,
        )
    if not (np.all(np.isfinite(base_logits)) and np.all(np.isfinite(outcomes))):
        raise AbilityEstimationError("Non-finite values in base_logits or outcomes")

    inv_prior_var = 1.0 / (float(prior_sd) * float(prior_sd))
    theta = float(initial_theta) if np.isfinite(initial_theta) else 0.0
    lo: float | None = None
    hi: float | None = None

    for iteration in range(1, max_iterations + 1):
        probs = expit(base_logits + theta)
        grad = float(np.sum(outcomes - probs) - inv_prior_var * theta)
        neg_hess = float(np.sum(probs * (1.0 - probs)) + inv_prior_var)
        if not (np.isfinite(grad) and np.isfinite(neg_hess) and neg_hess > 0.0):
            raise AbilityEstimationError(
                f"Non-finite Newton derivative at iter {iteration}: grad={grad!r}, neg_hess={neg_hess!r}"
            )
        if abs(grad) <= tol:
            return AbilityEstimate(
                theta_hat=float(theta),
                laplace_sd=float(1.0 / np.sqrt(neg_hess)),
                n_obs=n_obs,
                n_excluded_hinted=n_excluded_hinted,
                iterations=iteration - 1,
                grad_abs=abs(grad),
            )
        if grad > 0.0:
            lo = theta if lo is None else max(lo, theta)
        else:
            hi = theta if hi is None else min(hi, theta)

        candidate = theta + grad / neg_hess
        if (
            not np.isfinite(candidate)
            or (lo is not None and candidate <= lo)
            or (hi is not None and candidate >= hi)
        ):
            if lo is not None and hi is not None:
                candidate = 0.5 * (lo + hi)
            else:
                step = np.clip(grad / neg_hess, -2.0, 2.0)
                candidate = theta + float(step)

        delta = abs(candidate - theta)
        theta = float(candidate)
        probs_after = expit(base_logits + theta)
        grad_after = float(np.sum(outcomes - probs_after) - inv_prior_var * theta)
        neg_hess_after = float(np.sum(probs_after * (1.0 - probs_after)) + inv_prior_var)
        bracket_tight = (
            lo is not None and hi is not None and abs(hi - lo) <= 1e-13 and delta <= 1e-13
        )
        if abs(grad_after) <= tol or (bracket_tight and abs(grad_after) <= max(tol, 1e-8)):
            return AbilityEstimate(
                theta_hat=float(theta),
                laplace_sd=float(1.0 / np.sqrt(neg_hess_after)),
                n_obs=n_obs,
                n_excluded_hinted=n_excluded_hinted,
                iterations=iteration,
                grad_abs=abs(grad_after),
            )

    raise AbilityEstimationError(
        f"Online 1D Newton MAP failed to converge within {max_iterations} iterations "
        f"(last theta={theta:.6f}, n_obs={n_obs})"
    )


class OnlineAbilityEstimator:
    """Causal per-persona online MAP ability estimator for extended PFA (R5.2)."""

    def __init__(
        self,
        model: LearnerModel,
        *,
        hint_policy: str | HintObservationStrategy = "exclude_hinted",
        hint_policy_registry: HintObservationRegistry | None = None,
        tol: float = DEFAULT_NEWTON_TOL,
        max_iterations: int = DEFAULT_NEWTON_MAX_ITER,
        initial_observations: Sequence[SubmissionObservation] = (),
    ) -> None:
        self.params = extended_pfa_params_from_model(model)
        reg = (
            hint_policy_registry
            if hint_policy_registry is not None
            else default_hint_observation_registry()
        )
        self.hint_strategy: HintObservationStrategy = (
            reg.get(hint_policy) if isinstance(hint_policy, str) else hint_policy
        )
        self.tol = float(tol)
        self.max_iterations = int(max_iterations)
        self._base_logits: list[float] = []
        self._outcomes: list[float] = []
        self._n_excluded_hinted = 0
        self._cached: AbilityEstimate | None = None
        if initial_observations:
            self.observe_many(initial_observations)

    def copy(self) -> OnlineAbilityEstimator:
        """Clone estimator state without re-extracting pre-episode observations."""
        clone = OnlineAbilityEstimator.__new__(OnlineAbilityEstimator)
        clone.params = self.params
        clone.hint_strategy = self.hint_strategy
        clone.tol = self.tol
        clone.max_iterations = self.max_iterations
        clone._base_logits = list(self._base_logits)
        clone._outcomes = list(self._outcomes)
        clone._n_excluded_hinted = self._n_excluded_hinted
        clone._cached = self._cached
        return clone

    def estimate(self) -> AbilityEstimate:
        """Return current causal MAP estimate, Laplace SD, and observation counts."""
        if self._cached is None:
            self._cached = solve_map_ability_newton(
                np.asarray(self._base_logits, dtype=np.float64),
                np.asarray(self._outcomes, dtype=np.float64),
                self.params.ability_sd,
                tol=self.tol,
                max_iterations=self.max_iterations,
                n_excluded_hinted=self._n_excluded_hinted,
            )
        return self._cached

    def observe(self, obs: SubmissionObservation) -> AbilityEstimate:
        """Record one causal submission observation and return updated estimate."""
        if self.hint_strategy.include_in_likelihood(obs):
            self._base_logits.append(extended_pfa_base_logit(self.params, obs))
            self._outcomes.append(float(obs.ac))
            self._cached = None
        else:
            self._n_excluded_hinted += 1
            if self._cached is not None:
                self._cached = AbilityEstimate(
                    theta_hat=self._cached.theta_hat,
                    laplace_sd=self._cached.laplace_sd,
                    n_obs=self._cached.n_obs,
                    n_excluded_hinted=self._n_excluded_hinted,
                    iterations=self._cached.iterations,
                    grad_abs=self._cached.grad_abs,
                )
        return self.estimate()

    def observe_many(self, observations: Sequence[SubmissionObservation]) -> AbilityEstimate:
        """Record a sequence of causal submission observations and update once."""
        added = False
        for obs in observations:
            if self.hint_strategy.include_in_likelihood(obs):
                self._base_logits.append(extended_pfa_base_logit(self.params, obs))
                self._outcomes.append(float(obs.ac))
                added = True
            else:
                self._n_excluded_hinted += 1
        if added:
            self._cached = None
        elif self._cached is not None:
            self._cached = AbilityEstimate(
                theta_hat=self._cached.theta_hat,
                laplace_sd=self._cached.laplace_sd,
                n_obs=self._cached.n_obs,
                n_excluded_hinted=self._n_excluded_hinted,
                iterations=self._cached.iterations,
                grad_abs=self._cached.grad_abs,
            )
        return self.estimate()

    def observe_env_step(
        self,
        *,
        difficulty_std: float,
        prev_cross_successes: int,
        prev_cross_failures: int,
        prev_within_failures: int,
        new_meaningful_failures: int,
        ac: int,
        hint_level: int,
    ) -> AbilityEstimate:
        """Record exact submission outcomes emitted by one LearnerEnv.step() causally."""
        if new_meaningful_failures < 0:
            raise ValueError(
                f"new_meaningful_failures must be nonnegative, got {new_meaningful_failures!r}"
            )
        if ac not in (0, 1):
            raise ValueError(f"ac must be 0 or 1, got {ac!r}")
        step_obs: list[SubmissionObservation] = [
            SubmissionObservation(
                ac=0,
                difficulty_std=difficulty_std,
                prior_cross_successes=prev_cross_successes,
                prior_cross_failures=prev_cross_failures,
                prior_within_failures=prev_within_failures + idx,
                hint_level=hint_level,
            )
            for idx in range(new_meaningful_failures)
        ]
        if ac == 1:
            step_obs.append(
                SubmissionObservation(
                    ac=1,
                    difficulty_std=difficulty_std,
                    prior_cross_successes=prev_cross_successes,
                    prior_cross_failures=prev_cross_failures,
                    prior_within_failures=prev_within_failures + new_meaningful_failures,
                    hint_level=hint_level,
                )
            )
        return self.observe_many(step_obs)

    def predict_ac_no_hint(
        self,
        *,
        difficulty_std: float,
        cross_successes: int,
        cross_failures: int,
        within_failures: int,
    ) -> float:
        """Predict P(AC | no hint) using current estimated theta_hat."""
        est = self.estimate()
        return predict_ac_no_hint(
            self.params,
            est.theta_hat,
            difficulty_std=difficulty_std,
            cross_successes=cross_successes,
            cross_failures=cross_failures,
            within_failures=within_failures,
        )


def extract_history_observations_by_user(
    model: LearnerModel,
    frame: pd.DataFrame,
) -> dict[str, list[SubmissionObservation]]:
    """Build causal pre-episode submission observations per user from historical rows.

    Real historical submissions have hint_level = 0. Never reads true persona ability.
    """
    params = extended_pfa_params_from_model(model)
    pfa_feats = compute_pfa_features(frame)
    diff_std = (frame["difficulty"].to_numpy(dtype=np.float64) - params.difficulty_mean) / (
        params.difficulty_sd
    )
    users = frame["user_id"].astype(str).to_numpy()
    acs = frame["ac"].to_numpy(dtype=np.int64)
    ts_ns = pd.to_datetime(frame["ts"], utc=True, errors="raise").dt.as_unit("ns").astype("int64")
    attempt_nos = frame["attempt_no"].to_numpy(dtype=np.int64)
    order = np.lexsort((attempt_nos, ts_ns.to_numpy(dtype=np.int64), users))

    by_user: dict[str, list[SubmissionObservation]] = {}
    for pos in order:
        user_str = str(users[pos])
        by_user.setdefault(user_str, []).append(
            SubmissionObservation(
                ac=int(acs[pos]),
                difficulty_std=float(diff_std[pos]),
                prior_cross_successes=int(pfa_feats.prior_cross_successes[pos]),
                prior_cross_failures=int(pfa_feats.prior_cross_failures[pos]),
                prior_within_failures=int(pfa_feats.prior_within_failures[pos]),
                hint_level=0,
            )
        )
    return by_user


def split_rl_val_users(user_ids: Sequence[str], *, seed: int) -> tuple[list[str], list[str]]:
    """Deterministically split val users into two disjoint halves (RL-train, RL-val) via SHA-256.

    Never uses Python's salted hash() (A1). Guarantees disjoint, sorted, non-empty halves.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"val split seed must be a nonnegative integer, got {seed!r}")
    unique_users = sorted({str(u) for u in user_ids})
    if len(unique_users) < 2:
        raise ValueError(
            f"Need at least 2 distinct users to split RL-train/RL-val, got {len(unique_users)}"
        )

    keyed = sorted(
        unique_users,
        key=lambda uid: hashlib.sha256(f"{seed}:{uid}".encode()).hexdigest(),
    )
    mid = len(keyed) // 2
    rl_train = sorted(keyed[:mid])
    rl_val = sorted(keyed[mid:])
    if set(rl_train) & set(rl_val):
        raise ValueError("RL-train and RL-val user splits overlap")
    return rl_train, rl_val


def subset_observations_by_users(
    by_user: Mapping[str, list[SubmissionObservation]],
    user_ids: Sequence[str],
) -> dict[str, list[SubmissionObservation]]:
    """Return observations strictly for the requested user_ids."""
    return {str(uid): list(by_user.get(str(uid), [])) for uid in user_ids}
