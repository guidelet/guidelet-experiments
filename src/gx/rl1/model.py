"""Train-only regularized learner strategies (logistic, extended PFA) + Poisson count model."""

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from gx.config import LearnerFitConfig
from gx.ports import Json, Metrics
from gx.registry import Registry
from gx.rl1.features import compute_pfa_features, first_problem_row_mask, terminal_pfa_state_by_user
from gx.rl1.initial_state import (
    InitialStateRegistry,
    InitialStateStrategy,
    default_initial_state_registry,
)
from gx.rl1.types import Profile

LOGISTIC_BETA_L2 = 0.01  # Gradient/Hessian factor for 0.5 * 0.01 * ||beta||^2
LOGISTIC_USER_L2 = 1.0  # Gradient/Hessian factor for 0.5 * 1.0 * ||u||^2
BOUND_CONTACT_TOL = 1e-5
SCHUR_WALD_METHOD = "schur_complement_hessian_inverse"
LOGISTIC_FEATURE_NAMES: tuple[str, ...] = (
    "intercept",
    "standardized_difficulty",
    "log1p_prior_failures",
)
PFA_FEATURE_NAMES: tuple[str, ...] = (
    "intercept",
    "standardized_difficulty",
    "gamma",
    "rho",
    "b_w",
)


def _base_design_columns(
    frame: pd.DataFrame, difficulty_mean: float, difficulty_sd: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return (
        np.ones(len(frame), dtype=np.float64),
        (frame.difficulty.to_numpy(float) - difficulty_mean) / difficulty_sd,
    )


class LearnerStrategy(Protocol):
    """Strategy interface defining feature design matrix and bounds for a learner family."""

    @property
    def name(self) -> str: ...

    @property
    def feature_names(self) -> tuple[str, ...]: ...

    def feature_bounds(
        self, settings: LearnerFitConfig
    ) -> tuple[tuple[str, tuple[float, float]], ...]: ...

    def format_bounds(self, settings: LearnerFitConfig) -> Json: ...

    def bound_flag_aliases(self) -> Mapping[str, str]: ...

    def design_matrix(
        self, frame: pd.DataFrame, difficulty_mean: float, difficulty_sd: float
    ) -> NDArray[np.float64]: ...

    def initial_episode_state(
        self, frame: pd.DataFrame
    ) -> dict[str, tuple[int, int]] | None: ...


class LogisticLearnerStrategy:
    """Baseline regularized logistic learner using difficulty and log1p(prior_failures)."""

    @property
    def name(self) -> str:
        return "logistic"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return LOGISTIC_FEATURE_NAMES

    def feature_bounds(
        self, settings: LearnerFitConfig
    ) -> tuple[tuple[str, tuple[float, float]], ...]:
        return (
            ("intercept", settings.intercept_bounds),
            ("standardized_difficulty", settings.b_d_bounds),
            ("log1p_prior_failures", settings.b_a_bounds),
        )

    def format_bounds(self, settings: LearnerFitConfig) -> Json:
        return {
            "intercept": [float(settings.intercept_bounds[0]), float(settings.intercept_bounds[1])],
            "b_d": [float(settings.b_d_bounds[0]), float(settings.b_d_bounds[1])],
            "b_a": [float(settings.b_a_bounds[0]), float(settings.b_a_bounds[1])],
            "ability": [float(settings.ability_bounds[0]), float(settings.ability_bounds[1])],
        }

    def bound_flag_aliases(self) -> Mapping[str, str]:
        return {
            "intercept": "intercept_at_bound",
            "standardized_difficulty": "b_d_at_bound",
            "log1p_prior_failures": "b_a_at_bound",
        }

    def design_matrix(
        self, frame: pd.DataFrame, difficulty_mean: float, difficulty_sd: float
    ) -> NDArray[np.float64]:
        intercept, std_diff = _base_design_columns(frame, difficulty_mean, difficulty_sd)
        return np.column_stack(
            [intercept, std_diff, np.log1p(frame.prior_failures.to_numpy(float))]
        )

    def initial_episode_state(self, frame: pd.DataFrame) -> dict[str, tuple[int, int]] | None:
        return None


class PfaLearnerStrategy:
    """Extended Performance Factors Analysis (PFA) learner over global & within-problem counts."""

    @property
    def name(self) -> str:
        return "pfa"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return PFA_FEATURE_NAMES

    def feature_bounds(
        self, settings: LearnerFitConfig
    ) -> tuple[tuple[str, tuple[float, float]], ...]:
        return (
            ("intercept", settings.intercept_bounds),
            ("standardized_difficulty", settings.b_d_bounds),
            ("gamma", settings.gamma_bounds),
            ("rho", settings.rho_bounds),
            ("b_w", settings.b_w_bounds),
        )

    def format_bounds(self, settings: LearnerFitConfig) -> Json:
        return {
            "intercept": [float(settings.intercept_bounds[0]), float(settings.intercept_bounds[1])],
            "b_d": [float(settings.b_d_bounds[0]), float(settings.b_d_bounds[1])],
            "gamma": [float(settings.gamma_bounds[0]), float(settings.gamma_bounds[1])],
            "rho": [float(settings.rho_bounds[0]), float(settings.rho_bounds[1])],
            "b_w": [float(settings.b_w_bounds[0]), float(settings.b_w_bounds[1])],
            "ability": [float(settings.ability_bounds[0]), float(settings.ability_bounds[1])],
        }

    def bound_flag_aliases(self) -> Mapping[str, str]:
        return {
            "intercept": "intercept_at_bound",
            "standardized_difficulty": "b_d_at_bound",
            "gamma": "gamma_at_bound",
            "rho": "rho_at_bound",
            "b_w": "b_w_at_bound",
        }

    def design_matrix(
        self, frame: pd.DataFrame, difficulty_mean: float, difficulty_sd: float
    ) -> NDArray[np.float64]:
        intercept, std_diff = _base_design_columns(frame, difficulty_mean, difficulty_sd)
        pfa = compute_pfa_features(frame)
        return np.column_stack(
            [
                intercept,
                std_diff,
                np.log1p(pfa.prior_cross_successes),
                np.log1p(pfa.prior_cross_failures),
                np.log1p(pfa.prior_within_failures),
            ]
        )

    def initial_episode_state(self, frame: pd.DataFrame) -> dict[str, tuple[int, int]] | None:
        return terminal_pfa_state_by_user(frame)


class LearnerRegistry(Registry[LearnerStrategy]):
    """Registry mapping learner names (e.g. 'logistic', 'pfa') to LearnerStrategy."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate learner model: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown learner model: {name}"),
        )

    def register_strategy(self, strategy: LearnerStrategy) -> None:
        self.register(strategy.name, strategy)


def default_learner_registry() -> LearnerRegistry:
    """Create the default LearnerRegistry with built-in 'logistic' and 'pfa' strategies."""
    registry = LearnerRegistry()
    registry.register_strategy(LogisticLearnerStrategy())
    registry.register_strategy(PfaLearnerStrategy())
    return registry


def projected_gradient_inf(
    x: NDArray[np.float64],
    grad: NDArray[np.float64],
    bounds: list[tuple[float, float]],
    tol: float = 1e-8,
) -> float:
    """Compute infinity norm of the projected gradient under box constraints (Byrd et al., 1995)."""
    bound_arr = np.asarray(bounds, dtype=np.float64)
    lower = bound_arr[:, 0]
    upper = bound_arr[:, 1]
    proj = np.where(
        x <= lower + tol,
        np.minimum(0.0, grad),
        np.where(x >= upper - tol, np.maximum(0.0, grad), grad),
    )
    return float(np.max(np.abs(proj)))


def _is_at_bound(
    value: float,
    bounds: tuple[float, float],
    tol: float = BOUND_CONTACT_TOL,
) -> bool:
    """Return True when a scalar parameter lies within tol of either bound."""
    lo, hi = bounds
    return bool(np.isclose(value, lo, atol=tol) or np.isclose(value, hi, atol=tol))


def schur_wald_covariance(
    x: NDArray[np.float64],
    user_index: NDArray[np.intp],
    weights: NDArray[np.float64],
    n_users: int,
    beta_l2: float = LOGISTIC_BETA_L2,
    user_l2: float = LOGISTIC_USER_L2,
    pinned_users: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute Wald covariance and SE for global parameters via Schur complement.

    Block-diagonal H_uu enables inverting the PxP Schur complement rather than (P + U) x (P + U)
    (Boyd & Vandenberghe, 2004, Appendix A.5.5; Wood, 2017). User intercepts pinned to
    ability_bounds are held fixed (excluded from H_uu and H_bu) while all observations
    remain in H_bb for interior global parameters.
    """
    if x.ndim != 2 or x.shape[1] < 1:
        raise ValueError(f"Expected 2D feature matrix with >=1 column, got shape {x.shape}")
    n_features = x.shape[1]
    if weights.shape != (n_features + n_users,):
        raise ValueError(f"weights shape {weights.shape} != expected ({n_features + n_users},)")
    free_users = (
        np.ones(n_users, dtype=bool)
        if pinned_users is None
        else ~np.asarray(pinned_users, dtype=bool)
    )
    if free_users.shape != (n_users,):
        raise ValueError(f"pinned_users shape {free_users.shape} != ({n_users},)")
    logits = x @ weights[:n_features] + weights[n_features:][user_index]
    p = expit(logits)
    w = p * (1.0 - p)
    h_bb = (x * w[:, None]).T @ x + beta_l2 * np.eye(n_features)
    if np.any(free_users):
        d_u = np.bincount(user_index, weights=w, minlength=n_users)[free_users] + user_l2
        h_bu = np.vstack(
            [
                np.bincount(user_index, weights=w * x[:, j], minlength=n_users)[free_users]
                for j in range(n_features)
            ]
        )
        scaled_h_bu = h_bu / np.sqrt(d_u)
        schur_info = h_bb - scaled_h_bu @ scaled_h_bu.T
    else:
        schur_info = h_bb
    cov_beta = np.linalg.inv(schur_info)
    se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 1e-12))
    return cov_beta, se_beta


@dataclass(frozen=True)
class WaldIntervalReport:
    """Result of Schur-complement Wald CI computation with bound-contact validity gate."""

    valid: bool
    invalidation_reason: str | None
    method: str
    se: dict[str, float] | None
    intervals: dict[str, tuple[float, float]] | None


def _invalid_wald_report(reason: str) -> WaldIntervalReport:
    return WaldIntervalReport(
        valid=False,
        invalidation_reason=reason,
        method=SCHUR_WALD_METHOD,
        se=None,
        intervals=None,
    )


def _bound_invalidation_reason(
    parameter_bounds: Sequence[tuple[str, tuple[float, float]]],
    parameter_at_bound: Mapping[str, bool],
    aliases: Mapping[str, str],
) -> str | None:
    violations = [
        f"{aliases.get(name, name)} [{bounds[0]}, {bounds[1]}]"
        for name, bounds in parameter_bounds
        if parameter_at_bound.get(name, False)
    ]
    if not violations:
        return None
    joined = ", ".join(violations)
    return (
        f"Tham so chung cham can toi uu ({joined}), vi pham gia dinh "
        "diem dung trong (interior stationary point) cua phan phoi tiem can Wald."
    )


def compute_wald_intervals(
    coefficients: Mapping[str, float],
    parameter_bounds: Sequence[tuple[str, tuple[float, float]]],
    parameter_at_bound: Mapping[str, bool],
    se_values: Sequence[float] | None,
    *,
    ci_level: float = 0.95,
    converged: bool = True,
    display_names: Mapping[str, str] | None = None,
) -> WaldIntervalReport:
    """Build Wald CIs from Schur SEs, invalidating when any global parameter touches a bound."""
    if not converged:
        return _invalid_wald_report(
            "Solver did not converge to an interior stationary point for Wald asymptotic inference."
        )
    bound_reason = _bound_invalidation_reason(
        parameter_bounds, parameter_at_bound, display_names or {}
    )
    if bound_reason is not None:
        return _invalid_wald_report(bound_reason)
    names = [name for name, _ in parameter_bounds]
    if se_values is None or len(se_values) != len(names):
        raise ValueError(
            f"Wald SE requires {len(names)} global parameter standard errors, "
            f"got {0 if se_values is None else len(se_values)}"
        )
    se_floats = [float(v) for v in se_values]
    if any(not np.isfinite(v) or v <= 0.0 for v in se_floats):
        return _invalid_wald_report(
            "Non-finite or non-positive Schur Wald standard error invalidates interior Wald CI."
        )
    z_value = float(norm.ppf(0.5 + ci_level / 2.0))
    se_map = dict(zip(names, se_floats, strict=True))
    intervals = {
        name: (
            float(coefficients[name] - z_value * se_map[name]),
            float(coefficients[name] + z_value * se_map[name]),
        )
        for name in names
    }
    return WaldIntervalReport(
        valid=True,
        invalidation_reason=None,
        method=SCHUR_WALD_METHOD,
        se=se_map,
        intervals=intervals,
    )


@dataclass(frozen=True)
class LearnerModel:
    coefficients: list[float]
    ability_sd: float
    poisson_coefficients: list[float]
    difficulty_mean: float
    difficulty_sd: float
    train_users: list[str]
    train_rows: int
    fit_diagnostics: Json = field(default_factory=dict)
    learner_name: str = "logistic"
    feature_names: list[str] = field(default_factory=lambda: list(LOGISTIC_FEATURE_NAMES))

    def features(
        self, frame: pd.DataFrame, registry: LearnerRegistry | None = None
    ) -> NDArray[np.float64]:
        active_registry = registry if registry is not None else default_learner_registry()
        strategy = active_registry.get(self.learner_name)
        return strategy.design_matrix(frame, self.difficulty_mean, self.difficulty_sd)

    def initial_episode_states(
        self, frame: pd.DataFrame, registry: LearnerRegistry | None = None
    ) -> dict[str, tuple[int, int]] | None:
        active_registry = registry if registry is not None else default_learner_registry()
        strategy = active_registry.get(self.learner_name)
        extractor = getattr(strategy, "initial_episode_state", None)
        return extractor(frame) if callable(extractor) else None

    def to_dict(self) -> Json:
        return asdict(self)


def with_coefficients(model: LearnerModel, overrides: Mapping[str, float]) -> LearnerModel:
    """Return a copy of ``model`` with specified named coefficients overridden."""
    if not overrides:
        return model
    unknown = set(overrides) - set(model.feature_names)
    if unknown:
        raise ValueError(
            f"Unknown coefficient override(s) for learner {model.learner_name!r}: {sorted(unknown)}"
        )
    updated = [
        float(overrides[name]) if name in overrides else float(val)
        for name, val in zip(model.feature_names, model.coefficients, strict=True)
    ]
    diagnostics = {
        **model.fit_diagnostics,
        "scenario_overrides": {k: float(v) for k, v in overrides.items()},
    }
    return replace(model, coefficients=updated, fit_diagnostics=diagnostics)


class LearnerFitError(RuntimeError):
    def __init__(self, stage: str, diagnostics: Json) -> None:
        self.stage, self.diagnostics = stage, diagnostics
        super().__init__(
            f"{stage} learner fit failed: {diagnostics['message']}; "
            f"diagnostics={json.dumps(diagnostics, sort_keys=True)}"
        )


def _bound_side(
    value: float, bounds: tuple[float, float], tol: float = BOUND_CONTACT_TOL
) -> str | None:
    lo, hi = bounds
    if np.isclose(value, lo, atol=tol):
        return "lower"
    if np.isclose(value, hi, atol=tol):
        return "upper"
    return None


def _build_logistic_diagnostics(
    result: OptimizeResult,
    settings: LearnerFitConfig,
    bounds: list[tuple[float, float]],
    x: NDArray[np.float64],
    user_index: NDArray[np.intp],
    n_users: int,
    strategy: LearnerStrategy | None = None,
) -> Json:
    active_strategy = strategy if strategy is not None else LogisticLearnerStrategy()
    named_bounds = active_strategy.feature_bounds(settings)
    n_features = len(named_bounds)
    if x.shape[1] != n_features:
        raise ValueError(
            f"Feature matrix columns ({x.shape[1]}) != strategy parameters ({n_features})"
        )
    parameter_at_bound: dict[str, bool] = {}
    active_global_bounds: list[Json] = []
    for idx, (param_name, param_bounds) in enumerate(named_bounds):
        val = float(result.x[idx])
        side = _bound_side(val, param_bounds)
        at_bound = side is not None
        parameter_at_bound[param_name] = at_bound
        if side is not None:
            active_global_bounds.append({"parameter": param_name, "bound": side, "value": val})
    ab_lo, ab_hi = settings.ability_bounds
    user_intercepts = result.x[n_features:]
    pinned_users: NDArray[np.bool_] = np.asarray(
        np.isclose(user_intercepts, ab_lo, atol=BOUND_CONTACT_TOL)
        | np.isclose(user_intercepts, ab_hi, atol=BOUND_CONTACT_TOL),
        dtype=bool,
    )
    n_pinned = int(np.sum(pinned_users))
    pinned_ratio = float(n_pinned / n_users) if n_users > 0 else 0.0
    _, se_beta = schur_wald_covariance(x, user_index, result.x, n_users, pinned_users=pinned_users)
    diagnostics: Json = {
        "learner": active_strategy.name,
        "parameter_names": [name for name, _ in named_bounds],
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "loss": float(result.fun),
        "raw_gradient_inf": float(np.max(np.abs(result.jac))),
        "projected_gradient_inf": projected_gradient_inf(result.x, result.jac, bounds),
        "max_iterations": settings.logistic_max_iterations,
        "ftol": float(settings.ftol),
        "bounds": active_strategy.format_bounds(settings),
        "parameter_at_bound": parameter_at_bound,
        "active_global_bounds": active_global_bounds,
        "n_users": n_users,
        "n_user_intercepts_at_bound": n_pinned,
        "user_intercepts_at_bound_ratio": pinned_ratio,
        "wald_se_schur": [float(v) for v in se_beta],
    }
    for param_name, alias in active_strategy.bound_flag_aliases().items():
        diagnostics[alias] = parameter_at_bound[param_name]
    return diagnostics


def _fit_logistic(
    frame: pd.DataFrame,
    settings: LearnerFitConfig,
    difficulty_mean: float,
    difficulty_sd: float,
    strategy: LearnerStrategy | None = None,
) -> tuple[OptimizeResult, list[str], Json]:
    active_strategy = strategy if strategy is not None else LogisticLearnerStrategy()
    named_bounds = active_strategy.feature_bounds(settings)
    x = active_strategy.design_matrix(frame, difficulty_mean, difficulty_sd)
    n_features = x.shape[1]
    if n_features != len(named_bounds):
        raise ValueError(
            f"Strategy {active_strategy.name!r} returned {n_features} columns "
            f"for {len(named_bounds)} bounds"
        )
    y = frame.ac.to_numpy(float)
    users, user_index = np.unique(frame.user_id.astype(str), return_inverse=True)

    def objective(weights: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        beta = weights[:n_features]
        user_w = weights[n_features:]
        logits = x @ beta + user_w[user_index]
        residual = expit(logits) - y
        loss = (
            np.logaddexp(0, logits).sum()
            - y @ logits
            + 0.5 * LOGISTIC_USER_L2 * np.square(user_w).sum()
            + 0.5 * LOGISTIC_BETA_L2 * np.square(beta).sum()
        )
        gradient = np.concatenate(
            [
                x.T @ residual + LOGISTIC_BETA_L2 * beta,
                np.bincount(user_index, weights=residual, minlength=len(users))
                + LOGISTIC_USER_L2 * user_w,
            ]
        )
        return float(loss), gradient

    bounds: list[tuple[float, float]] = [bnd for _, bnd in named_bounds] + [
        settings.ability_bounds
    ] * len(users)
    lower = np.array([b[0] for b in bounds], dtype=np.float64)
    upper = np.array([b[1] for b in bounds], dtype=np.float64)
    initial_weights = np.clip(np.zeros(n_features + len(users), dtype=np.float64), lower, upper)
    result = minimize(
        objective,
        initial_weights,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": settings.logistic_max_iterations, "ftol": settings.ftol},
    )
    logistic_diagnostics = _build_logistic_diagnostics(
        result, settings, bounds, x, user_index, len(users), strategy=active_strategy
    )
    if not result.success:
        raise LearnerFitError("Logistic", logistic_diagnostics)
    return result, users.tolist(), logistic_diagnostics


def _fit_poisson(
    frame: pd.DataFrame,
    difficulty_mean: float,
    difficulty_sd: float,
) -> tuple[OptimizeResult, Json]:
    sessions = frame.groupby(["user_id", "problem_id", "session_id"]).agg(
        count=("failure", "sum"), difficulty=("difficulty", "first")
    )
    z = np.column_stack(
        [
            np.ones(len(sessions)),
            (sessions.difficulty.to_numpy(float) - difficulty_mean) / difficulty_sd,
        ]
    )
    counts = sessions["count"].to_numpy(float)

    def poisson_objective(weights: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        logits = z @ weights
        rates = np.exp(logits)
        return float((rates - counts * logits).sum()), z.T @ (rates - counts)

    poisson = minimize(
        poisson_objective,
        [np.log(max(counts.mean(), 0.05)), 0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(-5, 4), (-2, 2)],
    )
    poisson_diagnostics: Json = {
        "success": bool(poisson.success),
        "message": str(poisson.message),
        "iterations": int(poisson.nit),
        "function_evaluations": int(poisson.nfev),
        "loss": float(poisson.fun),
        "raw_gradient_inf": float(np.max(np.abs(poisson.jac))),
    }
    if not poisson.success:
        raise LearnerFitError("Poisson", poisson_diagnostics)
    return poisson, poisson_diagnostics


def fit(
    frame: pd.DataFrame,
    settings: LearnerFitConfig | None = None,
    *,
    learner: str = "logistic",
    registry: LearnerRegistry | None = None,
) -> LearnerModel:
    settings = settings or LearnerFitConfig()
    active_registry = registry if registry is not None else default_learner_registry()
    strategy = active_registry.get(learner)
    n_features = len(strategy.feature_names)
    # The public fit boundary rejects val/test rather than silently filtering them.
    if set(frame.split) != {"train"}:
        raise ValueError("Learner model may only fit train")
    if frame.ac.nunique() < 2:
        raise ValueError("Train requires both AC and failed outcomes")
    difficulty_mean = float(frame.difficulty.mean())
    difficulty_sd = max(float(frame.difficulty.std()), 1e-6)
    result, users, logistic_diagnostics = _fit_logistic(
        frame, settings, difficulty_mean, difficulty_sd, strategy=strategy
    )
    poisson, poisson_diagnostics = _fit_poisson(frame, difficulty_mean, difficulty_sd)
    return LearnerModel(
        result.x[:n_features].tolist(),
        max(float(result.x[n_features:].std()), 0.1),
        poisson.x.tolist(),
        difficulty_mean,
        difficulty_sd,
        users,
        len(frame),
        {"logistic": logistic_diagnostics, "poisson": poisson_diagnostics},
        learner_name=strategy.name,
        feature_names=list(strategy.feature_names),
    )


def predict_marginalized_probabilities(
    model: LearnerModel,
    frame: pd.DataFrame,
    *,
    registry: LearnerRegistry | None = None,
) -> NDArray[np.float64]:
    """Predict AC probabilities by marginalizing unseen user intercept over N(0, ability_sd^2)."""
    offsets = norm.ppf((np.arange(31) + 0.5) / 31) * model.ability_sd
    logits = model.features(frame, registry=registry) @ np.array(model.coefficients)
    predictions = expit(logits[:, None] + offsets).mean(axis=1)
    return np.asarray(np.clip(predictions, 1e-9, 1 - 1e-9), dtype=np.float64)


def validate_model(
    model: LearnerModel,
    validation: pd.DataFrame,
    *,
    registry: LearnerRegistry | None = None,
) -> Metrics:
    if set(validation.split) != {"val"}:
        raise ValueError("Validation requires val only")
    if set(validation.user_id.astype(str)) & set(model.train_users):
        raise ValueError("User leakage in validation")
    # New users: marginalize the train prior, never fit on validation labels.
    predictions = predict_marginalized_probabilities(model, validation, registry=registry)
    y = validation.ac.to_numpy(float)
    result = {
        "val_log_likelihood": float(
            np.mean(y * np.log(predictions) + (1 - y) * np.log1p(-predictions))
        ),
        "val_rows": len(validation),
    }
    if len(np.unique(y)) == 2:
        result["val_auc"] = float(roc_auc_score(y, predictions))
    return result


def _fit_user_ability(
    base: NDArray[np.float64], y: NDArray[np.float64], ability_sd: float
) -> float:
    def objective(offset: float) -> float:
        logits = base + offset
        return float(
            np.sum(np.logaddexp(0, logits) - y * logits) + offset**2 / (2 * ability_sd**2)
        )

    result = minimize_scalar(objective, bounds=(-5, 5), method="bounded")
    if not result.success:
        raise RuntimeError("Test persona inference failed")
    return float(result.x)


def _model_ability_bounds(model: LearnerModel) -> tuple[float, float]:
    logistic_diag = model.fit_diagnostics.get("logistic")
    bounds = logistic_diag.get("bounds") if isinstance(logistic_diag, Mapping) else None
    raw = bounds.get("ability") if isinstance(bounds, Mapping) else None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 2:
        raise ValueError(
            "Model fit_diagnostics['logistic']['bounds']['ability'] is missing or not a 2-element sequence"
        )
    if any(type(item) is bool for item in raw):
        raise ValueError("Model ability_bounds entries must be finite numbers, not booleans")
    try:
        lo, hi = float(raw[0]), float(raw[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Model fit_diagnostics['logistic']['bounds']['ability'] must contain numbers, got {raw!r}"
        ) from exc
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
        raise ValueError(
            f"Model ability_bounds must be a finite (lo, hi) pair with lo < hi, got ({lo!r}, {hi!r})"
        )
    return lo, hi


def _reject_sample_seed(source_name: str, persona_sample_seed: int | None) -> None:
    if persona_sample_seed is not None:
        raise ValueError(
            f"persona_sample_seed is only allowed for persona_source 'prior_sample', "
            f"got {source_name!r}"
        )


def _infer_map_abilities(
    model: LearnerModel,
    valid_users: list[str],
    user_groups: Mapping[str, NDArray[np.intp]],
    win_features: NDArray[np.float64],
    coeffs: NDArray[np.float64],
    win_ac: NDArray[np.float64],
) -> tuple[dict[str, float], int]:
    abilities = {
        user_str: _fit_user_ability(
            win_features[user_groups[user_str]] @ coeffs,
            win_ac[user_groups[user_str]],
            model.ability_sd,
        )
        for user_str in valid_users
    }
    return abilities, 0


class PersonaSourceStrategy(Protocol):
    """Strategy selecting test rows and inferring/sampling persona abilities."""

    @property
    def name(self) -> str: ...

    def validate_initial_state(self, initial_state: str) -> None: ...

    def validate_dynamics_name(self, dynamics_name: str) -> None: ...

    def validate_sample_seed(self, persona_sample_seed: int | None) -> None: ...

    def select_row_positions(
        self, test: pd.DataFrame
    ) -> tuple[NDArray[np.intp], list[str]]: ...

    def infer_abilities(
        self,
        model: LearnerModel,
        valid_users: list[str],
        user_groups: Mapping[str, NDArray[np.intp]],
        win_features: NDArray[np.float64],
        coeffs: NDArray[np.float64],
        win_ac: NDArray[np.float64],
        *,
        persona_sample_seed: int | None = None,
    ) -> tuple[dict[str, float], int]: ...


class FullHistoryPersonaSource:
    """Use all prepared test submissions for each test user (GĐ1-GĐ3 default)."""

    @property
    def name(self) -> str:
        return "full_history"

    def validate_initial_state(self, initial_state: str) -> None:
        return None

    def validate_dynamics_name(self, dynamics_name: str) -> None:
        return None

    def validate_sample_seed(self, persona_sample_seed: int | None) -> None:
        _reject_sample_seed(self.name, persona_sample_seed)

    def select_row_positions(
        self, test: pd.DataFrame
    ) -> tuple[NDArray[np.intp], list[str]]:
        candidates = sorted(test["user_id"].astype(str).unique())
        return np.arange(len(test), dtype=np.intp), candidates

    def infer_abilities(
        self,
        model: LearnerModel,
        valid_users: list[str],
        user_groups: Mapping[str, NDArray[np.intp]],
        win_features: NDArray[np.float64],
        coeffs: NDArray[np.float64],
        win_ac: NDArray[np.float64],
        *,
        persona_sample_seed: int | None = None,
    ) -> tuple[dict[str, float], int]:
        self.validate_sample_seed(persona_sample_seed)
        return _infer_map_abilities(model, valid_users, user_groups, win_features, coeffs, win_ac)


class FirstProblemPersonaSource:
    """Use only chronological first-problem submissions where causal (s, f_cross) == (0, 0)."""

    @property
    def name(self) -> str:
        return "first_problem"

    def validate_initial_state(self, initial_state: str) -> None:
        if initial_state != "zero":
            raise ValueError(
                f"Persona source 'first_problem' requires initial_state 'zero', got {initial_state!r}"
            )

    def validate_dynamics_name(self, dynamics_name: str) -> None:
        if dynamics_name != "pfa":
            raise ValueError(
                f"Persona source 'first_problem' requires dynamics 'pfa', got {dynamics_name!r}"
            )

    def validate_sample_seed(self, persona_sample_seed: int | None) -> None:
        _reject_sample_seed(self.name, persona_sample_seed)

    def select_row_positions(
        self, test: pd.DataFrame
    ) -> tuple[NDArray[np.intp], list[str]]:
        candidates = sorted(test["user_id"].astype(str).unique())
        positions = np.flatnonzero(first_problem_row_mask(test)).astype(np.intp)
        return positions, candidates

    def infer_abilities(
        self,
        model: LearnerModel,
        valid_users: list[str],
        user_groups: Mapping[str, NDArray[np.intp]],
        win_features: NDArray[np.float64],
        coeffs: NDArray[np.float64],
        win_ac: NDArray[np.float64],
        *,
        persona_sample_seed: int | None = None,
    ) -> tuple[dict[str, float], int]:
        self.validate_sample_seed(persona_sample_seed)
        return _infer_map_abilities(model, valid_users, user_groups, win_features, coeffs, win_ac)


class PriorSamplePersonaSource:
    """Sample persona ability ~ N(0, model.ability_sd^2) clipped to ability_bounds; keep first_problem effort."""

    @property
    def name(self) -> str:
        return "prior_sample"

    def validate_initial_state(self, initial_state: str) -> None:
        if initial_state != "zero":
            raise ValueError(
                f"Persona source 'prior_sample' requires initial_state 'zero', got {initial_state!r}"
            )

    def validate_dynamics_name(self, dynamics_name: str) -> None:
        if dynamics_name != "pfa":
            raise ValueError(
                f"Persona source 'prior_sample' requires dynamics 'pfa', got {dynamics_name!r}"
            )

    def validate_sample_seed(self, persona_sample_seed: int | None) -> None:
        if (
            persona_sample_seed is None
            or isinstance(persona_sample_seed, bool)
            or not isinstance(persona_sample_seed, int)
            or persona_sample_seed < 0
        ):
            raise ValueError(
                "Persona source 'prior_sample' requires a nonnegative integer persona_sample_seed"
            )

    def select_row_positions(
        self, test: pd.DataFrame
    ) -> tuple[NDArray[np.intp], list[str]]:
        candidates = sorted(test["user_id"].astype(str).unique())
        positions = np.flatnonzero(first_problem_row_mask(test)).astype(np.intp)
        return positions, candidates

    def infer_abilities(
        self,
        model: LearnerModel,
        valid_users: list[str],
        user_groups: Mapping[str, NDArray[np.intp]],
        win_features: NDArray[np.float64],
        coeffs: NDArray[np.float64],
        win_ac: NDArray[np.float64],
        *,
        persona_sample_seed: int | None = None,
    ) -> tuple[dict[str, float], int]:
        del user_groups, win_features, coeffs, win_ac
        self.validate_sample_seed(persona_sample_seed)
        if persona_sample_seed is None:
            raise ValueError(
                "Persona source 'prior_sample' requires a nonnegative integer persona_sample_seed"
            )
        if model.learner_name != "pfa":
            raise ValueError(
                f"Persona source 'prior_sample' requires a 'pfa' learner model, got {model.learner_name!r}"
            )
        ordered_users = sorted(valid_users)
        rng = np.random.default_rng(persona_sample_seed)
        raw = rng.normal(0.0, float(model.ability_sd), size=len(ordered_users))
        lo, hi = _model_ability_bounds(model)
        n_clipped = int(np.sum((raw < lo) | (raw > hi)))
        clipped = np.clip(raw, lo, hi)
        abilities = {
            user_str: float(val) for user_str, val in zip(ordered_users, clipped, strict=True)
        }
        return abilities, n_clipped


class PersonaSourceRegistry(Registry[PersonaSourceStrategy]):
    """Registry mapping persona_source names ('full_history', 'first_problem', 'prior_sample') to strategies."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate persona source: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown persona source: {name}"),
        )

    def register_strategy(self, strategy: PersonaSourceStrategy) -> None:
        self.register(strategy.name, strategy)


def default_persona_source_registry() -> PersonaSourceRegistry:
    """Create the default PersonaSourceRegistry with 'full_history', 'first_problem', and 'prior_sample'."""
    registry = PersonaSourceRegistry()
    registry.register_strategy(FullHistoryPersonaSource())
    registry.register_strategy(FirstProblemPersonaSource())
    registry.register_strategy(PriorSamplePersonaSource())
    return registry


@dataclass(frozen=True)
class PersonaInferenceResult:
    """Inferred simulation personas together with candidate, excluded, and clipped ability counts."""

    profiles: list[Profile]
    n_candidate_users: int
    n_excluded_users: int
    excluded_user_ids: list[str]
    n_ability_clipped: int = 0


def _session_stats_by_user(window: pd.DataFrame) -> dict[str, tuple[float, int]]:
    per_session = (
        pd.DataFrame(
            {
                "_user": window["user_id"].astype(str),
                "_problem": window["problem_id"],
                "_session": window["session_id"],
                "_failure": window["failure"].astype(float),
            }
        )
        .groupby(["_user", "_problem", "_session"], sort=False)["_failure"]
        .sum()
    )
    grouped = per_session.groupby(level=0)
    sums = grouped.sum()
    counts = grouped.size()
    return {str(user): (float(sums.loc[user]), int(counts.loc[user])) for user in sums.index}


def _resolve_infer_strategies(
    persona_source: str | PersonaSourceStrategy,
    persona_source_registry: PersonaSourceRegistry | None,
    initial_state: str | InitialStateStrategy,
    initial_state_registry: InitialStateRegistry | None,
    *,
    persona_sample_seed: int | None = None,
    dynamics: str | None = None,
) -> tuple[PersonaSourceStrategy, InitialStateStrategy]:
    src_reg = (
        persona_source_registry
        if persona_source_registry is not None
        else default_persona_source_registry()
    )
    src_strategy = (
        src_reg.get(persona_source) if isinstance(persona_source, str) else persona_source
    )
    init_reg = (
        initial_state_registry
        if initial_state_registry is not None
        else default_initial_state_registry()
    )
    init_strategy = (
        init_reg.get(initial_state) if isinstance(initial_state, str) else initial_state
    )
    if dynamics is not None:
        init_strategy.validate_dynamics_name(dynamics)
        src_strategy.validate_dynamics_name(dynamics)
    src_strategy.validate_initial_state(init_strategy.name)
    src_strategy.validate_sample_seed(persona_sample_seed)
    return src_strategy, init_strategy


def _infer_profiles_from_frame(
    model: LearnerModel,
    frame: pd.DataFrame,
    *,
    registry: LearnerRegistry | None = None,
    persona_source: str | PersonaSourceStrategy = "full_history",
    persona_source_registry: PersonaSourceRegistry | None = None,
    initial_state: str | InitialStateStrategy = "history_terminal",
    initial_state_registry: InitialStateRegistry | None = None,
    persona_sample_seed: int | None = None,
    dynamics: str | None = None,
) -> PersonaInferenceResult:
    src_strategy, init_strategy = _resolve_infer_strategies(
        persona_source,
        persona_source_registry,
        initial_state,
        initial_state_registry,
        persona_sample_seed=persona_sample_seed,
        dynamics=dynamics,
    )
    feature_matrix = model.features(frame, registry=registry)
    initial_states = model.initial_episode_states(frame, registry=registry)
    positions, candidates = src_strategy.select_row_positions(frame)
    if len(positions) == 0:
        return PersonaInferenceResult([], len(candidates), len(candidates), candidates, 0)
    window = frame.iloc[positions]
    win_features = feature_matrix[positions]
    coeffs = np.asarray(model.coefficients, dtype=np.float64)
    win_ac = window["ac"].to_numpy(dtype=np.float64)
    win_users = window["user_id"].astype(str).to_numpy()
    user_groups = {
        str(user): idx_series.to_numpy(dtype=np.intp)
        for user, idx_series in pd.Series(np.arange(len(window))).groupby(win_users, sort=True)
    }
    valid_users: list[str] = []
    excluded: list[str] = []
    for user_str in candidates:
        idxs = user_groups.get(user_str)
        if idxs is None or len(idxs) == 0:
            excluded.append(user_str)
        else:
            valid_users.append(user_str)
    abilities, n_ability_clipped = src_strategy.infer_abilities(
        model,
        valid_users,
        user_groups,
        win_features,
        coeffs,
        win_ac,
        persona_sample_seed=persona_sample_seed,
    )
    session_stats = _session_stats_by_user(window)
    expected_rate = float(np.exp(model.poisson_coefficients[0]))
    profiles: list[Profile] = []
    for user_str in valid_users:
        fail_sum, n_sessions = session_stats[user_str]
        effort = float((fail_sum + 2 * expected_rate) / (n_sessions + 2) / expected_rate)
        profile: Profile = {
            "user_id": user_str,
            "ability": abilities[user_str],
            "effort": float(np.clip(effort, 0.25, 4)),
        }
        if initial_states is not None:
            resolved = init_strategy.profile_initial_counts(initial_states[user_str])
            if resolved is not None:
                profile["initial_cross_successes"], profile["initial_cross_failures"] = resolved
        profiles.append(profile)
    return PersonaInferenceResult(
        profiles, len(candidates), len(excluded), excluded, n_ability_clipped
    )


def infer_test_profiles_with_summary(
    model: LearnerModel,
    test: pd.DataFrame,
    *,
    registry: LearnerRegistry | None = None,
    persona_source: str | PersonaSourceStrategy = "full_history",
    persona_source_registry: PersonaSourceRegistry | None = None,
    initial_state: str | InitialStateStrategy = "history_terminal",
    initial_state_registry: InitialStateRegistry | None = None,
    persona_sample_seed: int | None = None,
    dynamics: str | None = None,
) -> PersonaInferenceResult:
    """Infer simulation personas from `test` using configured persona_source and initial_state."""
    if set(test.split) != {"test"}:
        raise ValueError("Simulation profiles require test only")
    if set(test.user_id.astype(str)) & set(model.train_users):
        raise ValueError("User leakage in simulation profiles")
    return _infer_profiles_from_frame(
        model,
        test,
        registry=registry,
        persona_source=persona_source,
        persona_source_registry=persona_source_registry,
        initial_state=initial_state,
        initial_state_registry=initial_state_registry,
        persona_sample_seed=persona_sample_seed,
        dynamics=dynamics,
    )


def infer_training_profiles_with_summary(
    model: LearnerModel,
    val: pd.DataFrame,
    *,
    test_users: Collection[str],
    registry: LearnerRegistry | None = None,
    persona_source: str | PersonaSourceStrategy = "full_history",
    persona_source_registry: PersonaSourceRegistry | None = None,
    initial_state: str | InitialStateStrategy = "history_terminal",
    initial_state_registry: InitialStateRegistry | None = None,
    persona_sample_seed: int | None = None,
    dynamics: str | None = None,
) -> PersonaInferenceResult:
    """Infer policy-training personas strictly from `val`, verifying zero overlap with train/test."""
    if set(val.split) != {"val"}:
        raise ValueError("Training simulation profiles require val only")
    val_users = set(val.user_id.astype(str))
    if val_users & set(model.train_users):
        raise ValueError("User leakage between training personas (val) and learner train split")
    test_user_set = {str(u) for u in test_users}
    if val_users & test_user_set:
        raise ValueError("User leakage between training personas (val) and test users")
    return _infer_profiles_from_frame(
        model,
        val,
        registry=registry,
        persona_source=persona_source,
        persona_source_registry=persona_source_registry,
        initial_state=initial_state,
        initial_state_registry=initial_state_registry,
        persona_sample_seed=persona_sample_seed,
        dynamics=dynamics,
    )


def infer_test_profiles(
    model: LearnerModel,
    test: pd.DataFrame,
    *,
    registry: LearnerRegistry | None = None,
) -> list[Profile]:
    """Conditional simulation personas from test; global fitted coefficients stay frozen."""
    return infer_test_profiles_with_summary(model, test, registry=registry).profiles
