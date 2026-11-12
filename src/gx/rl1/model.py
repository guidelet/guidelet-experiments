"""Train-only regularized logistic learner + Poisson meaningful-count model."""

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from gx.config import LearnerFitConfig
from gx.ports import Json, Metrics
from gx.rl1.types import Profile

LOGISTIC_BETA_L2 = 0.01  # Gradient/Hessian factor for 0.5 * 0.01 * ||beta||^2
LOGISTIC_USER_L2 = 1.0  # Gradient/Hessian factor for 0.5 * 1.0 * ||u||^2
BOUND_CONTACT_TOL = 1e-5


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

    Block-diagonal H_uu enables inverting the 3x3 Schur complement rather than (3 + U) x (3 + U)
    (Boyd & Vandenberghe, 2004, Appendix A.5.5; Wood, 2017). User intercepts pinned to
    ability_bounds are held fixed (excluded from H_uu and H_bu) while all observations
    remain in H_bb for interior global parameters.
    """
    free_users = (
        np.ones(n_users, dtype=bool)
        if pinned_users is None
        else ~np.asarray(pinned_users, dtype=bool)
    )
    if free_users.shape != (n_users,):
        raise ValueError(f"pinned_users shape {free_users.shape} != ({n_users},)")
    logits = x @ weights[:3] + weights[3:][user_index]
    p = expit(logits)
    w = p * (1.0 - p)
    h_bb = (x * w[:, None]).T @ x + beta_l2 * np.eye(3)
    if np.any(free_users):
        d_u = np.bincount(user_index, weights=w, minlength=n_users)[free_users] + user_l2
        h_bu = np.vstack(
            [
                np.bincount(user_index, weights=w * x[:, j], minlength=n_users)[free_users]
                for j in range(3)
            ]
        )
        scaled_h_bu = h_bu / np.sqrt(d_u)
        schur_info = h_bb - scaled_h_bu @ scaled_h_bu.T
    else:
        schur_info = h_bb
    cov_beta = np.linalg.inv(schur_info)
    se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 1e-12))
    return cov_beta, se_beta


def _format_bounds(settings: LearnerFitConfig) -> Json:
    return {
        "intercept": [float(settings.intercept_bounds[0]), float(settings.intercept_bounds[1])],
        "b_d": [float(settings.b_d_bounds[0]), float(settings.b_d_bounds[1])],
        "b_a": [float(settings.b_a_bounds[0]), float(settings.b_a_bounds[1])],
        "ability": [float(settings.ability_bounds[0]), float(settings.ability_bounds[1])],
    }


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

    def features(self, frame: pd.DataFrame) -> NDArray[np.float64]:
        return np.column_stack(
            [
                np.ones(len(frame)),
                (frame.difficulty.to_numpy(float) - self.difficulty_mean) / self.difficulty_sd,
                np.log1p(frame.prior_failures.to_numpy(float)),
            ]
        )

    def to_dict(self) -> Json:
        return asdict(self)


class LearnerFitError(RuntimeError):
    def __init__(self, stage: str, diagnostics: Json) -> None:
        self.stage, self.diagnostics = stage, diagnostics
        super().__init__(
            f"{stage} learner fit failed: {diagnostics['message']}; "
            f"diagnostics={json.dumps(diagnostics, sort_keys=True)}"
        )


def _build_logistic_diagnostics(
    result: OptimizeResult,
    settings: LearnerFitConfig,
    bounds: list[tuple[float, float]],
    x: NDArray[np.float64],
    user_index: NDArray[np.intp],
    n_users: int,
) -> Json:
    intercept_at_bound = _is_at_bound(float(result.x[0]), settings.intercept_bounds)
    b_d_at_bound = _is_at_bound(float(result.x[1]), settings.b_d_bounds)
    b_a_at_bound = _is_at_bound(float(result.x[2]), settings.b_a_bounds)
    ab_lo, ab_hi = settings.ability_bounds
    user_intercepts = result.x[3:]
    pinned_users: NDArray[np.bool_] = np.asarray(
        np.isclose(user_intercepts, ab_lo, atol=BOUND_CONTACT_TOL)
        | np.isclose(user_intercepts, ab_hi, atol=BOUND_CONTACT_TOL),
        dtype=bool,
    )
    n_pinned = int(np.sum(pinned_users))
    pinned_ratio = float(n_pinned / n_users) if n_users > 0 else 0.0
    _, se_beta = schur_wald_covariance(
        x, user_index, result.x, n_users, pinned_users=pinned_users
    )
    return {
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "loss": float(result.fun),
        "raw_gradient_inf": float(np.max(np.abs(result.jac))),
        "projected_gradient_inf": projected_gradient_inf(result.x, result.jac, bounds),
        "max_iterations": settings.logistic_max_iterations,
        "ftol": float(settings.ftol),
        "bounds": _format_bounds(settings),
        "intercept_at_bound": intercept_at_bound,
        "b_d_at_bound": b_d_at_bound,
        "b_a_at_bound": b_a_at_bound,
        "n_users": n_users,
        "n_user_intercepts_at_bound": n_pinned,
        "user_intercepts_at_bound_ratio": pinned_ratio,
        "wald_se_schur": [float(v) for v in se_beta],
    }


def _fit_logistic(
    frame: pd.DataFrame,
    settings: LearnerFitConfig,
    difficulty_mean: float,
    difficulty_sd: float,
) -> tuple[OptimizeResult, list[str], Json]:
    x = np.column_stack(
        [
            np.ones(len(frame)),
            (frame.difficulty.to_numpy(float) - difficulty_mean) / difficulty_sd,
            np.log1p(frame.prior_failures.to_numpy(float)),
        ]
    )
    y = frame.ac.to_numpy(float)
    users, user_index = np.unique(frame.user_id.astype(str), return_inverse=True)

    def objective(weights: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        logits = x @ weights[:3] + weights[3:][user_index]
        residual = expit(logits) - y
        loss = (
            np.logaddexp(0, logits).sum()
            - y @ logits
            + 0.5 * LOGISTIC_USER_L2 * np.square(weights[3:]).sum()
            + 0.5 * LOGISTIC_BETA_L2 * np.square(weights[:3]).sum()
        )
        gradient = np.concatenate(
            [
                x.T @ residual + LOGISTIC_BETA_L2 * weights[:3],
                np.bincount(user_index, weights=residual, minlength=len(users))
                + LOGISTIC_USER_L2 * weights[3:],
            ]
        )
        return float(loss), gradient

    bounds: list[tuple[float, float]] = [
        settings.intercept_bounds,
        settings.b_d_bounds,
        settings.b_a_bounds,
    ] + [settings.ability_bounds] * len(users)
    result = minimize(
        objective,
        np.zeros(3 + len(users)),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": settings.logistic_max_iterations, "ftol": settings.ftol},
    )
    logistic_diagnostics = _build_logistic_diagnostics(
        result, settings, bounds, x, user_index, len(users)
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


def fit(frame: pd.DataFrame, settings: LearnerFitConfig | None = None) -> LearnerModel:
    settings = settings or LearnerFitConfig()
    # The public fit boundary rejects val/test rather than silently filtering them.
    if set(frame.split) != {"train"}:
        raise ValueError("Learner model may only fit train")
    if frame.ac.nunique() < 2:
        raise ValueError("Train requires both AC and failed outcomes")
    difficulty_mean = float(frame.difficulty.mean())
    difficulty_sd = max(float(frame.difficulty.std()), 1e-6)
    result, users, logistic_diagnostics = _fit_logistic(
        frame, settings, difficulty_mean, difficulty_sd
    )
    poisson, poisson_diagnostics = _fit_poisson(frame, difficulty_mean, difficulty_sd)
    return LearnerModel(
        result.x[:3].tolist(),
        max(float(result.x[3:].std()), 0.1),
        poisson.x.tolist(),
        difficulty_mean,
        difficulty_sd,
        users,
        len(frame),
        {"logistic": logistic_diagnostics, "poisson": poisson_diagnostics},
    )


def validate_model(model: LearnerModel, validation: pd.DataFrame) -> Metrics:
    if set(validation.split) != {"val"}:
        raise ValueError("Validation requires val only")
    if set(validation.user_id.astype(str)) & set(model.train_users):
        raise ValueError("User leakage in validation")
    # New users: marginalize the train prior, never fit on validation labels.
    offsets = norm.ppf((np.arange(31) + 0.5) / 31) * model.ability_sd
    logits = model.features(validation) @ np.array(model.coefficients)
    predictions = expit(logits[:, None] + offsets).mean(axis=1)
    y = validation.ac.to_numpy(float)
    predictions = np.clip(predictions, 1e-9, 1 - 1e-9)
    result = {
        "val_log_likelihood": float(
            np.mean(y * np.log(predictions) + (1 - y) * np.log1p(-predictions))
        ),
        "val_rows": len(validation),
    }
    if len(np.unique(y)) == 2:
        result["val_auc"] = float(roc_auc_score(y, predictions))
    return result


def infer_test_profiles(model: LearnerModel, test: pd.DataFrame) -> list[Profile]:
    """Conditional simulation personas from test; global fitted coefficients stay frozen."""
    if set(test.split) != {"test"}:
        raise ValueError("Simulation profiles require test only")
    if set(test.user_id.astype(str)) & set(model.train_users):
        raise ValueError("User leakage in simulation profiles")
    profiles: list[Profile] = []
    for user, group in test.groupby("user_id", sort=True):
        base = model.features(group) @ np.array(model.coefficients)
        y = group.ac.to_numpy(float)

        def objective(
            offset: float, base: NDArray[np.float64] = base, y: NDArray[np.float64] = y
        ) -> float:
            logits = base + offset
            return float(
                np.sum(np.logaddexp(0, logits) - y * logits) + offset**2 / (2 * model.ability_sd**2)
            )

        result = minimize_scalar(objective, bounds=(-5, 5), method="bounded")
        if not result.success:
            raise RuntimeError("Test persona inference failed")
        sessions = group.groupby(["problem_id", "session_id"]).failure.sum()
        expected_rate = np.exp(model.poisson_coefficients[0])
        effort = float((sessions.sum() + 2 * expected_rate) / (len(sessions) + 2) / expected_rate)
        profiles.append(
            {
                "user_id": str(user),
                "ability": float(result.x),
                "effort": float(np.clip(effort, 0.25, 4)),
            }
        )
    return profiles
