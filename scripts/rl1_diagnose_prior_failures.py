"""Diagnostic script: inspect prior_failures distribution and compare bounded vs relaxed b_a learner model with Schur complement Wald CI (train split only).

Note on --source:
    Only accepts staged snapshot directories where 'problems' already contains the 'difficulty'
    column (such as the verified private Hugging Face snapshot guidelet/rl1-snapshot-v1 @ 1d0ac361...).
    If 'difficulty' is missing from problems, a ValueError is raised explaining the requirement.

Usage:
    # Run test on synthetic fixture:
    python scripts/rl1_diagnose_prior_failures.py --synthetic

    # Run on real snapshot:
    python scripts/rl1_diagnose_prior_failures.py --source /path/to/snapshot/ --output diagnostics_ba.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize
from scipy.special import expit

from gx.framework.stats import wilson
from gx.rl1.data import prepare, read_table, synthetic


class PriorFailureBin(TypedDict):
    bin: str
    n_rows: int
    n_ac: int
    ac_rate: float
    wilson_ci_95: list[float]


class ModelDiagnostics(TypedDict):
    success: bool
    message: str
    iterations: int
    function_evaluations: int
    loss: float
    raw_gradient_inf: float
    projected_gradient_inf: float
    max_iterations: int
    ftol: float
    b_a_bounds: list[float]
    b_a_at_bound: bool
    n_user_intercepts_at_bound: int


class ModelCoefficients(TypedDict):
    intercept: float
    standardized_difficulty: float
    log1p_prior_failures: float


class ModelSummary(TypedDict):
    coefficients: ModelCoefficients
    ability_sd: float
    fit_time_seconds: float
    diagnostics: ModelDiagnostics


class WaldInferenceResult(TypedDict):
    valid: bool
    invalidation_reason: str | None
    method: str
    se: ModelCoefficients | None
    b_a_wald_ci_95: list[float] | None


class RelaxedModelSummary(ModelSummary):
    wald_inference: WaldInferenceResult


class DatasetInfo(TypedDict):
    train_rows: int
    train_users: int
    difficulty_mean: float
    difficulty_sd: float


class DiagnosisReport(TypedDict):
    dataset_info: DatasetInfo
    prior_failure_bins: list[PriorFailureBin]
    bounded_model: ModelSummary
    relaxed_model: RelaxedModelSummary


def compute_prior_failure_bins(train_frame: pd.DataFrame) -> list[PriorFailureBin]:
    """Calculate AC rates and Wilson 95% CI across prior_failures groups on train split."""
    bins_def: list[tuple[str, Callable[[pd.Series[int]], pd.Series[bool]]]] = [
        ("0", lambda s: s == 0),
        ("1", lambda s: s == 1),
        ("2", lambda s: s == 2),
        ("3-4", lambda s: (s >= 3) & (s <= 4)),
        ("5-9", lambda s: (s >= 5) & (s <= 9)),
        (">=10", lambda s: s >= 10),
    ]

    results: list[PriorFailureBin] = []
    pf: pd.Series[int] = train_frame["prior_failures"]
    ac: pd.Series[int] = train_frame["ac"]

    for label, mask_fn in bins_def:
        mask = mask_fn(pf)
        n_rows = int(mask.sum())
        if n_rows == 0:
            results.append(
                {
                    "bin": label,
                    "n_rows": 0,
                    "n_ac": 0,
                    "ac_rate": 0.0,
                    "wilson_ci_95": [0.0, 0.0],
                }
            )
            continue
        n_ac = int(ac[mask].sum())
        rate = float(n_ac / n_rows)
        ci_low, ci_high = wilson(n_ac, n_rows)
        results.append(
            {
                "bin": label,
                "n_rows": n_rows,
                "n_ac": n_ac,
                "ac_rate": rate,
                "wilson_ci_95": [float(ci_low), float(ci_high)],
            }
        )
    return results


def compute_projected_gradient_inf(
    x: NDArray[np.float64],
    grad: NDArray[np.float64],
    bounds: list[tuple[float, float]],
    tol: float = 1e-8,
) -> float:
    """Calculate projected gradient infinity norm under box constraints.

    Reference:
        - Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995). "A limited memory algorithm
          for bound constrained optimization." SIAM Journal on Scientific Computing, 16(5), 1190-1208.
        - Lin, C.-J. (2007). "Projected gradient methods for nonnegative matrix factorization."
          Neural Computation, 19(10), 2756-2779.
    """
    proj_g = np.zeros_like(grad)
    for i, (g_val, xi, (li, ui)) in enumerate(zip(grad, x, bounds)):
        if xi <= li + tol:
            proj_g[i] = min(0.0, g_val)
        elif xi >= ui - tol:
            proj_g[i] = max(0.0, g_val)
        else:
            proj_g[i] = g_val
    return float(np.max(np.abs(proj_g)))


def compute_schur_wald_covariance(
    frame: pd.DataFrame,
    weights: NDArray[np.float64],
    difficulty_mean: float,
    difficulty_sd: float,
    users: list[str],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute Wald covariance matrix for global parameters beta via Schur complement.

    Because user intercepts are orthogonal to each other given global parameters,
    the Hessian of the penalized negative log-likelihood has a block structure:
        H = [ H_beta_beta   H_beta_u ]
            [ H_beta_u.T    H_u_u    ]
    where H_u_u is diagonal: (H_u_u)_{ii} = sum_{k in user i} w_k + 1.0 (L2 penalty 0.5 * u^2).
    By Schur complement (Boyd & Vandenberghe, 2004, Appendix A.5.5; Wood, 2017):
        Cov(beta) = (H_beta_beta - H_beta_u @ inv(H_u_u) @ H_beta_u.T)^(-1)
    This avoids inverting the full (3 + U) x (3 + U) matrix.
    """
    x = np.column_stack(
        [
            np.ones(len(frame)),
            (frame.difficulty.to_numpy(float) - difficulty_mean) / difficulty_sd,
            np.log1p(frame.prior_failures.to_numpy(float)),
        ]
    )
    user_to_idx = {u: i for i, u in enumerate(users)}
    user_index = frame.user_id.astype(str).map(user_to_idx).to_numpy(dtype=int)
    u_count = len(users)

    logits = x @ weights[:3] + weights[3:][user_index]
    p = expit(logits)
    w = p * (1.0 - p)

    # 1. H_beta_beta = X.T @ diag(w) @ X + 0.01 * I_3 (penalized L2 on beta is 0.005 * ||beta||^2)
    x_weighted = x * np.sqrt(w[:, None])
    h_bb = x_weighted.T @ x_weighted + 0.01 * np.eye(3)

    # 2. Diagonal entries of H_u_u
    d_u = np.bincount(user_index, weights=w, minlength=u_count) + 1.0

    # 3. H_beta_u: shape (3, U)
    h_bu = np.zeros((3, u_count), dtype=np.float64)
    for j in range(3):
        h_bu[j] = np.bincount(user_index, weights=w * x[:, j], minlength=u_count)

    # 4. Schur complement: S = H_beta_beta - H_beta_u @ inv(H_u_u) @ H_beta_u.T
    scaled_h_bu = h_bu / np.sqrt(d_u)
    schur_info = h_bb - scaled_h_bu @ scaled_h_bu.T

    cov_beta = np.linalg.inv(schur_info)
    se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 1e-12))
    return cov_beta, se_beta


def fit_logistic_model(
    frame: pd.DataFrame,
    difficulty_mean: float,
    difficulty_sd: float,
    b_a_bounds: tuple[float, float],
    maxiter: int = 2000,
    ftol: float = 1e-10,
) -> tuple[OptimizeResult, list[str], ModelDiagnostics]:
    """Fit logistic learner model on train split with given b_a bounds."""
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
        loss = np.logaddexp(0, logits).sum() - y @ logits + 0.5 * np.square(weights[3:]).sum()
        loss += 0.005 * np.square(weights[:3]).sum()
        gradient = np.concatenate(
            [
                x.T @ residual + 0.01 * weights[:3],
                np.bincount(user_index, weights=residual, minlength=len(users)) + weights[3:],
            ]
        )
        return float(loss), gradient

    bounds = [(-8.0, 8.0), (-5.0, 0.0), b_a_bounds] + [(-5.0, 5.0)] * len(users)

    result = minimize(
        objective,
        np.zeros(3 + len(users)),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": ftol},
    )

    proj_grad_inf = compute_projected_gradient_inf(result.x, result.jac, bounds)

    b_a_val = float(result.x[2])
    b_a_at_bound = bool(
        np.isclose(b_a_val, b_a_bounds[0], atol=1e-5)
        or np.isclose(b_a_val, b_a_bounds[1], atol=1e-5)
    )
    user_intercepts = result.x[3:]
    n_user_at_bound = int(
        np.sum(
            np.isclose(user_intercepts, -5.0, atol=1e-5)
            | np.isclose(user_intercepts, 5.0, atol=1e-5)
        )
    )

    diagnostics: ModelDiagnostics = {
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "loss": float(result.fun),
        "raw_gradient_inf": float(np.max(np.abs(result.jac))),
        "projected_gradient_inf": proj_grad_inf,
        "max_iterations": maxiter,
        "ftol": ftol,
        "b_a_bounds": [b_a_bounds[0], b_a_bounds[1]],
        "b_a_at_bound": b_a_at_bound,
        "n_user_intercepts_at_bound": n_user_at_bound,
    }

    return result, users.tolist(), diagnostics


def run_diagnostics(
    frame: pd.DataFrame,
    maxiter: int = 2000,
) -> DiagnosisReport:
    """Run full diagnostic workflow comparing bounded [0, 2] vs relaxed [-2, 2] models."""
    train = frame[frame.split == "train"].copy()
    if train.empty:
        raise ValueError("Train split is empty")

    difficulty_mean = float(train.difficulty.mean())
    difficulty_sd = max(float(train.difficulty.std()), 1e-6)

    # 1. AC rate by prior_failures bins with Wilson CI
    prior_failure_bins = compute_prior_failure_bins(train)

    # 2. Fit baseline model with bounded b_a in [0, 2]
    t0 = time.perf_counter()
    res_bounded, _users_bounded, diag_bounded = fit_logistic_model(
        train,
        difficulty_mean=difficulty_mean,
        difficulty_sd=difficulty_sd,
        b_a_bounds=(0.0, 2.0),
        maxiter=maxiter,
    )
    time_bounded = time.perf_counter() - t0

    # 3. Fit relaxed model with b_a in [-2, 2]
    t1 = time.perf_counter()
    res_relaxed, users_relaxed, diag_relaxed = fit_logistic_model(
        train,
        difficulty_mean=difficulty_mean,
        difficulty_sd=difficulty_sd,
        b_a_bounds=(-2.0, 2.0),
        maxiter=maxiter,
    )
    time_relaxed = time.perf_counter() - t1

    b_a_relaxed = float(res_relaxed.x[2])

    # 4. Wald Standard Error and 95% CI via Schur complement on relaxed model
    if diag_relaxed["b_a_at_bound"]:
        wald_inference: WaldInferenceResult = {
            "valid": False,
            "invalidation_reason": (
                "Tham so b_a cham can toi uu [-2, 2], vi pham gia dinh diem dung trong "
                "(interior stationary point) cua phan phoi tiem can chuan Wald."
            ),
            "method": "Schur complement of observed penalized information matrix (Wood 2017; Boyd & Vandenberghe 2004)",
            "se": None,
            "b_a_wald_ci_95": None,
        }
    else:
        _cov_beta, se_beta = compute_schur_wald_covariance(
            train,
            res_relaxed.x,
            difficulty_mean,
            difficulty_sd,
            users_relaxed,
        )
        z_95 = 1.959963984540054
        se_b_a = float(se_beta[2])
        wald_ci_95 = [float(b_a_relaxed - z_95 * se_b_a), float(b_a_relaxed + z_95 * se_b_a)]
        wald_inference = {
            "valid": True,
            "invalidation_reason": None,
            "method": "Schur complement of observed penalized information matrix (Wood 2017; Boyd & Vandenberghe 2004)",
            "se": {
                "intercept": float(se_beta[0]),
                "standardized_difficulty": float(se_beta[1]),
                "log1p_prior_failures": se_b_a,
            },
            "b_a_wald_ci_95": wald_ci_95,
        }

    return {
        "dataset_info": {
            "train_rows": len(train),
            "train_users": int(train.user_id.nunique()),
            "difficulty_mean": difficulty_mean,
            "difficulty_sd": difficulty_sd,
        },
        "prior_failure_bins": prior_failure_bins,
        "bounded_model": {
            "coefficients": {
                "intercept": float(res_bounded.x[0]),
                "standardized_difficulty": float(res_bounded.x[1]),
                "log1p_prior_failures": float(res_bounded.x[2]),
            },
            "ability_sd": max(float(res_bounded.x[3:].std()), 0.1),
            "fit_time_seconds": time_bounded,
            "diagnostics": diag_bounded,
        },
        "relaxed_model": {
            "coefficients": {
                "intercept": float(res_relaxed.x[0]),
                "standardized_difficulty": float(res_relaxed.x[1]),
                "log1p_prior_failures": b_a_relaxed,
            },
            "ability_sd": max(float(res_relaxed.x[3:].std()), 0.1),
            "fit_time_seconds": time_relaxed,
            "diagnostics": diag_relaxed,
            "wald_inference": wald_inference,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose b_a parameter and prior failures on train split."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to snapshot root (containing events/ and problems.parquet with precomputed difficulty column)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rl1/snapshot.yaml",
        help="Path to RL-1 config YAML",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic fixture instead of real data",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=2000,
        help="Maximum L-BFGS-B iterations",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for JSON report",
    )
    args = parser.parse_args()

    if args.synthetic:
        print("Using synthetic dataset (test fixture)...", file=sys.stderr)
        attempts, problems = synthetic(seed=42, users=60, problems_count=8)
    elif args.source is not None:
        source_path = Path(args.source)
        print(f"Reading snapshot from {source_path}...", file=sys.stderr)
        attempts = read_table(source_path / "events")
        problems = read_table(source_path / "problems.parquet")
        if "difficulty" not in problems.columns:
            raise ValueError(
                "Snapshot 'problems' table requires 'difficulty' column (e.g. from HF snapshot staging with derived difficulty). "
                f"Columns observed: {list(problems.columns)}"
            )
    else:
        import yaml

        from gx.composition import default_hub
        from gx.config import ExperimentConfig
        from gx.data import materialize

        cfg_raw = yaml.safe_load(Path(args.config).read_text("utf-8"))
        cfg = ExperimentConfig.model_validate(cfg_raw)
        hub = default_hub()
        dataset_path, _ = materialize(
            cfg.dataset, hub, {"generator": f"{cfg.kind}-v1", "seed": cfg.seed}
        )
        if dataset_path is None:
            raise RuntimeError("Could not resolve dataset path")
        attempts = read_table(dataset_path / "events")
        problems = read_table(dataset_path / "problems.parquet")
        if "difficulty" not in problems.columns:
            raise ValueError(
                "Snapshot 'problems' table requires 'difficulty' column (e.g. from HF snapshot staging with derived difficulty). "
                f"Columns observed: {list(problems.columns)}"
            )

    frame = prepare(attempts, problems)
    results = run_diagnostics(
        frame=frame,
        maxiter=args.max_iter,
    )

    out_json = json.dumps(results, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(out_json, encoding="utf-8")
        print(f"Results written to {args.output}", file=sys.stderr)
    else:
        print(out_json)


if __name__ == "__main__":
    main()
