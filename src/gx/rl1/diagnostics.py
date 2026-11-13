"""Train-only diagnostic for why b_a hits zero: binwise AC rates and bounded vs relaxed fit.

Interpretation rules (established before executing on real snapshot data):
- b_a nới < 0 và CI không chứa 0: số lần sai trước trong cùng đề đi kèm P(AC) thấp hơn;
  ràng buộc [0, 2] là nguyên nhân b_a = 0.
- CI chứa 0: không có bằng chứng về hướng tác động; b_a = 0 không do ràng buộc.
- b_a nới > 0 và CI không chứa 0: mâu thuẫn với baseline; dừng và báo, không diễn giải thêm.

Wald validity & active-set bound handling:
- If ANY global parameter (intercept, b_d, or b_a) touches its optimization bound within
  BOUND_CONTACT_TOL, Wald inference is marked valid = False (SE and CI suppressed), because
  boundary optima violate the interior stationary point assumption.
- [Suy luận] User intercepts touching ability_bounds act as active box constraints held fixed
  at the bound (zero free second-order curvature for that nuisance coordinate), so those
  users are excluded from H_uu and H_bu when forming the Schur complement while keeping all
  observations in H_bb. Report n_user_intercepts_at_bound and user_intercepts_at_bound_ratio.

Note: mọi diễn giải nhân quả (chọn mẫu, right censoring, độ khó riêng của người học) phải
đánh dấu rõ là [Suy luận] vì quan sát trong một đề không cho phép kết luận nhân quả.

References:
- Wilson, E. B. (1927), JASA, 22(158), 209-212, DOI: 10.1080/01621459.1927.10502953
- Boyd, S., & Vandenberghe, L. (2004), Convex Optimization, Appendix A.5.5
- Wood, S. N. (2017), Generalized Additive Models: An Introduction with R (2nd ed.)
- Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995), SIAM J. Sci. Comput., 16(5), 1190-1208
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from gx.config import LearnerFitConfig
from gx.framework.stats import wilson
from gx.ports import Clock
from gx.rl1.model import LearnerModel, compute_wald_intervals, fit

Z_975 = 1.959963984540054
SCHUR_WALD_METHOD = (
    "Schur complement of observed penalized information matrix "
    "(Boyd & Vandenberghe 2004, Appendix A.5.5; Wood 2017)"
)


@dataclass(frozen=True)
class PriorFailureBin:
    bin: str
    n_rows: int
    n_ac: int
    ac_rate: float
    wilson_ci_95: tuple[float, float]


@dataclass(frozen=True)
class ParameterBoundsSummary:
    intercept: tuple[float, float]
    b_d: tuple[float, float]
    b_a: tuple[float, float]
    ability: tuple[float, float]


@dataclass(frozen=True)
class ModelCoefficients:
    intercept: float
    standardized_difficulty: float
    log1p_prior_failures: float


@dataclass(frozen=True)
class ModelDiagnosticDetails:
    success: bool
    message: str
    iterations: int
    function_evaluations: int
    loss: float
    raw_gradient_inf: float
    projected_gradient_inf: float
    max_iterations: int
    ftol: float
    bounds: ParameterBoundsSummary
    intercept_at_bound: bool
    b_d_at_bound: bool
    b_a_at_bound: bool
    n_users: int
    n_user_intercepts_at_bound: int
    user_intercepts_at_bound_ratio: float


@dataclass(frozen=True)
class ModelFitSummary:
    coefficients: ModelCoefficients
    ability_sd: float
    fit_time_seconds: float
    diagnostics: ModelDiagnosticDetails


@dataclass(frozen=True)
class WaldInferenceResult:
    valid: bool
    invalidation_reason: str | None
    method: str
    se: ModelCoefficients | None
    b_a_wald_ci_95: tuple[float, float] | None


@dataclass(frozen=True)
class RelaxedModelFitSummary:
    coefficients: ModelCoefficients
    ability_sd: float
    fit_time_seconds: float
    diagnostics: ModelDiagnosticDetails
    wald_inference: WaldInferenceResult


@dataclass(frozen=True)
class DatasetSummary:
    train_rows: int
    train_users: int
    difficulty_mean: float
    difficulty_sd: float


@dataclass(frozen=True)
class DiagnosticInterpretation:
    outcome: str
    summary: str
    causal_note: str


@dataclass(frozen=True)
class PriorFailuresDiagnosticReport:
    dataset_info: DatasetSummary
    prior_failure_bins: tuple[PriorFailureBin, ...]
    bounded_model: ModelFitSummary
    relaxed_model: RelaxedModelFitSummary
    interpretation: DiagnosticInterpretation


def _req_mapping(container: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = container.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected mapping for diagnostic key {key!r}")
    return value


def _req_bool(container: Mapping[str, object], key: str) -> bool:
    value = container.get(key)
    if not isinstance(value, bool):
        raise TypeError(f"Expected bool for diagnostic key {key!r}")
    return value


def _req_int(container: Mapping[str, object], key: str) -> int:
    value = container.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Expected int for diagnostic key {key!r}")
    return int(value)


def _req_float(container: Mapping[str, object], key: str) -> float:
    value = container.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Expected float for diagnostic key {key!r}")
    return float(value)


def _req_str(container: Mapping[str, object], key: str) -> str:
    value = container.get(key)
    if not isinstance(value, str):
        raise TypeError(f"Expected str for diagnostic key {key!r}")
    return value


def _req_bounds_pair(container: Mapping[str, object], key: str) -> tuple[float, float]:
    value = container.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise TypeError(f"Expected 2-element bounds sequence for {key!r}")
    lo, hi = value
    if (
        isinstance(lo, bool)
        or isinstance(hi, bool)
        or not isinstance(lo, (int, float))
        or not isinstance(hi, (int, float))
    ):
        raise TypeError(f"Expected numeric bounds for {key!r}")
    return (float(lo), float(hi))


def _req_se_triple(container: Mapping[str, object], key: str) -> tuple[float, float, float]:
    value = container.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"Expected 3 standard error values for {key!r}")
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"Non-numeric or non-finite standard error in {key!r}")
        out.append(float(item))
    return (out[0], out[1], out[2])


def compute_prior_failure_bins(train_frame: pd.DataFrame) -> tuple[PriorFailureBin, ...]:
    """Compute AC rate and 95% Wilson CI across prior_failures bins on train split."""
    if train_frame.empty:
        raise ValueError("Train frame is empty")
    pf: NDArray[np.int64] = train_frame["prior_failures"].to_numpy(dtype=np.int64)
    ac: NDArray[np.int64] = train_frame["ac"].to_numpy(dtype=np.int64)
    masks: tuple[tuple[str, NDArray[np.bool_]], ...] = (
        ("0", pf == 0),
        ("1", pf == 1),
        ("2", pf == 2),
        ("3-4", (pf >= 3) & (pf <= 4)),
        ("5-9", (pf >= 5) & (pf <= 9)),
        (">=10", pf >= 10),
    )
    bins: list[PriorFailureBin] = []
    for label, mask in masks:
        n_rows = int(np.sum(mask))
        if n_rows == 0:
            bins.append(PriorFailureBin(label, 0, 0, 0.0, (0.0, 0.0)))
            continue
        n_ac = int(np.sum(ac[mask]))
        rate = float(n_ac / n_rows)
        ci_lo, ci_hi = wilson(n_ac, n_rows)
        bins.append(PriorFailureBin(label, n_rows, n_ac, rate, (float(ci_lo), float(ci_hi))))
    return tuple(bins)


def _extract_details(model: LearnerModel) -> tuple[ModelDiagnosticDetails, tuple[float, float, float]]:
    logistic = _req_mapping(model.fit_diagnostics, "logistic")
    raw_bounds = _req_mapping(logistic, "bounds")
    bounds = ParameterBoundsSummary(
        intercept=_req_bounds_pair(raw_bounds, "intercept"),
        b_d=_req_bounds_pair(raw_bounds, "b_d"),
        b_a=_req_bounds_pair(raw_bounds, "b_a"),
        ability=_req_bounds_pair(raw_bounds, "ability"),
    )
    details = ModelDiagnosticDetails(
        success=_req_bool(logistic, "success"),
        message=_req_str(logistic, "message"),
        iterations=_req_int(logistic, "iterations"),
        function_evaluations=_req_int(logistic, "function_evaluations"),
        loss=_req_float(logistic, "loss"),
        raw_gradient_inf=_req_float(logistic, "raw_gradient_inf"),
        projected_gradient_inf=_req_float(logistic, "projected_gradient_inf"),
        max_iterations=_req_int(logistic, "max_iterations"),
        ftol=_req_float(logistic, "ftol"),
        bounds=bounds,
        intercept_at_bound=_req_bool(logistic, "intercept_at_bound"),
        b_d_at_bound=_req_bool(logistic, "b_d_at_bound"),
        b_a_at_bound=_req_bool(logistic, "b_a_at_bound"),
        n_users=_req_int(logistic, "n_users"),
        n_user_intercepts_at_bound=_req_int(logistic, "n_user_intercepts_at_bound"),
        user_intercepts_at_bound_ratio=_req_float(logistic, "user_intercepts_at_bound_ratio"),
    )
    se_triple = _req_se_triple(logistic, "wald_se_schur")
    return details, se_triple


def _coefficients(model: LearnerModel) -> ModelCoefficients:
    if len(model.coefficients) != 3:
        raise ValueError(f"Expected 3 global coefficients, got {len(model.coefficients)}")
    return ModelCoefficients(
        intercept=float(model.coefficients[0]),
        standardized_difficulty=float(model.coefficients[1]),
        log1p_prior_failures=float(model.coefficients[2]),
    )


def build_wald_inference(
    b_a: float,
    details: ModelDiagnosticDetails,
    se_values: Sequence[float] | None,
) -> WaldInferenceResult:
    """Build Wald inference from Schur SE; suppress CI if any global parameter hits a bound."""
    parameter_bounds = (
        ("intercept", details.bounds.intercept),
        ("standardized_difficulty", details.bounds.b_d),
        ("log1p_prior_failures", details.bounds.b_a),
    )
    at_bound = {
        "intercept": details.intercept_at_bound,
        "standardized_difficulty": details.b_d_at_bound,
        "log1p_prior_failures": details.b_a_at_bound,
    }
    report = compute_wald_intervals(
        {"intercept": 0.0, "standardized_difficulty": 0.0, "log1p_prior_failures": float(b_a)},
        parameter_bounds,
        at_bound,
        se_values,
        ci_level=0.95,
        converged=True,
        display_names={"standardized_difficulty": "b_d", "log1p_prior_failures": "b_a"},
    )
    if not report.valid or report.se is None or report.intervals is None:
        return WaldInferenceResult(
            valid=False,
            invalidation_reason=report.invalidation_reason,
            method=SCHUR_WALD_METHOD,
            se=None,
            b_a_wald_ci_95=None,
        )
    return WaldInferenceResult(
        valid=True,
        invalidation_reason=None,
        method=SCHUR_WALD_METHOD,
        se=ModelCoefficients(
            intercept=float(report.se["intercept"]),
            standardized_difficulty=float(report.se["standardized_difficulty"]),
            log1p_prior_failures=float(report.se["log1p_prior_failures"]),
        ),
        b_a_wald_ci_95=report.intervals["log1p_prior_failures"],
    )


def interpret_diagnostic(b_a_relaxed: float, wald: WaldInferenceResult) -> DiagnosticInterpretation:
    """Classify the relaxed fit outcome according to pre-registered interpretation rules."""
    causal_note = (
        "[Suy luận] Mọi giải thích về cơ chế gây ra độ dốc (chọn mẫu / right censoring, "
        "hoặc độ khó riêng chưa quan sát được của người học) chỉ là suy luận, không phải kết luận nhân quả."
    )
    if not wald.valid or wald.b_a_wald_ci_95 is None:
        return DiagnosticInterpretation(
            outcome="indeterminate_at_bound",
            summary=(
                wald.invalidation_reason
                or "Tham số b_a nới chạm cận nên không thể báo CI Wald; dừng để kiểm tra lại miền bounds."
            ),
            causal_note=causal_note,
        )
    ci_lo, ci_hi = wald.b_a_wald_ci_95
    if b_a_relaxed < 0.0 and ci_hi < 0.0:
        return DiagnosticInterpretation(
            outcome="negative_bound_constrained",
            summary=(
                "b_a nới < 0 và CI không chứa 0: số lần sai trước trong cùng đề đi kèm P(AC) "
                "thấp hơn; ràng buộc [0, 2] là nguyên nhân b_a = 0."
            ),
            causal_note=causal_note,
        )
    if ci_lo <= 0.0 <= ci_hi:
        return DiagnosticInterpretation(
            outcome="inconclusive_zero_in_ci",
            summary="CI chứa 0: không có bằng chứng về hướng tác động; b_a = 0 không do ràng buộc.",
            causal_note=causal_note,
        )
    return DiagnosticInterpretation(
        outcome="contradicts_baseline_stop",
        summary="b_a nới > 0 và CI không chứa 0: mâu thuẫn với baseline; dừng và báo, không diễn giải thêm.",
        causal_note=causal_note,
    )


def build_diagnostic_report(
    train: pd.DataFrame,
    bounded_model: LearnerModel,
    bounded_seconds: float,
    relaxed_model: LearnerModel,
    relaxed_seconds: float,
) -> PriorFailuresDiagnosticReport:
    """Assemble the complete diagnostic report from train data and both fitted LearnerModels."""
    if set(train.split) != {"train"} or train.empty:
        raise ValueError("Diagnostic report requires non-empty train split only")
    bins = compute_prior_failure_bins(train)
    bounded_details, _ = _extract_details(bounded_model)
    relaxed_details, relaxed_se = _extract_details(relaxed_model)
    bounded_coeff = _coefficients(bounded_model)
    relaxed_coeff = _coefficients(relaxed_model)
    wald = build_wald_inference(
        relaxed_coeff.log1p_prior_failures,
        relaxed_details,
        relaxed_se,
    )
    interpretation = interpret_diagnostic(relaxed_coeff.log1p_prior_failures, wald)
    return PriorFailuresDiagnosticReport(
        dataset_info=DatasetSummary(
            train_rows=len(train),
            train_users=int(train.user_id.nunique()),
            difficulty_mean=float(relaxed_model.difficulty_mean),
            difficulty_sd=float(relaxed_model.difficulty_sd),
        ),
        prior_failure_bins=bins,
        bounded_model=ModelFitSummary(
            coefficients=bounded_coeff,
            ability_sd=float(bounded_model.ability_sd),
            fit_time_seconds=float(bounded_seconds),
            diagnostics=bounded_details,
        ),
        relaxed_model=RelaxedModelFitSummary(
            coefficients=relaxed_coeff,
            ability_sd=float(relaxed_model.ability_sd),
            fit_time_seconds=float(relaxed_seconds),
            diagnostics=relaxed_details,
            wald_inference=wald,
        ),
        interpretation=interpretation,
    )


def _fit_timed(
    train: pd.DataFrame,
    settings: LearnerFitConfig,
    clock: Clock,
    fit_fn: Callable[[pd.DataFrame, LearnerFitConfig], LearnerModel],
) -> tuple[LearnerModel, float]:
    start = clock.now()
    fitted = fit_fn(train, settings)
    elapsed = (clock.now() - start).total_seconds()
    return fitted, max(0.0, float(elapsed))


def run_prior_failures_diagnostic(
    train: pd.DataFrame,
    bounded_config: LearnerFitConfig | None = None,
    relaxed_b_a_bounds: tuple[float, float] = (-2.0, 2.0),
    *,
    clock: Clock,
    fit_fn: Callable[[pd.DataFrame, LearnerFitConfig], LearnerModel] = fit,
    before_bounded_fit: Callable[[], None] | None = None,
    after_bounded_fit: Callable[[LearnerModel, float], tuple[LearnerModel, float]] | None = None,
) -> PriorFailuresDiagnosticReport:
    """Run train-only diagnostic via bounded and relaxed fit() timed with an injected Clock."""
    if set(train.split) != {"train"} or train.empty:
        raise ValueError("Diagnostic requires non-empty train split only")
    if before_bounded_fit is not None:
        before_bounded_fit()
    bounded_cfg = bounded_config or LearnerFitConfig()
    relaxed_cfg = LearnerFitConfig(**{**bounded_cfg.model_dump(), "b_a_bounds": relaxed_b_a_bounds})

    bounded_model, bounded_seconds = _fit_timed(train, bounded_cfg, clock, fit_fn)
    if after_bounded_fit is not None:
        bounded_model, bounded_seconds = after_bounded_fit(bounded_model, bounded_seconds)
    relaxed_model, relaxed_seconds = _fit_timed(train, relaxed_cfg, clock, fit_fn)

    return build_diagnostic_report(
        train, bounded_model, bounded_seconds, relaxed_model, relaxed_seconds
    )


def collect_diagnostic_metrics(report: PriorFailuresDiagnosticReport) -> dict[str, float]:
    """Extract scalar tracking metrics from a PriorFailuresDiagnosticReport."""
    metrics: dict[str, float] = {
        "train_rows": float(report.dataset_info.train_rows),
        "train_users": float(report.dataset_info.train_users),
        "bounded_b_a": report.bounded_model.coefficients.log1p_prior_failures,
        "bounded_b_a_at_bound": float(report.bounded_model.diagnostics.b_a_at_bound),
        "bounded_loss": report.bounded_model.diagnostics.loss,
        "bounded_projected_gradient_inf": report.bounded_model.diagnostics.projected_gradient_inf,
        "bounded_user_intercepts_at_bound": float(
            report.bounded_model.diagnostics.n_user_intercepts_at_bound
        ),
        "bounded_user_intercepts_at_bound_ratio": (
            report.bounded_model.diagnostics.user_intercepts_at_bound_ratio
        ),
        "relaxed_b_a": report.relaxed_model.coefficients.log1p_prior_failures,
        "relaxed_intercept_at_bound": float(report.relaxed_model.diagnostics.intercept_at_bound),
        "relaxed_b_d_at_bound": float(report.relaxed_model.diagnostics.b_d_at_bound),
        "relaxed_b_a_at_bound": float(report.relaxed_model.diagnostics.b_a_at_bound),
        "relaxed_loss": report.relaxed_model.diagnostics.loss,
        "relaxed_projected_gradient_inf": report.relaxed_model.diagnostics.projected_gradient_inf,
        "relaxed_user_intercepts_at_bound": float(
            report.relaxed_model.diagnostics.n_user_intercepts_at_bound
        ),
        "relaxed_user_intercepts_at_bound_ratio": (
            report.relaxed_model.diagnostics.user_intercepts_at_bound_ratio
        ),
        "wald_valid": float(report.relaxed_model.wald_inference.valid),
    }
    wald = report.relaxed_model.wald_inference
    if wald.valid and wald.se is not None and wald.b_a_wald_ci_95 is not None:
        metrics["relaxed_b_a_se"] = wald.se.log1p_prior_failures
        metrics["relaxed_b_a_ci_low"] = wald.b_a_wald_ci_95[0]
        metrics["relaxed_b_a_ci_high"] = wald.b_a_wald_ci_95[1]
    return metrics
