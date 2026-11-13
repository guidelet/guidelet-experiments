"""Stage 2 learner evaluation: extended PFA vs logistic baselines, cluster bootstrap & L4/L5 gates.

Published metric and inference references:
- PFA: Pavlik, P. I., Cen, H., & Koedinger, K. R. (2009), AIED 2009.
- ROC AUC: Hanley & McNeil (1982), Radiology 143(1), 29-36.
- Paired cluster bootstrap: Davison & Hinkley (1997); Field & Welsh (2007).
- Schur-complement penalized Wald inference: Boyd & Vandenberghe (2004), Appendix A.5.5.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score

from gx.blackout import BlackoutGuard, JsonStateStore
from gx.config import (
    BaselineReproducibilityConfig,
    ClusterBootstrapConfig,
    ExperimentConfig,
    LearnerEvalModelConfig,
    LearningCriterionConfig,
    RL1LearnerEvalConfig,
    ThresholdComparisonConfig,
)
from gx.ports import Clock, Json, Metrics, ResumableState, Storage, Tracking
from gx.rl1.data import prepare
from gx.rl1.experiment import _bind_guard, _fit_learner, _load_tables
from gx.rl1.features import SameTsTieSummary, summarize_same_ts_ties
from gx.rl1.model import (
    LearnerModel,
    LearnerRegistry,
    WaldIntervalReport,
    compute_wald_intervals,
    default_learner_registry,
    predict_marginalized_probabilities,
)
from gx.run import RunLifecycle, Services

logger = logging.getLogger(__name__)

NEGATIVE_FAILURE_SLOPE_NOTE = (
    "He so am cua bien so lan sai (b_a, rho hoac b_w) phan anh sai lech chon mau / "
    "right censoring trong du lieu quan sat (nhung bai hoac phien kho hon co nhieu lan sai "
    "truoc khi AC/bo cuoc), KHONG co nghia sai lam giam nang luc."
)

B9_EXCEPTION_NOTE = (
    "Ngoai le co chu dich so voi quy tac B9 cua bang xep hang (bootstrap theo ID de, "
    "B = 10000): Stage 2 L4 dung bootstrap ghep cap theo cum user_id tren split val "
    "vi cac quan sat cua cung mot nguoi hoc phu thuoc nhau."
)

NO_CHAPTER_ABLATION_NOTE = (
    "Ablation pfa-chapter bi dung va bo qua theo L2: problems.parquet cua "
    "guidelet/rl1-snapshot-v1 khong co cot nhan chuong (do phu 0%)."
)


class LearnerEvalError(RuntimeError):
    """Domain error for invalid Stage 2 learner evaluation inputs or state."""


class LearnerEvalReproducibilityError(LearnerEvalError):
    """Raised when logistic-baseline deviates from the frozen baseline (e.g. a46442aa)."""


@dataclass(frozen=True)
class EvaluatedModel:
    """Fitted learner, validation probabilities, scalar metrics, and Schur Wald intervals."""

    spec: LearnerEvalModelConfig
    model: LearnerModel
    fit_time_seconds: float
    val_predictions: NDArray[np.float64]
    val_auc: float
    val_log_likelihood: float
    wald: WaldIntervalReport


@dataclass(frozen=True)
class BootstrapComparisonResult:
    """Paired user-cluster bootstrap delta AUC summary."""

    candidate_model: str
    baseline_model: str
    report_only: bool
    delta_auc: float
    delta_log_likelihood: float
    mean_delta: float
    se: float
    ci_lower: float
    ci_upper: float
    ci_level: float
    resamples: int
    seed: int
    deltas: tuple[float, ...]


@dataclass(frozen=True)
class ReproducibilityResult:
    """Baseline reproducibility check against pre-registered reference metrics & coefficients."""

    passed: bool
    expected_run_id: str
    model_label: str
    expected_val_auc: float
    actual_val_auc: float
    val_auc_tolerance: float
    val_auc_diff: float
    expected_coefficients: dict[str, float]
    actual_coefficients: dict[str, float]
    coefficient_tolerance: float
    coeff_diffs: dict[str, float]
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> Json:
        return {
            "passed": self.passed,
            "expected_run_id": self.expected_run_id,
            "model_label": self.model_label,
            "expected_val_auc": self.expected_val_auc,
            "actual_val_auc": self.actual_val_auc,
            "val_auc_tolerance": self.val_auc_tolerance,
            "val_auc_diff": self.val_auc_diff,
            "expected_coefficients": dict(self.expected_coefficients),
            "actual_coefficients": dict(self.actual_coefficients),
            "coefficient_tolerance": self.coefficient_tolerance,
            "coeff_diffs": dict(self.coeff_diffs),
            "failure_reasons": list(self.failure_reasons),
        }


class _ClusterAucIndex:
    """Pre-indexed sparse score buckets per user for fast exact weighted ROC AUC."""

    def __init__(
        self,
        user_index: NDArray[np.intp],
        n_users: int,
        y_true: NDArray[np.float64],
        predictions: NDArray[np.float64],
    ) -> None:
        _, bucket_index = np.unique(predictions, return_inverse=True)
        n_buckets = int(bucket_index.max()) + 1
        pos_mask = y_true == 1.0
        neg_mask = y_true == 0.0
        ones_pos = np.ones(int(np.sum(pos_mask)), dtype=np.float64)
        ones_neg = np.ones(int(np.sum(neg_mask)), dtype=np.float64)
        self._pos_mat = csr_matrix(
            (ones_pos, (user_index[pos_mask], bucket_index[pos_mask])),
            shape=(n_users, n_buckets),
        )
        self._neg_mat = csr_matrix(
            (ones_neg, (user_index[neg_mask], bucket_index[neg_mask])),
            shape=(n_users, n_buckets),
        )

    def auc(self, user_weights: NDArray[np.int64]) -> float:
        weights_f = user_weights.astype(np.float64, copy=False)
        pos_counts = np.asarray(weights_f @ self._pos_mat, dtype=np.float64).ravel()
        neg_counts = np.asarray(weights_f @ self._neg_mat, dtype=np.float64).ravel()
        total_pos = float(pos_counts.sum())
        total_neg = float(neg_counts.sum())
        if total_pos <= 0.0 or total_neg <= 0.0:
            raise LearnerEvalError(
                "Bootstrap cluster sample contains only one target class; AUC is undefined"
            )
        cum_neg_below = np.cumsum(neg_counts) - neg_counts
        concordant = float(np.sum(pos_counts * (cum_neg_below + 0.5 * neg_counts)))
        return concordant / (total_pos * total_neg)


def _checkpoint_signature(eval_cfg: RL1LearnerEvalConfig) -> Json:
    raw = {
        "models": [
            {
                "label": spec.label,
                "learner": spec.learner,
                "fit": spec.fit.model_dump(mode="json"),
            }
            for spec in eval_cfg.models
        ],
        "bootstrap": eval_cfg.primary_comparison.bootstrap.model_dump(mode="json"),
        "candidate_model": eval_cfg.primary_comparison.candidate_model,
        "baseline_model": eval_cfg.primary_comparison.baseline_model,
        "report_models": list(eval_cfg.primary_comparison.report_models),
    }
    normalized = json.loads(json.dumps(raw))
    assert isinstance(normalized, dict)
    return normalized


def _load_or_init_state(state_store: ResumableState, eval_cfg: RL1LearnerEvalConfig) -> Json:
    expected_sig = _checkpoint_signature(eval_cfg)
    existing = state_store.load_state()
    if "signature" in existing:
        if existing["signature"] != expected_sig:
            raise LearnerEvalError(
                "Existing learner_eval_state.json signature does not match current config; "
                "refusing silent state reuse."
            )
        return existing
    baseline_keys = [
        eval_cfg.primary_comparison.baseline_model,
        *eval_cfg.primary_comparison.report_models,
    ]
    return {
        **existing,
        "signature": expected_sig,
        "fitted_models": {},
        "bootstrap": {
            "completed_resamples": 0,
            "deltas": {key: [] for key in baseline_keys},
        },
    }


def _save_and_checkpoint(
    state_store: ResumableState,
    state: Json,
    guard: BlackoutGuard | None,
) -> None:
    state_store.save_state(state)
    if guard is None:
        return
    holder: list[Json] = [state]

    def _save() -> None:
        if holder:
            state_store.save_state(holder[0])

    def _release() -> None:
        holder.clear()

    def _reload() -> None:
        reloaded = state_store.load_state()
        holder.append(reloaded)
        state.clear()
        state.update(reloaded)

    guard.checkpoint(save=_save, release=_release, reload=_reload)


def _evaluate_fitted_model(
    spec: LearnerEvalModelConfig,
    model: LearnerModel,
    fit_time_seconds: float,
    validation: pd.DataFrame,
    learner_registry: LearnerRegistry,
    *,
    ci_level: float,
) -> EvaluatedModel:
    if set(validation.split) != {"val"}:
        raise ValueError("Validation split must contain only 'val' rows")
    if set(validation.user_id.astype(str)) & set(model.train_users):
        raise ValueError("User leakage detected between train and val splits")
    y = validation.ac.to_numpy(dtype=np.float64)
    if len(np.unique(y)) < 2:
        raise LearnerEvalError("Validation split requires both AC and non-AC observations")
    preds = predict_marginalized_probabilities(model, validation, registry=learner_registry)
    val_ll = float(np.mean(y * np.log(preds) + (1.0 - y) * np.log1p(-preds)))
    val_auc = float(roc_auc_score(y, preds))

    strategy = learner_registry.get(spec.learner)
    logistic_diag = model.fit_diagnostics["logistic"]
    raw_names = logistic_diag.get("parameter_names", list(strategy.feature_names))
    coeff_map = {
        str(name): float(val) for name, val in zip(raw_names, model.coefficients, strict=True)
    }
    raw_at_bound = logistic_diag.get("parameter_at_bound", {})
    at_bound_map = {str(k): bool(v) for k, v in raw_at_bound.items()}
    se_raw = logistic_diag.get("wald_se_schur")
    wald = compute_wald_intervals(
        coeff_map,
        strategy.feature_bounds(spec.fit),
        at_bound_map,
        se_raw,
        ci_level=ci_level,
        converged=bool(logistic_diag.get("success", False)),
    )
    return EvaluatedModel(
        spec=spec,
        model=model,
        fit_time_seconds=fit_time_seconds,
        val_predictions=preds,
        val_auc=val_auc,
        val_log_likelihood=val_ll,
        wald=wald,
    )


def check_baseline_reproducibility(
    evaluated: EvaluatedModel,
    rule: BaselineReproducibilityConfig,
) -> ReproducibilityResult:
    """Verify baseline val AUC and global coefficients match the frozen reference run."""
    feature_names = evaluated.model.feature_names
    actual_coeffs = {
        name: float(val)
        for name, val in zip(feature_names, evaluated.model.coefficients, strict=True)
    }
    val_auc_diff = abs(evaluated.val_auc - rule.expected_val_auc)
    failures: list[str] = []
    if val_auc_diff > rule.val_auc_tolerance:
        failures.append(
            f"val_auc {evaluated.val_auc:.8f} differs from expected "
            f"{rule.expected_val_auc:.8f} by {val_auc_diff:.8e} > {rule.val_auc_tolerance:.8e}"
        )
    coeff_diffs: dict[str, float] = {}
    for name, expected in rule.expected_coefficients.items():
        if name not in actual_coeffs:
            failures.append(f"Missing expected coefficient {name!r} in model output")
            continue
        diff = abs(actual_coeffs[name] - expected)
        coeff_diffs[name] = diff
        if diff > rule.coefficient_tolerance:
            failures.append(
                f"coefficient {name}={actual_coeffs[name]:.8f} differs from expected "
                f"{expected:.8f} by {diff:.8e} > {rule.coefficient_tolerance:.8e}"
            )
    return ReproducibilityResult(
        passed=len(failures) == 0,
        expected_run_id=rule.expected_run_id,
        model_label=evaluated.spec.label,
        expected_val_auc=rule.expected_val_auc,
        actual_val_auc=evaluated.val_auc,
        val_auc_tolerance=rule.val_auc_tolerance,
        val_auc_diff=val_auc_diff,
        expected_coefficients=dict(rule.expected_coefficients),
        actual_coefficients=actual_coeffs,
        coefficient_tolerance=rule.coefficient_tolerance,
        coeff_diffs=coeff_diffs,
        failure_reasons=tuple(failures),
    )


def _run_bootstrap_chunk(
    cand_index: _ClusterAucIndex,
    base_indices: dict[str, _ClusterAucIndex],
    deltas_by_base: dict[str, list[float]],
    *,
    seed: int,
    n_users: int,
    start_idx: int,
    end_idx: int,
) -> None:
    """Append cluster-bootstrap delta AUCs for replicates [start_idx, end_idx)."""
    for rep_idx in range(start_idx, end_idx):
        # Derive per-index SeedSequence so chunk size and resume boundaries
        # never alter any replicate's sampled cluster multiset.
        rep_rng = np.random.default_rng(np.random.SeedSequence([seed, rep_idx]))
        user_weights = np.bincount(rep_rng.integers(0, n_users, size=n_users), minlength=n_users)
        cand_auc = cand_index.auc(user_weights)
        for label, base_index in base_indices.items():
            deltas_by_base[label].append(cand_auc - base_index.auc(user_weights))


def _summarize_bootstrap_results(
    candidate: EvaluatedModel,
    baselines: dict[str, EvaluatedModel],
    deltas_by_base: dict[str, list[float]],
    comparison_cfg: ThresholdComparisonConfig,
) -> dict[str, BootstrapComparisonResult]:
    alpha = 1.0 - comparison_cfg.ci_level
    total = comparison_cfg.bootstrap.resamples
    seed = comparison_cfg.bootstrap.seed
    results: dict[str, BootstrapComparisonResult] = {}
    for label, base_item in baselines.items():
        arr = np.asarray(deltas_by_base[label], dtype=np.float64)
        ci_lo, ci_hi = np.quantile(arr, [alpha / 2.0, 1.0 - alpha / 2.0])
        results[label] = BootstrapComparisonResult(
            candidate_model=candidate.spec.label,
            baseline_model=label,
            report_only=base_item.spec.report_only,
            delta_auc=float(candidate.val_auc - base_item.val_auc),
            delta_log_likelihood=float(candidate.val_log_likelihood - base_item.val_log_likelihood),
            mean_delta=float(np.mean(arr)),
            se=float(np.std(arr, ddof=1)),
            ci_lower=float(ci_lo),
            ci_upper=float(ci_hi),
            ci_level=comparison_cfg.ci_level,
            resamples=total,
            seed=seed,
            deltas=tuple(float(v) for v in arr),
        )
    return results


def paired_cluster_bootstrap_auc(
    user_ids: NDArray[np.str_],
    y_true: NDArray[np.float64],
    candidate: EvaluatedModel,
    baselines: dict[str, EvaluatedModel],
    comparison_cfg: ThresholdComparisonConfig,
    *,
    state_store: ResumableState,
    state: Json,
    guard: BlackoutGuard | None = None,
) -> dict[str, BootstrapComparisonResult]:
    """Run paired user-cluster bootstrap AUC comparisons with chunk-level iteration resume."""
    bootstrap_cfg: ClusterBootstrapConfig = comparison_cfg.bootstrap
    _, user_index = np.unique(user_ids, return_inverse=True)
    n_users = int(user_index.max()) + 1
    cand_index = _ClusterAucIndex(user_index, n_users, y_true, candidate.val_predictions)
    base_indices = {
        lbl: _ClusterAucIndex(user_index, n_users, y_true, item.val_predictions)
        for lbl, item in baselines.items()
    }
    completed = int(state["bootstrap"]["completed_resamples"])
    if any(len(state["bootstrap"]["deltas"][lbl]) != completed for lbl in baselines):
        raise LearnerEvalError("Corrupted bootstrap checkpoint: delta list length mismatch")
    total, chunk_size = bootstrap_cfg.resamples, bootstrap_cfg.chunk_size
    while completed < total:
        # Read from state on every chunk so BlackoutGuard reload cannot leave stale dict aliases.
        deltas_by_base = {
            lbl: [float(v) for v in state["bootstrap"]["deltas"][lbl]] for lbl in baselines
        }
        chunk_end = min(completed + chunk_size, total)
        _run_bootstrap_chunk(
            cand_index,
            base_indices,
            deltas_by_base,
            seed=bootstrap_cfg.seed,
            n_users=n_users,
            start_idx=completed,
            end_idx=chunk_end,
        )
        state["bootstrap"] = {"completed_resamples": chunk_end, "deltas": deltas_by_base}
        _save_and_checkpoint(state_store, state, guard)
        completed = int(state["bootstrap"]["completed_resamples"])
        logger.info("Bootstrap progress: %d/%d resamples", completed, total)
    final_deltas = {lbl: [float(v) for v in state["bootstrap"]["deltas"][lbl]] for lbl in baselines}
    return _summarize_bootstrap_results(candidate, baselines, final_deltas, comparison_cfg)


def _evaluate_learning_criterion(
    evaluated: EvaluatedModel,
    criterion: LearningCriterionConfig,
) -> Json:
    feature_names = evaluated.model.feature_names
    coeff_map = {
        name: float(val)
        for name, val in zip(feature_names, evaluated.model.coefficients, strict=True)
    }
    if criterion.parameter not in coeff_map:
        raise LearnerEvalError(
            f"Learning criterion parameter {criterion.parameter!r} missing from "
            f"model {evaluated.spec.label!r} ({feature_names})"
        )
    estimate = coeff_map[criterion.parameter]
    ci_pair: list[float] | None = None
    se_val: float | None = None
    verdict: Literal["đạt", "không đạt", "không xác định"]
    passed = False
    if not evaluated.wald.valid or evaluated.wald.intervals is None or evaluated.wald.se is None:
        verdict = "không xác định"
    else:
        lo, hi = evaluated.wald.intervals[criterion.parameter]
        ci_pair = [lo, hi]
        se_val = float(evaluated.wald.se[criterion.parameter])
        passed = lo > criterion.min_lower_bound
        verdict = "đạt" if passed else "không đạt"

    extra_failure_params: Json = {}
    for pname in ("rho", "b_w"):
        if pname in coeff_map:
            extra_failure_params[pname] = {
                "estimate": coeff_map[pname],
                "se": evaluated.wald.se[pname] if evaluated.wald.se else None,
                "ci": list(evaluated.wald.intervals[pname]) if evaluated.wald.intervals else None,
            }

    return {
        "model": evaluated.spec.label,
        "parameter": criterion.parameter,
        "ci_level": criterion.ci_level,
        "min_lower_bound": criterion.min_lower_bound,
        "estimate": estimate,
        "se": se_val,
        "ci_95": ci_pair,
        "ci_valid": evaluated.wald.valid,
        "invalidation_reason": evaluated.wald.invalidation_reason,
        "verdict": verdict,
        "passed": passed,
        "reported_failure_coefficients": extra_failure_params,
        "failure_slope_note": NEGATIVE_FAILURE_SLOPE_NOTE,
    }


def _serialize_model_entry(item: EvaluatedModel) -> Json:
    diag = item.model.fit_diagnostics["logistic"]
    coeffs = {
        name: float(val)
        for name, val in zip(item.model.feature_names, item.model.coefficients, strict=True)
    }
    ci_95 = (
        {name: [float(lo), float(hi)] for name, (lo, hi) in item.wald.intervals.items()}
        if item.wald.intervals is not None
        else None
    )
    return {
        "learner": item.spec.learner,
        "report_only": item.spec.report_only,
        "feature_names": list(item.model.feature_names),
        "coefficients": coeffs,
        "ability_sd": float(item.model.ability_sd),
        "poisson_coefficients": [float(v) for v in item.model.poisson_coefficients],
        "se": item.wald.se,
        "ci_95": ci_95,
        "ci_valid": item.wald.valid,
        "ci_invalidation_reason": item.wald.invalidation_reason,
        "bounds": diag["bounds"],
        "parameter_at_bound": diag["parameter_at_bound"],
        "active_global_bounds": diag["active_global_bounds"],
        "users_at_bounds_count": int(diag["n_user_intercepts_at_bound"]),
        "user_intercepts_at_bound_ratio": float(diag["user_intercepts_at_bound_ratio"]),
        "converged": bool(diag["success"]),
        "iterations": int(diag["iterations"]),
        "function_evaluations": int(diag["function_evaluations"]),
        "loss": float(diag["loss"]),
        "raw_gradient_inf": float(diag["raw_gradient_inf"]),
        "projected_gradient_inf": float(diag["projected_gradient_inf"]),
        "solver_message": str(diag["message"]),
        "fit_time_seconds": float(item.fit_time_seconds),
        "val_auc": float(item.val_auc),
        "val_log_likelihood": float(item.val_log_likelihood),
    }


def _serialize_comparison(
    item: BootstrapComparisonResult, min_delta_auc: float | None = None
) -> Json:
    payload: Json = {
        "candidate_model": item.candidate_model,
        "baseline_model": item.baseline_model,
        "report_only": item.report_only,
        "delta_auc": item.delta_auc,
        "delta_log_likelihood": item.delta_log_likelihood,
        "bootstrap": {
            "method": "paired_cluster_percentile",
            "cluster_by": "user_id",
            "split": "val",
            "resamples": item.resamples,
            "seed": item.seed,
            "ci_level": item.ci_level,
            "mean_delta": item.mean_delta,
            "se": item.se,
            "ci_lower": item.ci_lower,
            "ci_upper": item.ci_upper,
        },
    }
    if min_delta_auc is not None:
        payload["min_delta_auc"] = min_delta_auc
        payload["passed"] = bool(item.delta_auc >= min_delta_auc and item.ci_lower > 0.0)
    return payload


def _collect_eval_metrics(
    evaluated_models: dict[str, EvaluatedModel],
    train_ties: SameTsTieSummary,
    val_ties: SameTsTieSummary,
    repro: ReproducibilityResult | None,
    primary_comp: BootstrapComparisonResult | None,
    l4_passed: bool | None,
    l5_verdict: Json | None,
) -> Metrics:
    metrics: Metrics = {
        "ties.train_rows_with_same_ts_other_problem": float(
            train_ties.rows_with_same_ts_other_problem
        ),
        "ties.train_share": float(train_ties.share),
        "ties.val_rows_with_same_ts_other_problem": float(val_ties.rows_with_same_ts_other_problem),
        "ties.val_share": float(val_ties.share),
    }
    for label, item in evaluated_models.items():
        metrics[f"{label}.val_auc"] = float(item.val_auc)
        metrics[f"{label}.val_log_likelihood"] = float(item.val_log_likelihood)
        metrics[f"{label}.fit_time_seconds"] = float(item.fit_time_seconds)
        metrics[f"{label}.ability_sd"] = float(item.model.ability_sd)
    if repro is not None:
        metrics["reproducibility.passed"] = 1.0 if repro.passed else 0.0
    if primary_comp is not None and l4_passed is not None:
        metrics["primary.delta_auc"] = float(primary_comp.delta_auc)
        metrics["primary.ci_lower"] = float(primary_comp.ci_lower)
        metrics["primary.ci_upper"] = float(primary_comp.ci_upper)
        metrics["l4.passed"] = 1.0 if l4_passed else 0.0
    if l5_verdict is not None:
        metrics["l5.passed"] = 1.0 if bool(l5_verdict["passed"]) else 0.0
        metrics["l5.ci_valid"] = 1.0 if bool(l5_verdict["ci_valid"]) else 0.0
        metrics["l5.gamma"] = float(l5_verdict["estimate"])
    return metrics


def _write_eval_artifact(
    storage: Storage,
    tracker: Tracking,
    directory: Path,
    payload: Json,
) -> Path:
    artifact = directory / "artifact"
    storage.mkdir(artifact)
    eval_path = artifact / "learner_eval.json"
    storage.write_json(eval_path, payload)
    tracker.artifact(eval_path)
    return artifact


@dataclass(frozen=True)
class _PreparedEvalData:
    train: pd.DataFrame
    validation: pd.DataFrame
    train_ties: SameTsTieSummary
    val_ties: SameTsTieSummary
    source_label: str
    dataset_revision: str | None
    dataset_summary: Json


def _eval_notes() -> Json:
    return {
        "b9_exception": B9_EXCEPTION_NOTE,
        "negative_failure_slopes": NEGATIVE_FAILURE_SLOPE_NOTE,
        "chapter_ablation": NO_CHAPTER_ABLATION_NOTE,
    }


def _prepare_eval_splits(
    config: ExperimentConfig,
    dataset_path: Path | None,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None,
) -> _PreparedEvalData:
    attempts, problems, source_label = _load_tables(config, dataset_path, tables)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    validation = frame[frame.split == "val"].copy()
    train_ties = summarize_same_ts_ties(train)
    val_ties = summarize_same_ts_ties(validation)
    logger.info(
        "Same-ts cross-problem ties: train=%d/%d (%.4f), val=%d/%d (%.4f)",
        train_ties.rows_with_same_ts_other_problem,
        train_ties.total_rows,
        train_ties.share,
        val_ties.rows_with_same_ts_other_problem,
        val_ties.total_rows,
        val_ties.share,
    )
    dataset_revision = (
        config.dataset.revision if config.dataset.source == "hf" else config.dataset.source
    )
    dataset_summary: Json = {
        "train_rows": len(train),
        "train_users": int(train.user_id.nunique()),
        "val_rows": len(validation),
        "val_users": int(validation.user_id.nunique()),
        "same_ts_other_problem_ties": {
            "train": train_ties.to_dict(),
            "val": val_ties.to_dict(),
        },
    }
    return _PreparedEvalData(
        train=train,
        validation=validation,
        train_ties=train_ties,
        val_ties=val_ties,
        source_label=source_label,
        dataset_revision=dataset_revision,
        dataset_summary=dataset_summary,
    )


@dataclass(frozen=True)
class _EvalRuntime:
    directory: Path
    storage: Storage
    tracker: Tracking
    git_sha: str
    clock: Clock
    guard: BlackoutGuard | None
    state_store: ResumableState
    registry: LearnerRegistry


def _base_eval_payload(
    status: str,
    config: ExperimentConfig,
    prepared: _PreparedEvalData,
    evaluated_models: dict[str, EvaluatedModel],
    git_sha: str,
) -> Json:
    return {
        "status": status,
        "git_sha": git_sha,
        "dataset_repo": config.dataset.repo,
        "dataset_revision": prepared.dataset_revision,
        "source": prepared.source_label,
        "resolved_config": config.model_dump(),
        "dataset_summary": prepared.dataset_summary,
        "models": {lbl: _serialize_model_entry(item) for lbl, item in evaluated_models.items()},
        "notes": _eval_notes(),
    }


def _fit_or_restore_model(
    spec: LearnerEvalModelConfig,
    train: pd.DataFrame,
    runtime: _EvalRuntime,
    state: Json,
) -> tuple[LearnerModel, float]:
    fitted_cache: dict[str, Json] = state["fitted_models"]
    if spec.label in fitted_cache:
        cached = fitted_cache[spec.label]
        logger.info("Restored fitted model %r from checkpoint", spec.label)
        return LearnerModel(**cached["model"]), float(cached["fit_time_seconds"])
    if runtime.guard is not None:
        _save_and_checkpoint(runtime.state_store, state, runtime.guard)
    started = runtime.clock.now()
    model = _fit_learner(
        train,
        spec.fit,
        runtime.directory,
        runtime.storage,
        runtime.tracker,
        learner=spec.learner,
        registry=runtime.registry,
    )
    fit_seconds = float((runtime.clock.now() - started).total_seconds())
    # Re-index state["fitted_models"] after guard reload so alias is never stale.
    state["fitted_models"][spec.label] = {"model": model.to_dict(), "fit_time_seconds": fit_seconds}
    _save_and_checkpoint(runtime.state_store, state, runtime.guard)
    return model, fit_seconds


def _enforce_reproducibility(
    evaluated: EvaluatedModel,
    repro_cfg: BaselineReproducibilityConfig,
    config: ExperimentConfig,
    prepared: _PreparedEvalData,
    evaluated_models: dict[str, EvaluatedModel],
    runtime: _EvalRuntime,
) -> ReproducibilityResult:
    repro_result = check_baseline_reproducibility(evaluated, repro_cfg)
    if repro_result.passed:
        return repro_result
    failed_payload = _base_eval_payload(
        "FAILED", config, prepared, evaluated_models, runtime.git_sha
    )
    failed_payload["reproducibility_check"] = repro_result.to_dict()
    _write_eval_artifact(runtime.storage, runtime.tracker, runtime.directory, failed_payload)
    raise LearnerEvalReproducibilityError(
        "Baseline reproducibility check failed for "
        f"{repro_cfg.model!r}: {'; '.join(repro_result.failure_reasons)}"
    )


def _fit_and_evaluate_models(
    eval_cfg: RL1LearnerEvalConfig,
    config: ExperimentConfig,
    prepared: _PreparedEvalData,
    runtime: _EvalRuntime,
    state: Json,
) -> tuple[dict[str, EvaluatedModel], ReproducibilityResult | None]:
    evaluated_models: dict[str, EvaluatedModel] = {}
    repro_result: ReproducibilityResult | None = None
    repro_cfg = eval_cfg.reproducibility
    criterion_cfg = eval_cfg.learning_criterion
    for spec in eval_cfg.models:
        model, fit_seconds = _fit_or_restore_model(spec, prepared.train, runtime, state)
        ci_level = (
            criterion_cfg.ci_level
            if spec.label == criterion_cfg.model
            else eval_cfg.primary_comparison.ci_level
        )
        evaluated = _evaluate_fitted_model(
            spec, model, fit_seconds, prepared.validation, runtime.registry, ci_level=ci_level
        )
        evaluated_models[spec.label] = evaluated
        logger.info(
            "Model %s: val_auc=%.6f val_ll=%.6f fit_s=%.2f",
            spec.label,
            evaluated.val_auc,
            evaluated.val_log_likelihood,
            evaluated.fit_time_seconds,
        )
        if repro_cfg is not None and spec.label == repro_cfg.model:
            repro_result = _enforce_reproducibility(
                evaluated, repro_cfg, config, prepared, evaluated_models, runtime
            )
    return evaluated_models, repro_result


def _run_eval_bootstrap(
    validation: pd.DataFrame,
    evaluated_models: dict[str, EvaluatedModel],
    pc: ThresholdComparisonConfig,
    runtime: _EvalRuntime,
    state: Json,
) -> dict[str, BootstrapComparisonResult]:
    candidate_eval = evaluated_models[pc.candidate_model]
    baseline_map = {
        pc.baseline_model: evaluated_models[pc.baseline_model],
        **{lbl: evaluated_models[lbl] for lbl in pc.report_models},
    }
    val_y = validation.ac.to_numpy(dtype=np.float64)
    val_users = np.asarray(validation.user_id.astype(str), dtype=np.str_)
    return paired_cluster_bootstrap_auc(
        val_users,
        val_y,
        candidate_eval,
        baseline_map,
        pc,
        state_store=runtime.state_store,
        state=state,
        guard=runtime.guard,
    )


def _build_eval_verdicts_and_payload(
    config: ExperimentConfig,
    eval_cfg: RL1LearnerEvalConfig,
    prepared: _PreparedEvalData,
    evaluated_models: dict[str, EvaluatedModel],
    bootstrap_results: dict[str, BootstrapComparisonResult],
    repro_result: ReproducibilityResult | None,
    git_sha: str,
) -> tuple[bool, Json, Json]:
    pc = eval_cfg.primary_comparison
    criterion_cfg = eval_cfg.learning_criterion
    primary_boot = bootstrap_results[pc.baseline_model]
    l4_passed = bool(primary_boot.delta_auc >= pc.min_delta_auc and primary_boot.ci_lower > 0.0)
    l5_verdict = _evaluate_learning_criterion(evaluated_models[criterion_cfg.model], criterion_cfg)
    payload = _base_eval_payload("FINISHED", config, prepared, evaluated_models, git_sha)
    payload["comparisons"] = {
        "primary": _serialize_comparison(primary_boot, min_delta_auc=pc.min_delta_auc),
        "report_only": [
            _serialize_comparison(bootstrap_results[lbl]) for lbl in pc.report_models
        ],
    }
    payload["verdicts"] = {
        "L4": {
            "passed": l4_passed,
            "delta_auc": primary_boot.delta_auc,
            "min_delta_auc": pc.min_delta_auc,
            "ci_lower": primary_boot.ci_lower,
            "ci_upper": primary_boot.ci_upper,
            "exception_note": B9_EXCEPTION_NOTE,
        },
        "L5": l5_verdict,
    }
    payload["reproducibility_check"] = repro_result.to_dict() if repro_result is not None else None
    return l4_passed, l5_verdict, payload


def run_learner_eval_experiment(
    config: ExperimentConfig,
    dataset_path: Path | None,
    directory: Path,
    tracker: Tracking,
    storage: Storage,
    git_sha: str,
    *,
    clock: Clock,
    guard: BlackoutGuard | None = None,
    state_store: ResumableState | None = None,
    learner_registry: LearnerRegistry | None = None,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[Metrics, Path]:
    """Run Stage 2 PFA vs logistic evaluation on train/val splits and write learner_eval.json."""
    assert config.rl1 is not None and config.rl1.learner_eval is not None
    eval_cfg = config.rl1.learner_eval
    runtime = _EvalRuntime(
        directory=directory,
        storage=storage,
        tracker=tracker,
        git_sha=git_sha,
        clock=clock,
        guard=guard,
        state_store=state_store or JsonStateStore(directory / "learner_eval_state.json"),
        registry=learner_registry or default_learner_registry(),
    )
    prepared = _prepare_eval_splits(config, dataset_path, tables)
    state = _load_or_init_state(runtime.state_store, eval_cfg)
    evaluated_models, repro_result = _fit_and_evaluate_models(
        eval_cfg, config, prepared, runtime, state
    )
    pc = eval_cfg.primary_comparison
    bootstrap_results = _run_eval_bootstrap(
        prepared.validation, evaluated_models, pc, runtime, state
    )
    l4_passed, l5_verdict, payload = _build_eval_verdicts_and_payload(
        config, eval_cfg, prepared, evaluated_models, bootstrap_results, repro_result, git_sha
    )
    artifact = _write_eval_artifact(storage, tracker, directory, payload)
    metrics = _collect_eval_metrics(
        evaluated_models,
        prepared.train_ties,
        prepared.val_ties,
        repro_result,
        bootstrap_results[pc.baseline_model],
        l4_passed,
        l5_verdict,
    )
    return metrics, artifact


class RL1LearnerEvalRun(RunLifecycle):
    """RunLifecycle executor for kind='rl1-learner-eval'."""

    def __init__(
        self,
        services: Services,
        guard: BlackoutGuard | None = None,
        learner_registry: LearnerRegistry | None = None,
    ) -> None:
        super().__init__(services)
        self.guard = guard
        self.learner_registry = learner_registry

    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        assert config.rl1 is not None
        self.services.store.tag(tracker.run_id, "run_kind", config.kind)
        _bind_guard(self.guard, self.services.store, tracker.run_id)
        git_sha = str(self.services.runtime.git_state(self.services.root)["commit"])
        return run_learner_eval_experiment(
            config,
            dataset,
            directory,
            tracker,
            self.services.storage,
            git_sha,
            clock=self.services.clock,
            guard=self.guard,
            learner_registry=self.learner_registry,
        )
