"""Tests for parameterized LearnerFitConfig bounds and rl1-diagnostic prior_failures flow."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy.optimize import OptimizeResult
from scipy.special import expit

from gx.blackout import BlackoutGuard
from gx.config import ExperimentConfig, LearnerFitConfig, RL1DiagnosticConfig, load_config
from gx.framework.leaderboard import ELIGIBLE_RUN_KINDS, build_leaderboard
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.rl1.data import prepare, synthetic
from gx.rl1.diagnostics import (
    ModelDiagnosticDetails,
    ParameterBoundsSummary,
    WaldInferenceResult,
    build_wald_inference,
    collect_diagnostic_metrics,
    interpret_diagnostic,
    run_prior_failures_diagnostic,
)
from gx.rl1.experiment import run_diagnostic_experiment
from gx.rl1.model import LearnerModel, _build_logistic_diagnostics, fit, schur_wald_covariance
from gx.run import default_executor_registry
from gx.tracking import Tracker
from tests.fakes import FakeClock, FakeSleeper, FakeStorage, FakeStore, services

HCM = ZoneInfo("Asia/Ho_Chi_Minh")


@pytest.fixture(scope="module")
def train_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    attempts, problems = synthetic(seed=42, users=90, problems_count=12)
    frame = prepare(attempts, problems)
    return attempts, frame[frame.split == "train"].copy()


def test_learner_fit_config_defaults_and_regression(
    train_fixture: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, train = train_fixture
    cfg = LearnerFitConfig()
    assert cfg.intercept_bounds == (-8.0, 8.0)
    assert cfg.b_d_bounds == (-5.0, 0.0)
    assert cfg.b_a_bounds == (0.0, 2.0)
    assert cfg.ability_bounds == (-5.0, 5.0)
    assert cfg.ftol == 1e-10

    explicit_default = LearnerFitConfig(
        logistic_max_iterations=500,
        ftol=1e-10,
        intercept_bounds=(-8.0, 8.0),
        b_d_bounds=(-5.0, 0.0),
        b_a_bounds=(0.0, 2.0),
        ability_bounds=(-5.0, 5.0),
    )
    m_implicit = fit(train)
    m_explicit = fit(train, explicit_default)
    assert m_implicit.coefficients == pytest.approx(m_explicit.coefficients)
    assert m_implicit.ability_sd == pytest.approx(m_explicit.ability_sd)
    assert m_implicit.poisson_coefficients == pytest.approx(m_explicit.poisson_coefficients)
    assert m_implicit.fit_diagnostics["logistic"]["bounds"] == {
        "intercept": [-8.0, 8.0],
        "b_d": [-5.0, 0.0],
        "b_a": [0.0, 2.0],
        "ability": [-5.0, 5.0],
    }


def test_checked_in_diagnostic_yaml_config() -> None:
    cfg = load_config("configs/rl1/diagnose-prior-failures.yaml")
    assert cfg.module == "rl1"
    assert cfg.kind == "rl1-diagnostic"
    assert cfg.seed == 42
    assert cfg.dataset.source == "hf"
    assert cfg.dataset.repo == "guidelet/rl1-snapshot-v1"
    assert cfg.dataset.revision == "1d0ac361ed52887ed863234c00b390dc7a4dcd13"
    assert cfg.rl1 is not None
    assert cfg.rl1.attempts_file == "events"
    assert cfg.rl1.problems_file == "problems.parquet"
    assert cfg.rl1.learner_fit.logistic_max_iterations == 2000
    assert cfg.rl1.learner_fit.ftol == 1e-10
    assert cfg.rl1.learner_fit.b_a_bounds == (0.0, 2.0)
    assert cfg.rl1.diagnostic.relaxed_b_a_bounds == (-2.0, 2.0)


@pytest.mark.parametrize(
    "bad_bounds",
    [
        (1.0, 1.0),
        (2.0, -2.0),
        (float("-inf"), 2.0),
        (-2.0, float("inf")),
        (float("nan"), 2.0),
        (False, True),
        (0.0,),
        (0.0, 1.0, 2.0),
    ],
)
def test_invalid_bounds_raise_validation_error(bad_bounds: tuple[object, ...]) -> None:
    for field_name in ("intercept_bounds", "b_d_bounds", "b_a_bounds", "ability_bounds"):
        with pytest.raises(ValidationError):
            LearnerFitConfig.model_validate({field_name: bad_bounds})
    with pytest.raises(ValidationError):
        RL1DiagnosticConfig.model_validate({"relaxed_b_a_bounds": bad_bounds})


@pytest.mark.parametrize("bad_ftol", [0.0, -1e-5, float("nan"), float("inf"), True])
def test_invalid_ftol_raises_validation_error(bad_ftol: object) -> None:
    with pytest.raises(ValidationError):
        LearnerFitConfig.model_validate({"ftol": bad_ftol})


@pytest.mark.parametrize(
    "override",
    [
        {"module": "codegen"},
        {"module": "hint"},
        {"rl1": None},
        {"dataset": {"source": "local", "path": "x", "manifest": "m"}},
    ],
)
def test_rl1_diagnostic_config_rejects_invalid_module_or_source(override: dict[str, object]) -> None:
    base: dict[str, object] = {
        "module": "rl1",
        "name": "diag-check",
        "kind": "rl1-diagnostic",
        "dataset": {"source": "synthetic"},
        "rl1": {"attempts_file": "events", "problems_file": "problems.parquet"},
    }
    base.update(override)
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(base)


def test_schur_wald_matches_full_hessian_inverse(
    train_fixture: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, train = train_fixture
    model = fit(train, LearnerFitConfig(logistic_max_iterations=1000))
    x = model.features(train)
    user_to_idx = {u: idx for idx, u in enumerate(model.train_users)}
    user_index: NDArray[np.intp] = np.asarray(
        train.user_id.astype(str).map(user_to_idx), dtype=np.intp
    )
    # Test Schur identity with deterministic weights vector using model global + dummy u
    rng = np.random.default_rng(7)
    u_weights = rng.normal(0.0, 0.5, size=len(model.train_users))
    weights = np.concatenate([np.array(model.coefficients, dtype=np.float64), u_weights])

    cov_schur, se_schur = schur_wald_covariance(x, user_index, weights, len(model.train_users))

    logits = x @ weights[:3] + weights[3:][user_index]
    p = expit(logits)
    w = p * (1.0 - p)
    n_u = len(model.train_users)
    u_design = np.eye(n_u, dtype=np.float64)[user_index]
    full_x = np.hstack([x, u_design])
    reg_diag = np.concatenate([np.full(3, 0.01), np.full(n_u, 1.0)])
    h_full = (full_x * w[:, None]).T @ full_x + np.diag(reg_diag)
    cov_full_beta = np.linalg.inv(h_full)[:3, :3]

    np.testing.assert_allclose(cov_schur, cov_full_beta, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(se_schur, np.sqrt(np.diag(cov_full_beta)), atol=1e-10, rtol=1e-10)


def test_schur_wald_excludes_pinned_users_and_matches_reduced_hessian(
    train_fixture: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, train = train_fixture
    settings = LearnerFitConfig(logistic_max_iterations=500, ability_bounds=(-1.0, 1.0))
    model = fit(train, settings)
    x = model.features(train)
    user_to_idx = {u: idx for idx, u in enumerate(model.train_users)}
    user_index: NDArray[np.intp] = np.asarray(
        train.user_id.astype(str).map(user_to_idx), dtype=np.intp
    )
    n_u = len(model.train_users)
    rng = np.random.default_rng(11)
    u_weights = rng.normal(0.0, 0.3, size=n_u)
    u_weights[0] = -1.0
    u_weights[1] = 1.0
    weights = np.concatenate([np.array(model.coefficients, dtype=np.float64), u_weights])
    pinned_users: NDArray[np.bool_] = np.zeros(n_u, dtype=bool)
    pinned_users[:2] = True

    cov_schur, se_schur = schur_wald_covariance(
        x, user_index, weights, n_u, pinned_users=pinned_users
    )

    logits = x @ weights[:3] + weights[3:][user_index]
    p = expit(logits)
    w = p * (1.0 - p)
    u_design = np.eye(n_u, dtype=np.float64)[user_index]
    full_x = np.hstack([x, u_design])
    reg_diag = np.concatenate([np.full(3, 0.01), np.full(n_u, 1.0)])
    h_full = (full_x * w[:, None]).T @ full_x + np.diag(reg_diag)
    keep_cols = np.concatenate([np.array([True, True, True]), ~pinned_users])
    h_reduced = h_full[np.ix_(keep_cols, keep_cols)]
    cov_reduced_beta = np.linalg.inv(h_reduced)[:3, :3]
    se_reduced_beta = np.sqrt(np.diag(cov_reduced_beta))

    np.testing.assert_allclose(cov_schur, cov_reduced_beta, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(se_schur, se_reduced_beta, atol=1e-10, rtol=1e-10)

    # All-users-pinned degenerate case should equal H_bb^{-1}.
    cov_all_pinned, _ = schur_wald_covariance(
        x, user_index, weights, n_u, pinned_users=np.ones(n_u, dtype=bool)
    )
    np.testing.assert_allclose(cov_all_pinned, np.linalg.inv(h_full[:3, :3]), atol=1e-10)

    # Verify _build_logistic_diagnostics wires pinned users through to schur_wald_covariance.
    bounds = (
        [settings.intercept_bounds, settings.b_d_bounds, settings.b_a_bounds]
        + [settings.ability_bounds] * n_u
    )
    fake_result = OptimizeResult(
        x=weights,
        jac=np.zeros_like(weights),
        fun=1.0,
        nit=10,
        nfev=12,
        success=True,
        message="ok",
    )
    diag = _build_logistic_diagnostics(fake_result, settings, bounds, x, user_index, n_u)
    assert diag["n_users"] == n_u
    assert diag["n_user_intercepts_at_bound"] == 2
    assert diag["user_intercepts_at_bound_ratio"] == pytest.approx(2.0 / n_u)
    assert diag["intercept_at_bound"] is False
    assert diag["b_d_at_bound"] is False
    assert diag["b_a_at_bound"] is False
    np.testing.assert_allclose(diag["wald_se_schur"], se_reduced_beta, atol=1e-10, rtol=1e-10)


def test_diagnostic_happy_path_synthetic_interior_ba(
    train_fixture: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, train = train_fixture
    clock = FakeClock()
    report = run_prior_failures_diagnostic(
        train,
        LearnerFitConfig(logistic_max_iterations=1000, ftol=1e-10),
        relaxed_b_a_bounds=(-2.0, 2.0),
        clock=clock,
    )
    assert [b.bin for b in report.prior_failure_bins] == ["0", "1", "2", "3-4", "5-9", ">=10"]
    assert sum(b.n_rows for b in report.prior_failure_bins) == len(train)
    for b in report.prior_failure_bins:
        if b.n_rows > 0:
            lo, hi = b.wilson_ci_95
            assert 0.0 <= lo <= b.ac_rate <= hi <= 1.0

    assert report.bounded_model.diagnostics.bounds.b_a == (0.0, 2.0)
    assert report.relaxed_model.diagnostics.bounds.b_a == (-2.0, 2.0)
    assert report.relaxed_model.diagnostics.success is True
    assert report.relaxed_model.diagnostics.projected_gradient_inf < 1e-2
    assert report.relaxed_model.diagnostics.b_a_at_bound is False

    wald = report.relaxed_model.wald_inference
    assert wald.valid is True
    assert wald.invalidation_reason is None
    assert wald.se is not None
    assert wald.b_a_wald_ci_95 is not None
    ci_lo, ci_hi = wald.b_a_wald_ci_95
    assert ci_lo < report.relaxed_model.coefficients.log1p_prior_failures < ci_hi

    metrics = collect_diagnostic_metrics(report)
    assert metrics["wald_valid"] == 1.0
    assert "relaxed_b_a_se" in metrics
    assert metrics["relaxed_b_a_ci_low"] == ci_lo
    assert metrics["relaxed_b_a_ci_high"] == ci_hi


def test_diagnostic_timing_uses_injected_clock(
    train_fixture: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, train = train_fixture
    clock = FakeClock()
    base_model = fit(train, LearnerFitConfig(logistic_max_iterations=200))
    durations = iter([12.5, 7.25])

    def _fake_fit(_frame: pd.DataFrame, _settings: LearnerFitConfig) -> LearnerModel:
        clock.set(clock.now() + timedelta(seconds=next(durations)))
        return base_model

    report = run_prior_failures_diagnostic(
        train,
        LearnerFitConfig(logistic_max_iterations=200),
        clock=clock,
        fit_fn=_fake_fit,
    )
    assert report.bounded_model.fit_time_seconds == pytest.approx(12.5)
    assert report.relaxed_model.fit_time_seconds == pytest.approx(7.25)


def test_diagnostic_ba_at_bound_suppresses_ci(
    train_fixture: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, train = train_fixture
    # Synthetic data has positive b_a (~0.35), so clamping relaxed upper bound to 0.05 forces boundary contact.
    report = run_prior_failures_diagnostic(
        train,
        LearnerFitConfig(logistic_max_iterations=1000),
        relaxed_b_a_bounds=(-2.0, 0.05),
        clock=FakeClock(),
    )
    assert report.relaxed_model.diagnostics.b_a_at_bound is True
    assert report.relaxed_model.wald_inference.valid is False
    assert report.relaxed_model.wald_inference.b_a_wald_ci_95 is None
    assert report.relaxed_model.wald_inference.se is None
    assert report.relaxed_model.wald_inference.invalidation_reason is not None
    assert "interior" in report.relaxed_model.wald_inference.invalidation_reason.lower()
    assert report.interpretation.outcome == "indeterminate_at_bound"

    metrics = collect_diagnostic_metrics(report)
    assert metrics["wald_valid"] == 0.0
    assert metrics["relaxed_b_a_at_bound"] == 1.0
    assert "relaxed_b_a_se" not in metrics
    assert "relaxed_b_a_ci_low" not in metrics


def test_diagnostic_bd_at_bound_suppresses_ci(
    train_fixture: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, train = train_fixture
    # Synthetic difficulty slope is negative (~-0.6); tightening b_d_bounds to (-0.01, 0.0) pins b_d.
    report = run_prior_failures_diagnostic(
        train,
        LearnerFitConfig(logistic_max_iterations=1000, b_d_bounds=(-0.01, 0.0)),
        relaxed_b_a_bounds=(-2.0, 2.0),
        clock=FakeClock(),
    )
    assert report.relaxed_model.diagnostics.b_d_at_bound is True
    assert report.relaxed_model.diagnostics.b_a_at_bound is False
    assert report.relaxed_model.wald_inference.valid is False
    assert report.relaxed_model.wald_inference.b_a_wald_ci_95 is None
    assert report.relaxed_model.wald_inference.se is None
    reason = report.relaxed_model.wald_inference.invalidation_reason
    assert reason is not None and "b_d" in reason
    assert report.interpretation.outcome == "indeterminate_at_bound"

    metrics = collect_diagnostic_metrics(report)
    assert metrics["wald_valid"] == 0.0
    assert metrics["relaxed_b_d_at_bound"] == 1.0
    assert "relaxed_b_a_se" not in metrics


def test_diagnostic_pinned_users_report_ratio_and_valid_wald(
    train_fixture: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, train = train_fixture
    report = run_prior_failures_diagnostic(
        train,
        LearnerFitConfig(logistic_max_iterations=1000, ability_bounds=(-0.05, 0.05)),
        relaxed_b_a_bounds=(-2.0, 2.0),
        clock=FakeClock(),
    )
    details = report.relaxed_model.diagnostics
    assert details.n_users == train.user_id.nunique()
    assert details.n_user_intercepts_at_bound > 0
    assert details.user_intercepts_at_bound_ratio == pytest.approx(
        details.n_user_intercepts_at_bound / details.n_users
    )
    assert not (details.intercept_at_bound or details.b_d_at_bound or details.b_a_at_bound)
    assert report.relaxed_model.wald_inference.valid is True
    metrics = collect_diagnostic_metrics(report)
    assert metrics["relaxed_user_intercepts_at_bound_ratio"] == pytest.approx(
        details.user_intercepts_at_bound_ratio
    )


def _diag_details(
    *,
    intercept_at_bound: bool = False,
    b_d_at_bound: bool = False,
    b_a_at_bound: bool = False,
) -> ModelDiagnosticDetails:
    return ModelDiagnosticDetails(
        success=True,
        message="ok",
        iterations=10,
        function_evaluations=12,
        loss=1.0,
        raw_gradient_inf=1e-6,
        projected_gradient_inf=1e-6,
        max_iterations=1000,
        ftol=1e-10,
        bounds=ParameterBoundsSummary(
            intercept=(-8.0, 8.0),
            b_d=(-5.0, 0.0),
            b_a=(-2.0, 2.0),
            ability=(-5.0, 5.0),
        ),
        intercept_at_bound=intercept_at_bound,
        b_d_at_bound=b_d_at_bound,
        b_a_at_bound=b_a_at_bound,
        n_users=10,
        n_user_intercepts_at_bound=0,
        user_intercepts_at_bound_ratio=0.0,
    )


def test_interpretation_rules_exhaustive() -> None:
    interior = _diag_details()
    w_neg = build_wald_inference(-0.4, interior, (0.05, 0.05, 0.1))
    assert w_neg.b_a_wald_ci_95 is not None and w_neg.b_a_wald_ci_95[1] < 0
    assert interpret_diagnostic(-0.4, w_neg).outcome == "negative_bound_constrained"

    w_zero = build_wald_inference(-0.1, interior, (0.05, 0.05, 0.2))
    assert w_zero.b_a_wald_ci_95 is not None
    assert w_zero.b_a_wald_ci_95[0] <= 0.0 <= w_zero.b_a_wald_ci_95[1]
    assert interpret_diagnostic(-0.1, w_zero).outcome == "inconclusive_zero_in_ci"

    w_pos = build_wald_inference(0.4, interior, (0.05, 0.05, 0.1))
    assert interpret_diagnostic(0.4, w_pos).outcome == "contradicts_baseline_stop"

    w_intercept = build_wald_inference(-0.4, _diag_details(intercept_at_bound=True), (0.05, 0.05, 0.1))
    assert w_intercept.valid is False
    assert w_intercept.b_a_wald_ci_95 is None
    assert w_intercept.se is None
    assert w_intercept.invalidation_reason is not None and "intercept" in w_intercept.invalidation_reason

    w_bound = WaldInferenceResult(
        valid=False, invalidation_reason="at bound", method="schur", se=None, b_a_wald_ci_95=None
    )
    assert interpret_diagnostic(-2.0, w_bound).outcome == "indeterminate_at_bound"


def test_rl1_diagnostic_executor_end_to_end_and_leaderboard_exclusion(tmp_path: Path) -> None:
    attempts, problems = synthetic(seed=42, users=90, problems_count=12)
    staged = tmp_path / "staged_hf"
    (staged / "events").mkdir(parents=True)
    attempts.to_parquet(staged / "events" / "part-000.parquet", index=False)
    problems.to_parquet(staged / "problems.parquet", index=False)

    cfg_path = tmp_path / "diag.yaml"
    rev = "a" * 40
    cfg_path.write_text(
        json.dumps(
            {
                "module": "rl1",
                "name": "diag-e2e",
                "kind": "rl1-diagnostic",
                "seed": 42,
                "dataset": {"source": "hf", "repo": "guidelet/rl1-snapshot-v1", "revision": rev},
                "hub": {"publish": False},
                "tracking": {"publish": False},
                "rl1": {
                    "attempts_file": "events",
                    "problems_file": "problems.parquet",
                    "learner_fit": {"logistic_max_iterations": 1000, "ftol": 1e-10},
                    "diagnostic": {"relaxed_b_a_bounds": [-2.0, 2.0]},
                },
            }
        ),
        encoding="utf-8",
    )

    deps, store, hub = services(tmp_path)
    hub.snapshot_path = staged
    cfg = load_config(cfg_path)
    executor = default_executor_registry().create(cfg, deps)
    run_dir, metrics = executor.run(cfg_path)

    diag_file = run_dir / "artifact" / "diagnostics.json"
    assert diag_file.exists()
    payload = json.loads(diag_file.read_text(encoding="utf-8"))
    assert payload["git_sha"] == "a" * 40
    assert payload["dataset_revision"] == rev
    assert len(payload["prior_failure_bins"]) == 6
    assert payload["bounded_model"]["diagnostics"]["bounds"]["b_a"] == [0.0, 2.0]
    assert payload["bounded_model"]["diagnostics"]["n_users"] > 0
    assert "user_intercepts_at_bound_ratio" in payload["bounded_model"]["diagnostics"]
    assert payload["relaxed_model"]["diagnostics"]["bounds"]["b_a"] == [-2.0, 2.0]
    assert payload["relaxed_model"]["diagnostics"]["intercept_at_bound"] is False
    assert payload["relaxed_model"]["diagnostics"]["b_d_at_bound"] is False
    assert payload["relaxed_model"]["wald_inference"]["valid"] is True
    assert diag_file in store.artifacts

    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0].status == "FINISHED"
    assert runs[0].tags["run_kind"] == "rl1-diagnostic"
    assert "relaxed_b_a" in runs[0].metrics and metrics["wald_valid"] == 1.0

    # Ensure leaderboard contract remains unchanged and excludes rl1-diagnostic runs.
    assert ELIGIBLE_RUN_KINDS == frozenset({"baseline", "finetune"})
    groups = build_leaderboard(store, module="rl1", primary_metric="relaxed_b_a")
    assert groups == []


def test_rl1_diagnostic_missing_difficulty_raises(tmp_path: Path) -> None:
    attempts, problems = synthetic(seed=42, users=30, problems_count=6)
    problems_no_diff = problems.drop(columns=["difficulty"])
    cfg = ExperimentConfig.model_validate(
        {
            "module": "rl1",
            "name": "missing-diff",
            "kind": "rl1-diagnostic",
            "dataset": {"source": "synthetic"},
            "rl1": {"attempts_file": "events", "problems_file": "problems.parquet"},
        }
    )
    store = FakeStore()
    tracker = Tracker("rl1", store)
    with pytest.raises(ValueError, match="difficulty"):
        run_diagnostic_experiment(
            cfg,
            None,
            tmp_path,
            tracker,
            FakeStorage(),
            git_sha="b" * 40,
            clock=FakeClock(),
            tables=(attempts, problems_no_diff),
        )


def test_rl1_diagnostic_blackout_guard_checkpoints_between_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts, problems = synthetic(seed=42, users=60, problems_count=8)
    cfg = ExperimentConfig.model_validate(
        {
            "module": "rl1",
            "name": "diag-blackout",
            "kind": "rl1-diagnostic",
            "dataset": {"source": "synthetic"},
            "rl1": {"learner_fit": {"logistic_max_iterations": 1000}},
        }
    )
    reg = load_host_registry(Path("configs/hosts.yaml"))
    a6000 = reg.get("a6000")
    policy = BlackoutPolicy(reg)
    # Start at 05:20 HCM (outside 30-min margin); fit 1 advances clock into 05:40 margin before fit 2.
    clock = FakeClock(datetime(2026, 11, 11, 5, 20, 0, tzinfo=HCM))
    sleeper = FakeSleeper(clock)
    store = FakeStore()
    tracker = Tracker("rl1", store)
    guard = BlackoutGuard(a6000, policy, clock, sleeper, tracking=store, run_id=tracker.run_id)

    orig_fit = fit

    def _advancing_fit(frame: pd.DataFrame, settings: LearnerFitConfig | None = None) -> LearnerModel:
        model = orig_fit(frame, settings)
        if clock.now().astimezone(HCM).hour < 12:
            clock.set(clock.now() + timedelta(minutes=20))
        else:
            clock.set(clock.now() + timedelta(minutes=5))
        return model

    monkeypatch.setattr("gx.rl1.experiment.fit", _advancing_fit)

    metrics, artifact = run_diagnostic_experiment(
        cfg,
        None,
        tmp_path,
        tracker,
        FakeStorage(),
        git_sha="c" * 40,
        clock=clock,
        guard=guard,
        tables=(attempts, problems),
    )
    diag_payload = json.loads((artifact / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag_payload["bounded_model"]["fit_time_seconds"] == pytest.approx(1200.0)
    assert diag_payload["relaxed_model"]["fit_time_seconds"] == pytest.approx(300.0)
    state_file = tmp_path / "bounded_fit_state.json"
    assert state_file.exists()
    state_payload = json.loads(state_file.read_text(encoding="utf-8"))
    assert "bounded_model" in state_payload
    assert state_payload["bounded_seconds"] == pytest.approx(1200.0)
    assert sleeper.calls  # paused until 12:00 at between-fits checkpoint
    assert clock.now().astimezone(HCM).hour == 12
    assert store.get(tracker.run_id).tags["pause_state"] == "resumed"
    assert metrics["wald_valid"] == 1.0
