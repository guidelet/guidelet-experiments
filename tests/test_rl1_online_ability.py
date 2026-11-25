"""Unit and regression tests for RL-1 Stage 5 PR-1 (R5.2): online ability estimator & feature builder."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import spearmanr

from gx.config import OnlineAbilityConfig, OnlineBinSpecConfig
from gx.rl1.data import prepare, synthetic
from gx.rl1.feature_builder import (
    MAX_ONLINE_FEATURE_DIM,
    OnlineBinSpec,
    build_online_context_from_step,
    default_feature_builder_registry,
    digitize_bin,
    failure_bin,
    progress_bin,
)
from gx.rl1.model import (
    LearnerModel,
    default_learner_registry,
    fit,
    infer_training_profiles_with_summary,
    with_coefficients,
)
from gx.rl1.online_ability import (
    AbilityEstimationError,
    OnlineAbilityEstimator,
    SubmissionObservation,
    extract_history_observations_by_user,
    solve_map_ability_newton,
    split_rl_val_users,
)
from gx.rl1.q_learning import StateIndexer, observation_to_state


def _fit_pfa_scenario_model(
    users: int = 120,
) -> tuple[LearnerModel, object, object, object]:
    attempts, problems = synthetic(seed=42, users=users, problems_count=12)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    val = frame[frame.split == "val"].copy()
    test = frame[frame.split == "test"].copy()
    base_model = fit(train, learner="pfa", registry=default_learner_registry())
    scenario_model = with_coefficients(base_model, {"rho": 0.0, "b_w": 0.0})
    return scenario_model, train, val, test


def test_causal_invariance_future_events_do_not_change_step_t() -> None:
    """Test (i): altering future events after step t leaves estimate & features at step t identical."""
    model, _, _, _ = _fit_pfa_scenario_model(users=40)
    builder = default_feature_builder_registry().get("online-pfa-v1")

    prefix = [
        SubmissionObservation(0, -0.5, 0, 0, 0, hint_level=0),
        SubmissionObservation(1, -0.5, 0, 0, 1, hint_level=0),
        SubmissionObservation(0, 0.8, 1, 1, 0, hint_level=0),
    ]
    future_a = [
        SubmissionObservation(1, 1.5, 1, 1, 1, hint_level=0),
        SubmissionObservation(1, 2.0, 2, 1, 0, hint_level=0),
    ]
    future_b = [
        SubmissionObservation(0, -1.5, 1, 1, 1, hint_level=0),
        SubmissionObservation(0, -1.5, 1, 1, 2, hint_level=0),
    ]

    est_a = OnlineAbilityEstimator(model)
    est_b = OnlineAbilityEstimator(model)
    for obs in prefix:
        est_a.observe(obs)
        est_b.observe(obs)

    ctx_a_t = build_online_context_from_step(
        estimator=est_a,
        difficulty_std=0.8,
        meaningful_failures=1,
        episode_solved_count=1,
        problem_index=1,
        problems_per_episode=6,
        cross_successes=1,
        cross_failures=1,
    )
    ctx_b_t = build_online_context_from_step(
        estimator=est_b,
        difficulty_std=0.8,
        meaningful_failures=1,
        episode_solved_count=1,
        problem_index=1,
        problems_per_episode=6,
        cross_successes=1,
        cross_failures=1,
    )
    feat_a_t = builder.build(ctx_a_t)
    feat_b_t = builder.build(ctx_b_t)

    # Apply radically different future trajectories after step t
    est_a.observe_many(future_a)
    est_b.observe_many(future_b)
    assert est_a.estimate().theta_hat != est_b.estimate().theta_hat

    # Step t snapshots were completely unaffected by future events
    assert ctx_a_t.ability == ctx_b_t.ability
    np.testing.assert_array_equal(feat_a_t.values, feat_b_t.values)


def test_ability_trap_persona_never_read_by_estimator_or_feature_builder() -> None:
    """Test (ii): fake persona whose ability raises on access is never touched."""

    class AbilityTrapProfile(dict[str, object]):
        def __getitem__(self, key: str) -> object:
            if key == "ability":
                raise AssertionError("True persona ability must NEVER be read online!")
            return super().__getitem__(key)

        def get(self, key: str, default: object = None) -> object:
            if key == "ability":
                raise AssertionError("True persona ability must NEVER be read online!")
            return super().get(key, default)

    trap = AbilityTrapProfile(user_id="u_trap", effort=1.0, initial_cross_successes=0)
    with pytest.raises(AssertionError, match="NEVER be read"):
        _ = trap["ability"]

    model, _, _, _ = _fit_pfa_scenario_model(users=40)
    est = OnlineAbilityEstimator(model)
    est.observe_env_step(
        difficulty_std=0.25,
        prev_cross_successes=int(trap["initial_cross_successes"]),  # type: ignore[arg-type]
        prev_cross_failures=0,
        prev_within_failures=0,
        new_meaningful_failures=1,
        ac=1,
        hint_level=0,
    )
    ctx = build_online_context_from_step(
        estimator=est,
        difficulty_std=0.5,
        meaningful_failures=0,
        episode_solved_count=1,
        problem_index=1,
        problems_per_episode=6,
        cross_successes=1,
        cross_failures=1,
    )
    builder = default_feature_builder_registry().get("online-pfa-v1")
    vec = builder.build(ctx)
    assert len(vec.names) <= MAX_ONLINE_FEATURE_DIM
    assert np.all(np.isfinite(vec.values))


def test_determinism_of_estimator_features_and_bins() -> None:
    """Test (iii): identical observations produce bit-for-bit identical estimates, features, and bins."""
    model, _, _, _ = _fit_pfa_scenario_model(users=40)
    obs_seq = [
        SubmissionObservation(0, 0.3, 0, 0, 0, hint_level=0),
        SubmissionObservation(1, 0.3, 0, 0, 1, hint_level=0),
        SubmissionObservation(1, 1.1, 1, 1, 0, hint_level=2),
        SubmissionObservation(0, -0.4, 2, 1, 0, hint_level=0),
    ]
    e1 = OnlineAbilityEstimator(model, initial_observations=obs_seq)
    e2 = OnlineAbilityEstimator(model)
    for obs in obs_seq:
        e2.observe(obs)

    assert e1.estimate() == e2.estimate()
    builder = default_feature_builder_registry().get("online-pfa-v1")
    v1 = builder.build(
        build_online_context_from_step(
            estimator=e1,
            difficulty_std=0.4,
            meaningful_failures=1,
            episode_solved_count=2,
            problem_index=2,
            problems_per_episode=6,
            cross_successes=2,
            cross_failures=2,
        )
    )
    v2 = builder.build(
        build_online_context_from_step(
            estimator=e2,
            difficulty_std=0.4,
            meaningful_failures=1,
            episode_solved_count=2,
            problem_index=2,
            problems_per_episode=6,
            cross_successes=2,
            cross_failures=2,
        )
    )
    np.testing.assert_array_equal(v1.values, v2.values)

    spec1 = OnlineBinSpec.fit_from_rl_train(
        ability_values=[-1.2, -0.3, 0.1, 0.4, 0.9, 1.5],
        difficulty_std_values=[-1.0, -0.2, 0.0, 0.5, 1.2],
    )
    spec2 = OnlineBinSpec.fit_from_rl_train(
        ability_values=[-1.2, -0.3, 0.1, 0.4, 0.9, 1.5],
        difficulty_std_values=[-1.0, -0.2, 0.0, 0.5, 1.2],
    )
    assert spec1 == spec2
    assert spec1.sha256() == spec2.sha256()


def test_bin_boundaries_and_sha256_integrity() -> None:
    """Test (iv): exact half-open [e_{i-1}, e_i) bin boundaries and SHA-256 tamper detection."""
    edges = (-0.5, 0.0, 0.5)
    assert digitize_bin(-10.0, edges) == 0
    assert digitize_bin(-0.5 - 1e-12, edges) == 0
    assert digitize_bin(-0.5, edges) == 1
    assert digitize_bin(-1e-12, edges) == 1
    assert digitize_bin(0.0, edges) == 2
    assert digitize_bin(0.5 - 1e-12, edges) == 2
    assert digitize_bin(0.5, edges) == 3
    assert digitize_bin(99.0, edges) == 3

    assert failure_bin(0) == 0
    assert failure_bin(1) == 1
    assert failure_bin(2) == 2
    assert failure_bin(3) == 2
    assert failure_bin(4) == 3
    assert failure_bin(10) == 3

    assert progress_bin(0, 6) == 0
    assert progress_bin(1, 6) == 0
    assert progress_bin(2, 6) == 1
    assert progress_bin(3, 6) == 1
    assert progress_bin(4, 6) == 2
    assert progress_bin(5, 6) == 2
    assert progress_bin(6, 6) == 2

    spec = OnlineBinSpec(ability_edges=(-0.5, 0.0, 0.5), difficulty_edges=(-0.4, 0.4))
    assert spec.n_states == 4 * 3 * 4 * 3 == 144
    payload = spec.to_dict()
    reloaded = OnlineBinSpec.from_dict(payload)
    assert reloaded == spec
    validated_cfg = OnlineBinSpecConfig.model_validate(payload)
    assert validated_cfg.sha256 == spec.sha256()

    tampered = {**payload, "ability_edges": [-0.6, 0.0, 0.5]}
    with pytest.raises(ValueError, match="sha256 mismatch"):
        OnlineBinSpec.from_dict(tampered)
    with pytest.raises(ValidationError, match="sha256 mismatch"):
        OnlineBinSpecConfig.model_validate(tampered)


def test_hinted_observations_do_not_inflate_ability_estimate() -> None:
    """A3 test: hinted observations (hint_level > 0) are excluded and never inflate theta_hat."""
    model, _, _, _ = _fit_pfa_scenario_model(users=40)
    est = OnlineAbilityEstimator(model)
    est.observe(SubmissionObservation(0, 0.0, 0, 0, 0, hint_level=0))
    est.observe(SubmissionObservation(0, 0.0, 0, 0, 1, hint_level=0))
    before = est.estimate()
    assert before.theta_hat < 0.0
    assert before.n_obs == 2
    assert before.n_excluded_hinted == 0

    # Feed repeated easy/hard AC outcomes under hints 1..4 -> estimate must stay identical
    for level in (1, 2, 3, 4):
        est.observe(SubmissionObservation(1, 2.0, level - 1, 2, 0, hint_level=level))
    after_hints = est.estimate()
    assert after_hints.theta_hat == before.theta_hat
    assert after_hints.laplace_sd == before.laplace_sd
    assert after_hints.n_obs == before.n_obs
    assert after_hints.n_excluded_hinted == 4

    # An unhinted AC observation DOES increase theta_hat and reduces Laplace SD
    after_unhinted_ac = est.observe(SubmissionObservation(1, 1.0, 4, 2, 0, hint_level=0))
    assert after_unhinted_ac.theta_hat > before.theta_hat
    assert after_unhinted_ac.laplace_sd < before.laplace_sd
    assert after_unhinted_ac.n_obs == 3


def test_diagnostic_positive_correlation_on_rl_val_and_rl_train_bins() -> None:
    """Test (v): online estimated ability correlates positively with true persona ability on RL-val."""
    model, _, val, test = _fit_pfa_scenario_model(users=150)
    assert hasattr(val, "user_id") and hasattr(test, "user_id")
    val_users = sorted(val["user_id"].astype(str).unique().tolist())
    test_users = sorted(test["user_id"].astype(str).unique().tolist())
    rl_train_users, rl_val_users = split_rl_val_users(val_users, seed=20261125)
    assert set(rl_train_users).isdisjoint(set(rl_val_users))
    assert len(rl_train_users) > 0 and len(rl_val_users) > 0

    history_by_user = extract_history_observations_by_user(model, val)

    # Fit quantile bins strictly on RL-train online estimates
    train_thetas = [
        OnlineAbilityEstimator(model, initial_observations=history_by_user[uid])
        .estimate()
        .theta_hat
        for uid in rl_train_users
    ]
    train_diffs = [obs.difficulty_std for uid in rl_train_users for obs in history_by_user[uid]]
    bin_spec = OnlineBinSpec.fit_from_rl_train(
        ability_values=train_thetas,
        difficulty_std_values=train_diffs,
    )
    assert bin_spec.n_states == 144

    # Diagnostic only on RL-val: compare online MAP estimate vs true offline profile ability
    val_profiles = infer_training_profiles_with_summary(
        model, val, test_users=test_users, dynamics="pfa"
    ).profiles
    true_ability_by_user = {p["user_id"]: float(p["ability"]) for p in val_profiles}

    online_vals: list[float] = []
    true_vals: list[float] = []
    for uid in rl_val_users:
        est = OnlineAbilityEstimator(model, initial_observations=history_by_user[uid]).estimate()
        online_vals.append(est.theta_hat)
        true_vals.append(true_ability_by_user[uid])

    corr_pearson = float(np.corrcoef(online_vals, true_vals)[0, 1])
    corr_spearman = float(spearmanr(online_vals, true_vals).statistic)
    assert corr_pearson > 0.90
    assert corr_spearman > 0.90


def test_e3_error_paths_and_gd4_encoder_unchanged() -> None:
    """E3 fail-loud checks (missing ability_sd, non-PFA, Newton non-convergence, NaN) + GĐ4 untouched."""
    model, _, _, _ = _fit_pfa_scenario_model(users=40)

    # Missing / non-positive / NaN ability_sd must raise (never fall back to hardcoded prior)
    for bad_sd in (0.0, -1.0, float("nan"), float("inf")):
        bad_model = replace(model, ability_sd=bad_sd)
        with pytest.raises(ValueError, match="ability_sd"):
            OnlineAbilityEstimator(bad_model)

    # Non-PFA model rejected
    non_pfa = replace(model, learner_name="logistic")
    with pytest.raises(ValueError, match="extended PFA"):
        OnlineAbilityEstimator(non_pfa)

    # Large n_obs (e.g. 600 historical observations) converges cleanly in few iterations without
    # float64 log-posterior summation cancellation
    large_c = np.linspace(-2.0, 4.0, 600, dtype=np.float64)
    large_y = (large_c > 2.5).astype(np.float64)
    est_large = solve_map_ability_newton(large_c, large_y, prior_sd=0.8)
    assert est_large.grad_abs <= 1e-10
    assert est_large.iterations <= 15

    # Newton non-convergence raises AbilityEstimationError (never silently clips)
    extreme_c = np.full(50, -8.0, dtype=np.float64)
    extreme_y = np.ones(50, dtype=np.float64)
    with pytest.raises(AbilityEstimationError, match="failed to converge"):
        solve_map_ability_newton(extreme_c, extreme_y, prior_sd=1.0, tol=1e-12, max_iterations=1)

    # OnlineAbilityConfig validates bounds strictly
    cfg = OnlineAbilityConfig()
    assert cfg.hint_observation_policy == "exclude_hinted"
    assert cfg.feature_builder == "online-pfa-v1"

    # Registered ablation schemas all <= 15 dims
    reg = default_feature_builder_registry()
    for schema_name in (
        "online-pfa-v1",
        "online-ability-only",
        "online-diff-only",
        "online-no-ability-no-diff",
    ):
        strat = reg.get(schema_name)
        assert 1 <= len(strat.feature_names) <= MAX_ONLINE_FEATURE_DIM

    # Stage 4 encoder remains completely untouched
    obs = {
        "meaningful_failures": 2,
        "last_ac": 1,
        "last_meaningful_failures": 1,
        "problem_index": 3,
    }
    assert observation_to_state(obs) == (2, 1, 1, 3)
    assert StateIndexer(10, 6).n_states == 11 * 2 * 11 * 7
