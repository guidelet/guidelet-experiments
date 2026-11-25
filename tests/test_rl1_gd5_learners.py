"""Unit and integration tests for RL-1 Stage 5 PR-3 (R5.3, R5.12, R5.13, R5.16, R5.5 gates)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from gx.config import (
    RL1,
    DeploymentGateConfig,
    LinUCBConfig,
    PedagogicalGuardConfig,
    StoppingCriterionConfig,
    ThresholdGridConfig,
)
from gx.rl1.data import prepare, synthetic
from gx.rl1.env import default_dynamics_registry
from gx.rl1.feature_builder import (
    OnlineBinSpec,
    OnlineFeatureContext,
    default_feature_builder_registry,
)
from gx.rl1.gd5_gates import (
    ValCandidateSummary,
    compute_val_seed_delta_sd_by_scale,
    evaluate_deployment_gate,
    select_candidate_and_reference_on_val,
)
from gx.rl1.gd5_learners import (
    DisjointLinUCBModel,
    DisjointLinUCBPolicy,
    StoppingRuleParams,
    ThresholdContextPolicy,
    check_stopping_rule,
    collect_reference_decision_set,
    default_learning_rate_registry,
    estimate_d_bar_ref,
    evaluate_online_policy_outcomes,
    evaluate_oracle_outcomes,
    predict_actions_on_reference_set,
    r1_step_reward,
    select_threshold_policy_on_val,
    train_disjoint_linucb,
    train_extended_q,
    validate_r1_ranking_alignment,
    x_ref_argmax_disagreement_rate,
)
from gx.rl1.initial_state import default_initial_state_registry
from gx.rl1.model import (
    LearnerModel,
    default_learner_registry,
    fit,
    infer_test_profiles_with_summary,
    infer_training_profiles_with_summary,
    with_coefficients,
)
from gx.rl1.online_ability import AbilityEstimate, extract_history_observations_by_user
from gx.rl1.paired_eval import (
    PersonaEpisodeOutcome,
    build_three_source_uncertainty_report,
    split_val_and_test_personas,
)
from gx.rl1.pedagogical import (
    DeployablePolicyWrapper,
    DiagnosticGreedyOraclePolicy,
    PedagogicalGuardParams,
    eligible_action_mask,
)
from gx.rl1.types import Profile


def _synthetic_gd5_setup() -> tuple[
    LearnerModel, list[Profile], list[Profile], list[Profile], list[float], dict[str, list[object]]
]:
    attempts, problems = synthetic(seed=42, users=70, problems_count=10)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    val = frame[frame.split == "val"].copy()
    test = frame[frame.split == "test"].copy()
    base = fit(train, learner="pfa", registry=default_learner_registry())
    model = with_coefficients(base, {"rho": 0.0, "b_w": 0.0})
    test_users = sorted(test["user_id"].astype(str).unique().tolist())
    val_profiles = infer_training_profiles_with_summary(
        model, val, test_users=test_users, dynamics="pfa"
    ).profiles
    test_profiles = infer_test_profiles_with_summary(model, test, dynamics="pfa").profiles
    split = split_val_and_test_personas(
        val_profiles, test_profiles, val_split_seed=20261125, train_users=model.train_users
    )
    diffs = [float(d) for d in val[["problem_id", "difficulty"]].drop_duplicates().difficulty]
    hist = extract_history_observations_by_user(model, val)
    return model, split.rl_train, split.rl_val, split.rl_test, diffs, hist  # type: ignore[return-value]


def test_disjoint_linucb_matches_algorithm_1_exact_math() -> None:
    """Verify DisjointLinUCBModel matches Li et al. (2010) Algorithm 1 exactly on a small example."""
    m = DisjointLinUCBModel(feature_dim=2, n_actions=5)
    # Initial A_a = I, b_a = 0 -> theta_a = 0, UCB = alpha * ||x||_2
    x1 = np.array([1.0, 2.0], dtype=np.float64)
    scores_init = m.ucb_scores(x1, alpha_ucb=0.5)
    np.testing.assert_allclose(scores_init, np.full(5, 0.5 * np.sqrt(5.0)))

    # Update ONLY action 2 with x1, r=1.5
    m.update(action=2, x=x1, reward=1.5)
    assert list(m.updates_per_action) == [0, 0, 1, 0, 0]
    np.testing.assert_array_equal(m.A[0], np.eye(2))
    np.testing.assert_array_equal(m.b[0], np.zeros(2))
    expected_A2 = np.eye(2) + np.outer(x1, x1)
    expected_b2 = 1.5 * x1
    np.testing.assert_allclose(m.A[2], expected_A2)
    np.testing.assert_allclose(m.b[2], expected_b2)

    x2 = np.array([0.5, -1.0], dtype=np.float64)
    expected_theta2 = np.linalg.solve(expected_A2, expected_b2)
    expected_mean2 = float(x2 @ expected_theta2)
    expected_bonus2 = 0.5 * float(np.sqrt(x2 @ np.linalg.solve(expected_A2, x2)))

    # With exploration ON
    scores_ucb = m.ucb_scores(x2, alpha_ucb=0.5)
    assert scores_ucb[2] == pytest.approx(expected_mean2 + expected_bonus2)
    assert scores_ucb[0] == pytest.approx(0.5 * np.sqrt(float(x2 @ x2)))

    # With exploration OFF (alpha_ucb = 0.0)
    scores_greedy = m.ucb_scores(x2, alpha_ucb=0.0)
    assert scores_greedy[2] == pytest.approx(expected_mean2)
    assert scores_greedy[0] == pytest.approx(0.0)

    # Error path: NaN feature rejected
    with pytest.raises(ValueError, match="finite"):
        m.ucb_scores(np.array([1.0, float("nan")]), alpha_ucb=0.0)


def test_learning_rate_strategies_and_pedagogical_mask_and_fallback() -> None:
    """Verify visit-decay alpha decreases with N, pedagogical mask clamps, and fallback activates."""
    lr_reg = default_learning_rate_registry()
    const_lr = lr_reg.get("constant")
    decay_lr = lr_reg.get("visit-decay")
    assert const_lr.alpha(1) == pytest.approx(0.1)
    assert const_lr.alpha(100) == pytest.approx(0.1)
    assert decay_lr.alpha(1) == pytest.approx(1.0)
    assert decay_lr.alpha(2) == pytest.approx(2.0**-0.8)
    assert decay_lr.alpha(1) > decay_lr.alpha(2) > decay_lr.alpha(10) > decay_lr.alpha(100)

    guard = PedagogicalGuardParams(
        enabled=True, cap_by_meaningful_failures=True, high_ac_threshold=0.85, high_ac_max_hint=1
    )
    assert eligible_action_mask(0, 0.5, guard) == (True, False, False, False, False)
    assert eligible_action_mask(1, 0.5, guard) == (True, True, False, False, False)
    assert eligible_action_mask(3, 0.5, guard) == (True, True, True, True, False)
    assert eligible_action_mask(5, 0.5, guard) == (True, True, True, True, True)
    # High p_AC >= 0.85 caps hint level at 1 even after 5 failures
    assert eligible_action_mask(5, 0.85, guard) == (True, True, False, False, False)

    # Always-WHAT inner policy gets pedagogically clamped by DeployablePolicyWrapper
    class AlwaysWhatPolicy:
        @property
        def name(self) -> str:
            return "always-what"

        def score_actions(
            self,
            ctx: OnlineFeatureContext,
            eligible_mask: tuple[bool, bool, bool, bool, bool],
        ) -> tuple[int, NDArray[np.float64] | None]:
            del ctx, eligible_mask
            return 4, np.array([0.0, 0.1, 0.2, 0.3, 0.9], dtype=np.float64)

    wrapper = DeployablePolicyWrapper(AlwaysWhatPolicy(), guard, apply_pedagogical_mask=True)
    ctx_f0 = OnlineFeatureContext(
        ability=AbilityEstimate(0.0, 0.8, 0, 0, 0, 0.0),
        difficulty_std=0.0,
        p_ac_no_hint=0.5,
        meaningful_failures=0,
        episode_solved_count=0,
        problem_index=0,
        problems_per_episode=6,
        cross_successes=0,
    )
    trace0 = wrapper.decide(ctx_f0)
    assert trace0.proposed_action == 4
    assert trace0.executed_action == 0
    assert trace0.pedagogical_clamped is True

    # Missing context triggers fallback heuristic
    trace_none = wrapper.decide(None, fallback_meaningful_failures=2)
    assert trace_none.fallback_reason == "missing_context"
    assert trace_none.executed_action == 1  # heuristic(k=2) at failures=2 -> 1

    # Out-of-domain theta triggers fallback
    ctx_ood = OnlineFeatureContext(
        ability=AbilityEstimate(50.0, 0.5, 5, 0, 3, 0.0),
        difficulty_std=0.0,
        p_ac_no_hint=0.9,
        meaningful_failures=4,
        episode_solved_count=0,
        problem_index=0,
        problems_per_episode=6,
        cross_successes=0,
    )
    trace_ood = wrapper.decide(ctx_ood)
    assert trace_ood.fallback_reason == "ability_out_of_domain"
    assert trace_ood.executed_action == 1  # masked by high_ac_max_hint=1

    # Schema mismatch / NaN scores inside inner policy triggers fallback
    class BrokenPolicy:
        @property
        def name(self) -> str:
            return "broken"

        def score_actions(
            self,
            ctx: OnlineFeatureContext,
            eligible_mask: tuple[bool, bool, bool, bool, bool],
        ) -> tuple[int, NDArray[np.float64] | None]:
            del ctx, eligible_mask
            raise ValueError("Feature schema dim mismatch")

    trace_err = DeployablePolicyWrapper(BrokenPolicy(), guard).decide(ctx_f0)
    assert trace_err.fallback_reason == "policy_error:ValueError"
    assert trace_err.executed_action == 0


def test_r1_reward_validator_and_stopping_rule() -> None:
    """Verify R1 step reward, R1-vs-objective ranking validator, and R5.12 stopping rule."""
    assert r1_step_reward(1, 2, objective_lambda=0.1, d_bar_ref=2.5) == pytest.approx(1.0 - 0.08)
    with pytest.raises(ValueError, match="d_bar_ref"):
        r1_step_reward(1, 0, objective_lambda=0.1, d_bar_ref=0.0)

    outcomes = {
        "NONE": [PersonaEpisodeOutcome("u0", 5, 6, 0, 12, 1)],
        "WHAT": [PersonaEpisodeOutcome("u0", 6, 6, 48, 12, 0)],
    }
    res = validate_r1_ranking_alignment(outcomes, objective_lambda=0.1, d_bar_ref=2.0)
    assert res["aligned"] is True
    assert res["r1_ranking"] == ["NONE", "WHAT"]

    stop_cfg = StoppingRuleParams(
        min_passes=3, max_passes=6, window=3, val_obj_range_tol=0.002, x_ref_argmax_change_tol=0.02
    )
    assert check_stopping_rule([0.95, 0.95], 0.0, params=stop_cfg) == (False, None)
    assert check_stopping_rule([0.94, 0.95, 0.95], 0.0, params=stop_cfg) == (False, None)
    stopped, reason = check_stopping_rule([0.950, 0.951, 0.9515], 0.015, params=stop_cfg)
    assert stopped is True
    assert reason == "val_objective_and_x_ref_stabilized_by_stopping_rule"
    assert "converg" not in reason.lower()
    # High X_ref argmax disagreement (> 2%) blocks early stop even when val objective is flat
    assert check_stopping_rule([0.950, 0.950, 0.950], 0.025, params=stop_cfg) == (False, None)
    # Disagreement helper checks
    a_prev = np.array([0, 1, 2, 0, 1], dtype=np.int64)
    a_cur = np.array([0, 1, 3, 0, 1], dtype=np.int64)
    assert x_ref_argmax_disagreement_rate(None, a_cur) == 1.0
    assert x_ref_argmax_disagreement_rate(a_prev, a_cur) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="x_ref_argmax_change_frac"):
        check_stopping_rule([0.95, 0.95, 0.95], float("nan"), params=stop_cfg)


def test_x_ref_collection_parity_and_unified_stopping_for_linucb_and_q() -> None:
    """Verify fixed X_ref (NONE on RL-val), exact LinUCB batch parity, and unified R5.12 stopping."""
    model, rl_train, rl_val, _, diffs, hist = _synthetic_gd5_setup()
    rl1 = RL1(problems_per_episode=3, max_meaningful_failures=4, max_decisions_per_problem=6)
    dyn = default_dynamics_registry().get("pfa")
    init = default_initial_state_registry().get("history_terminal")
    guard = PedagogicalGuardParams()

    x_ref_1 = collect_reference_decision_set(
        model,
        rl_val,
        diffs,
        rl1,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        seed=11,
        history_observations_by_user=hist,  # type: ignore[arg-type]
    )
    x_ref_2 = collect_reference_decision_set(
        model,
        rl_val,
        diffs,
        rl1,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        seed=11,
        history_observations_by_user=hist,  # type: ignore[arg-type]
    )
    assert x_ref_1.n_decisions > 0
    assert x_ref_1.sha256 == x_ref_2.sha256
    assert x_ref_1.metadata()["policy_name"] == "NONE"
    assert x_ref_1.metadata()["split_name"] == "rl_val"

    d_bar = estimate_d_bar_ref(
        model,
        rl_train,
        diffs,
        rl1,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        seed=11,
    )
    bin_spec = OnlineBinSpec(ability_edges=(-0.5, 0.0, 0.5), difficulty_edges=(-0.4, 0.4))
    # Use permissive tol on a 4-pass budget to verify unified stopping curve fields for BOTH methods
    stop_loose = StoppingRuleParams(
        min_passes=2, max_passes=4, window=2, val_obj_range_tol=0.5, x_ref_argmax_change_tol=0.5
    )
    lin = train_disjoint_linucb(
        model,
        rl_train,
        rl_val,
        diffs,
        rl1,
        1.0,
        alpha_ucb=0.25,
        d_bar_ref=d_bar,
        seed=11,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        guard=guard,
        stopping=stop_loose,
        history_observations_by_user=hist,
        x_ref=x_ref_1,
        eval_val_raw_every_pass=False,  # type: ignore[arg-type]
    )
    assert lin.x_ref_metadata["sha256"] == x_ref_1.sha256
    assert lin.learning_curve[0]["x_ref_argmax_change_frac"] == 1.0
    assert lin.learning_curve[0]["x_ref_n_decisions"] == x_ref_1.n_decisions
    assert lin.learning_curve[-1]["val_raw_objective"] is not None
    # Verify fast LinUCB batch prediction on X_ref is bit-for-bit identical to per-point policy.decide()
    fb = default_feature_builder_registry().get("online-pfa-v1")
    deploy_lin = DeployablePolicyWrapper(
        DisjointLinUCBPolicy(lin.model, fb, alpha_ucb=0.0), guard, apply_pedagogical_mask=True
    )
    fast_actions = predict_actions_on_reference_set(deploy_lin, x_ref_1)
    ref_actions = np.array(
        [
            deploy_lin.decide(
                ctx, fallback_meaningful_failures=ctx.meaningful_failures
            ).executed_action
            for ctx in x_ref_1.contexts
        ],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(fast_actions, ref_actions)

    # Strict X_ref tol = 0.0 prevents premature stop when argmax still changes, while keeping Q aux log
    q_res = train_extended_q(
        model,
        rl_train,
        rl_val,
        diffs,
        rl1,
        1.0,
        bin_spec=bin_spec,
        d_bar_ref=d_bar,
        seed=11,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        lr_strategy_name="constant",
        discount=1.0,
        replay_capacity=200,
        replay_batch_size=8,
        replay_warmup_steps=16,
        guard=guard,
        stopping=stop_loose,
        history_observations_by_user=hist,  # type: ignore[arg-type]
        x_ref=x_ref_1,
        eval_val_raw_every_pass=False,
    )
    assert q_res.x_ref_metadata["sha256"] == x_ref_1.sha256
    assert "x_ref_argmax_change_frac" in q_res.learning_curve[0]
    assert "q_visited_state_argmax_change_frac" in q_res.learning_curve[0]
    assert "n_states_visits_ge_20" in q_res.learning_curve[0]
    assert q_res.learning_curve[-1]["val_raw_objective"] is not None


def test_end_to_end_linucb_extended_q_threshold_oracle_and_no_ability_leak() -> None:
    """Determinism, full training/eval loop, oracle, threshold grid, and AbilityTrap verification."""
    model, rl_train, rl_val, _, diffs, hist = _synthetic_gd5_setup()
    rl1 = RL1(problems_per_episode=3, max_meaningful_failures=4, max_decisions_per_problem=6)
    dyn = default_dynamics_registry().get("pfa")
    init = default_initial_state_registry().get("history_terminal")
    guard = PedagogicalGuardParams()

    d_bar = estimate_d_bar_ref(
        model,
        rl_train,
        diffs,
        rl1,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        seed=11,
    )
    assert d_bar >= 1.0

    bin_spec = OnlineBinSpec(ability_edges=(-0.5, 0.0, 0.5), difficulty_edges=(-0.4, 0.4))
    stop_cfg = StoppingRuleParams(min_passes=2, max_passes=2, window=2)

    # Disjoint LinUCB determinism
    lin1 = train_disjoint_linucb(
        model,
        rl_train,
        rl_val,
        diffs,
        rl1,
        1.0,
        alpha_ucb=0.25,
        d_bar_ref=d_bar,
        seed=11,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        guard=guard,
        stopping=stop_cfg,
        history_observations_by_user=hist,  # type: ignore[arg-type]
    )
    lin2 = train_disjoint_linucb(
        model,
        rl_train,
        rl_val,
        diffs,
        rl1,
        1.0,
        alpha_ucb=0.25,
        d_bar_ref=d_bar,
        seed=11,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        guard=guard,
        stopping=stop_cfg,
        history_observations_by_user=hist,  # type: ignore[arg-type]
    )
    np.testing.assert_array_equal(lin1.model.A, lin2.model.A)
    np.testing.assert_array_equal(lin1.model.b, lin2.model.b)
    assert lin1.passes_completed == 2

    # Extended Q (constant & visit-decay & q-gd4-reward) determinism + visitation counts
    q_c1 = train_extended_q(
        model,
        rl_train,
        rl_val,
        diffs,
        rl1,
        1.0,
        bin_spec=bin_spec,
        d_bar_ref=d_bar,
        seed=11,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        lr_strategy_name="constant",
        discount=1.0,
        replay_capacity=200,
        replay_batch_size=8,
        replay_warmup_steps=16,
        guard=guard,
        stopping=stop_cfg,
        history_observations_by_user=hist,  # type: ignore[arg-type]
    )
    q_c2 = train_extended_q(
        model,
        rl_train,
        rl_val,
        diffs,
        rl1,
        1.0,
        bin_spec=bin_spec,
        d_bar_ref=d_bar,
        seed=11,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        lr_strategy_name="constant",
        discount=1.0,
        replay_capacity=200,
        replay_batch_size=8,
        replay_warmup_steps=16,
        guard=guard,
        stopping=stop_cfg,
        history_observations_by_user=hist,  # type: ignore[arg-type]
    )
    np.testing.assert_array_equal(q_c1.q_table, q_c2.q_table)
    np.testing.assert_array_equal(q_c1.visitation_counts, q_c2.visitation_counts)
    assert int(np.sum(q_c1.visitation_counts)) == q_c1.total_steps

    q_decay = train_extended_q(
        model,
        rl_train,
        rl_val,
        diffs,
        rl1,
        1.0,
        bin_spec=bin_spec,
        d_bar_ref=d_bar,
        seed=11,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        lr_strategy_name="visit-decay",
        discount=1.0,
        replay_capacity=200,
        replay_batch_size=8,
        replay_warmup_steps=16,
        guard=guard,
        stopping=stop_cfg,
        history_observations_by_user=hist,  # type: ignore[arg-type]
    )
    assert q_decay.q_table.shape == (144, 5)

    # Threshold policy grid on RL-val
    best_thr, thr_rows = select_threshold_policy_on_val(
        model,
        rl_val,
        diffs,
        rl1,
        1.0,
        p_ac_thresholds=[0.6, 0.8],
        min_failures_grid=[1, 2],
        max_hint_levels=[1, 2],
        seeds=[11],
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        guard=guard,
        history_observations_by_user=hist,  # type: ignore[arg-type]
    )
    assert len(thr_rows) == 8

    # Diagnostic greedy oracle
    oracle = DiagnosticGreedyOraclePolicy(model, dyn, rl1, 1.0)
    _, oracle_m = evaluate_oracle_outcomes(
        model,
        rl_val,
        diffs,
        rl1,
        oracle,
        seed=11,
        scale=1.0,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
    )
    assert 0.0 <= oracle_m.ac_rate <= 1.0

    # DeployablePolicyWrapper guarantees 0 pedagogical violations on RL-val
    fb = default_feature_builder_registry().get("online-pfa-v1")
    deploy_eval = evaluate_online_policy_outcomes(
        model,
        rl_val,
        diffs,
        rl1,
        DeployablePolicyWrapper(DisjointLinUCBPolicy(lin1.model, fb, alpha_ucb=0.0), guard),
        seed=11,
        scale=1.0,
        dynamics=dyn,
        initial_state=init,
        scenario_label="pfa-main",
        history_observations_by_user=hist,
        bin_spec=bin_spec,  # type: ignore[arg-type]
    )
    assert deploy_eval.n_pedagogical_violations == 0
    assert ThresholdContextPolicy(best_thr).name == "threshold"


def test_val_freeze_sha256_and_deployment_gate_r55(tmp_path: Path) -> None:
    """Verify val->test freeze SHA-256, val-only SD thresholds (no test SD leak), and all 4 R5.5 criteria."""
    val_sd_by_scale = compute_val_seed_delta_sd_by_scale(
        {
            0.0: {11: 0.950, 22: 0.952, 33: 0.954, 44: 0.951, 55: 0.953},
            0.5: {11: 0.955, 22: 0.957, 33: 0.956, 44: 0.958, 55: 0.954},
            1.0: {11: 0.960, 22: 0.961, 33: 0.959, 44: 0.962, 55: 0.960},
            2.0: {11: 0.970, 22: 0.972, 33: 0.968, 44: 0.971, 55: 0.969},
        },
        {
            0.0: {11: 0.950, 22: 0.950, 33: 0.950, 44: 0.950, 55: 0.950},
            0.5: {11: 0.950, 22: 0.950, 33: 0.950, 44: 0.950, 55: 0.950},
            1.0: {11: 0.950, 22: 0.950, 33: 0.950, 44: 0.950, 55: 0.950},
            2.0: {11: 0.950, 22: 0.950, 33: 0.950, 44: 0.950, 55: 0.950},
        },
    )
    assert set(val_sd_by_scale) == {"0", "0.5", "1", "2"}
    assert val_sd_by_scale["0"] == pytest.approx(
        float(np.std([0.0, 0.002, 0.004, 0.001, 0.003], ddof=1))
    )

    freeze = select_candidate_and_reference_on_val(
        [
            ValCandidateSummary(
                "q-ext-const", "q-ext-const", "online-pfa-v1", {}, 0.960, 0.002, 0.959
            ),
            ValCandidateSummary(
                "linucb", "linucb", "online-pfa-v1", {"alpha_ucb": 0.25}, 0.960, 0.001, 0.960
            ),
        ],
        {"NONE": (0.958, 0.001), "heuristic": (0.955, 0.001)},
        val_seed_delta_sd_by_scale=val_sd_by_scale,
        n_seeds=5,
        val_split_seed=20261125,
        bin_spec_sha256="a" * 64,
        d_bar_ref_by_scenario={"pfa-main": 3.4},
    )
    # Tie broken by simplicity: linucb (rank 1) beats q-ext-const (rank 2)
    assert freeze.selected_candidate_policy == "linucb"
    assert freeze.selected_reference_policy == "NONE"

    freeze_path = tmp_path / "val_selection_freeze.json"
    freeze.write_frozen_file(freeze_path)
    loaded = freeze.load_and_verify_frozen_file(freeze_path)
    assert loaded == freeze

    # Tampered file (including val_seed_delta_sd_by_scale) rejected before opening RL-test
    freeze_path.write_text(
        freeze_path.read_text(encoding="utf-8").replace("linucb", "q-ext-const"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        freeze.load_and_verify_frozen_file(freeze_path)

    # Synthetic 5-seed outcomes across scales [0, 0.5, 1, 2] where candidate beats reference cleanly
    seeds = [11, 22, 33, 44, 55]
    cand_pass = {
        sc: {s: [PersonaEpisodeOutcome(f"u{i}", 6, 6, 0, 10, 0) for i in range(20)] for s in seeds}
        for sc in (0.0, 0.5, 1.0, 2.0)
    }
    ref_pass = {
        sc: {s: [PersonaEpisodeOutcome(f"u{i}", 5, 6, 0, 10, 1) for i in range(20)] for s in seeds}
        for sc in (0.0, 0.5, 1.0, 2.0)
    }
    rep_pass = build_three_source_uncertainty_report(
        scenario_label="pfa-main",
        candidate_name="linucb",
        reference_name="NONE",
        main_scale=1.0,
        objective_lambda=0.1,
        candidate_outcomes_by_scale_seed=cand_pass,
        reference_outcomes_by_scale_seed=ref_pass,
        n_bootstrap=200,
        bootstrap_seed=42,
    )
    gate_ok = evaluate_deployment_gate(freeze, rep_pass, pedagogical_violations=0)
    assert gate_ok["passed"] is True
    assert gate_ok["decision"] == "deploy_candidate"
    assert gate_ok["conditions"]["cond2_no_loss_gt_1sd_other_scales"]["threshold_source"] == (
        "frozen_val_seed_delta_sd_by_scale"
    )

    # Condition (2) MUST ignore test seed SD and use ONLY frozen val_seed_delta_sd_by_scale
    # Make candidate lose by -0.01 at scale 0.0 (exceeds frozen val SD ~0.00158) even if test SD is huge (0.50)
    rep_huge_test_sd = {
        "source_1_persona_bootstrap_at_main_scale": {"ci95_low_objective": 0.05},
        "source_2_training_seeds_at_main_scale": {
            "summary": {
                "n_seeds": 5,
                "n_positive_seeds": 5,
                "loso_min_mean_delta_objective": 0.05,
                "sd_delta_objective": 0.50,  # Huge test SD must NOT relax Condition (2)
            }
        },
        "source_3_simulator_effect_scales": {
            "by_scale": [
                {
                    "scale": 0.0,
                    "seed_summary": {"mean_delta_objective": -0.01, "sd_delta_objective": 0.50},
                },
                {
                    "scale": 0.5,
                    "seed_summary": {"mean_delta_objective": 0.01, "sd_delta_objective": 0.50},
                },
                {
                    "scale": 1.0,
                    "seed_summary": {"mean_delta_objective": 0.05, "sd_delta_objective": 0.50},
                },
                {
                    "scale": 2.0,
                    "seed_summary": {"mean_delta_objective": 0.02, "sd_delta_objective": 0.50},
                },
            ]
        },
    }
    gate_c2_fail = evaluate_deployment_gate(freeze, rep_huge_test_sd, pedagogical_violations=0)
    assert gate_c2_fail["passed"] is False
    assert gate_c2_fail["conditions"]["cond2_no_loss_gt_1sd_other_scales"]["passed"] is False
    c2_fail_row = gate_c2_fail["conditions"]["cond2_no_loss_gt_1sd_other_scales"]["failures"][0]
    assert c2_fail_row["scale"] == 0.0
    assert c2_fail_row["frozen_val_seed_delta_sd"] == pytest.approx(val_sd_by_scale["0"])
    assert c2_fail_row["allowed_loss_limit"] == pytest.approx(-val_sd_by_scale["0"])

    # Missing frozen scale raises fail-loud ValueError
    rep_missing_scale = {
        **rep_huge_test_sd,
        "source_3_simulator_effect_scales": {
            "by_scale": [
                {
                    "scale": 1.0,
                    "seed_summary": {"mean_delta_objective": 0.05, "sd_delta_objective": 0.01},
                },
            ]
        },
    }
    with pytest.raises(ValueError, match="missing from RL-test report"):
        evaluate_deployment_gate(freeze, rep_missing_scale, pedagogical_violations=0)

    # Fail condition (3): pedagogical violation
    gate_v = evaluate_deployment_gate(freeze, rep_pass, pedagogical_violations=1)
    assert gate_v["passed"] is False
    assert gate_v["decision"] == "deploy_reference"

    # Fail condition (4): outlier seed (only 1 of 5 seeds positive -> fails >= ceil(0.8*5)=4)
    cand_outlier = {
        sc: {
            s: [PersonaEpisodeOutcome(f"u{i}", 6 if s == 11 else 5, 6, 0, 10, 0) for i in range(20)]
            for s in seeds
        }
        for sc in (0.0, 0.5, 1.0, 2.0)
    }
    rep_out = build_three_source_uncertainty_report(
        scenario_label="pfa-main",
        candidate_name="linucb",
        reference_name="NONE",
        main_scale=1.0,
        objective_lambda=0.1,
        candidate_outcomes_by_scale_seed=cand_outlier,
        reference_outcomes_by_scale_seed=ref_pass,
        n_bootstrap=200,
        bootstrap_seed=42,
    )
    gate_out = evaluate_deployment_gate(freeze, rep_out, pedagogical_violations=0)
    assert gate_out["passed"] is False
    assert gate_out["conditions"]["cond4_seed_robustness"]["passed"] is False

    # Pydantic configs validate cleanly and reject invalid bounds
    assert PedagogicalGuardConfig().high_ac_threshold == 0.85
    assert StoppingCriterionConfig().val_obj_range_tol == 0.002
    assert StoppingCriterionConfig().x_ref_argmax_change_tol == 0.02
    assert StoppingCriterionConfig().x_ref_policy == "NONE"
    assert StoppingCriterionConfig().x_ref_split == "rl_val"
    assert DeploymentGateConfig().min_positive_seed_fraction == 0.8
    assert len(LinUCBConfig().alpha_ucb_grid) >= 1
    assert len(ThresholdGridConfig().p_ac_thresholds) >= 1
    with pytest.raises(ValidationError):
        StoppingCriterionConfig(min_passes=5, max_passes=3)
