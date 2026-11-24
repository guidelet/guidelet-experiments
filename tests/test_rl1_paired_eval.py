"""Unit and regression tests for RL-1 Stage 5 PR-2 (R5.4, R5.15): CRN SeedSequence & paired evaluator."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from gx.config import RL1, PairedEvalConfig, PolicySpec
from gx.rl1.crn import (
    CrnEventKey,
    crn_uniform,
    default_random_stream_registry,
    stable_crn_entropy,
)
from gx.rl1.data import prepare, synthetic
from gx.rl1.env import LearnerEnv, default_dynamics_registry
from gx.rl1.evaluation import evaluate
from gx.rl1.model import (
    LearnerModel,
    default_learner_registry,
    fit,
    infer_test_profiles_with_summary,
    infer_training_profiles_with_summary,
    with_coefficients,
)
from gx.rl1.paired_eval import (
    PERSONA_CI_DISCLOSURE,
    PersonaEpisodeOutcome,
    build_three_source_uncertainty_report,
    evaluate_policy_outcomes,
    format_three_source_uncertainty_markdown,
    paired_cluster_bootstrap,
    pooled_metrics,
    split_val_and_test_personas,
)
from gx.rl1.policies import default_registry
from gx.rl1.types import Profile


def _fit_synthetic_scenario() -> tuple[LearnerModel, list[Profile], list[Profile], list[float], list[str]]:
    attempts, problems = synthetic(seed=42, users=80, problems_count=10)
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
    diffs = [float(d) for d in test[["problem_id", "difficulty"]].drop_duplicates().difficulty]
    return model, val_profiles, test_profiles, diffs, list(model.train_users)


def test_crn_key_stability_and_action_history_invariance() -> None:
    """Same CRN key gives identical draw regardless of prior actions; never uses Python hash()."""
    k1 = CrnEventKey(11, "pfa-main", "u42", 2, 1, "submission_ac")
    k2 = CrnEventKey(11, "pfa-main", "u42", 2, 1, "submission_ac")
    k_other = CrnEventKey(11, "pfa-main", "u42", 2, 1, "poisson_count")
    assert stable_crn_entropy(k1) == stable_crn_entropy(k2)
    assert crn_uniform(k1) == crn_uniform(k2)
    assert crn_uniform(k1) != crn_uniform(k_other)
    assert 0.0 <= crn_uniform(k1) < 1.0

    # Two envs on same persona take completely different actions on problem 0;
    # problem 1 random stream values must be bit-for-bit identical.
    model, _, test_profiles, diffs, _ = _fit_synthetic_scenario()
    rl1 = RL1(problems_per_episode=4)
    dyn = default_dynamics_registry().get("pfa")
    env_a = LearnerEnv(
        model,
        test_profiles[0],
        diffs,
        rl1,
        1.0,
        dynamics=dyn,
        rng_mode="crn",
        scenario_label="pfa-main",
    )
    env_b = LearnerEnv(
        model,
        test_profiles[0],
        diffs,
        rl1,
        1.0,
        dynamics=dyn,
        rng_mode="crn",
        scenario_label="pfa-main",
    )
    env_a.reset(seed=11)
    env_b.reset(seed=11)
    np.testing.assert_array_equal(env_a.problem_difficulties, env_b.problem_difficulties)

    # Divergent actions during problem 0
    while env_a.problem == 0 and not env_a.done:
        env_a.step(0)  # NONE
    while env_b.problem == 0 and not env_b.done:
        env_b.step(4)  # WHAT

    assert env_a._random_stream is not None and env_b._random_stream is not None
    assert env_a._random_stream.poisson_uniform(1, 0) == env_b._random_stream.poisson_uniform(1, 0)
    assert env_a._random_stream.success_uniform(1, 0) == env_b._random_stream.success_uniform(1, 0)
    assert env_a._random_stream.poisson_uniform(3, 2) == env_b._random_stream.poisson_uniform(3, 2)

    # crn mode rejects missing seed
    with pytest.raises(ValueError, match="nonnegative integer seed"):
        env_a.reset(seed=None)
    assert set(default_random_stream_registry().entries) == {"legacy", "crn"}


def test_identical_policies_under_crn_yield_exact_zero_delta() -> None:
    """Two identical policies under CRN must yield Delta = 0.0 and CI = [0.0, 0.0] exactly."""
    model, _, test_profiles, diffs, _ = _fit_synthetic_scenario()
    rl1 = RL1(problems_per_episode=4)
    dyn = default_dynamics_registry().get("pfa")
    reg = default_registry()

    out_a, m_a = evaluate_policy_outcomes(
        model,
        test_profiles,
        diffs,
        rl1,
        reg,
        PolicySpec(name="heuristic"),
        seed=11,
        scale=1.0,
        scenario_label="pfa-main",
        rng_mode="crn",
        dynamics=dyn,
    )
    out_b, m_b = evaluate_policy_outcomes(
        model,
        test_profiles,
        diffs,
        rl1,
        reg,
        PolicySpec(name="heuristic"),
        seed=11,
        scale=1.0,
        scenario_label="pfa-main",
        rng_mode="crn",
        dynamics=dyn,
    )
    assert m_a == m_b
    boot = paired_cluster_bootstrap(
        out_a,
        out_b,
        candidate_name="heuristic-copy-a",
        reference_name="heuristic-copy-b",
        objective_lambda=0.1,
        n_bootstrap=5000,
        bootstrap_seed=20261125,
    )
    assert boot.point_delta_objective == 0.0
    assert boot.bootstrap_mean_delta_objective == 0.0
    assert boot.ci95_low_objective == 0.0
    assert boot.ci95_high_objective == 0.0
    assert boot.bootstrap_se_objective == 0.0
    assert boot.persona_delta_mean == 0.0
    assert boot.persona_delta_sd == 0.0


def test_legacy_mode_matches_evaluation_bit_for_bit() -> None:
    """Legacy mode preserves Stage 1-4 evaluation.evaluate() results bit-for-bit."""
    model, _, test_profiles, diffs, _ = _fit_synthetic_scenario()
    rl1 = RL1(problems_per_episode=4, seeds=[11, 22, 33])
    dyn = default_dynamics_registry().get("pfa")
    reg = default_registry()

    legacy_eval = evaluate(model, test_profiles, diffs, rl1, reg, scale=1.0, dynamics=dyn)
    by_pair = {(r["policy"], r["seed"]): r for r in legacy_eval["per_seed"]}

    for policy_name in ("NONE", "heuristic", "random", "WHAT"):
        for seed in (11, 22, 33):
            _, pooled = evaluate_policy_outcomes(
                model,
                test_profiles,
                diffs,
                rl1,
                reg,
                PolicySpec(name=policy_name),
                seed=seed,
                scale=1.0,
                rng_mode="legacy",
                dynamics=dyn,
            )
            ref = by_pair[(policy_name, seed)]
            assert pooled.ac_rate == ref["ac_rate"]
            assert pooled.dropout_rate == ref["dropout_rate"]
            assert pooled.mean_hint == ref["mean_hint"]
            assert pooled.objective == ref["objective"]


def test_persona_split_a1_and_overlap_validators() -> None:
    """A1 split produces disjoint RL-train/RL-val/RL-test and rejects any user overlap."""
    _, val_profiles, test_profiles, _, train_users = _fit_synthetic_scenario()
    split1 = split_val_and_test_personas(
        val_profiles, test_profiles, val_split_seed=20261125, train_users=train_users
    )
    split2 = split_val_and_test_personas(
        val_profiles, test_profiles, val_split_seed=20261125, train_users=train_users
    )
    split_other = split_val_and_test_personas(
        val_profiles, test_profiles, val_split_seed=999, train_users=train_users
    )
    assert [p["user_id"] for p in split1.rl_train] == [p["user_id"] for p in split2.rl_train]
    assert [p["user_id"] for p in split1.rl_val] == [p["user_id"] for p in split2.rl_val]
    assert [p["user_id"] for p in split1.rl_train] != [p["user_id"] for p in split_other.rl_train]

    s_tr = {p["user_id"] for p in split1.rl_train}
    s_va = {p["user_id"] for p in split1.rl_val}
    s_te = {p["user_id"] for p in split1.rl_test}
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)
    assert len(s_tr) + len(s_va) == len(val_profiles)

    # Overlap with test rejected
    with pytest.raises(ValueError, match="val_profiles and test_profiles overlap"):
        split_val_and_test_personas(val_profiles, [*test_profiles, val_profiles[0]], val_split_seed=1)

    # Overlap with PFA train_users rejected
    with pytest.raises(ValueError, match="PFA train_users overlap"):
        split_val_and_test_personas(
            val_profiles, test_profiles, val_split_seed=1, train_users=[val_profiles[0]["user_id"]]
        )

    # Minimum persona count enforced
    with pytest.raises(ValueError, match="required minimum"):
        split_val_and_test_personas(
            val_profiles, test_profiles, val_split_seed=1, min_personas_per_split=9999
        )


def test_paired_bootstrap_recomputes_ratio_of_totals_not_mean_of_ratios() -> None:
    """Verify bootstrap recomputes sum(hint)/sum(decisions) rather than averaging persona ratios."""
    # Persona 0: 1 decision, 0 hints (ratio = 0.0)
    # Persona 1: 10 decisions, 40 hints (ratio = 4.0)
    # Unweighted mean of persona mean_hints = 2.0,
    # whereas exact pooled ratio-of-totals = 40 / 11 = 3.636363...
    cand = [
        PersonaEpisodeOutcome("u0", solved_sum=6, n_problems=6, hint_sum=0, n_decisions=1, dropout_sum=0),
        PersonaEpisodeOutcome("u1", solved_sum=6, n_problems=6, hint_sum=40, n_decisions=10, dropout_sum=0),
    ]
    ref = [
        PersonaEpisodeOutcome("u0", solved_sum=6, n_problems=6, hint_sum=0, n_decisions=1, dropout_sum=0),
        PersonaEpisodeOutcome("u1", solved_sum=6, n_problems=6, hint_sum=0, n_decisions=10, dropout_sum=0),
    ]
    m_cand = pooled_metrics(cand, objective_lambda=0.1)
    assert m_cand.mean_hint == pytest.approx(40.0 / 11.0)
    assert m_cand.objective == pytest.approx(1.0 - 0.1 * (40.0 / 11.0))

    boot = paired_cluster_bootstrap(
        cand,
        ref,
        candidate_name="cand",
        reference_name="ref",
        objective_lambda=0.1,
        n_bootstrap=5000,
        bootstrap_seed=42,
    )
    # On 2-persona cluster bootstrap, resamples are:
    # (u0,u0) prob 0.25 -> d_hint = 0
    # (u0,u1) or (u1,u0) prob 0.50 -> d_hint = 40/11 = 3.63636...
    # (u1,u1) prob 0.25 -> d_hint = 80/20 = 4.0
    # Expected bootstrap mean d_hint = 0.25*0 + 0.50*(40/11) + 0.25*4 = 2.81818...
    # (Notice mean-of-ratios bootstrap would have expected value 2.0, VERY different!)
    expected_boot_d_obj = -0.1 * (0.50 * (40.0 / 11.0) + 0.25 * 4.0)
    assert boot.point_delta_objective == pytest.approx(-0.1 * (40.0 / 11.0))
    assert boot.bootstrap_mean_delta_objective == pytest.approx(expected_boot_d_obj, abs=0.01)


def test_three_source_uncertainty_report_and_config() -> None:
    """R5.15 report cleanly separates persona CI, training-seed table, and scale sensitivity."""
    model, _, test_profiles, diffs, _ = _fit_synthetic_scenario()
    rl1 = RL1(problems_per_episode=4, seeds=[11, 22, 33])
    dyn = default_dynamics_registry().get("pfa")
    reg = default_registry()

    cand_by_sc: dict[float, dict[int, list[PersonaEpisodeOutcome]]] = {}
    ref_by_sc: dict[float, dict[int, list[PersonaEpisodeOutcome]]] = {}
    for sc in (0.0, 1.0, 2.0):
        cand_by_sc[sc] = {}
        ref_by_sc[sc] = {}
        for seed in (11, 22, 33):
            c_out, _ = evaluate_policy_outcomes(
                model, test_profiles, diffs, rl1, reg, PolicySpec(name="heuristic"),
                seed=seed, scale=sc, scenario_label="pfa-main", rng_mode="crn", dynamics=dyn,
            )
            r_out, _ = evaluate_policy_outcomes(
                model, test_profiles, diffs, rl1, reg, PolicySpec(name="NONE"),
                seed=seed, scale=sc, scenario_label="pfa-main", rng_mode="crn", dynamics=dyn,
            )
            cand_by_sc[sc][seed] = c_out
            ref_by_sc[sc][seed] = r_out

    report = build_three_source_uncertainty_report(
        scenario_label="pfa-main",
        candidate_name="heuristic",
        reference_name="NONE",
        main_scale=1.0,
        objective_lambda=0.1,
        candidate_outcomes_by_scale_seed=cand_by_sc,
        reference_outcomes_by_scale_seed=ref_by_sc,
        n_bootstrap=500,
        bootstrap_seed=20261125,
    )
    assert report["disclosure"] == PERSONA_CI_DISCLOSURE
    assert len(report["source_2_training_seeds_at_main_scale"]["per_seed"]) == 3
    assert len(report["source_3_simulator_effect_scales"]["by_scale"]) == 3
    md = format_three_source_uncertainty_markdown(report)
    assert "Bất định giữa persona" in md
    assert "Bất định giữa seed huấn luyện" in md
    assert "Bất định giả định simulator" in md

    cfg = PairedEvalConfig()
    assert cfg.rng_mode == "crn" and cfg.bootstrap_n_resamples == 5000
    with pytest.raises(ValidationError):
        PairedEvalConfig(bootstrap_n_resamples=10)
