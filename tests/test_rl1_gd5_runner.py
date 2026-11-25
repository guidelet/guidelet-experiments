"""Tests for RL-1 Stage 5 (GĐ5) runner, estimator-env guard, guarded baselines, gates & config."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gx.config import (
    RL1,
    Dataset,
    ExperimentConfig,
    ExtendedQConfig,
    LearnerFitConfig,
    LinUCBConfig,
    PairedEvalConfig,
    PedagogicalGuardConfig,
    PfaModelReproducibilityConfig,
    PfaSimModelRefConfig,
    PfaSimReproducibilityConfig,
    PfaSimScenarioConfig,
    RL1Gd5Config,
    ScenarioSimReproducibilityConfig,
    StoppingCriterionConfig,
    ThresholdGridConfig,
    TrackingConfig,
    load_config,
)
from gx.rl1.data import prepare, synthetic
from gx.rl1.env import default_dynamics_registry
from gx.rl1.gd5_gates import ValSelectionFreeze
from gx.rl1.gd5_learners import (
    ThresholdPolicyParams,
    collect_reference_decision_set,
    evaluate_online_policy_outcomes,
    rank_threshold_grid_candidates,
    select_threshold_policy_on_val,
)
from gx.rl1.gd5_runner import GUARDED_FIXED_NAMES, RL1Gd5Run
from gx.rl1.initial_state import default_initial_state_registry
from gx.rl1.model import (
    default_learner_registry,
    fit,
    infer_test_profiles_with_summary,
    with_coefficients,
)
from gx.rl1.online_ability import (
    OnlineAbilityEstimator,
    assert_estimator_matches_env_model,
    extract_history_observations_by_user,
)
from gx.rl1.pedagogical import (
    PedagogicalGuardParams,
    build_guarded_fixed_policy,
)
from gx.rl1.pfa_sim import PfaSimReproducibilityError
from gx.rl1.policies import default_registry
from gx.run import default_executor_registry
from gx.tracking import Tracker
from tests.fakes import services


def test_estimator_env_model_mismatch_raises_value_error() -> None:
    """Req 1: passing raw pfa-global model to estimator against scenario env.model raises ValueError."""
    attempts, problems = synthetic(seed=42, users=40, problems_count=8)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    test = frame[frame.split == "test"].copy()
    raw_model = fit(train, learner="pfa", registry=default_learner_registry())
    scenario_model = with_coefficients(raw_model, {"rho": 0.0, "b_w": 0.0})
    # Ensure synthetic raw model actually differs on rho or b_w; force nonzero if accidental zero
    if abs(raw_model.coefficients[3]) < 1e-6 and abs(raw_model.coefficients[4]) < 1e-6:
        raw_model = with_coefficients(raw_model, {"rho": -0.47, "b_w": -0.48})

    # Matching model passes cleanly
    good_est = OnlineAbilityEstimator(scenario_model)
    assert_estimator_matches_env_model(good_est, scenario_model)

    # Mismatched raw model raises ValueError directly
    bad_est = OnlineAbilityEstimator(raw_model)
    with pytest.raises(ValueError, match="do not match env.model"):
        assert_estimator_matches_env_model(bad_est, scenario_model)

    # Mismatched estimator_model raises ValueError inside evaluate_online_policy_outcomes & X_ref
    profiles = infer_test_profiles_with_summary(scenario_model, test, dynamics="pfa").profiles[:5]
    diffs = [float(d) for d in test[["problem_id", "difficulty"]].drop_duplicates().difficulty]
    rl1 = RL1(problems_per_episode=2, max_meaningful_failures=4, max_decisions_per_problem=5)
    dyn = default_dynamics_registry().get("pfa")
    init_s = default_initial_state_registry().get("history_terminal")
    guard = PedagogicalGuardParams()
    pol = build_guarded_fixed_policy("NONE", guard, heuristic_k=2, seed=11)
    hist = extract_history_observations_by_user(scenario_model, test)

    with pytest.raises(ValueError, match="do not match env.model"):
        evaluate_online_policy_outcomes(
            scenario_model,
            profiles,
            diffs,
            rl1,
            pol,
            seed=11,
            scale=1.0,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label="pfa-main",
            history_observations_by_user=hist,
            estimator_model=raw_model,
        )

    with pytest.raises(ValueError, match="do not match env.model"):
        collect_reference_decision_set(
            scenario_model,
            profiles,
            diffs,
            rl1,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label="pfa-main",
            seed=11,
            history_observations_by_user=hist,
            estimator_model=raw_model,
        )


def test_guarded_fixed_baselines_zero_violations() -> None:
    """Req 2: all 4 guarded fixed baselines obey pedagogical guard with 0 violations."""
    attempts, problems = synthetic(seed=42, users=40, problems_count=8)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    test = frame[frame.split == "test"].copy()
    base = fit(train, learner="pfa", registry=default_learner_registry())
    model = with_coefficients(base, {"rho": 0.0, "b_w": 0.0})
    profiles = infer_test_profiles_with_summary(model, test, dynamics="pfa").profiles[:8]
    diffs = [float(d) for d in test[["problem_id", "difficulty"]].drop_duplicates().difficulty]
    rl1 = RL1(problems_per_episode=3, max_meaningful_failures=5, max_decisions_per_problem=6)
    dyn = default_dynamics_registry().get("pfa")
    init_s = default_initial_state_registry().get("history_terminal")
    guard = PedagogicalGuardParams(
        enabled=True, cap_by_meaningful_failures=True, high_ac_threshold=0.85, high_ac_max_hint=1
    )
    hist = extract_history_observations_by_user(model, test)

    for base_name in ("NONE", "random", "heuristic", "WHAT"):
        pol = build_guarded_fixed_policy(base_name, guard, heuristic_k=2, seed=11)
        assert pol.name == f"{base_name}+guard"
        res = evaluate_online_policy_outcomes(
            model,
            profiles,
            diffs,
            rl1,
            pol,
            seed=11,
            scale=1.0,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label="pfa-main",
            history_observations_by_user=hist,
        )
        assert res.n_pedagogical_violations == 0
        if base_name == "NONE":
            assert res.metrics.mean_hint == 0.0
        if base_name == "WHAT":
            # Guarded WHAT must never give hint level 4 at failure 0 (mean hint strictly < 4.0)
            assert res.metrics.mean_hint < 4.0


def test_gd5_yaml_config_and_validation() -> None:
    """Req 4 & X5: pfa-sim-gd5.yaml loads cleanly with locked scales, seeds, stopping, and Method (ii)."""
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "rl1" / "pfa-sim-gd5.yaml"
    cfg = load_config(cfg_path)
    assert cfg.kind == "rl1-gd5"
    assert cfg.rl1 is not None and cfg.rl1.gd5 is not None
    gd5 = cfg.rl1.gd5
    assert gd5.scales == [0.0, 0.5, 1.0, 2.0]
    assert len(gd5.eval_seeds) == 10
    assert gd5.reproducibility_seeds == [11, 22, 33]
    assert gd5.stopping.min_passes == 5
    assert gd5.stopping.max_passes == 10
    assert gd5.stopping.x_ref_argmax_change_tol == 0.02
    assert gd5.stopping.x_ref_policy == "NONE"
    assert gd5.stopping.x_ref_split == "rl_val"
    assert gd5.deployment_gate.other_scale_eval_mode == "method_ii_fixed_policy_from_main_scale"
    assert gd5.reproducibility is not None
    assert "rl1-gd5" in default_executor_registry().factories

    # Rejects missing scale 0.0 (R5.4 control scale required)
    with pytest.raises(ValidationError, match="0.0"):
        RL1Gd5Config(
            models=gd5.models,
            scenarios=gd5.scenarios,
            scales=[0.25, 0.5, 1.0, 2.0],
        )


def _synthetic_gd5_config(*, with_failing_gate: bool = False) -> ExperimentConfig:
    repro = None
    if with_failing_gate:
        repro = PfaSimReproducibilityConfig(
            pfa_model=PfaModelReproducibilityConfig(
                model="pfa-global",
                expected_run_id="efd5c5ca419449e697dfe1c185591304",
                expected_coefficients={"intercept": 99.0},
                coefficient_tolerance=1e-4,
            ),
            pfa_main_sim=ScenarioSimReproducibilityConfig(
                scenario="pfa-main",
                expected_run_id="62865d25f9cf405ebc4b2d9a2ed9f2e5",
                scale=1.0,
                objective_lambda=0.1,
                expected_objectives={"NONE": 0.95, "heuristic": 0.95, "random": 0.77, "WHAT": 0.57},
                mean_tolerance=1e-5,
            ),
        )
    return ExperimentConfig(
        module="rl1",
        name="gd5-synthetic-test",
        kind="rl1-gd5",
        seed=42,
        tracking=TrackingConfig(publish=False),
        dataset=Dataset(source="synthetic"),
        rl1=RL1(
            problems_per_episode=2,
            max_meaningful_failures=3,
            max_decisions_per_problem=4,
            gd5=RL1Gd5Config(
                models=[
                    PfaSimModelRefConfig(label="pfa-global", learner="pfa", fit=LearnerFitConfig())
                ],
                scenarios=[
                    PfaSimScenarioConfig(
                        label="pfa-main",
                        model="pfa-global",
                        dynamics="pfa",
                        role="primary",
                        problems_per_episode=2,
                        initial_state="history_terminal",
                        persona_source="full_history",
                        coefficient_overrides={"rho": 0.0, "b_w": 0.0},
                    ),
                    PfaSimScenarioConfig(
                        label="pfa-prior",
                        model="pfa-global",
                        dynamics="pfa",
                        role="sensitivity",
                        problems_per_episode=3,
                        initial_state="zero",
                        persona_source="prior_sample",
                        persona_sample_seed=42,
                        train_persona_sample_seed=43,
                        coefficient_overrides={"rho": 0.0, "b_w": 0.0},
                    ),
                ],
                primary_scenario="pfa-main",
                secondary_scenarios=["pfa-prior"],
                reproducibility=repro,
                reproducibility_seeds=[11, 22, 33],
                eval_seeds=[11, 22, 33, 44, 55],
                scales=[0.0, 1.0, 2.0],
                paired_eval=PairedEvalConfig(
                    rng_mode="crn",
                    val_split_seed=20261125,
                    bootstrap_n_resamples=100,
                    bootstrap_seed=42,
                    min_personas_per_split=5,
                ),
                pedagogical_guard=PedagogicalGuardConfig(),
                stopping=StoppingCriterionConfig(min_passes=2, max_passes=2, window=2),
                linucb=LinUCBConfig(alpha_ucb_grid=[0.25]),
                threshold_grid=ThresholdGridConfig(
                    p_ac_thresholds=[0.7], min_failures_grid=[1], max_hint_levels=[2]
                ),
                q_extended=ExtendedQConfig(
                    lr_strategies=["constant"],
                    replay_capacity=100,
                    replay_batch_size=8,
                    replay_warmup_steps=16,
                    gd4_replay_passes=1,
                ),
                run_feature_ablation=True,
                run_diagnostic_oracle=True,
                run_method_i_retrained_comparison=True,
                max_workers=1,
            ),
        ),
    )


def test_gd5_runner_fail_fast_reproducibility_gate(tmp_path: Path) -> None:
    """Req 3: failed Phase 0 gate aborts before Phase 1 and never creates val_selection_freeze.json."""
    attempts, problems = synthetic(seed=42, users=45, problems_count=8)
    cfg = _synthetic_gd5_config(with_failing_gate=True)
    svc, _, _ = services(tmp_path)
    run_dir = tmp_path / "run_fail"
    run_dir.mkdir(parents=True)
    runner = RL1Gd5Run(svc, default_registry(2), tables=(attempts, problems))
    tracker = Tracker("rl1", svc.store)

    with pytest.raises(PfaSimReproducibilityError, match="Phase 0 reproducibility gates FAILED"):
        runner.work(cfg, None, run_dir, tracker)

    gates_file = run_dir / "artifact" / "reproducibility_gates.json"
    assert gates_file.is_file()
    assert json.loads(gates_file.read_text(encoding="utf-8"))["all_passed"] is False
    assert not (run_dir / "artifact" / "val_selection_freeze.json").exists()


def test_gd5_runner_end_to_end_two_phase_and_resume(tmp_path: Path) -> None:
    """Full synthetic Phase 0 -> Phase 1 freeze -> Phase 2 RL-test (Method ii + Method i) + resume."""
    attempts, problems = synthetic(seed=42, users=55, problems_count=8)
    cfg = _synthetic_gd5_config(with_failing_gate=False)
    svc, _, _ = services(tmp_path)
    run_dir = tmp_path / "run_ok"
    run_dir.mkdir(parents=True)
    runner = RL1Gd5Run(svc, default_registry(2), tables=(attempts, problems))
    tracker = Tracker("rl1", svc.store)

    metrics, art_dir = runner.work(cfg, None, run_dir, tracker)
    assert "gd5_gate_passed" in metrics
    freeze_path = art_dir / "val_selection_freeze.json"
    loaded_freeze = ValSelectionFreeze.load_and_verify_frozen_file(freeze_path)
    assert loaded_freeze.selected_reference_policy in GUARDED_FIXED_NAMES
    assert loaded_freeze.other_scale_eval_mode == "method_ii_fixed_policy_from_main_scale"
    assert set(loaded_freeze.val_seed_delta_sd_by_scale) == {"0", "1", "2"}

    results = json.loads((art_dir / "gd5_results.json").read_text(encoding="utf-8"))
    assert results["status"] == "FINISHED"
    assert (
        results["phase2_deployment_gate_r55"]["conditions"]["cond2_no_loss_gt_1sd_other_scales"][
            "threshold_source"
        ]
        == "frozen_val_seed_delta_sd_by_scale"
    )
    # Method (ii) and Method (i) both present on RL-test
    main_test = results["phase2_test_results"]["scenarios"]["pfa-main"]
    assert set(main_test["method_ii_by_scale"]) == {"0", "1", "2"}
    assert set(main_test["method_i_retrained_by_scale"]) == {"0", "2"}
    # Report never claims theoretical convergence
    report_txt = (art_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "converg" not in report_txt.lower()
    assert "hội tụ" not in report_txt.lower()

    # Exported policy artifacts manifest SHA-256 verification
    manifest = json.loads(
        (art_dir / "policy_artifacts" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["files_sha256"]
    for rel, expected_sha in manifest["files_sha256"].items():
        actual = hashlib.sha256((art_dir / "policy_artifacts" / rel).read_bytes()).hexdigest()
        assert actual == expected_sha

    # Checkpoint resume reuses cached state cleanly and produces identical metrics
    metrics_resume, _ = runner.work(cfg, None, run_dir, tracker)
    assert metrics_resume == metrics


def test_parallel_threshold_grid_matches_sequential_bit_for_bit_and_preserves_freeze_sha(
    tmp_path: Path,
) -> None:
    """PR condition 1-3: parallel threshold grid matches sequential bit-for-bit incl. tie-break & freeze SHA."""
    # Direct tie-break test: identical objectives favor lower max_hint, higher min_f, lower p_thr
    tied_candidates = [
        (ThresholdPolicyParams(0.85, 1, 4), 0.95, {"id": "a"}),
        (ThresholdPolicyParams(0.75, 2, 1), 0.95, {"id": "b"}),
        (ThresholdPolicyParams(0.65, 2, 1), 0.95, {"id": "c"}),
        (ThresholdPolicyParams(0.65, 3, 1), 0.95, {"id": "d"}),
    ]
    winner, rows = rank_threshold_grid_candidates(tied_candidates)
    assert winner == ThresholdPolicyParams(0.65, 3, 1)
    assert [r["id"] for r in rows] == ["a", "b", "c", "d"]

    # Bit-for-bit parity between sequential select_threshold_policy_on_val and RL1Gd5Run (max_workers=1 & 2)
    attempts, problems = synthetic(seed=42, users=55, problems_count=8)
    base_cfg = _synthetic_gd5_config(with_failing_gate=False)
    assert base_cfg.rl1 is not None and base_cfg.rl1.gd5 is not None
    thr_cfg = ThresholdGridConfig(
        p_ac_thresholds=[0.5, 0.75], min_failures_grid=[1, 2], max_hint_levels=[1, 2]
    )
    cfg_w1 = base_cfg.model_copy(
        update={
            "rl1": base_cfg.rl1.model_copy(
                update={
                    "gd5": base_cfg.rl1.gd5.model_copy(
                        update={
                            "secondary_scenarios": [],
                            "scales": [0.0, 1.0],
                            "threshold_grid": thr_cfg,
                            "max_workers": 1,
                            "run_feature_ablation": False,
                            "run_diagnostic_oracle": False,
                            "run_method_i_retrained_comparison": False,
                        }
                    )
                }
            )
        }
    )
    cfg_w2 = cfg_w1.model_copy(
        update={
            "rl1": cfg_w1.rl1.model_copy(  # type: ignore[union-attr]
                update={
                    "gd5": cfg_w1.rl1.gd5.model_copy(update={"max_workers": 2})  # type: ignore[union-attr]
                }
            )
        }
    )

    svc1, _, _ = services(tmp_path / "w1")
    dir1 = tmp_path / "w1" / "run"
    dir1.mkdir(parents=True)
    m1, art1 = RL1Gd5Run(svc1, default_registry(2), tables=(attempts, problems)).work(
        cfg_w1, None, dir1, Tracker("rl1", svc1.store)
    )

    svc2, _, _ = services(tmp_path / "w2")
    dir2 = tmp_path / "w2" / "run"
    dir2.mkdir(parents=True)
    m2, art2 = RL1Gd5Run(svc2, default_registry(2), tables=(attempts, problems)).work(
        cfg_w2, None, dir2, Tracker("rl1", svc2.store)
    )

    # Freeze SHA-256 and all metrics must be 100% identical between max_workers=1 and max_workers=2
    freeze1 = ValSelectionFreeze.load_and_verify_frozen_file(art1 / "val_selection_freeze.json")
    freeze2 = ValSelectionFreeze.load_and_verify_frozen_file(art2 / "val_selection_freeze.json")
    assert freeze1.sha256() == freeze2.sha256()
    assert m1 == m2

    res1 = json.loads((art1 / "gd5_results.json").read_text(encoding="utf-8"))
    res2 = json.loads((art2 / "gd5_results.json").read_text(encoding="utf-8"))
    assert res1["phase1_threshold_grid"] == res2["phase1_threshold_grid"]
    assert res1["phase1_selected_threshold"] == res2["phase1_selected_threshold"]

    # Also cross-check directly against sequential select_threshold_policy_on_val on the exact same split
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    val = frame[frame.split == "val"].copy()
    test = frame[frame.split == "test"].copy()
    raw_model = fit(train, learner="pfa", registry=default_learner_registry())
    s_model = with_coefficients(raw_model, {"rho": 0.0, "b_w": 0.0})
    from gx.rl1.model import infer_training_profiles_with_summary
    from gx.rl1.paired_eval import split_val_and_test_personas

    test_users = sorted(test["user_id"].astype(str).unique().tolist())
    val_p = infer_training_profiles_with_summary(
        s_model, val, test_users=test_users, dynamics="pfa"
    ).profiles
    test_p = infer_test_profiles_with_summary(s_model, test, dynamics="pfa").profiles
    split = split_val_and_test_personas(
        val_p,
        test_p,
        val_split_seed=20261125,
        train_users=s_model.train_users,
        min_personas_per_split=5,
    )
    val_diffs = [float(d) for d in val[["problem_id", "difficulty"]].drop_duplicates().difficulty]
    val_hist = extract_history_observations_by_user(s_model, val)
    seq_best, seq_rows = select_threshold_policy_on_val(
        s_model,
        split.rl_val,
        val_diffs,
        cfg_w1.rl1,  # type: ignore[arg-type]
        1.0,
        p_ac_thresholds=thr_cfg.p_ac_thresholds,
        min_failures_grid=thr_cfg.min_failures_grid,
        max_hint_levels=thr_cfg.max_hint_levels,
        seeds=cfg_w1.rl1.gd5.eval_seeds,  # type: ignore[union-attr]
        dynamics=default_dynamics_registry().get("pfa"),
        initial_state=default_initial_state_registry().get("history_terminal"),
        scenario_label="pfa-main",
        guard=PedagogicalGuardParams(),
        history_observations_by_user=val_hist,
        rng_mode="crn",
    )
    assert seq_rows == res2["phase1_threshold_grid"]["pfa-main"]
    assert res2["phase1_selected_threshold"]["pfa-main"] == {
        "p_ac_threshold": seq_best.p_ac_threshold,
        "min_failures_to_hint": seq_best.min_failures_to_hint,
        "max_hint_level": seq_best.max_hint_level,
    }
