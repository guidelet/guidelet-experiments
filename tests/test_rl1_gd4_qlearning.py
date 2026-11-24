"""Unit and integration tests for RL-1 Stage 4 (G1) Q-learning, reward shaping, and FIFO replay."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from gx.config import ExperimentConfig, load_config
from gx.rl1.data import prepare, synthetic
from gx.rl1.env import default_dynamics_registry
from gx.rl1.initial_state import default_initial_state_registry
from gx.rl1.model import (
    LearnerModel,
    default_learner_registry,
    fit,
    infer_test_profiles_with_summary,
    infer_training_profiles_with_summary,
)
from gx.rl1.pfa_sim import PfaSimReproducibilityError, run_pfa_sim_experiment
from gx.rl1.policies import default_registry
from gx.rl1.q_learning import TabularQConfig, TabularQLearner, train_env_seed
from gx.rl1.replay import (
    FifoReplayBuffer,
    Transition,
    default_replay_registry,
)
from gx.rl1.rewards import TransitionContext, default_reward_registry
from gx.tracking import Tracker
from tests.fakes import FakeClock, FakeStorage, FakeStore


def _synthetic_tables(n_users: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    return synthetic(seed=42, users=n_users, problems_count=10)


def _fit_synthetic_pfa() -> tuple[LearnerModel, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    attempts, problems = _synthetic_tables()
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    val = frame[frame.split == "val"].copy()
    test = frame[frame.split == "test"].copy()
    model = fit(train, learner="pfa", registry=default_learner_registry())
    return model, train, val, test


def _make_gd4_config(*, max_workers: int = 1, n_train_passes: int = 2) -> ExperimentConfig:
    raw = {
        "module": "rl1",
        "name": "pfa-sim-gd4-test",
        "kind": "rl1-pfa-sim",
        "seed": 42,
        "dataset": {"source": "synthetic"},
        "tracking": {"publish": False},
        "rl1": {
            "seeds": [11, 22, 33],
            "problems_per_episode": 3,
            "max_meaningful_failures": 4,
            "max_decisions_per_problem": 6,
            "hints": {"sensitivity_scales": [0.0, 1.0]},
            "pfa_sim": {
                "models": [
                    {
                        "label": "pfa-global",
                        "learner": "pfa",
                        "fit": {"logistic_max_iterations": 60, "ftol": 1e-4},
                    }
                ],
                "scenarios": [
                    {
                        "label": "pfa-main",
                        "model": "pfa-global",
                        "dynamics": "pfa",
                        "role": "control",
                        "problems_per_episode": 3,
                        "initial_state": "history_terminal",
                        "persona_source": "full_history",
                        "coefficient_overrides": {"rho": 0.0, "b_w": 0.0},
                    },
                    {
                        "label": "pfa-prior",
                        "model": "pfa-global",
                        "dynamics": "pfa",
                        "role": "primary",
                        "problems_per_episode": 4,
                        "initial_state": "zero",
                        "persona_source": "prior_sample",
                        "persona_sample_seed": 42,
                        "train_persona_sample_seed": 43,
                        "coefficient_overrides": {"rho": 0.0, "b_w": 0.0},
                    },
                ],
                "control_scenario": "pfa-main",
                "primary_scenario": "pfa-prior",
                "ranking_comparisons": [
                    {"left_scenario": "pfa-prior", "right_scenario": "pfa-main"}
                ],
                "q_training": {
                    "alpha": 0.1,
                    "discount": 0.95,
                    "epsilon_start": 1.0,
                    "epsilon_end": 0.05,
                    "epsilon_decay_fraction": 0.5,
                    "n_train_passes": n_train_passes,
                    "eval_val_curve": True,
                    "max_workers": max_workers,
                    "baseline_variant": "q-base",
                    "variants": [
                        {"name": "q-base", "reward": "objective", "replay": "none"},
                        {
                            "name": "q-reward",
                            "reward": "pfa-progress-shaping",
                            "shaping_kappa": 1.0,
                            "replay": "none",
                        },
                        {
                            "name": "q-replay",
                            "reward": "objective",
                            "replay": "fifo",
                            "replay_capacity": 200,
                            "replay_batch_size": 8,
                            "replay_warmup_steps": 16,
                        },
                        {
                            "name": "q-both",
                            "reward": "pfa-progress-shaping",
                            "shaping_kappa": 1.0,
                            "replay": "fifo",
                            "replay_capacity": 200,
                            "replay_batch_size": 8,
                            "replay_warmup_steps": 16,
                        },
                    ],
                },
            },
        },
    }
    return ExperimentConfig.model_validate(raw)


def test_reward_strategies_math_and_validation() -> None:
    registry = default_reward_registry()
    obj = registry.get("objective")
    shaping = registry.get("pfa-progress-shaping")

    # No change in s -> F = 0 (both non-terminal and terminal)
    for done_flag in (False, True):
        ctx_same = TransitionContext(
            ac=0, hint_level=2, prev_cross_successes=3, next_cross_successes=3, done=done_flag
        )
        r_same_base = obj.compute(
            ctx_same, objective_lambda=0.1, discount=0.95, gamma_pfa=0.5, shaping_kappa=None
        )
        r_same_shaped = shaping.compute(
            ctx_same, objective_lambda=0.1, discount=0.95, gamma_pfa=0.5, shaping_kappa=1.0
        )
        assert r_same_shaped - r_same_base == pytest.approx(0.0)

    # Solved problem (s -> s + 1) -> F = gamma * (log1p(s + 1) - log1p(s)), no discount, no terminal zeroing
    ctx = TransitionContext(
        ac=1, hint_level=2, prev_cross_successes=1, next_cross_successes=2, done=False
    )
    r_base = obj.compute(ctx, objective_lambda=0.1, discount=0.95, gamma_pfa=0.5, shaping_kappa=None)
    assert r_base == pytest.approx(1.0 - 0.1 * 2)

    r_zero = shaping.compute(
        ctx, objective_lambda=0.1, discount=0.95, gamma_pfa=0.5, shaping_kappa=0.0
    )
    assert r_zero == pytest.approx(r_base)

    expected_f = 0.5 * (np.log1p(2) - np.log1p(1))
    r_shaped = shaping.compute(
        ctx, objective_lambda=0.1, discount=0.95, gamma_pfa=0.5, shaping_kappa=1.0
    )
    assert r_shaped - r_base == pytest.approx(expected_f)
    # Independent of discount
    r_shaped_d05 = shaping.compute(
        ctx, objective_lambda=0.1, discount=0.5, gamma_pfa=0.5, shaping_kappa=1.0
    )
    assert r_shaped_d05 == pytest.approx(r_shaped)

    # Terminal transition when solving final problem keeps Phi(s') = gamma * log1p(s + 1)
    ctx_done = TransitionContext(
        ac=1, hint_level=0, prev_cross_successes=3, next_cross_successes=4, done=True
    )
    r_done_base = obj.compute(
        ctx_done, objective_lambda=0.1, discount=0.95, gamma_pfa=0.5, shaping_kappa=None
    )
    r_done = shaping.compute(
        ctx_done, objective_lambda=0.1, discount=0.95, gamma_pfa=0.5, shaping_kappa=1.0
    )
    assert r_done - r_done_base == pytest.approx(0.5 * (np.log1p(4) - np.log1p(3)))

    with pytest.raises(ValueError, match="shaping_kappa"):
        shaping.compute(ctx, objective_lambda=0.1, discount=0.95, gamma_pfa=0.5, shaping_kappa=None)

    model, _, _, _ = _fit_synthetic_pfa()
    shaping.validate_scenario("pfa", model)
    with pytest.raises(ValueError, match="dynamics 'pfa'"):
        shaping.validate_scenario("logistic-static", model)


def test_train_and_eval_env_seeds_are_disjoint() -> None:
    seeds = [11, 22, 33]
    eval_seeds = {seed * 100003 + idx for seed in seeds for idx in range(2888)}
    train_seeds = {
        train_env_seed(seed, pass_idx, slot)
        for seed in seeds
        for pass_idx in range(1, 6)
        for slot in range(2860)
    }
    assert eval_seeds.isdisjoint(train_seeds)


def test_fifo_replay_evicts_oldest_and_respects_warmup() -> None:
    buf = FifoReplayBuffer(capacity=4, batch_size=2, warmup_steps=3, seed=7)
    for i in range(6):
        tr = Transition((i, 0, 0, 1), i % 5, float(i), (i + 1, 0, 0, 1), False)
        batch = buf.push_and_sample(tr)
        if i + 1 < 3:
            assert len(batch) == 0
        else:
            assert len(batch) == 2
    assert len(buf) == 4
    # Oldest 2 transitions (0, 1) were evicted; chronological contents are 2, 3, 4, 5
    stored_rewards = [tr.reward for tr in buf.items_in_order()]
    assert stored_rewards == [2.0, 3.0, 4.0, 5.0]

    replay_reg = default_replay_registry()
    with pytest.raises(ValueError, match="capacity"):
        replay_reg.get("fifo").validate_params(capacity=4, batch_size=8, warmup_steps=10)
    with pytest.raises(ValueError, match="forbids"):
        replay_reg.get("none").validate_params(capacity=10, batch_size=None, warmup_steps=None)


def test_tabular_q_determinism_and_kappa_zero_equivalence() -> None:
    model, _, val, test = _fit_synthetic_pfa()
    test_users = test["user_id"].astype(str).unique().tolist()
    val_profiles = infer_training_profiles_with_summary(
        model, val, test_users=test_users, dynamics="pfa"
    ).profiles
    val_diffs = [float(d) for d in val[["problem_id", "difficulty"]].drop_duplicates().difficulty]
    cfg = _make_gd4_config(max_workers=1, n_train_passes=2)
    assert cfg.rl1 is not None
    dyn = default_dynamics_registry().get("pfa")
    init = default_initial_state_registry().get("history_terminal")

    q_obj_1 = TabularQLearner(
        TabularQConfig(seed=11, n_train_passes=2, reward_name="objective", replay_name="none")
    ).train(model, val_profiles, val_diffs, cfg.rl1, 1.0, dynamics=dyn, initial_state=init)
    q_obj_2 = TabularQLearner(
        TabularQConfig(seed=11, n_train_passes=2, reward_name="objective", replay_name="none")
    ).train(model, val_profiles, val_diffs, cfg.rl1, 1.0, dynamics=dyn, initial_state=init)
    q_kappa0 = TabularQLearner(
        TabularQConfig(
            seed=11,
            n_train_passes=2,
            reward_name="pfa-progress-shaping",
            shaping_kappa=0.0,
            replay_name="none",
        )
    ).train(model, val_profiles, val_diffs, cfg.rl1, 1.0, dynamics=dyn, initial_state=init)
    q_other_seed = TabularQLearner(
        TabularQConfig(seed=22, n_train_passes=2, reward_name="objective", replay_name="none")
    ).train(model, val_profiles, val_diffs, cfg.rl1, 1.0, dynamics=dyn, initial_state=init)

    np.testing.assert_array_equal(q_obj_1.q_table, q_obj_2.q_table)
    np.testing.assert_array_equal(q_obj_1.q_table, q_kappa0.q_table)
    assert not np.array_equal(q_obj_1.q_table, q_other_seed.q_table)

    # Determinism with FIFO replay + shaping
    q_both_1 = TabularQLearner(
        TabularQConfig(
            seed=11,
            n_train_passes=2,
            reward_name="pfa-progress-shaping",
            shaping_kappa=1.0,
            replay_name="fifo",
            replay_capacity=200,
            replay_batch_size=8,
            replay_warmup_steps=16,
        )
    ).train(model, val_profiles, val_diffs, cfg.rl1, 1.0, dynamics=dyn, initial_state=init)
    q_both_2 = TabularQLearner(
        TabularQConfig(
            seed=11,
            n_train_passes=2,
            reward_name="pfa-progress-shaping",
            shaping_kappa=1.0,
            replay_name="fifo",
            replay_capacity=200,
            replay_batch_size=8,
            replay_warmup_steps=16,
        )
    ).train(model, val_profiles, val_diffs, cfg.rl1, 1.0, dynamics=dyn, initial_state=init)
    np.testing.assert_array_equal(q_both_1.q_table, q_both_2.q_table)


def test_training_persona_split_guards_and_test_only_preserved() -> None:
    model, _, val, test = _fit_synthetic_pfa()
    test_users = test["user_id"].astype(str).unique().tolist()
    val_users = val["user_id"].astype(str).unique().tolist()

    # Valid val inference
    res = infer_training_profiles_with_summary(model, val, test_users=test_users, dynamics="pfa")
    assert len(res.profiles) == len(val_users)

    # Error: overlap with test_users
    with pytest.raises(ValueError, match="test users"):
        infer_training_profiles_with_summary(model, val, test_users=val_users[:1], dynamics="pfa")

    # Error: passed test split instead of val
    with pytest.raises(ValueError, match="val only"):
        infer_training_profiles_with_summary(model, test, test_users=[], dynamics="pfa")

    # Existing test-only guard remains strictly enforced
    with pytest.raises(ValueError, match="test only"):
        infer_test_profiles_with_summary(model, val, dynamics="pfa")


def test_gd4_config_error_paths() -> None:
    base = _make_gd4_config().model_dump(mode="json")

    # capacity < batch_size
    bad_cap = json.loads(json.dumps(base))
    bad_cap["rl1"]["pfa_sim"]["q_training"]["variants"][2]["replay_capacity"] = 4
    with pytest.raises(ValidationError, match="replay_capacity"):
        ExperimentConfig.model_validate(bad_cap)

    # non-pfa scenario with pfa-progress-shaping
    bad_dyn = json.loads(json.dumps(base))
    bad_dyn["rl1"]["pfa_sim"]["models"].append(
        {"label": "log-m", "learner": "logistic", "fit": {"logistic_max_iterations": 50}}
    )
    bad_dyn["rl1"]["pfa_sim"]["scenarios"][0]["model"] = "log-m"
    bad_dyn["rl1"]["pfa_sim"]["scenarios"][0]["dynamics"] = "logistic-static"
    bad_dyn["rl1"]["pfa_sim"]["scenarios"][0]["coefficient_overrides"] = {}
    with pytest.raises(ValidationError, match="pfa-progress-shaping"):
        ExperimentConfig.model_validate(bad_dyn)

    # missing train_persona_sample_seed on prior_sample scenario
    bad_seed = json.loads(json.dumps(base))
    bad_seed["rl1"]["pfa_sim"]["scenarios"][1]["train_persona_sample_seed"] = None
    with pytest.raises(ValidationError, match="train_persona_sample_seed"):
        ExperimentConfig.model_validate(bad_seed)

    # train_persona_sample_seed == persona_sample_seed
    same_seed = json.loads(json.dumps(base))
    same_seed["rl1"]["pfa_sim"]["scenarios"][1]["train_persona_sample_seed"] = 42
    with pytest.raises(ValidationError, match="must differ"):
        ExperimentConfig.model_validate(same_seed)

    # variant name colliding with fixed policy name
    bad_name = json.loads(json.dumps(base))
    bad_name["rl1"]["pfa_sim"]["q_training"]["variants"][0]["name"] = "heuristic"
    bad_name["rl1"]["pfa_sim"]["q_training"]["baseline_variant"] = "heuristic"
    with pytest.raises(ValidationError, match="collide"):
        ExperimentConfig.model_validate(bad_name)


def test_gd4_end_to_end_parallel_matches_sequential_and_gate_fail_fast(tmp_path: Path) -> None:
    tables = _synthetic_tables()
    cfg_seq = _make_gd4_config(max_workers=1, n_train_passes=2)
    cfg_par = _make_gd4_config(max_workers=2, n_train_passes=2)

    dir_seq = tmp_path / "seq"
    dir_par = tmp_path / "par"
    dir_seq.mkdir()
    dir_par.mkdir()

    clock = FakeClock(datetime(2026, 11, 24, 15, 0, tzinfo=UTC))
    store = FakeStore()
    metrics_seq, art_seq = run_pfa_sim_experiment(
        cfg_seq,
        None,
        dir_seq,
        Tracker("rl1", store),
        FakeStorage(),
        "deadbeef",
        default_registry(),
        clock=clock,
        tables=tables,
    )
    metrics_par, art_par = run_pfa_sim_experiment(
        cfg_par,
        None,
        dir_par,
        Tracker("rl1", store),
        FakeStorage(),
        "deadbeef",
        default_registry(),
        clock=clock,
        tables=tables,
    )

    payload_seq = json.loads((art_seq / "pfa_sim.json").read_text(encoding="utf-8"))
    payload_par = json.loads((art_par / "pfa_sim.json").read_text(encoding="utf-8"))
    report_seq = (art_seq / "REPORT.md").read_text(encoding="utf-8")

    expected_policies = {"NONE", "random", "heuristic", "WHAT", "q-base", "q-reward", "q-replay", "q-both"}
    for label in ("pfa-main", "pfa-prior"):
        sc_seq = payload_seq["scenarios"][label]
        sc_par = payload_par["scenarios"][label]
        assert set(sc_seq["main_evaluation"]["summary"]) == expected_policies
        assert "ablation" in sc_seq
        assert "learning_curves" in sc_seq
        assert len(sc_seq["learning_curves"]["1.0"]["q-both"]["by_pass"]) == 2
        for p in expected_policies:
            assert sc_seq["main_evaluation"]["summary"][p]["objective"]["mean"] == pytest.approx(
                sc_par["main_evaluation"]["summary"][p]["objective"]["mean"]
            )
            assert metrics_seq[f"{label}.{p}.objective.mean"] == pytest.approx(
                metrics_par[f"{label}.{p}.objective.mean"]
            )
    assert "GĐ4 Ablation" in report_seq
    assert "q-both" in report_seq

    # Fail-fast gate test: impossible pfa_main_sim expected objective stops BEFORE Q-learning
    bad_gate_raw = cfg_seq.model_dump(mode="json")
    bad_gate_raw["rl1"]["pfa_sim"]["reproducibility"] = {
        "pfa_model": {
            "model": "pfa-global",
            "expected_run_id": "fake",
            "expected_coefficients": {"gamma": float(payload_seq["fitted_models"]["pfa-global"]["coefficients"]["gamma"])},
            "coefficient_tolerance": 1e-4,
        },
        "pfa_main_sim": {
            "scenario": "pfa-main",
            "expected_run_id": "fake",
            "scale": 1.0,
            "objective_lambda": 0.1,
            "expected_objectives": {"NONE": -9.0, "random": -9.0, "heuristic": -9.0, "WHAT": -9.0},
            "mean_tolerance": 1e-5,
        },
    }
    bad_gate_cfg = ExperimentConfig.model_validate(bad_gate_raw)
    dir_fail = tmp_path / "fail_gate"
    dir_fail.mkdir()
    with pytest.raises(PfaSimReproducibilityError, match="PFA-main"):
        run_pfa_sim_experiment(
            bad_gate_cfg,
            None,
            dir_fail,
            Tracker("rl1", store),
            FakeStorage(),
            "deadbeef",
            default_registry(),
            clock=clock,
            tables=tables,
        )
    failed_payload = json.loads((dir_fail / "artifact" / "pfa_sim.json").read_text(encoding="utf-8"))
    assert failed_payload["status"] == "FAILED"
    assert "ablation" not in failed_payload["scenarios"]["pfa-main"]


def test_pfa_sim_gd4_yaml_config_validates() -> None:
    cfg = load_config(Path("configs/rl1/pfa-sim-gd4.yaml"))
    assert cfg.kind == "rl1-pfa-sim"
    assert cfg.tracking.publish is True
    assert cfg.rl1 is not None and cfg.rl1.pfa_sim is not None
    sim = cfg.rl1.pfa_sim
    assert [s.label for s in sim.scenarios] == ["pfa-main", "pfa-prior"]
    assert sim.reproducibility is not None
    assert [k for k, _, _ in sim.reproducibility.scenario_gates()] == [
        "pfa_main_sim",
        "pfa_prior_sim",
    ]
    assert sim.q_training is not None
    assert [v.name for v in sim.q_training.variants] == [
        "q-base",
        "q-reward",
        "q-replay",
        "q-both",
    ]
    assert sim.q_training.n_train_passes == 5

