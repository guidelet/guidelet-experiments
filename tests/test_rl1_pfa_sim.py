"""Tests for Stage 3 PFA simulator dynamics, Strategy/Registry, reproducibility gates, and artifacts."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import yaml
from gymnasium.utils.env_checker import check_env
from pydantic import ValidationError

from gx.blackout import BlackoutGuard, JsonStateStore
from gx.config import RL1, ExperimentConfig, PfaSimScenarioConfig, SimulatorSpec, load_config
from gx.framework.leaderboard import ELIGIBLE_RUN_KINDS
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.ports import Json
from gx.rl1.data import prepare, synthetic
from gx.rl1.env import (
    DynamicsRegistry,
    LearnerEnv,
    LogisticStaticDynamics,
    PfaDynamics,
    default_dynamics_registry,
)
from gx.rl1.evaluation import evaluate, sensitivity
from gx.rl1.features import compute_pfa_features, terminal_pfa_state_by_user
from gx.rl1.initial_state import default_initial_state_registry
from gx.rl1.model import (
    PFA_FEATURE_NAMES,
    LearnerModel,
    fit,
    infer_test_profiles,
    infer_test_profiles_with_summary,
    with_coefficients,
)
from gx.rl1.pfa_sim import PfaSimReproducibilityError, RL1PfaSimRun, run_pfa_sim_experiment
from gx.rl1.policies import default_registry
from gx.rl1.types import Profile
from gx.run import default_executor_registry
from gx.tracking import Tracker
from tests.fakes import FakeClock, FakeSleeper, services
from tests.test_rl1_learner_eval import _generate_pfa_synthetic_tables


class _SimulatedMidSimCrash(RuntimeError):
    """Test-only interruption raised via ResumableState to verify checkpoint resume."""


class _SpySimStateStore:
    """Port adapter delegating to JsonStateStore while recording saves and optional crash."""

    def __init__(self, inner: JsonStateStore, *, fail_after_scenario: str | None = None) -> None:
        self.inner = inner
        self.fail_after_scenario = fail_after_scenario
        self.save_count = 0

    def save_state(self, state: Json) -> None:
        self.inner.save_state(state)
        self.save_count += 1
        if (
            self.fail_after_scenario is not None
            and self.fail_after_scenario in state.get("scenarios", {})
            and state["scenarios"][self.fail_after_scenario].get("scales")
        ):
            self.fail_after_scenario = None
            raise _SimulatedMidSimCrash("Interrupted cleanly mid-simulation")

    def load_state(self) -> Json:
        return self.inner.load_state()

    def is_unit_completed(self, unit_id: str) -> bool:
        return self.inner.is_unit_completed(unit_id)

    def mark_unit_completed(self, unit_id: str, result: Json) -> None:
        self.inner.mark_unit_completed(unit_id, result)


def _pfa_model(
    *,
    b0: float = 0.0,
    b_d: float = -0.5,
    gamma: float = 0.6,
    rho: float = -0.4,
    b_w: float = -0.3,
    poisson_intercept: float = 1.0,
) -> LearnerModel:
    return LearnerModel(
        coefficients=[b0, b_d, gamma, rho, b_w],
        ability_sd=0.8,
        poisson_coefficients=[poisson_intercept, 0.0],
        difficulty_mean=0.0,
        difficulty_sd=1.0,
        train_users=["train_u0"],
        train_rows=10,
        learner_name="pfa",
        feature_names=list(PFA_FEATURE_NAMES),
    )


def _sim_settings(**kwargs: object) -> RL1:
    payload: dict[str, object] = {
        "learner": {"name": "pfa"},
        "simulator": {"name": "pfa"},
        "problems_per_episode": 6,
        "max_meaningful_failures": 10,
        "max_decisions_per_problem": 15,
        "hints": {"sensitivity_scales": [0.0, 1.0]},
    }
    payload.update(kwargs)
    return RL1.model_validate(payload)


def test_pfa_env_gym_api_and_dynamics_registry() -> None:
    model = _pfa_model()
    profile: Profile = {
        "user_id": "u1",
        "ability": 0.2,
        "effort": 1.0,
        "initial_cross_successes": 2,
        "initial_cross_failures": 3,
    }
    env = LearnerEnv(model, profile, [-1.0, 0.0, 1.0], _sim_settings())
    check_env(env, skip_render_check=True)

    reg: DynamicsRegistry = default_dynamics_registry()
    assert set(reg.entries) == {"logistic-static", "pfa"}

    class _ConstantLogitDynamics:
        @property
        def name(self) -> str:
            return "constant"

        def validate_model(self, m: LearnerModel) -> None:
            return None

        def step_logit(self, *args: object) -> float:
            return 0.0

        def advance_problem(self, s: int, f_cross: int, solved: bool, pf: int) -> tuple[int, int]:
            return s, f_cross

    reg.register_strategy(_ConstantLogitDynamics())
    custom_env = LearnerEnv(
        model,
        profile,
        [0.0],
        _sim_settings(learner={"name": "custom"}, simulator=SimulatorSpec(name="constant")),
        dynamics_registry=reg,
    )
    assert custom_env.dynamics.name == "constant"


def test_pfa_problem_order_ac_increases_with_positive_gamma_and_flat_at_zero() -> None:
    settings = _sim_settings(
        policies=[{"name": "NONE"}],
        max_meaningful_failures=2,
        max_decisions_per_problem=1,
        hints={"sensitivity_scales": [0.0, 1.0]},
    )
    reg = default_registry()
    profile: Profile = {
        "user_id": "u_syn",
        "ability": -0.5,
        "effort": 1.0,
        "initial_cross_successes": 0,
        "initial_cross_failures": 0,
    }
    # Construct 400 pseudo-personas sharing identical zero initial state so problem-order
    # curves reflect gamma progression cleanly across seeds 11/22/33 with low Monte Carlo noise.
    profiles = [{**profile, "user_id": f"u_{i}"} for i in range(400)]
    model_pos = _pfa_model(b0=-0.6, b_d=0.0, gamma=1.8, rho=0.0, b_w=0.0, poisson_intercept=0.8)
    model_zero = with_coefficients(model_pos, {"gamma": 0.0})

    eval_pos = evaluate(model_pos, profiles, [0.0], settings, reg, scale=1.0, include_problem_order=True)
    eval_zero = evaluate(model_zero, profiles, [0.0], settings, reg, scale=1.0, include_problem_order=True)

    orders_pos = eval_pos["by_problem_order"]["summary"]["NONE"]["problem_orders"]
    orders_zero = eval_zero["by_problem_order"]["summary"]["NONE"]["problem_orders"]
    delta_pos = float(eval_pos["by_problem_order"]["summary"]["NONE"]["delta_last_minus_first"]["mean"])
    delta_zero = float(eval_zero["by_problem_order"]["summary"]["NONE"]["delta_last_minus_first"]["mean"])

    assert float(orders_pos["6"]["mean"]) > float(orders_pos["1"]["mean"])
    assert abs(float(orders_zero["6"]["mean"]) - float(orders_zero["1"]["mean"])) < 0.05
    assert delta_pos > 0.18
    assert abs(delta_zero) < 0.05
    assert delta_pos > delta_zero + 0.15


def test_pfa_zero_failure_coeffs_ignores_f_cross_and_f_within() -> None:
    model = _pfa_model(b0=0.1, b_d=-0.4, gamma=0.7, rho=0.0, b_w=0.0, poisson_intercept=1.2)
    settings = _sim_settings(max_meaningful_failures=10, max_decisions_per_problem=4)
    profile_zero_f: Profile = {
        "user_id": "u1",
        "ability": 0.0,
        "effort": 1.0,
        "initial_cross_successes": 2,
        "initial_cross_failures": 0,
    }
    profile_many_f: Profile = {
        "user_id": "u1",
        "ability": 0.0,
        "effort": 1.0,
        "initial_cross_successes": 2,
        "initial_cross_failures": 500,
    }
    dyn = PfaDynamics()
    assert dyn.step_logit(model, profile_zero_f, 0.5, 2, 0, 0, 0.0) == pytest.approx(
        dyn.step_logit(model, profile_many_f, 0.5, 2, 99, 8, 0.0)
    )

    def _run_trace(prof: Profile) -> list[tuple[dict[str, int], float, bool, Json]]:
        env = LearnerEnv(model, prof, [-0.5, 0.0, 0.5], settings)
        env.reset(seed=77)
        steps = []
        done = False
        while not done:
            obs, reward, done, _, info = env.step(0)
            steps.append((obs, reward, done, info))
        return steps

    assert _run_trace(profile_zero_f) == _run_trace(profile_many_f)


def test_pfa_updates_state_on_problem_finish_and_resets_between_episodes() -> None:
    settings = _sim_settings(problems_per_episode=3, max_meaningful_failures=3, max_decisions_per_problem=1)
    # Force deterministic submission counts via mocked uniforms after reset.
    model = _pfa_model(b0=0.0, b_d=0.0, gamma=0.5, rho=-0.2, b_w=-0.2, poisson_intercept=2.0)
    profile: Profile = {
        "user_id": "u_state",
        "ability": 0.0,
        "effort": 1.0,
        "initial_cross_successes": 4,
        "initial_cross_failures": 7,
    }
    env = LearnerEnv(model, profile, [0.0], settings)
    env.reset(seed=5)
    assert (env.cross_successes, env.cross_failures, env.failures) == (4, 7, 0)

    # Problem 0: force count >= 3 via high poisson uniform, fail 2 times then AC on 3rd try.
    env.poisson_uniforms[:] = 0.99
    env.success_uniforms[0, :3] = [0.99, 0.99, 0.0]
    obs0, rew0, done0, _, info0 = env.step(0)
    assert info0["problem_finished"] is True
    assert info0["ac"] == 1
    assert rew0 == 1.0
    assert done0 is False
    assert (env.cross_successes, env.cross_failures, env.failures, obs0["problem_index"]) == (5, 9, 0, 1)

    # Problem 1: fail all 3 tries -> dropout (not AC); s unchanged, f_cross += 3, f_within = 0.
    env.success_uniforms[1, :] = 0.99
    obs1, rew1, done1, _, info1 = env.step(0)
    assert info1["problem_finished"] is True
    assert info1["ac"] == 0 and info1["dropout"] == 1
    assert rew1 == 0.0 and done1 is False
    assert (env.cross_successes, env.cross_failures, env.failures, obs1["problem_index"]) == (5, 12, 0, 2)

    # New episode reset restores initial persona state (4, 7).
    env.reset(seed=5)
    assert (env.cross_successes, env.cross_failures, env.failures) == (4, 7, 0)


def test_initial_state_uses_chronologically_last_test_event_and_strict_ts() -> None:
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    # Note: problem_id "p_z" occurs FIRST chronologically (ts=10) while "p_a" occurs LAST (ts=40).
    # prepare() sorts by (user_id, problem_id, ts, attempt_no), putting "p_z" at iloc[-1].
    # terminal_pfa_state_by_user must use chronological ts (ts=40), NOT iloc[-1]!
    rows = [
        ("u_t", "p_z", 10, 1, "ERR", True, False, False),
        ("u_t", "p_z", 20, 2, "AC", False, False, True),  # +1 AC, +1 fail before ts=40
        ("u_t", "p_m", 30, 1, "ERR", True, False, False),  # +1 fail before ts=40
        # Event at ts=40 on p_a has concurrent tie on p_k at ts=40; neither counts for ts < 40.
        ("u_t", "p_a", 40, 1, "ERR", True, False, False),
        ("u_t", "p_k", 40, 1, "AC", False, False, True),
        # Extra train user so prepare() & fit work if needed.
        ("u_tr", "p_z", 5, 1, "AC", False, False, True),
        ("u_val", "p_z", 5, 1, "ERR", True, False, False),
    ]
    attempts = pd.DataFrame(
        [
            {
                "user_id": u,
                "problem_id": p,
                "ts": base + pd.Timedelta(seconds=ts),
                "language": "Python",
                "verdict_group": v,
                "attempt_no": att,
                "is_first_ac": fac,
                "solved_before": sb,
                "dt_prev_same_problem_s": 0.0,
                "is_meaningful": m,
                "session_id": f"{u}-{p}-0",
                "problem_level": "A",
                "split": "train" if u == "u_tr" else "val" if u == "u_val" else "test",
            }
            for u, p, ts, att, v, m, sb, fac in rows
        ]
    )
    problems = pd.DataFrame(
        [
            {"problem_id": "p_a", "difficulty": 0.0},
            {"problem_id": "p_k", "difficulty": 0.0},
            {"problem_id": "p_m", "difficulty": 0.0},
            {"problem_id": "p_z", "difficulty": 0.0},
        ]
    )
    frame = prepare(attempts, problems)
    test = frame[frame.split == "test"].copy()
    pfa = compute_pfa_features(test)
    states = terminal_pfa_state_by_user(test)
    # At ts=40 (after ts=10 ERR, ts=20 AC on p_z, ts=30 ERR on p_m): s=1, f_cross=2.
    assert states["u_t"] == (1, 2)
    assert pfa.prior_cross_successes[test["problem_id"].to_numpy() == "p_z"][0] == 0

    model = _pfa_model()
    profiles = infer_test_profiles(model, test)
    assert len(profiles) == 1
    assert profiles[0]["initial_cross_successes"] == 1
    assert profiles[0]["initial_cross_failures"] == 2


def test_persona_ability_uses_exact_scenario_coefficient_vector() -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=19, n_train_users=40, n_val_users=10, n_test_users=6)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    test = frame[frame.split == "test"].copy()
    full_model = fit(train, learner="pfa")
    main_model = with_coefficients(full_model, {"rho": 0.0, "b_w": 0.0})

    profiles_full = infer_test_profiles(full_model, test)
    profiles_main = infer_test_profiles(main_model, test)

    assert [p["user_id"] for p in profiles_full] == [p["user_id"] for p in profiles_main]
    # Because rho and b_w are non-zero in full_model and history has failures, inferred abilities differ.
    diffs = [abs(a["ability"] - b["ability"]) for a, b in zip(profiles_full, profiles_main, strict=True)]
    assert max(diffs) > 1e-3

    # Verify vectorized infer_test_profiles matches exact 1D optimization per user on scenario vector.
    from scipy.optimize import minimize_scalar

    first_uid = profiles_main[0]["user_id"]
    grp = test[test["user_id"] == first_uid]
    base = main_model.features(grp) @ np.asarray(main_model.coefficients, dtype=np.float64)
    y = grp.ac.to_numpy(dtype=np.float64)
    res = minimize_scalar(
        lambda off: float(np.sum(np.logaddexp(0, base + off) - y * (base + off)) + off**2 / (2 * main_model.ability_sd**2)),
        bounds=(-5, 5),
        method="bounded",
    )
    assert profiles_main[0]["ability"] == pytest.approx(float(res.x), abs=1e-7)


def test_logistic_static_preserves_legacy_results() -> None:
    attempts, problems = synthetic(seed=7, users=30)
    frame = prepare(attempts, problems)
    model = fit(frame[frame.split == "train"])
    profiles = infer_test_profiles(model, frame[frame.split == "test"])
    settings_default = RL1(problems_per_episode=2, hints={"sensitivity_scales": [0.0, 1.0]})
    settings_explicit = RL1(
        problems_per_episode=2,
        simulator={"name": "logistic-static"},
        hints={"sensitivity_scales": [0.0, 1.0]},
    )
    reg = default_registry()
    sens_a = sensitivity(model, profiles[:3], problems.difficulty, settings_default, reg)
    sens_b = sensitivity(
        model,
        profiles[:3],
        problems.difficulty,
        settings_explicit,
        reg,
        dynamics=LogisticStaticDynamics(),
    )
    assert sens_a == sens_b


def _make_pfa_sim_config_dict(
    *,
    reproducibility: dict[str, object] | None = None,
) -> Json:
    return {
        "module": "rl1",
        "name": "test-pfa-sim",
        "kind": "rl1-pfa-sim",
        "seed": 42,
        "dataset": {"source": "synthetic"},
        "hub": {"publish": False},
        "rl1": {
            "problems_per_episode": 3,
            "max_meaningful_failures": 4,
            "max_decisions_per_problem": 3,
            "hints": {"sensitivity_scales": [0.0, 1.0]},
            "pfa_sim": {
                "models": [
                    {
                        "label": "logistic-baseline",
                        "learner": "logistic",
                        "fit": {"logistic_max_iterations": 500, "b_a_bounds": [0.0, 2.0]},
                    },
                    {
                        "label": "pfa-global",
                        "learner": "pfa",
                        "fit": {"logistic_max_iterations": 1000},
                    },
                ],
                "control_scenario": "logistic-static",
                "primary_scenario": "pfa-main",
                "sensitivity_scenarios": ["pfa-full"],
                "scenarios": [
                    {
                        "label": "logistic-static",
                        "model": "logistic-baseline",
                        "dynamics": "logistic-static",
                        "role": "control",
                        "coefficient_overrides": {},
                    },
                    {
                        "label": "pfa-main",
                        "model": "pfa-global",
                        "dynamics": "pfa",
                        "role": "primary",
                        "coefficient_overrides": {"rho": 0.0, "b_w": 0.0},
                    },
                    {
                        "label": "pfa-full",
                        "model": "pfa-global",
                        "dynamics": "pfa",
                        "role": "sensitivity",
                        "coefficient_overrides": {},
                    },
                ],
                "reproducibility": reproducibility,
            },
        },
    }


def test_pfa_sim_reproducibility_gates_fail_fast(tmp_path: Path) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=13, n_train_users=45, n_val_users=15, n_test_users=8)
    deps, store, _ = services(tmp_path)

    # Gate (a): PFA coefficient mismatch -> FAILED before simulation.
    bad_gate_a = {
        "pfa_model": {
            "model": "pfa-global",
            "expected_run_id": "efd5c5ca419449e697dfe1c185591304",
            "expected_coefficients": {"gamma": 9.99},
            "coefficient_tolerance": 1.0e-4,
        },
        "logistic_static_sim": {
            "scenario": "logistic-static",
            "expected_run_id": "a46442aa0d0844dba0cc9f6df38b46cb",
            "scale": 1.0,
            "objective_lambda": 0.1,
            "expected_objectives": {"NONE": 0.5, "random": 0.5, "heuristic": 0.5, "WHAT": 0.5},
            "mean_tolerance": 1.0e-5,
        },
    }
    cfg_a = ExperimentConfig.model_validate(_make_pfa_sim_config_dict(reproducibility=bad_gate_a))
    run_a = tmp_path / "gate_a"
    run_a.mkdir()
    with pytest.raises(PfaSimReproducibilityError, match="gate \\(a\\)"):
        run_pfa_sim_experiment(
            cfg_a,
            None,
            run_a,
            Tracker("rl1", store),
            deps.storage,
            "deadbeef",
            default_registry(),
            clock=deps.clock,
            tables=(attempts, problems),
        )
    payload_a = json.loads((run_a / "artifact/pfa_sim.json").read_text(encoding="utf-8"))
    assert payload_a["status"] == "FAILED"
    assert payload_a["reproducibility_gates"]["pfa_model"]["passed"] is False
    assert "scenarios" not in payload_a

    # Gate (b): Logistic-static objective mismatch -> FAILED before PFA scenarios run.
    pfa_ref = fit(prepare(attempts, problems).query("split == 'train'"), learner="pfa")
    bad_gate_b = {
        "pfa_model": {
            "model": "pfa-global",
            "expected_run_id": "efd5c5ca419449e697dfe1c185591304",
            "expected_coefficients": {
                k: float(v) for k, v in zip(pfa_ref.feature_names, pfa_ref.coefficients, strict=True)
            },
            "coefficient_tolerance": 1.0e-4,
        },
        "logistic_static_sim": {
            "scenario": "logistic-static",
            "expected_run_id": "a46442aa0d0844dba0cc9f6df38b46cb",
            "scale": 1.0,
            "objective_lambda": 0.1,
            "expected_objectives": {"NONE": 0.01, "random": 0.01, "heuristic": 0.01, "WHAT": 0.01},
            "mean_tolerance": 1.0e-5,
        },
    }
    cfg_b = ExperimentConfig.model_validate(_make_pfa_sim_config_dict(reproducibility=bad_gate_b))
    run_b = tmp_path / "gate_b"
    run_b.mkdir()
    with pytest.raises(PfaSimReproducibilityError, match="gate \\(b\\)"):
        run_pfa_sim_experiment(
            cfg_b,
            None,
            run_b,
            Tracker("rl1", store),
            deps.storage,
            "deadbeef",
            default_registry(),
            clock=deps.clock,
            tables=(attempts, problems),
        )
    payload_b = json.loads((run_b / "artifact/pfa_sim.json").read_text(encoding="utf-8"))
    assert payload_b["status"] == "FAILED"
    assert payload_b["reproducibility_gates"]["pfa_model"]["passed"] is True
    assert payload_b["reproducibility_gates"]["logistic_static_sim"]["passed"] is False
    assert set(payload_b["scenarios"]) == {"logistic-static"}


def test_pfa_sim_config_rejects_missing_preregistered_fields() -> None:
    # 1. Missing rl1.pfa_sim when kind == 'rl1-pfa-sim'
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(
            {
                "module": "rl1",
                "name": "missing-pfa-sim",
                "kind": "rl1-pfa-sim",
                "dataset": {"source": "synthetic"},
                "rl1": {},
            }
        )

    # 2. Missing models / scenarios / primary_scenario inside rl1.pfa_sim
    for missing_key in ["models", "scenarios", "primary_scenario", "control_scenario"]:
        bad = _make_pfa_sim_config_dict()
        rl1_dict = cast(dict[str, object], bad["rl1"])
        pfa_sim_dict = cast(dict[str, object], rl1_dict["pfa_sim"])
        del pfa_sim_dict[missing_key]
        with pytest.raises(ValidationError):
            ExperimentConfig.model_validate(bad)

    # 3. HF rl1-pfa-sim without reproducibility gates -> ValidationError
    hf_raw = yaml.safe_load(Path("configs/rl1/pfa-sim.yaml").read_text(encoding="utf-8"))
    assert isinstance(hf_raw, dict)
    ExperimentConfig.model_validate(hf_raw)  # Real config validates cleanly!
    del hf_raw["rl1"]["pfa_sim"]["reproducibility"]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(hf_raw)

    # 4. Partial reproducibility missing one gate -> ValidationError
    hf_raw_2 = yaml.safe_load(Path("configs/rl1/pfa-sim.yaml").read_text(encoding="utf-8"))
    del hf_raw_2["rl1"]["pfa_sim"]["reproducibility"]["logistic_static_sim"]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(hf_raw_2)

    # 5. Mismatched model.learner vs scenario.dynamics in pfa_sim -> ValidationError
    bad_pfa_in_static = _make_pfa_sim_config_dict()
    cast(list[dict[str, object]], cast(dict[str, object], cast(dict[str, object], bad_pfa_in_static["rl1"])["pfa_sim"])["scenarios"])[0]["model"] = "pfa-global"
    with pytest.raises(ValidationError, match="requires simulator 'pfa'"):
        ExperimentConfig.model_validate(bad_pfa_in_static)

    bad_logistic_in_pfa = _make_pfa_sim_config_dict()
    cast(list[dict[str, object]], cast(dict[str, object], cast(dict[str, object], bad_logistic_in_pfa["rl1"])["pfa_sim"])["scenarios"])[1]["model"] = "logistic-baseline"
    with pytest.raises(ValidationError, match="requires simulator 'logistic-static'"):
        ExperimentConfig.model_validate(bad_logistic_in_pfa)


def test_pfa_sim_end_to_end_resume_artifacts_and_rankings(tmp_path: Path) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=21, n_train_users=50, n_val_users=15, n_test_users=8)
    cfg = ExperimentConfig.model_validate(_make_pfa_sim_config_dict())
    deps, store, _ = services(tmp_path)
    assert "rl1-pfa-sim" not in ELIGIBLE_RUN_KINDS
    assert "rl1-pfa-sim" in default_executor_registry().factories
    assert isinstance(default_executor_registry().create(cfg, deps), RL1PfaSimRun)

    run_dir = tmp_path / "resume_run"
    run_dir.mkdir()
    tracker = Tracker("rl1", store)
    hosts = load_host_registry("configs/hosts.yaml")
    guard = BlackoutGuard(
        hosts.get("a6000"),
        BlackoutPolicy(hosts),
        FakeClock(datetime(2026, 11, 13, 14, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))),
        FakeSleeper(),
        tracking=store,
        run_id=tracker.run_id,
    )
    inner_store = JsonStateStore(run_dir / "pfa_sim_state.json")
    spy = _SpySimStateStore(inner_store, fail_after_scenario="logistic-static")

    with pytest.raises(_SimulatedMidSimCrash):
        run_pfa_sim_experiment(
            cfg,
            None,
            run_dir,
            tracker,
            deps.storage,
            "abc1234",
            default_registry(),
            clock=deps.clock,
            guard=guard,
            state_store=spy,
            tables=(attempts, problems),
        )
    assert spy.save_count >= 3

    metrics, artifact = run_pfa_sim_experiment(
        cfg,
        None,
        run_dir,
        tracker,
        deps.storage,
        "abc1234",
        default_registry(),
        clock=deps.clock,
        guard=guard,
        state_store=inner_store,
        tables=(attempts, problems),
    )

    sim_json = json.loads((artifact / "pfa_sim.json").read_text(encoding="utf-8"))
    report_md = (artifact / "REPORT.md").read_text(encoding="utf-8")
    assert sim_json["status"] == "FINISHED"
    assert list(sim_json["scenarios"]) == ["logistic-static", "pfa-main", "pfa-full"]
    assert sim_json["scenarios"]["pfa-main"]["coefficients"]["rho"] == 0.0
    assert sim_json["scenarios"]["pfa-main"]["coefficients"]["b_w"] == 0.0
    assert "ranking_analysis" in sim_json
    assert isinstance(
        sim_json["ranking_analysis"]["pfa_main_vs_logistic_static"]["at_main_scale"], bool
    )
    assert len(sim_json["scenarios"]["pfa-main"]["ac_by_problem_order"]["summary"]["NONE"]["problem_orders"]) == 3
    assert "Động lực theo thứ tự đề trong episode" in report_md
    assert "Thứ hạng objective và cờ đổi hạng" in report_md
    assert f"logistic-static.{cfg.rl1.policies[0].name}.objective.mean" in metrics
    # Verify real config parses & validates against local HF-shape check
    loaded_real = load_config("configs/rl1/pfa-sim.yaml")
    assert loaded_real.kind == "rl1-pfa-sim"


def test_first_problem_persona_source_uses_chronological_first_and_excludes_invalid() -> None:
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    # Alphabetically "p_a" < "p_z", so prepare() places "p_a" first in index order;
    # chronologically "p_z" occurs first (ts=10, 20) while ts=50 returns to "p_z" after "p_a" (ts=30).
    rows = [
        ("u_tr", "p_a", 1, 1, "AC", False, False, True),
        ("u_val", "p_a", 1, 1, "ERR", True, False, False),
        ("u_1", "p_z", 10, 1, "ERR", True, False, False),
        ("u_1", "p_z", 20, 2, "ERR", True, False, False),
        ("u_1", "p_a", 30, 1, "AC", False, False, True),
        ("u_1", "p_z", 50, 3, "AC", False, False, True),
    ]
    attempts = pd.DataFrame(
        [
            {
                "user_id": u,
                "problem_id": p,
                "ts": base + pd.Timedelta(seconds=ts),
                "language": "Python",
                "verdict_group": v,
                "attempt_no": att,
                "is_first_ac": fac,
                "solved_before": sb,
                "dt_prev_same_problem_s": 0.0,
                "is_meaningful": m,
                "session_id": f"{u}-{p}-{att // 3}",
                "problem_level": "A",
                "split": "train" if u == "u_tr" else "val" if u == "u_val" else "test",
            }
            for u, p, ts, att, v, m, sb, fac in rows
        ]
    )
    problems = pd.DataFrame([{"problem_id": "p_a", "difficulty": -0.5}, {"problem_id": "p_z", "difficulty": 0.5}])
    test_frame = prepare(attempts, problems).query("split == 'test'").copy()
    model = with_coefficients(_pfa_model(rho=-0.4, b_w=-0.3), {"rho": 0.0, "b_w": 0.0})

    res_first = infer_test_profiles_with_summary(
        model, test_frame, persona_source="first_problem", initial_state="zero"
    )
    assert res_first.n_candidate_users == 1
    assert res_first.n_excluded_users == 0
    first_only = test_frame[
        (test_frame["problem_id"] == "p_z") & (test_frame["ts"] <= base + pd.Timedelta(seconds=20))
    ].copy()
    expected_from_slice = infer_test_profiles_with_summary(
        model, first_only, persona_source="full_history", initial_state="zero"
    ).profiles[0]
    assert res_first.profiles[0]["ability"] == pytest.approx(expected_from_slice["ability"], abs=1e-9)
    assert res_first.profiles[0]["effort"] == pytest.approx(expected_from_slice["effort"], abs=1e-9)
    assert res_first.profiles[0]["initial_cross_successes"] == 0
    assert res_first.profiles[0]["initial_cross_failures"] == 0

    full_profile = infer_test_profiles(model, test_frame)[0]
    assert abs(res_first.profiles[0]["ability"] - full_profile["ability"]) > 1e-3

    # Add a synthetic user whose chronologically first problem has no valid submission -> excluded & counted.
    invalid_row = pd.DataFrame(
        [
            {
                "user_id": "u_invalid",
                "problem_id": "p_bad",
                "ts": base + pd.Timedelta(seconds=5),
                "language": "Python",
                "verdict_group": "CE",
                "attempt_no": 1,
                "is_first_ac": False,
                "solved_before": False,
                "dt_prev_same_problem_s": 0.0,
                "is_meaningful": False,
                "session_id": "u_invalid-p_bad-0",
                "problem_level": "A",
                "split": "test",
                "difficulty": 0.0,
                "ac": 0,
                "failure": 0,
                "prior_failures": 0,
            }
        ]
    )
    combined = pd.concat([test_frame, invalid_row], ignore_index=True)
    res_excl = infer_test_profiles_with_summary(
        model, combined, persona_source="first_problem", initial_state="zero"
    )
    assert res_excl.n_candidate_users == 2
    assert res_excl.n_excluded_users == 1
    assert res_excl.excluded_user_ids == ["u_invalid"]
    assert [p["user_id"] for p in res_excl.profiles] == ["u_1"]


def test_zero_initial_state_resets_cross_counts_on_every_reset() -> None:
    model = _pfa_model(b0=0.2, b_d=0.0, gamma=0.5, rho=0.0, b_w=0.0, poisson_intercept=2.0)
    settings = _sim_settings(problems_per_episode=2, max_meaningful_failures=3, max_decisions_per_problem=1)
    profile: Profile = {
        "user_id": "u_hist",
        "ability": 0.0,
        "effort": 1.0,
        "initial_cross_successes": 5,
        "initial_cross_failures": 7,
    }
    env = LearnerEnv(model, profile, [0.0], settings, initial_state="zero")
    env.reset(seed=5)
    assert (env.cross_successes, env.cross_failures) == (0, 0)
    env.poisson_uniforms[:] = 0.99
    env.success_uniforms[0, :] = 0.0
    env.step(0)
    assert env.cross_successes == 1
    env.reset(seed=6)
    assert (env.cross_successes, env.cross_failures, env.failures) == (0, 0, 0)


@pytest.mark.parametrize(
    ("dynamics", "model_lbl", "initial_state", "persona_source", "err_match"),
    [
        ("logistic-static", "logistic-baseline", "zero", "full_history", "requires dynamics 'pfa'"),
        ("logistic-static", "logistic-baseline", "zero", "first_problem", "requires dynamics 'pfa'"),
        ("logistic-static", "logistic-baseline", "history_terminal", "first_problem", "requires initial_state 'zero'"),
        ("pfa", "pfa-global", "history_terminal", "first_problem", "requires initial_state 'zero'"),
    ],
)
def test_invalid_initial_state_and_persona_source_rejected_by_pydantic(
    dynamics: str, model_lbl: str, initial_state: str, persona_source: str, err_match: str
) -> None:
    with pytest.raises(ValidationError, match=err_match):
        PfaSimScenarioConfig.model_validate(
            {
                "label": "bad-scenario",
                "model": model_lbl,
                "dynamics": dynamics,
                "initial_state": initial_state,
                "persona_source": persona_source,
            }
        )


def test_pfa_sim_new_learner_config_validates_and_invalid_ranking_pair_fails() -> None:
    loaded = load_config("configs/rl1/pfa-sim-new-learner.yaml")
    assert loaded.kind == "rl1-pfa-sim"
    assert loaded.rl1 is not None and loaded.rl1.pfa_sim is not None
    assert [s.label for s in loaded.rl1.pfa_sim.scenarios] == [
        "logistic-static",
        "pfa-main",
        "logistic-static-20",
        "pfa-new",
    ]
    assert loaded.rl1.pfa_sim.reproducibility is not None
    assert loaded.rl1.pfa_sim.reproducibility.pfa_main_sim is not None

    bad_cfg = _make_pfa_sim_config_dict()
    cast(dict[str, object], cast(dict[str, object], bad_cfg["rl1"])["pfa_sim"])["ranking_comparisons"] = [
        {"left_scenario": "pfa-main", "right_scenario": "missing-scenario"}
    ]
    with pytest.raises(ValidationError, match="Unknown scenario in ranking_comparisons"):
        ExperimentConfig.model_validate(bad_cfg)


def test_pfa_sim_gate_c_pfa_main_mismatch_fails_fast(tmp_path: Path) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=13, n_train_users=45, n_val_users=15, n_test_users=8)
    deps, store, _ = services(tmp_path)

    # First run without gate (c) to obtain exact valid Gate (a) & Gate (b) expected values.
    base_run = tmp_path / "base"
    base_run.mkdir()
    base_cfg = ExperimentConfig.model_validate(_make_pfa_sim_config_dict())
    run_pfa_sim_experiment(
        base_cfg,
        None,
        base_run,
        Tracker("rl1", store),
        deps.storage,
        "deadbeef",
        default_registry(),
        clock=deps.clock,
        tables=(attempts, problems),
    )
    base_json = json.loads((base_run / "artifact/pfa_sim.json").read_text(encoding="utf-8"))
    logistic_objs = {
        p: float(v["objective"]["mean"])
        for p, v in base_json["scenarios"]["logistic-static"]["main_evaluation"]["summary"].items()
    }
    bad_gate_c = {
        "pfa_model": {
            "model": "pfa-global",
            "expected_run_id": "efd5c5ca419449e697dfe1c185591304",
            "expected_coefficients": base_json["fitted_models"]["pfa-global"]["coefficients"],
            "coefficient_tolerance": 1.0e-4,
        },
        "logistic_static_sim": {
            "scenario": "logistic-static",
            "expected_run_id": "a46442aa0d0844dba0cc9f6df38b46cb",
            "scale": 1.0,
            "objective_lambda": 0.1,
            "expected_objectives": logistic_objs,
            "mean_tolerance": 1.0e-5,
        },
        "pfa_main_sim": {
            "scenario": "pfa-main",
            "expected_run_id": "62865d25f9cf405ebc4b2d9a2ed9f2e5",
            "scale": 1.0,
            "objective_lambda": 0.1,
            "expected_objectives": {"NONE": 0.01, "random": 0.01, "heuristic": 0.01, "WHAT": 0.01},
            "mean_tolerance": 1.0e-5,
        },
    }
    cfg_c = ExperimentConfig.model_validate(_make_pfa_sim_config_dict(reproducibility=bad_gate_c))
    run_c = tmp_path / "gate_c"
    run_c.mkdir()
    with pytest.raises(PfaSimReproducibilityError, match="gate \\(c\\)"):
        run_pfa_sim_experiment(
            cfg_c,
            None,
            run_c,
            Tracker("rl1", store),
            deps.storage,
            "deadbeef",
            default_registry(),
            clock=deps.clock,
            tables=(attempts, problems),
        )
    payload_c = json.loads((run_c / "artifact/pfa_sim.json").read_text(encoding="utf-8"))
    assert payload_c["status"] == "FAILED"
    assert payload_c["reproducibility_gates"]["pfa_model"]["passed"] is True
    assert payload_c["reproducibility_gates"]["logistic_static_sim"]["passed"] is True
    assert payload_c["reproducibility_gates"]["pfa_main_sim"]["passed"] is False
    assert set(payload_c["scenarios"]) == {"logistic-static", "pfa-main"}


def test_synthetic_zero_initial_state_grows_more_across_problems_than_history_terminal() -> None:
    settings = _sim_settings(
        problems_per_episode=12,
        policies=[{"name": "NONE"}],
        max_meaningful_failures=2,
        max_decisions_per_problem=1,
        hints={"sensitivity_scales": [0.0, 1.0]},
    )
    reg = default_registry()
    hist_profiles: list[Profile] = [
        {
            "user_id": f"u_{i}",
            "ability": 0.0,
            "effort": 1.0,
            "initial_cross_successes": 30,
            "initial_cross_failures": 15,
        }
        for i in range(300)
    ]
    model = _pfa_model(b0=-1.6, b_d=0.0, gamma=1.6, rho=0.0, b_w=0.0, poisson_intercept=0.8)
    eval_zero = evaluate(
        model, hist_profiles, [0.0], settings, reg, scale=1.0, initial_state="zero", include_problem_order=True
    )
    eval_hist = evaluate(
        model,
        hist_profiles,
        [0.0],
        settings,
        reg,
        scale=1.0,
        initial_state="history_terminal",
        include_problem_order=True,
    )
    delta_zero = float(eval_zero["by_problem_order"]["summary"]["NONE"]["delta_last_minus_first"]["mean"])
    delta_hist = float(eval_hist["by_problem_order"]["summary"]["NONE"]["delta_last_minus_first"]["mean"])
    assert delta_zero > 0.25
    assert delta_zero > delta_hist + 0.15


@pytest.mark.parametrize(
    ("learner_name", "sim_name", "initial_state", "persona_source", "valid"),
    [
        ("logistic", "logistic-static", "history_terminal", "full_history", True),
        ("pfa", "pfa", "history_terminal", "full_history", True),
        ("pfa", "pfa", "zero", "full_history", True),
        ("pfa", "pfa", "zero", "first_problem", True),
        ("logistic", "logistic-static", "zero", "full_history", False),
        ("logistic", "logistic-static", "history_terminal", "first_problem", False),
        ("pfa", "pfa", "history_terminal", "first_problem", False),
        ("logistic", "pfa", "zero", "full_history", False),
        ("pfa", "logistic-static", "zero", "full_history", False),
    ],
)
def test_learner_simulator_initial_state_persona_source_combinations(
    learner_name: str,
    sim_name: str,
    initial_state: str,
    persona_source: str,
    valid: bool,
) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=29, n_train_users=36, n_val_users=10, n_test_users=5)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    test = frame[frame.split == "test"].copy()
    model = fit(train, learner=learner_name)
    dynamics = default_dynamics_registry().get(sim_name)
    init_reg = default_initial_state_registry()

    if not valid:
        cfg_dict = _make_pfa_sim_config_dict()
        pfa_sim_dict = cast(dict[str, object], cast(dict[str, object], cfg_dict["rl1"])["pfa_sim"])
        cast(list[dict[str, object]], pfa_sim_dict["scenarios"])[1] = {
            "label": "pfa-main",
            "model": "logistic-baseline" if learner_name == "logistic" else "pfa-global",
            "dynamics": sim_name,
            "role": "primary",
            "initial_state": initial_state,
            "persona_source": persona_source,
        }
        with pytest.raises(ValidationError):
            ExperimentConfig.model_validate(cfg_dict)
        with pytest.raises(ValueError):
            dynamics.validate_model(model)
            init_reg.get(initial_state).validate_dynamics_name(dynamics.name)
            infer_test_profiles_with_summary(
                model, test, persona_source=persona_source, initial_state=initial_state
            )
        return

    res = infer_test_profiles_with_summary(
        model, test, persona_source=persona_source, initial_state=initial_state
    )
    assert len(res.profiles) == 5
    env = LearnerEnv(
        model,
        res.profiles[0],
        [0.0],
        RL1.model_validate(
            {
                "learner": {"name": learner_name},
                "simulator": {"name": sim_name},
                "problems_per_episode": 2,
                "hints": {"sensitivity_scales": [0.0, 1.0]},
            }
        ),
        initial_state=initial_state,
    )
    env.reset(seed=7)
    assert env.cross_successes == 0 if initial_state == "zero" else isinstance(env.cross_successes, int)


def test_pfa_sim_four_scenarios_mixed_lengths_and_rankings(tmp_path: Path) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=31, n_train_users=45, n_val_users=12, n_test_users=6)
    cfg_dict = _make_pfa_sim_config_dict()
    pfa_sim_dict = cast(dict[str, object], cast(dict[str, object], cfg_dict["rl1"])["pfa_sim"])
    pfa_sim_dict["sensitivity_scenarios"] = ["logistic-static-long", "pfa-new"]
    pfa_sim_dict["scenarios"] = [
        {
            "label": "logistic-static",
            "model": "logistic-baseline",
            "dynamics": "logistic-static",
            "role": "control",
            "problems_per_episode": 2,
            "initial_state": "history_terminal",
            "persona_source": "full_history",
            "coefficient_overrides": {},
        },
        {
            "label": "pfa-main",
            "model": "pfa-global",
            "dynamics": "pfa",
            "role": "primary",
            "problems_per_episode": 2,
            "initial_state": "history_terminal",
            "persona_source": "full_history",
            "coefficient_overrides": {"rho": 0.0, "b_w": 0.0},
        },
        {
            "label": "logistic-static-long",
            "model": "logistic-baseline",
            "dynamics": "logistic-static",
            "role": "sensitivity",
            "problems_per_episode": 5,
            "initial_state": "history_terminal",
            "persona_source": "full_history",
            "coefficient_overrides": {},
        },
        {
            "label": "pfa-new",
            "model": "pfa-global",
            "dynamics": "pfa",
            "role": "sensitivity",
            "problems_per_episode": 5,
            "initial_state": "zero",
            "persona_source": "first_problem",
            "coefficient_overrides": {"rho": 0.0, "b_w": 0.0},
        },
    ]
    pfa_sim_dict["ranking_comparisons"] = [
        {"left_scenario": "pfa-new", "right_scenario": "pfa-main"},
        {"left_scenario": "pfa-new", "right_scenario": "logistic-static-long"},
    ]
    cfg = ExperimentConfig.model_validate(cfg_dict)
    deps, store, _ = services(tmp_path)
    run_dir = tmp_path / "new_learner_run"
    run_dir.mkdir()
    metrics, artifact = run_pfa_sim_experiment(
        cfg,
        None,
        run_dir,
        Tracker("rl1", store),
        deps.storage,
        "deadbeef",
        default_registry(),
        clock=deps.clock,
        tables=(attempts, problems),
    )
    sim_json = json.loads((artifact / "pfa_sim.json").read_text(encoding="utf-8"))
    report_md = (artifact / "REPORT.md").read_text(encoding="utf-8")
    assert list(sim_json["scenarios"]) == ["logistic-static", "pfa-main", "logistic-static-long", "pfa-new"]
    assert sim_json["scenarios"]["pfa-new"]["problems_per_episode"] == 5
    assert sim_json["scenarios"]["pfa-new"]["persona_summary"]["n_excluded"] == 0
    assert sim_json["scenarios"]["pfa-new"]["persona_summary"]["initial_s_max"] == 0
    assert len(sim_json["scenarios"]["pfa-main"]["ac_by_problem_order"]["summary"]["NONE"]["problem_orders"]) == 2
    assert len(sim_json["scenarios"]["pfa-new"]["ac_by_problem_order"]["summary"]["NONE"]["problem_orders"]) == 5
    assert "pfa-new_vs_pfa-main" in sim_json["ranking_analysis"]["ranking_comparisons"]
    assert "pfa-new_vs_logistic-static-long" in sim_json["ranking_analysis"]["ranking_comparisons"]
    assert "Kịch bản 2 đề" in report_md and "Kịch bản 5 đề" in report_md
    assert "pfa-new.NONE.order_5.ac_rate.mean" in metrics


def test_legacy_three_scenario_pfa_sim_unchanged_with_default_fields(tmp_path: Path) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=21, n_train_users=45, n_val_users=12, n_test_users=6)
    omitted_cfg = ExperimentConfig.model_validate(_make_pfa_sim_config_dict())
    explicit_dict = _make_pfa_sim_config_dict()
    for scen in cast(list[dict[str, object]], cast(dict[str, object], cast(dict[str, object], explicit_dict["rl1"])["pfa_sim"])["scenarios"]):
        scen["problems_per_episode"] = None
        scen["initial_state"] = "history_terminal"
        scen["persona_source"] = "full_history"
    explicit_cfg = ExperimentConfig.model_validate(explicit_dict)

    deps, store_a, _ = services(tmp_path / "a")
    run_a = tmp_path / "a_run"
    run_a.mkdir()
    _, art_a = run_pfa_sim_experiment(
        omitted_cfg, None, run_a, Tracker("rl1", store_a), deps.storage, "deadbeef", default_registry(), clock=deps.clock, tables=(attempts, problems)
    )

    deps_b, store_b, _ = services(tmp_path / "b")
    run_b = tmp_path / "b_run"
    run_b.mkdir()
    _, art_b = run_pfa_sim_experiment(
        explicit_cfg, None, run_b, Tracker("rl1", store_b), deps_b.storage, "deadbeef", default_registry(), clock=deps_b.clock, tables=(attempts, problems)
    )

    json_a = json.loads((art_a / "pfa_sim.json").read_text(encoding="utf-8"))
    json_b = json.loads((art_b / "pfa_sim.json").read_text(encoding="utf-8"))
    for lbl in ("logistic-static", "pfa-main", "pfa-full"):
        assert json_a["scenarios"][lbl]["main_evaluation"] == json_b["scenarios"][lbl]["main_evaluation"]
        assert json_a["scenarios"][lbl]["ac_by_problem_order"] == json_b["scenarios"][lbl]["ac_by_problem_order"]
    assert json_a["ranking_analysis"]["pfa_main_vs_logistic_static"] == json_b["ranking_analysis"]["pfa_main_vs_logistic_static"]


def test_prior_sample_persona_source_determinism_seed_variance_effort_and_clipping() -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=41, n_train_users=40, n_val_users=10, n_test_users=12)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    test = frame[frame.split == "test"].copy()
    pfa_model = with_coefficients(fit(train, learner="pfa"), {"rho": 0.0, "b_w": 0.0})

    res_a = infer_test_profiles_with_summary(
        pfa_model,
        test,
        persona_source="prior_sample",
        initial_state="zero",
        persona_sample_seed=42,
        dynamics="pfa",
    )
    shuffled_test = test.sample(frac=1.0, random_state=777).reset_index(drop=True)
    res_shuffled = infer_test_profiles_with_summary(
        pfa_model,
        shuffled_test,
        persona_source="prior_sample",
        initial_state="zero",
        persona_sample_seed=42,
        dynamics="pfa",
    )
    res_other_seed = infer_test_profiles_with_summary(
        pfa_model,
        test,
        persona_source="prior_sample",
        initial_state="zero",
        persona_sample_seed=99,
        dynamics="pfa",
    )
    res_first = infer_test_profiles_with_summary(
        pfa_model,
        test,
        persona_source="first_problem",
        initial_state="zero",
        dynamics="pfa",
    )

    assert [p["user_id"] for p in res_a.profiles] == sorted(p["user_id"] for p in res_a.profiles)
    assert res_a.profiles == res_shuffled.profiles
    assert res_a.n_ability_clipped == res_shuffled.n_ability_clipped
    assert [p["ability"] for p in res_a.profiles] != [p["ability"] for p in res_other_seed.profiles]
    assert [p["user_id"] for p in res_a.profiles] == [p["user_id"] for p in res_first.profiles]
    assert res_a.n_excluded_users == res_first.n_excluded_users
    for p_prior, p_first in zip(res_a.profiles, res_first.profiles, strict=True):
        assert p_prior["effort"] == pytest.approx(p_first["effort"], abs=1e-12)
        assert p_prior["initial_cross_successes"] == 0
        assert p_prior["initial_cross_failures"] == 0

    # Large-n empirical SD matches model.ability_sd (~N(0, ability_sd^2)) & clipping is counted explicitly.
    n_large = 2000
    base_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    large_test = pd.DataFrame(
        {
            "user_id": [f"u_{i:04d}" for i in range(n_large)],
            "problem_id": ["p_0"] * n_large,
            "ts": [base_ts + pd.Timedelta(seconds=i) for i in range(n_large)],
            "session_id": [f"s_{i}" for i in range(n_large)],
            "split": ["test"] * n_large,
            "difficulty": [0.0] * n_large,
            "ac": [1] * n_large,
            "failure": [0] * n_large,
            "prior_failures": [0] * n_large,
            "is_first_ac": [True] * n_large,
            "is_meaningful": [False] * n_large,
            "solved_before": [False] * n_large,
        }
    )
    base_pfa = _pfa_model()
    large_model = LearnerModel(
        coefficients=list(base_pfa.coefficients),
        ability_sd=0.85,
        poisson_coefficients=list(base_pfa.poisson_coefficients),
        difficulty_mean=base_pfa.difficulty_mean,
        difficulty_sd=base_pfa.difficulty_sd,
        train_users=[],
        train_rows=100,
        fit_diagnostics={"logistic": {"bounds": {"ability": [-5.0, 5.0]}}},
        learner_name="pfa",
        feature_names=list(base_pfa.feature_names),
    )
    res_large = infer_test_profiles_with_summary(
        large_model,
        large_test,
        persona_source="prior_sample",
        initial_state="zero",
        persona_sample_seed=42,
        dynamics="pfa",
    )
    large_abilities = np.array([float(p["ability"]) for p in res_large.profiles])
    assert float(np.std(large_abilities, ddof=1)) == pytest.approx(0.85, abs=0.06)
    assert abs(float(np.mean(large_abilities))) < 0.06
    assert res_large.n_ability_clipped == 0

    tight_model = LearnerModel(
        coefficients=list(large_model.coefficients),
        ability_sd=1.5,
        poisson_coefficients=list(large_model.poisson_coefficients),
        difficulty_mean=large_model.difficulty_mean,
        difficulty_sd=large_model.difficulty_sd,
        train_users=[],
        train_rows=100,
        fit_diagnostics={"logistic": {"bounds": {"ability": [-1.0, 1.0]}}},
        learner_name="pfa",
        feature_names=list(large_model.feature_names),
    )
    res_clipped = infer_test_profiles_with_summary(
        tight_model,
        large_test.iloc[:500].copy(),
        persona_source="prior_sample",
        initial_state="zero",
        persona_sample_seed=42,
        dynamics="pfa",
    )
    expected_raw = np.random.default_rng(42).normal(0.0, 1.5, size=500)
    expected_clipped = int(np.sum((expected_raw < -1.0) | (expected_raw > 1.0)))
    assert expected_clipped > 100
    assert res_clipped.n_ability_clipped == expected_clipped
    assert all(-1.0 <= float(p["ability"]) <= 1.0 for p in res_clipped.profiles)


@pytest.mark.parametrize(
    ("scenario_payload", "err_match"),
    [
        (
            {
                "label": "bad-prior-hist",
                "model": "pfa-global",
                "dynamics": "pfa",
                "initial_state": "history_terminal",
                "persona_source": "prior_sample",
                "persona_sample_seed": 42,
            },
            "requires initial_state 'zero'",
        ),
        (
            {
                "label": "bad-prior-static-hist",
                "model": "logistic-baseline",
                "dynamics": "logistic-static",
                "initial_state": "history_terminal",
                "persona_source": "prior_sample",
                "persona_sample_seed": 42,
            },
            "requires dynamics 'pfa'",
        ),
        (
            {
                "label": "bad-prior-static-zero",
                "model": "logistic-baseline",
                "dynamics": "logistic-static",
                "initial_state": "zero",
                "persona_source": "prior_sample",
                "persona_sample_seed": 42,
            },
            "requires dynamics 'pfa'",
        ),
        (
            {
                "label": "bad-prior-missing-seed",
                "model": "pfa-global",
                "dynamics": "pfa",
                "initial_state": "zero",
                "persona_source": "prior_sample",
            },
            "requires persona_sample_seed",
        ),
        (
            {
                "label": "bad-full-with-seed",
                "model": "pfa-global",
                "dynamics": "pfa",
                "initial_state": "history_terminal",
                "persona_source": "full_history",
                "persona_sample_seed": 42,
            },
            "only allowed when persona_source == 'prior_sample'",
        ),
        (
            {
                "label": "bad-first-with-seed",
                "model": "pfa-global",
                "dynamics": "pfa",
                "initial_state": "zero",
                "persona_source": "first_problem",
                "persona_sample_seed": 42,
            },
            "only allowed when persona_source == 'prior_sample'",
        ),
        (
            {
                "label": "bad-prior-bool-seed",
                "model": "pfa-global",
                "dynamics": "pfa",
                "initial_state": "zero",
                "persona_source": "prior_sample",
                "persona_sample_seed": True,
            },
            "persona_sample_seed",
        ),
        (
            {
                "label": "bad-prior-neg-seed",
                "model": "pfa-global",
                "dynamics": "pfa",
                "initial_state": "zero",
                "persona_source": "prior_sample",
                "persona_sample_seed": -1,
            },
            "persona_sample_seed",
        ),
    ],
)
def test_prior_sample_pydantic_error_paths(scenario_payload: dict[str, object], err_match: str) -> None:
    with pytest.raises(ValidationError, match=err_match):
        PfaSimScenarioConfig.model_validate(scenario_payload)


def test_prior_sample_domain_error_paths() -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=43, n_train_users=30, n_val_users=8, n_test_users=4)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    test = frame[frame.split == "test"].copy()
    pfa_model = fit(train, learner="pfa")
    logistic_model = fit(train, learner="logistic")

    with pytest.raises(ValueError, match="requires initial_state 'zero'"):
        infer_test_profiles_with_summary(
            pfa_model, test, persona_source="prior_sample", initial_state="history_terminal", persona_sample_seed=42, dynamics="pfa"
        )
    with pytest.raises(ValueError, match="requires dynamics 'pfa'"):
        infer_test_profiles_with_summary(
            pfa_model, test, persona_source="prior_sample", initial_state="zero", persona_sample_seed=42, dynamics="logistic-static"
        )
    with pytest.raises(ValueError, match="persona_sample_seed"):
        infer_test_profiles_with_summary(
            pfa_model, test, persona_source="prior_sample", initial_state="zero", dynamics="pfa"
        )
    with pytest.raises(ValueError, match="only allowed for persona_source 'prior_sample'"):
        infer_test_profiles_with_summary(
            pfa_model, test, persona_source="first_problem", initial_state="zero", persona_sample_seed=42, dynamics="pfa"
        )
    with pytest.raises(ValueError, match="requires a 'pfa' learner model"):
        infer_test_profiles_with_summary(
            logistic_model, test, persona_source="prior_sample", initial_state="zero", persona_sample_seed=42
        )


@pytest.mark.parametrize(
    "bad_diagnostics",
    [
        {},
        {"logistic": {}},
        {"logistic": {"bounds": {}}},
        {"logistic": {"bounds": {"ability": [5.0, 5.0]}}},
        {"logistic": {"bounds": {"ability": [2.0, -2.0]}}},
        {"logistic": {"bounds": {"ability": [float("-inf"), 5.0]}}},
        {"logistic": {"bounds": {"ability": [0.0, float("nan")]}}},
        {"logistic": {"bounds": {"ability": [0.0]}}},
        {"logistic": {"bounds": {"ability": [False, True]}}},
    ],
)
def test_prior_sample_rejects_missing_or_invalid_model_ability_bounds(
    bad_diagnostics: dict[str, object],
) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=49, n_train_users=30, n_val_users=8, n_test_users=4)
    test = prepare(attempts, problems).query("split == 'test'").copy()
    base_pfa = _pfa_model()
    bad_model = LearnerModel(
        coefficients=list(base_pfa.coefficients),
        ability_sd=0.85,
        poisson_coefficients=list(base_pfa.poisson_coefficients),
        difficulty_mean=base_pfa.difficulty_mean,
        difficulty_sd=base_pfa.difficulty_sd,
        train_users=[],
        train_rows=100,
        fit_diagnostics=bad_diagnostics,
        learner_name="pfa",
        feature_names=list(base_pfa.feature_names),
    )
    with pytest.raises(ValueError, match="ability"):
        infer_test_profiles_with_summary(
            bad_model,
            test,
            persona_source="prior_sample",
            initial_state="zero",
            persona_sample_seed=42,
            dynamics="pfa",
        )


_ALL_FOUR_AXIS_COMBINATIONS: list[tuple[str, str, str, str, bool]] = [
    (
        learner,
        sim,
        init_state,
        persona_src,
        (
            (learner == "logistic" and sim == "logistic-static" and init_state == "history_terminal" and persona_src == "full_history")
            or (
                learner == "pfa"
                and sim == "pfa"
                and (
                    (init_state == "history_terminal" and persona_src == "full_history")
                    or (init_state == "zero" and persona_src in {"full_history", "first_problem", "prior_sample"})
                )
            )
        ),
    )
    for learner in ("logistic", "pfa")
    for sim in ("logistic-static", "pfa")
    for init_state in ("history_terminal", "zero")
    for persona_src in ("full_history", "first_problem", "prior_sample")
]


@pytest.mark.parametrize(
    ("learner_name", "sim_name", "initial_state", "persona_source", "valid"),
    _ALL_FOUR_AXIS_COMBINATIONS,
)
def test_all_learner_simulator_initial_state_persona_source_combinations(
    learner_name: str,
    sim_name: str,
    initial_state: str,
    persona_source: str,
    valid: bool,
) -> None:
    assert len(_ALL_FOUR_AXIS_COMBINATIONS) == 24
    attempts, problems = _generate_pfa_synthetic_tables(seed=47, n_train_users=36, n_val_users=10, n_test_users=5)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    test = frame[frame.split == "test"].copy()
    model = fit(train, learner=learner_name)
    dynamics = default_dynamics_registry().get(sim_name)
    init_reg = default_initial_state_registry()
    sample_seed = 42 if persona_source == "prior_sample" else None

    scenario_dict: dict[str, object] = {
        "label": "pfa-main",
        "model": "logistic-baseline" if learner_name == "logistic" else "pfa-global",
        "dynamics": sim_name,
        "role": "primary",
        "initial_state": initial_state,
        "persona_source": persona_source,
    }
    if sample_seed is not None:
        scenario_dict["persona_sample_seed"] = sample_seed

    cfg_dict = _make_pfa_sim_config_dict()
    pfa_sim_dict = cast(dict[str, object], cast(dict[str, object], cfg_dict["rl1"])["pfa_sim"])
    cast(list[dict[str, object]], pfa_sim_dict["scenarios"])[1] = scenario_dict

    if not valid:
        with pytest.raises(ValidationError):
            ExperimentConfig.model_validate(cfg_dict)
        with pytest.raises(ValueError):
            dynamics.validate_model(model)
            init_reg.get(initial_state).validate_dynamics_name(dynamics.name)
            infer_test_profiles_with_summary(
                model,
                test,
                persona_source=persona_source,
                initial_state=initial_state,
                persona_sample_seed=sample_seed,
                dynamics=sim_name,
            )
        return

    ExperimentConfig.model_validate(cfg_dict)
    dynamics.validate_model(model)
    init_reg.get(initial_state).validate_dynamics_name(dynamics.name)
    res = infer_test_profiles_with_summary(
        model,
        test,
        persona_source=persona_source,
        initial_state=initial_state,
        persona_sample_seed=sample_seed,
        dynamics=sim_name,
    )
    assert len(res.profiles) == 5


def test_pfa_sim_prior_learner_config_validates_and_gate_d_fails_fast(tmp_path: Path) -> None:
    loaded = load_config("configs/rl1/pfa-sim-prior-learner.yaml")
    assert loaded.kind == "rl1-pfa-sim"
    assert loaded.rl1 is not None and loaded.rl1.pfa_sim is not None
    sim = loaded.rl1.pfa_sim
    assert [s.label for s in sim.scenarios] == [
        "logistic-static",
        "pfa-main",
        "logistic-static-20",
        "pfa-new",
        "pfa-prior",
    ]
    prior_spec = sim.scenarios[-1]
    assert prior_spec.model == "pfa-global"
    assert prior_spec.dynamics == "pfa"
    assert prior_spec.role == "sensitivity"
    assert prior_spec.problems_per_episode == 20
    assert prior_spec.initial_state == "zero"
    assert prior_spec.persona_source == "prior_sample"
    assert prior_spec.persona_sample_seed == 42
    assert prior_spec.coefficient_overrides == {"rho": 0.0, "b_w": 0.0}
    assert [(p.left_scenario, p.right_scenario) for p in sim.ranking_comparisons] == [
        ("pfa-prior", "pfa-main"),
        ("pfa-prior", "logistic-static-20"),
        ("pfa-prior", "pfa-new"),
    ]
    assert sim.reproducibility is not None
    assert sim.reproducibility.pfa_main_sim is not None
    assert sim.reproducibility.pfa_new_sim is not None
    assert sim.reproducibility.pfa_new_sim.expected_run_id == "230962b7bb074c39b49bd94e332cafa0"

    # End-to-end 5-scenario run with pfa-prior and Gate (d) fail-fast check.
    attempts, problems = _generate_pfa_synthetic_tables(seed=53, n_train_users=45, n_val_users=12, n_test_users=6)
    cfg_dict = _make_pfa_sim_config_dict()
    pfa_sim_dict = cast(dict[str, object], cast(dict[str, object], cfg_dict["rl1"])["pfa_sim"])
    pfa_sim_dict["sensitivity_scenarios"] = ["logistic-static-long", "pfa-new", "pfa-prior"]
    pfa_sim_dict["scenarios"] = [
        {
            "label": "logistic-static",
            "model": "logistic-baseline",
            "dynamics": "logistic-static",
            "role": "control",
            "problems_per_episode": 2,
            "initial_state": "history_terminal",
            "persona_source": "full_history",
            "coefficient_overrides": {},
        },
        {
            "label": "pfa-main",
            "model": "pfa-global",
            "dynamics": "pfa",
            "role": "primary",
            "problems_per_episode": 2,
            "initial_state": "history_terminal",
            "persona_source": "full_history",
            "coefficient_overrides": {"rho": 0.0, "b_w": 0.0},
        },
        {
            "label": "logistic-static-long",
            "model": "logistic-baseline",
            "dynamics": "logistic-static",
            "role": "sensitivity",
            "problems_per_episode": 4,
            "initial_state": "history_terminal",
            "persona_source": "full_history",
            "coefficient_overrides": {},
        },
        {
            "label": "pfa-new",
            "model": "pfa-global",
            "dynamics": "pfa",
            "role": "sensitivity",
            "problems_per_episode": 4,
            "initial_state": "zero",
            "persona_source": "first_problem",
            "coefficient_overrides": {"rho": 0.0, "b_w": 0.0},
        },
        {
            "label": "pfa-prior",
            "model": "pfa-global",
            "dynamics": "pfa",
            "role": "sensitivity",
            "problems_per_episode": 4,
            "initial_state": "zero",
            "persona_source": "prior_sample",
            "persona_sample_seed": 42,
            "coefficient_overrides": {"rho": 0.0, "b_w": 0.0},
        },
    ]
    pfa_sim_dict["ranking_comparisons"] = [
        {"left_scenario": "pfa-prior", "right_scenario": "pfa-main"},
        {"left_scenario": "pfa-prior", "right_scenario": "logistic-static-long"},
        {"left_scenario": "pfa-prior", "right_scenario": "pfa-new"},
    ]
    deps, store, _ = services(tmp_path / "ok")
    ok_dir = tmp_path / "ok_run"
    ok_dir.mkdir()
    metrics, artifact = run_pfa_sim_experiment(
        ExperimentConfig.model_validate(cfg_dict),
        None,
        ok_dir,
        Tracker("rl1", store),
        deps.storage,
        "deadbeef",
        default_registry(),
        clock=deps.clock,
        tables=(attempts, problems),
    )
    sim_json = json.loads((artifact / "pfa_sim.json").read_text(encoding="utf-8"))
    report_md = (artifact / "REPORT.md").read_text(encoding="utf-8")
    assert list(sim_json["scenarios"]) == [
        "logistic-static",
        "pfa-main",
        "logistic-static-long",
        "pfa-new",
        "pfa-prior",
    ]
    assert "l12" in sim_json["notes"]
    assert sim_json["scenarios"]["pfa-prior"]["persona_sample_seed"] == 42
    assert "n_ability_clipped" in sim_json["scenarios"]["pfa-prior"]["persona_summary"]
    assert isinstance(sim_json["scenarios"]["pfa-prior"]["ceiling_flag"], bool)
    assert set(sim_json["ranking_analysis"]["ceiling_flags_at_main_scale"]) == set(sim_json["scenarios"])
    assert "pfa-prior_vs_pfa-new" in sim_json["ranking_analysis"]["ranking_comparisons"]
    assert "pfa-prior.n_ability_clipped" in metrics
    assert "pfa-prior.ceiling_flag" in metrics
    assert "Cờ trần" in report_md
    assert "Clipped" in report_md

    # Gate (d) mismatch fails fast right after pfa-new, before pfa-prior runs.
    logistic_objs = {
        p: float(v["objective"]["mean"])
        for p, v in sim_json["scenarios"]["logistic-static"]["main_evaluation"]["summary"].items()
    }
    pfa_main_objs = {
        p: float(v["objective"]["mean"])
        for p, v in sim_json["scenarios"]["pfa-main"]["main_evaluation"]["summary"].items()
    }
    pfa_sim_dict["reproducibility"] = {
        "pfa_model": {
            "model": "pfa-global",
            "expected_run_id": "efd5c5ca419449e697dfe1c185591304",
            "expected_coefficients": sim_json["fitted_models"]["pfa-global"]["coefficients"],
            "coefficient_tolerance": 1.0e-4,
        },
        "logistic_static_sim": {
            "scenario": "logistic-static",
            "expected_run_id": "a46442aa0d0844dba0cc9f6df38b46cb",
            "scale": 1.0,
            "objective_lambda": 0.1,
            "expected_objectives": logistic_objs,
            "mean_tolerance": 1.0e-5,
        },
        "pfa_main_sim": {
            "scenario": "pfa-main",
            "expected_run_id": "62865d25f9cf405ebc4b2d9a2ed9f2e5",
            "scale": 1.0,
            "objective_lambda": 0.1,
            "expected_objectives": pfa_main_objs,
            "mean_tolerance": 1.0e-5,
        },
        "pfa_new_sim": {
            "scenario": "pfa-new",
            "expected_run_id": "230962b7bb074c39b49bd94e332cafa0",
            "scale": 1.0,
            "objective_lambda": 0.1,
            "expected_objectives": {"NONE": 0.01, "random": 0.01, "heuristic": 0.01, "WHAT": 0.01},
            "mean_tolerance": 1.0e-5,
        },
    }
    deps_d, store_d, _ = services(tmp_path / "gate_d")
    run_d = tmp_path / "gate_d_run"
    run_d.mkdir()
    with pytest.raises(PfaSimReproducibilityError, match="gate \\(d\\)"):
        run_pfa_sim_experiment(
            ExperimentConfig.model_validate(cfg_dict),
            None,
            run_d,
            Tracker("rl1", store_d),
            deps_d.storage,
            "deadbeef",
            default_registry(),
            clock=deps_d.clock,
            tables=(attempts, problems),
        )
    payload_d = json.loads((run_d / "artifact/pfa_sim.json").read_text(encoding="utf-8"))
    assert payload_d["status"] == "FAILED"
    assert payload_d["reproducibility_gates"]["pfa_model"]["passed"] is True
    assert payload_d["reproducibility_gates"]["logistic_static_sim"]["passed"] is True
    assert payload_d["reproducibility_gates"]["pfa_main_sim"]["passed"] is True
    assert payload_d["reproducibility_gates"]["pfa_new_sim"]["passed"] is False
    assert "pfa-prior" not in payload_d["scenarios"]




