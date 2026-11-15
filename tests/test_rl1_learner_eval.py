"""Tests for Stage 2 extended PFA learner, Strategy/Registry, cluster bootstrap, and evaluation."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from gx.blackout import BlackoutGuard, JsonStateStore
from gx.config import RL1, ExperimentConfig, LearnerFitConfig, load_config
from gx.framework.leaderboard import ELIGIBLE_RUN_KINDS
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.ports import Json
from gx.rl1.data import prepare, synthetic
from gx.rl1.env import LearnerEnv, LogisticStaticDynamics, PfaDynamics
from gx.rl1.experiment import RL1Run
from gx.rl1.features import compute_pfa_features
from gx.rl1.learner_eval import (
    LearnerEvalReproducibilityError,
    _ClusterAucIndex,
    run_learner_eval_experiment,
)
from gx.rl1.model import (
    LearnerRegistry,
    LearnerStrategy,
    compute_wald_intervals,
    default_learner_registry,
    fit,
    validate_model,
)
from gx.run import default_executor_registry
from gx.tracking import Tracker
from tests.fakes import FakeClock, FakeSleeper, services

HCM = ZoneInfo("Asia/Ho_Chi_Minh")


class _SimulatedMidBootstrapCrash(RuntimeError):
    """Test-only interruption raised via ResumableState port to verify checkpoint resume."""


class _SpyResumableState:
    """Port adapter delegating to JsonStateStore while recording saves and optional crash."""

    def __init__(self, inner: JsonStateStore, *, fail_at_completed: int | None = None) -> None:
        self.inner = inner
        self.fail_at_completed = fail_at_completed
        self.saved_completed: list[int] = []

    def save_state(self, state: Json) -> None:
        self.inner.save_state(state)
        completed = int(state.get("bootstrap", {}).get("completed_resamples", 0))
        if completed > 0:
            self.saved_completed.append(completed)
        if self.fail_at_completed is not None and completed >= self.fail_at_completed:
            self.fail_at_completed = None
            raise _SimulatedMidBootstrapCrash(f"Interrupted cleanly at resample {completed}")

    def load_state(self) -> Json:
        return self.inner.load_state()

    def is_unit_completed(self, unit_id: str) -> bool:
        return self.inner.is_unit_completed(unit_id)

    def mark_unit_completed(self, unit_id: str, result: Json) -> None:
        self.inner.mark_unit_completed(unit_id, result)


def _make_tables(
    rows: list[tuple[str, str, int, int, str, bool, bool, bool]],
    difficulties: dict[str, float],
    split_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    attempts_rows: list[dict[str, object]] = []
    for (
        user_id,
        problem_id,
        ts_offset_s,
        attempt_no,
        verdict,
        meaningful,
        solved_before,
        first_ac,
    ) in rows:
        attempts_rows.append(
            {
                "user_id": user_id,
                "problem_id": problem_id,
                "ts": base_ts + pd.Timedelta(seconds=ts_offset_s),
                "language": "Python",
                "verdict_group": verdict,
                "attempt_no": attempt_no,
                "is_first_ac": first_ac,
                "solved_before": solved_before,
                "dt_prev_same_problem_s": 0.0 if attempt_no == 1 else 5.0,
                "is_meaningful": meaningful,
                "session_id": f"{user_id}-{problem_id}-0",
                "problem_level": "A",
                "split": (split_map or {}).get(user_id, "train"),
            }
        )
    problems = pd.DataFrame(
        [{"problem_id": pid, "difficulty": float(diff)} for pid, diff in difficulties.items()]
    )
    return pd.DataFrame(attempts_rows), problems


def _generate_pfa_synthetic_tables(
    *,
    seed: int = 7,
    n_train_users: int = 120,
    n_val_users: int = 40,
    n_test_users: int = 10,
    n_problems: int = 8,
    true_gamma: float = 0.75,
    true_rho: float = 0.25,
    true_b_w: float = -0.3,
    true_b0: float = -0.35,
    true_b_d: float = -0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    problem_ids = [f"p{i}" for i in range(n_problems)]
    difficulties = np.linspace(-1.2, 1.2, n_problems)
    problems = pd.DataFrame({"problem_id": problem_ids, "difficulty": difficulties})
    diff_mean = float(np.mean(difficulties))
    diff_sd = float(np.std(difficulties))

    base_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    rows: list[dict[str, object]] = []
    splits = (
        [("train", i) for i in range(n_train_users)]
        + [("val", n_train_users + i) for i in range(n_val_users)]
        + [("test", n_train_users + n_val_users + i) for i in range(n_test_users)]
    )
    for split, uidx in splits:
        uid = f"u{uidx}"
        ability = float(rng.normal(0.0, 0.8))
        ts_cursor = 0
        solved_count = 0
        cross_failures = 0
        for prob_idx in rng.permutation(n_problems):
            pid = problem_ids[int(prob_idx)]
            std_diff = (float(difficulties[int(prob_idx)]) - diff_mean) / diff_sd
            for attempt_no in range(1, 5):
                within_failures = attempt_no - 1
                ts_cursor += 10
                logit = (
                    true_b0
                    + ability
                    + true_b_d * std_diff
                    + true_gamma * float(np.log1p(solved_count))
                    + true_rho * float(np.log1p(cross_failures))
                    + true_b_w * float(np.log1p(within_failures))
                )
                ac = int(rng.random() < float(expit(logit)))
                rows.append(
                    {
                        "user_id": uid,
                        "problem_id": pid,
                        "ts": base_ts + pd.Timedelta(seconds=ts_cursor),
                        "language": "Python",
                        "verdict_group": "AC" if ac else "ERR",
                        "attempt_no": attempt_no,
                        "is_first_ac": bool(ac == 1),
                        "solved_before": False,
                        "dt_prev_same_problem_s": 0.0 if attempt_no == 1 else 10.0,
                        "is_meaningful": True,
                        "session_id": f"{uid}-{pid}-0",
                        "problem_level": "A",
                        "split": split,
                    }
                )
                if ac == 1:
                    solved_count += 1
                    break
                cross_failures += 1
    return pd.DataFrame(rows), problems


def _eval_config_dict(
    *,
    resamples: int = 80,
    chunk_size: int = 40,
    seed: int = 42,
    b_d_bounds: tuple[float, float] = (-5.0, 0.0),
    gamma_bounds: tuple[float, float] = (-2.0, 2.0),
    reproducibility: dict[str, object] | None = None,
) -> Json:
    payload: Json = {
        "module": "rl1",
        "name": "test-learner-eval",
        "kind": "rl1-learner-eval",
        "seed": 42,
        "dataset": {"source": "synthetic"},
        "hub": {"publish": False},
        "rl1": {
            "learner_eval": {
                "models": [
                    {
                        "label": "logistic-baseline",
                        "learner": "logistic",
                        "report_only": False,
                        "fit": {
                            "logistic_max_iterations": 1000,
                            "ftol": 1e-10,
                            "intercept_bounds": [-8.0, 8.0],
                            "b_d_bounds": list(b_d_bounds),
                            "b_a_bounds": [0.0, 2.0],
                            "ability_bounds": [-5.0, 5.0],
                        },
                    },
                    {
                        "label": "logistic-relaxed",
                        "learner": "logistic",
                        "report_only": True,
                        "fit": {
                            "logistic_max_iterations": 1000,
                            "ftol": 1e-10,
                            "intercept_bounds": [-8.0, 8.0],
                            "b_d_bounds": list(b_d_bounds),
                            "b_a_bounds": [-2.0, 2.0],
                            "ability_bounds": [-5.0, 5.0],
                        },
                    },
                    {
                        "label": "pfa-global",
                        "learner": "pfa",
                        "report_only": False,
                        "fit": {
                            "logistic_max_iterations": 1000,
                            "ftol": 1e-10,
                            "intercept_bounds": [-8.0, 8.0],
                            "b_d_bounds": list(b_d_bounds),
                            "gamma_bounds": list(gamma_bounds),
                            "rho_bounds": [-2.0, 2.0],
                            "b_w_bounds": [-2.0, 2.0],
                            "ability_bounds": [-5.0, 5.0],
                        },
                    },
                ],
                "primary_comparison": {
                    "candidate_model": "pfa-global",
                    "baseline_model": "logistic-baseline",
                    "report_models": ["logistic-relaxed"],
                    "min_delta_auc": 0.010,
                    "ci_level": 0.95,
                    "bootstrap": {
                        "paired": True,
                        "cluster_by": "user_id",
                        "split": "val",
                        "resamples": resamples,
                        "seed": seed,
                        "chunk_size": chunk_size,
                    },
                },
                "learning_criterion": {
                    "model": "pfa-global",
                    "parameter": "gamma",
                    "ci_level": 0.95,
                    "min_lower_bound": 0.0,
                },
            }
        },
    }
    if reproducibility is not None:
        payload["rl1"]["learner_eval"]["reproducibility"] = reproducibility
    return payload


def test_pfa_features_no_future_leakage_and_order_invariance() -> None:
    early_rows = [
        ("u0", "p0", 10, 1, "ERR", True, False, False),
        ("u0", "p0", 20, 2, "AC", True, False, True),
        ("u0", "p1", 30, 1, "ERR", True, False, False),
    ]
    future_rows = early_rows + [
        ("u0", "p1", 40, 2, "AC", True, False, True),
        ("u0", "p2", 50, 1, "ERR", True, False, False),
        ("u0", "p2", 60, 2, "AC", True, False, True),
    ]
    diffs = {"p0": 0.3, "p1": 0.5, "p2": 0.7}
    split_map = {"u0": "train", "u1": "val", "u2": "test"}
    base_extra = [
        ("u1", "p0", 10, 1, "AC", True, False, True),
        ("u2", "p0", 10, 1, "ERR", True, False, False),
    ]
    early_df = prepare(*_make_tables(early_rows + base_extra, diffs, split_map))
    full_df = prepare(*_make_tables(future_rows + base_extra, diffs, split_map))

    pfa_early = compute_pfa_features(early_df)
    pfa_full = compute_pfa_features(full_df)

    # First 3 rows for u0 must remain invariant when future rows are added.
    u0_early = early_df[early_df.user_id == "u0"]
    u0_full = full_df[(full_df.user_id == "u0") & (full_df.ts <= u0_early.ts.max())]
    idx_early = u0_early.index
    idx_full = u0_full.index
    early_pos = early_df.index.get_indexer(idx_early)
    full_pos = full_df.index.get_indexer(idx_full)
    np.testing.assert_array_equal(
        pfa_early.prior_cross_successes[early_pos],
        pfa_full.prior_cross_successes[full_pos],
    )
    np.testing.assert_array_equal(
        pfa_early.prior_cross_failures[early_pos],
        pfa_full.prior_cross_failures[full_pos],
    )
    np.testing.assert_array_equal(
        pfa_early.prior_within_failures[early_pos],
        pfa_full.prior_within_failures[full_pos],
    )

    # Shuffling input rows must preserve aligned feature values for every original row index.
    shuffled = full_df.sample(frac=1.0, random_state=9)
    pfa_shuffled = compute_pfa_features(shuffled)
    realigned = [list(shuffled.index).index(idx) for idx in full_df.index]
    np.testing.assert_array_equal(
        pfa_shuffled.prior_cross_successes[realigned], pfa_full.prior_cross_successes
    )
    np.testing.assert_array_equal(
        pfa_shuffled.prior_cross_failures[realigned], pfa_full.prior_cross_failures
    )
    np.testing.assert_array_equal(
        pfa_shuffled.prior_within_failures[realigned], pfa_full.prior_within_failures
    )

    with pytest.raises(ValueError, match="empty"):
        compute_pfa_features(early_df.iloc[0:0])
    with pytest.raises(ValueError, match="prepare"):
        compute_pfa_features(early_df.drop(columns=["prior_failures"]))


def test_pfa_features_equal_timestamp_tie_rule_and_counts() -> None:
    rows = [
        # Identical timestamp t=10 across p0 and p1 for u0 (with 2 attempts on p1 at t=10).
        ("u0", "p0", 10, 1, "AC", False, False, True),
        ("u0", "p1", 10, 1, "ERR", True, False, False),
        ("u0", "p1", 10, 2, "ERR", True, False, False),
        # Strictly later event t=20 on p2 sees all strictly earlier t=10 events.
        ("u0", "p2", 20, 1, "AC", True, False, True),
        # User u3 has multiple attempts at t=10 on the SAME problem only -> NOT a cross-problem tie.
        ("u3", "p0", 10, 1, "ERR", True, False, False),
        ("u3", "p0", 10, 2, "AC", True, False, True),
        ("u1", "p0", 10, 1, "AC", True, False, True),
        ("u2", "p0", 10, 1, "ERR", True, False, False),
    ]
    df = prepare(
        *_make_tables(
            rows,
            {"p0": 0.2, "p1": 0.4, "p2": 0.6},
            {"u0": "train", "u3": "train", "u1": "val", "u2": "test"},
        )
    ).reset_index(drop=True)
    pfa = compute_pfa_features(df)

    by_key: dict[tuple[str, str, int], int] = {
        (
            str(df["user_id"].iloc[pos]),
            str(df["problem_id"].iloc[pos]),
            int(df["attempt_no"].iloc[pos]),
        ): pos
        for pos in range(len(df))
    }
    # At t=10 across p0 & p1: strictly ts < ts excludes both problems from each other's s / f_cross.
    assert pfa.prior_cross_successes[by_key[("u0", "p0", 1)]] == 0.0
    assert pfa.prior_cross_failures[by_key[("u0", "p0", 1)]] == 0.0
    assert pfa.prior_cross_successes[by_key[("u0", "p1", 1)]] == 0.0
    assert pfa.prior_cross_failures[by_key[("u0", "p1", 1)]] == 0.0
    assert pfa.prior_cross_successes[by_key[("u0", "p1", 2)]] == 0.0
    assert pfa.prior_cross_failures[by_key[("u0", "p1", 2)]] == 0.0
    # f_within still preserves prior_failures along attempt_no.
    assert pfa.prior_within_failures[by_key[("u0", "p1", 1)]] == 0.0
    assert pfa.prior_within_failures[by_key[("u0", "p1", 2)]] == 1.0

    # At t=20 on p2: counts t=10 AC on p0 (s=1) and both t=10 meaningful failures on p1 (f_cross=2).
    assert pfa.prior_cross_successes[by_key[("u0", "p2", 1)]] == 1.0
    assert pfa.prior_cross_failures[by_key[("u0", "p2", 1)]] == 2.0
    assert pfa.prior_within_failures[by_key[("u0", "p2", 1)]] == 0.0

    # Train ties: exactly the 3 rows at t=10 across p0 & p1 for u0.
    train_df = df[df.split == "train"]
    train_ties = compute_pfa_features(train_df).ties
    assert train_ties.total_rows == 6
    assert train_ties.rows_with_same_ts_other_problem == 3
    assert train_ties.share == pytest.approx(0.5)


def test_pfa_recovers_positive_gamma_and_schur_wald_ci_covers_truth(tmp_path: Path) -> None:
    true_gamma = 0.75
    attempts, problems = _generate_pfa_synthetic_tables(seed=17, true_gamma=true_gamma)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()

    settings = LearnerFitConfig(logistic_max_iterations=1000, ftol=1e-10)
    model = fit(train, settings, learner="pfa")
    assert model.learner_name == "pfa"
    assert model.feature_names == ["intercept", "standardized_difficulty", "gamma", "rho", "b_w"]

    diag = model.fit_diagnostics["logistic"]
    strategy = default_learner_registry().get("pfa")
    coeff_map = dict(zip(model.feature_names, model.coefficients, strict=True))
    wald = compute_wald_intervals(
        coeff_map,
        strategy.feature_bounds(settings),
        diag["parameter_at_bound"],
        diag["wald_se_schur"],
        ci_level=0.95,
        converged=bool(diag["success"]),
    )
    assert wald.valid is True
    assert wald.intervals is not None
    gamma_lo, gamma_hi = wald.intervals["gamma"]
    assert coeff_map["gamma"] > 0.0
    assert gamma_lo > 0.0
    assert gamma_lo <= true_gamma <= gamma_hi

    cfg = ExperimentConfig.model_validate(_eval_config_dict(resamples=60, chunk_size=30))
    deps, store, _ = services(tmp_path)
    tracker = Tracker("rl1", store)
    metrics, artifact = run_learner_eval_experiment(
        cfg,
        None,
        tmp_path,
        tracker,
        deps.storage,
        git_sha="b" * 40,
        clock=deps.clock,
        tables=(attempts, problems),
    )
    payload = json.loads((artifact / "learner_eval.json").read_text(encoding="utf-8"))
    assert payload["verdicts"]["L5"]["verdict"] == "đạt"
    assert payload["verdicts"]["L5"]["passed"] is True
    assert metrics["l5.passed"] == 1.0
    assert metrics["l5.ci_valid"] == 1.0


def test_l5_indeterminate_when_pfa_parameter_hits_bound(tmp_path: Path) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=19, true_gamma=0.75)
    # Tight upper bound gamma <= 0.05 pins gamma; tight b_d bound [-0.01, 0.0] pins another global param.
    for tight_gamma, tight_bd, label in (
        ((-2.0, 0.05), (-5.0, 0.0), "gamma"),
        ((-2.0, 2.0), (-0.01, 0.0), "bd"),
    ):
        cfg = ExperimentConfig.model_validate(
            _eval_config_dict(
                resamples=20,
                chunk_size=20,
                gamma_bounds=tight_gamma,
                b_d_bounds=tight_bd,
            )
        )
        sub_dir = tmp_path / label
        deps, store, _ = services(sub_dir)
        tracker = Tracker("rl1", store)
        metrics, artifact = run_learner_eval_experiment(
            cfg,
            None,
            sub_dir,
            tracker,
            deps.storage,
            git_sha="c" * 40,
            clock=deps.clock,
            tables=(attempts, problems),
        )
        payload = json.loads((artifact / "learner_eval.json").read_text(encoding="utf-8"))
        l5 = payload["verdicts"]["L5"]
        assert l5["ci_valid"] is False
        assert l5["ci_95"] is None
        assert l5["verdict"] == "không xác định"
        assert l5["passed"] is False
        assert metrics["l5.passed"] == 0.0
        assert metrics["l5.ci_valid"] == 0.0


def test_learner_registry_selection_custom_strategy_and_unknown_error(tmp_path: Path) -> None:
    class _InterceptOnlyStrategy:
        @property
        def name(self) -> str:
            return "intercept-only"

        @property
        def feature_names(self) -> tuple[str, ...]:
            return ("intercept",)

        def feature_bounds(
            self, settings: LearnerFitConfig
        ) -> tuple[tuple[str, tuple[float, float]], ...]:
            return (("intercept", settings.intercept_bounds),)

        def format_bounds(self, settings: LearnerFitConfig) -> Json:
            return {"intercept": list(settings.intercept_bounds)}

        def bound_flag_aliases(self) -> Mapping[str, str]:
            return {}

        def design_matrix(
            self, frame: pd.DataFrame, difficulty_mean: float, difficulty_sd: float
        ) -> NDArray[np.float64]:
            return np.ones((len(frame), 1), dtype=np.float64)

    reg: LearnerRegistry = default_learner_registry()
    assert reg.names() == ["logistic", "pfa"]
    with pytest.raises(ValueError, match="Unknown learner model"):
        reg.get("nonexistent")
    with pytest.raises(ValueError, match="Duplicate learner model"):
        reg.register_strategy(default_learner_registry().get("logistic"))

    custom_strategy: LearnerStrategy = _InterceptOnlyStrategy()
    reg.register_strategy(custom_strategy)

    attempts, problems = synthetic(seed=7, users=30, problems_count=6)
    frame = prepare(attempts, problems)
    custom_model = fit(
        frame[frame.split == "train"],
        LearnerFitConfig(logistic_max_iterations=200),
        learner="intercept-only",
        registry=reg,
    )
    assert len(custom_model.coefficients) == 1
    custom_val = validate_model(custom_model, frame[frame.split == "val"], registry=reg)
    assert "val_auc" in custom_val

    # Verify YAML rl1.learner.name + matched rl1.simulator.name selects pfa cleanly inside RL1Run.
    deps, _, _ = services(tmp_path)
    pfa_yaml_cfg = ExperimentConfig.model_validate(
        {
            "module": "rl1",
            "name": "rl1-pfa-smoke",
            "kind": "rl1",
            "seed": 7,
            "dataset": {"source": "synthetic"},
            "hub": {"publish": False},
            "rl1": {
                "learner": {"name": "pfa"},
                "simulator": {"name": "pfa"},
                "learner_fit": {"logistic_max_iterations": 400},
                "policies": [{"name": "NONE"}, {"name": "WHAT"}],
                "problems_per_episode": 3,
                "max_meaningful_failures": 4,
                "max_decisions_per_problem": 6,
            },
        }
    )
    from gx.rl1.policies import default_registry

    run_dir = tmp_path / "rl1_pfa_run"
    deps.storage.mkdir(run_dir)
    tracker = Tracker("rl1", deps.store)
    RL1Run(deps, default_registry(2), learner_registry=reg).work(
        pfa_yaml_cfg, None, run_dir, tracker
    )
    saved_model = json.loads(
        (run_dir / "artifact" / "learner_model.json").read_text(encoding="utf-8")
    )
    assert saved_model["learner_name"] == "pfa"
    assert len(saved_model["coefficients"]) == 5


def test_rl1_rejects_learner_simulator_mismatch_and_pfa_model_in_logistic_env() -> None:
    with pytest.raises(ValidationError, match="requires simulator 'pfa'"):
        RL1.model_validate({"learner": {"name": "pfa"}})

    with pytest.raises(ValidationError, match="requires simulator 'pfa'"):
        ExperimentConfig.model_validate(
            {
                "module": "rl1",
                "name": "bad-pfa-sim",
                "kind": "rl1",
                "dataset": {"source": "synthetic"},
                "rl1": {
                    "learner": {"name": "pfa"},
                    "simulator": {"name": "logistic-static"},
                },
            }
        )

    with pytest.raises(ValidationError, match="requires simulator 'logistic-static'"):
        RL1.model_validate({"learner": {"name": "logistic"}, "simulator": {"name": "pfa"}})

    attempts, problems = synthetic(seed=7, users=30, problems_count=6)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"]
    pfa_model = fit(train, LearnerFitConfig(logistic_max_iterations=200), learner="pfa")
    logistic_model = fit(train, LearnerFitConfig(logistic_max_iterations=200), learner="logistic")

    with pytest.raises(ValueError, match="logistic model coefficients"):
        LogisticStaticDynamics().validate_model(pfa_model)

    with pytest.raises(ValueError, match="logistic model coefficients"):
        LearnerEnv(
            pfa_model,
            {"user_id": "u", "ability": 0.0, "effort": 1.0},
            [0.0],
            RL1(),
            dynamics=LogisticStaticDynamics(),
        )

    with pytest.raises(ValueError, match="PFA model coefficients"):
        PfaDynamics().validate_model(logistic_model)


def test_learner_eval_config_validation_and_leaderboard_exclusion() -> None:
    assert "rl1-learner-eval" not in ELIGIBLE_RUN_KINDS
    resolved = load_config("configs/rl1/learner-eval.yaml")
    assert resolved.kind == "rl1-learner-eval"
    assert resolved.rl1 is not None and resolved.rl1.learner_eval is not None
    assert [m.label for m in resolved.rl1.learner_eval.models] == [
        "logistic-baseline",
        "logistic-relaxed",
        "pfa-global",
    ]
    assert resolved.rl1.learner_eval.primary_comparison.min_delta_auc == pytest.approx(0.010)
    assert resolved.rl1.learner_eval.primary_comparison.bootstrap.resamples == 1000
    assert resolved.rl1.learner_eval.primary_comparison.bootstrap.seed == 42

    base = _eval_config_dict()
    for path_keys in (
        ("rl1", "learner_eval", "primary_comparison", "min_delta_auc"),
        ("rl1", "learner_eval", "primary_comparison", "ci_level"),
        ("rl1", "learner_eval", "primary_comparison", "bootstrap", "resamples"),
        ("rl1", "learner_eval", "primary_comparison", "bootstrap", "seed"),
        ("rl1", "learner_eval", "learning_criterion", "ci_level"),
        ("rl1", "learner_eval", "learning_criterion", "min_lower_bound"),
    ):
        broken = copy.deepcopy(base)
        target = broken
        for key in path_keys[:-1]:
            target = target[key]
        del target[path_keys[-1]]
        with pytest.raises(ValidationError):
            ExperimentConfig.model_validate(broken)

    # Production HF config must require reproducibility guard.
    hf_no_repro = copy.deepcopy(base)
    hf_no_repro["dataset"] = {
        "source": "hf",
        "repo": "guidelet/rl1-snapshot-v1",
        "revision": "1d0ac361ed52887ed863234c00b390dc7a4dcd13",
    }
    with pytest.raises(ValidationError, match="reproducibility"):
        ExperimentConfig.model_validate(hf_no_repro)


def test_baseline_reproducibility_mismatch_marks_run_failed(tmp_path: Path) -> None:
    cfg = _eval_config_dict(
        resamples=20,
        chunk_size=10,
        reproducibility={
            "model": "logistic-baseline",
            "expected_run_id": "a46442aa0d0844dba0cc9f6df38b46cb",
            "expected_val_auc": 0.6756155336541028,
            "val_auc_tolerance": 1e-5,
            "expected_coefficients": {
                "intercept": 0.5580597629880668,
                "standardized_difficulty": -0.7278121007450578,
                "log1p_prior_failures": 0.0,
            },
            "coefficient_tolerance": 1e-4,
        },
    )
    cfg_path = tmp_path / "mismatch_eval.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    deps, store, _ = services(tmp_path)
    executor = default_executor_registry().create(ExperimentConfig.model_validate(cfg), deps)
    with pytest.raises(LearnerEvalReproducibilityError, match="reproducibility check failed"):
        executor.run(cfg_path, allow_dirty=True)

    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0].status == "FAILED"
    eval_artifacts = [p for p in store.artifacts if p.name == "learner_eval.json"]
    assert len(eval_artifacts) == 1
    payload = json.loads(eval_artifacts[0].read_text(encoding="utf-8"))
    assert payload["status"] == "FAILED"
    assert payload["reproducibility_check"]["passed"] is False
    assert payload["reproducibility_check"]["failure_reasons"]


def test_fast_cluster_auc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(11)
    user_ids = np.array([f"u{i // 7}" for i in range(70)])
    _, user_index = np.unique(user_ids, return_inverse=True)
    n_users = int(user_index.max()) + 1
    y = rng.integers(0, 2, size=70).astype(np.float64)
    # Deliberately introduce duplicate scores to verify tie-handling equivalence.
    preds = rng.choice(
        np.array([0.1, 0.25, 0.5, 0.5, 0.85, 0.9], dtype=np.float64), size=70
    ).astype(np.float64)
    index = _ClusterAucIndex(user_index, n_users, y, preds)

    for _ in range(10):
        weights = np.bincount(rng.integers(0, n_users, size=n_users), minlength=n_users)
        rep_y = np.concatenate([np.tile(y[user_index == u], weights[u]) for u in range(n_users)])
        rep_p = np.concatenate(
            [np.tile(preds[user_index == u], weights[u]) for u in range(n_users)]
        )
        if len(np.unique(rep_y)) < 2:
            continue
        expected_auc = float(roc_auc_score(rep_y, rep_p))
        assert index.auc(weights) == pytest.approx(expected_auc, abs=1e-12)


def test_cluster_bootstrap_deterministic_and_mid_bootstrap_resume_identical(tmp_path: Path) -> None:
    attempts, problems = _generate_pfa_synthetic_tables(seed=23, true_gamma=0.6)
    cfg = ExperimentConfig.model_validate(_eval_config_dict(resamples=50, chunk_size=20, seed=42))
    cfg_other_seed = ExperimentConfig.model_validate(
        _eval_config_dict(resamples=50, chunk_size=20, seed=99)
    )

    def _run_uninterrupted(run_name: str, experiment_cfg: ExperimentConfig) -> Json:
        sub = tmp_path / run_name
        deps, store, _ = services(sub)
        tracker = Tracker("rl1", store)
        _, artifact = run_learner_eval_experiment(
            experiment_cfg,
            None,
            sub,
            tracker,
            deps.storage,
            git_sha="d" * 40,
            clock=deps.clock,
            state_store=JsonStateStore(sub / "learner_eval_state.json"),
            tables=(attempts, problems),
        )
        raw = json.loads((artifact / "learner_eval.json").read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        return raw

    full_a = _run_uninterrupted("full_a", cfg)
    full_b = _run_uninterrupted("full_b", cfg)
    full_other_seed = _run_uninterrupted("full_other", cfg_other_seed)
    assert full_a["comparisons"] == full_b["comparisons"]
    assert (
        full_a["comparisons"]["primary"]["bootstrap"]["ci_lower"]
        != full_other_seed["comparisons"]["primary"]["bootstrap"]["ci_lower"]
    )

    # Interrupted mid-bootstrap at chunk 1 (20 of 50) + BlackoutGuard checkpoint during resume.
    resume_dir = tmp_path / "resumed"
    deps_r, store_r, _ = services(resume_dir)
    reg = load_host_registry(Path("configs/hosts.yaml"))
    a6000 = reg.get("a6000")
    policy = BlackoutPolicy(reg)
    # Place clock inside blackout window after chunk 1 via resume run to verify BlackoutGuard integration.
    clock_1 = FakeClock(datetime(2026, 11, 11, 1, 0, 0, tzinfo=HCM))
    sleeper_1 = FakeSleeper(clock_1)
    tracker_1 = Tracker("rl1", store_r)
    guard_1 = BlackoutGuard(
        a6000, policy, clock_1, sleeper_1, tracking=store_r, run_id=tracker_1.run_id
    )
    spy_state_1 = _SpyResumableState(
        JsonStateStore(resume_dir / "learner_eval_state.json"),
        fail_at_completed=20,
    )
    with pytest.raises(_SimulatedMidBootstrapCrash, match="20"):
        run_learner_eval_experiment(
            cfg,
            None,
            resume_dir,
            tracker_1,
            deps_r.storage,
            git_sha="d" * 40,
            clock=clock_1,
            guard=guard_1,
            state_store=spy_state_1,
            tables=(attempts, problems),
        )
    saved_state = json.loads((resume_dir / "learner_eval_state.json").read_text(encoding="utf-8"))
    assert set(saved_state["fitted_models"]) == {
        "logistic-baseline",
        "logistic-relaxed",
        "pfa-global",
    }
    assert saved_state["bootstrap"]["completed_resamples"] == 20

    # Resume at 05:45 HCM (inside A6000 blackout margin) -> BlackoutGuard pauses, reloads state, finishes 20..50.
    clock_2 = FakeClock(datetime(2026, 11, 11, 5, 45, 0, tzinfo=HCM))
    sleeper_2 = FakeSleeper(clock_2)
    tracker_2 = Tracker("rl1", store_r)
    guard_2 = BlackoutGuard(
        a6000, policy, clock_2, sleeper_2, tracking=store_r, run_id=tracker_2.run_id
    )
    spy_state_2 = _SpyResumableState(JsonStateStore(resume_dir / "learner_eval_state.json"))
    _, resume_artifact = run_learner_eval_experiment(
        cfg,
        None,
        resume_dir,
        tracker_2,
        deps_r.storage,
        git_sha="d" * 40,
        clock=clock_2,
        guard=guard_2,
        state_store=spy_state_2,
        tables=(attempts, problems),
    )
    resumed_payload = json.loads(
        (resume_artifact / "learner_eval.json").read_text(encoding="utf-8")
    )
    assert spy_state_2.saved_completed == [40, 40, 50]
    assert sum(sleeper_2.calls) > 0
    assert resumed_payload["comparisons"] == full_a["comparisons"]
    assert resumed_payload["verdicts"]["L4"] == full_a["verdicts"]["L4"]
    assert resumed_payload["verdicts"]["L5"] == full_a["verdicts"]["L5"]
    # Verify clock didn't drift earlier than 12:00 when resuming inside blackout window.
    assert clock_2.now() >= datetime(2026, 11, 11, 12, 0, 0, tzinfo=HCM)
