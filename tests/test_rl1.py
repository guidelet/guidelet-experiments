import json

import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env
from pydantic import ValidationError

from gx.config import (
    RL1,
    DifficultySpec,
    ExperimentConfig,
    HintEffects,
    LearnerFitConfig,
    SnapshotUploadConfig,
)
from gx.rl1.data import describe_train, prepare, synthetic, validate
from gx.rl1.difficulty import default_difficulty_registry
from gx.rl1.env import LearnerEnv
from gx.rl1.evaluation import evaluate, sensitivity
from gx.rl1.experiment import run_experiment
from gx.rl1.manifests import declared_rows
from gx.rl1.model import LearnerFitError, fit, infer_test_profiles, validate_model
from gx.rl1.policies import HeuristicPolicy, RandomPolicy, default_registry
from gx.rl1.upload import upload_snapshot
from gx.tracking import Tracker
from tests.fakes import FakeHub, FakeStorage, FakeStore


@pytest.fixture(scope="module")
def fixture():
    attempts, problems = synthetic(seed=7, users=30)
    frame = prepare(attempts, problems)
    model = fit(frame[frame.split == "train"])
    test = frame[frame.split == "test"]
    return attempts, problems, frame, model, infer_test_profiles(model, test)


def test_split_leakage_rejected(fixture):
    attempts, problems, *_ = fixture
    bad = pd.concat([attempts, attempts.iloc[[0]].assign(split="test")])
    with pytest.raises(ValueError, match="leakage"):
        validate(bad, problems)


def test_train_boundary_and_validation(fixture):
    _, _, frame, model, _ = fixture
    with pytest.raises(ValueError, match="only fit train"):
        fit(frame)
    metrics = validate_model(model, frame[frame.split == "val"])
    assert 0 <= metrics["val_auc"] <= 1
    assert metrics["val_log_likelihood"] < 0
    assert set(model.train_users) == set(frame.loc[frame.split == "train", "user_id"])
    changed = frame.copy()
    changed.loc[changed.split != "train", "ac"] = 1
    assert fit(changed[changed.split == "train"]).to_dict() == model.to_dict()


def test_ac_rows_retained_when_not_meaningful(fixture):
    attempts, _, frame, *_ = fixture
    assert frame.ac.sum() == attempts.is_first_ac.sum()
    assert (frame.loc[frame.ac == 1, "failure"] == 0).all()


def make_env(fixture, settings=None):
    _, problems, _, model, profiles = fixture
    return LearnerEnv(model, profiles[0], problems.difficulty.tolist(), settings or RL1())


def trajectory(env, seed):
    observation, _ = env.reset(seed=seed)
    result = [observation]
    done = False
    policy = HeuristicPolicy()
    while not done:
        observation, reward, done, truncated, info = env.step(policy.action(observation))
        result.append((observation, reward, done, truncated, info))
    return result


def test_reproducible(fixture):
    assert trajectory(make_env(fixture), 123) == trajectory(make_env(fixture), 123)


def test_gym_api(fixture):
    check_env(make_env(fixture), skip_render_check=True)


@pytest.mark.parametrize("action", [-1, 5, "WHAT", 0.5, None])
def test_invalid_action(fixture, action):
    env = make_env(fixture)
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step(action)


def test_episode_termination(fixture):
    settings = RL1(problems_per_episode=2, max_decisions_per_problem=1)
    env = make_env(fixture, settings)
    env.reset(seed=42)
    assert not env.step(0)[2]
    assert env.step(0)[2]
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)


def test_heuristic_escalation_and_reset():
    policy = HeuristicPolicy(k=2)
    assert [policy.action({"meaningful_failures": n}) for n in range(11)] == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        4,
        4,
        4,
    ]
    assert policy.action({"meaningful_failures": 0, "last_ac": 1}) == 0


def test_evaluation_three_seeds_and_sensitivity(fixture):
    _, problems, _, model, profiles = fixture
    settings = RL1(problems_per_episode=2, hints=HintEffects(sensitivity_scales=[0, 1]))
    reg = default_registry(settings.heuristic_k)
    result = evaluate(model, profiles[:2], problems.difficulty, settings, reg)
    assert len(result["per_seed"]) == 12
    for row in result["per_seed"]:
        assert row["ac_rate"] + row["dropout_rate"] == pytest.approx(1)
    for metrics in result["summary"].values():
        assert metrics["ac_rate"]["n_seeds"] == 3
    sens = sensitivity(model, profiles[:2], problems.difficulty, settings, reg)
    assert set(sens["scales"]) == {"0.0", "1.0"}
    assert isinstance(sens["ranking_changed"], bool)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seeds": [1, 2]},
        {"actions": ["NONE", "WHAT"]},
        {"attempts_file": "../secret.csv"},
    ],
)
def test_config_invalid_rl1(kwargs):
    with pytest.raises(ValidationError):
        RL1(**kwargs)


def test_descriptive_train_ignores_test(fixture):
    _, _, frame, *_ = fixture
    expected = describe_train(frame)
    frame = frame.copy()
    frame.loc[frame.split == "test", "dt_prev_same_problem_s"] = 1e12
    assert describe_train(frame) == expected


def test_uploader_checks_rows_before_network(fixture, tmp_path):
    attempts, problems, *_ = fixture
    attempts.to_parquet(tmp_path / "attempts.parquet", index=False)
    problems.to_parquet(tmp_path / "problems.parquet", index=False)
    manifest = {"row_counts": {"attempts": len(attempts) + 1, "problems": len(problems)}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    hub = FakeHub()
    estimator = default_difficulty_registry().create(DifficultySpec())
    with pytest.raises(ValueError, match="Row count mismatch"):
        upload_snapshot(
            tmp_path,
            hub=hub,
            estimator=estimator,
            settings=SnapshotUploadConfig(attempts_file="attempts.parquet"),
        )
    assert not hub.publications


def test_uploader_publishes_private(fixture, tmp_path):
    attempts, problems, *_ = fixture
    attempts.to_parquet(tmp_path / "attempts.parquet", index=False)
    problems.to_parquet(tmp_path / "problems.parquet", index=False)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {"file": "attempts.parquet", "rows": len(attempts)},
                    {"file": "problems.parquet", "rows": len(problems)},
                ]
            }
        )
    )
    hub = FakeHub()
    estimator = default_difficulty_registry().create(DifficultySpec())
    revision, url = upload_snapshot(
        tmp_path,
        hub=hub,
        estimator=estimator,
        settings=SnapshotUploadConfig(attempts_file="attempts.parquet"),
    )
    assert revision == "b" * 40 and "guidelet/rl1-snapshot-v1" in url
    assert hub.publications[0][0] == "guidelet/rl1-snapshot-v1"


def test_unknown_manifest_schema_fails():
    with pytest.raises(ValueError, match="No explicit integer row count"):
        declared_rows({"total": 100}, "attempts.parquet")


def test_rl1_experiment_artifacts(fixture, tmp_path):
    attempts, problems, *_ = fixture
    config = ExperimentConfig.model_validate(
        {
            "module": "rl1",
            "name": "test",
            "kind": "rl1",
            "dataset": {"source": "synthetic"},
            "rl1": {"problems_per_episode": 2, "hints": {"sensitivity_scales": [0, 1]}},
        }
    )
    store = FakeStore()
    tracker = Tracker("rl1", store)
    metrics, artifact = run_experiment(
        config,
        None,
        tmp_path,
        tracker,
        FakeStorage(),
        default_registry(config.rl1.heuristic_k),
        tables=(attempts, problems),
    )
    assert metrics["test_personas"] == 6
    assert (artifact / "REPORT.md").exists()
    assert len(json.loads((artifact / "evaluation.json").read_text())["per_seed"]) == 12
    assert len(store.artifacts) == 7


def test_random_policy_seeded():
    a, b = RandomPolicy(seed=4), RandomPolicy(seed=4)
    assert [a.action({}) for _ in range(50)] == [b.action({}) for _ in range(50)]


def test_fit_budget_exhaustion_is_not_success(fixture):
    _, _, frame, original, _ = fixture
    train = frame[frame.split == "train"]
    with pytest.raises(LearnerFitError) as caught:
        fit(train, LearnerFitConfig(logistic_max_iterations=1))
    diagnostic = caught.value.diagnostics
    assert caught.value.stage == "Logistic"
    assert diagnostic["success"] is False
    assert diagnostic["iterations"] == diagnostic["max_iterations"] == 1
    assert diagnostic["function_evaluations"] >= 1
    assert "ITERATIONS" in diagnostic["message"]
    assert isinstance(diagnostic["loss"], float)
    assert diagnostic["raw_gradient_inf"] >= 0
    recovered = fit(train, LearnerFitConfig(logistic_max_iterations=1000))
    assert recovered.coefficients == original.coefficients
    assert recovered.ability_sd == original.ability_sd
    assert recovered.poisson_coefficients == original.poisson_coefficients
    assert recovered.fit_diagnostics["logistic"]["success"] is True
    assert 1 < recovered.fit_diagnostics["logistic"]["iterations"] <= 1000
    assert recovered.fit_diagnostics["poisson"]["success"] is True


@pytest.mark.parametrize("value", [0, -1, 10001, 1.5, True])
def test_learner_fit_budget_validated(value):
    with pytest.raises(ValidationError):
        LearnerFitConfig(logistic_max_iterations=value)


def test_experiment_persists_fit_failure_diagnostic(fixture, tmp_path):
    attempts, problems, *_ = fixture
    config = ExperimentConfig.model_validate(
        {
            "module": "rl1",
            "name": "budget-exhaustion",
            "kind": "rl1",
            "dataset": {"source": "synthetic"},
            "rl1": {"learner_fit": {"logistic_max_iterations": 1}},
        }
    )
    store = FakeStore()
    tracker = Tracker("rl1", store)
    with pytest.raises(LearnerFitError):
        run_experiment(
            config,
            None,
            tmp_path,
            tracker,
            FakeStorage(),
            default_registry(config.rl1.heuristic_k),
            tables=(attempts, problems),
        )
    path = tmp_path / "fit_diagnostics.json"
    diagnostic = json.loads(path.read_text())
    assert diagnostic["stage"] == "Logistic"
    assert diagnostic["success"] is False
    assert diagnostic["max_iterations"] == 1
    assert path in store.artifacts
    assert not (tmp_path / "artifact/evaluation.json").exists()
