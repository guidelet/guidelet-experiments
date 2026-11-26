"""Tests for RL-1 Stage 5 deployment packaging, PolicyService (R5.6), and decision logger (R5.10)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from gx.ports import Json, Publication
from gx.rl1.feature_builder import (
    OnlineBinSpec,
    OnlineFeatureContext,
    build_online_context_from_step,
)
from gx.rl1.gd5_gates import ValSelectionFreeze
from gx.rl1.gd5_learners import ThresholdContextPolicy, ThresholdPolicyParams
from gx.rl1.model import PFA_FEATURE_NAMES, LearnerModel
from gx.rl1.online_ability import AbilityEstimate, OnlineAbilityEstimator, SubmissionObservation
from gx.rl1.packaging import (
    DEPLOYMENT_SCHEMA_VERSION,
    OFFLINE_WEIGHTS_EXPLANATION,
    REFERENCE_GATE_LABEL,
    THRESHOLD_EXPERIMENT_GATE_LABEL,
    DeploymentArtifactBundle,
    build_deployment_artifact_dir,
    file_sha256,
    load_and_verify_deployment_artifact,
    load_offline_analysis_weight_file,
    upload_deployment_artifact_to_hf,
)
from gx.rl1.pedagogical import (
    DeployablePolicyWrapper,
    PedagogicalGuardParams,
    eligible_action_mask,
    is_pedagogically_valid,
)
from gx.rl1.policy_service import (
    JsonlDecisionLogSink,
    PolicyRequest,
    PolicyService,
    PolicyServiceConfig,
    ThresholdExperimentConfig,
    assign_learner_arm,
    compute_guarded_action_probabilities_and_propensity,
    deterministic_learner_bucket,
)


def _sample_model() -> LearnerModel:
    return LearnerModel(
        coefficients=[0.33760941, -0.63310959, 0.61662695, 0.0, 0.0],
        ability_sd=0.76635002,
        poisson_coefficients=[-0.22450218, 0.47114477],
        difficulty_mean=0.34984233,
        difficulty_sd=0.16283910,
        train_users=[],
        train_rows=1000,
        fit_diagnostics={},
        learner_name="pfa",
        feature_names=list(PFA_FEATURE_NAMES),
    )


def _sample_bin_spec() -> OnlineBinSpec:
    return OnlineBinSpec(
        ability_edges=(-0.5, 0.5),
        difficulty_edges=(-0.5, 0.5),
        n_failure_bins=4,
        n_progress_bins=4,
        source_split="rl_train",
    )


def _sample_threshold_params() -> ThresholdPolicyParams:
    return ThresholdPolicyParams(
        p_ac_threshold=0.55,
        min_failures_to_hint=4,
        max_hint_level=1,
    )


def _sample_guard() -> PedagogicalGuardParams:
    return PedagogicalGuardParams(
        enabled=True,
        cap_by_meaningful_failures=True,
        high_ac_threshold=0.85,
        high_ac_max_hint=1,
        heuristic_k=2,
    )


def _build_sample_gd5_dir(tmp_path: Path) -> tuple[Path, ValSelectionFreeze]:
    gd5_dir = tmp_path / "gd5_run"
    (gd5_dir / "policy_artifacts").mkdir(parents=True, exist_ok=True)
    thr = _sample_threshold_params()
    guard = _sample_guard()
    model = _sample_model()
    bin_spec = _sample_bin_spec()

    freeze = ValSelectionFreeze(
        selected_candidate_policy="threshold",
        selected_candidate_method="threshold",
        selected_candidate_feature_schema="online_context",
        selected_candidate_params={
            "p_ac_threshold": thr.p_ac_threshold,
            "min_failures_to_hint": thr.min_failures_to_hint,
            "max_hint_level": thr.max_hint_level,
        },
        selected_candidate_val_deploy_obj_mean=0.9571,
        selected_candidate_val_deploy_obj_sd=0.0014,
        selected_reference_policy="NONE+guard",
        selected_reference_val_obj_mean=0.9570,
        selected_reference_val_obj_sd=0.0015,
        val_seed_delta_sd_by_scale={"0": 0.00037, "0.5": 0.00067, "1": 0.00028, "2": 0.00062},
        selection_scenario="pfa-main",
        selection_scale=1.0,
        objective_lambda=0.1,
        n_seeds=10,
        val_split_seed=20261125,
        bin_spec_sha256=bin_spec.sha256(),
        d_bar_ref_by_scenario={"pfa-main": 3.5445, "pfa-prior": 2.8174},
    )
    freeze.write_frozen_file(gd5_dir / "val_selection_freeze.json")

    offline_file = gd5_dir / "policy_artifacts" / "linucb_seed11.json"
    offline_file.write_text(
        json.dumps({"kind": "linucb", "alpha": 1.0, "d": 14, "n_actions": 5}),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "rl1-gd5-v1",
        "selected_candidate": "threshold",
        "selected_reference": "NONE+guard",
        "deployment_gate_r55": {
            "passed": False,
            "decision": "deploy_reference",
            "deployed_policy": "NONE+guard",
        },
        "selected_threshold_params": {
            "p_ac_threshold": thr.p_ac_threshold,
            "min_failures_to_hint": thr.min_failures_to_hint,
            "max_hint_level": thr.max_hint_level,
        },
        "pedagogical_guard": {
            "enabled": guard.enabled,
            "cap_by_meaningful_failures": guard.cap_by_meaningful_failures,
            "high_ac_threshold": guard.high_ac_threshold,
            "high_ac_max_hint": guard.high_ac_max_hint,
            "heuristic_k": guard.heuristic_k,
        },
        "scenario_model": model.to_dict(),
        "bin_spec": bin_spec.to_dict(),
        "files_sha256": {"linucb_seed11.json": file_sha256(offline_file)},
    }
    (gd5_dir / "policy_artifacts" / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return gd5_dir, freeze


def _build_deploy_dir(tmp_path: Path) -> tuple[Path, DeploymentArtifactBundle, ValSelectionFreeze]:
    gd5_dir, freeze = _build_sample_gd5_dir(tmp_path)
    out_dir = tmp_path / "deploy_bundle"
    bundle, _ = build_deployment_artifact_dir(
        gd5_artifact_dir=gd5_dir,
        output_dir=out_dir,
        source_run_id="977af0f8fdfb45c7b8dde7c8913215c5",
        source_git_sha="d02aa656b33ebe13cf973170bca35103eb23a07e",
    )
    return out_dir, bundle, freeze


class _StaticScorePolicy:
    """Test helper policy with controllable proposed action and optional action scores."""

    def __init__(
        self,
        proposed_action: int,
        scores: list[float] | None = None,
        *,
        name: str = "custom-test",
    ) -> None:
        self._proposed = proposed_action
        self._scores = np.asarray(scores, dtype=np.float64) if scores is not None else None
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def score_actions(
        self,
        ctx: OnlineFeatureContext,
        eligible_mask: tuple[bool, bool, bool, bool, bool],
    ) -> tuple[int, np.ndarray | None]:
        del ctx, eligible_mask
        return self._proposed, self._scores


class _FakeClock:
    def __init__(self, dt: datetime | None = None) -> None:
        self._dt = dt or datetime(2026, 11, 26, 5, 30, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._dt


class _FakeHub:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def publish(
        self,
        folder: Path,
        repo: str,
        repo_type: str,
        branch: str,
    ) -> Publication:
        self.calls.append(
            {
                "folder": folder,
                "repo": repo,
                "repo_type": repo_type,
                "branch": branch,
            }
        )
        return Publication(
            revision="abc123def4567890",
            url=f"https://huggingface.co/{repo}/tree/abc123def4567890",
        )


def test_default_config_serves_none_guard_reference(tmp_path: Path) -> None:
    deploy_dir, bundle, _ = _build_deploy_dir(tmp_path)
    service = PolicyService.from_artifact_dir(deploy_dir)

    assert service.config.policy.default == "none_guard"
    assert service.config.experiment.threshold_enabled is False
    assert bundle.schema_version == DEPLOYMENT_SCHEMA_VERSION
    assert bundle.offline_weights_note == OFFLINE_WEIGHTS_EXPLANATION

    for idx in range(25):
        resp = service.decide(
            PolicyRequest(
                learner_id=f"learner-{idx}",
                problem_id="prob-1",
                difficulty_std=2.5,
                meaningful_failures=6,
            )
        )
        assert resp.policy_applied is True
        assert resp.bypassed_policy is False
        assert resp.arm == "reference"
        assert resp.gate_label == REFERENCE_GATE_LABEL
        assert resp.policy_name == "NONE+guard"
        assert resp.executed_action == 0
        assert resp.proposed_action == 0
        assert resp.propensity == pytest.approx(1.0)
        assert resp.action_probabilities == (1.0, 0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("bad_prob", [None, 0.0, -0.1, 1.01, float("nan"), float("inf")])
def test_threshold_enabled_requires_explicit_valid_assignment_probability(
    bad_prob: float | None,
) -> None:
    with pytest.raises(ValidationError):
        PolicyServiceConfig(
            experiment=ThresholdExperimentConfig(
                threshold_enabled=True,
                assignment_probability=bad_prob,
            )
        )


def test_deterministic_learner_arm_assignment_and_empirical_fraction() -> None:
    cfg = ThresholdExperimentConfig(
        threshold_enabled=True,
        assignment_probability=0.25,
        assignment_salt="salt-v1",
    )
    cfg_other_salt = ThresholdExperimentConfig(
        threshold_enabled=True,
        assignment_probability=0.25,
        assignment_salt="salt-v2",
    )

    # Determinism for the same learner_id + salt
    a1 = assign_learner_arm("student-42", cfg)
    a2 = assign_learner_arm("student-42", cfg)
    assert a1 == a2
    assert 0.0 <= deterministic_learner_bucket("student-42", "salt-v1") < 1.0

    n = 5000
    n_exp = 0
    n_diff_salt = 0
    for i in range(n):
        lid = f"u_{i:05d}"
        res1 = assign_learner_arm(lid, cfg)
        res2 = assign_learner_arm(lid, cfg_other_salt)
        if res1.arm == "threshold_experiment":
            n_exp += 1
            assert res1.arm_probability == pytest.approx(0.25)
            assert res1.gate_label == THRESHOLD_EXPERIMENT_GATE_LABEL
        else:
            assert res1.arm_probability == pytest.approx(0.75)
            assert res1.gate_label == REFERENCE_GATE_LABEL
        if res1.arm != res2.arm:
            n_diff_salt += 1

    emp_frac = n_exp / n
    assert abs(emp_frac - 0.25) < 0.02
    assert n_diff_salt > 500


def test_pedagogical_guard_zero_violations_on_both_arms_and_fallbacks(tmp_path: Path) -> None:
    deploy_dir, bundle, _ = _build_deploy_dir(tmp_path)
    cfg = PolicyServiceConfig(
        experiment=ThresholdExperimentConfig(
            threshold_enabled=True,
            assignment_probability=0.5,
            assignment_salt="guard-sweep",
        )
    )
    service = PolicyService.from_artifact_dir(deploy_dir, cfg)

    seen_arms: set[str] = set()
    # Pick 2 learners guaranteed in opposite arms
    ref_lid = next(
        f"L{i}"
        for i in range(100)
        if assign_learner_arm(f"L{i}", cfg.experiment).arm == "reference"
    )
    exp_lid = next(
        f"L{i}"
        for i in range(100)
        if assign_learner_arm(f"L{i}", cfg.experiment).arm == "threshold_experiment"
    )

    for lid in (ref_lid, exp_lid):
        for failures in range(9):
            for p_ac in (0.05, 0.30, 0.54, 0.56, 0.84, 0.85, 0.95):
                ctx = OnlineFeatureContext(
                    ability=AbilityEstimate(
                        theta_hat=0.0,
                        laplace_sd=0.5,
                        n_obs=3,
                        n_excluded_hinted=0,
                        iterations=2,
                        grad_abs=1e-12,
                    ),
                    difficulty_std=0.0,
                    meaningful_failures=failures,
                    episode_solved_count=1,
                    problem_index=2,
                    problems_per_episode=6,
                    cross_successes=1,
                    p_ac_no_hint=p_ac,
                )
                resp = service.decide(
                    PolicyRequest(
                        learner_id=lid,
                        problem_id="p-grid",
                        meaningful_failures=failures,
                        prebuilt_context=ctx,
                    )
                )
                seen_arms.add(resp.arm)
                assert is_pedagogically_valid(
                    resp.executed_action, failures, p_ac, bundle.pedagogical_guard
                )

        # Missing difficulty / NaN / OOD contexts:
        # - reference arm (NONE+guard) MUST stay action 0 with fallback_reason=None (never heuristic)
        # - threshold_experiment arm MUST fallback to heuristic+guard with fallback_reason != None
        for bad_req in (
            PolicyRequest(
                learner_id=lid, problem_id="p-missing", difficulty_std=None, meaningful_failures=4
            ),
            PolicyRequest(
                learner_id=lid,
                problem_id="p-nan",
                difficulty_std=float("nan"),
                meaningful_failures=3,
            ),
            PolicyRequest(
                learner_id=lid,
                problem_id="p-ood",
                meaningful_failures=5,
                prebuilt_context=OnlineFeatureContext(
                    ability=AbilityEstimate(
                        theta_hat=99.0,
                        laplace_sd=0.5,
                        n_obs=1,
                        n_excluded_hinted=0,
                        iterations=2,
                        grad_abs=1e-12,
                    ),
                    difficulty_std=0.0,
                    meaningful_failures=5,
                    episode_solved_count=0,
                    problem_index=0,
                    problems_per_episode=6,
                    cross_successes=0,
                    p_ac_no_hint=0.92,
                ),
            ),
        ):
            resp = service.decide(bad_req)
            if lid == ref_lid:
                assert resp.arm == "reference"
                assert resp.executed_action == 0
                assert resp.proposed_action == 0
                assert resp.fallback_reason is None
                assert resp.action_probabilities == (1.0, 0.0, 0.0, 0.0, 0.0)
                assert resp.propensity == pytest.approx(0.5)
            else:
                assert resp.arm == "threshold_experiment"
                assert resp.fallback_reason is not None
                assert resp.propensity == pytest.approx(0.5)
            eff_p = (
                bad_req.prebuilt_context.p_ac_no_hint
                if bad_req.prebuilt_context is not None
                else 0.5
            )
            assert is_pedagogically_valid(
                resp.executed_action,
                bad_req.meaningful_failures,
                eff_p,
                bundle.pedagogical_guard,
            )

    assert seen_arms == {"reference", "threshold_experiment"}


def test_reference_arm_never_falls_back_to_heuristic_on_missing_or_estimator_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deploy_dir, _, _ = _build_deploy_dir(tmp_path)
    # 1) Default config (experiment OFF -> propensity = 1.0)
    svc_default = PolicyService.from_artifact_dir(deploy_dir)
    # 2) Experiment ON (p = 0.25 -> reference arm propensity = 0.75)
    exp_cfg = PolicyServiceConfig(
        experiment=ThresholdExperimentConfig(
            threshold_enabled=True,
            assignment_probability=0.25,
            assignment_salt="ref-no-fallback",
        )
    )
    svc_exp = PolicyService.from_artifact_dir(deploy_dir, exp_cfg)
    ref_lid = next(
        f"ref_{i}"
        for i in range(200)
        if assign_learner_arm(f"ref_{i}", exp_cfg.experiment).arm == "reference"
    )
    exp_lid = next(
        f"exp_{i}"
        for i in range(200)
        if assign_learner_arm(f"exp_{i}", exp_cfg.experiment).arm == "threshold_experiment"
    )

    # Simulate estimator failure (RuntimeError)
    import gx.rl1.policy_service as ps_mod

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("estimator boom")

    monkeypatch.setattr(ps_mod, "OnlineAbilityEstimator", _boom)

    bad_cases = (
        PolicyRequest(
            learner_id=ref_lid, problem_id="p-missing", difficulty_std=None, meaningful_failures=5
        ),
        PolicyRequest(
            learner_id=ref_lid, problem_id="p-est-err", difficulty_std=1.5, meaningful_failures=5
        ),
        PolicyRequest(
            learner_id=ref_lid,
            problem_id="p-ood",
            meaningful_failures=5,
            prebuilt_context=OnlineFeatureContext(
                ability=AbilityEstimate(
                    theta_hat=-50.0,
                    laplace_sd=0.5,
                    n_obs=1,
                    n_excluded_hinted=0,
                    iterations=1,
                    grad_abs=1e-12,
                ),
                difficulty_std=1.0,
                meaningful_failures=5,
                episode_solved_count=0,
                problem_index=1,
                problems_per_episode=6,
                cross_successes=0,
                p_ac_no_hint=0.2,
            ),
        ),
    )

    for req in bad_cases:
        r_def = svc_default.decide(req)
        assert r_def.arm == "reference"
        assert r_def.policy_name == "NONE+guard"
        assert r_def.executed_action == 0
        assert r_def.proposed_action == 0
        assert r_def.fallback_reason is None
        assert r_def.propensity == pytest.approx(1.0)

        r_exp_ref = svc_exp.decide(req)
        assert r_exp_ref.arm == "reference"
        assert r_exp_ref.policy_name == "NONE+guard"
        assert r_exp_ref.executed_action == 0
        assert r_exp_ref.proposed_action == 0
        assert r_exp_ref.fallback_reason is None
        assert r_exp_ref.propensity == pytest.approx(0.75)

    # By contrast, threshold_experiment arm MUST still fallback to heuristic+guard on estimator error
    r_thr = svc_exp.decide(
        PolicyRequest(
            learner_id=exp_lid, problem_id="p-est-err", difficulty_std=1.5, meaningful_failures=5
        )
    )
    assert r_thr.arm == "threshold_experiment"
    assert r_thr.fallback_reason == "missing_context"
    assert r_thr.executed_action > 0
    assert r_thr.propensity == pytest.approx(0.25)


def test_decision_log_requires_timestamp_from_clock_or_request(tmp_path: Path) -> None:
    deploy_dir, _, _ = _build_deploy_dir(tmp_path)
    log_path = tmp_path / "strict_ts.jsonl"
    sink = JsonlDecisionLogSink(log_path)

    svc_no_clock = PolicyService.from_artifact_dir(deploy_dir, decision_log=sink)

    # Proactive request without clock and without request.timestamp_utc -> fail loud
    with pytest.raises(ValueError, match="decision_log requires a non-empty timestamp"):
        svc_no_clock.decide(
            PolicyRequest(
                learner_id="u1", problem_id="p1", difficulty_std=0.2, meaningful_failures=2
            )
        )
    # student_requested without clock and without request.timestamp_utc -> fail loud
    with pytest.raises(ValueError, match="decision_log requires a non-empty timestamp"):
        svc_no_clock.decide(
            PolicyRequest(
                learner_id="u1",
                problem_id="p1",
                request_origin="student_requested",
                requested_hint_level=2,
            )
        )
    # Blank request.timestamp_utc -> fail loud
    with pytest.raises(ValueError, match="non-empty"):
        svc_no_clock.decide(
            PolicyRequest(
                learner_id="u1",
                problem_id="p1",
                difficulty_std=0.2,
                meaningful_failures=2,
                timestamp_utc="   ",
            )
        )
    assert not log_path.exists()

    # Providing request.timestamp_utc works without clock
    svc_no_clock.decide(
        PolicyRequest(
            learner_id="u1",
            problem_id="p1",
            difficulty_std=0.2,
            meaningful_failures=2,
            timestamp_utc="2026-11-26T06:00:00+00:00",
        )
    )
    # Providing clock works without request.timestamp_utc
    svc_with_clock = PolicyService.from_artifact_dir(
        deploy_dir, decision_log=sink, clock=_FakeClock()
    )
    svc_with_clock.decide(
        PolicyRequest(learner_id="u2", problem_id="p2", difficulty_std=0.2, meaningful_failures=2)
    )
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["timestamp_utc"] == "2026-11-26T06:00:00+00:00"
    assert rows[1]["timestamp_utc"] == "2026-11-26T05:30:00+00:00"


def test_propensity_math_deterministic_clamped_and_stochastic_clamped(tmp_path: Path) -> None:
    # 1. Stochastic policy clamped by guard: mask allows only [0, 1], so actions {2, 3, 4} clamp to 1
    guard = _sample_guard()
    mask = eligible_action_mask(meaningful_failures=1, p_ac_no_hint=0.40, guard=guard)
    assert mask == (True, True, False, False, False)
    post_probs, prop = compute_guarded_action_probabilities_and_propensity(
        proposed_action_probs=[0.10, 0.20, 0.30, 0.25, 0.15],
        eligible_mask=mask,
        executed_action=1,
        arm_probability=0.30,
    )
    assert post_probs == pytest.approx((0.10, 0.90, 0.0, 0.0, 0.0))
    assert prop == pytest.approx(0.30 * 0.90)

    # 2. Stochastic policy clamped via action_scores when guard blocks actions {2, 3, 4}
    post_scored, prop_scored = compute_guarded_action_probabilities_and_propensity(
        proposed_action_probs=[0.10, 0.20, 0.70, 0.0, 0.0],
        eligible_mask=mask,
        executed_action=0,
        arm_probability=0.40,
        action_scores=[5.0, 1.0, 9.0, 0.0, 0.0],
    )
    assert post_scored == pytest.approx((0.80, 0.20, 0.0, 0.0, 0.0))
    assert prop_scored == pytest.approx(0.40 * 0.80)

    # 3. PolicyService end-to-end with deterministic custom policy clamped by guard (no scores -> heuristic fallback)
    _, bundle, _ = _build_deploy_dir(tmp_path)
    cfg = PolicyServiceConfig(
        experiment=ThresholdExperimentConfig(
            threshold_enabled=True,
            assignment_probability=0.25,
            assignment_salt="prop-test",
        )
    )
    exp_lid = next(
        f"E{i}"
        for i in range(200)
        if assign_learner_arm(f"E{i}", cfg.experiment).arm == "threshold_experiment"
    )
    ref_lid = next(
        f"R{i}"
        for i in range(200)
        if assign_learner_arm(f"R{i}", cfg.experiment).arm == "reference"
    )

    svc = PolicyService(
        bundle,
        cfg,
        custom_arm_policies={
            "threshold_experiment": _StaticScorePolicy(proposed_action=4, scores=None),
        },
    )
    # failures=1 < heuristic_k=2 -> blocked proposed=4 falls back to 0 (eligible), propensity must equal P(arm) = 0.25
    resp_clamped = svc.decide(
        PolicyRequest(
            learner_id=exp_lid, problem_id="p1", difficulty_std=0.5, meaningful_failures=1
        )
    )
    assert resp_clamped.pedagogical_clamped is True
    assert resp_clamped.proposed_action == 4
    assert resp_clamped.executed_action == 0
    assert resp_clamped.action_probabilities == pytest.approx((1.0, 0.0, 0.0, 0.0, 0.0))
    assert resp_clamped.propensity == pytest.approx(0.25)

    # Reference arm gets P(arm) = 1 - 0.25 = 0.75
    resp_ref = svc.decide(
        PolicyRequest(
            learner_id=ref_lid, problem_id="p1", difficulty_std=0.5, meaningful_failures=4
        )
    )
    assert resp_ref.arm == "reference"
    assert resp_ref.propensity == pytest.approx(0.75)


def test_tampered_artifact_or_freeze_raises_error(tmp_path: Path) -> None:
    deploy_dir, bundle, freeze = _build_deploy_dir(tmp_path)

    # Valid load with pinned hashes succeeds
    loaded_bundle, loaded_freeze = load_and_verify_deployment_artifact(
        deploy_dir,
        expected_freeze_sha256=freeze.sha256(),
        expected_artifact_sha256=bundle.artifact_sha256(),
    )
    assert loaded_bundle.artifact_sha256() == bundle.artifact_sha256()
    assert loaded_freeze.sha256() == freeze.sha256()

    # Wrong expected_freeze_sha256
    with pytest.raises(ValueError, match="Freeze sha256 mismatch"):
        PolicyService.from_artifact_dir(
            deploy_dir,
            PolicyServiceConfig(expected_freeze_sha256="0" * 64),
        )

    # Wrong expected_artifact_sha256
    with pytest.raises(ValueError, match="Artifact sha256 mismatch"):
        PolicyService.from_artifact_dir(
            deploy_dir,
            PolicyServiceConfig(expected_artifact_sha256="f" * 64),
        )

    # Tamper deployment_artifact.json threshold_params without updating sha256
    deploy_path = deploy_dir / "deployment_artifact.json"
    tampered = json.loads(deploy_path.read_text(encoding="utf-8"))
    tampered["threshold_params"]["max_hint_level"] = 4
    deploy_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_and_verify_deployment_artifact(deploy_dir)

    # Even if attacker recomputes artifact_sha256, cross-check against val_selection_freeze.json fails
    rebuilt = DeploymentArtifactBundle(
        schema_version=bundle.schema_version,
        policy_version=bundle.policy_version,
        source_run_id=bundle.source_run_id,
        source_git_sha=bundle.source_git_sha,
        default_policy=bundle.default_policy,
        experiment_policy=bundle.experiment_policy,
        experiment_gate_label=bundle.experiment_gate_label,
        r55_gate_passed=bundle.r55_gate_passed,
        r55_deployed_policy=bundle.r55_deployed_policy,
        threshold_params=ThresholdPolicyParams(
            p_ac_threshold=0.55, min_failures_to_hint=4, max_hint_level=4
        ),
        pedagogical_guard=bundle.pedagogical_guard,
        scenario_model=bundle.scenario_model,
        bin_spec=bundle.bin_spec,
        val_selection_freeze_sha256=bundle.val_selection_freeze_sha256,
        offline_weights_note=bundle.offline_weights_note,
    )
    deploy_path.write_text(json.dumps(rebuilt.to_dict(), indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="threshold_params do not match"):
        load_and_verify_deployment_artifact(deploy_dir)


def test_student_requested_hint_bypasses_policy_and_is_never_blocked(tmp_path: Path) -> None:
    deploy_dir, _, _ = _build_deploy_dir(tmp_path)
    log_path = tmp_path / "logs" / "decisions.jsonl"
    sink = JsonlDecisionLogSink(log_path)
    service = PolicyService.from_artifact_dir(deploy_dir, decision_log=sink, clock=_FakeClock())

    for lvl in (1, 2, 3, 4):
        resp = service.decide(
            PolicyRequest(
                learner_id="student-ask",
                problem_id="p-easy",
                request_origin="student_requested",
                requested_hint_level=lvl,
                difficulty_std=-2.0,
                meaningful_failures=0,
            )
        )
        assert resp.policy_applied is False
        assert resp.bypassed_policy is True
        assert resp.executed_action == lvl
        assert resp.proposed_action == lvl
        assert resp.propensity == pytest.approx(1.0)
        assert resp.arm == "student_requested_bypass"

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    rec = json.loads(lines[-1])
    assert rec["request_origin"] == "student_requested"
    assert rec["bypassed_policy"] is True
    assert rec["executed_action"] == 4


def test_standalone_jsonl_decision_log_and_simulator_threshold_parity(tmp_path: Path) -> None:
    deploy_dir, bundle, _ = _build_deploy_dir(tmp_path)
    log_path = tmp_path / "standalone_rl1_decisions.jsonl"
    sink = JsonlDecisionLogSink(log_path)
    cfg = PolicyServiceConfig(
        experiment=ThresholdExperimentConfig(
            threshold_enabled=True,
            assignment_probability=1.0,
            assignment_salt="parity-salt",
        )
    )
    service = PolicyService.from_artifact_dir(
        deploy_dir, cfg, decision_log=sink, clock=_FakeClock()
    )

    sim_wrapper = DeployablePolicyWrapper(
        ThresholdContextPolicy(bundle.threshold_params, policy_name="threshold"),
        bundle.pedagogical_guard,
        apply_pedagogical_mask=True,
    )

    obs = (
        SubmissionObservation(
            ac=0,
            difficulty_std=0.5,
            prior_cross_successes=0,
            prior_cross_failures=0,
            prior_within_failures=0,
            hint_level=0,
        ),
        SubmissionObservation(
            ac=0,
            difficulty_std=0.5,
            prior_cross_successes=0,
            prior_cross_failures=1,
            prior_within_failures=1,
            hint_level=0,
        ),
    )

    for failures in (0, 2, 4, 6):
        for diff in (-1.5, 0.0, 1.5, 2.5):
            est = OnlineAbilityEstimator(bundle.scenario_model, initial_observations=obs)
            ctx = build_online_context_from_step(
                estimator=est,
                difficulty_std=diff,
                meaningful_failures=failures,
                episode_solved_count=1,
                problem_index=2,
                problems_per_episode=6,
                cross_successes=1,
                cross_failures=failures,
            )
            sim_trace = sim_wrapper.decide(ctx)
            svc_resp = service.decide(
                PolicyRequest(
                    learner_id="parity-user",
                    problem_id=f"p-{failures}-{diff}",
                    difficulty_std=diff,
                    meaningful_failures=failures,
                    episode_solved_count=1,
                    problem_index=2,
                    problems_per_episode=6,
                    cross_successes=1,
                    cross_failures=failures,
                    prior_observations=obs,
                )
            )
            assert svc_resp.executed_action == sim_trace.executed_action
            assert svc_resp.proposed_action == sim_trace.proposed_action
            assert svc_resp.pedagogical_clamped == sim_trace.pedagogical_clamped
            assert svc_resp.arm == "threshold_experiment"
            assert svc_resp.gate_label == THRESHOLD_EXPERIMENT_GATE_LABEL
            assert svc_resp.propensity == pytest.approx(1.0)

    records: list[Json] = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(records) == 16
    required_keys = {
        "timestamp_utc",
        "action_scores",
        "action_probabilities",
        "proposed_action",
        "executed_action",
        "propensity",
        "arm",
        "gate_label",
        "policy_version",
        "artifact_sha256",
        "assignment_probability",
        "assignment_salt",
        "assignment_u",
    }
    for rec in records:
        assert required_keys.issubset(rec.keys())
        assert rec["gate_label"] == THRESHOLD_EXPERIMENT_GATE_LABEL
        assert rec["artifact_sha256"] == bundle.artifact_sha256()
        assert math.isclose(sum(rec["action_probabilities"]), 1.0, abs_tol=1e-9)


def test_offline_weight_loader_and_private_hf_upload(tmp_path: Path) -> None:
    gd5_dir, _ = _build_sample_gd5_dir(tmp_path)
    deploy_dir = tmp_path / "deploy"
    build_deployment_artifact_dir(
        gd5_artifact_dir=gd5_dir,
        output_dir=deploy_dir,
        source_run_id="977af0f8fdfb45c7b8dde7c8913215c5",
        source_git_sha="d02aa656b33ebe13cf973170bca35103eb23a07e",
    )

    hub = _FakeHub()
    pub = upload_deployment_artifact_to_hf(
        deploy_dir,
        "guidelet/rl1-gd5-policy-v1",
        hub,  # type: ignore[arg-type]
    )
    assert pub.revision == "abc123def4567890"
    assert pub.url == "https://huggingface.co/guidelet/rl1-gd5-policy-v1/tree/abc123def4567890"
    assert len(hub.calls) == 1
    assert hub.calls[0]["repo_type"] == "model"
    assert hub.calls[0]["branch"].startswith("rl1-gd5-v1-")

    # Offline analysis weight loader works for valid file and fails loud on tamper/wrong kind
    w_path = gd5_dir / "policy_artifacts" / "linucb_seed11.json"
    loaded = load_offline_analysis_weight_file(w_path, expected_sha256=file_sha256(w_path))
    assert loaded["kind"] == "linucb"
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_offline_analysis_weight_file(w_path, expected_sha256="0" * 64)

    bad_path = tmp_path / "bad_weight.json"
    bad_path.write_text(json.dumps({"kind": "unknown"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid offline analysis weight"):
        load_offline_analysis_weight_file(bad_path)
