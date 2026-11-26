"""CPU-only RL-1 PolicyService (R5.6) & standalone decision logger (R5.10).

Defaults to reference policy ``NONE+guard`` (per R5.5 gate verdict). Experimental ``threshold``
arm is disabled by default, requires explicit ``assignment_probability`` in (0, 1] when enabled,
uses deterministic learner-level SHA-256(learner_id + salt) bucketing, enforces pedagogical
guards on all arms, and never intercepts student-initiated hint requests.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gx.ports import Clock, Json
from gx.rl1.feature_builder import OnlineFeatureContext, build_online_context_from_step
from gx.rl1.gd5_learners import ThresholdContextPolicy
from gx.rl1.online_ability import OnlineAbilityEstimator, SubmissionObservation
from gx.rl1.packaging import (
    REFERENCE_GATE_LABEL,
    THRESHOLD_EXPERIMENT_GATE_LABEL,
    DeploymentArtifactBundle,
    load_and_verify_deployment_artifact,
)
from gx.rl1.pedagogical import (
    N_ACTIONS,
    DeployablePolicyWrapper,
    OnlineContextPolicy,
    PedagogicalGuardParams,
    eligible_action_indices,
    eligible_action_mask,
)

_U64_INV = 1.0 / float(1 << 64)


# ---------------------------------------------------------------------------
# Strict Pydantic configuration (C1 / E3)
# ---------------------------------------------------------------------------


class _StrictServiceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PolicyDefaultConfig(_StrictServiceModel):
    default: Literal["none_guard"] = "none_guard"


class ThresholdExperimentConfig(_StrictServiceModel):
    threshold_enabled: bool = False
    assignment_probability: float | None = Field(default=None, allow_inf_nan=False)
    assignment_salt: str = Field(default="rl1-gd5-threshold-exp-v1", min_length=1)

    @model_validator(mode="after")
    def validate_experiment_assignment(self) -> Self:
        if self.threshold_enabled:
            if self.assignment_probability is None:
                raise ValueError(
                    "experiment.assignment_probability must be set explicitly in (0, 1] "
                    "when experiment.threshold_enabled is True (no implicit default)"
                )
            p = float(self.assignment_probability)
            if not np.isfinite(p) or not (0.0 < p <= 1.0):
                raise ValueError(f"experiment.assignment_probability must be in (0, 1], got {p!r}")
        elif self.assignment_probability is not None:
            p = float(self.assignment_probability)
            if not np.isfinite(p) or not (0.0 <= p <= 1.0):
                raise ValueError(f"experiment.assignment_probability must be in [0, 1], got {p!r}")
        return self


class PolicyServiceConfig(_StrictServiceModel):
    policy: PolicyDefaultConfig = Field(default_factory=PolicyDefaultConfig)
    experiment: ThresholdExperimentConfig = Field(default_factory=ThresholdExperimentConfig)
    expected_freeze_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    expected_artifact_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Deterministic learner-level arm assignment & exact propensity math (R5.10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmAssignment:
    arm: Literal["reference", "threshold_experiment"]
    arm_probability: float
    assignment_u: float
    assignment_probability: float
    assignment_salt: str
    gate_label: str


def deterministic_learner_bucket(learner_id: str, salt: str) -> float:
    """Map (learner_id, salt) deterministically to u in [0, 1) via SHA-256."""
    if not learner_id:
        raise ValueError("learner_id must be non-empty")
    if not salt:
        raise ValueError("assignment_salt must be non-empty")
    digest = hashlib.sha256(f"{learner_id}|{salt}".encode()).digest()
    val = int.from_bytes(digest[:8], "big")
    return float(val) * _U64_INV


def assign_learner_arm(
    learner_id: str,
    experiment: ThresholdExperimentConfig,
) -> ArmAssignment:
    """Assign learner deterministically to reference (NONE+guard) or threshold_experiment arm."""
    u = deterministic_learner_bucket(learner_id, experiment.assignment_salt)
    if not experiment.threshold_enabled:
        return ArmAssignment(
            arm="reference",
            arm_probability=1.0,
            assignment_u=u,
            assignment_probability=0.0,
            assignment_salt=experiment.assignment_salt,
            gate_label=REFERENCE_GATE_LABEL,
        )
    assert experiment.assignment_probability is not None
    p = float(experiment.assignment_probability)
    if u < p:
        return ArmAssignment(
            arm="threshold_experiment",
            arm_probability=p,
            assignment_u=u,
            assignment_probability=p,
            assignment_salt=experiment.assignment_salt,
            gate_label=THRESHOLD_EXPERIMENT_GATE_LABEL,
        )
    return ArmAssignment(
        arm="reference",
        arm_probability=1.0 - p,
        assignment_u=u,
        assignment_probability=p,
        assignment_salt=experiment.assignment_salt,
        gate_label=REFERENCE_GATE_LABEL,
    )


def map_action_through_guard(
    proposed_action: int,
    eligible_mask: tuple[bool, bool, bool, bool, bool],
    *,
    fallback_action: int = 0,
) -> int:
    """Map a single proposed action through the pedagogical guard (clamping down if blocked)."""
    if 0 <= proposed_action < N_ACTIONS and eligible_mask[proposed_action]:
        return int(proposed_action)
    for lvl in range(min(N_ACTIONS - 1, max(0, proposed_action)), -1, -1):
        if eligible_mask[lvl]:
            return int(lvl)
    return int(fallback_action)


def compute_guarded_action_probabilities_and_propensity(
    *,
    proposed_action_probs: Sequence[float],
    eligible_mask: tuple[bool, bool, bool, bool, bool],
    executed_action: int,
    arm_probability: float,
    action_scores: Sequence[float] | None = None,
    blocked_fallback_action: int | None = None,
) -> tuple[tuple[float, ...], float]:
    """Compute post-guard P(a | arm, x) and exact propensity = P(arm) * P(executed_action | arm, x).

    When the pedagogical guard clamps blocked proposed actions, probability mass of every
    proposed action mapping to ``executed_action`` is summed into ``post_guard_probs[executed_action]``.
    """
    if len(proposed_action_probs) != N_ACTIONS:
        raise ValueError(
            f"Expected {N_ACTIONS} action probabilities, got {len(proposed_action_probs)}"
        )
    probs = [float(v) for v in proposed_action_probs]
    if any(not np.isfinite(v) or v < 0.0 for v in probs) or abs(sum(probs) - 1.0) > 1e-6:
        raise ValueError(
            f"proposed_action_probs must be finite, nonnegative, and sum to 1: {probs!r}"
        )
    if not (0 <= executed_action < N_ACTIONS):
        raise ValueError(f"Invalid executed_action: {executed_action!r}")
    if not np.isfinite(arm_probability) or not (0.0 <= arm_probability <= 1.0):
        raise ValueError(f"Invalid arm_probability: {arm_probability!r}")

    eligible = eligible_action_indices(eligible_mask)
    post = [0.0] * N_ACTIONS
    for a_prop, p_prop in enumerate(probs):
        if p_prop == 0.0:
            continue
        if eligible_mask[a_prop]:
            mapped = a_prop
        elif action_scores is not None and len(action_scores) == N_ACTIONS:
            mapped = max(eligible, key=lambda a: (float(action_scores[a]), -a))
        elif blocked_fallback_action is not None and 0 <= blocked_fallback_action < N_ACTIONS:
            mapped = int(blocked_fallback_action)
        else:
            mapped = map_action_through_guard(a_prop, eligible_mask)
        post[mapped] += p_prop

    total = sum(post)
    if total > 0.0:
        post = [v / total for v in post]
    propensity = float(arm_probability) * float(post[executed_action])
    return tuple(post), propensity


# ---------------------------------------------------------------------------
# Request / Response / Standalone Decision Logger (R5.10 — no KtoxzJudge DB edits)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyRequest:
    """Incoming request from HintGateway to PolicyService."""

    learner_id: str
    problem_id: str
    request_origin: Literal["proactive_on_failure", "student_requested"] = "proactive_on_failure"
    requested_hint_level: int | None = None
    # Feature context fields (optional so missing fields safely trigger heuristic fallback)
    difficulty_std: float | None = None
    meaningful_failures: int = 0
    episode_solved_count: int = 0
    problem_index: int = 0
    problems_per_episode: int = 6
    cross_successes: int = 0
    cross_failures: int = 0
    prior_observations: tuple[SubmissionObservation, ...] = ()
    # Optional pre-built OnlineFeatureContext (overrides estimator step if supplied)
    prebuilt_context: OnlineFeatureContext | None = None
    timestamp_utc: str | None = None


@dataclass(frozen=True)
class PolicyDecisionResponse:
    """Structured response returned by PolicyService to HintGateway."""

    policy_applied: bool
    bypassed_policy: bool
    bypass_reason: str | None
    executed_action: int
    proposed_action: int
    action_scores: tuple[float, ...] | None
    action_probabilities: tuple[float, ...]
    propensity: float
    arm: str
    gate_label: str
    policy_name: str
    policy_version: str
    artifact_sha256: str
    assignment_probability: float
    assignment_salt: str
    assignment_u: float
    fallback_reason: str | None
    pedagogical_clamped: bool
    eligible_actions: tuple[int, ...]

    def to_log_record(self, request: PolicyRequest, *, timestamp_utc: str) -> Json:
        if not timestamp_utc.strip():
            raise ValueError("timestamp_utc must be a non-empty ISO-8601 string")
        return {
            "timestamp_utc": timestamp_utc,
            "learner_id": request.learner_id,
            "problem_id": request.problem_id,
            "request_origin": request.request_origin,
            "policy_applied": self.policy_applied,
            "bypassed_policy": self.bypassed_policy,
            "bypass_reason": self.bypass_reason,
            "action_scores": list(self.action_scores) if self.action_scores is not None else None,
            "action_probabilities": list(self.action_probabilities),
            "proposed_action": int(self.proposed_action),
            "executed_action": int(self.executed_action),
            "propensity": float(self.propensity),
            "arm": self.arm,
            "gate_label": self.gate_label,
            "policy_name": self.policy_name,
            "policy_version": self.policy_version,
            "artifact_sha256": self.artifact_sha256,
            "assignment_probability": float(self.assignment_probability),
            "assignment_salt": self.assignment_salt,
            "assignment_u": float(self.assignment_u),
            "fallback_reason": self.fallback_reason,
            "pedagogical_clamped": self.pedagogical_clamped,
            "eligible_actions": list(self.eligible_actions),
        }


class DecisionLogSink(Protocol):
    """Port for writing standalone RL-1 policy decision logs (separate from KtoxzJudge DB)."""

    def record(self, entry: Json) -> None: ...


class JsonlDecisionLogSink:
    """Append-only standalone JSONL file sink for R5.10 decision logging."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: Json) -> None:
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


# ---------------------------------------------------------------------------
# PolicyService (CPU-only, R5.6 + R5.10)
# ---------------------------------------------------------------------------


class PolicyService:
    """CPU-only proactive hint policy service defaulting to NONE+guard with optional threshold arm."""

    def __init__(
        self,
        bundle: DeploymentArtifactBundle,
        config: PolicyServiceConfig | None = None,
        *,
        decision_log: DecisionLogSink | None = None,
        custom_arm_policies: dict[str, OnlineContextPolicy] | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.bundle = bundle
        self.config = config or PolicyServiceConfig()
        self.decision_log = decision_log
        self._clock: Clock | None = clock
        self.artifact_sha256 = bundle.artifact_sha256()
        self.guard: PedagogicalGuardParams = bundle.pedagogical_guard

        self._threshold_policy = DeployablePolicyWrapper(
            ThresholdContextPolicy(bundle.threshold_params, policy_name="threshold"),
            self.guard,
            apply_pedagogical_mask=True,
        )
        self._custom_arm_policies = custom_arm_policies or {}

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: Path,
        config: PolicyServiceConfig | None = None,
        *,
        decision_log: DecisionLogSink | None = None,
        clock: Clock | None = None,
    ) -> PolicyService:
        """Load and verify deployment artifact SHA-256 + val_selection_freeze.json before serving."""
        cfg = config or PolicyServiceConfig()
        bundle, _ = load_and_verify_deployment_artifact(
            artifact_dir,
            expected_freeze_sha256=cfg.expected_freeze_sha256,
            expected_artifact_sha256=cfg.expected_artifact_sha256,
        )
        return cls(bundle, cfg, decision_log=decision_log, clock=clock)

    def _build_context(self, request: PolicyRequest) -> OnlineFeatureContext | None:
        if request.prebuilt_context is not None:
            return request.prebuilt_context
        if request.difficulty_std is None or not np.isfinite(request.difficulty_std):
            return None
        try:
            estimator = OnlineAbilityEstimator(
                self.bundle.scenario_model,
                initial_observations=request.prior_observations,
            )
            return build_online_context_from_step(
                estimator=estimator,
                difficulty_std=float(request.difficulty_std),
                meaningful_failures=int(request.meaningful_failures),
                episode_solved_count=int(request.episode_solved_count),
                problem_index=int(request.problem_index),
                problems_per_episode=int(request.problems_per_episode),
                cross_successes=int(request.cross_successes),
                cross_failures=int(request.cross_failures),
            )
        except (ValueError, RuntimeError):
            return None

    def _require_decision_timestamp(self, request: PolicyRequest) -> str:
        if request.timestamp_utc is not None:
            ts = request.timestamp_utc.strip()
            if not ts:
                raise ValueError("PolicyRequest.timestamp_utc must be non-empty when provided")
            return ts
        if self._clock is not None:
            return self._clock.now().isoformat()
        raise ValueError(
            "decision_log requires a non-empty timestamp (R5.10): pass clock=... to "
            "PolicyService / from_artifact_dir or set PolicyRequest.timestamp_utc"
        )

    def _record_decision(self, request: PolicyRequest, resp: PolicyDecisionResponse) -> None:
        if self.decision_log is None:
            return
        ts = self._require_decision_timestamp(request)
        self.decision_log.record(resp.to_log_record(request, timestamp_utc=ts))

    def decide(self, request: PolicyRequest) -> PolicyDecisionResponse:
        """Process a HintGateway request: never block student-initiated requests; guard all proactive arms."""
        if request.request_origin == "student_requested":
            req_level = (
                int(request.requested_hint_level) if request.requested_hint_level is not None else 1
            )
            if not (0 <= req_level < N_ACTIONS):
                raise ValueError(
                    f"student_requested hint level must be in [0, {N_ACTIONS - 1}], got {req_level!r}"
                )
            probs = tuple(1.0 if a == req_level else 0.0 for a in range(N_ACTIONS))
            resp = PolicyDecisionResponse(
                policy_applied=False,
                bypassed_policy=True,
                bypass_reason="student_requested_hint_not_governed_by_policy",
                executed_action=req_level,
                proposed_action=req_level,
                action_scores=None,
                action_probabilities=probs,
                propensity=1.0,
                arm="student_requested_bypass",
                gate_label="student_initiated",
                policy_name="student_requested_bypass",
                policy_version=self.bundle.policy_version,
                artifact_sha256=self.artifact_sha256,
                assignment_probability=float(self.config.experiment.assignment_probability or 0.0),
                assignment_salt=self.config.experiment.assignment_salt,
                assignment_u=0.0,
                fallback_reason=None,
                pedagogical_clamped=False,
                eligible_actions=tuple(range(N_ACTIONS)),
            )
            self._record_decision(request, resp)
            return resp

        assignment = assign_learner_arm(request.learner_id, self.config.experiment)

        # Reference arm (NONE+guard) NEVER depends on context and NEVER falls back to heuristic+guard.
        if assignment.arm == "reference" and "reference" not in self._custom_arm_policies:
            eff_failures = max(0, int(request.meaningful_failures))
            eff_p_ac = (
                request.prebuilt_context.p_ac_no_hint
                if (
                    request.prebuilt_context is not None
                    and np.isfinite(request.prebuilt_context.p_ac_no_hint)
                    and 0.0 <= request.prebuilt_context.p_ac_no_hint <= 1.0
                )
                else 0.5
            )
            mask = eligible_action_mask(eff_failures, eff_p_ac, self.guard)
            resp = PolicyDecisionResponse(
                policy_applied=True,
                bypassed_policy=False,
                bypass_reason=None,
                executed_action=0,
                proposed_action=0,
                action_scores=None,
                action_probabilities=(1.0, 0.0, 0.0, 0.0, 0.0),
                propensity=float(assignment.arm_probability),
                arm=assignment.arm,
                gate_label=assignment.gate_label,
                policy_name="NONE+guard",
                policy_version=self.bundle.policy_version,
                artifact_sha256=self.artifact_sha256,
                assignment_probability=assignment.assignment_probability,
                assignment_salt=assignment.assignment_salt,
                assignment_u=assignment.assignment_u,
                fallback_reason=None,
                pedagogical_clamped=False,
                eligible_actions=tuple(eligible_action_indices(mask)),
            )
            self._record_decision(request, resp)
            return resp

        if assignment.arm in self._custom_arm_policies:
            wrapper = DeployablePolicyWrapper(
                self._custom_arm_policies[assignment.arm],
                self.guard,
                apply_pedagogical_mask=True,
            )
        else:
            wrapper = self._threshold_policy

        ctx = self._build_context(request)
        trace = wrapper.decide(
            ctx, fallback_meaningful_failures=max(0, int(request.meaningful_failures))
        )

        eff_failures = (
            ctx.meaningful_failures if ctx is not None else max(0, int(request.meaningful_failures))
        )
        eff_p_ac = (
            ctx.p_ac_no_hint
            if (
                ctx is not None and np.isfinite(ctx.p_ac_no_hint) and 0.0 <= ctx.p_ac_no_hint <= 1.0
            )
            else 0.5
        )
        mask = eligible_action_mask(eff_failures, eff_p_ac, self.guard)

        # Deterministic policy: all pre-guard probability mass sits on proposed_action (or fallback)
        pre_probs = [0.0] * N_ACTIONS
        if 0 <= trace.proposed_action < N_ACTIONS:
            pre_probs[trace.proposed_action] = 1.0
        else:
            pre_probs[trace.executed_action] = 1.0

        post_probs, propensity = compute_guarded_action_probabilities_and_propensity(
            proposed_action_probs=pre_probs,
            eligible_mask=mask,
            executed_action=trace.executed_action,
            arm_probability=assignment.arm_probability,
            action_scores=trace.action_scores,
            blocked_fallback_action=trace.executed_action,
        )

        resp = PolicyDecisionResponse(
            policy_applied=True,
            bypassed_policy=False,
            bypass_reason=None,
            executed_action=trace.executed_action,
            proposed_action=trace.proposed_action,
            action_scores=trace.action_scores,
            action_probabilities=post_probs,
            propensity=propensity,
            arm=assignment.arm,
            gate_label=assignment.gate_label,
            policy_name=wrapper.name,
            policy_version=self.bundle.policy_version,
            artifact_sha256=self.artifact_sha256,
            assignment_probability=assignment.assignment_probability,
            assignment_salt=assignment.assignment_salt,
            assignment_u=assignment.assignment_u,
            fallback_reason=trace.fallback_reason,
            pedagogical_clamped=trace.pedagogical_clamped,
            eligible_actions=trace.eligible_actions,
        )
        self._record_decision(request, resp)
        return resp
