"""RL-1 Stage 5 learners (R5.3, R5.12): Reward R1, Disjoint LinUCB, Extended Q, Threshold & stopping."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from gx.config import RL1, PolicySpec
from gx.ports import Json
from gx.registry import Registry
from gx.rl1.env import DynamicsRegistry, LearnerEnv, SimulatorDynamicsStrategy
from gx.rl1.feature_builder import (
    FeatureBuilderRegistry,
    FeatureBuilderStrategy,
    OnlineBinSpec,
    OnlineFeatureContext,
    build_online_context_from_step,
    default_feature_builder_registry,
    digitize_bin,
)
from gx.rl1.initial_state import InitialStateRegistry, InitialStateStrategy
from gx.rl1.model import LearnerModel
from gx.rl1.online_ability import (
    OnlineAbilityEstimator,
    SubmissionObservation,
    assert_estimator_matches_env_model,
    build_base_estimators_by_user,
)
from gx.rl1.paired_eval import (
    PersonaEpisodeOutcome,
    PooledPolicyMetrics,
    evaluate_policy_outcomes,
    pooled_metrics,
)
from gx.rl1.pedagogical import (
    N_ACTIONS,
    DeployablePolicyWrapper,
    DiagnosticGreedyOraclePolicy,
    PedagogicalGuardParams,
    eligible_action_indices,
    eligible_action_mask,
    is_pedagogically_valid,
)
from gx.rl1.policies import default_registry
from gx.rl1.q_learning import GreedyQTablePolicy, StateIndexer, observation_to_state, train_env_seed
from gx.rl1.replay import FifoReplayBuffer, NoneReplayBuffer, ReplayBuffer, Transition
from gx.rl1.types import Profile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reward R1 (decision 1-5 of GĐ5): r_t = 1[AC_t] - (lambda / d_bar_ref) * h_t
# ---------------------------------------------------------------------------


def r1_step_reward(ac: int, hint_level: int, *, objective_lambda: float, d_bar_ref: float) -> float:
    """Compute Stage 5 R1 step reward normalizing hint penalty by NONE-policy steps/problem d_bar_ref."""
    if not np.isfinite(d_bar_ref) or d_bar_ref <= 0.0:
        raise ValueError(f"R1 reward requires finite d_bar_ref > 0 (E3), got {d_bar_ref!r}")
    return float(ac) - (float(objective_lambda) / float(d_bar_ref)) * float(hint_level)


def estimate_d_bar_ref(
    model: LearnerModel,
    rl_train_profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    *,
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
    scenario_label: str,
    seed: int,
    rng_mode: str = "crn",
) -> float:
    """Estimate d_bar_ref = total_decisions / total_problems under NONE on RL-train (scale-invariant)."""
    _, metrics = evaluate_policy_outcomes(
        model,
        rl_train_profiles,
        difficulties,
        settings,
        default_registry(),
        PolicySpec(name="NONE"),
        seed=seed,
        scale=1.0,
        scenario_label=scenario_label,
        rng_mode=rng_mode,
        dynamics=dynamics,
        initial_state=initial_state,
    )
    return float(metrics.total_decisions) / float(metrics.total_problems)


def validate_r1_ranking_alignment(
    outcomes_by_policy: Mapping[str, Sequence[PersonaEpisodeOutcome]],
    *,
    objective_lambda: float,
    d_bar_ref: float,
) -> Json:
    """Verify whether policy ranking on RL-val under R1 matches ranking under true pooled objective."""
    if not outcomes_by_policy:
        raise ValueError("validate_r1_ranking_alignment requires at least one policy")
    r1_scores: dict[str, float] = {}
    obj_scores: dict[str, float] = {}
    for name, outcomes in outcomes_by_policy.items():
        pm = pooled_metrics(outcomes, objective_lambda)
        tot_solved = sum(o.solved_sum for o in outcomes)
        tot_probs = sum(o.n_problems for o in outcomes)
        tot_hints = sum(o.hint_sum for o in outcomes)
        r1_per_problem = (
            float(tot_solved) - (float(objective_lambda) / float(d_bar_ref)) * float(tot_hints)
        ) / float(tot_probs)
        r1_scores[name] = r1_per_problem
        obj_scores[name] = pm.objective
    r1_order = sorted(outcomes_by_policy, key=lambda n: (-r1_scores[n], n))
    obj_order = sorted(outcomes_by_policy, key=lambda n: (-obj_scores[n], n))
    aligned = r1_order == obj_order
    if not aligned:
        logger.warning(
            "R1 ranking differs from true objective ranking on RL-val: R1=%s vs Obj=%s",
            r1_order,
            obj_order,
        )
    return {
        "aligned": aligned,
        "d_bar_ref": float(d_bar_ref),
        "objective_lambda": float(objective_lambda),
        "r1_ranking": r1_order,
        "objective_ranking": obj_order,
        "r1_scores": r1_scores,
        "objective_scores": obj_scores,
    }


# ---------------------------------------------------------------------------
# Learning rate Strategy + Registry (A4) for Extended Tabular Q
# ---------------------------------------------------------------------------


class LearningRateStrategy(Protocol):
    @property
    def name(self) -> str: ...

    def alpha(self, visit_count: int) -> float: ...


class ConstantLearningRateStrategy:
    """Fixed learning rate alpha = 0.1 (does not satisfy Robbins-Monro sum(alpha^2) < inf)."""

    def __init__(self, value: float = 0.1) -> None:
        if not np.isfinite(value) or not (0.0 < value <= 1.0):
            raise ValueError(f"Constant learning rate must be in (0, 1], got {value!r}")
        self._value = float(value)

    @property
    def name(self) -> str:
        return "constant"

    def alpha(self, visit_count: int) -> float:
        del visit_count
        return self._value


class VisitDecayLearningRateStrategy:
    """Visit-count polynomial decay alpha(s, a) = 1 / N(s, a)^power (power = 0.8)."""

    def __init__(self, power: float = 0.8) -> None:
        if not np.isfinite(power) or not (0.5 < power <= 1.0):
            raise ValueError(f"Visit decay power must be in (0.5, 1.0], got {power!r}")
        self._power = float(power)

    @property
    def name(self) -> str:
        return "visit-decay"

    def alpha(self, visit_count: int) -> float:
        if visit_count < 1:
            raise ValueError(f"visit_count must be >= 1, got {visit_count!r}")
        return float(1.0 / (float(visit_count) ** self._power))


class LearningRateRegistry(Registry[LearningRateStrategy]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate learning rate strategy: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown learning rate strategy: {name}"),
        )

    def register_strategy(self, strategy: LearningRateStrategy) -> None:
        self.register(strategy.name, strategy)


def default_learning_rate_registry() -> LearningRateRegistry:
    reg = LearningRateRegistry()
    reg.register_strategy(ConstantLearningRateStrategy(0.1))
    reg.register_strategy(VisitDecayLearningRateStrategy(0.8))
    return reg


# ---------------------------------------------------------------------------
# Pre-registered Stopping Criterion (R5.12) & Fixed Reference Set X_ref
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceDecisionSet:
    """Fixed reference set X_ref = all decision points from a NONE rollout on RL-val (R5.12)."""

    contexts: tuple[OnlineFeatureContext, ...]
    scenario_label: str
    seed: int
    rng_mode: str
    n_personas: int
    sha256: str
    policy_name: str = "NONE"
    split_name: str = "rl_val"

    @property
    def n_decisions(self) -> int:
        return len(self.contexts)

    def metadata(self) -> Json:
        return {
            "policy_name": self.policy_name,
            "split_name": self.split_name,
            "scenario_label": self.scenario_label,
            "seed": int(self.seed),
            "rng_mode": self.rng_mode,
            "n_personas": int(self.n_personas),
            "n_decisions": self.n_decisions,
            "sha256": self.sha256,
        }


def _reference_set_sha256(contexts: Sequence[OnlineFeatureContext]) -> str:
    hasher = hashlib.sha256()
    for ctx in contexts:
        row = [
            float(ctx.ability.theta_hat),
            float(ctx.ability.laplace_sd),
            int(ctx.ability.n_obs),
            float(ctx.difficulty_std),
            float(ctx.p_ac_no_hint),
            int(ctx.meaningful_failures),
            int(ctx.episode_solved_count),
            int(ctx.problem_index),
            int(ctx.problems_per_episode),
            int(ctx.cross_successes),
        ]
        hasher.update(json.dumps(row, separators=(",", ":")).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _episode_estimator(
    *,
    env_model: LearnerModel,
    estimator_model: LearnerModel | None,
    uid: str,
    use_history: bool,
    history_observations_by_user: Mapping[str, Sequence[SubmissionObservation]] | None,
    base_estimators_by_user: Mapping[str, OnlineAbilityEstimator] | None,
) -> OnlineAbilityEstimator:
    est_model = estimator_model if estimator_model is not None else env_model
    if use_history and base_estimators_by_user is not None and uid in base_estimators_by_user:
        estimator = base_estimators_by_user[uid].copy()
    else:
        init_obs = (
            history_observations_by_user.get(uid, ())
            if (use_history and history_observations_by_user is not None)
            else ()
        )
        estimator = OnlineAbilityEstimator(est_model, initial_observations=init_obs)
    assert_estimator_matches_env_model(estimator, env_model)
    return estimator


def collect_reference_decision_set(
    model: LearnerModel,
    rl_val_profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    *,
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
    scenario_label: str,
    seed: int,
    history_observations_by_user: Mapping[str, Sequence[SubmissionObservation]] | None = None,
    base_estimators_by_user: Mapping[str, OnlineAbilityEstimator] | None = None,
    estimator_model: LearnerModel | None = None,
    rng_mode: str = "crn",
    dynamics_registry: DynamicsRegistry | None = None,
    initial_state_registry: InitialStateRegistry | None = None,
) -> ReferenceDecisionSet:
    """Collect fixed X_ref = all causal decision points under NONE on RL-val (scale-invariant)."""
    if not rl_val_profiles:
        raise ValueError("collect_reference_decision_set requires at least one RL-val persona")
    use_history = initial_state.name == "history_terminal"
    contexts: list[OnlineFeatureContext] = []

    for index, profile in enumerate(rl_val_profiles):
        uid = str(profile["user_id"])
        env = LearnerEnv(
            model,
            profile,
            difficulties,
            settings,
            1.0,
            dynamics=dynamics,
            dynamics_registry=dynamics_registry,
            initial_state=initial_state,
            initial_state_registry=initial_state_registry,
            rng_mode=rng_mode,
            scenario_label=scenario_label,
        )
        estimator = _episode_estimator(
            env_model=env.model,
            estimator_model=estimator_model,
            uid=uid,
            use_history=use_history,
            history_observations_by_user=history_observations_by_user,
            base_estimators_by_user=base_estimators_by_user,
        )
        env_seed = int(seed) if rng_mode == "crn" else int(seed) * 100003 + index
        env.reset(seed=env_seed)
        solved_sum = 0
        done = False
        while not done:
            diff_std = (float(env.problem_difficulties[env.problem]) - model.difficulty_mean) / (
                model.difficulty_sd
            )
            prev_s = int(env.cross_successes)
            prev_f_cross = int(env.cross_failures)
            prev_f_within = int(env.failures)
            ctx = build_online_context_from_step(
                estimator=estimator,
                difficulty_std=diff_std,
                meaningful_failures=prev_f_within,
                episode_solved_count=solved_sum,
                problem_index=int(env.problem),
                problems_per_episode=settings.problems_per_episode,
                cross_successes=prev_s,
                cross_failures=prev_f_cross,
            )
            contexts.append(ctx)
            _, _, done, _, info = env.step(0)
            estimator.observe_env_step(
                difficulty_std=diff_std,
                prev_cross_successes=prev_s,
                prev_cross_failures=prev_f_cross,
                prev_within_failures=prev_f_within,
                new_meaningful_failures=int(info["new_meaningful_failures"]),
                ac=int(info["ac"]),
                hint_level=int(info["hint_level"]),
            )
            if info["problem_finished"]:
                solved_sum += int(info["ac"])

    if not contexts:
        raise ValueError("NONE rollout on RL-val produced 0 decision points for X_ref")
    ctx_tuple = tuple(contexts)
    return ReferenceDecisionSet(
        contexts=ctx_tuple,
        scenario_label=scenario_label,
        seed=int(seed),
        rng_mode=rng_mode,
        n_personas=len(rl_val_profiles),
        sha256=_reference_set_sha256(ctx_tuple),
    )


def predict_actions_on_reference_set(
    policy: DeployablePolicyWrapper,
    x_ref: ReferenceDecisionSet,
) -> NDArray[np.int64]:
    """Compute executed argmax actions for every decision point in fixed X_ref."""
    n = x_ref.n_decisions
    if n == 0:
        raise ValueError("ReferenceDecisionSet X_ref is empty")
    actions = np.empty(n, dtype=np.int64)
    inner = policy.inner
    if isinstance(inner, DisjointLinUCBPolicy) and inner.alpha_ucb == 0.0:
        # Exact fast path: solve theta_a = A_a^-1 b_a once across all points in X_ref
        thetas = np.stack([inner.model.theta(a) for a in range(inner.model.n_actions)], axis=0)
        builder = inner.feature_builder
        feat_dim = inner.model.feature_dim
        apply_mask = policy.apply_pedagogical_mask
        guard = policy.guard
        max_abs_theta = policy.max_abs_theta
        for i, ctx in enumerate(x_ref.contexts):
            theta_hat = ctx.ability.theta_hat
            if (
                not np.isfinite(theta_hat)
                or not np.isfinite(ctx.ability.laplace_sd)
                or not np.isfinite(ctx.difficulty_std)
                or not np.isfinite(ctx.p_ac_no_hint)
                or abs(theta_hat) > max_abs_theta
                or not (0.0 <= ctx.p_ac_no_hint <= 1.0)
            ):
                actions[i] = policy.decide(
                    ctx, fallback_meaningful_failures=ctx.meaningful_failures
                ).executed_action
                continue
            vec = builder.build(ctx)
            if vec.values.shape[0] != feat_dim or not np.all(np.isfinite(vec.values)):
                actions[i] = policy.decide(
                    ctx, fallback_meaningful_failures=ctx.meaningful_failures
                ).executed_action
                continue
            scores = thetas @ vec.values
            if not np.all(np.isfinite(scores)):
                actions[i] = policy.decide(
                    ctx, fallback_meaningful_failures=ctx.meaningful_failures
                ).executed_action
                continue
            mask = (
                eligible_action_mask(ctx.meaningful_failures, ctx.p_ac_no_hint, guard)
                if apply_mask
                else (True, True, True, True, True)
            )
            eligible = eligible_action_indices(mask)
            actions[i] = int(max(eligible, key=lambda a: (float(scores[a]), -a)))
        return actions

    for i, ctx in enumerate(x_ref.contexts):
        actions[i] = policy.decide(
            ctx, fallback_meaningful_failures=ctx.meaningful_failures
        ).executed_action
    return actions


def x_ref_argmax_disagreement_rate(
    prev_actions: NDArray[np.int64] | None,
    cur_actions: NDArray[np.int64],
) -> float:
    """Fraction of decision points in fixed X_ref whose argmax action changed since previous pass."""
    if cur_actions.ndim != 1 or cur_actions.shape[0] == 0:
        raise ValueError("cur_actions must be a non-empty 1D array")
    if prev_actions is None:
        return 1.0
    if prev_actions.shape != cur_actions.shape:
        raise ValueError(
            f"X_ref action shape mismatch: prev {prev_actions.shape} != cur {cur_actions.shape}"
        )
    return float(np.mean(prev_actions != cur_actions))


@dataclass(frozen=True)
class StoppingRuleParams:
    min_passes: int = 3
    max_passes: int = 10
    window: int = 3
    val_obj_range_tol: float = 0.002
    x_ref_argmax_change_tol: float = 0.02
    x_ref_policy: str = "NONE"
    x_ref_split: str = "rl_val"
    q_min_visitation: int = 20


def check_stopping_rule(
    val_objectives: Sequence[float],
    x_ref_argmax_change_frac: float,
    *,
    params: StoppingRuleParams,
) -> tuple[bool, str | None]:
    """Check pre-registered R5.12 stopping rule (A: val objective, B: X_ref argmax <= 2%)."""
    if not np.isfinite(x_ref_argmax_change_frac) or not (0.0 <= x_ref_argmax_change_frac <= 1.0):
        raise ValueError(
            f"x_ref_argmax_change_frac must be finite in [0, 1], got {x_ref_argmax_change_frac!r}"
        )
    n_done = len(val_objectives)
    if n_done < params.min_passes or n_done < params.window:
        return False, None
    recent = val_objectives[-params.window :]
    obj_span = float(max(recent) - min(recent))
    cond_a_obj_stable = obj_span <= params.val_obj_range_tol
    cond_b_x_ref_stable = float(x_ref_argmax_change_frac) <= params.x_ref_argmax_change_tol
    if cond_a_obj_stable and cond_b_x_ref_stable:
        return True, "val_objective_and_x_ref_stabilized_by_stopping_rule"
    return False, None


# ---------------------------------------------------------------------------
# Shared Online Episode Runner (strictly causal: never reads profile['ability'])
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineEvalSummary:
    outcomes: list[PersonaEpisodeOutcome]
    metrics: PooledPolicyMetrics
    action_counts_by_ability_bin: dict[str, list[int]]
    total_decisions: int
    n_fallbacks: int
    n_pedagogical_clamped: int
    n_pedagogical_violations: int


def evaluate_online_policy_outcomes(
    model: LearnerModel,
    profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    policy: DeployablePolicyWrapper,
    seed: int,
    scale: float,
    *,
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
    scenario_label: str,
    history_observations_by_user: Mapping[str, Sequence[SubmissionObservation]] | None = None,
    base_estimators_by_user: Mapping[str, OnlineAbilityEstimator] | None = None,
    estimator_model: LearnerModel | None = None,
    bin_spec: OnlineBinSpec | None = None,
    guard_for_audit: PedagogicalGuardParams | None = None,
    rng_mode: str = "crn",
    dynamics_registry: DynamicsRegistry | None = None,
    initial_state_registry: InitialStateRegistry | None = None,
) -> OnlineEvalSummary:
    """Evaluate a causal online policy on profiles using OnlineAbilityEstimator (never reads ability)."""
    if not profiles:
        raise ValueError("evaluate_online_policy_outcomes requires at least one persona")
    audit_guard = guard_for_audit if guard_for_audit is not None else policy.guard
    n_ab_bins = bin_spec.n_ability_bins if bin_spec is not None else 1
    action_by_bin: dict[str, list[int]] = {str(b): [0] * N_ACTIONS for b in range(n_ab_bins)}
    outcomes: list[PersonaEpisodeOutcome] = []
    n_fallbacks = 0
    n_clamped = 0
    n_violations = 0
    total_decisions = 0
    use_history = initial_state.name == "history_terminal"

    for index, profile in enumerate(profiles):
        uid = str(profile["user_id"])
        env = LearnerEnv(
            model,
            profile,
            difficulties,
            settings,
            scale,
            dynamics=dynamics,
            dynamics_registry=dynamics_registry,
            initial_state=initial_state,
            initial_state_registry=initial_state_registry,
            rng_mode=rng_mode,
            scenario_label=scenario_label,
        )
        estimator = _episode_estimator(
            env_model=env.model,
            estimator_model=estimator_model,
            uid=uid,
            use_history=use_history,
            history_observations_by_user=history_observations_by_user,
            base_estimators_by_user=base_estimators_by_user,
        )
        env_seed = int(seed) if rng_mode == "crn" else int(seed) * 100003 + index
        env.reset(seed=env_seed)
        solved_sum = 0
        n_problems = 0
        hint_sum = 0
        ep_decisions = 0
        dropout_sum = 0
        done = False
        while not done:
            diff_std = (float(env.problem_difficulties[env.problem]) - model.difficulty_mean) / (
                model.difficulty_sd
            )
            prev_s = int(env.cross_successes)
            prev_f_cross = int(env.cross_failures)
            prev_f_within = int(env.failures)
            ctx = build_online_context_from_step(
                estimator=estimator,
                difficulty_std=diff_std,
                meaningful_failures=prev_f_within,
                episode_solved_count=solved_sum,
                problem_index=int(env.problem),
                problems_per_episode=settings.problems_per_episode,
                cross_successes=prev_s,
                cross_failures=prev_f_cross,
            )
            trace = policy.decide(ctx, fallback_meaningful_failures=prev_f_within)
            action = trace.executed_action
            if trace.fallback_reason is not None:
                n_fallbacks += 1
            if trace.pedagogical_clamped:
                n_clamped += 1
            if not is_pedagogically_valid(action, prev_f_within, ctx.p_ac_no_hint, audit_guard):
                n_violations += 1
            ab_bin = (
                digitize_bin(ctx.ability.theta_hat, bin_spec.ability_edges)
                if bin_spec is not None
                else 0
            )
            action_by_bin[str(ab_bin)][action] += 1

            _, _, done, _, info = env.step(action)
            estimator.observe_env_step(
                difficulty_std=diff_std,
                prev_cross_successes=prev_s,
                prev_cross_failures=prev_f_cross,
                prev_within_failures=prev_f_within,
                new_meaningful_failures=int(info["new_meaningful_failures"]),
                ac=int(info["ac"]),
                hint_level=int(info["hint_level"]),
            )
            hint_sum += int(info["hint_level"])
            ep_decisions += 1
            total_decisions += 1
            if info["problem_finished"]:
                ac_flag = int(info["ac"])
                solved_sum += ac_flag
                dropout_sum += int(info["dropout"])
                n_problems += 1
        outcomes.append(
            PersonaEpisodeOutcome(
                user_id=uid,
                solved_sum=solved_sum,
                n_problems=n_problems,
                hint_sum=hint_sum,
                n_decisions=ep_decisions,
                dropout_sum=dropout_sum,
            )
        )
    return OnlineEvalSummary(
        outcomes=outcomes,
        metrics=pooled_metrics(outcomes, settings.objective_lambda),
        action_counts_by_ability_bin=action_by_bin,
        total_decisions=total_decisions,
        n_fallbacks=n_fallbacks,
        n_pedagogical_clamped=n_clamped,
        n_pedagogical_violations=n_violations,
    )


def evaluate_gd4_q_policy_outcomes(
    model: LearnerModel,
    profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    q_policy: GreedyQTablePolicy,
    seed: int,
    scale: float,
    *,
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
    scenario_label: str,
    guard: PedagogicalGuardParams,
    apply_pedagogical_mask: bool = True,
    history_observations_by_user: Mapping[str, Sequence[SubmissionObservation]] | None = None,
    base_estimators_by_user: Mapping[str, OnlineAbilityEstimator] | None = None,
    bin_spec: OnlineBinSpec | None = None,
    rng_mode: str = "crn",
) -> OnlineEvalSummary:
    """Evaluate untouched GD4 GreedyQTablePolicy on CRN with optional pedagogical guard (pi_deploy / raw)."""
    if not profiles:
        raise ValueError("evaluate_gd4_q_policy_outcomes requires at least one persona")
    indexer = StateIndexer(settings.max_meaningful_failures, settings.problems_per_episode)
    n_ab_bins = bin_spec.n_ability_bins if bin_spec is not None else 1
    action_by_bin: dict[str, list[int]] = {str(b): [0] * N_ACTIONS for b in range(n_ab_bins)}
    outcomes: list[PersonaEpisodeOutcome] = []
    n_clamped = 0
    n_violations = 0
    total_decisions = 0
    use_history = initial_state.name == "history_terminal"

    for index, profile in enumerate(profiles):
        uid = str(profile["user_id"])
        env = LearnerEnv(
            model,
            profile,
            difficulties,
            settings,
            scale,
            dynamics=dynamics,
            initial_state=initial_state,
            rng_mode=rng_mode,
            scenario_label=scenario_label,
        )
        estimator = _episode_estimator(
            env_model=env.model,
            estimator_model=None,
            uid=uid,
            use_history=use_history,
            history_observations_by_user=history_observations_by_user,
            base_estimators_by_user=base_estimators_by_user,
        )
        env_seed = int(seed) if rng_mode == "crn" else int(seed) * 100003 + index
        obs, _ = env.reset(seed=env_seed)
        solved_sum = n_problems = hint_sum = ep_decisions = dropout_sum = 0
        done = False
        while not done:
            diff_std = (float(env.problem_difficulties[env.problem]) - model.difficulty_mean) / (
                model.difficulty_sd
            )
            prev_s = int(env.cross_successes)
            prev_f_cross = int(env.cross_failures)
            prev_f_within = int(env.failures)
            ctx = build_online_context_from_step(
                estimator=estimator,
                difficulty_std=diff_std,
                meaningful_failures=prev_f_within,
                episode_solved_count=solved_sum,
                problem_index=int(env.problem),
                problems_per_episode=settings.problems_per_episode,
                cross_successes=prev_s,
                cross_failures=prev_f_cross,
            )
            proposed = int(q_policy.action(obs))
            if apply_pedagogical_mask:
                mask = eligible_action_mask(prev_f_within, ctx.p_ac_no_hint, guard)
                if not mask[proposed]:
                    n_clamped += 1
                    eligible = eligible_action_indices(mask)
                    s_idx = indexer.index(observation_to_state(obs))
                    q_row = q_policy.q_table[s_idx]
                    action = int(max(eligible, key=lambda a: (float(q_row[a]), -a)))
                else:
                    action = proposed
            else:
                action = proposed
            if not is_pedagogically_valid(action, prev_f_within, ctx.p_ac_no_hint, guard):
                n_violations += 1
            ab_bin = (
                digitize_bin(ctx.ability.theta_hat, bin_spec.ability_edges)
                if bin_spec is not None
                else 0
            )
            action_by_bin[str(ab_bin)][action] += 1
            obs, _, done, _, info = env.step(action)
            estimator.observe_env_step(
                difficulty_std=diff_std,
                prev_cross_successes=prev_s,
                prev_cross_failures=prev_f_cross,
                prev_within_failures=prev_f_within,
                new_meaningful_failures=int(info["new_meaningful_failures"]),
                ac=int(info["ac"]),
                hint_level=int(info["hint_level"]),
            )
            hint_sum += int(info["hint_level"])
            ep_decisions += 1
            total_decisions += 1
            if info["problem_finished"]:
                solved_sum += int(info["ac"])
                dropout_sum += int(info["dropout"])
                n_problems += 1
        outcomes.append(
            PersonaEpisodeOutcome(
                user_id=uid,
                solved_sum=solved_sum,
                n_problems=n_problems,
                hint_sum=hint_sum,
                n_decisions=ep_decisions,
                dropout_sum=dropout_sum,
            )
        )
    return OnlineEvalSummary(
        outcomes=outcomes,
        metrics=pooled_metrics(outcomes, settings.objective_lambda),
        action_counts_by_ability_bin=action_by_bin,
        total_decisions=total_decisions,
        n_fallbacks=0,
        n_pedagogical_clamped=n_clamped,
        n_pedagogical_violations=n_violations,
    )


def evaluate_oracle_outcomes(
    model: LearnerModel,
    profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    oracle: DiagnosticGreedyOraclePolicy,
    seed: int,
    scale: float,
    *,
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
    scenario_label: str,
    rng_mode: str = "crn",
) -> tuple[list[PersonaEpisodeOutcome], PooledPolicyMetrics]:
    """Evaluate diagnostic greedy oracle (simulator-only; never used for PolicyService)."""
    outcomes: list[PersonaEpisodeOutcome] = []
    for index, profile in enumerate(profiles):
        env = LearnerEnv(
            model,
            profile,
            difficulties,
            settings,
            scale,
            dynamics=dynamics,
            initial_state=initial_state,
            rng_mode=rng_mode,
            scenario_label=scenario_label,
        )
        env_seed = int(seed) if rng_mode == "crn" else int(seed) * 100003 + index
        env.reset(seed=env_seed)
        solved_sum = n_problems = hint_sum = ep_decisions = dropout_sum = 0
        done = False
        while not done:
            diff_std = (float(env.problem_difficulties[env.problem]) - model.difficulty_mean) / (
                model.difficulty_sd
            )
            action, _ = oracle.choose_action(
                profile,
                difficulty_std=diff_std,
                cross_successes=int(env.cross_successes),
                cross_failures=int(env.cross_failures),
                within_failures=int(env.failures),
            )
            _, _, done, _, info = env.step(action)
            hint_sum += int(info["hint_level"])
            ep_decisions += 1
            if info["problem_finished"]:
                solved_sum += int(info["ac"])
                dropout_sum += int(info["dropout"])
                n_problems += 1
        outcomes.append(
            PersonaEpisodeOutcome(
                user_id=str(profile["user_id"]),
                solved_sum=solved_sum,
                n_problems=n_problems,
                hint_sum=hint_sum,
                n_decisions=ep_decisions,
                dropout_sum=dropout_sum,
            )
        )
    return outcomes, pooled_metrics(outcomes, settings.objective_lambda)


# ---------------------------------------------------------------------------
# (a) Disjoint LinUCB — Li, Chu, Langford & Schapire (2010), Algorithm 1
# ---------------------------------------------------------------------------


class DisjointLinUCBModel:
    """Pure-NumPy Disjoint LinUCB (Li et al. 2010, Algorithm 1) with no external bandit library."""

    def __init__(self, feature_dim: int, *, n_actions: int = N_ACTIONS) -> None:
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim!r}")
        self.feature_dim = int(feature_dim)
        self.n_actions = int(n_actions)
        self.A: NDArray[np.float64] = np.stack(
            [np.eye(self.feature_dim, dtype=np.float64) for _ in range(self.n_actions)], axis=0
        )
        self.b: NDArray[np.float64] = np.zeros((self.n_actions, self.feature_dim), dtype=np.float64)
        self.updates_per_action: NDArray[np.int64] = np.zeros(self.n_actions, dtype=np.int64)

    def theta(self, action: int) -> NDArray[np.float64]:
        return np.asarray(np.linalg.solve(self.A[action], self.b[action]), dtype=np.float64)

    def ucb_scores(self, x: NDArray[np.float64], *, alpha_ucb: float) -> NDArray[np.float64]:
        if x.shape != (self.feature_dim,) or not np.all(np.isfinite(x)):
            raise ValueError(f"Expected finite 1D feature vector of shape ({self.feature_dim},)")
        if not np.isfinite(alpha_ucb) or alpha_ucb < 0.0:
            raise ValueError(f"alpha_ucb must be finite and >= 0, got {alpha_ucb!r}")
        scores = np.empty(self.n_actions, dtype=np.float64)
        for a in range(self.n_actions):
            theta_a = np.linalg.solve(self.A[a], self.b[a])
            mean_val = float(x @ theta_a)
            if alpha_ucb == 0.0:
                scores[a] = mean_val
            else:
                a_inv_x = np.linalg.solve(self.A[a], x)
                quad = max(0.0, float(x @ a_inv_x))
                scores[a] = mean_val + float(alpha_ucb) * float(np.sqrt(quad))
        return scores

    def select_action(
        self,
        x: NDArray[np.float64],
        *,
        alpha_ucb: float,
        eligible_mask: tuple[bool, bool, bool, bool, bool] = (True, True, True, True, True),
    ) -> tuple[int, NDArray[np.float64]]:
        scores = self.ucb_scores(x, alpha_ucb=alpha_ucb)
        eligible = eligible_action_indices(eligible_mask)
        best = max(eligible, key=lambda a: (float(scores[a]), -a))
        return int(best), scores

    def update(self, action: int, x: NDArray[np.float64], reward: float) -> None:
        if not (0 <= action < self.n_actions):
            raise ValueError(f"Invalid action {action!r}")
        if x.shape != (self.feature_dim,) or not np.all(np.isfinite(x)):
            raise ValueError("LinUCB update requires finite feature vector matching feature_dim")
        if not np.isfinite(reward):
            raise ValueError(f"LinUCB update requires finite reward, got {reward!r}")
        self.A[action] += np.outer(x, x)
        self.b[action] += float(reward) * x
        self.updates_per_action[action] += 1

    def clone(self) -> DisjointLinUCBModel:
        copy_m = DisjointLinUCBModel(self.feature_dim, n_actions=self.n_actions)
        copy_m.A = self.A.copy()
        copy_m.b = self.b.copy()
        copy_m.updates_per_action = self.updates_per_action.copy()
        return copy_m


class DisjointLinUCBPolicy:
    """Greedy/UCB online context policy backed by DisjointLinUCBModel (eval uses alpha_ucb = 0)."""

    def __init__(
        self,
        model: DisjointLinUCBModel,
        feature_builder: FeatureBuilderStrategy,
        *,
        alpha_ucb: float = 0.0,
        policy_name: str = "linucb",
    ) -> None:
        self.model = model
        self.feature_builder = feature_builder
        self.alpha_ucb = float(alpha_ucb)
        self._name = policy_name

    @property
    def name(self) -> str:
        return self._name

    def score_actions(
        self,
        ctx: OnlineFeatureContext,
        eligible_mask: tuple[bool, bool, bool, bool, bool],
    ) -> tuple[int, NDArray[np.float64] | None]:
        vec = self.feature_builder.build(ctx)
        if vec.values.shape[0] != self.model.feature_dim:
            raise ValueError(
                f"Feature schema dim mismatch: got {vec.values.shape[0]}, expected {self.model.feature_dim}"
            )
        return self.model.select_action(
            vec.values, alpha_ucb=self.alpha_ucb, eligible_mask=eligible_mask
        )


@dataclass(frozen=True)
class TrainedLinUCBResult:
    model: DisjointLinUCBModel
    feature_schema: str
    alpha_ucb: float
    learning_curve: list[Json]
    stop_reason: str
    passes_completed: int
    total_steps: int
    updates_per_action: list[int]
    x_ref_metadata: Json
    train_seconds: float


def train_disjoint_linucb(
    pfa_model: LearnerModel,
    rl_train_profiles: Sequence[Profile],
    rl_val_profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    scale: float,
    *,
    alpha_ucb: float,
    d_bar_ref: float,
    seed: int,
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
    scenario_label: str,
    feature_builder_name: str = "online-pfa-v1",
    feature_builder_registry: FeatureBuilderRegistry | None = None,
    guard: PedagogicalGuardParams | None = None,
    stopping: StoppingRuleParams | None = None,
    history_observations_by_user: Mapping[str, Sequence[SubmissionObservation]] | None = None,
    base_estimators_by_user: Mapping[str, OnlineAbilityEstimator] | None = None,
    x_ref: ReferenceDecisionSet | None = None,
    eval_val_raw_every_pass: bool = True,
    rng_mode: str = "crn",
) -> TrainedLinUCBResult:
    """Train Disjoint LinUCB on RL-train with R1 reward, logging RL-val curves and unified X_ref stopping."""
    started = time.perf_counter()
    fb_reg = feature_builder_registry or default_feature_builder_registry()
    builder = fb_reg.get(feature_builder_name)
    active_guard = guard or PedagogicalGuardParams()
    stop_cfg = stopping or StoppingRuleParams()
    use_history = initial_state.name == "history_terminal"
    base_est = (
        base_estimators_by_user
        if base_estimators_by_user is not None
        else (
            build_base_estimators_by_user(pfa_model, history_observations_by_user)
            if (use_history and history_observations_by_user is not None)
            else None
        )
    )
    active_x_ref = (
        x_ref
        if x_ref is not None
        else collect_reference_decision_set(
            pfa_model,
            rl_val_profiles,
            difficulties,
            settings,
            dynamics=dynamics,
            initial_state=initial_state,
            scenario_label=scenario_label,
            seed=int(seed),
            history_observations_by_user=history_observations_by_user,
            base_estimators_by_user=base_est,
            rng_mode=rng_mode,
        )
    )
    bandit = DisjointLinUCBModel(len(builder.feature_names))
    order_rng = np.random.default_rng(np.random.SeedSequence(int(seed)))

    val_deploy_objs: list[float] = []
    prev_x_ref_actions: NDArray[np.int64] | None = None
    curve: list[Json] = []
    total_steps = 0
    stop_reason = "budget_exhausted"

    for pass_idx in range(1, stop_cfg.max_passes + 1):
        pass_start = time.perf_counter()
        order = order_rng.permutation(len(rl_train_profiles))
        pass_steps = 0
        for slot, prof_idx in enumerate(order):
            profile = rl_train_profiles[int(prof_idx)]
            uid = str(profile["user_id"])
            env = LearnerEnv(
                pfa_model,
                profile,
                difficulties,
                settings,
                scale,
                dynamics=dynamics,
                initial_state=initial_state,
                rng_mode=rng_mode,
                scenario_label=scenario_label,
            )
            estimator = _episode_estimator(
                env_model=env.model,
                estimator_model=None,
                uid=uid,
                use_history=use_history,
                history_observations_by_user=history_observations_by_user,
                base_estimators_by_user=base_est,
            )
            env.reset(seed=train_env_seed(int(seed), pass_idx, slot))
            solved_sum = 0
            done = False
            while not done:
                diff_std = (
                    float(env.problem_difficulties[env.problem]) - pfa_model.difficulty_mean
                ) / (pfa_model.difficulty_sd)
                prev_s = int(env.cross_successes)
                prev_f_cross = int(env.cross_failures)
                prev_f_within = int(env.failures)
                ctx = build_online_context_from_step(
                    estimator=estimator,
                    difficulty_std=diff_std,
                    meaningful_failures=prev_f_within,
                    episode_solved_count=solved_sum,
                    problem_index=int(env.problem),
                    problems_per_episode=settings.problems_per_episode,
                    cross_successes=prev_s,
                    cross_failures=prev_f_cross,
                )
                mask = eligible_action_mask(prev_f_within, ctx.p_ac_no_hint, active_guard)
                vec = builder.build(ctx)
                action, _ = bandit.select_action(
                    vec.values, alpha_ucb=alpha_ucb, eligible_mask=mask
                )
                _, _, done, _, info = env.step(action)
                r_t = r1_step_reward(
                    int(info["ac"]),
                    int(info["hint_level"]),
                    objective_lambda=settings.objective_lambda,
                    d_bar_ref=d_bar_ref,
                )
                bandit.update(action, vec.values, r_t)
                estimator.observe_env_step(
                    difficulty_std=diff_std,
                    prev_cross_successes=prev_s,
                    prev_cross_failures=prev_f_cross,
                    prev_within_failures=prev_f_within,
                    new_meaningful_failures=int(info["new_meaningful_failures"]),
                    ac=int(info["ac"]),
                    hint_level=int(info["hint_level"]),
                )
                if info["problem_finished"]:
                    solved_sum += int(info["ac"])
                pass_steps += 1
                total_steps += 1

        # Evaluate greedy (alpha_ucb = 0.0) on fixed RL-val (pi_deploy) & fixed X_ref
        greedy_inner = DisjointLinUCBPolicy(bandit.clone(), builder, alpha_ucb=0.0)
        deploy_wrapper = DeployablePolicyWrapper(
            greedy_inner, active_guard, apply_pedagogical_mask=True
        )
        val_deploy = evaluate_online_policy_outcomes(
            pfa_model,
            rl_val_profiles,
            difficulties,
            settings,
            deploy_wrapper,
            seed=int(seed),
            scale=scale,
            dynamics=dynamics,
            initial_state=initial_state,
            scenario_label=scenario_label,
            history_observations_by_user=history_observations_by_user,
            base_estimators_by_user=base_est,
            rng_mode=rng_mode,
        )
        cur_x_ref_actions = predict_actions_on_reference_set(deploy_wrapper, active_x_ref)
        x_ref_change_frac = x_ref_argmax_disagreement_rate(prev_x_ref_actions, cur_x_ref_actions)
        prev_x_ref_actions = cur_x_ref_actions

        val_deploy_objs.append(val_deploy.metrics.objective)
        should_stop, reason = check_stopping_rule(
            val_deploy_objs, x_ref_change_frac, params=stop_cfg
        )
        is_final_pass = bool(should_stop and reason is not None) or pass_idx == stop_cfg.max_passes
        val_raw_obj: float | None = None
        if eval_val_raw_every_pass or is_final_pass:
            val_raw = evaluate_online_policy_outcomes(
                pfa_model,
                rl_val_profiles,
                difficulties,
                settings,
                DeployablePolicyWrapper(greedy_inner, active_guard, apply_pedagogical_mask=False),
                seed=int(seed),
                scale=scale,
                dynamics=dynamics,
                initial_state=initial_state,
                scenario_label=scenario_label,
                history_observations_by_user=history_observations_by_user,
                base_estimators_by_user=base_est,
                rng_mode=rng_mode,
            )
            val_raw_obj = val_raw.metrics.objective

        curve.append(
            {
                "pass": pass_idx,
                "steps": pass_steps,
                "val_deploy_objective": val_deploy.metrics.objective,
                "val_deploy_ac": val_deploy.metrics.ac_rate,
                "val_deploy_mean_hint": val_deploy.metrics.mean_hint,
                "val_raw_objective": val_raw_obj,
                "x_ref_argmax_change_frac": x_ref_change_frac,
                "x_ref_n_decisions": active_x_ref.n_decisions,
                "updates_per_action": [int(v) for v in bandit.updates_per_action],
                "pass_seconds": float(time.perf_counter() - pass_start),
            }
        )
        if should_stop and reason is not None:
            stop_reason = reason
            break

    return TrainedLinUCBResult(
        model=bandit,
        feature_schema=builder.name,
        alpha_ucb=float(alpha_ucb),
        learning_curve=curve,
        stop_reason=stop_reason,
        passes_completed=len(curve),
        total_steps=total_steps,
        updates_per_action=[int(v) for v in bandit.updates_per_action],
        x_ref_metadata=active_x_ref.metadata(),
        train_seconds=float(time.perf_counter() - started),
    )


# ---------------------------------------------------------------------------
# (b) Extended Tabular Q-learning (144 states x 5 actions) + FIFO replay
# ---------------------------------------------------------------------------


def _flat_bin_state(state: tuple[int, int, int, int], bin_spec: OnlineBinSpec) -> int:
    ab, df, fl, pr = state
    return ((ab * bin_spec.n_difficulty_bins + df) * bin_spec.n_failure_bins + fl) * (
        bin_spec.n_progress_bins
    ) + pr


class ExtendedQPolicy:
    """Greedy policy over 144x5 Q-table indexed by OnlineBinSpec."""

    def __init__(
        self,
        q_table: NDArray[np.float64],
        bin_spec: OnlineBinSpec,
        *,
        policy_name: str = "q-extended",
    ) -> None:
        if q_table.shape != (bin_spec.n_states, N_ACTIONS):
            raise ValueError(
                f"Extended Q-table shape {q_table.shape} != expected ({bin_spec.n_states}, {N_ACTIONS})"
            )
        self.q_table = np.array(q_table, dtype=np.float64, copy=True)
        self.bin_spec = bin_spec
        self._name = policy_name

    @property
    def name(self) -> str:
        return self._name

    def score_actions(
        self,
        ctx: OnlineFeatureContext,
        eligible_mask: tuple[bool, bool, bool, bool, bool],
    ) -> tuple[int, NDArray[np.float64] | None]:
        state = self.bin_spec.state_bins(
            theta_hat=ctx.ability.theta_hat,
            difficulty_std=ctx.difficulty_std,
            meaningful_failures=ctx.meaningful_failures,
            problem_index=ctx.problem_index,
            problems_per_episode=ctx.problems_per_episode,
        )
        s_idx = _flat_bin_state(state, self.bin_spec)
        scores = self.q_table[s_idx].copy()
        eligible = eligible_action_indices(eligible_mask)
        best = max(eligible, key=lambda a: (float(scores[a]), -a))
        return int(best), scores


@dataclass(frozen=True)
class TrainedExtendedQResult:
    q_table: NDArray[np.float64]
    visitation_counts: NDArray[np.int64]
    updates_per_action: list[int]
    bin_spec: OnlineBinSpec
    learning_curve: list[Json]
    stop_reason: str
    passes_completed: int
    total_steps: int
    total_updates: int
    x_ref_metadata: Json
    train_seconds: float


def _argmax_changed_fraction(
    prev_q: NDArray[np.float64] | None,
    cur_q: NDArray[np.float64],
    visit_counts: NDArray[np.int64],
    min_visits: int,
) -> float:
    if prev_q is None:
        return 1.0
    state_visits = np.sum(visit_counts, axis=1)
    active = state_visits >= min_visits
    n_active = int(np.sum(active))
    if n_active == 0:
        return 0.0
    prev_best = np.argmax(prev_q[active], axis=1)
    cur_best = np.argmax(cur_q[active], axis=1)
    return float(np.mean(prev_best != cur_best))


def train_extended_q(
    pfa_model: LearnerModel,
    rl_train_profiles: Sequence[Profile],
    rl_val_profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    scale: float,
    *,
    bin_spec: OnlineBinSpec,
    d_bar_ref: float,
    seed: int,
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
    scenario_label: str,
    lr_strategy_name: str = "constant",
    lr_registry: LearningRateRegistry | None = None,
    discount: float = 1.0,
    use_gd4_reward: bool = False,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_fraction: float = 0.5,
    replay_capacity: int = 50000,
    replay_batch_size: int = 32,
    replay_warmup_steps: int = 1000,
    use_replay: bool = True,
    guard: PedagogicalGuardParams | None = None,
    stopping: StoppingRuleParams | None = None,
    history_observations_by_user: Mapping[str, Sequence[SubmissionObservation]] | None = None,
    base_estimators_by_user: Mapping[str, OnlineAbilityEstimator] | None = None,
    x_ref: ReferenceDecisionSet | None = None,
    eval_val_raw_every_pass: bool = True,
    rng_mode: str = "crn",
) -> TrainedExtendedQResult:
    """Train 144-state extended Tabular Q-learning with FIFO replay, R1/GD4 reward & unified X_ref stopping."""
    started = time.perf_counter()
    lr_strat = (lr_registry or default_learning_rate_registry()).get(lr_strategy_name)
    active_guard = guard or PedagogicalGuardParams()
    stop_cfg = stopping or StoppingRuleParams()
    use_history = initial_state.name == "history_terminal"
    base_est = (
        base_estimators_by_user
        if base_estimators_by_user is not None
        else (
            build_base_estimators_by_user(pfa_model, history_observations_by_user)
            if (use_history and history_observations_by_user is not None)
            else None
        )
    )
    active_x_ref = (
        x_ref
        if x_ref is not None
        else collect_reference_decision_set(
            pfa_model,
            rl_val_profiles,
            difficulties,
            settings,
            dynamics=dynamics,
            initial_state=initial_state,
            scenario_label=scenario_label,
            seed=int(seed),
            history_observations_by_user=history_observations_by_user,
            base_estimators_by_user=base_est,
            rng_mode=rng_mode,
        )
    )

    q_table = np.zeros((bin_spec.n_states, N_ACTIONS), dtype=np.float64)
    visit_counts = np.zeros((bin_spec.n_states, N_ACTIONS), dtype=np.int64)
    updates_per_action = np.zeros(N_ACTIONS, dtype=np.int64)
    replay_buf: ReplayBuffer = (
        FifoReplayBuffer(
            capacity=replay_capacity,
            batch_size=replay_batch_size,
            warmup_steps=replay_warmup_steps,
            seed=int(seed) * 100043 + 7,
        )
        if use_replay
        else NoneReplayBuffer()
    )

    order_rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
    explore_rng = np.random.default_rng(np.random.SeedSequence(int(seed) * 100019 + 3))

    total_budget_episodes = stop_cfg.max_passes * len(rl_train_profiles)
    decay_episodes = max(1, round(epsilon_decay_fraction * total_budget_episodes))
    episode_counter = 0
    total_steps = 0
    total_updates = 0
    prev_q_snapshot: NDArray[np.float64] | None = None
    prev_x_ref_actions: NDArray[np.int64] | None = None
    val_deploy_objs: list[float] = []
    curve: list[Json] = []
    stop_reason = "budget_exhausted"

    for pass_idx in range(1, stop_cfg.max_passes + 1):
        pass_start = time.perf_counter()
        order = order_rng.permutation(len(rl_train_profiles))
        pass_steps = 0
        for slot, prof_idx in enumerate(order):
            frac = min(1.0, float(episode_counter) / float(decay_episodes))
            eps = float(epsilon_start + frac * (epsilon_end - epsilon_start))
            episode_counter += 1
            profile = rl_train_profiles[int(prof_idx)]
            uid = str(profile["user_id"])
            env = LearnerEnv(
                pfa_model,
                profile,
                difficulties,
                settings,
                scale,
                dynamics=dynamics,
                initial_state=initial_state,
                rng_mode=rng_mode,
                scenario_label=scenario_label,
            )
            estimator = _episode_estimator(
                env_model=env.model,
                estimator_model=None,
                uid=uid,
                use_history=use_history,
                history_observations_by_user=history_observations_by_user,
                base_estimators_by_user=base_est,
            )
            env.reset(seed=train_env_seed(int(seed), pass_idx, slot))
            solved_sum = 0
            done = False
            while not done:
                diff_std = (
                    float(env.problem_difficulties[env.problem]) - pfa_model.difficulty_mean
                ) / (pfa_model.difficulty_sd)
                prev_s = int(env.cross_successes)
                prev_f_cross = int(env.cross_failures)
                prev_f_within = int(env.failures)
                ctx = build_online_context_from_step(
                    estimator=estimator,
                    difficulty_std=diff_std,
                    meaningful_failures=prev_f_within,
                    episode_solved_count=solved_sum,
                    problem_index=int(env.problem),
                    problems_per_episode=settings.problems_per_episode,
                    cross_successes=prev_s,
                    cross_failures=prev_f_cross,
                )
                state = bin_spec.state_bins(
                    theta_hat=ctx.ability.theta_hat,
                    difficulty_std=ctx.difficulty_std,
                    meaningful_failures=ctx.meaningful_failures,
                    problem_index=ctx.problem_index,
                    problems_per_episode=ctx.problems_per_episode,
                )
                s_idx = _flat_bin_state(state, bin_spec)
                mask = eligible_action_mask(prev_f_within, ctx.p_ac_no_hint, active_guard)
                eligible = eligible_action_indices(mask)
                if float(explore_rng.random()) < eps:
                    action = int(eligible[int(explore_rng.integers(len(eligible)))])
                else:
                    action = int(max(eligible, key=lambda a: (float(q_table[s_idx, a]), -a)))

                _, _, done, _, info = env.step(action)
                if use_gd4_reward:
                    r_t = float(info["ac"]) - float(settings.objective_lambda) * float(
                        info["hint_level"]
                    )
                else:
                    r_t = r1_step_reward(
                        int(info["ac"]),
                        int(info["hint_level"]),
                        objective_lambda=settings.objective_lambda,
                        d_bar_ref=d_bar_ref,
                    )
                estimator.observe_env_step(
                    difficulty_std=diff_std,
                    prev_cross_successes=prev_s,
                    prev_cross_failures=prev_f_cross,
                    prev_within_failures=prev_f_within,
                    new_meaningful_failures=int(info["new_meaningful_failures"]),
                    ac=int(info["ac"]),
                    hint_level=int(info["hint_level"]),
                )
                if info["problem_finished"]:
                    solved_sum += int(info["ac"])

                if done:
                    next_state = state
                else:
                    next_diff_std = (
                        float(env.problem_difficulties[env.problem]) - pfa_model.difficulty_mean
                    ) / pfa_model.difficulty_sd
                    next_est = estimator.estimate()
                    next_state = bin_spec.state_bins(
                        theta_hat=next_est.theta_hat,
                        difficulty_std=next_diff_std,
                        meaningful_failures=int(env.failures),
                        problem_index=int(env.problem),
                        problems_per_episode=settings.problems_per_episode,
                    )

                visit_counts[s_idx, action] += 1
                batch = replay_buf.push_and_sample(
                    Transition(state, action, r_t, next_state, bool(done))
                )
                for tr in batch:
                    tr_s = _flat_bin_state(tr.state, bin_spec)
                    n_sa = max(1, int(visit_counts[tr_s, tr.action]))
                    alpha_val = lr_strat.alpha(n_sa)
                    target = (
                        tr.reward
                        if tr.done
                        else tr.reward
                        + float(discount)
                        * float(np.max(q_table[_flat_bin_state(tr.next_state, bin_spec)]))
                    )
                    q_table[tr_s, tr.action] += alpha_val * (target - q_table[tr_s, tr.action])
                    updates_per_action[tr.action] += 1
                    total_updates += 1
                pass_steps += 1
                total_steps += 1

        # Auxiliary Q-state argmax log (kept for diagnostics; stopping rule uses unified X_ref)
        q_state_changed_frac = _argmax_changed_fraction(
            prev_q_snapshot, q_table, visit_counts, stop_cfg.q_min_visitation
        )
        prev_q_snapshot = q_table.copy()
        q_inner = ExtendedQPolicy(q_table, bin_spec)
        deploy_wrapper = DeployablePolicyWrapper(q_inner, active_guard, apply_pedagogical_mask=True)
        val_deploy = evaluate_online_policy_outcomes(
            pfa_model,
            rl_val_profiles,
            difficulties,
            settings,
            deploy_wrapper,
            seed=int(seed),
            scale=scale,
            dynamics=dynamics,
            initial_state=initial_state,
            scenario_label=scenario_label,
            history_observations_by_user=history_observations_by_user,
            base_estimators_by_user=base_est,
            bin_spec=bin_spec,
            rng_mode=rng_mode,
        )
        cur_x_ref_actions = predict_actions_on_reference_set(deploy_wrapper, active_x_ref)
        x_ref_change_frac = x_ref_argmax_disagreement_rate(prev_x_ref_actions, cur_x_ref_actions)
        prev_x_ref_actions = cur_x_ref_actions

        val_deploy_objs.append(val_deploy.metrics.objective)
        should_stop, reason = check_stopping_rule(
            val_deploy_objs, x_ref_change_frac, params=stop_cfg
        )
        is_final_pass = bool(should_stop and reason is not None) or pass_idx == stop_cfg.max_passes
        val_raw_obj: float | None = None
        if eval_val_raw_every_pass or is_final_pass:
            val_raw = evaluate_online_policy_outcomes(
                pfa_model,
                rl_val_profiles,
                difficulties,
                settings,
                DeployablePolicyWrapper(q_inner, active_guard, apply_pedagogical_mask=False),
                seed=int(seed),
                scale=scale,
                dynamics=dynamics,
                initial_state=initial_state,
                scenario_label=scenario_label,
                history_observations_by_user=history_observations_by_user,
                base_estimators_by_user=base_est,
                bin_spec=bin_spec,
                rng_mode=rng_mode,
            )
            val_raw_obj = val_raw.metrics.objective

        n_states_ge_20 = int(np.sum(np.sum(visit_counts, axis=1) >= stop_cfg.q_min_visitation))
        curve.append(
            {
                "pass": pass_idx,
                "steps": pass_steps,
                "val_deploy_objective": val_deploy.metrics.objective,
                "val_deploy_ac": val_deploy.metrics.ac_rate,
                "val_deploy_mean_hint": val_deploy.metrics.mean_hint,
                "val_raw_objective": val_raw_obj,
                "x_ref_argmax_change_frac": x_ref_change_frac,
                "x_ref_n_decisions": active_x_ref.n_decisions,
                "q_visited_state_argmax_change_frac": q_state_changed_frac,
                "n_states_visits_ge_20": n_states_ge_20,
                "updates_per_action": [int(v) for v in updates_per_action],
                "pass_seconds": float(time.perf_counter() - pass_start),
            }
        )
        if should_stop and reason is not None:
            stop_reason = reason
            break

    return TrainedExtendedQResult(
        q_table=q_table,
        visitation_counts=visit_counts,
        updates_per_action=[int(v) for v in updates_per_action],
        bin_spec=bin_spec,
        learning_curve=curve,
        stop_reason=stop_reason,
        passes_completed=len(curve),
        total_steps=total_steps,
        total_updates=total_updates,
        x_ref_metadata=active_x_ref.metadata(),
        train_seconds=float(time.perf_counter() - started),
    )


# ---------------------------------------------------------------------------
# (c) Parameterized Threshold Policy selected strictly by grid on RL-val
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdPolicyParams:
    p_ac_threshold: float
    min_failures_to_hint: int
    max_hint_level: int = 4


class ThresholdContextPolicy:
    """Parameterized threshold policy on predicted P(AC | no hint) and meaningful_failures."""

    def __init__(self, params: ThresholdPolicyParams, *, policy_name: str = "threshold") -> None:
        self.params = params
        self._name = policy_name

    @property
    def name(self) -> str:
        return self._name

    def score_actions(
        self,
        ctx: OnlineFeatureContext,
        eligible_mask: tuple[bool, bool, bool, bool, bool],
    ) -> tuple[int, NDArray[np.float64] | None]:
        if (
            ctx.meaningful_failures < self.params.min_failures_to_hint
            or ctx.p_ac_no_hint >= self.params.p_ac_threshold
        ):
            return 0, None
        raw = min(
            self.params.max_hint_level,
            1 + (ctx.meaningful_failures - self.params.min_failures_to_hint),
        )
        for level in range(raw, -1, -1):
            if eligible_mask[level]:
                return int(level), None
        return 0, None


def rank_threshold_grid_candidates(
    candidates: Sequence[tuple[ThresholdPolicyParams, float, Json]],
) -> tuple[ThresholdPolicyParams, list[Json]]:
    """Select best threshold candidate with deterministic conservative tie-break (shared seq/parallel)."""
    if not candidates:
        raise ValueError("rank_threshold_grid_candidates requires at least one candidate")
    # Break ties in favor of simpler / more conservative policy (lower max_hint, higher min_f, lower p_thr)
    best_params, _, _ = max(
        candidates,
        key=lambda item: (
            item[1],
            -item[0].max_hint_level,
            item[0].min_failures_to_hint,
            -item[0].p_ac_threshold,
        ),
    )
    return best_params, [row for _, _, row in candidates]


def select_threshold_policy_on_val(
    pfa_model: LearnerModel,
    rl_val_profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    scale: float,
    *,
    p_ac_thresholds: Sequence[float],
    min_failures_grid: Sequence[int],
    max_hint_levels: Sequence[int] = (1, 2, 4),
    seeds: Sequence[int],
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
    scenario_label: str,
    guard: PedagogicalGuardParams | None = None,
    history_observations_by_user: Mapping[str, Sequence[SubmissionObservation]] | None = None,
    base_estimators_by_user: Mapping[str, OnlineAbilityEstimator] | None = None,
    rng_mode: str = "crn",
) -> tuple[ThresholdPolicyParams, list[Json]]:
    """Grid-search threshold parameters strictly on RL-val (maximizing pi_deploy objective)."""
    active_guard = guard or PedagogicalGuardParams()
    use_history = initial_state.name == "history_terminal"
    base_est = (
        base_estimators_by_user
        if base_estimators_by_user is not None
        else (
            build_base_estimators_by_user(pfa_model, history_observations_by_user)
            if (use_history and history_observations_by_user is not None)
            else None
        )
    )
    candidates: list[tuple[ThresholdPolicyParams, float, Json]] = []
    for p_thr in p_ac_thresholds:
        for min_f in min_failures_grid:
            for max_h in max_hint_levels:
                params = ThresholdPolicyParams(float(p_thr), int(min_f), int(max_h))
                wrapper = DeployablePolicyWrapper(
                    ThresholdContextPolicy(params), active_guard, apply_pedagogical_mask=True
                )
                objs: list[float] = []
                for s in seeds:
                    res = evaluate_online_policy_outcomes(
                        pfa_model,
                        rl_val_profiles,
                        difficulties,
                        settings,
                        wrapper,
                        seed=int(s),
                        scale=scale,
                        dynamics=dynamics,
                        initial_state=initial_state,
                        scenario_label=scenario_label,
                        history_observations_by_user=history_observations_by_user,
                        base_estimators_by_user=base_est,
                        rng_mode=rng_mode,
                    )
                    objs.append(res.metrics.objective)
                mean_obj = float(np.mean(objs))
                row: Json = {
                    "p_ac_threshold": params.p_ac_threshold,
                    "min_failures_to_hint": params.min_failures_to_hint,
                    "max_hint_level": params.max_hint_level,
                    "val_deploy_objective_mean": mean_obj,
                }
                candidates.append((params, mean_obj, row))

    return rank_threshold_grid_candidates(candidates)
