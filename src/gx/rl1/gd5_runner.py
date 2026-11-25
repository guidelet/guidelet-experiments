"""Two-phase RL-1 Stage 5 (GĐ5) experiment runner: Phase 0 gates -> Phase 1 RL-train/RL-val freeze -> Phase 2 RL-test."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gx.blackout import BlackoutGuard, JsonStateStore
from gx.config import (
    RL1,
    ExperimentConfig,
    PfaSimScenarioConfig,
    PolicySpec,
    RL1Gd5Config,
)
from gx.ports import Json, Metrics, Tracking
from gx.rl1.env import DynamicsRegistry, default_dynamics_registry
from gx.rl1.evaluation import build_sensitivity_report, evaluate
from gx.rl1.experiment import _bind_guard, _fit_learner, save_and_checkpoint
from gx.rl1.feature_builder import (
    OnlineBinSpec,
    default_feature_builder_registry,
)
from gx.rl1.gd5_gates import (
    DeploymentGateParams,
    ValCandidateSummary,
    ValSelectionFreeze,
    compute_val_seed_delta_sd_by_scale,
    evaluate_deployment_gate,
    select_candidate_and_reference_on_val,
)
from gx.rl1.gd5_learners import (
    DisjointLinUCBModel,
    DisjointLinUCBPolicy,
    ExtendedQPolicy,
    OnlineEvalSummary,
    ReferenceDecisionSet,
    StoppingRuleParams,
    ThresholdContextPolicy,
    ThresholdPolicyParams,
    collect_reference_decision_set,
    estimate_d_bar_ref,
    evaluate_gd4_q_policy_outcomes,
    evaluate_online_policy_outcomes,
    evaluate_oracle_outcomes,
    rank_threshold_grid_candidates,
    train_disjoint_linucb,
    train_extended_q,
    validate_r1_ranking_alignment,
)
from gx.rl1.initial_state import InitialStateRegistry, default_initial_state_registry
from gx.rl1.model import (
    LearnerModel,
    LearnerRegistry,
    default_learner_registry,
    infer_test_profiles_with_summary,
    infer_training_profiles_with_summary,
    with_coefficients,
)
from gx.rl1.online_ability import (
    SubmissionObservation,
    build_base_estimators_by_user,
    extract_history_observations_by_user,
)
from gx.rl1.paired_eval import (
    PersonaEpisodeOutcome,
    _aggregate_outcomes_across_seeds,
    build_three_source_uncertainty_report,
    evaluate_policy_outcomes,
    paired_cluster_bootstrap,
    pooled_metrics,
    split_val_and_test_personas,
)
from gx.rl1.pedagogical import (
    DeployablePolicyWrapper,
    DiagnosticGreedyOraclePolicy,
    PedagogicalGuardParams,
    build_guarded_fixed_policy,
)
from gx.rl1.pfa_sim import (
    PfaSimError,
    PfaSimReproducibilityError,
    _check_pfa_model_gate,
    _check_sim_reproducibility_gate,
    _prepare_sim_data,
    _serialize_fitted_model,
)
from gx.rl1.policies import PolicyRegistry, default_registry
from gx.rl1.q_learning import GreedyQTablePolicy, TabularQConfig, TabularQLearner
from gx.rl1.replay import default_replay_registry
from gx.rl1.rewards import default_reward_registry
from gx.rl1.types import Profile
from gx.run import RunLifecycle, Services

logger = logging.getLogger(__name__)

GD5_DISCLOSURE = (
    "GĐ5 dùng PFA mở rộng (gamma, b_d; rho = b_w = 0) với bộ ước lượng năng lực MAP trực tuyến "
    "loại quan sát có gợi ý, đánh giá ghép cặp CRN + bootstrap phân cụm 5.000 lần theo persona, "
    "và cổng R5.5 đóng băng trước khi mở RL-test. Các tác động gợi ý vẫn là giả định simulator "
    "(L10); không suy ra hiệu quả học thực tế trên sinh viên."
)
GUARDED_FIXED_NAMES: tuple[str, ...] = (
    "NONE+guard",
    "random+guard",
    "heuristic+guard",
    "WHAT+guard",
)
RAW_FIXED_NAMES: tuple[str, ...] = ("NONE", "random", "heuristic", "WHAT")


def _scale_key(scale: float) -> str:
    val = float(scale)
    return "0" if val == 0.0 else f"{val:.6g}"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialize_outcomes(outcomes: Sequence[PersonaEpisodeOutcome]) -> list[Json]:
    return [
        {
            "user_id": o.user_id,
            "solved_sum": int(o.solved_sum),
            "n_problems": int(o.n_problems),
            "hint_sum": int(o.hint_sum),
            "n_decisions": int(o.n_decisions),
            "dropout_sum": int(o.dropout_sum),
        }
        for o in outcomes
    ]


def _deserialize_outcomes(rows: Sequence[Json]) -> list[PersonaEpisodeOutcome]:
    return [
        PersonaEpisodeOutcome(
            user_id=str(r["user_id"]),
            solved_sum=int(r["solved_sum"]),
            n_problems=int(r["n_problems"]),
            hint_sum=int(r["hint_sum"]),
            n_decisions=int(r["n_decisions"]),
            dropout_sum=int(r["dropout_sum"]),
        )
        for r in rows
    ]


def _serialize_eval_summary(summary: OnlineEvalSummary) -> Json:
    return {
        "outcomes": _serialize_outcomes(summary.outcomes),
        "metrics": asdict(summary.metrics),
        "action_counts_by_ability_bin": summary.action_counts_by_ability_bin,
        "total_decisions": int(summary.total_decisions),
        "n_fallbacks": int(summary.n_fallbacks),
        "n_pedagogical_clamped": int(summary.n_pedagogical_clamped),
        "n_pedagogical_violations": int(summary.n_pedagogical_violations),
    }


def _guard_from_config(gd5: RL1Gd5Config) -> PedagogicalGuardParams:
    g = gd5.pedagogical_guard
    return PedagogicalGuardParams(
        enabled=g.enabled,
        cap_by_meaningful_failures=g.cap_by_meaningful_failures,
        high_ac_threshold=g.high_ac_threshold,
        high_ac_max_hint=g.high_ac_max_hint,
        heuristic_k=g.heuristic_k,
    )


def _stopping_from_config(gd5: RL1Gd5Config) -> StoppingRuleParams:
    s = gd5.stopping
    return StoppingRuleParams(
        min_passes=s.min_passes,
        max_passes=s.max_passes,
        window=s.window,
        val_obj_range_tol=s.val_obj_range_tol,
        x_ref_argmax_change_tol=s.x_ref_argmax_change_tol,
        x_ref_policy=s.x_ref_policy,
        x_ref_split=s.x_ref_split,
        q_min_visitation=s.q_min_visitation,
    )


def _gate_params_from_config(gd5: RL1Gd5Config) -> DeploymentGateParams:
    g = gd5.deployment_gate
    return DeploymentGateParams(
        min_ci95_low_main_scale=g.min_ci95_low_main_scale,
        max_other_scale_loss_sd_mult=g.max_other_scale_loss_sd_mult,
        require_zero_pedagogical_violations=g.require_zero_pedagogical_violations,
        min_positive_seed_fraction=g.min_positive_seed_fraction,
        require_loso_positive=g.require_loso_positive,
    )


def _scenario_rl1(base: RL1, scenario: PfaSimScenarioConfig) -> RL1:
    if scenario.problems_per_episode is None:
        return base
    return base.model_copy(update={"problems_per_episode": scenario.problems_per_episode})


def _gd5_checkpoint_signature(config: ExperimentConfig) -> Json:
    assert config.rl1 is not None and config.rl1.gd5 is not None
    raw = {
        "seed": config.seed,
        "dataset": config.dataset.model_dump(mode="json"),
        "rl1_core": {
            "actions": config.rl1.actions,
            "policies": [p.model_dump(mode="json") for p in config.rl1.policies],
            "objective_lambda": config.rl1.objective_lambda,
            "heuristic_k": config.rl1.heuristic_k,
            "problems_per_episode": config.rl1.problems_per_episode,
            "max_meaningful_failures": config.rl1.max_meaningful_failures,
            "max_decisions_per_problem": config.rl1.max_decisions_per_problem,
            "hints": config.rl1.hints.model_dump(mode="json"),
        },
        "gd5": config.rl1.gd5.model_dump(mode="json"),
    }
    normalized = json.loads(json.dumps(raw))
    assert isinstance(normalized, dict)
    return normalized


# ---------------------------------------------------------------------------
# Picklable top-level worker functions for ProcessPoolExecutor (CPU-only)
# ---------------------------------------------------------------------------


def _serialize_linucb_model(model: DisjointLinUCBModel) -> Json:
    return {
        "kind": "linucb",
        "feature_dim": model.feature_dim,
        "n_actions": model.n_actions,
        "A": model.A.tolist(),
        "b": model.b.tolist(),
        "updates_per_action": [int(v) for v in model.updates_per_action],
    }


def _deserialize_linucb_model(payload: Json) -> DisjointLinUCBModel:
    m = DisjointLinUCBModel(int(payload["feature_dim"]), n_actions=int(payload["n_actions"]))
    m.A = np.asarray(payload["A"], dtype=np.float64)
    m.b = np.asarray(payload["b"], dtype=np.float64)
    m.updates_per_action = np.asarray(payload["updates_per_action"], dtype=np.int64)
    return m


def _serialize_extended_q(
    q_table: np.ndarray[Any, np.dtype[np.float64]],
    visitation: np.ndarray[Any, np.dtype[np.int64]],
    bin_spec: OnlineBinSpec,
) -> Json:
    return {
        "kind": "q-extended",
        "q_table": q_table.tolist(),
        "visitation_counts": visitation.tolist(),
        "bin_spec": bin_spec.to_dict(),
    }


def _deserialize_extended_q(
    payload: Json,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], OnlineBinSpec]:
    bs = payload["bin_spec"]
    bin_spec = OnlineBinSpec(
        ability_edges=tuple(float(v) for v in bs["ability_edges"]),
        difficulty_edges=tuple(float(v) for v in bs["difficulty_edges"]),
        n_failure_bins=int(bs["n_failure_bins"]),
        n_progress_bins=int(bs["n_progress_bins"]),
        source_split=str(bs.get("source_split", "rl_train")),
    )
    q_table = np.asarray(payload["q_table"], dtype=np.float64)
    return q_table, bin_spec


def _serialize_gd4_q(
    policy: GreedyQTablePolicy,
    *,
    max_meaningful_failures: int,
    problems_per_episode: int,
) -> Json:
    return {
        "kind": "q-replay-gd4",
        "q_table": policy.q_table.tolist(),
        "max_meaningful_failures": int(max_meaningful_failures),
        "problems_per_episode": int(problems_per_episode),
    }


def _deserialize_gd4_q(payload: Json) -> GreedyQTablePolicy:
    return GreedyQTablePolicy(
        np.asarray(payload["q_table"], dtype=np.float64),
        max_meaningful_failures=int(payload["max_meaningful_failures"]),
        problems_per_episode=int(payload["problems_per_episode"]),
    )


@dataclass(frozen=True)
class _TrainJobSpec:
    job_key: str
    method: str  # "linucb", "q-ext", "q-replay-gd4"
    policy_label: str
    scenario_label: str
    scale: float
    seed: int
    model_dict: Json
    rl_train_profiles: list[Profile]
    rl_val_profiles: list[Profile]
    val_difficulties: list[float]
    settings_dict: Json
    dynamics_name: str
    initial_state_name: str
    guard_dict: Json
    stopping_dict: Json
    d_bar_ref: float
    bin_spec_dict: Json
    history_obs: dict[str, list[SubmissionObservation]] | None
    params: Json
    rng_mode: str = "crn"


def _run_train_job(spec: _TrainJobSpec) -> tuple[str, Json, Json]:
    """Execute one independent (method, scenario, scale, seed) training + RL-val eval job."""
    pfa_model = LearnerModel(**spec.model_dict)
    settings = RL1.model_validate(spec.settings_dict)
    dyn = default_dynamics_registry().get(spec.dynamics_name)
    init_s = default_initial_state_registry().get(spec.initial_state_name)
    guard = PedagogicalGuardParams(**spec.guard_dict)
    stopping = StoppingRuleParams(**spec.stopping_dict)
    bs_raw = spec.bin_spec_dict
    bin_spec = OnlineBinSpec(
        ability_edges=tuple(float(v) for v in bs_raw["ability_edges"]),
        difficulty_edges=tuple(float(v) for v in bs_raw["difficulty_edges"]),
        n_failure_bins=int(bs_raw["n_failure_bins"]),
        n_progress_bins=int(bs_raw["n_progress_bins"]),
        source_split=str(bs_raw.get("source_split", "rl_train")),
    )
    use_hist = init_s.name == "history_terminal"
    base_est = (
        build_base_estimators_by_user(pfa_model, spec.history_obs)
        if (use_hist and spec.history_obs is not None)
        else None
    )

    if spec.method == "linucb":
        alpha_ucb = float(spec.params["alpha_ucb"])
        fb_name = str(spec.params["feature_builder"])
        res = train_disjoint_linucb(
            pfa_model,
            spec.rl_train_profiles,
            spec.rl_val_profiles,
            spec.val_difficulties,
            settings,
            spec.scale,
            alpha_ucb=alpha_ucb,
            d_bar_ref=spec.d_bar_ref,
            seed=spec.seed,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            feature_builder_name=fb_name,
            guard=guard,
            stopping=stopping,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            eval_val_raw_every_pass=False,
            rng_mode=spec.rng_mode,
        )
        fb = default_feature_builder_registry().get(fb_name)
        greedy = DisjointLinUCBPolicy(res.model, fb, alpha_ucb=0.0, policy_name=spec.policy_label)
        val_dep = evaluate_online_policy_outcomes(
            pfa_model,
            spec.rl_val_profiles,
            spec.val_difficulties,
            settings,
            DeployablePolicyWrapper(greedy, guard, apply_pedagogical_mask=True),
            seed=spec.seed,
            scale=spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            bin_spec=bin_spec,
            rng_mode=spec.rng_mode,
        )
        val_raw = evaluate_online_policy_outcomes(
            pfa_model,
            spec.rl_val_profiles,
            spec.val_difficulties,
            settings,
            DeployablePolicyWrapper(greedy, guard, apply_pedagogical_mask=False),
            seed=spec.seed,
            scale=spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            bin_spec=bin_spec,
            rng_mode=spec.rng_mode,
        )
        artifact = {
            **_serialize_linucb_model(res.model),
            "feature_builder": fb_name,
            "alpha_ucb": alpha_ucb,
        }
        summary: Json = {
            "policy_label": spec.policy_label,
            "method": "linucb",
            "scenario": spec.scenario_label,
            "scale": float(spec.scale),
            "seed": int(spec.seed),
            "params": spec.params,
            "stop_reason": res.stop_reason,
            "passes_completed": int(res.passes_completed),
            "total_steps": int(res.total_steps),
            "updates_per_action": res.updates_per_action,
            "train_seconds": float(res.train_seconds),
            "x_ref_metadata": res.x_ref_metadata,
            "learning_curve": res.learning_curve,
            "val_deploy": _serialize_eval_summary(val_dep),
            "val_raw": _serialize_eval_summary(val_raw),
        }
        return spec.job_key, summary, artifact

    if spec.method == "q-ext":
        lr_name = str(spec.params["lr_strategy"])
        discount = float(spec.params["discount"])
        use_gd4_reward = bool(spec.params.get("use_gd4_reward", False))
        ablation = str(spec.params.get("ablation", "full"))
        eff_bin_spec = bin_spec
        if ablation == "online-ability-only":
            eff_bin_spec = OnlineBinSpec(
                ability_edges=bin_spec.ability_edges,
                difficulty_edges=(1e9,),
                n_failure_bins=bin_spec.n_failure_bins,
                n_progress_bins=bin_spec.n_progress_bins,
                source_split=bin_spec.source_split,
            )
        elif ablation == "online-diff-only":
            eff_bin_spec = OnlineBinSpec(
                ability_edges=(1e9,),
                difficulty_edges=bin_spec.difficulty_edges,
                n_failure_bins=bin_spec.n_failure_bins,
                n_progress_bins=bin_spec.n_progress_bins,
                source_split=bin_spec.source_split,
            )
        elif ablation == "online-no-ability-no-diff":
            eff_bin_spec = OnlineBinSpec(
                ability_edges=(1e9,),
                difficulty_edges=(1e9,),
                n_failure_bins=bin_spec.n_failure_bins,
                n_progress_bins=bin_spec.n_progress_bins,
                source_split=bin_spec.source_split,
            )
        res_q = train_extended_q(
            pfa_model,
            spec.rl_train_profiles,
            spec.rl_val_profiles,
            spec.val_difficulties,
            settings,
            spec.scale,
            bin_spec=eff_bin_spec,
            d_bar_ref=spec.d_bar_ref,
            seed=spec.seed,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            lr_strategy_name=lr_name,
            discount=discount,
            use_gd4_reward=use_gd4_reward,
            epsilon_start=float(spec.params["epsilon_start"]),
            epsilon_end=float(spec.params["epsilon_end"]),
            epsilon_decay_fraction=float(spec.params["epsilon_decay_fraction"]),
            replay_capacity=int(spec.params["replay_capacity"]),
            replay_batch_size=int(spec.params["replay_batch_size"]),
            replay_warmup_steps=int(spec.params["replay_warmup_steps"]),
            use_replay=True,
            guard=guard,
            stopping=stopping,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            eval_val_raw_every_pass=False,
            rng_mode=spec.rng_mode,
        )
        q_inner = ExtendedQPolicy(res_q.q_table, eff_bin_spec, policy_name=spec.policy_label)
        val_dep = evaluate_online_policy_outcomes(
            pfa_model,
            spec.rl_val_profiles,
            spec.val_difficulties,
            settings,
            DeployablePolicyWrapper(q_inner, guard, apply_pedagogical_mask=True),
            seed=spec.seed,
            scale=spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            bin_spec=bin_spec,
            rng_mode=spec.rng_mode,
        )
        val_raw = evaluate_online_policy_outcomes(
            pfa_model,
            spec.rl_val_profiles,
            spec.val_difficulties,
            settings,
            DeployablePolicyWrapper(q_inner, guard, apply_pedagogical_mask=False),
            seed=spec.seed,
            scale=spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            bin_spec=bin_spec,
            rng_mode=spec.rng_mode,
        )
        artifact = _serialize_extended_q(res_q.q_table, res_q.visitation_counts, eff_bin_spec)
        summary = {
            "policy_label": spec.policy_label,
            "method": f"q-ext-{'const' if lr_name == 'constant' else 'decay'}",
            "scenario": spec.scenario_label,
            "scale": float(spec.scale),
            "seed": int(spec.seed),
            "params": spec.params,
            "stop_reason": res_q.stop_reason,
            "passes_completed": int(res_q.passes_completed),
            "total_steps": int(res_q.total_steps),
            "total_updates": int(res_q.total_updates),
            "updates_per_action": res_q.updates_per_action,
            "n_states_visits_ge_20": int(
                np.sum(np.sum(res_q.visitation_counts, axis=1) >= stopping.q_min_visitation)
            ),
            "train_seconds": float(res_q.train_seconds),
            "x_ref_metadata": res_q.x_ref_metadata,
            "learning_curve": res_q.learning_curve,
            "val_deploy": _serialize_eval_summary(val_dep),
            "val_raw": _serialize_eval_summary(val_raw),
        }
        return spec.job_key, summary, artifact

    if spec.method == "q-replay-gd4":
        q_cfg = TabularQConfig(
            alpha=0.1,
            discount=float(spec.params["gd4_reward_discount"]),
            epsilon_start=float(spec.params["epsilon_start"]),
            epsilon_end=float(spec.params["epsilon_end"]),
            epsilon_decay_fraction=float(spec.params["epsilon_decay_fraction"]),
            n_train_passes=int(spec.params["gd4_replay_passes"]),
            seed=spec.seed,
            reward_name="objective",
            replay_name="fifo",
            replay_capacity=int(spec.params["replay_capacity"]),
            replay_batch_size=int(spec.params["replay_batch_size"]),
            replay_warmup_steps=int(spec.params["replay_warmup_steps"]),
        )
        learner = TabularQLearner(
            q_cfg,
            reward_registry=default_reward_registry(),
            replay_registry=default_replay_registry(),
        )
        trained = learner.train(
            pfa_model,
            spec.rl_train_profiles,
            spec.val_difficulties,
            settings,
            spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            eval_val_curve=False,
        )
        val_dep = evaluate_gd4_q_policy_outcomes(
            pfa_model,
            spec.rl_val_profiles,
            spec.val_difficulties,
            settings,
            trained.policy,
            seed=spec.seed,
            scale=spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            guard=guard,
            apply_pedagogical_mask=True,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            bin_spec=bin_spec,
            rng_mode=spec.rng_mode,
        )
        val_raw = evaluate_gd4_q_policy_outcomes(
            pfa_model,
            spec.rl_val_profiles,
            spec.val_difficulties,
            settings,
            trained.policy,
            seed=spec.seed,
            scale=spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            guard=guard,
            apply_pedagogical_mask=False,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            bin_spec=bin_spec,
            rng_mode=spec.rng_mode,
        )
        artifact = _serialize_gd4_q(
            trained.policy,
            max_meaningful_failures=settings.max_meaningful_failures,
            problems_per_episode=settings.problems_per_episode,
        )
        summary = {
            "policy_label": spec.policy_label,
            "method": "q-replay-gd4",
            "scenario": spec.scenario_label,
            "scale": float(spec.scale),
            "seed": int(spec.seed),
            "params": spec.params,
            "stop_reason": "fixed_gd4_passes",
            "passes_completed": int(q_cfg.n_train_passes),
            "total_steps": int(trained.total_steps),
            "total_updates": int(trained.total_updates),
            "train_seconds": float(trained.train_seconds),
            "val_deploy": _serialize_eval_summary(val_dep),
            "val_raw": _serialize_eval_summary(val_raw),
        }
        return spec.job_key, summary, artifact

    raise ValueError(f"Unknown GD5 training job method: {spec.method!r}")


@dataclass(frozen=True)
class _EvalJobSpec:
    job_key: str
    policy_kind: str  # "guarded_fixed", "raw_fixed", "threshold", "linucb", "q-ext", "q-replay-gd4", "oracle"
    policy_label: str
    scenario_label: str
    scale: float
    seed: int
    model_dict: Json
    profiles: list[Profile]
    difficulties: list[float]
    settings_dict: Json
    dynamics_name: str
    initial_state_name: str
    guard_dict: Json
    bin_spec_dict: Json
    history_obs: dict[str, list[SubmissionObservation]] | None
    policy_payload: Json
    apply_pedagogical_mask: bool = True
    rng_mode: str = "crn"


def _run_eval_job(spec: _EvalJobSpec) -> tuple[str, Json]:
    """Execute one independent policy evaluation job on RL-val or RL-test."""
    pfa_model = LearnerModel(**spec.model_dict)
    settings = RL1.model_validate(spec.settings_dict)
    dyn = default_dynamics_registry().get(spec.dynamics_name)
    init_s = default_initial_state_registry().get(spec.initial_state_name)
    guard = PedagogicalGuardParams(**spec.guard_dict)
    bs_raw = spec.bin_spec_dict
    bin_spec = OnlineBinSpec(
        ability_edges=tuple(float(v) for v in bs_raw["ability_edges"]),
        difficulty_edges=tuple(float(v) for v in bs_raw["difficulty_edges"]),
        n_failure_bins=int(bs_raw["n_failure_bins"]),
        n_progress_bins=int(bs_raw["n_progress_bins"]),
        source_split=str(bs_raw.get("source_split", "rl_train")),
    )
    use_hist = init_s.name == "history_terminal"
    base_est = (
        build_base_estimators_by_user(pfa_model, spec.history_obs)
        if (use_hist and spec.history_obs is not None)
        else None
    )

    if spec.policy_kind == "raw_fixed":
        base_name = str(spec.policy_payload["base_name"])
        pol_reg = default_registry(settings.heuristic_k)
        pol_spec = PolicySpec(
            name=base_name,
            parameters={"k": settings.heuristic_k} if base_name == "heuristic" else {},
        )
        outcomes, metrics = evaluate_policy_outcomes(
            pfa_model,
            spec.profiles,
            spec.difficulties,
            settings,
            pol_reg,
            pol_spec,
            seed=spec.seed,
            scale=spec.scale,
            scenario_label=spec.scenario_label,
            rng_mode=spec.rng_mode,
            dynamics=dyn,
            initial_state=init_s,
        )
        return spec.job_key, {
            "outcomes": _serialize_outcomes(outcomes),
            "metrics": asdict(metrics),
            "action_counts_by_ability_bin": {},
            "total_decisions": int(metrics.total_decisions),
            "n_fallbacks": 0,
            "n_pedagogical_clamped": 0,
            "n_pedagogical_violations": 0,
        }

    if spec.policy_kind == "oracle":
        oracle = DiagnosticGreedyOraclePolicy(pfa_model, dyn, settings, spec.scale)
        outcomes, metrics = evaluate_oracle_outcomes(
            pfa_model,
            spec.profiles,
            spec.difficulties,
            settings,
            oracle,
            seed=spec.seed,
            scale=spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            rng_mode=spec.rng_mode,
        )
        return spec.job_key, {
            "outcomes": _serialize_outcomes(outcomes),
            "metrics": asdict(metrics),
            "action_counts_by_ability_bin": {},
            "total_decisions": int(metrics.total_decisions),
            "n_fallbacks": 0,
            "n_pedagogical_clamped": 0,
            "n_pedagogical_violations": 0,
        }

    if spec.policy_kind == "q-replay-gd4":
        q_pol = _deserialize_gd4_q(spec.policy_payload)
        res = evaluate_gd4_q_policy_outcomes(
            pfa_model,
            spec.profiles,
            spec.difficulties,
            settings,
            q_pol,
            seed=spec.seed,
            scale=spec.scale,
            dynamics=dyn,
            initial_state=init_s,
            scenario_label=spec.scenario_label,
            guard=guard,
            apply_pedagogical_mask=spec.apply_pedagogical_mask,
            history_observations_by_user=spec.history_obs,
            base_estimators_by_user=base_est,
            bin_spec=bin_spec,
            rng_mode=spec.rng_mode,
        )
        return spec.job_key, _serialize_eval_summary(res)

    if spec.policy_kind == "guarded_fixed":
        base_name = str(spec.policy_payload["base_name"])
        wrapper = build_guarded_fixed_policy(
            base_name, guard, heuristic_k=settings.heuristic_k, seed=spec.seed
        )
    elif spec.policy_kind == "threshold":
        tp = ThresholdPolicyParams(
            p_ac_threshold=float(spec.policy_payload["p_ac_threshold"]),
            min_failures_to_hint=int(spec.policy_payload["min_failures_to_hint"]),
            max_hint_level=int(spec.policy_payload["max_hint_level"]),
        )
        wrapper = DeployablePolicyWrapper(
            ThresholdContextPolicy(tp, policy_name=spec.policy_label),
            guard,
            apply_pedagogical_mask=spec.apply_pedagogical_mask,
        )
    elif spec.policy_kind == "linucb":
        bandit = _deserialize_linucb_model(spec.policy_payload)
        fb = default_feature_builder_registry().get(str(spec.policy_payload["feature_builder"]))
        wrapper = DeployablePolicyWrapper(
            DisjointLinUCBPolicy(bandit, fb, alpha_ucb=0.0, policy_name=spec.policy_label),
            guard,
            apply_pedagogical_mask=spec.apply_pedagogical_mask,
        )
    elif spec.policy_kind == "q-ext":
        q_table, eff_bs = _deserialize_extended_q(spec.policy_payload)
        wrapper = DeployablePolicyWrapper(
            ExtendedQPolicy(q_table, eff_bs, policy_name=spec.policy_label),
            guard,
            apply_pedagogical_mask=spec.apply_pedagogical_mask,
        )
    else:
        raise ValueError(f"Unknown GD5 eval job policy_kind: {spec.policy_kind!r}")

    res = evaluate_online_policy_outcomes(
        pfa_model,
        spec.profiles,
        spec.difficulties,
        settings,
        wrapper,
        seed=spec.seed,
        scale=spec.scale,
        dynamics=dyn,
        initial_state=init_s,
        scenario_label=spec.scenario_label,
        history_observations_by_user=spec.history_obs,
        base_estimators_by_user=base_est,
        bin_spec=bin_spec,
        rng_mode=spec.rng_mode,
    )
    return spec.job_key, _serialize_eval_summary(res)


# ---------------------------------------------------------------------------
# Report builder (markdown + concise tables, never using "converged"/"hội tụ")
# ---------------------------------------------------------------------------


def _build_gd5_report(payload: Json) -> str:
    lines: list[str] = [
        "# RL-1 Stage 5 (GĐ5) Report",
        "",
        f"Source: `{payload['source']}` | Git SHA: `{payload['git_sha']}`",
        "",
        f"> {GD5_DISCLOSURE}",
        "",
        "## 1. Phase 0 — Reproducibility Gates (Legacy Mode, Fail-Fast)",
        "",
    ]
    gates = payload["phase0_reproducibility_gates"]
    for gname, gval in gates.items():
        if isinstance(gval, dict) and "passed" in gval:
            lines.append(
                f"- `{gname}`: **{'PASS' if gval['passed'] else 'FAIL'}** (expected run `{gval.get('expected_run_id')}`)"
            )
            if "actual_objectives" in gval:
                for p, v in gval["actual_objectives"].items():
                    exp = gval["expected_objectives"].get(p)
                    diff = gval["objective_diffs"].get(p)
                    lines.append(f"  - `{p}`: actual={v:.5f}, expected={exp:.5f}, diff={diff:.2e}")
    lines.append("")

    freeze = payload["phase1_val_selection_freeze"]
    lines.extend(
        [
            "## 2. Phase 1 — Frozen RL-val Selection (Before Opening RL-test)",
            "",
            (
                f"- Selected candidate (`π_deploy`): **`{freeze['selected_candidate_policy']}`** "
                f"(method=`{freeze['selected_candidate_method']}`, val obj={freeze['selected_candidate_val_deploy_obj_mean']:.5f} ± {freeze['selected_candidate_val_deploy_obj_sd']:.5f})"
            ),
            (
                f"- Selected guarded fixed reference: **`{freeze['selected_reference_policy']}`** "
                f"(val obj={freeze['selected_reference_val_obj_mean']:.5f} ± {freeze['selected_reference_val_obj_sd']:.5f})"
            ),
            f"- Other-scale evaluation mode (Condition 2): `{freeze['other_scale_eval_mode']}`",
            f"- Frozen `val_seed_delta_sd_by_scale` (Method ii, RL-val): `{freeze['val_seed_delta_sd_by_scale']}`",
            f"- Freeze SHA-256: `{freeze['sha256']}`",
            f"- `d_bar_ref_by_scenario`: `{freeze['d_bar_ref_by_scenario']}`",
            "",
        ]
    )

    gate_res = payload["phase2_deployment_gate_r55"]
    lines.extend(
        [
            "## 3. Phase 2 — Pre-registered R5.5 Deployment Gate (RL-test, Method ii)",
            "",
            f"- **Decision:** **`{gate_res['decision']}`** (`passed={gate_res['passed']}`, deployed=`{gate_res['deployed_policy']}`)",
            "",
            "| Condition | Passed | Details |",
            "|---|---|---|",
        ]
    )
    conds = gate_res["conditions"]
    c1 = conds["cond1_ci95_low_gt_zero_main_scale"]
    c2 = conds["cond2_no_loss_gt_1sd_other_scales"]
    c3 = conds["cond3_pedagogical_compliance"]
    c4 = conds["cond4_seed_robustness"]
    lines.append(
        f"| (1) CI95 low ΔJ > 0 at scale 1 | {c1['passed']} | CI95_low = {c1['ci95_low']:+.5f} |"
    )
    lines.append(
        f"| (2) No loss > 1× frozen val SD at other scales (Method ii) | {c2['passed']} | "
        f"failures={len(c2['failures'])}, source={c2['threshold_source']} |"
    )
    lines.append(
        f"| (3) Pedagogical compliance | {c3['passed']} | violations = {c3['pedagogical_violations']} |"
    )
    lines.append(
        f"| (4) Seed robustness (≥80% positive & LOSO min > 0) | {c4['passed']} | "
        f"positive={c4['n_positive_seeds']}/{c4['n_seeds']} (need ≥{c4['required_positive_seeds']}), "
        f"LOSO_min={c4['loso_min_mean_delta']:+.5f} |"
    )
    lines.append("")

    # Main test summary table per scenario at scale 1
    lines.extend(["## 4. RL-test Summary at Primary Scale (scale = 1.0, CRN, 10 seeds)", ""])
    for scen_label, scen_data in payload["phase2_test_results"]["scenarios"].items():
        lines.extend(
            [
                f"### Scenario `{scen_label}`",
                "",
                "| Policy | Mode | Mean Obj ± Seed SD | Mean AC | Mean Hint | Violations |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        scale1_tbl = scen_data["method_ii_by_scale"].get("1", {})
        for pname, pstats in sorted(scale1_tbl.items()):
            lines.append(
                f"| `{pname}` | `{pstats['mode']}` | "
                f"{pstats['mean_objective']:.5f} ± {pstats['sd_objective']:.5f} | "
                f"{pstats['mean_ac_rate']:.5f} | {pstats['mean_hint']:.5f} | "
                f"{pstats['total_pedagogical_violations']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 5. Notes on Stopping & Uncertainty (R5.12, R5.15)",
            "",
            (
                "- All learned policies were trained until the validation objective and fixed `X_ref` argmax "
                "stabilized under the pre-registered stopping criterion or reached `max_passes`."
            ),
            (
                "- Persona bootstrap CI95 (5,000 resamples) measures persona-sampling precision on RL-test only "
                "and must not be interpreted as seed stability or real-student efficacy."
            ),
            (
                "- Method (i) per-scale retrained comparison tables are stored in `gd5_results.json` under "
                "`phase2_test_results.scenarios.<scenario>.method_i_retrained_by_scale` (comparison vs GĐ4 only; "
                "not used in the R5.5 deployment gate)."
            ),
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main RunLifecycle Executor: RL1Gd5Run
# ---------------------------------------------------------------------------


class RL1Gd5Run(RunLifecycle):
    """Two-phase RL-1 Stage 5 runner with fail-fast gates, freeze SHA-256, parallelism, and checkpoint/resume."""

    def __init__(
        self,
        services: Services,
        policy_registry: PolicyRegistry,
        *,
        tables: tuple[pd.DataFrame, pd.DataFrame] | None = None,
        guard: BlackoutGuard | None = None,
        learner_registry: LearnerRegistry | None = None,
        dynamics_registry: DynamicsRegistry | None = None,
        initial_state_registry: InitialStateRegistry | None = None,
    ) -> None:
        super().__init__(services)
        self.policy_registry = policy_registry
        self.tables = tables
        self.guard = guard
        self.learner_registry = learner_registry or default_learner_registry()
        self.dynamics_registry = dynamics_registry or default_dynamics_registry()
        self.initial_state_registry = initial_state_registry or default_initial_state_registry()

    def _run_batch_train(
        self,
        jobs: list[_TrainJobSpec],
        *,
        max_workers: int,
        ckpt_dir: Path,
        state: Json,
        state_store: JsonStateStore,
        guard: BlackoutGuard | None,
    ) -> dict[str, Json]:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cached: dict[str, Json] = state["phase1_train_units"]
        pending = [j for j in jobs if j.job_key not in cached]
        if not pending:
            return {j.job_key: cached[j.job_key] for j in jobs}

        eff_workers = min(max_workers, len(pending))
        logger.info("Running %d GD5 training jobs (max_workers=%d)", len(pending), eff_workers)
        if eff_workers <= 1:
            for job in pending:
                save_and_checkpoint(state_store, state, guard)
                key, summary, artifact = _run_train_job(job)
                art_path = ckpt_dir / f"{key}.json"
                art_path.write_text(json.dumps(artifact), encoding="utf-8")
                summary["artifact_path"] = str(art_path)
                cached[key] = summary
                save_and_checkpoint(state_store, state, guard)
        else:
            # Reuse one pool across waves while checkpointing between waves for blackout safety
            with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                for wave_start in range(0, len(pending), eff_workers):
                    save_and_checkpoint(state_store, state, guard)
                    wave = pending[wave_start : wave_start + eff_workers]
                    futures = {pool.submit(_run_train_job, job): job.job_key for job in wave}
                    for fut in as_completed(futures):
                        key, summary, artifact = fut.result()
                        art_path = ckpt_dir / f"{key}.json"
                        art_path.write_text(json.dumps(artifact), encoding="utf-8")
                        summary["artifact_path"] = str(art_path)
                        cached[key] = summary
                    save_and_checkpoint(state_store, state, guard)
        return {j.job_key: cached[j.job_key] for j in jobs}

    def _run_batch_eval(
        self,
        jobs: list[_EvalJobSpec],
        *,
        max_workers: int,
        cache_bucket: str,
        ckpt_dir: Path,
        state: Json,
        state_store: JsonStateStore,
        guard: BlackoutGuard | None,
    ) -> dict[str, Json]:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cached: dict[str, str] = state[cache_bucket]
        pending = [j for j in jobs if j.job_key not in cached]
        if pending:
            eff_workers = min(max_workers, len(pending))
            logger.info(
                "Running %d GD5 eval jobs for %s (max_workers=%d)",
                len(pending),
                cache_bucket,
                eff_workers,
            )
            if eff_workers <= 1:
                for job in pending:
                    save_and_checkpoint(state_store, state, guard)
                    key, result = _run_eval_job(job)
                    out_path = ckpt_dir / f"{key}.json"
                    out_path.write_text(json.dumps(result), encoding="utf-8")
                    cached[key] = str(out_path)
                    save_and_checkpoint(state_store, state, guard)
            else:
                with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                    for wave_start in range(0, len(pending), eff_workers):
                        save_and_checkpoint(state_store, state, guard)
                        wave = pending[wave_start : wave_start + eff_workers]
                        futures = {pool.submit(_run_eval_job, job): job.job_key for job in wave}
                        for fut in as_completed(futures):
                            key, result = fut.result()
                            out_path = ckpt_dir / f"{key}.json"
                            out_path.write_text(json.dumps(result), encoding="utf-8")
                            cached[key] = str(out_path)
                        save_and_checkpoint(state_store, state, guard)
        return {
            j.job_key: json.loads(Path(cached[j.job_key]).read_text(encoding="utf-8")) for j in jobs
        }

    def _summarize_policy_across_seeds(
        self,
        evals_by_seed: Mapping[int, Json],
        *,
        mode: str,
    ) -> Json:
        objs = [float(evals_by_seed[s]["metrics"]["objective"]) for s in sorted(evals_by_seed)]
        acs = [float(evals_by_seed[s]["metrics"]["ac_rate"]) for s in sorted(evals_by_seed)]
        hints = [float(evals_by_seed[s]["metrics"]["mean_hint"]) for s in sorted(evals_by_seed)]
        drops = [float(evals_by_seed[s]["metrics"]["dropout_rate"]) for s in sorted(evals_by_seed)]
        viols = sum(int(evals_by_seed[s]["n_pedagogical_violations"]) for s in evals_by_seed)
        clamped = sum(int(evals_by_seed[s]["n_pedagogical_clamped"]) for s in evals_by_seed)
        fallbacks = sum(int(evals_by_seed[s]["n_fallbacks"]) for s in evals_by_seed)
        # Aggregate action distribution by ability bin across seeds
        agg_bins: dict[str, list[int]] = {}
        for s in sorted(evals_by_seed):
            for b, counts in evals_by_seed[s].get("action_counts_by_ability_bin", {}).items():
                if b not in agg_bins:
                    agg_bins[b] = [0] * len(counts)
                for idx, val in enumerate(counts):
                    agg_bins[b][idx] += int(val)
        return {
            "mode": mode,
            "n_seeds": len(objs),
            "mean_objective": float(np.mean(objs)),
            "sd_objective": float(np.std(objs, ddof=1)) if len(objs) > 1 else 0.0,
            "mean_ac_rate": float(np.mean(acs)),
            "sd_ac_rate": float(np.std(acs, ddof=1)) if len(acs) > 1 else 0.0,
            "mean_hint": float(np.mean(hints)),
            "mean_dropout": float(np.mean(drops)),
            "per_seed_objective": {
                str(s): float(evals_by_seed[s]["metrics"]["objective"])
                for s in sorted(evals_by_seed)
            },
            "total_pedagogical_violations": int(viols),
            "total_pedagogical_clamped": int(clamped),
            "total_fallbacks": int(fallbacks),
            "action_counts_by_ability_bin": agg_bins,
        }

    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        if config.rl1 is None or config.rl1.gd5 is None:
            raise PfaSimError("RL1Gd5Run requires config.rl1.gd5")
        gd5 = config.rl1.gd5
        guard_params = _guard_from_config(gd5)
        stopping_params = _stopping_from_config(gd5)
        gate_params = _gate_params_from_config(gd5)
        _bind_guard(self.guard, self.services.store, tracker.run_id)
        blackout = self.guard
        state_store = JsonStateStore(directory / "gd5_state.json")

        expected_sig = _gd5_checkpoint_signature(config)
        existing = state_store.load_state()
        if "signature" in existing:
            if existing["signature"] != expected_sig:
                raise PfaSimError(
                    "Existing gd5_state.json signature does not match current config; refusing silent reuse."
                )
            state = existing
        else:
            state = {
                **existing,
                "signature": expected_sig,
                "fitted_models": {},
                "reproducibility_gates": {},
                "phase1_train_units": {},
                "phase1_eval_units": {},
                "phase2_eval_units": {},
            }

        prepared = _prepare_sim_data(config, dataset, self.tables)
        git_sha = str(self.services.runtime.git_state(self.services.root)["commit"])
        ckpt_dir = directory / "checkpoints"
        artifact_dir = directory / "artifact"
        if not artifact_dir.exists():
            self.services.storage.mkdir(artifact_dir)

        # ------------------------------------------------------------------
        # PHASE 0: Fit base PFA model & run fail-fast legacy reproducibility gates
        # ------------------------------------------------------------------
        fitted_models: dict[str, tuple[LearnerModel, float]] = {}
        for model_spec in gd5.models:
            cached_m = state["fitted_models"]
            if model_spec.label in cached_m:
                entry = cached_m[model_spec.label]
                fitted_models[model_spec.label] = (
                    LearnerModel(**entry["model"]),
                    float(entry["fit_time_seconds"]),
                )
            else:
                save_and_checkpoint(state_store, state, blackout)
                started = self.services.clock.now()
                model_obj = _fit_learner(
                    prepared.train,
                    model_spec.fit,
                    directory,
                    self.services.storage,
                    tracker,
                    learner=model_spec.learner,
                    registry=self.learner_registry,
                )
                fit_s = float((self.services.clock.now() - started).total_seconds())
                fitted_models[model_spec.label] = (model_obj, fit_s)
                cached_m[model_spec.label] = {
                    "model": model_obj.to_dict(),
                    "fit_time_seconds": fit_s,
                }
                save_and_checkpoint(state_store, state, blackout)

        scenarios_by_label = {s.label: s for s in gd5.scenarios}
        scenario_models: dict[str, LearnerModel] = {}
        for s_spec in gd5.scenarios:
            base_m = fitted_models[s_spec.model][0]
            scenario_models[s_spec.label] = (
                with_coefficients(base_m, s_spec.coefficient_overrides)
                if s_spec.coefficient_overrides
                else base_m
            )

        repro_gates: Json = state["reproducibility_gates"]
        if gd5.reproducibility is not None and not repro_gates.get("all_passed", False):
            # Gate (a): PFA coefficients vs efd5c5ca
            pfa_rule = gd5.reproducibility.pfa_model
            gate_a = _check_pfa_model_gate(fitted_models[pfa_rule.model][0], pfa_rule)
            repro_gates["pfa_model_gate_a"] = gate_a
            all_ok = bool(gate_a["passed"])

            # Gates (c)/(e): Legacy fixed policies on full test split with reproducibility_seeds
            for gate_key, _gate_desc, sim_rule in gd5.reproducibility.scenario_gates():
                s_spec = scenarios_by_label[sim_rule.scenario]
                s_model = scenario_models[sim_rule.scenario]
                s_rl1 = _scenario_rl1(config.rl1, s_spec).model_copy(
                    update={
                        "seeds": list(gd5.reproducibility_seeds),
                        "hints": config.rl1.hints.model_copy(
                            update={"sensitivity_scales": [float(sim_rule.scale)]}
                        ),
                    }
                )
                test_inf = infer_test_profiles_with_summary(
                    s_model,
                    prepared.test,
                    persona_source=s_spec.persona_source,
                    initial_state=s_spec.initial_state,
                    persona_sample_seed=s_spec.persona_sample_seed,
                    dynamics=s_spec.dynamics,
                )
                dyn = self.dynamics_registry.get(s_spec.dynamics)
                init_s = self.initial_state_registry.get(s_spec.initial_state)
                legacy_eval = evaluate(
                    s_model,
                    test_inf.profiles,
                    prepared.difficulties,
                    s_rl1,
                    self.policy_registry,
                    scale=float(sim_rule.scale),
                    dynamics=dyn,
                    initial_state=init_s,
                )
                sens = build_sensitivity_report({float(sim_rule.scale): legacy_eval}, s_rl1)
                gate_sim = _check_sim_reproducibility_gate(sens, sim_rule)
                repro_gates[gate_key] = gate_sim
                all_ok = all_ok and bool(gate_sim["passed"])

            repro_gates["all_passed"] = all_ok
            repro_path = artifact_dir / "reproducibility_gates.json"
            if repro_path.exists():
                repro_path.unlink()
            self.services.storage.write_json(repro_path, repro_gates)
            tracker.artifact(repro_path)
            save_and_checkpoint(state_store, state, blackout)
            if not all_ok:
                raise PfaSimReproducibilityError(
                    f"Phase 0 reproducibility gates FAILED before Phase 1: {json.dumps(repro_gates)}"
                )
        elif gd5.reproducibility is None:
            repro_gates["all_passed"] = True
            repro_gates["note"] = "no_reproducibility_gates_configured_synthetic_mode"

        # ------------------------------------------------------------------
        # Prepare lightweight per-scenario personas & causal history observations
        # ------------------------------------------------------------------
        test_users = sorted(prepared.test["user_id"].astype(str).unique().tolist())
        scenario_splits: dict[str, Any] = {}
        scenario_val_hist: dict[str, dict[str, list[SubmissionObservation]] | None] = {}
        scenario_test_hist: dict[str, dict[str, list[SubmissionObservation]] | None] = {}
        scenario_bin_specs: dict[str, OnlineBinSpec] = {}
        d_bar_ref_by_scenario: dict[str, float] = {}
        x_ref_meta_by_scenario: dict[str, dict[str, Json]] = {}

        ordered_scenarios = [gd5.primary_scenario, *gd5.secondary_scenarios]
        for s_label in ordered_scenarios:
            s_spec = scenarios_by_label[s_label]
            s_model = scenario_models[s_label]
            s_rl1 = _scenario_rl1(config.rl1, s_spec)
            dyn = self.dynamics_registry.get(s_spec.dynamics)
            init_s = self.initial_state_registry.get(s_spec.initial_state)

            val_prof = infer_training_profiles_with_summary(
                s_model,
                prepared.val,
                test_users=test_users,
                persona_source=s_spec.persona_source,
                initial_state=s_spec.initial_state,
                persona_sample_seed=s_spec.train_persona_sample_seed,
                dynamics=s_spec.dynamics,
            ).profiles
            test_prof = infer_test_profiles_with_summary(
                s_model,
                prepared.test,
                persona_source=s_spec.persona_source,
                initial_state=s_spec.initial_state,
                persona_sample_seed=s_spec.persona_sample_seed,
                dynamics=s_spec.dynamics,
            ).profiles
            split = split_val_and_test_personas(
                val_prof,
                test_prof,
                val_split_seed=gd5.paired_eval.val_split_seed,
                train_users=s_model.train_users,
                min_personas_per_split=gd5.paired_eval.min_personas_per_split,
            )
            scenario_splits[s_label] = split

            if s_spec.initial_state == "history_terminal":
                scenario_val_hist[s_label] = extract_history_observations_by_user(
                    s_model, prepared.val
                )
                scenario_test_hist[s_label] = extract_history_observations_by_user(
                    s_model, prepared.test
                )
            else:
                scenario_val_hist[s_label] = None
                scenario_test_hist[s_label] = None

            # Fit OnlineBinSpec strictly on RL-train causal decision-time theta_hat distribution
            # (works cleanly for both history_terminal and zero initial states without touching RL-val/RL-test)
            val_hist = scenario_val_hist[s_label]
            base_est_val = (
                build_base_estimators_by_user(s_model, val_hist) if val_hist is not None else None
            )
            train_ref = collect_reference_decision_set(
                s_model,
                split.rl_train,
                prepared.val_difficulties,
                s_rl1,
                dynamics=dyn,
                initial_state=init_s,
                scenario_label=s_label,
                seed=int(gd5.eval_seeds[0]),
                history_observations_by_user=val_hist,
                base_estimators_by_user=base_est_val,
                rng_mode=gd5.paired_eval.rng_mode,
            )
            train_thetas = [float(ctx.ability.theta_hat) for ctx in train_ref.contexts]
            diff_stds = [
                (float(d) - s_model.difficulty_mean) / s_model.difficulty_sd
                for d in prepared.val_difficulties
            ]
            scenario_bin_specs[s_label] = OnlineBinSpec.fit_from_rl_train(
                ability_values=train_thetas, difficulty_std_values=diff_stds
            )

            # Estimate d_bar_ref under NONE on RL-train (averaged over eval_seeds, scale-invariant)
            d_bars = [
                estimate_d_bar_ref(
                    s_model,
                    split.rl_train,
                    prepared.val_difficulties,
                    s_rl1,
                    dynamics=dyn,
                    initial_state=init_s,
                    scenario_label=s_label,
                    seed=int(s),
                    rng_mode=gd5.paired_eval.rng_mode,
                )
                for s in gd5.eval_seeds
            ]
            d_bar_ref_by_scenario[s_label] = float(np.mean(d_bars))

            # Collect X_ref metadata for first seed (and each seed's learner builds/uses deterministic X_ref)
            x_ref_0: ReferenceDecisionSet = collect_reference_decision_set(
                s_model,
                split.rl_val,
                prepared.val_difficulties,
                s_rl1,
                dynamics=dyn,
                initial_state=init_s,
                scenario_label=s_label,
                seed=int(gd5.eval_seeds[0]),
                history_observations_by_user=val_hist,
                base_estimators_by_user=base_est_val,
                rng_mode=gd5.paired_eval.rng_mode,
            )
            x_ref_meta_by_scenario[s_label] = {str(gd5.eval_seeds[0]): x_ref_0.metadata()}

        # ------------------------------------------------------------------
        # PHASE 1: RL-train & RL-val ONLY (RL-test is NEVER opened here!)
        # ------------------------------------------------------------------
        eval_seeds = [int(s) for s in gd5.eval_seeds]
        scales = [float(sc) for sc in gd5.scales]
        non_primary_scales = [sc for sc in scales if sc != 1.0]

        # 1A. Guarded fixed baselines + raw fixed baselines on RL-val across all scales & seeds
        val_fixed_jobs: list[_EvalJobSpec] = []
        for s_label in ordered_scenarios:
            s_spec = scenarios_by_label[s_label]
            s_model = scenario_models[s_label]
            s_rl1 = _scenario_rl1(config.rl1, s_spec)
            split = scenario_splits[s_label]
            bs_dict = scenario_bin_specs[s_label].to_dict()
            for sc in scales:
                for seed in eval_seeds:
                    for bname in RAW_FIXED_NAMES:
                        val_fixed_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p1_val_gfix_{s_label}_s{_scale_key(sc)}_{bname}_seed{seed}",
                                policy_kind="guarded_fixed",
                                policy_label=f"{bname}+guard",
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_val),
                                difficulties=prepared.val_difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_val_hist[s_label],
                                policy_payload={"base_name": bname},
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                        if sc == 1.0:
                            val_fixed_jobs.append(
                                _EvalJobSpec(
                                    job_key=f"p1_val_rfix_{s_label}_s{_scale_key(sc)}_{bname}_seed{seed}",
                                    policy_kind="raw_fixed",
                                    policy_label=bname,
                                    scenario_label=s_label,
                                    scale=sc,
                                    seed=seed,
                                    model_dict=s_model.to_dict(),
                                    profiles=list(split.rl_val),
                                    difficulties=prepared.val_difficulties,
                                    settings_dict=s_rl1.model_dump(),
                                    dynamics_name=s_spec.dynamics,
                                    initial_state_name=s_spec.initial_state,
                                    guard_dict=asdict(guard_params),
                                    bin_spec_dict=bs_dict,
                                    history_obs=scenario_val_hist[s_label],
                                    policy_payload={"base_name": bname},
                                    rng_mode=gd5.paired_eval.rng_mode,
                                )
                            )
        val_fixed_results = self._run_batch_eval(
            val_fixed_jobs,
            max_workers=gd5.max_workers,
            cache_bucket="phase1_eval_units",
            ckpt_dir=ckpt_dir,
            state=state,
            state_store=state_store,
            guard=blackout,
        )

        # 1B. Threshold policy grid search strictly on RL-val at scale = 1.0 (parallelized via _run_batch_eval)
        thr_grid_jobs: list[_EvalJobSpec] = []
        thr_grid_index: dict[str, list[tuple[ThresholdPolicyParams, list[str]]]] = {}
        for s_label in ordered_scenarios:
            s_spec = scenarios_by_label[s_label]
            s_model = scenario_models[s_label]
            s_rl1 = _scenario_rl1(config.rl1, s_spec)
            split = scenario_splits[s_label]
            bs_dict = scenario_bin_specs[s_label].to_dict()
            scen_entries: list[tuple[ThresholdPolicyParams, list[str]]] = []
            for p_idx, p_thr in enumerate(gd5.threshold_grid.p_ac_thresholds):
                for f_idx, min_f in enumerate(gd5.threshold_grid.min_failures_grid):
                    for h_idx, max_h in enumerate(gd5.threshold_grid.max_hint_levels):
                        params = ThresholdPolicyParams(float(p_thr), int(min_f), int(max_h))
                        seed_keys: list[str] = []
                        for seed in eval_seeds:
                            jkey = f"p1_thrgrid_{s_label}_p{p_idx}_f{f_idx}_h{h_idx}_seed{seed}"
                            seed_keys.append(jkey)
                            thr_grid_jobs.append(
                                _EvalJobSpec(
                                    job_key=jkey,
                                    policy_kind="threshold",
                                    policy_label="threshold",
                                    scenario_label=s_label,
                                    scale=1.0,
                                    seed=seed,
                                    model_dict=s_model.to_dict(),
                                    profiles=list(split.rl_val),
                                    difficulties=prepared.val_difficulties,
                                    settings_dict=s_rl1.model_dump(),
                                    dynamics_name=s_spec.dynamics,
                                    initial_state_name=s_spec.initial_state,
                                    guard_dict=asdict(guard_params),
                                    bin_spec_dict=bs_dict,
                                    history_obs=scenario_val_hist[s_label],
                                    policy_payload=asdict(params),
                                    rng_mode=gd5.paired_eval.rng_mode,
                                )
                            )
                        scen_entries.append((params, seed_keys))
            thr_grid_index[s_label] = scen_entries

        thr_grid_results = self._run_batch_eval(
            thr_grid_jobs,
            max_workers=gd5.max_workers,
            cache_bucket="phase1_eval_units",
            ckpt_dir=ckpt_dir,
            state=state,
            state_store=state_store,
            guard=blackout,
        )

        best_threshold_by_scenario: dict[str, ThresholdPolicyParams] = {}
        threshold_grid_rows_by_scenario: dict[str, list[Json]] = {}
        for s_label in ordered_scenarios:
            candidates: list[tuple[ThresholdPolicyParams, float, Json]] = []
            for params, seed_keys in thr_grid_index[s_label]:
                objs = [float(thr_grid_results[k]["metrics"]["objective"]) for k in seed_keys]
                mean_obj = float(np.mean(objs))
                row: Json = {
                    "p_ac_threshold": params.p_ac_threshold,
                    "min_failures_to_hint": params.min_failures_to_hint,
                    "max_hint_level": params.max_hint_level,
                    "val_deploy_objective_mean": mean_obj,
                }
                candidates.append((params, mean_obj, row))
            best_thr, thr_rows = rank_threshold_grid_candidates(candidates)
            best_threshold_by_scenario[s_label] = best_thr
            threshold_grid_rows_by_scenario[s_label] = thr_rows

        # Evaluate selected threshold policy across all scales on RL-val
        val_thr_jobs: list[_EvalJobSpec] = []
        for s_label in ordered_scenarios:
            s_spec = scenarios_by_label[s_label]
            s_model = scenario_models[s_label]
            s_rl1 = _scenario_rl1(config.rl1, s_spec)
            split = scenario_splits[s_label]
            bs_dict = scenario_bin_specs[s_label].to_dict()
            thr_p = best_threshold_by_scenario[s_label]
            for sc in scales:
                for seed in eval_seeds:
                    val_thr_jobs.append(
                        _EvalJobSpec(
                            job_key=f"p1_val_thr_{s_label}_s{_scale_key(sc)}_seed{seed}",
                            policy_kind="threshold",
                            policy_label="threshold",
                            scenario_label=s_label,
                            scale=sc,
                            seed=seed,
                            model_dict=s_model.to_dict(),
                            profiles=list(split.rl_val),
                            difficulties=prepared.val_difficulties,
                            settings_dict=s_rl1.model_dump(),
                            dynamics_name=s_spec.dynamics,
                            initial_state_name=s_spec.initial_state,
                            guard_dict=asdict(guard_params),
                            bin_spec_dict=bs_dict,
                            history_obs=scenario_val_hist[s_label],
                            policy_payload=asdict(thr_p),
                            rng_mode=gd5.paired_eval.rng_mode,
                        )
                    )
        val_thr_results = self._run_batch_eval(
            val_thr_jobs,
            max_workers=gd5.max_workers,
            cache_bucket="phase1_eval_units",
            ckpt_dir=ckpt_dir,
            state=state,
            state_store=state_store,
            guard=blackout,
        )

        # 1C. Train all primary-scale (scale = 1.0) learners across eval_seeds
        p1_scale1_train_jobs: list[_TrainJobSpec] = []
        qcfg = gd5.q_extended
        for s_label in ordered_scenarios:
            s_spec = scenarios_by_label[s_label]
            s_model = scenario_models[s_label]
            s_rl1 = _scenario_rl1(config.rl1, s_spec)
            split = scenario_splits[s_label]
            bs_dict = scenario_bin_specs[s_label].to_dict()
            d_bar = d_bar_ref_by_scenario[s_label]
            for seed in eval_seeds:
                for alpha_ucb in gd5.linucb.alpha_ucb_grid:
                    a_tag = f"{float(alpha_ucb):.4g}".replace(".", "p")
                    p1_scale1_train_jobs.append(
                        _TrainJobSpec(
                            job_key=f"tr_{s_label}_s1_linucb_a{a_tag}_seed{seed}",
                            method="linucb",
                            policy_label=f"linucb(alpha={float(alpha_ucb):.4g})",
                            scenario_label=s_label,
                            scale=1.0,
                            seed=seed,
                            model_dict=s_model.to_dict(),
                            rl_train_profiles=list(split.rl_train),
                            rl_val_profiles=list(split.rl_val),
                            val_difficulties=prepared.val_difficulties,
                            settings_dict=s_rl1.model_dump(),
                            dynamics_name=s_spec.dynamics,
                            initial_state_name=s_spec.initial_state,
                            guard_dict=asdict(guard_params),
                            stopping_dict=asdict(stopping_params),
                            d_bar_ref=d_bar,
                            bin_spec_dict=bs_dict,
                            history_obs=scenario_val_hist[s_label],
                            params={
                                "alpha_ucb": float(alpha_ucb),
                                "feature_builder": gd5.linucb.feature_builder,
                            },
                            rng_mode=gd5.paired_eval.rng_mode,
                        )
                    )
                for lr_name in qcfg.lr_strategies:
                    q_label = "q-ext-const" if lr_name == "constant" else "q-ext-decay"
                    p1_scale1_train_jobs.append(
                        _TrainJobSpec(
                            job_key=f"tr_{s_label}_s1_{q_label}_seed{seed}",
                            method="q-ext",
                            policy_label=q_label,
                            scenario_label=s_label,
                            scale=1.0,
                            seed=seed,
                            model_dict=s_model.to_dict(),
                            rl_train_profiles=list(split.rl_train),
                            rl_val_profiles=list(split.rl_val),
                            val_difficulties=prepared.val_difficulties,
                            settings_dict=s_rl1.model_dump(),
                            dynamics_name=s_spec.dynamics,
                            initial_state_name=s_spec.initial_state,
                            guard_dict=asdict(guard_params),
                            stopping_dict=asdict(stopping_params),
                            d_bar_ref=d_bar,
                            bin_spec_dict=bs_dict,
                            history_obs=scenario_val_hist[s_label],
                            params={
                                "lr_strategy": lr_name,
                                "discount": float(qcfg.discount),
                                "use_gd4_reward": False,
                                "epsilon_start": float(qcfg.epsilon_start),
                                "epsilon_end": float(qcfg.epsilon_end),
                                "epsilon_decay_fraction": float(qcfg.epsilon_decay_fraction),
                                "replay_capacity": int(qcfg.replay_capacity),
                                "replay_batch_size": int(qcfg.replay_batch_size),
                                "replay_warmup_steps": int(qcfg.replay_warmup_steps),
                            },
                            rng_mode=gd5.paired_eval.rng_mode,
                        )
                    )
                if qcfg.run_gd4_reward_control and s_label == gd5.primary_scenario:
                    p1_scale1_train_jobs.append(
                        _TrainJobSpec(
                            job_key=f"tr_{s_label}_s1_q-gd4-reward_seed{seed}",
                            method="q-ext",
                            policy_label="q-gd4-reward",
                            scenario_label=s_label,
                            scale=1.0,
                            seed=seed,
                            model_dict=s_model.to_dict(),
                            rl_train_profiles=list(split.rl_train),
                            rl_val_profiles=list(split.rl_val),
                            val_difficulties=prepared.val_difficulties,
                            settings_dict=s_rl1.model_dump(),
                            dynamics_name=s_spec.dynamics,
                            initial_state_name=s_spec.initial_state,
                            guard_dict=asdict(guard_params),
                            stopping_dict=asdict(stopping_params),
                            d_bar_ref=d_bar,
                            bin_spec_dict=bs_dict,
                            history_obs=scenario_val_hist[s_label],
                            params={
                                "lr_strategy": "constant",
                                "discount": float(qcfg.gd4_reward_discount),
                                "use_gd4_reward": True,
                                "epsilon_start": float(qcfg.epsilon_start),
                                "epsilon_end": float(qcfg.epsilon_end),
                                "epsilon_decay_fraction": float(qcfg.epsilon_decay_fraction),
                                "replay_capacity": int(qcfg.replay_capacity),
                                "replay_batch_size": int(qcfg.replay_batch_size),
                                "replay_warmup_steps": int(qcfg.replay_warmup_steps),
                            },
                            rng_mode=gd5.paired_eval.rng_mode,
                        )
                    )
                if qcfg.run_gd4_replay_baseline:
                    p1_scale1_train_jobs.append(
                        _TrainJobSpec(
                            job_key=f"tr_{s_label}_s1_q-replay-gd4_seed{seed}",
                            method="q-replay-gd4",
                            policy_label="q-replay-gd4",
                            scenario_label=s_label,
                            scale=1.0,
                            seed=seed,
                            model_dict=s_model.to_dict(),
                            rl_train_profiles=list(split.rl_train),
                            rl_val_profiles=list(split.rl_val),
                            val_difficulties=prepared.val_difficulties,
                            settings_dict=s_rl1.model_dump(),
                            dynamics_name=s_spec.dynamics,
                            initial_state_name=s_spec.initial_state,
                            guard_dict=asdict(guard_params),
                            stopping_dict=asdict(stopping_params),
                            d_bar_ref=d_bar,
                            bin_spec_dict=bs_dict,
                            history_obs=scenario_val_hist[s_label],
                            params={
                                "gd4_reward_discount": float(qcfg.gd4_reward_discount),
                                "gd4_replay_passes": int(qcfg.gd4_replay_passes),
                                "epsilon_start": float(qcfg.epsilon_start),
                                "epsilon_end": float(qcfg.epsilon_end),
                                "epsilon_decay_fraction": float(qcfg.epsilon_decay_fraction),
                                "replay_capacity": int(qcfg.replay_capacity),
                                "replay_batch_size": int(qcfg.replay_batch_size),
                                "replay_warmup_steps": int(qcfg.replay_warmup_steps),
                            },
                            rng_mode=gd5.paired_eval.rng_mode,
                        )
                    )

        scale1_train_results = self._run_batch_train(
            p1_scale1_train_jobs,
            max_workers=gd5.max_workers,
            ckpt_dir=ckpt_dir,
            state=state,
            state_store=state_store,
            guard=blackout,
        )

        # Pick best alpha_ucb per scenario on RL-val (scale = 1.0)
        best_alpha_by_scenario: dict[str, float] = {}
        linucb_grid_summary_by_scenario: dict[str, list[Json]] = {}
        for s_label in ordered_scenarios:
            rows_a: list[tuple[float, float, Json]] = []
            for alpha_ucb in gd5.linucb.alpha_ucb_grid:
                a_tag = f"{float(alpha_ucb):.4g}".replace(".", "p")
                objs = [
                    float(
                        scale1_train_results[f"tr_{s_label}_s1_linucb_a{a_tag}_seed{seed}"][
                            "val_deploy"
                        ]["metrics"]["objective"]
                    )
                    for seed in eval_seeds
                ]
                mean_o = float(np.mean(objs))
                sd_o = float(np.std(objs, ddof=1)) if len(objs) > 1 else 0.0
                rows_a.append(
                    (
                        float(alpha_ucb),
                        mean_o,
                        {
                            "alpha_ucb": float(alpha_ucb),
                            "val_deploy_obj_mean": mean_o,
                            "val_deploy_obj_sd": sd_o,
                        },
                    )
                )
            best_a, _, _ = max(rows_a, key=lambda item: (item[1], -item[0]))
            best_alpha_by_scenario[s_label] = best_a
            linucb_grid_summary_by_scenario[s_label] = [r for _, _, r in rows_a]

        # 1D. Candidate & guarded-reference selection on primary scenario (pfa-main, scale = 1.0)
        prim = gd5.primary_scenario
        prim_a_tag = f"{best_alpha_by_scenario[prim]:.4g}".replace(".", "p")

        def _val_stats_from_train(prefix: str) -> tuple[float, float, float]:
            dep = [
                float(
                    scale1_train_results[f"{prefix}_seed{s}"]["val_deploy"]["metrics"]["objective"]
                )
                for s in eval_seeds
            ]
            raw = [
                float(scale1_train_results[f"{prefix}_seed{s}"]["val_raw"]["metrics"]["objective"])
                for s in eval_seeds
            ]
            return (
                float(np.mean(dep)),
                (float(np.std(dep, ddof=1)) if len(dep) > 1 else 0.0),
                float(np.mean(raw)),
            )

        thr_val_objs = [
            float(val_thr_results[f"p1_val_thr_{prim}_s1_seed{s}"]["metrics"]["objective"])
            for s in eval_seeds
        ]
        learned_val_candidates: list[ValCandidateSummary] = [
            ValCandidateSummary(
                policy_name="threshold",
                method="threshold",
                feature_schema="threshold-pfa-v1",
                params=asdict(best_threshold_by_scenario[prim]),
                val_deploy_obj_mean=float(np.mean(thr_val_objs)),
                val_deploy_obj_sd=float(np.std(thr_val_objs, ddof=1))
                if len(thr_val_objs) > 1
                else 0.0,
                val_raw_obj_mean=float(np.mean(thr_val_objs)),
            )
        ]
        lin_m, lin_sd, lin_raw_m = _val_stats_from_train(f"tr_{prim}_s1_linucb_a{prim_a_tag}")
        learned_val_candidates.append(
            ValCandidateSummary(
                policy_name="linucb",
                method="linucb",
                feature_schema=gd5.linucb.feature_builder,
                params={
                    "alpha_ucb": best_alpha_by_scenario[prim],
                    "feature_builder": gd5.linucb.feature_builder,
                },
                val_deploy_obj_mean=lin_m,
                val_deploy_obj_sd=lin_sd,
                val_raw_obj_mean=lin_raw_m,
            )
        )
        for lr_name in qcfg.lr_strategies:
            q_label = "q-ext-const" if lr_name == "constant" else "q-ext-decay"
            qm, qsd, qraw = _val_stats_from_train(f"tr_{prim}_s1_{q_label}")
            learned_val_candidates.append(
                ValCandidateSummary(
                    policy_name=q_label,
                    method=q_label,
                    feature_schema="online-bin-144",
                    params={"lr_strategy": lr_name, "discount": float(qcfg.discount)},
                    val_deploy_obj_mean=qm,
                    val_deploy_obj_sd=qsd,
                    val_raw_obj_mean=qraw,
                )
            )

        # Reference MUST be chosen strictly from guarded fixed policies (Requirement 2)
        guarded_fixed_val_summary: dict[str, tuple[float, float]] = {}
        for bname in RAW_FIXED_NAMES:
            objs = [
                float(
                    val_fixed_results[f"p1_val_gfix_{prim}_s1_{bname}_seed{s}"]["metrics"][
                        "objective"
                    ]
                )
                for s in eval_seeds
            ]
            guarded_fixed_val_summary[f"{bname}+guard"] = (
                float(np.mean(objs)),
                float(np.std(objs, ddof=1)) if len(objs) > 1 else 0.0,
            )

        # Identify preliminary winner & reference to compute Method (ii) val_seed_delta_sd_by_scale
        prelim_freeze = select_candidate_and_reference_on_val(
            learned_val_candidates,
            guarded_fixed_val_summary,
            val_seed_delta_sd_by_scale={sc: 0.0 for sc in scales},
            selection_scenario=prim,
            selection_scale=1.0,
            objective_lambda=config.rl1.objective_lambda,
            n_seeds=len(eval_seeds),
            val_split_seed=gd5.paired_eval.val_split_seed,
            bin_spec_sha256=scenario_bin_specs[prim].sha256(),
            d_bar_ref_by_scenario=d_bar_ref_by_scenario,
        )
        sel_cand_name = prelim_freeze.selected_candidate_policy
        sel_ref_base = prelim_freeze.selected_reference_policy.replace("+guard", "")

        # 1E. Method (ii) cross-scale RL-val evaluation of the scale=1.0 trained candidate -> val_seed_delta_sd_by_scale
        cand_val_obj_by_scale_seed: dict[float, dict[int, float]] = {sc: {} for sc in scales}
        ref_val_obj_by_scale_seed: dict[float, dict[int, float]] = {sc: {} for sc in scales}
        for sc in scales:
            for seed in eval_seeds:
                ref_val_obj_by_scale_seed[sc][seed] = float(
                    val_fixed_results[
                        f"p1_val_gfix_{prim}_s{_scale_key(sc)}_{sel_ref_base}_seed{seed}"
                    ]["metrics"]["objective"]
                )

        if sel_cand_name == "threshold":
            for sc in scales:
                for seed in eval_seeds:
                    cand_val_obj_by_scale_seed[sc][seed] = float(
                        val_thr_results[f"p1_val_thr_{prim}_s{_scale_key(sc)}_seed{seed}"][
                            "metrics"
                        ]["objective"]
                    )
        else:
            val_m2_jobs: list[_EvalJobSpec] = []
            prim_spec = scenarios_by_label[prim]
            prim_model = scenario_models[prim]
            prim_rl1 = _scenario_rl1(config.rl1, prim_spec)
            prim_split = scenario_splits[prim]
            prim_bs = scenario_bin_specs[prim].to_dict()
            train_prefix = (
                f"tr_{prim}_s1_linucb_a{prim_a_tag}"
                if sel_cand_name == "linucb"
                else f"tr_{prim}_s1_{sel_cand_name}"
            )
            p_kind = "linucb" if sel_cand_name == "linucb" else "q-ext"
            for seed in eval_seeds:
                cand_val_obj_by_scale_seed[1.0][seed] = float(
                    scale1_train_results[f"{train_prefix}_seed{seed}"]["val_deploy"]["metrics"][
                        "objective"
                    ]
                )
                art_payload = json.loads(
                    Path(
                        scale1_train_results[f"{train_prefix}_seed{seed}"]["artifact_path"]
                    ).read_text(encoding="utf-8")
                )
                for sc in non_primary_scales:
                    val_m2_jobs.append(
                        _EvalJobSpec(
                            job_key=f"p1_val_m2_{prim}_s{_scale_key(sc)}_{sel_cand_name}_seed{seed}",
                            policy_kind=p_kind,
                            policy_label=sel_cand_name,
                            scenario_label=prim,
                            scale=sc,
                            seed=seed,
                            model_dict=prim_model.to_dict(),
                            profiles=list(prim_split.rl_val),
                            difficulties=prepared.val_difficulties,
                            settings_dict=prim_rl1.model_dump(),
                            dynamics_name=prim_spec.dynamics,
                            initial_state_name=prim_spec.initial_state,
                            guard_dict=asdict(guard_params),
                            bin_spec_dict=prim_bs,
                            history_obs=scenario_val_hist[prim],
                            policy_payload=art_payload,
                            rng_mode=gd5.paired_eval.rng_mode,
                        )
                    )
            val_m2_res = self._run_batch_eval(
                val_m2_jobs,
                max_workers=gd5.max_workers,
                cache_bucket="phase1_eval_units",
                ckpt_dir=ckpt_dir,
                state=state,
                state_store=state_store,
                guard=blackout,
            )
            for sc in non_primary_scales:
                for seed in eval_seeds:
                    cand_val_obj_by_scale_seed[sc][seed] = float(
                        val_m2_res[
                            f"p1_val_m2_{prim}_s{_scale_key(sc)}_{sel_cand_name}_seed{seed}"
                        ]["metrics"]["objective"]
                    )

        val_seed_delta_sd_by_scale = compute_val_seed_delta_sd_by_scale(
            cand_val_obj_by_scale_seed, ref_val_obj_by_scale_seed
        )
        freeze = select_candidate_and_reference_on_val(
            learned_val_candidates,
            guarded_fixed_val_summary,
            val_seed_delta_sd_by_scale=val_seed_delta_sd_by_scale,
            selection_scenario=prim,
            selection_scale=1.0,
            objective_lambda=config.rl1.objective_lambda,
            n_seeds=len(eval_seeds),
            val_split_seed=gd5.paired_eval.val_split_seed,
            bin_spec_sha256=scenario_bin_specs[prim].sha256(),
            d_bar_ref_by_scenario=d_bar_ref_by_scenario,
        )
        freeze_path = artifact_dir / "val_selection_freeze.json"
        if freeze_path.exists():
            existing_freeze = ValSelectionFreeze.load_and_verify_frozen_file(freeze_path)
            if existing_freeze.sha256() != freeze.sha256():
                raise PfaSimError(
                    "Existing val_selection_freeze.json digest differs from resumed Phase 1 selection"
                )
        else:
            freeze.write_frozen_file(freeze_path)
        tracker.artifact(freeze_path)

        # 1F. R1 <-> Objective ranking alignment validator on RL-val (scale = 1.0, seed 0)
        r1_validation_by_scenario: dict[str, Json] = {}
        seed0 = eval_seeds[0]
        for s_label in ordered_scenarios:
            a_tag = f"{best_alpha_by_scenario[s_label]:.4g}".replace(".", "p")
            val_outcomes_map: dict[str, list[PersonaEpisodeOutcome]] = {
                f"{bname}+guard": _deserialize_outcomes(
                    val_fixed_results[f"p1_val_gfix_{s_label}_s1_{bname}_seed{seed0}"]["outcomes"]
                )
                for bname in RAW_FIXED_NAMES
            }
            val_outcomes_map["threshold"] = _deserialize_outcomes(
                val_thr_results[f"p1_val_thr_{s_label}_s1_seed{seed0}"]["outcomes"]
            )
            val_outcomes_map["linucb"] = _deserialize_outcomes(
                scale1_train_results[f"tr_{s_label}_s1_linucb_a{a_tag}_seed{seed0}"]["val_deploy"][
                    "outcomes"
                ]
            )
            for lr_name in qcfg.lr_strategies:
                q_label = "q-ext-const" if lr_name == "constant" else "q-ext-decay"
                val_outcomes_map[q_label] = _deserialize_outcomes(
                    scale1_train_results[f"tr_{s_label}_s1_{q_label}_seed{seed0}"]["val_deploy"][
                        "outcomes"
                    ]
                )
            r1_validation_by_scenario[s_label] = validate_r1_ranking_alignment(
                val_outcomes_map,
                objective_lambda=config.rl1.objective_lambda,
                d_bar_ref=d_bar_ref_by_scenario[s_label],
            )

        # 1G. Feature ablation R5.3a on primary scenario (scale = 1.0)
        ablation_summary: Json = {}
        if gd5.run_feature_ablation:
            ablation_jobs: list[_TrainJobSpec] = []
            prim_spec = scenarios_by_label[prim]
            prim_model = scenario_models[prim]
            prim_rl1 = _scenario_rl1(config.rl1, prim_spec)
            prim_split = scenario_splits[prim]
            prim_bs = scenario_bin_specs[prim].to_dict()
            d_bar = d_bar_ref_by_scenario[prim]
            ablation_method = (
                "linucb" if sel_cand_name in {"linucb", "threshold"} else sel_cand_name
            )
            for abl_name in (
                "online-ability-only",
                "online-diff-only",
                "online-no-ability-no-diff",
            ):
                for seed in eval_seeds:
                    if ablation_method == "linucb":
                        ablation_jobs.append(
                            _TrainJobSpec(
                                job_key=f"abl_{prim}_{abl_name}_seed{seed}",
                                method="linucb",
                                policy_label=f"linucb[{abl_name}]",
                                scenario_label=prim,
                                scale=1.0,
                                seed=seed,
                                model_dict=prim_model.to_dict(),
                                rl_train_profiles=list(prim_split.rl_train),
                                rl_val_profiles=list(prim_split.rl_val),
                                val_difficulties=prepared.val_difficulties,
                                settings_dict=prim_rl1.model_dump(),
                                dynamics_name=prim_spec.dynamics,
                                initial_state_name=prim_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                stopping_dict=asdict(stopping_params),
                                d_bar_ref=d_bar,
                                bin_spec_dict=prim_bs,
                                history_obs=scenario_val_hist[prim],
                                params={
                                    "alpha_ucb": best_alpha_by_scenario[prim],
                                    "feature_builder": abl_name,
                                },
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                    else:
                        lr_n = "constant" if ablation_method == "q-ext-const" else "visit-decay"
                        ablation_jobs.append(
                            _TrainJobSpec(
                                job_key=f"abl_{prim}_{abl_name}_seed{seed}",
                                method="q-ext",
                                policy_label=f"{ablation_method}[{abl_name}]",
                                scenario_label=prim,
                                scale=1.0,
                                seed=seed,
                                model_dict=prim_model.to_dict(),
                                rl_train_profiles=list(prim_split.rl_train),
                                rl_val_profiles=list(prim_split.rl_val),
                                val_difficulties=prepared.val_difficulties,
                                settings_dict=prim_rl1.model_dump(),
                                dynamics_name=prim_spec.dynamics,
                                initial_state_name=prim_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                stopping_dict=asdict(stopping_params),
                                d_bar_ref=d_bar,
                                bin_spec_dict=prim_bs,
                                history_obs=scenario_val_hist[prim],
                                params={
                                    "lr_strategy": lr_n,
                                    "discount": float(qcfg.discount),
                                    "use_gd4_reward": False,
                                    "ablation": abl_name,
                                    "epsilon_start": float(qcfg.epsilon_start),
                                    "epsilon_end": float(qcfg.epsilon_end),
                                    "epsilon_decay_fraction": float(qcfg.epsilon_decay_fraction),
                                    "replay_capacity": int(qcfg.replay_capacity),
                                    "replay_batch_size": int(qcfg.replay_batch_size),
                                    "replay_warmup_steps": int(qcfg.replay_warmup_steps),
                                },
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
            abl_res = self._run_batch_train(
                ablation_jobs,
                max_workers=gd5.max_workers,
                ckpt_dir=ckpt_dir,
                state=state,
                state_store=state_store,
                guard=blackout,
            )
            ablation_summary["method"] = ablation_method
            ablation_summary["variants"] = {}
            for abl_name in (
                "online-ability-only",
                "online-diff-only",
                "online-no-ability-no-diff",
            ):
                objs = [
                    float(
                        abl_res[f"abl_{prim}_{abl_name}_seed{seed}"]["val_deploy"]["metrics"][
                            "objective"
                        ]
                    )
                    for seed in eval_seeds
                ]
                ablation_summary["variants"][abl_name] = {
                    "val_deploy_obj_mean": float(np.mean(objs)),
                    "val_deploy_obj_sd": float(np.std(objs, ddof=1)) if len(objs) > 1 else 0.0,
                }

        # 1H. Method (i) retraining at non-primary scales [0, 0.5, 2.0] (for comparison vs GD4 ONLY)
        method_i_train_results: dict[str, Json] = {}
        if gd5.run_method_i_retrained_comparison and non_primary_scales:
            m1_jobs: list[_TrainJobSpec] = []
            for s_label in ordered_scenarios:
                s_spec = scenarios_by_label[s_label]
                s_model = scenario_models[s_label]
                s_rl1 = _scenario_rl1(config.rl1, s_spec)
                split = scenario_splits[s_label]
                bs_dict = scenario_bin_specs[s_label].to_dict()
                d_bar = d_bar_ref_by_scenario[s_label]
                best_a = best_alpha_by_scenario[s_label]
                for sc in non_primary_scales:
                    s_key = _scale_key(sc)
                    for seed in eval_seeds:
                        m1_jobs.append(
                            _TrainJobSpec(
                                job_key=f"m1_{s_label}_s{s_key}_linucb_seed{seed}",
                                method="linucb",
                                policy_label="linucb",
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                rl_train_profiles=list(split.rl_train),
                                rl_val_profiles=list(split.rl_val),
                                val_difficulties=prepared.val_difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                stopping_dict=asdict(stopping_params),
                                d_bar_ref=d_bar,
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_val_hist[s_label],
                                params={
                                    "alpha_ucb": best_a,
                                    "feature_builder": gd5.linucb.feature_builder,
                                },
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                        for lr_name in qcfg.lr_strategies:
                            q_label = "q-ext-const" if lr_name == "constant" else "q-ext-decay"
                            m1_jobs.append(
                                _TrainJobSpec(
                                    job_key=f"m1_{s_label}_s{s_key}_{q_label}_seed{seed}",
                                    method="q-ext",
                                    policy_label=q_label,
                                    scenario_label=s_label,
                                    scale=sc,
                                    seed=seed,
                                    model_dict=s_model.to_dict(),
                                    rl_train_profiles=list(split.rl_train),
                                    rl_val_profiles=list(split.rl_val),
                                    val_difficulties=prepared.val_difficulties,
                                    settings_dict=s_rl1.model_dump(),
                                    dynamics_name=s_spec.dynamics,
                                    initial_state_name=s_spec.initial_state,
                                    guard_dict=asdict(guard_params),
                                    stopping_dict=asdict(stopping_params),
                                    d_bar_ref=d_bar,
                                    bin_spec_dict=bs_dict,
                                    history_obs=scenario_val_hist[s_label],
                                    params={
                                        "lr_strategy": lr_name,
                                        "discount": float(qcfg.discount),
                                        "use_gd4_reward": False,
                                        "epsilon_start": float(qcfg.epsilon_start),
                                        "epsilon_end": float(qcfg.epsilon_end),
                                        "epsilon_decay_fraction": float(
                                            qcfg.epsilon_decay_fraction
                                        ),
                                        "replay_capacity": int(qcfg.replay_capacity),
                                        "replay_batch_size": int(qcfg.replay_batch_size),
                                        "replay_warmup_steps": int(qcfg.replay_warmup_steps),
                                    },
                                    rng_mode=gd5.paired_eval.rng_mode,
                                )
                            )
                        if qcfg.run_gd4_replay_baseline:
                            m1_jobs.append(
                                _TrainJobSpec(
                                    job_key=f"m1_{s_label}_s{s_key}_q-replay-gd4_seed{seed}",
                                    method="q-replay-gd4",
                                    policy_label="q-replay-gd4",
                                    scenario_label=s_label,
                                    scale=sc,
                                    seed=seed,
                                    model_dict=s_model.to_dict(),
                                    rl_train_profiles=list(split.rl_train),
                                    rl_val_profiles=list(split.rl_val),
                                    val_difficulties=prepared.val_difficulties,
                                    settings_dict=s_rl1.model_dump(),
                                    dynamics_name=s_spec.dynamics,
                                    initial_state_name=s_spec.initial_state,
                                    guard_dict=asdict(guard_params),
                                    stopping_dict=asdict(stopping_params),
                                    d_bar_ref=d_bar,
                                    bin_spec_dict=bs_dict,
                                    history_obs=scenario_val_hist[s_label],
                                    params={
                                        "gd4_reward_discount": float(qcfg.gd4_reward_discount),
                                        "gd4_replay_passes": int(qcfg.gd4_replay_passes),
                                        "epsilon_start": float(qcfg.epsilon_start),
                                        "epsilon_end": float(qcfg.epsilon_end),
                                        "epsilon_decay_fraction": float(
                                            qcfg.epsilon_decay_fraction
                                        ),
                                        "replay_capacity": int(qcfg.replay_capacity),
                                        "replay_batch_size": int(qcfg.replay_batch_size),
                                        "replay_warmup_steps": int(qcfg.replay_warmup_steps),
                                    },
                                    rng_mode=gd5.paired_eval.rng_mode,
                                )
                            )
            method_i_train_results = self._run_batch_train(
                m1_jobs,
                max_workers=gd5.max_workers,
                ckpt_dir=ckpt_dir,
                state=state,
                state_store=state_store,
                guard=blackout,
            )

        # ------------------------------------------------------------------
        # PHASE 2: Open RL-test ONCE after verifying freeze SHA-256!
        # ------------------------------------------------------------------
        verified_freeze = ValSelectionFreeze.load_and_verify_frozen_file(freeze_path)

        test_jobs: list[_EvalJobSpec] = []
        for s_label in ordered_scenarios:
            s_spec = scenarios_by_label[s_label]
            s_model = scenario_models[s_label]
            s_rl1 = _scenario_rl1(config.rl1, s_spec)
            split = scenario_splits[s_label]
            bs_dict = scenario_bin_specs[s_label].to_dict()
            a_tag = f"{best_alpha_by_scenario[s_label]:.4g}".replace(".", "p")
            thr_payload = asdict(best_threshold_by_scenario[s_label])

            # Preload scale=1.0 trained artifacts once per seed for Method (ii) cross-scale test eval
            s1_lin_arts = {
                seed: json.loads(
                    Path(
                        scale1_train_results[f"tr_{s_label}_s1_linucb_a{a_tag}_seed{seed}"][
                            "artifact_path"
                        ]
                    ).read_text(encoding="utf-8")
                )
                for seed in eval_seeds
            }
            s1_q_arts: dict[str, dict[int, Json]] = {}
            for lr_name in qcfg.lr_strategies:
                q_label = "q-ext-const" if lr_name == "constant" else "q-ext-decay"
                s1_q_arts[q_label] = {
                    seed: json.loads(
                        Path(
                            scale1_train_results[f"tr_{s_label}_s1_{q_label}_seed{seed}"][
                                "artifact_path"
                            ]
                        ).read_text(encoding="utf-8")
                    )
                    for seed in eval_seeds
                }
            s1_gd4_rew_arts = (
                {
                    seed: json.loads(
                        Path(
                            scale1_train_results[f"tr_{s_label}_s1_q-gd4-reward_seed{seed}"][
                                "artifact_path"
                            ]
                        ).read_text(encoding="utf-8")
                    )
                    for seed in eval_seeds
                }
                if (qcfg.run_gd4_reward_control and s_label == prim)
                else {}
            )
            s1_gd4_rep_arts = (
                {
                    seed: json.loads(
                        Path(
                            scale1_train_results[f"tr_{s_label}_s1_q-replay-gd4_seed{seed}"][
                                "artifact_path"
                            ]
                        ).read_text(encoding="utf-8")
                    )
                    for seed in eval_seeds
                }
                if qcfg.run_gd4_replay_baseline
                else {}
            )

            for sc in scales:
                s_key = _scale_key(sc)
                for seed in eval_seeds:
                    # Guarded & raw fixed baselines
                    for bname in RAW_FIXED_NAMES:
                        test_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p2_m2_{s_label}_s{s_key}_{bname}+guard_seed{seed}",
                                policy_kind="guarded_fixed",
                                policy_label=f"{bname}+guard",
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_test),
                                difficulties=prepared.difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_test_hist[s_label],
                                policy_payload={"base_name": bname},
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                        test_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p2_m2_{s_label}_s{s_key}_{bname}_raw_seed{seed}",
                                policy_kind="raw_fixed",
                                policy_label=bname,
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_test),
                                difficulties=prepared.difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_test_hist[s_label],
                                policy_payload={"base_name": bname},
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                    # Method (ii): scale=1.0 trained threshold, linucb, q-ext-*, q-replay-gd4, q-gd4-reward
                    test_jobs.append(
                        _EvalJobSpec(
                            job_key=f"p2_m2_{s_label}_s{s_key}_threshold_seed{seed}",
                            policy_kind="threshold",
                            policy_label="threshold",
                            scenario_label=s_label,
                            scale=sc,
                            seed=seed,
                            model_dict=s_model.to_dict(),
                            profiles=list(split.rl_test),
                            difficulties=prepared.difficulties,
                            settings_dict=s_rl1.model_dump(),
                            dynamics_name=s_spec.dynamics,
                            initial_state_name=s_spec.initial_state,
                            guard_dict=asdict(guard_params),
                            bin_spec_dict=bs_dict,
                            history_obs=scenario_test_hist[s_label],
                            policy_payload=thr_payload,
                            rng_mode=gd5.paired_eval.rng_mode,
                        )
                    )
                    test_jobs.append(
                        _EvalJobSpec(
                            job_key=f"p2_m2_{s_label}_s{s_key}_linucb_seed{seed}",
                            policy_kind="linucb",
                            policy_label="linucb",
                            scenario_label=s_label,
                            scale=sc,
                            seed=seed,
                            model_dict=s_model.to_dict(),
                            profiles=list(split.rl_test),
                            difficulties=prepared.difficulties,
                            settings_dict=s_rl1.model_dump(),
                            dynamics_name=s_spec.dynamics,
                            initial_state_name=s_spec.initial_state,
                            guard_dict=asdict(guard_params),
                            bin_spec_dict=bs_dict,
                            history_obs=scenario_test_hist[s_label],
                            policy_payload=s1_lin_arts[seed],
                            rng_mode=gd5.paired_eval.rng_mode,
                        )
                    )
                    if sc == 1.0:
                        test_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p2_m2_{s_label}_s{s_key}_linucb_raw_seed{seed}",
                                policy_kind="linucb",
                                policy_label="linucb_raw",
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_test),
                                difficulties=prepared.difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_test_hist[s_label],
                                policy_payload=s1_lin_arts[seed],
                                apply_pedagogical_mask=False,
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                    for q_label, q_arts in s1_q_arts.items():
                        test_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p2_m2_{s_label}_s{s_key}_{q_label}_seed{seed}",
                                policy_kind="q-ext",
                                policy_label=q_label,
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_test),
                                difficulties=prepared.difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_test_hist[s_label],
                                policy_payload=q_arts[seed],
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                        if sc == 1.0:
                            test_jobs.append(
                                _EvalJobSpec(
                                    job_key=f"p2_m2_{s_label}_s{s_key}_{q_label}_raw_seed{seed}",
                                    policy_kind="q-ext",
                                    policy_label=f"{q_label}_raw",
                                    scenario_label=s_label,
                                    scale=sc,
                                    seed=seed,
                                    model_dict=s_model.to_dict(),
                                    profiles=list(split.rl_test),
                                    difficulties=prepared.difficulties,
                                    settings_dict=s_rl1.model_dump(),
                                    dynamics_name=s_spec.dynamics,
                                    initial_state_name=s_spec.initial_state,
                                    guard_dict=asdict(guard_params),
                                    bin_spec_dict=bs_dict,
                                    history_obs=scenario_test_hist[s_label],
                                    policy_payload=q_arts[seed],
                                    apply_pedagogical_mask=False,
                                    rng_mode=gd5.paired_eval.rng_mode,
                                )
                            )
                    if s1_gd4_rew_arts and sc == 1.0:
                        test_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p2_m2_{s_label}_s{s_key}_q-gd4-reward_seed{seed}",
                                policy_kind="q-ext",
                                policy_label="q-gd4-reward",
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_test),
                                difficulties=prepared.difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_test_hist[s_label],
                                policy_payload=s1_gd4_rew_arts[seed],
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                    if s1_gd4_rep_arts:
                        test_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p2_m2_{s_label}_s{s_key}_q-replay-gd4_seed{seed}",
                                policy_kind="q-replay-gd4",
                                policy_label="q-replay-gd4",
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_test),
                                difficulties=prepared.difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_test_hist[s_label],
                                policy_payload=s1_gd4_rep_arts[seed],
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                    if gd5.run_diagnostic_oracle:
                        test_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p2_m2_{s_label}_s{s_key}_oracle_seed{seed}",
                                policy_kind="oracle",
                                policy_label="oracle-diagnostic",
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_test),
                                difficulties=prepared.difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=None,
                                policy_payload={},
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )

                    # Method (i): per-scale retrained comparison table on RL-test (NOT used for R5.5 gate)
                    if gd5.run_method_i_retrained_comparison and sc != 1.0:
                        m1_lin_art = json.loads(
                            Path(
                                method_i_train_results[f"m1_{s_label}_s{s_key}_linucb_seed{seed}"][
                                    "artifact_path"
                                ]
                            ).read_text(encoding="utf-8")
                        )
                        test_jobs.append(
                            _EvalJobSpec(
                                job_key=f"p2_m1_{s_label}_s{s_key}_linucb_seed{seed}",
                                policy_kind="linucb",
                                policy_label="linucb",
                                scenario_label=s_label,
                                scale=sc,
                                seed=seed,
                                model_dict=s_model.to_dict(),
                                profiles=list(split.rl_test),
                                difficulties=prepared.difficulties,
                                settings_dict=s_rl1.model_dump(),
                                dynamics_name=s_spec.dynamics,
                                initial_state_name=s_spec.initial_state,
                                guard_dict=asdict(guard_params),
                                bin_spec_dict=bs_dict,
                                history_obs=scenario_test_hist[s_label],
                                policy_payload=m1_lin_art,
                                rng_mode=gd5.paired_eval.rng_mode,
                            )
                        )
                        for lr_name in qcfg.lr_strategies:
                            q_label = "q-ext-const" if lr_name == "constant" else "q-ext-decay"
                            m1_q_art = json.loads(
                                Path(
                                    method_i_train_results[
                                        f"m1_{s_label}_s{s_key}_{q_label}_seed{seed}"
                                    ]["artifact_path"]
                                ).read_text(encoding="utf-8")
                            )
                            test_jobs.append(
                                _EvalJobSpec(
                                    job_key=f"p2_m1_{s_label}_s{s_key}_{q_label}_seed{seed}",
                                    policy_kind="q-ext",
                                    policy_label=q_label,
                                    scenario_label=s_label,
                                    scale=sc,
                                    seed=seed,
                                    model_dict=s_model.to_dict(),
                                    profiles=list(split.rl_test),
                                    difficulties=prepared.difficulties,
                                    settings_dict=s_rl1.model_dump(),
                                    dynamics_name=s_spec.dynamics,
                                    initial_state_name=s_spec.initial_state,
                                    guard_dict=asdict(guard_params),
                                    bin_spec_dict=bs_dict,
                                    history_obs=scenario_test_hist[s_label],
                                    policy_payload=m1_q_art,
                                    rng_mode=gd5.paired_eval.rng_mode,
                                )
                            )
                        if qcfg.run_gd4_replay_baseline:
                            m1_rep_art = json.loads(
                                Path(
                                    method_i_train_results[
                                        f"m1_{s_label}_s{s_key}_q-replay-gd4_seed{seed}"
                                    ]["artifact_path"]
                                ).read_text(encoding="utf-8")
                            )
                            test_jobs.append(
                                _EvalJobSpec(
                                    job_key=f"p2_m1_{s_label}_s{s_key}_q-replay-gd4_seed{seed}",
                                    policy_kind="q-replay-gd4",
                                    policy_label="q-replay-gd4",
                                    scenario_label=s_label,
                                    scale=sc,
                                    seed=seed,
                                    model_dict=s_model.to_dict(),
                                    profiles=list(split.rl_test),
                                    difficulties=prepared.difficulties,
                                    settings_dict=s_rl1.model_dump(),
                                    dynamics_name=s_spec.dynamics,
                                    initial_state_name=s_spec.initial_state,
                                    guard_dict=asdict(guard_params),
                                    bin_spec_dict=bs_dict,
                                    history_obs=scenario_test_hist[s_label],
                                    policy_payload=m1_rep_art,
                                    rng_mode=gd5.paired_eval.rng_mode,
                                )
                            )

        test_results = self._run_batch_eval(
            test_jobs,
            max_workers=gd5.max_workers,
            cache_bucket="phase2_eval_units",
            ckpt_dir=ckpt_dir,
            state=state,
            state_store=state_store,
            guard=blackout,
        )

        # Build 3-source uncertainty report (R5.15) & evaluate R5.5 gate on primary scenario (Method ii)
        cand_name = verified_freeze.selected_candidate_policy
        ref_name = verified_freeze.selected_reference_policy
        cand_outcomes_by_scale_seed: dict[float, dict[int, list[PersonaEpisodeOutcome]]] = {}
        ref_outcomes_by_scale_seed: dict[float, dict[int, list[PersonaEpisodeOutcome]]] = {}
        cand_total_violations = 0
        for sc in scales:
            s_key = _scale_key(sc)
            cand_outcomes_by_scale_seed[sc] = {}
            ref_outcomes_by_scale_seed[sc] = {}
            for seed in eval_seeds:
                c_res = test_results[f"p2_m2_{prim}_s{s_key}_{cand_name}_seed{seed}"]
                r_res = test_results[f"p2_m2_{prim}_s{s_key}_{ref_name}_seed{seed}"]
                cand_outcomes_by_scale_seed[sc][seed] = _deserialize_outcomes(c_res["outcomes"])
                ref_outcomes_by_scale_seed[sc][seed] = _deserialize_outcomes(r_res["outcomes"])
                cand_total_violations += int(c_res["n_pedagogical_violations"])

        three_source_report = build_three_source_uncertainty_report(
            scenario_label=prim,
            candidate_name=cand_name,
            reference_name=ref_name,
            main_scale=1.0,
            objective_lambda=config.rl1.objective_lambda,
            candidate_outcomes_by_scale_seed=cand_outcomes_by_scale_seed,
            reference_outcomes_by_scale_seed=ref_outcomes_by_scale_seed,
            n_bootstrap=gd5.paired_eval.bootstrap_n_resamples,
            bootstrap_seed=gd5.paired_eval.bootstrap_seed,
        )
        gate_r55 = evaluate_deployment_gate(
            verified_freeze,
            three_source_report,
            pedagogical_violations=cand_total_violations,
            params=gate_params,
        )

        # Aggregate per-scenario Method (ii), Method (i), and paired bootstrap vs ref_name tables
        scenarios_test_payload: dict[str, Json] = {}
        for s_label in ordered_scenarios:
            m2_by_scale: dict[str, Json] = {}
            m1_by_scale: dict[str, Json] = {}
            paired_vs_ref_scale1: dict[str, Json] = {}
            for sc in scales:
                s_key = _scale_key(sc)
                pol_table: dict[str, Json] = {}
                policy_entries: list[tuple[str, str, str]] = (
                    [
                        (f"{b}+guard", f"p2_m2_{s_label}_s{s_key}_{b}+guard", "pi_deploy")
                        for b in RAW_FIXED_NAMES
                    ]
                    + [
                        (f"{b} (raw)", f"p2_m2_{s_label}_s{s_key}_{b}_raw", "raw")
                        for b in RAW_FIXED_NAMES
                    ]
                    + [
                        ("threshold", f"p2_m2_{s_label}_s{s_key}_threshold", "pi_deploy"),
                        ("linucb", f"p2_m2_{s_label}_s{s_key}_linucb", "pi_deploy"),
                    ]
                )
                if sc == 1.0:
                    policy_entries.append(
                        ("linucb (raw)", f"p2_m2_{s_label}_s{s_key}_linucb_raw", "raw")
                    )
                for lr_name in qcfg.lr_strategies:
                    ql = "q-ext-const" if lr_name == "constant" else "q-ext-decay"
                    policy_entries.append((ql, f"p2_m2_{s_label}_s{s_key}_{ql}", "pi_deploy"))
                    if sc == 1.0:
                        policy_entries.append(
                            (f"{ql} (raw)", f"p2_m2_{s_label}_s{s_key}_{ql}_raw", "raw")
                        )
                if qcfg.run_gd4_reward_control and s_label == prim and sc == 1.0:
                    policy_entries.append(
                        ("q-gd4-reward", f"p2_m2_{s_label}_s{s_key}_q-gd4-reward", "pi_deploy")
                    )
                if qcfg.run_gd4_replay_baseline:
                    policy_entries.append(
                        ("q-replay-gd4", f"p2_m2_{s_label}_s{s_key}_q-replay-gd4", "pi_deploy")
                    )
                if gd5.run_diagnostic_oracle:
                    policy_entries.append(
                        (
                            "oracle-diagnostic",
                            f"p2_m2_{s_label}_s{s_key}_oracle",
                            "diagnostic_oracle",
                        )
                    )

                for label, prefix, mode in policy_entries:
                    by_s = {seed: test_results[f"{prefix}_seed{seed}"] for seed in eval_seeds}
                    pol_table[label] = self._summarize_policy_across_seeds(by_s, mode=mode)
                m2_by_scale[s_key] = pol_table

                if gd5.run_method_i_retrained_comparison and sc != 1.0:
                    m1_pols: dict[str, Json] = {}
                    m1_names = ["linucb"] + [
                        "q-ext-const" if lr == "constant" else "q-ext-decay"
                        for lr in qcfg.lr_strategies
                    ]
                    if qcfg.run_gd4_replay_baseline:
                        m1_names.append("q-replay-gd4")
                    for pname in m1_names:
                        by_s = {
                            seed: test_results[f"p2_m1_{s_label}_s{s_key}_{pname}_seed{seed}"]
                            for seed in eval_seeds
                        }
                        m1_pols[pname] = self._summarize_policy_across_seeds(
                            by_s, mode="pi_deploy_retrained"
                        )
                    m1_by_scale[s_key] = m1_pols

            # Paired bootstrap vs ref_name on scale = 1.0 for every deployable policy
            ref_by_seed = {
                seed: _deserialize_outcomes(
                    test_results[f"p2_m2_{s_label}_s1_{ref_name}_seed{seed}"]["outcomes"]
                )
                for seed in eval_seeds
            }
            for pname in (
                ["threshold", "linucb"]
                + [
                    "q-ext-const" if lr == "constant" else "q-ext-decay"
                    for lr in qcfg.lr_strategies
                ]
                + (["q-gd4-reward"] if (qcfg.run_gd4_reward_control and s_label == prim) else [])
                + (["q-replay-gd4"] if qcfg.run_gd4_replay_baseline else [])
            ):
                p_by_seed = {
                    seed: _deserialize_outcomes(
                        test_results[f"p2_m2_{s_label}_s1_{pname}_seed{seed}"]["outcomes"]
                    )
                    for seed in eval_seeds
                }
                seed_deltas = {
                    seed: (
                        pooled_metrics(p_by_seed[seed], config.rl1.objective_lambda).objective
                        - pooled_metrics(ref_by_seed[seed], config.rl1.objective_lambda).objective
                    )
                    for seed in eval_seeds
                }
                seed_vals = [seed_deltas[s] for s in eval_seeds]
                loso_means = [
                    float(np.mean([seed_deltas[s2] for s2 in eval_seeds if s2 != s1]))
                    for s1 in eval_seeds
                ]
                pooled_cand = _aggregate_outcomes_across_seeds(p_by_seed)
                pooled_ref = _aggregate_outcomes_across_seeds(ref_by_seed)
                boot = paired_cluster_bootstrap(
                    pooled_cand,
                    pooled_ref,
                    candidate_name=pname,
                    reference_name=ref_name,
                    objective_lambda=config.rl1.objective_lambda,
                    n_bootstrap=gd5.paired_eval.bootstrap_n_resamples,
                    bootstrap_seed=gd5.paired_eval.bootstrap_seed,
                )
                paired_vs_ref_scale1[pname] = {
                    "reference": ref_name,
                    "seed_delta_summary": {
                        "n_seeds": len(seed_vals),
                        "mean_delta_objective": float(np.mean(seed_vals)),
                        "sd_delta_objective": float(np.std(seed_vals, ddof=1))
                        if len(seed_vals) > 1
                        else 0.0,
                        "n_positive_seeds": sum(1 for v in seed_vals if v > 0.0),
                        "loso_min_mean_delta_objective": float(min(loso_means))
                        if loso_means
                        else float(seed_vals[0]),
                        "per_seed_delta_objective": {
                            str(s): float(seed_deltas[s]) for s in eval_seeds
                        },
                    },
                    "persona_bootstrap": asdict(boot),
                }

            scenarios_test_payload[s_label] = {
                "method_ii_by_scale": m2_by_scale,
                "method_i_retrained_by_scale": m1_by_scale,
                "paired_vs_reference_scale1": paired_vs_ref_scale1,
            }

        # Export serializable policy artifacts for PR-4 (R5.6 packaging)
        export_dir = artifact_dir / "policy_artifacts"
        if not export_dir.exists():
            self.services.storage.mkdir(export_dir)
        manifest_files: dict[str, str] = {}
        # Export primary scenario scale=1.0 models (all seeds + best val seed pointer)
        prim_a_tag = f"{best_alpha_by_scenario[prim]:.4g}".replace(".", "p")
        export_specs: list[tuple[str, str]] = [
            ("linucb", f"tr_{prim}_s1_linucb_a{prim_a_tag}"),
        ] + [
            (
                "q-ext-const" if lr == "constant" else "q-ext-decay",
                f"tr_{prim}_s1_{'q-ext-const' if lr == 'constant' else 'q-ext-decay'}",
            )
            for lr in qcfg.lr_strategies
        ]
        best_val_seed_by_method: dict[str, int] = {}
        for pname, prefix in export_specs:
            best_s = max(
                eval_seeds,
                key=lambda s: float(
                    scale1_train_results[f"{prefix}_seed{s}"]["val_deploy"]["metrics"]["objective"]
                ),
            )
            best_val_seed_by_method[pname] = int(best_s)
            for seed in eval_seeds:
                src_p = Path(scale1_train_results[f"{prefix}_seed{seed}"]["artifact_path"])
                raw_bytes = src_p.read_bytes()
                rel = f"{prim}_{pname}_scale1_seed{seed}.json"
                (export_dir / rel).write_bytes(raw_bytes)
                manifest_files[rel] = _sha256_bytes(raw_bytes)

        meta_bundle: Json = {
            "primary_scenario": prim,
            "scenario_model": scenario_models[prim].to_dict(),
            "bin_spec": scenario_bin_specs[prim].to_dict(),
            "pedagogical_guard": asdict(guard_params),
            "selected_threshold_params": asdict(best_threshold_by_scenario[prim]),
            "best_val_seed_by_method": best_val_seed_by_method,
            "val_selection_freeze": verified_freeze.to_dict(),
            "deployment_gate_r55": gate_r55,
            "files_sha256": manifest_files,
        }
        manifest_path = export_dir / "manifest.json"
        if manifest_path.exists():
            manifest_path.unlink()
        self.services.storage.write_json(manifest_path, meta_bundle)
        tracker.artifact(manifest_path)

        # Compact Phase 1 training summaries (drop verbose per-persona outcomes from JSON report)
        compact_train: dict[str, Json] = {}
        for k, v in scale1_train_results.items():
            compact_train[k] = {
                "policy_label": v["policy_label"],
                "method": v["method"],
                "scenario": v["scenario"],
                "scale": v["scale"],
                "seed": v["seed"],
                "stop_reason": v["stop_reason"],
                "passes_completed": v["passes_completed"],
                "total_steps": v["total_steps"],
                "train_seconds": v["train_seconds"],
                "val_deploy_metrics": v["val_deploy"]["metrics"],
                "val_raw_metrics": v["val_raw"]["metrics"],
                "learning_curve": v.get("learning_curve", []),
                "x_ref_metadata": v.get("x_ref_metadata"),
            }

        payload: Json = {
            "status": "FINISHED",
            "source": prepared.source_label,
            "dataset_revision": prepared.dataset_revision,
            "dataset_summary": prepared.dataset_summary,
            "git_sha": git_sha,
            "disclosure": GD5_DISCLOSURE,
            "fitted_models": {
                lbl: _serialize_fitted_model(m, t) for lbl, (m, t) in fitted_models.items()
            },
            "phase0_reproducibility_gates": repro_gates,
            "phase1_persona_splits": {
                s_label: {
                    "n_rl_train": len(scenario_splits[s_label].rl_train),
                    "n_rl_val": len(scenario_splits[s_label].rl_val),
                    "n_rl_test": len(scenario_splits[s_label].rl_test),
                }
                for s_label in ordered_scenarios
            },
            "phase1_bin_specs": {s: scenario_bin_specs[s].to_dict() for s in ordered_scenarios},
            "phase1_d_bar_ref": d_bar_ref_by_scenario,
            "phase1_x_ref_metadata": x_ref_meta_by_scenario,
            "phase1_linucb_alpha_grid": linucb_grid_summary_by_scenario,
            "phase1_threshold_grid": threshold_grid_rows_by_scenario,
            "phase1_selected_threshold": {
                s: asdict(best_threshold_by_scenario[s]) for s in ordered_scenarios
            },
            "phase1_r1_ranking_validation": r1_validation_by_scenario,
            "phase1_feature_ablation_r53a": ablation_summary,
            "phase1_scale1_training": compact_train,
            "phase1_val_selection_freeze": verified_freeze.to_dict(),
            "phase2_three_source_uncertainty_r515": three_source_report,
            "phase2_deployment_gate_r55": gate_r55,
            "phase2_test_results": {"scenarios": scenarios_test_payload},
        }
        results_path = artifact_dir / "gd5_results.json"
        if results_path.exists():
            results_path.unlink()
        self.services.storage.write_json(results_path, payload)
        tracker.artifact(results_path)

        report_text = _build_gd5_report(payload)
        report_path = artifact_dir / "REPORT.md"
        if report_path.exists():
            report_path.unlink()
        self.services.storage.write_text(report_path, report_text)
        tracker.artifact(report_path)

        s1_boot = three_source_report["source_1_persona_bootstrap_at_main_scale"]
        s2_seed = three_source_report["source_2_training_seeds_at_main_scale"]["summary"]
        flat_metrics: Metrics = {
            "gd5_gate_passed": 1.0 if gate_r55["passed"] else 0.0,
            "gd5_main_scale1_delta_obj": float(s1_boot["point_delta_objective"]),
            "gd5_main_scale1_ci95_low": float(s1_boot["ci95_low_objective"]),
            "gd5_main_scale1_ci95_high": float(s1_boot["ci95_high_objective"]),
            "gd5_main_scale1_seed_mean_delta": float(s2_seed["mean_delta_objective"]),
            "gd5_main_scale1_seed_sd_delta": float(s2_seed["sd_delta_objective"] or 0.0),
            "gd5_main_scale1_positive_seeds": float(s2_seed["n_positive_seeds"]),
            "gd5_main_scale1_loso_min_delta": float(s2_seed["loso_min_mean_delta_objective"]),
            "gd5_candidate_pedagogical_violations": float(cand_total_violations),
            "gd5_r1_aligned_main": 1.0 if r1_validation_by_scenario[prim]["aligned"] else 0.0,
        }
        return flat_metrics, artifact_dir
