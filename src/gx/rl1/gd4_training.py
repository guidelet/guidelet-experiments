"""Stage 4 (G1) Q-learning parallel orchestration, evaluation merge, ablation, and reporting."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gx.config import (
    RL1,
    PfaSimScenarioConfig,
    PolicySpec,
    RL1QTrainingConfig,
    RL1TrainedPolicyVariantConfig,
)
from gx.ports import Json
from gx.rl1.env import DynamicsRegistry, default_dynamics_registry
from gx.rl1.evaluation import evaluate, summarize
from gx.rl1.initial_state import InitialStateRegistry, default_initial_state_registry
from gx.rl1.model import LearnerModel
from gx.rl1.policies import PolicyRegistry
from gx.rl1.q_learning import (
    GreedyQTablePolicy,
    TabularQConfig,
    TabularQLearner,
    clone_policy_registry,
    register_greedy_q_policy,
)
from gx.rl1.replay import ReplayRegistry
from gx.rl1.rewards import RewardRegistry
from gx.rl1.types import Profile

logger = logging.getLogger(__name__)

EVAL_METRICS = ["ac_rate", "dropout_rate", "mean_hint", "meaningful_to_ac", "objective"]


@dataclass(frozen=True)
class _TrainJob:
    model_dict: Json
    train_profiles: list[Profile]
    train_difficulties: list[float]
    rl1_dict: Json
    dynamics_name: str
    initial_state_name: str
    scale: float
    variant_name: str
    q_config: TabularQConfig
    eval_val_curve: bool


@dataclass(frozen=True)
class _TrainJobResult:
    scale: float
    variant_name: str
    seed: int
    q_table: NDArray[np.float64]
    learning_curve: list[Json]
    total_steps: int
    total_updates: int
    train_seconds: float


def _build_q_config(
    q_cfg: RL1QTrainingConfig,
    variant: RL1TrainedPolicyVariantConfig,
    seed: int,
) -> TabularQConfig:
    return TabularQConfig(
        alpha=q_cfg.alpha,
        discount=q_cfg.discount,
        epsilon_start=q_cfg.epsilon_start,
        epsilon_end=q_cfg.epsilon_end,
        epsilon_decay_fraction=q_cfg.epsilon_decay_fraction,
        n_train_passes=q_cfg.n_train_passes,
        seed=seed,
        reward_name=variant.reward,
        shaping_kappa=variant.shaping_kappa,
        replay_name=variant.replay,
        replay_capacity=variant.replay_capacity,
        replay_batch_size=variant.replay_batch_size,
        replay_warmup_steps=variant.replay_warmup_steps,
    )


def _train_variant_seed_worker(job: _TrainJob) -> _TrainJobResult:
    model = LearnerModel(**job.model_dict)
    settings = RL1.model_validate(job.rl1_dict)
    dyn_reg = default_dynamics_registry()
    init_reg = default_initial_state_registry()
    dynamics = dyn_reg.get(job.dynamics_name)
    initial_state = init_reg.get(job.initial_state_name)
    learner = TabularQLearner(
        job.q_config,
        dynamics_registry=dyn_reg,
        initial_state_registry=init_reg,
    )
    res = learner.train(
        model,
        job.train_profiles,
        job.train_difficulties,
        settings,
        job.scale,
        dynamics=dynamics,
        initial_state=initial_state,
        eval_val_curve=job.eval_val_curve,
    )
    return _TrainJobResult(
        scale=job.scale,
        variant_name=job.variant_name,
        seed=job.q_config.seed,
        q_table=res.q_table,
        learning_curve=res.learning_curve,
        total_steps=res.total_steps,
        total_updates=res.total_updates,
        train_seconds=res.train_seconds,
    )


def _run_jobs(
    jobs: list[_TrainJob],
    *,
    max_workers: int,
    model: LearnerModel,
    settings: RL1,
    dynamics_registry: DynamicsRegistry,
    initial_state_registry: InitialStateRegistry,
    reward_registry: RewardRegistry | None = None,
    replay_registry: ReplayRegistry | None = None,
) -> list[_TrainJobResult]:
    if not jobs:
        return []
    if max_workers <= 1 or len(jobs) == 1:
        results: list[_TrainJobResult] = []
        for job in jobs:
            dynamics = dynamics_registry.get(job.dynamics_name)
            initial_state = initial_state_registry.get(job.initial_state_name)
            learner = TabularQLearner(
                job.q_config,
                reward_registry=reward_registry,
                replay_registry=replay_registry,
                dynamics_registry=dynamics_registry,
                initial_state_registry=initial_state_registry,
            )
            res = learner.train(
                model,
                job.train_profiles,
                job.train_difficulties,
                settings,
                job.scale,
                dynamics=dynamics,
                initial_state=initial_state,
                eval_val_curve=job.eval_val_curve,
            )
            results.append(
                _TrainJobResult(
                    scale=job.scale,
                    variant_name=job.variant_name,
                    seed=job.q_config.seed,
                    q_table=res.q_table,
                    learning_curve=res.learning_curve,
                    total_steps=res.total_steps,
                    total_updates=res.total_updates,
                    train_seconds=res.train_seconds,
                )
            )
        return results
    worker_count = min(max_workers, len(jobs))
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        return list(pool.map(_train_variant_seed_worker, jobs))


def _summarize_problem_order_rows(
    order_rows: list[Json], names: list[str], problems_per_episode: int
) -> Json:
    summary: Json = {}
    orders = [str(i) for i in range(1, problems_per_episode + 1)]
    for name in names:
        policy_rows = [r for r in order_rows if r["policy"] == name]
        per_order: Json = {}
        for order_key in orders:
            vals = [float(r["rates"][order_key]) for r in policy_rows]
            per_order[order_key] = {
                "mean": float(np.mean(vals)) if vals else None,
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "n_seeds": len(vals),
            }
        deltas = [
            float(r["rates"][str(problems_per_episode)]) - float(r["rates"]["1"])
            for r in policy_rows
        ]
        summary[name] = {
            "problem_orders": per_order,
            "delta_last_minus_first": {
                "mean": float(np.mean(deltas)) if deltas else None,
                "std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
                "n_seeds": len(deltas),
            },
        }
    return {"per_seed": order_rows, "summary": summary}


def merge_evaluations(
    fixed_eval: Json,
    trained_eval: Json,
    all_policy_names: list[str],
    problems_per_episode: int,
) -> Json:
    """Combine fixed-policy and trained-policy evaluation payloads preserving seed order."""
    per_seed = [*fixed_eval["per_seed"], *trained_eval["per_seed"]]
    payload: Json = {
        "per_seed": per_seed,
        "summary": summarize(per_seed, all_policy_names, EVAL_METRICS),
        "objective_lambda": float(fixed_eval["objective_lambda"]),
    }
    if "by_problem_order" in fixed_eval and "by_problem_order" in trained_eval:
        order_rows = [
            *fixed_eval["by_problem_order"]["per_seed"],
            *trained_eval["by_problem_order"]["per_seed"],
        ]
        payload["by_problem_order"] = _summarize_problem_order_rows(
            order_rows, all_policy_names, problems_per_episode
        )
    return payload


def _mean_sd_dict(values: Sequence[float]) -> Json:
    return {
        "mean": float(np.mean(values)) if values else None,
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "n_seeds": len(values),
    }


def _paired_delta(
    per_seed_rows: Sequence[Json],
    candidate: str,
    reference: str,
    seeds: Sequence[int],
    objective_lambda: float,
) -> Json:
    by_pair = {(str(r["policy"]), int(r["seed"])): r for r in per_seed_rows}
    d_obj: list[float] = []
    d_ac: list[float] = []
    d_hint: list[float] = []
    seed_rows: list[Json] = []
    for seed in seeds:
        cand = by_pair[(candidate, int(seed))]
        ref = by_pair[(reference, int(seed))]
        cand_obj = float(cand["ac_rate"]) - objective_lambda * float(cand["mean_hint"])
        ref_obj = float(ref["ac_rate"]) - objective_lambda * float(ref["mean_hint"])
        diff_obj = cand_obj - ref_obj
        diff_ac = float(cand["ac_rate"]) - float(ref["ac_rate"])
        diff_hint = float(cand["mean_hint"]) - float(ref["mean_hint"])
        d_obj.append(diff_obj)
        d_ac.append(diff_ac)
        d_hint.append(diff_hint)
        seed_rows.append(
            {
                "seed": int(seed),
                "delta_objective": diff_obj,
                "delta_ac_rate": diff_ac,
                "delta_mean_hint": diff_hint,
            }
        )
    return {
        "reference": reference,
        "delta_objective": _mean_sd_dict(d_obj),
        "delta_ac_rate": _mean_sd_dict(d_ac),
        "delta_mean_hint": _mean_sd_dict(d_hint),
        "per_seed": seed_rows,
    }


def compute_ablation_summary(
    merged_evals_by_scale: Mapping[float, Json],
    fixed_policy_names: Sequence[str],
    trained_policy_names: Sequence[str],
    baseline_variant: str,
    seeds: Sequence[int],
    objective_lambda: float,
) -> Json:
    """Compute paired per-seed deltas vs baseline_variant and vs best fixed policy per scale."""
    by_scale: Json = {}
    for scale, eval_payload in merged_evals_by_scale.items():
        scale_key = str(float(scale))
        summary = eval_payload["summary"]
        best_fixed = max(
            fixed_policy_names,
            key=lambda p: (
                float(summary[p]["ac_rate"]["mean"])
                - objective_lambda * float(summary[p]["mean_hint"]["mean"]),
                p,
            ),
        )
        per_seed = eval_payload["per_seed"]
        vs_baseline: Json = {}
        vs_best_fixed: Json = {}
        for variant in trained_policy_names:
            vs_best_fixed[variant] = _paired_delta(
                per_seed, variant, best_fixed, seeds, objective_lambda
            )
            if variant != baseline_variant:
                vs_baseline[variant] = _paired_delta(
                    per_seed, variant, baseline_variant, seeds, objective_lambda
                )
        by_scale[scale_key] = {
            "best_fixed_policy": best_fixed,
            "best_fixed_objective": summary[best_fixed]["objective"],
            "vs_baseline": vs_baseline,
            "vs_best_fixed": vs_best_fixed,
        }
    return {
        "baseline_variant": baseline_variant,
        "objective_lambda": float(objective_lambda),
        "fixed_policies": list(fixed_policy_names),
        "trained_policies": list(trained_policy_names),
        "by_scale": by_scale,
    }


def summarize_learning_curves(
    per_scale_curves: Mapping[str, Mapping[str, Mapping[str, list[Json]]]],
) -> Json:
    """Aggregate per-seed learning curves into mean ± SD across seeds by pass."""
    aggregated: Json = {}
    for scale_key, variants_map in per_scale_curves.items():
        scale_out: Json = {}
        for variant_name, seeds_map in variants_map.items():
            seed_lists = list(seeds_map.values())
            n_passes = len(seed_lists[0]) if seed_lists else 0
            by_pass: list[Json] = []
            for idx in range(n_passes):
                entries = [curve[idx] for curve in seed_lists]
                pass_row: Json = {
                    "pass": int(entries[0]["pass"]),
                    "train_objective": _mean_sd_dict(
                        [float(e["train_objective"]) for e in entries]
                    ),
                    "train_ac_rate": _mean_sd_dict([float(e["train_ac_rate"]) for e in entries]),
                    "train_mean_hint": _mean_sd_dict(
                        [float(e["train_mean_hint"]) for e in entries]
                    ),
                    "mean_pass_seconds": float(np.mean([float(e["pass_seconds"]) for e in entries])),
                }
                if all("val_greedy_objective" in e for e in entries):
                    pass_row["val_greedy_objective"] = _mean_sd_dict(
                        [float(e["val_greedy_objective"]) for e in entries]
                    )
                    pass_row["val_greedy_ac_rate"] = _mean_sd_dict(
                        [float(e["val_greedy_ac_rate"]) for e in entries]
                    )
                    pass_row["val_greedy_mean_hint"] = _mean_sd_dict(
                        [float(e["val_greedy_mean_hint"]) for e in entries]
                    )
                by_pass.append(pass_row)
            scale_out[variant_name] = {"by_pass": by_pass, "per_seed": dict(seeds_map)}
        aggregated[scale_key] = scale_out
    return aggregated


def train_and_evaluate_scenario_variants(
    spec: PfaSimScenarioConfig,
    scenario_model: LearnerModel,
    train_profiles: list[Profile],
    train_difficulties: list[float],
    test_profiles: list[Profile],
    test_difficulties: list[float],
    scenario_rl1: RL1,
    q_cfg: RL1QTrainingConfig,
    *,
    base_policy_registry: PolicyRegistry,
    dynamics_registry: DynamicsRegistry,
    initial_state_registry: InitialStateRegistry,
    trained_cache: dict[str, Json],
    checkpoint_cb: object | None = None,
    reward_registry: RewardRegistry | None = None,
    replay_registry: ReplayRegistry | None = None,
) -> tuple[dict[float, Json], Json, Json]:
    """Train all Q-learning variants across scales & seeds and evaluate them via evaluate()."""
    scales = [float(s) for s in scenario_rl1.hints.sensitivity_scales]
    missing_scales = [sc for sc in scales if str(sc) not in trained_cache]
    jobs: list[_TrainJob] = []
    if missing_scales:
        model_dict = scenario_model.to_dict()
        rl1_dict = scenario_rl1.model_dump(mode="json")
        for scale in missing_scales:
            for variant in q_cfg.variants:
                for seed in scenario_rl1.seeds:
                    jobs.append(
                        _TrainJob(
                            model_dict=model_dict,
                            train_profiles=train_profiles,
                            train_difficulties=train_difficulties,
                            rl1_dict=rl1_dict,
                            dynamics_name=spec.dynamics,
                            initial_state_name=spec.initial_state,
                            scale=scale,
                            variant_name=variant.name,
                            q_config=_build_q_config(q_cfg, variant, int(seed)),
                            eval_val_curve=q_cfg.eval_val_curve,
                        )
                    )
        logger.info(
            "Training %d Q-learning jobs for scenario %r (workers=%d, passes=%d)",
            len(jobs),
            spec.label,
            q_cfg.max_workers,
            q_cfg.n_train_passes,
        )
        job_results = _run_jobs(
            jobs,
            max_workers=q_cfg.max_workers,
            model=scenario_model,
            settings=scenario_rl1,
            dynamics_registry=dynamics_registry,
            initial_state_registry=initial_state_registry,
            reward_registry=reward_registry,
            replay_registry=replay_registry,
        )
        by_scale: dict[float, list[_TrainJobResult]] = {sc: [] for sc in missing_scales}
        for res in job_results:
            by_scale[res.scale].append(res)

        dynamics = dynamics_registry.get(spec.dynamics)
        init_strategy = initial_state_registry.get(spec.initial_state)
        trained_rl1 = scenario_rl1.model_copy(
            update={"policies": [PolicySpec(name=v.name) for v in q_cfg.variants]}
        )
        for scale in missing_scales:
            scale_key = str(float(scale))
            registries_by_seed: dict[int, PolicyRegistry] = {
                int(seed): clone_policy_registry(base_policy_registry)
                for seed in scenario_rl1.seeds
            }
            curves_for_scale: dict[str, dict[str, list[Json]]] = {
                v.name: {} for v in q_cfg.variants
            }
            stats_for_scale: dict[str, dict[str, Json]] = {v.name: {} for v in q_cfg.variants}
            for res in by_scale[scale]:
                greedy = GreedyQTablePolicy(
                    res.q_table,
                    max_meaningful_failures=scenario_rl1.max_meaningful_failures,
                    problems_per_episode=scenario_rl1.problems_per_episode,
                )
                register_greedy_q_policy(registries_by_seed[res.seed], res.variant_name, greedy)
                curves_for_scale[res.variant_name][str(res.seed)] = res.learning_curve
                stats_for_scale[res.variant_name][str(res.seed)] = {
                    "total_steps": res.total_steps,
                    "total_updates": res.total_updates,
                    "train_seconds": res.train_seconds,
                }
            eval_res = evaluate(
                scenario_model,
                test_profiles,
                test_difficulties,
                trained_rl1,
                base_policy_registry,
                scale=scale,
                dynamics=dynamics,
                dynamics_registry=dynamics_registry,
                initial_state=init_strategy,
                initial_state_registry=initial_state_registry,
                include_problem_order=True,
                registries_by_seed=registries_by_seed,
            )
            trained_cache[scale_key] = {
                "evaluation": eval_res,
                "learning_curves": curves_for_scale,
                "training_stats": stats_for_scale,
            }
            if callable(checkpoint_cb):
                checkpoint_cb()

    trained_evals_by_scale = {sc: trained_cache[str(sc)]["evaluation"] for sc in scales}
    per_scale_curves = {str(sc): trained_cache[str(sc)]["learning_curves"] for sc in scales}
    per_scale_stats = {str(sc): trained_cache[str(sc)]["training_stats"] for sc in scales}
    return trained_evals_by_scale, summarize_learning_curves(per_scale_curves), per_scale_stats


def _fmt_mean_sd5(cell: Json) -> str:
    if cell["mean"] is None:
        return "N/A"
    mean_v = float(cell["mean"])
    return (
        f"{mean_v:.5f} ± {float(cell['std']):.5f}"
        if cell["std"] is not None
        else f"{mean_v:.5f} ± N/A"
    )


def _fmt_signed_sd5(cell: Json) -> str:
    if cell["mean"] is None:
        return "N/A"
    mean_v = float(cell["mean"])
    return (
        f"{mean_v:+.5f} ± {float(cell['std']):.5f}"
        if cell["std"] is not None
        else f"{mean_v:+.5f} ± N/A"
    )


def _fmt_pct_cell(cell: Json) -> str:
    if cell["mean"] is None:
        return "N/A"
    mean_pct = 100.0 * float(cell["mean"])
    return (
        f"{mean_pct:.3f} ± {100.0 * float(cell['std']):.3f}"
        if cell["std"] is not None
        else f"{mean_pct:.3f} ± N/A"
    )


def append_gd4_ablation_markdown(lines: list[str], scenarios_out: Mapping[str, Json]) -> None:
    """Append GĐ4 per-scenario 8-policy tables, ablation deltas, and learning curves to REPORT.md."""
    gd4_scenarios = [(lbl, entry) for lbl, entry in scenarios_out.items() if "ablation" in entry]
    if not gd4_scenarios:
        return
    lines.extend(["", "## 5. GĐ4 Ablation — Q-learning (reward shaping + FIFO replay)", ""])
    for lbl, entry in gd4_scenarios:
        ablation = entry["ablation"]
        all_policies = [*ablation["fixed_policies"], *ablation["trained_policies"]]
        lines.extend(
            [
                (
                    f"### Kịch bản `{lbl}` (ceiling_flag_fixed=`{entry['ceiling_flag']}`, "
                    f"train_personas=`{entry['train_persona_summary']['n_personas']}`)"
                ),
                "",
                "#### Bảng 8 chính sách theo scale (`λ = 0.1`, mean ± SD 3 seed)",
                "",
                "| Scale | Policy | Objective | AC (%) | Mean hint |",
                "|---:|---|---:|---:|---:|",
            ]
        )
        for sc_key, sc_val in entry["sensitivity"]["scales"].items():
            summary = sc_val["evaluation"]["summary"]
            for p in all_policies:
                row = summary[p]
                lines.append(
                    f"| {sc_key} | {p} | {_fmt_mean_sd5(row['objective'])} | "
                    f"{_fmt_pct_cell(row['ac_rate'])} | {_fmt_mean_sd5(row['mean_hint'])} |"
                )
        lines.extend(
            [
                "",
                (
                    f"#### Δ ablation tại `λ = {ablation['objective_lambda']}` "
                    f"(paired mean ± SD 3 seed vs `{ablation['baseline_variant']}` và vs chính sách cố định tốt nhất)"
                ),
                "",
                "| Scale | Variant | Δ obj vs q-base | Δ AC vs q-base | Best fixed | Δ obj vs best fixed | Δ AC vs best fixed |",
                "|---:|---|---:|---:|---|---:|---:|",
            ]
        )
        for sc_key, sc_ab in ablation["by_scale"].items():
            best_fixed = sc_ab["best_fixed_policy"]
            for variant in ablation["trained_policies"]:
                vs_bf = sc_ab["vs_best_fixed"][variant]
                if variant in sc_ab["vs_baseline"]:
                    vs_base = sc_ab["vs_baseline"][variant]
                    base_obj = _fmt_signed_sd5(vs_base["delta_objective"])
                    base_ac = _fmt_signed_sd5(vs_base["delta_ac_rate"])
                else:
                    base_obj = "0 (baseline)"
                    base_ac = "0 (baseline)"
                lines.append(
                    f"| {sc_key} | {variant} | {base_obj} | {base_ac} | {best_fixed} | "
                    f"{_fmt_signed_sd5(vs_bf['delta_objective'])} | "
                    f"{_fmt_signed_sd5(vs_bf['delta_ac_rate'])} |"
                )
        lines.extend(
            [
                "",
                "#### Đường cong học theo pass (`val` train_objective và val_greedy_objective, mean ± SD 3 seed)",
                "",
                "| Scale | Variant | Pass | Train obj (ε-greedy) | Val greedy obj | Val greedy AC (%) | Pass sec |",
                "|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for sc_key, var_map in entry["learning_curves"].items():
            for variant, curve_info in var_map.items():
                for pass_row in curve_info["by_pass"]:
                    val_obj = (
                        _fmt_mean_sd5(pass_row["val_greedy_objective"])
                        if "val_greedy_objective" in pass_row
                        else "N/A"
                    )
                    val_ac = (
                        _fmt_pct_cell(pass_row["val_greedy_ac_rate"])
                        if "val_greedy_ac_rate" in pass_row
                        else "N/A"
                    )
                    lines.append(
                        f"| {sc_key} | {variant} | {pass_row['pass']} | "
                        f"{_fmt_mean_sd5(pass_row['train_objective'])} | {val_obj} | {val_ac} | "
                        f"{float(pass_row['mean_pass_seconds']):.2f} |"
                    )
        lines.append("")
