from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np

from gx.config import RL1, PolicySpec
from gx.ports import Json
from gx.rl1.env import DynamicsRegistry, LearnerEnv, SimulatorDynamicsStrategy
from gx.rl1.initial_state import InitialStateRegistry, InitialStateStrategy
from gx.rl1.model import LearnerModel
from gx.rl1.policies import PolicyRegistry
from gx.rl1.types import Profile


def summarize(rows: list[Json], names: list[str], metrics: list[str]) -> Json:
    summary: Json = {}
    for name in names:
        summary[name] = {}
        for metric in metrics:
            values = [
                float(r[metric]) for r in rows if r["policy"] == name and r[metric] is not None
            ]
            summary[name][metric] = {
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "n_seeds": len(values),
            }
    return summary


def ranking(summary: Json, metric: str, names: list[str]) -> list[list[str]]:
    ordered = sorted(names, key=lambda p: (-float(summary[p][metric]["mean"]), p))
    groups: list[list[str]] = []
    for policy in ordered:
        value = float(summary[policy][metric]["mean"])
        if groups and abs(value - float(summary[groups[-1][0]][metric]["mean"])) < 1e-12:
            groups[-1].append(policy)
            groups[-1].sort()
        else:
            groups.append([policy])
    return groups


def objective_sensitivity(evaluation: Json, lambdas: list[float]) -> Json:
    names = list(evaluation["summary"])
    result: Json = {}
    for weight in lambdas:
        rows = [
            {**r, "objective": float(r["ac_rate"]) - weight * float(r["mean_hint"])}
            for r in evaluation["per_seed"]
        ]
        summary = summarize(rows, names, ["objective"])
        result[str(float(weight))] = {
            "summary": summary,
            "ranking_groups": ranking(summary, "objective", names),
        }
    return result


def _run_policy_seed(
    model: LearnerModel,
    profiles: list[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    registry: PolicyRegistry,
    spec: PolicySpec,
    seed: int,
    scale: float,
    *,
    dynamics: SimulatorDynamicsStrategy | None = None,
    dynamics_registry: DynamicsRegistry | None = None,
    initial_state: InitialStateStrategy | str = "history_terminal",
    initial_state_registry: InitialStateRegistry | None = None,
) -> tuple[Json, dict[int, float]]:
    solved_counts: list[int] = []
    drops: list[int] = []
    levels: list[int] = []
    meaningful_to_ac: list[int] = []
    by_order: dict[int, list[int]] = {i: [] for i in range(1, settings.problems_per_episode + 1)}
    for index, profile in enumerate(profiles):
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
        )
        observation, _ = env.reset(seed=seed * 100003 + index)
        policy = registry.create(spec, seed * 100019 + index)
        done = False
        while not done:
            observation, _, done, _, info = env.step(policy.action(observation))
            levels.append(int(info["hint_level"]))
            if info["problem_finished"]:
                ac_flag = int(info["ac"])
                solved_counts.append(ac_flag)
                drops.append(int(info["dropout"]))
                by_order[int(observation["problem_index"])].append(ac_flag)
                if ac_flag:
                    meaningful_to_ac.append(int(info["meaningful_to_ac"]))
    if not solved_counts:
        raise ValueError("No evaluation episodes")
    ac_rate, mean_hint = float(np.mean(solved_counts)), float(np.mean(levels))
    row: Json = {
        "seed": seed,
        "policy": spec.name,
        "ac_rate": ac_rate,
        "dropout_rate": float(np.mean(drops)),
        "mean_hint": mean_hint,
        "meaningful_to_ac": float(np.mean(meaningful_to_ac)) if meaningful_to_ac else None,
        "objective": ac_rate - settings.objective_lambda * mean_hint,
    }
    order_rates = {order: float(np.mean(vals)) for order, vals in by_order.items()}
    return row, order_rates


def _summarize_problem_order(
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


def evaluate(
    model: LearnerModel,
    profiles: list[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    registry: PolicyRegistry,
    scale: float = 1,
    *,
    dynamics: SimulatorDynamicsStrategy | None = None,
    dynamics_registry: DynamicsRegistry | None = None,
    initial_state: InitialStateStrategy | str = "history_terminal",
    initial_state_registry: InitialStateRegistry | None = None,
    include_problem_order: bool = False,
    registries_by_seed: Mapping[int, PolicyRegistry] | None = None,
) -> Json:
    rows: list[Json] = []
    order_rows: list[Json] = []
    names = [p.name for p in settings.policies]
    for seed in settings.seeds:
        seed_registry = registries_by_seed[seed] if registries_by_seed is not None else registry
        for spec in settings.policies:
            row, order_rates = _run_policy_seed(
                model,
                profiles,
                difficulties,
                settings,
                seed_registry,
                spec,
                seed,
                scale,
                dynamics=dynamics,
                dynamics_registry=dynamics_registry,
                initial_state=initial_state,
                initial_state_registry=initial_state_registry,
            )
            rows.append(row)
            order_rows.append(
                {
                    "seed": seed,
                    "policy": spec.name,
                    "rates": {str(k): v for k, v in order_rates.items()},
                }
            )
    payload: Json = {
        "per_seed": rows,
        "summary": summarize(
            rows, names, ["ac_rate", "dropout_rate", "mean_hint", "meaningful_to_ac", "objective"]
        ),
        "objective_lambda": settings.objective_lambda,
    }
    if include_problem_order:
        payload["by_problem_order"] = _summarize_problem_order(
            order_rows, names, settings.problems_per_episode
        )
    return payload


def has_strict_pair_reversal(
    summaries: Sequence[Json], names: Sequence[str], metric: str
) -> bool:
    """Return True if any pair of policies strictly reverses order on ``metric`` across summaries."""
    for first, second in combinations(summaries, 2):
        for left, right in combinations(names, 2):
            da = float(first[left][metric]["mean"]) - float(first[right][metric]["mean"])
            db = float(second[left][metric]["mean"]) - float(second[right][metric]["mean"])
            if da * db < -1e-12:
                return True
    return False


def build_sensitivity_report(
    evaluations_by_scale: dict[float, Json],
    settings: RL1,
) -> Json:
    """Assemble AC-rate and objective sensitivity tables from per-scale ``evaluate()`` outputs."""
    results: Json = {}
    names = [p.name for p in settings.policies]
    for scale in settings.hints.sensitivity_scales:
        evaluation = evaluations_by_scale[float(scale)]
        groups = ranking(evaluation["summary"], "ac_rate", names)
        results[str(scale)] = {
            "ranking_ac_rate": [p for g in groups for p in g],
            "ranking_groups": groups,
            "evaluation": evaluation,
            "objective_lambdas": objective_sensitivity(evaluation, settings.objective_lambdas),
        }
    rankings = [v["ranking_groups"] for v in results.values()]
    summaries = [v["evaluation"]["summary"] for v in results.values()]
    return {
        "scales": results,
        "ranking_changed": any(r != rankings[0] for r in rankings[1:]),
        "strict_pair_reversal": has_strict_pair_reversal(summaries, names, "ac_rate"),
    }


def sensitivity(
    model: LearnerModel,
    profiles: list[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    registry: PolicyRegistry,
    *,
    dynamics: SimulatorDynamicsStrategy | None = None,
    dynamics_registry: DynamicsRegistry | None = None,
    initial_state: InitialStateStrategy | str = "history_terminal",
    initial_state_registry: InitialStateRegistry | None = None,
    include_problem_order: bool = False,
) -> Json:
    evaluations_by_scale = {
        float(scale): evaluate(
            model,
            profiles,
            difficulties,
            settings,
            registry,
            scale=scale,
            dynamics=dynamics,
            dynamics_registry=dynamics_registry,
            initial_state=initial_state,
            initial_state_registry=initial_state_registry,
            include_problem_order=include_problem_order,
        )
        for scale in settings.hints.sensitivity_scales
    }
    return build_sensitivity_report(evaluations_by_scale, settings)
