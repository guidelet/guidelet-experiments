from collections.abc import Sequence
from itertools import combinations

import numpy as np

from gx.config import RL1
from gx.ports import Json
from gx.rl1.env import LearnerEnv
from gx.rl1.model import LearnerModel
from gx.rl1.policies import PolicyRegistry, default_registry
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


def evaluate(
    model: LearnerModel,
    profiles: list[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    scale: float = 1,
    registry: PolicyRegistry | None = None,
) -> Json:
    registry = registry or default_registry(settings.heuristic_k)
    rows: list[Json] = []
    names = [p.name for p in settings.policies]
    for seed in settings.seeds:
        for spec in settings.policies:
            solved_counts: list[int] = []
            drops: list[int] = []
            levels: list[int] = []
            meaningful_to_ac: list[int] = []
            for index, profile in enumerate(profiles):
                env = LearnerEnv(model, profile, difficulties, settings, scale)
                observation, _ = env.reset(seed=seed * 100003 + index)
                policy = registry.create(spec, seed * 100019 + index)
                done = False
                while not done:
                    observation, _, done, _, info = env.step(policy.action(observation))
                    levels.append(int(info["hint_level"]))
                    if info["problem_finished"]:
                        solved_counts.append(int(info["ac"]))
                        drops.append(int(info["dropout"]))
                        if info["ac"]:
                            meaningful_to_ac.append(int(info["meaningful_to_ac"]))
            if not solved_counts:
                raise ValueError("No evaluation episodes")
            ac_rate, mean_hint = float(np.mean(solved_counts)), float(np.mean(levels))
            rows.append(
                {
                    "seed": seed,
                    "policy": spec.name,
                    "ac_rate": ac_rate,
                    "dropout_rate": float(np.mean(drops)),
                    "mean_hint": mean_hint,
                    "meaningful_to_ac": float(np.mean(meaningful_to_ac))
                    if meaningful_to_ac
                    else None,
                    "objective": ac_rate - settings.objective_lambda * mean_hint,
                }
            )
    return {
        "per_seed": rows,
        "summary": summarize(
            rows, names, ["ac_rate", "dropout_rate", "mean_hint", "meaningful_to_ac", "objective"]
        ),
        "objective_lambda": settings.objective_lambda,
    }


def sensitivity(
    model: LearnerModel, profiles: list[Profile], difficulties: Sequence[float], settings: RL1
) -> Json:
    results: Json = {}
    names = [p.name for p in settings.policies]
    for scale in settings.hints.sensitivity_scales:
        evaluation = evaluate(model, profiles, difficulties, settings, scale)
        groups = ranking(evaluation["summary"], "ac_rate", names)
        results[str(scale)] = {
            "ranking_ac_rate": [p for g in groups for p in g],
            "ranking_groups": groups,
            "evaluation": evaluation,
            "objective_lambdas": objective_sensitivity(evaluation, settings.objective_lambdas),
        }
    rankings = [v["ranking_groups"] for v in results.values()]
    reversal = False
    for first, second in combinations(results.values(), 2):
        for left, right in combinations(names, 2):
            a, b = first["evaluation"]["summary"], second["evaluation"]["summary"]
            da = float(a[left]["ac_rate"]["mean"]) - float(a[right]["ac_rate"]["mean"])
            db = float(b[left]["ac_rate"]["mean"]) - float(b[right]["ac_rate"]["mean"])
            reversal |= da * db < -1e-12
    return {
        "scales": results,
        "ranking_changed": any(r != rankings[0] for r in rankings[1:]),
        "strict_pair_reversal": bool(reversal),
    }
