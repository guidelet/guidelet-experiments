from itertools import combinations

import numpy as np

from gx.rl1.env import LearnerEnv
from gx.rl1.policies import Policy

POLICIES = ["NONE", "random", "heuristic", "WHAT"]


def evaluate(model, profiles, difficulties, settings, scale=1):
    rows = []
    for seed in settings.seeds:
        for name in POLICIES:
            solved_counts, drops, levels, meaningful_to_ac = [], [], [], []
            for index, profile in enumerate(profiles):
                env = LearnerEnv(model, profile, difficulties, settings, scale)
                observation, _ = env.reset(seed=seed * 100003 + index)
                policy = Policy(name, settings.heuristic_k, seed * 100019 + index)
                done = False
                while not done:
                    observation, _, done, _, info = env.step(policy.action(observation))
                    levels.append(info["hint_level"])
                    if info["problem_finished"]:
                        solved_counts.append(info["ac"])
                        drops.append(info["dropout"])
                        if info["ac"]:
                            meaningful_to_ac.append(info["meaningful_to_ac"])
            if not solved_counts:
                raise ValueError("No evaluation episodes")
            rows.append(
                {
                    "seed": seed,
                    "policy": name,
                    "ac_rate": float(np.mean(solved_counts)),
                    "dropout_rate": float(np.mean(drops)),
                    "mean_hint": float(np.mean(levels)),
                    "meaningful_to_ac": float(np.mean(meaningful_to_ac))
                    if meaningful_to_ac
                    else None,
                }
            )
    summary = {}
    for name in POLICIES:
        summary[name] = {}
        for metric in ["ac_rate", "dropout_rate", "mean_hint", "meaningful_to_ac"]:
            values = [r[metric] for r in rows if r["policy"] == name and r[metric] is not None]
            summary[name][metric] = {
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "n_seeds": len(values),
            }
    return {"per_seed": rows, "summary": summary}


def sensitivity(model, profiles, difficulties, settings):
    results = {}
    for scale in settings.hints.sensitivity_scales:
        evaluation = evaluate(model, profiles, difficulties, settings, scale)
        summary = evaluation["summary"]
        ranking = sorted(POLICIES, key=lambda p: (-summary[p]["ac_rate"]["mean"], p))
        groups = []
        for policy in ranking:
            value = summary[policy]["ac_rate"]["mean"]
            if groups and abs(value - summary[groups[-1][0]]["ac_rate"]["mean"]) < 1e-12:
                groups[-1].append(policy)
            else:
                groups.append([policy])
        results[str(scale)] = {
            "ranking_ac_rate": ranking,
            "ranking_groups": groups,
            "evaluation": evaluation,
        }
    rankings = [v["ranking_ac_rate"] for v in results.values()]
    strict_reversal = False
    for first, second in combinations(results.values(), 2):
        for left, right in combinations(POLICIES, 2):
            a, b = first["evaluation"]["summary"], second["evaluation"]["summary"]
            diff_a = a[left]["ac_rate"]["mean"] - a[right]["ac_rate"]["mean"]
            diff_b = b[left]["ac_rate"]["mean"] - b[right]["ac_rate"]["mean"]
            strict_reversal |= diff_a * diff_b < -1e-12
    return {
        "scales": results,
        "ranking_changed": any(r != rankings[0] for r in rankings[1:]),
        "strict_pair_reversal": bool(strict_reversal),
    }
