from collections.abc import Mapping

import pytest

from gx.config import PolicySpec
from gx.rl1.evaluation import objective_sensitivity
from gx.rl1.policies import PolicyRegistry


class CustomPolicy:
    def action(self, observation: Mapping[str, int]) -> int:
        return 2


def test_register_new_yaml_strategy_without_editing_builtins():
    registry = PolicyRegistry()
    registry.register("custom", lambda spec, seed: CustomPolicy())
    spec = PolicySpec.model_validate({"name": "custom"})
    assert registry.create(spec).action({}) == 2
    with pytest.raises(ValueError, match="already registered"):
        registry.register("custom", lambda spec, seed: CustomPolicy())


def test_objective_lambda_ranking_and_sd_uses_paired_seeds():
    evaluation = {
        "summary": {"NONE": {}, "WHAT": {}},
        "per_seed": [
            {"policy": "NONE", "seed": seed, "ac_rate": 0.8, "mean_hint": 0} for seed in [1, 2, 3]
        ]
        + [{"policy": "WHAT", "seed": seed, "ac_rate": 0.95, "mean_hint": 4} for seed in [1, 2, 3]],
    }
    results = objective_sensitivity(evaluation, [0, 0.05, 0.1, 0.2])
    assert results["0.0"]["ranking_groups"] == [["WHAT"], ["NONE"]]
    assert results["0.1"]["ranking_groups"] == [["NONE"], ["WHAT"]]
    assert results["0.1"]["summary"]["WHAT"]["objective"]["mean"] == pytest.approx(0.55)
    assert results["0.1"]["summary"]["WHAT"]["objective"]["std"] == 0
