"""Independent Strategy classes; registry and package entry points are extension hooks."""

from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import Protocol, cast

import numpy as np

from gx.config import PolicySpec
from gx.registry import Registry


class Policy(Protocol):
    def action(self, observation: Mapping[str, int]) -> int: ...


class NonePolicy:
    def action(self, observation: Mapping[str, int]) -> int:
        return 0


class WhatPolicy:
    def action(self, observation: Mapping[str, int]) -> int:
        return 4


class RandomPolicy:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def action(self, observation: Mapping[str, int]) -> int:
        return int(self.rng.integers(5))


class HeuristicPolicy:
    def __init__(self, k: int = 2) -> None:
        if k < 1:
            raise ValueError("heuristic k must be positive")
        self.k = k

    def action(self, observation: Mapping[str, int]) -> int:
        return min(4, observation["meaningful_failures"] // self.k)


PolicyFactory = Callable[[PolicySpec, int], Policy]


class PolicyRegistry(Registry[PolicyFactory]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Policy already registered: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown registered policy: {name}"),
        )

    @property
    def factories(self) -> dict[str, PolicyFactory]:
        return self.entries

    def create(self, spec: PolicySpec, seed: int = 0) -> Policy:
        return self.get(spec.name)(spec, seed)


def default_registry(heuristic_k: int = 2) -> PolicyRegistry:
    registry = PolicyRegistry()
    registry.register("NONE", lambda spec, seed: NonePolicy())
    registry.register("WHAT", lambda spec, seed: WhatPolicy())
    registry.register("random", lambda spec, seed: RandomPolicy(seed))

    def heuristic(spec: PolicySpec, seed: int) -> Policy:
        value = spec.parameters.get("k", heuristic_k)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("heuristic k must be a positive integer")
        if set(spec.parameters) - {"k"}:
            raise ValueError("Unknown heuristic parameter")
        return HeuristicPolicy(value)

    registry.register("heuristic", heuristic)
    for entry in entry_points(group="gx.rl1.policies"):
        registry.register(entry.name, cast(PolicyFactory, entry.load()))
    return registry
