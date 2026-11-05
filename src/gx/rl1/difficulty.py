"""Train-only difficulty derivation strategies; no external I/O."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from gx.config import DifficultySpec
from gx.ports import Json


@dataclass(frozen=True)
class DifficultyResult:
    problems: pd.DataFrame
    metadata: Json


class DifficultyEstimator(Protocol):
    def estimate(self, events: pd.DataFrame, problems: pd.DataFrame) -> DifficultyResult: ...


class TrainFirstAttemptBeta:
    def __init__(self, alpha: float = 1, beta: float = 1) -> None:
        self.spec = DifficultySpec(alpha=alpha, beta=beta)

    def estimate(self, events: pd.DataFrame, problems: pd.DataFrame) -> DifficultyResult:
        if problems.problem_id.isna().any() or problems.problem_id.duplicated().any():
            raise ValueError("Problem identifiers must be nonnull and unique")
        # Select train before any ordering or aggregation. No held-out outcomes are used.
        train = events.loc[
            events.split == "train", ["user_id", "problem_id", "attempt_no", "verdict_group"]
        ].copy()
        if train.isna().any().any():
            raise ValueError("Null train identity/attempt/verdict")
        numbers = train.attempt_no.to_numpy(dtype=float)
        if not np.isfinite(numbers).all() or (numbers < 1).any() or (numbers % 1 != 0).any():
            raise ValueError("Train attempt_no must be a positive integer")
        keys = ["user_id", "problem_id"]
        first = train.loc[train.attempt_no == train.groupby(keys).attempt_no.transform("min")]
        # Ambiguous minima cannot silently depend on file or row ordering.
        if first.duplicated(keys).any():
            raise ValueError("Ambiguous first train attempt for user/problem pair")
        first = first.assign(fail_first=first.verdict_group != "AC")
        counts = first.groupby("problem_id").agg(
            n_pairs=("fail_first", "size"), n_fail_first=("fail_first", "sum")
        )
        result = problems.copy()
        pairs = result.problem_id.map(counts.n_pairs).fillna(0).astype("int64")
        failures = result.problem_id.map(counts.n_fail_first).fillna(0).astype("int64")
        alpha, beta = self.spec.alpha, self.spec.beta
        result["difficulty"] = (failures + alpha) / (pairs + alpha + beta)
        result["difficulty_imputed"] = pairs == 0
        result["difficulty_n_pairs"] = pairs
        result["difficulty_n_fail_first"] = failures
        return DifficultyResult(
            result,
            {
                "strategy": "train-first-attempt-beta",
                "formula": "(n_fail_first + alpha) / (n_pairs + alpha + beta)",
                "alpha": alpha,
                "beta": beta,
                "source_split": "train",
                "unit": "(user_id, problem_id)",
                "first_attempt": "minimum attempt_no; ambiguous minima rejected",
                "fail_first": "first verdict_group != AC",
                "scale": "0-1; higher is harder",
                "imputed_value": alpha / (alpha + beta),
                "imputed_problems": int(result.difficulty_imputed.sum()),
                "train_pairs": len(first),
            },
        )


DifficultyFactory = Callable[[DifficultySpec], DifficultyEstimator]


class DifficultyRegistry:
    def __init__(self) -> None:
        self.factories: dict[str, DifficultyFactory] = {}

    def register(self, name: str, factory: DifficultyFactory) -> None:
        if name in self.factories:
            raise ValueError(f"Difficulty estimator already registered: {name}")
        self.factories[name] = factory

    def create(self, spec: DifficultySpec) -> DifficultyEstimator:
        try:
            factory = self.factories[spec.name]
        except KeyError as error:
            raise ValueError(f"Unknown difficulty estimator: {spec.name}") from error
        return factory(spec)


def default_difficulty_registry() -> DifficultyRegistry:
    registry = DifficultyRegistry()
    registry.register(
        "train-first-attempt-beta", lambda spec: TrainFirstAttemptBeta(spec.alpha, spec.beta)
    )
    return registry
