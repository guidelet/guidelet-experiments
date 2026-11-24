"""Strategy + Registry for RL-1 Stage 4 training rewards (objective & PFA progress shaping)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from gx.registry import Registry
from gx.rl1.model import LearnerModel


@dataclass(frozen=True)
class TransitionContext:
    """Environment transition signals used by training reward strategies."""

    ac: int
    hint_level: int
    prev_cross_successes: int
    next_cross_successes: int
    done: bool


class RewardStrategy(Protocol):
    """Strategy computing per-step training reward without altering LearnerEnv evaluation."""

    @property
    def name(self) -> str: ...

    def validate_scenario(self, dynamics_name: str, model: LearnerModel) -> None: ...

    def compute(
        self,
        ctx: TransitionContext,
        *,
        objective_lambda: float,
        discount: float,
        gamma_pfa: float | None = None,
        shaping_kappa: float | None = None,
    ) -> float: ...


class ObjectiveRewardStrategy:
    """Per-step decomposition of evaluation objective: r = 1[AC] - lambda * hint_level."""

    @property
    def name(self) -> str:
        return "objective"

    def validate_scenario(self, dynamics_name: str, model: LearnerModel) -> None:
        del dynamics_name, model

    def compute(
        self,
        ctx: TransitionContext,
        *,
        objective_lambda: float,
        discount: float,
        gamma_pfa: float | None = None,
        shaping_kappa: float | None = None,
    ) -> float:
        del discount, gamma_pfa, shaping_kappa
        return float(ctx.ac) - float(objective_lambda) * float(ctx.hint_level)


class PfaProgressShapingRewardStrategy:
    """Potential-based shaping: r + kappa * (discount * Phi(s') - Phi(s)), Phi = gamma * log1p(s)."""

    @property
    def name(self) -> str:
        return "pfa-progress-shaping"

    def validate_scenario(self, dynamics_name: str, model: LearnerModel) -> None:
        if dynamics_name != "pfa":
            raise ValueError(
                "Reward strategy 'pfa-progress-shaping' requires dynamics 'pfa', "
                f"got {dynamics_name!r}"
            )
        if "gamma" not in model.feature_names:
            raise ValueError(
                "Reward strategy 'pfa-progress-shaping' requires a PFA model with 'gamma' coefficient"
            )

    def compute(
        self,
        ctx: TransitionContext,
        *,
        objective_lambda: float,
        discount: float,
        gamma_pfa: float | None = None,
        shaping_kappa: float | None = None,
    ) -> float:
        base = float(ctx.ac) - float(objective_lambda) * float(ctx.hint_level)
        if gamma_pfa is None:
            raise ValueError("Reward strategy 'pfa-progress-shaping' requires gamma_pfa")
        if shaping_kappa is None or not np.isfinite(shaping_kappa) or shaping_kappa < 0.0:
            raise ValueError(
                "Reward strategy 'pfa-progress-shaping' requires finite nonnegative shaping_kappa"
            )
        kappa = float(shaping_kappa)
        phi_prev = float(gamma_pfa) * float(np.log1p(ctx.prev_cross_successes))
        # Ng, Harada & Russell (1999): Phi(s_terminal) = 0 preserves optimal policy in episodic MDPs.
        phi_next = 0.0 if ctx.done else float(gamma_pfa) * float(np.log1p(ctx.next_cross_successes))
        return float(base + kappa * (float(discount) * phi_next - phi_prev))


class RewardRegistry(Registry[RewardStrategy]):
    """Registry mapping reward strategy names ('objective', 'pfa-progress-shaping') to strategies."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate reward strategy: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown reward strategy: {name}"),
        )

    def register_strategy(self, strategy: RewardStrategy) -> None:
        self.register(strategy.name, strategy)


def default_reward_registry() -> RewardRegistry:
    """Create the default RewardRegistry with 'objective' and 'pfa-progress-shaping'."""
    registry = RewardRegistry()
    registry.register_strategy(ObjectiveRewardStrategy())
    registry.register_strategy(PfaProgressShapingRewardStrategy())
    return registry
