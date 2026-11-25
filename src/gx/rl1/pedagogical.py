"""Pedagogical action constraints (R5.13), deployable wrapper (pi_deploy), and diagnostic oracle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from gx.config import RL1
from gx.rl1.env import SimulatorDynamicsStrategy
from gx.rl1.feature_builder import OnlineFeatureContext
from gx.rl1.model import LearnerModel
from gx.rl1.types import Profile

N_ACTIONS = 5

ORACLE_GREEDY_DISCLOSURE = (
    "Oracle greedy a*(x) = argmax_a [p_AC(x,a) - lambda*a] chi dung de chan doan loi ich tuc thoi "
    "cua gia dinh simulator theo tung lan nop; KHONG phai can tren objective dai han va KHONG dang ky vao PolicyService."
)


@dataclass(frozen=True)
class PedagogicalGuardParams:
    """Pedagogical action constraints applied as an action mask to learned policies (R5.13)."""

    enabled: bool = True
    cap_by_meaningful_failures: bool = True
    high_ac_threshold: float = 0.85
    high_ac_max_hint: int = 1
    heuristic_k: int = 2

    def __post_init__(self) -> None:
        if not np.isfinite(self.high_ac_threshold) or not (0.0 <= self.high_ac_threshold <= 1.0):
            raise ValueError(f"high_ac_threshold must be in [0, 1], got {self.high_ac_threshold!r}")
        if not (0 <= self.high_ac_max_hint <= N_ACTIONS - 1):
            raise ValueError(
                f"high_ac_max_hint must be in [0, {N_ACTIONS - 1}], got {self.high_ac_max_hint!r}"
            )
        if self.heuristic_k < 1:
            raise ValueError(f"heuristic_k must be >= 1, got {self.heuristic_k!r}")


def eligible_action_mask(
    meaningful_failures: int,
    p_ac_no_hint: float,
    guard: PedagogicalGuardParams,
) -> tuple[bool, bool, bool, bool, bool]:
    """Return 5-element boolean eligibility mask for actions 0..4 (NONE is always eligible)."""
    if not guard.enabled:
        return (True, True, True, True, True)
    if meaningful_failures < 0 or not np.isfinite(p_ac_no_hint):
        return (True, False, False, False, False)
    max_level = N_ACTIONS - 1
    if guard.cap_by_meaningful_failures:
        max_level = min(max_level, int(meaningful_failures))
    if float(p_ac_no_hint) >= guard.high_ac_threshold:
        max_level = min(max_level, int(guard.high_ac_max_hint))
    max_level = max(0, max_level)
    return (
        True,
        1 <= max_level,
        2 <= max_level,
        3 <= max_level,
        4 <= max_level,
    )


def eligible_action_indices(mask: tuple[bool, bool, bool, bool, bool]) -> list[int]:
    return [idx for idx, allowed in enumerate(mask) if allowed]


def is_pedagogically_valid(
    action: int,
    meaningful_failures: int,
    p_ac_no_hint: float,
    guard: PedagogicalGuardParams,
) -> bool:
    if action < 0 or action >= N_ACTIONS:
        return False
    return eligible_action_mask(meaningful_failures, p_ac_no_hint, guard)[action]


@dataclass(frozen=True)
class DecisionTrace:
    """Structured decision record produced by pi_deploy (ready for simulator eval & PolicyService)."""

    proposed_action: int
    executed_action: int
    eligible_actions: tuple[int, ...]
    action_scores: tuple[float, ...] | None
    fallback_reason: str | None
    pedagogical_clamped: bool


class OnlineContextPolicy(Protocol):
    """Protocol for learned/parameterized policies operating on causal OnlineFeatureContext."""

    @property
    def name(self) -> str: ...

    def score_actions(
        self,
        ctx: OnlineFeatureContext,
        eligible_mask: tuple[bool, bool, bool, bool, bool],
    ) -> tuple[int, NDArray[np.float64] | None]: ...


def _masked_heuristic_action(
    meaningful_failures: int,
    mask: tuple[bool, bool, bool, bool, bool],
    heuristic_k: int,
) -> int:
    raw = min(N_ACTIONS - 1, max(0, int(meaningful_failures)) // heuristic_k)
    for level in range(raw, -1, -1):
        if mask[level]:
            return level
    return 0


class GuardedFixedContextPolicy:
    """Fixed baseline policy (NONE/random/heuristic/WHAT) adapted for pedagogical guard compliance."""

    def __init__(
        self,
        base_name: str,
        *,
        heuristic_k: int = 2,
        seed: int = 0,
    ) -> None:
        if base_name not in {"NONE", "random", "heuristic", "WHAT"}:
            raise ValueError(f"Unsupported fixed baseline for pedagogical guard: {base_name!r}")
        if heuristic_k < 1:
            raise ValueError(f"heuristic_k must be >= 1, got {heuristic_k!r}")
        self.base_name = base_name
        self.heuristic_k = int(heuristic_k)
        self._rng = np.random.default_rng(np.random.SeedSequence([int(seed), 915731]))
        self._name = f"{base_name}+guard"

    @property
    def name(self) -> str:
        return self._name

    def score_actions(
        self,
        ctx: OnlineFeatureContext,
        eligible_mask: tuple[bool, bool, bool, bool, bool],
    ) -> tuple[int, NDArray[np.float64] | None]:
        eligible = eligible_action_indices(eligible_mask)
        if self.base_name == "NONE":
            return 0, None
        if self.base_name == "heuristic":
            return _masked_heuristic_action(
                ctx.meaningful_failures, eligible_mask, self.heuristic_k
            ), None
        if self.base_name == "WHAT":
            return int(max(eligible)), None
        # random+guard: uniform over pedagogically eligible actions with deterministic SeedSequence RNG
        chosen = int(eligible[int(self._rng.integers(len(eligible)))])
        return chosen, None


def build_guarded_fixed_policy(
    base_name: str,
    guard: PedagogicalGuardParams,
    *,
    heuristic_k: int = 2,
    seed: int = 0,
) -> DeployablePolicyWrapper:
    """Build a deployable guarded fixed baseline (NONE+guard / random+guard / heuristic+guard / WHAT+guard)."""
    inner = GuardedFixedContextPolicy(base_name, heuristic_k=heuristic_k, seed=seed)
    return DeployablePolicyWrapper(inner, guard, apply_pedagogical_mask=True)


class DeployablePolicyWrapper:
    """pi_deploy = learned policy + pedagogical action mask + heuristic fallback on invalid context."""

    def __init__(
        self,
        inner: OnlineContextPolicy,
        guard: PedagogicalGuardParams | None = None,
        *,
        apply_pedagogical_mask: bool = True,
        max_abs_theta: float = 20.0,
        max_abs_difficulty: float = 20.0,
    ) -> None:
        self.inner = inner
        self.guard = guard or PedagogicalGuardParams()
        self.apply_pedagogical_mask = bool(apply_pedagogical_mask)
        self.max_abs_theta = float(max_abs_theta)
        self.max_abs_difficulty = float(max_abs_difficulty)

    @property
    def name(self) -> str:
        return self.inner.name

    def _validate_context_domain(self, ctx: OnlineFeatureContext | None) -> str | None:
        if ctx is None:
            return "missing_context"
        if not np.isfinite(ctx.ability.theta_hat) or not np.isfinite(ctx.ability.laplace_sd):
            return "non_finite_ability"
        if not np.isfinite(ctx.difficulty_std) or not np.isfinite(ctx.p_ac_no_hint):
            return "non_finite_context"
        if abs(ctx.ability.theta_hat) > self.max_abs_theta:
            return "ability_out_of_domain"
        if abs(ctx.difficulty_std) > self.max_abs_difficulty:
            return "difficulty_out_of_domain"
        if not (0.0 <= ctx.p_ac_no_hint <= 1.0):
            return "p_ac_out_of_domain"
        return None

    def decide(
        self,
        ctx: OnlineFeatureContext | None,
        *,
        fallback_meaningful_failures: int = 0,
    ) -> DecisionTrace:
        """Select action with pedagogical constraints and safe heuristic fallback."""
        domain_err = self._validate_context_domain(ctx)
        if domain_err is not None or ctx is None:
            eff_failures = (
                ctx.meaningful_failures if ctx is not None else max(0, fallback_meaningful_failures)
            )
            eff_p_ac = (
                ctx.p_ac_no_hint
                if (
                    ctx is not None
                    and np.isfinite(ctx.p_ac_no_hint)
                    and 0.0 <= ctx.p_ac_no_hint <= 1.0
                )
                else 0.5
            )
            mask = (
                eligible_action_mask(eff_failures, eff_p_ac, self.guard)
                if self.apply_pedagogical_mask
                else (True, True, True, True, True)
            )
            action = _masked_heuristic_action(eff_failures, mask, self.guard.heuristic_k)
            return DecisionTrace(
                proposed_action=action,
                executed_action=action,
                eligible_actions=tuple(eligible_action_indices(mask)),
                action_scores=None,
                fallback_reason=domain_err or "missing_context",
                pedagogical_clamped=False,
            )

        mask = (
            eligible_action_mask(ctx.meaningful_failures, ctx.p_ac_no_hint, self.guard)
            if self.apply_pedagogical_mask
            else (True, True, True, True, True)
        )
        eligible = tuple(eligible_action_indices(mask))
        try:
            proposed, raw_scores = self.inner.score_actions(ctx, mask)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            action = _masked_heuristic_action(ctx.meaningful_failures, mask, self.guard.heuristic_k)
            return DecisionTrace(
                proposed_action=action,
                executed_action=action,
                eligible_actions=eligible,
                action_scores=None,
                fallback_reason=f"policy_error:{type(exc).__name__}",
                pedagogical_clamped=False,
            )

        scores_tuple: tuple[float, ...] | None = None
        if raw_scores is not None:
            if raw_scores.shape != (N_ACTIONS,) or not np.all(np.isfinite(raw_scores)):
                action = _masked_heuristic_action(
                    ctx.meaningful_failures, mask, self.guard.heuristic_k
                )
                return DecisionTrace(
                    proposed_action=action,
                    executed_action=action,
                    eligible_actions=eligible,
                    action_scores=None,
                    fallback_reason="non_finite_action_scores",
                    pedagogical_clamped=False,
                )
            scores_tuple = tuple(float(v) for v in raw_scores)

        if not (0 <= proposed < N_ACTIONS) or not mask[proposed]:
            if scores_tuple is not None:
                best_elig = max(eligible, key=lambda a: (scores_tuple[a], -a))
                return DecisionTrace(
                    proposed_action=int(proposed),
                    executed_action=int(best_elig),
                    eligible_actions=eligible,
                    action_scores=scores_tuple,
                    fallback_reason=None,
                    pedagogical_clamped=True,
                )
            action = _masked_heuristic_action(ctx.meaningful_failures, mask, self.guard.heuristic_k)
            return DecisionTrace(
                proposed_action=int(proposed),
                executed_action=action,
                eligible_actions=eligible,
                action_scores=None,
                fallback_reason="action_blocked_by_guard",
                pedagogical_clamped=True,
            )

        return DecisionTrace(
            proposed_action=int(proposed),
            executed_action=int(proposed),
            eligible_actions=eligible,
            action_scores=scores_tuple,
            fallback_reason=None,
            pedagogical_clamped=False,
        )


class DiagnosticGreedyOraclePolicy:
    """Diagnostic-only greedy oracle: argmax_a [p_AC(x, a) - lambda * a] using simulator p_AC.

    NOT for deployment and NEVER registered in PolicyService. Checks immediate single-submission
    gain under simulator assumptions, not the long-horizon multi-problem objective upper bound.
    """

    def __init__(
        self,
        model: LearnerModel,
        dynamics: SimulatorDynamicsStrategy,
        settings: RL1,
        scale: float,
        *,
        guard: PedagogicalGuardParams | None = None,
        apply_pedagogical_mask: bool = False,
    ) -> None:
        self.model = model
        self.dynamics = dynamics
        self.settings = settings
        self.scale = float(scale)
        self.guard = guard or PedagogicalGuardParams(enabled=False)
        self.apply_pedagogical_mask = bool(apply_pedagogical_mask)

    @property
    def name(self) -> str:
        return "oracle-greedy-diagnostic"

    def choose_action(
        self,
        profile: Profile,
        *,
        difficulty_std: float,
        cross_successes: int,
        cross_failures: int,
        within_failures: int,
    ) -> tuple[int, NDArray[np.float64]]:
        scores = np.empty(N_ACTIONS, dtype=np.float64)
        p_ac_0 = 0.0
        for action in range(N_ACTIONS):
            hint_logit = self.scale * float(self.settings.hints.ac_logit[action])
            logit = self.dynamics.step_logit(
                self.model,
                profile,
                difficulty_std,
                cross_successes,
                cross_failures,
                within_failures,
                hint_logit,
            )
            p_ac = float(expit(logit))
            if action == 0:
                p_ac_0 = p_ac
            scores[action] = p_ac - float(self.settings.objective_lambda) * float(action)
        mask = (
            eligible_action_mask(within_failures, p_ac_0, self.guard)
            if self.apply_pedagogical_mask
            else (True, True, True, True, True)
        )
        eligible = eligible_action_indices(mask)
        best = max(eligible, key=lambda a: (float(scores[a]), -a))
        return int(best), scores
