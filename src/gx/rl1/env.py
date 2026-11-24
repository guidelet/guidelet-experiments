"""Gymnasium simulator: one hidden learner attempts a sequence of problems."""

from collections.abc import Sequence
from typing import Protocol, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.special import expit

from gx.config import RL1
from gx.ports import Json
from gx.registry import Registry
from gx.rl1.crn import (
    EpisodeRandomStream,
    LegacyEpisodeRandomStream,
    RandomStreamRegistry,
    RandomStreamStrategy,
    default_random_stream_registry,
)
from gx.rl1.initial_state import (
    HistoryTerminalInitialState,
    InitialStateRegistry,
    InitialStateStrategy,
    ZeroInitialState,
    default_initial_state_registry,
)
from gx.rl1.model import LOGISTIC_FEATURE_NAMES, PFA_FEATURE_NAMES, LearnerModel
from gx.rl1.types import Profile

__all__ = [
    "DynamicsRegistry",
    "HistoryTerminalInitialState",
    "InitialStateRegistry",
    "InitialStateStrategy",
    "LearnerEnv",
    "LogisticStaticDynamics",
    "PfaDynamics",
    "SimulatorDynamicsStrategy",
    "ZeroInitialState",
    "default_dynamics_registry",
    "default_initial_state_registry",
]


class SimulatorDynamicsStrategy(Protocol):
    """Strategy interface for per-attempt AC probability and inter-problem state transitions."""

    @property
    def name(self) -> str: ...

    def validate_model(self, model: LearnerModel) -> None: ...

    def step_logit(
        self,
        model: LearnerModel,
        profile: Profile,
        std_difficulty: float,
        cross_successes: int,
        cross_failures: int,
        within_failures: int,
        hint_logit: float,
    ) -> float: ...

    def advance_problem(
        self,
        cross_successes: int,
        cross_failures: int,
        solved: bool,
        problem_failures: int,
    ) -> tuple[int, int]: ...


class LogisticStaticDynamics:
    """Baseline static logistic simulator (within-problem failures only, resets every problem)."""

    @property
    def name(self) -> str:
        return "logistic-static"

    def validate_model(self, model: LearnerModel) -> None:
        if len(model.coefficients) != len(LOGISTIC_FEATURE_NAMES) or list(
            model.feature_names
        ) != list(LOGISTIC_FEATURE_NAMES):
            raise ValueError(
                "Dynamics 'logistic-static' requires logistic model coefficients "
                f"{list(LOGISTIC_FEATURE_NAMES)}, got {model.feature_names}"
            )

    def step_logit(
        self,
        model: LearnerModel,
        profile: Profile,
        std_difficulty: float,
        cross_successes: int,
        cross_failures: int,
        within_failures: int,
        hint_logit: float,
    ) -> float:
        return float(
            model.coefficients[0]
            + profile["ability"]
            + model.coefficients[1] * std_difficulty
            + model.coefficients[2] * np.log1p(within_failures)
            + hint_logit
        )

    def advance_problem(
        self,
        cross_successes: int,
        cross_failures: int,
        solved: bool,
        problem_failures: int,
    ) -> tuple[int, int]:
        return cross_successes, cross_failures


class PfaDynamics:
    """Extended PFA dynamics carrying cross-problem (s, f_cross) and within-problem f_within."""

    @property
    def name(self) -> str:
        return "pfa"

    def validate_model(self, model: LearnerModel) -> None:
        if len(model.coefficients) != len(PFA_FEATURE_NAMES) or list(model.feature_names) != list(
            PFA_FEATURE_NAMES
        ):
            raise ValueError(
                "Dynamics 'pfa' requires PFA model coefficients "
                f"{list(PFA_FEATURE_NAMES)}, got {model.feature_names}"
            )

    def step_logit(
        self,
        model: LearnerModel,
        profile: Profile,
        std_difficulty: float,
        cross_successes: int,
        cross_failures: int,
        within_failures: int,
        hint_logit: float,
    ) -> float:
        b0, b_d, gamma, rho, b_w = model.coefficients
        return float(
            b0
            + profile["ability"]
            + b_d * std_difficulty
            + gamma * np.log1p(cross_successes)
            + rho * np.log1p(cross_failures)
            + b_w * np.log1p(within_failures)
            + hint_logit
        )

    def advance_problem(
        self,
        cross_successes: int,
        cross_failures: int,
        solved: bool,
        problem_failures: int,
    ) -> tuple[int, int]:
        return cross_successes + int(solved), cross_failures + int(problem_failures)


class DynamicsRegistry(Registry[SimulatorDynamicsStrategy]):
    """Registry mapping simulator dynamics names ('logistic-static', 'pfa') to strategies."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate simulator dynamics: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown simulator dynamics: {name}"),
        )

    def register_strategy(self, strategy: SimulatorDynamicsStrategy) -> None:
        self.register(strategy.name, strategy)


def default_dynamics_registry() -> DynamicsRegistry:
    """Create the default DynamicsRegistry with 'logistic-static' and 'pfa'."""
    registry = DynamicsRegistry()
    registry.register_strategy(LogisticStaticDynamics())
    registry.register_strategy(PfaDynamics())
    return registry


class LearnerEnv(gym.Env[dict[str, int], int]):
    def __init__(
        self,
        model: LearnerModel,
        profile: Profile,
        difficulties: Sequence[float],
        settings: RL1,
        effect_scale: float = 1.0,
        *,
        dynamics: SimulatorDynamicsStrategy | None = None,
        dynamics_registry: DynamicsRegistry | None = None,
        initial_state: InitialStateStrategy | str = "history_terminal",
        initial_state_registry: InitialStateRegistry | None = None,
        rng_mode: str | RandomStreamStrategy = "legacy",
        scenario_label: str = "default",
        random_stream_registry: RandomStreamRegistry | None = None,
    ) -> None:
        self.metadata = {"render_modes": []}
        self.model, self.profile = model, profile
        self.difficulties = list(difficulties)
        self.settings, self.scale = settings, effect_scale
        self.scenario_label = str(scenario_label)
        active_registry = (
            dynamics_registry if dynamics_registry is not None else default_dynamics_registry()
        )
        self.dynamics = (
            dynamics if dynamics is not None else active_registry.get(settings.simulator.name)
        )
        self.dynamics.validate_model(model)
        active_init_registry = (
            initial_state_registry
            if initial_state_registry is not None
            else default_initial_state_registry()
        )
        self.initial_state_strategy = (
            active_init_registry.get(initial_state)
            if isinstance(initial_state, str)
            else initial_state
        )
        self.initial_state_strategy.validate_dynamics_name(self.dynamics.name)
        active_stream_registry = (
            random_stream_registry
            if random_stream_registry is not None
            else default_random_stream_registry()
        )
        self.random_stream_strategy: RandomStreamStrategy = (
            active_stream_registry.get(rng_mode) if isinstance(rng_mode, str) else rng_mode
        )
        self._random_stream: EpisodeRandomStream | None = None
        self.action_space = cast(gym.Space[int], spaces.Discrete(5))
        self.observation_space = cast(
            gym.Space[dict[str, int]],
            spaces.Dict(
                {
                    "problem_index": spaces.Discrete(settings.problems_per_episode + 1),
                    "meaningful_failures": spaces.Discrete(settings.max_meaningful_failures + 1),
                    "last_ac": spaces.Discrete(2),
                    "last_meaningful_failures": spaces.Discrete(
                        settings.max_meaningful_failures + 1
                    ),
                }
            ),
        )
        self.cross_successes, self.cross_failures = self.initial_state_strategy.env_initial_counts(
            self.profile
        )
        self.done = True

    def observation(self, last_ac: bool = False, last_failures: int = 0) -> dict[str, int]:
        return {
            "problem_index": self.problem,
            "meaningful_failures": self.failures,
            "last_ac": int(last_ac),
            "last_meaningful_failures": int(last_failures),
        }

    def reset(
        self, *, seed: int | None = None, options: Json | None = None
    ) -> tuple[dict[str, int], Json]:
        super().reset(seed=seed)
        self.action_space.seed(seed)
        self.problem = self.failures = self.decisions = 0
        self.cross_successes, self.cross_failures = self.initial_state_strategy.env_initial_counts(
            self.profile
        )
        self.done = False
        stream = self.random_stream_strategy.create_episode_stream(
            np_random=self.np_random,
            replicate_seed=seed,
            scenario_label=self.scenario_label,
            persona_id=str(self.profile["user_id"]),
            difficulties=self.difficulties,
            problems_per_episode=self.settings.problems_per_episode,
            max_decisions_per_problem=self.settings.max_decisions_per_problem,
            max_meaningful_failures=self.settings.max_meaningful_failures,
        )
        self._random_stream = stream
        self.problem_difficulties = stream.problem_difficulties
        if isinstance(stream, LegacyEpisodeRandomStream):
            self.poisson_uniforms = stream.poisson_uniforms
            self.success_uniforms = stream.success_uniforms
        return self.observation(), {}

    def _run_submissions(
        self, count: int, difficulty: float, hint_logit: float
    ) -> tuple[int, bool]:
        if self._random_stream is None:
            raise RuntimeError("Call reset before running submissions")
        failures, solved = 0, False
        remaining = self.settings.max_meaningful_failures - self.failures
        # A successful AC submission is terminal but not an is_meaningful failure.
        for _ in range(min(count, remaining)):
            logit = self.dynamics.step_logit(
                self.model,
                self.profile,
                difficulty,
                self.cross_successes,
                self.cross_failures,
                self.failures,
                hint_logit,
            )
            if self._random_stream.success_uniform(self.problem, self.failures) < expit(logit):
                solved = True
                break
            self.failures += 1
            failures += 1
        return failures, solved

    def step(self, action: int) -> tuple[dict[str, int], float, bool, bool, Json]:
        if self.done or self._random_stream is None:
            raise RuntimeError("Call reset before step or after episode termination")
        if not self.action_space.contains(action):
            raise ValueError("Action must be an integer in [0,4]")
        from scipy.stats import poisson

        difficulty = float(self.problem_difficulties[self.problem]) - self.model.difficulty_mean
        difficulty /= self.model.difficulty_sd
        hint_logit = self.scale * self.settings.hints.ac_logit[int(action)]
        multiplier = 1 + self.scale * (self.settings.hints.meaningful_rate[int(action)] - 1)
        rate = (
            np.exp(
                self.model.poisson_coefficients[0] + self.model.poisson_coefficients[1] * difficulty
            )
            * self.profile["effort"]
            * multiplier
        )
        count = int(poisson.ppf(self._random_stream.poisson_uniform(self.problem, self.decisions), rate))
        self.decisions += 1
        failures, solved = self._run_submissions(count, difficulty, hint_logit)
        finished = solved or self.failures >= self.settings.max_meaningful_failures
        finished |= self.decisions >= self.settings.max_decisions_per_problem
        info: Json = {
            "ac": int(solved),
            "new_meaningful_failures": failures,
            "hint_level": int(action),
            "problem_finished": bool(finished),
            "dropout": int(finished and not solved),
            "meaningful_to_ac": self.failures if solved else None,
        }
        if finished:
            self.cross_successes, self.cross_failures = self.dynamics.advance_problem(
                self.cross_successes, self.cross_failures, solved, self.failures
            )
            self.problem += 1
            self.failures = self.decisions = 0
        self.done = self.problem >= self.settings.problems_per_episode
        # Reward is a diagnostic placeholder; this package does not optimize a policy.
        return self.observation(solved, failures), float(solved), self.done, False, info
