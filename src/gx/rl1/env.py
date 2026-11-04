"""Gymnasium simulator: one hidden learner attempts a sequence of problems."""

from collections.abc import Sequence
from typing import cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.special import expit

from gx.config import RL1
from gx.ports import Json
from gx.rl1.model import LearnerModel
from gx.rl1.types import Profile


class LearnerEnv(gym.Env[dict[str, int], int]):
    def __init__(
        self,
        model: LearnerModel,
        profile: Profile,
        difficulties: Sequence[float],
        settings: RL1,
        effect_scale: float = 1.0,
    ) -> None:
        self.metadata = {"render_modes": []}
        self.model, self.profile = model, profile
        self.difficulties = list(difficulties)
        self.settings, self.scale = settings, effect_scale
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
        self.done = False
        # Separate fixed random streams per problem/decision and per trial index provide
        # common random numbers across policies and sensitivity settings.
        self.poisson_uniforms = self.np_random.random(
            (self.settings.problems_per_episode, self.settings.max_decisions_per_problem)
        )
        self.success_uniforms = self.np_random.random(
            (self.settings.problems_per_episode, self.settings.max_meaningful_failures + 1)
        )
        self.problem_difficulties = self.np_random.choice(
            self.difficulties, size=self.settings.problems_per_episode, replace=True
        )
        return self.observation(), {}

    def step(self, action: int) -> tuple[dict[str, int], float, bool, bool, Json]:
        if self.done:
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
        count = int(poisson.ppf(self.poisson_uniforms[self.problem, self.decisions], rate))
        self.decisions += 1
        failures, solved = 0, False
        remaining = self.settings.max_meaningful_failures - self.failures
        # A successful AC submission is terminal but not an is_meaningful failure.
        for _ in range(min(count, remaining)):
            probability = expit(
                self.model.coefficients[0]
                + self.profile["ability"]
                + self.model.coefficients[1] * difficulty
                + self.model.coefficients[2] * np.log1p(self.failures)
                + hint_logit
            )
            if self.success_uniforms[self.problem, self.failures] < probability:
                solved = True
                break
            self.failures += 1
            failures += 1
        finished = solved or self.failures >= self.settings.max_meaningful_failures
        finished |= self.decisions >= self.settings.max_decisions_per_problem
        info = {
            "ac": int(solved),
            "new_meaningful_failures": failures,
            "hint_level": int(action),
            "problem_finished": bool(finished),
            "dropout": int(finished and not solved),
            "meaningful_to_ac": self.failures if solved else None,
        }
        if finished:
            self.problem += 1
            self.failures = self.decisions = 0
        self.done = self.problem >= self.settings.problems_per_episode
        # Reward is a diagnostic placeholder; this package does not optimize a policy.
        return self.observation(solved, failures), float(solved), self.done, False, info
