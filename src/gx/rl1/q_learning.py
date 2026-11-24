"""Tabular Q-learning trainer and greedy Policy implementation for RL-1 Stage 4 (G1)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gx.config import RL1
from gx.ports import Json
from gx.rl1.env import DynamicsRegistry, LearnerEnv, SimulatorDynamicsStrategy
from gx.rl1.initial_state import InitialStateRegistry, InitialStateStrategy
from gx.rl1.model import LearnerModel
from gx.rl1.policies import Policy, PolicyRegistry
from gx.rl1.replay import (
    ReplayBuffer,
    ReplayRegistry,
    ReplayStrategy,
    StateKey,
    Transition,
    default_replay_registry,
)
from gx.rl1.rewards import (
    RewardRegistry,
    RewardStrategy,
    TransitionContext,
    default_reward_registry,
)
from gx.rl1.types import Profile

N_ACTIONS = 5
TRAIN_ENV_SEED_OFFSET = 7_000_000


def train_env_seed(seed: int, pass_idx: int, slot: int) -> int:
    """Return training episode env.reset seed offset from evaluation's seed * 100003 + index."""
    return seed * 100003 + pass_idx * 10007 + slot + TRAIN_ENV_SEED_OFFSET


def observation_to_state(observation: Mapping[str, int]) -> StateKey:
    """Extract canonical tabular state from existing LearnerEnv observation (no extra features)."""
    return (
        int(observation["meaningful_failures"]),
        int(observation["last_ac"]),
        int(observation["last_meaningful_failures"]),
        int(observation["problem_index"]),
    )


class StateIndexer:
    """Bijective flat indexer over LearnerEnv's 4-tuple discrete observation space."""

    def __init__(self, max_meaningful_failures: int, problems_per_episode: int) -> None:
        self.f_dim = max_meaningful_failures + 1
        self.p_dim = problems_per_episode + 1
        self.n_states = self.f_dim * 2 * self.f_dim * self.p_dim

    def index(self, state: StateKey) -> int:
        mf, last_ac, last_mf, prob_idx = state
        return ((mf * 2 + last_ac) * self.f_dim + last_mf) * self.p_dim + prob_idx


class GreedyQTablePolicy:
    """Deterministic greedy policy over a trained tabular Q-table."""

    def __init__(
        self,
        q_table: NDArray[np.float64],
        *,
        max_meaningful_failures: int,
        problems_per_episode: int,
    ) -> None:
        self._indexer = StateIndexer(max_meaningful_failures, problems_per_episode)
        if q_table.shape != (self._indexer.n_states, N_ACTIONS):
            raise ValueError(
                f"Q-table shape {q_table.shape} does not match expected "
                f"({self._indexer.n_states}, {N_ACTIONS})"
            )
        self._q_table = np.array(q_table, dtype=np.float64, copy=True)

    @property
    def q_table(self) -> NDArray[np.float64]:
        return self._q_table

    def action(self, observation: Mapping[str, int]) -> int:
        state_idx = self._indexer.index(observation_to_state(observation))
        return int(np.argmax(self._q_table[state_idx]))


def register_greedy_q_policy(
    registry: PolicyRegistry,
    name: str,
    policy: GreedyQTablePolicy,
) -> None:
    """Register a trained GreedyQTablePolicy in a PolicyRegistry for standard evaluation."""
    registry.register(name, lambda _spec, _seed: policy)


def clone_policy_registry(base: PolicyRegistry) -> PolicyRegistry:
    """Return a shallow copy of a PolicyRegistry so trained policies stay scoped."""
    cloned = PolicyRegistry()
    for name, factory in base.factories.items():
        cloned.register(name, factory)
    return cloned


@dataclass(frozen=True)
class TabularQConfig:
    """Hyperparameters for a single TabularQLearner training run."""

    alpha: float = 0.1
    discount: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.5
    n_train_passes: int = 1
    seed: int = 11
    reward_name: str = "objective"
    shaping_kappa: float | None = None
    replay_name: str = "none"
    replay_capacity: int | None = None
    replay_batch_size: int | None = None
    replay_warmup_steps: int | None = None


@dataclass(frozen=True)
class TrainedQResult:
    """Output of TabularQLearner.train: Q-table, greedy policy, and per-pass learning curve."""

    q_table: NDArray[np.float64]
    policy: GreedyQTablePolicy
    learning_curve: list[Json]
    total_steps: int
    total_updates: int
    train_seconds: float


def _model_gamma(model: LearnerModel) -> float | None:
    if "gamma" not in model.feature_names:
        return None
    idx = model.feature_names.index("gamma")
    return float(model.coefficients[idx])


def _evaluate_greedy_on_profiles(
    model: LearnerModel,
    profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    scale: float,
    policy: Policy,
    seed: int,
    *,
    dynamics: SimulatorDynamicsStrategy,
    initial_state: InitialStateStrategy,
) -> tuple[float, float, float]:
    solved_counts: list[int] = []
    levels: list[int] = []
    for index, profile in enumerate(profiles):
        env = LearnerEnv(
            model,
            profile,
            difficulties,
            settings,
            scale,
            dynamics=dynamics,
            initial_state=initial_state,
        )
        obs, _ = env.reset(seed=seed * 100003 + index)
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy.action(obs))
            levels.append(int(info["hint_level"]))
            if info["problem_finished"]:
                solved_counts.append(int(info["ac"]))
    ac_rate = float(np.mean(solved_counts))
    mean_hint = float(np.mean(levels))
    return ac_rate, mean_hint, float(ac_rate - settings.objective_lambda * mean_hint)


class TabularQLearner:
    """Tabular Q-learning trainer using pluggable RewardStrategy and ReplayStrategy."""

    def __init__(
        self,
        config: TabularQConfig,
        *,
        reward_registry: RewardRegistry | None = None,
        replay_registry: ReplayRegistry | None = None,
        dynamics_registry: DynamicsRegistry | None = None,
        initial_state_registry: InitialStateRegistry | None = None,
    ) -> None:
        self.config = config
        self.reward_registry = reward_registry or default_reward_registry()
        self.replay_registry = replay_registry or default_replay_registry()
        self.dynamics_registry = dynamics_registry
        self.initial_state_registry = initial_state_registry

    def _resolve_strategies(
        self,
        model: LearnerModel,
        dynamics: SimulatorDynamicsStrategy,
    ) -> tuple[RewardStrategy, ReplayStrategy]:
        reward_strategy = self.reward_registry.get(self.config.reward_name)
        reward_strategy.validate_scenario(dynamics.name, model)
        replay_strategy = self.replay_registry.get(self.config.replay_name)
        replay_strategy.validate_params(
            capacity=self.config.replay_capacity,
            batch_size=self.config.replay_batch_size,
            warmup_steps=self.config.replay_warmup_steps,
        )
        return reward_strategy, replay_strategy

    def _epsilon_for_episode(self, episode_idx: int, total_episodes: int) -> float:
        decay_episodes = max(1, round(self.config.epsilon_decay_fraction * total_episodes))
        frac = min(1.0, float(episode_idx) / float(decay_episodes))
        return float(
            self.config.epsilon_start
            + frac * (self.config.epsilon_end - self.config.epsilon_start)
        )

    def _run_training_pass(
        self,
        *,
        pass_idx: int,
        episode_counter: int,
        total_episodes: int,
        model: LearnerModel,
        train_profiles: Sequence[Profile],
        difficulties: Sequence[float],
        settings: RL1,
        scale: float,
        dynamics: SimulatorDynamicsStrategy,
        initial_state: InitialStateStrategy,
        reward_strategy: RewardStrategy,
        replay_buf: ReplayBuffer,
        indexer: StateIndexer,
        q_table: NDArray[np.float64],
        gamma_pfa: float | None,
        order_rng: np.random.Generator,
        explore_rng: np.random.Generator,
        eval_val_curve: bool,
    ) -> tuple[Json, int, int, int]:
        pass_start = time.perf_counter()
        alpha = float(self.config.alpha)
        discount = float(self.config.discount)
        obj_lambda = float(settings.objective_lambda)
        order = order_rng.permutation(len(train_profiles))
        pass_solved: list[int] = []
        pass_levels: list[int] = []
        pass_steps = 0
        pass_updates = 0
        last_eps = self.config.epsilon_start

        for slot, prof_idx_raw in enumerate(order):
            eps = self._epsilon_for_episode(episode_counter, total_episodes)
            last_eps = eps
            episode_counter += 1
            env = LearnerEnv(
                model,
                train_profiles[int(prof_idx_raw)],
                difficulties,
                settings,
                scale,
                dynamics=dynamics,
                dynamics_registry=self.dynamics_registry,
                initial_state=initial_state,
                initial_state_registry=self.initial_state_registry,
            )
            obs, _ = env.reset(seed=train_env_seed(self.config.seed, pass_idx, slot))
            state = observation_to_state(obs)
            done = False
            while not done:
                s_idx = indexer.index(state)
                if float(explore_rng.random()) < eps:
                    action = int(explore_rng.integers(N_ACTIONS))
                else:
                    action = int(np.argmax(q_table[s_idx]))
                prev_s = env.cross_successes
                next_obs, _, done, _, info = env.step(action)
                next_state = observation_to_state(next_obs)
                reward = reward_strategy.compute(
                    TransitionContext(
                        ac=int(info["ac"]),
                        hint_level=int(info["hint_level"]),
                        prev_cross_successes=prev_s,
                        next_cross_successes=env.cross_successes,
                        done=bool(done),
                    ),
                    objective_lambda=obj_lambda,
                    discount=discount,
                    gamma_pfa=gamma_pfa,
                    shaping_kappa=self.config.shaping_kappa,
                )
                batch = replay_buf.push_and_sample(
                    Transition(state, action, reward, next_state, bool(done))
                )
                for tr in batch:
                    tr_s = indexer.index(tr.state)
                    target = (
                        tr.reward
                        if tr.done
                        else tr.reward + discount * float(np.max(q_table[indexer.index(tr.next_state)]))
                    )
                    q_table[tr_s, tr.action] += alpha * (target - q_table[tr_s, tr.action])
                    pass_updates += 1
                pass_levels.append(int(info["hint_level"]))
                if info["problem_finished"]:
                    pass_solved.append(int(info["ac"]))
                state = next_state
                pass_steps += 1

        train_ac = float(np.mean(pass_solved))
        train_hint = float(np.mean(pass_levels))
        entry: Json = {
            "pass": pass_idx,
            "steps": pass_steps,
            "epsilon_end": last_eps,
            "train_ac_rate": train_ac,
            "train_mean_hint": train_hint,
            "train_objective": float(train_ac - obj_lambda * train_hint),
            "pass_seconds": float(time.perf_counter() - pass_start),
        }
        if eval_val_curve:
            snapshot_policy = GreedyQTablePolicy(
                q_table,
                max_meaningful_failures=settings.max_meaningful_failures,
                problems_per_episode=settings.problems_per_episode,
            )
            val_ac, val_hint, val_obj = _evaluate_greedy_on_profiles(
                model,
                train_profiles,
                difficulties,
                settings,
                scale,
                snapshot_policy,
                self.config.seed,
                dynamics=dynamics,
                initial_state=initial_state,
            )
            entry["val_greedy_ac_rate"] = val_ac
            entry["val_greedy_mean_hint"] = val_hint
            entry["val_greedy_objective"] = val_obj
        return entry, episode_counter, pass_steps, pass_updates

    def train(
        self,
        model: LearnerModel,
        train_profiles: Sequence[Profile],
        difficulties: Sequence[float],
        settings: RL1,
        scale: float,
        *,
        dynamics: SimulatorDynamicsStrategy,
        initial_state: InitialStateStrategy,
        eval_val_curve: bool = True,
    ) -> TrainedQResult:
        if not train_profiles:
            raise ValueError("TabularQLearner requires at least one training persona")
        dynamics.validate_model(model)
        initial_state.validate_dynamics_name(dynamics.name)
        reward_strategy, replay_strategy = self._resolve_strategies(model, dynamics)

        started = time.perf_counter()
        indexer = StateIndexer(settings.max_meaningful_failures, settings.problems_per_episode)
        q_table = np.zeros((indexer.n_states, N_ACTIONS), dtype=np.float64)
        gamma_pfa = _model_gamma(model)
        order_rng = np.random.default_rng(self.config.seed)
        explore_rng = np.random.default_rng(self.config.seed * 100019 + 3)
        replay_buf = replay_strategy.create_buffer(
            capacity=self.config.replay_capacity,
            batch_size=self.config.replay_batch_size,
            warmup_steps=self.config.replay_warmup_steps,
            seed=self.config.seed * 100043 + 7,
        )

        total_episodes = self.config.n_train_passes * len(train_profiles)
        episode_counter = 0
        total_steps = 0
        total_updates = 0
        learning_curve: list[Json] = []

        for pass_idx in range(1, self.config.n_train_passes + 1):
            entry, episode_counter, pass_steps, pass_updates = self._run_training_pass(
                pass_idx=pass_idx,
                episode_counter=episode_counter,
                total_episodes=total_episodes,
                model=model,
                train_profiles=train_profiles,
                difficulties=difficulties,
                settings=settings,
                scale=scale,
                dynamics=dynamics,
                initial_state=initial_state,
                reward_strategy=reward_strategy,
                replay_buf=replay_buf,
                indexer=indexer,
                q_table=q_table,
                gamma_pfa=gamma_pfa,
                order_rng=order_rng,
                explore_rng=explore_rng,
                eval_val_curve=eval_val_curve,
            )
            learning_curve.append(entry)
            total_steps += pass_steps
            total_updates += pass_updates

        policy = GreedyQTablePolicy(
            q_table,
            max_meaningful_failures=settings.max_meaningful_failures,
            problems_per_episode=settings.problems_per_episode,
        )
        return TrainedQResult(
            q_table=q_table,
            policy=policy,
            learning_curve=learning_curve,
            total_steps=total_steps,
            total_updates=total_updates,
            train_seconds=float(time.perf_counter() - started),
        )
