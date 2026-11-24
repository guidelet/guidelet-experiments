"""Common Random Numbers (CRN) keyed by stable integer SeedSequence for RL-1 Stage 5 (R5.4).

Never uses Python's salted hash(). Uses SHA-256 -> fixed uint32 entropy words fed into
numpy.random.SeedSequence so each (replicate_seed, scenario, persona, problem_slot,
step_or_attempt_idx, event_kind) key deterministically maps to the exact same draw
regardless of prior actions or trajectory length.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from gx.registry import Registry

_U53_HIGH_SCALE = 67108864.0  # 2**26
_U53_INV = 1.0 / 9007199254740992.0  # 2**-53


@dataclass(frozen=True)
class CrnEventKey:
    """Stable key identifying a single random draw inside an episode."""

    replicate_seed: int
    scenario_label: str
    persona_id: str
    problem_slot: int
    index: int
    event_kind: str

    def __post_init__(self) -> None:
        if isinstance(self.replicate_seed, bool) or self.replicate_seed < 0:
            raise ValueError(
                f"CrnEventKey.replicate_seed must be a nonnegative int, got {self.replicate_seed!r}"
            )
        if not self.scenario_label:
            raise ValueError("CrnEventKey.scenario_label must be non-empty")
        if not self.persona_id:
            raise ValueError("CrnEventKey.persona_id must be non-empty")
        if self.problem_slot < 0 or self.index < 0:
            raise ValueError("CrnEventKey problem_slot and index must be nonnegative")
        if not self.event_kind:
            raise ValueError("CrnEventKey.event_kind must be non-empty")


def stable_crn_entropy(key: CrnEventKey) -> tuple[int, int, int, int]:
    """Derive 4 deterministic uint32 entropy words from CrnEventKey using SHA-256 (no hash())."""
    canonical = (
        f"crn-v1|{key.replicate_seed}|{key.scenario_label}|{key.persona_id}|"
        f"{key.problem_slot}|{key.index}|{key.event_kind}"
    ).encode()
    digest = hashlib.sha256(canonical).digest()
    w0, w1, w2, w3 = struct.unpack("<4I", digest[:16])
    return int(w0), int(w1), int(w2), int(w3)


def crn_uniform(key: CrnEventKey) -> float:
    """Return a deterministic IEEE-754 53-bit float in [0, 1) via numpy.random.SeedSequence."""
    words = stable_crn_entropy(key)
    seq = np.random.SeedSequence(words)
    state = seq.generate_state(2, dtype=np.uint32)
    hi = int(state[0]) >> 5
    lo = int(state[1]) >> 6
    return float((hi * _U53_HIGH_SCALE + lo) * _U53_INV)


def crn_choice_index(key: CrnEventKey, n_items: int) -> int:
    """Return a deterministic uniform integer in [0, n_items) via numpy.random.SeedSequence."""
    if n_items < 1:
        raise ValueError(f"n_items must be >= 1, got {n_items!r}")
    words = stable_crn_entropy(key)
    rng = np.random.default_rng(np.random.SeedSequence(words))
    return int(rng.integers(0, n_items))


class EpisodeRandomStream(Protocol):
    """Per-episode random draw interface used by LearnerEnv."""

    @property
    def problem_difficulties(self) -> NDArray[np.float64]: ...

    def poisson_uniform(self, problem_slot: int, decision_idx: int) -> float: ...

    def success_uniform(self, problem_slot: int, failure_idx: int) -> float: ...


class LegacyEpisodeRandomStream:
    """Preserves exact bit-for-bit Stage 1-4 LearnerEnv random stream consumption order."""

    def __init__(
        self,
        np_random: np.random.Generator,
        difficulties: Sequence[float],
        *,
        problems_per_episode: int,
        max_decisions_per_problem: int,
        max_meaningful_failures: int,
    ) -> None:
        self.poisson_uniforms: NDArray[np.float64] = np_random.random(
            (problems_per_episode, max_decisions_per_problem)
        )
        self.success_uniforms: NDArray[np.float64] = np_random.random(
            (problems_per_episode, max_meaningful_failures + 1)
        )
        self._problem_difficulties: NDArray[np.float64] = np.asarray(
            np_random.choice(difficulties, size=problems_per_episode, replace=True),
            dtype=np.float64,
        )

    @property
    def problem_difficulties(self) -> NDArray[np.float64]:
        return self._problem_difficulties

    def poisson_uniform(self, problem_slot: int, decision_idx: int) -> float:
        return float(self.poisson_uniforms[problem_slot, decision_idx])

    def success_uniform(self, problem_slot: int, failure_idx: int) -> float:
        return float(self.success_uniforms[problem_slot, failure_idx])


class KeyedCrnEpisodeRandomStream:
    """Keyed SeedSequence CRN stream: identical key => identical value regardless of history."""

    def __init__(
        self,
        *,
        replicate_seed: int,
        scenario_label: str,
        persona_id: str,
        difficulties: Sequence[float],
        problems_per_episode: int,
    ) -> None:
        if not difficulties:
            raise ValueError("difficulties sequence must be non-empty")
        self._replicate_seed = int(replicate_seed)
        self._scenario_label = str(scenario_label)
        self._persona_id = str(persona_id)
        n_diff = len(difficulties)
        self._problem_difficulties = np.asarray(
            [
                float(
                    difficulties[
                        crn_choice_index(
                            CrnEventKey(
                                replicate_seed=self._replicate_seed,
                                scenario_label=self._scenario_label,
                                persona_id=self._persona_id,
                                problem_slot=slot,
                                index=0,
                                event_kind="problem_difficulty",
                            ),
                            n_diff,
                        )
                    ]
                )
                for slot in range(problems_per_episode)
            ],
            dtype=np.float64,
        )

    @property
    def problem_difficulties(self) -> NDArray[np.float64]:
        return self._problem_difficulties

    def poisson_uniform(self, problem_slot: int, decision_idx: int) -> float:
        return crn_uniform(
            CrnEventKey(
                replicate_seed=self._replicate_seed,
                scenario_label=self._scenario_label,
                persona_id=self._persona_id,
                problem_slot=problem_slot,
                index=decision_idx,
                event_kind="poisson_count",
            )
        )

    def success_uniform(self, problem_slot: int, failure_idx: int) -> float:
        return crn_uniform(
            CrnEventKey(
                replicate_seed=self._replicate_seed,
                scenario_label=self._scenario_label,
                persona_id=self._persona_id,
                problem_slot=problem_slot,
                index=failure_idx,
                event_kind="submission_ac",
            )
        )


class RandomStreamStrategy(Protocol):
    """Strategy creating per-episode random streams ('legacy' or 'crn')."""

    @property
    def name(self) -> str: ...

    def create_episode_stream(
        self,
        *,
        np_random: np.random.Generator,
        replicate_seed: int | None,
        scenario_label: str,
        persona_id: str,
        difficulties: Sequence[float],
        problems_per_episode: int,
        max_decisions_per_problem: int,
        max_meaningful_failures: int,
    ) -> EpisodeRandomStream: ...


class LegacyRandomStreamStrategy:
    """Default Stage 1-4 stream preserving bit-for-bit historical simulation results."""

    @property
    def name(self) -> str:
        return "legacy"

    def create_episode_stream(
        self,
        *,
        np_random: np.random.Generator,
        replicate_seed: int | None,
        scenario_label: str,
        persona_id: str,
        difficulties: Sequence[float],
        problems_per_episode: int,
        max_decisions_per_problem: int,
        max_meaningful_failures: int,
    ) -> EpisodeRandomStream:
        del replicate_seed, scenario_label, persona_id
        return LegacyEpisodeRandomStream(
            np_random,
            difficulties,
            problems_per_episode=problems_per_episode,
            max_decisions_per_problem=max_decisions_per_problem,
            max_meaningful_failures=max_meaningful_failures,
        )


class KeyedCrnRandomStreamStrategy:
    """Stage 5 keyed CRN stream requiring explicit nonnegative replicate_seed."""

    @property
    def name(self) -> str:
        return "crn"

    def create_episode_stream(
        self,
        *,
        np_random: np.random.Generator,
        replicate_seed: int | None,
        scenario_label: str,
        persona_id: str,
        difficulties: Sequence[float],
        problems_per_episode: int,
        max_decisions_per_problem: int,
        max_meaningful_failures: int,
    ) -> EpisodeRandomStream:
        del np_random, max_decisions_per_problem, max_meaningful_failures
        if replicate_seed is None or isinstance(replicate_seed, bool) or replicate_seed < 0:
            raise ValueError(
                "rng_mode 'crn' requires a nonnegative integer seed in env.reset(seed=...)"
            )
        return KeyedCrnEpisodeRandomStream(
            replicate_seed=replicate_seed,
            scenario_label=scenario_label,
            persona_id=persona_id,
            difficulties=difficulties,
            problems_per_episode=problems_per_episode,
        )


class RandomStreamRegistry(Registry[RandomStreamStrategy]):
    """Registry mapping rng_mode names ('legacy', 'crn') to RandomStreamStrategy instances."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate random stream mode: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown random stream mode: {name}"),
        )

    def register_strategy(self, strategy: RandomStreamStrategy) -> None:
        self.register(strategy.name, strategy)


def default_random_stream_registry() -> RandomStreamRegistry:
    """Create the default RandomStreamRegistry with 'legacy' and 'crn'."""
    registry = RandomStreamRegistry()
    registry.register_strategy(LegacyRandomStreamStrategy())
    registry.register_strategy(KeyedCrnRandomStreamStrategy())
    return registry
