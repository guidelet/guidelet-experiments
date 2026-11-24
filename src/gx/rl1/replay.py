"""Strategy + Registry for RL-1 Stage 4 experience replay (online 'none' and chronological 'fifo')."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from gx.registry import Registry

StateKey = tuple[int, int, int, int]


@dataclass(frozen=True)
class Transition:
    """Single environment transition stored in replay or updated online."""

    state: StateKey
    action: int
    reward: float
    next_state: StateKey
    done: bool


class ReplayBuffer(Protocol):
    """Stateful replay buffer created for one training run."""

    def push_and_sample(self, transition: Transition) -> Sequence[Transition]: ...

    def __len__(self) -> int: ...


class ReplayStrategy(Protocol):
    """Strategy validating replay hyperparameters and constructing a seeded ReplayBuffer."""

    @property
    def name(self) -> str: ...

    def validate_params(
        self,
        *,
        capacity: int | None,
        batch_size: int | None,
        warmup_steps: int | None,
    ) -> None: ...

    def create_buffer(
        self,
        *,
        capacity: int | None,
        batch_size: int | None,
        warmup_steps: int | None,
        seed: int,
    ) -> ReplayBuffer: ...


class NoneReplayBuffer:
    """Online pass-through buffer returning only the incoming transition."""

    def push_and_sample(self, transition: Transition) -> Sequence[Transition]:
        return (transition,)

    def __len__(self) -> int:
        return 0


class NoneReplayStrategy:
    """No replay buffer: perform immediate online Q-learning updates."""

    @property
    def name(self) -> str:
        return "none"

    def validate_params(
        self,
        *,
        capacity: int | None,
        batch_size: int | None,
        warmup_steps: int | None,
    ) -> None:
        if capacity is not None or batch_size is not None or warmup_steps is not None:
            raise ValueError(
                "Replay strategy 'none' forbids replay_capacity, replay_batch_size, and replay_warmup_steps"
            )

    def create_buffer(
        self,
        *,
        capacity: int | None,
        batch_size: int | None,
        warmup_steps: int | None,
        seed: int,
    ) -> ReplayBuffer:
        del seed
        self.validate_params(capacity=capacity, batch_size=batch_size, warmup_steps=warmup_steps)
        return NoneReplayBuffer()


class FifoReplayBuffer:
    """Chronological FIFO circular buffer with uniform seeded mini-batch sampling after warmup."""

    def __init__(self, *, capacity: int, batch_size: int, warmup_steps: int, seed: int) -> None:
        if capacity < 1:
            raise ValueError(f"FIFO replay capacity must be >= 1, got {capacity}")
        if batch_size < 1:
            raise ValueError(f"FIFO replay batch_size must be >= 1, got {batch_size}")
        if capacity < batch_size:
            raise ValueError(
                f"FIFO replay capacity ({capacity}) must be >= batch_size ({batch_size})"
            )
        if warmup_steps < 0:
            raise ValueError(f"FIFO replay warmup_steps must be >= 0, got {warmup_steps}")
        self._capacity = capacity
        self._batch_size = batch_size
        self._warmup_steps = warmup_steps
        self._rng = np.random.default_rng(seed)
        self._storage: list[Transition | None] = [None] * capacity
        self._head = 0
        self._size = 0
        self._total_pushed = 0

    def push(self, transition: Transition) -> None:
        if self._size < self._capacity:
            self._storage[self._size] = transition
            self._size += 1
        else:
            self._storage[self._head] = transition
            self._head = (self._head + 1) % self._capacity
        self._total_pushed += 1

    def push_and_sample(self, transition: Transition) -> Sequence[Transition]:
        self.push(transition)
        if self._total_pushed < self._warmup_steps or self._size < self._batch_size:
            return ()
        indices = self._rng.integers(0, self._size, size=self._batch_size)
        batch: list[Transition] = []
        for idx in indices:
            item = self._storage[int(idx)]
            if item is None:
                raise RuntimeError("FIFO replay buffer encountered empty slot during sampling")
            batch.append(item)
        return batch

    def items_in_order(self) -> list[Transition]:
        """Return stored transitions from oldest to newest (chronological FIFO order)."""
        if self._size < self._capacity:
            return [item for item in self._storage[: self._size] if item is not None]
        ordered = self._storage[self._head :] + self._storage[: self._head]
        return [item for item in ordered if item is not None]

    def __len__(self) -> int:
        return self._size


class FifoReplayStrategy:
    """Chronological FIFO replay buffer with uniform random sampling."""

    @property
    def name(self) -> str:
        return "fifo"

    def validate_params(
        self,
        *,
        capacity: int | None,
        batch_size: int | None,
        warmup_steps: int | None,
    ) -> None:
        if capacity is None or batch_size is None or warmup_steps is None:
            raise ValueError(
                "Replay strategy 'fifo' requires replay_capacity, replay_batch_size, and replay_warmup_steps"
            )
        if capacity < 1 or batch_size < 1 or warmup_steps < 0:
            raise ValueError(
                "FIFO replay requires capacity >= 1, batch_size >= 1, and warmup_steps >= 0"
            )
        if capacity < batch_size:
            raise ValueError(
                f"FIFO replay capacity ({capacity}) must be >= batch_size ({batch_size})"
            )

    def create_buffer(
        self,
        *,
        capacity: int | None,
        batch_size: int | None,
        warmup_steps: int | None,
        seed: int,
    ) -> ReplayBuffer:
        self.validate_params(capacity=capacity, batch_size=batch_size, warmup_steps=warmup_steps)
        if capacity is None or batch_size is None or warmup_steps is None:
            raise ValueError("FIFO replay parameters cannot be None")
        return FifoReplayBuffer(
            capacity=capacity,
            batch_size=batch_size,
            warmup_steps=warmup_steps,
            seed=seed,
        )


class ReplayRegistry(Registry[ReplayStrategy]):
    """Registry mapping replay strategy names ('none', 'fifo') to strategies."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate replay strategy: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown replay strategy: {name}"),
        )

    def register_strategy(self, strategy: ReplayStrategy) -> None:
        self.register(strategy.name, strategy)


def default_replay_registry() -> ReplayRegistry:
    """Create the default ReplayRegistry with 'none' and 'fifo'."""
    registry = ReplayRegistry()
    registry.register_strategy(NoneReplayStrategy())
    registry.register_strategy(FifoReplayStrategy())
    return registry
