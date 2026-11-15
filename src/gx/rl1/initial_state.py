"""Strategy + Registry for episode initial cross-problem PFA state."""

from typing import Protocol

from gx.registry import Registry
from gx.rl1.types import Profile


class InitialStateStrategy(Protocol):
    """Strategy determining initial (s, f_cross) on environment reset and profile assembly."""

    @property
    def name(self) -> str: ...

    def validate_dynamics_name(self, dynamics_name: str) -> None: ...

    def env_initial_counts(self, profile: Profile) -> tuple[int, int]: ...

    def profile_initial_counts(
        self, extracted: tuple[int, int] | None
    ) -> tuple[int, int] | None: ...


class HistoryTerminalInitialState:
    """Initialize each episode at the persona's terminal historical (s, f_cross) state."""

    @property
    def name(self) -> str:
        return "history_terminal"

    def validate_dynamics_name(self, dynamics_name: str) -> None:
        return None

    def env_initial_counts(self, profile: Profile) -> tuple[int, int]:
        return (
            int(profile.get("initial_cross_successes", 0)),
            int(profile.get("initial_cross_failures", 0)),
        )

    def profile_initial_counts(
        self, extracted: tuple[int, int] | None
    ) -> tuple[int, int] | None:
        return extracted


class ZeroInitialState:
    """Initialize each episode with zero cross-problem history (s = 0, f_cross = 0)."""

    @property
    def name(self) -> str:
        return "zero"

    def validate_dynamics_name(self, dynamics_name: str) -> None:
        if dynamics_name != "pfa":
            raise ValueError(
                f"Initial state 'zero' requires dynamics 'pfa', got {dynamics_name!r}"
            )

    def env_initial_counts(self, profile: Profile) -> tuple[int, int]:
        return (0, 0)

    def profile_initial_counts(
        self, extracted: tuple[int, int] | None
    ) -> tuple[int, int] | None:
        return (0, 0) if extracted is not None else None


class InitialStateRegistry(Registry[InitialStateStrategy]):
    """Registry mapping initial_state names ('history_terminal', 'zero') to strategies."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate initial state strategy: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown initial state strategy: {name}"),
        )

    def register_strategy(self, strategy: InitialStateStrategy) -> None:
        self.register(strategy.name, strategy)


def default_initial_state_registry() -> InitialStateRegistry:
    """Create the default InitialStateRegistry with 'history_terminal' and 'zero'."""
    registry = InitialStateRegistry()
    registry.register_strategy(HistoryTerminalInitialState())
    registry.register_strategy(ZeroInitialState())
    return registry

