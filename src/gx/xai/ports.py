"""External runtime and checkpoint contracts for the attribution lifecycle."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .config import Originals, Telemetry
from .prompt import ChatRenderer
from .scoring import CausalModel


@dataclass(frozen=True)
class Generation:
    """Original completion IDs and whether the token budget stopped generation."""

    ids: tuple[int, ...]
    truncated: bool


class Runtime(CausalModel, ChatRenderer, Protocol):
    """Causal LM with fixed greedy generation and measurement support."""

    def decode(self, ids: tuple[int, ...]) -> str: ...
    def generate(self, prompt: str, max_tokens: int) -> Generation: ...
    def measure_start(self) -> None: ...
    def measure_stop(self) -> Telemetry: ...


class Checkpoints(Protocol):
    """Durable per-item state, bound to a single immutable run fingerprint."""

    def get_original(self, item_id: str) -> Originals | None: ...
    def save_original(self, original: Originals) -> None: ...
    def read(self, phase: str, item_id: str) -> str | None: ...
    def write(self, phase: str, item_id: str, data: str) -> None: ...


def close_enough(a: Sequence[float], b: Sequence[float], tolerance: float) -> bool:
    """Check pointwise absolute log-probability agreement."""
    return all(abs(x - y) <= tolerance for x, y in zip(a, b, strict=True))
