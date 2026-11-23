"""Teacher-forced scoring of the original generated JSON tokens."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Protocol

_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


class SpanError(ValueError):
    """The generated JSON has no uniquely alignable hint content."""


@dataclass(frozen=True)
class TokenOffset:
    """Half-open character offsets for a token."""

    start: int
    end: int

    def overlap(self, start: int, end: int) -> int:
        """Return the number of characters shared with the given interval."""
        return max(0, min(end, self.end) - max(start, self.start))


@dataclass(frozen=True)
class Encoding:
    """Token IDs and their offsets into the encoded text."""

    ids: tuple[int, ...]
    offsets: tuple[TokenOffset, ...]


@dataclass(frozen=True)
class Target:
    """Fixed output IDs and indices belonging to the hint's JSON string content."""

    ids: tuple[int, ...]
    indices: tuple[int, ...]
    hint: str


def hint_span(text: str) -> tuple[int, int, str]:
    """Locate a nonempty, top-level hint string in complete JSON or raise SpanError."""
    decoder = json.JSONDecoder()
    try:
        value: object = decoder.decode(text.lstrip())
    except ValueError as error:
        raise SpanError("Incomplete or invalid JSON") from error
    if not isinstance(value, dict) or not isinstance(value.get("hint"), str):
        raise SpanError("No top-level hint string")

    cursor = len(text) - len(text.lstrip()) + 1
    spans: list[tuple[int, int, str]] = []
    while True:
        cursor += len(text[cursor:]) - len(text[cursor:].lstrip())
        key, cursor = decoder.raw_decode(text, cursor)
        cursor = text.index(":", cursor) + 1
        cursor += len(text[cursor:]) - len(text[cursor:].lstrip())
        entry, end = decoder.raw_decode(text, cursor)
        if key == "hint" and isinstance(entry, str) and _STRING.fullmatch(text[cursor:end]):
            spans.append((cursor + 1, end - 1, entry))
        elif key == "hint":
            raise SpanError("Invalid hint field")
        cursor = end + len(text[end:]) - len(text[end:].lstrip())
        if text[cursor] == "}":
            break
        cursor += 1
    if len(spans) != 1 or not spans[0][2]:
        raise SpanError("Missing, empty or duplicate hint")
    return spans[0]


class CausalModel(Protocol):
    """Tokenization and causal forward/backward boundary."""

    def encode(self, text: str) -> Encoding: ...
    def output_offsets(self, ids: tuple[int, ...]) -> tuple[str, tuple[TokenOffset, ...]]: ...
    def log_probs(self, ids: tuple[int, ...], targets: tuple[int, ...]) -> Sequence[float]: ...
    def gradient(
        self, ids: tuple[int, ...], targets: tuple[int, ...], prompt_length: int
    ) -> Sequence[float]: ...


class SequenceScorer:
    """Score only hint content with the original JSON prefix teacher-forced."""

    def __init__(self, model: CausalModel) -> None:
        self.model = model

    def target(self, ids: tuple[int, ...]) -> Target:
        """Extract hint target positions from the original generated IDs."""
        text, offsets = self.model.output_offsets(ids)
        start, end, hint = hint_span(text)
        positions = tuple(i for i, offset in enumerate(offsets) if offset.overlap(start, end))
        if len(offsets) != len(ids) or not positions:
            raise SpanError("Hint cannot be aligned with generated tokens")
        return Target(ids, positions, hint)

    def score(self, prompt: str, target: Target) -> float:
        """Return mean conditional log probability in nat/token."""
        encoded = self.model.encode(prompt)
        full, indices = self.sequence(encoded, target)
        return mean(self.model.log_probs(full, indices))

    @staticmethod
    def sequence(encoded: Encoding, target: Target) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Build causal sequence and absolute target positions."""
        size = len(encoded.ids)
        if not size:
            raise ValueError("A causal sequence requires a prompt")
        return encoded.ids + target.ids[: target.indices[-1] + 1], tuple(
            size + i for i in target.indices
        )
