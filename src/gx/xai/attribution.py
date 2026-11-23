"""Prompt attribution strategies and signed token aggregation."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Protocol, Self

from gx.registry import Registry

from .prompt import Prompt, PromptPerturbation, Region
from .scoring import SequenceScorer, Target, TokenOffset


@dataclass(frozen=True)
class Contribution:
    """Signed attribution statistics, in the units of the originating strategy."""

    total: float
    positive: float
    negative: float
    mean_per_token: float
    tokens: int

    @classmethod
    def reduce(cls, values: Sequence[float]) -> Self:
        """Aggregate token or occlusion contributions without taking absolute values."""
        total = sum(values)
        return cls(
            total,
            sum(x for x in values if x > 0),
            sum(x for x in values if x < 0),
            total / len(values) if values else 0,
            len(values),
        )


@dataclass(frozen=True)
class Attribution:
    """Group scores, with optional code line and raw prompt token scores."""

    groups: Mapping[str, Contribution]
    lines: Mapping[int, Contribution]
    tokens: tuple[float, ...] = ()


@dataclass(frozen=True)
class AttributionInput:
    """Shared immutable inputs for a single L2 attribution."""

    prompt: Prompt
    scorer: SequenceScorer
    target: Target
    full: float


class Attributor(Protocol):
    """Compute an attribution for the fixed hint."""

    def attribute(self, item: AttributionInput) -> Attribution: ...


@dataclass(frozen=True)
class GroupOcclusion:
    """Rank groups by their score drop under a placeholder intervention."""

    strategy: PromptPerturbation

    def attribute(self, item: AttributionInput) -> Attribution:
        """Return signed score drops for each registered active group."""
        groups = {
            name: Contribution.reduce(
                [
                    item.full
                    - item.scorer.score(item.prompt.intervene((name,), self.strategy), item.target)
                ]
            )
            for name in item.prompt.groups
        }
        return Attribution(groups, {})


def token_regions(
    offsets: Sequence[TokenOffset], regions: Sequence[Region]
) -> tuple[Region | None, ...]:
    """Assign each token once by maximal character overlap, with leftmost ties."""
    ordered = sorted(regions, key=lambda region: region.start)
    assigned: list[Region | None] = []
    first = 0
    for offset in offsets:
        while first < len(ordered) and ordered[first].end <= offset.start:
            first += 1
        best = 0
        winner = None
        for index in range(first, len(ordered)):
            region = ordered[index]
            if region.start >= offset.end:
                break
            overlap = offset.overlap(region.start, region.end)
            if overlap > best:
                winner, best = region, overlap
        assigned.append(winner)
    return tuple(assigned)


class GradInput:
    """Signed embedding gradient × input as described by Ancona et al., ICLR 2018."""

    def attribute(self, item: AttributionInput) -> Attribution:
        """Aggregate one backward pass over the prompt's tokens, lines and groups."""
        rendered = item.prompt.regions()
        encoded = item.scorer.model.encode(rendered.text)
        ids, targets = item.scorer.sequence(encoded, item.target)
        contributions = tuple(item.scorer.model.gradient(ids, targets, len(encoded.ids)))
        if (
            len(contributions) != len(encoded.offsets)
            or not all(map(isfinite, contributions))
            or not any(contributions)
        ):
            raise ValueError("Expected finite, nonzero aligned prompt gradients")
        assigned = token_regions(encoded.offsets, rendered.regions)
        groups: dict[str, list[float]] = {name: [] for name in item.prompt.groups}
        lines: dict[int, list[float]] = {
            region.line: [] for region in rendered.regions if region.line is not None
        }
        for region, value in zip(assigned, contributions, strict=True):
            if region is not None:
                groups[region.group].append(value)
                if region.line is not None:
                    lines[region.line].append(value)
        return Attribution(
            {name: Contribution.reduce(values) for name, values in groups.items()},
            {line: Contribution.reduce(values) for line, values in lines.items()},
            contributions,
        )


@dataclass(frozen=True)
class LineOcclusion:
    """Rank consecutive code units by their score drop with marker comments."""

    units: tuple[tuple[int, ...], ...]
    comment: str

    def attribute(self, item: AttributionInput) -> Attribution:
        """Return each unit's occlusion score under its starting line number."""
        return Attribution(
            {},
            {
                unit[0]: Contribution.reduce(
                    [
                        item.full
                        - item.scorer.score(item.prompt.hide_lines(unit, self.comment), item.target)
                    ]
                )
                for unit in self.units
            },
        )


def attributor_registry(
    placeholder: PromptPerturbation, units: tuple[tuple[int, ...], ...], comment: str
) -> Registry[Attributor]:
    """Register the group, gradient and code strategies."""
    registry = Registry[Attributor]()
    registry.register("group_occlusion", GroupOcclusion(placeholder))
    registry.register("grad_x_input", GradInput())
    registry.register("line_occlusion", LineOcclusion(units, comment))
    return registry
