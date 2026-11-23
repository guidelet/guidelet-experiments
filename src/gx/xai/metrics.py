"""Group faithfulness, paired inference and line plausibility."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb, sqrt
from random import Random
from statistics import mean


def subsets(size: int) -> Iterator[int]:
    """Enumerate masks for all group subsets."""
    return iter(range(1 << size))


def mask(indices: Sequence[int]) -> int:
    """Encode group indices as a bit mask."""
    return sum(1 << index for index in indices)


@dataclass(frozen=True)
class Curves:
    """Score drops upon deletion and gains upon insertion."""

    deletion: tuple[float, ...]
    insertion: tuple[float, ...]
    comprehensiveness: tuple[float, float]
    sufficiency: tuple[float, float]
    deletion_auc: float
    insertion_auc: float


class FaithfulnessEvaluator:
    """Evaluate rankings from a table indexed by retained-group mask."""

    def __init__(self, scores: Mapping[int, float], size: int) -> None:
        self.size = size
        self.full = (1 << size) - 1
        if size < 2 or set(scores) != set(subsets(size)):
            raise ValueError("Incomplete combination scores")
        self.scores = scores

    def ranked(self, order: Sequence[int]) -> Curves:
        """Evaluate top-k prefixes, breaking ranking ties upstream."""
        if sorted(order) != list(range(self.size)):
            raise ValueError("Expected a permutation of group indices")
        retained = tuple(self.scores[mask(order[:k])] for k in range(self.size + 1))
        remaining = tuple(self.scores[self.full ^ mask(order[:k])] for k in range(self.size + 1))
        return self._curves(retained, remaining)

    def random(self) -> Curves:
        """Average exactly over all permutations by subset cardinality."""
        means = tuple(
            mean(self.scores[mask(group)] for group in combinations(range(self.size), k))
            for k in range(self.size + 1)
        )
        return self._curves(means, means[::-1])

    def _curves(self, retained: tuple[float, ...], remaining: tuple[float, ...]) -> Curves:
        full = self.scores[self.full]
        deletion = tuple(full - value for value in remaining)
        insertion = tuple(value - self.scores[0] for value in retained)

        def auc(values: tuple[float, ...]) -> float:
            return (sum(values[1:-1]) + (values[0] + values[-1]) / 2) / self.size

        return Curves(
            deletion,
            insertion,
            (deletion[1], deletion[2]),
            (full - retained[1], full - retained[2]),
            auc(deletion),
            auc(insertion),
        )


def bootstrap(values: Sequence[float], repeats: int, seed: int) -> tuple[float, float, float]:
    """Percentile CI over items, using per-item differences for paired comparisons."""
    rng = Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(repeats))
    return mean(values), draws[int(0.025 * (repeats - 1))], draws[int(0.975 * (repeats - 1))]


def random_hit(lines: int, relevant: int, k: int) -> float:
    """Probability of hitting at least one relevant line in a uniform ranking."""
    k = min(k, lines)
    return 1 - comb(lines - relevant, k) / comb(lines, k)


def random_mrr(lines: int, relevant: int) -> float:
    """Expected reciprocal rank of the first relevant line in a uniform ranking."""
    denominator = comb(lines, relevant)
    return sum(
        comb(lines - rank, relevant - 1) / (rank * denominator)
        for rank in range(1, lines - relevant + 2)
    )


def wilson(hits: int, total: int) -> tuple[float, float]:
    """Two-sided 95% Wilson interval for a binomial hit rate."""
    z = 1.959963984540054
    p = hits / total
    scale = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / scale
    radius = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / scale
    return max(0.0, center - radius), min(1.0, center + radius)


@dataclass(frozen=True)
class LineHits:
    """Observed and uniform-ranking plausibility for one submission."""

    hit1: bool
    hit3: bool
    reciprocal_rank: float
    random_hit1: float
    random_hit3: float
    random_mrr: float


class PlausibilityEvaluator:
    """Calculate line-ranking agreement against independently confirmed labels."""

    def evaluate(self, ranking: Sequence[int], confirmed: set[int]) -> LineHits:
        """Evaluate a unique line ranking, rejecting missing confirmed lines."""
        count = len(ranking)
        if len(set(ranking)) != count or not confirmed or not confirmed <= set(ranking):
            raise ValueError("Confirmed labels must belong to the unique ranked lines")
        first = next(rank for rank, line in enumerate(ranking, 1) if line in confirmed)
        relevant = len(confirmed)
        return LineHits(
            first == 1,
            first <= 3,
            1 / first,
            random_hit(count, relevant, 1),
            random_hit(count, relevant, 3),
            random_mrr(count, relevant),
        )
