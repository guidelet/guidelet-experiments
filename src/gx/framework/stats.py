"""Statistical utilities for confidence intervals and comparison tests."""

import math

__all__ = ["wilson"]


def wilson(successes: int, total: int) -> tuple[float, float]:
    """Calculate the Wilson score interval for a binomial proportion at 95% confidence."""
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    z = 1.959963984540054
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    delta = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - delta), min(1.0, centre + delta)

