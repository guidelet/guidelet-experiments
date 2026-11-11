"""Statistical utilities for confidence intervals and comparison tests."""

import math

__all__ = ["wilson"]


def wilson(successes: int, total: int) -> tuple[float, float]:
    """Calculate the Wilson score interval for a binomial proportion at 95% confidence.

    Nguồn:
        - Wilson, E. B., 1927, "Probable Inference, the Law of Succession, and Statistical
          Inference", Journal of the American Statistical Association, 22(158), pp. 209-212.

    Cách tính:
        - p = successes / total; z = 1.959963984540054 (phân vị chuẩn 97.5% cho mức tin cậy 95%).
        - Điểm trung tâm: (p + z^2 / (2 * n)) / (1 + z^2 / n).
        - Bán kính: (z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2))) / (1 + z^2 / n).
        - Cận dưới kẹp ở 0.0, cận trên kẹp ở 1.0.
    """
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    z = 1.959963984540054
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    delta = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - delta), min(1.0, centre + delta)

