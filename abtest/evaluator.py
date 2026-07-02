"""A/B evaluator: aggregate per-variant outcomes and run a significance test.

Two-proportion z-test on CTR between the champion (A) and challenger (B). If the
challenger wins with significance, the champion alias should be promoted (see
libs/registry.promote).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class VariantStats:
    variant: str
    impressions: int
    clicks: int

    @property
    def ctr(self) -> float:
        return self.clicks / self.impressions if self.impressions else 0.0


def two_proportion_ztest(a: VariantStats, b: VariantStats) -> tuple[float, float]:
    """Return (z, p_two_sided) for H0: ctr_a == ctr_b."""
    n1, n2 = a.impressions, b.impressions
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1, p2 = a.ctr, b.ctr
    p_pool = (a.clicks + b.clicks) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    # Two-sided p-value via the normal CDF (erf).
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, p


def decide(a: VariantStats, b: VariantStats, alpha: float = 0.05) -> dict:
    z, p = two_proportion_ztest(a, b)
    winner = None
    if p < alpha:
        winner = b.variant if b.ctr > a.ctr else a.variant
    return {
        "A": {"impressions": a.impressions, "clicks": a.clicks, "ctr": round(a.ctr, 4)},
        "B": {"impressions": b.impressions, "clicks": b.clicks, "ctr": round(b.ctr, 4)},
        "z": round(z, 3),
        "p_value": round(p, 4),
        "significant": p < alpha,
        "winner": winner,
    }
