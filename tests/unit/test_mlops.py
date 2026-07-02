"""Tests for A/B assignment, significance testing, and drift math."""

import numpy as np

from abtest.assignment import ABAssigner
from abtest.evaluator import VariantStats, decide, two_proportion_ztest
from src.monitoring.drift import drift_report, psi


def test_ab_assignment_is_sticky_and_split():
    a = ABAssigner("exp", "salt", [{"name": "A", "weight": 0.5}, {"name": "B", "weight": 0.5}])
    # Sticky: same user always same variant.
    assert a.assign("user_42") == a.assign("user_42")
    # Roughly balanced split over many users.
    counts = {"A": 0, "B": 0}
    for i in range(4000):
        counts[a.assign(f"user_{i}")] += 1
    ratio = counts["A"] / sum(counts.values())
    assert 0.45 < ratio < 0.55


def test_ztest_detects_clear_difference():
    a = VariantStats("A", 10000, 500)   # 5% CTR
    b = VariantStats("B", 10000, 700)   # 7% CTR
    z, p = two_proportion_ztest(a, b)
    assert p < 0.01 and z > 0
    result = decide(a, b)
    assert result["significant"] and result["winner"] == "B"


def test_ztest_no_difference_not_significant():
    a = VariantStats("A", 5000, 250)
    b = VariantStats("B", 5000, 255)
    result = decide(a, b)
    assert not result["significant"]


def test_psi_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert psi(x, x.copy()) < 1e-6


def test_psi_flags_shifted_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    shifted = rng.normal(3, 1, 5000)
    report = drift_report({"f": ref}, {"f": shifted})
    assert report["f"]["alert"] and report["f"]["psi"] > 0.2
