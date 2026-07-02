"""Hand-computed metric correctness tests — the foundation every model
comparison rests on. If these are wrong, every reported number is wrong.
"""

import math

import pytest

from src.eval.metrics import (
    average_precision_at_k,
    evaluate_rankings,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_recall():
    # relevant {1,2,3}; top-5 contains 1 and 3 -> 2/3
    assert recall_at_k([1, 9, 3, 8, 7], {1, 2, 3}, 5) == pytest.approx(2 / 3)


def test_precision():
    # top-4 has 2 hits -> 2/4
    assert precision_at_k([1, 9, 3, 8], {1, 2, 3}, 4) == pytest.approx(0.5)


def test_average_precision():
    # hits at ranks 1 and 3: (1/1 + 2/3) / min(3,5) = (1 + 0.6667)/3
    ap = average_precision_at_k([1, 9, 3, 8, 7], {1, 2, 3}, 5)
    assert ap == pytest.approx((1.0 + 2 / 3) / 3)


def test_ndcg_perfect_is_one():
    # all relevant items ranked first -> NDCG = 1
    assert ndcg_at_k([1, 2, 3, 9, 8], {1, 2, 3}, 5) == pytest.approx(1.0)


def test_ndcg_known_value():
    # single relevant item at rank 2 -> DCG=1/log2(3), IDCG=1/log2(2)=1
    val = ndcg_at_k([9, 1, 8], {1}, 3)
    assert val == pytest.approx(1.0 / math.log2(3))


def test_hit_rate():
    assert hit_rate_at_k([9, 8, 1], {1}, 3) == 1.0
    assert hit_rate_at_k([9, 8, 7], {1}, 3) == 0.0


def test_empty_relevant_is_zero():
    assert recall_at_k([1, 2, 3], set(), 3) == 0.0
    assert ndcg_at_k([1, 2, 3], set(), 3) == 0.0


def test_evaluate_rankings_aggregates_and_coverage():
    rankings = {0: [1, 2, 3], 1: [4, 5, 6]}
    relevants = {0: {1}, 1: {6}}
    out = evaluate_rankings(rankings, relevants, ks=[3], n_items=10)
    # user0 recall@3 = 1, user1 recall@3 = 1 -> mean 1.0
    assert out["recall@3"] == pytest.approx(1.0)
    # 6 distinct items recommended out of 10
    assert out["coverage@3"] == pytest.approx(0.6)


def test_bootstrap_ci_present():
    rankings = {u: [u, u + 100] for u in range(20)}
    relevants = {u: {u} for u in range(20)}
    out = evaluate_rankings(rankings, relevants, ks=[10], bootstrap=50)
    assert "recall@10_ci_low" in out and "recall@10_ci_high" in out
    assert out["recall@10_ci_low"] <= out["recall@10"] <= out["recall@10_ci_high"]
