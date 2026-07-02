"""Tests for the Phase 5 bonus ML: online learning, bandits, explainability."""

import numpy as np

from abtest.bandit import ThompsonBandit
from src.explain.explain import because_you_listened
from src.online.incremental import CoVisitationCounter


def test_covisitation_learns_cooccurrence():
    c = CoVisitationCounter(window=5)
    # A user plays a, b, c together repeatedly.
    for _ in range(5):
        for item in ["a", "b", "c"]:
            c.update("u1", item)
    related = dict(c.related("a", k=5))
    assert "b" in related and "c" in related
    recs = c.recommend(["a"], k=5)
    assert "b" in recs and "a" not in recs  # excludes seed items


def test_covisitation_save_load(tmp_path):
    c = CoVisitationCounter()
    for it in ["x", "y", "z"]:
        c.update("u", it)
    p = tmp_path / "cov.json"
    c.save(p)
    loaded = CoVisitationCounter.load(p)
    assert loaded.counts["x"]  # neighbours preserved


def test_thompson_bandit_shifts_to_winner():
    b = ThompsonBandit(["A", "B"])
    # B rewarded far more often -> its posterior mean should dominate.
    for _ in range(200):
        b.update("B", 1)
    for _ in range(200):
        b.update("A", 0)
    stats = b.stats()
    assert stats["B"]["mean"] > stats["A"]["mean"]
    # Sticky assignment.
    assert b.assign("user_1") == b.assign("user_1")


def test_because_you_listened_picks_most_similar():
    # 3 items; item 2 is nearly identical to item 1.
    emb = np.array([[0, 0], [1, 0], [0.99, 0.01], [0, 1]], dtype=np.float32)
    from libs.ann.base import l2_normalize

    emb = l2_normalize(emb)
    drivers = because_you_listened(emb, rec_item_idx=1, user_history_idx=[2, 3], top_n=1)
    assert drivers[0][0] == 2  # the near-identical history item explains it
