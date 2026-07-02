"""Online / incremental learning primitives.

Three complementary mechanisms that update between full retrains:

* **Co-visitation counter** — a real-time, model-free signal: items played close
  together by the same user. Updated per event, queryable instantly, and used as
  a cold-start / fallback ranker. This is the workhorse for true real-time recs.
* **Incremental ANN add** — new items get embedded and ``index.add()``-ed without
  a full rebuild (faiss/hnswlib both support incremental adds).
* **Warm-restart ALS** — periodic refit on a sliding window (documented as
  near-online, not true online).

Persisted as a small JSON so the serving process and jobs can share it.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path


class CoVisitationCounter:
    """Counts item co-occurrences within a per-user sliding window."""

    def __init__(self, window: int = 10):
        self.window = window
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))

    def update(self, user_id: str, item_id: str) -> None:
        for prev in self._recent[user_id]:
            if prev == item_id:
                continue
            self.counts[item_id][prev] += 1
            self.counts[prev][item_id] += 1
        self._recent[user_id].append(item_id)

    def related(self, item_id: str, k: int = 10) -> list[tuple[str, int]]:
        neigh = self.counts.get(item_id, {})
        return sorted(neigh.items(), key=lambda kv: -kv[1])[:k]

    def recommend(self, recent_items: list[str], k: int = 20) -> list[str]:
        """Aggregate co-visitation scores over a user's recent items."""
        scores: dict[str, float] = defaultdict(float)
        for it in recent_items:
            for other, c in self.counts.get(it, {}).items():
                if other not in recent_items:
                    scores[other] += c
        return [i for i, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:k]]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Keep only the top-50 neighbours per item to bound size.
        trimmed = {
            it: dict(sorted(n.items(), key=lambda kv: -kv[1])[:50])
            for it, n in self.counts.items()
        }
        Path(path).write_text(json.dumps({"window": self.window, "counts": trimmed}))

    @classmethod
    def load(cls, path: str | Path) -> CoVisitationCounter:
        data = json.loads(Path(path).read_text())
        c = cls(window=data.get("window", 10))
        for it, neigh in data["counts"].items():
            c.counts[it] = defaultdict(int, {k: int(v) for k, v in neigh.items()})
        return c
