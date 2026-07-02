"""Materialize offline features into the online store (feature-store write path).

Computes per-user and per-item features from the processed data and writes them
to the feature store (cache backend), mirroring a Feast materialization job.

    python -m jobs.materialize_features
"""

from __future__ import annotations

import numpy as np

from jobs._common import ProcessedData, feature_context
from libs.featurestore.store import FeatureStore


def main() -> None:
    data = ProcessedData.load()
    ctx = feature_context(data.matrix)
    fs = FeatureStore()

    # Item popularity features.
    pop = ctx.item_pop
    pop_rank = pop.argsort().argsort() / max(len(pop) - 1, 1)  # 0..1 percentile
    n_items = 0
    for idx in range(1, data.encoders.item.size):
        item_id = data.encoders.item.idx_to_id[idx]
        fs.write_online("item", item_id, {
            "plays_total": float(pop[idx]),
            "popularity_bucket": int(pop_rank[idx] * 10),
        }, ttl=3600)
        n_items += 1

    # User activity features.
    act = ctx.user_activity
    n_users = 0
    for idx in range(1, data.encoders.user.size):
        user_id = data.encoders.user.idx_to_id[idx]
        fs.write_online("user", user_id, {
            "play_count_total": float(act[idx]),
            "activity_log": float(np.log1p(act[idx])),
        }, ttl=300)
        n_users += 1

    print(f"[materialize] wrote {n_users:,} user + {n_items:,} item feature rows "
          f"-> {fs.cache.stats()['backend']}")


if __name__ == "__main__":
    main()
