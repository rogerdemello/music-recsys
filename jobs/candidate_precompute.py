"""Precompute candidate lists for active users into the cache.

This is what keeps the serving cache-hit path hot: for each user, run the full
pipeline and store the top-N under ``cand:{user}:{variant}:{k}`` so /recommend
becomes a cache read. Scheduled frequently by the orchestrator.

    python -m jobs.candidate_precompute --k 20 --max-users 2000
"""

from __future__ import annotations

import argparse
import json

from config.settings import settings
from libs.cache.factory import make_cache
from src.serving.recommend import load_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute candidate lists into the cache.")
    parser.add_argument("--k", type=int, default=settings.default_k)
    parser.add_argument("--variant", default="A")
    parser.add_argument("--max-users", type=int, default=None)
    args = parser.parse_args()

    pipeline = load_pipeline(settings.artifacts_dir)
    cache = make_cache()
    users = list(pipeline.encoders.user.id_to_idx.keys())
    if args.max_users:
        users = users[: args.max_users]

    n = 0
    for user_id in users:
        items = pipeline.recommend_for_user(user_id, args.k, exclude_seen=True)
        cache.set(
            f"cand:{user_id}:{args.variant}:{args.k}",
            json.dumps(items).encode(),
            ttl=settings.cache_ttl_seconds,
        )
        n += 1
    print(f"[candidate_precompute] cached {n:,} users (k={args.k}) -> {cache.stats()['backend']}")


if __name__ == "__main__":
    main()
