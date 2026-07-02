"""Synthetic implicit-feedback generator.

Produces data with the *same schema and statistical character* as the Last.fm
datasets so all downstream code is dataset-agnostic and dev never blocks on
downloads. Realism that matters for a recommender:

* **Power-law item popularity** (Zipf) — recommenders behave very differently on
  uniform vs long-tail data; music is extremely long-tailed.
* **Latent-genre user taste** — each user has a preference vector over K genres
  and each item belongs to a genre, creating genuine low-rank structure that
  MF / two-tower models can actually learn (otherwise metrics are meaningless).
* **Poisson session arrivals** — gives realistic timestamps for the temporal
  split and for streaming replay.

Two artifacts are written (both Parquet, canonical schema):
  * ``interactions_agg.parquet`` — aggregated user×item play counts (360K-like)
  * ``events.parquet``           — one row per play with a timestamp (1K-like)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from config.loader import load_yaml
from config.settings import settings


def _zipf_popularity(n_items: int, a: float, rng: np.random.Generator) -> np.ndarray:
    """Normalized item-popularity distribution following a Zipf-like power law."""
    ranks = np.arange(1, n_items + 1)
    weights = 1.0 / np.power(ranks, a)
    rng.shuffle(weights)  # decouple popularity from item index
    return weights / weights.sum()


def generate(
    n_users: int,
    n_items: int,
    n_genres: int,
    avg_interactions_per_user: int,
    zipf_a: float,
    seed: int,
    base_timestamp: int = 1_600_000_000,  # ~Sep 2020, fixed for reproducibility
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (aggregated interactions, timestamped events)."""
    rng = np.random.default_rng(seed)

    # Item -> genre assignment and global popularity.
    item_genre = rng.integers(0, n_genres, size=n_items)
    item_pop = _zipf_popularity(n_items, zipf_a, rng)

    # Per-genre item groupings for fast sampling.
    genre_items = [np.where(item_genre == g)[0] for g in range(n_genres)]
    genre_item_pop = [item_pop[idx] for idx in genre_items]
    genre_item_pop = [
        (p / p.sum() if p.sum() > 0 else p) for p in genre_item_pop
    ]

    events: list[tuple[str, str, int, int]] = []

    for u in range(n_users):
        # User taste = sparse Dirichlet over genres (a few dominant genres).
        taste = rng.dirichlet(alpha=np.full(n_genres, 0.3))
        n_events = max(1, rng.poisson(avg_interactions_per_user))

        # Session-based timestamps: Poisson-spaced sessions, bursts within.
        t = base_timestamp + int(rng.integers(0, 60 * 86400))
        for _ in range(n_events):
            g = rng.choice(n_genres, p=taste)
            pool = genre_items[g]
            if len(pool) == 0:
                continue
            # Mix genre affinity with global popularity within the genre.
            item = int(rng.choice(pool, p=genre_item_pop[g]))
            # Inter-event gap: mostly minutes (same session), sometimes days.
            gap = int(rng.exponential(3600) if rng.random() < 0.7 else rng.exponential(2 * 86400))
            t += gap
            play = 1 + int(rng.poisson(1.5))  # repeated listens
            events.append((f"user_{u}", f"item_{item}", t, play))

    events_df = pl.DataFrame(
        events,
        schema={"user_id": pl.Utf8, "item_id": pl.Utf8, "timestamp": pl.Int64, "play_count": pl.Int32},
        orient="row",
    ).sort("timestamp")

    agg_df = (
        events_df.group_by(["user_id", "item_id"])
        .agg(pl.col("play_count").sum().cast(pl.Int32))
        .with_columns(pl.lit(0).cast(pl.Int64).alias("timestamp"))
        .select(["user_id", "item_id", "timestamp", "play_count"])
    )

    return agg_df, events_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic implicit-feedback data.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--out-dir", default=None, help="Override output dir (default: data/raw).")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    s = cfg["synthetic"]
    out_dir = Path(args.out_dir) if args.out_dir else settings.data_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    agg_df, events_df = generate(
        n_users=s["n_users"],
        n_items=s["n_items"],
        n_genres=s["n_genres"],
        avg_interactions_per_user=s["avg_interactions_per_user"],
        zipf_a=s["zipf_a"],
        seed=s["seed"],
    )

    agg_path = out_dir / "interactions_agg.parquet"
    events_path = out_dir / "events.parquet"
    agg_df.write_parquet(agg_path)
    events_df.write_parquet(events_path)

    print(f"[synthetic] wrote {agg_df.height:,} aggregated rows -> {agg_path}")
    print(f"[synthetic] wrote {events_df.height:,} event rows      -> {events_path}")
    print(
        f"[synthetic] users={agg_df['user_id'].n_unique():,} "
        f"items={agg_df['item_id'].n_unique():,}"
    )


if __name__ == "__main__":
    main()
