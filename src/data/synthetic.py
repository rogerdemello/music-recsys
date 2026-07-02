"""Synthetic implicit-feedback generator.

Produces data with the *same schema and statistical character* as the Last.fm
datasets so all downstream code is dataset-agnostic and dev never blocks on
downloads. It uses a **low-rank latent-factor generative model** — the same
structure MF / two-tower models assume — so those models can genuinely recover
the signal and beat a popularity baseline (otherwise the metrics are
meaningless for a portfolio):

* Each user u and item i has a latent taste vector; affinity = uᵀi.
* A tunable **popularity bias** (power-law) is added, so the data is long-tailed
  like real music but personalization still dominates.
* Interactions are drawn from ``softmax(scale·affinity + pop_weight·log_pop)``.
* **Poisson session arrivals** give realistic timestamps for the temporal split
  and streaming replay.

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


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def generate(
    n_users: int,
    n_items: int,
    latent_dim: int,
    avg_interactions_per_user: int,
    pop_weight: float,
    scale: float,
    zipf_a: float,
    seed: int,
    base_timestamp: int = 1_600_000_000,  # ~Sep 2020, fixed for reproducibility
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (aggregated interactions, timestamped events)."""
    rng = np.random.default_rng(seed)

    # Low-rank latent structure. Item factors get a small per-cluster mean so the
    # space has genuine neighbourhoods (good for ANN / "similar items").
    n_clusters = max(latent_dim, 8)
    cluster_means = rng.normal(scale=1.0, size=(n_clusters, latent_dim))
    item_cluster = rng.integers(0, n_clusters, size=n_items)
    item_factors = (cluster_means[item_cluster] + rng.normal(scale=0.6, size=(n_items, latent_dim))).astype(np.float32)
    user_factors = rng.normal(scale=1.0, size=(n_users, latent_dim)).astype(np.float32)

    # Long-tail popularity bias (Zipf over a random permutation of items).
    ranks = np.arange(1, n_items + 1)
    pop = 1.0 / np.power(ranks, zipf_a)
    rng.shuffle(pop)
    log_pop = np.log(pop / pop.sum())

    events: list[tuple[str, str, int, int]] = []
    affinity_all = user_factors @ item_factors.T  # (n_users, n_items), ~fits in RAM

    for u in range(n_users):
        logits = scale * affinity_all[u] + pop_weight * log_pop
        p = _softmax(logits)
        n_events = max(1, int(rng.poisson(avg_interactions_per_user)))
        drawn = rng.choice(n_items, size=n_events, p=p)

        # Session-based timestamps: bursts within sessions, gaps between.
        t = base_timestamp + int(rng.integers(0, 60 * 86400))
        for item in drawn:
            gap = int(rng.exponential(3600) if rng.random() < 0.7 else rng.exponential(2 * 86400))
            t += gap
            play = 1 + int(rng.poisson(1.5))
            events.append((f"user_{u}", f"item_{int(item)}", t, play))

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
        latent_dim=s.get("latent_dim", 24),
        avg_interactions_per_user=s["avg_interactions_per_user"],
        pop_weight=s.get("pop_weight", 0.4),
        scale=s.get("scale", 1.2),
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
