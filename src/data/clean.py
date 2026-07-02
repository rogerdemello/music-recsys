"""Cleaning + iterative k-core filtering for implicit-feedback data.

k-core filtering (drop users/items with fewer than ``k`` interactions, repeat
until stable) is standard for implicit benchmarks — it removes noise from
one-off users/items that no collaborative model can learn from.
"""

from __future__ import annotations

import polars as pl


def clean_interactions(
    df: pl.DataFrame,
    min_play_count: int = 1,
    play_count_clip_quantile: float = 0.99,
) -> pl.DataFrame:
    """Drop nulls/dupes and clip the play-count tail (limits ALS confidence blow-up)."""
    df = df.drop_nulls(subset=["user_id", "item_id"])
    df = df.filter(
        (pl.col("user_id").str.len_chars() > 0)
        & (pl.col("item_id").str.len_chars() > 0)
        & (pl.col("play_count") >= min_play_count)
    )
    if play_count_clip_quantile and 0 < play_count_clip_quantile < 1:
        cap = df["play_count"].quantile(play_count_clip_quantile)
        if cap is not None and cap >= 1:
            df = df.with_columns(pl.col("play_count").clip(upper_bound=int(cap)))
    # Collapse any accidental duplicate (user,item) rows.
    df = df.group_by(["user_id", "item_id"]).agg(
        pl.col("play_count").sum().cast(pl.Int32),
        pl.col("timestamp").max(),
    )
    return df.select(["user_id", "item_id", "timestamp", "play_count"])


def k_core_filter(df: pl.DataFrame, k: int = 5, max_iters: int = 20) -> pl.DataFrame:
    """Iteratively keep only users and items with >= k interactions."""
    if k <= 1:
        return df
    prev_height = -1
    for _ in range(max_iters):
        if df.height == prev_height or df.height == 0:
            break
        prev_height = df.height

        user_counts = df.group_by("user_id").len()
        keep_users = user_counts.filter(pl.col("len") >= k).select("user_id")
        df = df.join(keep_users, on="user_id", how="inner")

        item_counts = df.group_by("item_id").len()
        keep_items = item_counts.filter(pl.col("len") >= k).select("item_id")
        df = df.join(keep_items, on="item_id", how="inner")
    return df
