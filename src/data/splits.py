"""Train/val/test splitting for implicit feedback, with leakage guards.

Three modes behind one interface:

* ``temporal``        — global timestamp cutoff (most realistic: predict future).
* ``leave_last_out``  — hold out each user's most-recent interaction(s).
* ``random_holdout``  — per-user random holdout (fallback when no timestamps;
                        documents its leakage caveat).

**No-leakage rule:** encoders and popularity stats are fit on TRAIN only. This
module only partitions rows; fitting happens downstream on the train partition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass
class Split:
    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame

    def summary(self) -> dict:
        return {
            "train_rows": self.train.height,
            "val_rows": self.val.height,
            "test_rows": self.test.height,
            "train_users": self.train["user_id"].n_unique(),
            "train_items": self.train["item_id"].n_unique(),
        }


def temporal_split(df: pl.DataFrame, test_fraction: float, val_fraction: float) -> Split:
    """Global quantile cutoffs on timestamp."""
    df = df.sort("timestamp")
    ts = df["timestamp"].to_numpy()
    test_cut = np.quantile(ts, 1 - test_fraction)
    val_cut = np.quantile(ts, 1 - test_fraction - val_fraction)
    train = df.filter(pl.col("timestamp") <= val_cut)
    val = df.filter((pl.col("timestamp") > val_cut) & (pl.col("timestamp") <= test_cut))
    test = df.filter(pl.col("timestamp") > test_cut)
    return Split(train, val, test)


def leave_last_out(df: pl.DataFrame, n_test: int = 1, n_val: int = 1) -> Split:
    """Per user, most-recent ``n_test`` rows -> test, next ``n_val`` -> val."""
    df = df.with_columns(
        pl.col("timestamp")
        .rank(method="ordinal", descending=True)
        .over("user_id")
        .alias("_rk")
    )
    test = df.filter(pl.col("_rk") <= n_test)
    val = df.filter((pl.col("_rk") > n_test) & (pl.col("_rk") <= n_test + n_val))
    train = df.filter(pl.col("_rk") > n_test + n_val)
    drop = ["_rk"]
    return Split(train.drop(drop), val.drop(drop), test.drop(drop))


def random_holdout(
    df: pl.DataFrame, test_fraction: float, val_fraction: float, seed: int = 42
) -> Split:
    """Per-user random holdout. NOTE: leaks future info; use only without timestamps."""
    rng = np.random.default_rng(seed)
    r = rng.random(df.height)
    df = df.with_columns(pl.Series("_r", r))
    test = df.filter(pl.col("_r") >= 1 - test_fraction)
    val = df.filter(
        (pl.col("_r") >= 1 - test_fraction - val_fraction) & (pl.col("_r") < 1 - test_fraction)
    )
    train = df.filter(pl.col("_r") < 1 - test_fraction - val_fraction)
    return Split(train.drop("_r"), val.drop("_r"), test.drop("_r"))


def make_split(df: pl.DataFrame, mode: str, test_fraction: float, val_fraction: float, seed: int = 42) -> Split:
    if mode == "temporal":
        return temporal_split(df, test_fraction, val_fraction)
    if mode == "leave_last_out":
        return leave_last_out(df)
    if mode == "random_holdout":
        return random_holdout(df, test_fraction, val_fraction, seed)
    raise ValueError(f"unknown split mode: {mode!r}")


def restrict_to_known(split: Split) -> Split:
    """Drop val/test rows whose user or item is unseen in train (cold -> excluded).

    This enforces the no-leakage contract at the row level: models are only
    evaluated on entities they could have learned.
    """
    known_users = split.train.select("user_id").unique()
    known_items = split.train.select("item_id").unique()

    def _restrict(d: pl.DataFrame) -> pl.DataFrame:
        return d.join(known_users, on="user_id", how="inner").join(
            known_items, on="item_id", how="inner"
        )

    return Split(split.train, _restrict(split.val), _restrict(split.test))
