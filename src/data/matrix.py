"""Build the sparse user×item interaction matrix from encoded interactions.

Uses the Hu-Koren log-confidence weighting
``C = 1 + alpha * log(1 + play_count)`` (the log variant handles the play-count
tail better than raw ``alpha * r``). The resulting CSR matrix is what
``implicit`` ALS/BPR consume.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.data.encoders import Encoders


def build_interaction_matrix(
    df: pl.DataFrame,
    encoders: Encoders,
    confidence_alpha: float = 40.0,
) -> sp.csr_matrix:
    """Return a (n_users × n_items) CSR matrix of confidence weights.

    ``df`` must contain user_id/item_id/play_count. Rows with unknown ids
    (index 0) are dropped so UNK never pollutes the factor matrices.
    """
    u = encoders.user.transform(df["user_id"].to_list())
    i = encoders.item.transform(df["item_id"].to_list())
    plays = df["play_count"].to_numpy().astype(np.float64)

    mask = (u > 0) & (i > 0)
    u, i, plays = u[mask], i[mask], plays[mask]

    conf = 1.0 + confidence_alpha * np.log1p(plays)

    n_users = encoders.user.size
    n_items = encoders.item.size
    mat = sp.csr_matrix((conf, (u, i)), shape=(n_users, n_items), dtype=np.float32)
    mat.sum_duplicates()
    return mat


def user_positives(df: pl.DataFrame, encoders: Encoders) -> dict[int, set[int]]:
    """Map user index -> set of item indices they interacted with (for masking)."""
    u = encoders.user.transform(df["user_id"].to_list())
    i = encoders.item.transform(df["item_id"].to_list())
    out: dict[int, set[int]] = {}
    for uu, ii in zip(u.tolist(), i.tolist(), strict=True):
        if uu > 0 and ii > 0:
            out.setdefault(uu, set()).add(ii)
    return out
