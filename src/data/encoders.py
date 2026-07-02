"""ID vocabulary — the single source of truth shared by every model and by
serving. A mismatch here silently corrupts recommendations, so encoders are
fit once (on TRAIN only) and persisted as versioned artifacts.

Index 0 is reserved for ``<UNK>`` / padding; real ids start at 1.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

UNK = 0


class IdEncoder:
    """Maps opaque string ids to contiguous integer indices (and back)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.id_to_idx: dict[str, int] = {}
        self.idx_to_id: list[str] = ["<UNK>"]  # index 0

    @property
    def size(self) -> int:
        """Vocabulary size including the reserved UNK slot."""
        return len(self.idx_to_id)

    @property
    def n_known(self) -> int:
        """Number of real (non-UNK) ids."""
        return len(self.idx_to_id) - 1

    def fit(self, ids) -> "IdEncoder":
        # Sorted for deterministic, reproducible index assignment.
        unique = sorted({str(x) for x in ids})
        self.id_to_idx = {}
        self.idx_to_id = ["<UNK>"]
        for i, raw in enumerate(unique, start=1):
            self.id_to_idx[raw] = i
            self.idx_to_id.append(raw)
        return self

    def transform(self, ids) -> np.ndarray:
        m = self.id_to_idx
        return np.fromiter((m.get(str(x), UNK) for x in ids), dtype=np.int64, count=len(ids))

    def inverse_transform(self, idxs) -> list[str]:
        n = len(self.idx_to_id)
        return [self.idx_to_id[i] if 0 <= i < n else "<UNK>" for i in idxs]

    def to_dict(self) -> dict:
        return {"name": self.name, "idx_to_id": self.idx_to_id}

    @classmethod
    def from_dict(cls, d: dict) -> "IdEncoder":
        enc = cls(d["name"])
        enc.idx_to_id = list(d["idx_to_id"])
        enc.id_to_idx = {raw: i for i, raw in enumerate(enc.idx_to_id) if i > 0}
        return enc


class Encoders:
    """Bundle of the user and item encoders, persisted together."""

    def __init__(self, user: IdEncoder | None = None, item: IdEncoder | None = None) -> None:
        self.user = user or IdEncoder("user")
        self.item = item or IdEncoder("item")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"user": self.user.to_dict(), "item": self.item.to_dict()}
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> "Encoders":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            user=IdEncoder.from_dict(payload["user"]),
            item=IdEncoder.from_dict(payload["item"]),
        )
