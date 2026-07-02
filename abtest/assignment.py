"""Deterministic, sticky A/B assignment.

Hashing ``user_id`` + experiment salt gives a stable bucket per user with no
stored state, so a user always sees the same variant across requests and
processes. Variant weights come from ``config/experiments.yaml``.
"""

from __future__ import annotations

import hashlib

from config.loader import load_yaml


class ABAssigner:
    def __init__(self, experiment_id: str, salt: str, variants: list[dict]):
        self.experiment_id = experiment_id
        self.salt = salt
        self.variants = variants
        total = sum(v["weight"] for v in variants)
        # Cumulative thresholds in [0, 1).
        self._cum: list[tuple[float, str]] = []
        acc = 0.0
        for v in variants:
            acc += v["weight"] / total
            self._cum.append((acc, v["name"]))

    @classmethod
    def from_config(cls, path: str = "config/experiments.yaml") -> ABAssigner:
        cfg = load_yaml(path)
        exp = next(e for e in cfg["experiments"] if e.get("enabled", True))
        return cls(exp["id"], exp["salt"], exp["variants"])

    def _bucket(self, user_id: str) -> float:
        h = hashlib.sha256(f"{self.salt}:{user_id}".encode()).hexdigest()
        return (int(h[:8], 16) % 10_000) / 10_000.0

    def assign(self, user_id: str) -> str:
        b = self._bucket(user_id)
        for threshold, name in self._cum:
            if b < threshold:
                return name
        return self._cum[-1][1]

    def variant_config(self, name: str) -> dict:
        return next(v for v in self.variants if v["name"] == name)
