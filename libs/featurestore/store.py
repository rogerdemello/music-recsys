"""Lightweight feature-store façade.

Mirrors Feast's mental model (offline store / online store / registry) without
Feast's install + ops overhead, so adopting Feast later is a backend swap:

* offline store  = Parquet/DuckDB feature tables (materialization source)
* online store   = the cache backend (Redis/in-memory), one hash per entity
* registry       = the ``features`` block in config/experiments.yaml

``get_online_features`` intentionally matches Feast's shape.
"""

from __future__ import annotations

import json

from libs.cache.base import CacheBackend
from libs.cache.factory import make_cache


class FeatureStore:
    def __init__(self, cache: CacheBackend | None = None):
        self.cache = cache or make_cache()

    @staticmethod
    def _key(entity: str, entity_id: str) -> str:
        return f"feat:{entity}:{entity_id}"

    def write_online(self, entity: str, entity_id: str, features: dict, ttl: int | None = None) -> None:
        self.cache.set(self._key(entity, entity_id), json.dumps(features).encode(), ttl=ttl)

    def get_online_features(self, entity: str, entity_ids: list[str], features: list[str]) -> list[dict]:
        keys = [self._key(entity, eid) for eid in entity_ids]
        raw = self.cache.mget(keys)
        out = []
        for blob in raw:
            row = json.loads(blob) if blob else {}
            out.append({f: row.get(f) for f in features})
        return out
