"""In-memory cache backend (Phase 0). TTL via cachetools when available,
falling back to a tiny hand-rolled TTL dict so there is zero hard dependency.
"""

from __future__ import annotations

import time


class MemoryCache:
    def __init__(self, maxsize: int = 100_000, default_ttl: int = 300):
        self.default_ttl = default_ttl
        self._store: dict[str, tuple[bytes, float]] = {}
        self._maxsize = maxsize
        self._hits = 0
        self._misses = 0

    def _expired(self, key: str) -> bool:
        item = self._store.get(key)
        if item is None:
            return True
        # `<=` so a ttl of 0 expires immediately even on Windows' coarse timer.
        return item[1] <= time.monotonic()

    def get(self, key: str) -> bytes | None:
        if self._expired(key):
            self._store.pop(key, None)
            self._misses += 1
            return None
        self._hits += 1
        return self._store[key][0]

    def set(self, key: str, value: bytes, ttl: int | None = None) -> None:
        if len(self._store) >= self._maxsize:
            # Evict the soonest-to-expire entry (approximate LRU-by-TTL).
            oldest = min(self._store, key=lambda k: self._store[k][1])
            self._store.pop(oldest, None)
        expiry = time.monotonic() + (ttl if ttl is not None else self.default_ttl)
        self._store[key] = (value, expiry)

    def mget(self, keys: list[str]) -> list[bytes | None]:
        return [self.get(k) for k in keys]

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "backend": "memory",
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total else 0.0,
            "size": len(self._store),
        }
