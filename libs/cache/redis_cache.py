"""Redis cache backend (Phase 1+). Wraps redis-py with graceful degradation:
any connection error is logged, counted, and swallowed so the caller falls
through to live computation instead of erroring.
"""

from __future__ import annotations

import logging

log = logging.getLogger("recsys.cache.redis")


class RedisCache:
    def __init__(self, url: str, default_ttl: int = 300):
        import redis

        self.default_ttl = default_ttl
        self._client = redis.Redis.from_url(url)
        self._hits = 0
        self._misses = 0
        self._errors = 0

    def get(self, key: str) -> bytes | None:
        try:
            val = self._client.get(key)
        except Exception as e:  # noqa: BLE001 - never propagate cache failures
            self._errors += 1
            log.warning("redis get failed (degrading to compute-through): %s", e)
            return None
        if val is None:
            self._misses += 1
        else:
            self._hits += 1
        return val

    def set(self, key: str, value: bytes, ttl: int | None = None) -> None:
        try:
            self._client.set(key, value, ex=ttl if ttl is not None else self.default_ttl)
        except Exception as e:  # noqa: BLE001
            self._errors += 1
            log.warning("redis set failed: %s", e)

    def mget(self, keys: list[str]) -> list[bytes | None]:
        try:
            vals = self._client.mget(keys)
        except Exception as e:  # noqa: BLE001
            self._errors += 1
            log.warning("redis mget failed: %s", e)
            return [None] * len(keys)
        for v in vals:
            if v is None:
                self._misses += 1
            else:
                self._hits += 1
        return vals

    def delete(self, key: str) -> None:
        try:
            self._client.delete(key)
        except Exception as e:  # noqa: BLE001
            self._errors += 1
            log.warning("redis delete failed: %s", e)

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "backend": "redis",
            "hits": self._hits,
            "misses": self._misses,
            "errors": self._errors,
            "hit_rate": self._hits / total if total else 0.0,
        }
