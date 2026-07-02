"""Build the configured cache backend, degrading to memory if Redis is chosen
but unreachable at construction time.
"""

from __future__ import annotations

import logging

from config.settings import CacheBackend as CacheChoice
from config.settings import settings
from libs.cache.base import CacheBackend
from libs.cache.memory import MemoryCache

log = logging.getLogger("recsys.cache")


def make_cache() -> CacheBackend:
    choice = settings.resolved_cache()
    if choice is CacheChoice.redis:
        try:
            from libs.cache.redis_cache import RedisCache

            cache = RedisCache(settings.redis_url, settings.cache_ttl_seconds)
            cache._client.ping()  # fail fast if unreachable
            return cache
        except Exception as e:  # noqa: BLE001
            log.warning("Redis unavailable (%s) -> using in-memory cache", e)
    return MemoryCache(default_ttl=settings.cache_ttl_seconds)
