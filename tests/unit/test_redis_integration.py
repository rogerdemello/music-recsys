"""Redis-backed cache integration test (Phase 1).

Skips automatically when no Redis/Memurai server is reachable, so it's safe in
CI and on a laptop without Redis, but exercises the real path when one is up
(e.g. Memurai on Windows). Also verifies graceful degradation.
"""

import pytest

from libs.cache.memory import MemoryCache


def _redis_available(url: str = "redis://localhost:6379/0") -> bool:
    try:
        import redis

        redis.Redis.from_url(url).ping()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _redis_available(), reason="no Redis/Memurai server reachable")
def test_redis_cache_roundtrip():
    from libs.cache.redis_cache import RedisCache

    c = RedisCache("redis://localhost:6379/0", default_ttl=60)
    c.set("test:k", b"v")
    assert c.get("test:k") == b"v"
    assert c.mget(["test:k", "test:missing"]) == [b"v", None]
    c.delete("test:k")
    assert c.get("test:k") is None


def test_redis_cache_degrades_gracefully_when_down():
    # Point at a dead port; every op must swallow the error and count it.
    from libs.cache.redis_cache import RedisCache

    c = RedisCache("redis://localhost:6399/0", default_ttl=60)
    assert c.get("x") is None            # no raise
    c.set("x", b"v")                     # no raise
    assert c.mget(["x"]) == [None]       # no raise
    assert c.stats()["errors"] >= 1


def test_factory_falls_back_to_memory(monkeypatch):
    # With cache_backend=redis but no server, factory must return MemoryCache.
    from config import settings as settings_mod

    monkeypatch.setattr(settings_mod.settings, "cache_backend", settings_mod.CacheBackend.redis)
    monkeypatch.setattr(settings_mod.settings, "redis_url", "redis://localhost:6399/0")
    from libs.cache.factory import make_cache

    assert isinstance(make_cache(), MemoryCache)
