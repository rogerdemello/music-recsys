"""Cache abstraction. Backs the feature cache, candidate-list cache and
embedding cache. Two rules the serving layer relies on:

* One interface, swappable backend (in-memory now, Redis later).
* **Never raise on a backend error** — a cache miss/outage must degrade to
  compute-through, never a 500. The Redis impl enforces this.
"""

from __future__ import annotations

from typing import Protocol


class CacheBackend(Protocol):
    def get(self, key: str) -> bytes | None: ...
    def set(self, key: str, value: bytes, ttl: int | None = None) -> None: ...
    def mget(self, keys: list[str]) -> list[bytes | None]: ...
    def delete(self, key: str) -> None: ...
    def stats(self) -> dict: ...
