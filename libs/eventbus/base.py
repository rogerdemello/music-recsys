"""Event bus abstraction — the swap point for streaming.

Phase 0 uses a file-based log (JSONL topic files + per-consumer offsets) that
mimics Kafka's append-only-log + consumer-offset semantics, or an in-process
queue. Phase 2 swaps in confluent-kafka. Producers and consumers are written
once against this interface.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from libs.recsys_core.schemas import Event


class EventBus(Protocol):
    def publish(self, topic: str, event: Event) -> None: ...
    def subscribe(self, topic: str, group: str = "default") -> Iterator[Event]:
        """Yield events from the consumer's last offset onward."""
        ...
