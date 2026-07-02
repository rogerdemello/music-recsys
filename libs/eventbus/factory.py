"""Build the configured event bus."""

from __future__ import annotations

from config.settings import EventBackend, settings
from libs.eventbus.base import EventBus


def make_event_bus() -> EventBus:
    backend = settings.resolved_event()
    if backend is EventBackend.file:
        from libs.eventbus.file_bus import FileEventBus

        return FileEventBus(settings.topics_dir)
    if backend is EventBackend.kafka:  # pragma: no cover - Phase 2
        from libs.eventbus.kafka_bus import KafkaEventBus

        return KafkaEventBus(settings.kafka_bootstrap)
    raise ValueError(f"unsupported event backend for this phase: {backend}")
