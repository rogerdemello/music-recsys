"""Shared serving singletons: the model bundle, cache, event bus, A/B assigner.

Loaded once at startup (lifespan) and reused across requests. Everything is
best-effort: if artifacts are missing the app still starts in a "starting"
state so /health is honest rather than crashing.
"""

from __future__ import annotations

import logging

from config.settings import settings
from libs.cache.factory import make_cache
from libs.eventbus.factory import make_event_bus

log = logging.getLogger("recsys.serving")


class ServingState:
    def __init__(self) -> None:
        self.pipeline = None
        self.popularity = None
        self.coverage = None
        self.cache = make_cache()
        self.event_bus = make_event_bus()
        self.assigner = None
        self.ready = False

    def load(self) -> None:
        from src.serving.recommend import load_pipeline

        try:
            self.pipeline = load_pipeline(settings.artifacts_dir)
            self.ready = True
            from services.serving.metrics import CoverageTracker

            self.coverage = CoverageTracker(self.pipeline.encoders.item.size)
            log.info("serving pipeline loaded: %s", self.pipeline.model_version)
        except Exception as e:  # noqa: BLE001 - honest degraded start
            log.warning("no model artifacts yet (%s); serving in degraded mode", e)
            self.ready = False
            self.coverage = None

        # A/B assigner (config-driven, no state needed).
        try:
            from abtest.assignment import ABAssigner

            self.assigner = ABAssigner.from_config()
        except Exception as e:  # noqa: BLE001
            log.warning("A/B assigner unavailable: %s", e)


state = ServingState()
