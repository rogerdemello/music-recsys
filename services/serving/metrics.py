"""Prometheus metrics for the serving app.

Covers the SLO signals (latency, QPS, errors) plus recommender-quality proxies
(cache hit rate, per-variant request share). Instrumented from day one so
``/metrics`` works even before a Prometheus server exists.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LATENCY = Histogram(
    "recsys_request_latency_ms",
    "End-to-end /recommend latency (ms)",
    buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000),
    labelnames=("endpoint",),
)
REQUESTS = Counter(
    "recsys_requests_total", "Requests served", labelnames=("endpoint", "variant", "served_from")
)
ERRORS = Counter("recsys_errors_total", "Errors", labelnames=("endpoint",))
CACHE_HIT_RATE = Gauge("recsys_cache_hit_rate", "Cache hit rate (0-1)")
CANDIDATES_RETRIEVED = Histogram(
    "recsys_candidates_retrieved",
    "Candidates retrieved before ranking",
    buckets=(10, 50, 100, 200, 500, 1000),
)

# --- recommender-quality proxies (the interesting part) --------------------
REC_SCORE = Histogram(
    "recsys_recommendation_score",
    "Score distribution of served items",
    buckets=(-1, 0, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
CATALOG_COVERAGE = Gauge(
    "recsys_catalog_coverage", "Distinct items recommended / catalog size (rolling)"
)
EMPTY_RECS = Counter("recsys_empty_recommendations_total", "Requests that returned no items")


class CoverageTracker:
    """Rolling catalog-coverage estimate: distinct served items / catalog."""

    def __init__(self, catalog_size: int):
        self.catalog_size = max(catalog_size, 1)
        self._seen: set[str] = set()

    def observe(self, item_ids: list[str]) -> None:
        self._seen.update(item_ids)
        CATALOG_COVERAGE.set(len(self._seen) / self.catalog_size)
