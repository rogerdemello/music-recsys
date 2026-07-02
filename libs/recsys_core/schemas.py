"""Shared pydantic schemas and the canonical interaction schema.

Every dataset (synthetic, Last.fm-360K, Last.fm-1K) is normalized to the same
columns so all downstream code is dataset-agnostic:

    user_id: str      original id (hash / username)
    item_id: str      artist or artist||track depending on granularity
    timestamp: int64  unix seconds; 0/absent for aggregate rows
    play_count: int32 implicit-feedback weight
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

INTERACTION_COLUMNS = ["user_id", "item_id", "timestamp", "play_count"]

EventType = Literal["play", "skip", "like", "complete"]


class Event(BaseModel):
    """A single user interaction flowing through the event bus."""

    user_id: str
    item_id: str
    event_type: EventType = "play"
    timestamp: int = 0
    context: dict | None = None


# ----- API request/response schemas (used by services/serving) -------------


class RecItem(BaseModel):
    item_id: str
    name: str | None = None
    score: float
    retrieval_rank: int | None = None
    rank_rank: int | None = None


class RecommendRequest(BaseModel):
    user_id: str
    k: int = 20
    context: dict | None = None
    exclude_seen: bool = True
    ab_variant: str | None = None


class RecommendResponse(BaseModel):
    user_id: str
    items: list[RecItem]
    model_version: str
    variant: str
    latency_ms: float
    served_from: Literal["cache", "live"]
    request_id: str


class SimilarRequest(BaseModel):
    item_id: str
    k: int = 20


class FeedbackRequest(BaseModel):
    user_id: str
    item_id: str
    event_type: EventType = "play"
    timestamp: int = 0
    context: dict | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "starting"]
    models_loaded: bool
    index_loaded: bool
    detail: dict = Field(default_factory=dict)
