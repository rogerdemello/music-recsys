"""FastAPI serving app — /recommend /similar /feedback /health /metrics.

CPU-bound inference (ANN + ranker) is run in a threadpool so it doesn't block
the event loop. Candidate lists are cached per (user, variant); a cache miss
falls through to live computation.
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from config.settings import settings
from libs.recsys_core.schemas import (
    FeedbackRequest,
    HealthResponse,
    RecommendRequest,
    RecommendResponse,
    SimilarRequest,
)
from services.serving.deps import state
from services.serving.metrics import (
    CACHE_HIT_RATE,
    CANDIDATES_RETRIEVED,
    EMPTY_RECS,
    ERRORS,
    LATENCY,
    REC_SCORE,
    REQUESTS,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.load()
    yield


app = FastAPI(title="Music RecSys", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if state.ready else "starting",
        models_loaded=state.pipeline is not None,
        index_loaded=state.pipeline is not None,
        detail={"cache": state.cache.stats(), "backend_mode": settings.backend_mode.value},
    )


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    CACHE_HIT_RATE.set(state.cache.stats().get("hit_rate", 0.0))
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/recommend", response_model=RecommendResponse)
async def recommend(req: RecommendRequest) -> RecommendResponse:
    t0 = time.perf_counter()
    request_id = uuid.uuid4().hex[:16]
    variant = req.ab_variant or (
        state.assigner.assign(req.user_id) if state.assigner else "A"
    )

    if state.pipeline is None:
        ERRORS.labels("recommend").inc()
        return RecommendResponse(
            user_id=req.user_id, items=[], model_version="none", variant=variant,
            latency_ms=0.0, served_from="live", request_id=request_id,
        )

    cache_key = f"cand:{req.user_id}:{variant}:{req.k}"
    served_from = "live"
    cached = state.cache.get(cache_key)
    if cached is not None:
        items = json.loads(cached)
        served_from = "cache"
    else:
        items = await run_in_threadpool(
            state.pipeline.recommend_for_user, req.user_id, req.k, req.exclude_seen
        )
        CANDIDATES_RETRIEVED.observe(len(items))
        state.cache.set(cache_key, json.dumps(items).encode(), ttl=settings.cache_ttl_seconds)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    LATENCY.labels("recommend").observe(latency_ms)
    REQUESTS.labels("recommend", variant, served_from).inc()

    # Recommender-quality proxies.
    if items:
        for it in items:
            REC_SCORE.observe(float(it["score"]))
        if state.coverage is not None:
            state.coverage.observe([it["item_id"] for it in items])
    else:
        EMPTY_RECS.inc()

    # Log what we served (for A/B analysis / offline replay), best-effort.
    _log_serving(request_id, req.user_id, items, variant, state.pipeline.model_version)

    return RecommendResponse(
        user_id=req.user_id,
        items=items,
        model_version=state.pipeline.model_version,
        variant=variant,
        latency_ms=round(latency_ms, 2),
        served_from=served_from,
        request_id=request_id,
    )


@app.post("/similar")
async def similar(req: SimilarRequest) -> dict:
    if state.pipeline is None:
        return {"item_id": req.item_id, "items": []}
    # Item-to-item via the retriever's ANN over item embeddings.
    enc = state.pipeline.encoders
    idx = int(enc.item.transform([req.item_id])[0])
    if idx == 0:
        return {"item_id": req.item_id, "items": []}
    vec = state.pipeline.retriever.item_norm[idx]
    ids, scores = await run_in_threadpool(state.pipeline.retriever.ann.query, vec, req.k + 1)
    names = enc.item.inverse_transform([int(i) for i in ids])
    items = [
        {"item_id": n, "score": float(s)}
        for n, s, i in zip(names, scores, ids, strict=True)
        if int(i) != idx
    ][: req.k]
    REQUESTS.labels("similar", "A", "live").inc()
    return {"item_id": req.item_id, "items": items}


@app.post("/explain")
async def explain(req: RecommendRequest) -> dict:
    """Explain a user's top recommendations: 'because you listened to…' via item
    similarity, plus ranker SHAP attributions when a ranker is loaded."""
    if state.pipeline is None:
        return {"user_id": req.user_id, "explanations": []}
    p = state.pipeline
    enc = p.encoders
    u = int(enc.user.transform([req.user_id])[0])
    if u == 0:
        return {"user_id": req.user_id, "explanations": []}

    from src.explain.explain import because_you_listened

    recs = p._recommend_detailed(u, req.k, p.seen.get(u, set()))
    history = sorted(p.seen.get(u, set()))
    explanations = []
    for r in recs:
        drivers = because_you_listened(p.retriever.item_norm, r.item_idx, history, top_n=3)
        explanations.append({
            "item_id": enc.item.idx_to_id[r.item_idx],
            "score": r.score,
            "because_you_listened_to": [
                {"item_id": enc.item.idx_to_id[i], "similarity": round(s, 3)} for i, s in drivers
            ],
        })
    REQUESTS.labels("explain", "A", "live").inc()
    return {"user_id": req.user_id, "explanations": explanations}


@app.post("/feedback", status_code=202)
async def feedback(req: FeedbackRequest) -> dict:
    from libs.recsys_core.schemas import Event

    ev = Event(
        user_id=req.user_id, item_id=req.item_id, event_type=req.event_type,
        timestamp=req.timestamp, context=req.context,
    )
    try:
        state.event_bus.publish("events.raw", ev)
    except Exception:  # noqa: BLE001 - fire and forget
        ERRORS.labels("feedback").inc()
    return {"status": "accepted"}


def _log_serving(request_id, user_id, items, variant, model_version) -> None:
    try:
        from libs.store.db import log_serving

        rows = [
            {
                "request_id": request_id, "user_id": user_id, "item_id": it["item_id"],
                "rank": rank, "score": float(it["score"]), "variant": variant,
                "model_version": model_version, "ts": int(time.time()),
            }
            for rank, it in enumerate(items)
        ]
        if rows:
            log_serving(rows)
    except Exception:  # noqa: BLE001 - logging must never break serving
        pass
