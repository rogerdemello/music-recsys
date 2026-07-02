"""Streamlit demo — the quickest credible way to show the recommender working.

Talks to the FastAPI service over HTTP (default http://localhost:8000). Lets you
pick a user, fetch recommendations, inspect retrieval vs rank positions, try
"more like this" (/similar), and see the served A/B variant + latency.

    streamlit run services/frontend/streamlit_app/app.py
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API = os.environ.get("RECSYS_API", "http://localhost:8000")

st.set_page_config(page_title="🎵 Music RecSys", layout="wide")
st.title("🎵 Music Recommendation System")

with st.sidebar:
    st.header("Query")
    user_id = st.text_input("User id", value="user_0")
    k = st.slider("How many", 5, 50, 20)
    exclude_seen = st.checkbox("Exclude already-heard", value=True)
    go = st.button("Recommend", type="primary")

    st.divider()
    try:
        health = requests.get(f"{API}/health", timeout=3).json()
        st.caption(f"Backend: **{health['status']}** · "
                   f"model loaded: {health['models_loaded']}")
        st.caption(f"mode: {health['detail'].get('backend_mode')}")
    except Exception as e:  # noqa: BLE001
        st.error(f"API unreachable at {API}: {e}")

if go:
    try:
        resp = requests.post(
            f"{API}/recommend",
            json={"user_id": user_id, "k": k, "exclude_seen": exclude_seen},
            timeout=10,
        ).json()
    except Exception as e:  # noqa: BLE001
        st.error(f"Request failed: {e}")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", resp["model_version"])
    c2.metric("A/B variant", resp["variant"])
    c3.metric("Latency (ms)", resp["latency_ms"])
    c4.metric("Served from", resp["served_from"])

    items = resp["items"]
    if not items:
        st.warning("No recommendations (cold user or model not trained yet).")
    else:
        st.subheader(f"Top {len(items)} for {user_id}")
        st.dataframe(
            [
                {
                    "#": i + 1,
                    "item": it["item_id"],
                    "score": round(it["score"], 4),
                    "retrieval_rank": it.get("retrieval_rank"),
                    "rank_rank": it.get("rank_rank"),
                }
                for i, it in enumerate(items)
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("More like…")
        pick = st.selectbox("Pick an item", [it["item_id"] for it in items])
        if pick:
            sim = requests.post(f"{API}/similar", json={"item_id": pick, "k": 10}, timeout=10).json()
            st.dataframe(sim["items"], use_container_width=True, hide_index=True)
