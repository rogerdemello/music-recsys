# 🎵 Production-Scale Music Recommendation System

A two-stage music recommender (retrieval → ranking) with a full MLOps loop,
built to run **CPU-only** and **Windows-native with zero external services** in
Phase 0, then scale into Docker / Kafka / Kubernetes by flipping a single config
value.

## Architecture

```
User events → EventBus(file→Kafka) → Feature updater → Online store(memory→Redis)
                                                             ↓
Two-Tower user tower → user embedding → ANN retrieval → LightGBM ranker → top-N
        ↑                                   ↑                   ↑
   MLflow registry ← retrain / embedding-refresh / candidate-precompute jobs
        ↓
   FastAPI (/recommend /similar /feedback /health /metrics) → Streamlit frontend
        ↓
   Prometheus + Grafana + A/B simulator
```

The design is **interface-first**: cache, event bus, store, ANN index and model
registry each sit behind a `Protocol` with a zero-dependency local implementation
and a networked one. `config/settings.py::BackendMode` flips them all together.

## Quickstart (Phase 0 — no Docker, CPU only)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements/dev.txt

# 1. Generate synthetic data (no downloads needed)
python -m src.data.synthetic --config configs/data.yaml

# 2. Build the interaction matrix + splits + encoders
python -m src.data.build --config configs/data.yaml

# 3. Train the ALS baseline and evaluate
python -m jobs.retrain --config configs/als.yaml

# 4. Serve
uvicorn services.serving.main:app --reload
#    then: streamlit run services/frontend/streamlit_app/app.py
```

## Phases

| Phase | What ships | Infra |
|---|---|---|
| 0 | full recommender + MLOps loop | none (in-memory/SQLite/file) |
| 1 | real local Redis | Memurai |
| 2 | full stack | docker-compose (Postgres, Kafka, MLflow, Airflow, Prometheus, Grafana) |
| 3 | autoscaling | Kubernetes + HPA |
| 4 | observability | Grafana dashboards + alerts + drift jobs |
| 5 | differentiators | online learning, explainability (SHAP), Feast, React UI |

See `docs`/the plan for the full breakdown.
