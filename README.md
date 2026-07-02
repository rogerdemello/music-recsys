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

| Phase | What ships | Infra | Status |
|---|---|---|---|
| 0 | full recommender + MLOps loop | none (in-memory/SQLite/file) | ✅ built & validated |
| 1 | real local Redis | Memurai | ✅ code + test (activate: install Memurai, `RECSYS_CACHE_BACKEND=redis`) |
| 2 | full stack | docker-compose (Postgres, Kafka, MLflow, Airflow, Prometheus, Grafana) | ✅ compose + Airflow DAGs + Alembic (activate: install Docker, `docker compose up`) |
| 3 | autoscaling | Kubernetes + HPA | ✅ manifests + kustomization (activate: `kubectl apply -k deploy/k8s/`) |
| 4 | observability | Grafana dashboards + Prometheus alerts + quality gauges | ✅ built |
| 5 | differentiators | online learning, explainability, bandits, React UI | ✅ built & tested |

**Phases 2/3 require Docker/a cluster to _run_** — the code, configs and manifests
are complete and validated (YAML parses, Alembic migration applies, DAGs import),
they just need the runtime installed to activate. Everything in Phases 0, 1, 4 and 5
runs today, CPU-only, on Windows.

### Phase 5 extras (all runnable now)
- **Online learning** — `python -m jobs.online_update` builds a co-visitation model
  from the event stream (real-time fallback / cold-start recommender).
- **Explainability** — `POST /explain` returns "because you listened to …" via item
  similarity; ranker attributions via LightGBM SHAP (`src/explain/explain.py`).
- **Bandits** — Thompson-sampling adaptive variant allocation (`abtest/bandit.py`).
- **React frontend** — `cd services/frontend/web && npm install && npm run dev`
  (Streamlit remains the zero-JS demo).

### Benchmark (synthetic, full run — `python -m jobs.offline_eval`)

Recall@10 / NDCG@10 on the held-out temporal test split (the synthetic data has
genuine low-rank structure, so collaborative models clearly beat popularity):

| model | Recall@10 | NDCG@10 |
|---|---|---|
| popularity (baseline) | 0.029 | 0.026 |
| ALS | 0.116 | 0.108 |
| BPR | **0.147** | **0.142** |
| two-tower (retrieval) | 0.094 | 0.084 |
| **two-tower + ranker** (two-stage) | 0.105 | 0.094 |

The LightGBM ranker lifts two-tower retrieval (0.094→0.105 Recall@10,
0.084→0.094 NDCG@10); HNSW ANN recall@20 = 1.0 vs the exact index. Numbers vary
slightly by seed/run.
