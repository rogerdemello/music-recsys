# Trainer/jobs image (Phase 2). Runs the orchestrator-agnostic jobs/* entrypoints.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 RECSYS_BACKEND_MODE=docker
COPY requirements/ requirements/
RUN python -m pip install -U pip \
 && pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements/train.txt
COPY . .
# Default: run the nightly retrain pipeline. Override the command per job/DAG task.
CMD ["python", "-m", "jobs.retrain", "--config", "configs/two_tower.yaml", "--ranker"]
