# Serving image (Phase 2). Multi-stage: build wheels, then a slim runtime.
FROM python:3.12-slim AS builder
WORKDIR /app
COPY requirements/ requirements/
RUN python -m pip install -U pip \
 && pip install --prefix=/install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --prefix=/install -r requirements/serving.txt

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 RECSYS_BACKEND_MODE=docker
COPY --from=builder /install /usr/local
COPY config/ config/
COPY libs/ libs/
COPY src/ src/
COPY models/ models/
COPY services/ services/
COPY artifacts/ artifacts/
# Non-root runtime user.
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "services.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]
