# Convenience targets. On Windows, run the underlying commands directly or use
# `make` from Git Bash. Everything assumes the .venv is active (or prefix with
# .venv/Scripts/python.exe).

PY ?= python
export OPENBLAS_NUM_THREADS=1

.PHONY: install data train eval serve ui stream ab drift test lint fmt

install:
	$(PY) -m pip install -U pip
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements/dev.txt

data:
	$(PY) -m src.data.synthetic --config configs/data.yaml
	$(PY) -m src.data.build --config configs/data.yaml

train:
	$(PY) -m jobs.retrain --config configs/two_tower.yaml --ranker

eval:
	$(PY) -m jobs.offline_eval --fast

serve:
	uvicorn services.serving.main:app --reload

ui:
	streamlit run services/frontend/streamlit_app/app.py

stream:
	$(PY) -m streaming.replay_producer --speed 3600 --max-events 5000

ab:
	$(PY) -m abtest.run_simulation --requests 4000

drift:
	$(PY) -m jobs.drift_report

test:
	$(PY) -m pytest -q

lint:
	ruff check .

fmt:
	ruff format .
