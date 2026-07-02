# Requirements layout

Dependencies are split by concern so each context installs only what it needs:

- `base.txt` — shared, backend-agnostic (numpy, polars, pydantic, sqlalchemy, ...)
- `train.txt` — modeling stack (implicit, lightgbm, faiss, mlflow). **torch is
  installed separately from the CPU wheel index** — see below.
- `serving.txt` — FastAPI + inference (onnxruntime, lightgbm, faiss, redis, streamlit)
- `dev.txt` — everything above + tooling (ruff, mypy, pytest, prefect)

## Install (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
# CPU-only torch (avoids pulling CUDA):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements/dev.txt
```
