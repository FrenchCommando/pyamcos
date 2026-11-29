@echo off
REM pyamcos explainer: FastAPI on http://127.0.0.1:8000 . Run from the repository root.
REM First time: py -3.14 -m venv .venv  then  .venv\Scripts\python -m pip install -e .[explainer]
.venv\Scripts\python -m uvicorn explainer.app:app --host 127.0.0.1 --port 8000
