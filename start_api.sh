#!/bin/bash
# Always launch uvicorn using Anaconda Python so all sub-processes
# (including the StatReload child) inherit the same interpreter and
# therefore have access to transformers, gensim, and other conda packages.

CONDA_PYTHON="/opt/anaconda3/bin/python3"
PORT="${PORT:-8000}"

echo "Starting Sinhala NLP API on port $PORT using $CONDA_PYTHON ..."
"$CONDA_PYTHON" -m uvicorn app:app --reload --port "$PORT"
