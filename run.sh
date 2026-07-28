#!/bin/bash
# ============================================================
# Sinhala NLP System – Quick Start Script
# ============================================================
# Usage:
#   bash run.sh api        → Start FastAPI backend on port 8000
#   bash run.sh ui         → Start Streamlit UI
#   bash run.sh evaluate   → Run evaluation script
#   bash run.sh kill       → Kill server on port 8000
# ============================================================

PYTHON="/opt/anaconda3/bin/python3"
PROJECT="/Users/rajithsingh/Documents/Mora Research/Final_Project"

case "$1" in
  api)
    echo "Stopping any existing server on port 8000..."
    lsof -ti:8000 | xargs kill -9 2>/dev/null
    sleep 1
    echo "Starting FastAPI backend..."
    cd "$PROJECT"
    "$PYTHON" -m uvicorn app:app --port 8000
    ;;
  ui)
    echo "Starting Streamlit UI..."
    cd "$PROJECT"
    "$PYTHON" -m streamlit run streamlit_app.py
    ;;
  evaluate)
    echo "Running pipeline evaluation..."
    cd "$PROJECT"
    "$PYTHON" scripts/evaluate_pipeline.py
    ;;
  kill)
    echo "Killing server on port 8000..."
    lsof -ti:8000 | xargs kill -9 2>/dev/null
    echo "Done."
    ;;
  *)
    echo "Usage: bash run.sh [api|ui|evaluate|kill]"
    echo ""
    echo "  api       Start FastAPI backend on http://127.0.0.1:8000"
    echo "  ui        Start Streamlit UI on http://localhost:8501"
    echo "  evaluate  Run the pipeline evaluation script"
    echo "  kill      Kill the server running on port 8000"
    ;;
esac
