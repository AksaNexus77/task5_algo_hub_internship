#!/usr/bin/env bash
# run.sh — one-command setup and run for macOS/Linux.
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

echo "Installing dependencies..."
./.venv/bin/pip install --upgrade pip -q
./.venv/bin/pip install -r requirements.txt -q

if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "Created .env from .env.example"
fi

if [ ! -f "models/best_model.joblib" ]; then
    echo "No trained model found — running the full pipeline..."
    ./.venv/bin/python run.py pipeline
fi

echo "Starting the API server..."
./.venv/bin/python run.py api
