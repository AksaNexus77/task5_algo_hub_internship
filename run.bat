@echo off
REM run.bat — one-command setup and run for Windows.
REM Double-click this file, or run it from Command Prompt / PowerShell.

cd /d "%~dp0"

if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Installing dependencies...
.venv\Scripts\pip install --upgrade pip -q
.venv\Scripts\pip install -r requirements.txt -q

if not exist ".env" (
    copy .env.example .env
    echo Created .env from .env.example
)

if not exist "models\best_model.joblib" (
    echo No trained model found — running the full pipeline...
    .venv\Scripts\python run.py pipeline
)

echo Starting the API server...
.venv\Scripts\python run.py api
