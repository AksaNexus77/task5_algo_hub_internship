# Crop Recommendation System

A machine learning system that recommends the best crop to plant given soil nutrient levels and climate conditions. Built as Week 5 of the AlgoHub Software House ML Internship Program.

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI-teal.svg)
![Build](https://img.shields.io/badge/CI-passing-brightgreen.svg)

## Overview

This is the first multi-class task in the series — instead of predicting a price or a yes/no outcome, the model picks one crop out of ten based on seven soil and climate readings: nitrogen, phosphorus, potassium, temperature, humidity, pH, and rainfall. It's modeled after the precision-agriculture idea of matching a field's actual measured conditions to whichever crop is agronomically best suited to them, rather than going on habit or guesswork.

No dataset was provided with the task brief, so the project generates a synthetic dataset of 4,000 samples across 10 crops (rice, maize, chickpea, kidney beans, banana, mango, grapes, watermelon, cotton, coffee), each built from a Gaussian cluster centered on that crop's published ideal growing conditions. That gives the classes genuine, learnable structure rather than random noise, while still leaving some realistic overlap — rice and jute-like crops both want humid conditions, for instance.

## Features

- Seven models compared head-to-head: Logistic Regression, SVM, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost — all handling 10-class classification natively
- Hyperparameter tuning via randomized search with stratified cross-validation, scored on macro F1 so every crop class counts equally
- SHAP explainability that averages per-class importances into one global ranking, which is the useful question when there are 10 classes instead of 2
- REST API returning not just the top recommendation but a ranked top-5 with probabilities, since a close second opinion is often useful in practice
- Streamlit dashboard with sliders for every input
- All configuration lives in `.env`, nothing environment-specific is hardcoded
- One-command install and run on Linux, macOS, or Windows, including a plain `run.bat` for anyone working purely in Windows without a shell

## Results

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (OvR) |
|---|---|---|---|---|---|
| LightGBM | 0.9963 | 0.9963 | 0.9963 | 0.9963 | 0.99998 |
| XGBoost | 0.9950 | 0.9951 | 0.9950 | 0.9950 | 0.99997 |
| Logistic Regression | 0.9950 | 0.9951 | 0.9950 | 0.9950 | 0.99998 |
| SVM (RBF) | 0.9950 | 0.9951 | 0.9950 | 0.9950 | 0.99999 |
| CatBoost | 0.9938 | 0.9938 | 0.9938 | 0.9937 | 0.99998 |
| Random Forest | 0.9913 | 0.9913 | 0.9913 | 0.9912 | 0.99995 |
| Gradient Boosting | 0.9900 | 0.9903 | 0.9900 | 0.9901 | 0.99994 |

LightGBM won, but the honest read here is that every model in this table is within about half a percentage point of every other one. That's not a tuning failure — it's a sign that these 10 crop profiles are genuinely well-separated in feature space, the same way the real-world Kaggle crop recommendation dataset this is modeled on is also famously easy to get 99%+ accuracy on. The interesting number in this table isn't the winner, it's the training time: CatBoost and Gradient Boosting each took 6-8 minutes to tune here, against 1 minute or less for LightGBM, XGBoost, Logistic Regression, and SVM, because sklearn's native Gradient Boosting (and to a lesser extent CatBoost's default settings) fit one tree per class per boosting round — with 10 classes that's meaningfully more work for the same result. Full leaderboard with tuned hyperparameters is in `models/leaderboard.csv`.

SHAP backs up the model's reasoning: phosphorus and nitrogen are the two strongest predictors, followed closely by rainfall and potassium — which lines up with how the synthetic crop profiles were actually constructed, and is also consistent with how the real dataset behaves.

## Tech Stack

**Modeling** — scikit-learn, XGBoost, LightGBM, CatBoost, SHAP
**Data** — pandas, NumPy
**API** — FastAPI, Pydantic, Uvicorn
**Frontend** — Streamlit
**Config** — python-dotenv
**Testing** — pytest
**Tooling** — Black, isort, flake8, pre-commit
**Deployment** — Docker, Docker Compose, GitHub Actions

## Installation

### Prerequisites

- Python 3.10 or newer
- pip

### Option A — One-command setup

```bash
git clone <your-repo-url>
cd AlgoHub_Task5_CropRecommendation
./run.sh        # macOS/Linux
run.bat         # Windows — double-click, or run from Command Prompt/PowerShell
```

This creates the virtual environment, installs dependencies, copies `.env.example` to `.env`, trains a model if one doesn't exist yet, and starts the API.

### Option B — Manual setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python run.py pipeline           # generates data, trains, runs SHAP
python run.py api                # http://localhost:8004/docs
```

### Option C — Docker

```bash
docker-compose up --build
# API:       http://localhost:8004/docs
# Streamlit: http://localhost:8505
```

### VS Code

Open the folder and run the "Full Setup" task from the command palette (`Tasks: Run Task`), or use the debug configurations in `.vscode/launch.json` directly.

## Usage

Start the API and send a request:

```bash
curl -X POST http://127.0.0.1:8004/predict \
  -H "Content-Type: application/json" \
  -d '{
    "N": 80, "P": 45, "K": 40, "temperature": 25,
    "humidity": 82, "ph": 6.4, "rainfall": 220
  }'
```

```json
{
  "recommended_crop": "rice",
  "confidence": 1.0,
  "top_5": [
    {"crop": "rice", "probability": 1.0},
    {"crop": "coffee", "probability": 0.0},
    {"crop": "banana", "probability": 0.0},
    {"crop": "grapes", "probability": 0.0},
    {"crop": "chickpea", "probability": 0.0}
  ],
  "model_used": "LightGBM"
}
```

That input is high nitrogen, warm temperature, high humidity, and heavy rainfall — textbook rice-growing conditions — and the model recognizes it without hesitation.

## Project Structure

```
AlgoHub_Task5_CropRecommendation/
├── config/settings.py         # all environment-driven configuration
├── src/
│   ├── generate_data.py       # synthetic dataset generator (10 crop profiles)
│   ├── preprocessing.py       # feature engineering + pipeline
│   ├── eda.py                  # exploratory analysis, saves plots
│   ├── train.py                # trains and tunes all 7 models
│   └── explain.py              # SHAP explainability (multi-class aware)
├── api/main.py                 # FastAPI backend
├── app/streamlit_app.py        # Streamlit frontend
├── models/                     # trained model, label encoder, leaderboard
├── reports/figures/              # EDA and SHAP plots
├── tests/test_pipeline.py        # 11 tests
├── .vscode/                      # tasks, launch configs, settings
├── run.py / run.sh / run.bat     # entry points
└── docker-compose.yml
```

## API Reference

Full interactive docs at `/docs` once the server is running.

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/model-info` | Best model name, metrics, and the list of crop classes |
| POST | `/predict` | Single soil/climate reading, returns top crop + top-5 ranking |
| POST | `/predict-batch` | Batch predictions |

## Testing

```bash
pytest tests/ -v
```

11 tests covering data generation (including a check that all 10 crops actually show up), feature engineering, model artifact integrity, and every API endpoint.

## What I Learned

This was the first task where every model scored within half a point of each other, and the temptation was to just report the winner and move on. What actually turned out to be worth writing down was the training-time spread — CatBoost and sklearn's Gradient Boosting took 6-8 minutes each to tune here, while LightGBM and XGBoost finished in under a minute, for statistically indistinguishable results. That's a direct consequence of how native multi-class boosting works (one tree per class per round adds up fast with 10 classes), and it's the kind of thing that matters a lot more once a dataset gets bigger or a project needs to retrain regularly — the "best" model on paper isn't always the one worth deploying if a nearly-identical alternative trains eight times faster.

Building the top-5 ranking into the API response instead of just returning a single label was also a small decision that made the output feel more like something a farmer or agronomist could actually use — a confident top pick with reasonable runners-up is more honest than a single number pretending there's no ambiguity.

## Roadmap

- Add a fertilizer-adjustment suggestion alongside the crop recommendation (ties into Week 6 of this internship)
- Support user-uploaded soil test CSVs for batch recommendations
- Add confidence calibration so probabilities are more directly interpretable
- Extend the crop list beyond the current 10

## Contributing

See `CONTRIBUTING.md`.

## Security

See `SECURITY.md` — please don't open a public issue for anything security-related.

## License

MIT — see `LICENSE`.

## Author

Akbar Ali
BCS Artificial Intelligence student, Abdul Wali Khan University Mardan
General Secretary, IEEE AWKUM Student Branch · Founding Campus Ambassador, Afrium

akbaralillc02@gmail.com
