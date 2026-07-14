# Changelog

All notable changes to this project are documented here.
Format follows Keep a Changelog (keepachangelog.com/en/1.1.0/).

## [1.0.0] - 2026-07-13

### Added
- Synthetic crop recommendation dataset generator (`src/generate_data.py`)
  covering 10 crops, each built from a realistic agronomic profile
  (Gaussian cluster over N, P, K, temperature, humidity, pH, rainfall)
  with injected missing values.
- Feature engineering: NPK ratio, temperature-humidity index
  (`src/preprocessing.py`).
- EDA module producing 4 diagnostic plots, including a per-crop
  nitrogen-vs-potassium scatter (`src/eda.py`).
- Multi-class training pipeline comparing 7 classifiers (Logistic
  Regression, SVM, Random Forest, Gradient Boosting, XGBoost, LightGBM,
  CatBoost) with `RandomizedSearchCV` tuning, stratified cross-validation,
  and macro-F1 based model selection (`src/train.py`).
- SHAP explainability that averages per-class SHAP values into one global
  importance ranking, since this is a 10-class problem
  (`src/explain.py`).
- FastAPI backend returning the top recommended crop plus a top-5 ranked
  list with probabilities (`api/main.py`).
- Streamlit interactive frontend (`app/streamlit_app.py`).
- Centralized, env-driven configuration module (`config/settings.py`).
- Test suite covering data generation, preprocessing, model artifacts, and
  API endpoints (`tests/test_pipeline.py`).
- VS Code auto-run configuration, `run.py` / `run.sh` / `run.bat` entry
  points, and a `Makefile`.
- Docker and Docker Compose support for API + Streamlit.
- GitHub Actions CI workflow, pre-commit hooks, and standard OSS project
  docs (LICENSE, CONTRIBUTING, SECURITY, CODE_OF_CONDUCT).

### Notes
- No real dataset was provided with the task brief; a synthetic dataset was
  generated to keep the pipeline fully reproducible offline. Each crop's
  profile is loosely based on published ideal growing conditions, so the
  classes are realistically separable rather than random.
