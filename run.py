"""
run.py
------
Single entry point for the Crop Recommendation project. Runs the full
pipeline end-to-end (data generation -> EDA -> training -> SHAP), or
launches a specific service, depending on the subcommand given.

Usage:
    python run.py pipeline          # data -> EDA -> train -> explain
    python run.py api               # start the FastAPI server
    python run.py app                # start the Streamlit app
    python run.py test               # run the test suite
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from config.settings import settings

logger = logging.getLogger(__name__)


def run_pipeline() -> None:
    from src.generate_data import generate_crop_data
    from src.eda import run_eda
    from src.train import run_training
    from src.explain import run_shap_analysis

    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.model_dir).mkdir(parents=True, exist_ok=True)

    logger.info("Step 1/4: Generating synthetic dataset...")
    df = generate_crop_data(n_samples=settings.synthetic_sample_size)
    df.to_csv(settings.dataset_path, index=False)

    logger.info("Step 2/4: Running EDA...")
    run_eda(str(settings.dataset_path))

    logger.info("Step 3/4: Training and tuning models...")
    run_training(str(settings.dataset_path))

    logger.info("Step 4/4: Generating SHAP explainability report...")
    run_shap_analysis()

    logger.info("Pipeline complete. Model saved to %s", settings.model_path)


def run_api() -> None:
    subprocess.run([
        sys.executable, "-m", "uvicorn", "api.main:app",
        "--host", settings.api_host, "--port", str(settings.api_port),
        *(["--reload"] if settings.api_reload else []),
    ], check=True)


def run_app() -> None:
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
        "--server.port", str(settings.streamlit_port),
    ], check=True)


def run_tests() -> None:
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], check=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="AlgoHub Task 5 — Crop Recommendation")
    parser.add_argument(
        "command", choices=["pipeline", "api", "app", "test"],
        help="Which part of the project to run",
    )
    args = parser.parse_args()

    dispatch = {
        "pipeline": run_pipeline,
        "api": run_api,
        "app": run_app,
        "test": run_tests,
    }
    dispatch[args.command]()


if __name__ == "__main__":
    main()
