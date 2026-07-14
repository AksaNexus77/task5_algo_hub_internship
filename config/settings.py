"""
settings.py
-----------
Centralized application configuration. Values are loaded from environment
variables (via a .env file in development) with sane defaults, so nothing
sensitive or environment-specific is hardcoded into the codebase.

Usage:
    from config.settings import settings
    print(settings.api_port)
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _get_bool(key: str, default: bool) -> bool:
    value = os.getenv(key)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _get_int(key: str, default: int) -> int:
    value = os.getenv(key)
    return int(value) if value else default


def _get_float(key: str, default: float) -> float:
    value = os.getenv(key)
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    # API server
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _get_int("API_PORT", 8004))
    api_reload: bool = field(default_factory=lambda: _get_bool("API_RELOAD", True))
    api_log_level: str = field(default_factory=lambda: os.getenv("API_LOG_LEVEL", "info"))

    # Streamlit
    streamlit_port: int = field(default_factory=lambda: _get_int("STREAMLIT_PORT", 8505))

    # Model artifacts
    model_dir: str = field(default_factory=lambda: os.getenv("MODEL_DIR", "models"))
    best_model_filename: str = field(
        default_factory=lambda: os.getenv("BEST_MODEL_FILENAME", "best_model.joblib")
    )
    metadata_filename: str = field(
        default_factory=lambda: os.getenv("METADATA_FILENAME", "metadata.json")
    )

    # Training
    random_seed: int = field(default_factory=lambda: _get_int("RANDOM_SEED", 42))
    train_test_split_ratio: float = field(
        default_factory=lambda: _get_float("TRAIN_TEST_SPLIT_RATIO", 0.2)
    )
    hyperparam_search_iter: int = field(
        default_factory=lambda: _get_int("HYPERPARAM_SEARCH_ITER", 8)
    )
    cv_folds: int = field(default_factory=lambda: _get_int("CV_FOLDS", 3))

    # Data
    data_dir: str = field(default_factory=lambda: os.getenv("DATA_DIR", "data"))
    dataset_filename: str = field(
        default_factory=lambda: os.getenv("DATASET_FILENAME", "crop_recommendation.csv")
    )
    synthetic_sample_size: int = field(
        default_factory=lambda: _get_int("SYNTHETIC_SAMPLE_SIZE", 4000)
    )

    # Misc
    environment: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))

    @property
    def model_path(self) -> Path:
        return PROJECT_ROOT / self.model_dir / self.best_model_filename

    @property
    def metadata_path(self) -> Path:
        return PROJECT_ROOT / self.model_dir / self.metadata_filename

    @property
    def dataset_path(self) -> Path:
        return PROJECT_ROOT / self.data_dir / self.dataset_filename

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


settings = Settings()
