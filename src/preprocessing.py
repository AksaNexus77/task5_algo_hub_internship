"""
preprocessing.py
-----------------
Cleaning, feature engineering, and sklearn Pipeline/ColumnTransformer
construction for the Crop Recommendation task.

Unlike Tasks 3-4, this dataset has no categorical features — everything
is a numeric soil/climate reading. The pipeline still uses a
ColumnTransformer for consistency and to make imputation/scaling explicit.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES = [
    "N", "P", "K", "temperature", "humidity", "ph", "rainfall",
    "npk_ratio", "temp_humidity_index",
]
TARGET = "label"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived agronomic indicators used by real fertility indices."""
    df = df.copy()
    df["npk_ratio"] = (df["N"] + df["P"]) / (df["K"] + 1)
    df["temp_humidity_index"] = df["temperature"] * (df["humidity"].fillna(df["humidity"].median()) / 100)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
    ])
    return preprocessor


def load_and_prepare(csv_path: str = "data/crop_recommendation.csv"):
    df = pd.read_csv(csv_path)
    df = engineer_features(df)
    X = df[NUMERIC_FEATURES]
    y = df[TARGET]
    return X, y, df
