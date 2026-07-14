"""
generate_data.py
-----------------
Generates a realistic synthetic crop recommendation dataset for the
Crop Recommendation task (AlgoHub ML Internship - Task 5).

Target: crop (multi-class), predicted from soil nutrients (N, P, K) and
climate conditions (temperature, humidity, pH, rainfall) — modeled after
the well-known Kaggle "Crop Recommendation Dataset" used in precision
agriculture.

Each crop is generated from its own realistic agronomic profile (a
Gaussian cluster in feature space centered on published ideal growing
conditions), then all crops are combined and shuffled. This produces a
multi-class dataset with genuine, learnable structure rather than random
noise, while still leaving some class overlap (e.g. rice and jute both
like humid conditions) so the problem isn't trivially separable.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RANDOM_SEED = 42

# Each crop's agronomic profile: (N, P, K, temperature, humidity, pH, rainfall)
# expressed as (mean, std) pairs, loosely based on published ideal growing
# ranges for each crop.
CROP_PROFILES = {
    "rice": {
        "N": (80, 12), "P": (45, 10), "K": (40, 8),
        "temperature": (25, 2.5), "humidity": (82, 5), "ph": (6.4, 0.5), "rainfall": (220, 30),
    },
    "maize": {
        "N": (75, 15), "P": (48, 10), "K": (18, 6),
        "temperature": (24, 3), "humidity": (63, 8), "ph": (6.2, 0.5), "rainfall": (85, 20),
    },
    "chickpea": {
        "N": (22, 8), "P": (65, 10), "K": (80, 10),
        "temperature": (19, 3), "humidity": (16, 5), "ph": (7.2, 0.5), "rainfall": (75, 15),
    },
    "kidneybeans": {
        "N": (20, 6), "P": (65, 8), "K": (20, 6),
        "temperature": (18, 2.5), "humidity": (21, 5), "ph": (5.8, 0.4), "rainfall": (105, 15),
    },
    "banana": {
        "N": (100, 10), "P": (82, 10), "K": (50, 8),
        "temperature": (27, 2), "humidity": (80, 5), "ph": (6.0, 0.4), "rainfall": (105, 15),
    },
    "mango": {
        "N": (20, 8), "P": (27, 8), "K": (30, 8),
        "temperature": (31, 2.5), "humidity": (50, 8), "ph": (5.7, 0.5), "rainfall": (95, 20),
    },
    "grapes": {
        "N": (18, 6), "P": (130, 12), "K": (200, 15),
        "temperature": (24, 2.5), "humidity": (82, 5), "ph": (6.0, 0.4), "rainfall": (70, 12),
    },
    "watermelon": {
        "N": (100, 10), "P": (17, 6), "K": (50, 8),
        "temperature": (25, 2.5), "humidity": (85, 5), "ph": (6.5, 0.4), "rainfall": (50, 12),
    },
    "cotton": {
        "N": (118, 12), "P": (46, 8), "K": (20, 6),
        "temperature": (24, 2.5), "humidity": (80, 6), "ph": (6.9, 0.4), "rainfall": (80, 15),
    },
    "coffee": {
        "N": (100, 10), "P": (18, 6), "K": (30, 8),
        "temperature": (25, 2), "humidity": (58, 8), "ph": (6.8, 0.4), "rainfall": (160, 20),
    },
}

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def generate_crop_data(n_samples: int = 4000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    crops = list(CROP_PROFILES.keys())
    per_crop = n_samples // len(crops)

    rows = []
    for crop in crops:
        profile = CROP_PROFILES[crop]
        crop_data = {
            feature: rng.normal(mean, std, per_crop)
            for feature, (mean, std) in profile.items()
        }
        crop_df = pd.DataFrame(crop_data)
        crop_df["label"] = crop
        rows.append(crop_df)

    df = pd.concat(rows, ignore_index=True)

    # Clip to physically plausible ranges
    df["N"] = df["N"].clip(0, 150)
    df["P"] = df["P"].clip(0, 200)
    df["K"] = df["K"].clip(0, 220)
    df["temperature"] = df["temperature"].clip(5, 45)
    df["humidity"] = df["humidity"].clip(5, 100)
    df["ph"] = df["ph"].clip(3.5, 9.5)
    df["rainfall"] = df["rainfall"].clip(15, 300)

    # Shuffle rows so classes aren't grouped together
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Round to realistic measurement precision
    for col in ["N", "P", "K"]:
        df[col] = df[col].round(0)
    for col in ["temperature", "humidity", "ph", "rainfall"]:
        df[col] = df[col].round(2)

    # Inject missing values (realistic sensor/lab-reading gaps)
    n_total = len(df)
    for col in ["humidity", "ph", "rainfall"]:
        miss_idx = rng.choice(n_total, size=int(0.02 * n_total), replace=False)
        df.loc[miss_idx, col] = np.nan

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    dataset = generate_crop_data()
    dataset.to_csv("data/crop_recommendation.csv", index=False)
    logger.info("Generated data/crop_recommendation.csv with shape %s", dataset.shape)
    logger.info("Class distribution:\n%s", dataset["label"].value_counts())
