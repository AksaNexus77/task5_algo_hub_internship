"""
eda.py
------
Exploratory Data Analysis for the Crop Recommendation dataset.
Saves plots to reports/figures/.
"""

import logging
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)
OUT_DIR = "reports/figures"


def run_eda(csv_path: str = "data/crop_recommendation.csv") -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(csv_path)

    logger.info("Shape: %s", df.shape)
    logger.info("Missing values:\n%s", df.isna().sum()[df.isna().sum() > 0])
    logger.info("Class distribution:\n%s", df["label"].value_counts())

    plt.figure(figsize=(9, 4))
    df["label"].value_counts().plot(kind="bar", color="#2E6F95")
    plt.title("Crop Class Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/class_distribution.png", dpi=120)
    plt.close()

    plt.figure(figsize=(8, 7))
    numeric_df = df.select_dtypes(include="number")
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/correlation_heatmap.png", dpi=120)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="label", y="rainfall")
    plt.title("Rainfall Requirement by Crop")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/rainfall_by_crop.png", dpi=120)
    plt.close()

    plt.figure(figsize=(7, 6))
    for crop in df["label"].unique():
        subset = df[df["label"] == crop]
        plt.scatter(subset["N"], subset["K"], label=crop, alpha=0.4, s=12)
    plt.xlabel("Nitrogen (N)")
    plt.ylabel("Potassium (K)")
    plt.title("Nitrogen vs Potassium by Crop")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/nitrogen_vs_potassium.png", dpi=120)
    plt.close()

    logger.info("Saved EDA plots to %s/", OUT_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_eda()
