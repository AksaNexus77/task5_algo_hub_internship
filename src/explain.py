"""
explain.py
----------
SHAP explainability for the best trained crop recommendation classifier.

Multi-class SHAP produces one set of values per class. Rather than pick a
single arbitrary class, this script averages the absolute SHAP values
across all classes to get one global feature-importance ranking (which
feature matters most when distinguishing crops overall), which is the
useful question for a recommendation system with 10 target classes.
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
OUT_DIR = "reports/figures"
TREE_MODELS = ("RandomForestClassifier", "GradientBoostingClassifier",
               "XGBClassifier", "LGBMClassifier", "CatBoostClassifier")


def run_shap_analysis() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    pipe = joblib.load("models/best_model.joblib")
    label_encoder = joblib.load("models/label_encoder.joblib")
    X_test = pd.read_csv("models/X_test.csv")

    preprocessor = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]

    X_test_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    model_type = type(model).__name__
    sample_size = 300 if model_type in TREE_MODELS else 60
    sample = X_test_transformed[:sample_size]
    if hasattr(sample, "toarray"):
        sample = sample.toarray()

    if model_type in TREE_MODELS:
        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(sample)
        # Multi-class tree models return a list of arrays, one per class
        if isinstance(raw_shap, list):
            mean_abs_per_class = [np.abs(sv).mean(axis=0) for sv in raw_shap]
        else:
            mean_abs_per_class = [np.abs(raw_shap[:, :, c]).mean(axis=0) for c in range(raw_shap.shape[2])]
    else:
        background = sample[:20]
        n_classes = len(label_encoder.classes_)
        mean_abs_per_class = []
        for class_idx in range(n_classes):
            explainer = shap.Explainer(lambda x, c=class_idx: model.predict_proba(x)[:, c], background)
            sv = explainer(sample).values
            mean_abs_per_class.append(np.abs(sv).mean(axis=0))

    mean_abs_shap = np.mean(mean_abs_per_class, axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names, "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv("models/shap_feature_importance.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.barh(importance_df["feature"][::-1], importance_df["mean_abs_shap"][::-1], color="#2E6F95")
    plt.xlabel("Mean |SHAP value| (averaged across all crop classes)")
    plt.title("Global Feature Importance — Crop Recommendation")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/shap_importance_bar.png", dpi=120, bbox_inches="tight")
    plt.close()

    logger.info("Model type: %s", model_type)
    logger.info("Top features by SHAP importance:\n%s", importance_df.to_string(index=False))
    logger.info("Saved SHAP plot to %s/", OUT_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_shap_analysis()
