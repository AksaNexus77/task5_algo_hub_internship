"""
streamlit_app.py
-----------------
Interactive Streamlit frontend for the Crop Recommendation model.

Run:
    streamlit run app/streamlit_app.py
"""

import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import settings
from src.preprocessing import engineer_features  # noqa: E402

st.set_page_config(page_title="Crop Recommendation", page_icon="🌾", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(settings.model_path)
    label_encoder = joblib.load(Path(settings.model_dir) / "label_encoder.joblib")
    with open(settings.metadata_path) as f:
        metadata = json.load(f)
    return model, label_encoder, metadata


model, label_encoder, metadata = load_artifacts()

st.title("Crop Recommendation System")
st.caption(f"AlgoHub Task 5 · Powered by **{metadata['best_model']}** "
           f"(Macro F1 = {metadata['metrics']['f1_macro']:.3f}, "
           f"Accuracy = {metadata['metrics']['accuracy']:.3f})")

with st.form("prediction_form"):
    st.subheader("Soil and Climate Conditions")
    col1, col2 = st.columns(2)

    with col1:
        n_value = st.slider("Nitrogen (N)", 0.0, 150.0, 60.0)
        p_value = st.slider("Phosphorus (P)", 0.0, 150.0, 50.0)
        k_value = st.slider("Potassium (K)", 0.0, 220.0, 50.0)
        temperature = st.slider("Temperature (C)", 5.0, 45.0, 25.0)

    with col2:
        humidity = st.slider("Humidity (%)", 5.0, 100.0, 70.0)
        ph = st.slider("Soil pH", 3.5, 9.5, 6.5, step=0.1)
        rainfall = st.number_input("Rainfall (mm)", 15.0, 300.0, 100.0)

    submitted = st.form_submit_button("Recommend Crop", use_container_width=True)

if submitted:
    input_dict = {
        "N": n_value, "P": p_value, "K": k_value,
        "temperature": temperature, "humidity": humidity, "ph": ph, "rainfall": rainfall,
    }
    df = pd.DataFrame([input_dict])
    df = engineer_features(df)
    probs = model.predict_proba(df)[0]
    top_idx = np.argsort(probs)[::-1][:5]

    top_crop = label_encoder.classes_[top_idx[0]]
    top_confidence = probs[top_idx[0]]

    st.success(f"### Recommended crop: {top_crop.title()} ({top_confidence:.1%} confidence)")

    st.write("Top 5 candidates:")
    for i in top_idx:
        st.write(f"- **{label_encoder.classes_[i].title()}** — {probs[i]:.1%}")

    st.caption("This is a model estimate based on synthetic training data — "
               "for demonstration purposes as part of the AlgoHub ML internship task.")

st.divider()
st.subheader("Model Performance")
metrics = metadata["metrics"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
c2.metric("Precision (macro)", f"{metrics['precision_macro']:.3f}")
c3.metric("Recall (macro)", f"{metrics['recall_macro']:.3f}")
c4.metric("F1 (macro)", f"{metrics['f1_macro']:.3f}")

with st.expander("About this model"):
    st.write(
        f"Trained on a synthetic dataset covering {len(metadata['classes'])} crops, comparing "
        "7 candidate classifiers (Logistic Regression, SVM, Random Forest, Gradient Boosting, "
        "XGBoost, LightGBM, CatBoost), tuned via randomized search with stratified "
        "cross-validation on macro F1."
    )
    st.write("Crops covered: " + ", ".join(c.title() for c in metadata["classes"]))
