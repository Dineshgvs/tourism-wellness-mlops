"""Streamlit app: predicts whether a customer will buy the Wellness Tourism Package.

The model and its metadata are downloaded from the Hugging Face Model Hub. Set the MODEL_REPO
environment variable (or the Streamlit secret of the same name) to your model repository.
If the model files sit next to this script, they are used instead (handy for local testing).
"""
import json
import os

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

MODEL_REPO = os.getenv("MODEL_REPO", "DineshGvs/tourism-wellness-model")
MODEL_FILE = "best_tourism_model_v1.joblib"
METADATA_FILE = "app_metadata.json"

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="🧳", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    if os.path.exists(MODEL_FILE) and os.path.exists(METADATA_FILE):
        model_path, meta_path = MODEL_FILE, METADATA_FILE
    else:
        model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
        meta_path = hf_hub_download(repo_id=MODEL_REPO, filename=METADATA_FILE)
    with open(meta_path) as f:
        meta = json.load(f)
    return joblib.load(model_path), meta


try:
    model, meta = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the model from '{MODEL_REPO}'. Check the MODEL_REPO setting and that the "
             f"model repository is public. Details: {exc}")
    st.stop()

threshold = meta.get("threshold", 0.45)

st.title("🧳 Wellness Tourism Package: Purchase Predictor")
st.write("Enter the customer and pitch details below to estimate whether the customer is likely "
         "to purchase the **Wellness Tourism Package** before the sales team makes contact.")


def numeric_input(col, spec):
    lo, hi, med = spec["min"], spec["max"], spec["median"]
    if col in ("Passport", "OwnCar"):
        return 1 if st.selectbox(col, ["No", "Yes"]) == "Yes" else 0
    if spec["is_int"]:
        lo, hi = int(lo), int(hi)
        if hi - lo <= 10:
            options = list(range(lo, hi + 1))
            default = min(options, key=lambda o: abs(o - med))
            return st.selectbox(col, options, index=options.index(default))
        return st.number_input(col, min_value=lo, max_value=hi * 2, value=int(round(med)), step=1)
    return st.number_input(col, min_value=float(lo), max_value=float(hi) * 2,
                           value=float(med), step=500.0 if hi > 1000 else 1.0)


cat_cols = list(meta["categorical"].keys())
num_cols = list(meta["numeric"].keys())
inputs = {}

left, right = st.columns(2)
with left:
    st.subheader("Customer details")
    for col in ["Age", "Gender", "MaritalStatus", "Occupation", "Designation", "MonthlyIncome",
                "CityTier", "Passport", "OwnCar", "NumberOfPersonVisiting",
                "NumberOfChildrenVisiting", "NumberOfTrips", "PreferredPropertyStar"]:
        if col in meta["categorical"]:
            inputs[col] = st.selectbox(col, meta["categorical"][col])
        elif col in meta["numeric"]:
            inputs[col] = numeric_input(col, meta["numeric"][col])
with right:
    st.subheader("Interaction details")
    for col in ["TypeofContact", "ProductPitched", "DurationOfPitch",
                "NumberOfFollowups", "PitchSatisfactionScore"]:
        if col in meta["categorical"]:
            inputs[col] = st.selectbox(col, meta["categorical"][col])
        elif col in meta["numeric"]:
            inputs[col] = numeric_input(col, meta["numeric"][col])

if st.button("Predict purchase likelihood", type="primary"):
    input_df = pd.DataFrame([inputs])[cat_cols + num_cols]
    proba = float(model.predict_proba(input_df)[0, 1])
    st.metric("Purchase probability", f"{proba:.1%}")
    st.progress(min(max(proba, 0.0), 1.0))
    if proba >= threshold:
        st.success(f"Likely to purchase (probability {proba:.1%} is at or above the {threshold:.2f} threshold). "
                   "Prioritise this customer for the Wellness Tourism Package campaign.")
    else:
        st.warning(f"Unlikely to purchase (probability {proba:.1%} is below the {threshold:.2f} threshold). "
                   "Consider a different package or a lower-priority follow-up.")
