"""Streamlit front end for the Wellness Tourism Package purchase predictor."""
import os

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

MODEL_FILE = "best_model.joblib"
HF_USERNAME = os.environ.get("HF_USERNAME", "")
MODEL_REPO = os.environ.get("MODEL_REPO_ID", f"{HF_USERNAME}/tourism-wellness-model")
HF_TOKEN = os.environ.get("HF_TOKEN")
DECISION_THRESHOLD = 0.5

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="🧭", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """Load the model from the container if bundled, otherwise download it from the Hugging Face Hub."""
    if os.path.exists(MODEL_FILE):
        path = MODEL_FILE
    else:
        path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, token=HF_TOKEN)
    return joblib.load(path)


st.title("Wellness Tourism Package Predictor")
st.write(
    "Estimate whether a customer is likely to buy the Wellness Tourism Package "
    "**before** the sales team contacts them."
)

try:
    model = load_model()
except Exception as exc:  # show a clear message in the UI instead of a stack trace
    st.error(f"Could not load the model from '{MODEL_REPO}'. Check HF_USERNAME / MODEL_REPO_ID. Details: {exc}")
    st.stop()

with st.form("customer_form"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", min_value=18, max_value=80, value=36)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        monthly_income = st.number_input("Gross monthly income", min_value=0.0, value=22000.0, step=500.0)
        city_tier = st.selectbox("City tier", [1, 2, 3])
        passport = st.selectbox("Holds a valid passport", [1, 0], format_func=lambda x: "Yes" if x else "No")
        own_car = st.selectbox("Owns a car", [1, 0], format_func=lambda x: "Yes" if x else "No")
        number_of_trips = st.number_input("Trips per year", min_value=1, max_value=30, value=3)
    with right:
        type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
        product_pitched = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        duration_of_pitch = st.number_input("Duration of sales pitch (minutes)", min_value=1, max_value=60, value=15)
        number_of_followups = st.number_input("Number of follow-ups", min_value=1, max_value=10, value=4)
        pitch_score = st.slider("Pitch satisfaction score", min_value=1, max_value=5, value=3)
        number_of_persons = st.number_input("Number of persons visiting", min_value=1, max_value=10, value=2)
        number_of_children = st.number_input("Children below 5 visiting", min_value=0, max_value=5, value=0)
        preferred_star = st.selectbox("Preferred hotel star rating", [3, 4, 5])
    submitted = st.form_submit_button("Predict purchase likelihood", use_container_width=True)

if submitted:
    customer = pd.DataFrame([{
        "Age": age,
        "TypeofContact": type_of_contact,
        "CityTier": city_tier,
        "DurationOfPitch": duration_of_pitch,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": number_of_persons,
        "NumberOfFollowups": number_of_followups,
        "ProductPitched": product_pitched,
        "PreferredPropertyStar": preferred_star,
        "MaritalStatus": marital_status,
        "NumberOfTrips": number_of_trips,
        "Passport": passport,
        "PitchSatisfactionScore": pitch_score,
        "OwnCar": own_car,
        "NumberOfChildrenVisiting": number_of_children,
        "Designation": designation,
        "MonthlyIncome": monthly_income,
    }])
    probability = float(model.predict_proba(customer)[0, 1])
    if probability >= DECISION_THRESHOLD:
        st.success(f"Likely to purchase the Wellness Tourism Package (probability {probability:.0%}). Prioritise this customer.")
    else:
        st.info(f"Unlikely to purchase right now (probability {probability:.0%}).")
    st.caption(f"Decision threshold: {DECISION_THRESHOLD:.0%}. Predictions come from the model registered in {MODEL_REPO}.")
