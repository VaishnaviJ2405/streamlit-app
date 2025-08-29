import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Page config must be first Streamlit command ---
st.set_page_config(page_title="Poverty Risk Prediction", layout="centered")

# --- Load model ---
model = joblib.load("poverty_model.pkl")

# --- Show model info in sidebar ---
st.sidebar.write("Model expects features:", model.n_features_in_)
if hasattr(model, "feature_names_in_"):
    st.sidebar.write("Model features:", list(model.feature_names_in_))

# --- Define features (should match training notebook) ---
selected_features = [
    "cooking_fuel",
    "housing_condition",
    "vehicle_ownership",
    "community_category",
    "refrigerator_ownership",
    "education_years",
    "sanitation_access"
]

# --- App title ---
st.title("🌍 Socio-Economic Poverty Risk Prediction")
st.write("Predict poverty level based on key socio-economic indicators (aligned with **SDG Goal 1: No Poverty**).")

# --- User Inputs ---
st.subheader("Enter Household Information:")

cooking_fuel = st.selectbox("Cooking Fuel", ["Clean Fuel", "Unclean Fuel"])
housing_condition = st.selectbox("Housing Condition", ["Pucca", "Semi-Pucca", "Kuccha"])
vehicle_ownership = st.selectbox("Vehicle Ownership", ["Yes", "No"])
community_category = st.selectbox("Community Category", ["SC", "ST", "OBC", "General"])
refrigerator_ownership = st.selectbox("Refrigerator Ownership", ["Yes", "No"])
education_years = st.slider("Average Years of Schooling (Women ≥10 Years)", 0, 20, 5)
sanitation_access = st.selectbox("Sanitation Access", ["Yes", "No"])

# --- Encode categorical inputs ---
def encode_inputs():
    return [
        1 if cooking_fuel == "Clean Fuel" else 0,
        {"Pucca": 2, "Semi-Pucca": 1, "Kuccha": 0}[housing_condition],
        1 if vehicle_ownership == "Yes" else 0,
        {"SC": 0, "ST": 1, "OBC": 2, "General": 3}[community_category],
        1 if refrigerator_ownership == "Yes" else 0,
        education_years,
        1 if sanitation_access == "Yes" else 0
    ]

# --- Prediction ---
if st.button("🔍 Predict Poverty Risk"):
    input_data = np.array(encode_inputs()).reshape(1, -1)

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    st.subheader("📊 Prediction Result:")
    if prediction == 0:
        st.success("Predicted Poverty Class: **Low Risk** 🟢")
    elif prediction == 1:
        st.warning("Predicted Poverty Class: **Medium Risk** 🟡")
    else:
        st.error("Predicted Poverty Class: **High Risk** 🔴")

    # --- Probability Bar Chart ---
    st.subheader("Prediction Probabilities:")
    prob_df = pd.DataFrame({
        "Poverty Class": ["Low Risk", "Medium Risk", "High Risk"],
        "Probability": probabilities
    })
    st.bar_chart(prob_df.set_index("Poverty Class"))
