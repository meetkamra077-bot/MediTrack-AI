
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="MediTrack AI",
    page_icon="💊",
    layout="wide"
)

# Load trained ML model
model = joblib.load("meditrack_demand_model.pkl")
feature_names = joblib.load("meditrack_features.pkl")

st.title("💊 MediTrack AI")
st.subheader("AI-Powered Medicine Inventory Optimization")

st.info("Hospital Medicine Demand Forecasting System")

st.sidebar.header("Hospital Details")

hospital = st.sidebar.selectbox(
    "Select Hospital",
    ["Hospital_A", "Hospital_B", "Hospital_C"]
)

medicine = st.sidebar.selectbox(
    "Select Medicine",
    ["MED001", "MED002", "MED003", "MED004"]
)

st.header("Medicine Consumption Details")

previous_day = st.number_input(
    "Previous Day Consumption", min_value=0, value=40
)

previous_week = st.number_input(
    "Consumption 7 Days Ago", min_value=0, value=42
)

weekly_average = st.number_input(
    "Previous 7 Days Average", min_value=0.0, value=40.0
)

if st.button("Predict Medicine Demand"):
    input_data = pd.DataFrame(
        0.0,
        index=[0],
        columns=feature_names
    )

    input_data["previous_day"] = previous_day
    input_data["previous_week"] = previous_week
    input_data["weekly_average"] = weekly_average

    input_data[f"hospital_id_{hospital}"] = 1
    input_data[f"medicine_id_{medicine}"] = 1

    prediction = model.predict(input_data)[0]

    st.success("Demand Prediction Generated!")

    st.metric(
        "Predicted Daily Medicine Demand",
        f"{prediction:.0f} units"
    )

    st.caption(
        "Prediction is based on a prototype trained with synthetic data."
    )
