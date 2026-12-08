
import streamlit as st
import pandas as pd
import joblib
import gdown
import os

st.set_page_config(
    page_title="Smart Air Quality System",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Smart Air Quality Prediction System")
st.write("Predict air quality and receive health advisories.")

MODEL_ID = "11B3bzBf1j94YqgVy_R_ou43BAIUKzkbh"
FEATURES_ID = "1P4puYqWumA1FIvcVQioZEQ1626NDWCnj"

@st.cache_resource
def load_model():
    gdown.download(
        id=MODEL_ID,
        output="air_quality_model.pkl",
        quiet=False
    )

    gdown.download(
        id=FEATURES_ID,
        output="air_quality_features.pkl",
        quiet=False
    )

    model = joblib.load("air_quality_model.pkl")
    features = joblib.load("air_quality_features.pkl")

    return model, features

try:
    model, features = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

st.subheader("Enter Air Quality Parameters")

values = {}

for feature in features:
    if feature.lower() == "city":
        values[feature] = st.text_input("City", "Delhi")
    else:
        values[feature] = st.number_input(
            feature,
            min_value=0.0,
            value=0.0,
            step=1.0
        )

if st.button("Predict AQI"):
    data = pd.DataFrame([values])

    try:
        aqi = max(0, round(float(model.predict(data)[0])))

        st.metric("Predicted AQI", aqi)

        if aqi <= 50:
            category = "Good"
            advice = "Air quality is good. Enjoy normal outdoor activities."
        elif aqi <= 100:
            category = "Satisfactory"
            advice = "Sensitive individuals should take care during prolonged outdoor activity."
        elif aqi <= 200:
            category = "Moderate"
            advice = "People with respiratory conditions should limit prolonged outdoor exertion."
        elif aqi <= 300:
            category = "Poor"
            advice = "Reduce prolonged outdoor activities."
        elif aqi <= 400:
            category = "Very Poor"
            advice = "Avoid prolonged outdoor exertion."
        else:
            category = "Severe"
            advice = "Avoid outdoor exertion and follow local health advisories."

        st.subheader("Air Quality: " + category)
        st.info(advice)

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.caption("Smart Air Quality Prediction and Health Advisory System")
