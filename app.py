import streamlit as st
import numpy as np
import pickle

# =========================
# LOAD MODEL + SCALER
# =========================
model  = pickle.load(open("rainfall_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl",         "rb"))

# =========================
# UI CONFIG
# =========================
st.set_page_config(page_title="Rainfall Prediction", layout="centered")
st.title("🌧️ Rainfall Prediction App")
st.write("Enter weather parameters to predict rainfall")
st.info("Model Used: HistGradientBoosting ")

# =========================
# INPUTS  (match train_model.py features exactly)
# =========================
st.subheader("☀️ Solar & Atmospheric")
ALLSKY_SFC_SW_DWN = st.number_input("Solar Radiation DWN (MJ/m²/day)", 0.0, 50.0, 18.0)

st.subheader("🌡️ Temperature")
T2M     = st.number_input("Temperature at 2m (°C)",     -10.0, 50.0, 27.0)
T2M_MIN = st.number_input("Min Temperature (°C)",        -10.0, 50.0, 24.0)
T2M_MAX = st.number_input("Max Temperature (°C)",        -10.0, 50.0, 31.0)

st.subheader("💧 Humidity & Wind")
QV2M  = st.number_input("Specific Humidity (g/kg)",  0.0, 50.0,  18.0)
RH2M  = st.number_input("Relative Humidity (%)",     0.0, 100.0, 75.0)
WS2M  = st.number_input("Wind Speed (m/s)",          0.0, 20.0,   2.5)

st.subheader("🌱 Soil")
GWETTOP = st.number_input("Soil Wetness (0–1)", 0.0, 1.0, 0.6)

st.subheader("📅 Date")
DOY = st.number_input("Day of Year (1–365)", 1, 365, 150)

st.subheader("🌧️ Previous Rainfall (mm) — enter 0 if unknown")
rain_lag1  = st.number_input("Yesterday's Rainfall (lag 1)",        0.0, 300.0, 1.0)
rain_lag2  = st.number_input("2 days ago Rainfall (lag 2)",         0.0, 300.0, 1.0)
rain_lag3  = st.number_input("3 days ago Rainfall (lag 3)",         0.0, 300.0, 1.0)
rain_lag5  = st.number_input("5 days ago Rainfall (lag 5)",         0.0, 300.0, 1.0)
rain_lag7  = st.number_input("7 days ago Rainfall (lag 7)",         0.0, 300.0, 1.0)
rain_roll3  = st.number_input("3-day Rolling Avg Rainfall",         0.0, 300.0, 1.0)
rain_roll5  = st.number_input("5-day Rolling Avg Rainfall",         0.0, 300.0, 1.0)
rain_roll7  = st.number_input("7-day Rolling Avg Rainfall",         0.0, 300.0, 1.0)
rain_roll14 = st.number_input("14-day Rolling Avg Rainfall",        0.0, 300.0, 1.0)

# =========================
# VALIDATION
# =========================
if RH2M < 0 or RH2M > 100:
    st.error("❌ Humidity must be between 0 and 100")

if T2M_MIN > T2M_MAX:
    st.error("❌ Min Temperature cannot be greater than Max Temperature")

# =========================
# PREDICTION
# =========================
if st.button("🌧️ Predict Rainfall"):

    # ===== FEATURE ENGINEERING (must match train_model.py exactly) =====
    SIN_DOY      = np.sin(2 * np.pi * DOY / 365)
    COS_DOY      = np.cos(2 * np.pi * DOY / 365)
    TEMP_RANGE   = T2M_MAX - T2M_MIN
    TEMP_HUMIDITY = T2M  * RH2M
    HUMIDITY_WIND = RH2M * WS2M
    TEMP_WIND     = T2M  * WS2M

    # ===== INPUT VECTOR — same order as features list in train_model.py =====
    # features = [
    #   'ALLSKY_SFC_SW_DWN',
    #   'T2M', 'T2M_MIN', 'T2M_MAX',
    #   'QV2M', 'RH2M', 'WS2M', 'GWETTOP',
    #   'SIN_DOY', 'COS_DOY',
    #   'TEMP_RANGE',
    #   'TEMP_HUMIDITY', 'HUMIDITY_WIND', 'TEMP_WIND',
    #   'rain_lag1', 'rain_lag2', 'rain_lag3',
    #   'rain_lag5', 'rain_lag7',
    #   'rain_roll3', 'rain_roll5',
    #   'rain_roll7', 'rain_roll14'
    # ]
    data = np.array([[
        ALLSKY_SFC_SW_DWN,
        T2M, T2M_MIN, T2M_MAX,
        QV2M, RH2M, WS2M, GWETTOP,
        SIN_DOY, COS_DOY,
        TEMP_RANGE,
        TEMP_HUMIDITY, HUMIDITY_WIND, TEMP_WIND,
        rain_lag1, rain_lag2, rain_lag3,
        rain_lag5, rain_lag7,
        rain_roll3, rain_roll5,
        rain_roll7, rain_roll14
    ]])

    # Scale
    data = scaler.transform(data)

    # Predict (model trained on log1p target, so reverse with expm1)
    prediction = np.expm1(model.predict(data)[0])
    prediction = max(0.0, prediction)   # clip negatives

    # ===== CATEGORY =====
    if prediction < 1:
        category = "No Rain / Very Light Rain 🌤️"
    elif prediction < 5:
        category = "Light Rain 🌦️"
    elif prediction < 15:
        category = "Moderate Rain 🌧️"
    elif prediction < 50:
        category = "Heavy Rain ⛈️"
    else:
        category = "Extreme / Monsoon Rain 🌊"

    # ===== OUTPUT =====
    st.success(f"🌧️ Predicted Rainfall: **{prediction:.2f} mm**")
    st.write(f"### Category: {category}")