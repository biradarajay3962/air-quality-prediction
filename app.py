
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Air Quality Prediction",
    page_icon="🌍",
    layout="wide"
)

# Load trained ML model
@st.cache_resource
def load_model():
    package = joblib.load("pm25_model.joblib")
    return package["model"], package["features"]

try:
    model, features = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# Header
st.title("🌍 Air Quality Analysis & Prediction")
st.caption("Bengaluru | Peenya CPCB Monitoring Station | 2024–2025")

st.info(
    "This application analyzes historical air quality data "
    "and predicts PM2.5 concentration one hour ahead."
)

# Sidebar navigation
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "PM2.5 Prediction", "Data Analysis", "Model Performance"]
)

# Dashboard
if page == "Dashboard":

    st.header("Air Quality Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Average PM2.5", "28.37 µg/m³")
    col2.metric("Maximum PM2.5", "226.85 µg/m³")
    col3.metric("Minimum PM2.5", "0.01 µg/m³")

    st.subheader("Project Overview")

    st.write("""
    - **Location:** Peenya, Bengaluru
    - **Data source:** CPCB monitoring station dataset
    - **Prediction target:** PM2.5 concentration
    - **Forecast horizon:** One hour ahead
    - **Machine learning model:** Improved Linear Regression
    """)

    st.warning(
        "These summary statistics describe the project dataset. "
        "They are not live air-quality readings."
    )

# Prediction
elif page == "PM2.5 Prediction":

    st.header("One-Hour-Ahead PM2.5 Prediction")

    st.write(
        "Enter the latest PM2.5 reading and the three previous "
        "15-minute readings."
    )

    col1, col2 = st.columns(2)

    with col1:
        current = st.number_input(
            "Current PM2.5 (µg/m³)",
            min_value=0.0,
            value=25.0
        )

        lag1 = st.number_input(
            "PM2.5 15 minutes ago",
            min_value=0.0,
            value=24.0
        )

    with col2:
        lag2 = st.number_input(
            "PM2.5 30 minutes ago",
            min_value=0.0,
            value=23.0
        )

        lag3 = st.number_input(
            "PM2.5 45 minutes ago",
            min_value=0.0,
            value=22.0
        )

    prediction_date = st.date_input("Current observation date")
    prediction_time = st.time_input(
        "Current observation time",
        value=pd.Timestamp("12:00").time()
    )

    if st.button("Predict PM2.5", type="primary"):

        readings = pd.Series([current, lag1, lag2, lag3])

        recent_mean = readings.mean()
        recent_std = readings.std()

        prediction_month = prediction_date.month
        prediction_hour = prediction_time.hour

        input_data = pd.DataFrame([{
            "PM2.5 (µg/m³)": current,
            "PM2.5_Lag_1": lag1,
            "PM2.5_Lag_2": lag2,
            "PM2.5_Lag_3": lag3,
            "Month": prediction_month,
            "Hour": prediction_hour,
            "Recent_Mean": recent_mean,
            "Recent_Std": recent_std
        }])

        input_data = input_data[features]

        prediction = model.predict(input_data)[0]
        prediction = max(0, prediction)

        st.success("Prediction completed!")

        st.metric(
            "Predicted PM2.5 after one hour",
            f"{prediction:.2f} µg/m³"
        )

        st.caption(
            "This is a model estimate, not a live measurement "
            "or an official AQI value."
        )

# Data Analysis
elif page == "Data Analysis":

    st.header("Historical Data Analysis")

    uploaded_file = st.file_uploader(
        "Upload your air quality CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        if "Timestamp" not in data.columns or "PM2.5 (µg/m³)" not in data.columns:
            st.error("CSV must contain Timestamp and PM2.5 (µg/m³) columns.")
            st.stop()

        data["Timestamp"] = pd.to_datetime(
            data["Timestamp"], errors="coerce", utc=True
        )

        data["PM2.5 (µg/m³)"] = pd.to_numeric(
            data["PM2.5 (µg/m³)"], errors="coerce"
        )

        data = data.dropna(
            subset=["Timestamp", "PM2.5 (µg/m³)"]
        )

        st.subheader("Dataset Preview")
        st.dataframe(data.head(10), use_container_width=True)

        st.subheader("PM2.5 Statistics")

        st.write(data["PM2.5 (µg/m³)"].describe())

        data["Month"] = data["Timestamp"].dt.month

        monthly = data.groupby("Month")["PM2.5 (µg/m³)"].mean()

        st.subheader("Monthly Average PM2.5")

        fig, ax = plt.subplots()
        monthly.plot(kind="bar", ax=ax)
        ax.set_xlabel("Month")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.set_title("Monthly Average PM2.5")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("PM2.5 Trend")

        fig, ax = plt.subplots()
        ax.plot(
            data["Timestamp"],
            data["PM2.5 (µg/m³)"]
        )
        ax.set_xlabel("Date")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.set_title("Historical PM2.5 Trend")
        plt.xticks(rotation=30)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Upload your CPCB air quality CSV to view historical analysis.")

# Model Performance
elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.write("Improved Linear Regression — one-hour-ahead forecasting")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", "7.15")
    col2.metric("RMSE", "9.44")
    col3.metric("R² Score", "-0.0034")

    st.subheader("Model Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Mean Baseline",
            "Linear Regression",
            "Improved Linear Regression",
            "Random Forest",
            "Gradient Boosting"
        ],
        "MAE": [12.60, 7.24, 7.15, 11.31, 8.20],
        "RMSE": [14.47, 9.53, 9.44, 13.83, 10.35]
    })

    st.dataframe(comparison, use_container_width=True)

    st.warning(
        "The R² score is slightly negative. Although the improved "
        "model performed better than the persistence and mean "
        "baselines on the tested period, its forecasting ability "
        "is still limited."
    )

st.sidebar.divider()
st.sidebar.caption("Air Quality Prediction Project")
st.sidebar.caption("Data: Peenya CPCB Station")
