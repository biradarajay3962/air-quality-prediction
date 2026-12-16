import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Air Quality Analysis & Prediction", page_icon="🌍", layout="wide")

@st.cache_resource
def load_package():
    return joblib.load("air_quality_models.joblib")

try:
    package = load_package()
    models = package["models"]
    features = package["features"]
    metrics = package["metrics"]
except Exception as exc:
    st.error(f"Could not load air_quality_models.joblib: {exc}")
    st.stop()

TARGETS = {
    "PM2.5": {"unit": "µg/m³", "current": "PM2.5_current"},
    "PM10": {"unit": "µg/m³", "current": "PM10_current"},
    "Relative Humidity": {"unit": "%", "current": "Relative Humidity_current"}
}
st.title("🌍 Air Quality Analysis & Prediction")
st.caption("Bengaluru | Peenya CPCB Monitoring Station | 2024–2025")
st.info("This application provides separate one-hour-ahead forecasts for PM2.5, PM10 and Relative Humidity using historical CPCB observations.")

page = st.sidebar.radio("Navigation", ["Dashboard", "Air Quality Prediction", "Data Analysis", "Model Performance"])

if page == "Dashboard":
    st.header("Air Quality Dashboard")
    st.write("The project now contains three independent forecasting models.")
    st.markdown("""
    - **PM2.5:** fine particulate matter concentration
    - **PM10:** particulate matter concentration
    - **Relative Humidity:** percentage of moisture in the air
    - **Forecast horizon:** one hour ahead
    - **Input history:** latest four 15-minute observations for each variable
    """)
    st.subheader("Dataset summary")
    st.caption("Values below are calculated from the uploaded project dataset during model development; they are not live readings.")
    cols = st.columns(3)
    for c, (name, info) in zip(cols, TARGETS.items()):
        c.metric(name, info["unit"])
    st.warning("Predictions are model estimates, not live CPCB readings or official AQI values.")

elif page == "Air Quality Prediction":
    st.header("One-Hour-Ahead Forecasts")
    st.write("Enter the latest observation and the three previous 15-minute observations for each variable.")
    defaults = {
        "PM2.5": [28.0, 27.0, 26.0, 25.0],
        "PM10": [69.0, 68.0, 67.0, 66.0],
        "Relative Humidity": [70.0, 71.0, 72.0, 73.0]
    }
    values = {}
    for name, info in TARGETS.items():
        with st.expander(f"{name} readings", expanded=True):
            cols = st.columns(4)
            labels = ["Current", "15 min ago", "30 min ago", "45 min ago"]
            vals = []
            for i, (c, label) in enumerate(zip(cols, labels)):
                vals.append(c.number_input(
                    f"{label} ({info['unit']})",
                    min_value=0.0, value=float(defaults[name][i]),
                    key=f"{name}_{i}"
                ))
            values[name] = vals

    observation_date = st.date_input("Current observation date")
    observation_time = st.time_input("Current observation time", value=pd.Timestamp("12:00").time())

    if st.button("Predict all three variables", type="primary"):
        timestamp = pd.Timestamp.combine(observation_date, observation_time)
        hour = timestamp.hour + timestamp.minute / 60
        doy = timestamp.dayofyear
        row = {}
        for name, vals in values.items():
            for i, val in enumerate(vals):
                suffix = "current" if i == 0 else f"lag_{i*15}m"
                row[f"{name}_{suffix}"] = val
        row["Hour_sin"] = np.sin(2*np.pi*hour/24)
        row["Hour_cos"] = np.cos(2*np.pi*hour/24)
        row["DayOfYear_sin"] = np.sin(2*np.pi*doy/365.25)
        row["DayOfYear_cos"] = np.cos(2*np.pi*doy/365.25)
        X = pd.DataFrame([row])[features]
        st.subheader("Forecast results")
        cols = st.columns(3)
        for c, name in zip(cols, TARGETS):
            prediction = max(0.0, float(models[name].predict(X)[0]))
            c.metric(f"{name} after one hour", f"{prediction:.2f} {TARGETS[name]['unit']}")
        st.caption("These are independent model estimates for one hour after the entered observation time. They are not live measurements.")

elif page == "Data Analysis":
    st.header("Historical Data Analysis")
    uploaded_file = st.file_uploader("Upload your CPCB air quality CSV file", type=["csv"])
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        required = ["Timestamp", "PM2.5 (µg/m³)", "PM10 (µg/m³)", "RH (%)"]
        missing = [c for c in required if c not in data.columns]
        if missing:
            st.error("CSV is missing required columns: " + ", ".join(missing))
            st.stop()
        data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce", utc=True)
        for col in required[1:]:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data = data.dropna(subset=["Timestamp"]).sort_values("Timestamp")
        st.subheader("Dataset preview")
        st.dataframe(data[required].head(10), use_container_width=True)
        for col, label in zip(required[1:], ["PM2.5", "PM10", "Relative Humidity"]):
            st.subheader(f"{label} statistics")
            st.write(data[col].describe())
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(data["Timestamp"], data[col], linewidth=0.7)
            ax.set_xlabel("Date")
            ax.set_ylabel(col)
            ax.set_title(f"Historical {label} trend")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.info("Upload the CPCB CSV file to view historical trends for all three variables.")

elif page == "Model Performance":
    st.header("Three-Model Performance")
    st.write("Evaluation uses a chronological 80% training / 20% testing split. The test set is later in time than the training set.")
    rows = []
    for name, m in metrics.items():
        rows.append({
            "Target": name,
            "MAE": round(m["MAE"], 3),
            "RMSE": round(m["RMSE"], 3),
            "R²": round(m["R2"], 4),
            "Persistence MAE": round(m["Persistence_MAE"], 3),
            "Train samples": m["Train_samples"],
            "Test samples": m["Test_samples"]
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    for name, m in metrics.items():
        st.subheader(name)
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{m['MAE']:.3f}")
        c2.metric("RMSE", f"{m['RMSE']:.3f}")
        c3.metric("R²", f"{m['R2']:.4f}")
        if m["MAE"] >= m["Persistence_MAE"]:
            st.warning(f"This model did not beat the persistence baseline on MAE ({m['Persistence_MAE']:.3f}).")
        else:
            st.success(f"This model beat the persistence baseline on MAE ({m['Persistence_MAE']:.3f}).")
    st.caption("MAE and RMSE are in the target's own unit. R² can be negative; results should be interpreted honestly.")

st.sidebar.divider()
st.sidebar.caption("Air Quality Prediction Project")
st.sidebar.caption("Data: Peenya CPCB Station")
