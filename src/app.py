"""Streamlit Dashboard for Energy Consumption & Peak Load Forecasting."""
import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Energy & Peak Load Forecaster",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0284c7 100%);
        color: white;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    .hero-title { font-size: 1.85rem; font-weight: 700; margin: 0; }
    .hero-subtitle { font-size: 0.95rem; color: #cbd5e1; margin-top: 0.3rem; }
    .result-card {
        padding: 1.4rem; border-radius: 12px; border: 1px solid #e2e8f0;
        background: white; text-align: center;
    }
    .result-value { font-size: 2.4rem; font-weight: 800; color: #0f172a; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models(model_dir="models"):
    models = {}
    for name, fname in [
        ("HistGradientBoosting", "peak_load_gb_model.joblib"),
        ("Random Forest", "peak_load_rf_model.joblib"),
        ("Ridge Linear", "peak_load_ridge_model.joblib"),
    ]:
        path = os.path.join(model_dir, fname)
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


@st.cache_data
def load_metrics(path="models/metrics_summary.json"):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def derive_regime(hour: int, day_type: str) -> str:
    if 8 <= hour <= 18 and day_type == "Weekday":
        return "Office_Active"
    if 18 <= hour <= 23:
        return "Evening_Peak"
    return "Base_Night"


def validate_inputs(temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h):
    errors = []
    if not (-10.0 <= temp_c <= 55.0):
        errors.append("Temperature must be within -10°C to 55°C.")
    if not (5.0 <= humidity_pct <= 100.0):
        errors.append("Humidity must be within 5% to 100%.")
    for label, val in [("1h Lag Load", lag_1h), ("24h Lag Load", lag_24h), ("6h Rolling Mean", roll_mean_6h)]:
        if val < 0.0 or val > 250.0:
            errors.append(f"{label} must be between 0 and 250 kWh.")
    return errors


def build_row(hour, day_of_week, day_type, load_regime, temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h, roll_std_6h):
    return pd.DataFrame([{
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": 1 if day_type == "Weekend" else 0,
        "sin_hour": float(np.sin(2 * np.pi * hour / 24.0)),
        "cos_hour": float(np.cos(2 * np.pi * hour / 24.0)),
        "temperature_c": float(temp_c),
        "humidity_pct": float(humidity_pct),
        "lag_1h_kwh": float(lag_1h),
        "lag_24h_kwh": float(lag_24h),
        "roll_mean_6h_kwh": float(roll_mean_6h),
        "roll_std_6h_kwh": float(roll_std_6h),
        "day_type": day_type,
        "load_regime": load_regime,
    }])


models = load_models()
metrics = load_metrics()
if not models:
    st.error("No models found in `models/`. Run `python src/train_pipeline.py` first.")
    st.stop()

st.markdown("""
<div class="hero-card">
    <div class="hero-title">⚡ Energy Consumption & Peak Load Forecaster</div>
    <div class="hero-subtitle">Data Science CCA · Air University Kamra Campus (BSCS-F23 VII) · Leak-Free Lag Pipeline</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Forecast Controls")
    model_choice = st.selectbox("Predictive Model", list(models.keys()), index=0)
    hour = st.slider("Hour of Day", 0, 23, 20)
    day_type = st.radio("Day Type", ["Weekday", "Weekend"], horizontal=True)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_label = st.selectbox("Day of Week", day_names, index=5 if day_type == "Weekend" else 2)
    day_of_week = day_names.index(day_label)
    load_regime = derive_regime(hour, day_type)
    st.caption(f"Auto-derived Regime: **{load_regime}**")

    temp_c = st.number_input("Ambient Temperature (°C)", -10.0, 55.0, 34.5, 0.5)
    humidity_pct = st.slider("Relative Humidity (%)", 5.0, 100.0, 52.0, 1.0)
    lag_1h = st.number_input("Previous 1h Load (kWh)", 0.0, 250.0, 36.0, 0.5)
    lag_24h = st.number_input("Previous 24h Load (kWh)", 0.0, 250.0, 39.5, 0.5)
    roll_mean_6h = st.number_input("Past 6h Rolling Mean (kWh)", 0.0, 250.0, 32.0, 0.5)
    roll_std_6h = st.number_input("Past 6h Rolling Std (kWh)", 0.0, 100.0, 4.2, 0.2)

tab1, tab2 = st.tabs(["🔮 Live Forecast", "📊 Test Benchmarks & Baselines"])

with tab1:
    errs = validate_inputs(temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h)
    if errs:
        for e in errs:
            st.error(e)
    else:
        row = build_row(hour, day_of_week, day_type, load_regime, temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h, roll_std_6h)
        pred_kwh = float(models[model_choice].predict(row)[0])
        is_peak = (18 <= hour <= 22) or (pred_kwh >= 42.0)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted Load", f"{pred_kwh:.2f} kWh", f"{pred_kwh - lag_1h:+.2f} vs 1h lag")
        c2.metric("Selected Hour", f"{hour:02d}:00", "Peak Window" if 18 <= hour <= 22 else "Off-Peak")
        c3.metric("Ambient Temp", f"{temp_c:.1f} °C", f"{humidity_pct:.0f}% RH")
        c4.metric("Active Model", "HGB" if "Gradient" in model_choice else model_choice, day_type)

        left, right = st.columns([1, 2])
        with left:
            st.markdown(f"""
            <div class="result-card">
                <div style="color:#64748b;font-size:0.85rem;font-weight:600;">HOURLY FORECAST</div>
                <div class="result-value">{pred_kwh:.2f} kWh</div>
                <div style="color:#475569;">{model_choice} · {load_regime}</div>
            </div>
            """, unsafe_allow_html=True)
            if is_peak:
                st.warning("Peak / High-Demand Advisory: Shift non-essential loads outside 18:00–22:00.")
            else:
                st.info("Off-peak / moderate load profile.")

            comp = [{"Model": m, "Predicted (kWh)": round(float(obj.predict(row)[0]), 2)} for m, obj in models.items()]
            st.dataframe(pd.DataFrame(comp), use_container_width=True, hide_index=True)

        with right:
            hours = list(range(24))
            preds_24h = [
                float(models[model_choice].predict(
                    build_row(h, day_of_week, day_type, derive_regime(h, day_type), temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h, roll_std_6h)
                )[0])
                for h in hours
            ]
            st.line_chart(pd.DataFrame({"Hour": hours, "Forecast (kWh)": preds_24h}).set_index("Hour"), height=320)

with tab2:
    if metrics:
        rows = []
        for name, m in metrics.get("baselines_test", {}).items():
            rows.append({
                "Model / Baseline": name,
                "Test MAE": m["overall"]["MAE"], "Test RMSE": m["overall"]["RMSE"], "Test R²": m["overall"]["R2"],
                "Peak MAE": m["peak_18_22"]["MAE"], "Peak RMSE": m["peak_18_22"]["RMSE"], "Peak R²": m["peak_18_22"]["R2"],
            })
        for name, m in metrics.get("models", {}).items():
            rows.append({
                "Model / Baseline": name,
                "Test MAE": m["test"]["MAE"], "Test RMSE": m["test"]["RMSE"], "Test R²": m["test"]["R2"],
                "Peak MAE": m["peak_18_22"]["MAE"], "Peak RMSE": m["peak_18_22"]["RMSE"], "Peak R²": m["peak_18_22"]["R2"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Run `python src/train_pipeline.py` to generate `models/metrics_summary.json`.")
