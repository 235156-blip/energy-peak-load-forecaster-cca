"""Modern Streamlit Dashboard for Energy Consumption & Peak Load Forecasting."""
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

# Custom CSS for clean cards, typography, and modern spacing
st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0284c7 100%);
        color: white;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin-top: 0.35rem;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.65rem;
        background: rgba(255, 255, 255, 0.16);
        color: #e2e8f0;
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        background: white;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        text-align: center;
    }
    .result-value {
        font-size: 2.6rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0.2rem 0;
    }
    .result-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b;
        font-weight: 600;
    }
    .status-peak {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        background-color: #fef2f2;
        color: #dc2626;
        border: 1px solid #fecaca;
        font-weight: 600;
        font-size: 0.85rem;
        margin-top: 0.4rem;
    }
    .status-normal {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        background-color: #f0fdf4;
        color: #16a34a;
        border: 1px solid #bbf7d0;
        font-weight: 600;
        font-size: 0.85rem;
        margin-top: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models(model_dir="models"):
    models = {}
    for name, fname in [
        ("Gradient Boosting", "peak_load_gb_model.joblib"),
        ("Random Forest", "peak_load_rf_model.joblib"),
        ("Linear Regression (Ridge)", "peak_load_ridge_model.joblib"),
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


def validate_inputs(hour, temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h):
    errors = []
    if not (0 <= hour <= 23):
        errors.append("Hour of day must be between 0 and 23.")
    if not (-10.0 <= temp_c <= 55.0):
        errors.append("Temperature must be within -10°C to 55°C.")
    if not (5.0 <= humidity_pct <= 100.0):
        errors.append("Humidity must be within 5% to 100%.")
    for label, val in [
        ("1h Lag Load", lag_1h),
        ("24h Lag Load", lag_24h),
        ("6h Rolling Mean Load", roll_mean_6h),
    ]:
        if val < 0.0 or val > 250.0:
            errors.append(f"{label} must be between 0 and 250 kWh.")
    return errors


def build_feature_row(hour, day_of_week, day_type, load_regime, temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h, roll_std_6h):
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
    st.error("No trained model files found in `models/`. Run `python src/train_pipeline.py` first.")
    st.stop()

# Hero Header
st.markdown("""
<div class="hero-card">
    <div class="hero-title">⚡ Energy Consumption & Peak Load Forecaster</div>
    <div class="hero-subtitle">Data Science CCA · Air University Kamra Campus (BSCS-F23 VII) · Leak-Free Time-Series Forecasting</div>
    <span class="badge">Chronological 70/15/15 Split</span>
    <span class="badge">Peak Window: 18:00–22:00</span>
    <span class="badge">3 Permitted Models</span>
</div>
""", unsafe_allow_html=True)

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Forecast Controls")
    model_choice = st.selectbox("Predictive Model", list(models.keys()), index=0)

    st.subheader("📅 Time & Regime")
    hour = st.slider("Hour of Day", min_value=0, max_value=23, value=20)
    day_type = st.radio("Day Type", ["Weekday", "Weekend"], horizontal=True)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    default_day = 5 if day_type == "Weekend" else 2
    day_label = st.selectbox("Day of Week", day_names, index=default_day)
    day_of_week = day_names.index(day_label)
    load_regime = st.selectbox("Operational Regime", ["Evening_Peak", "Office_Active", "Base_Night"])

    st.subheader("🌤️ Weather Conditions")
    temp_c = st.number_input("Ambient Temperature (°C)", min_value=-10.0, max_value=55.0, value=34.5, step=0.5)
    humidity_pct = st.slider("Relative Humidity (%)", min_value=5.0, max_value=100.0, value=52.0, step=1.0)

    st.subheader("📈 Historical Load Lags")
    lag_1h = st.number_input("Previous 1h Load (kWh)", min_value=0.0, max_value=250.0, value=36.0, step=0.5)
    lag_24h = st.number_input("Previous 24h Load (kWh)", min_value=0.0, max_value=250.0, value=39.5, step=0.5)
    roll_mean_6h = st.number_input("Past 6h Rolling Mean (kWh)", min_value=0.0, max_value=250.0, value=32.0, step=0.5)
    roll_std_6h = st.number_input("Past 6h Rolling Std (kWh)", min_value=0.0, max_value=100.0, value=4.2, step=0.2)

    run_btn = st.button("🚀 Generate Forecast", type="primary", use_container_width=True)

# Main Tabs
tab1, tab2, tab3 = st.tabs(["🔮 Live Forecast", "📊 Model Comparison", "ℹ️ Project & CCA Notes"])

with tab1:
    errs = validate_inputs(hour, temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h)
    if errs:
        for e in errs:
            st.error(e)
    else:
        row = build_feature_row(
            hour, day_of_week, day_type, load_regime,
            temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h, roll_std_6h
        )
        pred_kwh = float(models[model_choice].predict(row)[0])
        delta_vs_lag = pred_kwh - lag_1h
        is_peak = (18 <= hour <= 22) or (pred_kwh >= 42.0)

        # KPI Row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted Load", f"{pred_kwh:.2f} kWh", f"{delta_vs_lag:+.2f} vs 1h lag")
        c2.metric("Selected Hour", f"{hour:02d}:00", "Peak Window" if 18 <= hour <= 22 else "Off-Peak")
        c3.metric("Ambient Temp", f"{temp_c:.1f} °C", f"{humidity_pct:.0f}% RH")
        c4.metric("Active Model", model_choice.split(" ")[0], day_type)

        st.markdown("")

        # Main Prediction Card + 24-hour curve
        left, right = st.columns([1, 2])
        with left:
            badge_html = (
                '<span class="status-peak">⚠️ Peak / High-Demand Advisory</span>'
                if is_peak else
                '<span class="status-normal">✅ Normal / Off-Peak Load</span>'
            )
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Hourly Consumption Forecast</div>
                <div class="result-value">{pred_kwh:.2f} <span style="font-size:1.1rem;color:#64748b;">kWh</span></div>
                <div style="color:#475569;font-size:0.9rem;">{model_choice} · {day_label}, {hour:02d}:00</div>
                {badge_html}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("")
            if is_peak:
                st.warning("Consider staggering heavy HVAC compressors, water heaters, or EV charging outside 18:00–22:00 to reduce peak stress.")
            else:
                st.info("Load profile is within typical off-peak capacity.")

            # Compare all 3 models for this exact input
            st.markdown("**All Models for Current Input**")
            comp_rows = []
            for m_name, m_obj in models.items():
                p = float(m_obj.predict(row)[0])
                comp_rows.append({"Model": m_name, "Predicted (kWh)": round(p, 2)})
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        with right:
            st.subheader("Simulated 24-Hour Load Profile (Same Conditions)")
            hours = list(range(24))
            preds_24h = []
            for h in hours:
                regime_h = (
                    "Office_Active" if (8 <= h <= 18 and day_type == "Weekday")
                    else ("Evening_Peak" if 18 <= h <= 23 else "Base_Night")
                )
                r_h = build_feature_row(
                    h, day_of_week, day_type, regime_h,
                    temp_c, humidity_pct, lag_1h, lag_24h, roll_mean_6h, roll_std_6h
                )
                preds_24h.append(float(models[model_choice].predict(r_h)[0]))
            chart_df = pd.DataFrame({"Hour": hours, "Forecast (kWh)": preds_24h}).set_index("Hour")
            st.line_chart(chart_df, color="#0284c7", height=330)

with tab2:
    st.subheader("Held-Out Test Set Evaluation (Overall vs. Peak 18:00–22:00)")
    if metrics:
        overall = metrics.get("overall", {})
        peak = metrics.get("peak_hours_18_22", {})
        rows = []
        for k in overall:
            t = overall[k]["test"]
            p = peak.get(k, peak.get(f"{k}_Peak", {}))
            rows.append({
                "Model": k.replace("_", " "),
                "Overall MAE": t.get("MAE"),
                "Overall RMSE": t.get("RMSE"),
                "Overall R²": t.get("R2"),
                "Peak MAE": p.get("MAE"),
                "Peak RMSE": p.get("RMSE"),
                "Peak R²": p.get("R2"),
            })
        perf_df = pd.DataFrame(rows)
        st.dataframe(perf_df, use_container_width=True, hide_index=True)

        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown("**Overall Test RMSE (Lower is Better)**")
            st.bar_chart(perf_df.set_index("Model")[["Overall RMSE", "Peak RMSE"]], height=260)
        with c_b:
            st.markdown("**Test R² Score (Higher is Better)**")
            st.bar_chart(perf_df.set_index("Model")[["Overall R²", "Peak R²"]], height=260)
    else:
        st.info("Run `python src/train_pipeline.py` to generate `models/metrics_summary.json`.")

with tab3:
    st.markdown("""
    ### About This Project
    * **Leak-Free Pipeline:** Chronological 70% / 15% / 15% split with past-only forward-fill and rolling/lag features.
    * **Peak-Window Analysis:** Evaluates sudden irregular spikes separately between **18:00–22:00**.
    * **Power BI Integration:** Exported dataset saved at `powerbi/powerbi_energy_forecast.csv` with residuals and peak flags.
    """)
