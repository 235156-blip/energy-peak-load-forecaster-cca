"""Strictly leak-free time-series training pipeline for Energy Consumption & Peak Load Forecasting."""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = [
    "hour", "day_of_week", "is_weekend", "sin_hour", "cos_hour",
    "temperature_c", "humidity_pct", "lag_1h_kwh", "lag_24h_kwh",
    "roll_mean_6h_kwh", "roll_std_6h_kwh",
]
CAT_COLS = ["day_type", "load_regime"]
FEATURE_COLS = NUM_COLS + CAT_COLS


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def preprocess_and_engineer(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    raw_rows = len(df)
    missing_targets_raw = int(df["load_kwh"].isna().sum())

    # Trailing-only rolling median (center=False -> NO future peek)
    glitch_mask = (df["load_kwh"] > 120.0).fillna(False)
    glitches_fixed = int(glitch_mask.sum())
    trailing_med = df["load_kwh"].where(~glitch_mask).rolling(25, min_periods=1, center=False).median()
    df.loc[glitch_mask, "load_kwh"] = trailing_med.loc[glitch_mask]

    # Past-only forward-fill for weather & target lags (NO linear interpolation across future hours)
    df["temperature_c"] = df["temperature_c"].ffill().round(1)
    df["humidity_pct"] = df["humidity_pct"].ffill().round(1)
    past_load = df["load_kwh"].ffill()

    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["is_weekend"] = (df["day_type"] == "Weekend").astype(int)
    df["lag_1h_kwh"] = past_load.shift(1)
    df["lag_24h_kwh"] = past_load.shift(24)
    df["roll_mean_6h_kwh"] = past_load.shift(1).rolling(6, min_periods=1).mean()
    df["roll_std_6h_kwh"] = past_load.shift(1).rolling(6, min_periods=1).std().fillna(0.0)

    clean_df = df.dropna(subset=["lag_24h_kwh", "load_kwh", "temperature_c", "humidity_pct"]).reset_index(drop=True)
    accounting = {
        "raw_rows": raw_rows,
        "warmup_dropped_24h": 24,
        "missing_target_rows_dropped": missing_targets_raw,
        "sensor_glitches_replaced": glitches_fixed,
        "clean_rows": len(clean_df),
    }
    return clean_df, accounting


def run_training(
    raw_csv_path: str = "data/energy_meter_raw.csv",
    out_dir: str = "models",
    pbi_out: str = "powerbi/powerbi_energy_forecast.csv",
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(pbi_out), exist_ok=True)

    raw_df = pd.read_csv(raw_csv_path)
    model_df, accounting = preprocess_and_engineer(raw_df)

    n = len(model_df)
    train_end, val_end = int(0.70 * n), int(0.85 * n)
    train_df = model_df.iloc[:train_end].copy()
    val_df = model_df.iloc[train_end:val_end].copy()
    test_df = model_df.iloc[val_end:].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df["load_kwh"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["load_kwh"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["load_kwh"]

    ridge_pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ])),
        ("model", Ridge(alpha=10.0)),
    ]).fit(X_train, y_train)

    best_rf, best_val_rmse, best_params = None, float("inf"), {}
    for n_est in [120, 200]:
        for max_d in [8, 12, None]:
            rf_pipe = Pipeline([
                ("prep", ColumnTransformer([
                    ("num", "passthrough", NUM_COLS),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
                ])),
                ("model", RandomForestRegressor(n_estimators=n_est, max_depth=max_d, min_samples_leaf=3, random_state=42, n_jobs=-1)),
            ]).fit(X_train, y_train)
            rmse = root_mean_squared_error(y_val, rf_pipe.predict(X_val))
            if rmse < best_val_rmse:
                best_val_rmse = rmse
                best_rf = rf_pipe
                best_params = {"n_estimators": n_est, "max_depth": max_d}

    hgb_pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ])),
        ("model", HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_depth=5, random_state=42)),
    ]).fit(X_train, y_train)

    joblib.dump(ridge_pipe, f"{out_dir}/peak_load_ridge_model.joblib")
    joblib.dump(best_rf, f"{out_dir}/peak_load_rf_model.joblib")
    joblib.dump(hgb_pipe, f"{out_dir}/peak_load_gb_model.joblib")

    peak_mask = (test_df["hour"] >= 18) & (test_df["hour"] <= 22)
    summary = {
        "dataset_source": "Synthetic benchmark generated via src/make_data.py (seed=42, 120 hourly days)",
        "row_accounting": accounting,
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "baselines_test": {
            "Naive_Lag_1h": {
                "overall": compute_metrics(y_test, test_df["lag_1h_kwh"]),
                "peak_18_22": compute_metrics(y_test[peak_mask], test_df.loc[peak_mask, "lag_1h_kwh"]),
            },
            "Naive_Lag_24h": {
                "overall": compute_metrics(y_test, test_df["lag_24h_kwh"]),
                "peak_18_22": compute_metrics(y_test[peak_mask], test_df.loc[peak_mask, "lag_24h_kwh"]),
            },
        },
        "models": {
            "Ridge_Linear": {
                "val": compute_metrics(y_val, ridge_pipe.predict(X_val)),
                "test": compute_metrics(y_test, ridge_pipe.predict(X_test)),
                "peak_18_22": compute_metrics(y_test[peak_mask], ridge_pipe.predict(X_test)[peak_mask]),
            },
            "Random_Forest": {
                "best_params": best_params,
                "val": compute_metrics(y_val, best_rf.predict(X_val)),
                "test": compute_metrics(y_test, best_rf.predict(X_test)),
                "peak_18_22": compute_metrics(y_test[peak_mask], best_rf.predict(X_test)[peak_mask]),
            },
            "HistGradientBoosting": {
                "estimator": "HistGradientBoostingRegressor",
                "val": compute_metrics(y_val, hgb_pipe.predict(X_val)),
                "test": compute_metrics(y_test, hgb_pipe.predict(X_test)),
                "peak_18_22": compute_metrics(y_test[peak_mask], hgb_pipe.predict(X_test)[peak_mask]),
            },
        },
    }
    with open(f"{out_dir}/metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Export predictions for BOTH HistGradientBoosting (best peak model) and Random Forest
    X_all = model_df[FEATURE_COLS]
    pred_hgb = hgb_pipe.predict(X_all)
    pred_rf = best_rf.predict(X_all)

    pbi_df = model_df[[
        "timestamp", "hour", "day_of_week", "day_type", "load_regime",
        "temperature_c", "humidity_pct", "lag_1h_kwh", "lag_24h_kwh", "load_kwh",
    ]].copy()
    pbi_df["split"] = ["Train"] * len(train_df) + ["Validation"] * len(val_df) + ["Test"] * len(test_df)
    pbi_df["is_peak_window"] = np.where((pbi_df["hour"] >= 18) & (pbi_df["hour"] <= 22), "Peak (18-22h)", "Off-Peak")

    pbi_df["predicted_load_hgb_kwh"] = np.round(pred_hgb, 2)
    pbi_df["error_hgb_kwh"] = np.round(pbi_df["predicted_load_hgb_kwh"] - pbi_df["load_kwh"], 2)
    pbi_df["abs_error_hgb_kwh"] = np.round(np.abs(pbi_df["error_hgb_kwh"]), 2)
    pbi_df["squared_error_hgb"] = np.round(pbi_df["error_hgb_kwh"] ** 2, 2)

    pbi_df["predicted_load_rf_kwh"] = np.round(pred_rf, 2)
    pbi_df["error_rf_kwh"] = np.round(pbi_df["predicted_load_rf_kwh"] - pbi_df["load_kwh"], 2)
    pbi_df["abs_error_rf_kwh"] = np.round(np.abs(pbi_df["error_rf_kwh"]), 2)
    pbi_df["squared_error_rf"] = np.round(pbi_df["error_rf_kwh"] ** 2, 2)

    pbi_df.to_csv(pbi_out, index=False)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_training(), indent=2))
