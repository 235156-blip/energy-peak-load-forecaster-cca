"""Generate synthetic 120-day (2,880-hour) building energy & weather benchmark dataset."""
import os
import numpy as np
import pandas as pd


def main() -> None:
    os.makedirs("data", exist_ok=True)
    rng = np.random.default_rng(42)

    timestamps = pd.date_range("2026-07-01 00:00:00", periods=2880, freq="h")
    n = len(timestamps)
    hour = timestamps.hour.values
    day_of_week = timestamps.dayofweek.values
    is_weekend = (day_of_week >= 5).astype(int)
    day_type = np.where(is_weekend == 1, "Weekend", "Weekday")
    month = timestamps.month.values
    load_regime = np.where(
        (hour >= 8) & (hour <= 18) & (is_weekend == 0),
        "Office_Active",
        np.where((hour >= 18) & (hour <= 23), "Evening_Peak", "Base_Night"),
    )

    seasonal_temp = 27.0 + 4.5 * np.sin(2 * np.pi * (timestamps.dayofyear.values - 100) / 365.0)
    diurnal_temp = -4.5 * np.cos(2 * np.pi * (hour - 4) / 24.0)
    temp_c = np.round(seasonal_temp + diurnal_temp + rng.normal(0, 1.8, n), 1)
    humidity_pct = np.round(np.clip(68.0 - 0.9 * (temp_c - 26.0) + rng.normal(0, 7.0, n), 25, 96), 1)

    base_load = 14.0
    morning_ramp = 12.0 * np.exp(-0.5 * ((hour - 9.0) / 2.2) ** 2) * (1.0 - 0.35 * is_weekend)
    evening_peak = 22.0 * np.exp(-0.5 * ((hour - 20.5) / 2.3) ** 2) * (1.0 + 0.12 * is_weekend)
    cooling_load = np.maximum(0.0, temp_c - 24.0) * 1.65
    weekend_shift = 4.5 * is_weekend
    spike_prob = np.where((hour >= 18) & (hour <= 22), 0.14, np.where((hour >= 13) & (hour <= 16), 0.08, 0.02))
    spikes = np.where(rng.random(n) < spike_prob, rng.uniform(7.5, 16.5, n), 0.0)
    load_kwh = np.round(
        np.clip(base_load + morning_ramp + evening_peak + cooling_load + weekend_shift + spikes + rng.normal(0, 2.1, n), 4.0, None),
        2,
    )

    df = pd.DataFrame({
        "timestamp": timestamps,
        "hour": hour,
        "day_of_week": day_of_week,
        "day_type": day_type,
        "month": month,
        "load_regime": load_regime,
        "temperature_c": temp_c,
        "humidity_pct": humidity_pct,
        "load_kwh": load_kwh,
    })

    # Realistic missingness & sensor glitches (>120 kWh)
    df.loc[rng.choice(n, size=50, replace=False), "temperature_c"] = np.nan
    df.loc[rng.choice(n, size=65, replace=False), "humidity_pct"] = np.nan
    df.loc[rng.choice(np.arange(48, n), size=40, replace=False), "load_kwh"] = np.nan
    glitch_idx = rng.choice(np.arange(100, n - 10), size=3, replace=False)
    df.loc[glitch_idx, "load_kwh"] = [195.0, 210.4, 188.2]

    df.to_csv("data/energy_meter_raw.csv", index=False)
    print(f"Saved data/energy_meter_raw.csv ({len(df)} rows)")


if __name__ == "__main__":
    main()
