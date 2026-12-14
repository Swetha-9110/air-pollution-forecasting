"""Feature engineering, synthetic data, and training for AQI risk-level forecasting."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
WEATHER = ["temperature", "humidity", "wind_speed"]
# 5 risk categories, keyed by PM2.5 upper bound (µg/m³)
LEVELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor"]
PM25_BOUNDS = [30, 60, 90, 120]


def label_from_pm25(pm25):
    for i, b in enumerate(PM25_BOUNDS):
        if pm25 <= b:
            return LEVELS[i]
    return LEVELS[-1]


def synthetic_dataset(n=10000, seed=7):
    """Hourly-style synthetic readings with autocorrelated PM2.5 for lag features."""
    rng = np.random.default_rng(seed)
    hours = np.arange(n)
    base = 60 + 25 * np.sin(2 * np.pi * hours / 24) + np.cumsum(rng.normal(0, 1.5, n)) * 0.2
    pm25 = np.clip(base + rng.normal(0, 8, n), 2, 300)
    df = pd.DataFrame({
        "pm25": pm25,
        "pm10": pm25 * rng.uniform(1.2, 1.8, n),
        "no2": np.clip(pm25 * 0.4 + rng.normal(0, 5, n), 1, None),
        "so2": np.clip(rng.gamma(2, 4, n), 0, None),
        "co": np.clip(pm25 * 0.02 + rng.normal(0, 0.2, n), 0.1, None),
        "o3": np.clip(60 - pm25 * 0.2 + rng.normal(0, 6, n), 1, None),
        "temperature": 25 + 6 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 2, n),
        "humidity": np.clip(60 + rng.normal(0, 12, n), 10, 100),
        "wind_speed": np.clip(rng.gamma(2, 1.5, n), 0, None),
    })
    df["timestamp"] = pd.date_range("2025-01-01", periods=n, freq="h")
    return df


def add_features(df, with_target=True):
    """Adds lag and rolling features so the model sees recent history (forecasting setup)."""
    df = df.sort_values("timestamp").copy()
    for lag in (1, 3, 24):
        df[f"pm25_lag{lag}"] = df["pm25"].shift(lag)
    df["pm25_roll6"] = df["pm25"].rolling(6).mean()
    df["pm25_roll24"] = df["pm25"].rolling(24).mean()
    df["hour"] = df["timestamp"].dt.hour
    if with_target:
        # Target: risk level 1 hour ahead
        df["target"] = df["pm25"].shift(-1).apply(lambda v: label_from_pm25(v) if pd.notna(v) else None)
        return df.dropna().reset_index(drop=True)
    return df.dropna(subset=feature_columns()).reset_index(drop=True)


def feature_columns():
    return POLLUTANTS + WEATHER + ["pm25_lag1", "pm25_lag3", "pm25_lag24",
                                   "pm25_roll6", "pm25_roll24", "hour"]


def train(df, seed=42, n_estimators=300):
    feats = feature_columns()
    X, y = df[feats], df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)  # time-ordered split
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return model, {
        "accuracy": accuracy_score(y_te, preds),
        "report": classification_report(y_te, preds, zero_division=0),
        "test_rows": len(y_te),
    }
