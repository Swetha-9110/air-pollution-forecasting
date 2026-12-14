"""Predict the AQI risk level for the next hour from recent readings.
Input CSV must contain at least 25 consecutive hourly rows in the training schema."""
import argparse
import joblib
import pandas as pd
from aqi import add_features, feature_columns

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--model", default="aqi_model.joblib")
    args = p.parse_args()
    raw = pd.read_csv(args.csv, parse_dates=["timestamp"])
    feats = add_features(raw, with_target=False)
    if feats.empty:
        raise SystemExit("Need at least 25 consecutive hourly rows.")
    model = joblib.load(args.model)
    latest = feats.tail(1)[feature_columns()]
    print("Predicted next-hour risk:", model.predict(latest)[0])
