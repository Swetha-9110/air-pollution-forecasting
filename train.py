import argparse
import joblib
import pandas as pd
from aqi import add_features, synthetic_dataset, train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="CSV with timestamp,pm25,pm10,no2,so2,co,o3,temperature,humidity,wind_speed")
    p.add_argument("--out", default="aqi_model.joblib")
    args = p.parse_args()

    raw = pd.read_csv(args.data, parse_dates=["timestamp"]) if args.data else synthetic_dataset()
    df = add_features(raw)
    print(f"Rows after feature engineering: {len(df)}")
    model, m = train(df)
    print(f"Test accuracy: {m['accuracy']:.4f} on {m['test_rows']} rows\n")
    print(m["report"])
    joblib.dump(model, args.out)
    print(f"Saved model to {args.out}")
