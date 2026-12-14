# Air Pollution AQI Forecasting

A Random Forest model that forecasts next-hour air quality risk level (5 categories) from pollutant and weather readings. Features include lagged PM2.5, rolling averages, and time-of-day, with a time-ordered train/test split to avoid leakage.

## Project layout
```
aqi.py       feature engineering, synthetic data, training
train.py     trains and saves the model, prints evaluation
predict.py   predicts next-hour risk from recent readings
tests/       unit tests
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py --data path/to/your_readings.csv   # your dataset
python train.py                                     # or synthetic 10,000-row demo
python predict.py --csv recent_readings.csv
```

Expected CSV columns: `timestamp, pm25, pm10, no2, so2, co, o3, temperature, humidity, wind_speed`.

## Risk categories
| Level | PM2.5 (µg/m³) |
|---|---|
| Good | ≤ 30 |
| Satisfactory | 31–60 |
| Moderate | 61–90 |
| Poor | 91–120 |
| Very Poor | > 120 |

Adjust `PM25_BOUNDS` and `LEVELS` in `aqi.py` to match the standard you follow.

## Tests
```bash
pytest -q
```

## Notes
- Report accuracy from a run on your real dataset; the synthetic run is only a smoke test.
