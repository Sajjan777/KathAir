#!/bin/bash
echo "==> Pre-loading AQI data and training model..."
python -c "
import sys
sys.path.insert(0, '/app')
from src.fetch_aqi import fetch_historical_aqi
from src.fetch_weather import fetch_weather_for_aqi_range
from src.preprocess import merge_aqi_weather, build_feature_matrix
from src.models.xgb_model import train as xgb_train, load as xgb_load

try:
    xgb_load()
    print('==> Model already exists, skipping training.')
except FileNotFoundError:
    print('==> Fetching historical data...')
    aqi_df     = fetch_historical_aqi(years=2)
    weather_df = fetch_weather_for_aqi_range(aqi_df)
    merged     = merge_aqi_weather(aqi_df, weather_df)
    features   = build_feature_matrix(merged)
    print('==> Training XGBoost model...')
    xgb_train(features)
    print('==> Model trained and saved!')
"
echo "==> Starting KathAir dashboard..."
python dash_app.py
