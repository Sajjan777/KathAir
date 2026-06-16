import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

SEASON_MAP = {12: 'Winter', 1: 'Winter', 2: 'Winter',
              3: 'Spring',  4: 'Spring',  5: 'Spring',
              6: 'Summer',  7: 'Summer',  8: 'Summer',
              9: 'Autumn',  10: 'Autumn', 11: 'Autumn'}

PM25_BP = [(0, 12.0, 'Good'), (12.1, 35.4, 'Moderate'),
           (35.5, 55.4, 'Unhealthy for Sensitive Groups'),
           (55.5, 150.4, 'Unhealthy'), (150.5, 250.4, 'Very Unhealthy'),
           (250.5, 9999, 'Hazardous')]


def pm25_to_category(pm25):
    for lo, hi, label in PM25_BP:
        if lo <= pm25 <= hi:
            return label
    return 'Unknown'


def merge_aqi_weather(aqi_df, weather_df):
    if aqi_df.empty:
        return aqi_df
    aqi_df     = aqi_df.copy()
    weather_df = weather_df.copy()
    aqi_df['date']     = pd.to_datetime(aqi_df['date']).dt.tz_localize(None).dt.normalize()
    weather_df['date'] = pd.to_datetime(weather_df['date']).dt.tz_localize(None).dt.normalize()
    df = aqi_df.merge(weather_df, on='date', how='left')
    # Interpolate missing weather values (archive API has ~5-day lag; gaps lose training rows)
    # Fallback constants used only when weather API returns no data at all
    _FALLBACK = {'temperature': 18.0, 'humidity': 72.0,
                 'wind_speed': 5.0,   'precipitation': 0.0}
    for col in ['temperature', 'humidity', 'wind_speed', 'precipitation']:
        if col in df.columns:
            df[col] = (df[col].interpolate(method='linear', limit=7)
                               .ffill().bfill()
                               .fillna(_FALLBACK.get(col, 0.0)))
    df['day_of_week']  = df['date'].dt.dayofweek
    df['month']        = df['date'].dt.month
    df['season']       = df['month'].map(SEASON_MAP)
    df['is_weekend']   = (df['day_of_week'] >= 5).astype(int)
    df['aqi_category'] = df['pm25'].apply(
        lambda x: pm25_to_category(x) if pd.notna(x) else 'Unknown')
    df = df.sort_values('date').reset_index(drop=True)
    for lag in [1, 2, 3, 7, 14]:
        df[f'pm25_lag{lag}'] = df['pm25'].shift(lag)
    df['pm25_roll3']  = df['pm25'].rolling(3,  min_periods=1).mean().round(1)
    df['pm25_roll7']  = df['pm25'].rolling(7,  min_periods=1).mean().round(1)
    df['pm25_roll14'] = df['pm25'].rolling(14, min_periods=1).mean().round(1)
    df['pm25_trend3'] = (df['pm25'] - df['pm25'].shift(3)).round(1)
    return df


def build_feature_matrix(df):
    cols  = ['pm25', 'pm10', 'temperature', 'humidity', 'wind_speed', 'precipitation',
             'day_of_week', 'month', 'is_weekend',
             'pm25_lag1', 'pm25_lag2', 'pm25_lag3', 'pm25_lag7', 'pm25_lag14',
             'pm25_roll3', 'pm25_roll7', 'pm25_roll14', 'pm25_trend3']
    avail = [c for c in cols if c in df.columns]
    return df[['date'] + avail].dropna()