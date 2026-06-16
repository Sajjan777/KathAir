import logging
from datetime import datetime, timedelta
import requests
import pandas as pd

logger   = logging.getLogger(__name__)
KTM_LAT  = 27.7172
KTM_LON  = 85.3240
TIMEZONE = 'Asia/Kathmandu'


def _get(url, params):
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        logger.error(f'Weather fetch failed: {e}')
        return {}


def fetch_current_weather():
    data = _get('https://api.open-meteo.com/v1/forecast',
                {'latitude': KTM_LAT, 'longitude': KTM_LON,
                 'current': ['temperature_2m', 'relative_humidity_2m',
                             'wind_speed_10m', 'precipitation'],
                 'timezone': TIMEZONE})
    c = data.get('current', {})
    return {'temperature':   c.get('temperature_2m'),
            'humidity':      c.get('relative_humidity_2m'),
            'wind_speed':    c.get('wind_speed_10m'),
            'precipitation': c.get('precipitation')}


def fetch_historical_weather(start_date, end_date):
    data = _get('https://archive-api.open-meteo.com/v1/archive',
                {'latitude': KTM_LAT, 'longitude': KTM_LON,
                 'start_date': start_date, 'end_date': end_date,
                 'daily': ['temperature_2m_mean', 'relative_humidity_2m_mean',
                           'wind_speed_10m_max', 'precipitation_sum'],
                 'timezone': TIMEZONE})
    daily = data.get('daily', {})
    if not daily:
        return pd.DataFrame(columns=['date', 'temperature', 'humidity',
                                     'wind_speed', 'precipitation'])
    return pd.DataFrame({
        'date':          pd.to_datetime(daily.get('time', [])),
        'temperature':   daily.get('temperature_2m_mean', []),
        'humidity':      daily.get('relative_humidity_2m_mean', []),
        'wind_speed':    daily.get('wind_speed_10m_max', []),
        'precipitation': daily.get('precipitation_sum', []),
    }).dropna(subset=['date']).reset_index(drop=True)


def fetch_weather_for_aqi_range(aqi_df):
    if aqi_df.empty:
        return pd.DataFrame()
    start = aqi_df['date'].min().strftime('%Y-%m-%d')
    end   = aqi_df['date'].max().strftime('%Y-%m-%d')
    return fetch_historical_weather(start, end)


def fetch_forecast_weather(n_days=8):
    """Daily weather forecast via Open-Meteo hourly → daily aggregation."""
    data = _get('https://api.open-meteo.com/v1/forecast',
                {'latitude': KTM_LAT, 'longitude': KTM_LON,
                 'hourly': ['temperature_2m', 'relative_humidity_2m',
                            'wind_speed_10m', 'precipitation'],
                 'forecast_days': n_days,
                 'timezone': TIMEZONE})
    hourly = data.get('hourly', {})
    if not hourly:
        return pd.DataFrame(columns=['date', 'temperature', 'humidity',
                                     'wind_speed', 'precipitation'])
    df = pd.DataFrame({
        'datetime':      pd.to_datetime(hourly.get('time', [])),
        'temperature':   hourly.get('temperature_2m', []),
        'humidity':      hourly.get('relative_humidity_2m', []),
        'wind_speed':    hourly.get('wind_speed_10m', []),
        'precipitation': hourly.get('precipitation', []),
    })
    df['date'] = df['datetime'].dt.normalize()
    return (df.groupby('date')
              .agg(temperature=('temperature', 'mean'),
                   humidity=('humidity', 'mean'),
                   wind_speed=('wind_speed', 'max'),
                   precipitation=('precipitation', 'sum'))
              .reset_index()
              .round(1))