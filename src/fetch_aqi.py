import os, time, logging, threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

OPENAQ_API_KEY  = os.getenv('OPENAQ_API_KEY', '')
OPENAQ_BASE     = 'https://api.openaq.org/v3'
SENSOR_ID       = 7710
LOCATION_ID     = 3459
OPENAQ_LIMIT    = 1000
CHUNK_DAYS      = 90
REQUEST_DELAY   = 0.8
MAX_RETRIES     = 3
CACHE_TTL_HOURS = 12
_FETCH_LOCK     = threading.Lock()

ROOT       = Path(__file__).parent.parent
CACHE_PATH = ROOT / 'data' / 'processed' / 'historical_cache.csv'


def _headers():
    h = {'Accept': 'application/json'}
    if OPENAQ_API_KEY:
        h['X-API-Key'] = OPENAQ_API_KEY
    return h


def _get(url, params):
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, params=params, headers=_headers(), timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** (attempt + 2))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            logger.warning(f'Request failed (attempt {attempt+1}): {e}')
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
    return None


def fetch_live_aqi():
    # Use /locations/{id}/latest — always returns the most recent reading per sensor
    data = _get(f'{OPENAQ_BASE}/locations/{LOCATION_ID}/latest', {})
    if data and data.get('results'):
        # Find the entry for our PM2.5 sensor (7710); skip invalid negative values
        for r in data['results']:
            if r.get('sensorsId') == SENSOR_ID and r.get('value', -1) > 0:
                pm25 = round(float(r['value']), 1)
                ts   = r.get('datetime', {}).get('local', '')
                return {'pm25': pm25, 'pm10': round(pm25 * 1.2, 1),
                        'timestamp': ts, 'source': 'openaq-ground-sensor'}
    return {'pm25': None, 'pm10': None, 'timestamp': None, 'source': 'unavailable'}


def _cache_valid():
    if not CACHE_PATH.exists():
        return False
    return (time.time() - CACHE_PATH.stat().st_mtime) / 3600 < CACHE_TTL_HOURS


def fetch_historical_aqi(years=2, force_refresh=False):
    if not force_refresh and _cache_valid():
        return pd.read_csv(CACHE_PATH, parse_dates=['date'])
    with _FETCH_LOCK:
        # double-checked: another thread may have refreshed while we waited
        if not force_refresh and _cache_valid():
            return pd.read_csv(CACHE_PATH, parse_dates=['date'])
        records = _paginate_history(years)
        if not records:
            if CACHE_PATH.exists():
                return pd.read_csv(CACHE_PATH, parse_dates=['date'])
            return pd.DataFrame(columns=['date', 'pm25', 'pm10'])
        df = _aggregate_daily(records)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CACHE_PATH, index=False)
        return df


def _paginate_history(years):
    end_dt      = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start_dt    = end_dt - timedelta(days=365*years)
    all_records = []
    window_start = start_dt
    while window_start < end_dt:
        window_end = min(window_start + timedelta(days=CHUNK_DAYS), end_dt)
        dt_from = window_start.strftime('%Y-%m-%dT%H:%M:%SZ')
        dt_to   = window_end.strftime('%Y-%m-%dT%H:%M:%SZ')
        page = 1
        while True:
            data = _get(f'{OPENAQ_BASE}/sensors/{SENSOR_ID}/measurements',
                        {'datetime_from': dt_from, 'datetime_to': dt_to,
                         'limit': OPENAQ_LIMIT, 'page': page})
            if not data:
                break
            results = data.get('results', [])
            for r in results:
                try:
                    ts  = r['period']['datetimeTo']['local']
                    val = float(r['value'])
                    if val > 0:
                        all_records.append({'timestamp': ts, 'pm25_raw': val})
                except (KeyError, TypeError, ValueError):
                    continue
            if len(results) < OPENAQ_LIMIT:
                break
            page += 1
            time.sleep(REQUEST_DELAY)
        time.sleep(REQUEST_DELAY)
        window_start = window_end
    return all_records


def _aggregate_daily(records):
    df = pd.DataFrame(records)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=False, errors='coerce')
    df = df.dropna(subset=['timestamp'])
    df['date'] = df['timestamp'].dt.normalize()
    daily = (df.groupby('date')['pm25_raw']
               .agg(['mean', 'max', 'count'])
               .reset_index()
               .rename(columns={'mean': 'pm25', 'max': 'pm25_max', 'count': 'reading_count'}))
    daily['pm10'] = (daily['pm25'] * 1.2).round(1)
    daily['pm25'] = daily['pm25'].round(1)
    return daily.sort_values('date').reset_index(drop=True)