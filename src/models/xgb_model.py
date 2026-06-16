import logging, pickle
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

logger     = logging.getLogger(__name__)
ROOT       = Path(__file__).parent.parent.parent
MODEL_PATH = ROOT / 'models' / 'xgb_pm25_v3.pkl'   # v3 — trend feature + recency weights
FEATURES   = ['pm25_lag1', 'pm25_lag2', 'pm25_lag3', 'pm25_lag7', 'pm25_lag14',
              'pm25_roll3', 'pm25_roll7', 'pm25_roll14', 'pm25_trend3',
              'temperature', 'humidity', 'wind_speed', 'precipitation',
              'day_of_week', 'month', 'is_weekend']
TARGET = 'pm25'


def _recency_weights(n):
    """Exponential weights: most recent row gets ~e^2 ≈ 7.4× weight of oldest."""
    w = np.exp(np.linspace(0, 2, n))
    return (w / w.mean()).astype(np.float32)


def train(df, save=True):
    df    = df.dropna(subset=FEATURES + [TARGET])
    X, y  = df[FEATURES], df[TARGET]
    w     = _recency_weights(len(X))
    model = XGBRegressor(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, gamma=0.1,
        reg_alpha=0.05, reg_lambda=1.0,
        random_state=42, n_jobs=-1,
    )
    tscv = TimeSeriesSplit(n_splits=5)
    for fold, (tr, va) in enumerate(tscv.split(X)):
        model.fit(X.iloc[tr], y.iloc[tr], sample_weight=w[tr],
                  eval_set=[(X.iloc[va], y.iloc[va])], verbose=False)
        mae = mean_absolute_error(y.iloc[va], model.predict(X.iloc[va]))
        logger.info(f'Fold {fold+1} MAE: {mae:.2f}')
    model.fit(X, y, sample_weight=w)
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
    return model


def load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'No model at {MODEL_PATH}')
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


def predict_next_days(model, last_rows, weather_forecast, n_days=7, live_pm25=None):
    """
    last_rows : DataFrame — last N rows of feature matrix (needs ≥14, has 'pm25' + 'date')
    live_pm25 : today's live reading; pre-injected into history so ALL forecast days
                use it as their lag anchor.  pm25_trend3 is capped at ±20 to prevent
                out-of-distribution spikes when the live value differs sharply from
                stale historical lags.
    """
    pm25_history = list(last_rows['pm25'].values.astype(float))
    base_date    = pd.to_datetime(last_rows.iloc[-1]['date']) + pd.Timedelta(days=1)
    today_date   = datetime.today().date()
    today_dt     = pd.Timestamp(today_date)

    # If historical data has a gap (sensor lag / API delay), skip forward to today
    # so the forecast always starts from the current date, not a past date.
    if base_date < today_dt:
        base_date = today_dt

    # Pre-inject: append live reading before loop so lag1 for day 0 = today's actual
    if (live_pm25 is not None
            and not np.isnan(float(live_pm25))
            and base_date.date() == today_date):
        pm25_history.append(float(live_pm25))

    results = []
    for i in range(n_days):
        fd   = base_date + pd.Timedelta(days=i)
        wrow = weather_forecast[weather_forecast['date'].dt.normalize() == fd]
        def wv(col): return float(wrow[col].values[0]) if len(wrow) else np.nan

        h     = pm25_history
        # Cap trend3 at ±20 — prevents OOD spike when live reading differs sharply
        # from stale historical lags (e.g. live=55, h[-4]=15 → raw=+40, capped=+20)
        raw_trend3 = (h[-1] - h[-4]) if len(h) >= 4 else 0.0
        row = {
            'pm25_lag1':   h[-1]  if len(h) >= 1  else np.nan,
            'pm25_lag2':   h[-2]  if len(h) >= 2  else np.nan,
            'pm25_lag3':   h[-3]  if len(h) >= 3  else np.nan,
            'pm25_lag7':   h[-7]  if len(h) >= 7  else np.nan,
            'pm25_lag14':  h[-14] if len(h) >= 14 else np.nan,
            'pm25_roll3':  np.nanmean(h[-3:]),
            'pm25_roll7':  np.nanmean(h[-7:]),
            'pm25_roll14': np.nanmean(h[-14:]),
            'pm25_trend3': float(np.clip(raw_trend3, -20.0, 20.0)),
            'temperature':   wv('temperature'),
            'humidity':      wv('humidity'),
            'wind_speed':    wv('wind_speed'),
            'precipitation': wv('precipitation'),
            'day_of_week':   fd.dayofweek,
            'month':         fd.month,
            'is_weekend':    int(fd.dayofweek >= 5),
        }
        pred = max(0.0, round(float(model.predict(pd.DataFrame([row])[FEATURES])[0]), 1))
        pm25_history.append(pred)
        results.append({'date': fd, 'pm25_predicted': pred})
    return pd.DataFrame(results)
