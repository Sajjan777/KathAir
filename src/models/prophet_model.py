import logging, pickle
from pathlib import Path
import pandas as pd
from prophet import Prophet

logger     = logging.getLogger(__name__)
ROOT       = Path(__file__).parent.parent.parent
MODEL_PATH = ROOT / 'models' / 'prophet_pm25.pkl'


def train(df, save=True):
    ts = df[['date', 'pm25']].dropna().rename(columns={'date': 'ds', 'pm25': 'y'})
    ts['ds'] = pd.to_datetime(ts['ds'])
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                    daily_seasonality=False, changepoint_prior_scale=0.1,
                    seasonality_mode='multiplicative')
    model.fit(ts)
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
    return model


def load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'No Prophet model at {MODEL_PATH}')
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


def predict(model, periods=30):
    forecast = model.predict(model.make_future_dataframe(periods=periods))
    return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(periods).rename(
        columns={'ds': 'date', 'yhat': 'pm25_predicted',
                 'yhat_lower': 'pm25_lower', 'yhat_upper': 'pm25_upper'})