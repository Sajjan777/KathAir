# KathAir — Kathmandu Air Quality Intelligence Platform

A real-time air quality monitoring and forecasting dashboard for Kathmandu, Nepal. Built for runners, cyclists, and walkers who need to know whether it is safe to exercise outdoors. Combines live PM2.5 sensor data with machine learning to forecast air quality 7 days ahead and estimate the resulting surge in respiratory hospital admissions.

---

## Features

- **Live AQI Monitoring** — Real-time PM2.5, PM10, temperature, humidity, wind speed, and precipitation from a Kathmandu ground sensor (updated every 5 minutes)
- **Outdoor Activity Advisory** — Per-activity safety ratings (🏃 Running / 🚶 Walking / 🚴 Cycling) based on exercise physiology thresholds, not resting WHO guidelines
- **7-Day PM2.5 Forecast** — XGBoost model trained on 2 years of historical data with recency-weighted time-series cross-validation
- **Hospital Demand Estimation** — Predicts daily respiratory admission surge based on forecast AQI category and WHO tier multipliers
- **90-Day Historical Trend** — Interactive line chart with WHO 24-hour (15 µg/m³) and annual (5 µg/m³) guideline overlays
- **Seasonal & Pattern Analysis** — Monthly, seasonal, and weekday PM2.5 patterns
- **Nepal Standard Time Clock** — Live clock in NST (UTC+5:45)
- **AQI Category Badges** — Color-coded tiers (Good → Hazardous) across all charts and tables

---

## Data Sources

| Source | Data | Endpoint |
|--------|------|----------|
| [OpenAQ](https://openaq.org/) | PM2.5, PM10 (sensor 7710, location 3459, Kathmandu) | `https://api.openaq.org/v3` |
| [Open-Meteo](https://open-meteo.com/) | Current & forecast weather | `https://api.open-meteo.com/v1/forecast` |
| [Open-Meteo Archive](https://open-meteo.com/) | Historical weather | `https://archive-api.open-meteo.com/v1/archive` |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Dashboard | Plotly Dash 2.17, Plotly 5.22 |
| ML Model | XGBoost 2.0, scikit-learn 1.4 |
| Data | pandas 2.1, NumPy 1.26 |
| APIs | requests 2.32, python-dotenv 1.0 |
| Caching | 12-hour TTL on historical AQI (CSV cache) |
| Container | Docker, Docker Compose |

---

## Project Structure

```
KathAir/
├── dash_app.py                   # Main Dash application — layout, callbacks, startup
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Container image (python:3.11-slim)
├── docker-compose.yml            # Service definition with persistent volumes
├── startup.sh                    # Pre-trains model and launches app (used in Docker)
├── .env                          # API keys (see Environment Variables below)
│
├── src/
│   ├── fetch_aqi.py              # OpenAQ API client — live (/locations/latest) + historical PM2.5
│   ├── fetch_weather.py          # Open-Meteo API client — current, historical, forecast
│   ├── preprocess.py             # Merge, interpolate, build feature matrix
│   ├── demand_model.py           # Respiratory surge estimation + outdoor activity advisory
│   └── models/
│       ├── xgb_model.py          # XGBoost model — train, load, predict_next_days
│       └── prophet_model.py      # Facebook Prophet model (available, not active)
│
├── data/
│   └── processed/
│       └── historical_cache.csv  # 12-hour cached AQI history (auto-generated)
│
└── models/
    └── xgb_pm25_v3.pkl           # Trained XGBoost model (auto-generated on first run)
```

---

## Environment Variables

Create a `.env` file in the project root:

```env
OPENAQ_API_KEY=your_openaq_api_key_here
SECRET_KEY=your_secret_key_here
```

Get a free OpenAQ API key at [explore.openaq.org](https://explore.openaq.org/).

---

## Local Setup

### Prerequisites

- Python 3.11+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/KathAir.git
cd KathAir

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create .env file
echo "OPENAQ_API_KEY=your_key_here" > .env
echo "SECRET_KEY=kathair-secret" >> .env

# 5. Run the app
python dash_app.py
```

Open [http://localhost:8055](http://localhost:8055) in your browser.

> **First run:** If no trained model is found at `models/xgb_pm25_v3.pkl`, the app automatically fetches 2 years of historical data and trains the model at startup (~60 seconds). Subsequent starts load the saved model instantly.

---

## Docker Setup

### Using Docker Compose (recommended)

```bash
# Build and start
docker-compose up --build

# Run in background
docker-compose up -d --build

# Stop
docker-compose down
```

### Using Docker directly

```bash
docker build -t kathair .
docker run -p 8055:8055 --env-file .env kathair
```

Open [http://localhost:8055](http://localhost:8055).

**Persistent volumes** — Docker Compose mounts `data/processed/` and `models/` to the host, so the trained model and AQI cache survive container restarts.

---

## Outdoor Activity Advisory

KathAir was built because Kathmandu's air pollution directly affects people who exercise outdoors. During vigorous exercise, breathing rate increases 10–20×, meaning far more PM2.5 particles enter the lungs per minute than at rest. The advisory uses exercise-physiology thresholds — not the WHO resting-exposure guidelines — to give actionable guidance.

### Thresholds

| PM2.5 (µg/m³) | 🏃 Running | 🚴 Cycling | 🚶 Walking |
|----------------|-----------|-----------|-----------|
| ≤ 12 | Safe — Great day, go run! | Safe — Good conditions | Safe — Fine for a walk |
| ≤ 25 | OK — Keep it short & easy | Safe — Good conditions | Safe — Fine for a walk |
| ≤ 50 | Caution — Slow pace, cut distance | OK — Avoid busy roads | Safe — Fine for a walk |
| ≤ 75 | Avoid — Skip the run today | Caution — Wear a mask | OK — Keep walk short |
| > 75 | Avoid — Skip the run today | Avoid — Stay off the bike | Caution — Limit outdoor time |
| > 100 | Avoid — Skip the run today | Avoid — Stay off the bike | Avoid — Stay indoors |

Status colors: **Safe** `#1D9E75` · **OK** `#9FE1CB` · **Caution** `#EF9F27` · **Avoid** `#D85A30`

---

## Machine Learning Model

### Overview

KathAir uses an XGBoost regression model (`xgb_pm25_v3.pkl`) to forecast PM2.5 concentration 7 days ahead. The model is trained on 2 years of historical data with time-series cross-validation.

### Features (16 inputs)

| Category | Features |
|----------|---------|
| PM2.5 lags | `pm25_lag1`, `pm25_lag2`, `pm25_lag3`, `pm25_lag7`, `pm25_lag14` |
| Rolling means | `pm25_roll3`, `pm25_roll7`, `pm25_roll14` |
| Trend | `pm25_trend3` (3-day change, capped at ±20) |
| Weather | `temperature`, `humidity`, `wind_speed`, `precipitation` |
| Calendar | `day_of_week`, `month`, `is_weekend` |

### Training

- **Algorithm:** XGBoost Regressor (`n_estimators=500`, `max_depth=4`, `learning_rate=0.05`)
- **Validation:** 5-fold `TimeSeriesSplit` (no data leakage)
- **Sample weights:** Exponential recency weighting — most recent rows weighted ~7.4× more than oldest
- **Regularisation:** `reg_alpha=0.05`, `reg_lambda=1.0`, `min_child_weight=5`, `gamma=0.1`

### Inference

1. Live PM2.5 from OpenAQ `/locations/latest` endpoint is injected as the most recent history point to anchor lag features
2. A 48-hour staleness check prevents outdated sensor readings from corrupting forecast lag features
3. 7-day weather forecast from Open-Meteo provides future weather inputs
4. Predictions are generated recursively — each day's forecast feeds the next day's lag features
5. `pm25_trend3` is capped at ±20 to prevent out-of-distribution spikes when live readings differ sharply from historical lags

### Performance (90-day holdout)

| Metric | Value |
|--------|-------|
| MAE | 5.34 µg/m³ |
| RMSE | 6.84 µg/m³ |
| R² | 0.90 |
| MAPE | 13.5% |
| Accuracy | ~86.5% |

> Note: Accuracy is highest for day+1 forecasts and degrades toward day+7 due to error compounding in recursive prediction.

---

## Hospital Demand Model

Respiratory admission surge is estimated from forecast AQI category using WHO-aligned risk ratios applied to a Kathmandu baseline of **120 admissions/day**.

| AQI Category | PM2.5 Range | Surge |
|-------------|-------------|-------|
| Good | 0–12 µg/m³ | +0% |
| Moderate | 12.1–35.4 µg/m³ | +5% |
| Unhealthy for Sensitive Groups | 35.5–55.4 µg/m³ | +15% |
| Unhealthy | 55.5–150.4 µg/m³ | +30% |
| Very Unhealthy | 150.5–250.4 µg/m³ | +55% |
| Hazardous | > 250.5 µg/m³ | +85% |

---

## Dashboard Refresh Rates

| Component | Interval |
|-----------|----------|
| Live clock | 1 second |
| KPI cards (live AQI, weather, activity advisory) | 5 minutes |
| Forecast charts + table | 30 minutes |
| Historical AQI cache | 12 hours |

---

## Configuration

Key constants in source files:

| Setting | Value | File |
|---------|-------|------|
| Kathmandu latitude | 27.7172° N | `fetch_weather.py` |
| Kathmandu longitude | 85.3240° E | `fetch_weather.py` |
| Timezone | Asia/Kathmandu (UTC+5:45) | `fetch_weather.py` |
| OpenAQ sensor ID | 7710 | `fetch_aqi.py` |
| OpenAQ location ID | 3459 | `fetch_aqi.py` |
| Live data staleness threshold | 48 hours | `dash_app.py` |
| Dashboard port | 8055 | `dash_app.py` |
| Training window | 2 years | `dash_app.py` |
| Forecast horizon | 7 days | `xgb_model.py` |
| Baseline admissions | 120/day | `demand_model.py` |

---

## AQI Color Reference

| Category | Color |
|----------|-------|
| Good | `#1D9E75` |
| Moderate | `#EF9F27` |
| Unhealthy for Sensitive Groups | `#D85A30` |
| Unhealthy | `#A32D2D` |
| Very Unhealthy | `#791F1F` |
| Hazardous | `#501313` |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
