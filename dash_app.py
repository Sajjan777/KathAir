import sys, logging
from pathlib import Path
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
from dash import Dash, dcc, html, Input, Output, callback
import plotly.graph_objects as go
from dotenv import load_dotenv

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / '.env')
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

from src.fetch_aqi     import fetch_live_aqi, fetch_historical_aqi
from src.fetch_weather import (fetch_current_weather,
                               fetch_weather_for_aqi_range, fetch_forecast_weather)
from src.preprocess    import merge_aqi_weather, build_feature_matrix
from src.demand_model  import estimate_patient_demand, activity_safety
from src.models.xgb_model import (train as xgb_train, load as xgb_load,
                                   predict_next_days)

# ── PALETTE ────────────────────────────────────────────────────────────────────
COLORS = {
    "nav_bg":             "#1B3A4B",
    "page_bg":            "#F8F9FA",
    "card_bg":            "#FFFFFF",
    "card_border":        "#D8D8D8",
    "text_primary":       "#111111",
    "text_secondary":     "#555555",
    "label_color":        "#1B3A4B",
    "nav_text":           "#FFFFFF",
    "nav_accent":         "#9FE1CB",
    "aqi_good":           "#1D9E75",
    "aqi_moderate":       "#EF9F27",
    "aqi_usg":            "#D85A30",
    "aqi_unhealthy":      "#A32D2D",
    "aqi_very_unhealthy": "#791F1F",
    "aqi_hazardous":      "#501313",
    "forecast_line":      "#185FA5",
    "who_24h":            "#EF9F27",
    "who_annual":         "#1D9E75",
    "grid_line":          "#E8E8E8",
}

def aqi_color(pm25):
    if pm25 <= 12:   return COLORS["aqi_good"]
    if pm25 <= 35:   return COLORS["aqi_moderate"]
    if pm25 <= 55:   return COLORS["aqi_usg"]
    if pm25 <= 150:  return COLORS["aqi_unhealthy"]
    if pm25 <= 250:  return COLORS["aqi_very_unhealthy"]
    return COLORS["aqi_hazardous"]

AQI_COLORS = {
    'Good':                           COLORS["aqi_good"],
    'Moderate':                       COLORS["aqi_moderate"],
    'Unhealthy for Sensitive Groups': COLORS["aqi_usg"],
    'Unhealthy':                      COLORS["aqi_unhealthy"],
    'Very Unhealthy':                 COLORS["aqi_very_unhealthy"],
    'Hazardous':                      COLORS["aqi_hazardous"],
    'Unknown':                        COLORS["text_secondary"],
}

AQI_BADGE = {
    'Good':                           {'bg': '#E1F5EE', 'text': '#085041'},
    'Moderate':                       {'bg': '#E1F5EE', 'text': '#085041'},
    'Unhealthy for Sensitive Groups': {'bg': '#FAECE7', 'text': '#712B13'},
    'Unhealthy':                      {'bg': '#FAECE7', 'text': '#712B13'},
    'Very Unhealthy':                 {'bg': '#FAECE7', 'text': '#712B13'},
    'Hazardous':                      {'bg': '#FAECE7', 'text': '#712B13'},
    'Unknown':                        {'bg': '#F8F9FA', 'text': '#555555'},
}

# ── INDEX STRING (CSS injected here — no separate file) ───────────────────────
INDEX_STRING = """<!DOCTYPE html>
<html>
  <head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
* { box-sizing: border-box; }
body {
  background: #F8F9FA;
  color: #111111;
  font-family: 'DM Sans', sans-serif;
  -webkit-font-smoothing: antialiased;
  margin: 0;
}

/* ── HEADER ── */
.hdr {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  padding: 28px 40px 22px;
  background: #1B3A4B;
  border-bottom: 2px solid #1B3A4B;
}
.hdr-title {
  font-size: 2.8rem;
  font-weight: 700;
  font-family: 'Playfair Display', serif;
  letter-spacing: -0.02em;
  line-height: 1;
  color: #FFFFFF;
}
.hdr-title em { font-style: normal; color: #9FE1CB; }
.hdr-sub {
  font-size: 0.7rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #9FE1CB;
  margin-top: 9px;
  font-family: 'DM Mono', monospace;
}
.hdr-meta {
  text-align: right;
  font-size: 0.7rem;
  color: #E1F5EE;
  line-height: 2;
  font-family: 'DM Mono', monospace;
}
.hdr-city {
  font-size: 0.82rem;
  color: #FFFFFF;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  font-weight: 600;
}

/* ── KPI GRID ── */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(10, 1fr);
  gap: 12px;
  padding: 28px 40px 8px;
}
@media (max-width: 1400px) { .kpi-grid { grid-template-columns: repeat(5, 1fr); } }
@media (max-width: 900px)  { .kpi-grid { grid-template-columns: repeat(3, 1fr); } }
@media (max-width: 680px)  { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }

@keyframes riseIn {
  from { opacity: 0; transform: translateY(12px); }
  to   { opacity: 1; transform: translateY(0);    }
}
.kc {
  background: #FFFFFF;
  border: 0.5px solid #D8D8D8;
  border-bottom: 3px solid #D8D8D8;
  border-radius: 6px;
  padding: 14px 16px 12px;
  opacity: 0;
  animation: riseIn 0.4s ease forwards;
  transition: border-color 0.14s ease;
  cursor: default;
  position: relative;
}
.kc:hover { border-color: #D8D8D8; border-bottom-color: #1B3A4B; }
.kc:nth-child(1) { animation-delay: 0.00s; }
.kc:nth-child(2) { animation-delay: 0.05s; }
.kc:nth-child(3) { animation-delay: 0.10s; }
.kc:nth-child(4) { animation-delay: 0.15s; }
.kc:nth-child(5) { animation-delay: 0.20s; }
.kc:nth-child(6) { animation-delay: 0.25s; }
.kc:nth-child(7) { animation-delay: 0.30s; }

.kc-label {
  font-size: 0.6rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #1B3A4B;
  margin-bottom: 8px;
  font-family: 'DM Sans', sans-serif;
}
.kc-val {
  font-family: 'DM Mono', monospace;
  font-size: 1.65rem;
  font-weight: 500;
  color: #111111;
  line-height: 1;
  letter-spacing: -0.02em;
}
.kc-unit {
  font-size: 0.66rem;
  color: #555555;
  margin-left: 3px;
  font-family: 'DM Mono', monospace;
  font-weight: 400;
}
.kc-badge {
  font-size: 0.8rem;
  font-weight: 600;
  letter-spacing: 0.01em;
  line-height: 1.65rem;
  font-family: 'DM Sans', sans-serif;
}
.act-icon {
  font-size: 1.1rem;
  line-height: 1;
  margin-bottom: 4px;
}
.act-status {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.92rem;
  font-weight: 700;
  line-height: 1.2;
  margin-bottom: 3px;
}
.act-msg {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.6rem;
  color: #555555;
  line-height: 1.3;
}

/* ── HEALTH TIP STRIP ── */
.health-tip {
  margin: 0 40px 18px;
  padding: 10px 18px;
  background: #EEF8F5;
  border-left: 3px solid #1D9E75;
  border-radius: 0 6px 6px 0;
  font-family: 'DM Sans', sans-serif;
  font-size: 0.72rem;
  color: #1B3A4B;
  line-height: 1.55;
}

/* ── SECTION LABEL ── */
.slabel {
  font-size: 0.68rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #1B3A4B;
  font-weight: 700;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  gap: 10px;
}
.slabel::before {
  content: '';
  display: inline-block;
  width: 16px;
  height: 2px;
  background: #9FE1CB;
  flex-shrink: 0;
}

/* ── PANELS ── */
.panel {
  background: #FFFFFF;
  border: 0.5px solid #D8D8D8;
  border-radius: 6px;
  padding: 18px 18px 6px;
  transition: border-color 0.16s ease;
}
.panel:hover { border-color: #D8D8D8; }

/* ── LAYOUT ROWS ── */
.row  { padding: 0 40px; margin-bottom: 16px; }
.row2 {
  padding: 0 40px;
  margin-bottom: 16px;
  display: grid;
  grid-template-columns: 3fr 2fr;
  gap: 14px;
}
@media (max-width: 900px) { .row2 { grid-template-columns: 1fr; } }

/* ── FORECAST TABLE ── */
.tbl-wrap {
  background: #FFFFFF;
  border: 0.5px solid #D8D8D8;
  border-radius: 6px;
  overflow: hidden;
}
.tbl-wrap table { width: 100%; border-collapse: collapse; }
.tbl-wrap thead tr { background: #F8F9FA; border-bottom: 1px solid #D8D8D8; }
.tbl-wrap thead th {
  padding: 10px 16px;
  text-align: left;
  font-size: 0.58rem;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: #1B3A4B;
  font-weight: 500;
  font-family: 'DM Sans', sans-serif;
}
.tbl-wrap tbody tr {
  border-bottom: 1px solid #F8F9FA;
  transition: background 0.12s ease;
}
.tbl-wrap tbody tr:last-child { border-bottom: none; }
.tbl-wrap tbody tr:hover { background: #F8F9FA; }
.tbl-wrap td {
  padding: 11px 16px;
  font-family: 'DM Mono', monospace;
  font-size: 0.76rem;
  color: #555555;
}
.tbl-wrap td:first-child {
  font-family: 'DM Sans', sans-serif;
  font-weight: 500;
  color: #111111;
  font-size: 0.82rem;
}
.pill {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 0.66rem;
  font-weight: 600;
  font-family: 'DM Sans', sans-serif;
  letter-spacing: 0.02em;
}

/* ── FOOTER ── */
.footer {
  padding: 14px 40px;
  border-top: 1px solid #D8D8D8;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.66rem;
  color: #555555;
  margin-top: 20px;
  letter-spacing: 0.05em;
  font-family: 'DM Mono', monospace;
}
.fdot {
  display: inline-block;
  width: 5px; height: 5px;
  border-radius: 50%;
  background: #1B3A4B;
  margin-right: 6px;
  vertical-align: middle;
}
    </style>
    {%css%}
  </head>
  <body>
    {%app_entry%}
    <footer>
      {%config%}
      {%scripts%}
      {%renderer%}
    </footer>
  </body>
</html>"""


# ── HELPERS ────────────────────────────────────────────────────────────────────
def pm25_to_category(pm25):
    if pm25 is None or (isinstance(pm25, float) and np.isnan(pm25)):
        return 'Unknown'
    if pm25 <= 12:    return 'Good'
    if pm25 <= 35.4:  return 'Moderate'
    if pm25 <= 55.4:  return 'Unhealthy for Sensitive Groups'
    if pm25 <= 150.4: return 'Unhealthy'
    if pm25 <= 250.4: return 'Very Unhealthy'
    return 'Hazardous'


def chart_layout(**kw):
    base = dict(
        paper_bgcolor=COLORS["card_bg"],
        plot_bgcolor=COLORS["card_bg"],
        font=dict(color=COLORS["text_secondary"], family='Inter, sans-serif', size=11),
        margin=dict(l=40, r=20, t=30, b=40),
        xaxis=dict(
            gridcolor=COLORS["grid_line"], linecolor=COLORS["card_border"], zeroline=False,
            tickfont=dict(color=COLORS["text_secondary"], family='DM Mono, monospace', size=10),
        ),
        yaxis=dict(
            gridcolor=COLORS["grid_line"], linecolor=COLORS["card_border"], zeroline=False,
            tickfont=dict(color=COLORS["text_secondary"], family='DM Mono, monospace', size=10),
        ),
        legend=dict(
            bgcolor='rgba(0,0,0,0)',
            font=dict(color=COLORS["text_secondary"], size=11),
        ),
        hoverlabel=dict(
            bgcolor=COLORS["card_bg"], bordercolor=COLORS["card_border"],
            font=dict(color=COLORS["text_primary"], family='Inter, sans-serif', size=12),
        ),
        dragmode=False,
    )
    base.update(kw)
    return base


def error_fig(msg):
    fig = go.Figure()
    fig.add_annotation(text=f'⚠ {msg}', xref='paper', yref='paper',
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(size=13, color=COLORS["aqi_usg"],
                                 family='DM Mono, monospace'))
    fig.update_layout(chart_layout())
    return fig


def get_model():
    try:
        return xgb_load()
    except FileNotFoundError:
        logger.info('No saved model — training now (first run ~2 min)...')
        aqi_df     = fetch_historical_aqi(years=2)
        weather_df = fetch_weather_for_aqi_range(aqi_df)
        merged     = merge_aqi_weather(aqi_df, weather_df)
        features   = build_feature_matrix(merged)
        return xgb_train(features)


def get_forecast_df():
    model      = get_model()
    aqi_df     = fetch_historical_aqi(years=2)
    weather_df = fetch_weather_for_aqi_range(aqi_df)
    merged     = merge_aqi_weather(aqi_df, weather_df)
    features   = build_feature_matrix(merged)
    last_rows  = features.tail(20)                  # ≥14 rows for lag14/roll14
    fcast_w    = fetch_forecast_weather(n_days=8)   # real forecast, not historical archive
    live_aqi   = fetch_live_aqi()
    # Only use live reading if timestamp is within 48 hours — sensor 7710 has stale data
    _ts = live_aqi.get('timestamp')
    _fresh = False
    if _ts:
        try:
            _age = datetime.now(timezone.utc) - pd.Timestamp(_ts).tz_convert('UTC')
            _fresh = _age.total_seconds() < 48 * 3600
        except Exception:
            _fresh = False
    live_pm25 = live_aqi.get('pm25') if _fresh else None
    if not _fresh:
        logger.info(f'Live AQI reading is stale (ts={_ts}), not using as forecast anchor.')
    preds               = predict_next_days(model, last_rows, fcast_w, n_days=7,
                                            live_pm25=live_pm25)
    demand              = estimate_patient_demand(preds)
    demand['aqi_color'] = demand['aqi_category'].map(AQI_COLORS)
    return demand


# ── STARTUP: pre-train model if pkl missing so callbacks never block ──────────
try:
    xgb_load()
    logger.info('Model v3 found on disk.')
except FileNotFoundError:
    logger.info('Model v3 not found — pre-training on startup (takes ~60s)...')
    try:
        _aqi  = fetch_historical_aqi(years=2)
        _wdf  = fetch_weather_for_aqi_range(_aqi)
        _feat = build_feature_matrix(merge_aqi_weather(_aqi, _wdf))
        if not _feat.empty:
            xgb_train(_feat)
            logger.info('Model v3 pre-trained and saved.')
        else:
            logger.warning('Feature matrix empty — model not trained; charts may be blank.')
    except Exception as _exc:
        logger.error(f'Startup model training failed: {_exc}')


# ── APP ────────────────────────────────────────────────────────────────────────
app = Dash(__name__, title='KathAir', index_string=INDEX_STRING)

app.layout = html.Div([

    # ── header ────────────────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Div([
                html.Span('Kath'),
                html.Em('Air'),
            ], className='hdr-title'),
            html.Div(
                'Kathmandu  ·  Air Quality Intelligence Platform',
                className='hdr-sub',
            ),
        ]),
        html.Div([
            html.Div('Kathmandu, Nepal', className='hdr-city'),
            html.Div(id='live-clock'),
            html.Div('27.7172° N  85.3240° E',
                     style={'color': '#E1F5EE', 'fontSize': '0.66rem'}),
        ], className='hdr-meta'),
    ], className='hdr'),

    # ── intervals ─────────────────────────────────────────────────────────────
    dcc.Interval(id='live-interval',     interval=5  * 60 * 1000, n_intervals=0),
    dcc.Interval(id='forecast-interval', interval=30 * 60 * 1000, n_intervals=0),
    dcc.Interval(id='clock-interval',    interval=1000,            n_intervals=0),

    # ── kpi row ───────────────────────────────────────────────────────────────
    html.Div(id='kpi-row', className='kpi-grid'),

    # ── outdoor activity health tip ───────────────────────────────────────────
    html.Div([
        html.Strong('Outdoor Exercise Advisory  '),
        'During vigorous exercise, you breathe 10–20× more air per minute — '
        'PM2.5 affects runners and cyclists at much lower concentrations than '
        'WHO resting guidelines.  Thresholds above reflect exercise physiology, '
        'not resting exposure.',
    ], className='health-tip'),

    # ── primary: 90-day historical ────────────────────────────────────────────
    html.Div([
        html.Div('Historical PM2.5  —  90-Day Trend', className='slabel'),
        html.Div([
            dcc.Graph(id='hist-chart',
                      figure=go.Figure().update_layout(chart_layout()),
                      config={'displayModeBar': False},
                      style={'height': '300px'}),
        ], className='panel'),
    ], className='row'),

    # ── secondary: forecast + donut ───────────────────────────────────────────
    html.Div([
        html.Div([
            html.Div('7-Day Forecast  ·  PM2.5 & Estimated Demand',
                     className='slabel'),
            html.Div([
                dcc.Graph(id='forecast-chart',
                          figure=go.Figure().update_layout(chart_layout()),
                          config={'displayModeBar': False},
                          style={'height': '300px'}),
            ], className='panel'),
        ]),
        html.Div([
            html.Div('AQI Distribution', className='slabel'),
            html.Div([
                dcc.Graph(id='donut-chart',
                          figure=go.Figure().update_layout(chart_layout()),
                          config={'displayModeBar': False},
                          style={'height': '300px'}),
            ], className='panel'),
        ]),
    ], className='row2'),

    # ── forecast detail table ─────────────────────────────────────────────────
    html.Div([
        html.Div('Forecast Detail', className='slabel'),
        html.Div(id='forecast-table', className='tbl-wrap'),
    ], className='row'),

    # ── seasonal & monthly pattern analysis ───────────────────────────────────
    html.Div([
        html.Div('Seasonal & Monthly Pattern Analysis', className='slabel'),
        html.Div([
            html.Div([
                dcc.Graph(id='monthly-chart',
                          figure=go.Figure().update_layout(chart_layout()),
                          config={'displayModeBar': False},
                          style={'height': '340px'}),
            ], className='panel'),
            html.Div([
                dcc.Graph(id='seasonal-chart',
                          figure=go.Figure().update_layout(chart_layout()),
                          config={'displayModeBar': False},
                          style={'height': '340px'}),
            ], className='panel'),
            html.Div([
                dcc.Graph(id='weekday-chart',
                          figure=go.Figure().update_layout(chart_layout()),
                          config={'displayModeBar': False},
                          style={'height': '320px'}),
            ], className='panel', style={'gridColumn': '1 / -1'}),
        ], style={'display': 'grid',
                  'gridTemplateColumns': '1fr 1fr',
                  'gap': '14px'}),
    ], className='row'),

    # ── footer ────────────────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Span(className='fdot'),
            'OpenAQ  ·  Open-Meteo  ·  XGBoost 2-year model',
        ]),
        html.Div(
            'Baseline: ~120 respiratory admissions / day  ·  '
            'Surge % based on WHO AQI tiers'
        ),
    ], className='footer'),

], style={'minHeight': '100vh', 'background': COLORS["page_bg"]})


# ── CALLBACKS ──────────────────────────────────────────────────────────────────

_NST = timezone(timedelta(hours=5, minutes=45))

@callback(Output('live-clock', 'children'), Input('clock-interval', 'n_intervals'))
def update_clock(_):
    return datetime.now(_NST).strftime('%H:%M:%S  ·  %d %b %Y')


@callback(Output('kpi-row', 'children'), Input('live-interval', 'n_intervals'))
def update_kpi(_):
    aqi     = fetch_live_aqi()
    weather = fetch_current_weather()
    cat     = pm25_to_category(aqi.get('pm25'))

    def kc(label, value, unit='', bar=COLORS["nav_bg"]):
        v = str(value) if value is not None else '—'
        return html.Div([
            html.Div(style={
                'position': 'absolute', 'left': 0, 'top': 0,
                'width': '3px', 'height': '100%',
                'background': bar, 'borderRadius': '6px 0 0 6px',
            }),
            html.Div(label, className='kc-label'),
            html.Div([
                html.Span(v, className='kc-val'),
                html.Span(unit, className='kc-unit') if unit else None,
            ]),
        ], className='kc')

    acts = activity_safety(aqi.get('pm25'))
    _ACT_ICONS = {'Running': '🏃', 'Walking': '🚶', 'Cycling': '🚴'}

    def act_card(activity):
        a    = acts[activity]
        icon = _ACT_ICONS[activity]
        col  = a['color']
        return html.Div([
            html.Div(style={
                'position': 'absolute', 'left': 0, 'top': 0,
                'width': '3px', 'height': '100%',
                'background': col, 'borderRadius': '6px 0 0 6px',
            }),
            html.Div(f'{icon}  {activity}', className='kc-label'),
            html.Div(a['status'], className='act-status', style={'color': col}),
            html.Div(a['msg'],    className='act-msg'),
        ], className='kc', style={
            'borderBottom': f'3px solid {col}',
        })

    return [
        kc('PM2.5',       aqi.get('pm25'),              'µg/m³'),
        kc('PM10',        aqi.get('pm10'),               'µg/m³'),
        kc('Temperature', weather.get('temperature'),    '°C',   COLORS["nav_accent"]),
        kc('Humidity',    weather.get('humidity'),       '%',    COLORS["nav_accent"]),
        kc('Wind Speed',  weather.get('wind_speed'),     'km/h', COLORS["nav_accent"]),
        kc('Precip.',     weather.get('precipitation'),  'mm',   COLORS["nav_accent"]),
        # AQI category card — fixed amber styling
        html.Div([
            html.Div(style={
                'position': 'absolute', 'left': 0, 'top': 0,
                'width': '3px', 'height': '100%',
                'background': COLORS["aqi_moderate"], 'borderRadius': '6px 0 0 6px',
            }),
            html.Div('AQI Category', className='kc-label',
                     style={'color': '#854F0B'}),
            html.Div(cat, className='kc-badge', style={'color': '#633806'}),
        ], className='kc', style={
            'background': '#FAEEDA',
            'border': '0.5px solid #EF9F27',
            'borderBottom': '3px solid #EF9F27',
        }),
        act_card('Running'),
        act_card('Walking'),
        act_card('Cycling'),
    ]


@callback(
    Output('forecast-chart', 'figure'),
    Output('donut-chart',    'figure'),
    Output('forecast-table', 'children'),
    Input('forecast-interval', 'n_intervals'),
)
def update_forecast(_):
    try:
        df = get_forecast_df()
    except Exception as e:
        import traceback; logger.error(f'Forecast error: {e}\n{traceback.format_exc()}')
        ef = error_fig(str(e))
        err = html.Div(f'Error: {e}',
                       style={'color': COLORS["aqi_usg"], 'padding': '20px',
                              'fontFamily': 'DM Mono, monospace'})
        return ef, ef, err

    labels = df['date'].dt.strftime('%a %b %d')

    # ── combined forecast: PM2.5 bars + patient demand line (dual axis) ───────
    fc_fig = go.Figure()
    fc_fig.add_trace(go.Bar(
        x=labels,
        y=df['pm25_predicted'],
        marker_color=df['aqi_color'].tolist(),
        marker_opacity=0.82,
        marker_line_width=0,
        name='PM2.5 µg/m³',
        yaxis='y',
        hovertemplate='<b>%{x}</b><br>PM2.5: %{y:.1f} µg/m³<extra></extra>',
    ))
    fc_fig.add_trace(go.Scatter(
        x=labels,
        y=df['estimated_patients'],
        mode='lines+markers',
        line=dict(color=COLORS["forecast_line"], width=2.5),
        marker=dict(
            color=COLORS["forecast_line"], size=8,
            line=dict(color=COLORS["page_bg"], width=2),
        ),
        name='Est. Patients',
        yaxis='y2',
        hovertemplate='<b>%{x}</b><br>Est. patients: %{y}<extra></extra>',
    ))
    fc_fig.update_layout(chart_layout(
        yaxis=dict(
            title=dict(text='PM2.5 µg/m³',
                       font=dict(color=COLORS["text_secondary"], size=10)),
            gridcolor=COLORS["grid_line"], zeroline=False,
            tickfont=dict(color=COLORS["text_secondary"], family='DM Mono, monospace', size=10),
        ),
        yaxis2=dict(
            title=dict(text='Est. Patients',
                       font=dict(color=COLORS["forecast_line"], size=10)),
            overlaying='y', side='right',
            gridcolor='rgba(0,0,0,0)', zeroline=False,
            tickfont=dict(color=COLORS["forecast_line"], family='DM Mono, monospace', size=10),
        ),
        legend=dict(
            orientation='h', y=1.1, x=0,
            bgcolor='rgba(0,0,0,0)',
            font=dict(size=11, color=COLORS["text_secondary"]),
        ),
        bargap=0.28,
        margin=dict(l=40, r=56, t=32, b=40),
    ))

    # ── donut: AQI category distribution ──────────────────────────────────────
    cat_counts = df['aqi_category'].value_counts()
    dn_fig = go.Figure(go.Pie(
        labels=cat_counts.index,
        values=cat_counts.values,
        hole=0.64,
        marker_colors=[AQI_COLORS.get(c, COLORS["text_secondary"]) for c in cat_counts.index],
        marker_line=dict(color=COLORS["card_bg"], width=2),
        textinfo='label+percent',
        textfont=dict(color=COLORS["text_primary"], size=11, family='Inter, sans-serif'),
        hovertemplate='<b>%{label}</b><br>%{value} day(s)  ·  %{percent}<extra></extra>',
        rotation=90,
    ))
    dn_fig.update_layout(chart_layout(
        showlegend=False,
        margin=dict(l=16, r=16, t=16, b=16),
    ))

    # ── forecast detail table ─────────────────────────────────────────────────
    rows = []
    for _, row in df.iterrows():
        cat    = row['aqi_category']
        badge  = AQI_BADGE.get(cat, AQI_BADGE['Unknown'])
        surge  = round((row['estimated_patients'] / 120 - 1) * 100, 1)
        sc     = COLORS["aqi_usg"] if surge > 0 else COLORS["aqi_good"]
        rows.append(html.Tr([
            html.Td(row['date'].strftime('%A, %d %b')),
            html.Td(f"{row['pm25_predicted']:.1f}"),
            html.Td(html.Span(
                cat, className='pill',
                style={
                    'background': badge['bg'],
                    'color': badge['text'],
                    'border': f"1px solid {badge['text']}40",
                },
            )),
            html.Td(str(int(row['estimated_patients']))),
            html.Td(
                f"+{surge:.1f}%" if surge >= 0 else f"{surge:.1f}%",
                style={'color': sc, 'fontWeight': '600'},
            ),
        ]))

    table = html.Table([
        html.Thead(html.Tr([
            html.Th(h) for h in [
                'Date', 'PM2.5 µg/m³', 'AQI Category',
                'Est. Patients', 'Surge vs. Baseline',
            ]
        ])),
        html.Tbody(rows),
    ])

    return fc_fig, dn_fig, table


@callback(Output('hist-chart', 'figure'), Input('forecast-interval', 'n_intervals'))
def update_historical(_):
    try:
        last90 = fetch_historical_aqi(years=2).tail(90).copy()
    except Exception as e:
        import traceback; logger.error(f'Historical error: {e}\n{traceback.format_exc()}')
        return error_fig(str(e))

    x_min = last90['date'].min()
    x_max = last90['date'].max()

    fig = go.Figure()

    # WHO guideline bands as filled shapes
    fig.update_layout(shapes=[
        dict(type='rect', xref='x', yref='y',
             x0=x_min, x1=x_max, y0=0, y1=5,
             fillcolor='rgba(16,185,129,0.05)', line=dict(width=0)),
        dict(type='rect', xref='x', yref='y',
             x0=x_min, x1=x_max, y0=5, y1=15,
             fillcolor='rgba(245,158,11,0.05)', line=dict(width=0)),
    ])

    fig.add_trace(go.Scatter(
        x=last90['date'],
        y=last90['pm25'],
        mode='lines',
        line=dict(color=COLORS["nav_bg"], width=1.5, shape='spline', smoothing=0.3),
        fill='tozeroy',
        fillcolor='rgba(27,58,75,0.07)',
        hovertemplate='%{x|%b %d, %Y}<br><b>PM2.5: %{y:.1f} µg/m³</b><extra></extra>',
        showlegend=False,
    ))
    fig.add_hline(y=5,  line_dash='dot', line_color=COLORS["who_annual"], line_width=1,
                  annotation_text='WHO Annual 5 µg/m³',
                  annotation_font_color=COLORS["who_annual"], annotation_font_size=10,
                  annotation_position='top right')
    fig.add_hline(y=15, line_dash='dot', line_color=COLORS["who_24h"], line_width=1,
                  annotation_text='WHO 24h 15 µg/m³',
                  annotation_font_color=COLORS["who_24h"], annotation_font_size=10,
                  annotation_position='top right')
    fig.update_layout(chart_layout(
        yaxis_title='µg/m³',
        showlegend=False,
    ))
    return fig


def pm25_bar_colors(values):
    """Map PM2.5 values to Slate Teal AQI palette colors."""
    return [aqi_color(v) for v in values]


@callback(
    Output('monthly-chart',  'figure'),
    Output('seasonal-chart', 'figure'),
    Output('weekday-chart',  'figure'),
    Input('forecast-interval', 'n_intervals'),
)
def update_patterns(_):
    try:
        hist = fetch_historical_aqi(years=2).copy()
        hist['date']  = pd.to_datetime(hist['date'])
        hist['month'] = hist['date'].dt.month
        hist['dow']   = hist['date'].dt.dayofweek
        hist['season'] = hist['month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3:  'Spring',  4: 'Spring',  5: 'Spring',
            6:  'Summer',  7: 'Summer',  8: 'Summer',
            9:  'Autumn', 10: 'Autumn', 11: 'Autumn',
        })
    except Exception as e:
        import traceback; logger.error(f'Pattern error: {e}\n{traceback.format_exc()}')
        ef = error_fig(str(e))
        return ef, ef, ef

    # ── monthly ───────────────────────────────────────────────────────────────
    MONTH_NAMES = ['Jan','Feb','Mar','Apr','May','Jun',
                   'Jul','Aug','Sep','Oct','Nov','Dec']
    monthly = hist.groupby('month')['pm25'].mean().reindex(range(1, 13))
    monthly_vals   = monthly.values
    monthly_labels = [MONTH_NAMES[i - 1] for i in monthly.index]
    mo_fig = go.Figure(go.Bar(
        x=monthly_labels,
        y=monthly_vals.round(1),
        marker_color=pm25_bar_colors(monthly_vals),
        marker_opacity=0.85,
        marker_line_width=0,
        text=monthly_vals.round(1),
        textposition='outside',
        textfont=dict(color=COLORS["text_secondary"], size=10,
                      family='DM Mono, monospace'),
        hovertemplate='<b>%{x}</b><br>Avg PM2.5: %{y:.1f} µg/m³<extra></extra>',
    ))
    mo_fig.update_layout(chart_layout(
        title=dict(text='<b>Avg PM2.5 by Month</b>',
                   font=dict(color=COLORS["text_primary"], size=17, family='Playfair Display, serif'), x=0, pad=dict(l=0)),
        yaxis=dict(
            title=dict(text='µg/m³'),
            range=[0, float(monthly_vals.max()) * 1.22],
            dtick=15,
            gridcolor=COLORS["grid_line"], linecolor='rgba(0,0,0,0)', zeroline=False,
            tickfont=dict(color=COLORS["text_secondary"], family='DM Mono, monospace', size=10),
        ),
        showlegend=False,
        bargap=0.25,
        margin=dict(l=48, r=24, t=44, b=36),
    ))

    # ── seasonal ──────────────────────────────────────────────────────────────
    SEASON_ORDER = ['Winter', 'Spring', 'Summer', 'Autumn']
    seasonal = hist.groupby('season')['pm25'].mean().reindex(SEASON_ORDER)
    sea_vals = seasonal.values
    se_fig = go.Figure(go.Bar(
        x=SEASON_ORDER,
        y=sea_vals.round(1),
        marker_color=pm25_bar_colors(sea_vals),
        marker_opacity=0.85,
        marker_line_width=0,
        text=sea_vals.round(1),
        textposition='outside',
        textfont=dict(color=COLORS["text_secondary"], size=10,
                      family='DM Mono, monospace'),
        hovertemplate='<b>%{x}</b><br>Avg PM2.5: %{y:.1f} µg/m³<extra></extra>',
    ))
    se_fig.update_layout(chart_layout(
        title=dict(text='<b>Avg PM2.5 by Season</b>',
                   font=dict(color=COLORS["text_primary"], size=17, family='Playfair Display, serif'), x=0, pad=dict(l=0)),
        yaxis=dict(
            title=dict(text='µg/m³'),
            range=[0, float(sea_vals.max()) * 1.22],
            dtick=15,
            gridcolor=COLORS["grid_line"], linecolor='rgba(0,0,0,0)', zeroline=False,
            tickfont=dict(color=COLORS["text_secondary"], family='DM Mono, monospace', size=10),
        ),
        showlegend=False,
        bargap=0.35,
        margin=dict(l=48, r=24, t=44, b=36),
    ))

    # ── day of week ───────────────────────────────────────────────────────────
    DOW_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    weekday = hist.groupby('dow')['pm25'].mean().reindex(range(7))
    dow_vals = weekday.values
    wd_fig = go.Figure(go.Bar(
        x=DOW_NAMES,
        y=dow_vals.round(1),
        marker_color=pm25_bar_colors(dow_vals),
        marker_opacity=0.85,
        marker_line_width=0,
        text=dow_vals.round(1),
        textposition='outside',
        textfont=dict(color=COLORS["text_secondary"], size=10,
                      family='DM Mono, monospace'),
        hovertemplate='<b>%{x}</b><br>Avg PM2.5: %{y:.1f} µg/m³<extra></extra>',
    ))
    wd_fig.update_layout(chart_layout(
        title=dict(text='<b>Avg PM2.5 by Day of Week</b>',
                   font=dict(color=COLORS["text_primary"], size=17, family='Playfair Display, serif'), x=0, pad=dict(l=0)),
        yaxis=dict(
            title=dict(text='µg/m³'),
            range=[0, float(dow_vals.max()) * 1.22],
            dtick=15,
            gridcolor=COLORS["grid_line"], linecolor='rgba(0,0,0,0)', zeroline=False,
            tickfont=dict(color=COLORS["text_secondary"], family='DM Mono, monospace', size=10),
        ),
        showlegend=False,
        bargap=0.45,
        margin=dict(l=48, r=24, t=44, b=36),
    ))

    return mo_fig, se_fig, wd_fig


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=8055)
