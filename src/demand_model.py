import pandas as pd

BASELINE_PATIENTS = 120

# Activity safety thresholds — exercise raises breathing rate 10-20x,
# so safe PM2.5 limits are much lower than WHO resting guidelines.
_ACT = {
    'Running': [
        (12,  'Safe',    'Great day — go run!'),
        (25,  'OK',      'Keep it short & easy'),
        (50,  'Caution', 'Slow pace, cut distance'),
        (float('inf'), 'Avoid', 'Skip the run today'),
    ],
    'Cycling': [
        (25,  'Safe',    'Good conditions'),
        (50,  'OK',      'Avoid busy roads'),
        (75,  'Caution', 'Wear a mask'),
        (float('inf'), 'Avoid', 'Stay off the bike'),
    ],
    'Walking': [
        (50,  'Safe',    'Fine for a walk'),
        (75,  'OK',      'Keep walk short'),
        (100, 'Caution', 'Limit outdoor time'),
        (float('inf'), 'Avoid', 'Stay indoors'),
    ],
}

_ACT_COLORS = {
    'Safe':    '#1D9E75',
    'OK':      '#9FE1CB',
    'Caution': '#EF9F27',
    'Avoid':   '#D85A30',
}


def activity_safety(pm25):
    """Return safety status dict for running, cycling, walking at given PM2.5."""
    if pm25 is None:
        return {a: {'status': '—', 'msg': 'No data', 'color': '#888888'} for a in _ACT}
    result = {}
    for activity, bands in _ACT.items():
        for threshold, status, msg in bands:
            if float(pm25) <= threshold:
                result[activity] = {'status': status, 'msg': msg,
                                    'color': _ACT_COLORS[status]}
                break
    return result
CATEGORY_RR = {'Good': 0.00, 'Moderate': 0.05,
               'Unhealthy for Sensitive Groups': 0.15,
               'Unhealthy': 0.30, 'Very Unhealthy': 0.55,
               'Hazardous': 0.85, 'Unknown': 0.10}

PM25_BP = [(0, 12.0, 'Good'), (12.1, 35.4, 'Moderate'),
           (35.5, 55.4, 'Unhealthy for Sensitive Groups'),
           (55.5, 150.4, 'Unhealthy'), (150.5, 250.4, 'Very Unhealthy'),
           (250.5, 9999, 'Hazardous')]


def pm25_to_category(pm25):
    for lo, hi, label in PM25_BP:
        if lo <= pm25 <= hi:
            return label
    return 'Unknown'


def estimate_patient_demand(predictions):
    df = predictions.copy()
    df['aqi_category']       = df['pm25_predicted'].apply(pm25_to_category)
    df['surge_pct']          = df['aqi_category'].map(CATEGORY_RR).fillna(0.10)
    df['estimated_patients'] = (BASELINE_PATIENTS * (1 + df['surge_pct'])).round(0).astype(int)
    return df