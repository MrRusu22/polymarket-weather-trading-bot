"""
Utilies for the EGLC HeatSeeker app.
"""
import json
import os
import warnings
import psutil
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st
import requests
import lightgbm as lgb
from catboost import CatBoostRegressor
from scipy.stats import norm
import joblib
from typing import Optional

# --- Constants ---
# Correctly navigate three levels up from src/dashboard/dashboard_utils.py to the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PAPER_TRADES_FILE = os.path.join(DATA_DIR, "paper_trades.json")
PROB_HISTORY_FILE = os.path.join(DATA_DIR, "probability_history.json")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")

EGLC_LAT = 51.5053
EGLC_LON = 0.0553
EGLL_LAT = 51.4700
EGLL_LON = -0.4543
FORECAST_API = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"

TEMP_BINS = [
    ("< 8C", -np.inf, 7.5), ("8C", 7.5, 8.5), ("9C", 8.5, 9.5),
    ("10C", 9.5, 10.5), ("11C", 10.5, 11.5), ("12C", 11.5, 12.5),
    ("> 12C", 12.5, np.inf),
]

# --- Configuration ---

def load_config():
    """Load or create config file."""
    os.makedirs(DATA_DIR, exist_ok=True)
    default_config = {
        "mode": "SIMULATION", "initial_bankroll": 1000.0, "max_stake_pct": 5.0,
        "edge_threshold": 15.0, "auto_trade": False, "telegram_bot_token": "",
        "telegram_chat_id": "", "polymarket_api_key": "", "polymarket_api_secret": "",
        "polymarket_passphrase": "", "alerts_enabled": False, "alert_on_signal": True,
        "alert_on_trade": True, "alert_on_resolution": True, "discord_guild_id": ""
    }
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            saved_config = json.load(f)
            for key, value in default_config.items():
                if key not in saved_config:
                    saved_config[key] = value
            return saved_config
    return default_config

def save_config(config):
    """Save config to file."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)

# --- Data Loading ---

@st.cache_resource
def load_models():
    """Load trained LightGBM and CatBoost models and calibration parameters."""
    models = {}
    for quantile in ["p10", "p50", "p90"]:
        model_path = os.path.join(MODEL_DIR, f"eglc_{quantile}.lgb")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                models[quantile] = lgb.Booster(model_file=model_path)
        except Exception as e:
            st.error(f"Failed to load model eglc_{quantile}.lgb: {e}")
            models[quantile] = None

    # Load CatBoost models if available (backward compatible)
    for quantile in ["p10", "p50", "p90"]:
        cb_path = os.path.join(MODEL_DIR, f"eglc_{quantile}_catboost.cbm")
        if os.path.exists(cb_path):
            try:
                models[f"catboost_{quantile}"] = CatBoostRegressor().load_model(cb_path)
            except Exception as e:
                st.warning(f"Failed to load CatBoost model {quantile}: {e}")
                models[f"catboost_{quantile}"] = None
        else:
            models[f"catboost_{quantile}"] = None

    # Load P50 isotonic calibrator if available
    iso_p50_path = os.path.join(MODEL_DIR, "p50_isotonic_calibrator.pkl")
    if os.path.exists(iso_p50_path):
        try:
            models["iso_p50"] = joblib.load(iso_p50_path)
        except Exception as e:
            st.warning(f"Failed to load P50 isotonic calibrator: {e}")
            models["iso_p50"] = None
    else:
        models["iso_p50"] = None

    try:
        with open(os.path.join(MODEL_DIR, "calibration_params.json"), "r") as f:
            calibration = json.load(f)
    except Exception as e:
        st.error(f"Failed to load calibration parameters: {e}")
        calibration = {}
    return models, calibration

@st.cache_data(ttl=60)
def load_paper_trades():
    """Load paper trades data."""
    if os.path.exists(PAPER_TRADES_FILE):
        with open(PAPER_TRADES_FILE, "r") as f:
            return json.load(f)
    return {"bankroll": 1000.0, "trades": [], "history": []}

@st.cache_data(ttl=60)
def load_probability_history():
    """Load probability history data for all active dates."""
    if os.path.exists(PROB_HISTORY_FILE):
        try:
            with open(PROB_HISTORY_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_paper_trades(data):
    """Save paper trades."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(PAPER_TRADES_FILE, "w") as f:
        json.dump(data, f, indent=2)

# --- API Fetching ---

@st.cache_data(ttl=900)
def fetch_weather_data():
    """Fetch historical + forecast weather data."""
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=35)
    params = {"latitude": EGLC_LAT, "longitude": EGLC_LON, "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "sunshine_duration", "wind_speed_10m_max", "wind_direction_10m_dominant", "pressure_msl_mean", "cloud_cover_mean", "dew_point_2m_mean", "shortwave_radiation_sum"], "timezone": "UTC"}
    hist_params = {**params, "start_date": start_date.isoformat(), "end_date": end_date.isoformat()}
    hist_resp = requests.get(HISTORICAL_API, params=hist_params)
    hist_data = hist_resp.json()
    fcst_params = {**params, "forecast_days": 7}
    fcst_resp = requests.get(FORECAST_API, params=fcst_params)
    fcst_data = fcst_resp.json()
    def to_df(data):
        return pd.DataFrame({"date": pd.to_datetime(data["daily"]["time"]), "tmax": data["daily"]["temperature_2m_max"], "tmin": data["daily"]["temperature_2m_min"], "prcp": data["daily"]["precipitation_sum"], "tsun": data["daily"]["sunshine_duration"], "wspd": data["daily"]["wind_speed_10m_max"], "wdir": data["daily"]["wind_direction_10m_dominant"], "pres": data["daily"]["pressure_msl_mean"], "cloud_cover": data["daily"]["cloud_cover_mean"], "dewpoint": data["daily"]["dew_point_2m_mean"], "shortwave_radiation_sum": data["daily"].get("shortwave_radiation_sum")}).set_index("date")
    hist_df, fcst_df = to_df(hist_data), to_df(fcst_data)
    hist_df = hist_df[hist_df.index < fcst_df.index.min()]
    df = pd.concat([hist_df, fcst_df])

    # Fetch EGLL (Heathrow) daily tmax for spatial_bias
    try:
        egll_p = {"latitude": EGLL_LAT, "longitude": EGLL_LON, "daily": ["temperature_2m_max"], "timezone": "UTC"}
        egll_hist = requests.get(HISTORICAL_API, params={**egll_p, "start_date": start_date.isoformat(), "end_date": end_date.isoformat()}, timeout=10).json()
        egll_fcst = requests.get(FORECAST_API, params={**egll_p, "forecast_days": 7}, timeout=10).json()
        def egll_to_df(data):
            return pd.DataFrame({"date": pd.to_datetime(data["daily"]["time"]), "egll_tmax": data["daily"]["temperature_2m_max"]}).set_index("date")
        egll_h, egll_f = egll_to_df(egll_hist), egll_to_df(egll_fcst)
        egll_h = egll_h[egll_h.index < egll_f.index.min()]
        df = df.join(pd.concat([egll_h, egll_f]), how="left")
    except Exception:
        df["egll_tmax"] = np.nan

    # Fetch hourly DNI and surface pressure
    try:
        hp = {"latitude": EGLC_LAT, "longitude": EGLC_LON, "hourly": ["direct_normal_irradiance", "surface_pressure"], "timezone": "UTC"}
        hh = requests.get(HISTORICAL_API, params={**hp, "start_date": start_date.isoformat(), "end_date": end_date.isoformat()}, timeout=15).json()
        hf = requests.get(FORECAST_API, params={**hp, "forecast_days": 7}, timeout=15).json()
        def hourly_to_df(data):
            return pd.DataFrame({"time": pd.to_datetime(data["hourly"]["time"]), "dni": data["hourly"]["direct_normal_irradiance"], "surface_pressure": data["hourly"]["surface_pressure"]})
        hh_df, hf_df = hourly_to_df(hh), hourly_to_df(hf)
        hh_df = hh_df[hh_df["time"] < hf_df["time"].min()]
        hourly = pd.concat([hh_df, hf_df])
        hourly["date"] = hourly["time"].dt.normalize()
        hourly["hour"] = hourly["time"].dt.hour
        # DNI: daily max
        df = df.join(hourly.groupby("date")["dni"].max().rename("direct_normal_irradiance"), how="left")
        # Pressure velocity: 6-hour change (12:00 - 06:00 UTC)
        p06 = hourly[hourly["hour"] == 6].set_index("date")["surface_pressure"]
        p12 = hourly[hourly["hour"] == 12].set_index("date")["surface_pressure"]
        df = df.join((p12 - p06).rename("pressure_velocity"), how="left")
        # Surface pressure: daily mean
        df = df.join(hourly.groupby("date")["surface_pressure"].mean().rename("surface_pressure"), how="left")
    except Exception:
        df["direct_normal_irradiance"] = np.nan
        df["pressure_velocity"] = np.nan
        df["surface_pressure"] = np.nan

    return df

@st.cache_data(ttl=300)
def fetch_microclimate_data():
    """Fetch current temperatures for EGLC and EGLL."""
    try:
        params = {"latitude": [EGLC_LAT, EGLL_LAT], "longitude": [EGLC_LON, EGLL_LON], "current": ["temperature_2m", "wind_speed_10m", "wind_direction_10m"], "timezone": "UTC"}
        data = requests.get(FORECAST_API, params=params, timeout=10).json()
        eglc_data = data[0].get("current", {}) if isinstance(data, list) else data.get("current", {})
        egll_data = data[1].get("current", {}) if isinstance(data, list) else {}
        eglc_temp, egll_temp = eglc_data.get("temperature_2m", 0), egll_data.get("temperature_2m", eglc_data.get("temperature_2m", 0))
        divergence = eglc_temp - egll_temp
        is_easterly = 45 <= eglc_data.get("wind_direction_10m", 0) <= 135
        return {"eglc_temp": eglc_temp, "egll_temp": egll_temp, "divergence": divergence, "wind_direction": eglc_data.get("wind_direction_10m", 0), "is_easterly": is_easterly, "thames_cooling": divergence < -0.5 and is_easterly, "timestamp": datetime.now().isoformat()}
    except Exception as e:
        return {"error": str(e)}

@st.cache_data(ttl=300)
def fetch_polymarket_event(date: datetime) -> Optional[dict]:
    month_name = date.strftime("%B").lower()
    day_str = str(date.day)
        
    try:        
        # Search page URL
        search_url = f"https://polymarket.com/search?q=highest+temperature+in+london+on+{month_name}+{day_str}"
                
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        resp = requests.get(search_url, headers=headers, timeout=10)
        resp.raise_for_status()
                
        # Look for event URLs in the HTML
        import re
        pattern = rf'/event/(highest-temperature-in-london-on-{month_name}-{day_str}(?:-\d+)?)'
        matches = re.findall(pattern, resp.text)
                
        if matches:
            slug = matches[0]
            
            # Step 2: Fetch the event using the slug
            event_resp = requests.get(
                f"{GAMMA_API}/events",
                params={"slug": slug},
                timeout=10
            )
            event_resp.raise_for_status()
            events = event_resp.json()
                        
            if events and len(events) > 0:
                return events[0]
        
        print(f"  [WARNING] Could not find slug on website for {month_name} {day_str}")
        return None
        
    except Exception as e:
        print(f"  [ERROR] Exception in fetch_polymarket_event: {e}")
        import traceback
        traceback.print_exc()
        return None

@st.cache_data(ttl=300)
def fetch_market_prices_for_event(event_id: str, event_markets_json: str):
    """Fetch prices for all markets in an event."""
    prices = {}
    try:
        markets = json.loads(event_markets_json) if isinstance(event_markets_json, str) else event_markets_json
        for market in markets:
            outcome = market.get("groupItemTitle", "") or market.get("outcome", "")
            if not outcome: continue
            token_ids = market.get("clobTokenIds", [])
            if isinstance(token_ids, str): token_ids = json.loads(token_ids)
            if token_ids:
                try:
                    resp = requests.get(f"{CLOB_API}/midpoint", params={"token_id": token_ids[0]}, timeout=5)
                    if resp.status_code == 200 and (mid := float(resp.json().get("mid", 0))) > 0:
                        prices[outcome] = mid
                except Exception: pass
            if not prices.get(outcome) and (outcome_prices := market.get("outcomePrices", "[]")):
                if isinstance(outcome_prices, str): outcome_prices = json.loads(outcome_prices)
                if outcome_prices: prices[outcome] = float(outcome_prices[0])
    except Exception as e:
        st.warning(f"Error parsing market prices: {e}")
    return prices

@st.cache_data(ttl=120)
def fetch_current_market_prices(trades):
    """Fetch current market prices for active positions."""
    trades_by_date = {}
    for trade in trades:
        if trade.get("status") == "PENDING":
            trades_by_date.setdefault(trade.get("target_date"), []).append(trade)
    prices_cache = {}
    for date_str in trades_by_date:
        try:
            event, market_prices, _ = get_polymarket_prices_for_date(datetime.fromisoformat(date_str) if isinstance(date_str, str) else date_str)
            if market_prices: prices_cache[date_str] = market_prices
        except Exception: pass
    updated_trades = []
    for trade in trades:
        trade_copy = trade.copy()
        if trade_copy.get("status") == "PENDING":
            target_date, bin_name, entry_price = trade_copy.get("target_date"), trade_copy.get("bin", ""), trade_copy.get("market_price", 0.5)
            current_price = entry_price
            if target_date in prices_cache:
                market_prices = prices_cache[target_date]
                if bin_name in market_prices: current_price = market_prices[bin_name]
                else:
                    for outcome, price in market_prices.items():
                        if outcome.lower().replace("°", "").replace(" ", "") == bin_name.lower().replace("°", "").replace(" ", ""):
                            current_price = price
                            break
            trade_copy["current_price"] = current_price
            trade_copy["unrealized_pnl"] = (current_price - entry_price) * trade_copy.get("amount", 0) / entry_price if entry_price > 0 else 0
        updated_trades.append(trade_copy)
    return updated_trades

# --- Feature Engineering & Predictions ---

@st.cache_data(ttl=900)
def engineer_features(df):
    """Calculate all features."""
    df = df.copy()
    if df["tsun"].max() > 1000: df["tsun"] /= 60
    df["lag1_tmax"] = df["tmax"].shift(1)
    df["roll3_tmax"] = df["tmax"].rolling(window=3, min_periods=1).mean().shift(1)
    df["thames_temp_proxy"] = df["tmin"].rolling(window=30, min_periods=1).mean()
    df["pres_delta"] = df["pres"].diff()
    df["sun_wind"] = df["tsun"] / (df["wspd"] + 1)
    df["vis_proxy"] = df["tmax"] - df["dewpoint"]
    day_of_year = df.index.dayofyear
    df["day_sin"], df["day_cos"] = np.sin(2 * np.pi * day_of_year / 365), np.cos(2 * np.pi * day_of_year / 365)
    wdir_rad = np.radians(df["wdir"])
    df["wdir_sin"], df["wdir_cos"] = np.sin(wdir_rad), np.cos(wdir_rad)
    df["easterly_flag"] = ((df["wdir"] >= 45) & (df["wdir"] <= 135)).astype(int)
    df["is_synthetic"] = 0
    # Spatial bias: EGLC - Heathrow divergence (lagged 1 day to prevent data leakage)
    if "egll_tmax" in df.columns:
        df["spatial_bias"] = (df["tmax"] - df["egll_tmax"]).shift(1)
    else:
        df["spatial_bias"] = 0
    return df

# v5.2 Lite: Features pruned by RFE (still fetched for runtime logic, excluded from model)
DROPPED_FEATURES = ["is_synthetic", "pres", "tsun", "prcp", "pressure_velocity", "wspd", "tmin"]

def get_feature_columns():
    """All engineered features (used for dropna, feature engineering)."""
    return ["tmin", "lag1_tmax", "roll3_tmax", "pres_delta", "sun_wind", "prcp", "wdir", "wspd", "pres", "tsun", "day_sin", "day_cos", "cloud_cover", "is_synthetic", "wdir_sin", "wdir_cos", "easterly_flag", "thames_temp_proxy", "dewpoint", "vis_proxy", "shortwave_radiation_sum", "direct_normal_irradiance", "pressure_velocity", "spatial_bias", "surface_pressure"]

def get_model_feature_columns():
    """v5.2 Lite: Only features the model was trained on (18 of 25)."""
    return [c for c in get_feature_columns() if c not in DROPPED_FEATURES]

@st.cache_data(ttl=900, hash_funcs={dict: lambda x: str(sorted(x.keys()))})
def get_predictions(models, calibration, df):
    """Generate 7-day predictions using v5.2 Lite model features."""
    if not models or any(models.get(k) is None for k in ["p10", "p50", "p90"]): return []
    predictions, model_cols, today = [], get_model_feature_columns(), pd.Timestamp(datetime.now(timezone.utc).date())
    for i in range(7):
        date = today + pd.Timedelta(days=i)
        if date in df.index:
            X = df.loc[date][model_cols].values.reshape(1, -1)
            X_df = pd.DataFrame([df.loc[date][model_cols].values], columns=model_cols)
            X_df["easterly_flag"] = X_df["easterly_flag"].astype(int)
            try:
                p10 = models["p10"].predict(X)[0] + calibration.get("shift_p10", 0)
                p90 = models["p90"].predict(X)[0] + calibration.get("shift_p90", 0)

                # P50: blend if CatBoost available (60% LGBM + 40% CatBoost)
                lgbm_p50 = models["p50"].predict(X)[0]
                if models.get("catboost_p50") is not None:
                    cb_p50 = models["catboost_p50"].predict(X_df)[0]
                    p50 = 0.6 * lgbm_p50 + 0.4 * cb_p50
                else:
                    p50 = lgbm_p50

                # Apply isotonic calibration to P50 if available
                if models.get("iso_p50") is not None:
                    p50 = float(models["iso_p50"].predict([p50])[0])

                predictions.append({"date": date, "forecast": df.loc[date]["tmax"], "p10": p10, "p50": p50, "p90": p90, "probs": calculate_bin_probabilities(p10, p50, p90)})
            except Exception as e:
                st.warning(f"Error generating predictions: {e}")
    return predictions

# --- Trading Logic & Calculations ---

def calculate_bin_probabilities(p10, p50, p90):
    """Calculate probability for each temperature bin."""
    mu, sigma = p50, (p90 - p10) / 2.56
    if sigma <= 0: sigma = 0.5
    return {name: norm.cdf(upper, loc=mu, scale=sigma) - norm.cdf(lower, loc=mu, scale=sigma) for name, lower, upper in TEMP_BINS}

def parse_market_bin(outcome: str) -> dict:
    """Parse a Polymarket outcome string into bin logic."""
    outcome_lower = outcome.lower().replace("°", "").replace("c", "").strip()
    if "or higher" in outcome_lower or "or more" in outcome_lower: return {"type": "gte", "value": int(''.join(filter(str.isdigit, outcome_lower.split("or")[0])))}
    if "or lower" in outcome_lower or "or less" in outcome_lower: return {"type": "lte", "value": int(''.join(filter(str.isdigit, outcome_lower.split("or")[0])))}
    if "to" in outcome_lower or "-" in outcome_lower:
        parts = outcome_lower.replace("-", " to ").split("to")
        return {"type": "range", "low": int(''.join(filter(str.isdigit, parts[0]))), "high": int(''.join(filter(str.isdigit, parts[1])))}
    try: return {"type": "exact", "value": int(''.join(filter(str.isdigit, outcome_lower)))}
    except ValueError: return {"type": "unknown", "raw": outcome}

def calculate_model_prob_for_market_bin(bin_info: dict, model_probs: dict, p10: float=None, p50: float=None, p90: float=None) -> float:
    """Calculate model probability for a market bin."""
    if p10 is not None and p50 is not None and p90 is not None:
        mu, sigma = p50, (p90 - p10) / 2.56
        if sigma <= 0: sigma = 0.5
        if bin_info["type"] == "exact": return norm.cdf(bin_info["value"] + 0.5, loc=mu, scale=sigma) - norm.cdf(bin_info["value"] - 0.5, loc=mu, scale=sigma)
        if bin_info["type"] == "gte": return 1 - norm.cdf(bin_info["value"] - 0.5, loc=mu, scale=sigma)
        if bin_info["type"] == "lte": return norm.cdf(bin_info["value"] + 0.5, loc=mu, scale=sigma)
        if bin_info["type"] == "range": return norm.cdf(bin_info["high"] + 0.5, loc=mu, scale=sigma) - norm.cdf(bin_info["low"] - 0.5, loc=mu, scale=sigma)
        return 0.0
    return 0.0 # Fallback not implemented for brevity

def get_polymarket_prices_for_date(target_date):
    """Fetch and validate Polymarket prices for a specific date."""
    from datetime import datetime
    
    # Convert to datetime object if it's a string
    if isinstance(target_date, str):
        date_obj = datetime.strptime(target_date, "%Y-%m-%d")
    elif hasattr(target_date, 'strftime'):
        date_obj = target_date
    else:
        print(f"[ERROR] Invalid date format: {target_date}")
        return None, None, None
    
    print(f"[DEBUG] Dashboard fetching event for: {date_obj.strftime('%B %d, %Y')}")
    
    # Now pass the datetime object
    event = fetch_polymarket_event(date_obj)
    
    if not event:
        print(f"[DEBUG] fetch_polymarket_event returned None for {date_obj}")
        return None, None, None
    
    print(f"[DEBUG] Event found: {event.get('title')}")
    
    prices = fetch_market_prices_for_event(event.get("id", ""), json.dumps(event.get("markets", [])))
    
    if not prices:
        print(f"[DEBUG] fetch_market_prices_for_event returned None")
        return None, None, None
    
    print(f"[DEBUG] Prices fetched: {len(prices)} markets")
    
    return event, prices, validate_market_prices(prices)

def validate_market_prices(prices: dict) -> dict:
    """Validate market prices to detect uninitialized/stale markets."""
    if not prices or len(price_values := [p for p in prices.values() if p > 0]) < 2:
        return {"is_valid": False, "reason": "No/few prices available"}
    stats = {"avg": np.mean(price_values), "std": np.std(price_values), "range": max(price_values) - min(price_values)}
    if sum(1 for p in price_values if 0.45 <= p <= 0.55) / len(price_values) >= 0.8 and stats["std"] < 0.05:
        return {"is_valid": False, "reason": "Market appears uninitialized", "stats": stats}
    if stats["range"] < 0.10 and len(price_values) >= 4:
        return {"is_valid": False, "reason": f"Prices too uniform (range: {stats['range']*100:.1f}%)", "stats": stats}
    return {"is_valid": True, "reason": "Prices look valid", "stats": stats}

BASELINE_MAE = 0.50    # Historical reference: half-Kelly was calibrated at this MAE
MAX_KELLY_FRACTION = 0.75  # Safety cap: never exceed 3/4 Kelly

# Regime Detection Thresholds
REGIME_PRESSURE_VELOCITY_HIGH = 4.0
REGIME_PRESSURE_VELOCITY_MED = 2.0

def detect_regime_shift(pressure_velocity=None, sigma=None, historical_sigma_p80=1.2):
    """
    Detect weather regime and return (risk_multiplier, regime_label).
    Mirrors the logic in sniper_engine.py.
    """
    pv = abs(pressure_velocity) if pressure_velocity is not None else 0.0
    high_sigma = sigma is not None and sigma > historical_sigma_p80
    if pv > REGIME_PRESSURE_VELOCITY_HIGH or (pv > REGIME_PRESSURE_VELOCITY_MED and high_sigma):
        return 0.25, f"CHAOTIC (pv={pv:.1f}hPa)"
    if pv > REGIME_PRESSURE_VELOCITY_MED or high_sigma:
        return 0.50, f"TRANSITIONAL (pv={pv:.1f}hPa)"
    return 1.0, f"STABLE (pv={pv:.1f}hPa)"

def get_kelly_fraction(target_date=None, model_mae=None, regime_multiplier=1.0) -> tuple:
    """Determine Kelly fraction based on time-decay, model confidence (MAE), and regime."""
    base = 0.5  # Half-Kelly baseline

    # Time-decay: go Full-Kelly after 10AM on trade day
    if target_date:
        target = (datetime.fromisoformat(target_date) if isinstance(target_date, str) else target_date).date()
        if datetime.now(timezone.utc).date() == target and datetime.now(timezone.utc).hour >= 10:
            base = 1.0

    # MAE-adjusted: lower MAE = higher confidence = larger fraction
    if model_mae and model_mae > 0:
        confidence_boost = min(BASELINE_MAE / model_mae, 1.5)  # Cap boost at 1.5x
        base = base * confidence_boost

    # Apply regime multiplier
    base = base * regime_multiplier

    fraction = min(base, MAX_KELLY_FRACTION)

    # Label for display
    regime_tag = "" if regime_multiplier >= 1.0 else f", regime={regime_multiplier:.0%}"
    if model_mae and model_mae > 0:
        label = f"MAE-Kelly ({fraction:.0%}, MAE={model_mae:.3f}{regime_tag})"
    elif base >= 1.0:
        label = f"Full-Kelly (post-10AM, capped {fraction:.0%}{regime_tag})"
    else:
        label = f"Half-Kelly ({fraction:.0%}{regime_tag})"

    return fraction, label

def kelly_stake(edge: float, odds: float, bankroll: float, max_pct: float=5.0,
                target_date=None, model_mae=None, regime_multiplier=1.0) -> tuple:
    """Calculate Kelly stake with time-decay, MAE confidence, and regime adjustment."""
    if edge <= 0 or odds <= 0: return 0, "No edge"
    fraction, label = get_kelly_fraction(target_date, model_mae=model_mae,
                                         regime_multiplier=regime_multiplier)
    return min(bankroll * (edge / odds) * fraction, bankroll * (max_pct / 100)), label

def half_kelly_stake(edge: float, odds: float, bankroll: float, max_pct: float=5.0,
                     model_mae=None) -> float:
    """Calculate Kelly stake (MAE-adjusted if available)."""
    stake, _ = kelly_stake(edge, odds, bankroll, max_pct, model_mae=model_mae)
    return stake

@st.cache_data(ttl=300)
def calculate_risk_metrics(paper_data, initial_bankroll=1000.0):
    """Calculate risk metrics like Sharpe, max drawdown, etc."""
    metrics = {"sharpe_ratio": 0.0, "max_drawdown": 0.0, "max_drawdown_pct": 0.0, "current_drawdown": 0.0, "current_drawdown_pct": 0.0, "drawdown_recovery": 0.0, "trades_to_recover": 0, "current_streak": 0, "streak_type": "N/A", "best_streak": 0, "worst_streak": 0, "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0}
    resolved = [t for t in paper_data.get("trades", []) if t.get("status") in ["WIN", "LOSS"] and t.get("pnl") is not None]
    if not resolved: return metrics
    pnls = [t["pnl"] for t in resolved]
    if len(pnls) > 1 and (std := np.std(pnls)) > 0:
        metrics["sharpe_ratio"] = (np.mean(pnls) / initial_bankroll) / (std / initial_bankroll) * np.sqrt(252)
    if history := paper_data.get("history", []):
        balances = [h["balance"] for h in history]
        peak = balances[0]
        max_dd, max_dd_peak = 0, peak
        for bal in balances:
            if bal > peak: peak = bal
            if (dd := peak - bal) > max_dd: max_dd, max_dd_peak = dd, peak
        metrics["max_drawdown"], metrics["max_drawdown_pct"] = max_dd, (max_dd / max_dd_peak * 100) if max_dd_peak > 0 else 0
        current_dd = max(balances, default=initial_bankroll) - balances[-1]
        metrics["current_drawdown"], metrics["current_drawdown_pct"] = current_dd, (current_dd / max(balances, default=initial_bankroll) * 100) if balances else 0
    wins, losses = [t["pnl"] for t in resolved if t["status"] == "WIN"], [t["pnl"] for t in resolved if t["status"] == "LOSS"]
    metrics["avg_win"], metrics["avg_loss"] = np.mean(wins) if wins else 0, np.mean(losses) if losses else 0
    metrics["profit_factor"] = sum(wins) / abs(sum(losses)) if losses else float('inf')
    return metrics

# --- Process Management ---

def is_bot_running():
    """Check if bot_runner.py process is running."""
    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                if proc.cmdline() and 'bot_runner.py' in ' '.join(proc.cmdline()):
                    return True, proc.pid
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except: pass
    return False, None
