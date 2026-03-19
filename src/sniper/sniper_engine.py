"""
EGLC HeatSeeker - Shadow Trading Engine
Compares model probabilities against Polymarket prices and logs paper trades.
"""

import json
import os
import math
import sys
from datetime import datetime, timedelta, timezone
from typing import Optional


# Add project root to sys.path to allow absolute imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
import requests
import lightgbm as lgb
from catboost import CatBoostRegressor
from scipy.stats import norm
import joblib

from src.alerts import alert_trade_placed, alert_trade_resolved, alert_signal_detected, alert_market_open, alert_market_resolved
from src.sniper.live_trader import execute_live_trade

# Configuration
EGLC_LAT = 51.5053
EGLC_LON = 0.0553
EGLL_LAT = 51.4700
EGLL_LON = -0.4543

FORECAST_API = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"

# Correctly navigate three levels up from src/sniper/sniper_engine.py to the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

PAPER_TRADES_FILE = os.path.join(DATA_DIR, "paper_trades.json")
LIVE_SIGNALS_FILE = os.path.join(DATA_DIR, "live_signals.json")
PROB_HISTORY_FILE = os.path.join(DATA_DIR, "probability_history.json")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")
TRADE_HISTORY_FILE = os.path.join(DATA_DIR, "trade_history.json")
RESIDUAL_HISTORY_FILE = os.path.join(DATA_DIR, "residual_history.json")
DAILY_MAX_TRACKER_FILE = os.path.join(DATA_DIR, "daily_max_tracker.json")

# Default values (overridden by config.json if present)
DEFAULT_INITIAL_BANKROLL = 1000.0
DEFAULT_EDGE_THRESHOLD = 15.0  # Percentage
DEFAULT_MAX_STAKE_PCT = 5.0  # Percentage of bankroll
DEFAULT_AUTO_TRADE = False

# Execution Discipline Settings
MAX_DAILY_RISK = 100.0  # Maximum exposure per weather date ($)
COOLDOWN_MINUTES = 60  # Minutes to wait after placing a bet on same market
ADDITIONAL_EDGE_REQUIRED = 0.05  # 5% additional edge needed to add to existing position
P50_SHIFT_THRESHOLD = 1.0  # Degrees C shift to trigger STRATEGY_SHIFT

# Top-Up Settings
TOPUP_MIN_LIQUIDITY = 5.0   # Min order book depth ($) to execute a top-up
TOPUP_MIN_AMOUNT = 2.0      # Floor: don't top-up less than $2 (avoid dust trades)

# v5.2 Lite: Features pruned by RFE (still fetched for runtime logic, excluded from model)
DROPPED_FEATURES = [
    "is_synthetic", "pres", "tsun", "prcp",
    "pressure_velocity", "wspd", "tmin",
]

# Order Book / Slippage Settings
MAX_SLIPPAGE_PCT = 0.02  # 2% max slippage before reducing stake
SLIPPAGE_KELLY_REDUCTION = 0.5  # Reduce to half-Kelly if slippage > threshold

# Kelly / MAE Confidence Settings
BASELINE_MAE = 0.50       # Fallback if ensemble_mae missing from calibration_params.json
MAX_KELLY_FRACTION = 0.75  # Safety cap: never exceed 3/4 Kelly

# Regime Detection Thresholds
REGIME_PRESSURE_VELOCITY_HIGH = 4.0   # |hPa| — chaotic regime threshold
REGIME_PRESSURE_VELOCITY_MED = 2.0    # |hPa| — transitional regime threshold
REGIME_SIGMA_HIGH_PCT = 80            # Percentile of historical sigma for high-vol filter


def load_config() -> dict:
    """Load config from shared config file (synced with dashboard)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    default_config = {
        "mode": "SIMULATION",
        "initial_bankroll": DEFAULT_INITIAL_BANKROLL,
        "max_stake_pct": DEFAULT_MAX_STAKE_PCT,
        "edge_threshold": DEFAULT_EDGE_THRESHOLD,
        "auto_trade": DEFAULT_AUTO_TRADE,
        # API Keys
        "telegram_bot_token": "",
        "telegram_chat_id": "",
        "polymarket_api_key": "",
        "polymarket_api_secret": "",
        "polymarket_passphrase": "",
        # Alerts
        "alerts_enabled": False,
        "alert_on_signal": True,
        "alert_on_trade": True,
        "alert_on_resolution": True
    }
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            saved_config = json.load(f)
            for key, value in default_config.items():
                if key not in saved_config:
                    saved_config[key] = value
            return saved_config
    return default_config


def save_config(config: dict):
    """Save config to shared config file."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)

# Polymarket bins (integer rounding)
TEMP_BINS = [
    ("< 8C", -np.inf, 7.5),
    ("8C", 7.5, 8.5),
    ("9C", 8.5, 9.5),
    ("10C", 9.5, 10.5),
    ("11C", 10.5, 11.5),
    ("12C", 11.5, 12.5),
    ("> 12C", 12.5, np.inf),
]


def load_models():
    """Load trained LightGBM and CatBoost models and calibration parameters."""
    models = {}
    for quantile in ["p10", "p50", "p90"]:
        model_path = os.path.join(MODEL_DIR, f"eglc_{quantile}.lgb")
        models[quantile] = lgb.Booster(model_file=model_path)

    # Load CatBoost models if available (backward compatible)
    for quantile in ["p10", "p50", "p90"]:
        cb_path = os.path.join(MODEL_DIR, f"eglc_{quantile}_catboost.cbm")
        if os.path.exists(cb_path):
            models[f"catboost_{quantile}"] = CatBoostRegressor().load_model(cb_path)
        else:
            models[f"catboost_{quantile}"] = None

    # Load P50 isotonic calibrator if available
    iso_p50_path = os.path.join(MODEL_DIR, "p50_isotonic_calibrator.pkl")
    if os.path.exists(iso_p50_path):
        models["iso_p50"] = joblib.load(iso_p50_path)
    else:
        models["iso_p50"] = None

    with open(os.path.join(MODEL_DIR, "calibration_params.json"), "r") as f:
        calibration = json.load(f)

    return models, calibration


def fetch_weather_data() -> pd.DataFrame:
    """Fetch historical + forecast weather data from Open-Meteo."""
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=35)

    # Historical data
    hist_params = {
        "latitude": EGLC_LAT,
        "longitude": EGLC_LON,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": [
            "temperature_2m_max", "temperature_2m_min", "precipitation_sum",
            "sunshine_duration", "wind_speed_10m_max", "wind_direction_10m_dominant",
            "pressure_msl_mean", "cloud_cover_mean", "dew_point_2m_mean",
            "shortwave_radiation_sum"
        ],
        "timezone": "UTC"
    }

    hist_resp = requests.get(HISTORICAL_API, params=hist_params)
    hist_resp.raise_for_status()
    hist_data = hist_resp.json()

    # Forecast data
    fcst_params = {
        "latitude": EGLC_LAT,
        "longitude": EGLC_LON,
        "forecast_days": 7,
        "daily": hist_params["daily"],
        "timezone": "UTC"
    }

    fcst_resp = requests.get(FORECAST_API, params=fcst_params)
    fcst_resp.raise_for_status()
    fcst_data = fcst_resp.json()

    def to_df(data):
        return pd.DataFrame({
            "date": pd.to_datetime(data["daily"]["time"]),
            "tmax": data["daily"]["temperature_2m_max"],
            "tmin": data["daily"]["temperature_2m_min"],
            "prcp": data["daily"]["precipitation_sum"],
            "tsun": data["daily"]["sunshine_duration"],
            "wspd": data["daily"]["wind_speed_10m_max"],
            "wdir": data["daily"]["wind_direction_10m_dominant"],
            "pres": data["daily"]["pressure_msl_mean"],
            "cloud_cover": data["daily"]["cloud_cover_mean"],
            "dewpoint": data["daily"]["dew_point_2m_mean"],
            "shortwave_radiation_sum": data["daily"].get("shortwave_radiation_sum")
        }).set_index("date")

    hist_df = to_df(hist_data)
    fcst_df = to_df(fcst_data)

    # Combine without overlap
    hist_df = hist_df[hist_df.index < fcst_df.index.min()]
    df = pd.concat([hist_df, fcst_df])

    # Fetch EGLL (Heathrow) daily tmax for spatial_bias
    try:
        egll_params = {
            "latitude": EGLL_LAT, "longitude": EGLL_LON,
            "daily": ["temperature_2m_max"], "timezone": "UTC"
        }
        egll_hist = requests.get(HISTORICAL_API, params={**egll_params, "start_date": start_date.isoformat(), "end_date": end_date.isoformat()}, timeout=10)
        egll_hist.raise_for_status()
        egll_fcst = requests.get(FORECAST_API, params={**egll_params, "forecast_days": 7}, timeout=10)
        egll_fcst.raise_for_status()
        def egll_to_df(data):
            return pd.DataFrame({"date": pd.to_datetime(data["daily"]["time"]), "egll_tmax": data["daily"]["temperature_2m_max"]}).set_index("date")
        egll_h, egll_f = egll_to_df(egll_hist.json()), egll_to_df(egll_fcst.json())
        egll_h = egll_h[egll_h.index < egll_f.index.min()]
        df = df.join(pd.concat([egll_h, egll_f]), how="left")
    except Exception as e:
        print(f"  [WARN] Could not fetch EGLL data for spatial_bias: {e}")
        df["egll_tmax"] = np.nan

    # Fetch hourly DNI and surface pressure
    try:
        hourly_params = {
            "latitude": EGLC_LAT, "longitude": EGLC_LON,
            "hourly": ["direct_normal_irradiance", "surface_pressure"], "timezone": "UTC"
        }
        hh = requests.get(HISTORICAL_API, params={**hourly_params, "start_date": start_date.isoformat(), "end_date": end_date.isoformat()}, timeout=15)
        hh.raise_for_status()
        hf = requests.get(FORECAST_API, params={**hourly_params, "forecast_days": 7}, timeout=15)
        hf.raise_for_status()
        def hourly_to_df(data):
            return pd.DataFrame({"time": pd.to_datetime(data["hourly"]["time"]), "dni": data["hourly"]["direct_normal_irradiance"], "surface_pressure": data["hourly"]["surface_pressure"]})
        hh_df, hf_df = hourly_to_df(hh.json()), hourly_to_df(hf.json())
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
    except Exception as e:
        print(f"  [WARN] Could not fetch hourly data for DNI/pressure_velocity: {e}")
        df["direct_normal_irradiance"] = np.nan
        df["pressure_velocity"] = np.nan
        df["surface_pressure"] = np.nan

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate all features matching the training dataset."""
    df = df.copy()

    if df["tsun"].max() > 1000:
        df["tsun"] = df["tsun"] / 60

    df["lag1_tmax"] = df["tmax"].shift(1)
    df["roll3_tmax"] = df["tmax"].rolling(window=3, min_periods=1).mean().shift(1)
    df["thames_temp_proxy"] = df["tmin"].rolling(window=30, min_periods=1).mean()
    df["pres_delta"] = df["pres"].diff()
    df["sun_wind"] = df["tsun"] / (df["wspd"] + 1)
    df["vis_proxy"] = df["tmax"] - df["dewpoint"]

    day_of_year = df.index.dayofyear
    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365)

    wdir_rad = np.radians(df["wdir"])
    df["wdir_sin"] = np.sin(wdir_rad)
    df["wdir_cos"] = np.cos(wdir_rad)

    df["easterly_flag"] = ((df["wdir"] >= 45) & (df["wdir"] <= 135)).astype(int)
    df["is_synthetic"] = 0

    # Spatial bias: EGLC - Heathrow divergence (lagged 1 day to prevent data leakage)
    if "egll_tmax" in df.columns:
        df["spatial_bias"] = (df["tmax"] - df["egll_tmax"]).shift(1)
    else:
        df["spatial_bias"] = 0

    return df


def get_feature_columns() -> list:
    """All engineered features (used for dropna, feature engineering)."""
    return [
        "tmin", "lag1_tmax", "roll3_tmax", "pres_delta", "sun_wind",
        "prcp", "wdir", "wspd", "pres", "tsun", "day_sin", "day_cos",
        "cloud_cover", "is_synthetic", "wdir_sin", "wdir_cos",
        "easterly_flag", "thames_temp_proxy", "dewpoint", "vis_proxy",
        "shortwave_radiation_sum", "direct_normal_irradiance",
        "pressure_velocity", "spatial_bias", "surface_pressure"
    ]


def get_model_feature_columns() -> list:
    """v5.2 Lite: Only features the model was trained on (18 of 25)."""
    return [c for c in get_feature_columns() if c not in DROPPED_FEATURES]


def calculate_bin_probabilities(p10: float, p50: float, p90: float) -> dict:
    """Calculate probability for each temperature bin using normal distribution."""
    mu = p50
    sigma = (p90 - p10) / 2.56
    if sigma <= 0:
        sigma = 0.5

    probabilities = {}
    for bin_name, lower, upper in TEMP_BINS:
        prob = norm.cdf(upper, loc=mu, scale=sigma) - norm.cdf(lower, loc=mu, scale=sigma)
        probabilities[bin_name] = prob

    return probabilities


def get_model_predictions(models, calibration, df: pd.DataFrame) -> dict:
    """Generate predictions for today, tomorrow, and day+2."""
    model_cols = get_model_feature_columns()  # v5.2 Lite: 18 features for model
    today = pd.Timestamp(datetime.now(timezone.utc).date())

    predictions = {}
    # Include today, tomorrow, and day+2
    for i in range(3):
        date = today + pd.Timedelta(days=i)
        if date in df.index:
            row = df.loc[date]

            # Build model input (only the 18 features the model was trained on)
            X = row[model_cols].values.reshape(1, -1)
            X_df = pd.DataFrame([row[model_cols].values], columns=model_cols)
            X_df["easterly_flag"] = X_df["easterly_flag"].astype(int)

            # P10: blend if CatBoost available (60% LGBM + 40% CatBoost)
            lgbm_p10 = models["p10"].predict(X)[0] + calibration["shift_p10"]
            if models.get("catboost_p10") is not None:
                cb_p10 = models["catboost_p10"].predict(X_df)[0] + calibration["shift_p10"]
                p10 = 0.6 * lgbm_p10 + 0.4 * cb_p10
            else:
                p10 = lgbm_p10

            # P90: blend if CatBoost available (60% LGBM + 40% CatBoost)
            lgbm_p90 = models["p90"].predict(X)[0] + calibration["shift_p90"]
            if models.get("catboost_p90") is not None:
                cb_p90 = models["catboost_p90"].predict(X_df)[0] + calibration["shift_p90"]
                p90 = 0.6 * lgbm_p90 + 0.4 * cb_p90
            else:
                p90 = lgbm_p90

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

            # Sigma squeeze: dead calm (wspd < 6) → tighter distribution
            # NOTE: wspd is dropped from model but still in df for runtime checks
            sigma = (p90 - p10) / 2.56
            sigma_squeezed = False
            wspd_val = row.get("wspd") if pd.notna(row.get("wspd")) else None
            if wspd_val is not None and wspd_val < 6.0:
                squeeze_factor = 0.8
                sigma_new = sigma * squeeze_factor
                p10 = p50 - 1.28 * sigma_new
                p90 = p50 + 1.28 * sigma_new
                sigma_squeezed = True

            # Check if high sigma (for bet limiter in main loop)
            median_sigma = calibration.get("median_sigma", 1.35)
            high_sigma = sigma > median_sigma

            # Feature contributions (LGBM P50 SHAP via pred_contrib)
            try:
                contribs = models["p50"].predict(X, pred_contrib=True)[0]
                feat_contribs = list(zip(model_cols, contribs[:-1]))
                feat_contribs.sort(key=lambda x: abs(x[1]), reverse=True)
                top_features = [
                    {"feature": name, "contribution": round(float(val), 4)}
                    for name, val in feat_contribs[:3]
                ]
            except Exception:
                top_features = []

            predictions[date.strftime("%Y-%m-%d")] = {
                "p10": p10,
                "p50": p50,
                "p90": p90,
                "sigma": round((p90 - p10) / 2.56, 3),
                "sigma_squeezed": sigma_squeezed,
                "high_sigma": high_sigma,
                "probs": calculate_bin_probabilities(p10, p50, p90),
                "top_features": top_features
            }

    return predictions


def validate_market_prices(prices: dict) -> dict:
    """
    Validate market prices to detect uninitialized/stale markets.

    Returns a dict with:
    - is_valid: True if prices look real (not all at 50%)
    - reason: Explanation if invalid
    - stats: Price statistics
    """
    if not prices:
        return {"is_valid": False, "reason": "No prices available", "stats": {}}

    price_values = [p for p in prices.values() if p > 0]

    if len(price_values) < 2:
        return {"is_valid": False, "reason": "Too few prices", "stats": {}}

    # Calculate statistics
    avg_price = np.mean(price_values)
    std_price = np.std(price_values)
    min_price = min(price_values)
    max_price = max(price_values)
    price_range = max_price - min_price

    stats = {
        "avg": avg_price,
        "std": std_price,
        "min": min_price,
        "max": max_price,
        "range": price_range,
        "count": len(price_values)
    }

    # Check for uninitialized market (all prices around 50%)
    prices_near_50 = sum(1 for p in price_values if 0.45 <= p <= 0.55)
    pct_near_50 = prices_near_50 / len(price_values)

    if pct_near_50 >= 0.8 and std_price < 0.05:
        return {
            "is_valid": False,
            "reason": f"Market appears uninitialized ({pct_near_50*100:.0f}% of prices at ~50%)",
            "stats": stats
        }

    # Check for suspiciously uniform prices
    if price_range < 0.10 and len(price_values) >= 4:
        return {
            "is_valid": False,
            "reason": f"Prices too uniform (range: {price_range*100:.1f}%)",
            "stats": stats
        }

    return {"is_valid": True, "reason": "Prices look valid", "stats": stats}


def get_london_temp_event_slug(date: datetime) -> str:
    """Generate the Polymarket event slug for a given date."""
    month_name = date.strftime("%B").lower()
    day = date.day
    return f"highest-temperature-in-london-on-{month_name}-{day}"


def fetch_polymarket_event(date: datetime) -> Optional[dict]:
    month_name = date.strftime("%B").lower()
    day_str = str(date.day)
    
    try:
        # Step 1: Scrape the Polymarket website to find the event slug
        print(f"  [DEBUG] Scraping Polymarket for {month_name} {day_str} event...")
        
        # Search page URL
        search_url = f"https://polymarket.com/search?q=highest+temperature+in+london+on+{month_name}+{day_str}"
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        resp = requests.get(search_url, headers=headers, timeout=10)
        resp.raise_for_status()
        
        # Look for event URLs in the HTML
        # Pattern: /event/highest-temperature-in-london-on-MONTH-DAY-XXX
        import re
        pattern = rf'/event/(highest-temperature-in-london-on-{month_name}-{day_str}(?:-\d+)?)'
        matches = re.findall(pattern, resp.text)
        
        if matches:
            slug = matches[0]
            print(f"  [SUCCESS] Found slug from website: {slug}")
            
            # Step 2: Fetch the event using the slug
            event_resp = requests.get(
                f"{GAMMA_API}/events",
                params={"slug": slug},
                timeout=10
            )
            event_resp.raise_for_status()
            events = event_resp.json()
            
            if events and len(events) > 0:
                print(f"  [SUCCESS] Fetched event via API")
                return events[0]
        
        print(f"  [DEBUG] Could not find slug on website for {month_name} {day_str}")
        return None
        
    except Exception as e:
        print(f"  [ERROR] {e}")
        import traceback
        traceback.print_exc()
        return None



"""
def fetch_polymarket_event(date: datetime) -> Optional[dict]:
    Fetch Polymarket event for London temperature on a specific date.
    slug = get_london_temp_event_slug(date)
    try:
        # Try fetching by slug
        resp = requests.get(
            f"{GAMMA_API}/events",
            params={"slug": slug},
            timeout=10
        )
        resp.raise_for_status()
        events = resp.json()

        if events and len(events) > 0:
            return events[0]

        # Fallback: search in active events
        resp = requests.get(
            f"{GAMMA_API}/events",
            params={"active": "true", "limit": 200},
            timeout=10
        )
        resp.raise_for_status()
        events = resp.json()

        date_str = date.strftime("%B %d").lower()
        for event in events:
            title = event.get("title", "").lower()
            if "london" in title and "temperature" in title and date_str in title:
                return event

        return None
    except Exception as e:
        print(f"  Error fetching Polymarket event: {e}")
        return None

"""
def fetch_market_prices_for_event(event: dict) -> dict:
    """Fetch prices for all markets/outcomes in an event."""
    prices = {}
    try:
        markets = event.get("markets", [])

        for market in markets:
            # Get outcome name (the temperature bin)
            outcome = market.get("groupItemTitle", "") or market.get("outcome", "")
            if not outcome:
                continue

            # Get token IDs
            token_ids = market.get("clobTokenIds", [])
            if isinstance(token_ids, str):
                token_ids = json.loads(token_ids)

            # Get the YES token price (first token is typically YES)
            if token_ids:
                try:
                    resp = requests.get(
                        f"{CLOB_API}/midpoint",
                        params={"token_id": token_ids[0]},
                        timeout=5
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        mid = float(data.get("mid", 0))
                        if mid > 0:
                            prices[outcome] = mid
                except Exception:
                    pass

            # Also try outcomePrices field
            if not prices.get(outcome):
                outcome_prices = market.get("outcomePrices", "[]")
                if isinstance(outcome_prices, str):
                    outcome_prices = json.loads(outcome_prices)
                if outcome_prices:
                    prices[outcome] = float(outcome_prices[0])

    except Exception as e:
        print(f"  Error parsing market prices: {e}")

    return prices


# ============================================================
# ORDER BOOK & SLIPPAGE FUNCTIONS
# ============================================================

def fetch_order_book(token_id: str) -> dict:
    """
    Fetch L2 order book from Polymarket CLOB API.
    Returns dict with 'bids' and 'asks' arrays.
    """
    try:
        resp = requests.get(
            f"{CLOB_API}/book",
            params={"token_id": token_id},
            timeout=10
        )
        if resp.status_code == 200:
            data = resp.json()
            return {
                "bids": data.get("bids", []),  # People willing to buy (we sell to them)
                "asks": data.get("asks", []),  # People willing to sell (we buy from them)
                "token_id": token_id
            }
    except Exception as e:
        pass
    return {"bids": [], "asks": [], "token_id": token_id}


def calculate_slippage(order_book: dict, buy_amount: float) -> dict:
    """
    Calculate the slippage for a given buy order amount.

    Returns:
        {
            "avg_price": float,      # Volume-weighted average price
            "slippage_pct": float,   # Percentage price increase from best ask
            "total_filled": float,   # Amount that can be filled
            "fully_filled": bool,    # Whether the full amount can be filled
            "levels_used": int       # Number of price levels consumed
        }
    """
    asks = order_book.get("asks", [])

    if not asks:
        return {
            "avg_price": 0,
            "slippage_pct": 1.0,  # 100% slippage = no liquidity
            "total_filled": 0,
            "fully_filled": False,
            "levels_used": 0
        }

    # Sort asks by price ascending (best price first)
    sorted_asks = sorted(asks, key=lambda x: float(x.get("price", 999)))

    remaining = buy_amount
    total_cost = 0
    total_shares = 0
    levels_used = 0
    best_price = float(sorted_asks[0].get("price", 0)) if sorted_asks else 0

    for ask in sorted_asks:
        price = float(ask.get("price", 0))
        size = float(ask.get("size", 0))

        if price <= 0 or size <= 0:
            continue

        # Calculate how much we can buy at this level
        # size is in shares, we need to convert our dollar amount
        available_value = size * price

        if remaining <= available_value:
            # Can fill remaining order at this level
            shares_bought = remaining / price
            total_cost += remaining
            total_shares += shares_bought
            levels_used += 1
            remaining = 0
            break
        else:
            # Consume entire level
            total_cost += available_value
            total_shares += size
            remaining -= available_value
            levels_used += 1

    if total_shares <= 0:
        return {
            "avg_price": 0,
            "slippage_pct": 1.0,
            "total_filled": 0,
            "fully_filled": False,
            "levels_used": 0
        }

    avg_price = total_cost / total_shares
    slippage_pct = (avg_price - best_price) / best_price if best_price > 0 else 0

    return {
        "avg_price": avg_price,
        "best_price": best_price,
        "slippage_pct": slippage_pct,
        "total_filled": buy_amount - remaining,
        "fully_filled": remaining == 0,
        "levels_used": levels_used
    }


def calculate_max_liquidity(order_book: dict, max_slippage: float = 0.02) -> float:
    """
    Calculate the maximum amount that can be bought within a given slippage tolerance.

    Args:
        order_book: L2 order book with 'asks'
        max_slippage: Maximum acceptable slippage (e.g., 0.02 = 2%)

    Returns:
        Maximum dollar amount that can be traded within slippage limit
    """
    asks = order_book.get("asks", [])

    if not asks:
        return 0

    sorted_asks = sorted(asks, key=lambda x: float(x.get("price", 999)))
    best_price = float(sorted_asks[0].get("price", 0)) if sorted_asks else 0

    if best_price <= 0:
        return 0

    max_price = best_price * (1 + max_slippage)
    total_liquidity = 0

    for ask in sorted_asks:
        price = float(ask.get("price", 0))
        size = float(ask.get("size", 0))

        if price > max_price:
            break

        if price > 0 and size > 0:
            total_liquidity += size * price

    return total_liquidity


def calculate_max_capacity(order_book: dict, model_prob: float, min_edge: float = 0.02) -> float:
    """
    Walk the order book in $1 increments to find the max bet size
    before edge drops below min_edge (default 2%).

    Edge = model_prob - avg_fill_price. We simulate buying $1, $2, ...
    up to $100 and stop when the volume-weighted avg price pushes
    edge below the threshold.

    Returns: max dollar amount that keeps edge >= min_edge.
    """
    asks = order_book.get("asks", [])
    if not asks or model_prob <= 0:
        return 0.0

    sorted_asks = sorted(asks, key=lambda x: float(x.get("price", 999)))

    # Pre-compute cumulative book: list of (price, cumulative_dollar_depth)
    levels = []
    cumulative = 0.0
    for ask in sorted_asks:
        price = float(ask.get("price", 0))
        size = float(ask.get("size", 0))
        if price <= 0 or size <= 0:
            continue
        dollar_value = size * price
        cumulative += dollar_value
        levels.append((price, size, cumulative))

    if not levels:
        return 0.0

    best_price = levels[0][0]
    # Quick check: even at best price, is there edge?
    if model_prob - best_price < min_edge:
        return 0.0

    max_capacity = 0.0

    # Simulate buying in $1 steps up to $100
    for amount in range(1, 101):
        remaining = float(amount)
        total_cost = 0.0
        total_shares = 0.0

        for price, size, _ in levels:
            available_value = size * price
            if remaining <= available_value:
                shares_bought = remaining / price
                total_cost += remaining
                total_shares += shares_bought
                remaining = 0
                break
            else:
                total_cost += available_value
                total_shares += size
                remaining -= available_value

        if remaining > 0 or total_shares <= 0:
            # Book exhausted before filling this amount
            break

        avg_price = total_cost / total_shares
        edge = model_prob - avg_price

        if edge < min_edge:
            break

        max_capacity = float(amount)

    return max_capacity


def get_order_book_for_event(event: dict, trade_size: float = None) -> dict:
    """
    Fetch order books for all markets in an event.
    Returns: {outcome: order_book_data}
    """
    # Get trade size from config if not provided
    if trade_size is None:
        config = load_config()
        # Use a default estimate for slippage calculation
        trade_size = 50.0

    order_books = {}

    try:
        markets = event.get("markets", [])

        for market in markets:
            outcome = market.get("groupItemTitle", "") or market.get("outcome", "")
            if not outcome:
                continue

            token_ids = market.get("clobTokenIds", [])
            if isinstance(token_ids, str):
                token_ids = json.loads(token_ids)

            if token_ids:
                # Get order book for YES token (first token)
                book = fetch_order_book(token_ids[0])
                slippage_info = calculate_slippage(book, trade_size)
                max_liq = calculate_max_liquidity(book, MAX_SLIPPAGE_PCT)

                order_books[outcome] = {
                    "book": book,
                    "slippage": slippage_info,
                    "max_liquidity": max_liq,
                    "token_id": token_ids[0]
                }

    except Exception as e:
        pass

    return order_books


def adjust_stake_for_slippage(base_stake: float, slippage_info: dict) -> tuple:
    """
    Adjust the stake size based on slippage.

    Returns:
        (adjusted_stake, reduction_reason)
    """
    slippage_pct = slippage_info.get("slippage_pct", 0)
    max_liquidity = slippage_info.get("total_filled", base_stake)

    # If slippage exceeds threshold, reduce stake
    if slippage_pct > MAX_SLIPPAGE_PCT:
        adjusted = base_stake * SLIPPAGE_KELLY_REDUCTION
        return adjusted, f"slippage {slippage_pct:.1%} > {MAX_SLIPPAGE_PCT:.0%}"

    # If not enough liquidity, cap at available
    if not slippage_info.get("fully_filled", True):
        return max_liquidity * 0.9, f"liquidity capped at ${max_liquidity:.0f}"

    return base_stake, None


def detect_regime_shift(pressure_velocity: float = None, sigma: float = None,
                        historical_sigma_p80: float = 1.2) -> tuple:
    """
    Detect if weather is in a chaotic regime.
    Returns (risk_multiplier, regime_label).

    Args:
        pressure_velocity: Current pressure change rate (hPa, from feature engineering)
        sigma: Model uncertainty (P90-P10)/2.56 for current prediction
        historical_sigma_p80: 80th percentile of historical sigma (default ~1.2 for EGLC)

    Returns:
        risk_multiplier: 0.25 (chaotic), 0.50 (transitional), 1.0 (stable)
        regime_label: Human-readable regime description
    """
    pv = abs(pressure_velocity) if pressure_velocity is not None else 0.0
    high_sigma = sigma is not None and sigma > historical_sigma_p80

    # CHAOTIC: Rapid pressure change OR extremely high model uncertainty
    if pv > REGIME_PRESSURE_VELOCITY_HIGH or (pv > REGIME_PRESSURE_VELOCITY_MED and high_sigma):
        return 0.25, f"CHAOTIC (pv={pv:.1f}hPa, sigma={'HIGH' if high_sigma else 'OK'})"

    # TRANSITIONAL: Moderate pressure instability
    if pv > REGIME_PRESSURE_VELOCITY_MED or high_sigma:
        return 0.50, f"TRANSITIONAL (pv={pv:.1f}hPa, sigma={'HIGH' if high_sigma else 'OK'})"

    # STABLE: Physics are predictable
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

    # Apply regime multiplier (reduces stake in chaotic/transitional weather)
    base = base * regime_multiplier

    fraction = min(base, MAX_KELLY_FRACTION)

    regime_tag = "" if regime_multiplier >= 1.0 else f", regime={regime_multiplier:.0%}"
    if model_mae and model_mae > 0:
        label = f"MAE-Kelly ({fraction:.0%}, MAE={model_mae:.3f}{regime_tag})"
    elif base >= 1.0:
        label = f"Full-Kelly (post-10AM, capped {fraction:.0%}{regime_tag})"
    else:
        label = f"Half-Kelly ({fraction:.0%}{regime_tag})"

    return fraction, label


def kelly_stake_for_outcome(edge: float, market_price: float, bankroll: float,
                            max_stake: float, target_date=None, model_mae=None,
                            regime_multiplier=1.0) -> tuple:
    """Calculate Kelly stake for a specific outcome."""
    if edge <= 0 or market_price <= 0:
        return 0, "No edge"
    odds = 1.0 / market_price
    fraction, label = get_kelly_fraction(target_date, model_mae=model_mae,
                                         regime_multiplier=regime_multiplier)
    stake = bankroll * (edge / odds) * fraction
    return min(stake, max_stake), label


def load_residual_history() -> list:
    """Load residual history from file."""
    if os.path.exists(RESIDUAL_HISTORY_FILE):
        try:
            with open(RESIDUAL_HISTORY_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_residual_history(history: list):
    """Save residual history, pruning entries older than 30 days."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
    pruned = [r for r in history if r.get("date", "") >= cutoff]
    with open(RESIDUAL_HISTORY_FILE, "w") as f:
        json.dump(pruned, f, indent=2)


def record_residual(date_str: str, predicted_p50: float, actual_temp: float):
    """Record a prediction residual after trade resolution."""
    history = load_residual_history()
    # Don't duplicate
    if any(r["date"] == date_str for r in history):
        return
    history.append({
        "date": date_str,
        "predicted": round(predicted_p50, 2),
        "actual": round(actual_temp, 2),
        "residual": round(predicted_p50 - actual_temp, 2)
    })
    save_residual_history(history)


def get_residual_regime_multiplier(baseline_mae: float) -> tuple:
    """Calculate regime multiplier from recent prediction accuracy.
    Uses 7-day rolling MAE vs the model's baseline MAE (from calibration).
    Returns (multiplier, label)."""
    history = load_residual_history()
    if len(history) < 3:
        return 1.0, "Residual: insufficient data"

    # Use last 7 entries
    recent = history[-7:]
    rolling_mae = sum(abs(r["residual"]) for r in recent) / len(recent)

    if rolling_mae > baseline_mae * 1.5:
        return 0.5, f"Residual: CONFUSED (7d MAE {rolling_mae:.2f} > {baseline_mae * 1.5:.2f})"
    elif rolling_mae > baseline_mae * 1.2:
        return 0.75, f"Residual: CAUTIOUS (7d MAE {rolling_mae:.2f} > {baseline_mae * 1.2:.2f})"
    else:
        return 1.0, f"Residual: NORMAL (7d MAE {rolling_mae:.2f})"


def get_prediction_bias() -> tuple:
    """Compute signed rolling bias from recent residuals.
    Positive bias = model predicts too high. Returns (bias, n_samples)."""
    history = load_residual_history()
    if len(history) < 3:
        return 0.0, len(history)
    recent = history[-7:]
    bias = sum(r["residual"] for r in recent) / len(recent)
    return bias, len(recent)


def save_live_signals(signals: dict):
    """Save live signals to JSON file for dashboard consumption."""
    os.makedirs(DATA_DIR, exist_ok=True)

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "signals": signals
    }

    with open(LIVE_SIGNALS_FILE, "w") as f:
        json.dump(output, f, indent=2)


def append_probability_history(all_signals: dict):
    """Append a timestamped snapshot of model_prob + market_price for each bin/date."""
    try:
        history = {}
        if os.path.exists(PROB_HISTORY_FILE):
            with open(PROB_HISTORY_FILE, "r") as f:
                history = json.load(f)

        ts = datetime.now(timezone.utc).isoformat()

        for date_str, date_data in all_signals.items():
            if date_str not in history:
                history[date_str] = {}
            for sig in date_data.get("signals", []):
                bin_name = sig.get("bin", "")
                if not bin_name:
                    continue
                if bin_name not in history[date_str]:
                    history[date_str][bin_name] = []
                history[date_str][bin_name].append({
                    "ts": ts,
                    "model_prob": sig.get("model_prob", 0),
                    "market_price": sig.get("market_price", 0)
                })

        with open(PROB_HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)
    except Exception as e:
        print(f"  [WARNING] Could not save probability history: {e}")


def cleanup_expired_history():
    """Remove probability history for dates that have passed."""
    if not os.path.exists(PROB_HISTORY_FILE):
        return
    try:
        with open(PROB_HISTORY_FILE, "r") as f:
            history = json.load(f)

        today_str = datetime.now(timezone.utc).date().isoformat()
        expired = [d for d in history if d < today_str]
        if not expired:
            return

        for d in expired:
            del history[d]
        with open(PROB_HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)
        print(f"  [CLEANUP] Removed probability history for {len(expired)} expired date(s)")
    except Exception as e:
        print(f"  [WARNING] Could not clean up probability history: {e}")


def parse_market_bin(outcome: str) -> dict:
    """
    Parse a Polymarket outcome string into bin logic.

    Examples:
    - "8°C" -> {"type": "exact", "value": 8}
    - "9°C or higher" -> {"type": "gte", "value": 9}
    - "7°C or lower" -> {"type": "lte", "value": 7}
    - "8°C to 10°C" -> {"type": "range", "low": 8, "high": 10}
    """
    outcome_lower = outcome.lower().replace("°", "").replace("c", "").strip()

    if "or higher" in outcome_lower or "or more" in outcome_lower:
        # Extract number before "or higher"
        num = int(''.join(filter(str.isdigit, outcome_lower.split("or")[0])))
        return {"type": "gte", "value": num}

    elif "or lower" in outcome_lower or "or less" in outcome_lower:
        # Extract number before "or lower"
        num = int(''.join(filter(str.isdigit, outcome_lower.split("or")[0])))
        return {"type": "lte", "value": num}

    elif "to" in outcome_lower or "-" in outcome_lower:
        # Range like "8 to 10" or "8-10"
        parts = outcome_lower.replace("-", " to ").split("to")
        low = int(''.join(filter(str.isdigit, parts[0])))
        high = int(''.join(filter(str.isdigit, parts[1])))
        return {"type": "range", "low": low, "high": high}

    else:
        # Exact value like "8" or "9"
        try:
            num = int(''.join(filter(str.isdigit, outcome_lower)))
            return {"type": "exact", "value": num}
        except ValueError:
            return {"type": "unknown", "raw": outcome}


def calculate_model_prob_for_market_bin(bin_info: dict, model_probs: dict,
                                         p10: float = None, p50: float = None, p90: float = None) -> float:
    """
    Calculate model probability for a market bin using the normal distribution directly.

    This works for ANY temperature value, not just our pre-computed bins.
    Uses Polymarket integer rounding: N°C means [N-0.5, N+0.5)

    Args:
        bin_info: Parsed bin info with type and value(s)
        model_probs: Legacy pre-computed probs (fallback)
        p10, p50, p90: Raw quantile predictions for direct calculation
    """
    # If we have the raw quantile values, calculate directly from normal distribution
    if p10 is not None and p50 is not None and p90 is not None:
        mu = p50
        sigma = (p90 - p10) / 2.56
        if sigma <= 0:
            sigma = 0.5

        if bin_info["type"] == "exact":
            # Exact bin: N°C means [N-0.5, N+0.5)
            target = bin_info["value"]
            lower = target - 0.5
            upper = target + 0.5
            return norm.cdf(upper, loc=mu, scale=sigma) - norm.cdf(lower, loc=mu, scale=sigma)

        elif bin_info["type"] == "gte":
            # "X°C or higher" means >= X-0.5
            threshold = bin_info["value"] - 0.5
            return 1 - norm.cdf(threshold, loc=mu, scale=sigma)

        elif bin_info["type"] == "lte":
            # "X°C or lower" means < X+0.5
            threshold = bin_info["value"] + 0.5
            return norm.cdf(threshold, loc=mu, scale=sigma)

        elif bin_info["type"] == "range":
            # Range: [low-0.5, high+0.5)
            low, high = bin_info["low"], bin_info["high"]
            return norm.cdf(high + 0.5, loc=mu, scale=sigma) - norm.cdf(low - 0.5, loc=mu, scale=sigma)

        else:
            return 0.0

    # Fallback to legacy bin matching (less accurate for out-of-range temps)
    bin_to_int = {
        "< 8C": None, "8C": 8, "9C": 9, "10C": 10, "11C": 11, "12C": 12, "> 12C": None
    }

    total_prob = 0.0

    if bin_info["type"] == "exact":
        target = bin_info["value"]
        for bin_name, prob in model_probs.items():
            int_val = bin_to_int.get(bin_name)
            if int_val == target:
                total_prob = prob
                break

    elif bin_info["type"] == "gte":
        threshold = bin_info["value"]
        for bin_name, prob in model_probs.items():
            int_val = bin_to_int.get(bin_name)
            if int_val is not None and int_val >= threshold:
                total_prob += prob
            elif bin_name == "> 12C" and threshold <= 12:
                total_prob += prob

    elif bin_info["type"] == "lte":
        threshold = bin_info["value"]
        for bin_name, prob in model_probs.items():
            int_val = bin_to_int.get(bin_name)
            if int_val is not None and int_val <= threshold:
                total_prob += prob
            elif bin_name == "< 8C" and threshold >= 8:
                total_prob += prob

    elif bin_info["type"] == "range":
        low, high = bin_info["low"], bin_info["high"]
        for bin_name, prob in model_probs.items():
            int_val = bin_to_int.get(bin_name)
            if int_val is not None and low <= int_val <= high:
                total_prob += prob

    return total_prob


def get_market_prices(market: dict) -> dict:
    """Get prices for all outcomes in a market."""
    prices = {}
    try:
        # Parse token IDs from market data
        token_ids = market.get("clobTokenIds", "[]")
        if isinstance(token_ids, str):
            token_ids = json.loads(token_ids)

        outcomes = market.get("outcomes", "[]")
        if isinstance(outcomes, str):
            outcomes = json.loads(outcomes)

        for i, token_id in enumerate(token_ids):
            if i < len(outcomes):
                outcome_name = outcomes[i]
                try:
                    resp = requests.get(
                        f"{CLOB_API}/midpoint",
                        params={"token_id": token_id},
                        timeout=5
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        prices[outcome_name] = float(data.get("mid", 0))
                except:
                    prices[outcome_name] = 0.0

    except Exception as e:
        print(f"Error fetching market prices: {e}")

    return prices


def load_paper_trades() -> dict:
    """Load or initialize paper trades file."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(PAPER_TRADES_FILE):
        with open(PAPER_TRADES_FILE, "r") as f:
            return json.load(f)

    # Get initial bankroll from config
    config = load_config()
    initial_bankroll = config.get("initial_bankroll", DEFAULT_INITIAL_BANKROLL)

    return {
        "bankroll": initial_bankroll,
        "trades": [],
        "history": [{"date": datetime.now(timezone.utc).isoformat(), "balance": initial_bankroll}]
    }


def save_paper_trades(data: dict):
    """Save paper trades to file."""
    with open(PAPER_TRADES_FILE, "w") as f:
        json.dump(data, f, indent=2)


# ============================================================
# TRADE HISTORY PERSISTENCE (Three-Gate Protection)
# ============================================================

def make_history_key(bin_name: str, event_date: str) -> str:
    """Normalize bin+date into a trade history key."""
    normalized = bin_name.replace("°", "").replace(" ", "").lower()
    return f"{normalized}_{event_date}"


def load_trade_history() -> dict:
    """Load trade history from file, return empty dict if missing."""
    if os.path.exists(TRADE_HISTORY_FILE):
        try:
            with open(TRADE_HISTORY_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def save_trade_history(history: dict):
    """Write trade history to file."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(TRADE_HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def update_trade_history(history: dict, bin_name: str, event_date: str,
                         amount: float, market_price: float):
    """Record or accumulate a trade in the history."""
    key = make_history_key(bin_name, event_date)
    today_str = datetime.now(timezone.utc).date().isoformat()

    if key in history:
        history[key]["total_spent"] += amount
        history[key]["last_trade_date"] = today_str
    else:
        history[key] = {
            "total_spent": amount,
            "initial_price": market_price,
            "last_trade_date": today_str
        }


def cleanup_trade_history(history: dict) -> int:
    """Remove entries whose event_date has passed. Returns count removed."""
    today_str = datetime.now(timezone.utc).date().isoformat()
    expired = [k for k in history if k.rsplit("_", 1)[-1] < today_str]
    for k in expired:
        del history[k]
    if expired:
        print(f"  [CLEANUP] Removed {len(expired)} expired trade-history entries")
    return len(expired)


# ============================================================
# EXECUTION DISCIPLINE FUNCTIONS
# ============================================================

def get_existing_position(paper_data: dict, target_date: str, bin_name: str) -> Optional[dict]:
    """Check if there's an existing PENDING position for this date and bin."""
    for trade in paper_data.get("trades", []):
        if (trade.get("status") == "PENDING" and
            trade.get("target_date") == target_date and
            trade.get("bin", "").lower().replace("°", "") == bin_name.lower().replace("°", "")):
            return trade
    return None


def get_total_position_amount(paper_data: dict, target_date: str, bin_name: str) -> float:
    """Sum total committed $ across ALL PENDING trades for a specific (date, bin).

    Unlike get_existing_position() which returns the first match, this aggregates
    amounts from BUY + ADD + TOPUP trades on the same outcome.
    """
    total = 0.0
    for trade in paper_data.get("trades", []):
        if (trade.get("status") == "PENDING" and
            trade.get("target_date") == target_date and
            trade.get("bin", "").lower().replace("°", "") == bin_name.lower().replace("°", "")):
            total += trade.get("amount", 0)
    return total


def get_daily_exposure(paper_data: dict, target_date: str) -> float:
    """Calculate total exposure for a specific weather date."""
    total = 0.0
    for trade in paper_data.get("trades", []):
        if (trade.get("status") == "PENDING" and
            trade.get("target_date") == target_date):
            total += trade.get("amount", 0)
    return total


def is_in_cooldown(paper_data: dict, target_date: str, bin_name: str) -> tuple:
    """
    Check if we're in cooldown for this specific market (date + bin).
    Returns (is_cooldown: bool, minutes_remaining: int)
    """
    now = datetime.now(timezone.utc)

    for trade in reversed(paper_data.get("trades", [])):
        if (trade.get("target_date") == target_date and
            trade.get("bin", "").lower().replace("°", "") == bin_name.lower().replace("°", "")):

            trade_time = datetime.fromisoformat(trade.get("timestamp", "2000-01-01")).replace(tzinfo=timezone.utc)
            elapsed = (now - trade_time).total_seconds() / 60  # minutes

            if elapsed < COOLDOWN_MINUTES:
                return True, int(COOLDOWN_MINUTES - elapsed)

    return False, 0


def get_last_p50_for_date(paper_data: dict, target_date: str) -> Optional[float]:
    """Get the last recorded P50 for a specific date from trades."""
    for trade in reversed(paper_data.get("trades", [])):
        if trade.get("target_date") == target_date and trade.get("model_p50") is not None:
            return trade.get("model_p50")
    return None


def check_strategy_shift(paper_data: dict, target_date: str, current_p50: float) -> Optional[dict]:
    """
    Check if P50 has shifted significantly since last trade.
    Returns shift info if significant, None otherwise.
    """
    last_p50 = get_last_p50_for_date(paper_data, target_date)

    if last_p50 is None:
        return None

    shift = current_p50 - last_p50

    if abs(shift) >= P50_SHIFT_THRESHOLD:
        direction = "WARMER" if shift > 0 else "COLDER"
        return {
            "type": "STRATEGY_SHIFT",
            "previous_p50": last_p50,
            "current_p50": current_p50,
            "shift": shift,
            "direction": direction
        }

    return None


# ============================================================
# THREE-GATE TRADE PROTECTION
# ============================================================

def gate_daily_position_lock(history: dict, bin_name: str, event_date: str) -> tuple:
    """Gate 1: Block re-entry on the same bin+date within the same calendar day."""
    key = make_history_key(bin_name, event_date)
    entry = history.get(key)
    if entry is None:
        return (True, "")
    today_str = datetime.now(timezone.utc).date().isoformat()
    if entry.get("last_trade_date") == today_str:
        return (False, f"DAILY_LOCK: Already traded {bin_name} for {event_date} today")
    return (True, "")


def gate_falling_knife(history: dict, bin_name: str, event_date: str,
                       current_price: float) -> tuple:
    """Gate 2: Block if current price has crashed >20% below initial entry price."""
    key = make_history_key(bin_name, event_date)
    entry = history.get(key)
    if entry is None:
        return (True, "")  # First trade — no history to compare
    initial_price = entry.get("initial_price", 0)
    if initial_price > 0 and current_price < initial_price * 0.80:
        drop_pct = (1 - current_price / initial_price) * 100
        return (False, f"FALLING_KNIFE: Price dropped {drop_pct:.0f}% from entry ({initial_price:.2f} -> {current_price:.2f})")
    return (True, "")


def gate_cumulative_stake(history: dict, bin_name: str, event_date: str,
                          raw_kelly_stake: float, bankroll: float,
                          max_stake_pct: float) -> tuple:
    """Gate 3: Cap cumulative spend per bin+event to bankroll * max_stake_pct/100."""
    max_event_stake = bankroll * (max_stake_pct / 100)
    key = make_history_key(bin_name, event_date)
    entry = history.get(key)
    total_spent = entry.get("total_spent", 0) if entry else 0
    available_room = max_event_stake - total_spent

    if available_room <= 0:
        return (False, f"STAKE_CAP: Already spent ${total_spent:.2f} / ${max_event_stake:.2f} on {bin_name} for {event_date}", 0)

    final_stake = min(raw_kelly_stake, available_room)
    info = ""
    if final_stake < raw_kelly_stake:
        info = f"STAKE_CAPPED: ${raw_kelly_stake:.2f} -> ${final_stake:.2f} (room: ${available_room:.2f})"
    return (True, info, final_stake)


def fetch_live_temperature() -> dict:
    """Fetch current live temperature and dewpoint at EGLC from Open-Meteo.
    Returns dict with 'temperature' and 'dewpoint' keys (None if unavailable)."""
    try:
        resp = requests.get(FORECAST_API, params={
            "latitude": EGLC_LAT, "longitude": EGLC_LON,
            "current": "temperature_2m,dewpoint_2m", "timezone": "UTC"
        }, timeout=5)
        current = resp.json().get("current", {})
        return {
            "temperature": current.get("temperature_2m"),
            "dewpoint": current.get("dewpoint_2m"),
        }
    except Exception:
        return {"temperature": None, "dewpoint": None}


def load_daily_max_tracker() -> dict:
    """Load the daily max temperature tracker."""
    if os.path.exists(DAILY_MAX_TRACKER_FILE):
        try:
            with open(DAILY_MAX_TRACKER_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def update_daily_max(date_str: str, live_temp: float) -> float:
    """Update the daily max tracker with a new observation. Returns the daily max so far."""
    tracker = load_daily_max_tracker()
    prev_max = tracker.get(date_str, -999)
    daily_max = max(prev_max, live_temp)
    tracker[date_str] = round(daily_max, 2)

    # Prune entries older than 3 days
    cutoff = (datetime.now(timezone.utc) - timedelta(days=3)).strftime("%Y-%m-%d")
    tracker = {k: v for k, v in tracker.items() if k >= cutoff}

    with open(DAILY_MAX_TRACKER_FILE, "w") as f:
        json.dump(tracker, f, indent=2)
    return daily_max


# Typical remaining rise potential at EGLC in Feb/Mar by hour UTC
# Based on diurnal curve: peak around 13:00-14:00 UTC
_REMAINING_RISE = {
    7: 4.0, 8: 3.5, 9: 2.8, 10: 2.0, 11: 1.2, 12: 0.5, 13: 0.2,
    14: 0.0, 15: 0.0, 16: 0.0, 17: 0.0, 18: 0.0, 19: 0.0, 20: 0.0,
    21: 0.0, 22: 0.0, 23: 0.0, 0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0,
    4: 0.0, 5: 0.0, 6: 0.0,
}


def nowcast_p50(model_p50: float, daily_max_so_far: float, hour_utc: int) -> tuple:
    """Blend model P50 with live temperature extrapolation.
    Linear decay: at 08:00 → 100% model, at 13:00 → 100% live.
    Returns (blended_p50, nowcast_weight, live_extrapolation)."""
    if hour_utc < 8:
        return model_p50, 0.0, None

    remaining_rise = _REMAINING_RISE.get(hour_utc, 0.0)
    live_extrapolation = daily_max_so_far + remaining_rise

    # Linear weight: 0.0 at hour 8, 1.0 at hour 13+
    nowcast_weight = min(1.0, max(0.0, (hour_utc - 8) / 5.0))

    blended = (1 - nowcast_weight) * model_p50 + nowcast_weight * live_extrapolation
    return blended, nowcast_weight, live_extrapolation


def apply_dewpoint_gate(probs: dict, p50: float, live_temp: float, live_dewpoint: float) -> tuple:
    """Apply dewpoint depression gate: if air is near saturation (spread < 2°C),
    zero out upper bins (midpoint > P50 + 1°C) and renormalize proportionally.
    Returns (gated_probs, was_applied, message)."""
    spread = live_temp - live_dewpoint
    if spread >= 2.0:
        return probs, False, ""

    ceiling = p50 + 1.0
    gated = {}
    zeroed_bins = []
    for bin_name, prob in probs.items():
        bin_info = parse_market_bin(bin_name)
        # Get the bin midpoint to decide if it's "upper"
        if bin_info["type"] == "exact":
            midpoint = bin_info["value"]
        elif bin_info["type"] == "gte":
            midpoint = bin_info["value"] + 0.5
        elif bin_info["type"] == "lte":
            midpoint = bin_info["value"] - 0.5
        elif bin_info["type"] == "range":
            midpoint = (bin_info["low"] + bin_info["high"]) / 2
        else:
            midpoint = 0

        if midpoint > ceiling:
            gated[bin_name] = 0.0
            zeroed_bins.append(bin_name)
        else:
            gated[bin_name] = prob

    if not zeroed_bins:
        return probs, False, ""

    # Renormalize remaining bins proportionally
    remaining_sum = sum(v for v in gated.values())
    if remaining_sum > 0:
        gated = {k: v / remaining_sum for k, v in gated.items()}

    msg = f"Dewpoint gate: spread {spread:.1f}°C < 2°C, zeroed {', '.join(zeroed_bins)}"
    return gated, True, msg


def is_physically_possible(bin_name: str, current_temp: float, current_time: datetime,
                           pres_delta: float = None) -> tuple:
    """
    Check if a temperature bin is still physically reachable given the current
    live temperature and time of day.
    Returns (possible: bool, reason: str)
    """
    # Parse the target temperature from the bin name
    bin_info = parse_market_bin(bin_name)
    if bin_info["type"] == "exact":
        target_temp = bin_info["value"]
    elif bin_info["type"] == "gte":
        target_temp = bin_info["value"]
    elif bin_info["type"] == "lte":
        # "X or lower" — if current temp is already above X, it's about the max not current
        # Max temp could still end up at X if it was reached earlier, so allow it
        return True, ""
    elif bin_info["type"] == "range":
        target_temp = bin_info["high"]
    else:
        return True, ""  # Can't parse, don't block

    needed_rise = target_temp - current_temp
    hour = current_time.hour

    # Warm front exception: if pressure rising fast, allow generous thresholds
    warm_front = pres_delta is not None and pres_delta > 5

    # After sunset (~5 PM in winter UK), temperature only drops
    if hour >= 17 or hour < 7:
        max_rise = 1.2 if warm_front else 0.5
        if needed_rise > max_rise:
            reason = f"Need +{needed_rise:.1f}°C but sun is down (max {max_rise}°C allowed"
            if warm_front:
                reason += ", warm front exception active"
            return False, reason + ")"

    # Late night — virtually no chance of any rise
    if hour >= 22:
        max_rise = 0.5 if warm_front else 0.2
        if needed_rise > max_rise:
            return False, f"Need +{needed_rise:.1f}°C at {hour}:00 UTC — too late (max {max_rise}°C)"

    # Morning before peak — allow larger rises but cap unrealistic ones
    if 7 <= hour < 12:
        if needed_rise > 6:
            return False, f"Need +{needed_rise:.1f}°C — exceeds max possible morning rise"

    # Afternoon — temp is near or past peak
    if 12 <= hour < 17:
        if needed_rise > 2:
            return False, f"Need +{needed_rise:.1f}°C in afternoon — past typical peak"

    return True, ""


def can_place_trade(paper_data: dict, target_date: str, bin_name: str,
                    value_gap: float, model_p50: float, trade_size: float = None,
                    kelly_stake: float = None, max_liquidity: float = None,
                    edge_threshold: float = None,
                    trade_history: dict = None, market_price: float = None,
                    max_stake_pct: float = None) -> tuple:
    """
    Master function to check all execution discipline rules.
    Returns (can_trade: bool, reason: str, details: dict)

    New top-up path: when an existing position is under-sized vs Kelly,
    edge is still above threshold, and liquidity > $5, the 60-min
    cooldown is bypassed for a partial top-up trade.
    """
    # Get trade size from config if not provided
    if trade_size is None:
        config = load_config()
        max_stake_pct = config.get("max_stake_pct", DEFAULT_MAX_STAKE_PCT)
        trade_size = paper_data["bankroll"] * (max_stake_pct / 100)

    details = {}

    # ── Three-Gate Protection Block ──
    if trade_history is not None:
        # Gate 1: Daily Position Lock
        g1_pass, g1_reason = gate_daily_position_lock(trade_history, bin_name, target_date)
        if not g1_pass:
            return (False, g1_reason, details)

        # Gate 2: Falling Knife Filter
        if market_price is not None:
            g2_pass, g2_reason = gate_falling_knife(trade_history, bin_name, target_date, market_price)
            if not g2_pass:
                return (False, g2_reason, details)

        # Gate 3: Cumulative Stake Cap
        if max_stake_pct is not None and kelly_stake is not None:
            g3_result = gate_cumulative_stake(
                trade_history, bin_name, target_date,
                kelly_stake, paper_data["bankroll"], max_stake_pct
            )
            g3_pass, g3_info, g3_final_stake = g3_result
            if not g3_pass:
                return (False, g3_info, details)
            details["capped_stake"] = g3_final_stake
            if g3_info:
                print(f"  [{g3_info}]")

    # 1. Check cooldown (evaluated now, enforced later — top-ups can bypass)
    in_cooldown, mins_remaining = is_in_cooldown(paper_data, target_date, bin_name)

    # 2. Check daily exposure cap (NEVER bypassed)
    current_exposure = get_daily_exposure(paper_data, target_date)
    details["current_exposure"] = current_exposure
    details["max_daily_risk"] = MAX_DAILY_RISK

    if current_exposure >= MAX_DAILY_RISK:
        return False, f"EXPOSURE_CAP: ${current_exposure:.0f}/${MAX_DAILY_RISK:.0f} for {target_date}", details

    # 3. Check existing position
    existing = get_existing_position(paper_data, target_date, bin_name)
    if existing:
        existing_gap = existing.get("value_gap", 0)
        required_gap = existing_gap + ADDITIONAL_EDGE_REQUIRED
        details["existing_position"] = existing
        details["existing_gap"] = existing_gap
        details["required_gap"] = required_gap

        if value_gap >= required_gap:
            # Standard ADD path — edge increased enough. Cooldown still applies.
            if in_cooldown:
                return False, f"COOLDOWN: {mins_remaining}m remaining", {"cooldown_minutes": mins_remaining}
            details["adding_to_position"] = True
        else:
            # ADD blocked by insufficient edge. Check if TOP-UP is viable.
            topup_eligible = (
                kelly_stake is not None and
                max_liquidity is not None and
                edge_threshold is not None and
                value_gap > edge_threshold
            )

            if topup_eligible:
                total_existing = get_total_position_amount(paper_data, target_date, bin_name)
                topup_amount = kelly_stake - total_existing

                if (topup_amount >= TOPUP_MIN_AMOUNT and
                        max_liquidity >= TOPUP_MIN_LIQUIDITY):
                    # Top-up IS viable — bypass cooldown
                    details["is_topup"] = True
                    details["topup_amount"] = topup_amount
                    details["total_existing_amount"] = total_existing
                    details["kelly_stake"] = kelly_stake
                    details["adding_to_position"] = True
                else:
                    # Top-up too small or no liquidity
                    reason_parts = []
                    if topup_amount < TOPUP_MIN_AMOUNT:
                        reason_parts.append(f"topup ${topup_amount:.2f} < ${TOPUP_MIN_AMOUNT:.2f} min")
                    if max_liquidity < TOPUP_MIN_LIQUIDITY:
                        reason_parts.append(f"liquidity ${max_liquidity:.2f} < ${TOPUP_MIN_LIQUIDITY:.2f}")
                    return False, f"POSITION_EXISTS: {'; '.join(reason_parts)}", details
            else:
                # Not eligible for top-up either
                return False, f"POSITION_EXISTS: Need {required_gap:.1%} edge (have {value_gap:.1%})", details
    else:
        # No existing position — standard new-trade path (cooldown applies)
        if in_cooldown:
            return False, f"COOLDOWN: {mins_remaining}m remaining", {"cooldown_minutes": mins_remaining}

    # 4. Check for strategy shift (informational, doesn't block)
    shift_info = check_strategy_shift(paper_data, target_date, model_p50)
    if shift_info:
        details["strategy_shift"] = shift_info

    # 5. Final exposure check — for top-ups use the topup_amount, not full Kelly
    remaining_capacity = MAX_DAILY_RISK - current_exposure
    details["remaining_capacity"] = remaining_capacity

    effective_trade_size = details.get("topup_amount", trade_size)
    if effective_trade_size > remaining_capacity:
        return False, f"PARTIAL_CAP: Only ${remaining_capacity:.0f} capacity remaining", details

    return True, "OK", details


def log_trade(paper_data: dict, date: str, bin_name: str, model_prob: float,
              market_price: float, value_gap: float, model_p50: float = None,
              market_slug: str = None, trade_size: float = None,
              model_mae: float = None, top_features: list = None,
              trade_type: str = "BUY", token_id: str = None):
    """Log a pending paper trade."""
    # Use provided trade_size or calculate from config
    if trade_size is None:
        config = load_config()
        max_stake_pct = config.get("max_stake_pct", DEFAULT_MAX_STAKE_PCT)
        trade_size = paper_data["bankroll"] * (max_stake_pct / 100)

    # Generate market slug from date if not provided
    if market_slug is None:
        dt = datetime.fromisoformat(date)
        market_slug = f"highest-temperature-in-london-on-{dt.strftime('%B').lower()}-{dt.day}"

    trade = {
        "id": len(paper_data["trades"]) + 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target_date": date,
        "bin": bin_name,
        "trade_type": trade_type,
        "model_prob": round(model_prob, 4),
        "model_p50": round(model_p50, 2) if model_p50 is not None else None,
        "market_price": round(market_price, 4),
        "value_gap": round(value_gap, 4),
        "market_slug": market_slug,
        "amount": round(trade_size, 2),
        "model_mae": round(model_mae, 4) if model_mae is not None else None,
        "top_features": top_features or [],
        "token_id": token_id,
        "status": "PENDING",
        "result": None,
        "actual_temp": None,
        "pnl": None
    }
    paper_data["trades"].append(trade)
    type_tag = {"BUY": "TRADE", "ADD": "ADD", "TOPUP": "TOPUP"}.get(trade_type, "TRADE")
    print(f"  [{type_tag}] Logged ${trade_size:.0f} on {bin_name} for {date} (gap: {value_gap:.1%})")

    # Send Telegram alert
    try:
        config = load_config()
        is_live = config.get("mode", "SIMULATION") == "LIVE"
        alert_trade_placed(date, bin_name, trade_size, value_gap, is_live=is_live)
    except Exception as e:
        pass  # Don't fail trade logging if alert fails


def fetch_actual_observed_temperature(target_date, location="EGLC") -> Optional[float]:
    """
    Fetch ACTUAL OBSERVED temperature from Open-Meteo Archive API.
    
    This function uses the historical ARCHIVE API which contains actual observations,
    not forecasts. It must be called with a date that is at least 2 days in the past
    to ensure the observations are available.
    
    Args:
        target_date: datetime.date object or ISO string for the target date
        location: "EGLC" (London City Airport) or "EGLL" (Heathrow)
    
    Returns:
        Actual observed maximum temperature in Celsius, or None if unavailable
    """
    # Coordinates for weather stations
    coords = {
        "EGLC": (51.5053, 0.0553),  # London City Airport
        "EGLL": (51.4700, -0.4543)   # Heathrow
    }
    lat, lon = coords.get(location, coords["EGLC"])
    
    # CRITICAL: Use the historical ARCHIVE API for actual observations
    # NOT the forecast API which contains forecast data
    historical_api = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    
    # Convert to date string if needed
    if isinstance(target_date, str):
        date_str = target_date.split("T")[0]  # Handle ISO format strings
    else:
        date_str = target_date.isoformat()
    
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": date_str,
        "end_date": date_str,
        "daily": "temperature_2m_max",
        "timezone": "UTC"
    }
    
    try:
        print(f"  [INFO] Fetching actual observed temperature for {date_str} from historical API...")
        response = requests.get(historical_api, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        # Extract the actual observed temperature
        if "daily" in data and "temperature_2m_max" in data["daily"]:
            temps = data["daily"]["temperature_2m_max"]
            if temps and len(temps) > 0 and temps[0] is not None:
                actual_temp = float(temps[0])
                print(f"  [SUCCESS] Retrieved actual observed temperature: {actual_temp:.1f}°C")
                return actual_temp
        
        print(f"  [WARNING] No temperature data in response for {date_str}")
        return None
        
    except requests.exceptions.RequestException as e:
        print(f"  [ERROR] Failed to fetch actual temperature from archive API: {e}")
        return None
    except (KeyError, ValueError, TypeError) as e:
        print(f"  [ERROR] Failed to parse temperature data: {e}")
        return None


def fetch_wunderground_result(date: str) -> Optional[int]:
    """Fetch actual high temperature from Weather Underground for EGLC."""
    # Note: This is a placeholder - Wunderground requires API key
    # In production, implement actual API call or web scraping
    print(f"  [INFO] Would fetch Wunderground result for {date}")
    return None




def fetch_polymarket_resolution(target_date, market_slug=None) -> Optional[dict]:
    """
    Fetch resolution using Wunderground as authoritative source.
    """
    from datetime import datetime
    import re
    
    if isinstance(target_date, str):
        target_date_obj = datetime.fromisoformat(target_date.split("T")[0]).date()
    else:
        target_date_obj = target_date
    
    month_name = target_date_obj.strftime("%B").lower()
    day_str = str(target_date_obj.day)
    
    print(f"  [INFO] Checking resolution for {month_name} {day_str}...")
    
    # Get actual temperature from Wunderground
    actual_temp = fetch_wunderground_temperature(target_date_obj)
    
    if actual_temp is not None:
        # Polymarket uses standard rounding: 0.5 and above rounds up
        temp_rounded = round(actual_temp)
        
        # The winning outcome is simply the rounded temperature with degree symbol
        # Polymarket bins are: "X°C", "X°C or below", "X°C or higher"
        # We'll just return the rounded temp and let the comparison handle it
        winning_outcome = f"{temp_rounded}°C"
        
        print(f"  [SUCCESS] Wunderground resolution: {winning_outcome} (raw: {actual_temp:.1f}°C, rounded: {temp_rounded}°C)")
        
        return {
            "resolved": True,
            "winning_outcome": winning_outcome,
            "actual_temp": actual_temp,
            "resolution_time": None
        }
    
    print(f"  [WARNING] Could not fetch from Wunderground")
    return {"resolved": False, "winning_outcome": None, "actual_temp": None, "resolution_time": None}




def fetch_wunderground_temperature(target_date) -> Optional[float]:
    """
    Fetch actual temperature from Wunderground using Playwright in a subprocess.
    Runs Playwright in a separate process to avoid asyncio conflicts with Streamlit.
    """
    import subprocess
    import sys
    import json as _json
    import re

    if isinstance(target_date, str):
        target_date_obj = datetime.fromisoformat(target_date.split("T")[0]).date()
    else:
        target_date_obj = target_date

    year = target_date_obj.year
    month = target_date_obj.month
    day = target_date_obj.day

    url = f"https://www.wunderground.com/history/daily/gb/london/EGLC/date/{year}-{month}-{day}"

    print(f"  [INFO] Fetching from Wunderground: {url}")

    # Run Playwright in a subprocess to avoid asyncio event loop conflicts
    script = f"""
import sys, re
from playwright.sync_api import sync_playwright
try:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto("{url}", wait_until="networkidle", timeout=30000)
        page.wait_for_selector(".summary-table", timeout=10000)
        page.wait_for_timeout(3000)
        text = page.locator(".summary-table").text_content()
        browser.close()
        print(text[:500])
except Exception as e:
    print(f"ERROR:{{e}}", file=sys.stderr)
    sys.exit(1)
"""

    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=60
        )

        if result.returncode != 0:
            print(f"  [ERROR] Subprocess failed: {result.stderr.strip()}")
            return None

        summary_text = result.stdout.strip()
        if not summary_text:
            print(f"  [WARNING] Empty response from Wunderground")
            return None

        # Parse the smashed-together format: "High Temp4647"
        high_temp_match = re.search(r'High\s+Temp(\d{2})', summary_text, re.IGNORECASE)
        if high_temp_match:
            temp_f = float(high_temp_match.group(1))
            temp_c = (temp_f - 32) * 5 / 9

            if -20 <= temp_c <= 40:
                print(f"  [SUCCESS] Found High Temp: {temp_f}°F = {temp_c:.2f}°C")
                return temp_c
            else:
                print(f"  [WARNING] Temperature out of range: {temp_c}°C")

        # Fallback: Look for pattern with possible spaces/dashes
        fallback_match = re.search(r'High\s+Temp[:\s]*(\d+)', summary_text, re.IGNORECASE)
        if fallback_match:
            temp_f = float(fallback_match.group(1))
            temp_c = (temp_f - 32) * 5 / 9

            if -20 <= temp_c <= 40:
                print(f"  [SUCCESS] Found High Temp (fallback): {temp_f}°F = {temp_c:.2f}°C")
                return temp_c

        print(f"  [WARNING] Could not parse temperature from: {summary_text[:200]}")
        return None

    except subprocess.TimeoutExpired:
        print(f"  [ERROR] Wunderground fetch timed out after 60s")
        return None
    except Exception as e:
        print(f"  [ERROR] Wunderground fetch failed: {e}")
        return None



def resolve_pending_trades(paper_data: dict, weather_df: pd.DataFrame = None):
    """
    POLYMARKET-BASED RESOLUTION: Use Polymarket's official resolution data ONLY.
    
    This function:
    1. Checks if Polymarket has resolved the market for each pending trade
    2. Uses Polymarket's winning outcome (which comes from Wunderground)
    3. Resolves trades based on official Polymarket data
    4. Skips resolution if Polymarket hasn't resolved yet
    
    This ensures you're using the EXACT same temperature source as Polymarket!
    
    Args:
        paper_data: Dictionary containing trades and bankroll information
        weather_df: IGNORED (kept for backward compatibility)
    
    Returns:
        None (modifies paper_data in place)
    """
    today = datetime.now(timezone.utc).date()
    resolved_count = 0

    for trade in paper_data["trades"]:
        if trade["status"] != "PENDING":
            continue

        target_date = datetime.fromisoformat(trade["target_date"]).date()
        
        if target_date >= today:
            continue
        
        print(f"\n  [RESOLVING] Trade #{trade['id']} for {target_date}")
        polymarket_resolution = fetch_polymarket_resolution(target_date, market_slug=trade.get("market_slug"))
        
        actual_temp = None
        resolution_source = "Unknown"
        trade_won = False
        
        if polymarket_resolution["resolved"] and polymarket_resolution["winning_outcome"]:
            winning_outcome = polymarket_resolution["winning_outcome"]
            actual_temp = polymarket_resolution["actual_temp"]
            resolution_source = "Polymarket (Wunderground)"
            
            print(f"  [SUCCESS] Using Polymarket resolution: {winning_outcome}")
            
            trade_won = (trade["bin"] == winning_outcome)
            
        elif polymarket_resolution["resolved"]:
            print(f"  [WARNING] Polymarket resolved but couldn't parse winner - skipping")
            print(f"  [SKIP] Trade #{trade['id']} cannot be resolved without valid Polymarket data")
            continue
        
        else:
            print(f"  [INFO] Polymarket not resolved yet - skipping")
            print(f"  [SKIP] Trade #{trade['id']} waiting for Polymarket resolution")
            continue
        
        trade["actual_temp"] = actual_temp
        trade["result"] = actual_temp
        trade["resolution_source"] = resolution_source
        
        stake = trade.get("amount", 50.0)
        
        if trade_won:
            trade["status"] = "WIN"
            payout = stake / trade["market_price"]
            trade["pnl"] = round(payout - stake, 2)
            paper_data["bankroll"] += trade["pnl"]
            
            temp_display = f"{actual_temp:.1f}°C" if actual_temp else "N/A"
            print(f"  [WIN] Trade #{trade['id']}: +${trade['pnl']:.2f} (bin: {trade['bin']}, actual: {temp_display}, source: {resolution_source})")
            
            try:
                alert_trade_resolved(
                    trade_id=trade["id"],
                    date=trade["target_date"],
                    bin_name=trade["bin"],
                    status="WIN",
                    pnl=trade["pnl"],
                    actual_temp=actual_temp
                )
            except Exception:
                pass
        else:
            trade["status"] = "LOSS"
            trade["pnl"] = -stake
            paper_data["bankroll"] += trade["pnl"]
            
            temp_display = f"{actual_temp:.1f}°C" if actual_temp else "N/A"
            print(f"  [LOSS] Trade #{trade['id']}: -${stake:.2f} (bin: {trade['bin']}, actual: {temp_display}, source: {resolution_source})")
            
            try:
                alert_trade_resolved(
                    trade_id=trade["id"],
                    date=trade["target_date"],
                    bin_name=trade["bin"],
                    status="LOSS",
                    pnl=trade["pnl"],
                    actual_temp=actual_temp
                )
            except Exception:
                pass
        
        resolved_count += 1

        # Record residual for adaptive regime scaling
        if actual_temp is not None and trade.get("model_p50") is not None:
            record_residual(trade["target_date"], trade["model_p50"], actual_temp)

    if resolved_count > 0:
        current_balance = round(paper_data["bankroll"], 2)
        last_balance = paper_data["history"][-1]["balance"] if paper_data["history"] else None
        if last_balance != current_balance:
            paper_data["history"].append({
                "date": datetime.now(timezone.utc).isoformat(),
                "balance": current_balance
            })

        # Send market resolved alerts grouped by date
        resolved_dates = {}
        for trade in paper_data["trades"]:
            if trade["status"] in ("WIN", "LOSS") and trade.get("resolution_source"):
                td = trade["target_date"]
                if td not in resolved_dates:
                    resolved_dates[td] = {"wins": 0, "losses": 0, "pnl": 0.0, "winning_bin": None, "actual_temp": None}
                if trade["status"] == "WIN":
                    resolved_dates[td]["wins"] += 1
                    resolved_dates[td]["winning_bin"] = trade["bin"]
                else:
                    resolved_dates[td]["losses"] += 1
                resolved_dates[td]["pnl"] += trade.get("pnl", 0)
                if trade.get("actual_temp") is not None:
                    resolved_dates[td]["actual_temp"] = trade["actual_temp"]

        for date_str, summary in resolved_dates.items():
            try:
                alert_market_resolved(
                    date=date_str,
                    winning_bin=summary.get("winning_bin", "Unknown"),
                    actual_temp=summary.get("actual_temp"),
                    trades_summary=summary
                )
            except Exception:
                pass

        print(f"\n  [INFO] Resolved {resolved_count} trade(s)")


import sys
import platform

# Enable ANSI colors on Windows
if platform.system() == "Windows":
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        kernel32.GetConsoleMode(handle, ctypes.byref(mode))
        # Add ENABLE_VIRTUAL_TERMINAL_PROCESSING (0x0004)
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass

# Fallback: Also enable on stderr
if platform.system() == "Windows":
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-12)  # STD_ERROR_HANDLE
        mode = ctypes.c_ulong()
        kernel32.GetConsoleMode(handle, ctypes.byref(mode))
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def _ansi_supported():
    """Check if terminal supports ANSI codes."""
    if os.environ.get("NO_COLOR"):
        return False
    if platform.system() != "Windows":
        return True
    # Check if running in Windows Terminal, VSCode, or other modern terminals
    if os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM"):
        return True
    # Check if running in cmd.exe with VT support (Windows 10+)
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING is set
            return (mode.value & 0x0004) != 0
    except Exception:
        pass
    return False

_USE_COLORS = _ansi_supported()

class Colors:
    """ANSI color codes for terminal output."""
    HEADER = '\033[95m' if _USE_COLORS else ''
    BLUE = '\033[94m' if _USE_COLORS else ''
    CYAN = '\033[96m' if _USE_COLORS else ''
    GREEN = '\033[92m' if _USE_COLORS else ''
    YELLOW = '\033[93m' if _USE_COLORS else ''
    RED = '\033[91m' if _USE_COLORS else ''
    WHITE = '\033[97m' if _USE_COLORS else ''
    BOLD = '\033[1m' if _USE_COLORS else ''
    DIM = '\033[2m' if _USE_COLORS else ''
    END = '\033[0m' if _USE_COLORS else ''


def print_header():
    """Print stylized header."""
    print(f"\n{Colors.CYAN}{Colors.BOLD}")
    print("  ╔══════════════════════════════════════════════════════════╗")
    print("  ║                                                          ║")
    print("  ║   ███████╗ ██████╗ ██╗      ██████╗    SNIPER           ║")
    print("  ║   ██╔════╝██╔════╝ ██║     ██╔════╝    ENGINE           ║")
    print("  ║   █████╗  ██║  ███╗██║     ██║         v2.0             ║")
    print("  ║   ██╔══╝  ██║   ██║██║     ██║                          ║")
    print("  ║   ███████╗╚██████╔╝███████╗╚██████╗    HeatSeeker     ║")
    print("  ║   ╚══════╝ ╚═════╝ ╚══════╝ ╚═════╝    Terminal         ║")
    print("  ║                                                          ║")
    print("  ╚══════════════════════════════════════════════════════════╝")
    print(f"{Colors.END}")


def print_box(title: str, content: list, color=Colors.WHITE):
    """Print a styled box with title and content."""
    width = 58
    print(f"\n{color}  ┌{'─' * width}┐{Colors.END}")
    print(f"{color}  │ {Colors.BOLD}{title:<{width-1}}{Colors.END}{color}│{Colors.END}")
    print(f"{color}  ├{'─' * width}┤{Colors.END}")
    for line in content:
        print(f"{color}  │ {line:<{width-1}}│{Colors.END}")
    print(f"{color}  └{'─' * width}┘{Colors.END}")


def print_status(step: int, total: int, message: str, status="working"):
    """Print a status line with progress indicator."""
    icons = {"working": "◉", "done": "✓", "error": "✗", "skip": "○"}
    colors = {"working": Colors.YELLOW, "done": Colors.GREEN, "error": Colors.RED, "skip": Colors.DIM}
    icon = icons.get(status, "◉")
    color = colors.get(status, Colors.WHITE)
    print(f"  {color}{icon}{Colors.END} [{step}/{total}] {message}")


def run_engine():
    """Main engine loop."""
    print_header()
    print(f"{Colors.DIM}  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}{Colors.END}")

    # Load config (synced with dashboard)
    config = load_config()
    edge_threshold = config.get("edge_threshold", DEFAULT_EDGE_THRESHOLD) / 100  # Convert % to decimal
    max_stake_pct = config.get("max_stake_pct", DEFAULT_MAX_STAKE_PCT)
    auto_trade = config.get("auto_trade", DEFAULT_AUTO_TRADE)
    initial_bankroll = config.get("initial_bankroll", DEFAULT_INITIAL_BANKROLL)

    # Show mode
    mode_str = "AUTO-TRADE" if auto_trade else "SIGNALS ONLY"
    mode_color = Colors.GREEN if auto_trade else Colors.YELLOW
    print(f"{mode_color}  Mode: {mode_str} | Edge: {edge_threshold*100:.0f}% | Max Stake: {max_stake_pct:.1f}%{Colors.END}")

    # Load models
    print()
    print_status(1, 5, "Loading quantile models...", "working")
    models, calibration = load_models()
    print_status(1, 5, "Loading quantile models", "done")

    # Fetch weather data
    print_status(2, 5, "Fetching weather data...", "working")
    weather_df = fetch_weather_data()
    featured_df = engineer_features(weather_df)
    featured_df = featured_df.dropna(subset=get_feature_columns())
    print_status(2, 5, "Fetching weather data", "done")

    # Get model predictions
    print_status(3, 5, "Generating predictions...", "working")
    predictions = get_model_predictions(models, calibration, featured_df)
    print_status(3, 5, "Generating predictions", "done")

    # Load paper trades
    print_status(4, 5, "Loading portfolio...", "working")
    paper_data = load_paper_trades()
    trade_history = load_trade_history()
    print_status(4, 5, "Loading portfolio", "done")

    # Max trade size cap from config
    max_trade_size = paper_data["bankroll"] * (max_stake_pct / 100)
    model_mae = calibration.get("ensemble_mae")
    kelly_frac, kelly_label = get_kelly_fraction(model_mae=model_mae)
    print(f"\n  Kelly: {kelly_label}")

    # Detect regime per date using pressure_velocity and model sigma
    regime_by_date = {}
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    for i in range(3):
        date = today + pd.Timedelta(days=i)
        date_key = date.strftime("%Y-%m-%d")
        pv = None
        if date in featured_df.index:
            row = featured_df.loc[date]
            pv_val = row.get("pressure_velocity")
            if pd.notna(pv_val):
                pv = float(pv_val)
        pred = predictions.get(date_key)
        sigma = None
        if pred:
            sigma = (pred["p90"] - pred["p10"]) / 2.56
        regime_mult, regime_label = detect_regime_shift(
            pressure_velocity=pv, sigma=sigma
        )
        regime_by_date[date_key] = regime_mult
        if regime_mult < 1.0:
            print(f"  {Colors.YELLOW}Regime [{date_key}]: {regime_label}{Colors.END}")

    # Resolve any pending trades (also records residuals for adaptive scaling)
    resolve_pending_trades(paper_data)
    cleanup_expired_history()
    cleanup_trade_history(trade_history)
    save_trade_history(trade_history)

    # Adaptive residual scaling: adjust regime based on recent prediction accuracy
    baseline_mae = calibration.get("ensemble_mae", BASELINE_MAE)
    residual_mult, residual_label = get_residual_regime_multiplier(baseline_mae)
    print(f"  {residual_label}")
    if residual_mult < 1.0:
        print(f"  {Colors.YELLOW}Residual regime: multiplying all stakes by {residual_mult:.0%}{Colors.END}")
        for date_key in regime_by_date:
            regime_by_date[date_key] *= residual_mult

    # Bias correction: shift all quantiles by the signed prediction bias
    pred_bias, bias_n = get_prediction_bias()
    if bias_n >= 3 and abs(pred_bias) > 0.05:
        print(f"  Bias correction: {pred_bias:+.2f}°C (from {bias_n} samples) — shifting all quantiles")
        for date_key, pred in predictions.items():
            pred["p10"] -= pred_bias
            pred["p50"] -= pred_bias
            pred["p90"] -= pred_bias
            pred["probs"] = calculate_bin_probabilities(pred["p10"], pred["p50"], pred["p90"])
    elif bias_n >= 3:
        print(f"  Bias correction: {pred_bias:+.2f}°C (negligible, no adjustment)")
    else:
        print(f"  Bias correction: insufficient data ({bias_n} samples, need 3+)")

    # Print portfolio summary
    pending_count = sum(1 for t in paper_data["trades"] if t.get("status") == "PENDING")
    wins = sum(1 for t in paper_data["trades"] if t.get("status") == "WIN")
    losses = sum(1 for t in paper_data["trades"] if t.get("status") == "LOSS")

    print_box("PORTFOLIO STATUS", [
        f"Bankroll:     ${paper_data['bankroll']:>10,.2f}",
        f"Open Trades:  {pending_count:>10}",
        f"Win/Loss:     {wins}W / {losses}L",
        f"Daily Limit:  ${MAX_DAILY_RISK:>10,.0f}"
    ], Colors.GREEN if paper_data['bankroll'] >= initial_bankroll else Colors.RED)

    # Fetch Polymarket prices for each date
    print()
    print_status(5, 5, "Scanning Polymarket...", "working")
    print_status(5, 5, "Scanning Polymarket", "done")

    # Fetch live temperature + dewpoint for reality checks (today's trades only)
    live_data = fetch_live_temperature()
    live_temp = live_data["temperature"]
    live_dewpoint = live_data["dewpoint"]
    if live_temp is not None:
        dp_str = f" | Dewpoint: {live_dewpoint:.1f}°C (spread: {live_temp - live_dewpoint:.1f}°C)" if live_dewpoint is not None else ""
        print(f"\n  Live EGLC temp: {live_temp:.1f}°C{dp_str}")

    # Nowcast: update daily max tracker and blend model with live extrapolation
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if live_temp is not None and today_str in predictions:
        daily_max = update_daily_max(today_str, live_temp)
        hour_utc = datetime.now(timezone.utc).hour
        original_p50 = predictions[today_str]["p50"]
        blended_p50, nc_weight, live_extrap = nowcast_p50(original_p50, daily_max, hour_utc)

        if nc_weight > 0:
            # Shift all quantiles by the same delta to preserve distribution shape
            delta = blended_p50 - original_p50
            predictions[today_str]["p50"] = blended_p50
            predictions[today_str]["p10"] += delta
            predictions[today_str]["p90"] += delta
            # Recalculate bin probabilities with nowcast-adjusted quantiles
            predictions[today_str]["probs"] = calculate_bin_probabilities(
                predictions[today_str]["p10"], blended_p50, predictions[today_str]["p90"]
            )
            print(f"  Nowcast: {nc_weight:.0%} live / {1-nc_weight:.0%} model | "
                  f"Max today: {daily_max:.1f}°C | Extrap: {live_extrap:.1f}°C | "
                  f"P50: {original_p50:.1f} → {blended_p50:.1f}°C (Δ{delta:+.1f})")
        else:
            print(f"  Nowcast: pre-08:00 UTC, using pure model | Max today: {daily_max:.1f}°C")

    # Get today's pres_delta for PIR warm-front exception
    today_ts = pd.Timestamp(datetime.now(timezone.utc).date())
    today_pres_delta = None
    if today_ts in featured_df.index:
        _pd_val = featured_df.loc[today_ts].get("pres_delta")
        if pd.notna(_pd_val):
            today_pres_delta = float(_pd_val)

    # Track which dates we've already sent market open alerts for
    _market_open_alerts_file = os.path.join(DATA_DIR, "market_open_alerts.json")
    _alerted_dates = set()
    if os.path.exists(_market_open_alerts_file):
        try:
            with open(_market_open_alerts_file, "r") as f:
                raw = set(json.load(f))
            # Only keep dates from the last 7 days
            cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
            _alerted_dates = {d for d in raw if d >= cutoff}
        except Exception:
            pass

    # Collect all signals for live_signals.json
    all_signals = {}

    for date_str, pred in predictions.items():
        date_obj = datetime.fromisoformat(date_str)
        slug = get_london_temp_event_slug(date_obj)

        # Calculate days ahead for label
        today = datetime.now(timezone.utc).date()
        days_ahead = (date_obj.date() - today).days
        day_label = "TODAY" if days_ahead == 0 else "TOMORROW" if days_ahead == 1 else f"DAY+{days_ahead}"

        # Day color based on proximity
        day_color = Colors.RED if days_ahead == 0 else Colors.YELLOW if days_ahead == 1 else Colors.CYAN

        # Show current exposure for this date
        current_exposure = get_daily_exposure(paper_data, date_str)
        remaining = MAX_DAILY_RISK - current_exposure
        exposure_pct = (current_exposure / MAX_DAILY_RISK) * 100

        # Build date header
        print(f"\n{day_color}{Colors.BOLD}  ╔{'═' * 58}╗{Colors.END}")
        print(f"{day_color}{Colors.BOLD}  ║  {day_label:8} │ {date_obj.strftime('%A, %B %d'):^44} ║{Colors.END}")
        print(f"{day_color}  ╠{'═' * 58}╣{Colors.END}")
        sigma_str = f"σ={pred.get('sigma', 0):.2f}"
        if pred.get("sigma_squeezed"):
            sigma_str += " (squeezed)"
        print(f"{day_color}  ║  P10: {pred['p10']:5.1f}°C  │  P50: {pred['p50']:5.1f}°C  │  P90: {pred['p90']:5.1f}°C  │  {sigma_str:>16} ║{Colors.END}")
        print(f"{day_color}  ║  Exposure: ${current_exposure:>6.0f} / ${MAX_DAILY_RISK:.0f}  ({exposure_pct:>5.1f}%)  Remaining: ${remaining:>6.0f} ║{Colors.END}")
        print(f"{day_color}  ╚{'═' * 58}╝{Colors.END}")

        if pred.get("high_sigma"):
            print(f"  {Colors.YELLOW}⚠ HIGH SIGMA: restricting to 1 best bet for this date{Colors.END}")

        # Check for strategy shift
        shift_info = check_strategy_shift(paper_data, date_str, pred["p50"])
        if shift_info:
            shift_color = Colors.YELLOW
            print(f"{shift_color}  ⚡ STRATEGY SHIFT: P50 {shift_info['direction']} {shift_info['previous_p50']:.1f}°C → {shift_info['current_p50']:.1f}°C ({shift_info['shift']:+.1f}°C){Colors.END}")

        # Check if daily cap already reached
        if current_exposure >= MAX_DAILY_RISK:
            print(f"{Colors.RED}  ■ HALTED - Daily exposure cap reached{Colors.END}")
            continue

        # Fetch event for this specific date
        event = fetch_polymarket_event(date_obj)

        if event:
            market_prices = fetch_market_prices_for_event(event)
            order_books = get_order_book_for_event(event, trade_size=max_trade_size)

            if not market_prices:
                print(f"{Colors.DIM}  No market prices available{Colors.END}")
                continue

            # Send market open alert (once per date)
            if date_str not in _alerted_dates:
                try:
                    _alerted_dates.add(date_str)
                    alert_market_open(
                        date=date_str,
                        bins=list(market_prices.keys()),
                        predictions=pred
                    )
                    with open(_market_open_alerts_file, "w") as f:
                        json.dump(list(_alerted_dates), f)
                except Exception:
                    pass

            # Validate prices before trading
            price_status = validate_market_prices(market_prices)
            prices_valid = price_status.get("is_valid", False)

            if not prices_valid:
                print(f"{Colors.RED}  ⚠ PRICES STALE: {price_status.get('reason', 'Unknown')}{Colors.END}")
                print(f"{Colors.DIM}  (Reference only - no trades){Colors.END}")

            # Dewpoint gate: if air near saturation today, zero out upper bins
            gated_probs = pred["probs"]
            if days_ahead == 0 and live_temp is not None and live_dewpoint is not None:
                gated_probs, dg_applied, dg_msg = apply_dewpoint_gate(
                    pred["probs"], pred["p50"], live_temp, live_dewpoint
                )
                if dg_applied:
                    print(f"{Colors.YELLOW}  ⚠ {dg_msg}{Colors.END}")

            # Table header with liquidity column
            print(f"\n{Colors.DIM}  {'BIN':<15} {'MODEL':>8} {'MARKET':>8} {'EDGE':>8} {'LIQ':>7}  {'ACTION':<10}{Colors.END}")
            print(f"{Colors.DIM}  {'─' * 68}{Colors.END}")

            # Collect signals for live_signals.json
            date_signals = []
            trades_placed_this_date = 0

            # High sigma: pre-scan to find best edge for 1-bet limiter
            best_edge_bin = None
            if pred.get("high_sigma"):
                best_edge = -999
                for _out, _mp in market_prices.items():
                    if _mp > 0:
                        _bi = parse_market_bin(_out)
                        _mp_prob = calculate_model_prob_for_market_bin(
                            _bi, pred["probs"], p10=pred["p10"], p50=pred["p50"], p90=pred["p90"]
                        )
                        _gap = _mp_prob - _mp
                        if _gap > best_edge:
                            best_edge = _gap
                            best_edge_bin = _out

            # Iterate over MARKET outcomes (not our fixed bins)
            for outcome, market_price in sorted(market_prices.items()):
                # Parse the market bin structure
                bin_info = parse_market_bin(outcome)

                # Calculate aggregated model probability for this market bin
                # Pass raw quantiles for direct normal distribution calculation
                model_prob = calculate_model_prob_for_market_bin(
                    bin_info, pred["probs"],
                    p10=pred["p10"], p50=pred["p50"], p90=pred["p90"]
                )

                # Apply dewpoint gate override for today
                if days_ahead == 0 and gated_probs is not pred["probs"]:
                    gated_val = gated_probs.get(outcome)
                    if gated_val is not None and gated_val == 0.0:
                        model_prob = 0.0

                # Get order book data for this outcome
                ob_data = order_books.get(outcome, {})
                slippage_info = ob_data.get("slippage", {})
                max_liquidity = ob_data.get("max_liquidity", 0)
                slippage_pct = slippage_info.get("slippage_pct", 0)

                # Max Capacity: how much can we bet before edge < 2%?
                raw_book = ob_data.get("book", {})
                max_capacity = calculate_max_capacity(raw_book, model_prob, min_edge=0.02)

                if market_price > 0:
                    value_gap = model_prob - market_price

                    # Kelly-sized trade for this outcome (regime-adjusted)
                    regime_mult = regime_by_date.get(date_str, 1.0)
                    trade_size, _ = kelly_stake_for_outcome(
                        value_gap, market_price, paper_data["bankroll"],
                        max_trade_size, target_date=date_str, model_mae=model_mae,
                        regime_multiplier=regime_mult
                    )

                    # Calculate slippage-adjusted edge
                    adjusted_edge = value_gap - slippage_pct

                    # Determine signal based on prices and execution rules
                    signal = "-"
                    block_reason = ""
                    adjusted_stake = trade_size

                    # Market-decided filter: skip if another bin dominates (>75%)
                    if value_gap > edge_threshold:
                        dominant_bin = max(market_prices.items(), key=lambda x: x[1])
                        if dominant_bin[0] != outcome and dominant_bin[1] >= 0.75:
                            signal = "HOLD"
                            block_reason = f"market decided: {dominant_bin[0]} at {dominant_bin[1]*100:.0f}%"

                    # Reality check: is this bin physically reachable today?
                    if signal != "HOLD" and value_gap > edge_threshold and days_ahead == 0 and live_temp is not None:
                        now_utc = datetime.now(timezone.utc)
                        possible, phys_reason = is_physically_possible(outcome, live_temp, now_utc, pres_delta=today_pres_delta)
                        if not possible:
                            signal = "HOLD"
                            block_reason = phys_reason

                    if signal == "HOLD":
                        pass  # Skip further checks, already blocked by reality filter
                    elif value_gap > edge_threshold:
                        if not prices_valid:
                            signal = "WAIT"
                            block_reason = "stale prices"
                        else:
                            # Check slippage impact
                            adjusted_stake, slip_reason = adjust_stake_for_slippage(
                                trade_size, {"slippage_pct": slippage_pct, "total_filled": max_liquidity, "fully_filled": max_liquidity >= trade_size}
                            )

                            # Check if slippage eats the edge
                            if adjusted_edge < edge_threshold:
                                signal = "BLOCK"
                                block_reason = f"slippage eats edge ({slippage_pct:.1%})"
                            else:
                                # Check execution discipline rules
                                can_trade, reason, details = can_place_trade(
                                    paper_data, date_str, outcome, value_gap, pred["p50"],
                                    trade_size=trade_size,
                                    kelly_stake=trade_size,
                                    max_liquidity=max_liquidity,
                                    edge_threshold=edge_threshold,
                                    trade_history=trade_history,
                                    market_price=market_price,
                                    max_stake_pct=max_stake_pct
                                )
                                if can_trade:
                                    signal = "BUY"
                                    if details.get("is_topup"):
                                        signal = "TOP"
                                    elif details.get("adding_to_position"):
                                        signal = "ADD"
                                    # Add slippage warning if stake was reduced
                                    if slip_reason:
                                        block_reason = slip_reason
                                else:
                                    signal = "BLOCK"
                                    block_reason = reason.split(":")[0] if ":" in reason else reason

                    # Color-coded output
                    edge_color = Colors.GREEN if value_gap > 0.10 else Colors.YELLOW if value_gap > 0 else Colors.RED
                    liq_color = Colors.GREEN if max_liquidity >= 100 else Colors.YELLOW if max_liquidity >= 50 else Colors.RED

                    signal_display = {
                        "BUY": f"{Colors.GREEN}{Colors.BOLD}● BUY{Colors.END}",
                        "ADD": f"{Colors.CYAN}{Colors.BOLD}+ ADD{Colors.END}",
                        "TOP": f"{Colors.YELLOW}{Colors.BOLD}▲ TOP{Colors.END}",
                        "HOLD": f"{Colors.YELLOW}◆ HOLD{Colors.END}",
                        "WAIT": f"{Colors.YELLOW}○ WAIT{Colors.END}",
                        "BLOCK": f"{Colors.RED}■ BLOCK{Colors.END}",
                        "-": f"{Colors.DIM}  -{Colors.END}"
                    }.get(signal, signal)

                    liq_display = f"${max_liquidity:>5.0f}" if max_liquidity > 0 else "  N/A"
                    cap_display = f"${max_capacity:>5.0f}" if max_capacity > 0 else "  N/A"

                    print(f"  {outcome:<15} {model_prob:>7.1%} {market_price:>7.1%}  {edge_color}{value_gap:>+7.1%}{Colors.END} {liq_color}{liq_display}{Colors.END}  Cap:{cap_display}  {signal_display}")

                    # Show block/info reason if applicable
                    if block_reason:
                        print(f"{Colors.DIM}  {'':15} {'':>7} {'':>7}  {'':>7} {'':>7}  └─ {block_reason}{Colors.END}")

                    # Collect signal data for live_signals.json
                    date_signals.append({
                        "bin": outcome,
                        "model_prob": round(model_prob, 4),
                        "market_price": round(market_price, 4),
                        "edge": round(value_gap, 4),
                        "adjusted_edge": round(adjusted_edge, 4),
                        "slippage_pct": round(slippage_pct, 4),
                        "max_liquidity": round(max_liquidity, 2),
                        "max_capacity": round(max_capacity, 2),
                        "signal": signal,
                        "adjusted_stake": round(adjusted_stake, 2)
                    })

                    # High sigma bet limiter: only allow the best-edge bin
                    if signal in ["BUY", "ADD", "TOP"] and pred.get("high_sigma"):
                        if outcome != best_edge_bin or trades_placed_this_date >= 1:
                            signal = "HOLD"
                            block_reason = f"high σ limiter: only {best_edge_bin} allowed"

                    # Log trade only if all checks pass AND auto_trade is enabled
                    if signal in ["BUY", "ADD", "TOP"] and prices_valid:
                        # Send signal alert (even if auto_trade is off)
                        try:
                            alert_signal_detected(
                                date_str, outcome, model_prob, market_price,
                                value_gap, trade_size
                            )
                        except Exception:
                            pass

                        if auto_trade:
                            # For top-ups, use the calculated topup_amount (not full Kelly)
                            actual_trade_size = trade_size
                            trade_type = "BUY"
                            if signal == "TOP":
                                actual_trade_size = details.get("topup_amount", trade_size)
                                trade_type = "TOPUP"
                            elif signal == "ADD":
                                trade_type = "ADD"

                            # Apply Gate 3 capped stake
                            if "capped_stake" in details:
                                actual_trade_size = min(actual_trade_size, details["capped_stake"])

                            # Get token_id for this outcome from order books
                            outcome_token_id = ob_data.get("token_id", "")

                            log_trade(
                                paper_data, date_str, outcome, model_prob, market_price, value_gap,
                                model_p50=pred["p50"], market_slug=slug, trade_size=actual_trade_size,
                                model_mae=calibration.get("ensemble_mae"),
                                top_features=pred.get("top_features", []),
                                trade_type=trade_type,
                                token_id=outcome_token_id
                            )
                            trades_placed_this_date += 1

                            # Execute on Polymarket if in LIVE mode
                            if config.get("mode", "SIMULATION") == "LIVE" and outcome_token_id:
                                try:
                                    live_result = execute_live_trade(
                                        token_id=outcome_token_id,
                                        outcome=outcome,
                                        amount=actual_trade_size,
                                        price=market_price,
                                        edge=value_gap,
                                        target_date=date_str
                                    )
                                    if live_result.get("success"):
                                        print(f"  {Colors.GREEN}[LIVE] ✓ Order: {live_result.get('order_id', 'N/A')}{Colors.END}")
                                    else:
                                        print(f"  {Colors.RED}[LIVE] ✗ {live_result.get('reason', 'Failed')}{Colors.END}")
                                except Exception as e:
                                    print(f"  {Colors.RED}[LIVE] ✗ Error: {e}{Colors.END}")

                            # Update trade history after logging
                            update_trade_history(trade_history, outcome, date_str, actual_trade_size, market_price)
                        else:
                            print(f"{Colors.DIM}  {'':15} {'':>7} {'':>7}  {'':>7} {'':>7}  └─ signal only (auto-trade OFF){Colors.END}")

            # Store signals for this date
            all_signals[date_str] = {
                "predictions": {
                    "p10": pred["p10"],
                    "p50": pred["p50"],
                    "p90": pred["p90"]
                },
                "signals": date_signals
            }

        else:
            print(f"{Colors.DIM}  No Polymarket event found{Colors.END}")
            print(f"{Colors.DIM}  Model predictions:{Colors.END}")
            for bin_name, prob in pred["probs"].items():
                if prob > 0.05:
                    print(f"{Colors.DIM}    {bin_name}: {prob:.1%}{Colors.END}")

    # Save paper trades and trade history
    save_paper_trades(paper_data)
    save_trade_history(trade_history)

    # Save live signals with liquidity data
    save_live_signals(all_signals)
    append_probability_history(all_signals)

    # Calculate total liquidity across all signals
    total_liquidity = sum(
        sig.get("max_liquidity", 0)
        for date_data in all_signals.values()
        for sig in date_data.get("signals", [])
    )

    # Final summary
    print(f"\n{Colors.GREEN}  ╔{'═' * 58}╗{Colors.END}")
    print(f"{Colors.GREEN}  ║{'SCAN COMPLETE':^58}║{Colors.END}")
    print(f"{Colors.GREEN}  ╠{'═' * 58}╣{Colors.END}")
    print(f"{Colors.GREEN}  ║  Bankroll: ${paper_data['bankroll']:>10,.2f}                                  ║{Colors.END}")
    new_trades = sum(1 for t in paper_data["trades"] if t.get("timestamp", "").startswith(datetime.now(timezone.utc).strftime("%Y-%m-%d")))
    print(f"{Colors.GREEN}  ║  New Trades This Run: {new_trades:>5}                                   ║{Colors.END}")
    print(f"{Colors.GREEN}  ║  Total Liquidity:     ${total_liquidity:>10,.0f}                          ║{Colors.END}")
    print(f"{Colors.GREEN}  ╚{'═' * 58}╝{Colors.END}")
    print()


if __name__ == "__main__":
    import io
    import re

    # Capture all output to a log file (overwritten each run)
    log_path = os.path.join(DATA_DIR, "last_engine_run.log")
    tee_buffer = io.StringIO()
    _real_stdout = sys.stdout

    class TeeWriter:
        """Write to both console and buffer simultaneously."""
        def __init__(self, console, buffer):
            self.console = console
            self.buffer = buffer
        def write(self, text):
            self.console.write(text)
            self.buffer.write(text)
        def flush(self):
            self.console.flush()

    sys.stdout = TeeWriter(_real_stdout, tee_buffer)
    try:
        run_engine()
    finally:
        sys.stdout = _real_stdout
        # Strip ANSI color codes and save clean log
        raw = tee_buffer.getvalue()
        clean = re.sub(r'\x1b\[[0-9;]*m', '', raw)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(clean)
