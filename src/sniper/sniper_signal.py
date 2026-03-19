"""
EGLC HeatSeeker - Live Signal Generator
Fetches live weather data and generates calibrated temperature predictions.
"""

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import requests
from datetime import datetime, timedelta
from scipy.stats import norm
import os

# London City Airport (EGLC) coordinates
EGLC_LAT = 51.5053
EGLC_LON = 0.0553

# API endpoints
FORECAST_API = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"

# Model paths (relative to project root)
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

# Polymarket temperature bins for EGLC (integer rounding: N-0.5 to N+0.49)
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
    """Load trained LightGBM models and calibration parameters."""
    models = {}
    for quantile in ["p10", "p50", "p90"]:
        model_path = os.path.join(MODEL_DIR, f"eglc_{quantile}.lgb")
        models[quantile] = lgb.Booster(model_file=model_path)

    # Load calibration shifts
    with open(os.path.join(MODEL_DIR, "calibration_params.json"), "r") as f:
        calibration = json.load(f)

    return models, calibration


def fetch_historical_data(days_back: int = 35) -> pd.DataFrame:
    """Fetch historical weather data from Open-Meteo."""
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=days_back)

    params = {
        "latitude": EGLC_LAT,
        "longitude": EGLC_LON,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "sunshine_duration",
            "wind_speed_10m_max",
            "wind_direction_10m_dominant",
            "pressure_msl_mean",
            "cloud_cover_mean",
            "dew_point_2m_mean"
        ],
        "timezone": "UTC"
    }

    response = requests.get(HISTORICAL_API, params=params)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame({
        "date": pd.to_datetime(data["daily"]["time"]),
        "tmax": data["daily"]["temperature_2m_max"],
        "tmin": data["daily"]["temperature_2m_min"],
        "prcp": data["daily"]["precipitation_sum"],
        "tsun": data["daily"]["sunshine_duration"],
        "wspd": data["daily"]["wind_speed_10m_max"],
        "wdir": data["daily"]["wind_direction_10m_dominant"],
        "pres": data["daily"]["pressure_msl_mean"],
        "cloud_cover": data["daily"]["cloud_cover_mean"],
        "dewpoint": data["daily"]["dew_point_2m_mean"]
    })

    df.set_index("date", inplace=True)
    return df


def fetch_forecast_data(days_ahead: int = 7) -> pd.DataFrame:
    """Fetch forecast weather data from Open-Meteo."""
    params = {
        "latitude": EGLC_LAT,
        "longitude": EGLC_LON,
        "forecast_days": days_ahead,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "sunshine_duration",
            "wind_speed_10m_max",
            "wind_direction_10m_dominant",
            "pressure_msl_mean",
            "cloud_cover_mean",
            "dew_point_2m_mean"
        ],
        "timezone": "UTC"
    }

    response = requests.get(FORECAST_API, params=params)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame({
        "date": pd.to_datetime(data["daily"]["time"]),
        "tmax": data["daily"]["temperature_2m_max"],
        "tmin": data["daily"]["temperature_2m_min"],
        "prcp": data["daily"]["precipitation_sum"],
        "tsun": data["daily"]["sunshine_duration"],
        "wspd": data["daily"]["wind_speed_10m_max"],
        "wdir": data["daily"]["wind_direction_10m_dominant"],
        "pres": data["daily"]["pressure_msl_mean"],
        "cloud_cover": data["daily"]["cloud_cover_mean"],
        "dewpoint": data["daily"]["dew_point_2m_mean"]
    })

    df.set_index("date", inplace=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate all features matching the training dataset."""
    df = df.copy()

    # Convert sunshine duration from seconds to minutes (matching training data)
    if df["tsun"].max() > 1000:  # If in seconds
        df["tsun"] = df["tsun"] / 60

    # Lagged features
    df["lag1_tmax"] = df["tmax"].shift(1)

    # Rolling features
    df["roll3_tmax"] = df["tmax"].rolling(window=3, min_periods=1).mean().shift(1)
    df["thames_temp_proxy"] = df["tmin"].rolling(window=30, min_periods=1).mean()

    # Pressure delta
    df["pres_delta"] = df["pres"].diff()

    # Sun-wind interaction
    df["sun_wind"] = df["tsun"] / (df["wspd"] + 1)

    # Visibility proxy
    df["vis_proxy"] = df["tmax"] - df["dewpoint"]

    # Day of year cyclical features
    day_of_year = df.index.dayofyear
    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365)

    # Wind direction cyclical features
    wdir_rad = np.radians(df["wdir"])
    df["wdir_sin"] = np.sin(wdir_rad)
    df["wdir_cos"] = np.cos(wdir_rad)

    # Easterly flag (wind from 45-135 degrees)
    df["easterly_flag"] = ((df["wdir"] >= 45) & (df["wdir"] <= 135)).astype(int)

    # Synthetic flag (0 for real API data)
    df["is_synthetic"] = 0

    return df


# v5.2 Lite: Features pruned by RFE (still fetched for runtime, excluded from model)
DROPPED_FEATURES = [
    "is_synthetic", "pres", "tsun", "prcp",
    "pressure_velocity", "wspd", "tmin",
]


def get_feature_columns() -> list:
    """Return ALL feature columns (used for feature engineering and dropna)."""
    return [
        "tmin", "lag1_tmax", "roll3_tmax", "pres_delta", "sun_wind",
        "prcp", "wdir", "wspd", "pres", "tsun", "day_sin", "day_cos",
        "cloud_cover", "is_synthetic", "wdir_sin", "wdir_cos",
        "easterly_flag", "thames_temp_proxy", "dewpoint", "vis_proxy"
    ]


def get_model_feature_columns() -> list:
    """v5.2 Lite: Only features the model was trained on."""
    return [c for c in get_feature_columns() if c not in DROPPED_FEATURES]


def calculate_bin_probabilities(p10: float, p50: float, p90: float) -> dict:
    """
    Calculate probability for each temperature bin using normal distribution.

    μ = P50 (median)
    σ = (P90 - P10) / 2.56 (based on 80% confidence interval)
    """
    mu = p50
    sigma = (p90 - p10) / 2.56

    # Ensure sigma is positive
    if sigma <= 0:
        sigma = 0.5  # fallback minimum

    probabilities = {}
    for bin_name, lower, upper in TEMP_BINS:
        # P(lower <= X < upper) = CDF(upper) - CDF(lower)
        prob = norm.cdf(upper, loc=mu, scale=sigma) - norm.cdf(lower, loc=mu, scale=sigma)
        probabilities[bin_name] = prob * 100  # Convert to percentage

    return probabilities


def predict_quantiles(
    df: pd.DataFrame,
    models: dict,
    calibration: dict
) -> pd.DataFrame:
    """Generate calibrated predictions for each day."""
    model_cols = get_model_feature_columns()
    X = df[model_cols]

    # Raw predictions
    p10_raw = models["p10"].predict(X)
    p50_raw = models["p50"].predict(X)
    p90_raw = models["p90"].predict(X)

    # Apply isotonic calibration shifts
    p10_cal = p10_raw + calibration["shift_p10"]
    p90_cal = p90_raw + calibration["shift_p90"]

    results = pd.DataFrame({
        "date": df.index,
        "forecast_high": df["tmax"].values,
        "P10_floor": p10_cal,
        "P50_fair": p50_raw,
        "P90_ceiling": p90_cal,
        "uncertainty_range": p90_cal - p10_cal
    })

    results.set_index("date", inplace=True)
    return results


def print_cheat_sheet(predictions: pd.DataFrame):
    """Print focused trading cheat sheet for Today and Tomorrow only."""
    today = pd.Timestamp(datetime.now().date())
    tomorrow = today + pd.Timedelta(days=1)

    # Filter to today and tomorrow only
    tradable = predictions[(predictions.index == today) | (predictions.index == tomorrow)]

    if tradable.empty:
        print("\nNo tradable days in forecast window.")
        return

    print("\n" + "=" * 60)
    print("EGLC HEATSEEKER - TRADING CHEAT SHEET")
    print("=" * 60)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}")

    for date, row in tradable.iterrows():
        print_day_cheat_sheet(date, row, today)


def print_day_cheat_sheet(date, row, today):
    """Print cheat sheet for a single day."""
    if date.date() == today.date():
        day_label = "TODAY"
    else:
        day_label = "TOMORROW"

    date_str = date.strftime("%a %b %d").upper()
    sigma = (row["P90_ceiling"] - row["P10_floor"]) / 2.56

    print(f"\n{'=' * 60}")
    print(f"{day_label} ({date_str})")
    print(f"{'=' * 60}")
    print(f"  Forecast High: {row['forecast_high']:.1f}C")
    print(f"  Model:  P10={row['P10_floor']:.1f}C | P50={row['P50_fair']:.1f}C | P90={row['P90_ceiling']:.1f}C")
    print(f"  Sigma:  {sigma:.2f}C")
    print(f"{'-' * 60}")
    print(f"  {'BIN':<18} {'MODEL PROB':>12} {'FAIR PRICE':>12}")
    print(f"{'-' * 60}")

    # Calculate probabilities
    probs = calculate_bin_probabilities(
        row["P10_floor"],
        row["P50_fair"],
        row["P90_ceiling"]
    )

    # Print all bins in order
    for bin_name, lower, upper in TEMP_BINS:
        prob = probs[bin_name]
        fair_price = prob / 100  # Convert to decimal for price

        # Highlight high probability bins
        if prob >= 20:
            marker = "***"
        elif prob >= 10:
            marker = " **"
        elif prob >= 5:
            marker = "  *"
        else:
            marker = "   "

        print(f"{marker} {bin_name:<15} {prob:>10.1f}% {fair_price:>11.2f}c")

    print(f"{'-' * 60}")


def main():
    print("Loading models...")
    models, calibration = load_models()

    print("Fetching historical data (last 35 days)...")
    hist_df = fetch_historical_data(days_back=35)

    print("Fetching forecast data (next 7 days)...")
    fcst_df = fetch_forecast_data(days_ahead=7)

    print("Combining datasets...")
    # Remove overlap (today might be in both)
    hist_df = hist_df[hist_df.index < fcst_df.index.min()]
    combined_df = pd.concat([hist_df, fcst_df])

    print("Engineering features...")
    featured_df = engineer_features(combined_df)

    # Filter to forecast period only (next 7 days)
    forecast_start = datetime.now().date()
    forecast_df = featured_df[featured_df.index >= pd.Timestamp(forecast_start)]

    # Drop rows with NaN in required features
    feature_cols = get_feature_columns()
    forecast_df = forecast_df.dropna(subset=feature_cols)

    print("Generating predictions...")
    predictions = predict_quantiles(forecast_df, models, calibration)

    # Print trading cheat sheet (Today + Tomorrow only)
    print_cheat_sheet(predictions)

    return predictions


if __name__ == "__main__":
    predictions = main()
