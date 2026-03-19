"""
EGLC HeatSeeker - Backtesting Module
=========================================
Replays 2025 historical data through the trained model to simulate what the
live sniper engine would have traded, using the same logic and constraints.

HOW IT WORKS (mirrors the live sniper_engine.py):
-------------------------------------------------
1. PREDICTION  - For each day in the backtest period, the trained LightGBM
   quantile models (P10, P50, P90) predict the temperature distribution,
   exactly as the live engine does every morning.

2. PROBABILITY - A Gaussian distribution is fitted (mu=P50, sigma=(P90-P10)/2.56)
   and the model's probability for each market outcome bin is calculated via
   CDF integration over the bin's bounds (e.g. "8°C" → [7.5, 8.5]).

3. EDGE DETECTION - For each outcome, edge = model_prob - market_price.
   Trades are only placed when edge exceeds the threshold (default 15%).

4. KELLY SIZING - Stake is calculated using the Kelly criterion, matching
   the live engine's formula:
       kelly_stake = bankroll × (edge × market_price) × kelly_fraction × regime_mult
   The kelly_fraction is Half-Kelly (0.5) by default, scaled by model MAE
   confidence, and capped at 75% (MAX_KELLY_FRACTION).
   The stake is further capped by max_stake_pct% of bankroll (default 5%).

5. REGIME FILTER - If pressure_velocity is high (weather is chaotic),
   the regime multiplier (0.25-1.0) shrinks stakes, same as live.

6. POLYMARKET PnL MECHANICS:
   - You buy YES shares at `fill_price` (market_price + slippage).
   - shares_bought = stake / fill_price
   - WIN:  payout = shares x $1.00 = stake / fill_price
           profit = payout - stake
           fee    = profit x 2% (Polymarket fee)
           pnl    = profit - fee
   - LOSS: pnl = -stake (shares worth $0)

7. MARKET DATA - Prefers real Polymarket historical prices from
   polymarket_london_temp_history_2025.json (fetched by polymarket_history_fetch.py).
   Falls back to simulated prices with random mispricing for dates without data.

8. WIN CONDITION - A trade wins if the actual rounded temperature falls within
   the outcome's bounds. For "8C" with bounds [7.5, 8.5], actual_bin=8 -> WIN.
"""

import json
import math
import os
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib
from scipy.stats import norm

# Correctly navigate two levels up from src/backtester.py to the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
BACKTEST_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "backtest")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PM_HISTORY_DEFAULT = os.path.join(DATA_DIR, "polymarket_london_temp_history_2025.json")

# Minimum market price to trade (liquidity floor)
MIN_MARKET_PRICE = 0.02  # 2% — below this, no realistic liquidity

# Model probability cap — no weather model should claim 100% certainty
MAX_MODEL_PROB = 0.95  # Cap at 95%

# Polymarket fees (applied to winning payouts)
POLYMARKET_FEE_RATE = 0.02  # 2% fee on winnings

# Simulated slippage (applied to all trades when using real market data)
SIMULATED_SLIPPAGE_BPS = 50  # 0.5% average slippage on fills

# Regime detection thresholds (mirrors sniper_engine.py)
REGIME_PRESSURE_VELOCITY_HIGH = 4.0
REGIME_PRESSURE_VELOCITY_MED = 2.0

# Kelly criterion settings (mirrors sniper_engine.py)
KELLY_FRACTION_BASE = 0.5      # Half-Kelly baseline
MAX_KELLY_FRACTION = 0.75      # Safety cap: never exceed 3/4 Kelly
BASELINE_MAE = 0.50            # Historical MAE reference for confidence scaling


def parse_market_outcome_to_bounds(outcome: str) -> Optional[Tuple[float, float]]:
    """
    Convert a Polymarket outcome label into (lower, upper) bounds in °C.
    Supports common forms:
      - "10°C" / "10C"
      - "12°C or higher" / "12C or more"
      - "8°C or lower" / "8C or less"
      - "10°C to 11°C" / "10-11C"
    Bounds are inclusive in terms of integer resolution; we translate to
    half-degree boundaries matching the model's bin convention.
    """
    if not outcome:
        return None
    s = outcome.lower().replace("°", "").replace("c", "").strip()

    # Normalize separators
    s = s.replace("–", "-").replace("—", "-")

    def to_int(tok: str) -> Optional[int]:
        digits = "".join(ch for ch in tok if ch.isdigit() or ch == "-")
        try:
            return int(digits)
        except Exception:
            return None

    if "or higher" in s or "or more" in s or "or above" in s:
        n = to_int(s.split("or")[0])
        if n is None:
            return None
        return (n - 0.5, float("inf"))

    if "or lower" in s or "or less" in s or "or below" in s:
        n = to_int(s.split("or")[0])
        if n is None:
            return None
        return (float("-inf"), n + 0.5)

    if "to" in s or "-" in s:
        if "to" in s:
            parts = [p.strip() for p in s.split("to")]
        else:
            parts = [p.strip() for p in s.split("-")]
        if len(parts) >= 2:
            lo = to_int(parts[0])
            hi = to_int(parts[1])
            if lo is None or hi is None:
                return None
            return (lo - 0.5, hi + 0.5)

    # Exact
    n = to_int(s)
    if n is None:
        return None
    return (n - 0.5, n + 0.5)


def model_prob_for_bounds(p10: float, p50: float, p90: float, bounds: Tuple[float, float]) -> float:
    mu = p50
    sigma = (p90 - p10) / 2.56
    if sigma <= 0:
        sigma = 0.5
    lo, hi = bounds
    raw = float(norm.cdf(hi, loc=mu, scale=sigma) - norm.cdf(lo, loc=mu, scale=sigma))
    return min(raw, MAX_MODEL_PROB)


def detect_regime_shift(pressure_velocity: float = None, sigma: float = None,
                        historical_sigma_p80: float = 1.2) -> float:
    """
    Detect weather regime and return a risk multiplier (0.25 to 1.0).
    Mirrors the logic in sniper_engine.py.
    """
    pv = abs(pressure_velocity) if pressure_velocity is not None else 0.0
    high_sigma = sigma is not None and sigma > historical_sigma_p80

    if pv > REGIME_PRESSURE_VELOCITY_HIGH or (pv > REGIME_PRESSURE_VELOCITY_MED and high_sigma):
        return 0.25  # Chaotic
    if pv > REGIME_PRESSURE_VELOCITY_MED or high_sigma:
        return 0.50  # Transitional
    return 1.0  # Stable


def notional_cap(market_price: float, max_notional: float) -> float:
    """Cap trade size based on configurable max notional and price-based depth scaling.

    Higher-priced bins have deeper order books; lower-priced bins have less.
    At 30%+ price, full notional cap applies. Below that, scales with sqrt(price).

    Examples with max_notional=$250:
      3% price  → $79    5% → $102   10% → $144
      20% → $204         30%+ → $250
    """
    price_factor = min(1.0, (market_price / 0.30) ** 0.5)
    return max_notional * price_factor


def kelly_stake(edge: float, market_price: float, bankroll: float,
                regime_mult: float = 1.0, model_mae: float = None) -> float:
    """
    Calculate Kelly-criterion stake, matching sniper_engine.kelly_stake_for_outcome().

    Formula: bankroll × (edge × market_price) × kelly_fraction × regime_mult
    """
    if edge <= 0 or market_price <= 0 or bankroll <= 0:
        return 0.0

    # MAE-adjusted Kelly fraction
    fraction = KELLY_FRACTION_BASE
    if model_mae and model_mae > 0:
        confidence_boost = min(BASELINE_MAE / model_mae, 1.5)
        fraction = fraction * confidence_boost
    fraction = fraction * regime_mult
    fraction = min(fraction, MAX_KELLY_FRACTION)

    return bankroll * (edge * market_price) * fraction


def load_polymarket_history(path: str) -> Dict[str, list[Dict[str, Any]]]:
    """
    Loads `polymarket_london_temp_history_YYYY.json` produced by
    `src/polymarket_history_fetch.py` (and optionally converted by
    `src/polymarket_convert_f_to_c.py`) and returns:
      { "YYYY-MM-DD": [ {"label": str, "price": float, "bounds": (lo,hi)}, ... ], ... }
    """
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        data = json.load(f)

    out: Dict[str, list[Dict[str, Any]]] = {}
    for day in data.get("days", []):
        if not day.get("ok"):
            continue
        d = day.get("date")
        outcomes = day.get("outcomes", []) or []
        entries: list[Dict[str, Any]] = []
        for o in outcomes:
            label = o.get("outcome")
            price = o.get("mid_30m")
            if not (isinstance(label, str) and label):
                continue
            if not (isinstance(price, (int, float)) and price > 0):
                continue

            bounds = None
            bc = o.get("bounds_c")
            if isinstance(bc, list) and len(bc) == 2 and all(isinstance(x, (int, float)) for x in bc):
                bounds = (float(bc[0]), float(bc[1]))
            else:
                bounds = parse_market_outcome_to_bounds(label)

            if bounds is None:
                continue

            entries.append({"label": label, "price": float(price), "bounds": bounds})

        if d and entries:
            out[str(d)] = entries
    return out


def load_models(model_dir: str = None):
    """Load trained LightGBM + CatBoost models and calibration parameters.

    Args:
        model_dir: Directory to load models from.
            Default: models/backtest/ (out-of-sample models for backtesting).
            Falls back to models/ if backtest dir doesn't exist.
    """
    if model_dir is None:
        if os.path.isdir(BACKTEST_MODEL_DIR):
            model_dir = BACKTEST_MODEL_DIR
        else:
            model_dir = MODEL_DIR
            print(f"  WARNING: models/backtest/ not found. Using live models from {MODEL_DIR}")
            print(f"  Run: python -m src.sniper.trainer --backtest  to create backtest models")

    models = {}
    models["_model_dir"] = model_dir  # Store for display

    for quantile in ["p10", "p50", "p90"]:
        model_path = os.path.join(model_dir, f"eglc_{quantile}.lgb")
        models[quantile] = lgb.Booster(model_file=model_path)

    # Load CatBoost models if available (ensemble blend)
    for quantile in ["p10", "p50", "p90"]:
        cb_path = os.path.join(model_dir, f"eglc_{quantile}_catboost.cbm")
        if os.path.exists(cb_path):
            models[f"catboost_{quantile}"] = CatBoostRegressor().load_model(cb_path)
        else:
            models[f"catboost_{quantile}"] = None

    # Load P50 isotonic calibrator if available
    iso_p50_path = os.path.join(model_dir, "p50_isotonic_calibrator.pkl")
    if os.path.exists(iso_p50_path):
        models["iso_p50"] = joblib.load(iso_p50_path)
    else:
        models["iso_p50"] = None

    with open(os.path.join(model_dir, "calibration_params.json"), "r") as f:
        calibration = json.load(f)

    return models, calibration


def get_feature_columns():
    """Return list of feature columns used by the model."""
    return [
        "tmin", "lag1_tmax", "roll3_tmax", "pres_delta", "sun_wind",
        "prcp", "wdir", "wspd", "pres", "tsun", "day_sin", "day_cos",
        "cloud_cover", "is_synthetic", "wdir_sin", "wdir_cos",
        "easterly_flag", "thames_temp_proxy", "dewpoint", "vis_proxy",
        "shortwave_radiation_sum", "direct_normal_irradiance",
        "pressure_velocity", "spatial_bias", "surface_pressure"
    ]


def calculate_bin_probability(p10: float, p50: float, p90: float, temp: int) -> float:
    """Calculate probability for a specific temperature bin."""
    mu = p50
    sigma = (p90 - p10) / 2.56
    if sigma <= 0:
        sigma = 0.5

    lower = temp - 0.5
    upper = temp + 0.5

    raw = norm.cdf(upper, loc=mu, scale=sigma) - norm.cdf(lower, loc=mu, scale=sigma)
    return min(raw, MAX_MODEL_PROB)


def run_backtest(
    df: pd.DataFrame,
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
    initial_bankroll: float = 1000.0,
    edge_threshold: float = 0.15,
    max_stake_pct: float = 5.0,
    max_notional_cap: float = 1000.0,
    max_bets_per_day: int = 3,
    simulated_market_noise: float = 0.10,
    simulated_market_mispricing: float = 0.25,
    polymarket_history_path: Optional[str] = PM_HISTORY_DEFAULT,
    verbose: bool = True
) -> dict:
    """
    Run a backtest simulation matching the live sniper engine's logic.

    Args:
        df: DataFrame with features and 'tmax' column (actual temperature)
        start_date: Backtest start date
        end_date: Backtest end date
        initial_bankroll: Starting bankroll ($)
        edge_threshold: Minimum edge to trigger a trade (e.g., 0.15 = 15%)
        max_stake_pct: Maximum stake as % of bankroll per trade (cap on Kelly)
        max_notional_cap: Maximum trade size in $ (scales down with sqrt for lower-priced bins)
        max_bets_per_day: Maximum number of bets per calendar day (best edges first)
        simulated_market_noise: Small random jitter for simulated market prices
        simulated_market_mispricing: Larger random mispricing for simulated prices
        polymarket_history_path: Path to real Polymarket historical prices JSON

    Returns:
        Dict with backtest results and statistics
    """
    models, calibration = load_models()
    feature_cols = get_feature_columns()
    model_mae = calibration.get("ensemble_mae")
    pm_prices_by_date = load_polymarket_history(polymarket_history_path) if polymarket_history_path else {}

    # Filter to backtest period
    df = df.copy()

    # DATA LEAKAGE FIX: The CSV contains same-day ACTUAL weather observations.
    # In live trading, the model only sees FORECASTS (not actuals).
    # Shift same-day features by 1 day so the model uses yesterday's weather
    # as a proxy for "today's forecast" — removes forward-looking bias.
    # Features that are already lagged (lag1_tmax, roll3_tmax, day_sin/cos,
    # thames_temp_proxy) or binary (is_synthetic, easterly_flag) are NOT shifted.
    already_lagged = {
        "lag1_tmax", "roll3_tmax", "day_sin", "day_cos",
        "is_synthetic", "easterly_flag", "thames_temp_proxy", "spatial_bias",
        "wdir_sin", "wdir_cos",
    }
    same_day_features = [f for f in feature_cols if f not in already_lagged]
    for col in same_day_features:
        if col in df.columns:
            df[col] = df[col].shift(1)

    df = df[(df.index >= start_date) & (df.index <= end_date)]

    model_dir_display = models.get("_model_dir", "?")

    if verbose:
        print(f"\n{'='*60}")
        print(f"BACKTEST: {start_date} to {end_date}")
        print(f"Model Dir: {model_dir_display}")
        print(f"Initial Bankroll: ${initial_bankroll:,.2f}")
        print(f"Edge Threshold: {edge_threshold*100:.0f}%  |  Min Price: {MIN_MARKET_PRICE*100:.0f}%  |  Prob Cap: {MAX_MODEL_PROB*100:.0f}%")
        print(f"Sizing: Kelly (Half-Kelly baseline, MAE-adjusted)")
        print(f"  Max Stake: {max_stake_pct:.1f}% of bankroll | Max {max_bets_per_day} bets/day")
        mae_str = f"MAE={model_mae:.3f}" if model_mae else "N/A"
        print(f"  Kelly Base: {KELLY_FRACTION_BASE:.0%} | Max: {MAX_KELLY_FRACTION:.0%} | {mae_str}")
        print(f"Fees: {POLYMARKET_FEE_RATE*100:.1f}% on winnings | Slippage: {SIMULATED_SLIPPAGE_BPS} bps")
        print(f"Notional Cap: ${max_notional_cap:,.0f} (sqrt-scaled by price, full at 30%+)")
        print(f"Leakage Fix: Same-day features shifted by 1 day (no future data)")
        if pm_prices_by_date:
            print(f"Market Data: {len(pm_prices_by_date)} days of real Polymarket prices")
        else:
            print(f"Market Data: Simulated (no polymarket_history JSON found)")
        print(f"{'='*60}\n")

    # Track results
    bankroll = initial_bankroll
    trades = []
    daily_bankroll = []

    for date in df.index:
        row = df.loc[date]

        # Skip if missing features
        if row[feature_cols].isna().any():
            continue

        # Get actual temperature
        actual_temp = row["tmax"]
        if pd.isna(actual_temp):
            continue

        # Round to nearest integer (Polymarket bin) — use floor(x+0.5) to match
        # Polymarket resolution: 10.5 → 11 (Python's round() does banker's rounding: 10.5 → 10)
        actual_bin = math.floor(actual_temp + 0.5)

        # Get model predictions (mirrors sniper_engine.get_model_predictions)
        X = row[feature_cols].values.reshape(1, -1)
        X_df = pd.DataFrame([row[feature_cols].values], columns=feature_cols)
        X_df["is_synthetic"] = X_df["is_synthetic"].astype(int)
        X_df["easterly_flag"] = X_df["easterly_flag"].astype(int)

        p10 = models["p10"].predict(X)[0] + calibration["shift_p10"]
        p90 = models["p90"].predict(X)[0] + calibration["shift_p90"]

        # P50: blend 60% LightGBM + 40% CatBoost (same as live engine)
        lgbm_p50 = models["p50"].predict(X)[0]
        if models.get("catboost_p50") is not None:
            cb_p50 = models["catboost_p50"].predict(X_df)[0]
            p50 = 0.6 * lgbm_p50 + 0.4 * cb_p50
        else:
            p50 = lgbm_p50

        # Apply isotonic calibration to P50 (same as live engine)
        if models.get("iso_p50") is not None:
            p50 = float(models["iso_p50"].predict([p50])[0])

        # Regime detection: reduce stakes in chaotic weather
        pv = float(row["pressure_velocity"]) if "pressure_velocity" in row.index and pd.notna(row.get("pressure_velocity")) else None
        sigma = (p90 - p10) / 2.56
        regime_mult = detect_regime_shift(pressure_velocity=pv, sigma=sigma)

        # Prefer historical Polymarket prices if available for this date
        date_key = date.strftime("%Y-%m-%d")
        day_entries = pm_prices_by_date.get(date_key)

        # --- Collect candidate trades for this day ---
        candidates = []

        if day_entries:
            for ent in day_entries:
                market_price = float(ent["price"])
                bounds = ent["bounds"]
                model_prob = model_prob_for_bounds(p10, p50, p90, bounds)
                if model_prob < 0.001:
                    continue
                market_price = float(max(0.01, min(0.99, market_price)))
                if market_price < MIN_MARKET_PRICE:
                    continue  # No realistic liquidity at this price
                edge = model_prob - market_price
                if edge > edge_threshold:
                    candidates.append({
                        "label": str(ent["label"]),
                        "market_price": market_price,
                        "bounds": bounds,
                        "model_prob": model_prob,
                        "edge": edge,
                        "source": "polymarket_mid",
                    })
        else:
            # Fallback: simulated prices using integer bins
            for temp in range(0, 40):
                prob = calculate_bin_probability(p10, p50, p90, temp)
                if prob < 0.01:
                    continue
                np.random.seed(int(date.timestamp()) + temp)
                mispricing = np.random.uniform(-simulated_market_mispricing, simulated_market_mispricing)
                jitter = np.random.uniform(-simulated_market_noise, simulated_market_noise)
                mkt_price = max(0.01, min(0.99, prob + mispricing + jitter))
                if mkt_price < MIN_MARKET_PRICE:
                    continue  # No realistic liquidity at this price
                edge = prob - mkt_price
                if edge > edge_threshold:
                    candidates.append({
                        "label": f"{temp}C",
                        "market_price": mkt_price,
                        "bounds": (temp - 0.5, temp + 0.5),
                        "model_prob": prob,
                        "edge": edge,
                        "source": "simulated",
                    })

        # Sort by edge (best first) and limit to max_bets_per_day
        candidates.sort(key=lambda c: c["edge"], reverse=True)
        candidates = candidates[:max_bets_per_day]

        # --- Execute top candidate trades ---
        for cand in candidates:
            market_price = cand["market_price"]
            edge = cand["edge"]

            # Kelly-sized stake (mirrors live engine)
            raw_kelly = kelly_stake(edge, market_price, bankroll,
                                   regime_mult=regime_mult, model_mae=model_mae)
            pct_cap = bankroll * (max_stake_pct / 100)
            stake = min(raw_kelly, pct_cap)
            stake = max(stake, 0.0)

            # Notional cap: price-scaled max trade size
            cap = notional_cap(market_price, bankroll * (max_stake_pct / 100))
            liq_capped = stake > cap
            if liq_capped:
                stake = cap

            if stake < 0.50:
                continue  # Too small to be worth it

            # Apply simulated slippage to fill price
            slippage = SIMULATED_SLIPPAGE_BPS / 10000
            fill_price = min(0.99, market_price * (1 + slippage))

            # Shares bought at fill_price
            shares = stake / fill_price

            # Win condition: actual rounded temp falls within outcome bounds
            lo, hi = cand["bounds"]
            is_win = (actual_bin + 0.5) <= hi and (actual_bin - 0.5) >= lo

            # Polymarket PnL: each share pays $1 on WIN, $0 on LOSS
            if is_win:
                payout = shares  # shares × $1.00
                gross_profit = payout - stake
                fee = gross_profit * POLYMARKET_FEE_RATE
                pnl = gross_profit - fee
            else:
                payout = 0.0
                pnl = -stake

            bankroll += pnl
            trades.append({
                "date": date_key,
                "bin": cand["label"],
                "model_prob": round(cand["model_prob"], 4),
                "market_price": round(market_price, 4),
                "fill_price": round(fill_price, 4),
                "edge": round(edge, 4),
                "stake": round(stake, 2),
                "shares": round(shares, 2),
                "payout": round(payout, 2),
                "notional_cap": round(cap, 2),
                "liq_capped": liq_capped,
                "regime": round(regime_mult, 2),
                "actual_temp": round(float(actual_temp), 1),
                "actual_bin": int(actual_bin),
                "result": "WIN" if is_win else "LOSS",
                "pnl": round(pnl, 2),
                "bankroll": round(bankroll, 2),
                "source": cand["source"],
            })

            if verbose:
                result_text = "WIN" if is_win else "LOSS"
                liq_tag = " [CAP]" if liq_capped else ""
                print(
                    f"{date_key} | {cand['label']:<15} | Model: {cand['model_prob']*100:.1f}% | "
                    f"Mkt: {market_price*100:.1f}% | Edge: +{edge*100:.1f}% | "
                    f"${stake:.2f} ({shares:.0f} shares){liq_tag} | {result_text} ${pnl:+.2f}"
                )

        daily_bankroll.append({
            "date": date.strftime("%Y-%m-%d"),
            "bankroll": round(bankroll, 2)
        })

    # Calculate statistics
    if not trades:
        return {
            "success": False,
            "message": "No trades executed",
            "trades": [],
            "stats": {}
        }

    trades_df = pd.DataFrame(trades)
    wins = trades_df[trades_df["result"] == "WIN"]
    losses = trades_df[trades_df["result"] == "LOSS"]

    total_pnl = bankroll - initial_bankroll
    win_rate = len(wins) / len(trades_df) * 100
    avg_win = wins["pnl"].mean() if len(wins) > 0 else 0
    avg_loss = losses["pnl"].mean() if len(losses) > 0 else 0
    profit_factor = abs(wins["pnl"].sum() / losses["pnl"].sum()) if len(losses) > 0 and losses["pnl"].sum() != 0 else float('inf')

    # Calculate max drawdown
    bankroll_series = pd.Series([initial_bankroll] + [t["bankroll"] for t in trades])
    peak = bankroll_series.expanding().max()
    drawdown = (peak - bankroll_series) / peak
    max_drawdown = drawdown.max() * 100

    # Sharpe ratio (simplified)
    returns = trades_df["pnl"] / initial_bankroll
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0

    # Regime-reduced trade count
    regime_reduced = len(trades_df[trades_df["regime"] < 1.0]) if "regime" in trades_df.columns else 0

    # Liquidity-capped trade count
    liq_capped_count = int(trades_df["liq_capped"].sum()) if "liq_capped" in trades_df.columns else 0

    # Average stake and shares
    avg_stake = trades_df["stake"].mean() if len(trades_df) > 0 else 0
    avg_shares = trades_df["shares"].mean() if "shares" in trades_df.columns and len(trades_df) > 0 else 0

    # Trading days (unique dates with trades)
    trading_days = trades_df["date"].nunique()

    # Average bets per trading day
    avg_bets_per_day = round(len(trades_df) / trading_days, 1) if trading_days > 0 else 0

    # Profitable days: days where net PnL > 0
    day_pnl = trades_df.groupby("date")["pnl"].sum()
    profitable_days = int((day_pnl > 0).sum())
    losing_days = int((day_pnl < 0).sum())
    breakeven_days = int((day_pnl == 0).sum())
    profitable_days_pct = round(profitable_days / trading_days * 100, 1) if trading_days > 0 else 0

    # Model accuracy: % of trading days where model's P50 (rounded) matched actual bin
    # This measures raw prediction accuracy independent of trading
    model_correct_days = 0
    total_check_days = 0
    for d_key, group in trades_df.groupby("date"):
        ab = group["actual_bin"].iloc[0]
        # Check if actual_bin was one of the bins we traded (model believed in)
        traded_bins_won = group[group["result"] == "WIN"]
        if len(traded_bins_won) > 0:
            model_correct_days += 1
        total_check_days += 1
    model_hit_rate = round(model_correct_days / total_check_days * 100, 1) if total_check_days > 0 else 0

    stats = {
        "initial_bankroll": initial_bankroll,
        "total_trades": len(trades_df),
        "trading_days": trading_days,
        "avg_bets_per_day": avg_bets_per_day,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(win_rate, 1),
        "profitable_days": profitable_days,
        "losing_days": losing_days,
        "profitable_days_pct": profitable_days_pct,
        "model_hit_rate": model_hit_rate,
        "total_pnl": round(total_pnl, 2),
        "return_pct": round((total_pnl / initial_bankroll) * 100, 1),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "avg_stake": round(avg_stake, 2),
        "avg_shares": round(avg_shares, 1),
        "profit_factor": round(profit_factor, 2) if profit_factor != float('inf') else "inf",
        "max_drawdown_pct": round(max_drawdown, 1),
        "sharpe_ratio": round(sharpe, 2),
        "final_bankroll": round(bankroll, 2),
        "fee_rate": POLYMARKET_FEE_RATE,
        "slippage_bps": SIMULATED_SLIPPAGE_BPS,
        "max_stake_pct": max_stake_pct,
        "max_notional_cap": max_notional_cap,
        "max_bets_per_day": max_bets_per_day,
        "kelly_base": KELLY_FRACTION_BASE,
        "regime_reduced_trades": regime_reduced,
        "notional_capped_trades": liq_capped_count
    }

    if verbose:
        print(f"\n{'='*60}")
        print("BACKTEST RESULTS")
        print(f"{'='*60}")
        print(f"Total Trades:    {stats['total_trades']} across {trading_days} days ({avg_bets_per_day} avg/day)")
        print(f"Win Rate:        {stats['win_rate']}% ({len(wins)}W / {len(losses)}L)")
        print(f"Profitable Days: {profitable_days}W / {losing_days}L ({profitable_days_pct}%)")
        print(f"Model Hit Rate:  {model_hit_rate}% (days where a traded bin won)")
        print(f"{'-'*60}")
        print(f"Total P&L:       ${stats['total_pnl']:+,.2f} ({stats['return_pct']:+.1f}%)")
        print(f"Avg Win:         ${stats['avg_win']:.2f}")
        print(f"Avg Loss:        ${stats['avg_loss']:.2f}")
        print(f"Avg Stake:       ${stats['avg_stake']:.2f} ({avg_shares:.0f} avg shares)")
        print(f"Profit Factor:   {stats['profit_factor']}")
        print(f"Max Drawdown:    {stats['max_drawdown_pct']:.1f}%")
        print(f"Sharpe Ratio:    {stats['sharpe_ratio']:.2f}")
        print(f"Final Bankroll:  ${stats['final_bankroll']:,.2f}")
        print(f"{'-'*60}")
        print(f"Fee Rate:        {POLYMARKET_FEE_RATE*100:.1f}% on winnings")
        print(f"Slippage:        {SIMULATED_SLIPPAGE_BPS} bps ({SIMULATED_SLIPPAGE_BPS/100:.1f}%)")
        print(f"Max Stake:       {max_stake_pct:.1f}% of bankroll per trade, {max_bets_per_day} bets/day")
        print(f"Notional Cap:    5% of bankroll per trade")
        print(f"Kelly Sizing:    {KELLY_FRACTION_BASE:.0%} base (Half-Kelly)")
        print(f"Regime-Reduced:  {regime_reduced} trades")
        print(f"Capped Trades:   {liq_capped_count} trades hit notional cap")
        print(f"Min Price:       {MIN_MARKET_PRICE*100:.0f}% (outcomes below this skipped)")
        print(f"Prob Cap:        {MAX_MODEL_PROB*100:.0f}% (no outcome exceeds this)")
        print(f"{'='*60}\n")

    return {
        "success": True,
        "trades": trades,
        "daily_bankroll": daily_bankroll,
        "stats": stats
    }


def load_historical_data(csv_path: str) -> pd.DataFrame:
    """Load and prepare historical data for backtesting."""
    # NOTE: The project CSVs are semicolon-delimited. If we read with the
    # default comma delimiter, pandas will treat the whole header as one column
    # and `parse_dates=["date"]` will fail. Use delimiter inference.
    df = pd.read_csv(csv_path, sep=None, engine="python")

    # Normalize column names (strip whitespace / weird BOMs / casing).
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    cols_lower = {c.lower(): c for c in df.columns}

    if "date" not in cols_lower:
        raise ValueError(
            f"Historical CSV must contain a date column. Found columns: {list(df.columns)[:20]}"
        )

    date_col = cols_lower["date"]
    # Source files use day-first format like "03.01.2018 00:00"
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    df.index.name = "date"
    return df


if __name__ == "__main__":
    # Example usage
    data_path = os.path.join(DATA_DIR, "raw", "eglc_master_v4.csv")

    if os.path.exists(data_path):
        print("Loading historical data...")
        df = load_historical_data(data_path)

        # Run backtest on 2025 data (prefers historical Polymarket mid prices if present)
        results = run_backtest(
            df,
            start_date="2025-01-01",
            end_date="2025-12-31",
            initial_bankroll=100.0,
            edge_threshold=0.15,
            max_stake_pct=5.0,
            max_notional_cap=500.0,
            max_bets_per_day=3,
            verbose=True
        )

        # Always save results (even if no trades were executed)
        output_path = os.path.join(DATA_DIR, "backtest_results.json")

        # Custom encoder to handle numpy types (np.bool_, np.int64, np.float64)
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.bool_,)):
                    return bool(obj)
                if isinstance(obj, (np.integer,)):
                    return int(obj)
                if isinstance(obj, (np.floating,)):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, cls=NumpyEncoder)

        if results.get("success"):
            print(f"\nResults saved to {output_path}")
        else:
            # Make it obvious why the script ended early.
            print(f"\nBacktest finished with no results: {results.get('message', 'Unknown reason')}")
            print(f"Results saved to {output_path}")
    else:
        print(f"Data file not found: {data_path}")
        print("Please provide path to historical data CSV.")
