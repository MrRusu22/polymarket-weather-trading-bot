# HeatSeeker

**Probabilistic value-betting engine for weather prediction markets on Polymarket.**

HeatSeeker predicts the daily maximum temperature at London City Airport (EGLC) using quantile regression, fits a probability distribution across temperature bins, and identifies mispriced outcomes against live Polymarket odds.

> This is a value-detection engine, not a prediction contest.
> Efficient market: do nothing. Mispriced bin: trade precisely within risk limits.

![Uncertainty Band](models/uncertainty_band_2025.png)

---

## How It Works

```
Open-Meteo Forecast ──► Feature Engineering (25 features)
                              │
                              ▼
                     LightGBM Quantile Models
                       P10 / P50 / P90
                              │
                              ▼
                    Gaussian Distribution Fit
                     mu = P50, sigma = (P90 - P10) / 2.56
                              │
                              ▼
                    CDF Probability per Bin
                              │
                              ▼
              Compare Model Prob vs Market Price
                              │
                     Edge >= Threshold?
                        │          │
                       Yes         No
                        │          │
                     Signal     Skip
```

**Key idea:** The model outputs three quantiles (P10, P50, P90) which define a full probability distribution. By integrating the CDF over each temperature bin, we get a model-implied probability. When that probability exceeds the market price by a configurable threshold, we have a trade.

---

## Features

**ML Pipeline**
- LightGBM + CatBoost ensemble with quantile regression (P10, P50, P90)
- Isotonic calibration for P50 bias correction
- 25 engineered features: pressure velocity, Thames temperature proxy, solar radiation, wind direction encoding, rolling lags
- Regime detection (Stable / Transitional / Chaotic) based on pressure dynamics

**Trading Engine**
- Half-Kelly stake sizing with MAE-adjusted confidence
- Sigma filter: skip signals when forecast uncertainty is in the top 20%
- Slippage estimation with order book walking
- Cooldown timers between bets on the same market
- Max daily exposure limits

**Dashboard (Streamlit)**
- Real-time portfolio metrics: balance, P&L, exposure, win rate
- 7-day uncertainty forecast with fan chart
- Probability distribution viewer
- Active positions with live P&L
- Signal scanner with edge analysis
- Backtest equity curve, drawdown, monthly breakdown
- Micro-climate tab: feature importance, model calibration, wind/pressure analysis

**Alerts**
- Telegram and Discord (webhook or bot token mode)
- Per-type routing: signals, trades, resolutions, status updates to separate channels
- Configurable from the dashboard UI

**Backtesting**
- Full replay of 2025 data with real Polymarket price history
- 100% logic parity with the live signal engine
- Metrics: win rate, average edge, Sharpe ratio, max drawdown

![Feature Importance](models/feature_importance.png)

---

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Configure

Copy the example config and fill in your settings:

```bash
cp data/config.example.json data/config.json
```

Edit `data/config.json`:
```json
{
  "mode": "SIMULATION",
  "initial_bankroll": 1000.0,
  "max_stake_pct": 5.0,
  "edge_threshold": 10.0,
  "auto_trade": false
}
```

### 3. Run the Dashboard

```bash
streamlit run src/dashboard.py
```

Open `http://localhost:8501`

### 4. Train Models (Optional)

Models are included in `models/`, but you can retrain:

```bash
python -m src.sniper.trainer
```

---

## Usage

```bash
# Dashboard
streamlit run src/dashboard.py

# Generate signals
python -m src.sniper.sniper_engine

# Quick signal cheat sheet
python -m src.sniper.sniper_signal

# Retrain models (2018-2023 train, 2024+ test)
python -m src.sniper.trainer

# Run backtester
python -m src.backtester

# Test alerts
python -m src.alerts telegram
python -m src.alerts discord
```

---

## Project Structure

```
HeatSeeker/
├── data/
│   ├── config.example.json          # Template configuration
│   ├── raw/                         # Historical weather data
│   ├── paper_trades.json            # Paper trading log
│   ├── live_signals.json            # Current signal cache
│   └── backtest_results.json        # Backtester output
│
├── models/
│   ├── eglc_p10.lgb                 # LightGBM P10 quantile
│   ├── eglc_p50.lgb                 # LightGBM P50 median
│   ├── eglc_p90.lgb                 # LightGBM P90 quantile
│   ├── eglc_p10_catboost.cbm        # CatBoost ensemble P10
│   ├── eglc_p50_catboost.cbm        # CatBoost ensemble P50
│   ├── eglc_p90_catboost.cbm        # CatBoost ensemble P90
│   ├── p50_isotonic_calibrator.pkl  # Isotonic regression calibrator
│   └── calibration_params.json      # Calibration shifts + MAE
│
├── src/
│   ├── alerts.py                    # Telegram + Discord alerts
│   ├── backtester.py                # Strategy backtesting
│   ├── bot_runner.py                # Discord bot launcher
│   ├── dashboard/
│   │   ├── dashboard.py             # Streamlit UI
│   │   ├── dashboard_charts.py      # Plotly chart builders
│   │   └── dashboard_utils.py       # Data loading helpers
│   └── sniper/
│       ├── sniper_engine.py         # Core trading logic
│       ├── sniper_signal.py         # Signal generator
│       ├── trainer.py               # Model training pipeline
│       └── live_trader.py           # Polymarket CLOB execution
│
├── requirements.txt
└── README.md
```

---

## Configuration Reference

### Trading Settings

| Setting | Default | Description |
|---------|---------|-------------|
| `mode` | `SIMULATION` | `SIMULATION` for paper trading |
| `initial_bankroll` | `1000.0` | Starting virtual bankroll (USD) |
| `max_stake_pct` | `5.0` | Max position size as % of bankroll |
| `edge_threshold` | `10.0` | Minimum edge (%) to trigger a signal |
| `auto_trade` | `false` | Auto-execute signals when detected |

### Alert Settings

| Setting | Default | Description |
|---------|---------|-------------|
| `alerts_enabled` | `true` | Master switch for all alerts |
| `alert_platform` | `discord` | `telegram` or `discord` |
| `alert_on_signal` | `true` | Alert when edge detected |
| `alert_on_trade` | `true` | Alert when trade placed |
| `alert_on_resolution` | `true` | Alert on win/loss |

### Alert Channels

Route different alert types to different channels:

```json
{
  "alert_channels": {
    "signals": "channel_id_1",
    "trades": "channel_id_2",
    "status": "channel_id_3"
  }
}
```

---

## Model Details

- **Target:** Daily max temperature at EGLC (Meteostat Station 03772)
- **Features:** GFS/ECMWF forecasts via Open-Meteo, pressure, humidity, wind direction (Thames easterly effect), solar radiation, sin/cos day-of-year, 1-3 day lags
- **Training:** 2018-2023, tested on 2024-2026
- **Ensemble:** 60% LightGBM + 40% CatBoost, isotonic calibration on P50
- **Distribution:** Gaussian fit from quantiles, CDF integration per bin

### Calibration

Every training run reports quantile calibration:
- `mean(y < P10)` should be close to 0.10
- `mean(y < P90)` should be close to 0.90

---

## Risk Controls

- **Half-Kelly sizing** with MAE-adjusted confidence scaling
- **Sigma filter:** High-uncertainty days (top 20% volatility) are skipped
- **Regime detection:** Chaotic regimes reduce stake to 25%
- **Max daily exposure:** Capped at configurable % of bankroll
- **Cooldown:** Minimum 60 minutes between bets on the same market
- **Slippage cap:** Orders rejected if estimated slippage > 2%

---

## Important Notes

- This build runs in **simulation mode only**. Live trading with real funds is disabled.
- The station used for resolution is EGLC (London City Airport, Station 03772). Do not substitute Heathrow or London averages.
- Lagged features always use `.shift(1)` or greater to prevent data leakage.
- Backtest logic matches live signal generation exactly.

---

## License

This project is provided for educational and research purposes.

---

## Contact

Interested in custom quantitative systems, prediction market bots, or need help adapting this project to your use case? Reach out:

| Platform | Link |
|----------|------|
| Discord | [MrRusu](https://discord.com/users/265179128200691713) |
| Telegram | [@MrRusu22](https://t.me/MrRusu22) |

Open to freelance work, collaborations, and consulting.

---

**Built with** LightGBM, CatBoost, Streamlit, Plotly, Open-Meteo API, and Polymarket CLOB API.
