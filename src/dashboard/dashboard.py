"""
EGLC HeatSeeker - Quant Terminal Dashboard v5.8
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.alerts import get_status_message, alert_bot_status
from src.bot_runner import run_bot_in_background, stop_bot, is_bot_online
from src.dashboard.dashboard_utils import (
    load_config, save_config, load_models, fetch_weather_data, engineer_features, get_feature_columns, get_predictions,
    load_paper_trades, save_paper_trades, load_probability_history, calculate_risk_metrics, fetch_current_market_prices,
    fetch_microclimate_data, get_polymarket_prices_for_date, parse_market_bin, calculate_model_prob_for_market_bin,
    half_kelly_stake, DATA_DIR
)
from src.dashboard.dashboard_charts import (
    create_microclimate_gauge, create_fan_chart, create_pnl_chart, create_win_rate_gauge,
    create_probability_bar_chart, create_model_vs_actual_chart, create_feature_importance_chart,
    create_backtest_equity_curve, create_backtest_drawdown_chart, create_backtest_monthly_pnl,
    create_backtest_trade_scatter, create_backtest_pnl_distribution, create_backtest_monthly_winrate,
    create_backtest_cumulative_trades, create_probability_history_chart
)
from src.sniper.sniper_engine import resolve_pending_trades, is_physically_possible

# Model health fallbacks (overridden by calibration_params.json at runtime)
MODEL_MAE_FALLBACK = 0.39
MODEL_P10_CAL = 10.1
MODEL_P90_CAL = 10.1

# --- Page Config ---
st.set_page_config(
    page_title="EGLC Sniper Terminal",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Loading overlay (fixed, covers full page until JS at bottom removes it) ---
st.markdown("""
<div id="eglc-loading-overlay" style="position:fixed;inset:0;z-index:99999;background:#0E1117;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:24px;">
    <div style="position:relative;width:60px;height:60px;">
        <div style="position:absolute;inset:0;border:3px solid rgba(0,212,170,0.15);border-radius:50%;"></div>
        <div style="position:absolute;inset:0;border:3px solid transparent;border-top-color:#00D4AA;border-radius:50%;animation:_spin 1s linear infinite;"></div>
        <div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#00D4AA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0z"/>
            </svg>
        </div>
    </div>
    <div style="text-align:center;">
        <div style="font-size:15px;font-weight:600;color:#E0E0E0;margin-bottom:6px;">Scanning thermal targets...</div>
        <div style="font-size:12px;color:#555D6B;animation:_pulse 2s ease-in-out infinite;">Loading models &amp; market data</div>
    </div>
</div>
<style>
    @keyframes _spin { to { transform: rotate(360deg); } }
    @keyframes _pulse { 0%,100% { opacity:0.4; } 50% { opacity:1; } }
</style>
""", unsafe_allow_html=True)

# --- Dark mode CSS ---
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0E1117; color: #E0E0E0; }

    /* Metric cards */
    [data-testid="metric-container"] { background-color: #1A1D24; border: 1px solid #2D3748; border-radius: 8px; padding: 15px; }
    [data-testid="stMetricValue"] { color: #00D4AA; font-size: 1.8rem; font-weight: 700; }
    [data-testid="stMetricLabel"] { color: #A0AEC0; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; }

    /* Headers */
    h1, h2, h3 { color: #E0E0E0 !important; font-family: 'SF Mono', 'Fira Code', monospace; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #141820; border-right: 1px solid #2D3748; }

    /* Status badges */
    .status-live { background: linear-gradient(90deg, #10B981, #059669); color: #000; padding: 4px 12px; border-radius: 20px; font-weight: 700; font-size: 0.75rem; animation: pulse 2s infinite; }
    .status-sim { background: linear-gradient(90deg, #F59E0B, #D97706); color: #000; padding: 4px 12px; border-radius: 20px; font-weight: 700; font-size: 0.75rem; }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }

    /* Card styling */
    .info-card { background-color: #1A1D24; border: 1px solid #2D3748; border-radius: 10px; padding: 20px; margin: 10px 0; }
    .profit-positive { color: #10B981 !important; }
    .profit-negative { color: #EF4444 !important; }

    /* Terminal header */
    .terminal-header { font-family: 'SF Mono', 'Fira Code', monospace; color: #00D4AA; font-size: 0.8rem; margin-bottom: 0.5rem; display: flex; justify-content: space-between; align-items: center; }

    /* Expandable sections */
    .stExpander { background-color: #1A1D24; border: 1px solid #2D3748; border-radius: 8px; }

    /* Tab container */
    .stTabs [data-baseweb="tab-list"] { gap: 0; background-color: transparent; border-radius: 0; padding: 0; border-bottom: 2px solid rgba(55, 65, 81, 0.3); display: flex; justify-content: center; }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }
    .stTabs [data-baseweb="tab"] { height: 56px; padding: 0 32px; background-color: transparent; border: none; border-radius: 0; font-size: 15px; font-weight: 600; letter-spacing: 0.5px; color: rgba(160, 174, 192, 0.7); transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1); position: relative; text-transform: uppercase; }
    .stTabs [data-baseweb="tab"]::after { content: ''; position: absolute; bottom: -2px; left: 0; width: 100%; height: 3px; background: linear-gradient(90deg, #00D4AA, #06B6D4); border-radius: 2px; transform: scaleX(0); transition: transform 0.4s cubic-bezier(0.4, 0, 0.2, 1); }
    .stTabs [data-baseweb="tab"]:hover { color: #E0E0E0; }
    .stTabs [data-baseweb="tab"]:hover::after { transform: scaleX(1); opacity: 0.4; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #00D4AA; font-weight: 700; }
    .stTabs [data-baseweb="tab"][aria-selected="true"]::after { transform: scaleX(1); background: linear-gradient(90deg, #00D4AA, #06B6D4); box-shadow: 0 2px 8px rgba(0, 212, 170, 0.4); }

    /* Position cards */
    .position-card { background: linear-gradient(135deg, rgba(20, 24, 32, 0.9), rgba(26, 29, 36, 0.8)); border: 1px solid rgba(0, 212, 170, 0.2); border-radius: 12px; padding: 20px; margin-bottom: 16px; transition: all 0.3s ease; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2); }
    .position-card:hover { border-color: rgba(0, 212, 170, 0.5); box-shadow: 0 8px 24px rgba(0, 212, 170, 0.15); transform: translateY(-2px); }
    .pos-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; border-bottom: 1px solid rgba(45, 55, 72, 0.5); padding-bottom: 12px; }
    .pos-bin { font-size: 18px; font-weight: 700; color: #00D4AA; }
    .pos-date { font-size: 13px; color: #6B7280; }
    .pos-time-badge { background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3); border-radius: 6px; padding: 6px 12px; font-size: 12px; font-weight: 600; color: #00D4AA; }
    .pos-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
    .pos-item { background: rgba(30, 35, 45, 0.6); border-radius: 8px; padding: 12px; text-align: center; }
    .pos-label { font-size: 11px; color: #6B7280; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; }
    .pos-value { font-size: 14px; font-weight: 600; color: #E0E0E0; }
    .pos-value-profit { color: #10B981; }
    .pos-value-loss { color: #EF4444; }

    /* Bin card popover buttons (class + overlay added via JS) */
    .bin-card-btn {
        background: linear-gradient(135deg, rgba(20, 24, 32, 0.95), rgba(26, 29, 36, 0.85)) !important;
        border: 1px solid rgba(45, 55, 72, 0.6) !important;
        border-left: 3px solid rgba(0, 212, 170, 0.4) !important;
        border-radius: 10px !important;
        padding: 0 !important;
        min-height: 110px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25) !important;
        text-align: left !important;
        width: 100% !important;
        position: relative !important;
        overflow: hidden !important;
    }
    .bin-card-btn:hover {
        border-color: rgba(0, 212, 170, 0.45) !important;
        border-left-color: rgba(0, 212, 170, 0.8) !important;
        box-shadow: 0 6px 20px rgba(0, 212, 170, 0.12) !important;
        transform: translateY(-2px) !important;
    }
    .bin-card-btn * { visibility: hidden !important; }
    .bin-card-btn svg { display: none !important; }
    .bin-card-btn .bin-card-overlay, .bin-card-btn .bin-card-overlay * { visibility: visible !important; }

    /* Position card popover buttons */
    .pos-card-btn {
        background: linear-gradient(135deg, rgba(20, 24, 32, 0.9), rgba(26, 29, 36, 0.8)) !important;
        border: 1px solid rgba(0, 212, 170, 0.2) !important;
        border-radius: 12px !important;
        padding: 0 !important;
        min-height: 190px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2) !important;
        text-align: left !important;
        width: 100% !important;
        position: relative !important;
        overflow: hidden !important;
        margin-bottom: 16px !important;
    }
    .pos-card-btn:hover {
        border-color: rgba(0, 212, 170, 0.4) !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3) !important;
        transform: translateY(-2px) !important;
    }
    .pos-card-btn * { visibility: hidden !important; }
    .pos-card-btn svg { display: none !important; }
    .pos-card-btn .pos-card-overlay, .pos-card-btn .pos-card-overlay * { visibility: visible !important; }
    .pos-card-btn * { visibility: hidden !important; }
    .pos-card-btn svg { display: none !important; }
    .pos-card-btn .pos-card-overlay, .pos-card-btn .pos-card-overlay * { visibility: visible !important; }

    /* Trading History Cards (pure HTML) */
    .th-card {
        background: linear-gradient(135deg, rgba(26, 29, 36, 0.95), rgba(30, 35, 45, 0.95));
        border: 1px solid rgba(45, 55, 72, 0.6);
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .th-card:hover {
        border-color: rgba(0, 212, 170, 0.3);
    }
    .th-card.win { border-left: 3px solid #10B981; }
    .th-card.loss { border-left: 3px solid #EF4444; }
    .th-card.pending { border-left: 3px solid #F59E0B; }
    .th-left { display: flex; align-items: center; gap: 14px; }
    .th-bin { font-size: 15px; font-weight: 700; color: #E0E0E0; min-width: 55px; }
    .th-meta { display: flex; flex-direction: column; gap: 2px; }
    .th-date { font-size: 12px; color: #6B7280; }
    .th-detail { font-size: 11px; color: #4A5568; }
    .th-right { display: flex; align-items: center; gap: 16px; text-align: right; }
    .th-pnl { font-size: 14px; font-weight: 700; min-width: 70px; }
    .th-pnl.pos { color: #10B981; }
    .th-pnl.neg { color: #EF4444; }
    .th-pnl.zero { color: #F59E0B; }
    .th-badge {
        font-size: 10px; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.6px; padding: 4px 10px; border-radius: 5px;
        min-width: 58px; text-align: center;
    }
    .th-badge.win { background: rgba(16,185,129,0.15); color: #10B981; border: 1px solid rgba(16,185,129,0.3); }
    .th-badge.loss { background: rgba(239,68,68,0.15); color: #EF4444; border: 1px solid rgba(239,68,68,0.3); }
    .th-badge.pending { background: rgba(245,158,11,0.15); color: #F59E0B; border: 1px solid rgba(245,158,11,0.3); }
    .th-count { color: #6B7280; font-size: 0.8rem; text-align: center; padding: 8px 0; }
    .th-count span { color: #00D4AA; font-weight: 700; }
    
    /* Styled selectbox/dropdown */
    [data-baseweb="select"] {
        background: rgba(30, 35, 45, 0.8) !important;
        border-radius: 8px !important;
    }
    
    [data-baseweb="select"] > div {
        background: rgba(30, 35, 45, 0.8) !important;
        border: 1px solid rgba(45, 55, 72, 0.8) !important;
        border-radius: 8px !important;
        color: #E0E0E0 !important;
        font-size: 0.85rem !important;
        padding: 8px 12px !important;
    }
    
    [data-baseweb="select"] > div:hover {
        border-color: rgba(0, 212, 170, 0.4) !important;
        background: rgba(0, 212, 170, 0.05) !important;
    }
    
    [role="option"] {
        background: transparent !important;
        color: #A0AEC0 !important;
        padding: 10px 16px !important;
        font-size: 0.85rem !important;
        transition: all 0.2s ease !important;
    }
    
    [role="option"]:hover {
        background: rgba(0, 212, 170, 0.1) !important;
        color: #00D4AA !important;
    }
</style>
""", unsafe_allow_html=True)


# --- Main Dashboard ---
def main():
    # Initialize session state for auto-refresh
    if "last_refresh" not in st.session_state:
        st.session_state.last_refresh = datetime.now()
    if "refresh_interval" not in st.session_state:
        st.session_state.refresh_interval = 5  # minutes

    # Load config and data
    config = load_config()
    models, calibration = load_models()
    weather_df = fetch_weather_data()
    featured_df = engineer_features(weather_df)
    featured_df = featured_df.dropna(subset=get_feature_columns())
    predictions = get_predictions(models, calibration, featured_df)
    paper_data = load_paper_trades()
    prob_history = load_probability_history()

    # Resolve any pending trades from past dates using actual weather data
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    has_resolvable = any(
        t.get("status") == "PENDING" and t.get("target_date", "") < today_str
        for t in paper_data.get("trades", [])
    )
    if has_resolvable:
        resolve_pending_trades(paper_data, weather_df)
        save_paper_trades(paper_data)
        load_paper_trades.clear()  # Bust cache since we just wrote new data

    # Calculate stats
    trades = paper_data["trades"]
    wins = sum(1 for t in trades if t.get("status") == "WIN")
    losses = sum(1 for t in trades if t.get("status") == "LOSS")
    pending = sum(1 for t in trades if t.get("status") == "PENDING")
    win_rate = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0
    total_pnl = paper_data["bankroll"] - config["initial_bankroll"]
    realized_pnl = sum(t.get("pnl", 0) for t in trades if t.get("pnl") is not None)
    active_exposure = sum(t.get("amount", 0) for t in trades if t.get("status") == "PENDING")

    # Calculate risk metrics
    risk_metrics = calculate_risk_metrics(paper_data, config["initial_bankroll"])

    # Fetch current market prices for active positions (unrealized P&L)
    trades_with_prices = fetch_current_market_prices(trades)
    total_unrealized_pnl = sum(t.get("unrealized_pnl", 0) for t in trades_with_prices if t.get("status") == "PENDING")

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("## Control Panel")

        # Mode Toggle
        st.markdown("### Trading Mode")
        mode = st.radio(
            "Select mode:",
            ["SIMULATION", "LIVE"],
            index=0 if config["mode"] == "SIMULATION" else 1,
            horizontal=True,
            help="LIVE mode requires API keys and real funds"
        )
        if mode != config["mode"]:
            if mode == "LIVE":
                st.error("LIVE mode is disabled in this build.")
            else:
                config["mode"] = mode
                save_config(config)

        st.divider()

        # Risk Settings
        st.markdown("### Risk Settings")
        edge_threshold = st.slider(
            "Edge Threshold (%)",
            min_value=5.0, max_value=30.0,
            value=config["edge_threshold"],
            step=1.0,
            help="Minimum edge required to signal a trade"
        )
        if edge_threshold != config["edge_threshold"]:
            config["edge_threshold"] = edge_threshold
            save_config(config)

        max_stake = st.slider(
            "Max Stake (% of bankroll)",
            min_value=1.0, max_value=10.0,
            value=config["max_stake_pct"],
            step=0.5,
            help="Maximum stake per trade"
        )
        if max_stake != config["max_stake_pct"]:
            config["max_stake_pct"] = max_stake
            save_config(config)

        auto_trade = st.toggle(
            "Auto-Trade Signals",
            value=config["auto_trade"],
            help="Automatically execute trades when edge threshold is met"
        )
        if auto_trade != config["auto_trade"]:
            config["auto_trade"] = auto_trade
            save_config(config)

        st.divider()

        # Model Health
        st.markdown("### Model Health")

        # Ensemble badge
        has_catboost = models.get("catboost_p50") is not None
        has_isotonic = models.get("iso_p50") is not None
        if has_catboost:
            st.success("ENSEMBLE ACTIVE (LGBM+CAT)", icon=None)
        else:
            st.warning("LGBM ONLY (CatBoost not loaded)")

        model_mae = calibration.get("ensemble_mae", MODEL_MAE_FALLBACK)
        col1, col2 = st.columns(2)
        col1.metric("MAE", f"{model_mae:.2f}°C")
        col2.metric("P10 Cal", f"{MODEL_P10_CAL}%")

        col3, col4 = st.columns(2)
        col3.metric("P90 Cal", f"{MODEL_P90_CAL}%")
        col4.metric("Isotonic", "ON" if has_isotonic else "OFF")

        # Feature health: Pressure Velocity & Solar Radiation
        if predictions:
            latest = predictions[0]
            latest_date = latest["date"]
            if latest_date in featured_df.index:
                row = featured_df.loc[latest_date]
                pv = row.get("pressure_velocity")
                sr = row.get("shortwave_radiation_sum")
                col5, col6 = st.columns(2)
                col5.metric("Pres. Velocity", f"{pv:+.1f} hPa" if pd.notna(pv) else "N/A")
                col6.metric("Solar Rad", f"{sr:.1f} MJ" if pd.notna(sr) else "N/A")

        st.divider()

        # Auto-refresh
        st.markdown("### Auto-Refresh")
        auto_refresh = st.toggle(
            "Enable auto-refresh",
            value=True,
            help="Automatically refresh Polymarket prices"
        )
        if auto_refresh:
            refresh_interval = st.selectbox(
                "Refresh interval",
                options=[1, 2, 5, 10],
                index=2,
                format_func=lambda x: f"{x} min"
            )
            st.session_state.refresh_interval = refresh_interval
            st.session_state.auto_refresh_enabled = True

            # Auto-refresh using Streamlit's native rerun (no meta tag injection)
            elapsed = (datetime.now() - st.session_state.last_refresh).total_seconds()
            if elapsed >= refresh_interval * 60:
                st.session_state.last_refresh = datetime.now()
                fetch_current_market_prices.clear()
                load_paper_trades.clear()
                load_probability_history.clear()
                st.rerun()
        else:
            st.session_state.auto_refresh_enabled = False

        st.divider()

        # Actions
        st.markdown("### Actions")
        if st.button("Refresh Now", width='stretch'):
            fetch_current_market_prices.clear()
            load_paper_trades.clear()
            load_probability_history.clear()
            calculate_risk_metrics.clear()
            st.session_state.last_refresh = datetime.now()
            st.rerun()

        if st.button("Reset Bankroll", width='stretch'):
            paper_data = {
                "bankroll": config["initial_bankroll"],
                "trades": [],
                "history": [{"date": datetime.now().isoformat(), "balance": config["initial_bankroll"]}]
            }
            save_paper_trades(paper_data)
            st.rerun()

        st.divider()

        # API Settings (Expandable)
        with st.expander("API Settings", expanded=False):
            st.markdown("##### Notifications & Alerts")
            
            # Platform selector
            _platform_options = ["Telegram", "Discord"]
            _current_platform = config.get("alert_platform", "telegram")
            _platform_index = 1 if _current_platform == "discord" else 0
            platform = st.radio(
                "Choose notification platform:",
                _platform_options,
                index=_platform_index,
                horizontal=True,
                help="Where to receive signals, trades, and status updates"
            )
            
            platform_key = "telegram" if platform == "Telegram" else "discord"
            if config.get("alert_platform") != platform_key:
                config["alert_platform"] = platform_key
                save_config(config)
            
            # Alerts enabled toggle
            alerts_enabled = st.toggle(
                "Enable Notifications",
                value=config.get("alerts_enabled", False),
                help="Send real-time alerts for signals, trades, and bot status"
            )
            if alerts_enabled != config.get("alerts_enabled", False):
                config["alerts_enabled"] = alerts_enabled
                save_config(config)
            
            if alerts_enabled:
                # Alert type toggles
                col_t1, col_t2 = st.columns(2)
                with col_t1:
                    alert_signal = st.toggle(
                        "Alert on Signal",
                        value=config.get("alert_on_signal", True)
                    )
                    if alert_signal != config.get("alert_on_signal", True):
                        config["alert_on_signal"] = alert_signal
                        save_config(config)
                
                with col_t2:
                    alert_trade = st.toggle(
                        "Alert on Trade",
                        value=config.get("alert_on_trade", True)
                    )
                    if alert_trade != config.get("alert_on_trade", True):
                        config["alert_on_trade"] = alert_trade
                        save_config(config)
                
                alert_resolution = st.toggle(
                    "Alert on Resolution",
                    value=config.get("alert_on_resolution", True)
                )
                if alert_resolution != config.get("alert_on_resolution", True):
                    config["alert_on_resolution"] = alert_resolution
                    save_config(config)
                
                st.divider()
                
                if platform == "Telegram":
                    st.markdown("**Telegram Configuration**")
                    
                    bot_token = st.text_input(
                        "Bot Token",
                        value=config.get("telegram_bot_token", ""),
                        type="password",
                        help="Get from @BotFather on Telegram"
                    )
                    if bot_token != config.get("telegram_bot_token", ""):
                        config["telegram_bot_token"] = bot_token
                        save_config(config)
                    
                    # Default chat ID
                    default_chat = st.text_input(
                        "Default Chat ID",
                        value=config.get("telegram_chat_id", ""),
                        help="Get from @userinfobot on Telegram (for personal chats) or right-click on group → view group info"
                    )
                    if default_chat != config.get("telegram_chat_id", ""):
                        config["telegram_chat_id"] = default_chat
                        save_config(config)
                    
                    # Per-type chat IDs
                    with st.expander("Custom channels per alert type", expanded=False):
                        alert_channels = config.get("alert_channels", {})
                        
                        sig_chat = st.text_input(
                            "Signals channel ID",
                            value=alert_channels.get("signals", ""),
                            help="Leave empty to use default chat"
                        )
                        alert_channels["signals"] = sig_chat
                        
                        trade_chat = st.text_input(
                            "Trades channel ID",
                            value=alert_channels.get("trades", ""),
                            help="Leave empty to use default chat"
                        )
                        alert_channels["trades"] = trade_chat
                        
                        status_chat = st.text_input(
                            "Status Channel ID",
                            value=alert_channels.get("status", ""),
                            help="Leave empty to use default chat"
                        )
                        alert_channels["status"] = status_chat

                        markets_chat = st.text_input(
                            "Markets Channel ID",
                            value=alert_channels.get("markets", ""),
                            help="Leave empty to use default chat"
                        )
                        alert_channels["markets"] = markets_chat

                        config["alert_channels"] = alert_channels
                        save_config(config)

                    if st.button("Test Telegram", key="test_tg", width='stretch'):
                        try:
                            from src.alerts import test_telegram_connection
                            success, msg = test_telegram_connection()
                            if success:
                                st.success(f"✓ Connected: {msg}")
                            else:
                                st.error(f"✗ {msg}")
                        except Exception as e:
                            st.error(f"Error: {e}")
                
                else:  # Discord
                    st.markdown("**Discord Configuration**")
                    
                    # Method selector
                    use_bot = st.checkbox(
                        "Use Bot Token (recommended)",
                        value=config.get("discord_use_bot_token", False),
                        help="Bot token method is recommended for production. Webhook is simpler but limited to one channel."
                    )
                    if use_bot != config.get("discord_use_bot_token", False):
                        config["discord_use_bot_token"] = use_bot
                        save_config(config)
                    
                    if use_bot:
                        # Bot token method
                        st.info("🤖 **Bot Token Mode** - Professional setup with higher rate limits", icon="ℹ️")
                        
                        bot_token = st.text_input(
                            "Bot Token",
                            value=config.get("discord_bot_token", ""),
                            type="password",
                            help="Get from Discord Developer Portal: Applications → Your App → Bot → TOKEN (Copy button)"
                        )
                        if bot_token != config.get("discord_bot_token", ""):
                            config["discord_bot_token"] = bot_token
                            save_config(config)
                        
                        bot_channel = st.text_input(
                            "Default Channel ID",
                            value=config.get("discord_channel_id", ""),
                            help="Right-click channel in Discord → Copy Channel ID. Enable Developer Mode first."
                        )
                        if bot_channel != config.get("discord_channel_id", ""):
                            config["discord_channel_id"] = bot_channel
                            save_config(config)

                        guild_id = st.text_input(
                            "Guild ID (Server ID)",
                            value=config.get("discord_guild_id", ""),
                            help="Right-click your server icon in Discord → Copy Server ID. Enable Developer Mode first."
                        )
                        if guild_id != config.get("discord_guild_id", ""):
                            config["discord_guild_id"] = guild_id
                            save_config(config)
                    
                    else:
                        # Webhook method
                        st.info("🪝 **Webhook Mode** - Simple setup, one webhook per channel", icon="ℹ️")
                        
                        webhook_url = st.text_input(
                            "Webhook URL",
                            value=config.get("discord_webhook_url", ""),
                            type="password",
                            help="Right-click channel → Edit Channel → Integrations → Webhooks → New Webhook → Copy URL"
                        )
                        if webhook_url != config.get("discord_webhook_url", ""):
                            config["discord_webhook_url"] = webhook_url
                            save_config(config)
                    
                    # Per-type channels (for both methods)
                    with st.expander("Custom channels per alert type", expanded=False):
                        alert_channels = config.get("alert_channels", {})
                        use_bot_token = config.get("discord_use_bot_token", False)
                        
                        if use_bot_token:
                            # Bot token mode - show channel IDs
                            sig_channel = st.text_input(
                                "Signals Channel ID",
                                value=alert_channels.get("signals", ""),
                                help="Leave empty to use default channel"
                            )
                            alert_channels["signals"] = sig_channel

                            trade_channel = st.text_input(
                                "Trades Channel ID",
                                value=alert_channels.get("trades", ""),
                                help="Leave empty to use default channel"
                            )
                            alert_channels["trades"] = trade_channel

                            status_channel = st.text_input(
                                "Status Channel ID",
                                value=alert_channels.get("status", ""),
                                help="Leave empty to use default channel"
                            )
                            alert_channels["status"] = status_channel

                            markets_channel = st.text_input(
                                "Markets Channel ID",
                                value=alert_channels.get("markets", ""),
                                help="Channel for market open/resolve alerts. Leave empty to use default."
                            )
                            alert_channels["markets"] = markets_channel
                        else:
                            # Webhook mode - show URLs
                            sig_webhook = st.text_input(
                                "Signals Webhook URL",
                                value=alert_channels.get("signals", ""),
                                type="password",
                                help="Leave empty to use default webhook"
                            )
                            alert_channels["signals"] = sig_webhook
                            
                            trade_webhook = st.text_input(
                                "Trades Webhook URL",
                                value=alert_channels.get("trades", ""),
                                type="password",
                                help="Leave empty to use default webhook"
                            )
                            alert_channels["trades"] = trade_webhook
                            
                            status_webhook = st.text_input(
                                "Status Webhook URL",
                                value=alert_channels.get("status", ""),
                                type="password",
                                help="Leave empty to use default webhook"
                            )
                            alert_channels["status"] = status_webhook

                            markets_webhook = st.text_input(
                                "Markets Webhook URL",
                                value=alert_channels.get("markets", ""),
                                type="password",
                                help="Leave empty to use default webhook"
                            )
                            alert_channels["markets"] = markets_webhook

                        config["alert_channels"] = alert_channels
                        save_config(config)
                    
                    if st.button("Test Discord", key="test_discord", width='stretch'):
                        try:
                            from src.alerts import test_discord_connection
                            success, msg = test_discord_connection()
                            if success:
                                st.success(f"✓ {msg}")
                            else:
                                st.error(f"✗ {msg}")
                        except Exception as e:
                            st.error(f"Error: {e}")
                    
                    # Discord Bot toggle & status
                    st.markdown("---")
                    st.markdown("**Discord Bot**")

                    bot_enabled = st.checkbox(
                        "Run Discord Bot",
                        value=config.get("discord_bot_enabled", False),
                        help="Run the Discord bot alongside the dashboard (shows online in Discord, responds to /balance)"
                    )
                    if bot_enabled != config.get("discord_bot_enabled", False):
                        config["discord_bot_enabled"] = bot_enabled
                        save_config(config)

                    bot_online = is_bot_online()

                    if bot_enabled:
                        if bot_online:
                            st.success("🟢 Bot Online")
                            if st.button("Restart Bot", key="restart_bot"):
                                stop_bot()
                                import time
                                time.sleep(1)
                                run_bot_in_background()
                                st.info("🔄 Bot restarting... commands will re-sync in a few seconds")
                                st.rerun()
                        else:
                            # Auto-start
                            started = run_bot_in_background()
                            if started:
                                st.info("🔄 Bot starting...")
                            else:
                                st.warning("⚠️ Could not start bot — check token & guild ID")
                    else:
                        if bot_online:
                            stop_bot()
                            st.info("🔴 Bot stopped")
                        else:
                            st.caption("🔴 Bot disabled")

                    alert_on_refresh = st.checkbox(
                        "Alert on dashboard refresh",
                        value=config.get("alert_on_refresh", True),
                        help="Send a status message to #status channel every time the dashboard refreshes"
                    )
                    if alert_on_refresh != config.get("alert_on_refresh", False):
                        config["alert_on_refresh"] = alert_on_refresh
                        save_config(config)
            
            st.divider()
            
            st.markdown("##### Polymarket API")
            st.caption("Required for LIVE trading only")

            pm_private_key = st.text_input(
                "Wallet Private Key",
                value=config.get("polymarket_private_key", ""),
                type="password",
                help="Ethereum private key for signing orders (from your Polymarket wallet)"
            )
            if pm_private_key != config.get("polymarket_private_key", ""):
                config["polymarket_private_key"] = pm_private_key
                save_config(config)

            pm_key = st.text_input(
                "API Key",
                value=config.get("polymarket_api_key", ""),
                type="password",
                help="Get from Polymarket CLOB API settings"
            )
            if pm_key != config.get("polymarket_api_key", ""):
                config["polymarket_api_key"] = pm_key
                save_config(config)

            pm_secret = st.text_input(
                "API Secret",
                value=config.get("polymarket_api_secret", ""),
                type="password"
            )
            if pm_secret != config.get("polymarket_api_secret", ""):
                config["polymarket_api_secret"] = pm_secret
                save_config(config)

            pm_pass = st.text_input(
                "Passphrase",
                value=config.get("polymarket_passphrase", ""),
                type="password"
            )
            if pm_pass != config.get("polymarket_passphrase", ""):
                config["polymarket_passphrase"] = pm_pass
                save_config(config)

            pm_sig_type = st.selectbox(
                "Signature Type",
                options=[0, 1],
                index=1 if config.get("polymarket_signature_type", 0) == 1 else 0,
                format_func=lambda x: "0 — EOA (Regular Wallet)" if x == 0 else "1 — Polymarket Proxy Wallet",
                help="Use 1 (Proxy) if you trade through Polymarket's browser wallet. Use 0 (EOA) for a direct wallet."
            )
            if pm_sig_type != config.get("polymarket_signature_type", 0):
                config["polymarket_signature_type"] = pm_sig_type
                save_config(config)

            pm_funder = st.text_input(
                "Funder Address (Proxy Wallet)",
                value=config.get("polymarket_funder", ""),
                help="Your Polymarket proxy wallet address (holds USDC). Required for sig_type=1. Leave empty for EOA."
            )
            if pm_funder != config.get("polymarket_funder", ""):
                config["polymarket_funder"] = pm_funder
                save_config(config)

            if st.button("Test Polymarket", key="test_pm"):
                try:
                    from src.sniper.live_trader import test_connection
                    success, msg = test_connection()
                    if success:
                        st.success(msg)
                    else:
                        st.error(msg)
                except Exception as e:
                    st.error(f"Error: {e}")

        st.divider()
        st.caption(f"Last update: {datetime.now().strftime('%H:%M:%S')}")

    # Header with status
    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.markdown(
            f'<div class="terminal-header">'
            f'EGLC HEATSEEKER v5.8 | {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}'
            f'</div>',
            unsafe_allow_html=True
        )
        st.title("HeatSeeker")

    with header_col2:
        # Mode badge
        if config["mode"] == "LIVE":
            mode_badge = '<span class="status-live">LIVE TRADING</span>'
        else:
            mode_badge = '<span class="status-sim">SIMULATION</span>'

        # Last scan time from live_signals.json
        last_scan_text = ""
        try:
            signals_path = os.path.join(DATA_DIR, "live_signals.json")
            if os.path.exists(signals_path):
                with open(signals_path, "r") as f:
                    sig_data = json.load(f)
                scan_ts = datetime.fromisoformat(sig_data["timestamp"]).replace(tzinfo=timezone.utc)
                delta = datetime.now(timezone.utc) - scan_ts
                total_mins = int(delta.total_seconds() / 60)
                if total_mins < 1:
                    ago = "just now"
                elif total_mins < 60:
                    ago = f"{total_mins}m ago"
                elif total_mins < 1440:
                    ago = f"{total_mins // 60}h {total_mins % 60}m ago"
                else:
                    ago = f"{total_mins // 1440}d ago"
                last_scan_text = (
                    f'<span style="color: #6B7280; font-size: 0.7rem; margin-left: 10px; '
                    f'border: 1px solid #2D3748; border-radius: 12px; padding: 3px 10px;">'
                    f'Last scan: {ago}</span>'
                )
        except Exception:
            pass

        st.markdown(
            f'<div style="text-align: right; padding-top: 20px;">'
            f'{mode_badge}{last_scan_text}</div>',
            unsafe_allow_html=True
        )

    # Top metrics row with refresh countdown
    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)

    # Color helper for P&L
    def pnl_color(value):
        return "#10B981" if value >= 0 else "#EF4444"

    with m1:
        st.metric(
            "BALANCE",
            f"${paper_data['bankroll']:,.2f}",
            delta=f"${total_pnl:+,.2f}" if total_pnl != 0 else None,
            delta_color="normal" if total_pnl >= 0 else "inverse"
        )

    with m2:
        # Realized P&L with color
        st.markdown(f"""
        <div style="padding: 0;">
            <p style="color: #A0AEC0; font-size: 0.85rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">REALIZED P&L</p>
            <p style="color: {pnl_color(realized_pnl)}; font-size: 1.8rem; font-weight: 700; margin: 0;">${realized_pnl:+,.2f}</p>
            <p style="color: #A0AEC0; font-size: 0.8rem; margin: 0;">{wins}W / {losses}L</p>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        # Unrealized P&L with color
        st.markdown(f"""
        <div style="padding: 0;">
            <p style="color: #A0AEC0; font-size: 0.85rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">UNREALIZED</p>
            <p style="color: {pnl_color(total_unrealized_pnl)}; font-size: 1.8rem; font-weight: 700; margin: 0;">${total_unrealized_pnl:+,.2f}</p>
            <p style="color: #A0AEC0; font-size: 0.8rem; margin: 0;">{pending} position(s)</p>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        st.metric(
            "EXPOSURE",
            f"${active_exposure:.0f}",
            delta=f"{(active_exposure/paper_data['bankroll']*100):.1f}% of bankroll" if paper_data['bankroll'] > 0 else None
        )

    with m5:
        st.metric(
            "WIN RATE",
            f"{win_rate:.1f}%",
            delta="Above 50%" if win_rate > 50 else "Below 50%" if win_rate > 0 else None,
            delta_color="normal" if win_rate >= 50 else "inverse"
        )

    with m6:
        current_temp = predictions[0]["forecast"] if predictions else 0
        st.metric(
            "FORECAST",
            f"{current_temp:.1f}C",
            delta=f"P50: {predictions[0]['p50']:.1f}C" if predictions else None
        )

    with m7:
        # Live countdown with JavaScript
        if st.session_state.get("auto_refresh_enabled", False):
            interval_mins = st.session_state.get("refresh_interval", 5)
            interval_secs = interval_mins * 60

            # Calculate how many seconds are actually left until next refresh
            elapsed_secs = (datetime.now() - st.session_state.last_refresh).total_seconds()
            remaining_secs = max(0, int(interval_secs - elapsed_secs))

            countdown_html = f"""
            <html>
            <head>
                <style>
                    body {{
                        margin: 0;
                        padding: 0;
                        background: transparent;
                        font-family: 'Source Sans Pro', sans-serif;
                    }}
                    .label {{
                        color: #A0AEC0;
                        font-size: 0.85rem;
                        margin: 0;
                        text-transform: uppercase;
                        letter-spacing: 1px;
                    }}
                    .countdown {{
                        color: #00D4AA;
                        font-size: 1.8rem;
                        font-weight: 700;
                        margin: 0;
                    }}
                    .sublabel {{
                        color: #A0AEC0;
                        font-size: 0.8rem;
                        margin: 0;
                    }}
                </style>
            </head>
            <body>
                <p class="label">NEXT REFRESH</p>
                <p class="countdown" id="countdown">{remaining_secs // 60}m {remaining_secs % 60:02d}s</p>
                <p class="sublabel">auto-refresh on</p>
                <script>
                    var remaining = {remaining_secs};

                    function updateCountdown() {{
                        var mins = Math.floor(remaining / 60);
                        var secs = remaining % 60;
                        document.getElementById('countdown').textContent = mins + 'm ' + (secs < 10 ? '0' : '') + secs + 's';
                        remaining--;
                        if (remaining < 0) {{
                            // Reload the page to trigger Streamlit rerun
                            window.parent.location.reload();
                        }}
                    }}

                    updateCountdown();
                    setInterval(updateCountdown, 1000);
                </script>
            </body>
            </html>
            """
            components.html(countdown_html, height=85)
        else:
            st.markdown("""
            <div style="padding: 0;">
                <p style="color: #A0AEC0; font-size: 0.85rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">AUTO-REFRESH</p>
                <p style="color: #F59E0B; font-size: 1.8rem; font-weight: 700; margin: 0;">OFF</p>
                <p style="color: #A0AEC0; font-size: 0.8rem; margin: 0;">manual only</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Create tabs for better organization
    tab_analytics, tab_trading, tab_microclimate, tab_backtester = st.tabs(["Analytics", "Trading", "Micro-Climate", "Backtester"])

    # ============================================
    # TAB 1: ANALYTICS
    # ============================================
    with tab_analytics:
        # 7-Day Forecast and Probability Distribution
        forecast_col1, forecast_col2 = st.columns([1.5, 1])
        
        with forecast_col1:
            st.subheader("7-Day Uncertainty Forecast")
            fan_chart = create_fan_chart(predictions)
            if fan_chart:
                st.plotly_chart(fan_chart, width='stretch', config={'displayModeBar': False})
            else:
                st.info("No forecast data available")
        
        with forecast_col2:
            st.subheader("Probability Distribution")
            prob_col1, prob_col2 = st.columns(2)
            with prob_col1:
                st.caption("Today")
                prob_chart_today = create_probability_bar_chart(predictions, day_index=0)
                if prob_chart_today:
                    st.plotly_chart(prob_chart_today, width='stretch', config={'displayModeBar': False})
            with prob_col2:
                st.caption("Tomorrow")
                prob_chart_tomorrow = create_probability_bar_chart(predictions, day_index=1)
                if prob_chart_tomorrow:
                    st.plotly_chart(prob_chart_tomorrow, width='stretch', config={'displayModeBar': False})
        
        st.divider()
        
        # P&L and Model Accuracy Charts
        pnl_col, accuracy_col = st.columns(2)
        
        with pnl_col:
            st.subheader("Cumulative P&L")
            pnl_chart = create_pnl_chart(paper_data, config["initial_bankroll"])
            if pnl_chart:
                st.plotly_chart(pnl_chart, width='stretch', config={'displayModeBar': False})
            else:
                st.info("P&L chart will appear after trades are logged.")
        
        with accuracy_col:
            st.subheader("Model Accuracy")
            model_actual_chart = create_model_vs_actual_chart(paper_data)
            if model_actual_chart:
                st.plotly_chart(model_actual_chart, width='stretch', config={'displayModeBar': False})
            else:
                st.info("Model accuracy chart will appear after trades resolve.")
        
        st.divider()
        
        # Feature Importance
        st.subheader("Feature Importance")
        feature_chart = create_feature_importance_chart(models, featured_df)
        if feature_chart:
            st.plotly_chart(feature_chart, width='stretch', config={'displayModeBar': False})
        else:
            st.info("Feature importance chart unavailable.")

    # ============================================
    # TAB 2: TRADING
    # ============================================
    with tab_trading:
        # Engine log viewer
        _log_path = os.path.join(DATA_DIR, "last_engine_run.log")
        if os.path.exists(_log_path):
            with st.expander("Last Engine Run Log", expanded=False, icon="📋"):
                try:
                    _mtime = os.path.getmtime(_log_path)
                    _log_time = datetime.fromtimestamp(_mtime).strftime("%Y-%m-%d %H:%M:%S")
                    st.caption(f"Last run: {_log_time}")
                    with open(_log_path, "r", encoding="utf-8") as _f:
                        _log_text = _f.read()
                    if _log_text.strip():
                        st.code(_log_text, language=None)
                    else:
                        st.info("Log file is empty")
                except Exception as _e:
                    st.error(f"Could not read log: {_e}")

        # Daily outcome streak (betting-site style circles)
        resolved = [t for t in trades if t.get("status") in ("WIN", "LOSS")]
        if resolved:
            # Group by target_date: sum PnL and count wins/losses
            from collections import OrderedDict
            day_pnl = OrderedDict()
            day_wins = {}
            day_losses = {}
            for t in sorted(resolved, key=lambda x: x.get("target_date", "")):
                d = t.get("target_date", "")[:10]
                day_pnl[d] = day_pnl.get(d, 0) + (t.get("pnl") or 0)
                if t.get("status") == "WIN":
                    day_wins[d] = day_wins.get(d, 0) + 1
                else:
                    day_losses[d] = day_losses.get(d, 0) + 1

            # Build circles HTML — last 15 days max, most recent on the right
            days = list(day_pnl.items())[-15:]
            circles_html = ""
            for date_str, pnl in days:
                color = "#10B981" if pnl >= 0 else "#EF4444"
                sign = "+" if pnl >= 0 else ""
                short_date = date_str[5:]  # MM-DD
                w = day_wins.get(date_str, 0)
                l = day_losses.get(date_str, 0)
                label = "Profit" if pnl >= 0 else "Loss"
                circles_html += (
                    f'<div class="streak-dot" style="display:inline-flex;flex-direction:column;'
                    f'align-items:center;margin:0 4px;position:relative;cursor:pointer">'
                    f'<div style="width:14px;height:14px;border-radius:50%;background:{color};'
                    f'box-shadow:0 0 6px {color}40"></div>'
                    f'<span style="font-size:0.55rem;color:#6B7280;margin-top:2px">{short_date}</span>'
                    f'<div class="streak-tooltip" style="display:none;position:absolute;bottom:calc(100% + 8px);'
                    f'left:50%;transform:translateX(-50%);background:#1A1D24;border:1px solid #2D3748;'
                    f'border-radius:6px;padding:8px 10px;white-space:nowrap;z-index:999;'
                    f'box-shadow:0 4px 12px rgba(0,0,0,0.5);pointer-events:none">'
                    f'<div style="color:#A0AEC0;font-size:0.65rem;margin-bottom:4px">{date_str}</div>'
                    f'<div style="color:{color};font-weight:700;font-size:0.85rem">{sign}${pnl:.2f}</div>'
                    f'<div style="color:#6B7280;font-size:0.6rem;margin-top:3px">{w}W {l}L &mdash; {label}</div>'
                    f'<div style="position:absolute;top:100%;left:50%;transform:translateX(-50%);'
                    f'border:5px solid transparent;border-top-color:#2D3748"></div>'
                    f'</div></div>'
                )

            st.markdown(
                f'<style>.streak-dot:hover .streak-tooltip {{display:block !important;}}</style>'
                f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:12px;padding:8px 12px;'
                f'background:rgba(26,29,36,0.6);border-radius:8px;border:1px solid #2D3748">'
                f'<span style="color:#A0AEC0;font-size:0.7rem;font-weight:600;letter-spacing:0.5px;'
                f'text-transform:uppercase;margin-right:6px">Form</span>'
                f'{circles_html}</div>',
                unsafe_allow_html=True
            )

        # Active Positions Section (FIRST)
        st.subheader("Active Positions")
        pending_trades = [t for t in trades_with_prices if t.get("status") == "PENDING"]
        pending_trades = sorted(pending_trades, key=lambda x: x.get("target_date", ""))

        if pending_trades:
            for t_idx, trade in enumerate(pending_trades):
                entry_price = trade.get("market_price", 0)
                current_price = trade.get("current_price", entry_price)
                unrealized = trade.get("unrealized_pnl", 0)
                pnl_class = "profit" if unrealized >= 0 else "loss"
                price_direction = "▲" if current_price > entry_price else "▼" if current_price < entry_price else "─"

                try:
                    target_date = datetime.fromisoformat(trade['target_date']).date()
                    resolution_time = datetime.combine(
                        target_date,
                        datetime.min.time().replace(hour=23, minute=59),
                        tzinfo=timezone.utc
                    )
                    now = datetime.now(timezone.utc)
                    time_to_resolution = resolution_time - now

                    if time_to_resolution.total_seconds() > 0:
                        hours = int(time_to_resolution.total_seconds() // 3600)
                        minutes = int((time_to_resolution.total_seconds() % 3600) // 60)
                        if hours >= 24:
                            days = hours // 24
                            hours = hours % 24
                            time_str = f"{days}d {hours}h"
                        else:
                            time_str = f"{hours}h {minutes}m"
                    else:
                        time_str = "Resolving"
                except Exception:
                    time_str = "N/A"

                pnl_sign = "+" if unrealized >= 0 else ""
                pos_label = (
                    f"POS {trade['bin']}\n"
                    f"{trade['target_date']} {time_str}\n"
                    f"Entry {entry_price*100:.1f}% Current {price_direction} {current_price*100:.1f}%\n"
                    f"Stake {trade['amount']:.0f} PnL {pnl_sign}{unrealized:.2f}"
                )
                with st.popover(pos_label, width='stretch'):
                    pos_date_str = trade.get("target_date", "")[:10]
                    pos_date_history = prob_history.get(pos_date_str, {})
                    pos_bin_history = pos_date_history.get(trade["bin"], [])

                    if pos_bin_history:
                        pos_trade_entries = [
                            {"timestamp": t["timestamp"], "market_price": t["market_price"],
                             "trade_type": t.get("trade_type", "BUY")}
                            for t in paper_data.get("trades", [])
                            if t.get("target_date") == pos_date_str and t.get("bin") == trade["bin"]
                        ]
                        pos_hist_chart = create_probability_history_chart(pos_bin_history, pos_trade_entries, edge_threshold=config["edge_threshold"])
                        if pos_hist_chart:
                            st.plotly_chart(
                                pos_hist_chart,
                                key=f"pos_hist_{pos_date_str}_{trade['bin']}_{t_idx}",
                                width='stretch',
                                config={'displayModeBar': False}
                            )
                        else:
                            st.caption("Not enough data points yet")
                    else:
                        st.caption("History appears after the next engine scan")
        else:
            st.info("No open positions")
        
        st.divider()
        
        # Live Trading Signals (SECOND)
        st.subheader("Live Trading Signals")
        st.caption("Real-time Polymarket price analysis - Prices refresh every 5 minutes")

        # Load engine signal data for liquidity info (Decision Matrix)
        sig_lookup = {}
        try:
            sig_path = os.path.join(DATA_DIR, "live_signals.json")
            if os.path.exists(sig_path):
                with open(sig_path, "r") as f:
                    _sig = json.load(f)
                for dkey, dval in _sig.get("signals", {}).items():
                    for s in dval.get("signals", []):
                        sig_lookup[(dkey, s["bin"])] = s
        except Exception:
            pass

        # Show today, tomorrow, and day+2
        for i, pred in enumerate(predictions[:3]):
            today = datetime.now(timezone.utc).date()
            pred_date = pred["date"].date()
            days_ahead = (pred_date - today).days

            if days_ahead == 0:
                day_label = "TODAY"
            elif days_ahead == 1:
                day_label = "TOMORROW"
            else:
                day_label = f"DAY+{days_ahead}"

            sigma = (pred["p90"] - pred["p10"]) / 2.56

            with st.expander(f"**{day_label}** — {pred['date'].strftime('%a, %b %d')} | σ = {sigma:.2f}°C", expanded=(i < 2)):
                # Fetch real Polymarket prices
                event, market_prices, price_status = get_polymarket_prices_for_date(pred["date"])

                if not event or not market_prices:
                    st.warning(f"No Polymarket event found for {pred['date'].strftime('%b %d')}")
                    # Show model predictions only
                    st.markdown("**Model Predictions (no market data):**")
                    for bin_name, prob in pred["probs"].items():
                        if prob >= 0.05:
                            st.text(f"  {bin_name}: {prob*100:.1f}%")
                    continue

                # Check price validity
                if price_status and not price_status.get("is_valid", True):
                    st.error(f"PRICES NOT TRADEABLE: {price_status.get('reason', 'Unknown issue')}")
                    st.caption("Market may have just opened - wait for price discovery before trading.")
                    if price_status.get("stats"):
                        stats = price_status["stats"]
                        st.caption(f"Stats: avg={stats.get('avg', 0)*100:.1f}%, std={stats.get('std', 0)*100:.1f}%, range={stats.get('range', 0)*100:.1f}%")

                elif price_status and price_status.get("warning"):
                    st.warning(f"{price_status.get('reason', '')}")

                matrix_data = []
                # Iterate over actual Polymarket outcomes
                for outcome, market_price in sorted(market_prices.items(), key=lambda x: -x[1]):
                    if market_price <= 0:
                        continue

                    # Parse market bin and calculate model probability
                    bin_info = parse_market_bin(outcome)
                    model_prob = calculate_model_prob_for_market_bin(
                        bin_info, predictions[i]["probs"],
                        p10=predictions[i]["p10"], p50=predictions[i]["p50"], p90=predictions[i]["p90"]
                    )

                    edge = (model_prob - market_price) * 100
                    odds = 1 / market_price if market_price > 0 else 0
                    stake = half_kelly_stake(model_prob - market_price, odds, paper_data["bankroll"], config["max_stake_pct"], model_mae=calibration.get("ensemble_mae"))

                    # Only show BUY signal if prices are valid
                    prices_valid = price_status.get("is_valid", True) if price_status else True
                    signal = "BUY" if (edge > config["edge_threshold"] and prices_valid) else ""
                    if edge > config["edge_threshold"] and not prices_valid:
                        signal = "WAIT"

                    # Market-decided filter: skip if another bin dominates (>75%)
                    if signal == "BUY":
                        dominant_bin = max(market_prices.items(), key=lambda x: x[1])
                        if dominant_bin[0] != outcome and dominant_bin[1] >= 0.75:
                            signal = "HOLD"

                    # Reality check for today's bins: is this temperature still reachable?
                    if signal == "BUY" and days_ahead == 0:
                        try:
                            mc = fetch_microclimate_data()
                            live_temp = mc.get("eglc_temp")
                            if live_temp is not None:
                                possible, _ = is_physically_possible(outcome, live_temp, datetime.now(timezone.utc))
                                if not possible:
                                    signal = "HOLD"
                        except Exception:
                            pass

                    # --- Decision Matrix gate statuses ---
                    # PHYSICS gate
                    if days_ahead == 0:
                        try:
                            mc = fetch_microclimate_data()
                            lt = mc.get("eglc_temp")
                            if lt is not None:
                                phys_ok, _ = is_physically_possible(outcome, lt, datetime.now(timezone.utc))
                                gate_physics = "pass" if phys_ok else "fail"
                            else:
                                gate_physics = "skip"
                        except Exception:
                            gate_physics = "skip"
                    else:
                        gate_physics = "skip"

                    # LIQUIDITY gate
                    sig_key = (pred["date"].strftime("%Y-%m-%d"), outcome)
                    sig_info = sig_lookup.get(sig_key)
                    if sig_info and "slippage_pct" in sig_info:
                        slip = sig_info["slippage_pct"]
                        if slip < 2.0:
                            gate_liquidity = "pass"
                        elif slip < 5.0:
                            gate_liquidity = "warn"
                        else:
                            gate_liquidity = "fail"
                    else:
                        gate_liquidity = "skip"

                    # VALUE gate
                    if edge > config["edge_threshold"]:
                        gate_value = "pass"
                    elif edge >= 0:
                        gate_value = "warn"
                    else:
                        gate_value = "fail"

                    # CONFIDENCE gate
                    median_sigma = calibration.get("median_sigma", 1.35)
                    if sigma < median_sigma * 0.9:
                        gate_confidence = "pass"
                    elif sigma < median_sigma * 1.1:
                        gate_confidence = "warn"
                    else:
                        gate_confidence = "fail"

                    # Max Capacity from engine signals
                    max_cap = 0.0
                    if sig_info and "max_capacity" in sig_info:
                        max_cap = sig_info["max_capacity"]

                    matrix_data.append({
                        "Bin": outcome,
                        "Model": f"{model_prob*100:.1f}%",
                        "Market": f"{market_price*100:.1f}%",
                        "Edge": edge,
                        "Stake": stake,
                        "Signal": signal,
                        "gate_physics": gate_physics,
                        "gate_liquidity": gate_liquidity,
                        "gate_value": gate_value,
                        "gate_confidence": gate_confidence,
                        "max_capacity": max_cap,
                    })

                if matrix_data:
                    # Sort by edge descending
                    matrix_data = sorted(matrix_data, key=lambda x: x["Edge"], reverse=True)

                    # Create clickable card grid (popovers styled as cards via CSS)
                    date_str = pred["date"].strftime("%Y-%m-%d")
                    date_history = prob_history.get(date_str, {})
                    cols = st.columns(3)
                    for idx, item in enumerate(matrix_data):
                        edge = item["Edge"]
                        signal = item["Signal"]
                        stake_display = f"${item['Stake']:.0f}" if item['Stake'] > 0 else ""

                        # Signal icon for card face
                        sig_icons = {"BUY": "\u25cf BUY", "TOP": "\u25b2 TOP", "HOLD": "\u25c6 HOLD", "WAIT": "\u25cb WAIT"}
                        sig_text = sig_icons.get(signal, "")

                        # Card label (multi-line, styled via CSS ::first-line)
                        line1 = f"{item['Bin']}{'    ' + sig_text if sig_text else ''}"
                        line2 = f"Model  {item['Model']}   \u2502   Market  {item['Market']}"
                        line3 = f"Edge   {edge:+.1f}%"
                        if stake_display:
                            line3 += f"      \u2502   Stake  {stake_display}"
                        # Show Max Bet on card face for actionable signals
                        if signal in ("BUY", "TOP", "ADD") and item.get("max_capacity", 0) > 0:
                            line3 += f"      \u2502   Max Bet  ${item['max_capacity']:.0f}"
                        card_label = f"{line1}\n{line2}\n{line3}"

                        with cols[idx % 3]:
                            with st.popover(card_label, width='stretch'):
                                # Badge HTML for popup header
                                badge_html = ""
                                if signal == "BUY":
                                    badge_html = '<span style="background:#10B981;color:#000;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:bold;margin-left:10px">BUY</span>'
                                elif signal == "TOP":
                                    badge_html = '<span style="background:#8B5CF6;color:#fff;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:bold;margin-left:10px">TOP</span>'
                                elif signal == "HOLD":
                                    badge_html = '<span style="background:#F97316;color:#000;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:bold;margin-left:10px">HOLD</span>'
                                elif signal == "WAIT":
                                    badge_html = '<span style="background:#F59E0B;color:#000;padding:3px 10px;border-radius:4px;font-size:0.75rem;font-weight:bold;margin-left:10px">WAIT</span>'

                                edge_color = "#10B981" if edge > 10 else "#F59E0B" if edge > 0 else "#EF4444"

                                max_cap = item.get("max_capacity", 0)
                                cap_color = "#10B981" if max_cap >= 20 else "#F59E0B" if max_cap > 0 else "#EF4444"
                                cap_text = f"${max_cap:.0f}" if max_cap > 0 else "\u2014"

                                st.markdown(f'''<div style="margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid rgba(45,55,72,0.5)">
<span style="color:#00D4AA;font-size:1.2rem;font-weight:700">{item['Bin']}</span>{badge_html}
</div>
<div style="display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-bottom:4px">
<div style="background:rgba(30,35,45,0.6);border-radius:8px;padding:10px;text-align:center">
<div style="color:#6B7280;font-size:0.65rem;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:2px">Model</div>
<div style="color:#A0AEC0;font-weight:600;font-size:0.9rem">{item['Model']}</div></div>
<div style="background:rgba(30,35,45,0.6);border-radius:8px;padding:10px;text-align:center">
<div style="color:#6B7280;font-size:0.65rem;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:2px">Market</div>
<div style="color:#A0AEC0;font-weight:600;font-size:0.9rem">{item['Market']}</div></div>
<div style="background:rgba(30,35,45,0.6);border-radius:8px;padding:10px;text-align:center">
<div style="color:#6B7280;font-size:0.65rem;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:2px">Edge</div>
<div style="color:{edge_color};font-weight:700;font-size:0.9rem">{edge:+.1f}%</div></div>
<div style="background:rgba(30,35,45,0.6);border-radius:8px;padding:10px;text-align:center">
<div style="color:#6B7280;font-size:0.65rem;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:2px">Stake</div>
<div style="color:#E0E0E0;font-weight:600;font-size:0.9rem">{stake_display if stake_display else '\u2014'}</div></div>
<div style="background:rgba(30,35,45,0.6);border-radius:8px;padding:10px;text-align:center">
<div style="color:#6B7280;font-size:0.65rem;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:2px">Max Bet</div>
<div style="color:{cap_color};font-weight:700;font-size:0.9rem">{cap_text}</div></div>
</div>''', unsafe_allow_html=True)

                                # Decision Matrix (Why Box)
                                gate_icons = {"pass": "\U0001f7e2", "warn": "\U0001f7e1", "fail": "\U0001f534", "skip": "\u26aa"}
                                gate_labels = {
                                    "pass": {"physics": "Reachable", "liquidity": "Good depth", "value": "Edge above threshold", "confidence": "Tight forecast"},
                                    "warn": {"physics": "", "liquidity": "Slippage 2-5%", "value": "Marginal edge", "confidence": "Average spread"},
                                    "fail": {"physics": "Temp unreachable", "liquidity": "No depth", "value": "Negative edge", "confidence": "High uncertainty"},
                                    "skip": {"physics": "N/A (future)", "liquidity": "No data", "value": "", "confidence": ""},
                                }
                                def _gate_pill(gate_status, gate_name):
                                    icon = gate_icons.get(gate_status, "\u26aa")
                                    label = gate_labels.get(gate_status, {}).get(gate_name, "")
                                    name_upper = gate_name.upper()
                                    return (
                                        f'<div style="background:rgba(30,35,45,0.6);border-radius:6px;padding:8px 10px;font-size:0.75rem">'
                                        f'<span>{icon}</span> '
                                        f'<span style="color:#6B7280;font-weight:600">{name_upper}</span> '
                                        f'<span style="color:#A0AEC0;font-size:0.7rem">{label}</span>'
                                        f'</div>'
                                    )

                                dm_html = f'''<div style="margin-top:12px;padding-top:10px;border-top:1px solid rgba(45,55,72,0.4)">
<div style="color:#6B7280;font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px">Decision Matrix</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
{_gate_pill(item["gate_physics"], "physics")}
{_gate_pill(item["gate_liquidity"], "liquidity")}
{_gate_pill(item["gate_value"], "value")}
{_gate_pill(item["gate_confidence"], "confidence")}
</div></div>'''
                                st.markdown(dm_html, unsafe_allow_html=True)

                                # Probability history chart
                                bin_history = date_history.get(item['Bin'], [])
                                if bin_history:
                                    trade_entries = [
                                        {"timestamp": t["timestamp"], "market_price": t["market_price"],
                                         "trade_type": t.get("trade_type", "BUY")}
                                        for t in paper_data.get("trades", [])
                                        if t.get("target_date") == date_str and t.get("bin") == item['Bin']
                                    ]
                                    hist_chart = create_probability_history_chart(bin_history, trade_entries, edge_threshold=config["edge_threshold"])
                                    if hist_chart:
                                        st.plotly_chart(
                                            hist_chart,
                                            key=f"hist_{date_str}_{idx}",
                                            width='stretch',
                                            config={'displayModeBar': False}
                                        )
                                    else:
                                        st.caption("Not enough data yet")
                                else:
                                    st.caption("History appears after the next engine scan")

                    # Summary of signals
                    signals = [m for m in matrix_data if m["Signal"]]
                    if signals:
                        st.success(f"{len(signals)} signal(s) above {config['edge_threshold']}% edge threshold")
                else:
                    st.info("No market prices available yet")
        
        st.divider()

        # ============================================
        # TRADING HISTORY
        # ============================================
        st.subheader("Trading History")

        all_trades = paper_data.get("trades", [])

        if not all_trades:
            st.info("No trades yet. Start trading to see your history here!")
        else:
            @st.fragment
            def trading_history_fragment():
                # Show most recent first
                sorted_trades = sorted(all_trades, key=lambda t: t.get("timestamp", ""), reverse=True)

                # Filter as horizontal radio pills
                status_filter = st.radio(
                    "Filter", ["All", "Wins", "Losses", "Pending"],
                    horizontal=True, key="th_filter", label_visibility="collapsed"
                )

                if status_filter == "Wins":
                    sorted_trades = [t for t in sorted_trades if t.get("status") == "WIN"]
                elif status_filter == "Losses":
                    sorted_trades = [t for t in sorted_trades if t.get("status") == "LOSS"]
                elif status_filter == "Pending":
                    sorted_trades = [t for t in sorted_trades if t.get("status") == "PENDING"]

                st.markdown(f'<div class="th-count">Showing <span>{len(sorted_trades)}</span> of <span>{len(all_trades)}</span> trades</div>', unsafe_allow_html=True)

                # Re-inject card CSS inside fragment so it survives partial reruns
                st.markdown("""<style>
    .th-card { background: linear-gradient(135deg, rgba(26, 29, 36, 0.95), rgba(30, 35, 45, 0.95)); border: 1px solid rgba(45, 55, 72, 0.6); border-radius: 10px; padding: 14px 16px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
    .th-card:hover { border-color: rgba(0, 212, 170, 0.3); }
    .th-card.win { border-left: 3px solid #10B981; }
    .th-card.loss { border-left: 3px solid #EF4444; }
    .th-card.pending { border-left: 3px solid #F59E0B; }
    .th-left { display: flex; align-items: center; gap: 14px; }
    .th-bin { font-size: 15px; font-weight: 700; color: #E0E0E0; min-width: 55px; }
    .th-meta { display: flex; flex-direction: column; gap: 2px; }
    .th-date { font-size: 12px; color: #6B7280; }
    .th-detail { font-size: 11px; color: #4A5568; }
    .th-right { display: flex; align-items: center; gap: 16px; text-align: right; }
    .th-pnl { font-size: 14px; font-weight: 700; min-width: 70px; }
    .th-pnl.pos { color: #10B981; }
    .th-pnl.neg { color: #EF4444; }
    .th-pnl.zero { color: #F59E0B; }
    .th-badge { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; padding: 4px 10px; border-radius: 5px; min-width: 58px; text-align: center; }
    .th-badge.win { background: rgba(16,185,129,0.15); color: #10B981; border: 1px solid rgba(16,185,129,0.3); }
    .th-badge.loss { background: rgba(239,68,68,0.15); color: #EF4444; border: 1px solid rgba(239,68,68,0.3); }
    .th-badge.pending { background: rgba(245,158,11,0.15); color: #F59E0B; border: 1px solid rgba(245,158,11,0.3); }
    .th-count { color: #6B7280; font-size: 0.8rem; text-align: center; padding: 8px 0; }
    .th-count span { color: #00D4AA; font-weight: 700; }
</style>""", unsafe_allow_html=True)

                # Render cards as pure HTML
                cards_html = ""
                for trade in sorted_trades[:50]:
                    status = trade.get("status", "PENDING")
                    pnl = trade.get("pnl") or 0
                    status_cls = status.lower()
                    bin_name = trade.get("bin", "N/A")
                    target_date = trade.get("target_date", "N/A")[:10]
                    entry_price = trade.get("market_price", 0)
                    edge = trade.get("value_gap", 0) * 100
                    stake = trade.get("amount", 0)

                    pnl_sign = "+" if pnl > 0 else ""
                    pnl_display = f"{pnl_sign}${pnl:.2f}"
                    pnl_cls = "pos" if pnl > 0 else "neg" if pnl < 0 else "zero"

                    cards_html += f'''
                    <div class="th-card {status_cls}">
                        <div class="th-left">
                            <div class="th-bin">{bin_name}</div>
                            <div class="th-meta">
                                <div class="th-date">{target_date}</div>
                                <div class="th-detail">Entry {entry_price*100:.0f}% &middot; Edge {edge:+.1f}% &middot; ${stake:.0f}</div>
                            </div>
                        </div>
                        <div class="th-right">
                            <div class="th-pnl {pnl_cls}">{pnl_display}</div>
                            <div class="th-badge {status_cls}">{status}</div>
                        </div>
                    </div>'''

                st.markdown(cards_html, unsafe_allow_html=True)

            trading_history_fragment()

    # ============================================
    # TAB 3: MICRO-CLIMATE
    # ============================================
    with tab_microclimate:
        st.subheader("Micro-Climate Divergence")
        microclimate = fetch_microclimate_data()

        if microclimate.get("error"):
            st.warning("Unable to fetch micro-climate data")
        else:
            # Gauge
            mc_gauge = create_microclimate_gauge(microclimate)
            st.plotly_chart(mc_gauge, width='stretch', config={'displayModeBar': False})

            # Stats row
            mc_col1, mc_col2 = st.columns(2)
            with mc_col1:
                st.markdown(f"""
                <div style="text-align: center; padding: 8px; background: rgba(26, 29, 36, 0.8); border-radius: 8px; border: 1px solid #2D3748;">
                    <span style="color: #A0AEC0; font-size: 0.75rem;">EGLC</span><br/>
                    <span style="color: #E0E0E0; font-size: 1.2rem; font-weight: bold;">{microclimate['eglc_temp']:.1f}°C</span>
                </div>
                """, unsafe_allow_html=True)
            with mc_col2:
                st.markdown(f"""
                <div style="text-align: center; padding: 8px; background: rgba(26, 29, 36, 0.8); border-radius: 8px; border: 1px solid #2D3748;">
                    <span style="color: #A0AEC0; font-size: 0.75rem;">EGLL</span><br/>
                    <span style="color: #E0E0E0; font-size: 1.2rem; font-weight: bold;">{microclimate['egll_temp']:.1f}°C</span>
                </div>
                """, unsafe_allow_html=True)

            # Thames Cooling Edge Alert
            if microclimate.get("thames_cooling"):
                st.markdown("""
                <div style="background: linear-gradient(90deg, rgba(6, 182, 212, 0.2), rgba(6, 182, 212, 0.1));
                            border: 1px solid #06B6D4; border-radius: 8px; padding: 12px; margin-top: 10px;">
                    <div style="color: #06B6D4; font-weight: bold; font-size: 0.9rem;">THAMES COOLING EDGE</div>
                    <div style="color: #A0AEC0; font-size: 0.8rem; margin-top: 4px;">
                        EGLC is colder than Heathrow with easterly winds.
                        Market may be overpricing higher temps.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            elif microclimate.get("is_easterly"):
                st.caption(f"Wind: {microclimate['wind_direction']:.0f}° (Easterly - Thames effect possible)")
            else:
                st.caption(f"Wind: {microclimate['wind_direction']:.0f}° (No Thames effect)")

    # ============================================
    # TAB 4: BACKTESTER
    # ============================================
    with tab_backtester:
        # Load backtest results
        backtest_path = os.path.join(DATA_DIR, "backtest_results.json")
        bt_data = None
        if os.path.exists(backtest_path):
            try:
                with open(backtest_path, "r") as f:
                    bt_data = json.load(f)
            except Exception:
                bt_data = None

        if not bt_data or not bt_data.get("success"):
            st.warning("No backtest results found. Run the backtester first to see results here.")
            st.code("python -m src.backtester", language="bash")
        else:
            bt_stats = bt_data.get("stats", {})
            bt_trades = bt_data.get("trades", [])
            bt_daily = bt_data.get("daily_bankroll", [])

            # --- Header banner ---
            initial_br = bt_stats.get("initial_bankroll", bt_daily[0]["bankroll"] if bt_daily else 100.0)
            final_br = bt_stats.get("final_bankroll", initial_br)
            total_return = bt_stats.get("return_pct", 0)
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(0, 212, 170, 0.12), rgba(59, 130, 246, 0.08));
                        border: 1px solid rgba(0, 212, 170, 0.3); border-radius: 12px; padding: 20px 28px; margin-bottom: 16px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span style="color: #A0AEC0; font-size: 0.8rem; letter-spacing: 1px;">BACKTEST RESULTS</span>
                        <div style="color: #E0E0E0; font-size: 1.8rem; font-weight: 700; margin-top: 4px;">
                            ${final_br:,.2f}
                            <span style="color: {'#10B981' if total_return >= 0 else '#EF4444'}; font-size: 1rem; margin-left: 8px;">
                                {'+' if total_return >= 0 else ''}{total_return:,.1f}%
                            </span>
                        </div>
                    </div>
                    <div style="text-align: right;">
                        <span style="color: #A0AEC0; font-size: 0.75rem;">
                            {bt_stats.get('total_trades', 0)} trades over {bt_stats.get('trading_days', 0)} days
                        </span>
                        <div style="color: #A0AEC0; font-size: 0.7rem; margin-top: 2px;">
                            Initial: ${initial_br:,.0f} | Fee: {bt_stats.get('fee_rate', 0.02)*100:.0f}% | Slippage: {bt_stats.get('slippage_bps', 50)}bps
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # --- Metrics row ---
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            with m1:
                wr = bt_stats.get("win_rate", 0)
                wr_color = "#10B981" if wr >= 50 else "#F59E0B" if wr >= 40 else "#EF4444"
                st.markdown(f"""
                <div style="background: #1A1D24; border-radius: 10px; padding: 14px 16px; border: 1px solid #2D3748; text-align: center;">
                    <div style="color: #A0AEC0; font-size: 0.7rem; letter-spacing: 0.5px;">WIN RATE</div>
                    <div style="color: {wr_color}; font-size: 1.5rem; font-weight: 700;">{wr:.1f}%</div>
                    <div style="color: #4A5568; font-size: 0.65rem;">{bt_stats.get('wins', 0)}W / {bt_stats.get('losses', 0)}L</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                pnl = bt_stats.get("total_pnl", 0)
                st.markdown(f"""
                <div style="background: #1A1D24; border-radius: 10px; padding: 14px 16px; border: 1px solid #2D3748; text-align: center;">
                    <div style="color: #A0AEC0; font-size: 0.7rem; letter-spacing: 0.5px;">TOTAL P&L</div>
                    <div style="color: {'#10B981' if pnl >= 0 else '#EF4444'}; font-size: 1.5rem; font-weight: 700;">${pnl:+,.2f}</div>
                    <div style="color: #4A5568; font-size: 0.65rem;">Avg stake: ${bt_stats.get('avg_stake', 0):.2f}</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                pf = bt_stats.get("profit_factor", 0)
                pf_color = "#10B981" if pf >= 1.5 else "#F59E0B" if pf >= 1.0 else "#EF4444"
                st.markdown(f"""
                <div style="background: #1A1D24; border-radius: 10px; padding: 14px 16px; border: 1px solid #2D3748; text-align: center;">
                    <div style="color: #A0AEC0; font-size: 0.7rem; letter-spacing: 0.5px;">PROFIT FACTOR</div>
                    <div style="color: {pf_color}; font-size: 1.5rem; font-weight: 700;">{pf:.1f}x</div>
                    <div style="color: #4A5568; font-size: 0.65rem;">Win ${bt_stats.get('avg_win', 0):.0f} / Loss ${abs(bt_stats.get('avg_loss', 0)):.0f}</div>
                </div>""", unsafe_allow_html=True)
            with m4:
                mdd = bt_stats.get("max_drawdown_pct", 0)
                mdd_color = "#10B981" if mdd <= 10 else "#F59E0B" if mdd <= 20 else "#EF4444"
                st.markdown(f"""
                <div style="background: #1A1D24; border-radius: 10px; padding: 14px 16px; border: 1px solid #2D3748; text-align: center;">
                    <div style="color: #A0AEC0; font-size: 0.7rem; letter-spacing: 0.5px;">MAX DRAWDOWN</div>
                    <div style="color: {mdd_color}; font-size: 1.5rem; font-weight: 700;">-{mdd:.1f}%</div>
                    <div style="color: #4A5568; font-size: 0.65rem;">Peak-to-trough</div>
                </div>""", unsafe_allow_html=True)
            with m5:
                sharpe = bt_stats.get("sharpe_ratio", 0)
                sr_color = "#10B981" if sharpe >= 2 else "#F59E0B" if sharpe >= 1 else "#EF4444"
                st.markdown(f"""
                <div style="background: #1A1D24; border-radius: 10px; padding: 14px 16px; border: 1px solid #2D3748; text-align: center;">
                    <div style="color: #A0AEC0; font-size: 0.7rem; letter-spacing: 0.5px;">SHARPE RATIO</div>
                    <div style="color: {sr_color}; font-size: 1.5rem; font-weight: 700;">{sharpe:.2f}</div>
                    <div style="color: #4A5568; font-size: 0.65rem;">Annualized</div>
                </div>""", unsafe_allow_html=True)
            with m6:
                hit = bt_stats.get("model_hit_rate", 0)
                st.markdown(f"""
                <div style="background: #1A1D24; border-radius: 10px; padding: 14px 16px; border: 1px solid #2D3748; text-align: center;">
                    <div style="color: #A0AEC0; font-size: 0.7rem; letter-spacing: 0.5px;">MODEL HIT RATE</div>
                    <div style="color: #3B82F6; font-size: 1.5rem; font-weight: 700;">{hit:.1f}%</div>
                    <div style="color: #4A5568; font-size: 0.65rem;">Predicted bin correct</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)

            # --- Row 1: Equity Curve + Drawdown ---
            bt_col1, bt_col2 = st.columns([2, 1])
            with bt_col1:
                eq_fig = create_backtest_equity_curve(bt_daily, initial_br)
                if eq_fig:
                    st.plotly_chart(eq_fig, width='stretch', config={'displayModeBar': False})
            with bt_col2:
                dd_fig = create_backtest_drawdown_chart(bt_daily)
                if dd_fig:
                    st.plotly_chart(dd_fig, width='stretch', config={'displayModeBar': False})

            # --- Row 2: Monthly P&L + Monthly Win Rate ---
            bt_col3, bt_col4 = st.columns(2)
            with bt_col3:
                mpnl_fig = create_backtest_monthly_pnl(bt_trades)
                if mpnl_fig:
                    st.plotly_chart(mpnl_fig, width='stretch', config={'displayModeBar': False})
            with bt_col4:
                mwr_fig = create_backtest_monthly_winrate(bt_trades)
                if mwr_fig:
                    st.plotly_chart(mwr_fig, width='stretch', config={'displayModeBar': False})

            # --- Row 3: Trade Scatter + P&L Distribution ---
            bt_col5, bt_col6 = st.columns(2)
            with bt_col5:
                scatter_fig = create_backtest_trade_scatter(bt_trades)
                if scatter_fig:
                    st.plotly_chart(scatter_fig, width='stretch', config={'displayModeBar': False})
            with bt_col6:
                dist_fig = create_backtest_pnl_distribution(bt_trades)
                if dist_fig:
                    st.plotly_chart(dist_fig, width='stretch', config={'displayModeBar': False})

            # --- Row 4: Cumulative Trade P&L ---
            cum_fig = create_backtest_cumulative_trades(bt_trades)
            if cum_fig:
                st.plotly_chart(cum_fig, width='stretch', config={'displayModeBar': False})

            # --- Trade History Table ---
            st.markdown("""
            <div style="margin-top: 8px; margin-bottom: 8px;">
                <span style="color: #A0AEC0; font-size: 0.85rem; letter-spacing: 0.5px; font-weight: 600;">TRADE LOG</span>
            </div>
            """, unsafe_allow_html=True)

            if bt_trades:
                trade_df = pd.DataFrame(bt_trades)
                display_cols = ["date", "bin", "result", "edge", "stake", "pnl", "bankroll",
                                "model_prob", "market_price", "fill_price", "shares", "liq_capped"]
                display_cols = [c for c in display_cols if c in trade_df.columns]
                trade_display = trade_df[display_cols].copy()

                # Format for display
                if "edge" in trade_display.columns:
                    trade_display["edge"] = (trade_display["edge"] * 100).round(1).astype(str) + "%"
                if "model_prob" in trade_display.columns:
                    trade_display["model_prob"] = (trade_display["model_prob"] * 100).round(1).astype(str) + "%"
                for col in ["stake", "pnl", "bankroll", "market_price", "fill_price"]:
                    if col in trade_display.columns:
                        trade_display[col] = trade_display[col].round(2)
                if "shares" in trade_display.columns:
                    trade_display["shares"] = trade_display["shares"].round(1)

                st.dataframe(
                    trade_display,
                    width='stretch',
                    height=400,
                    column_config={
                        "date": st.column_config.TextColumn("Date", width="small"),
                        "bin": st.column_config.TextColumn("Bin", width="medium"),
                        "result": st.column_config.TextColumn("Result", width="small"),
                        "edge": st.column_config.TextColumn("Edge", width="small"),
                        "stake": st.column_config.NumberColumn("Stake", format="$%.2f"),
                        "pnl": st.column_config.NumberColumn("P&L", format="$%.2f"),
                        "bankroll": st.column_config.NumberColumn("Bankroll", format="$%.2f"),
                        "model_prob": st.column_config.TextColumn("Model %", width="small"),
                        "market_price": st.column_config.NumberColumn("Mkt Price", format="%.3f"),
                        "fill_price": st.column_config.NumberColumn("Fill", format="%.3f"),
                        "shares": st.column_config.NumberColumn("Shares", format="%.1f"),
                        "liq_capped": st.column_config.CheckboxColumn("Capped", width="small"),
                    }
                )

            # --- Config summary ---
            with st.expander("Backtest Configuration"):
                cfg_col1, cfg_col2, cfg_col3, cfg_col4 = st.columns(4)
                with cfg_col1:
                    st.markdown(f"**Kelly Base:** {bt_stats.get('kelly_base', 'N/A')}")
                    st.markdown(f"**Max Stake:** {bt_stats.get('max_stake_pct', 'N/A')}% of bankroll")
                with cfg_col2:
                    st.markdown(f"**Fee Rate:** {bt_stats.get('fee_rate', 0.02)*100:.0f}%")
                    st.markdown(f"**Slippage:** {bt_stats.get('slippage_bps', 50)}bps")
                with cfg_col3:
                    st.markdown(f"**Max Bets/Day:** {bt_stats.get('max_bets_per_day', 'N/A')}")
                    st.markdown(f"**Regime Reduced:** {bt_stats.get('regime_reduced_trades', 0)} trades")
                    st.markdown(f"**Profitable Days:** {bt_stats.get('profitable_days_pct', 0):.1f}%")
                with cfg_col4:
                    st.markdown(f"**Notional Cap:** ${bt_stats.get('max_notional_cap', 250):,.0f}")
                    st.markdown(f"**Capped Trades:** {bt_stats.get('notional_capped_trades', 0)}")

    # Footer
    st.divider()
    col_footer1, col_footer2, col_footer3 = st.columns(3)
    with col_footer1:
        st.caption(f"Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    with col_footer2:
        st.caption("EGLC HeatSeeker v5.8 | Quantitative Trading Platform")
    with col_footer3:
        st.caption("Polymarket | LightGBM | Streamlit")

    # Inject all CSS into parent DOM via JS — persists across Streamlit refreshes
    components.html("""
    <script>
    (function() {
        const css = `
            /* Width override */
            section[data-testid="stMain"] > div[data-testid="stMainBlockContainer"] {
                max-width: 100% !important; width: 100% !important;
                padding-left: 2rem !important; padding-right: 2rem !important;
            }
            section[data-testid="stMain"] { max-width: 100% !important; width: 100% !important; }
            .block-container { max-width: 100% !important; width: 100% !important;
                padding-left: 2rem !important; padding-right: 2rem !important; }

            /* Theme */
            .stApp { background-color: #0E1117; color: #E0E0E0; }
            [data-testid="metric-container"] { background-color: #1A1D24; border: 1px solid #2D3748; border-radius: 8px; padding: 15px; }
            [data-testid="stMetricValue"] { color: #00D4AA; font-size: 1.8rem; font-weight: 700; }
            [data-testid="stMetricLabel"] { color: #A0AEC0; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; }
            h1, h2, h3 { color: #E0E0E0 !important; font-family: 'SF Mono', 'Fira Code', monospace; }
            [data-testid="stSidebar"] { background-color: #141820; border-right: 1px solid #2D3748; }

            /* Badges */
            .status-live { background: linear-gradient(90deg, #10B981, #059669); color: #000; padding: 4px 12px; border-radius: 20px; font-weight: 700; font-size: 0.75rem; animation: pulse 2s infinite; }
            .status-sim { background: linear-gradient(90deg, #F59E0B, #D97706); color: #000; padding: 4px 12px; border-radius: 20px; font-weight: 700; font-size: 0.75rem; }
            @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }

            /* Cards */
            .info-card { background-color: #1A1D24; border: 1px solid #2D3748; border-radius: 10px; padding: 20px; margin: 10px 0; }
            .profit-positive { color: #10B981 !important; }
            .profit-negative { color: #EF4444 !important; }
            .terminal-header { font-family: 'SF Mono', 'Fira Code', monospace; color: #00D4AA; font-size: 0.8rem; margin-bottom: 0.5rem; display: flex; justify-content: space-between; align-items: center; }
            .stExpander { background-color: #1A1D24; border: 1px solid #2D3748; border-radius: 8px; }

            /* Tabs */
            .stTabs [data-baseweb="tab-list"] { gap: 0; background-color: transparent; border-radius: 0; padding: 0; border-bottom: 2px solid rgba(55, 65, 81, 0.3); display: flex; justify-content: center; }
            .stTabs [data-baseweb="tab"] { height: 56px; padding: 0 32px; background-color: transparent; border: none; border-radius: 0; font-size: 15px; font-weight: 600; letter-spacing: 0.5px; color: rgba(160, 174, 192, 0.7); transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1); position: relative; text-transform: uppercase; }
            .stTabs [data-baseweb="tab"]::after { content: ''; position: absolute; bottom: -2px; left: 0; width: 100%; height: 3px; background: linear-gradient(90deg, #00D4AA, #06B6D4); border-radius: 2px; transform: scaleX(0); transition: transform 0.4s cubic-bezier(0.4, 0, 0.2, 1); }
            .stTabs [data-baseweb="tab"]:hover { color: #E0E0E0; }
            .stTabs [data-baseweb="tab"]:hover::after { transform: scaleX(1); opacity: 0.4; }
            .stTabs [aria-selected="true"] [data-baseweb="tab"] { color: #00D4AA; font-weight: 700; }
            .stTabs [aria-selected="true"] [data-baseweb="tab"]::after { transform: scaleX(1); background: linear-gradient(90deg, #00D4AA, #06B6D4); box-shadow: 0 2px 8px rgba(0, 212, 170, 0.4); }

            /* Position cards */
            .position-card { background: linear-gradient(135deg, rgba(20, 24, 32, 0.9), rgba(26, 29, 36, 0.8)); border: 1px solid rgba(0, 212, 170, 0.2); border-radius: 12px; padding: 20px; margin-bottom: 16px; transition: all 0.3s ease; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2); }
            .position-card:hover { border-color: rgba(0, 212, 170, 0.5); box-shadow: 0 8px 24px rgba(0, 212, 170, 0.15); transform: translateY(-2px); }
            .pos-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; border-bottom: 1px solid rgba(45, 55, 72, 0.5); padding-bottom: 12px; }
            .pos-bin { font-size: 18px; font-weight: 700; color: #00D4AA; }
            .pos-date { font-size: 13px; color: #6B7280; }
            .pos-time-badge { background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3); border-radius: 6px; padding: 6px 12px; font-size: 12px; font-weight: 600; color: #00D4AA; }
            .pos-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
            .pos-item { background: rgba(30, 35, 45, 0.6); border-radius: 8px; padding: 12px; text-align: center; }
            .pos-label { font-size: 11px; color: #6B7280; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; }
            .pos-value { font-size: 14px; font-weight: 600; color: #E0E0E0; }
            .pos-value-profit { color: #10B981; }
            .pos-value-loss { color: #EF4444; }

            /* Bin card popover buttons (class added via JS below) */
            .bin-card-btn {
                background: linear-gradient(135deg, rgba(20, 24, 32, 0.95), rgba(26, 29, 36, 0.85)) !important;
                border: 1px solid rgba(45, 55, 72, 0.6) !important;
                border-left: 3px solid rgba(0, 212, 170, 0.4) !important;
                border-radius: 10px !important;
                padding: 0 !important;
                min-height: 110px !important;
                transition: all 0.3s ease !important;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25) !important;
                text-align: left !important;
                width: 100% !important;
                position: relative !important;
                overflow: hidden !important;
            }
            .bin-card-btn:hover {
                border-color: rgba(0, 212, 170, 0.45) !important;
                border-left-color: rgba(0, 212, 170, 0.8) !important;
                box-shadow: 0 6px 20px rgba(0, 212, 170, 0.12) !important;
                transform: translateY(-2px) !important;
            }
            .bin-card-btn * { visibility: hidden !important; }
            .bin-card-btn svg { display: none !important; }
            .bin-card-btn .bin-card-overlay, .bin-card-btn .bin-card-overlay * { visibility: visible !important; }
            .bin-card-overlay {
                position: absolute; top: 0; left: 0; right: 0; bottom: 0;
                padding: 14px 16px;
                pointer-events: none;
                font-family: 'SF Mono', 'Fira Code', monospace;
            }
            .bin-card-overlay .bc-head {
                display: flex; justify-content: space-between; align-items: center;
                margin-bottom: 10px; padding-bottom: 8px;
                border-bottom: 1px solid rgba(45, 55, 72, 0.4);
            }
            .bin-card-overlay .bc-bin { font-size: 1.05rem; font-weight: 700; color: #E0E0E0; }
            .bin-card-overlay .bc-badge {
                padding: 2px 8px; border-radius: 4px;
                font-size: 0.65rem; font-weight: 700; color: #000; letter-spacing: 0.5px;
            }
            .bin-card-overlay .bc-grid {
                display: grid; grid-template-columns: 1fr 1fr; gap: 4px 20px; font-size: 0.73rem;
            }
            .bin-card-overlay .bc-row { display: flex; justify-content: space-between; }
            .bin-card-overlay .bc-label { color: #555D6B; }
            .bin-card-overlay .bc-val { color: #A0AEC0; font-weight: 600; }

            /* Position card popover buttons */
            .pos-card-btn {
                background: linear-gradient(135deg, rgba(20, 24, 32, 0.9), rgba(26, 29, 36, 0.8)) !important;
                border: 1px solid rgba(0, 212, 170, 0.2) !important;
                border-radius: 12px !important;
                padding: 0 !important;
                min-height: 190px !important;
                transition: all 0.3s ease !important;
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2) !important;
                text-align: left !important;
                width: 100% !important;
                position: relative !important;
                overflow: hidden !important;
                margin-bottom: 16px !important;
            }
            .pos-card-btn:hover {
                border-color: rgba(0, 212, 170, 0.4) !important;
                box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3) !important;
                transform: translateY(-2px) !important;
            }
            .pos-card-btn * { visibility: hidden !important; }
            .pos-card-btn svg { display: none !important; }
            .pos-card-btn .pos-card-overlay, .pos-card-btn .pos-card-overlay * { visibility: visible !important; }
            .pos-card-overlay {
                position: absolute; top: 0; left: 0; right: 0; bottom: 0;
                padding: 20px;
                pointer-events: none;
                font-family: 'SF Mono', 'Fira Code', monospace;
            }
            .pos-card-overlay .pc-header {
                display: flex; justify-content: space-between; align-items: center;
                margin-bottom: 16px; padding-bottom: 12px;
                border-bottom: 1px solid rgba(45, 55, 72, 0.5);
            }
            .pos-card-overlay .pc-bin { font-size: 18px; font-weight: 700; color: #00D4AA; }
            .pos-card-overlay .pc-date { font-size: 13px; color: #6B7280; }
            .pos-card-overlay .pc-time {
                background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3);
                border-radius: 6px; padding: 6px 12px; font-size: 12px; font-weight: 600; color: #00D4AA;
            }
            .pos-card-overlay .pc-grid {
                display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;
            }
            .pos-card-overlay .pc-item {
                background: rgba(30, 35, 45, 0.6); border-radius: 8px; padding: 12px; text-align: center;
            }
            .pos-card-overlay .pc-lbl {
                font-size: 11px; color: #6B7280; text-transform: uppercase;
                letter-spacing: 0.5px; margin-bottom: 4px;
            }
            .pos-card-overlay .pc-val { font-size: 14px; font-weight: 600; color: #E0E0E0; }

            /* Trading History Cards */
            .th-card { background: linear-gradient(135deg, rgba(26, 29, 36, 0.95), rgba(30, 35, 45, 0.95)); border: 1px solid rgba(45, 55, 72, 0.6); border-radius: 10px; padding: 14px 16px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
            .th-card:hover { border-color: rgba(0, 212, 170, 0.3); }
            .th-card.win { border-left: 3px solid #10B981; }
            .th-card.loss { border-left: 3px solid #EF4444; }
            .th-card.pending { border-left: 3px solid #F59E0B; }
            .th-left { display: flex; align-items: center; gap: 14px; }
            .th-bin { font-size: 15px; font-weight: 700; color: #E0E0E0; min-width: 55px; }
            .th-meta { display: flex; flex-direction: column; gap: 2px; }
            .th-date { font-size: 12px; color: #6B7280; }
            .th-detail { font-size: 11px; color: #4A5568; }
            .th-right { display: flex; align-items: center; gap: 16px; text-align: right; }
            .th-pnl { font-size: 14px; font-weight: 700; min-width: 70px; }
            .th-pnl.pos { color: #10B981; }
            .th-pnl.neg { color: #EF4444; }
            .th-pnl.zero { color: #F59E0B; }
            .th-badge { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; padding: 4px 10px; border-radius: 5px; min-width: 58px; text-align: center; }
            .th-badge.win { background: rgba(16,185,129,0.15); color: #10B981; border: 1px solid rgba(16,185,129,0.3); }
            .th-badge.loss { background: rgba(239,68,68,0.15); color: #EF4444; border: 1px solid rgba(239,68,68,0.3); }
            .th-badge.pending { background: rgba(245,158,11,0.15); color: #F59E0B; border: 1px solid rgba(245,158,11,0.3); }
            .th-count { color: #6B7280; font-size: 0.8rem; text-align: center; padding: 8px 0; }
            .th-count span { color: #00D4AA; font-weight: 700; }
        `;
        var old = window.parent.document.getElementById('sniper-theme');
        if (old) old.remove();
        var s = window.parent.document.createElement('style');
        s.id = 'sniper-theme';
        s.textContent = css;
        window.parent.document.head.appendChild(s);

        // Build styled overlay on popover buttons that contain bin card text
        var SIG_MAP = {'\u25cf BUY':'#10B981','\u25b2 TOP':'#8B5CF6','\u25c6 HOLD':'#F97316','\u25cb WAIT':'#F59E0B'};
        function styleBinCards() {
            var btns = window.parent.document.querySelectorAll('button');
            for (var i = 0; i < btns.length; i++) {
                var btn = btns[i], raw = btn.textContent || '';
                if (raw.indexOf('Model') === -1 || raw.indexOf('Edge') === -1) continue;
                btn.classList.add('bin-card-btn');
                if (btn.dataset.bcs) continue;
                btn.dataset.bcs = '1';

                var lines = raw.trim().split('\\n').map(function(l){return l.trim();});
                if (lines.length < 3) continue;

                // Parse line 1: bin name + optional signal
                var l1 = lines[0], binName = l1, badge = '';
                for (var sig in SIG_MAP) {
                    var idx = l1.indexOf(sig);
                    if (idx !== -1) {
                        binName = l1.substring(0, idx).trim();
                        var label = sig.substring(2);
                        badge = '<span class="bc-badge" style="background:'+SIG_MAP[sig]+'">'+label+'</span>';
                        break;
                    }
                }

                // Parse line 2/3 values
                var modelM = raw.match(/Model\\s+([\\d.]+%)/), marketM = raw.match(/Market\\s+([\\d.]+%)/);
                var edgeM = raw.match(/Edge\\s+([+\\-]?[\\d.]+%)/), stakeM = raw.match(/Stake\\s+(\\$[\\d,]+)/);
                var mv = modelM?modelM[1]:'', mkv = marketM?marketM[1]:'';
                var ev = edgeM?edgeM[1]:'', sv = stakeM?stakeM[1]:'\u2014';
                var en = parseFloat(ev)||0;
                var ec = en > 10 ? '#10B981' : en > 0 ? '#F59E0B' : '#EF4444';

                var ov = document.createElement('div');
                ov.className = 'bin-card-overlay';
                ov.innerHTML =
                    '<div class="bc-head"><span class="bc-bin">'+binName+'</span>'+badge+'</div>'+
                    '<div class="bc-grid">'+
                    '<div class="bc-row"><span class="bc-label">Model</span><span class="bc-val">'+mv+'</span></div>'+
                    '<div class="bc-row"><span class="bc-label">Market</span><span class="bc-val">'+mkv+'</span></div>'+
                    '<div class="bc-row"><span class="bc-label">Edge</span><span class="bc-val" style="color:'+ec+';font-weight:700">'+ev+'</span></div>'+
                    '<div class="bc-row"><span class="bc-label">Stake</span><span class="bc-val" style="color:#E0E0E0">'+sv+'</span></div>'+
                    '</div>';
                btn.appendChild(ov);
            }
        }
        // Build styled overlay on popover buttons for active positions
        function stylePosCards() {
            var btns = window.parent.document.querySelectorAll('button');
            for (var i = 0; i < btns.length; i++) {
                var btn = btns[i], raw = btn.textContent || '';
                if (raw.indexOf('Entry') === -1 || raw.indexOf('PnL') === -1 || raw.indexOf('POS') === -1) continue;
                btn.classList.add('pos-card-btn');
                if (btn.dataset.pcs) continue;
                btn.dataset.pcs = '1';

                // Parse position card button text
                var binM = raw.match(/POS\\s+(.+?)\\n/);
                var dateM = raw.match(/\\n(\\d{4}-\\d{2}-\\d{2})\\s+(.+?)\\n/);
                var entryM = raw.match(/Entry\\s+([\\d.]+%)/);
                var currM = raw.match(/Current\\s+([\\S]+)\\s+([\\d.]+%)/);
                var stakeM = raw.match(/Stake\\s+([\\d,]+)/);
                var pnlM = raw.match(/PnL\\s+([+\\-]?[\\d.]+)/);

                var binName = binM ? binM[1].trim() : '';
                var dateStr = dateM ? dateM[1] : '';
                var timeStr = dateM ? dateM[2].trim() : '';
                var entryV = entryM ? entryM[1] : '';
                var currDir = currM ? currM[1] : '';
                var currV = currM ? currM[2] : '';
                var stakeV = stakeM ? '$' + stakeM[1] : '';
                var pnlV = pnlM ? pnlM[1] : '';
                var pnlNum = parseFloat(pnlV) || 0;
                pnlV = (pnlNum >= 0 ? '+$' : '-$') + Math.abs(pnlNum).toFixed(2);
                var pnlColor = pnlNum >= 0 ? '#10B981' : '#EF4444';

                var ov = document.createElement('div');
                ov.className = 'pos-card-overlay';
                ov.innerHTML =
                    '<div class="pc-header">' +
                        '<div><div class="pc-bin">' + binName + '</div><div class="pc-date">' + dateStr + '</div></div>' +
                        '<div class="pc-time">' + timeStr + '</div>' +
                    '</div>' +
                    '<div class="pc-grid">' +
                        '<div class="pc-item"><div class="pc-lbl">Entry Price</div><div class="pc-val">' + entryV + '</div></div>' +
                        '<div class="pc-item"><div class="pc-lbl">Current Price</div><div class="pc-val">' + currDir + ' ' + currV + '</div></div>' +
                        '<div class="pc-item"><div class="pc-lbl">Stake</div><div class="pc-val">' + stakeV + '</div></div>' +
                        '<div class="pc-item"><div class="pc-lbl">P&L</div><div class="pc-val" style="color:' + pnlColor + '">' + pnlV + '</div></div>' +
                    '</div>';
                btn.appendChild(ov);
            }
        }

        styleBinCards();
        stylePosCards();
        var _t;
        new MutationObserver(function() {
            clearTimeout(_t);
            _t = setTimeout(function() {
                styleBinCards();
                stylePosCards();
            }, 150);
        }).observe(window.parent.document.body, {childList: true, subtree: true});

        // Remove loading overlay — this runs last, after all content is rendered
        var ov = window.parent.document.getElementById('eglc-loading-overlay');
        if (ov) {
            ov.style.transition = 'opacity 0.4s ease';
            ov.style.opacity = '0';
            setTimeout(function() { ov.remove(); }, 400);
        }
    })();
    </script>
    """, height=0)

    # Auto-start Discord bot if enabled
    if config.get("discord_bot_enabled", False) and not is_bot_online():
        try:
            run_bot_in_background()
        except Exception:
            pass

    # Send Discord status message AFTER rendering (global 5-min cooldown via file)
    if config.get("alert_on_refresh", True):
        _status_ts_file = os.path.join(DATA_DIR, ".last_status_alert")
        _send_status = False
        try:
            if os.path.exists(_status_ts_file):
                _last_ts = datetime.fromisoformat(open(_status_ts_file).read().strip())
                _send_status = (datetime.now() - _last_ts) >= timedelta(minutes=5)
            else:
                _send_status = True
        except Exception:
            _send_status = True

        if _send_status:
            try:
                trades = paper_data.get("trades", [])
                wins = sum(1 for t in trades if t.get("status") == "WIN")
                losses = sum(1 for t in trades if t.get("status") == "LOSS")
                pending = sum(1 for t in trades if t.get("status") == "PENDING")
                win_rate = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0
                bankroll = paper_data.get('bankroll', 0)
                bot_online = is_bot_online()

                status_msg = (
                    f"{config['mode']} | ${bankroll:,.0f} | "
                    f"{wins}W {losses}L ({win_rate:.0f}%) | "
                    f"{pending} open | "
                    f"Bot: {'Online' if bot_online else 'Offline'}"
                )
                alert_bot_status(
                    status="online" if bot_online else "offline",
                    bankroll=bankroll,
                    message=status_msg
                )
                with open(_status_ts_file, "w") as _f:
                    _f.write(datetime.now().isoformat())
            except Exception:
                pass


if __name__ == "__main__":
    main()

