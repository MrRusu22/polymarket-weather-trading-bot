"""
EGLC HeatSeeker - Alerts Module
Supports both Telegram and Discord notifications.
Configurable channels for different notification types.
"""

import json
import os
import requests
from datetime import datetime
from typing import Optional, Tuple

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")


def load_config() -> dict:
    """Load config file."""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    return {}


def save_config(config: dict):
    """Save config file."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)


# =============================================================================
# TELEGRAM
# =============================================================================

def send_telegram_message(message: str, chat_id: str = None, parse_mode: str = "HTML") -> bool:
    """
    Send a message via Telegram bot.

    Args:
        message: The message to send
        chat_id: Override chat ID (uses config default if None)
        parse_mode: HTML or Markdown

    Returns True if successful.
    """
    config = load_config()

    bot_token = config.get("telegram_bot_token", "")
    if chat_id is None:
        chat_id = config.get("telegram_chat_id", "")

    if not bot_token or not chat_id:
        return False

    try:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": message,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True
        }

        response = requests.post(url, json=payload, timeout=10)
        return response.status_code == 200

    except Exception as e:
        print(f"[TELEGRAM] Error: {e}")
        return False


def test_telegram_connection() -> Tuple[bool, str]:
    """Test Telegram connection."""
    config = load_config()

    bot_token = config.get("telegram_bot_token", "")
    chat_id = config.get("telegram_chat_id", "")

    if not bot_token:
        return False, "Bot token not configured"
    if not chat_id:
        return False, "Chat ID not configured"

    try:
        # Get bot info
        url = f"https://api.telegram.org/bot{bot_token}/getMe"
        response = requests.get(url, timeout=10)

        if response.status_code != 200:
            return False, f"Invalid bot token"

        bot_info = response.json()
        bot_name = bot_info.get("result", {}).get("username", "Unknown")

        # Send test message
        test_msg = f"🔔 <b>HeatSeeker Connected!</b>\n\nBot: @{bot_name}\nTime: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}"

        if send_telegram_message(test_msg):
            return True, f"Connected to @{bot_name}"
        else:
            return False, "Failed to send test message"

    except Exception as e:
        return False, f"Error: {str(e)}"


# =============================================================================
# DISCORD - HYBRID MODE (Webhook + Bot Token)
# =============================================================================

def send_discord_message(message: str, webhook_url: str = None, channel_id: str = None, embed: dict = None) -> bool:
    """
    Send a message via Discord (webhook or bot token).

    Args:
        message: Plain text message (used if no embed)
        webhook_url: Discord webhook URL (uses config default if None)
        channel_id: Channel ID for bot token mode (uses config default if None)
        embed: Discord embed object for rich formatting

    Returns True if successful.
    """
    config = load_config()
    
    # Determine which method to use
    use_bot_token = config.get("discord_use_bot_token", False)
    
    if use_bot_token:
        if channel_id is None:
            channel_id = config.get("discord_channel_id", "")
        
        if not channel_id:
            return False
        
        return _send_discord_via_bot(channel_id, message, embed)
    else:
        if webhook_url is None:
            webhook_url = config.get("discord_webhook_url", "")
        
        if not webhook_url:
            return False
        
        return _send_discord_via_webhook(webhook_url, message, embed)


def _send_discord_via_webhook(webhook_url: str, message: str = None, embed: dict = None) -> bool:
    """Send message via Discord webhook (simple HTTP POST)."""
    try:
        payload = {}

        if embed:
            payload["embeds"] = [embed]
        else:
            payload["content"] = message

        response = requests.post(webhook_url, json=payload, timeout=10)
        return response.status_code in [200, 204]

    except Exception as e:
        print(f"[DISCORD WEBHOOK] Error: {e}")
        return False


def _send_discord_via_bot(channel_id: str, message: str = None, embed: dict = None) -> bool:
    """Send message via Discord bot token (API authentication)."""
    config = load_config()
    bot_token = config.get("discord_bot_token", "")
    
    if not bot_token:
        return False
    
    try:
        url = f"https://discord.com/api/v10/channels/{channel_id}/messages"
        headers = {
            "Authorization": f"Bot {bot_token}",
            "Content-Type": "application/json"
        }
        
        payload = {}
        if embed:
            payload["embeds"] = [embed]
        if message:
            payload["content"] = message
        
        if not payload:
            return False
        
        response = requests.post(url, json=payload, headers=headers, timeout=10)
        
        if response.status_code not in [200, 201]:
            error_detail = response.text
            print(f"[DISCORD BOT] API Error {response.status_code}: {error_detail}")
            return False
        
        return True

    except Exception as e:
        print(f"[DISCORD BOT] Error: {e}")
        return False


def create_discord_embed(
    title: str,
    description: str,
    color: int = 0x00D4AA,  # Teal
    fields: list = None,
    footer: str = None
) -> dict:
    """Create a Discord embed object."""
    embed = {
        "title": title,
        "description": description,
        "color": color,
        "timestamp": datetime.utcnow().isoformat()
    }

    if fields:
        # Discord rejects empty field values — ensure all are non-empty strings
        safe_fields = []
        for f in fields:
            val = f.get("value")
            if val is None or str(val).strip() == "":
                val = "—"
            safe_fields.append({**f, "value": str(val)})
        embed["fields"] = safe_fields

    if footer:
        embed["footer"] = {"text": footer}

    return embed


def test_discord_connection() -> Tuple[bool, str]:
    """Test Discord connection (webhook or bot token)."""
    config = load_config()
    use_bot_token = config.get("discord_use_bot_token", False)
    
    if use_bot_token:
        return _test_discord_bot()
    else:
        return _test_discord_webhook()


def _test_discord_webhook() -> Tuple[bool, str]:
    """Test Discord webhook connection."""
    config = load_config()
    webhook_url = config.get("discord_webhook_url", "")

    if not webhook_url:
        return False, "Webhook URL not configured"

    try:
        embed = create_discord_embed(
            title="🔔 HeatSeeker Connected!",
            description="Discord alerts are now active (Webhook mode).",
            color=0x10B981,  # Green
            footer=f"Test at {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}"
        )

        if send_discord_message(None, webhook_url=webhook_url, embed=embed):
            return True, "Webhook connected successfully"
        else:
            return False, "Failed to send test message"

    except Exception as e:
        return False, f"Error: {str(e)}"


def _test_discord_bot() -> Tuple[bool, str]:
    """Test Discord bot token connection."""
    config = load_config()
    bot_token = config.get("discord_bot_token", "")
    channel_id = config.get("discord_channel_id", "")

    if not bot_token:
        return False, "Bot token not configured"
    if not channel_id:
        return False, "Channel ID not configured"

    try:
        # Test bot token validity by getting bot info
        url = "https://discord.com/api/v10/users/@me"
        headers = {"Authorization": f"Bot {bot_token}"}
        
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code != 200:
            if response.status_code == 401:
                return False, "Invalid bot token (401 Unauthorized)"
            return False, f"Bot token error ({response.status_code})"
        
        bot_info = response.json()
        bot_name = bot_info.get("username", "Unknown")

        # Send test message to channel
        embed = create_discord_embed(
            title="🔔 HeatSeeker Connected!",
            description=f"Discord alerts active via bot `{bot_name}` (Bot Token mode).",
            color=0x10B981,  # Green
            footer=f"Test at {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}"
        )

        if send_discord_message(None, channel_id=channel_id, embed=embed):
            return True, f"Bot @{bot_name} connected successfully"
        else:
            return False, "Failed to send test message to channel"

    except Exception as e:
        return False, f"Error: {str(e)}"


# =============================================================================
# UNIFIED ALERT FUNCTIONS
# =============================================================================

def get_alert_platform() -> str:
    """Get the configured alert platform (telegram or discord)."""
    config = load_config()
    return config.get("alert_platform", "telegram")


def get_channel_for_type(alert_type: str) -> str:
    """
    Get the channel/chat ID for a specific alert type.

    alert_type: 'signals', 'trades', 'status', 'markets', 'all'
    """
    config = load_config()
    channels = config.get("alert_channels", {})

    # Return specific channel or fall back to 'all' channel
    return channels.get(alert_type) or channels.get("all", "")


def send_alert(
    message: str,
    alert_type: str = "all",
    embed: dict = None,
    title: str = None
) -> bool:
    """
    Send an alert using the configured platform.

    Args:
        message: The message content
        alert_type: 'signals', 'trades', 'status', 'markets', 'all'
        embed: Discord embed (ignored for Telegram)
        title: Title for auto-generated Discord embed

    Returns True if successful.
    """
    config = load_config()

    if not config.get("alerts_enabled", False):
        return False

    platform = get_alert_platform()

    if platform == "discord":
        use_bot_token = config.get("discord_use_bot_token", False)
        
        if use_bot_token:
            # Bot token mode - get channel ID
            channel_id = get_channel_for_type(alert_type)
            if not channel_id:
                channel_id = config.get("discord_channel_id", "")

            if embed:
                return send_discord_message(None, channel_id=channel_id, embed=embed)
            elif title:
                embed = create_discord_embed(title=title, description=message)
                return send_discord_message(None, channel_id=channel_id, embed=embed)
            else:
                return send_discord_message(message, channel_id=channel_id)
        else:
            # Webhook mode
            webhook_url = get_channel_for_type(alert_type)
            if not webhook_url:
                webhook_url = config.get("discord_webhook_url", "")

            if embed:
                return send_discord_message(None, webhook_url=webhook_url, embed=embed)
            elif title:
                embed = create_discord_embed(title=title, description=message)
                return send_discord_message(None, webhook_url=webhook_url, embed=embed)
            else:
                return send_discord_message(message, webhook_url=webhook_url)

    else:  # telegram
        chat_id = get_channel_for_type(alert_type)
        if not chat_id:
            chat_id = config.get("telegram_chat_id", "")

        return send_telegram_message(message, chat_id=chat_id)


# =============================================================================
# SPECIFIC ALERT TYPES
# =============================================================================

def alert_signal_detected(
    date: str,
    bin_name: str,
    model_prob: float,
    market_price: float,
    edge: float,
    stake: float
) -> bool:
    """Send alert when a BUY signal is detected."""
    config = load_config()

    if not config.get("alert_on_signal", True):
        return False

    edge_pct = edge * 100
    model_pct = model_prob * 100
    market_pct = market_price * 100

    platform = get_alert_platform()

    if platform == "discord":
        embed = create_discord_embed(
            title="🎯 SIGNAL DETECTED",
            description=f"New trading opportunity found",
            color=0x3B82F6,  # Blue
            fields=[
                {"name": "📅 Date", "value": date, "inline": True},
                {"name": "🌡️ Bin", "value": bin_name, "inline": True},
                {"name": "💵 Stake", "value": f"${stake:.0f}", "inline": True},
                {"name": "📊 Model", "value": f"{model_pct:.1f}%", "inline": True},
                {"name": "💰 Market", "value": f"{market_pct:.1f}%", "inline": True},
                {"name": "⚡ Edge", "value": f"+{edge_pct:.1f}%", "inline": True},
            ],
            footer="HeatSeeker"
        )
        return send_alert(None, alert_type="signals", embed=embed)

    else:  # telegram
        message = f"""
🎯 <b>SIGNAL DETECTED</b>

📅 <b>Date:</b> {date}
🌡️ <b>Bin:</b> {bin_name}

📊 <b>Model:</b> {model_pct:.1f}%
💰 <b>Market:</b> {market_pct:.1f}%
⚡ <b>Edge:</b> +{edge_pct:.1f}%

💵 <b>Stake:</b> ${stake:.0f}

<i>HeatSeeker • {datetime.now().strftime('%H:%M UTC')}</i>
"""
        return send_alert(message.strip(), alert_type="signals")


def alert_trade_placed(
    date: str,
    bin_name: str,
    stake: float,
    edge: float,
    is_live: bool = False
) -> bool:
    """Send alert when a trade is placed."""
    config = load_config()

    if not config.get("alert_on_trade", True):
        return False

    mode = "🔴 LIVE" if is_live else "📝 PAPER"
    edge_pct = edge * 100

    platform = get_alert_platform()

    if platform == "discord":
        color = 0xEF4444 if is_live else 0x10B981  # Red for live, green for paper
        embed = create_discord_embed(
            title=f"✅ TRADE PLACED {mode}",
            description=f"Position opened on {bin_name}",
            color=color,
            fields=[
                {"name": "📅 Date", "value": date, "inline": True},
                {"name": "🌡️ Bin", "value": bin_name, "inline": True},
                {"name": "💵 Stake", "value": f"${stake:.0f}", "inline": True},
                {"name": "⚡ Edge", "value": f"+{edge_pct:.1f}%", "inline": True},
            ],
            footer="HeatSeeker"
        )
        return send_alert(None, alert_type="trades", embed=embed)

    else:  # telegram
        message = f"""
✅ <b>TRADE PLACED</b> {mode}

📅 <b>Date:</b> {date}
🌡️ <b>Bin:</b> {bin_name}
💵 <b>Stake:</b> ${stake:.0f}
⚡ <b>Edge:</b> +{edge_pct:.1f}%

<i>HeatSeeker • {datetime.now().strftime('%H:%M UTC')}</i>
"""
        return send_alert(message.strip(), alert_type="trades")


def alert_trade_resolved(
    trade_id: int,
    date: str,
    bin_name: str,
    status: str,
    pnl: float,
    actual_temp: float
) -> bool:
    """Send alert when a trade is resolved."""
    config = load_config()

    if not config.get("alert_on_resolution", True):
        return False

    is_win = status == "WIN"
    pnl_sign = "+" if pnl >= 0 else ""
    temp_display = f"{actual_temp:.0f}°C" if actual_temp is not None else "N/A"

    platform = get_alert_platform()

    if platform == "discord":
        color = 0x10B981 if is_win else 0xEF4444  # Green for win, red for loss
        emoji = "🎉" if is_win else "😔"
        embed = create_discord_embed(
            title=f"{emoji} TRADE RESOLVED: {status}",
            description=f"Trade #{trade_id} has been settled",
            color=color,
            fields=[
                {"name": "📅 Date", "value": date, "inline": True},
                {"name": "🌡️ Bet", "value": bin_name, "inline": True},
                {"name": "🌡️ Actual", "value": temp_display, "inline": True},
                {"name": "💵 P&L", "value": f"{pnl_sign}${pnl:.2f}", "inline": True},
            ],
            footer="HeatSeeker"
        )
        return send_alert(None, alert_type="trades", embed=embed)

    else:  # telegram
        emoji = "🎉" if is_win else "😔"
        message = f"""
{emoji} <b>TRADE RESOLVED: {status}</b>

📅 <b>Date:</b> {date}
🌡️ <b>Bet:</b> {bin_name}
🌡️ <b>Actual:</b> {temp_display}

💵 <b>P&L:</b> {pnl_sign}${pnl:.2f}

<i>Trade #{trade_id} • HeatSeeker</i>
"""
        return send_alert(message.strip(), alert_type="trades")


def alert_bot_status(
    status: str,
    bankroll: float = None,
    message: str = None
) -> bool:
    """Send bot status alert (startup, shutdown, errors)."""
    config = load_config()

    platform = get_alert_platform()

    status_emoji = {
        "online": "🟢",
        "offline": "🔴",
        "error": "⚠️",
        "warning": "🟡"
    }.get(status.lower(), "ℹ️")

    if platform == "discord":
        color = {
            "online": 0x10B981,
            "offline": 0x6B7280,
            "error": 0xEF4444,
            "warning": 0xF59E0B
        }.get(status.lower(), 0x3B82F6)

        fields = []
        if bankroll is not None:
            fields.append({"name": "💰 Bankroll", "value": f"${bankroll:,.2f}", "inline": True})

        embed = create_discord_embed(
            title=f"{status_emoji} Bot {status.upper()}",
            description=message or f"HeatSeeker is now {status}",
            color=color,
            fields=fields if fields else None,
            footer=datetime.now().strftime('%Y-%m-%d %H:%M UTC')
        )
        return send_alert(None, alert_type="status", embed=embed)

    else:  # telegram
        msg = f"""
{status_emoji} <b>Bot {status.upper()}</b>

{message or f"HeatSeeker is now {status}"}
"""
        if bankroll is not None:
            msg += f"\n💰 <b>Bankroll:</b> ${bankroll:,.2f}"

        msg += f"\n\n<i>{datetime.now().strftime('%Y-%m-%d %H:%M UTC')}</i>"

        return send_alert(msg.strip(), alert_type="status")


def get_status_message(dashboard_status: str = None, discord_status: str = None, bankroll: float = None, extra: dict = None) -> str:
    """Generate a unified status message for dashboard and Discord bot."""
    config = load_config()
    platform = get_alert_platform()
    status_lines = []
    if discord_status:
        status_lines.append(f"🤖 <b>Discord Bot:</b> {discord_status}")
    if dashboard_status:
        status_lines.append(f"🖥️ <b>Dashboard:</b> {dashboard_status}")
    if bankroll is not None:
        status_lines.append(f"💰 <b>Bankroll:</b> ${bankroll:,.2f}")
    if extra:
        for k, v in extra.items():
            status_lines.append(f"{k}: {v}")
    status_lines.append(f"<i>HeatSeeker • {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}</i>")
    return "\n".join(status_lines)

def alert_market_open(
    date: str,
    bins: list,
    predictions: dict = None
) -> bool:
    """Send alert when a new market is first scanned with prices available."""
    config = load_config()

    platform = get_alert_platform()
    bin_list = ", ".join(bins[:8])
    if len(bins) > 8:
        bin_list += f" (+{len(bins) - 8} more)"

    pred_text = ""
    if predictions:
        pred_text = f"P10: {predictions.get('p10', 0):.1f}°C | P50: {predictions.get('p50', 0):.1f}°C | P90: {predictions.get('p90', 0):.1f}°C"

    if platform == "discord":
        fields = [
            {"name": "📅 Date", "value": str(date) or "N/A", "inline": True},
            {"name": "🎰 Bins", "value": str(len(bins)) if bins else "0", "inline": True},
        ]
        if pred_text:
            fields.append({"name": "🌡️ Model Forecast", "value": pred_text, "inline": False})
        if bin_list:
            fields.append({"name": "📊 Available Bins", "value": bin_list, "inline": False})

        embed = create_discord_embed(
            title="📈 MARKET OPEN",
            description=f"New temperature market available for {date}",
            color=0x3B82F6,
            fields=fields,
            footer="HeatSeeker"
        )
        # Send to #markets channel
        send_alert(None, alert_type="markets", embed=embed)
        # Also send to #general (small delay to avoid rate limit)
        import time
        time.sleep(0.5)
        send_alert(None, alert_type="all", embed=embed)
        return True

    else:
        message = f"""
📈 <b>MARKET OPEN</b>

📅 <b>Date:</b> {date}
🎰 <b>Bins:</b> {len(bins)}
"""
        if pred_text:
            message += f"🌡️ <b>Forecast:</b> {pred_text}\n"
        message += f"📊 <b>Available:</b> {bin_list}\n"
        message += f"\n<i>HeatSeeker • {datetime.now().strftime('%H:%M UTC')}</i>"
        return send_alert(message.strip(), alert_type="markets")


def alert_market_resolved(
    date: str,
    winning_bin: str,
    actual_temp: float = None,
    trades_summary: dict = None
) -> bool:
    """Send alert when a market resolves with results and stats."""
    config = load_config()

    platform = get_alert_platform()
    temp_display = f"{actual_temp:.1f}°C" if actual_temp is not None else "N/A"

    # Build trades summary
    summary_text = "No trades on this market"
    total_pnl = 0.0
    if trades_summary:
        wins = trades_summary.get("wins", 0)
        losses = trades_summary.get("losses", 0)
        total_pnl = trades_summary.get("pnl", 0.0)
        pnl_sign = "+" if total_pnl >= 0 else ""
        summary_text = f"{wins}W / {losses}L | {pnl_sign}${total_pnl:.2f}"

    if platform == "discord":
        color = 0x10B981 if total_pnl >= 0 else 0xEF4444
        emoji = "🎉" if total_pnl >= 0 else "📉"
        fields = [
            {"name": "📅 Date", "value": date, "inline": True},
            {"name": "🏆 Winner", "value": winning_bin, "inline": True},
            {"name": "🌡️ Actual Temp", "value": temp_display, "inline": True},
            {"name": "📊 Our Trades", "value": summary_text, "inline": False},
        ]

        embed = create_discord_embed(
            title=f"{emoji} MARKET RESOLVED",
            description=f"Temperature market for {date} has settled",
            color=color,
            fields=fields,
            footer="HeatSeeker"
        )
        return send_alert(None, alert_type="markets", embed=embed)

    else:
        emoji = "🎉" if total_pnl >= 0 else "📉"
        message = f"""
{emoji} <b>MARKET RESOLVED</b>

📅 <b>Date:</b> {date}
🏆 <b>Winner:</b> {winning_bin}
🌡️ <b>Actual Temp:</b> {temp_display}

📊 <b>Our Trades:</b> {summary_text}

<i>HeatSeeker • {datetime.now().strftime('%H:%M UTC')}</i>
"""
        return send_alert(message.strip(), alert_type="markets")


def alert_daily_summary(
    bankroll: float,
    day_pnl: float,
    signals_count: int,
    trades_count: int,
    win_rate: float = None
) -> bool:
    """Send daily summary alert."""
    config = load_config()

    pnl_sign = "+" if day_pnl >= 0 else ""
    pnl_emoji = "📈" if day_pnl >= 0 else "📉"

    platform = get_alert_platform()

    if platform == "discord":
        color = 0x10B981 if day_pnl >= 0 else 0xEF4444
        fields = [
            {"name": "💰 Bankroll", "value": f"${bankroll:,.2f}", "inline": True},
            {"name": f"{pnl_emoji} Today's P&L", "value": f"{pnl_sign}${day_pnl:.2f}", "inline": True},
            {"name": "🎯 Signals", "value": str(signals_count), "inline": True},
            {"name": "📝 Trades", "value": str(trades_count), "inline": True},
        ]
        if win_rate is not None:
            fields.append({"name": "🎯 Win Rate", "value": f"{win_rate:.1f}%", "inline": True})

        embed = create_discord_embed(
            title="📊 DAILY SUMMARY",
            description=datetime.now().strftime('%A, %B %d, %Y'),
            color=color,
            fields=fields,
            footer="HeatSeeker"
        )
        return send_alert(None, alert_type="status", embed=embed)

    else:  # telegram
        message = f"""
📊 <b>DAILY SUMMARY</b>

💰 <b>Bankroll:</b> ${bankroll:,.2f}
{pnl_emoji} <b>Today's P&L:</b> {pnl_sign}${day_pnl:.2f}

🎯 <b>Signals:</b> {signals_count}
📝 <b>Trades:</b> {trades_count}
"""
        if win_rate is not None:
            message += f"🎯 <b>Win Rate:</b> {win_rate:.1f}%\n"

        message += f"\n<i>HeatSeeker • {datetime.now().strftime('%Y-%m-%d')}</i>"

        return send_alert(message.strip(), alert_type="status")


# =============================================================================
# CLI TESTING
# =============================================================================

if __name__ == "__main__":
    import sys

    print("HeatSeeker - Alert System Test")
    print("=" * 40)

    config = load_config()
    platform = config.get("alert_platform", "telegram")
    print(f"Platform: {platform}")
    print(f"Alerts enabled: {config.get('alerts_enabled', False)}")

    if len(sys.argv) > 1:
        if sys.argv[1] == "telegram":
            success, msg = test_telegram_connection()
            print(f"Telegram: {'✓' if success else '✗'} {msg}")
        elif sys.argv[1] == "discord":
            success, msg = test_discord_connection()
            print(f"Discord: {'✓' if success else '✗'} {msg}")
    else:
        print("\nUsage: python -m src.alerts [telegram|discord]")
