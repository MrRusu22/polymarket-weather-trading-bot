"""
Discord Bot Runner - Keeps HeatSeeker bot online.
Can run standalone or be launched from the dashboard as a background thread.
"""

import asyncio
import discord
import json
import os
import sys
import threading
from datetime import datetime, timezone, time as dt_time, timedelta

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")
PAPER_TRADES_FILE = os.path.join(DATA_DIR, "paper_trades.json")
LIVE_SIGNALS_FILE = os.path.join(DATA_DIR, "live_signals.json")
ENGINE_LOG_FILE = os.path.join(DATA_DIR, "last_engine_run.log")

# Module-level reference so dashboard can check bot status
_bot_instance = None
_bot_thread = None

# Presence update interval (seconds)
PRESENCE_UPDATE_INTERVAL = 300  # 5 minutes


def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    return {}


def load_paper_trades():
    if os.path.exists(PAPER_TRADES_FILE):
        with open(PAPER_TRADES_FILE, "r") as f:
            return json.load(f)
    return {"bankroll": 0.0, "trades": []}


def load_live_signals():
    if os.path.exists(LIVE_SIGNALS_FILE):
        try:
            with open(LIVE_SIGNALS_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def get_stats():
    """Get current portfolio stats for display."""
    config = load_config()
    paper_data = load_paper_trades()
    trades = paper_data.get("trades", [])
    bankroll = paper_data.get("bankroll", 0)
    wins = sum(1 for t in trades if t.get("status") == "WIN")
    losses = sum(1 for t in trades if t.get("status") == "LOSS")
    pending = sum(1 for t in trades if t.get("status") == "PENDING")
    win_rate = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0
    mode = config.get("mode", "SIMULATION")
    initial = config.get("initial_bankroll", 1000)
    pnl = bankroll - initial
    return {
        "bankroll": bankroll, "wins": wins, "losses": losses,
        "pending": pending, "win_rate": win_rate, "mode": mode,
        "pnl": pnl, "initial": initial
    }


class HeatSeekerBot(discord.Client):
    """Discord bot with slash commands and auto-updating presence."""

    def __init__(self, guild_id: int):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.ready_flag = False
        self.guild_id = guild_id
        self.tree = discord.app_commands.CommandTree(self)
        self._register_commands()

    def _register_commands(self):

        # /balance - Portfolio overview
        @self.tree.command(name="balance", description="Show bot status and bankroll")
        async def balance(interaction: discord.Interaction):
            stats = get_stats()
            pnl_sign = "+" if stats["pnl"] >= 0 else ""
            embed = discord.Embed(
                title="HeatSeeker Status",
                color=0x10B981 if stats["pnl"] >= 0 else 0xEF4444,
                timestamp=datetime.now(timezone.utc)
            )
            embed.add_field(name="Mode", value=stats["mode"], inline=True)
            embed.add_field(name="Bankroll", value=f"${stats['bankroll']:,.2f}", inline=True)
            embed.add_field(name="P&L", value=f"{pnl_sign}${stats['pnl']:.2f}", inline=True)
            embed.add_field(name="Win Rate", value=f"{stats['win_rate']:.0f}%", inline=True)
            embed.add_field(name="Record", value=f"{stats['wins']}W / {stats['losses']}L", inline=True)
            embed.add_field(name="Open Trades", value=str(stats["pending"]), inline=True)
            embed.set_footer(text="HeatSeeker")
            await interaction.response.send_message(embed=embed, ephemeral=True)

        # /trades - Recent trade history
        @self.tree.command(name="trades", description="Show recent trades")
        async def trades(interaction: discord.Interaction):
            paper_data = load_paper_trades()
            all_trades = paper_data.get("trades", [])

            if not all_trades:
                await interaction.response.send_message("No trades yet.", ephemeral=True)
                return

            # Last 10 trades, most recent first
            recent = sorted(all_trades, key=lambda t: t.get("timestamp", ""), reverse=True)[:10]

            embed = discord.Embed(
                title="Recent Trades",
                color=0x3B82F6,
                timestamp=datetime.now(timezone.utc)
            )

            for t in recent:
                status = t.get("status", "?")
                emoji = {"WIN": "\u2705", "LOSS": "\u274c", "PENDING": "\u23f3"}.get(status, "\u2753")
                pnl = t.get("pnl", 0)
                pnl_text = f"${pnl:+.2f}" if status != "PENDING" else "pending"
                date = t.get("target_date", "?")
                bin_name = t.get("bin", "?")
                stake = t.get("stake", 0)
                embed.add_field(
                    name=f"{emoji} {bin_name} ({date})",
                    value=f"Stake: ${stake:.0f} | {pnl_text}",
                    inline=False
                )

            stats = get_stats()
            embed.set_footer(text=f"HeatSeeker | {stats['wins']}W {stats['losses']}L | Showing last {len(recent)}")
            await interaction.response.send_message(embed=embed, ephemeral=True)

        # /signals - Current live signals from last engine scan
        @self.tree.command(name="signals", description="Show current live trading signals")
        async def signals(interaction: discord.Interaction):
            sig_data = load_live_signals()

            if not sig_data or not sig_data.get("signals"):
                await interaction.response.send_message("No signals available. Run the engine first.", ephemeral=True)
                return

            scan_ts = sig_data.get("timestamp", "?")
            try:
                scan_dt = datetime.fromisoformat(scan_ts)
                scan_ago = datetime.now(timezone.utc) - scan_dt.replace(tzinfo=timezone.utc) if scan_dt.tzinfo is None else datetime.now(timezone.utc) - scan_dt
                mins = int(scan_ago.total_seconds() / 60)
                scan_text = f"{mins}m ago" if mins < 60 else f"{mins // 60}h {mins % 60}m ago"
            except Exception:
                scan_text = scan_ts

            embed = discord.Embed(
                title="Live Trading Signals",
                description=f"Last scan: {scan_text}",
                color=0x00D4AA,
                timestamp=datetime.now(timezone.utc)
            )

            for date_str, date_data in sig_data.get("signals", {}).items():
                preds = date_data.get("predictions", {})
                p50 = preds.get("p50", 0)

                # Group signals by actionable vs not
                sigs = date_data.get("signals", [])
                buy_sigs = [s for s in sigs if s.get("signal") in ("BUY", "ADD", "TOP")]
                block_sigs = [s for s in sigs if s.get("signal") in ("BLOCK", "HOLD", "WAIT")]

                lines = [f"**P50: {p50:.1f}\u00b0C**"]

                if buy_sigs:
                    for s in buy_sigs:
                        edge_pct = s.get("edge", 0) * 100
                        cap = s.get("max_capacity", 0)
                        cap_text = f" | Max: ${cap:.0f}" if cap > 0 else ""
                        lines.append(f"\u2705 **{s['signal']}** {s['bin']} | Edge: {edge_pct:+.1f}%{cap_text}")
                else:
                    lines.append("No actionable signals")

                if block_sigs:
                    blocked = ", ".join(s["bin"] for s in block_sigs[:3])
                    lines.append(f"\u26d4 Blocked: {blocked}")

                embed.add_field(
                    name=f"\U0001f4c5 {date_str}",
                    value="\n".join(lines),
                    inline=False
                )

            embed.set_footer(text="HeatSeeker")
            await interaction.response.send_message(embed=embed, ephemeral=True)

        # /forecast - Today's model forecast
        @self.tree.command(name="forecast", description="Show today's temperature forecast")
        async def forecast(interaction: discord.Interaction):
            sig_data = load_live_signals()

            if not sig_data or not sig_data.get("signals"):
                await interaction.response.send_message("No forecast available. Run the engine first.", ephemeral=True)
                return

            embed = discord.Embed(
                title="\U0001f321\ufe0f EGLC Temperature Forecast",
                color=0xF59E0B,
                timestamp=datetime.now(timezone.utc)
            )

            for date_str, date_data in sig_data.get("signals", {}).items():
                preds = date_data.get("predictions", {})
                p10 = preds.get("p10", 0)
                p50 = preds.get("p50", 0)
                p90 = preds.get("p90", 0)
                sigma = (p90 - p10) / 2.56 if p90 > p10 else 0

                today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                label = "TODAY" if date_str == today else date_str

                embed.add_field(
                    name=f"\U0001f4c5 {label}",
                    value=(
                        f"P10: {p10:.1f}\u00b0C | **P50: {p50:.1f}\u00b0C** | P90: {p90:.1f}\u00b0C\n"
                        f"\u03c3 = {sigma:.2f}\u00b0C | Range: {p90 - p10:.1f}\u00b0C"
                    ),
                    inline=False
                )

            embed.set_footer(text="HeatSeeker | London City Airport (EGLC)")
            await interaction.response.send_message(embed=embed, ephemeral=True)

        # /help - List all available commands
        @self.tree.command(name="help", description="Show all available commands")
        async def help_cmd(interaction: discord.Interaction):
            embed = discord.Embed(
                title="HeatSeeker Commands",
                description="All commands are private — only you see the response.",
                color=0x00D4AA,
                timestamp=datetime.now(timezone.utc)
            )
            embed.add_field(
                name="/balance",
                value="Portfolio overview — bankroll, P&L, win rate, open trades",
                inline=False
            )
            embed.add_field(
                name="/trades",
                value="Last 10 trades with status, stake, and P&L",
                inline=False
            )
            embed.add_field(
                name="/signals",
                value="Live trading signals from last engine scan — BUY/BLOCK/HOLD with edge and max bet",
                inline=False
            )
            embed.add_field(
                name="/forecast",
                value="Temperature forecast — P10/P50/P90 for today and upcoming days",
                inline=False
            )
            embed.add_field(
                name="/help",
                value="This message",
                inline=False
            )
            embed.set_footer(text="HeatSeeker | EGLC Temperature Trading Bot")
            await interaction.response.send_message(embed=embed, ephemeral=True)

    async def setup_hook(self):
        if self.guild_id:
            guild = discord.Object(id=self.guild_id)
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)

        # Schedule background loops
        self.loop.create_task(self._daily_summary_loop())
        self.loop.create_task(self._presence_loop())

    async def _presence_loop(self):
        """Update bot presence every 5 minutes with current stats."""
        await self.wait_until_ready()
        while not self.is_closed():
            await self._update_presence()
            await asyncio.sleep(PRESENCE_UPDATE_INTERVAL)

    async def _daily_summary_loop(self):
        """Send daily summary at 00:05 UTC."""
        await self.wait_until_ready()
        while not self.is_closed():
            now = datetime.now(timezone.utc)
            # Calculate seconds until next 00:05 UTC
            target = datetime.combine(
                now.date(), dt_time(0, 5), tzinfo=timezone.utc
            )
            if now >= target:
                target += timedelta(days=1)
            wait_seconds = (target - now).total_seconds()
            await asyncio.sleep(wait_seconds)

            # Send daily summary
            try:
                from src.alerts import alert_daily_summary
                stats = get_stats()
                alert_daily_summary(
                    bankroll=stats["bankroll"],
                    day_pnl=stats["pnl"],
                    signals_count=0,
                    trades_count=stats["wins"] + stats["losses"],
                    win_rate=stats["win_rate"]
                )
            except Exception as e:
                print(f"[BOT] Daily summary error: {e}")

    async def on_ready(self):
        if not self.ready_flag:
            self.ready_flag = True
            await self._update_presence()

            # Send startup alert
            try:
                from src.alerts import alert_bot_status
                stats = get_stats()
                alert_bot_status(
                    status="online",
                    bankroll=stats["bankroll"],
                    message=f"HeatSeeker is online | {stats['mode']} | {stats['wins']}W {stats['losses']}L"
                )
            except Exception:
                pass

    async def _update_presence(self):
        """Rotate bot presence between portfolio, signals, and forecast info."""
        try:
            stats = get_stats()
            sig_data = load_live_signals()

            # Determine bot status color
            if stats["pnl"] >= 0:
                bot_status = discord.Status.online      # Green = profitable
            elif stats["pnl"] > -50:
                bot_status = discord.Status.idle         # Yellow = small drawdown
            else:
                bot_status = discord.Status.dnd          # Red = significant loss

            # Count active BUY signals
            buy_count = 0
            if sig_data and sig_data.get("signals"):
                for date_data in sig_data.get("signals", {}).values():
                    for s in date_data.get("signals", []):
                        if s.get("signal") in ("BUY", "ADD", "TOP"):
                            buy_count += 1

            # Get forecast P50 for today
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            today_p50 = None
            if sig_data and sig_data.get("signals", {}).get(today_str):
                preds = sig_data["signals"][today_str].get("predictions", {})
                today_p50 = preds.get("p50")

            # Rotate between 3 display modes
            cycle = getattr(self, '_presence_cycle', 0)
            self._presence_cycle = (cycle + 1) % 3

            if cycle == 0:
                # Portfolio view
                pnl_sign = "+" if stats["pnl"] >= 0 else ""
                activity = discord.Activity(
                    type=discord.ActivityType.watching,
                    name=f"${stats['bankroll']:,.0f} ({pnl_sign}${stats['pnl']:.0f}) | {stats['wins']}W {stats['losses']}L"
                )
            elif cycle == 1:
                # Signals view
                if buy_count > 0:
                    activity = discord.Activity(
                        type=discord.ActivityType.competing,
                        name=f"{buy_count} active signal{'s' if buy_count != 1 else ''} | {stats['pending']} open trades"
                    )
                else:
                    activity = discord.Activity(
                        type=discord.ActivityType.listening,
                        name=f"markets | {stats['pending']} open trades"
                    )
            else:
                # Forecast view
                if today_p50 is not None:
                    activity = discord.Activity(
                        type=discord.ActivityType.watching,
                        name=f"EGLC {today_p50:.1f}\u00b0C forecast | /help"
                    )
                else:
                    activity = discord.Activity(
                        type=discord.ActivityType.watching,
                        name=f"${stats['bankroll']:,.0f} | /help for commands"
                    )

            await self.change_presence(activity=activity, status=bot_status)
        except Exception:
            pass

    async def on_error(self, event, *args, **kwargs):
        print(f"[BOT] Error in {event}: {sys.exc_info()[1]}")


def run_bot_in_background():
    """Start the Discord bot in a background daemon thread. Safe to call from Streamlit."""
    global _bot_instance, _bot_thread

    # Don't start twice
    if _bot_thread is not None and _bot_thread.is_alive():
        return True

    config = load_config()
    bot_token = config.get("discord_bot_token", "")
    guild_id_str = config.get("discord_guild_id", "")

    if not bot_token or not guild_id_str:
        return False

    try:
        guild_id = int(guild_id_str)
    except ValueError:
        return False

    def _run():
        global _bot_instance
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _bot_instance = HeatSeekerBot(guild_id=guild_id)
        try:
            _bot_instance.run(bot_token, log_handler=None)
        except Exception as e:
            print(f"[BOT] Stopped: {e}")
        finally:
            _bot_instance = None

    _bot_thread = threading.Thread(target=_run, daemon=True, name="discord-bot")
    _bot_thread.start()
    return True


def stop_bot():
    """Stop the Discord bot gracefully."""
    global _bot_instance, _bot_thread
    if _bot_instance and not _bot_instance.is_closed():
        # Schedule close on the bot's event loop
        asyncio.run_coroutine_threadsafe(_bot_instance.close(), _bot_instance.loop)

        # Send offline alert
        try:
            from src.alerts import alert_bot_status
            alert_bot_status(status="offline", message="HeatSeeker bot shutting down")
        except Exception:
            pass

    _bot_thread = None
    _bot_instance = None


def is_bot_online():
    """Check if the Discord bot is currently connected."""
    return (
        _bot_instance is not None
        and _bot_thread is not None
        and _bot_thread.is_alive()
        and getattr(_bot_instance, 'ready_flag', False)
    )


def main():
    """Standalone entry point."""
    config = load_config()
    bot_token = config.get("discord_bot_token", "")
    guild_id_str = config.get("discord_guild_id", "")

    if not bot_token:
        print("Error: discord_bot_token not configured")
        return
    if not guild_id_str:
        print("Error: discord_guild_id not configured")
        return

    try:
        guild_id = int(guild_id_str)
    except ValueError:
        print("Error: discord_guild_id must be a number")
        return

    bot = HeatSeekerBot(guild_id=guild_id)
    print("HeatSeeker Discord Bot starting...")

    try:
        bot.run(bot_token)
    except discord.errors.LoginFailure:
        print("Login failed: Invalid bot token")
    except KeyboardInterrupt:
        print("Bot stopped")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
