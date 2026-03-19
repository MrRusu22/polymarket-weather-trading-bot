"""
EGLC HeatSeeker - Live Trading Module
Executes real trades on Polymarket using py-clob-client.

IMPORTANT: This module handles real money. Use with caution.
Test thoroughly in simulation mode before enabling live trading.
"""

TRADING_DISABLED = True
TRADING_DISABLED_MSG = "Live trading is disabled."

import json
import os
from datetime import datetime, timezone
from typing import Optional, Tuple

# Polymarket CLOB client (install with: pip install py-clob-client)
try:
    from py_clob_client.client import ClobClient
    from py_clob_client.clob_types import (
        ApiCreds, OrderArgs, MarketOrderArgs, OrderType,
        BalanceAllowanceParams, AssetType
    )
    CLOB_AVAILABLE = True
except ImportError:
    CLOB_AVAILABLE = False
    print("[WARN] py-clob-client not installed. Run: pip install py-clob-client")

from src.alerts import alert_trade_placed

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")
LIVE_TRADES_FILE = os.path.join(DATA_DIR, "live_trades.json")

# Polymarket API endpoints
POLYMARKET_HOST = "https://clob.polymarket.com"


def load_config() -> dict:
    """Load config file."""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    return {}


def get_clob_client() -> Optional[object]:
    """
    Initialize and return Polymarket CLOB client (Level 2 auth).

    Requires:
      - polymarket_private_key (Ethereum wallet private key for signing)

    API creds (key/secret/passphrase) are auto-derived from the private key.
    Returns None if not configured or unavailable.
    """
    if TRADING_DISABLED:
        print(f"[LIVE] {TRADING_DISABLED_MSG}")
        return None

    if not CLOB_AVAILABLE:
        return None

    config = load_config()

    private_key = config.get("polymarket_private_key", "")

    if not private_key:
        print("[LIVE] Polymarket private key not configured")
        return None

    try:
        signature_type = config.get("polymarket_signature_type", 0)
        funder = config.get("polymarket_funder", "") or None

        # Level 1: host + chain_id + private key (for signing orders)
        # signature_type: 0 = EOA (regular wallet), 1 = Polymarket proxy wallet
        # funder: proxy wallet address that holds the funds (required if sig_type=1)
        client = ClobClient(
            host=POLYMARKET_HOST,
            key=private_key,
            chain_id=137,  # Polygon mainnet
            signature_type=signature_type,
            funder=funder,
        )

        # Level 2: derive API creds from private key (ensures they always match)
        creds = client.create_or_derive_api_creds()
        if not creds:
            print("[LIVE] Failed to derive API credentials from private key")
            return None
        client.set_api_creds(creds)

        return client

    except Exception as e:
        print(f"[LIVE] Failed to initialize CLOB client: {e}")
        return None


def check_balance(client) -> Tuple[bool, float]:
    """
    Check USDC collateral balance on Polymarket.
    Returns (success, balance_in_usdc)
    """
    try:
        params = BalanceAllowanceParams(asset_type=AssetType.COLLATERAL)
        result = client.get_balance_allowance(params)
        # Result contains 'balance' as a string in wei (6 decimals for USDC)
        balance_raw = result.get("balance", "0")
        # The balance is returned as a string representing the amount
        usdc_balance = float(balance_raw) / 1e6 if isinstance(balance_raw, str) and len(balance_raw) > 6 else float(balance_raw)
        return True, usdc_balance

    except Exception as e:
        print(f"[LIVE] Failed to get balance: {e}")
        return False, 0.0


def place_limit_order(
    client,
    token_id: str,
    side: str,
    size: float,
    price: float,
) -> Tuple[bool, str, dict]:
    """
    Place a GTC limit order on Polymarket.

    Args:
        client: ClobClient instance
        token_id: The token ID to trade
        side: "BUY" or "SELL"
        size: Number of shares
        price: Limit price per share (0-1)

    Returns:
        (success, order_id, order_details)
    """
    try:
        # Round price to valid tick size
        tick_size = client.get_tick_size(token_id)
        if tick_size:
            tick = float(tick_size)
            price = round(round(price / tick) * tick, 4)

        order_args = OrderArgs(
            token_id=token_id,
            price=price,
            size=size,
            side=side,
        )

        # Create, sign, and post
        signed_order = client.create_order(order_args)
        result = client.post_order(signed_order, orderType=OrderType.GTC)

        if result.get("success"):
            order_id = result.get("orderID", "")
            return True, order_id, result
        else:
            return False, "", result

    except Exception as e:
        return False, "", {"error": str(e)}


def place_market_order(
    client,
    token_id: str,
    side: str,
    amount: float,
) -> Tuple[bool, str, dict]:
    """
    Place a FOK market order on Polymarket.

    Args:
        client: ClobClient instance
        token_id: The token ID to trade
        side: "BUY" or "SELL"
        amount: Amount in USDC to spend (for BUY) or shares to sell

    Returns:
        (success, order_id, order_details)
    """
    try:
        market_args = MarketOrderArgs(
            token_id=token_id,
            amount=amount,
            side=side,
        )

        signed_order = client.create_market_order(market_args)
        result = client.post_order(signed_order, orderType=OrderType.FOK)

        if result.get("success"):
            order_id = result.get("orderID", "")
            return True, order_id, result
        else:
            return False, "", result

    except Exception as e:
        return False, "", {"error": str(e)}


def check_order_status(client, order_id: str) -> dict:
    """Check the status of a placed order."""
    try:
        order = client.get_order(order_id)
        return {
            "order_id": order_id,
            "status": order.get("status", "UNKNOWN"),
            "size_matched": float(order.get("size_matched", 0)),
            "original_size": float(order.get("original_size", 0)),
            "price": float(order.get("price", 0)),
            "raw": order
        }
    except Exception as e:
        return {"order_id": order_id, "status": "ERROR", "error": str(e)}


def execute_live_trade(
    token_id: str,
    outcome: str,
    amount: float,
    price: float,
    edge: float,
    target_date: str
) -> dict:
    """
    Execute a live trade on Polymarket.

    Uses a limit order at (price + 2% slippage buffer) to ensure fill
    while capping maximum cost.

    Args:
        token_id: Polymarket token ID for the outcome
        outcome: Human-readable outcome (e.g., "7°C")
        amount: Amount to bet in USDC
        price: Current market price (0-1)
        edge: Calculated edge (model - market)
        target_date: The weather date being bet on

    Returns:
        Trade result dict with success, order_id, fill status
    """
    config = load_config()

    if TRADING_DISABLED:
        return {"success": False, "reason": TRADING_DISABLED_MSG}

    # Safety gate: only execute in LIVE mode
    if config.get("mode", "SIMULATION") != "LIVE":
        return {
            "success": False,
            "reason": "Not in LIVE mode",
            "mode": config.get("mode", "SIMULATION")
        }

    if not token_id:
        return {"success": False, "reason": "No token_id provided"}

    # Initialize client
    client = get_clob_client()
    if not client:
        return {"success": False, "reason": "CLOB client not available — check credentials"}

    # Check balance
    has_balance, balance = check_balance(client)
    if not has_balance:
        return {"success": False, "reason": "Could not check balance"}

    if balance < amount:
        return {
            "success": False,
            "reason": f"Insufficient balance: ${balance:.2f} < ${amount:.2f}"
        }

    # Place limit order with 2% slippage buffer
    limit_price = min(price * 1.02, 0.99)  # Cap at 0.99
    shares = amount / limit_price  # How many shares we'd get

    success, order_id, details = place_limit_order(
        client,
        token_id=token_id,
        side="BUY",
        size=round(shares, 2),
        price=limit_price,
    )

    # Check order status for fill info
    fill_status = None
    if success and order_id:
        fill_status = check_order_status(client, order_id)

    # Build trade record
    trade_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target_date": target_date,
        "outcome": outcome,
        "token_id": token_id,
        "amount": round(amount, 2),
        "price": round(price, 4),
        "limit_price": round(limit_price, 4),
        "shares": round(shares, 2),
        "edge": round(edge, 4),
        "order_id": order_id,
        "success": success,
        "fill_status": fill_status,
        "details": details
    }

    # Save to live trades file
    save_live_trade(trade_record)

    if success:
        fill_info = ""
        if fill_status and fill_status.get("status") == "MATCHED":
            fill_info = f" (FILLED {fill_status.get('size_matched', 0):.1f} shares)"
        elif fill_status:
            fill_info = f" ({fill_status.get('status', 'PENDING')})"

        print(f"[LIVE] ✓ Order placed: {order_id}{fill_info}")
        print(f"[LIVE]   {outcome} @ ${amount:.2f} (edge: {edge*100:.1f}%, limit: {limit_price:.4f})")

        try:
            alert_trade_placed(target_date, outcome, amount, edge, is_live=True)
        except Exception:
            pass
    else:
        print(f"[LIVE] ✗ Order failed: {details}")

    return trade_record


def save_live_trade(trade: dict):
    """Save a live trade record."""
    os.makedirs(DATA_DIR, exist_ok=True)

    trades = []
    if os.path.exists(LIVE_TRADES_FILE):
        try:
            with open(LIVE_TRADES_FILE, "r") as f:
                trades = json.load(f)
        except (json.JSONDecodeError, IOError):
            trades = []

    trades.append(trade)

    with open(LIVE_TRADES_FILE, "w") as f:
        json.dump(trades, f, indent=2)


def get_live_trades() -> list:
    """Get all live trade records."""
    if os.path.exists(LIVE_TRADES_FILE):
        try:
            with open(LIVE_TRADES_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
    return []


def test_connection() -> Tuple[bool, str]:
    """
    Test Polymarket API connection.
    Returns (success, message)
    """
    if not CLOB_AVAILABLE:
        return False, "py-clob-client not installed. Run: pip install py-clob-client"

    config = load_config()
    if not config.get("polymarket_private_key"):
        return False, "Private key not configured"
    if config.get("polymarket_signature_type", 0) == 1 and not config.get("polymarket_funder"):
        return False, "Funder address required for Proxy Wallet mode (sig_type=1)"

    client = get_clob_client()
    if not client:
        return False, "Failed to initialize client — check private key"

    try:
        has_balance, balance = check_balance(client)
        if has_balance:
            return True, f"Connected! Balance: ${balance:.2f} USDC"
        else:
            return False, "Could not retrieve balance"

    except Exception as e:
        return False, f"Connection error: {str(e)}"


if __name__ == "__main__":
    print("Testing Polymarket connection...")
    success, message = test_connection()
    print(f"Result: {'✓' if success else '✗'} {message}")
