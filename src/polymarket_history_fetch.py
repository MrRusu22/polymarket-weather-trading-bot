"""
EGLC HeatSeeker - Polymarket Historical Price Fetcher
Fetches all 2025 London temperature market data from Polymarket
and saves it in the format expected by the backtester.

Output: data/polymarket_london_temp_history_2025.json

Usage:
    .venv313/Scripts/python.exe -m src.polymarket_history_fetch
    .venv313/Scripts/python.exe -m src.polymarket_history_fetch --workers 4
"""

import argparse
import json
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import requests
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CSV_PATH = os.path.join(DATA_DIR, "raw", "eglc_master_v4.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "polymarket_london_temp_history_2025.json")
CHECKPOINT_PATH = os.path.join(DATA_DIR, "polymarket_history_checkpoint.json")

GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"

# Abbreviated month names for 2025 slugs
MONTH_ABBREV = {
    1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "jun",
    7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec"
}
MONTH_FULL = {
    1: "january", 2: "february", 3: "march", 4: "april", 5: "may", 6: "june",
    7: "july", 8: "august", 9: "september", 10: "october", 11: "november", 12: "december"
}

# Thread-safe print lock
_print_lock = threading.Lock()


def safe_print(msg: str):
    with _print_lock:
        print(msg)


# ============================================================
# TEMPERATURE CONVERSION
# ============================================================

def fahrenheit_to_celsius(f: float) -> int:
    """Convert Fahrenheit to Celsius, rounded to nearest integer."""
    return round((f - 32) * 5 / 9)


def is_fahrenheit_market(outcomes: list) -> bool:
    """Check if any outcome label contains Fahrenheit indicators."""
    for o in outcomes:
        label = o.get("groupItemTitle", "") or o.get("outcome", "")
        if re.search(r'\d+\s*°?\s*F', label, re.IGNORECASE):
            return True
    return False


def parse_f_value(s: str):
    """Extract numeric Fahrenheit value(s) from a string."""
    numbers = re.findall(r'(\d+)', s)
    return [int(n) for n in numbers]


def convert_outcome_f_to_c(label: str) -> tuple:
    """
    Convert a Fahrenheit outcome label to Celsius.
    Returns (celsius_label, bounds_c).
    """
    label_lower = label.lower().replace("\u00b0", "").strip()

    nums = parse_f_value(label)
    if not nums:
        return label, None

    if "or higher" in label_lower or "or more" in label_lower or "or above" in label_lower:
        c = fahrenheit_to_celsius(nums[0])
        return f"{c}\u00b0C or higher", (c - 0.5, float('inf'))

    if "or lower" in label_lower or "or less" in label_lower or "or below" in label_lower:
        c = fahrenheit_to_celsius(nums[0])
        return f"{c}\u00b0C or lower", (float('-inf'), c + 0.5)

    if len(nums) >= 2:
        c_lo = fahrenheit_to_celsius(nums[0])
        c_hi = fahrenheit_to_celsius(nums[1])
        if c_lo == c_hi:
            return f"{c_lo}\u00b0C", (c_lo - 0.5, c_lo + 0.5)
        return f"{c_lo}\u00b0C to {c_hi}\u00b0C", (c_lo - 0.5, c_hi + 0.5)

    c = fahrenheit_to_celsius(nums[0])
    return f"{c}\u00b0C", (c - 0.5, c + 0.5)


def parse_outcome_to_bounds_c(label: str) -> tuple:
    """
    Parse a Celsius outcome label to (lower, upper) bounds.
    """
    s = label.lower().replace("\u00b0", "").replace("c", "").strip()
    s = s.replace("\u2013", "-").replace("\u2014", "-")

    nums = re.findall(r'-?\d+', s)
    if not nums:
        return None

    if "or higher" in s or "or more" in s or "or above" in s:
        n = int(nums[0])
        return (n - 0.5, float('inf'))

    if "or lower" in s or "or less" in s or "or below" in s:
        n = int(nums[0])
        return (float('-inf'), n + 0.5)

    if "to" in s:
        parts = s.split("to")
        lo_nums = re.findall(r'-?\d+', parts[0])
        hi_nums = re.findall(r'-?\d+', parts[1])
        if lo_nums and hi_nums:
            return (int(lo_nums[0]) - 0.5, int(hi_nums[0]) + 0.5)

    if len(nums) >= 2 and "-" in s:
        return (int(nums[0]) - 0.5, int(nums[-1]) + 0.5)

    n = int(nums[0])
    return (n - 0.5, n + 0.5)


# ============================================================
# API HELPERS
# ============================================================

def api_get(url: str, params: dict, retries: int = 3, timeout: int = 15) -> dict:
    """GET request with retries and exponential backoff."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as e:
            if resp.status_code == 429:
                wait = 2 ** (attempt + 2)
                time.sleep(wait)
            elif resp.status_code == 404:
                return None
            else:
                if attempt == retries - 1:
                    return None
                time.sleep(2 ** attempt)
        except requests.exceptions.RequestException:
            if attempt == retries - 1:
                return None
            time.sleep(2 ** attempt)
    return None


def get_slug_for_date(dt: datetime, year: int = 2025) -> list:
    """Return list of slugs to try for a given date."""
    day = dt.day
    month = dt.month
    slugs = []
    if year <= 2025:
        slugs.append(f"highest-temperature-in-london-on-{MONTH_ABBREV[month]}-{day}")
        slugs.append(f"highest-temperature-in-london-on-{MONTH_FULL[month]}-{day}")
    else:
        slugs.append(f"highest-temperature-in-london-on-{MONTH_FULL[month]}-{day}")
        slugs.append(f"highest-temperature-in-london-on-{MONTH_ABBREV[month]}-{day}")
    return slugs


def fetch_event_for_date(dt: datetime, year: int = 2025) -> tuple:
    """Fetch Polymarket event for a given date. Returns (event_dict, slug_used) or (None, None)."""
    slugs = get_slug_for_date(dt, year)
    for slug in slugs:
        data = api_get(f"{GAMMA_API}/events", {"slug": slug})
        if data and isinstance(data, list) and len(data) > 0:
            return data[0], slug
        elif data and isinstance(data, dict) and data.get("id"):
            return data, slug
        time.sleep(0.3)
    return None, None


def fetch_price_at_0030(token_id: str, market_date: datetime) -> float:
    """Fetch the price closest to 00:30 UTC on the market date. Returns price or None."""
    start_dt = market_date.replace(hour=0, minute=0, second=0, tzinfo=timezone.utc)
    end_dt = market_date.replace(hour=1, minute=0, second=0, tzinfo=timezone.utc)
    target_ts = market_date.replace(hour=0, minute=30, second=0, tzinfo=timezone.utc).timestamp()

    start_ts = int(start_dt.timestamp())
    end_ts = int(end_dt.timestamp())

    data = api_get(
        f"{CLOB_API}/prices-history",
        {"market": token_id, "startTs": start_ts, "endTs": end_ts, "fidelity": 1}
    )

    if not data:
        return None

    history = data.get("history", [])
    if not history:
        return None

    best = None
    best_dist = float('inf')
    for point in history:
        t = point.get("t", 0)
        p = point.get("p", 0)
        if isinstance(p, str):
            try:
                p = float(p)
            except ValueError:
                continue
        dist = abs(t - target_ts)
        if dist < best_dist:
            best_dist = dist
            best = p

    return best


# ============================================================
# MAIN FETCH LOGIC
# ============================================================

def load_actual_temperatures() -> dict:
    """Load actual tmax from CSV, keyed by date string."""
    if not os.path.exists(CSV_PATH):
        print(f"  WARNING: CSV not found at {CSV_PATH}")
        return {}
    df = pd.read_csv(CSV_PATH, parse_dates=["date"], index_col="date")
    temps = {}
    for date, row in df.iterrows():
        if pd.notna(row.get("tmax")):
            temps[date.strftime("%Y-%m-%d")] = float(row["tmax"])
    return temps


def determine_winning_outcome(event: dict, outcomes_data: list, actual_temp: float = None) -> str:
    """Determine which outcome won. Checks API resolution, falls back to actual temp."""
    # Check markets for resolution info
    markets = event.get("markets", [])
    for market in markets:
        if market.get("resolved") or market.get("winner"):
            winner = market.get("winner")
            if winner:
                return winner
        resolution = market.get("resolution")
        if resolution and resolution != "N/A":
            return resolution

    # Fallback: use actual temperature
    if actual_temp is not None:
        actual_bin = round(actual_temp)
        for o in outcomes_data:
            bounds = o.get("bounds_c")
            if not bounds:
                continue
            lo, hi = bounds
            # Handle None bounds (serialized infinity)
            if lo is None:
                lo = float('-inf')
            if hi is None:
                hi = float('inf')
            # Check if actual_bin falls within this outcome's range
            if lo <= actual_bin - 0.5 and actual_bin + 0.5 <= hi:
                return o["outcome"]
            if lo == actual_bin - 0.5 and hi == actual_bin + 0.5:
                return o["outcome"]
        return f"{actual_bin}\u00b0C"

    return None


def load_checkpoint() -> dict:
    """Load checkpoint data if it exists."""
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r") as f:
            return json.load(f)
    return {"days": [], "last_date": None}


def save_checkpoint(data: dict):
    """Save checkpoint for crash recovery."""
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(data, f, indent=2, default=str)


# ============================================================
# SINGLE-DAY FETCH (used by workers)
# ============================================================

def fetch_single_day(dt: datetime, actual_temps: dict) -> dict:
    """
    Fetch all market data for a single date.
    Returns a day entry dict (thread-safe, no shared state).
    """
    date_str = dt.strftime("%Y-%m-%d")

    # Fetch event
    event, slug = fetch_event_for_date(dt, year=2025)

    if not event:
        return {
            "ok": False,
            "date": date_str,
            "slug": None,
            "reason": "Event not found on Polymarket",
            "_stats": {"not_found": 1}
        }

    markets = event.get("markets", [])

    # Detect Fahrenheit
    is_f = is_fahrenheit_market(markets)

    # Process each outcome
    outcomes = []
    stats_local = {"found": 1, "fahrenheit": 1 if is_f else 0,
                   "price_history_hits": 0, "fallback_prices": 0}

    for market in markets:
        label = market.get("groupItemTitle", "") or market.get("outcome", "")
        if not label:
            continue

        # Get token IDs
        token_ids = market.get("clobTokenIds", [])
        if isinstance(token_ids, str):
            try:
                token_ids = json.loads(token_ids)
            except (json.JSONDecodeError, TypeError):
                token_ids = []

        # Get fallback price from outcomePrices
        outcome_prices = market.get("outcomePrices", "[]")
        if isinstance(outcome_prices, str):
            try:
                outcome_prices = json.loads(outcome_prices)
            except (json.JSONDecodeError, TypeError):
                outcome_prices = []

        fallback_price = float(outcome_prices[0]) if outcome_prices else None

        # Convert Fahrenheit if needed
        if is_f:
            c_label, bounds = convert_outcome_f_to_c(label)
        else:
            c_label = label
            bounds = parse_outcome_to_bounds_c(label)

        if bounds is None:
            continue

        # Fetch price at 00:30 UTC
        price = None
        if token_ids:
            price = fetch_price_at_0030(token_ids[0], dt)
            time.sleep(0.15)  # Rate limit per CLOB call

        if price is not None and price > 0:
            stats_local["price_history_hits"] += 1
        elif fallback_price is not None and fallback_price > 0:
            price = fallback_price
            stats_local["fallback_prices"] += 1
        else:
            price = None

        if price is None or price <= 0:
            continue

        # Serialize bounds (handle infinity)
        bounds_serializable = [
            bounds[0] if bounds[0] != float('-inf') else None,
            bounds[1] if bounds[1] != float('inf') else None
        ]

        outcome_entry = {
            "outcome": c_label,
            "mid_30m": round(float(price), 4),
            "bounds_c": bounds_serializable,
        }
        if is_f:
            outcome_entry["outcome_original"] = label
        outcomes.append(outcome_entry)

    # Determine winning outcome
    actual_temp = actual_temps.get(date_str)
    winning = determine_winning_outcome(event, outcomes, actual_temp)

    day_entry = {
        "ok": len(outcomes) > 0,
        "date": date_str,
        "slug": slug,
        "winning_outcome": winning,
        "actual_temp_c": round(actual_temp, 1) if actual_temp is not None else None,
        "is_fahrenheit_market": is_f,
        "outcomes": outcomes,
        "_stats": stats_local
    }

    if not outcomes:
        day_entry["reason"] = "No valid outcomes extracted"

    return day_entry


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Fetch Polymarket London temp history")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (default: 1)")
    args = parser.parse_args()

    num_workers = max(1, args.workers)

    print("=" * 60)
    print("POLYMARKET HISTORICAL PRICE FETCHER")
    print(f"Fetching 2025 London temperature markets ({num_workers} worker{'s' if num_workers > 1 else ''})")
    print("=" * 60)

    # Load actual temperatures for winning bin fallback
    print("\n[1/3] Loading actual temperatures from CSV...")
    actual_temps = load_actual_temperatures()
    print(f"  Loaded {len(actual_temps)} days of temperature data")

    # Load checkpoint if exists
    checkpoint = load_checkpoint()
    existing_dates = {d["date"] for d in checkpoint.get("days", [])}
    days_data = list(checkpoint.get("days", []))

    if existing_dates:
        print(f"  Resuming from checkpoint: {len(existing_dates)} days already fetched")

    # Generate all 2025 dates, filter out already-fetched
    start = datetime(2025, 1, 1)
    end = datetime(2025, 12, 31)
    all_dates = []
    current = start
    while current <= end:
        all_dates.append(current)
        current += timedelta(days=1)

    remaining_dates = [dt for dt in all_dates if dt.strftime("%Y-%m-%d") not in existing_dates]

    print(f"\n[2/3] Fetching market data for {len(remaining_dates)} remaining days "
          f"(of {len(all_dates)} total)...")

    # Aggregate stats
    stats = {
        "total": len(all_dates),
        "found": 0,
        "not_found": 0,
        "fahrenheit": 0,
        "price_history_hits": 0,
        "fallback_prices": 0,
    }

    completed = 0
    results_lock = threading.Lock()
    checkpoint_counter = 0

    def process_result(day_entry):
        nonlocal completed, checkpoint_counter
        # Merge stats
        local_stats = day_entry.pop("_stats", {})
        with results_lock:
            stats["found"] += local_stats.get("found", 0)
            stats["not_found"] += local_stats.get("not_found", 0)
            stats["fahrenheit"] += local_stats.get("fahrenheit", 0)
            stats["price_history_hits"] += local_stats.get("price_history_hits", 0)
            stats["fallback_prices"] += local_stats.get("fallback_prices", 0)
            days_data.append(day_entry)
            completed += 1
            checkpoint_counter += 1

            # Progress
            date_str = day_entry["date"]
            n_outcomes = len(day_entry.get("outcomes", []))
            actual = day_entry.get("actual_temp_c")
            temp_str = f"{actual:.1f}C" if actual else "N/A"
            f_str = " [F->C]" if day_entry.get("is_fahrenheit_market") else ""
            ok_str = "OK" if day_entry.get("ok") else "MISS"

            if completed % 5 == 0 or completed <= 3:
                safe_print(f"  [{completed}/{len(remaining_dates)}] {date_str} | "
                           f"{ok_str} | {n_outcomes} outcomes | actual={temp_str}{f_str}")

            # Checkpoint every 50
            if checkpoint_counter >= 50:
                checkpoint_counter = 0
                save_checkpoint({"days": days_data, "last_date": date_str})
                safe_print(f"  -- Checkpoint saved ({len(days_data)} days) --")

    if num_workers == 1:
        # Sequential mode
        for dt in remaining_dates:
            day_entry = fetch_single_day(dt, actual_temps)
            process_result(day_entry)
            time.sleep(0.3)  # Rate limit between events
    else:
        # Parallel mode
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {}
            for dt in remaining_dates:
                future = executor.submit(fetch_single_day, dt, actual_temps)
                futures[future] = dt

            for future in as_completed(futures):
                try:
                    day_entry = future.result()
                    process_result(day_entry)
                except Exception as e:
                    dt = futures[future]
                    safe_print(f"  ERROR on {dt.strftime('%Y-%m-%d')}: {e}")
                    with results_lock:
                        days_data.append({
                            "ok": False,
                            "date": dt.strftime("%Y-%m-%d"),
                            "slug": None,
                            "reason": f"Worker error: {e}"
                        })

    # Sort by date
    days_data.sort(key=lambda d: d.get("date", ""))

    # Build final output
    ok_days = [d for d in days_data if d.get("ok")]
    output = {
        "metadata": {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "date_range": "2025-01-01 to 2025-12-31",
            "total_days": len(all_dates),
            "days_with_data": len(ok_days),
            "days_not_found": stats["not_found"],
            "days_fahrenheit": stats["fahrenheit"],
            "price_history_hits": stats["price_history_hits"],
            "fallback_prices": stats["fallback_prices"],
            "workers": num_workers
        },
        "days": days_data
    }

    # Save
    print(f"\n[3/3] Saving to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # Cleanup checkpoint
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)

    # Summary
    print(f"\n{'=' * 60}")
    print("FETCH COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Workers:            {num_workers}")
    print(f"  Total dates:        {len(all_dates)}")
    print(f"  Events found:       {stats['found']}")
    print(f"  Events not found:   {stats['not_found']}")
    print(f"  Fahrenheit markets: {stats['fahrenheit']}")
    print(f"  Days with data:     {len(ok_days)}")
    print(f"  Price from history: {stats['price_history_hits']}")
    print(f"  Price from fallback:{stats['fallback_prices']}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
