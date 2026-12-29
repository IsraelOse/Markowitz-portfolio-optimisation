"""Export saved forecasts from Supabase to the JSON file that iooanalytics.com displays."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas_market_calendars as mcal
from dotenv import load_dotenv

from src.database import get_supabase_client
from src.settings import SUPABASE_TABLE_NAME

PAGE_SIZE = 1000
MAX_FORECASTS = 60  # Trading days of forecasts kept per ticker
MODEL_START = date(2026, 12, 29)  # Older forecasts came from an earlier model and are left out


def fetch_rows(client: Any) -> list[dict[str, Any]]:
    """Read every saved row. Supabase returns at most 1,000 rows per request."""
    rows: list[dict[str, Any]] = []
    while True:
        page = (
            client.table(SUPABASE_TABLE_NAME)
            .select("*")
            .order("as_of_date")
            .order("created_at")
            .order("ticker")
            .range(len(rows), len(rows) + PAGE_SIZE - 1)
            .execute()
            .data
        )
        rows += page
        if len(page) < PAGE_SIZE:
            return rows


def trading_sessions(start: date, end: date) -> list[date]:
    """List the New York Stock Exchange trading days between two dates."""
    return [day.date() for day in mcal.get_calendar("XNYS").valid_days(start, end)]


def build_export(
    rows: list[dict[str, Any]], sessions: list[date], model_start: date = date.min
) -> dict[str, Any]:
    """
    Arrange saved rows by ticker and match each forecast with the close it was predicting.

    A run uses prices up to the last close before its own date, so its forecast is for the
    first trading day on or after that date. Runs on a weekend, a holiday and the next trading
    day share a target. Only the latest of them is kept.

    Args:
        rows: Supabase rows ordered from oldest to newest
        sessions: Trading days covering the price histories and the next close
        model_start: Forecasts made before this day are left out, but their prices are used

    Returns:
        Dictionary with 'updated' and 'tickers', ready to be saved as JSON
    """
    prices: dict[str, dict[date, float]] = {}
    forecasts: dict[str, dict[date, dict[str, Any]]] = {}

    for row in rows:
        ticker = row["ticker"]
        as_of = date.fromisoformat(row["as_of_date"][:10])
        history = row["actual_prices_last_month"] or []
        if isinstance(history, str):
            history = json.loads(history)
        past = [day for day in sessions if day < as_of]
        target = next((day for day in sessions if day >= as_of), None)
        if not history or target is None or len(past) < len(history):
            continue

        closes = dict(zip(past[-len(history) :], history, strict=True))
        prices.setdefault(ticker, {}).update(closes)
        if as_of < model_start:
            continue
        forecasts.setdefault(ticker, {})[target] = {
            "target": target.isoformat(),
            "lastClose": round(float(history[-1]), 2),
            "forecast": round(float(row["predicted_price"]), 2),
            "weight": round(float(row["portfolio_weight"]), 4),
        }

    tickers = []
    for ticker in sorted(forecasts):
        ordered = [forecasts[ticker][day] for day in sorted(forecasts[ticker])]
        for item in ordered:
            actual = prices[ticker].get(date.fromisoformat(item["target"]))
            item["actual"] = None if actual is None else round(float(actual), 2)
        tickers.append(
            {
                "ticker": ticker,
                "closes": [
                    [day.isoformat(), round(float(price), 2)]
                    for day, price in sorted(prices[ticker].items())
                ],
                "forecasts": ordered[-MAX_FORECASTS:],
            }
        )

    return {
        "updated": max((row["created_at"] for row in rows), default=None),
        "tickers": tickers,
    }


def main(path: str = "forecasts.json") -> None:
    """Write the export file. Fails instead of writing an empty one."""
    load_dotenv()
    client = get_supabase_client()
    if client is None:
        sys.exit("Supabase credentials are missing")
    rows = fetch_rows(client)
    if not rows:
        sys.exit("Supabase returned no rows")

    first = date.fromisoformat(rows[0]["as_of_date"][:10])
    today = datetime.now(timezone.utc).date()
    sessions = trading_sessions(first - timedelta(days=60), today + timedelta(days=10))
    export = build_export(rows, sessions, MODEL_START)
    if not export["tickers"]:
        sys.exit("No usable forecasts found")
    Path(path).write_text(json.dumps(export, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {len(export['tickers'])} tickers from {len(rows)} rows to {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
