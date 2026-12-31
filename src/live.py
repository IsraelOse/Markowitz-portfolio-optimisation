"""Run the simulated $100,000 accounts each day. Run with: python -m src.live <folder>

The folder holds decisions.json, a list that only grows, and accounts.json, which is worked out
from it and shown on iooanalytics.com. Each decision records when it was made and applies to
the next market opening, so the accounts cannot benefit from prices they had not seen.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pandas_market_calendars as mcal

from src.accounts import Result, Terms, measures, simulate
from src.allocation import Policy
from src.market import Market, download
from src.strategy import decide, drifted, equal_weights, forecast_all
from src.universe import BENCHMARK, SECTOR_OF

CONFIG = Path("config/model1.json")
LOOKBACK_DAYS = 1200  # calendar days of prices to download
NEW_YORK = "America/New_York"


def next_opening(now: pd.Timestamp) -> pd.Timestamp:
    """The first trading day whose opening is still ahead."""
    schedule = mcal.get_calendar("XNYS").schedule(now.date(), now.date() + timedelta(days=10))
    return pd.Timestamp(schedule.index[schedule["market_open"] > now][0])


def last_close(now: pd.Timestamp) -> pd.Timestamp:
    """The latest trading day that has finished."""
    schedule = mcal.get_calendar("XNYS").schedule(now.date() - timedelta(days=10), now.date())
    return pd.Timestamp(schedule.index[schedule["market_close"] <= now][-1])


def due(decisions: list[dict[str, Any]], days: pd.DatetimeIndex, horizon: int) -> bool:
    """Whether `horizon` trading days have closed since the last decision took effect."""
    if not decisions:
        return True
    return int((days >= pd.Timestamp(decisions[-1]["session"])).sum()) >= horizon


def policies(config: dict[str, Any]) -> dict[str, Policy]:
    cash = Policy(risk_aversion=config["risk_aversion"], caution=config["caution"])
    return {"cash": cash, "margin": replace(cash, risk_limit=0.15, gross_limit=1.5)}


def make_decision(
    market: Market, decisions: list[dict[str, Any]], config: dict[str, Any], now: pd.Timestamp
) -> dict[str, Any]:
    horizon = config["horizon"]
    with ProcessPoolExecutor() as pool:
        forecast = forecast_all(market.closes, horizon, pool)
    weights = {}
    for name, policy in policies(config).items():
        current = None
        if decisions:
            session = pd.Timestamp(decisions[-1]["session"])
            target = pd.Series(decisions[-1]["weights"][name], dtype=float)
            if session in market.opens.index and len(target):
                current = drifted(target, market.opens.loc[session], market.closes)
        target, _ = decide(
            market, forecast, pd.DataFrame(), policy, current, horizon, config["trust"]
        )
        weights[name] = {t: round(float(w), 6) for t, w in target.items() if w > 0}
    return {
        "decided": now.isoformat(),
        "prices_until": f"{market.closes.index[-1]:%Y-%m-%d}",
        "session": f"{next_opening(now):%Y-%m-%d}",
        "trust": config["trust"],
        "forecasts": {t: round(float(f), 6) for t, f in forecast.items()},
        "weights": weights,
    }


def account(result: Result, market: Market) -> dict[str, Any]:
    """One account as the website needs it."""
    days, last = result.days, result.days.iloc[-1]
    price = market.closes.ffill().iloc[-1]
    value = (result.shares * price).fillna(0)
    held = value[value > 1].sort_values(ascending=False)
    trades = result.trades[result.trades["day"] == days.index[-1]]
    room = None if pd.isna(last["room"]) else round(float(last["room"]), 4)
    return {
        "days": [
            [f"{d:%Y-%m-%d}", round(float(r["equity"]), 2), round(float(r["return"]), 6)]
            for d, r in days.iterrows()
        ],
        "today": {
            "equity": round(float(last["equity"]), 2),
            "profit": round(float(last["profit"]), 2),
            "cash": round(float(last["cash"]), 2),
            "borrowed": round(float(last["borrowed"]), 2),
            "stocks": round(float(last["stocks"]), 2),
            "interest": round(float(last["interest"]), 2),
            "required": round(float(last["required"]), 2),
            "room": room,
            "marginCall": bool(last["margin_call"]),
        },
        "measures": measures(days, market.cash_rate),
        "positions": [
            {
                "ticker": t,
                "sector": SECTOR_OF.get(t, "Index"),
                "value": round(float(v), 2),
                "weight": round(float(v / last["equity"]), 4),
            }
            for t, v in held.items()
        ],
        "trades": [
            {"ticker": r.ticker, "dollars": round(r.dollars, 2)} for r in trades.itertuples()
        ],
    }


def build_accounts(
    market: Market, decisions: list[dict[str, Any]], config: dict[str, Any], now: pd.Timestamp
) -> dict[str, Any]:
    """Replay every decision since the start. Accounts appear after the first trading day."""
    started = [d for d in decisions if pd.Timestamp(d["session"]) in market.closes.index]
    output: dict[str, Any] = {
        "updated": now.isoformat(),
        "horizon": config["horizon"],
        "trust": config["trust"],
        "firstDay": decisions[0]["session"],
        "accounts": None,
    }
    if not started:
        return output

    def targets(name: str) -> dict[pd.Timestamp, pd.Series]:
        return {
            pd.Timestamp(d["session"]): pd.Series(d["weights"][name], dtype=float) for d in started
        }

    equal = {pd.Timestamp(d["session"]): equal_weights(list(d["forecasts"])) for d in started}
    index = {min(equal): pd.Series({BENCHMARK: 1.0})}
    results = {
        "cash": simulate(market, targets("cash"), Terms()),
        "margin": simulate(market, targets("margin"), Terms(may_borrow=True)),
        "equal": simulate(market, equal, Terms()),
        "index": simulate(market, index, Terms()),
    }
    output["accounts"] = {name: account(result, market) for name, result in results.items()}
    return output


def main(folder: str) -> None:
    path = Path(folder)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    log = path / "decisions.json"
    decisions = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    now = pd.Timestamp.now(tz="UTC")
    closed = last_close(now)
    start = closed - pd.Timedelta(days=LOOKBACK_DAYS)
    if decisions:
        start = min(start, pd.Timestamp(decisions[0]["session"]) - pd.Timedelta(days=10))
    # Yahoo's end day is not included, so ask for one more.
    market = download(f"{start:%Y-%m-%d}", f"{closed + pd.Timedelta(days=1):%Y-%m-%d}")
    if market.closes.index[-1] != closed:
        raise ValueError(f"Latest prices are from {market.closes.index[-1]}, expected {closed}")

    if due(decisions, market.closes.index, config["horizon"]):
        decisions.append(make_decision(market, decisions, config, now))
        log.write_text(json.dumps(decisions, separators=(",", ":")), encoding="utf-8")
    output = build_accounts(market, decisions, config, now)
    (path / "accounts.json").write_text(json.dumps(output, separators=(",", ":"), allow_nan=False))
    print(f"{len(decisions)} decisions, accounts valued at the close on {closed:%Y-%m-%d}")


if __name__ == "__main__":
    main(*sys.argv[1:])
