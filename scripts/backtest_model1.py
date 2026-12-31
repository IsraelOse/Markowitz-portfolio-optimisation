"""Tune Model 1 on 2016 to 2022. Run with: poetry run python -m scripts.backtest_model1

Prices after 2022 are never downloaded here. They are the final test period, which is opened
once, after all five models are finished. Finished steps are saved in data/model1, so an
interrupted run carries on where it stopped.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd

from src.accounts import Terms, measures, simulate
from src.allocation import Policy, trust_in_forecasts
from src.market import Market, download, load, save
from src.strategy import (
    HISTORY,
    decide,
    drifted,
    eligible,
    equal_weights,
    finished,
    forecast_return,
)
from src.universe import BENCHMARK, TICKERS

DATA_START, DATA_END = "2012-01-01", "2023-01-01"
START = pd.Timestamp("2016-01-01")
FOLDER = Path("data/model1")
OUTPUT = Path("config/model1.json")
AVERSION, CAUTION = (1.0, 2.0, 4.0), (0.0, 0.5)
# Which part of Model 1 matters? Ignore the forecasts, trust them as earned, or fully.
TRUST: dict[str, float | None] = {"ignored": 0.0, "earned": None, "full": 1.0}


def quiet() -> None:
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore")


def decision_days(market: Market, horizon: int) -> list[pd.Timestamp]:
    """Every `horizon`-th trading day that has a following day to trade on."""
    days = market.closes.index
    first = days.searchsorted(START)
    return list(days[first:-1:horizon])


def forecast_day(job: tuple[pd.Timestamp, pd.DataFrame, int]) -> pd.DataFrame:
    day, closes, horizon = job
    names = eligible(closes)
    values = [forecast_return((closes[t].tail(HISTORY).dropna(), horizon)) for t in names]
    return pd.DataFrame({"day": day, "ticker": names, "forecast": values})


def forecasts_for(market: Market, horizon: int, workers: int) -> pd.DataFrame:
    path = FOLDER / f"forecasts_{horizon}.csv"
    done = pd.read_csv(path, parse_dates=["day"]) if path.exists() else pd.DataFrame()
    known = set(done["day"]) if len(done) else set()
    left = [d for d in decision_days(market, horizon) if d not in known]
    started = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=quiet) as pool:
        jobs = [
            pool.submit(forecast_day, (d, market.closes[TICKERS].loc[:d].tail(HISTORY), horizon))
            for d in left
        ]
        for count, job in enumerate(as_completed(jobs), 1):
            job.result().to_csv(path, mode="a", header=not path.exists(), index=False)
            if count % 25 == 0 or count == len(jobs):
                spent = (time.perf_counter() - started) / 60
                print(f"  {horizon}-day forecasts: {count}/{len(jobs)} dates, {spent:.1f} min")
    return pd.read_csv(path, parse_dates=["day"]).sort_values(["day", "ticker"])


def run_one(job: tuple[Market, pd.DataFrame, int, Policy, str]) -> dict[str, object]:
    """Walk through the period once with one set of settings."""
    market, forecasts, horizon, policy, trust_name = job
    days = market.closes.index
    targets: dict[pd.Timestamp, pd.Series] = {}
    trusts, last = [], None
    for day, rows in forecasts.groupby("day"):
        known = market.until(day)
        current = None
        if last is not None:
            current = drifted(targets[last], market.opens.loc[last], known.closes)
        weights, trust = decide(
            known,
            rows.set_index("ticker")["forecast"],
            forecasts[forecasts["day"] < day],
            policy,
            current,
            horizon,
            TRUST[trust_name],
        )
        last = days[days.searchsorted(day) + 1]
        targets[last] = weights
        trusts.append(trust)
    terms = Terms(may_borrow=policy.gross_limit > 1, trading_cost=policy.trading_cost)
    result = simulate(market, targets, terms)
    held = pd.DataFrame(targets).T.fillna(0)
    return {
        "horizon": horizon,
        "trust": trust_name,
        "average_trust": sum(trusts) / len(trusts),
        "risk_aversion": policy.risk_aversion,
        "caution": policy.caution,
        "margin": policy.gross_limit > 1,
        **measures(result.days, market.cash_rate),
        "invested": float(held.sum(axis=1).mean()),
        "holdings": float((held > 0).sum(axis=1).mean()),
        "turnover": float((result.days["traded"] / result.days["equity"]).mean() * 252 / 2),
        "margin_calls": int(result.days["margin_call"].sum()),
        "days_borrowed": int((result.days["borrowed"] > 1).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--horizons", default="1,5,21", help="days between rebalances")
    options = parser.parse_args()
    options.workers = min(options.workers, 60)  # Windows allows at most 61 worker processes.
    horizons = [int(h) for h in options.horizons.split(",")]
    quiet()
    FOLDER.mkdir(parents=True, exist_ok=True)

    if (FOLDER / "closes.csv.gz").exists():
        market = load(FOLDER)
    else:
        print("Downloading prices")
        market = download(DATA_START, DATA_END)
        save(market, FOLDER)
    assert market.closes.index[-1] < pd.Timestamp(DATA_END), "The final test period must stay shut"
    print(
        f"{len(TICKERS)} stocks, {market.closes.index[0]:%Y-%m-%d} to {market.closes.index[-1]:%Y-%m-%d}"
    )

    forecasts = {h: forecasts_for(market, h, options.workers) for h in horizons}
    cash_policy, rows = Policy(), []
    jobs = [
        (market, forecasts[h], h, replace(cash_policy, risk_aversion=a, caution=c), t)
        for h, t, a, c in product(horizons, TRUST, AVERSION, CAUTION)
    ]
    started = time.perf_counter()
    with ProcessPoolExecutor(options.workers, initializer=quiet) as pool:
        for count, job in enumerate(as_completed([pool.submit(run_one, j) for j in jobs]), 1):
            rows.append(job.result())
            spent = (time.perf_counter() - started) / 60
            print(f"  settings tested: {count}/{len(jobs)}, {spent:.1f} min")
    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    table.to_csv(FOLDER / "settings.csv", index=False)

    # Model 1 is the version with earned trust. The others are there for comparison.
    best = table[table["trust"] == "earned"].iloc[0]
    horizon = int(best["horizon"])
    chosen = replace(
        cash_policy,
        risk_aversion=float(best["risk_aversion"]),
        caution=float(best["caution"]),
    )
    margin = run_one(
        (
            market,
            forecasts[horizon],
            horizon,
            replace(chosen, risk_limit=0.15, gross_limit=1.5),
            "earned",
        )
    )
    starts = {
        market.closes.index[market.closes.index.searchsorted(d) + 1]: rows.ticker.tolist()
        for d, rows in forecasts[horizon].groupby("day")
    }
    equal = simulate(market, {d: equal_weights(names) for d, names in starts.items()}, Terms())
    index = simulate(market, {min(starts): pd.Series({BENCHMARK: 1.0})}, Terms())
    history = finished(forecasts[horizon], market.closes, horizon)
    same = {
        name: table[
            (table["trust"] == name)
            & (table["horizon"] == horizon)
            & (table["risk_aversion"] == chosen.risk_aversion)
            & (table["caution"] == chosen.caution)
        ].iloc[0]
        for name in TRUST
    }
    summary = {
        "model": "Model 1: Prophet with the new portfolio model",
        "period": [f"{min(starts):%Y-%m-%d}", f"{market.closes.index[-1]:%Y-%m-%d}"],
        "settings_tested": len(jobs),
        "horizon": horizon,
        "risk_aversion": chosen.risk_aversion,
        "caution": chosen.caution,
        "trust": trust_in_forecasts(history),
        "direction_right": float(((history.forecast > 0) == (history.actual > 0)).mean()),
        "always_up_right": float((history.actual > 0).mean()),
        "forecasts": len(history),
        "results": {
            "model": json.loads(best.to_json()),
            "margin": margin,
            "forecasts_ignored": json.loads(same["ignored"].to_json()),
            "forecasts_fully_trusted": json.loads(same["full"].to_json()),
            "equal": measures(equal.days, market.cash_rate),
            "index": measures(index.days, market.cash_rate),
        },
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(table.head(10).round(3).to_string(index=False))
    print(f"\nSaved {OUTPUT} and {FOLDER / 'settings.csv'}")


if __name__ == "__main__":
    main()
