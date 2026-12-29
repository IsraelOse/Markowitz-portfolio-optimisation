"""Compare next-day forecasts on past data. Run with: poetry run python -m scripts.backtest [days] [returns.json]

For each past trading day, the models see only prices from earlier days.
Give a file name to save the daily portfolio returns that iooanalytics.com charts.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet

from src.extractor import extract_data
from src.model import ProphetModel
from src.optimiser import optimize_portfolio_mean_variance
from src.processor import preprocess_data
from src.settings import PORTFOLIO_TICKERS, PROPHET_PARAMS

WORKERS = 6


def quiet() -> None:
    logging.disable(logging.WARNING)


def earlier_model(prices: pd.Series, holidays: pd.DataFrame | None) -> float:
    """The method used before 29 December 2026: Prophet's own price for the next calendar day."""
    raw = Prophet(**PROPHET_PARAMS, holidays=holidays)
    raw.fit(pd.DataFrame({"ds": prices.index, "y": prices.to_numpy()}))
    next_day = pd.Timestamp(prices.index[-1]) + timedelta(days=1)
    return float(raw.predict(pd.DataFrame({"ds": [next_day]}))["yhat"].iloc[0])


def forecast_day(job: tuple[str, pd.Series, float]) -> dict[str, object]:
    ticker, prices, actual = job
    model = ProphetModel()
    current = model.predict_next(prices)
    return {
        "ticker": ticker,
        "last_day": prices.index[-1],
        "last": prices.iloc[-1],
        "actual": actual,
        "current": current,
        "earlier": earlier_model(prices, model.model.holidays if model.model else None),
    }


def main(days: int = 60, output: str | None = None) -> None:
    quiet()
    started = time.perf_counter()
    data = preprocess_data(extract_data(PORTFOLIO_TICKERS))
    jobs = [
        (ticker, df["Price"].iloc[:-back], float(df["Price"].iloc[-back]))
        for ticker, df in data.items()
        for back in range(days, 0, -1)
    ]
    with ProcessPoolExecutor(WORKERS, initializer=quiet) as pool:
        results = pd.DataFrame(pool.map(forecast_day, jobs, chunksize=5))

    sessions = sorted(results["last_day"].unique())
    print(f"{len(data)} stocks, {days} days, forecasts made from {sessions[0]} to {sessions[-1]}")
    results["no change"] = results["last"]
    moved = np.sign(results["actual"] - results["last"])
    for name in ("current", "earlier", "no change"):
        miss = (results[name] / results["actual"] - 1).abs().mean()
        right = (np.sign(results[name] - results["last"]) == moved).mean()
        jump = (results[name] / results["last"] - 1).abs()
        print(
            f"{name:>10}: average miss {miss:.3%}, direction right {right:.1%}, "
            f"average forecast move {jump.mean():.3%}, largest {jump.max():.2%}"
        )

    top, turnover, daily, previous = [], [], [], None
    calendar = list(next(iter(data.values())).index)
    for day in sessions:
        rows = results[results["last_day"] == day].set_index("ticker")
        past = {ticker: df.loc[df.index <= day] for ticker, df in data.items()}
        forecast = (rows["current"] / rows["last"] - 1).to_dict()
        weights = pd.Series(optimize_portfolio_mean_variance(past, forecast))
        top.append(weights.max())
        returns = rows["actual"] / rows["last"] - 1
        target = calendar[calendar.index(day) + 1].isoformat()
        daily.append([target, round((weights * returns).sum(), 6), round(returns.mean(), 6)])
        if previous is not None:
            turnover.append((weights - previous).abs().sum() / 2)
        previous = weights
    print(f"Weights: largest holding {np.mean(top):.1%} on average, {np.max(top):.1%} at most")
    print(f"Weights: {np.mean(turnover):.1%} of the portfolio changes hands per day on average")
    for column, name in ((1, "Model portfolio"), (2, "Equal weights")):
        values = np.array([row[column] for row in daily])
        print(
            f"{name}: total return {np.prod(1 + values) - 1:.2%}, best day {values.max():.2%}, "
            f"worst day {values.min():.2%}, days up {(values > 0).mean():.0%}, no trading costs"
        )
    if output:
        Path(output).write_text(json.dumps(daily), encoding="utf-8")
    print(f"Finished in {time.perf_counter() - started:.0f} seconds")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60, *sys.argv[2:3])
