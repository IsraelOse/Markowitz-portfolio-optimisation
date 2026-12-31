"""Model 1: Prophet forecasts and the portfolio model, using only prices known at the time."""

from __future__ import annotations

from concurrent.futures import Executor

import numpy as np
import pandas as pd

from src.allocation import Policy, estimate_risk, expected_returns, optimise, trust_in_forecasts
from src.market import Market
from src.model import ProphetModel, next_trading_day
from src.universe import BENCHMARK, SECTOR_OF, TICKERS

HISTORY = 756  # trading days of prices given to Prophet, about three years
ELIGIBLE = 504  # trading days of prices needed before a stock can be held


def eligible(closes: pd.DataFrame) -> list[str]:
    """Stocks with a full recent price history on the last day."""
    recent = closes[TICKERS].tail(ELIGIBLE)
    return [t for t in TICKERS if len(recent) == ELIGIBLE and recent[t].notna().all()]


def forecast_return(job: tuple[pd.Series, int]) -> float:
    """Prophet's movement over the next `horizon` trading days, as a return."""
    prices, horizon = job
    model = ProphetModel().fit(prices)
    last = pd.Timestamp(prices.index[-1])
    target = last.date()
    for _ in range(horizon):
        target = next_trading_day(target)
    assert model.model is not None
    curve = model.model.predict(pd.DataFrame({"ds": [last, pd.Timestamp(target)]}))["yhat"]
    return float(np.exp(curve.iloc[1] - curve.iloc[0]) - 1)


def forecast_all(closes: pd.DataFrame, horizon: int, pool: Executor | None = None) -> pd.Series:
    names = eligible(closes)
    jobs = [(closes[t].tail(HISTORY).dropna(), horizon) for t in names]
    results = pool.map(forecast_return, jobs, chunksize=4) if pool else map(forecast_return, jobs)
    return pd.Series(list(results), index=names, dtype=float)


def finished(forecasts: pd.DataFrame, closes: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Past forecasts whose outcome is already known, with that outcome.

    `forecasts` has columns day, ticker and forecast. `closes` must stop at the decision day.
    """
    outcome = (closes[TICKERS].shift(-horizon) / closes[TICKERS] - 1).stack()
    outcome = outcome.rename("actual").rename_axis(["day", "ticker"]).reset_index()
    return forecasts.merge(outcome.dropna(), on=["day", "ticker"])


def decide(
    market: Market,
    forecast: pd.Series,
    past: pd.DataFrame,
    policy: Policy,
    current: pd.Series | None,
    horizon: int,
    trust: float | None = None,
) -> tuple[pd.Series, float]:
    """Target weights after the last close in `market`, and the trust placed in the forecasts.

    Trust is worked out from past forecasts unless a value is given.
    """
    closes = market.closes
    cash = float(market.cash_rate.iloc[-1])
    names = list(forecast.index)
    risk = estimate_risk(closes[names], closes[BENCHMARK])
    if trust is None:
        trust = trust_in_forecasts(finished(past, closes, horizon))
    expected = expected_returns(forecast, trust, risk.beta, cash, policy, horizon)
    sectors = {t: SECTOR_OF[t] for t in names}
    weights = optimise(expected, risk, sectors, cash, policy, current, rebalances=252 / horizon)
    return weights, trust


def equal_weights(names: list[str]) -> pd.Series:
    return pd.Series(1 / len(names), index=names)


def drifted(target: pd.Series, opens: pd.Series, closes: pd.DataFrame) -> pd.Series:
    """Weights now, after buying `target` at `opens` and letting prices move to the last close."""
    names = target.index
    growth = (closes[names].ffill().iloc[-1] / opens[names]).fillna(1.0)
    return target * growth / (1 + float((target * (growth - 1)).sum()))
