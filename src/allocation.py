"""The portfolio model described in docs/MODEL.md.

Mean-variance optimisation with allowance for forecast error, a hard risk limit, and a
minimum size for any stock that is held. It is a mixed-integer cone problem, solved with SCIP.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

YEAR = 252


@dataclass(frozen=True)
class Policy:
    """Limits and settings. Weights are shares of account equity."""

    risk_limit: float = 0.10  # highest yearly volatility
    gross_limit: float = 1.0  # 1 means no borrowing, 1.5 allows 50% borrowed
    risk_aversion: float = 2.0
    caution: float = 0.0  # strength of the allowance for forecast error
    minimum: float = 0.01  # smallest position, if a stock is held at all
    maximum: float = 0.10  # largest position
    own_risk: float = 0.25  # a position's own risk, as a share of the risk limit
    sector_limit: float = 0.30
    beta_limit: float = 1.0
    trading_cost: float = 0.0005  # per dollar traded
    replacements: float = 1.0  # times a year a holding is expected to be replaced
    borrow_spread: float = 0.025  # borrowing rate above the cash rate
    market_premium: float = 0.05  # yearly reward for holding the market


@dataclass(frozen=True)
class Risk:
    covariance: pd.DataFrame  # yearly
    beta: pd.Series
    years: float  # length of the sample behind the estimates


def estimate_risk(closes: pd.DataFrame, benchmark: pd.Series, lookback: int = 504) -> Risk:
    """Shrunk covariance, and market sensitivity pulled one third of the way towards 1."""
    returns = closes.pct_change(fill_method=None).iloc[1:].tail(lookback).dropna()
    market = benchmark.pct_change(fill_method=None).loc[returns.index]
    matrix = LedoitWolf().fit(returns.to_numpy()).covariance_ * YEAR
    beta = returns.apply(lambda r: r.cov(market)) / market.var()
    covariance = pd.DataFrame(matrix, index=closes.columns, columns=closes.columns)
    return Risk(covariance, beta * 2 / 3 + 1 / 3, len(returns) / YEAR)


def expected_returns(
    forecast: pd.Series, trust: float, beta: pd.Series, cash: float, policy: Policy, horizon: int
) -> pd.Series:
    """Cash rate, plus the reward for market risk, plus the trusted part of the forecast.

    Only the difference from the average forecast is used, so the forecasts choose between
    stocks and do not decide how much to invest.
    """
    tilt = (forecast - forecast.mean()) * YEAR / horizon
    return cash + policy.market_premium * beta + trust * tilt


def optimise(
    expected: pd.Series,
    risk: Risk,
    sectors: dict[str, str],
    cash: float,
    policy: Policy,
    current: pd.Series | None = None,
) -> pd.Series:
    """Return the target weight of each stock. What is left over is cash, or a loan if negative."""
    names = list(expected.index)
    n = len(names)
    sigma = risk.covariance.loc[names, names].to_numpy()
    root = np.linalg.cholesky(sigma)
    held = np.zeros(n) if current is None else current.reindex(names).fillna(0).to_numpy()
    cap = np.minimum(policy.maximum, policy.own_risk * policy.risk_limit / np.sqrt(np.diag(sigma)))

    w, buy, sell = (cp.Variable(n, nonneg=True) for _ in range(3))
    in_cash, loan, spread, squared = (cp.Variable(nonneg=True) for _ in range(4))
    chosen = cp.Variable(n, boolean=True)

    constraints = [
        cp.sum(w) + in_cash - loan == 1,
        loan <= policy.gross_limit - 1,
        cp.norm(root.T @ w) <= spread,
        spread <= policy.risk_limit,
        cp.square(spread) <= squared,
        w <= cp.multiply(cap, chosen),
        w >= policy.minimum * chosen,
        risk.beta.loc[names].to_numpy() @ w <= policy.beta_limit,
        w - held == buy - sell,
    ]
    for sector in sorted({sectors[t] for t in names}):
        members = [i for i, t in enumerate(names) if sectors[t] == sector]
        constraints.append(cp.sum(w[members]) <= policy.sector_limit)

    # The error in an average return shrinks with the length of the sample.
    error = policy.caution / np.sqrt(risk.years)
    objective = (
        expected.to_numpy() @ w
        + cash * in_cash
        - (cash + policy.borrow_spread) * loan
        - error * spread
        - policy.risk_aversion * squared
        - policy.replacements * policy.trading_cost * cp.sum(buy + sell)
    )
    problem = cp.Problem(cp.Maximize(objective), constraints)
    with warnings.catch_warnings():
        # CVXPY calls a result within the small allowed gap "inaccurate".
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        problem.solve(solver=cp.SCIP, scip_params={"limits/time": 60, "limits/gap": 1e-4})
    if w.value is None or chosen.value is None:
        raise ValueError(f"No portfolio found: {problem.status}")
    weights = np.where(chosen.value > 0.5, np.clip(w.value, 0, None), 0.0)
    return pd.Series(weights, index=names)


def trust_in_forecasts(history: pd.DataFrame, minimum_years: float = 1.0) -> float:
    """How far past forecasts deserve to be believed, from 0 (not at all) to 1 (fully).

    This is the slope of what happened on what was forecast, comparing stocks with each other
    on the same day. It stays at 0 until there is a year of evidence and the slope is more than
    twice its standard error, so a short lucky spell earns nothing. `history` has columns day,
    forecast and actual, for finished forecasts.
    """
    if history.empty or (history["day"].max() - history["day"].min()).days < 365 * minimum_years:
        return 0.0
    by_day = history.groupby("day")[["forecast", "actual"]]
    centred = history[["forecast", "actual"]] - by_day.transform("mean")
    spread = float((centred["forecast"] ** 2).sum())
    if spread == 0:
        return 0.0
    slope = float((centred["forecast"] * centred["actual"]).sum()) / spread
    # Stocks move together, so each day counts as one observation.
    surprise = centred["forecast"] * (centred["actual"] - slope * centred["forecast"])
    error = float((surprise.groupby(history["day"]).sum() ** 2).sum()) ** 0.5 / spread
    return float(np.clip(slope, 0, 1)) if slope > 2 * error else 0.0
