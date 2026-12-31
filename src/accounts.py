"""Simulated accounts: trades at the opening price, costs, interest, margin and daily value."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.allocation import YEAR
from src.market import Market


@dataclass(frozen=True)
class Terms:
    start: float = 100_000.0
    trading_cost: float = 0.0005
    borrow_spread: float = 0.025
    maintenance: float = 0.25  # equity required, as a share of the value of the stocks
    may_borrow: bool = False


@dataclass(frozen=True)
class Result:
    days: pd.DataFrame
    trades: pd.DataFrame
    shares: pd.Series


def simulate(market: Market, targets: dict[pd.Timestamp, pd.Series], terms: Terms) -> Result:
    """Follow target weights through time.

    `targets` maps a trading day to the weights bought at that day's open. They must have been
    decided with prices from earlier days. Between those days the number of shares is fixed.
    """
    first = min(targets)
    opens = market.opens.ffill().loc[first:]
    closes = market.closes.ffill().loc[first:]
    rates = market.cash_rate.loc[first:]
    shares = pd.Series(0.0, index=closes.columns)
    cash, before, force_sale = terms.start, terms.start, False
    days, trades = [], []

    for day in closes.index:
        price = opens.loc[day].fillna(closes.loc[day])
        traded = cost = 0.0
        target = targets.get(day)
        if target is None and force_sale:
            value = shares * price.fillna(0)
            target = value / value.sum()  # A margin call: sell until nothing is borrowed.
        if target is not None:
            holding = shares * price.fillna(0)
            equity = cash + holding.sum()
            wanted = target.reindex(shares.index).fillna(0.0) * equity
            wanted[price.isna()] = 0.0
            cost = terms.trading_cost * float((wanted - holding).abs().sum())
            if not terms.may_borrow and wanted.sum() + cost > equity:
                wanted *= (equity - cost) / wanted.sum()
            change = wanted - holding
            traded = float(change.abs().sum())
            cost = terms.trading_cost * traded
            cash -= float(change.sum()) + cost
            shares = (wanted / price).fillna(0.0)
            trades += [
                {"day": day, "ticker": t, "dollars": float(v), "price": float(price[t])}
                for t, v in change.items()
                if abs(v) >= 1
            ]

        rate = float(rates.loc[day])
        interest = cash * (rate if cash >= 0 else rate + terms.borrow_spread) / YEAR
        cash += interest
        stocks = float((shares * closes.loc[day].fillna(0)).sum())
        equity = cash + stocks
        loan = max(0.0, -cash)
        required = terms.maintenance * stocks if loan > 0 else 0.0
        force_sale = loan > 0 and equity < required
        days.append(
            {
                "day": day,
                "equity": equity,
                "profit": equity - before,
                "return": equity / before - 1,
                "cash": max(0.0, cash),
                "borrowed": loan,
                "stocks": stocks,
                "interest": interest,
                "cost": cost,
                "traded": traded,
                "required": required,
                # Fall in the stocks' value that would trigger a margin call.
                "room": 1 - loan / ((1 - terms.maintenance) * stocks) if loan > 0 else np.nan,
                "margin_call": force_sale,
            }
        )
        before = equity

    return Result(
        pd.DataFrame(days).set_index("day"),
        pd.DataFrame(trades, columns=["day", "ticker", "dollars", "price"]),
        shares,
    )


def measures(days: pd.DataFrame, cash_rate: pd.Series) -> dict[str, float | None]:
    """Performance figures. Ratios are left out until there are 20 days to measure."""
    returns = days["return"]
    equity = days["equity"]
    start = equity.iloc[0] / (1 + returns.iloc[0])
    peak = equity.cummax().clip(lower=start)
    result: dict[str, float | None] = {
        "total": float(equity.iloc[-1] / start - 1),
        "drawdown": float((equity / peak - 1).min()),
        "costs": float(days["cost"].sum()),
        "yearly": None,
        "volatility": None,
        "sharpe": None,
        "valueAtRisk": None,
    }
    if len(returns) >= 20:
        excess = returns - cash_rate.reindex(returns.index).ffill() / YEAR
        spread = float(returns.std())
        result["volatility"] = spread * YEAR**0.5
        result["sharpe"] = float(excess.mean() / excess.std() * YEAR**0.5) if spread else None
        result["valueAtRisk"] = float(-np.quantile(returns, 0.05))
    if len(returns) >= YEAR:
        result["yearly"] = float((equity.iloc[-1] / start) ** (YEAR / len(returns)) - 1)
    return result
