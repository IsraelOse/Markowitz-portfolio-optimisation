"""Tests for the portfolio model and the simulated accounts, on made-up prices."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import live
from src.accounts import Terms, measures, simulate
from src.allocation import Policy, estimate_risk, expected_returns, optimise, trust_in_forecasts
from src.market import Market
from src.strategy import decide, drifted, finished
from src.universe import BENCHMARK, SECTOR_OF, TICKERS


@pytest.fixture(scope="module")
def market() -> Market:
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2023-01-02", periods=800)
    index = rng.normal(0.0004, 0.010, len(days))
    own = rng.normal(0, 0.013, (len(days), len(TICKERS)))
    returns = pd.DataFrame(
        index[:, None] * rng.uniform(0.6, 1.5, len(TICKERS)) + own, days, TICKERS
    )
    returns[BENCHMARK] = index
    closes = 100 * (1 + returns).cumprod()
    opens = closes.shift().fillna(100) * (1 + rng.normal(0, 0.003, closes.shape))
    return Market(opens, closes, pd.Series(0.04, days))


def solve(market: Market, policy: Policy, forecast: pd.Series, trust: float) -> tuple:
    risk = estimate_risk(market.closes[TICKERS], market.closes[BENCHMARK])
    expected = expected_returns(forecast, trust, risk.beta, 0.04, policy, 5)
    return optimise(expected, risk, SECTOR_OF, 0.04, policy), risk


@pytest.mark.parametrize(
    "policy", [Policy(risk_aversion=0.5), Policy(0.15, 1.5, 0.5), Policy(caution=0.5)]
)
def test_every_constraint_holds(market: Market, policy: Policy) -> None:
    forecast = pd.Series(np.random.default_rng(1).normal(0, 0.01, len(TICKERS)), TICKERS)
    w, risk = solve(market, policy, forecast, 1.0)
    held = w[w > 0]
    own = np.sqrt(np.diag(risk.covariance))
    assert len(held) > 0
    assert w.sum() <= policy.gross_limit + 1e-5
    assert np.sqrt(w @ risk.covariance @ w) <= policy.risk_limit + 1e-5
    assert held.min() >= policy.minimum - 1e-5
    assert (w <= np.minimum(policy.maximum, policy.own_risk * policy.risk_limit / own) + 1e-5).all()
    assert w.groupby(SECTOR_OF).sum().max() <= policy.sector_limit + 1e-5
    assert w @ risk.beta <= policy.beta_limit + 1e-5


def test_one_extreme_forecast_cannot_take_over(market: Market) -> None:
    forecast = pd.Series(0.0, TICKERS)
    forecast["TSM"] = 0.05
    w, _ = solve(market, Policy(), forecast, 1.0)
    assert 0 < w["TSM"] <= 0.10 + 1e-6


def test_caution_reduces_the_amount_invested(market: Market) -> None:
    flat = pd.Series(0.0, TICKERS)
    bold, _ = solve(market, Policy(), flat, 0.0)
    careful, _ = solve(market, Policy(caution=0.3), flat, 0.0)
    assert careful.sum() < bold.sum()


def test_trust_is_earned() -> None:
    rng = np.random.default_rng(3)
    days = np.repeat(pd.bdate_range("2024-01-01", periods=300), 50)
    forecast = rng.normal(0, 0.01, len(days))
    noise = rng.normal(0, 0.01, len(days))
    history = pd.DataFrame({"day": days, "forecast": forecast, "actual": forecast * 0.5 + noise})
    assert trust_in_forecasts(history) == pytest.approx(0.5, abs=0.03)
    assert trust_in_forecasts(history.assign(actual=-forecast)) == 0
    assert trust_in_forecasts(history[history["day"] < "2024-06-01"]) == 0  # Too short.
    assert trust_in_forecasts(history.assign(actual=noise)) == 0  # Not clearly better than luck.


def test_the_model_invests_without_any_forecast(market: Market) -> None:
    w, _ = solve(market, Policy(risk_aversion=1.0), pd.Series(0.0, TICKERS), 0.0)
    assert w.sum() > 0.3


def test_unfinished_forecasts_are_not_scored(market: Market) -> None:
    day = market.closes.index[700]
    forecasts = pd.DataFrame(
        {"day": market.closes.index[[694, 695, 698]], "ticker": "AAPL", "forecast": 0.01}
    )
    result = finished(forecasts, market.until(day).closes, 5)
    assert list(result["day"]) == list(market.closes.index[[694, 695]])
    prices = market.closes["AAPL"]
    assert result["actual"].iloc[1] == pytest.approx(prices.iloc[700] / prices.iloc[695] - 1)


def test_decisions_ignore_later_prices(market: Market) -> None:
    day = market.closes.index[700]
    changed = Market(market.opens.copy(), market.closes.copy(), market.cash_rate)
    changed.closes.loc[changed.closes.index > day] *= 5
    forecast = pd.Series(0.0, TICKERS)
    results = [
        decide(m.until(day), forecast, pd.DataFrame(), Policy(), None, 5, 0.0)[0]
        for m in (market, changed)
    ]
    pd.testing.assert_series_equal(*results)


def tiny(opens: list[float], closes: list[float], rate: float = 0.0) -> Market:
    days = pd.bdate_range("2026-01-05", periods=len(opens))
    return Market(
        pd.DataFrame({"AAA": opens}, days),
        pd.DataFrame({"AAA": closes}, days),
        pd.Series(rate, days),
    )


def test_buying_at_the_open_misses_the_overnight_gap() -> None:
    market = tiny([110, 120], [110, 120])  # The price before the first day was 100.
    result = simulate(
        market, {market.closes.index[0]: pd.Series({"AAA": 1.0})}, Terms(trading_cost=0)
    )
    assert result.days["equity"].tolist() == pytest.approx([100_000, 100_000 * 120 / 110])


def test_costs_never_create_a_loan_in_the_cash_account() -> None:
    market = tiny([100, 100], [100, 100])
    result = simulate(market, {market.closes.index[0]: pd.Series({"AAA": 1.0})}, Terms())
    assert result.days["borrowed"].max() == pytest.approx(0, abs=0.01)
    assert result.days["equity"].iloc[-1] == pytest.approx(99_950, abs=0.1)


def test_margin_account_by_hand() -> None:
    market = tiny([100, 100], [100, 90], rate=0.0)
    terms = Terms(may_borrow=True, trading_cost=0, borrow_spread=0.0252)
    result = simulate(market, {market.closes.index[0]: pd.Series({"AAA": 1.5})}, terms)
    first, second = result.days.iloc[0], result.days.iloc[1]
    assert first["interest"] == pytest.approx(-5.0)  # 50,000 x 2.52% / 252
    assert first["borrowed"] == pytest.approx(50_005)
    assert first["required"] == pytest.approx(37_500)
    assert first["room"] == pytest.approx(1 - 50_005 / (0.75 * 150_000))
    assert second["profit"] == pytest.approx(-15_005, abs=0.01)


def test_a_margin_call_sells_at_the_next_open() -> None:
    market = tiny([100, 40, 40], [40, 40, 40])
    terms = Terms(may_borrow=True, trading_cost=0, borrow_spread=0)
    result = simulate(market, {market.closes.index[0]: pd.Series({"AAA": 1.5})}, terms)
    assert result.days["margin_call"].tolist() == [True, False, False]
    assert result.days["borrowed"].iloc[1] == pytest.approx(0, abs=0.01)
    assert result.days["equity"].iloc[1] == pytest.approx(10_000)


def test_drifted_weights() -> None:
    target = pd.Series({"AAA": 0.5})
    now = drifted(target, pd.Series({"AAA": 100.0}), pd.DataFrame({"AAA": [150.0]}))
    assert now["AAA"] == pytest.approx(0.75 / 1.25)


def test_measures(market: Market) -> None:
    result = simulate(
        market, {market.closes.index[0]: pd.Series({BENCHMARK: 1.0})}, Terms(trading_cost=0)
    )
    m = measures(result.days, market.cash_rate)
    returns = result.days["return"]
    assert m["volatility"] == pytest.approx(returns.std() * 252**0.5)
    assert m["sharpe"] == pytest.approx((returns - 0.04 / 252).mean() / returns.std() * 252**0.5)
    assert m["total"] == pytest.approx((1 + returns).prod() - 1)
    short = measures(result.days.head(5), market.cash_rate)
    assert short["sharpe"] is None and short["volatility"] is None


def test_a_decision_after_the_opening_waits_for_the_next_day() -> None:
    before = pd.Timestamp("2026-12-29 14:00", tz="UTC")
    after = pd.Timestamp("2026-12-29 15:00", tz="UTC")
    assert live.next_opening(before) == pd.Timestamp("2026-12-29")
    assert live.next_opening(after) == pd.Timestamp("2026-12-30")
    assert live.last_close(before) == pd.Timestamp("2026-12-28")


def test_live_accounts(market: Market, monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"horizon": 5, "trust": 0.0, "risk_aversion": 1.0, "caution": 0.0}
    days = market.closes.index
    monkeypatch.setattr(live, "forecast_all", lambda closes, h, pool: pd.Series(0.0, TICKERS))
    monkeypatch.setattr(live, "next_opening", lambda now: days[701])
    now = pd.Timestamp("2026-01-01", tz="UTC")
    decision = live.make_decision(market.until(days[700]), [], config, now)
    assert live.due([], days[:701], 5)
    assert not live.due([decision], days[:705], 5)
    assert live.due([decision], days[:706], 5)

    waiting = live.build_accounts(market.until(days[700]), [decision], config, now)
    assert waiting["accounts"] is None
    output = live.build_accounts(market.until(days[705]), [decision], config, now)
    json.dumps(output, allow_nan=False)
    cash, margin = output["accounts"]["cash"], output["accounts"]["margin"]
    assert len(cash["days"]) == 5
    assert cash["today"]["borrowed"] == 0
    for a in (cash, margin):
        t = a["today"]
        assert t["equity"] == pytest.approx(t["cash"] + t["stocks"] - t["borrowed"], abs=0.05)
        assert sum(p["value"] for p in a["positions"]) == pytest.approx(t["stocks"], abs=0.1)
