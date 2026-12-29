"""Tests for the website export."""

import json
from datetime import date
from typing import Any
from unittest.mock import MagicMock

from src.export import PAGE_SIZE, build_export, fetch_rows, trading_sessions

# Thursday 25 December 2025 is a market holiday.
SESSIONS = [date(2025, 12, day) for day in (22, 23, 24, 26, 29, 30)]


def make_row(as_of: str, history: list[float], predicted: float, **extra: Any) -> dict[str, Any]:
    return {
        "ticker": "AAPL",
        "as_of_date": as_of,
        "created_at": f"{as_of}T15:00:00",
        "actual_prices_last_month": json.dumps(history),
        "predicted_price": predicted,
        "portfolio_weight": 0.25,
        **extra,
    }


def test_matches_forecast_with_the_close_it_predicted() -> None:
    rows = [
        make_row("2025-12-24", [100.0, 101.0], 105.0),
        make_row("2025-12-26", [100.0, 101.0, 102.0], 103.0),
    ]
    ticker = build_export(rows, SESSIONS)["tickers"][0]

    assert ticker["closes"] == [["2025-12-22", 100.0], ["2025-12-23", 101.0], ["2025-12-24", 102.0]]
    first, second = ticker["forecasts"]
    assert (first["target"], first["lastClose"], first["actual"]) == ("2025-12-24", 101.0, 102.0)
    assert (second["target"], second["actual"]) == ("2025-12-26", None)


def test_keeps_one_forecast_for_a_weekend_and_the_next_trading_day() -> None:
    rows = [
        make_row(day, [102.0, 104.0], predicted)
        for day, predicted in (("2025-12-27", 1.0), ("2025-12-28", 2.0), ("2025-12-29", 3.0))
    ]
    forecasts = build_export(rows, SESSIONS)["tickers"][0]["forecasts"]

    assert [(item["target"], item["forecast"]) for item in forecasts] == [("2025-12-29", 3.0)]


def test_skips_rows_without_price_history() -> None:
    assert build_export([make_row("2025-12-24", [], 1.0)], SESSIONS)["tickers"] == []


def test_fetch_rows_reads_every_page() -> None:
    client = MagicMock()
    query = client.table.return_value.select.return_value
    query.order.return_value = query
    query.range.return_value.execute.side_effect = [
        MagicMock(data=[{}] * PAGE_SIZE),
        MagicMock(data=[{}] * 5),
    ]

    assert len(fetch_rows(client)) == PAGE_SIZE + 5
    assert query.range.call_args_list[1].args == (PAGE_SIZE, 2 * PAGE_SIZE - 1)


def test_trading_sessions_leave_out_holidays_and_weekends() -> None:
    assert trading_sessions(date(2025, 12, 22), date(2025, 12, 30)) == SESSIONS


def test_leaves_out_forecasts_from_the_earlier_model() -> None:
    rows = [
        make_row("2025-12-24", [100.0, 101.0], 105.0),
        make_row("2025-12-26", [101.0, 102.0], 103.0),
    ]
    ticker = build_export(rows, SESSIONS, date(2025, 12, 26))["tickers"][0]

    assert [item["target"] for item in ticker["forecasts"]] == ["2025-12-26"]
    assert ticker["closes"][0] == ["2025-12-22", 100.0]
