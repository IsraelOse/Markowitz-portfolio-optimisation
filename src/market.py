"""Daily opening and closing prices for the wider stock list, adjusted for splits and dividends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.universe import BENCHMARK, CASH_RATE, TICKERS


@dataclass(frozen=True)
class Market:
    """Prices by day (rows) and ticker (columns), and the yearly cash rate as a fraction."""

    opens: pd.DataFrame
    closes: pd.DataFrame
    cash_rate: pd.Series

    def until(self, day: pd.Timestamp) -> Market:
        """Everything known after the close of the given day."""
        return Market(self.opens.loc[:day], self.closes.loc[:day], self.cash_rate.loc[:day])


def download(start: str, end: str | None = None) -> Market:
    """Download prices. The end day itself is not included."""
    raw = yf.download(
        [*TICKERS, BENCHMARK, CASH_RATE],
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    days = raw["Close"][BENCHMARK].dropna().index
    if days.empty:
        raise ValueError("No prices were downloaded")
    closes = raw["Close"].loc[days]
    opens = raw["Open"].loc[days]
    rate = (closes[CASH_RATE].ffill().bfill() / 100).rename("cash_rate")
    names = [*TICKERS, BENCHMARK]
    missing = [t for t in names if closes[t].notna().sum() == 0]
    if missing:
        raise ValueError(f"No prices for {', '.join(missing)}")
    return Market(opens[names], closes[names], rate)


def save(market: Market, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    market.opens.to_csv(folder / "opens.csv.gz")
    market.closes.to_csv(folder / "closes.csv.gz")
    market.cash_rate.to_csv(folder / "cash_rate.csv.gz")


def load(folder: Path) -> Market:
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(folder / f"{name}.csv.gz", index_col=0, parse_dates=True)

    return Market(read("opens"), read("closes"), read("cash_rate")["cash_rate"])
