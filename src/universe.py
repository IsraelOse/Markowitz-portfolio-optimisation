"""The stocks the model may hold, grouped by sector, and the index used as a benchmark.

The list is today's large companies. Applying it to the past favours survivors, so backtest
returns are flattered. Equal weights of the same list carry the same bias, which is why the
model is compared with them as well as with the index.
"""

from __future__ import annotations

BENCHMARK = "SPY"
CASH_RATE = "^IRX"  # 13-week US Treasury bill yield, in percent

SECTORS: dict[str, list[str]] = {
    "Technology": "AAPL MSFT NVDA AMD TSM PLTR AVGO ORCL CRM ADBE CSCO INTC TXN QCOM IBM".split(),
    "Communication": "GOOG META NFLX DIS CMCSA VZ T TMUS".split(),
    "Consumer discretionary": "AMZN TSLA HD MCD NKE LOW SBUX BKNG TJX".split(),
    "Consumer staples": "PG KO PEP COST WMT PM MO CL MDLZ".split(),
    "Health care": "JNJ UNH LLY MRK ABBV PFE TMO ABT DHR AMGN MDT".split(),
    "Financials": "JPM BAC WFC GS MS BLK AXP V MA C SCHW".split(),
    "Industrials": "CAT HON UPS UNP BA GE LMT DE RTX".split(),
    "Energy": "XOM CVX COP SLB EOG OXY VLO".split(),
    "Utilities": "NEE DUK SO D AEP EXC SRE".split(),
    "Materials": "LIN SHW FCX NEM ECL APD NUE".split(),
    "Real estate": "AMT PLD CCI EQIX PSA O SPG".split(),
}
SECTOR_OF: dict[str, str] = {t: sector for sector, names in SECTORS.items() for t in names}
TICKERS: list[str] = list(SECTOR_OF)
