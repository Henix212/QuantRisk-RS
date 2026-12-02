#!/usr/bin/env python3
"""Download adjusted daily closes for the desk ETF universe → data/etf_*.csv."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "QQQ", "IWM", "EFA", "TLT", "GLD", "XLE", "XLF"]
START = "2015-01-01"
END = "2025-01-01"
OUT = Path(__file__).resolve().parent


def main() -> None:
    raw = yf.download(
        TICKERS,
        start=START,
        end=END,
        auto_adjust=True,
        progress=True,
        threads=True,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        px = raw["Close"].copy()
    else:
        px = raw[["Close"]].copy()
        px.columns = TICKERS[:1]

    px = px[TICKERS].dropna(how="any").sort_index()
    rets = px.pct_change().dropna(how="any")

    px_out = px.copy()
    px_out.index = px_out.index.strftime("%Y-%m-%d")
    px_out.index.name = "date"
    px_out.to_csv(OUT / "etf_prices.csv", float_format="%.8f")

    rets_out = rets.copy()
    rets_out.index = rets_out.index.strftime("%Y-%m-%d")
    rets_out.index.name = "date"
    rets_out.to_csv(OUT / "etf_returns.csv", float_format="%.8f")

    print(f"prices  {px_out.shape}  {px_out.index[0]} → {px_out.index[-1]}")
    print(f"returns {rets_out.shape}  {rets_out.index[0]} → {rets_out.index[-1]}")


if __name__ == "__main__":
    main()
