# Desk market data

`etf_returns.csv` / `etf_prices.csv`: daily **Yahoo Finance** adjusted closes for
SPY, QQQ, IWM, EFA, TLT, GLD, XLE, XLF (2015-01 → 2024-12, intersection of trading days).

Refresh:

```bash
uv pip install yfinance pandas
.venv/bin/python data/fetch_etf.py
```

CSVs are committed so `desk_proof.ipynb` runs offline after clone. Local download
caches under `data/.cache/` are gitignored.
