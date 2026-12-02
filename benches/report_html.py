#!/usr/bin/env python3
"""Build an HTML report: Criterion (Rust) vs NumPy / quantrisk_rs bindings.

Reads `target/criterion/**/new/estimates.json` (nanoseconds) and re-times
the NumPy / binding paths from `bench_numpy.py`.

Usage:
  make bench-html
  # or after `make bench`:
  python benches/report_html.py --open
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_numpy import (  # noqa: E402
    numpy_erc,
    numpy_monte_carlo_var_cvar,
    numpy_walk_forward,
    spd_cov,
    timeit,
)

import numpy as np

CRITERION = ROOT / "target" / "criterion"
OUT_DIR = ROOT / "target" / "bench-report"

BENCHES = [
    {
        "id": "monte_carlo_var_cvar",
        "label": "Monte Carlo VaR / CVaR",
        "scale": "10 assets × 1M paths",
        "criterion": CRITERION / "monte_carlo_var_cvar" / "10_assets_1M_paths" / "new" / "estimates.json",
        "criterion_html": "../criterion/monte_carlo_var_cvar/10_assets_1M_paths/report/index.html",
    },
    {
        "id": "equal_risk_contribution",
        "label": "Equal risk contribution (ERC)",
        "scale": "50 assets",
        "criterion": CRITERION / "equal_risk_contribution" / "50_assets" / "new" / "estimates.json",
        "criterion_html": "../criterion/equal_risk_contribution/50_assets/report/index.html",
    },
    {
        "id": "walk_forward",
        "label": "Walk-forward backtest",
        "scale": "10Y daily × 10 assets (2,520)",
        "criterion": CRITERION / "walk_forward" / "10Y_daily_10_assets" / "new" / "estimates.json",
        "criterion_html": "../criterion/walk_forward/10Y_daily_10_assets/report/index.html",
    },
]


def ns_to_ms(ns: float) -> float:
    return ns / 1e6


def read_criterion_median_ms(path: Path) -> float | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    # point_estimate is nanoseconds
    return ns_to_ms(data["median"]["point_estimate"])


def measure_python() -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}

    n = 10
    cov = spd_cov(n, 42)
    w = np.full(n, 1.0 / n)
    mu = np.full(n, 0.0004)
    np_mc = timeit(lambda: numpy_monte_carlo_var_cvar(w, mu, cov, 1_000_000), repeats=3)

    cov50 = spd_cov(50, 7)
    np_erc = timeit(lambda: numpy_erc(cov50), repeats=5)

    t, n_a = 2520, 10
    rng = np.random.default_rng(99)
    returns = rng.normal(0.0, 0.01, size=(t, n_a))
    reb = np.arange(0, t, 21)
    ws = np.full((len(reb), n_a), 1.0 / n_a)
    np_wf = timeit(lambda: numpy_walk_forward(returns, ws, reb, 10.0), repeats=5)

    out["monte_carlo_var_cvar"] = {"numpy": np_mc * 1e3, "qr": None}
    out["equal_risk_contribution"] = {"numpy": np_erc * 1e3, "qr": None}
    out["walk_forward"] = {"numpy": np_wf * 1e3, "qr": None}

    try:
        import quantrisk_rs as qr
    except Exception:
        return out

    try:
        out["monte_carlo_var_cvar"]["qr"] = (
            timeit(lambda: qr.monte_carlo_var_cvar(w, mu, cov, 1_000_000, 0.99), repeats=3)
            * 1e3
        )
    except Exception:
        pass
    try:
        out["equal_risk_contribution"]["qr"] = (
            timeit(lambda: qr.equal_risk_contribution(cov50, 500, 1e-10), repeats=5) * 1e3
        )
    except Exception:
        pass
    try:
        out["walk_forward"]["qr"] = (
            timeit(
                lambda: qr.walk_forward(returns, ws, reb.astype(np.int64), 10.0),
                repeats=5,
            )
            * 1e3
        )
    except Exception:
        pass
    return out


def fmt_ms(x: float | None) -> str:
    if x is None:
        return "—"
    if x < 0.1:
        return f"{x * 1e3:.1f} µs"
    if x < 10:
        return f"{x:.3f} ms"
    return f"{x:.1f} ms"


def speedup(ref: float | None, rust: float | None) -> str:
    if ref is None or rust is None or rust <= 0:
        return "—"
    return f"{ref / rust:.1f}×"


def render(rows: list[dict]) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tr = []
    for r in rows:
        tr.append(
            f"""<tr>
  <td><strong>{r['label']}</strong><br><span class="muted">{r['scale']}</span></td>
  <td class="num">{fmt_ms(r['numpy'])}</td>
  <td class="num">{fmt_ms(r['qr'])}</td>
  <td class="num rust">{fmt_ms(r['rust'])}</td>
  <td class="num">{speedup(r['numpy'], r['rust'])}</td>
  <td><a href="{r['criterion_html']}">Criterion</a></td>
</tr>"""
        )
    body = "\n".join(tr)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>QuantRisk-RS — Bench report</title>
  <style>
    :root {{
      --bg: #0f1419;
      --card: #1a222c;
      --text: #e7ecf1;
      --muted: #8b9aab;
      --accent: #3dd6c6;
      --rust: #dea584;
      --line: #2a3542;
    }}
    body {{
      margin: 0; font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      background: radial-gradient(1200px 600px at 10% -10%, #1b3a3a 0%, var(--bg) 55%);
      color: var(--text); padding: 2.5rem 1.5rem 4rem;
    }}
    main {{ max-width: 960px; margin: 0 auto; }}
    h1 {{ font-size: 1.75rem; margin: 0 0 0.35rem; letter-spacing: -0.02em; }}
    .sub {{ color: var(--muted); margin-bottom: 1.75rem; }}
    .card {{
      background: color-mix(in srgb, var(--card) 92%, black);
      border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
      box-shadow: 0 12px 40px rgba(0,0,0,.35);
    }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 0.85rem 1rem; text-align: left; border-bottom: 1px solid var(--line); vertical-align: top; }}
    th {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); background: #121820; }}
    tr:last-child td {{ border-bottom: 0; }}
    .num {{ font-variant-numeric: tabular-nums; font-family: "IBM Plex Mono", ui-monospace, monospace; }}
    .rust {{ color: var(--rust); font-weight: 600; }}
    .muted {{ color: var(--muted); font-size: 0.85rem; }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .links {{ margin-top: 1.25rem; color: var(--muted); font-size: 0.9rem; }}
    .links a {{ margin-right: 1rem; }}
  </style>
</head>
<body>
<main>
  <h1>QuantRisk-RS performance</h1>
  <p class="sub">Rust Criterion medians vs NumPy / PyO3 bindings · generated {now}</p>
  <div class="card">
    <table>
      <thead>
        <tr>
          <th>Benchmark</th>
          <th>NumPy</th>
          <th>qr (PyO3)</th>
          <th>Rust Criterion</th>
          <th>vs NumPy</th>
          <th>Detail</th>
        </tr>
      </thead>
      <tbody>
{body}
      </tbody>
    </table>
  </div>
  <p class="links">
    <a href="../criterion/report/index.html">Full Criterion report</a>
    <a href="../../benches/bench_numpy.py">bench_numpy.py</a>
  </p>
</main>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true", help="Open the report in a browser")
    ap.add_argument("--skip-python", action="store_true", help="Only Criterion numbers")
    args = ap.parse_args()

    py = (
        {b["id"]: {"numpy": None, "qr": None} for b in BENCHES}
        if args.skip_python
        else measure_python()
    )

    rows = []
    for b in BENCHES:
        rust = read_criterion_median_ms(b["criterion"])
        p = py.get(b["id"], {})
        rows.append(
            {
                "label": b["label"],
                "scale": b["scale"],
                "numpy": p.get("numpy"),
                "qr": p.get("qr"),
                "rust": rust,
                "criterion_html": b["criterion_html"],
            }
        )
        if rust is None:
            print(f"warn: missing Criterion data for {b['id']} (run `make bench` first)", file=sys.stderr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "index.html"
    out.write_text(render(rows), encoding="utf-8")
    print(f"wrote {out}")

    if args.open:
        import webbrowser

        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
