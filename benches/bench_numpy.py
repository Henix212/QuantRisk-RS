#!/usr/bin/env python3
"""NumPy reference timings for the same scales as `cargo bench`.

Run (after maturin develop):
  unset CONDA_PREFIX
  .venv/bin/python benches/bench_numpy.py
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np


def spd_cov(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Diagonally dominant SPD (stable for ERC iteration).
    d = rng.uniform(0.5, 1.5, size=n)
    corr = 0.2
    cov = np.outer(np.sqrt(d), np.sqrt(d)) * corr
    np.fill_diagonal(cov, d)
    return cov


def timeit(fn: Callable[[], object], repeats: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def numpy_monte_carlo_var_cvar(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    n_sim: int,
    alpha: float = 0.99,
) -> tuple[float, float]:
    n = weights.shape[0]
    l = np.linalg.cholesky(cov)
    z = np.random.default_rng(0).standard_normal((n_sim, n))
    r = mu + z @ l.T
    pnl = r @ weights
    q = np.quantile(pnl, 1.0 - alpha)
    tail = pnl[pnl <= q]
    return float(-q), float(-tail.mean())


def numpy_erc(cov: np.ndarray, max_iter: int = 500, tol: float = 1e-10) -> np.ndarray:
    n = cov.shape[0]
    w = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        sig = float(np.sqrt(w @ cov @ w))
        mcr = (cov @ w) / sig
        rc = w * mcr
        target = sig / n
        if np.max(np.abs(rc - target)) < tol:
            break
        raw = w * np.where(np.abs(rc) > tol, (target / rc) ** 0.5, 1.0)
        s = raw.sum()
        if not np.isfinite(s) or abs(s) < tol:
            break
        w = raw / s
    return w


def numpy_walk_forward(
    returns: np.ndarray,
    weights_schedule: np.ndarray,
    reb_idx: np.ndarray,
    cost_bps: float,
) -> np.ndarray:
    t_len, n = returns.shape
    w = np.zeros(n)
    pnl = np.empty(t_len)
    next_reb = 0
    for t in range(t_len):
        cost = 0.0
        if next_reb < len(reb_idx) and reb_idx[next_reb] == t:
            w_new = weights_schedule[next_reb]
            tau = 0.5 * np.abs(w_new - w).sum()
            cost = tau * cost_bps / 10_000.0
            w = w_new.copy()
            next_reb += 1
        pnl[t] = float(w @ returns[t] - cost)
    return pnl


def main() -> None:
    print("=== NumPy reference benches ===\n")

    # MC VaR: 10 assets, 1M paths
    n = 10
    cov = spd_cov(n, 42)
    w = np.full(n, 1.0 / n)
    mu = np.full(n, 0.0004)
    mc_s = timeit(lambda: numpy_monte_carlo_var_cvar(w, mu, cov, 1_000_000), repeats=3)
    print(f"monte_carlo_var_cvar 10×1M   median={mc_s*1e3:8.1f} ms")

    # ERC: 50 assets
    cov50 = spd_cov(50, 7)
    erc_s = timeit(lambda: numpy_erc(cov50), repeats=5)
    print(f"equal_risk_contribution 50   median={erc_s*1e3:8.1f} ms")

    # Walk-forward: 2520 × 10
    t, n = 2520, 10
    rng = np.random.default_rng(99)
    returns = rng.normal(0.0, 0.01, size=(t, n))
    reb = np.arange(0, t, 21)
    ws = np.full((len(reb), n), 1.0 / n)
    wf_s = timeit(lambda: numpy_walk_forward(returns, ws, reb, 10.0), repeats=5)
    print(f"walk_forward 10Y×10          median={wf_s*1e3:8.1f} ms")

    # Optional: same via quantrisk_rs if installed
    try:
        import quantrisk_rs as qr
    except Exception as e:
        print(f"\n(skip qr bindings import: {e})")
        return

    print("\n=== quantrisk_rs (Python bindings) ===\n")
    try:
        rs_mc = timeit(
            lambda: qr.monte_carlo_var_cvar(w, mu, cov, 1_000_000, 0.99), repeats=3
        )
        print(f"qr.monte_carlo_var_cvar      median={rs_mc*1e3:8.1f} ms  (~{mc_s/rs_mc:0.1f}×)")
    except Exception as e:
        print(f"qr.monte_carlo_var_cvar      FAIL ({e})")
    try:
        rs_erc = timeit(lambda: qr.equal_risk_contribution(cov50, 500, 1e-10), repeats=5)
        print(f"qr.equal_risk_contribution   median={rs_erc*1e3:8.1f} ms  (~{erc_s/rs_erc:0.1f}×)")
    except Exception as e:
        print(f"qr.equal_risk_contribution   FAIL ({e})")
    try:
        rs_wf = timeit(
            lambda: qr.walk_forward(returns, ws, reb.astype(np.int64), 10.0), repeats=5
        )
        print(f"qr.walk_forward              median={rs_wf*1e3:8.1f} ms  (~{wf_s/rs_wf:0.1f}×)")
    except Exception as e:
        print(f"qr.walk_forward              FAIL ({e})")


if __name__ == "__main__":
    main()
