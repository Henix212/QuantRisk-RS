//! Criterion benches matching README targets:
//! - Monte Carlo VaR / CVaR: 10 assets, 1M paths
//! - Risk parity (ERC): 50 assets
//! - Walk-forward: 10Y daily (2,520 days)

use criterion::{criterion_group, criterion_main, Criterion};
use quantrisk_rs::backtest::walk_forward;
use quantrisk_rs::monte_carlo::monte_carlo_var_cvar;
use quantrisk_rs::portfolio::risk_parity::equal_risk_contribution;
use quantrisk_rs::types::{MatF, VecF};
use std::hint::black_box;
use std::time::Duration;

fn spd_cov(n: usize, seed: u64) -> MatF {
    // Deterministic SPD: A Aᵀ + ε I (no RNG dependency beyond simple LCG).
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) as f64 / (u32::MAX as f64)
    };
    let mut a = MatF::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            a[(i, j)] = next() - 0.5;
        }
    }
    let mut cov = &a * a.transpose();
    for i in 0..n {
        cov[(i, i)] += 1e-2;
    }
    cov
}

fn bench_monte_carlo_var_cvar(c: &mut Criterion) {
    let n = 10;
    let cov = spd_cov(n, 42);
    let w = VecF::from_element(n, 1.0 / n as f64);
    let mu = VecF::from_element(n, 0.0004);
    let n_sim = 1_000_000usize;

    let mut group = c.benchmark_group("monte_carlo_var_cvar");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));
    group.bench_function("10_assets_1M_paths", |b| {
        b.iter(|| {
            black_box(
                monte_carlo_var_cvar(black_box(&w), black_box(&mu), black_box(&cov), n_sim, 0.99)
                    .unwrap(),
            )
        })
    });
    group.finish();
}

fn bench_equal_risk_contribution(c: &mut Criterion) {
    let n = 50;
    let cov = spd_cov(n, 7);

    let mut group = c.benchmark_group("equal_risk_contribution");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(15));
    group.bench_function("50_assets", |b| {
        b.iter(|| {
            black_box(equal_risk_contribution(black_box(&cov), 500, 1e-10).unwrap())
        })
    });
    group.finish();
}

fn bench_walk_forward(c: &mut Criterion) {
    let t = 2_520usize; // ~10Y trading days
    let n = 10usize;
    let mut returns = MatF::zeros(t, n);
    let mut state = 99u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 33) as f64 / (u32::MAX as f64) - 0.5) * 0.02
    };
    for i in 0..t {
        for j in 0..n {
            returns[(i, j)] = next();
        }
    }

    // Monthly rebalance (~21 days)
    let reb: Vec<usize> = (0..t).step_by(21).collect();
    let mut weights_schedule = MatF::zeros(reb.len(), n);
    for i in 0..reb.len() {
        for j in 0..n {
            weights_schedule[(i, j)] = 1.0 / n as f64;
        }
    }

    let mut group = c.benchmark_group("walk_forward");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(10));
    group.bench_function("10Y_daily_10_assets", |b| {
        b.iter(|| {
            black_box(
                walk_forward(
                    black_box(&returns),
                    black_box(&weights_schedule),
                    black_box(&reb),
                    10.0,
                )
                .unwrap(),
            )
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_monte_carlo_var_cvar,
    bench_equal_risk_contribution,
    bench_walk_forward
);
criterion_main!(benches);
