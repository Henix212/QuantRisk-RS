# PyO3 test binaries need libpython at runtime (conda / venv).
PYTHON ?= python3
LIBDIR := $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')
export LD_LIBRARY_PATH := $(LIBDIR):$(LD_LIBRARY_PATH)

.PHONY: test cov cov-html bench bench-py bench-html
test:
	cargo test

# Text summary (ignores python.rs bridge — see .cargo/llvm-cov.toml)
cov:
	cargo llvm-cov --summary-only --ignore-filename-regex 'python\.rs'

# HTML report + open in browser
cov-html:
	cargo llvm-cov --html --open --ignore-filename-regex 'python\.rs'

# Criterion benches (MC 1M, ERC 50, walk-forward 10Y)
bench:
	cargo bench --bench benchmarks

# NumPy (+ optional quantrisk_rs) wall-clock comparison
bench-py:
	$(PYTHON) benches/bench_numpy.py

# Criterion HTML index
bench-criterion-html:
	xdg-open target/criterion/report/index.html

# Combined HTML: Criterion + NumPy / PyO3 (runs Python timings; needs prior `make bench`)
bench-html:
	$(PYTHON) benches/report_html.py --open

