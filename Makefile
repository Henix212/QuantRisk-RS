# PyO3 test binaries need libpython at runtime (conda / venv).
PYTHON ?= python3
LIBDIR := $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')
export LD_LIBRARY_PATH := $(LIBDIR):$(LD_LIBRARY_PATH)

.PHONY: test cov cov-html
test:
	cargo test

# Text summary (ignores python.rs bridge — see .cargo/llvm-cov.toml)
cov:
	cargo llvm-cov --summary-only --ignore-filename-regex 'python\.rs'

# HTML report + open in browser
cov-html:
	cargo llvm-cov --html --open --ignore-filename-regex 'python\.rs'
