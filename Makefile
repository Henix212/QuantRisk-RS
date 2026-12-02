# PyO3 test binaries need libpython at runtime (conda / venv).
PYTHON ?= python3
LIBDIR := $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')

.PHONY: test
test:
	LD_LIBRARY_PATH="$(LIBDIR):$${LD_LIBRARY_PATH}" cargo test
