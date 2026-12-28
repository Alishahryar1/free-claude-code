# Free Claude Code — Makefile
#
# Install FCC from a cloned source tree:
#
#     git clone https://github.com/hsxtheemperor/free-claude-code.git
#     cd free-claude-code
#     make install            # install fcc-* entry points globally
#     make uninstall          # remove them
#
# Requires `uv` (installed automatically if missing). Python 3.14.10 is
# provisioned by uv per pyproject.toml requires-python.

UV ?= uv
PYTHON_VERSION ?= 3.14.10
PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin

export UV_PYTHON_INSTALL_CHANNEL ?= https://github.com/astral-sh/uv-python-install/releases/latest/download

.PHONY: all install uninstall dev test lint typecheck format clean help

all: install

help:
	@printf 'Free Claude Code targets:\n'
	@printf '  make install   install fcc-* entry points from this source tree\n'
	@printf '  make uninstall remove fcc-* entry points installed by make install\n'
	@printf '  make dev       editable install for development\n'
	@printf '  make test      run the Python test suite\n'
	@printf '  make lint      ruff check + format check\n'
	@printf '  make typecheck pyrefly strict check\n'
	@printf '  make format    ruff format + check\n'
	@printf '  make clean     remove build artifacts and the .venv\n'

ensure-uv:
	@if ! command -v $(UV) >/dev/null 2>&1; then \
		printf 'uv is not installed. Installing standalone uv...\n'; \
		curl -fsSL https://astral.sh/uv/install.sh | sh; \
	fi
	@printf 'Using uv: %s\n' "$$(command -v $(UV))"

ensure-python: ensure-uv
	@$(UV) python install $(PYTHON_VERSION) 2>/dev/null || true

install: ensure-python
	$(UV) pip install --python $(PYTHON_VERSION) .
	@printf '\nFCC installed. Entry points should be on PATH in %s\n' "$$($(UV) tool dir --bin 2>/dev/null || true)"
	@printf 'Start the proxy with: fcc-server\n'

dev: ensure-python
	$(UV) pip install --python $(PYTHON_VERSION) --editable .
	@printf '\nFCC installed in editable (dev) mode.\n'

uninstall:
	$(UV) pip uninstall --python $(PYTHON_VERSION) free-claude-code -y 2>/dev/null || true
	@printf 'FCC uninstalled.\n'

test: ensure-python
	$(UV) run --python $(PYTHON_VERSION) pytest -n 0

lint: ensure-python
	$(UV) run --python $(PYTHON_VERSION) ruff check
	$(UV) run --python $(PYTHON_VERSION) ruff format --check

typecheck: ensure-python
	$(UV) run --python $(PYTHON_VERSION) pyrefly check

format: ensure-python
	$(UV) run --python $(PYTHON_VERSION) ruff format
	$(UV) run --python $(PYTHON_VERSION) ruff check --fix

clean:
	rm -rf .venv build dist *.egg-info src/free_claude_code.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find . -name '*.pyc' -delete
