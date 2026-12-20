# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

Free Claude Code (FCC) is a local proxy that connects coding agents to many AI providers. It accepts Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, and Gemini requests; resolves provider/model routes, API keys, reasoning settings, and fallbacks; and preserves streaming and tool-use behavior across protocol conversions.

On `main`: the complete Python/FastAPI product and reference implementation lives under `src/free_claude_code/`, normally served on `127.0.0.1:8082`.

The experimental Rust/React migration (`rust-backend/`, `web/`) continues on the `rustc-reactjs` branch and is intentionally not present on `main`. Do not delete Python code or redirect an endpoint to Rust until that slice has parity coverage.

## Development Commands

### Python application

Use `uv` for all Python commands. The project requires Python 3.14.10; `uv` installs the required interpreter automatically.

```bash
uv run fcc-server          # Start the full application on port 8082
uv run fcc-claude          # Launch Claude Code through FCC
uv run fcc-codex           # Launch Codex through FCC
uv run fcc-doctor          # Diagnose an installation
```

Other `fcc-*` launchers are declared in `pyproject.toml`.

## Quality Checks and Tests

### Python (the CI entry point on `main`)

```bash
./scripts/ci.sh                  # Full local Python CI, including Playwright
uv run ruff format               # Repair formatting
uv run ruff check --fix          # Repair autofixable lint
uv run pyrefly check             # Warnings fail this check
uv run pytest -v --tb=short      # Unit/integration suite
```

Run focused tests with xdist disabled:

```bash
uv run pytest tests/api/test_api.py -n 0 -v
uv run pytest tests/api/test_api.py::<test_name> -n 0 -v
uv run pytest tests -n 0 -k <expression>
```

`scripts/ci.sh` supports repeated `--only <check>` and `--skip <check>` options, plus `--dry-run`. For example, `./scripts/ci.sh --only playwright` installs Chromium and runs the deterministic browser suite. Note that the full script repairs formatting and lint rather than running read-only checks.

`tests/` is the deterministic Python suite, `e2e/` contains Playwright admin tests, and `smoke/` contains opt-in local/live product scenarios. Live smoke runs require `FCC_LIVE_SMOKE=1` and can contact real providers, local model servers, or messaging platforms; see `smoke/README.md` before enabling them.

## Architecture

### Python request path

`runtime/bootstrap.py` is the production composition root. It builds configuration, the provider runtime manager, SQLite services, Codex/Claude harness factories, and `ApplicationRuntime`, then supplies those services to `api/app.py`. `ApplicationRuntime` owns startup, shutdown, configuration publication, and process-lifetime resources.

Generation requests follow this path:

1. `api/routes.py` and `api/handlers/` validate inbound protocol requests, authentication, editor profiles, and streaming lifetimes.
2. `application/routing.py` resolves public model names to canonical `provider/model` targets, Claude tier mappings, numbered keys, reasoning policy, and ordered fallbacks.
3. `application/execution.py` and `application/model_fallback/` open provider streams, coordinate retries/fallbacks, and recover partial streams.
4. `providers/` implements upstream transports and provider-specific behavior. `runtime/provider_manager.py` owns provider generations, leases, configuration reloads, model catalogs, and admission state.
5. `core/anthropic/`, `core/chat_completions/`, `core/openai_responses/`, and `core/gemini/` contain protocol models and wire/stream conversions shared by handlers and providers.

Keep shared Anthropic protocol behavior in `core/anthropic/`; do not import it from an unrelated provider. Keep provider-specific configuration with its provider. `config/provider_catalog.py` describes providers, while `providers/runtime/` handles construction, discovery, and caching.

`config/` manages settings, managed env files, migrations, model references, and provider metadata. Runtime configuration is stored in `~/.fcc/.env`; SQLite state defaults to `~/.fcc/fcc.db`. Browser Code sessions combine `application/code_sessions/`, `runtime/code_sessions_sqlite.py`, and the harness implementations created in `runtime/bootstrap.py`. CLI agent launchers live in `cli/launchers/`; editor/app integration logic is under `harnesses/` and `runtime/`.

## Project Conventions

- Target Python 3.14 native lazy annotations; do not add `from __future__ import annotations`.
- CI rejects `# type: ignore`, `# ty: ignore`, and `# pyrefly: ignore`; fix typing/import-boundary problems instead of suppressing them.
- Follow Ruff formatting and import ordering, and keep Pyrefly strict-mode output warning-free.
- Add focused tests for behavior changes. Preserve the public Claude Code and Codex workflows and protocol error contracts.
- PRs changing `assets/`, `scripts/`, `src/`, `pyproject.toml`, or `uv.lock` need a title prefixed with `patch: `, `minor: `, or `major: `. Do not edit version numbers; publishing calculates them after merge.
- Do not open Docker integration PRs. Standalone documentation PRs are reserved for the repository owner; documentation accompanying production changes is welcome.