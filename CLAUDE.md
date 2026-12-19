# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

Free Claude Code (FCC) is a local proxy that connects coding agents to many AI providers. It accepts Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, and Gemini requests; resolves provider/model routes, API keys, reasoning settings, and fallbacks; and preserves streaming and tool-use behavior across protocol conversions.

The repository contains three cooperating implementations:

- `src/free_claude_code/`: the complete Python/FastAPI product and reference implementation, normally on `127.0.0.1:8082`.
- `rust-backend/`: a partial Axum port plus an experimental `frr-*` proxy track, normally on `127.0.0.1:8083`.
- `web/`: a React 19 + TypeScript + Vite admin SPA that targets the Rust backend by default.

The Rust migration is intentionally incremental. Keep Python available for unported integrations, OAuth, messaging, harness execution, and full provider/protocol behavior. Do not delete Python code or redirect an endpoint to Rust until that slice has parity coverage.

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

### React + Rust admin stack

```bash
pnpm --dir web install --frozen-lockfile
cargo build --manifest-path rust-backend/Cargo.toml
./start-rust-stack.sh
```

The stack script starts the Rust backend on `8083` and Vite on `5176` by default; open `http://localhost:5176/admin/code`. It does not start Python on `8082`. Rebuild Rust before rerunning the script after Rust changes because it reuses an existing debug binary.

For a production-style single server:

```bash
pnpm --dir web build
cargo run --release --manifest-path rust-backend/Cargo.toml
```

Rust serves the built SPA and admin API at `http://127.0.0.1:8083/admin/`. `FCC_PORT` changes the Rust port. During Vite development, `VITE_FCC_API_ORIGIN` changes the API target; the default is `http://localhost:8083`.

`./setup-rust-fcc.sh --debug` is the alternative all-in-one migration setup: it starts Python, Rust, and Vite, and installs a managed `fcc-claude` wrapper under `~/.local/bin`.

## Quality Checks and Tests

### Python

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

### Rust

```bash
cargo fmt --manifest-path rust-backend/Cargo.toml
cargo test --manifest-path rust-backend/Cargo.toml
cargo test --manifest-path rust-backend/Cargo.toml <test_name>
```

With both Python on `8082` and Rust on `8083` running, compare their admin responses:

```bash
uv run python rust-backend/tests/compat/harness.py
```

The compatibility harness treats Python as the reference, normalizes the per-process `epoch`, and expects other compared fields and status codes to match. Extend it when porting a slice. Its mutation probes intentionally exercise error paths without writing saved state.

### Frontend

```bash
pnpm --dir web typecheck
pnpm --dir web test
pnpm --dir web exec vitest run src/__tests__/smoke.test.ts  # One test file
pnpm --dir web build                                        # tsc + Vite build
```

Run the relevant Rust and frontend checks in addition to `scripts/ci.sh`; that script covers the original Python and browser CI tracks, not Cargo or Vitest.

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

### Rust port

`rust-backend/src/main.rs` currently composes all admin routes, static-file serving, and the SPA fallback. The main modules are:

- `store.rs`: SQLite queries and session mutations mirroring Python storage behavior.
- `validation.rs`: FastAPI/pydantic-compatible request validation and error shapes.
- `payload.rs` and `cursor.rs`: response serialization and pagination cursors.
- `config.rs`: provider metadata and managed env configuration reads/writes.
- `environment.rs`: local editor environment, session, skill, MCP, and plan discovery.
- `proxy.rs`: the experimental Anthropic-compatible `/v1/messages` and `/v1/models` proxy for the `frr-*` track.

Rust shares `~/.fcc/fcc.db` and `~/.fcc/.env` with Python. Session mutation handlers validate and admit/update records, but do not spawn a coding harness or stream its execution; Python still owns those background services and database migrations. `MIGRATION.md` describes the original migration plan, but its initial read-only-store snapshot predates the mutation code now present.

Port one vertical slice at a time and preserve Python-compatible status codes and JSON error bodies. The Rust proxy is not a replacement for Python's complete four-protocol conversion, fallback, and streaming-recovery stack.

### React admin SPA

`web/src/App.tsx` defines routes below the `/admin` router basename. `main.tsx` installs the shared TanStack Query client. Pages call the handwritten typed API wrapper in `web/src/api/client.ts`; its interfaces mirror Rust response shapes rather than a generated OpenAPI client.

Vite proxies `/admin/api` and `/v1` to Rust. For production, `pnpm --dir web build` writes `web/dist`; Rust serves `/admin/assets` from that directory and returns `index.html` for client-side routes.

## Project Conventions

- Target Python 3.14 native lazy annotations; do not add `from __future__ import annotations`.
- CI rejects `# type: ignore`, `# ty: ignore`, and `# pyrefly: ignore`; fix typing/import-boundary problems instead of suppressing them.
- Follow Ruff formatting and import ordering, and keep Pyrefly strict-mode output warning-free.
- Add focused tests for behavior changes. Preserve the public Claude Code and Codex workflows and protocol error contracts.
- PRs changing `assets/`, `scripts/`, `src/`, `pyproject.toml`, or `uv.lock` need a title prefixed with `patch: `, `minor: `, or `major: `. Do not edit version numbers; publishing calculates them after merge.
- Do not open Docker integration PRs. Standalone documentation PRs are reserved for the repository owner; documentation accompanying production changes is welcome.
