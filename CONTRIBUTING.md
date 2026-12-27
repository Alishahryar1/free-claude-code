# Contributing

Thanks for helping improve Free Claude Code. Keep changes focused, test the behavior you change, and preserve the public Claude Code and Codex workflows.

## Before Opening A Pull Request

- Standalone documentation PRs are reserved for the repository owner.
- Include relevant README and other documentation updates with production code changes. These accompanying updates do not require a separate issue.
- Do not open Docker integration pull requests.
- For bugs, include every model mapping, the active model when the failure occurred, the complete error, and reproducible steps.
- Add focused tests for behavior changes and relevant edge cases.

## Pull Request Titles

Changes to `assets/`, `scripts/`, `src/`, `pyproject.toml`, or `uv.lock` require a title starting with `patch: `, `minor: `, or `major: ` followed by a description. Use exactly one space after the colon.

PRs without changes to those paths must not use a release prefix. Do not edit version numbers. Publishing calculates the version after merge, creates its Git tag, and publishes to PyPI and GitHub Releases.

## Development Setup

Install [uv](https://docs.astral.sh/uv/), then run directly from the checkout. uv automatically installs the Python version required by the project.

```bash
git clone https://github.com/Alishahryar1/free-claude-code.git
cd free-claude-code
uv run fcc-server
```

Use `uv run` for Python commands. Do not run the project with a global Python interpreter.

## Quality Checks

Install the pre-commit hook once per clone:

```bash
uv run prek install
```

Each commit then checks for suppressions and legacy annotations, runs `ruff check --fix` and `ruff format`, and finishes with `pyrefly check`. If Ruff changes a file, stage it and commit again. To check every file without committing, run `uv run prek run --all-files`.

Run the tests before opening a pull request:

```bash
uv run pytest
uv run playwright install chromium
uv run pytest e2e
```

For changes to the macOS app, also build and test it on a Mac with a desktop session:

```bash
uv run --locked python scripts/build_macos_launcher.py
uv run --locked pytest --confcutdir=smoke/desktop -n 0 -s -v smoke/desktop
```

Pyrefly uses the `all` preset. New warnings and errors fail CI. Existing findings are recorded in `pyrefly_baseline.json`. When you fix one, run `uv run pyrefly check --prune-baseline` and commit the smaller baseline with your fix. CI rejects stale entries and checks baseline changes against the base branch.

GitHub CI runs Ruff in check-only mode and also bans `# type: ignore`, `# ty: ignore`, `# pyrefly: ignore`, and legacy annotation workarounds. Fix underlying typing and import-boundary problems instead of suppressing them.

## Project Standards

- Target Python 3.14 and rely on native lazy annotations; do not add `from __future__ import annotations`.
- Python 3.14 supports multiple exception types without parentheses, such as `except TypeError, ValueError:`.
- Keep shared Anthropic protocol behavior under `src/free_claude_code/core/anthropic/` rather than importing utilities from another provider.
- Keep provider-specific configuration in the provider that owns it.
- Remove dead compatibility code when completing migrations unless preserving a published interface is explicitly required.
