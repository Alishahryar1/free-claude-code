# MODIFICATIONS

This file documents how this fork (`hsxtheemperor/free-claude-code`, `origin`)
diverges from the upstream repository it was forked from
(`Alishahryar1/free-claude-code`, `upstream`).

Generated 2026-12-28 from `git diff origin/main..upstream/main` and
`git log` comparisons in both directions.

## Commit-history divergence

### Commits present on `origin/main` that `upstream/main` lacks (11)

These are fork-local commits not yet merged upstream:

| Commit | Subject |
|--------|---------|
| f777e0c1 | fix: address follow-up PR review findings |
| 10836ad9 | fix: resolve PR 2846 review blockers |
| 5bc23ecb | patch: harden fork installer |
| f7087b10 | Fix merged scheduler tests and diagnostics |
| 35574873 | feat: improve NIM session fairness and retry handling |
| a9d60373 | Release |
| 5255f21d | fix: stabilize auto-prompting stream lifecycle |
| 7ab2b8f6 | Release |
| 39219ba7 | Release |
| 3bfe32a7 | Point installer at hsxtheemperor/free-claude-code fork; drop release… |
| 4ae2cd76 | Added AI Mods for Better Performance and Revamped UI |
| e2bc0e3b | Added AI Mods for Better Performance and Error Handling |

### Commits present on `upstream/main` that `origin/main` lacks (3)

These are upstream commits not yet pulled into this fork:

| Commit | Subject |
|--------|---------|
| af6c3701 | Accept bug reports with terminal text around fcc-doctor output (#2864) |
| f83cd4ab | patch: Stop overriding OpenCode compaction settings (#2790) |
| 6d2bfeb5 | patch: Accept Chat usage trailers that omit finish_reason (#2781) |

## Files present in the fork but absent from upstream (34)

These files exist on `origin/main` but were deleted relative to `upstream/main`
(i.e. they are fork-local additions):

**Documentation / root**
- `BluebirSecurity/` (directory)
- `CLAUDE.md`
- `CLAUDE_IMPLEMENTATION_COMPLETE.md`
- `CLAUDE_SUMMARY.md`
- `CLAUDE_VERIFICATION.md`
- `DEPENDENCY_UPGRADES.md`
- `IMPLEMENTATION_COMPLETE`
- `YOO.png`
- `fcc_timing.py`
- `requirements.venv-snapshot.txt`
- `requirements.venv-upgraded.txt`
- `uv.lock.venv-snapshot`

**Source (`src/free_claude_code/`)**
- `api/admin_static/appearance.css`
- `api/admin_static/appearance.js`
- `api/admin_static/editor_history.js`
- `api/admin_static/environment.css`
- `api/admin_static/environment.js`
- `application/auto_prompting.py`
- `application/editor_environment.py`
- `application/plan_supervisor.py`
- `config/editor_profiles.py`
- `providers/connection_telemetry.py`
- `runtime/claude_code_harness.py`
- `runtime/sqlite_migrations/v0006_code_harnesses.py`
- `runtime/sqlite_migrations/v0007_merge_reconcile.py`

**Tests**
- `tests/api/test_environment_routes.py`
- `tests/api/test_model_tier_routing.py`
- `tests/application/test_auto_prompting.py`
- `tests/config/test_editor_profiles.py`
- `tests/providers/test_connection_telemetry.py`
- `tests/providers/test_session_fair_admission.py`
- `tests/runtime/test_claude_code_harness.py`
- `tests/runtime/test_editor_environment.py`
- `tests/test_fcc_timing.py`

## Files with modified content (108)

These files exist on both branches but differ in content, grouped by area:

**Core package (`src/free_claude_code/`) — 51 files**
- `api/` — 12 files
- `application/` — 3 files
- `cli/` — 7 files
- `config/` — 3 files
- `core/` — 2 files
- `providers/` — 11 files
- `runtime/` — 3 files

**Tests (`tests/`) — various**
- `api/` (test_environment_routes, test_model_tier_routing, …)
- `application/` (test_auto_prompting, test_execution, test_model_candidate_execution, test_routing)
- `cli/` (conftest, test_autostart_logging, test_doctor, test_launcher_checks, test_managed_claude, test_opencode_launcher, test_progressive_launch)
- `config/` (test_anthropic_configuration, test_config, test_editor_profiles, test_provider_settings)
- `core/` (test_chat_accounting_trailers, test_lazy_debug_logging)
- `providers/` (test_admission_reconfiguration, test_attempt_loop, test_connection_telemetry, test_nvidia_nim, test_nvidia_nim_degraded_retry, test_opencode, test_provider_admission, test_provider_runtime, test_provider_transport_logging, test_recovery_failure_transitions, test_recovery_policy, test_session_fair_admission, test_streaming_errors)
- `runtime/` (test_claude_code_harness, test_code_sessions_sqlite, test_editor_environment, test_shared_provider_admission, test_sqlite_database)
- `test_fcc_timing.py`

**Other**
- `README.md`
- `pyproject.toml`
- `uv.lock` (+2027 lines changed)
- `.gitignore`
- `.github/`
- `contracts/`
- `scripts/` (4 files)
- `smoke/` (4 files)
- `e2e/` (2 files)

## Notable dependency changes

- `pyproject.toml`: `pyyaml>=6.0.3` added to main dependencies; `textual>=1.0.0` added
- `uv.lock`: large regeneration (~2027 lines changed)

## How this file was produced

```bash
git fetch upstream
git diff --name-status origin/main..upstream/main
git log --oneline upstream/main..origin/main
git log --oneline origin/main..upstream/main
```

Run the same commands to regenerate after new upstream or fork changes land.
