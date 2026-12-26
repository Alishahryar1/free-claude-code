# Python dependency upgrade

Project: `free-claude-code`
Environment: `.venv`

The snapshots are complete package lists, not only direct dependencies:
- `requirements.venv-snapshot.txt` is the exact pre-upgrade environment.
- `requirements.venv-upgraded.txt` is the current upgraded environment.

## Version changes

| Package | Before | Current |
| --- | --- | --- |
| `agent-detector` | `<not installed>` | `2.0.0` |
| `aiohappyeyeballs` | `2.6.1` | `2.7.1` |
| `annotated-doc` | `0.0.4` | `0.0.7` |
| `annotated-types` | `0.7.0` | `0.8.0` |
| `attrs` | `25.4.0` | `26.1.0` |
| `certifi` | `2026.1.4` | `2026.11.20` |
| `cffi` | `2.0.0` | `2.1.1` |
| `charset-normalizer` | `3.4.4` | `3.5.3` |
| `click` | `8.5.0` | `8.5.1` |
| `coverage` | `7.13.4` | `7.18.0` |
| `detect-installer` | `<not installed>` | `0.2.1` |
| `dnspython` | `2.8.0` | `2.9.2` |
| `email-validator` | `2.3.0` | `2.4.0` |
| `fastapi-cli` | `0.0.32` | `0.0.34` |
| `fastapi-cloud-cli` | `0.12.0` | `0.29.1` |
| `fastar` | `0.11.0` | `0.12.0` |
| `github-copilot-sdk` | `1.0.34` | `1.0.35` |
| `google-auth` | `2.56.3` | `2.63.5` |
| `google-genai` | `3.3.0` | `3.9.0` |
| `greenlet` | `3.5.5` | `3.5.6` |
| `grpcio` | `1.85.1` | `1.86.0` |
| `grpcio-tools` | `1.85.1` | `1.86.0` |
| `httpcore2` | `2.12.0` | `2.18.1` |
| `httptools` | `0.8.0` | `0.9.0` |
| `httpx2` | `2.12.0` | `2.18.1` |
| `idna` | `3.19` | `3.22` |
| `iniconfig` | `2.3.0` | `2.3.1` |
| `jiter` | `0.16.0` | `0.19.0` |
| `markupsafe` | `3.0.3` | `3.0.4` |
| `multidict` | `6.7.1` | `7.2.1` |
| `nvidia-riva-client` | `2.28.0` | `2.29.0` |
| `openai` | `3.51.0` | `3.66.0` |
| `packaging` | `26.3` | `26.4` |
| `playwright` | `1.62.0` | `1.66.0` |
| `pluggy` | `1.6.0` | `1.7.0` |
| `propcache` | `0.4.1` | `0.5.4` |
| `protobuf` | `7.36.2` | `7.37.0` |
| `pyasn1` | `0.6.4` | `0.6.5` |
| `pycparser` | `3.0` | `3.12` |
| `pydantic` | `2.14.3` | `2.14.4` |
| `pydantic-core` | `2.50.4` | `2.50.5` |
| `pydantic-extra-types` | `2.11.0` | `2.11.1` |
| `pydantic-settings` | `2.14.2` | `2.16.4` |
| `pyee` | `13.0.1` | `<not installed>` |
| `pygments` | `2.19.2` | `2.21.0` |
| `python-dateutil` | `2.9.0.post0` | `4.0.0` |
| `python-multipart` | `0.0.22` | `0.0.34` |
| `python-slugify` | `8.0.4` | `9.2.1` |
| `pyyaml` | `6.0.3` | `6.0.4` |
| `regex` | `2026.1.15` | `2026.12.10` |
| `rich` | `14.3.2` | `15.0.0` |
| `rich-toolkit` | `0.19.4` | `0.20.6` |
| `rignore` | `0.7.6` | `0.8.1` |
| `rpds-py` | `2026.5.1` | `2026.9.1` |
| `ruff` | `0.17.5` | `0.17.7` |
| `sentry-sdk` | `2.52.0` | `3.1.0` |
| `setuptools` | `78.1.1` | `<not installed>` |
| `six` | `1.17.0` | `<not installed>` |
| `sqlalchemy` | `2.1.8` | `2.1.10` |
| `tomlkit` | `0.15.2` | `0.15.3` |
| `truststore` | `0.10.4` | `0.10.5` |
| `typer` | `0.23.1` | `0.29.3` |
| `types-pyyaml` | `6.0.12.20261113` | `6.0.12.20261206` |
| `typing-inspection` | `0.4.4` | `0.4.5` |
| `tzdata` | `<not installed>` | `2026.6` |
| `urllib3` | `2.6.3` | `2.8.0` |
| `uvicorn` | `0.54.0` | `0.56.0` |
| `uvloop` | `0.22.1` | `0.24.0` |
| `watchfiles` | `1.1.1` | `1.3.0` |

## Compatibility rollback

The attempted `fastapi==0.167.0` / `starlette==1.10.0` pair caused 109 failures in
`tests/api/test_gemini_sdk_recovery.py` (`Cannot use an async handler in a sync
Client`). Restoring `fastapi==0.141.1` / `starlette==0.52.1` made all 110 cases in
that test file pass. These compatible versions are pinned in `pyproject.toml` and
`uv.lock`.

## Validation

The full suite completed with 11,756 passed, 19 skipped, and 27 failures. The same
27 failures appeared before the FastAPI/Starlette upgrade: 24 fallback tests hit a
local `fast_backoff()` keyword mismatch, one provider test has an admission-call
expectation mismatch, one CI-script test cannot find `sed`, and one doctor test
expects an unclassified setting. The failures are not caused by the upgraded
package versions.

## Rollback

The `uv pip sync` commands install only the selected snapshot and remove packages absent from it.

From this project directory, restore the original package set with:

```sh
uv pip sync --python .venv/bin/python -r requirements.venv-snapshot.txt
uv pip check --python .venv/bin/python
```

To reapply the upgraded package set:

```sh
uv pip sync --python .venv/bin/python -r requirements.venv-upgraded.txt
uv pip check --python .venv/bin/python
```

For `free-claude-code`, the pre-upgrade lockfile is also preserved as `uv.lock.venv-snapshot`; the active `uv.lock` was refreshed for the upgraded dependency resolution. Other project manifests were left unchanged.
