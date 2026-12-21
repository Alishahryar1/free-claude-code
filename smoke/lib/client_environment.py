"""Isolated homes, credentials, and provider settings for client smoke tests."""

import json
import os
import uuid
from pathlib import Path

from free_claude_code.config.env_migrations import atomic_write_managed_config
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG


def seed_client_auth(home: Path, auth_token: str) -> None:
    _ = atomic_write_managed_config(
        {"ANTHROPIC_AUTH_TOKEN": auth_token}, path=home / ".fcc" / ".env"
    )


def provider_credential_env_keys() -> set[str]:
    return {
        descriptor.credential_env
        for descriptor in PROVIDER_CATALOG.values()
        if descriptor.credential_env is not None
    }


def local_provider_overrides(full_model: str, provider_base_url: str) -> dict[str, str]:
    return {
        "MODEL": full_model,
        "MODEL_FABLE": full_model,
        "MODEL_OPUS": full_model,
        "MODEL_SONNET": full_model,
        "MODEL_HAIKU": full_model,
        "LM_STUDIO_BASE_URL": provider_base_url,
        "MESSAGING_PLATFORM": "none",
    }


def isolated_dsh_env(
    *,
    tmp_path: Path,
    server_port: int,
    auth_token: str,
    credential_env_keys: set[str],
) -> dict[str, str]:
    isolated_home = tmp_path / "home"
    dsh_home = tmp_path / "dsh-home"
    isolated_home.mkdir(exist_ok=True)
    seed_client_auth(isolated_home, auth_token)
    dsh_home.mkdir(exist_ok=True)
    # DSH otherwise resolves the OS Documents folder even with an isolated HOME.
    storage = dsh_home / "storages"
    storage.mkdir(exist_ok=True)
    workspace_id = str(uuid.uuid4())
    _ = (storage / "workspace.json").write_text(
        json.dumps(
            {
                "unit": {"name": "workspace", "version": 2},
                "global": {
                    "initialized": True,
                    "workspaceIds": [workspace_id],
                    "archivedSessionIds": [],
                    "pinnedSessionIds": [],
                    "defaultWorkspaceId": workspace_id,
                },
                "tables": {
                    "workspaces": {
                        workspace_id: {
                            "path": str(tmp_path),
                            "title": "Smoke workspace",
                            "sessionIds": [],
                            "createdAt": "2026-01-01T00:00:00.000Z",
                            "updatedAt": "2026-01-01T00:00:00.000Z",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    for key in credential_env_keys:
        _ = env.pop(key, None)
    for key in tuple(env):
        if key.startswith("FCC_DSH_"):
            del env[key]
    env.update(
        {
            "HOST": "127.0.0.1",
            "PORT": str(server_port),
            "FCC_OPEN_BROWSER": "0",
            "ANTHROPIC_AUTH_TOKEN": auth_token,
            "HOME": str(isolated_home),
            "USERPROFILE": str(isolated_home),
            "DSH_HOME": str(dsh_home),
        }
    )
    return env
