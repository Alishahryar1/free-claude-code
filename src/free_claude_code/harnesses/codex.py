"""Shared Codex provider configuration and native launch preparation."""

import json
from collections.abc import Mapping, Sequence
from typing import cast

from free_claude_code.application.model_catalog import (
    CatalogModel,
    catalog_wire_slug_for_ref,
)
from free_claude_code.config.server_urls import proxy_v1_url
from free_claude_code.core.json_types import JsonObject
from free_claude_code.harnesses.environment import client_environment

from .codex_model_catalog import build_codex_model_catalog
from .launch import PreparedLaunch
from .resources import LaunchResources

PRINT_PROXY_AUTH_TOKEN_FLAG = "--print-proxy-auth-token"
CODEX_INSTALL_HINT = "Install Codex with: npm install -g @openai/codex"
_STRIPPED_CODEX_ENV_KEYS = frozenset(
    {
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_ORG_ID",
        "OPENAI_ORGANIZATION",
        "CODEX_API_KEY",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "CODEX_PERMISSION_PROFILE",
        "CODEX_SHELL",
        "CODEX_THREAD_ID",
    }
)


def codex_config_values(
    *, api_url: str, model: str | None = None, launch_id: str | None = None
) -> JsonObject:
    """Shared configuration for the FCC Responses provider."""

    values: JsonObject = {
        "model_provider": "fcc",
        "model_providers.fcc.name": "Free Claude Code",
        "model_providers.fcc.base_url": proxy_v1_url(api_url),
        "model_providers.fcc.auth.command": "fcc-codex",
        "model_providers.fcc.auth.args": [PRINT_PROXY_AUTH_TOKEN_FLAG],
        "model_providers.fcc.wire_api": "responses",
        # Wait about 25 days for FCC recovery; zero would time out immediately.
        "model_providers.fcc.stream_idle_timeout_ms": 2_147_483_647,
    }
    if model not in (None, ""):
        values["model"] = model
    if launch_id not in (None, ""):
        values["model_providers.fcc.http_headers"] = {"x-fcc-launch-id": launch_id}
    return values


def codex_config_args(
    *, api_url: str, model: str | None = None, launch_id: str | None = None
) -> list[str]:
    """Build native TOML overrides for the FCC Responses provider."""
    values = codex_config_values(api_url=api_url, model=model, launch_id=launch_id)
    return [
        arg
        for key, value in values.items()
        for arg in ("-c", f"{key}={_toml_value(value)}")
    ]


def _toml_value(value: object) -> str:
    if isinstance(value, dict):
        entries = []
        for key, item in cast(dict[str, object], value).items():
            if not isinstance(key, str) or not isinstance(item, str):
                raise TypeError(
                    "Codex inline TOML tables require string keys and values"
                )
            entries.append(f"{json.dumps(key)} = {json.dumps(item)}")
        return "{ " + ", ".join(entries) + " }"
    return json.dumps(value)


def prepare_codex_launch(
    *,
    binary_path: str,
    proxy_root_url: str,
    model: str,
    models: Sequence[CatalogModel],
    base_env: Mapping[str, str],
    args: Sequence[str],
    files: LaunchResources,
    launch_id: str | None = None,
) -> PreparedLaunch:
    catalog_path = files.write_json(
        "model-catalog.json", build_codex_model_catalog(models)
    )
    configuration = codex_config_args(
        api_url=proxy_root_url,
        model=catalog_wire_slug_for_ref(models, model),
        launch_id=launch_id,
    )
    return PreparedLaunch(
        [
            binary_path,
            *configuration,
            "-c",
            f"model_catalog_json={json.dumps(str(catalog_path))}",
            *args,
        ],
        client_environment(
            base_env,
            proxy_root_url=proxy_root_url,
            remove_keys=tuple(_STRIPPED_CODEX_ENV_KEYS),
            remove_prefixes=("OPENAI_",),
        ),
    )
