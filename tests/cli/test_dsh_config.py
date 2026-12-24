"""Contracts for the process-local DeepSeek Harness configuration."""

import json
from pathlib import Path

import pytest

from free_claude_code.application.model_catalog import CatalogModel
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.harnesses.dsh_config import build_dsh_launch_config
from tests.wire_payload import object_payload


def _models() -> tuple[CatalogModel, ...]:
    return (
        CatalogModel(
            wire_slug="nvidia_nim/vendor/model",
            provider_model_ref="nvidia_nim/vendor/model",
            display_name="Nested model",
            supports_reasoning=True,
            input_modalities=frozenset(
                {ModelInputModality.TEXT, ModelInputModality.IMAGE}
            ),
            context_window_tokens=131072,
            max_output_tokens=8192,
        ),
        CatalogModel(
            wire_slug="claude-3-freecc-no-thinking/open_router/plain-model",
            provider_model_ref="open_router/plain-model",
            display_name="No-thinking model",
            supports_reasoning=False,
            input_modalities=frozenset({ModelInputModality.TEXT}),
            max_output_tokens=4096,
        ),
        CatalogModel(
            wire_slug="future_provider/unknown-model",
            provider_model_ref="future_provider/unknown-model",
            display_name="Unknown model",
            supports_reasoning=None,
        ),
    )


def _row_by_id(patch: tuple[JsonObject, ...], row_id: str) -> JsonObject:
    return next(row for row in patch if row["id"] == row_id)


def test_dsh_config_pins_responses_models_retries_and_private_state(
    tmp_path: Path,
) -> None:
    credentials_path = tmp_path / ".credentials.yaml"
    launch = build_dsh_launch_config(
        _models(),
        default_model_id="nvidia_nim/vendor/model",
        proxy_root_url="http://127.0.0.1:9191/",
        credentials_path=credentials_path,
    )

    assert all(row["id"] != "settings" for row in launch)
    credentials = _row_by_id(launch, "credentials")
    assert credentials == {
        "id": "credentials",
        "name": "@deepseek-ai/dsh-credentials-local",
        "config": {"path": str(credentials_path), "watch": False},
    }

    llm = _row_by_id(launch, "llm-pi-ai")
    providers = object_payload(object_payload(llm["config"])["providers"])
    provider = object_payload(providers["free-claude-code"])
    assert provider == {
        "displayName": "Free Claude Code",
        "apiKeyEnv": "FCC_DSH_API_KEY",
        "api": "openai-responses",
        "baseURL": "http://127.0.0.1:9191/v1",
        "models": [
            {
                "id": "nvidia_nim/vendor/model",
                "name": "Nested model",
                "reasoningEfforts": {
                    "off": "none",
                    "minimal": "minimal",
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                    "xhigh": "xhigh",
                    "max": "max",
                },
                "input": ["text", "image"],
                "contextWindow": 131072,
                "maxTokens": 8192,
            },
            {
                "id": "claude-3-freecc-no-thinking/open_router/plain-model",
                "name": "No-thinking model",
                "reasoningEfforts": False,
                "contextWindow": 200000,
                "input": ["text"],
                "maxTokens": 4096,
            },
            {
                "id": "future_provider/unknown-model",
                "name": "Unknown model",
                "contextWindow": 200000,
                "reasoningEfforts": {
                    "off": "none",
                    "minimal": "minimal",
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                    "xhigh": "xhigh",
                    "max": "max",
                },
            },
        ],
        "defaultInput": ["text"],
        "retryPolicy": {"mode": "normal", "maxRetries": 0},
        "streamIdleTimeoutMs": 2_147_483_647,
    }
    assert _row_by_id(launch, "agent-default-model") == {
        "id": "agent-default-model",
        "name": "@deepseek-ai/dsh-agent-default-model",
        "config": {
            "provider": "free-claude-code",
            "model": "nvidia_nim/vendor/model",
        },
    }

    for row_id, package in (
        ("llm-deepseek", "@deepseek-ai/dsh-llm-deepseek-api-key"),
        ("llm-deepseek-account", "@deepseek-ai/dsh-llm-deepseek-account"),
        ("web-search-deepseek", "@deepseek-ai/dsh-web-search-deepseek"),
        ("tool-web", "@deepseek-ai/dsh-tool-web"),
    ):
        assert _row_by_id(launch, row_id) == {
            "id": row_id,
            "name": package,
            "disabled": True,
        }

    serialized = json.dumps(launch)
    assert "proxy-token" not in serialized
    for unsupported in ("compat", "headers", "telemetry"):
        assert unsupported not in serialized


def test_dsh_config_rejects_empty_catalog() -> None:
    with pytest.raises(ValueError, match="at least one"):
        _ = build_dsh_launch_config(
            (),
            default_model_id="nvidia_nim/vendor/model",
            proxy_root_url="http://127.0.0.1:9191",
            credentials_path=Path("credentials.yaml"),
        )


def test_dsh_config_tags_requests_with_its_terminal_launch_id(
    tmp_path: Path,
) -> None:
    launch = build_dsh_launch_config(
        _models(),
        default_model_id="nvidia_nim/vendor/model",
        proxy_root_url="http://127.0.0.1:9191",
        credentials_path=tmp_path / "credentials.yaml",
        launch_id="launch-42",
    )
    llm = _row_by_id(launch, "llm-pi-ai")
    providers = object_payload(object_payload(llm["config"])["providers"])
    provider = object_payload(providers["free-claude-code"])

    assert object_payload(provider["headers"]) == {"x-fcc-launch-id": "launch-42"}
