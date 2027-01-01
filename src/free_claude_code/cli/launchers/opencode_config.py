"""Process-local OpenCode v2 configuration for FCC model routing."""

from dataclasses import dataclass

from free_claude_code.application.model_catalog import (
    CatalogModel,
    context_window_for_client,
    max_output_tokens_for_client,
)
from free_claude_code.config.server_urls import proxy_v1_url
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.model_capabilities import ModelInputModality

OPENCODE_API_KEY_ENV = "FCC_OPENCODE_API_KEY"
OPENCODE_PROVIDER_ID = "free-claude-code"


@dataclass(frozen=True, slots=True)
class OpenCodeConfig:
    """Secret-free file and overlay configuration for one OpenCode process."""

    file: JsonObject
    overlay: JsonObject


def build_opencode_config(
    models: tuple[CatalogModel, ...], *, default_model_id: str, proxy_root_url: str
) -> OpenCodeConfig:
    """Translate a non-empty FCC model snapshot into OpenCode v2 config."""

    if len(models) == 0:
        raise ValueError("OpenCode requires at least one routable FCC model")

    model_config: JsonObject = {
        model.wire_slug: _model_config(model) for model in models
    }
    provider_config: JsonObject = {
        "name": "Free Claude Code",
        "package": "@opencode/ai/providers/openai/responses",
        "settings": {
            "baseURL": proxy_v1_url(proxy_root_url),
            "apiKey": f"{{env:{OPENCODE_API_KEY_ENV}}}",
            "headerTimeout": False,
            "chunkTimeout": False,
            "timeout": False,
        },
    }
    default_model = f"{OPENCODE_PROVIDER_ID}/{default_model_id}"
    # Leave compaction alone: OpenCode resolves its buffer per model (percentage
    # or tokens), and an overlay here would override the user's own setting.

    return OpenCodeConfig(
        file={
            "providers": {
                OPENCODE_PROVIDER_ID: {
                    **provider_config,
                    "models": model_config,
                }
            }
        },
        overlay={
            "providers": {OPENCODE_PROVIDER_ID: provider_config},
            "experimental": {
                "policies": [
                    {"action": "provider.use", "resource": "*", "effect": "deny"},
                    {
                        "action": "provider.use",
                        "resource": OPENCODE_PROVIDER_ID,
                        "effect": "allow",
                    },
                ]
            },
            "model": default_model,
            "agents": {"title": {"model": default_model}},
        },
    )


def _model_config(model: CatalogModel) -> JsonObject:
    config: JsonObject = {"name": model.display_name}
    if model.input_modalities is not None:
        config["capabilities"] = {
            "tools": True,
            "input": [
                modality.value
                for modality in ModelInputModality
                if modality in model.input_modalities
            ],
            "output": ["text"],
        }
    limits: JsonObject = {}
    limits["context"] = context_window_for_client(model)
    output = max_output_tokens_for_client(model)
    if output is not None:
        limits["output"] = output
    elif model.context_window_tokens is not None:
        # An omitted output limit inherits 32K in OpenCode, which can consume
        # the entire known window. This fallback is an OpenCode runtime budget.
        if (
            model.context_window_overridden
            and model.provider_context_window_tokens is None
        ):
            # Keep the inherited 32K budget when an override supplies a window
            # the provider did not report, while still fitting small overrides.
            limits["output"] = max(1, min(32768, model.context_window_tokens // 4))
        else:
            limits["output"] = max(1, min(4096, model.context_window_tokens // 4))
    if len(limits) > 0:
        config["limit"] = limits
    return config
