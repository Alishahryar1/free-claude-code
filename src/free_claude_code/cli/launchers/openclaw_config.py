"""Process-local OpenClaw configuration for FCC model routing."""

from dataclasses import dataclass

from free_claude_code.application.model_catalog import (
    CatalogModel,
    context_window_for_client,
)
from free_claude_code.config.server_urls import proxy_v1_url
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.model_capabilities import ModelInputModality

OPENCLAW_API_KEY_ENV = "FCC_OPENCLAW_API_KEY"
OPENCLAW_PROVIDER_ID = "free-claude-code"


@dataclass(frozen=True, slots=True)
class OpenClawConfig:
    """Secret-free file and overlay configuration for one OpenClaw process."""

    file: JsonObject
    overlay: JsonObject


def build_openclaw_config(
    models: tuple[CatalogModel, ...], *, default_model_id: str, proxy_root_url: str
) -> OpenClawConfig:
    """Translate a non-empty FCC model snapshot into OpenClaw config."""

    if len(models) == 0:
        raise ValueError("OpenClaw requires at least one routable FCC model")

    model_config: JsonObject = {
        model.wire_slug: _model_config(model) for model in models
    }
    provider_config: JsonObject = {
        "name": "Free Claude Code",
        "package": "@openclaw/ai/providers/openai/responses",
        "settings": {
            "baseURL": proxy_v1_url(proxy_root_url),
            "apiKey": f"{{env:{OPENCLAW_API_KEY_ENV}}}",
            "headerTimeout": False,
            "chunkTimeout": False,
            "timeout": False,
        },
    }
    default_model = f"{OPENCLAW_PROVIDER_ID}/{default_model_id}"

    return OpenClawConfig(
        file={
            "providers": {
                OPENCLAW_PROVIDER_ID: {
                    **provider_config,
                    "models": model_config,
                }
            }
        },
        overlay={
            "providers": {OPENCLAW_PROVIDER_ID: provider_config},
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
    if model.max_output_tokens is not None:
        limits["output"] = model.max_output_tokens
    elif model.context_window_tokens is not None:
        limits["output"] = max(1, min(4096, model.context_window_tokens // 4))
    if len(limits) > 0:
        config["limit"] = limits
    return config
