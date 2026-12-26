"""Process-local AtomCode configuration for FCC model routing."""

import tomllib
from pathlib import Path

import tomlkit

from free_claude_code.application.model_catalog import (
    CatalogModel,
    context_window_for_client,
)
from free_claude_code.config.server_urls import proxy_v1_url
from free_claude_code.core.json_types import JsonObject, is_wire_mapping
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.harnesses.model_policy import reasoning_levels

ATOMCODE_API_KEY_ENV = "FCC_ATOMCODE_API_KEY"
ATOMCODE_ACCOUNT_ID = "free-claude-code"
# Settings that select a model or hold a provider credential. FCC replaces them;
# every other user setting (permissions, telemetry, network, UI) is kept.
_ROUTING_KEYS = (
    "default_model",
    "default_provider",
    "evaluator_provider",
    "models",
    "modes",
    "provider_accounts",
    "providers",
    "vision_preprocessor_provider",
    "voice",
)


def build_atomcode_config(
    native_path: Path,
    models: tuple[CatalogModel, ...],
    *,
    default_model_id: str,
    proxy_root_url: str,
) -> str:
    """Overlay a non-empty FCC catalog on the user's own AtomCode settings."""

    if len(models) == 0:
        raise ValueError("AtomCode requires at least one routable FCC model")
    config = _read_native_config(native_path)
    for key in _ROUTING_KEYS:
        _ = config.pop(key, None)
    return tomlkit.dumps(
        {
            **config,
            "default_model": f"{ATOMCODE_ACCOUNT_ID}/{default_model_id}",
            "provider_accounts": {
                ATOMCODE_ACCOUNT_ID: {
                    "provider": "openai-compatible",
                    "display_name": "Free Claude Code",
                    "base_url": proxy_v1_url(proxy_root_url),
                    "api_key": f"${{{ATOMCODE_API_KEY_ENV}}}",
                    "disable_api_key_fallback": True,
                }
            },
            "models": {
                f"{ATOMCODE_ACCOUNT_ID}/{model.wire_slug}": _model_config(model)
                for model in models
            },
        }
    )


def _read_native_config(path: Path) -> dict[str, object]:
    """Load the file that AtomCode's --config option replaces."""

    try:
        config: dict[str, object] = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError:
        raise ValueError(f"Invalid TOML in {path}") from None
    # AtomCode resolves this path against the directory of the file it loads.
    if isinstance(prompt := config.get("init_prompt_file"), str):
        config["init_prompt_file"] = str(path.parent.absolute() / prompt)
    # Without its own model, inline completion follows the default model.
    if is_wire_mapping(cue := config.get("cue")):
        config["cue"] = {key: cue[key] for key in cue if key != "model"}
    return config


def _model_config(model: CatalogModel) -> JsonObject:
    config: JsonObject = {
        "account": ATOMCODE_ACCOUNT_ID,
        "model": model.wire_slug,
        "display_name": model.display_name,
        "context_window": context_window_for_client(model),
    }
    if model.max_output_tokens is not None:
        config["max_tokens"] = model.max_output_tokens
    if model.input_modalities is not None:
        config["supports_vision"] = ModelInputModality.IMAGE in model.input_modalities
    levels = [level for level in reasoning_levels(model) if level != "none"]
    if len(levels) > 0:
        config["reasoning_effort_levels"] = levels
        # Return earlier thinking to FCC, which owns each provider's replay rules.
        config["reasoning_history"] = "preserve"
    return config
