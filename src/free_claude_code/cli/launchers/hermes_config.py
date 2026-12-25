"""Process-local Hermes configuration for FCC model routing."""

from dataclasses import dataclass, field

from free_claude_code.application.model_catalog import (
    CatalogModel,
    context_window_for_client,
)
from free_claude_code.config.server_urls import proxy_v1_url
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.model_capabilities import ModelInputModality

HERMES_PROVIDER_PREFIX = "fcc-"
HERMES_KEY_ENV_PREFIX = "FCC_HERMES_"

# A TUI-started gateway exits only after this many idle seconds; the 600s default leaves it running
# with this launch's provider after the TUI closes, so the next launch attaches and cannot resolve
# its new provider. Hermes polls idle state every 0.5s, so half a second is the shortest useful
# window. In-flight work still keeps the gateway alive before the idle check passes.
_GATEWAY_IDLE_EXIT_SECONDS = 0.5

_AUXILIARY_TASKS = (
    "vision",
    "web_extract",
    "compression",
    "skills_hub",
    "approval",
    "mcp",
    "title_generation",
    "memory_query_rewrite",
    "tts_audio_tags",
    "triage_specifier",
    "kanban_decomposer",
    "profile_describer",
    "goal_judge",
    "curator",
    "monitor",
    "background_review",
    "moa_reference",
    "moa_aggregator",
)


@dataclass(frozen=True, slots=True)
class HermesManagedConfig:
    """Secret-free managed overlay for one attached Hermes process."""

    config: JsonObject = field(repr=False)
    provider_ref: str
    key_env: str
    default_model: str


def build_hermes_managed_config(
    models: tuple[CatalogModel, ...],
    *,
    default_model_id: str,
    proxy_root_url: str,
    nonce: str,
) -> HermesManagedConfig:
    """Translate an FCC catalog into one invocation-specific Hermes overlay."""

    if len(models) == 0:
        raise ValueError("Hermes requires at least one routable FCC model")
    if nonce == "" or not nonce.isalnum():
        raise ValueError("Hermes configuration nonce must be alphanumeric")

    wire_slugs = tuple(model.wire_slug for model in models)

    provider_key = f"{HERMES_PROVIDER_PREFIX}{nonce.lower()}"
    provider_ref = f"custom:{provider_key}"
    key_env = f"{HERMES_KEY_ENV_PREFIX}{nonce.upper()}"
    auxiliary: JsonObject = {
        task: _auxiliary_task_config(task, provider_ref=provider_ref)
        for task in _AUXILIARY_TASKS
    }
    model_overrides = {
        model.wire_slug: override
        for model in models
        if (len(override := _model_override(model)) > 0)
    }
    config: JsonObject = {
        "providers": {
            provider_key: {
                "name": "Free Claude Code",
                "api": proxy_v1_url(proxy_root_url),
                "key_env": key_env,
                "extra_headers": {
                    "Authorization": f"Bearer ${{{key_env}}}",
                },
                "transport": "codex_responses",
                "default_model": default_model_id,
                "models": {wire_slug: {} for wire_slug in wire_slugs},
                "discover_models": False,
            }
        },
        "model": {
            "provider": provider_ref,
            "default": default_model_id,
            "base_url": "",
            "api_key": "",
            "api_mode": "codex_responses",
            "default_headers": {"x-fcc-launch-id": nonce},
        },
        "fallback_providers": [],
        "fallback_model": [],
        "gateway": {"unmanaged_idle_exit_seconds": _GATEWAY_IDLE_EXIT_SECONDS},
        "auxiliary": auxiliary,
    }
    if len(model_overrides) > 0:
        config["model_overrides"] = {"custom": model_overrides}
    return HermesManagedConfig(
        config=config,
        provider_ref=provider_ref,
        key_env=key_env,
        default_model=default_model_id,
    )


def _auxiliary_task_config(task: str, *, provider_ref: str) -> JsonObject:
    config: JsonObject = {
        "provider": provider_ref,
        "model": "",
        "base_url": "",
        "api_key": "",
        "extra_body": {},
        "fallback_chain": [],
    }
    if task == "title_generation":
        config["prefer_fast_model"] = False
    return config


def _model_override(model: CatalogModel) -> JsonObject:
    override: JsonObject = {}
    if model.supports_reasoning is not None:
        override["supports_reasoning"] = model.supports_reasoning
    if model.input_modalities is not None:
        override["supports_vision"] = ModelInputModality.IMAGE in model.input_modalities
    override["context_window"] = context_window_for_client(model)
    if model.max_output_tokens is not None:
        override["max_output_tokens"] = model.max_output_tokens
    return override
