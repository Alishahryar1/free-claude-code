"""Pure, validated application settings schema."""

from collections.abc import Iterator, Mapping
from functools import cache
from types import MappingProxyType
from typing import Annotated, override

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    WrapSerializer,
    field_validator,
    model_validator,
)

from free_claude_code.core.text import text_or

from .api_keys import ApiKeyList
from .constants import (
    DEFAULT_AUTO_PROMPTER_MODEL,
    DEFAULT_AUTO_PROMPTER_PLAN_DISCOVERY_MODE,
    DEFAULT_AUTO_PROMPTER_PLAN_MAX_ITERATIONS,
    DEFAULT_AUTO_RESTARTER_MAX_CONSECUTIVE_5XX,
    DEFAULT_AUTO_RESTARTER_MODEL,
    DEFAULT_AUTO_RESTARTER_RESTART_SERVER,
    DEFAULT_MODEL,
    HTTP_CONNECT_TIMEOUT_DEFAULT,
    PROVIDER_MAX_ATTEMPTS_DEFAULT,
)
from .custom_providers import CustomProviderDefinition, decode_custom_providers
from .editor_profiles import encode_editor_model_profiles
from .model_refs import ModelFallback, ModelFallbacks
from .provider_catalog import (
    PROVIDER_CATALOG,
    SUPPORTED_PROVIDER_IDS,
    ProviderDescriptor,
)
from .reasoning import ReasoningPreference


def _empty_to_none(value: object) -> object:
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


NonEmptyString = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]
OptionalNonEmptyString = Annotated[
    NonEmptyString | None,
    BeforeValidator(_empty_to_none),
]


def _validate_model_ref(value: str) -> str:
    provider, separator, model = value.partition("/")
    if separator == "" or provider == "":
        raise ValueError(
            "Model must be prefixed with provider type. "
            f"Valid providers: {', '.join(SUPPORTED_PROVIDER_IDS)}. "
            "Format: provider_type/model/name"
        )
    if model == "":
        raise ValueError("Model reference must include a non-empty model suffix.")
    return value


class _ReadOnlyMapping[T](Mapping[str, T]):
    """Own a copy of validated entries and expose only the mapping interface."""

    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, T]) -> None:
        self._values = dict(values)

    @override
    def __getitem__(self, key: str) -> T:
        return self._values[key]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    @override
    def __len__(self) -> int:
        return len(self._values)


def _serialize_mapping(
    values: Mapping[str, object], handler: SerializerFunctionWrapHandler
) -> object:
    return handler(dict(values))


type _FrozenMapping[T] = Annotated[
    Mapping[str, T],
    AfterValidator(_ReadOnlyMapping),
    WrapSerializer(_serialize_mapping),
]


class ProviderSettings(BaseModel):
    """One built-in provider's configured values."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    api_keys: ApiKeyList = ()
    base_url: OptionalNonEmptyString = None
    proxy: OptionalNonEmptyString = None
    # Declared ProviderOption values by name: set values, else defaults.
    options: _FrozenMapping[NonEmptyString] = Field(
        default_factory=lambda: _ReadOnlyMapping[str]({})
    )


def provider_option_defaults(descriptor: ProviderDescriptor) -> dict[str, str]:
    return {
        option.name: option.default
        for option in descriptor.options
        if option.default is not None
    }


def _unset_providers() -> Mapping[str, ProviderSettings]:
    return _ReadOnlyMapping(
        {
            provider_id: ProviderSettings(options=provider_option_defaults(descriptor))
            for provider_id, descriptor in PROVIDER_CATALOG.items()
        }
    )


class Settings(BaseModel):
    """Validated application settings with no file or process I/O."""

    model_config = ConfigDict(
        frozen=True,
        validate_default=True,
        populate_by_name=True,
        extra="forbid",
        hide_input_in_errors=True,
    )

    custom_providers: Annotated[
        tuple[CustomProviderDefinition, ...], BeforeValidator(decode_custom_providers)
    ] = Field(default=(), validation_alias="FCC_CUSTOM_PROVIDERS")

    # Every catalog provider, keyed by provider ID.
    providers: _FrozenMapping[ProviderSettings] = Field(
        default_factory=_unset_providers
    )

    @field_validator("providers")
    @classmethod
    def validate_providers(
        cls, providers: Mapping[str, ProviderSettings]
    ) -> Mapping[str, ProviderSettings]:
        if providers.keys() != PROVIDER_CATALOG.keys():
            raise ValueError("Expected settings for exactly the built-in providers")
        keys_by_env: dict[str, ApiKeyList] = {}
        for provider_id, descriptor in PROVIDER_CATALOG.items():
            provider = providers[provider_id]
            if provider.base_url not in (None, "") and descriptor.base_url_env in (
                None,
                "",
            ):
                raise ValueError(f"{provider_id} has a fixed base URL")
            if (key := descriptor.credential_env) not in (None, ""):
                if keys_by_env.setdefault(key, provider.api_keys) != provider.api_keys:
                    raise ValueError(
                        f"Providers sharing {key} must use the same ordered keys"
                    )
            elif len(provider.api_keys) > 0:
                raise ValueError(f"{provider_id} has no API key list")
            if provider.proxy not in (None, "") and descriptor.proxy_env in (None, ""):
                raise ValueError(f"{provider_id} has no configurable proxy")
            if (
                len(
                    provider.options.keys()
                    - {option.name for option in descriptor.options}
                )
                > 0
            ):
                raise ValueError(f"Unknown option for {provider_id}")
            for option in descriptor.options:
                if option.default is not None and option.name not in provider.options:
                    raise ValueError(f"Missing {provider_id} option {option.name}")
        return providers

    @property
    def provider_ids(self) -> tuple[str, ...]:
        return (
            *SUPPORTED_PROVIDER_IDS,
            *(item.provider_id for item in self.custom_providers),
        )

    def custom_provider(self, provider_id: str) -> CustomProviderDefinition | None:
        return next(
            (item for item in self.custom_providers if item.provider_id == provider_id),
            None,
        )

    @model_validator(mode="after")
    def validate_provider_references(self) -> Settings:
        ids = [item.provider_id for item in self.custom_providers]
        names = [item.display_name.casefold() for item in self.custom_providers]
        if len(ids) != len(set(ids)) or len(names) != len(set(names)):
            raise ValueError("Custom provider names and IDs must be unique")
        for field in (
            "model",
            "model_fable",
            "model_opus",
            "model_sonnet",
            "model_haiku",
            "model_fallbacks",
            "safety_classifier_model",
        ):
            value: str | tuple[ModelFallback, ...] | None = getattr(self, field)
            refs = (
                value
                if isinstance(value, tuple)
                else (value,)
                if value not in (None, "")
                else ()
            )
            for ref in refs:
                model_ref = ref.model if isinstance(ref, ModelFallback) else ref
                provider_id = model_ref.partition("/")[0]
                if provider_id not in self.provider_ids:
                    raise ValueError(
                        f"{field.upper()}: Invalid provider in model reference"
                    )
                if isinstance(ref, ModelFallback) and ref.api_key_number > 1:
                    definition = self.custom_provider(provider_id)
                    descriptor = PROVIDER_CATALOG.get(provider_id)
                    if definition is not None:
                        keys = definition.api_keys
                    elif descriptor is not None and descriptor.credential_env not in (
                        None,
                        "",
                    ):
                        keys = self.providers[provider_id].api_keys
                    else:
                        raise ValueError(
                            f"MODEL_FALLBACKS: {provider_id} has no API key list."
                        )
                    if ref.api_key_number > len(keys):
                        raise ValueError(
                            f"MODEL_FALLBACKS: {ref.model} selects Key "
                            f"{ref.api_key_number}, but only {len(keys)} keys are "
                            "configured. Update the fallback selection first."
                        )
        return self

    # ==================== Messaging Platform Selection ====================
    # Valid: "telegram" | "discord" | "none"
    messaging_platform: NonEmptyString = Field(
        default="discord", validation_alias="MESSAGING_PLATFORM"
    )
    messaging_rate_limit: int = Field(
        default=1, validation_alias="MESSAGING_RATE_LIMIT"
    )
    messaging_rate_window: float = Field(
        default=1.0, validation_alias="MESSAGING_RATE_WINDOW"
    )

    # ==================== Model ====================
    # All Claude model requests are mapped to this single model (fallback)
    # Format: provider_type/model/name
    model: NonEmptyString = Field(
        default=DEFAULT_MODEL,
        validation_alias="MODEL",
    )
    editor_model_profiles: str = Field(
        default="{}",
        validation_alias="EDITOR_MODEL_PROFILES",
    )

    # Per-model overrides (optional, use MODEL when unset)
    # Each can use a different provider
    model_fable: OptionalNonEmptyString = Field(
        default=None, validation_alias="MODEL_FABLE"
    )
    model_opus: OptionalNonEmptyString = Field(
        default=None, validation_alias="MODEL_OPUS"
    )
    model_sonnet: OptionalNonEmptyString = Field(
        default=None, validation_alias="MODEL_SONNET"
    )
    model_haiku: OptionalNonEmptyString = Field(
        default=None, validation_alias="MODEL_HAIKU"
    )
    model_fallbacks: ModelFallbacks = Field(
        default=None,
        validation_alias="MODEL_FALLBACKS",
    )
    # ==================== Safety Classifier ====================
    # Claude Code's auto-mode safety classifier is a separate /v1/messages call.
    # It can be pinned to a dedicated provider/model so a slow main model does
    # not block tool approvals.
    safety_classifier_enabled: bool = Field(
        default=True,
        validation_alias="SAFETY_CLASSIFIER_ENABLED",
    )
    safety_classifier_policy: str = Field(
        default="allow",
        validation_alias="SAFETY_CLASSIFIER_POLICY",
    )
    safety_classifier_allow_list: OptionalNonEmptyString = Field(
        default=None,
        validation_alias="SAFETY_CLASSIFIER_ALLOW_LIST",
    )
    safety_classifier_routing: bool = Field(
        default=False,
        validation_alias="SAFETY_CLASSIFIER_ROUTING",
    )
    safety_classifier_model: OptionalNonEmptyString = Field(
        default=None,
        validation_alias="SAFETY_CLASSIFIER_MODEL",
    )
    safety_classifier_disable_all_checks: bool = Field(
        default=False,
        validation_alias="SAFETY_CLASSIFIER_DISABLE_ALL_CHECKS",
    )
    safety_classifier_bypass: bool = Field(
        default=False,
        validation_alias="SAFETY_CLASSIFIER_BYPASS",
    )

    # ==================== Auto-Restarter ====================
    auto_restarter_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("AUTO_RESTARTER", "AUTO_PROMPTER"),
    )
    auto_restarter_model: NonEmptyString = Field(
        default=DEFAULT_AUTO_RESTARTER_MODEL,
        validation_alias="AUTO_RESTARTER_MODEL",
    )
    auto_restarter_base_delay_seconds: float = Field(
        default=180.0,
        gt=0,
        validation_alias=AliasChoices(
            "AUTO_RESTARTER_BASE_DELAY_SECONDS", "AUTO_PROMPTER_BASE_DELAY_SECONDS"
        ),
    )
    auto_restarter_max_delay_seconds: float = Field(
        default=360.0,
        gt=0,
        validation_alias=AliasChoices(
            "AUTO_RESTARTER_MAX_DELAY_SECONDS", "AUTO_PROMPTER_MAX_DELAY_SECONDS"
        ),
    )
    auto_restarter_max_consecutive_5xx: int = Field(
        default=DEFAULT_AUTO_RESTARTER_MAX_CONSECUTIVE_5XX,
        ge=0,
        validation_alias="AUTO_RESTARTER_MAX_CONSECUTIVE_5XX",
    )
    auto_restarter_restart_server: bool = Field(
        default=DEFAULT_AUTO_RESTARTER_RESTART_SERVER,
        validation_alias="AUTO_RESTARTER_RESTART_SERVER",
    )

    # ==================== Auto-Prompter Plan Evaluator ====================
    auto_prompter_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("AUTO_PLAN_EVALUATOR", "AUTO_PROMPTER_PLAN"),
    )
    auto_prompter_model: NonEmptyString = Field(
        default=DEFAULT_AUTO_PROMPTER_MODEL,
        validation_alias="AUTO_PROMPTER_MODEL",
    )
    auto_prompter_base_delay_seconds: float = Field(
        default=180.0,
        gt=0,
        validation_alias="AUTO_PROMPTER_BASE_DELAY_SECONDS",
    )
    auto_prompter_max_delay_seconds: float = Field(
        default=360.0,
        gt=0,
        validation_alias="AUTO_PROMPTER_MAX_DELAY_SECONDS",
    )

    # ==================== Auto-Prompter Plan Supervision ====================
    auto_prompter_plan_enabled: bool = Field(
        default=False, validation_alias="AUTO_PROMPTER_PLAN"
    )
    auto_prompter_plan_discovery_mode: str = Field(
        default=DEFAULT_AUTO_PROMPTER_PLAN_DISCOVERY_MODE,
        validation_alias="AUTO_PROMPTER_PLAN_DISCOVERY_MODE",
    )
    auto_prompter_plan_max_iterations: int = Field(
        default=DEFAULT_AUTO_PROMPTER_PLAN_MAX_ITERATIONS,
        ge=0,
        validation_alias="AUTO_PROMPTER_PLAN_MAX_ITERATIONS",
    )

    # ==================== Provider Rate Limiting ====================
    provider_rate_limit: int = Field(
        default=1, gt=0, validation_alias="PROVIDER_RATE_LIMIT"
    )
    provider_rate_window: int = Field(
        default=2, gt=0, validation_alias="PROVIDER_RATE_WINDOW"
    )
    provider_max_concurrency: int = Field(
        default=2, gt=0, validation_alias="PROVIDER_MAX_CONCURRENCY"
    )
    nim_session_fair_scheduler: bool = Field(
        default=False, validation_alias="NIM_SESSION_FAIR_SCHEDULER"
    )
    provider_auto_recovery: bool = Field(
        default=False, validation_alias="PROVIDER_AUTO_RECOVERY"
    )
    provider_max_attempts: int = Field(
        default=PROVIDER_MAX_ATTEMPTS_DEFAULT,
        gt=0,
        validation_alias="PROVIDER_MAX_ATTEMPTS",
    )
    reasoning_policy: ReasoningPreference = Field(
        default=ReasoningPreference.CLIENT,
        validation_alias="REASONING_POLICY",
    )
    reasoning_fable: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_FABLE",
    )
    reasoning_opus: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_OPUS",
    )
    reasoning_sonnet: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_SONNET",
    )
    reasoning_haiku: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_HAIKU",
    )

    # ==================== HTTP Client Timeouts ====================
    http_read_timeout: float = Field(
        default=120.0, validation_alias="HTTP_READ_TIMEOUT"
    )
    http_write_timeout: float = Field(
        default=30.0, validation_alias="HTTP_WRITE_TIMEOUT"
    )
    http_connect_timeout: float = Field(
        default=HTTP_CONNECT_TIMEOUT_DEFAULT,
        validation_alias="HTTP_CONNECT_TIMEOUT",
    )

    # ==================== Local web server tools (web_search / web_fetch) ====================
    # On by default to match Claude Code's normal web-tool availability.
    enable_web_server_tools: bool = Field(
        default=True, validation_alias="ENABLE_WEB_SERVER_TOOLS"
    )
    # Comma-separated URL schemes allowed for web_fetch (default: http,https).
    web_fetch_allowed_schemes: NonEmptyString = Field(
        default="http,https", validation_alias="WEB_FETCH_ALLOWED_SCHEMES"
    )
    # When true, skip private/loopback/link-local IP blocking for web_fetch (lab only).
    web_fetch_allow_private_networks: bool = Field(
        default=False, validation_alias="WEB_FETCH_ALLOW_PRIVATE_NETWORKS"
    )

    # ==================== Debug / diagnostic logging (avoid sensitive content) ====================
    # Minimum log level for the JSON file sink (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    log_level: NonEmptyString = Field(default="INFO", validation_alias="LOG_LEVEL")
    # When false (default), API and SSE helpers log only metadata (counts, lengths, ids).
    log_raw_api_payloads: bool = Field(
        default=False, validation_alias="LOG_RAW_API_PAYLOADS"
    )
    log_raw_sse_events: bool = Field(
        default=False, validation_alias="LOG_RAW_SSE_EVENTS"
    )
    # When false (default), unhandled exceptions log only type + route metadata (no message/traceback).
    log_api_error_tracebacks: bool = Field(
        default=False, validation_alias="LOG_API_ERROR_TRACEBACKS"
    )
    # When false (default), messaging logs omit text/transcription previews (metadata only).
    log_raw_messaging_content: bool = Field(
        default=False, validation_alias="LOG_RAW_MESSAGING_CONTENT"
    )
    # When true, log full Claude CLI stderr, non-JSON lines, and parser error text.
    log_raw_cli_diagnostics: bool = Field(
        default=False, validation_alias="LOG_RAW_CLI_DIAGNOSTICS"
    )
    # When true, log exception text / CLI error strings in messaging (may leak user content).
    log_messaging_error_details: bool = Field(
        default=False, validation_alias="LOG_MESSAGING_ERROR_DETAILS"
    )
    debug_platform_edits: bool = Field(
        default=False, validation_alias="DEBUG_PLATFORM_EDITS"
    )
    debug_subagent_stack: bool = Field(
        default=False, validation_alias="DEBUG_SUBAGENT_STACK"
    )

    # ==================== Voice Note Transcription ====================
    voice_note_enabled: bool = Field(
        default=True, validation_alias="VOICE_NOTE_ENABLED"
    )
    # Device: "cpu" | "cuda" | "nvidia_nim"
    # - "cpu"/"cuda": local Whisper (requires voice_local extra: uv sync --extra voice_local)
    # - "nvidia_nim": NVIDIA NIM Whisper API (included in the standard installation)
    whisper_device: NonEmptyString = Field(
        default="cpu", validation_alias="WHISPER_DEVICE"
    )
    # Whisper model ID or short name (for local Whisper) or NVIDIA NIM model (for nvidia_nim)
    # Local Whisper: "tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo"
    # NVIDIA NIM: "nvidia/parakeet-ctc-1.1b-asr", "openai/whisper-large-v3", etc.
    whisper_model: NonEmptyString = Field(
        default="base", validation_alias="WHISPER_MODEL"
    )
    # ==================== Bot Wrapper Config ====================
    telegram_bot_token: OptionalNonEmptyString = Field(
        default=None,
        validation_alias="TELEGRAM_BOT_TOKEN",
    )
    allowed_telegram_user_id: OptionalNonEmptyString = Field(
        default=None,
        validation_alias="ALLOWED_TELEGRAM_USER_ID",
    )
    telegram_proxy_url: OptionalNonEmptyString = Field(
        default=None, validation_alias="TELEGRAM_PROXY_URL"
    )
    discord_bot_token: OptionalNonEmptyString = Field(
        default=None, validation_alias="DISCORD_BOT_TOKEN"
    )
    allowed_discord_channels: OptionalNonEmptyString = Field(
        default=None, validation_alias="ALLOWED_DISCORD_CHANNELS"
    )
    allowed_dir: OptionalNonEmptyString = Field(
        default=None, validation_alias="ALLOWED_DIR"
    )
    max_message_log_entries_per_chat: int | None = Field(
        default=None, validation_alias="MAX_MESSAGE_LOG_ENTRIES_PER_CHAT"
    )

    # ==================== Server ====================
    host: NonEmptyString = Field(default="127.0.0.1", validation_alias="HOST")
    port: int = Field(default=8082, validation_alias="PORT")
    open_admin_browser: bool = Field(default=True, validation_alias="FCC_OPEN_BROWSER")
    proxy_auth_enabled: bool = Field(
        default=False,
        validation_alias="PROXY_AUTH_ENABLED",
    )
    proxy_auth_token: NonEmptyString = Field(
        default="freecc",
        validation_alias="ANTHROPIC_AUTH_TOKEN",
    )

    @field_validator("max_message_log_entries_per_chat", mode="before")
    @classmethod
    def parse_optional_log_cap(cls, v: object) -> object:
        if v == "" or v is None:
            return None
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(valid)}, got {v!r}")
        return upper

    @field_validator("reasoning_policy")
    @classmethod
    def validate_root_reasoning_policy(
        cls, value: ReasoningPreference
    ) -> ReasoningPreference:
        if value is ReasoningPreference.INHERIT:
            raise ValueError("REASONING_POLICY cannot inherit")
        return value

    @field_validator("whisper_device")
    @classmethod
    def validate_whisper_device(cls, v: str) -> str:
        if v not in ("cpu", "cuda", "nvidia_nim"):
            raise ValueError(
                f"whisper_device must be 'cpu', 'cuda', or 'nvidia_nim', got {v!r}"
            )
        return v

    @field_validator("messaging_platform")
    @classmethod
    def validate_messaging_platform(cls, v: str) -> str:
        if v not in ("telegram", "discord", "none"):
            raise ValueError(
                f"messaging_platform must be 'telegram', 'discord', or 'none', got {v!r}"
            )
        return v

    @field_validator("auto_prompter_plan_discovery_mode")
    @classmethod
    def validate_auto_prompter_plan_discovery_mode(cls, v: str) -> str:
        if v not in {"ask_model", "read_items", "ask_user"}:
            raise ValueError(
                "AUTO_PROMPTER_PLAN_DISCOVERY_MODE must be one of "
                "'ask_model', 'read_items', or 'ask_user', "
                f"got {v!r}"
            )
        return v

    @field_validator("messaging_rate_limit")
    @classmethod
    def validate_messaging_rate_limit(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("messaging_rate_limit must be > 0")
        return v

    @field_validator("messaging_rate_window")
    @classmethod
    def validate_messaging_rate_window(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("messaging_rate_window must be > 0")
        return float(v)

    @field_validator("safety_classifier_policy")
    @classmethod
    def validate_safety_classifier_policy(cls, v: str) -> str:
        valid = {"allow", "ask", "deny"}
        lower = v.strip().lower()
        if lower not in valid:
            raise ValueError(
                f"SAFETY_CLASSIFIER_POLICY must be one of {sorted(valid)}, got {v!r}"
            )
        return lower

    @field_validator("safety_classifier_allow_list")
    @classmethod
    def validate_safety_classifier_allow_list(cls, v: str | None) -> str | None:
        if v is None:
            return None
        patterns = [p.strip() for p in v.split(",") if len(p.strip()) > 0]
        if len(patterns) == 0:
            raise ValueError(
                "SAFETY_CLASSIFIER_ALLOW_LIST must list at least one pattern"
            )
        return ",".join(patterns)

    @field_validator("web_fetch_allowed_schemes")
    @classmethod
    def validate_web_fetch_allowed_schemes(cls, v: str) -> str:
        schemes = [part.strip().lower() for part in v.split(",") if part.strip() != ""]
        if len(schemes) == 0:
            raise ValueError("web_fetch_allowed_schemes must list at least one scheme")
        for scheme in schemes:
            if not scheme.isascii() or not scheme.isalpha():
                raise ValueError(
                    f"Invalid URL scheme in web_fetch_allowed_schemes: {scheme!r}"
                )
        return ",".join(schemes)

    @field_validator(
        "model",
        "model_fable",
        "model_opus",
        "model_sonnet",
        "model_haiku",
        "safety_classifier_model",
    )
    @classmethod
    def validate_model_format(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _validate_model_ref(v)

    @field_validator("model_fallbacks")
    @classmethod
    def validate_model_fallbacks(
        cls, value: tuple[ModelFallback, ...] | None
    ) -> tuple[ModelFallback, ...] | None:
        if value is None:
            return None
        refs = tuple((entry.model, entry.api_key_number) for entry in value)
        if len(refs) != len(set(refs)):
            raise ValueError(
                "MODEL_FALLBACKS must not contain duplicate model/key pairs."
            )
        return value

    @field_validator("editor_model_profiles")
    @classmethod
    def validate_editor_model_profiles(cls, value: str) -> str:
        return encode_editor_model_profiles(value)

    @model_validator(mode="after")
    def check_nvidia_nim_api_key(self) -> Settings:
        if (
            self.voice_note_enabled
            and self.whisper_device == "nvidia_nim"
            and len(self.providers["nvidia_nim"].api_keys) == 0
        ):
            raise ValueError(
                "NVIDIA_NIM_API_KEY is required when WHISPER_DEVICE is 'nvidia_nim'. "
                "Set it in the Admin UI."
            )
        return self


def _env_key_by_setting() -> Mapping[str, str]:
    keys: dict[str, str] = {}
    for name, field in Settings.model_fields.items():
        if name == "providers":
            continue
        alias = field.validation_alias
        if isinstance(alias, AliasChoices):
            # canonical = first choice; all choices also registered as env keys later
            keys[name] = str(alias.choices[0]) if len(alias.choices) > 0 else ""
        elif isinstance(alias, str):
            keys[name] = alias
        else:
            raise AssertionError(
                f"Settings field {name!r} needs one string alias or AliasChoices"
            )
    return MappingProxyType(keys)


ENV_KEY_BY_SETTING = _env_key_by_setting()
"""The environment key that sets each Settings field."""
_SETTING_BY_ENV_KEY = {key: name for name, key in ENV_KEY_BY_SETTING.items()}


def _alias_env_keys() -> Mapping[str, str]:
    """Map every accepted alias choice to the field it sets."""
    keys: dict[str, str] = {}
    for name, field in Settings.model_fields.items():
        if name == "providers":
            continue
        alias = field.validation_alias
        if not isinstance(alias, AliasChoices):
            continue
        for choice in alias.choices:
            if isinstance(choice, str):
                keys[choice] = name
    return MappingProxyType(keys)


# Legacy aliases stay recognized so older managed configs keep working.
_SETTING_BY_ENV_KEY.update(_alias_env_keys())
_PROVIDER_ENV_KEYS = frozenset(
    key
    for descriptor in PROVIDER_CATALOG.values()
    for key in (
        descriptor.credential_env,
        descriptor.base_url_env,
        descriptor.proxy_env,
        *(option.env for option in descriptor.options),
    )
    if key is not None
)


@cache
def setting_env_keys() -> frozenset[str]:
    """Return environment keys that map directly to Settings fields."""
    return frozenset(_SETTING_BY_ENV_KEY)


@cache
def settings_env_keys() -> frozenset[str]:
    """Return every environment key that sets a Settings or provider value."""
    return setting_env_keys() | _PROVIDER_ENV_KEYS


def env_setting(settings: Settings, key: str) -> object:
    """Return the effective typed value an env key sets, or None if none owns it."""
    if (name := _SETTING_BY_ENV_KEY.get(key)) is not None:
        value: object = getattr(settings, name)
        return value
    for descriptor in PROVIDER_CATALOG.values():
        provider = settings.providers[descriptor.provider_id]
        if key == descriptor.credential_env:
            return provider.api_keys
        if key == descriptor.base_url_env:
            return text_or(provider.base_url, descriptor.default_base_url)
        if key == descriptor.proxy_env:
            return provider.proxy
        for option in descriptor.options:
            if key == option.env:
                return provider.options.get(option.name)
    return None


def env_setting_default(key: str) -> object:
    """Return the value an env key resolves to when it is unset."""
    if (name := _SETTING_BY_ENV_KEY.get(key)) is not None:
        default: object = Settings.model_fields[name].get_default(
            call_default_factory=True
        )
        return default
    for descriptor in PROVIDER_CATALOG.values():
        if key == descriptor.base_url_env:
            return descriptor.default_base_url
        for option in descriptor.options:
            if key == option.env:
                return option.default
    return None


def env_api_keys(settings: Settings, key: str) -> ApiKeyList:
    """Return the key list a catalog credential env key sets."""
    for descriptor in PROVIDER_CATALOG.values():
        if descriptor.credential_env == key:
            return settings.providers[descriptor.provider_id].api_keys
    raise KeyError(key)
