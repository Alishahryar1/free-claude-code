"""Admin configuration manifest."""

from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.reasoning import (
    FALLBACK_REASONING_PREFERENCES,
    ROOT_REASONING_PREFERENCES,
    ROUTE_REASONING_PREFERENCES,
    ReasoningPreference,
)

from .provider_manifest import provider_field_specs
from .specs import ConfigFieldSpec, ConfigOptionSpec, ConfigSectionSpec


def _reasoning_options(
    preferences: tuple[ReasoningPreference, ...],
) -> tuple[ConfigOptionSpec, ...]:
    labels = {
        ReasoningPreference.INHERIT: "Inherit",
        ReasoningPreference.OFF: "Off",
        ReasoningPreference.CLIENT: "From client",
        ReasoningPreference.LOW: "Low",
        ReasoningPreference.MEDIUM: "Medium",
        ReasoningPreference.HIGH: "High",
        ReasoningPreference.XHIGH: "X-High",
        ReasoningPreference.MAX: "Max",
    }
    return tuple(
        ConfigOptionSpec(preference.value, labels[preference])
        for preference in preferences
    )


SECTIONS: tuple[ConfigSectionSpec, ...] = (
    ConfigSectionSpec(
        "providers",
        "Providers",
        "Provider keys, local endpoints, and proxy settings.",
    ),
    ConfigSectionSpec(
        "models",
        "Model Routing",
        "Choose a model and effort together. Tier overrides can inherit the defaults.",
    ),
    ConfigSectionSpec(
        "runtime",
        "Runtime",
        "Server API token, rate limits, timeouts, and process settings.",
    ),
    ConfigSectionSpec(
        "auto_prompter",
        "Auto-Prompter",
        "Recover automatically from 5xx errors and supervise active plans.",
    ),
    ConfigSectionSpec(
        "auto_restarter",
        "Auto-Restarter",
        "Recover from 5xx errors with recovery prompts and optional server restart on excessive failures.",
    ),
    ConfigSectionSpec(
        "classifier_settings",
        "Classifier-Settings",
        "Route Claude auto-mode safety-classifier requests to a dedicated provider/model.",
    ),
    ConfigSectionSpec(
        "messaging",
        "Messaging",
        "Discord, Telegram, CLI workspace, and session settings.",
    ),
    ConfigSectionSpec(
        "voice",
        "Voice",
        "Voice note transcription settings.",
    ),
    ConfigSectionSpec(
        "web_tools",
        "Web Tools",
        "Local Anthropic web_search and web_fetch behavior.",
    ),
    ConfigSectionSpec(
        "diagnostics",
        "Diagnostics",
        "Logging and debugging flags.",
        advanced=True,
    ),
    ConfigSectionSpec(
        "smoke",
        "Smoke Tests",
        "Optional live smoke-test model overrides.",
        advanced=True,
    ),
)


_NON_PROVIDER_FIELDS: tuple[ConfigFieldSpec, ...] = (
    ConfigFieldSpec(
        "MODEL",
        "Default Model",
        "models",
        "model",
        description="Provider/model used when no tier-specific override applies.",
    ),
    ConfigFieldSpec(
        "EDITOR_MODEL_PROFILES",
        "Editor Model Profiles",
        "models",
        "textarea",
        description=(
            "Optional JSON object keyed by a lowercase editor profile ID. Each "
            "profile selects a provider/model and reasoning_effort for requests "
            "that send X-FCC-Editor-Profile. Example: "
            '{"opencode":{"model":"nvidia_nim/model-id","reasoning_effort":"high"}}. '
            "This changes FCC proxy routing only; it does not edit editor config."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_FABLE",
        "Fable Override",
        "models",
        "optional_model",
        description="Select None to use the Default Model for Fable requests.",
    ),
    ConfigFieldSpec(
        "MODEL_OPUS",
        "Opus Override",
        "models",
        "optional_model",
        description="Select None to use the Default Model for Opus requests.",
    ),
    ConfigFieldSpec(
        "MODEL_SONNET",
        "Sonnet Override",
        "models",
        "optional_model",
        description="Select None to use the Default Model for Sonnet requests.",
    ),
    ConfigFieldSpec(
        "MODEL_HAIKU",
        "Haiku Override",
        "models",
        "optional_model",
        description="Select None to use the Default Model for Haiku requests.",
    ),
    ConfigFieldSpec(
        "PROMPT_WEIGHTED_ROUTING",
        "Prompt-Weighted Model Routing",
        "models",
        "boolean",
        description=(
            "Ask the configured Prompt Router Model to classify each new task, "
            "then select a tier and effort. Provider failures continue through "
            "the configured lower-tier waterfall."
        ),
    ),
    ConfigFieldSpec(
        "PROMPT_ROUTER_MODEL",
        "Prompt Router Model",
        "models",
        "model",
        description=(
            "Classifier model used for task complexity only. The prompt text is "
            "sent to this provider before the selected model handles the request."
        ),
    ),
    ConfigFieldSpec(
        "SAFETY_CLASSIFIER_ROUTING",
        "Classifier Routing",
        "classifier_settings",
        "boolean",
        description=(
            "Route detected Claude auto-mode safety-classifier requests to the "
            "dedicated Classifier Model instead of the normal Model Config tier. "
            "A slow or unavailable main model can otherwise block every tool call "
            "while the classifier waits for a verdict."
        ),
    ),
    ConfigFieldSpec(
        "SAFETY_CLASSIFIER_MODEL",
        "Classifier Model",
        "classifier_settings",
        "optional_model",
        description=(
            "Provider/model used only for safety-classifier requests, for example "
            "nvidia_nim/perplexity-ai/pplx-decider-v1.3. Select None to keep the "
            "normal model routing for classifier requests."
        ),
    ),
    ConfigFieldSpec(
        "SAFETY_CLASSIFIER_ENABLED",
        "Safety Classifier Enabled",
        "classifier_settings",
        "boolean",
        description=(
            "When off, every classifier-detected request is denied (fail-closed). "
            "Use only together with 'Disable All Safety Checks' if you intentionally "
            "want to let every request through unchecked."
        ),
    ),
    ConfigFieldSpec(
        "SAFETY_CLASSIFIER_POLICY",
        "Classifier Policy",
        "classifier_settings",
        "select",
        options=("allow", "ask", "deny"),
        description=(
            "Firewall action for detected safety-classifier requests: 'allow' lets "
            "them through, 'deny' blocks them, 'ask' blocks and logs for review."
        ),
    ),
    ConfigFieldSpec(
        "SAFETY_CLASSIFIER_ALLOW_LIST",
        "Classifier Allow List",
        "classifier_settings",
        "textarea",
        description=(
            "Comma-separated patterns. Any classifier-detected request whose model, "
            "system text, or messages contain one of these patterns bypasses the "
            "classifier policy automatically."
        ),
    ),
    ConfigFieldSpec(
        "SAFETY_CLASSIFIER_DISABLE_ALL_CHECKS",
        "Disable All Safety Checks",
        "classifier_settings",
        "boolean",
        description=(
            "WARNING: turns off every safety check and lets the model do anything. "
            "Only enable this if you accept full responsibility for the model's "
            "output. A restart is not required."
        ),
    ),
    ConfigFieldSpec(
        "SAFETY_CLASSIFIER_BYPASS",
        "Classifier Bypass",
        "classifier_settings",
        "boolean",
        description=(
            "When enabled, detected auto-mode safety-classifier requests receive an "
            "immediate local allow verdict without contacting any upstream provider. "
            "The synthesized verdict is ``<severity>0</severity>`` (current format) or "
            "``<block>no</block>`` (legacy format), according to the request's classifier "
            "stop sequence. This is useful for avoiding upstream timeouts or 5xx errors "
            "on classifier requests."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_PROMPTER",
        "Auto-Prompter",
        "auto_prompter",
        "boolean",
        description=(
            "When enabled, generates a recovery prompt from the original user request "
            "and the last pre-error message after a 5xx error before any public output "
            "is sent. Uses the configured auto-prompting model with exponential "
            "backoff starting at 3 minutes and unlimited attempts."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_PROMPTER_MODEL",
        "Auto-Prompter Model",
        "auto_prompter",
        "model",
        description=(
            "Model used to generate recovery prompts for 5xx error continuation. "
            "The original user request and the last message before the error are "
            "sent to this model to produce a concise continuation instruction "
            "(under 200 words) appended to the request for the next attempt."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_PROMPTER_BASE_DELAY_SECONDS",
        "Auto-Prompter Base Delay",
        "auto_prompter",
        "number",
        description=(
            "Initial delay in seconds before the first auto-prompter retry attempt. "
            "Used with exponential backoff; actual delay includes Poisson jitter."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_PROMPTER_MAX_DELAY_SECONDS",
        "Auto-Prompter Max Delay",
        "auto_prompter",
        "number",
        description=(
            "Maximum delay in seconds for the exponential backoff between auto-prompter "
            "retry attempts. Delays will not exceed this value."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_PROMPTER_PLAN",
        "Auto-Prompter Plan Supervision",
        "auto_prompter",
        "boolean",
        description=(
            "When enabled, the Auto-Prompter discovers the plan followed by the active "
            "coding session and automatically continues through its phases and milestones "
            "after every successful stop. It stops only after every milestone is complete. "
            "This can start additional model turns and should be used with a safety cap or "
            "close monitoring."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_PROMPTER_PLAN_DISCOVERY_MODE",
        "Auto-Prompter Plan Discovery",
        "auto_prompter",
        "select",
        options=("ask_model", "read_items", "ask_user"),
        description=(
            "How to discover the active program plan: ask_model queries the configured "
            "Auto-Prompter Model; read_items inspects the latest code-session items; "
            "ask_user asks a clarification question before automatic continuation."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_PROMPTER_PLAN_MAX_ITERATIONS",
        "Auto-Prompter Plan Iteration Cap",
        "auto_prompter",
        "number",
        description=(
            "Maximum number of automatic continuation turns. 0 means unlimited; positive "
            "values provide a safety cap. Set this to 0 only when unlimited continuation is "
            "explicitly intended."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_RESTARTER",
        "Auto-Restarter",
        "auto_restarter",
        "boolean",
        description=(
            "When enabled, generates a recovery prompt from the original user request "
            "and the last pre-error message after a 5xx error before any public output "
            "is sent. Uses the configured auto-restarter model with exponential "
            "backoff starting at 3 minutes. Also respects the max consecutive 5xx "
            "threshold before triggering a server restart."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_RESTARTER_MODEL",
        "Auto-Restarter Model",
        "auto_restarter",
        "model",
        description=(
            "Model used to generate recovery prompts for 5xx error continuation. "
            "The original user request and the last message before the error are "
            "sent to this model to produce a concise continuation instruction "
            "(under 200 words) appended to the request for the next attempt."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_RESTARTER_BASE_DELAY_SECONDS",
        "Auto-Restarter Base Delay",
        "auto_restarter",
        "number",
        description=(
            "Initial delay in seconds before the first auto-restarter retry attempt. "
            "Used with exponential backoff; actual delay includes Poisson jitter."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_RESTARTER_MAX_DELAY_SECONDS",
        "Auto-Restarter Max Delay",
        "auto_restarter",
        "number",
        description=(
            "Maximum delay in seconds for the exponential backoff between auto-restarter "
            "retry attempts. Delays will not exceed this value."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_RESTARTER_MAX_CONSECUTIVE_5XX",
        "Auto-Restarter Max Consecutive 5xx",
        "auto_restarter",
        "number",
        description=(
            "Consecutive 5xx failures after which the server will be gracefully "
            "restarted. Set to 0 to disable automatic restart."
        ),
    ),
    ConfigFieldSpec(
        "AUTO_RESTARTER_RESTART_SERVER",
        "Auto-Restarter Restart Server",
        "auto_restarter",
        "boolean",
        description=(
            "When enabled, the server will be gracefully restarted after the "
            "AUTO_RESTARTER_MAX_CONSECUTIVE_5XX threshold is reached. "
            "Disable if you prefer to be notified manually."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_FALLBACKS",
        "Fallback Models",
        "models",
        "model_list",
        options=_reasoning_options(FALLBACK_REASONING_PREFERENCES),
        description=(
            "Tried in order when the selected provider/model fails before output "
            "starts. For Claude tier aliases, FCC also tries later configured tier "
            "overrides in Fable → Opus → Sonnet → Haiku order, then the Default "
            "Model, using each tier's reasoning preference. Applies to every client. "
            "One request may reach multiple providers and consume usage at each. "
            "Native Anthropic Messages requests use only other Anthropic models as "
            "fallbacks."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_POLICY",
        "Default Effort",
        "models",
        "select",
        options=_reasoning_options(ROOT_REASONING_PREFERENCES),
        description=(
            "Used by inherited routes and direct provider/model requests. From client "
            "preserves CLI effort. Native Anthropic primary requests use client "
            "thinking controls."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_FABLE",
        "Fable Effort",
        "models",
        "select",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
    ),
    ConfigFieldSpec(
        "REASONING_OPUS",
        "Opus Effort",
        "models",
        "select",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
    ),
    ConfigFieldSpec(
        "REASONING_SONNET",
        "Sonnet Effort",
        "models",
        "select",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
    ),
    ConfigFieldSpec(
        "REASONING_HAIKU",
        "Haiku Effort",
        "models",
        "select",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
    ),
    ConfigFieldSpec(
        "PROXY_AUTH_ENABLED",
        "Require API Authentication",
        "runtime",
        "boolean",
        restart_required=True,
        description="Require the retained API/CLI token on FCC API routes.",
    ),
    ConfigFieldSpec(
        "ANTHROPIC_AUTH_TOKEN",
        "API/CLI Auth Token",
        "runtime",
        "secret",
        secret=True,
        restart_required=True,
        description=(
            "Retained non-empty token passed to every harness. Authentication can be "
            "disabled without clearing it."
        ),
    ),
    ConfigFieldSpec(
        "PROVIDER_RATE_LIMIT",
        "Provider Rate Limit",
        "runtime",
        "number",
    ),
    ConfigFieldSpec(
        "PROVIDER_RATE_WINDOW",
        "Provider Rate Window",
        "runtime",
        "number",
    ),
    ConfigFieldSpec(
        "PROVIDER_MAX_CONCURRENCY",
        "Provider Max Concurrency",
        "runtime",
        "number",
    ),
    ConfigFieldSpec(
        "PROVIDER_AUTO_RECOVERY",
        "Automatic Provider Recovery",
        "runtime",
        "boolean",
        description=(
            "Retry transient upstream errors up to three times, waiting about 2.5 "
            "minutes between attempts. Retries the failed request before reporting "
            "an error; it does not inject a continuation prompt. Longer upstream "
            "Retry-After instructions are respected."
        ),
    ),
    ConfigFieldSpec(
        "PROVIDER_MAX_ATTEMPTS",
        "Provider Max Attempts",
        "runtime",
        "number",
        description=(
            "Total tries per model for one request, including the first. Retries, "
            "mid-stream continuations, and model discovery all count against it. "
            "Automatic Provider Recovery caps this at four total tries."
        ),
    ),
    ConfigFieldSpec(
        "HTTP_READ_TIMEOUT",
        "HTTP Read Timeout",
        "runtime",
        "number",
    ),
    ConfigFieldSpec(
        "HTTP_WRITE_TIMEOUT",
        "HTTP Write Timeout",
        "runtime",
        "number",
    ),
    ConfigFieldSpec(
        "HTTP_CONNECT_TIMEOUT",
        "HTTP Connect Timeout",
        "runtime",
        "number",
    ),
    ConfigFieldSpec(
        "HOST",
        "Server Host",
        "runtime",
        restart_required=True,
    ),
    ConfigFieldSpec(
        "PORT",
        "Server Port",
        "runtime",
        "number",
        restart_required=True,
    ),
    ConfigFieldSpec(
        "FCC_OPEN_BROWSER",
        "Open Admin on Startup",
        "runtime",
        "boolean",
        description="Open the Admin UI after the next fcc-server launch becomes healthy.",
    ),
    ConfigFieldSpec(
        "MESSAGING_PLATFORM",
        "Messaging Platform",
        "messaging",
        "select",
        options=("telegram", "discord", "none"),
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "MESSAGING_RATE_LIMIT",
        "Messaging Rate Limit",
        "messaging",
        "number",
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "MESSAGING_RATE_WINDOW",
        "Messaging Rate Window",
        "messaging",
        "number",
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "TELEGRAM_BOT_TOKEN",
        "Telegram Bot Token",
        "messaging",
        "secret",
        secret=True,
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "ALLOWED_TELEGRAM_USER_ID",
        "Allowed Telegram User ID",
        "messaging",
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "TELEGRAM_PROXY_URL",
        "Telegram Proxy URL",
        "messaging",
        "secret",
        secret=True,
        session_sensitive=True,
        description="Optional Telegram-only proxy, e.g. socks5://127.0.0.1:1080.",
    ),
    ConfigFieldSpec(
        "DISCORD_BOT_TOKEN",
        "Discord Bot Token",
        "messaging",
        "secret",
        secret=True,
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "ALLOWED_DISCORD_CHANNELS",
        "Allowed Discord Channels",
        "messaging",
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "ALLOWED_DIR",
        "Allowed Directory",
        "messaging",
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "MAX_MESSAGE_LOG_ENTRIES_PER_CHAT",
        "Max Tracked Messages Per Chat",
        "messaging",
        "number",
        advanced=True,
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "VOICE_NOTE_ENABLED",
        "Voice Notes",
        "voice",
        "boolean",
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "WHISPER_DEVICE",
        "Whisper Device",
        "voice",
        "select",
        options=("cpu", "cuda", "nvidia_nim"),
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "WHISPER_MODEL",
        "Whisper Model",
        "voice",
        session_sensitive=True,
    ),
    ConfigFieldSpec(
        "ENABLE_WEB_SERVER_TOOLS",
        "Web Server Tools",
        "web_tools",
        "boolean",
        description=(
            "Let Claude Code use WebSearch through FCC and allow forced local web "
            "tools. Disable to prevent local web access."
        ),
    ),
    ConfigFieldSpec(
        "WEB_FETCH_ALLOWED_SCHEMES",
        "Allowed Web Fetch Schemes",
        "web_tools",
    ),
    ConfigFieldSpec(
        "WEB_FETCH_ALLOW_PRIVATE_NETWORKS",
        "Allow Private Networks",
        "web_tools",
        "boolean",
    ),
    ConfigFieldSpec(
        "LOG_LEVEL",
        "Log Level",
        "diagnostics",
        "select",
        options=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        advanced=True,
        restart_required=True,
    ),
    ConfigFieldSpec(
        "DEBUG_PLATFORM_EDITS",
        "Debug Platform Edits",
        "diagnostics",
        "boolean",
        advanced=True,
        restart_required=True,
    ),
    ConfigFieldSpec(
        "DEBUG_SUBAGENT_STACK",
        "Debug Subagent Stack",
        "diagnostics",
        "boolean",
        advanced=True,
        restart_required=True,
    ),
    ConfigFieldSpec(
        "LOG_RAW_API_PAYLOADS",
        "Log Raw API Payloads",
        "diagnostics",
        "boolean",
        advanced=True,
        restart_required=True,
    ),
    ConfigFieldSpec(
        "LOG_RAW_SSE_EVENTS",
        "Log Raw SSE Events",
        "diagnostics",
        "boolean",
        advanced=True,
    ),
    ConfigFieldSpec(
        "LOG_API_ERROR_TRACEBACKS",
        "Log API Error Tracebacks",
        "diagnostics",
        "boolean",
        advanced=True,
        restart_required=True,
    ),
    ConfigFieldSpec(
        "LOG_RAW_MESSAGING_CONTENT",
        "Log Raw Messaging Content",
        "diagnostics",
        "boolean",
        advanced=True,
        restart_required=True,
    ),
    ConfigFieldSpec(
        "LOG_RAW_CLI_DIAGNOSTICS",
        "Log Raw CLI Diagnostics",
        "diagnostics",
        "boolean",
        advanced=True,
        restart_required=True,
    ),
    ConfigFieldSpec(
        "LOG_MESSAGING_ERROR_DETAILS",
        "Log Messaging Error Details",
        "diagnostics",
        "boolean",
        advanced=True,
        restart_required=True,
    ),
    ConfigFieldSpec(
        "FCC_SMOKE_MODEL_MISTRAL_REASONING",
        "Smoke Mistral Reasoning Model",
        "smoke",
        advanced=True,
    ),
    ConfigFieldSpec(
        "FCC_SMOKE_NIM_MODELS",
        "Smoke NIM Models",
        "smoke",
        advanced=True,
    ),
    ConfigFieldSpec(
        "FCC_SMOKE_NIM_EXTRA_MODELS",
        "Smoke NIM Extra Models",
        "smoke",
        advanced=True,
    ),
    ConfigFieldSpec(
        "FCC_SMOKE_OPENROUTER_FREE_MODELS",
        "Smoke OpenRouter Free Models",
        "smoke",
        advanced=True,
    ),
    ConfigFieldSpec(
        "FCC_SMOKE_OPENROUTER_FREE_EXTRA_MODELS",
        "Smoke OpenRouter Free Extra Models",
        "smoke",
        advanced=True,
    ),
)


def _catalog_smoke_fields() -> tuple[ConfigFieldSpec, ...]:
    return tuple(
        ConfigFieldSpec(
            key=f"FCC_SMOKE_MODEL_{provider_id.upper()}",
            label=f"Smoke {descriptor.display_name} Model",
            section_id="smoke",
            advanced=True,
        )
        for provider_id, descriptor in PROVIDER_CATALOG.items()
    )


FIELDS: tuple[ConfigFieldSpec, ...] = (
    *provider_field_specs(),
    *_NON_PROVIDER_FIELDS,
    *_catalog_smoke_fields(),
)
FIELD_BY_KEY = {field.key: field for field in FIELDS}
