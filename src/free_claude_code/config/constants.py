"""Shared defaults used by config models and provider adapters."""

DEFAULT_MODEL = "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_PROMPT_ROUTER_MODEL = "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_AUTO_PROMPTER_MODEL = "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"

# Auto-Prompter plan supervision defaults.
DEFAULT_AUTO_PROMPTER_PLAN_DISCOVERY_MODE = "ask_model"
# 0 means unlimited plan continuation turns; set a positive cap for safety.
DEFAULT_AUTO_PROMPTER_PLAN_MAX_ITERATIONS = 0

# Client context allocation when the provider reports no model limit.
DEFAULT_MODEL_CONTEXT_TOKENS = 200_000

# Auto-Restarter defaults.
DEFAULT_AUTO_RESTARTER_MODEL = "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_AUTO_RESTARTER_MAX_CONSECUTIVE_5XX = 10
DEFAULT_AUTO_RESTARTER_RESTART_SERVER = False

# Auto-Prompter plan supervision defaults.
PROVIDER_MAX_ATTEMPTS_DEFAULT = 5

# Automatic recovery waits, in seconds.
PROVIDER_RECOVERY_BASE_DELAY_DEFAULT = 2.0
PROVIDER_RECOVERY_MAX_DELAY_DEFAULT = 60.0
PROVIDER_RECOVERY_JITTER_DEFAULT = 1.0
PROVIDER_AUTO_RECOVERY_ATTEMPTS = 4
PROVIDER_AUTO_RECOVERY_DELAY = 150.0
PROVIDER_AUTO_RECOVERY_MAX_DELAY = 180.0

# HTTP client connect timeout (seconds).
HTTP_CONNECT_TIMEOUT_DEFAULT = 30.0

# Anthropic Messages API default when the client omits max_tokens.
ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS = 81920
