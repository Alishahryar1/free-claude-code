"""Shared defaults used by config models and provider adapters."""

DEFAULT_MODEL = "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"

# Client context allocation when the provider reports no model limit.
DEFAULT_MODEL_CONTEXT_TOKENS = 200_000

# Total upstream tries per model for one request, including the first.
PROVIDER_MAX_ATTEMPTS_DEFAULT = 5

# HTTP client connect timeout (seconds).
HTTP_CONNECT_TIMEOUT_DEFAULT = 30.0

# Local provider availability-check timeout (seconds).
LOCAL_PROBE_TIMEOUT_DEFAULT = 1.5

# Total local model-discovery timeout (seconds).
LOCAL_DISCOVERY_TIMEOUT_DEFAULT = 5.0

# Anthropic Messages API default when the client omits max_tokens.
ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS = 81920
