"""Shared OpenClaw environment policy for FCC client surfaces."""

from collections.abc import Mapping

from free_claude_code.harnesses.environment import client_environment

OPENCLAW_BINARY_NAME = "openclaw-desktop"
HOST_MANAGED = "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST"


def openclaw_proxy_values(proxy_root_url: str, auth_token: str) -> dict[str, str]:
    """Settings shared by launched OpenClaw sessions."""
    return {
        "ANTHROPIC_BASE_URL": proxy_root_url,
        "ANTHROPIC_AUTH_TOKEN": auth_token,
        "OPENCLAW_FCC_PROXY_URL": proxy_root_url,
        "OPENCLAW_FCC_AUTH_TOKEN": auth_token,
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "190000",
        "CLAUDE_ENABLE_STREAM_WATCHDOG": "0",
        "CLAUDE_ENABLE_BYTE_WATCHDOG": "0",
        "API_FORCE_IDLE_TIMEOUT": "0",
        "API_TIMEOUT_MS": "2147483647",
        "DISABLE_FEEDBACK_COMMAND": "1",
        "DISABLE_ERROR_REPORTING": "1",
    }


def build_openclaw_proxy_env(
    *,
    proxy_root_url: str,
    auth_token: str,
    base_env: Mapping[str, str],
) -> dict[str, str]:
    """Return the canonical environment for OpenClaw proxy sessions."""
    return client_environment(
        base_env,
        proxy_root_url=proxy_root_url,
        remove_prefixes=("ANTHROPIC_",),
        remove_keys=("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", HOST_MANAGED),
        updates=openclaw_proxy_values(proxy_root_url, auth_token),
    )
