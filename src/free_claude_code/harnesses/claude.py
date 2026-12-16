"""Shared Claude Code environment policy for FCC client surfaces."""

from collections.abc import Mapping

from free_claude_code.harnesses.environment import client_environment

LEGACY_CLAUDE_AUTO_COMPACT_WINDOW = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"
LEGACY_CLAUDE_AUTO_COMPACT_VALUE = "190000"
CLAUDE_BINARY_NAME = "claude"
# Claude drops host-managed credentials from background agents; FCC wrote it before.
HOST_MANAGED = "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST"


def claude_proxy_values(proxy_root_url: str, auth_token: str) -> dict[str, str]:
    """Settings shared by launched Claude sessions and IDE integrations."""
    return {
        "ANTHROPIC_BASE_URL": proxy_root_url,
        "ANTHROPIC_AUTH_TOKEN": auth_token,
        "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1",
        "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
        # Keep Claude waiting while FCC handles provider recovery.
        "CLAUDE_ENABLE_STREAM_WATCHDOG": "0",
        "CLAUDE_ENABLE_BYTE_WATCHDOG": "0",
        "API_FORCE_IDLE_TIMEOUT": "0",
        # Zero retains Claude's 5-minute non-streaming timeout. Use its timer cap.
        "API_TIMEOUT_MS": "2147483647",
        "DISABLE_FEEDBACK_COMMAND": "1",
        "DISABLE_ERROR_REPORTING": "1",
    }


def claude_ide_values(proxy_root_url: str, auth_token: str) -> dict[str, str]:
    """Replace the server review opt-out older FCC versions saved in IDE settings."""
    return {
        **claude_proxy_values(proxy_root_url, auth_token),
        "CLAUDE_CODE_AUTO_MODE_SERVER": "1",
    }


def build_claude_proxy_env(
    *,
    proxy_root_url: str,
    auth_token: str,
    base_env: Mapping[str, str],
) -> dict[str, str]:
    """Return the canonical environment for Claude Code proxy sessions."""

    # Claude's aggregate traffic flag also suppresses gateway model discovery.
    env = client_environment(
        base_env,
        proxy_root_url=proxy_root_url,
        remove_prefixes=("ANTHROPIC_",),
        remove_keys=("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", HOST_MANAGED),
        updates=claude_proxy_values(proxy_root_url, auth_token),
    )
    if env.get(LEGACY_CLAUDE_AUTO_COMPACT_WINDOW) == LEGACY_CLAUDE_AUTO_COMPACT_VALUE:
        env.pop(LEGACY_CLAUDE_AUTO_COMPACT_WINDOW)
    return env
