"""Installed Claude launcher: native command handling with an FCC connection."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from free_claude_code.harnesses.claude import CLAUDE_BINARY_NAME, build_claude_proxy_env
from free_claude_code.harnesses.config_file import read_json
from free_claude_code.harnesses.launch import PreparedLaunch
from free_claude_code.harnesses.resources import LaunchResources

from .runner import HarnessSpec, LaunchContext, LaunchError, launch_harness

# Claude applies settings-file env over FCC's, so these send requests elsewhere.
_PROVIDER_SWITCHES = {
    f"CLAUDE_CODE_USE_{name}"
    for name in (
        "BEDROCK",
        "VERTEX",
        "FOUNDRY",
        "ANTHROPIC_AWS",
        "ANTHROPIC_GOOGLE_CLOUD",
        "MANTLE",
        "GATEWAY",
    )
}


def _routes_requests(key: str) -> bool:
    key = key.upper()
    return key.startswith("ANTHROPIC_") or key in _PROVIDER_SWITCHES


def _bypassing_settings(base_env: Mapping[str, str]) -> list[str]:
    directory = base_env.get("CLAUDE_CONFIG_DIR")
    config = Path(directory) if directory not in (None, "") else Path.home() / ".claude"
    project = Path.cwd() / ".claude"
    found = []
    for path in dict.fromkeys(
        (
            config / "settings.json",
            project / "settings.json",
            project / "settings.local.json",
        )
    ):
        try:
            document = read_json(path)
        except OSError, ValueError:
            continue  # Claude ignores a missing or invalid settings file too.
        env = document.get("env") if isinstance(document, dict) else None
        if isinstance(env, dict):
            keys = [key for key in env if _routes_requests(key)]
            if len(keys) > 0:
                found.append(f"{path}: {', '.join(keys)}")
    return found


def _configure(
    ctx: LaunchContext, args: list[str], _files: LaunchResources
) -> PreparedLaunch:
    if len(found := _bypassing_settings(ctx.base_env)) > 0:
        raise LaunchError(
            "Claude Code settings would send requests past Free Claude Code. "
            'Remove these keys from the "env" block, then run fcc-claude again:\n  '
            + "\n  ".join(found)
        )
    return PreparedLaunch(
        [ctx.binary_path, *args],
        build_claude_proxy_env(
            proxy_root_url=ctx.proxy_root_url,
            auth_token=ctx.auth_token,
            base_env=ctx.base_env,
            launch_id=ctx.launch_id,
        ),
    )


SPEC = HarnessSpec(
    binary_name=CLAUDE_BINARY_NAME,
    display_name="Claude Code",
    install_hint="Install Claude Code with: npm install -g @anthropic-ai/claude-code",
    configure=_configure,
)


def launch(argv: Sequence[str] | None = None) -> None:
    launch_harness(SPEC, argv)
