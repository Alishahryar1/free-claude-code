"""Installed Hermes launcher with a native managed provider overlay."""

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

from free_claude_code.harnesses.environment import (
    client_environment,
    require_unset_environment,
)
from free_claude_code.harnesses.launch import NativeCheck, PreparedLaunch
from free_claude_code.harnesses.resources import LaunchResources

from .hermes_config import HERMES_KEY_ENV_PREFIX, build_hermes_managed_config
from .runner import HarnessSpec, LaunchContext, launch_harness, version_at_least

_INSTALL_HINT = (
    "Install Hermes Agent from: https://hermes-agent.nousresearch.com/docs/installation"
)
_VERSION_PATTERN = re.compile(
    r"(?im)^\s*(?:Hermes Agent\s+)?v?(\d+)\.(\d+)\.(\d+)"
    r"(?:\+[0-9A-Za-z.-]+)?(?=$|[\s(])"
)
_NON_GATEWAY_FLAGS = frozenset({"-h", "--help", "-V", "--version"})
_VALUE_OPTIONS = frozenset(
    {
        "-p",
        "--profile",
        "-m",
        "--model",
        "--provider",
        "--reasoning",
        "-t",
        "--toolsets",
        "--in",
        "-s",
        "--skills",
        "--image",
        "--usage-file",
        "-z",
        "--oneshot",
        "-q",
        "--query",
        "--query-file",
        "-Q",
        "--cpu-profile",
    }
)
_MULTI_VALUE_OPTIONS = frozenset({"-r", "--resume", "-c", "--continue"})
_GATEWAY_COMMANDS = frozenset({"chat", "gateway", "cron", "kanban", "acp", "webapp"})
_SESSION_TITLE_STOP_WORDS = frozenset(
    {
        "chat",
        "model",
        "gateway",
        "setup",
        "whatsapp",
        "whatsapp-cloud",
        "login",
        "logout",
        "auth",
        "status",
        "cron",
        "doctor",
        "config",
        "pairing",
        "skills",
        "tools",
        "mcp",
        "sessions",
        "insights",
        "update",
        "uninstall",
        "profile",
        "dashboard",
        "serve",
        "desktop",
        "gui",
        "claw",
        "plugins",
        "security",
        "acp",
        "webhook",
        "peer",
        "memory",
        "dump",
        "debug",
        "backup",
        "import",
        "completion",
        "logs",
        "usage",
    }
)
_KNOWN_OPTIONS = _NON_GATEWAY_FLAGS | _VALUE_OPTIONS | _MULTI_VALUE_OPTIONS
_LONG_OPTIONS = tuple(
    sorted(option for option in _KNOWN_OPTIONS if option.startswith("--"))
)


def _canonical_option(name: str) -> str:
    """Resolve argparse's unambiguous long-option abbreviations (for example --mode)."""

    if name in _KNOWN_OPTIONS:
        return name
    if name.startswith("--"):
        matches = [option for option in _LONG_OPTIONS if option.startswith(name)]
        if len(matches) == 1:
            return matches[0]
    return name


def _requests_help(args: list[str]) -> bool:
    for arg in args:
        if arg == "--":
            return False
        name = arg.split("=", 1)[0]
        if name in {"-h", "--help"} or (
            name.startswith("--") and len(name) > 2 and "--help".startswith(name)
        ):
            return True
    return False


_WEBAPP_INFO_FLAGS = ("--status", "--sign-out", "--build-only")


def _requests_webapp_info(args: list[str]) -> bool:
    for arg in args:
        if arg == "--":
            return False
        name = arg.split("=", 1)[0]
        matches = [flag for flag in _WEBAPP_INFO_FLAGS if flag.startswith(name)]
        if name in _WEBAPP_INFO_FLAGS or (len(name) > 2 and len(matches) == 1):
            return True
    return False


_WEBAPP_OPTIONS = (
    "--host",
    "--port",
    "--no-open",
    "--skip-build",
    "--status",
    "--sign-out",
    "--build-only",
    "--help",
)


def _is_unambiguous_webapp_option(arg: str) -> bool:
    if arg in {"-h", "--help"}:
        return True
    name = arg.split("=", 1)[0]
    if not name.startswith("--"):
        return False
    if name in _WEBAPP_OPTIONS:
        return True
    if len(name) <= 2:
        return False
    webapp_matches = [option for option in _WEBAPP_OPTIONS if option.startswith(name)]
    top_level_matches = [option for option in _KNOWN_OPTIONS if option.startswith(name)]
    return len(webapp_matches) == 1 and len(top_level_matches) == 0


def _is_webapp_option(arg: str, following: list[str]) -> bool:
    if _is_unambiguous_webapp_option(arg):
        return True
    name = arg.split("=", 1)[0]
    if "=" in arg or not name.startswith("--") or len(name) <= 2:
        return False
    webapp_matches = [option for option in _WEBAPP_OPTIONS if option.startswith(name)]
    top_level_matches = [option for option in _KNOWN_OPTIONS if option.startswith(name)]
    if len(webapp_matches) != 1 or len(top_level_matches) == 0:
        return False
    return len(following) > 0 and _is_unambiguous_webapp_option(following[0])


def _may_start_gateway(args: list[str]) -> bool:
    """Whether this invocation can start Hermes's detached gateway.

    Hermes starts a gateway for default/chat sessions, one-shot prompts, resumed
    sessions, and the cron/kanban/ACP clients. Commands such as ``config`` or
    ``doctor`` do not need the managed overlay after they exit.
    """

    if any(arg.split("=", 1)[0] in _NON_GATEWAY_FLAGS for arg in args):
        return False
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return True
        name = _canonical_option(arg.split("=", 1)[0])
        if name in _NON_GATEWAY_FLAGS:
            return False
        if name in _VALUE_OPTIONS:
            index += 1 if "=" in arg else 2
            continue
        if name in _MULTI_VALUE_OPTIONS:
            index += 1
            if "=" in arg:
                continue
            while (
                index < len(args)
                and not args[index].startswith("-")
                and args[index] not in _SESSION_TITLE_STOP_WORDS
            ):
                if (
                    args[index] == "webapp"
                    and index + 1 < len(args)
                    and _is_webapp_option(args[index + 1], args[index + 2 :])
                ):
                    break
                index += 1
            continue
        if arg.startswith("-"):
            index += 1
            continue
        if arg not in _GATEWAY_COMMANDS:
            return False
        tail = args[index + 1 :]
        if _requests_help(tail):
            return False
        # Status only inspects the gateway, and stop only shuts it down. Neither
        # needs this invocation's overlay after the command returns.
        if arg == "gateway" and len(tail) > 0 and tail[0] in {"status", "stop"}:
            return False
        return not (arg == "webapp" and _requests_webapp_info(tail))
    return True


def _overlay_loaded(output: str, expected_provider: str) -> bool:
    lines = output.strip().splitlines()
    try:
        return bool(lines) and json.loads(lines[-1]) == expected_provider
    except json.JSONDecodeError:
        return False


def _configure(
    ctx: LaunchContext, args: list[str], files: LaunchResources
) -> PreparedLaunch:
    catalog = ctx.require_catalog()
    require_unset_environment(ctx.base_env, ("HERMES_MANAGED_DIR",))
    if os.name != "nt" and Path("/etc/hermes").exists():
        raise ValueError("An existing Hermes managed policy cannot be replaced by FCC.")
    managed = build_hermes_managed_config(
        catalog.models,
        default_model_id=catalog.default_model_id,
        proxy_root_url=ctx.proxy_root_url,
        nonce=ctx.launch_id,
    )
    path = files.write_json("config.yaml", managed.config)
    env = client_environment(
        ctx.base_env,
        proxy_root_url=ctx.proxy_root_url,
        remove_prefixes=(HERMES_KEY_ENV_PREFIX,),
        updates={
            "HERMES_MANAGED_DIR": str(path.parent),
            "HERMES_INFERENCE_PROVIDER": managed.provider_ref,
            "HERMES_INFERENCE_MODEL": managed.default_model,
            managed.key_env: ctx.auth_token,
        },
    )
    return PreparedLaunch(
        [ctx.binary_path, *args],
        env,
        NativeCheck(
            ("config", "get", "model.provider", "--json"),
            lambda output: _overlay_loaded(output, managed.provider_ref),
            "Could not activate the FCC Hermes managed provider.",
            timeout_seconds=15.0,
        ),
        on_started=files.retain if _may_start_gateway(args) else None,
    )


SPEC = HarnessSpec(
    binary_name="hermes",
    display_name="Hermes Agent",
    install_hint=_INSTALL_HINT,
    configure=_configure,
    catalog_view="responses",
    compatibility_check=NativeCheck(
        ("--version",),
        lambda output: version_at_least(output, _VERSION_PATTERN, (0, 22, 3)),
        "FCC requires Hermes 0.22.3 or newer.",
    ),
)


def launch(argv: Sequence[str] | None = None) -> None:
    launch_harness(SPEC, argv)
