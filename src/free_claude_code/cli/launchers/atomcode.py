"""Installed AtomCode launcher with a process-local config file."""

import re
from collections.abc import Sequence
from pathlib import Path

from free_claude_code.harnesses.environment import client_environment
from free_claude_code.harnesses.launch import NativeCheck, PreparedLaunch
from free_claude_code.harnesses.resources import LaunchResources

from .atomcode_config import ATOMCODE_API_KEY_ENV, build_atomcode_config
from .runner import HarnessSpec, LaunchContext, launch_harness, version_at_least

_VERSION_PATTERN = re.compile(r"(?m)^\s*atomcode\s+v?(\d+)\.(\d+)\.(\d+)\b")


def _native_config_path(ctx: LaunchContext) -> Path:
    # Not trimmed: AtomCode uses any non-empty value as it is.
    home = ctx.base_env.get("ATOMCODE_HOME", "")
    return (Path(home) if home != "" else Path.home() / ".atomcode") / "config.toml"


def _configure(
    ctx: LaunchContext, args: list[str], files: LaunchResources
) -> PreparedLaunch:
    catalog = ctx.require_catalog()
    path = files.write_text(
        "config.toml",
        build_atomcode_config(
            _native_config_path(ctx),
            catalog.models,
            default_model_id=catalog.default_model_id,
            proxy_root_url=ctx.proxy_root_url,
        ),
    )
    return PreparedLaunch(
        [ctx.binary_path, "--config", str(path), *args],
        client_environment(
            ctx.base_env,
            proxy_root_url=ctx.proxy_root_url,
            remove_prefixes=("FCC_ATOMCODE_",),
            updates={ATOMCODE_API_KEY_ENV: ctx.auth_token},
        ),
    )


SPEC = HarnessSpec(
    binary_name="atomcode",
    display_name="AtomCode",
    install_hint="Install AtomCode from: https://atomcode.atomgit.com/",
    configure=_configure,
    catalog_view="responses",
    compatibility_check=NativeCheck(
        ("--version",),
        lambda output: version_at_least(output, _VERSION_PATTERN, (5, 3, 1)),
        "FCC requires AtomCode 5.3.1 or newer.",
    ),
)


def launch(argv: Sequence[str] | None = None) -> None:
    launch_harness(SPEC, argv)
