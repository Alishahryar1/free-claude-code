"""Installed OpenClaw launcher with process-local FCC configuration."""

import re
from collections.abc import Sequence

from free_claude_code.harnesses.launch import NativeCheck, PreparedLaunch
from free_claude_code.harnesses.resources import LaunchResources

from .openclaw_config import build_openclaw_config
from .runner import HarnessSpec, LaunchContext, launch_harness, version_at_least

_VERSION_PATTERN = re.compile(
    r"(?m)^\s*(?:openclaw(?:\s+version)?\s+|v)?"
    r"(\d+)\.(\d+)\.(\d+)(?:\+[0-9A-Za-z.-]+)?\s*$"
)


def _configure(
    ctx: LaunchContext, args: list[str], files: LaunchResources
) -> PreparedLaunch:
    catalog = ctx.require_catalog()
    config = build_openclaw_config(
        catalog.models,
        default_model_id=catalog.default_model_id,
        proxy_root_url=ctx.proxy_root_url,
    )
    path = files.write_json("openclaw.json", config.file)
    return PreparedLaunch(
        [ctx.binary_path, *args],
        client_environment(
            ctx.base_env,
            proxy_root_url=ctx.proxy_root_url,
            remove_prefixes=("FCC_OPENCLAW_",),
            updates={
                "OPENCLAW_CONFIG": str(path),
                "OPENCLAW_CONFIG_CONTENT": config.overlay,
            },
        ),
    )


SPEC = HarnessSpec(
    binary_name="openclaw-desktop",
    display_name="OpenClaw",
    install_hint="Install OpenClaw from: https://github.com/opencawl/openclaw",
    configure=_configure,
    catalog_view="responses",
    compatibility_check=NativeCheck(
        ("--version",),
        lambda output: version_at_least(output, _VERSION_PATTERN, (1, 0, 0)),
        "FCC requires OpenClaw 1.0.0 or newer.",
    ),
)


def launch(argv: Sequence[str] | None = None) -> None:
    launch_harness(SPEC, argv)
