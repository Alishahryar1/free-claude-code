"""Settings-backed Admin config validation."""

from collections.abc import Mapping

from pydantic import ValidationError

from free_claude_code.config.loader import (
    compose_settings_snapshot,
    format_validation_errors,
)
from free_claude_code.config.settings import Settings


def settings_from_values(
    values: Mapping[str, str],
    process: Mapping[str, str],
) -> tuple[Settings | None, list[str]]:
    """Build the prospective Settings snapshot without reading dotenv files."""

    try:
        return compose_settings_snapshot(values, process).settings, []
    except ValidationError as exc:
        return None, format_validation_errors(exc)
