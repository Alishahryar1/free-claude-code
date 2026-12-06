"""Settings-backed Admin config validation."""

from collections.abc import Mapping

from pydantic import ValidationError

from free_claude_code.config.loader import compose_settings_snapshot
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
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


def format_validation_errors(exc: ValidationError) -> list[str]:
    """Return user-readable validation errors from a Pydantic exception."""

    errors: list[str] = []
    for error in exc.errors():
        loc = _provider_env_key(error.get("loc", ())) or ".".join(
            str(part) for part in error.get("loc", ())
        )
        message = error.get("msg", "Invalid value")
        errors.append(f"{loc}: {message}" if loc else message)
    # A shared env key (ZAI_API_KEY) fails once per provider it sets.
    return list(dict.fromkeys(errors))


def _provider_env_key(loc: tuple[int | str, ...]) -> str | None:
    """Name the env key behind a ("providers", id, field, ...) error location."""

    if len(loc) < 3 or loc[0] != "providers":
        return None
    descriptor = PROVIDER_CATALOG.get(str(loc[1]))
    if descriptor is None:
        return None
    field = loc[2]
    if field == "options" and len(loc) > 3:
        return next(
            (option.env for option in descriptor.options if option.name == loc[3]),
            None,
        )
    return {
        "api_keys": descriptor.credential_env,
        "base_url": descriptor.base_url_env,
        "proxy": descriptor.proxy_env,
    }.get(str(field))
