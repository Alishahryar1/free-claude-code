"""Typed metadata owned by the Admin configuration boundary."""

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.settings import env_setting_default, settings_env_keys

_CATALOG_DEFAULT_ENV_KEYS = frozenset(
    key
    for descriptor in PROVIDER_CATALOG.values()
    for key in (
        descriptor.base_url_env,
        *(option.env for option in descriptor.options if option.default is not None),
    )
    if key
)

type FieldType = Literal[
    "text",
    "secret",
    "api_key_list",
    "number",
    "boolean",
    "model",
    "optional_model",
    "model_list",
    "select",
    "textarea",
]


@dataclass(frozen=True, slots=True)
class ConfigOptionSpec:
    """A persisted option value and its user-facing label."""

    value: str
    label: str


@dataclass(frozen=True, slots=True)
class ConfigSectionSpec:
    """A group of config fields rendered together in the Admin UI."""

    section_id: str
    label: str
    description: str
    advanced: bool = False


@dataclass(frozen=True, slots=True)
class ConfigFieldSpec:
    """Typed metadata for one env-backed Admin setting."""

    key: str
    label: str
    section_id: str
    field_type: FieldType = "text"
    provider_ids: tuple[str, ...] = ()
    options: tuple[str | ConfigOptionSpec, ...] = ()
    secret: bool = False
    advanced: bool = False
    restart_required: bool = False
    session_sensitive: bool = False
    description: str = ""
    credential_url: str | None = None

    def resolved_default(self) -> str | None:
        """Return the Settings-owned default or Admin-only fallback."""

        if not self.settings_backed:
            return None
        value = env_setting_default(self.key)
        if value is None or self.field_type == "api_key_list":
            return None
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, Enum):
            return str(value.value)
        return str(value)

    @property
    def settings_backed(self) -> bool:
        """Return whether a Settings value owns this env key."""

        return self.key in settings_env_keys()

    @property
    def nullable(self) -> bool:
        """Return whether Admin may explicitly remove this setting."""

        return (
            not self.settings_backed
            or self.resolved_default() is None
            # Removing a catalog-defaulted provider value restores that default.
            or self.key in _CATALOG_DEFAULT_ENV_KEYS
        )
