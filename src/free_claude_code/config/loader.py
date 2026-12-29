"""Canonical managed-config loading, precedence, provenance, and caching."""

import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from pydantic import AliasChoices, ValidationError

from free_claude_code.core.interprocess_lock import InterprocessFileLock

from .env_files import (
    ANTHROPIC_AUTH_TOKEN_ENV,
    FCC_CONFIG_SCHEMA_ENV,
    dotenv_values_from_file,
)
from .env_migrations import (
    CONFIG_SCHEMA_VERSION,
    atomic_write_managed_config,
    consolidate_managed_config,
)
from .errors import ConfigConflictError
from .model_refs import normalize_retired_model_settings
from .paths import config_lock_path, managed_env_path
from .provider_catalog import PROVIDER_CATALOG, ProviderDescriptor
from .provider_proxies import invalid_provider_proxy_keys
from .settings import (
    Settings,
    provider_option_defaults,
    settings_env_keys,
)


class InvalidConfigurationError(ValueError):
    """Effective configuration failed validation; the message names env keys."""


def format_validation_errors(exc: ValidationError) -> list[str]:
    """Return user-readable validation errors from a Pydantic exception."""

    errors: list[str] = []
    for error in exc.errors():
        path = error.get("loc", ())
        loc = _provider_env_key(path)
        if loc is None:
            loc = ".".join(str(part) for part in path)
        message = error.get("msg", "Invalid value")
        errors.append(f"{loc}: {message}" if loc != "" else message)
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


class ConfigSource(StrEnum):
    """Live owner of one effective setting value."""

    DEFAULT = "default"
    MANAGED = "managed_env"
    PROCESS = "process"


@dataclass(frozen=True, slots=True)
class SettingsSnapshot:
    """One validated settings model and the provenance of each env key."""

    settings: Settings
    sources: Mapping[str, ConfigSource]


@dataclass(frozen=True, slots=True)
class ManagedConfigSnapshot:
    """One disk/environment capture and its validated effective settings."""

    settings: Settings
    sources: Mapping[str, ConfigSource]
    managed: Mapping[str, str] = dataclass_field(repr=False)
    process: Mapping[str, str] = dataclass_field(repr=False)
    path: Path


class ManagedConfigStore:
    """Own initialization and coordinate fresh reads with atomic writes."""

    def __init__(self) -> None:
        self.path = managed_env_path()
        self._lock_path = config_lock_path()

    @contextmanager
    def _storage_lock(self) -> Generator[None]:
        lock = InterprocessFileLock(self._lock_path)
        if not lock.acquire(wait=True, timeout=10.0):
            raise TimeoutError(
                f"Could not acquire managed-config lock: {self._lock_path}"
            )
        try:
            yield
        finally:
            lock.release()

    def initialize(self, env: Mapping[str, str] | None = None) -> None:
        with self._storage_lock():
            _ = consolidate_managed_config(dict(os.environ if env is None else env))

    def _read_managed(self) -> dict[str, str]:
        if not self.path.is_file():
            raise ValueError(
                "Managed configuration is missing; initialize it before reading."
            )
        managed = dotenv_values_from_file(self.path)
        schema = managed.get(FCC_CONFIG_SCHEMA_ENV)
        if schema != CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"Managed config {self.path} uses unsupported schema {schema!r}; "
                f"initialize with a compatible FCC version (supports {CONFIG_SCHEMA_VERSION})."
            )
        return managed

    def read(self, env: Mapping[str, str] | None = None) -> ManagedConfigSnapshot:
        process = dict(os.environ if env is None else env)
        # Windows readers deny replacement while their file handles remain open.
        with self._storage_lock():
            managed = self._read_managed()
        try:
            snapshot = compose_settings_snapshot(managed, process)
        except ValidationError as exc:
            lines = "\n".join(f"  {line}" for line in format_validation_errors(exc))
            # from None: the raw error repeats each problem under internal paths.
            raise InvalidConfigurationError(
                f"Invalid FCC configuration:\n{lines}"
            ) from None
        return ManagedConfigSnapshot(
            snapshot.settings,
            snapshot.sources,
            MappingProxyType(managed),
            MappingProxyType(process),
            self.path,
        )

    def commit(
        self,
        values: Mapping[str, str],
        expected: ManagedConfigSnapshot | None = None,
    ) -> None:
        with self._storage_lock():
            managed = self._read_managed()
            if expected is not None and (
                managed != expected.managed
                or _process_overrides(os.environ)
                != _process_overrides(expected.process)
            ):
                raise ConfigConflictError(
                    "Configuration changed while saving. Reopen the modal before saving again."
                )
            _ = atomic_write_managed_config(values, path=self.path)

    def repair_invalid_provider_proxies(
        self,
        env: Mapping[str, str] | None = None,
    ) -> tuple[str, ...]:
        process = dict(os.environ if env is None else env)
        if not self.path.is_file():
            return ()
        with self._storage_lock():
            if not self.path.is_file():
                return ()
            managed = self._read_managed()
            removed = tuple(
                key
                for key in invalid_provider_proxy_keys(managed)
                if key not in process
            )
            if len(removed) > 0:
                for key in removed:
                    del managed[key]
                _ = atomic_write_managed_config(managed, path=self.path)
            return removed


def _provider_values(
    descriptor: ProviderDescriptor, env: Mapping[str, object]
) -> dict[str, object]:
    options = provider_option_defaults(descriptor)
    for option in descriptor.options:
        value = env.get(option.env)
        if isinstance(value, str) and value.strip() != "":
            options[option.name] = value.strip()
    return {
        "api_keys": env.get(descriptor.credential_env, ())
        if descriptor.credential_env not in (None, "")
        else (),
        "base_url": env.get(descriptor.base_url_env)
        if descriptor.base_url_env not in (None, "")
        else None,
        "proxy": env.get(descriptor.proxy_env)
        if descriptor.proxy_env not in (None, "")
        else None,
        "options": options,
    }


def settings_from_env(values: Mapping[str, object]) -> Settings:
    """Group one set of effective environment values before validation."""
    fields: dict[str, object] = {}
    for name, model_field in Settings.model_fields.items():
        if name == "providers":
            continue
        alias = model_field.validation_alias
        aliases = alias.choices if isinstance(alias, AliasChoices) else (alias,)
        selected = next(
            (key for key in aliases if isinstance(key, str) and key in values),
            None,
        )
        if selected is not None:
            fields[selected] = values[selected]
    fields["providers"] = {
        provider_id: _provider_values(descriptor, values)
        for provider_id, descriptor in PROVIDER_CATALOG.items()
    }
    return Settings.model_validate(fields)


def compose_settings_snapshot(
    managed: Mapping[str, str],
    env: Mapping[str, str],
) -> SettingsSnapshot:
    """Validate prospective managed values with live process precedence."""

    process = normalize_retired_model_settings(env, preserve_empty_overrides=True)
    managed = normalize_retired_model_settings(managed, preserve_empty_overrides=False)
    recognized = settings_env_keys()
    values: dict[str, str] = {
        key: value for key, value in managed.items() if key in recognized
    }
    sources = dict.fromkeys(recognized, ConfigSource.DEFAULT)
    sources.update(dict.fromkeys(values, ConfigSource.MANAGED))

    for key in recognized:
        if key not in process:
            continue
        # Servers and independently opened clients share the managed token/default.
        if key == ANTHROPIC_AUTH_TOKEN_ENV:
            continue
        values[key] = process[key]
        sources[key] = ConfigSource.PROCESS

    settings = settings_from_env(values)
    return SettingsSnapshot(
        settings=settings,
        sources=MappingProxyType(sources),
    )


def _process_overrides(env: Mapping[str, str]) -> dict[str, str]:
    normalized = normalize_retired_model_settings(env, preserve_empty_overrides=True)
    keys = settings_env_keys() - {ANTHROPIC_AUTH_TOKEN_ENV}
    return {key: normalized[key] for key in keys & normalized.keys()}


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached settings model."""

    store = ManagedConfigStore()
    store.initialize()
    return store.read().settings


def clear_settings_cache() -> None:
    """Discard the runtime Settings cache after a committed configuration change."""

    get_settings.cache_clear()
