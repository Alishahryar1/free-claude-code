"""Validated capacity policy, independent of clients and controller lifetime."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from free_claude_code.config.constants import (
    PROVIDER_AUTO_RECOVERY_ATTEMPTS,
    PROVIDER_AUTO_RECOVERY_DELAY,
    PROVIDER_AUTO_RECOVERY_MAX_DELAY,
    PROVIDER_RECOVERY_BASE_DELAY_DEFAULT,
    PROVIDER_RECOVERY_JITTER_DEFAULT,
    PROVIDER_RECOVERY_MAX_DELAY_DEFAULT,
)

if TYPE_CHECKING:
    from free_claude_code.config.settings import Settings


@dataclass(frozen=True, slots=True)
class ProviderAdmissionLimits:
    rate_limit: int
    rate_window: float
    max_concurrency: int
    max_attempts: int
    base_delay: float = PROVIDER_RECOVERY_BASE_DELAY_DEFAULT
    max_delay: float = PROVIDER_RECOVERY_MAX_DELAY_DEFAULT
    jitter: float = PROVIDER_RECOVERY_JITTER_DEFAULT
    nim_session_fair_scheduler: bool = False

    def __post_init__(self) -> None:
        for name in ("rate_limit", "max_concurrency", "max_attempts"):
            value: object = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.rate_window) or self.rate_window <= 0:
            raise ValueError("rate_window must be finite and > 0")
        if not math.isfinite(self.base_delay) or self.base_delay < 0:
            raise ValueError("base_delay must be finite and >= 0")
        if not math.isfinite(self.max_delay) or self.max_delay < self.base_delay:
            raise ValueError("max_delay must be finite and >= base_delay")
        if not math.isfinite(self.jitter) or self.jitter < 0:
            raise ValueError("jitter must be finite and >= 0")

    @classmethod
    def from_settings(cls, settings: Settings) -> ProviderAdmissionLimits:
        if settings.provider_auto_recovery:
            return cls(
                settings.provider_rate_limit,
                settings.provider_rate_window,
                settings.provider_max_concurrency,
                min(
                    settings.provider_max_attempts,
                    PROVIDER_AUTO_RECOVERY_ATTEMPTS,
                ),
                base_delay=PROVIDER_AUTO_RECOVERY_DELAY,
                max_delay=PROVIDER_AUTO_RECOVERY_MAX_DELAY,
                jitter=0,
                nim_session_fair_scheduler=settings.nim_session_fair_scheduler,
            )
        return cls(
            settings.provider_rate_limit,
            settings.provider_rate_window,
            settings.provider_max_concurrency,
            settings.provider_max_attempts,
            nim_session_fair_scheduler=settings.nim_session_fair_scheduler,
        )
