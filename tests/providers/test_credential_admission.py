"""Selected credentials isolate recovery while sharing provider capacity."""

import asyncio

import httpx
import pytest

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.config.loader import settings_from_env
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers.admission import ProviderOperationKind
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.groq import GroqProvider
from free_claude_code.providers.recovery_errors import ProviderRecoveryExhausted
from free_claude_code.providers.runtime import ProviderRuntime
from tests.providers.admission_support import capture_bindings, capture_timers


@pytest.mark.asyncio
@pytest.mark.parametrize("protection", ["rate", "concurrency"])
@pytest.mark.parametrize("second_key", [1, 2])
async def test_models_and_credentials_share_capacity_and_limit_updates(
    protection: str, second_key: int
) -> None:
    settings = settings_from_env(
        {
            "GROQ_API_KEY": ["synthetic-first", "synthetic-second"],
            "PROVIDER_RATE_LIMIT": 1 if protection == "rate" else 1000,
            "PROVIDER_RATE_WINDOW": 60,
            "PROVIDER_MAX_CONCURRENCY": 1,
        }
    )
    registry = ProviderAdmissionRegistry(
        ProviderAdmissionLimits.from_settings(settings)
    )
    runtime = ProviderRuntime(settings, registry)
    pending = None
    first_attempt = second_attempt = None
    try:
        with capture_bindings("groq") as bindings:
            first = await runtime.resolve_provider("groq", 1)
            second = await runtime.resolve_provider("groq", second_key)
        assert isinstance(first, GroqProvider)
        assert isinstance(second, GroqProvider)
        assert (first is second) == (second_key == 1)
        assert len(bindings) == (1 if first is second else 2)
        first_execution = bindings[0].admission.start_execution(model="first")
        second_execution = bindings[-1].admission.start_execution(model="second")
        assert second_execution.api_key_number == second_key
        first_attempt = await first_execution.open_attempt(
            ProviderOperationKind.GENERATION
        )
        await first_attempt.accept()
        if protection == "rate":
            await first_attempt.aclose()
        pending = asyncio.create_task(
            second_execution.open_attempt(ProviderOperationKind.GENERATION)
        )
        await asyncio.sleep(0)
        assert not pending.done(), f"another model bypassed provider {protection}"
        registry.reconfigure(
            ProviderAdmissionLimits(1000, 60, 2, PROVIDER_MAX_ATTEMPTS_DEFAULT)
        )
        second_attempt = await asyncio.wait_for(pending, 1)
        await second_attempt.accept()
    finally:
        if pending is not None:
            _ = pending.cancel()
            outcomes = await asyncio.gather(pending, return_exceptions=True)
            if not isinstance(outcomes[0], BaseException):
                await outcomes[0].aclose()
        if second_attempt is not None:
            await second_attempt.aclose()
        if first_attempt is not None:
            await first_attempt.aclose()
        await runtime.cleanup()
        registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("new_first", ["synthetic-second", "replacement-first"])
@pytest.mark.parametrize("retry_after", ["60", "3600"])
async def test_recovery_follows_credentials_across_key_reorder_and_replacement(
    new_first: str,
    retry_after: str,
    traces: list[TraceFields],
) -> None:
    old_settings = settings_from_env(
        {
            "GROQ_API_KEY": ["synthetic-first", "synthetic-second"],
            "PROVIDER_RATE_LIMIT": 1000,
        }
    )
    new_settings = settings_from_env(
        {"GROQ_API_KEY": [new_first, "synthetic-first"], "PROVIDER_RATE_LIMIT": 1000}
    )
    registry = ProviderAdmissionRegistry(
        ProviderAdmissionLimits.from_settings(old_settings)
    )
    old_runtime = ProviderRuntime(old_settings, registry)
    new_runtime = ProviderRuntime(new_settings, registry)
    pending = None
    old_attempt = healthy_attempt = None
    try:
        with capture_bindings("groq") as bindings:
            assert isinstance(
                await old_runtime.resolve_provider("groq", 1), GroqProvider
            )
            assert isinstance(
                await new_runtime.resolve_provider("groq", 1), GroqProvider
            )
            assert isinstance(
                await new_runtime.resolve_provider("groq", 2), GroqProvider
            )
        old_first, healthy, same_credential = bindings
        assert old_first.controller is same_credential.controller
        assert old_first.controller is not healthy.controller
        moved = same_credential.admission.start_execution(model="model")
        async with await moved.open_attempt(
            ProviderOperationKind.GENERATION
        ) as attempt:
            await attempt.accept()
        moved.succeed()

        execution = old_first.admission.start_execution(model="model")
        old_attempt = await execution.open_attempt(ProviderOperationKind.GENERATION)
        response = httpx.Response(
            503,
            headers={"retry-after": retry_after},
            request=httpx.Request("POST", "https://provider.example"),
        )
        with capture_timers() as timers:
            await old_attempt.fail(
                httpx.HTTPStatusError(
                    "unavailable", request=response.request, response=response
                )
            )
            await old_attempt.aclose()
            execution.abandon()
        for event in ("provider.attempt.started", "provider.attempt.resolved"):
            assert [
                (row["execution_id"], row["api_key_number"])
                for row in traces
                if row["event"] == event
            ] == [(moved.execution_id, 2), (execution.execution_id, 1)]
        (timer,) = timers
        await old_runtime.cleanup()
        assert not timer.handle.cancelled()
        blocked = same_credential.admission.start_execution(model="model")
        same_route = blocked.open_attempt(ProviderOperationKind.GENERATION)
        if retry_after == "3600":
            with pytest.raises(ProviderRecoveryExhausted):
                await asyncio.wait_for(same_route, 1)
        else:
            pending = asyncio.create_task(same_route)
            await asyncio.sleep(0)
            assert not pending.done(), "moving a credential bypassed its recovery"
        assert blocked.attempts_started == 0
        healthy_attempt = await asyncio.wait_for(
            healthy.admission.start_execution(model="model").open_attempt(
                ProviderOperationKind.GENERATION
            ),
            1,
        )
        await healthy_attempt.accept()
    finally:
        if pending is not None:
            _ = pending.cancel()
            outcomes = await asyncio.gather(pending, return_exceptions=True)
            if not isinstance(outcomes[0], BaseException):
                await outcomes[0].aclose()
        if healthy_attempt is not None:
            await healthy_attempt.aclose()
        if old_attempt is not None:
            await old_attempt.aclose()
        await old_runtime.cleanup()
        await new_runtime.cleanup()
        registry.close()
