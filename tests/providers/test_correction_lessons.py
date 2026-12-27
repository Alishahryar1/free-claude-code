"""What a rejection teaches a provider's memories, even when no attempt remains.

A rejection is upstream evidence: the memory it updates outlives the request
whether or not admission allows the corrected retry. Groq's reasoning
vocabulary is pinned the same way in ``test_groq_reasoning``.
"""

import json
from collections.abc import Callable

import pytest

from free_claude_code.config.provider_catalog import GROQ_DEFAULT_BASE
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.groq import GroqProvider
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.open_router import OpenRouterProvider
from tests.providers.groq_support import (
    BadRequest,
    send_chat,
    sent_output_caps,
    successful_stream,
)
from tests.providers.history_support import events_for, history_harness, saved_reply
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
    scripted_chat,
)
from tests.providers.test_readable_history_negotiation import readable_history

REJECTED = (400, {"type": "invalid_request_error", "message": "Rejected"})


@pytest.mark.asyncio
async def test_output_cap_is_learned_even_when_no_correction_remains() -> None:
    # The sixth rejection arrives when the request has used its five corrections.
    caps = [40_960 - index for index in range(6)]
    errors = [
        BadRequest(f"max_completion_tokens must be less than or equal to {cap}")
        for cap in caps
    ]
    async with scripted_chat(
        GroqProvider,
        make_provider_config(api_key="key", base_url=GROQ_DEFAULT_BASE),
        admission=immediate_admission(max_attempts=1),
    ) as (provider, create):
        create.side_effect = [*errors, successful_stream()]
        with pytest.raises(ExecutionFailure):
            await send_chat(provider)
        await send_chat(provider)

    assert sent_output_caps(create) == [64000, *caps]


def _chat(
    cache: HistoryModeCache, max_attempts: int
) -> Callable[[], OpenRouterProvider]:
    return lambda: OpenRouterProvider(
        make_provider_config(api_key="a", base_url="https://provider.invalid/v1"),
        admission=immediate_admission(max_attempts=max_attempts),
        history_cache=cache,
    )


def _thoughts(body: JsonObject) -> tuple[bool, bool]:
    serialized = json.dumps(body)
    return "Old" in serialized, "New" in serialized


@pytest.mark.asyncio
async def test_rejected_cached_history_mode_is_forgotten_when_every_mode_fails() -> (
    None
):
    cache = HistoryModeCache()

    # Two rejections teach the cache that this upstream wants no thoughts.
    async with history_harness(
        "chat",
        lambda bodies: REJECTED if len(bodies) < 3 else (200, events_for("chat")),
        chat_provider_factory=_chat(cache, 5),
    ) as (send, bodies, _):
        await saved_reply(send("messages", readable_history()), "messages")
    assert _thoughts(bodies[-1]) == (False, False)

    # The cached mode is rejected, and so is every other one.
    async with history_harness(
        "chat", lambda _bodies: REJECTED, chat_provider_factory=_chat(cache, 1)
    ) as (send, bodies, _):
        with pytest.raises(ExecutionFailure):
            await saved_reply(send("messages", readable_history()), "messages")
    assert [_thoughts(body) for body in bodies] == [
        (False, False),
        (True, True),
        (False, True),
    ]

    # The next request starts from every thought again.
    async with history_harness("chat", chat_provider_factory=_chat(cache, 1)) as (
        send,
        bodies,
        _,
    ):
        await saved_reply(send("messages", readable_history()), "messages")
    assert [_thoughts(body) for body in bodies] == [(True, True)]
