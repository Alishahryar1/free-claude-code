"""NIM named reasoning across both supported ingress protocols."""

from typing import Literal

import pytest

from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from tests.provider_calls import provider_call
from tests.providers.history_support import history_harness, saved_reply
from tests.providers.test_nvidia_nim import _alias_provider, _alias_request


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    "policy,expected",
    [
        *((ReasoningPolicy(effort=effort), effort.value) for effort in ReasoningEffort),
        (ReasoningPolicy.off(), "none"),
        (ReasoningPolicy.on(), "high"),
        (ReasoningPolicy.on(budget_tokens=2048), "high"),
        (ReasoningPolicy.provider_default(), None),
    ],
)
async def test_named_effort_reaches_nim_without_numeric_budget(
    wire: Literal["messages", "responses"],
    policy: ReasoningPolicy,
    expected: str | None,
) -> None:
    def responder(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        body = bodies[-1]
        assert body.get("reasoning_effort") == expected
        assert "reasoning_budget" not in body
        assert "chat_template_kwargs" not in body
        return 200, [
            {
                "id": "response",
                "object": "chat.completion.chunk",
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Hello"},
                        "finish_reason": "stop",
                    }
                ],
            }
        ]

    async with history_harness(
        "chat", responder, chat_provider_factory=_alias_provider
    ) as (
        _,
        bodies,
        provider,
    ):
        request = _alias_request(wire)
        stream = (
            provider.stream_messages(
                request, provider_call(request.model, reasoning=policy)
            )
            if isinstance(request, MessagesRequest)
            else provider.stream_responses(
                request, provider_call(request.model, reasoning=policy)
            )
        )
        reply = await saved_reply(stream, wire)

    assert len(reply) > 0
    assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    "policy", [ReasoningPolicy.off(), ReasoningPolicy(effort=ReasoningEffort.MAX)]
)
async def test_unsupported_named_effort_is_not_silently_remapped(
    wire: Literal["messages", "responses"], policy: ReasoningPolicy
) -> None:
    def responder(bodies: object) -> tuple[int, dict[str, str]]:
        return 400, {
            "message": "reasoning_effort must be one of low, medium, high",
            "param": "reasoning_effort",
        }

    async with history_harness(
        "chat", responder, chat_provider_factory=_alias_provider
    ) as (
        _,
        bodies,
        provider,
    ):
        request = _alias_request(wire)
        with pytest.raises(ExecutionFailure, match="reasoning_effort"):
            stream = (
                provider.stream_messages(
                    request, provider_call(request.model, reasoning=policy)
                )
                if isinstance(request, MessagesRequest)
                else provider.stream_responses(
                    request, provider_call(request.model, reasoning=policy)
                )
            )
            await saved_reply(stream, wire)

    assert len(bodies) == 1
