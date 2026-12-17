"""Per-model reasoning-effort vocabularies for NIM deployments.

NIM rejects some FCC effort values per model, and the rejection is opaque:
the deployment answers HTTP 200 and emits ``{"error":{"message":"Invalid
request"}}`` as the first SSE event, which the OpenAI SDK surfaces as
``openai.APIError`` mid-stream. That is distinct from a clean 400 carrying
an explicit vocabulary message, which stays a surfaced failure (see
``test_unsupported_named_effort_is_not_silently_remapped``).

The provider therefore (a) clamps efforts up front for models with a
verified vocabulary map, and (b) learns from opaque in-stream rejections:
the rejected value is remembered per model, the retry downgrades (or drops
the parameter for unknown deployments), and later requests clamp before
sending so known-bad values are never repeated.
"""

import httpx2
import openai
import pytest

from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.nvidia_nim.client import NvidiaNimChatBehavior
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.test_history_transports import _harness, _saved_reply
from tests.providers.test_nvidia_nim import _alias_provider

_QWEN = "qwen/qwen4-35b-a3b"
_KIMI = "moonshotai/kimi-k3.1-pro"
_NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def _in_stream_invalid_request() -> openai.APIError:
    """The opaque rejection NIM sends for a model-specific bad effort."""
    request = httpx2.Request("POST", _NIM_URL)
    return openai.APIError("Invalid request", request=request, body=None)


def _explicit_vocabulary_bad_request() -> openai.BadRequestError:
    """A clean 400 that names the accepted vocabulary; must stay surfaced."""
    request = httpx2.Request("POST", _NIM_URL)
    response = httpx2.Response(400, request=request)
    body: dict[str, object] = {
        "message": "reasoning_effort must be one of low, medium, high",
        "param": "reasoning_effort",
    }
    return openai.BadRequestError("Bad Request", response=response, body=body)


def _chunk() -> JsonObject:
    return {
        "id": "response",
        "object": "chat.completion.chunk",
        "model": "test-model",
        "choices": [
            {"index": 0, "delta": {"content": "Hello"}, "finish_reason": "stop"}
        ],
    }


# ── Static vocabulary clamping, end to end ───────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,effort,expected",
    [
        (_QWEN, ReasoningEffort.MAX, "xhigh"),
        (_QWEN, ReasoningEffort.MEDIUM, "high"),
        (_QWEN, ReasoningEffort.MINIMAL, "low"),
        (_QWEN, ReasoningEffort.HIGH, "high"),
        (_KIMI, ReasoningEffort.XHIGH, "max"),
        (_KIMI, ReasoningEffort.MAX, "max"),
        # Models without a verified map keep the client's intent.
        ("test-model", ReasoningEffort.MAX, "max"),
        ("test-model", ReasoningEffort.MEDIUM, "medium"),
    ],
)
async def test_effort_clamped_to_model_vocabulary(
    model: str, effort: ReasoningEffort, expected: str
) -> None:
    def responder(bodies: list[JsonObject]):
        assert bodies[-1].get("reasoning_effort") == expected
        return 200, [_chunk()]

    async with _harness("chat", responder, chat_provider_factory=_alias_provider) as (
        _,
        bodies,
        provider,
    ):
        request = make_messages_request(model)
        stream = provider.stream_messages(
            request,
            provider_call(request.model, reasoning=ReasoningPolicy(effort=effort)),
        )
        reply = await _saved_reply(stream, "messages")

    assert reply
    assert len(bodies) == 1


# ── Learning from opaque in-stream rejections ────────────────────────────


def test_unknown_model_rejection_drops_effort_and_learns() -> None:
    behavior = NvidiaNimChatBehavior()
    body = {"model": "nvidia/future-model", "reasoning_effort": "max", "messages": []}

    proposal = behavior.retry_request_body(_in_stream_invalid_request(), body)

    assert proposal is not None
    # No vocabulary known for this deployment: drop the parameter so NIM
    # applies its own default, which is valid by construction.
    assert "reasoning_effort" not in proposal.body
    assert behavior._rejected_efforts["nvidia/future-model"] == {"max"}

    # The same rejection again must not loop on the learned value.
    assert behavior.retry_request_body(_in_stream_invalid_request(), dict(body)) is None


def test_known_model_rejection_downgrades_via_vocabulary() -> None:
    behavior = NvidiaNimChatBehavior()
    body = {"model": _QWEN, "reasoning_effort": "max", "messages": []}

    proposal = behavior.retry_request_body(_in_stream_invalid_request(), body)

    assert proposal is not None
    assert proposal.body["reasoning_effort"] == "xhigh"


def test_explicit_vocabulary_bad_request_is_not_corrected() -> None:
    behavior = NvidiaNimChatBehavior()
    body = {"model": "test-model", "reasoning_effort": "max", "messages": []}

    assert behavior.retry_request_body(_explicit_vocabulary_bad_request(), body) is None


def test_rejections_without_effort_are_ignored() -> None:
    behavior = NvidiaNimChatBehavior()
    body = {"model": _QWEN, "messages": []}

    assert behavior.retry_request_body(_in_stream_invalid_request(), body) is None


# ── Learned clamping before sending ──────────────────────────────────────


def test_learned_rejection_is_clamped_before_send() -> None:
    behavior = NvidiaNimChatBehavior()
    behavior._rejected_efforts.setdefault("nvidia/future-model", set()).add("max")
    body = {"model": "nvidia/future-model", "reasoning_effort": "max", "messages": []}

    behavior.prepare_create_body(body)

    assert "reasoning_effort" not in body


def test_learned_rejection_downgrades_around_static_vocabulary() -> None:
    behavior = NvidiaNimChatBehavior()
    # Hypothetical deployment where the downgraded target also rejects.
    behavior._rejected_efforts.setdefault(_QWEN, set()).add("xhigh")
    body = {"model": _QWEN, "reasoning_effort": "xhigh", "messages": []}

    behavior.prepare_create_body(body)

    assert body["reasoning_effort"] == "high"


def test_unaffected_models_pass_through_untouched() -> None:
    behavior = NvidiaNimChatBehavior()
    body = {"model": "test-model", "reasoning_effort": "max", "messages": []}

    behavior.prepare_create_body(body)

    assert body["reasoning_effort"] == "max"
