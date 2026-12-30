from copy import deepcopy

from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.providers.openai_chat.request_policy import (
    OpenAIChatPostprocessor,
    OpenAIChatRequestPolicy,
    build_openai_chat_request_body,
)
from tests.wire_payload import (
    array_payload,
    object_array,
    object_payload,
    string_payload,
)

_POLICY = OpenAIChatRequestPolicy(
    provider_name="TEST",
    reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
)


def _request(name: str, *, continued: bool = False) -> MessagesRequest:
    messages: list[JsonObject] = [
        {"role": "user", "content": "Use the tool"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": name,
                    "input": {"value": "x"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": "done",
                }
            ],
        },
    ]
    if continued:
        messages.append({"role": "user", "content": "Continue"})
    return MessagesRequest.model_validate(
        {
            "model": "test-model",
            "messages": messages,
            "tools": [
                {
                    "name": name,
                    "description": "Long tool",
                    "input_schema": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                    },
                },
                {
                    "name": "safe_tool",
                    "description": "Safe tool",
                    "input_schema": {"type": "object"},
                },
            ],
            "tool_choice": {"type": "tool", "name": name},
        }
    )


def _body(
    request: MessagesRequest,
    *,
    postprocessors: tuple[OpenAIChatPostprocessor, ...] = (),
) -> JsonObject:
    return build_openai_chat_request_body(
        request,
        reasoning=ReasoningPolicy.provider_default(),
        policy=_POLICY,
        postprocessors=postprocessors,
    )


def test_chat_request_uses_one_alias_in_definition_choice_and_history() -> None:
    original = "mcp__long_server__" + "x" * 90
    request = _request(original)
    snapshot = request.model_dump()

    body = _body(request)

    tools = object_array(body["tools"])
    alias = string_payload(object_payload(tools[0]["function"])["name"])
    assert alias != original
    assert len(alias) <= 64
    assert object_payload(tools[1]["function"])["name"] == "safe_tool"
    assert body["tool_choice"] == {
        "type": "function",
        "function": {"name": alias},
    }
    messages = object_array(body["messages"])
    assistant = next(message for message in messages if message["role"] == "assistant")
    assert object_array(assistant["tool_calls"])[0]["function"] == {
        "name": alias,
        "arguments": '{"value": "x"}',
    }
    assert object_array(assistant["tool_calls"])[0]["id"] == "call_1"
    assert request.model_dump() == snapshot


def test_chat_name_encoding_runs_after_provider_postprocessors() -> None:
    original = "mcp__postprocessor_order__" + "x" * 80
    request = _request(original)
    observed: list[str] = []

    def observe_names(
        body: JsonObject, _request: MessagesRequest, _reasoning: ReasoningPolicy
    ) -> None:
        observed.append(
            string_payload(
                object_payload(object_array(body["tools"])[0]["function"])["name"]
            )
        )

    body = _body(request, postprocessors=(observe_names,))

    assert observed == [original]
    tool = object_array(body["tools"])[0]
    assert object_payload(tool["function"])["name"] != original


def test_chat_aliases_remain_stable_for_append_only_requests() -> None:
    original = "mcp__cache_stable__" + "x" * 90

    prefix_body = _body(_request(original))
    continued_body = _body(_request(original, continued=True))

    assert continued_body["tools"] == prefix_body["tools"]
    assert continued_body["tool_choice"] == prefix_body["tool_choice"]
    prefix_messages = object_array(prefix_body["messages"])
    assert (
        object_array(continued_body["messages"])[: len(prefix_messages)]
        == prefix_messages
    )


def test_chat_encoding_does_not_rewrite_unrelated_name_fields() -> None:
    original = "mcp__canonical_name_only__" + "x" * 80
    request = _request(original)
    request.extra_body = {"metadata": {"name": original}}
    policy = OpenAIChatRequestPolicy(
        provider_name="TEST",
        reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
        include_extra_body=True,
    )
    snapshot = deepcopy(request.extra_body)

    body = build_openai_chat_request_body(
        request,
        reasoning=ReasoningPolicy.provider_default(),
        policy=policy,
    )

    assert body["extra_body"] == snapshot
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        != original
    )
