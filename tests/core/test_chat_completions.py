"""Chat client requests keep their native contract at each destination."""

from collections.abc import Callable
from copy import deepcopy

import pytest

from free_claude_code.core.chat_completions.request import (
    ChatConversionError,
    ChatRequest,
    chat_messages_body,
    chat_responses_body,
)
from free_claude_code.core.gemini.native_request import chat_to_gemini
from free_claude_code.core.json_types import JsonObject
from tests.wire_payload import object_array, object_payload


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({}, None),
        ({"max_tokens": 12}, 12),
        ({"max_tokens": 12, "max_completion_tokens": None}, 12),
        ({"max_tokens": 12, "max_completion_tokens": 34}, 34),
    ],
)
def test_chat_output_limit_across_translations(
    limits: JsonObject, expected: int | None
) -> None:
    request = ChatRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "hello"}], **limits}
    )
    assert chat_messages_body(request)["max_tokens"] == (
        4096 if expected is None else expected
    )
    assert chat_responses_body(request).get("max_output_tokens") == expected
    assert (
        object_payload(chat_to_gemini(request)["generationConfig"]).get(
            "maxOutputTokens"
        )
        == expected
    )


def test_chat_preserves_native_fields_and_nulls() -> None:
    body = {
        "model": "model",
        "messages": [
            {"role": "developer", "content": "rules"},
            {"role": "user", "content": "hello"},
        ],
        "stream": True,
        "temperature": None,
        "logprobs": True,
        "metadata": {"tag": "native"},
        "provider_option": {"enabled": True},
    }
    assert ChatRequest.model_validate(body).body() == body


@pytest.mark.parametrize("position", [{}, {"index": 0}, {"index": 57}])
@pytest.mark.parametrize("destination", [chat_messages_body, chat_responses_body])
def test_chat_tool_history_and_thinking_survive_conversion(
    destination: Callable[[ChatRequest], JsonObject],
    position: JsonObject,
) -> None:
    body = {
        "model": "model",
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "read"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "Need the file",
                "tool_calls": [
                    {
                        **position,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path":"a"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "contents"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "read", "parameters": {"type": "object"}},
            }
        ],
        "tool_choice": "required",
        "max_completion_tokens": 200,
    }
    original = deepcopy(body)
    request = ChatRequest.model_validate(body)
    result = destination(request)
    assert request.body() == body == original
    assert "Need the file" in str(result)
    assert "contents" in str(result)
    assert "call_1" in str(result)
    assert result["model"] == "model"


@pytest.mark.parametrize(
    "metadata",
    [
        {"index": -1},
        {"index": True},
        {"index": 1.0},
        {"index": "0"},
        {"index": None},
        {"index": 0, "extra": True},
    ],
)
def test_translated_chat_rejects_invalid_tool_call_metadata(
    metadata: JsonObject,
) -> None:
    call: JsonObject = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "read", "arguments": "{}"},
        **metadata,
    }
    request = ChatRequest(
        model="model", messages=[{"role": "assistant", "tool_calls": [call]}]
    )
    with pytest.raises(ChatConversionError, match="Unsupported tool call metadata"):
        _ = chat_messages_body(request)


@pytest.mark.parametrize("destination", [chat_messages_body, chat_responses_body])
def test_translated_chat_rejects_unrepresentable_options(
    destination: Callable[[ChatRequest], JsonObject],
) -> None:
    with pytest.raises(ChatConversionError, match="logprobs"):
        _ = destination(
            ChatRequest(
                model="model",
                messages=[{"role": "user", "content": "hi"}],
                logprobs=True,
            )
        )


def test_rich_tool_output_uses_responses_input_part_types() -> None:
    request = ChatRequest(
        model="model",
        messages=[
            {
                "role": "tool",
                "tool_call_id": "call",
                "content": [
                    {"type": "text", "text": "result"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA=="},
                    },
                ],
            }
        ],
    )
    body: JsonObject = chat_responses_body(request)
    output = object_array(body["input"])[0]["output"]
    assert output == [
        {"type": "input_text", "text": "result"},
        {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
    ]


@pytest.mark.parametrize("destination", [chat_messages_body, chat_responses_body])
def test_cross_protocol_stream_options_cannot_be_silently_discarded(
    destination: Callable[[ChatRequest], JsonObject],
) -> None:
    request = ChatRequest(
        model="model",
        messages=[{"role": "user", "content": "hello"}],
        stream_options={"include_obfuscation": False},
    )
    with pytest.raises(ChatConversionError, match="stream_options"):
        _ = destination(request)


@pytest.mark.parametrize("destination", [chat_messages_body, chat_responses_body])
def test_nullable_chat_assistant_fields_are_absent_in_translation(
    destination: Callable[[ChatRequest], JsonObject],
) -> None:
    request = ChatRequest(
        model="model",
        messages=[
            {
                "role": "assistant",
                "content": "answer",
                "tool_calls": None,
                "function_call": None,
                "refusal": None,
                "audio": None,
            },
            {"role": "user", "content": "next"},
        ],
    )
    assert len(destination(request)) > 0


@pytest.mark.parametrize(
    "destination", [chat_messages_body, chat_responses_body, chat_to_gemini]
)
def test_allowed_tools_rejects_unsupported_translation_clearly(
    destination: Callable[[ChatRequest], JsonObject],
) -> None:
    request = ChatRequest(
        model="model",
        messages=[{"role": "user", "content": "hello"}],
        tool_choice={
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "auto",
                "tools": [{"type": "function", "function": {"name": "read"}}],
            },
        },
    )
    with pytest.raises(ChatConversionError, match="tool_choice"):
        _ = destination(request)


_OPENAI_HINTS: JsonObject = {
    "prompt_cache_key": "session",
    "prompt_cache_retention": "in_memory",
    "safety_identifier": "person",
    "user": "person",
}


@pytest.mark.parametrize("destination", [chat_messages_body, chat_to_gemini])
def test_openai_request_hints_are_omitted_on_other_protocols(
    destination: Callable[[ChatRequest], JsonObject],
) -> None:
    plain: JsonObject = {
        "model": "model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    hinted = ChatRequest.model_validate({**plain, **_OPENAI_HINTS})
    assert destination(hinted) == destination(ChatRequest.model_validate(plain))


def test_openai_request_hints_reach_responses() -> None:
    result = chat_responses_body(
        ChatRequest.model_validate(
            {
                "model": "model",
                "messages": [{"role": "user", "content": "hello"}],
                **_OPENAI_HINTS,
            }
        )
    )
    assert {key: result.get(key) for key in _OPENAI_HINTS} == _OPENAI_HINTS


@pytest.mark.parametrize("destination", [chat_messages_body, chat_to_gemini])
def test_refusal_history_keeps_its_text_across_other_protocols(
    destination: Callable[[ChatRequest], JsonObject],
) -> None:
    request = ChatRequest(
        model="model",
        messages=[
            {"role": "assistant", "content": None, "refusal": "I cannot do that."},
            {"role": "user", "content": "A different task"},
        ],
    )
    result = destination(request)
    if destination is chat_messages_body:
        assert object_array(result["messages"])[0]["content"] == [
            {"type": "text", "text": "I cannot do that."}
        ]
    else:
        assert object_array(result["contents"])[0]["parts"] == [
            {"text": "I cannot do that."}
        ]
