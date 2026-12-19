"""Native Google requests preserve Parts and do not parse text tags."""

import pytest

from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiConversionError
from free_claude_code.core.gemini.native_request import (
    chat_to_gemini,
    responses_to_gemini,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from tests.wire_payload import object_array, object_payload


def test_chat_to_gemini_keeps_thoughts_typed_and_tool_ids() -> None:
    request = ChatRequest(
        model="models/model",
        messages=[
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": "<thought>literal answer</thought>",
                "reasoning_content": "actual thought",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "file"},
        ],
    )
    body: JsonObject = chat_to_gemini(request)
    parts = object_array(object_array(body["contents"])[1]["parts"])
    assert parts[:2] == [
        {"text": "actual thought", "thought": True},
        {"text": "<thought>literal answer</thought>"},
    ]
    assert parts[2]["functionCall"] == {"id": "call_1", "name": "read", "args": {}}
    assert (
        object_payload(
            object_array(object_array(body["contents"])[2]["parts"])[0][
                "functionResponse"
            ]
        )["id"]
        == "call_1"
    )


def test_messages_auto_choice_without_tools_has_no_function_config() -> None:
    from free_claude_code.core.anthropic.models import MessagesRequest
    from free_claude_code.core.gemini.native_request import messages_to_gemini

    request = MessagesRequest(
        model="model",
        messages=[{"role": "user", "content": "hello"}],
        tool_choice={"type": "auto"},
    )
    assert "toolConfig" not in messages_to_gemini(request)


def test_messages_object_tool_result_retains_complete_value() -> None:
    from free_claude_code.core.anthropic.models import MessagesRequest
    from free_claude_code.core.gemini.native_request import messages_to_gemini

    request = MessagesRequest(
        model="model",
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call", "name": "read", "input": {}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call",
                        "content": {"count": 3, "nested": {"ok": True}},
                    }
                ],
            },
        ],
    )
    result = messages_to_gemini(request)
    turn = object_array(result["contents"])[-1]
    part = object_array(turn["parts"])[0]
    function = object_payload(part["functionResponse"])
    assert object_payload(function["response"])["output"] == {
        "count": 3,
        "nested": {"ok": True},
    }


def test_messages_tool_result_and_followup_remain_distinct_turns() -> None:
    from free_claude_code.core.anthropic.models import MessagesRequest
    from free_claude_code.core.gemini.native_request import messages_to_gemini

    request = MessagesRequest(
        model="model",
        messages=[
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call",
                        "name": "echo",
                        "input": {"value": "FCC_RESUME"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call",
                        "content": "FCC_RESUME",
                    },
                ],
            },
            {"role": "user", "content": "Reply exactly OK without calling tools."},
        ],
    )
    body: JsonObject = messages_to_gemini(request)
    contents = object_array(body["contents"])
    assert contents[-2:] == [
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call",
                        "name": "echo",
                        "response": {"output": "FCC_RESUME"},
                    }
                }
            ],
        },
        {
            "role": "user",
            "parts": [{"text": "Reply exactly OK without calling tools."}],
        },
    ]


def test_gemini_25_effort_uses_supported_numeric_budget() -> None:
    from free_claude_code.core.gemini.native_request import apply_reasoning
    from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy

    for model in ("gemini-2.5-flash", "models/gemini-2.5-pro", "gemini-2.5-flash-lite"):
        for effort in ReasoningEffort:
            body: JsonObject = {"model": model}
            apply_reasoning(body, ReasoningPolicy.on(effort=effort))
            assert object_payload(body["generationConfig"])["thinkingConfig"] == {
                "includeThoughts": True,
                "thinkingBudget": effort.budget_tokens,
            }


def test_messages_strict_tool_guarantee_is_rejected_for_gemini() -> None:
    from free_claude_code.core.anthropic.models import MessagesRequest
    from free_claude_code.core.gemini.native_request import messages_to_gemini

    request = MessagesRequest(
        model="model",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"name": "read", "input_schema": {"type": "object"}, "strict": True}],
    )
    with pytest.raises(ValueError, match="strict"):
        _ = messages_to_gemini(request)


def test_messages_noop_context_management_keeps_claude_code_compatible() -> None:
    from free_claude_code.core.anthropic.models import MessagesRequest
    from free_claude_code.core.gemini.native_request import messages_to_gemini

    request = MessagesRequest(
        model="model",
        messages=[{"role": "user", "content": "hello"}],
        context_management={
            "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
        },
    )
    result = messages_to_gemini(request)
    assert result["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]
    assert "context_management" not in result


def test_responses_openai_request_hints_are_omitted() -> None:
    plain = {"model": "gemini-2.5-flash", "input": "hello"}
    hinted = OpenAIResponsesRequest.model_validate(
        {
            **plain,
            "prompt_cache_key": "session",
            "prompt_cache_retention": "24h",
            "safety_identifier": "person",
            "user": "person",
        }
    )
    assert responses_to_gemini(hinted) == responses_to_gemini(
        OpenAIResponsesRequest.model_validate(plain)
    )

    bad_request = OpenAIResponsesRequest.model_validate(
        {
            "model": "gemini-2.5-flash",
            "input": "hello",
            "unsupported_future_field": True,
        }
    )
    with pytest.raises(GeminiConversionError, match="unsupported_future_field"):
        _ = responses_to_gemini(bad_request)
