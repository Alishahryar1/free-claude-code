"""NVIDIA NIM request and tool alias fixtures."""

from collections.abc import Mapping
from typing import Literal, overload

from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.history_replay import (
    ReplayOrigin,
    ReplayRecord,
    encode_replay,
)
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses.models import OpenAIResponsesRequest
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from tests.providers.request_factory import make_messages_request
from tests.providers.support import immediate_admission, make_provider_config


def tool(
    name: str, description: str, input_schema: Mapping[str, JsonValue]
) -> JsonObject:
    return {"name": name, "description": description, "input_schema": input_schema}


def make_request(model: str = "test-model", **overrides: object) -> MessagesRequest:
    _ = overrides.setdefault("stop_sequences", ["STOP"])
    return make_messages_request(model, **overrides)


def alias_provider() -> NvidiaNimProvider:
    return NvidiaNimProvider(
        make_provider_config(api_key="a", base_url="https://provider.invalid/v1"),
        admission=immediate_admission(max_attempts=4),
    )


@overload
def alias_request(
    wire: Literal["messages"] = "messages", *, reasoning_history: bool = False
) -> MessagesRequest: ...


@overload
def alias_request(
    wire: Literal["responses"], *, reasoning_history: bool = False
) -> OpenAIResponsesRequest: ...


def alias_request(
    wire: Literal["messages", "responses"] = "messages",
    *,
    reasoning_history: bool = False,
) -> MessagesRequest | OpenAIResponsesRequest:
    schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}, "type": {"type": "string"}},
        "required": ["pattern", "type"],
        "additionalProperties": False,
    }
    history = [{"role": "user", "content": "Search"}]
    if reasoning_history:
        carrier = encode_replay(
            ReplayRecord(
                ReplayOrigin(
                    "source", "chat", "https://source.invalid/v1", "a", "test"
                ),
                {
                    "reasoning_details": [
                        {
                            "type": "reasoning.text",
                            "text": "Need the tool.",
                            "index": 0,
                        }
                    ]
                },
            )
        )
        history = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Need the tool.",
                        "signature": carrier,
                    },
                    {
                        "type": "tool_use",
                        "name": "Grep",
                        "id": "prior",
                        "input": {"pattern": "needle", "type": "py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "prior",
                        "content": "result",
                    },
                ],
            },
        ]
    if wire == "messages":
        return make_request(
            system=None,
            messages=history,
            tools=[tool("Grep", "Search file contents", schema)],
        )
    return OpenAIResponsesRequest.model_validate(
        {
            "model": "test-model",
            "input": history,
            "tools": [{"type": "function", "name": "Grep", "parameters": schema}],
        }
    )
