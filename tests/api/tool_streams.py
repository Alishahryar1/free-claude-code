"""Messages and Responses tool events used in streaming tests."""

import json
from collections.abc import AsyncIterator, Mapping, Sequence

from free_claude_code.api.response_streams import (
    ManagedStreamingResponse,
    anthropic_sse_streaming_response,
    openai_responses_sse_streaming_response,
)
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.stream_output import StreamOutput
from tests.api.asgi_support import json_error


def stream_start(wire: str) -> tuple[str, JsonObject]:
    if wire == "messages":
        return "message_start", {
            "message": {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "test",
                "content": [],
            }
        }
    return "response.created", {
        "response": {
            "id": "resp_test",
            "object": "response",
            "status": "in_progress",
            "output": [],
        }
    }


def function_call_item(index: int, arguments: str = '{"path":"x"}') -> JsonObject:
    return {
        "id": f"fc_{index}",
        "type": "function_call",
        "call_id": f"call_{index}",
        "name": "read",
        "arguments": arguments,
        "status": "completed",
    }


def tool_call_events(
    wire: str, index: int = 0, arguments: str = '{"path":"x"}'
) -> list[tuple[str, JsonObject]]:
    if wire == "messages":
        return [
            (
                "content_block_start",
                {
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": f"call_{index}",
                        "name": "read",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": arguments},
                },
            ),
            ("content_block_stop", {"index": index}),
        ]
    return [
        (
            "response.output_item.added",
            {
                "output_index": index,
                "item": {**function_call_item(index, ""), "status": "in_progress"},
            },
        ),
        (
            "response.function_call_arguments.delta",
            {"item_id": f"fc_{index}", "output_index": index, "delta": arguments},
        ),
        (
            "response.function_call_arguments.done",
            {"item_id": f"fc_{index}", "output_index": index, "arguments": arguments},
        ),
        (
            "response.output_item.done",
            {"output_index": index, "item": function_call_item(index, arguments)},
        ),
    ]


def stream_end(
    wire: str, *, failed: bool = False, output: list[JsonObject] | None = None
) -> list[tuple[str, JsonObject]]:
    if wire == "messages":
        if failed:
            return [("error", {"error": {"type": "api_error", "message": "cut"}})]
        return [
            (
                "message_delta",
                {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 10}},
            ),
            ("message_stop", {}),
        ]
    kind = "response.failed" if failed else "response.completed"
    return [
        (
            kind,
            {
                "response": {
                    "id": "resp_test",
                    "object": "response",
                    "status": "failed" if failed else "completed",
                    "output": output if output is not None and len(output) > 0 else [],
                    "error": {"message": "cut", "code": "upstream"} if failed else None,
                    "extension": {"keep": 7},
                }
            },
        )
    ]


def sse_frames(
    wire: str, events: Sequence[tuple[JsonValue, Mapping[str, JsonValue]]]
) -> list[str]:
    return [
        f"event: {kind}\ndata: "
        + json.dumps(
            {
                "type": kind,
                **data,
                **({"sequence_number": index} if wire == "responses" else {}),
            },
            ensure_ascii=False,
        )
        + "\n\n"
        for index, (kind, data) in enumerate(events)
    ]


async def stream_response(
    wire: str, body: AsyncIterator[StreamOutput]
) -> ManagedStreamingResponse:
    if wire == "messages":
        response = await anthropic_sse_streaming_response(
            body, pre_start_error_response=json_error, request_id="tool-buffer-test"
        )
    else:
        response = await openai_responses_sse_streaming_response(
            body,
            headers={},
            pre_start_error_response=json_error,
            request_id="tool-buffer-test",
        )
    assert isinstance(response, ManagedStreamingResponse)
    return response


def read_tools(wire: str) -> list[JsonObject]:
    return (
        [{"type": "function", "name": "read", "parameters": {"type": "object"}}]
        if wire == "responses"
        else [{"name": "read", "input_schema": {"type": "object"}}]
    )
