"""Native routing and official client consumption across a model transition."""

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.json_types import JsonObject
from tests.api.support import create_test_app, provider_manager_for_app
from tests.api.test_delivered_stream_recovery import (
    assert_completed,
    public_text,
    text_events,
)
from tests.api.test_hidden_stream_retries import delivered
from tests.api.test_midstream_model_fallback import delivered_candidates
from tests.api.tool_streams import read_tools
from tests.providers.history_support import history_harness
from tests.providers.messages_support import Wire, messages_sse
from tests.providers.support import immediate_admission, without_empty_reasoning
from tests.providers.test_anthropic_provider import native_body, provider
from tests.providers.test_native_tool_arguments import tool_events
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
    string_payload,
)


def test_native_fallback_closes_source_preserves_options_and_filters_candidates() -> (
    None
):
    bodies = []
    wires: list[Wire] = []

    def reply(request: httpx.Request) -> httpx.Response:
        body = decode_object(request.content)
        bodies.append(body)
        if len(bodies) > 1:
            assert wires[-1].closed
        wire = Wire(
            [
                messages_sse(
                    *text_events(
                        "messages",
                        "Hello " if len(bodies) == 1 else "world.",
                        complete=len(bodies) > 1,
                    )
                )
            ]
        )
        wires.append(wire)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=wire
        )

    app = create_test_app(
        Settings(
            MODEL="anthropic/primary",
            MODEL_FALLBACKS=[
                ModelFallback(model="nvidia_nim/excluded"),
                ModelFallback(model="anthropic/backup"),
            ],
        ),
        providers={
            "anthropic": provider(reply, admission=immediate_admission(max_attempts=1))
        },
    )
    request = native_body(True)
    with TestClient(app) as client:
        response = client.post("/v1/messages", json=request)
    assert response.status_code == 200
    assert [body["model"] for body in bodies] == ["primary", "backup"]
    assert (
        without_empty_reasoning(array_payload(bodies[1]["messages"])[:-2])
        == request["messages"]
    )
    assert without_empty_reasoning(array_payload(bodies[1]["messages"])[-2]) == {
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello "}],
    }
    for key in ("tools", "thinking", "max_tokens", "future_option"):
        assert bodies[1][key] == request[key]
    assert all(wire.closed for wire in wires)
    events = parse_sse_text(response.text)
    assert_completed(events, "messages")
    assert public_text(events, "messages") == "Hello world."
    assert object_payload(events[0].data["message"])["model"] == request["model"]
    assert provider_manager_for_app(app).active_leases_by_generation() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["chat", "messages", "responses"])
async def test_responses_sdk_consumes_fallback_and_replays_only_real_tool_history(
    target: str,
) -> None:
    async with (
        history_harness(
            "chat",
            lambda _: (200, text_events("chat", "Before. ", complete=False)),
            max_attempts=1,
        ) as (first, _, _),
        history_harness(
            target,
            lambda bodies: (
                200,
                tool_events(target, '{"path":"winning"}')
                if len(bodies) == 1
                else text_events(target, "Result."),
            ),
        ) as (second, second_bodies, _),
    ):
        raw = await delivered_candidates(
            [first, second], "responses", tools=read_tools("responses")
        )
        http = httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda _: httpx2.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=raw.encode(),
                )
            )
        )
        async with (
            AsyncOpenAI(api_key="fixture", max_retries=0, http_client=http) as client,
            client.responses.stream(model="fixture", input="greet") as stream,
        ):
            seen = [event async for event in stream]
            final = await stream.get_final_response()
        assert seen[-1].type == "response.completed"
        items: list[JsonObject] = [
            item.model_dump(mode="json", exclude_none=True) for item in final.output
        ]
        call = next(item for item in items if item["type"] == "function_call")
        assert call["call_id"] == "call_probe"
        assert call["arguments"] == '{"path":"winning"}'
        assert (
            "".join(
                string_payload(part["text"])
                for item in items
                for part in object_array(item.get("content", []))
            )
            == "Before. "
        )
        history = [
            {"role": "user", "content": "greet"},
            *items,
            {
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": "file-data",
            },
        ]
        following = await delivered(
            second("responses", history, tools=read_tools("responses")), "responses"
        )
        assert_completed(parse_sse_text(following), "responses")
        assert "file-data" in str(second_bodies[-1])
        assert "The previous provider stream was interrupted" not in str(
            second_bodies[-1]
        )
        assert len(second_bodies) == 2
