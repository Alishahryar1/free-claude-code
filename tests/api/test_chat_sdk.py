"""The Chat SDK must be able to send its own streamed answer back to FCC."""

import json
from collections.abc import AsyncIterator, Generator, Sequence
from contextlib import contextmanager
from copy import deepcopy

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import BadRequestError, OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
    ChatCompletionUserMessageParam,
)

from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.chat_completions.response import ChatOutput
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.stream_delivery import current_stream_delivery
from free_claude_code.core.stream_output import StreamOutput, completed_output
from tests.api.test_delivered_stream_recovery import text_events
from tests.api.test_four_protocol_matrix import (
    GEMINI_PARTS,
    SCHEMA,
    matrix_app,
    source_events,
)
from tests.api.test_native_tool_wire_contract import parallel_responses, public_frames
from tests.api.test_new_protocol_recovery import native_text
from tests.providers.history_support import events_for, native_reasoning
from tests.providers.test_native_tool_arguments import tool_events
from tests.wire_payload import decode_object, object_array, object_payload

PROMPT: ChatCompletionUserMessageParam = {"role": "user", "content": "hello"}
READ: ChatCompletionToolParam = {
    "type": "function",
    "function": {"name": "read", "parameters": {**SCHEMA}},
}


@contextmanager
def chat_client(
    protocol: str, *turns: Sequence[JsonObject]
) -> Generator[tuple[OpenAI, list[JsonObject]]]:
    sent: list[JsonObject] = []

    def reply(
        request: httpx.Request | httpx2.Request,
    ) -> httpx.Response | httpx2.Response:
        events = turns[len(sent)]
        sent.append(decode_object(request.content))
        if protocol == "chat":
            first = object_array(events[0]["choices"])[0]
            object_payload(first["delta"])["role"] = "assistant"
        raw = "".join(
            (f"event: {event['type']}\n" if protocol == "messages" else "")
            + f"data: {json.dumps(event)}\n\n"
            for event in events
        )
        response = (
            httpx.Response if isinstance(request, httpx.Request) else httpx2.Response
        )
        return response(200, headers={"content-type": "text/event-stream"}, text=raw)

    app = matrix_app(protocol, native_reply=reply, sdk_reply=reply)
    with TestClient(app) as fcc:

        def bridge(request: httpx2.Request) -> httpx2.Response:
            response = fcc.post(
                request.url.path, headers=dict(request.headers), content=request.content
            )
            return httpx2.Response(
                response.status_code,
                headers=dict(response.headers),
                content=response.content,
            )

        with OpenAI(
            api_key="fixture",
            base_url="http://testserver/v1",
            http_client=httpx2.Client(transport=httpx2.MockTransport(bridge)),
            max_retries=0,
        ) as client:
            yield client, sent


def text_turn(protocol: str, text: str, *, complete: bool = True) -> list[JsonObject]:
    if protocol == "gemini":
        return native_text(text, complete)
    return text_events(protocol, text, complete=complete)


def answer(
    client: OpenAI, *history: ChatCompletionMessageParam
) -> ChatCompletionAssistantMessageParam:
    with client.chat.completions.stream(
        model="public", messages=[PROMPT, *history], tools=[READ]
    ) as stream:
        message = stream.get_final_completion().choices[0].message
    assert message.role == "assistant"
    return ChatCompletionAssistantMessageParam(
        **message.model_dump(mode="json", exclude_none=True)
    )


def tool_turn(protocol: str, protected: bool) -> list[JsonObject]:
    if not protected and protocol != "gemini":
        return tool_events(protocol, '{"path":"kept"}')
    events = deepcopy(source_events(protocol))
    if protocol == "gemini":
        candidate = object_array(events[0]["candidates"])[0]
        parts = object_array(object_payload(candidate["content"])["parts"])
        if protected:
            parts[-1]["thoughtSignature"] = "YWJj"
        else:
            del parts[0]
            del parts[0]["thoughtSignature"]
    elif protocol == "messages":
        split_thinking(events)
    return events


def split_thinking(events: list[JsonObject]) -> None:
    if events[1]["type"] == "content_block_start":
        block = object_payload(events[1]["content_block"])
        block["thinking"] = ""
        signature = block.pop("signature")
        deltas: list[JsonObject] = [
            {"type": "content_block_delta", "index": 0, "delta": delta}
            for delta in (
                {"type": "thinking_delta", "thinking": "Find "},
                {"type": "thinking_delta", "thinking": "17."},
                {"type": "signature_delta", "signature": signature},
            )
        ]
        events[2:2] = deltas
    else:
        delta = events[2]
        events[2:3] = [{**delta, "delta": "Find "}, {**delta, "delta": "17."}]
        for index, event in enumerate(events):
            event["sequence_number"] = index


class AssistantWithDetails(ChatCompletionAssistantMessageParam):
    reasoning_details: list[JsonObject]


@pytest.mark.parametrize("protocol", ["messages", "responses"])
def test_raw_reasoning_fragments_replay_only_if_unchanged(protocol: str) -> None:
    events = events_for(protocol)
    split_thinking(events)
    with chat_client(protocol, events, text_turn(protocol, "ok")) as (client, sent):
        details: list[JsonObject] = []
        with client.chat.completions.create(
            model="public", messages=[PROMPT], stream=True
        ) as chunks:
            for chunk in chunks:
                for choice in chunk.choices:
                    delta: JsonObject = choice.delta.model_dump(
                        mode="json", exclude_none=True
                    )
                    details.extend(object_array(delta.get("reasoning_details", [])))
        assert [part["index"] for part in details] == [0, 0, 1]
        assistant: AssistantWithDetails = {
            "role": "assistant",
            "reasoning_details": details,
        }
        followup: ChatCompletionUserMessageParam = {"role": "user", "content": "next"}
        assert answer(client, assistant, followup).get("content") == "ok"
        history = (
            object_array(sent[-1]["messages"])[1]["content"]
            if protocol == "messages"
            else sent[-1]["input"]
        )
        assert object_array(history).count(native_reasoning(protocol)) == 1
        details[1]["text" if protocol == "messages" else "summary"] = "edited"
        with pytest.raises(BadRequestError, match="Readable reasoning changed"):
            _ = answer(client, assistant, followup)
        assert len(sent) == 2


@pytest.mark.parametrize(
    ("protocol", "protected", "resumed"),
    [
        (protocol, protected, False)
        for protocol in ("messages", "responses", "gemini", "chat")
        for protected in (False, True)
    ]
    + [("gemini", True, True)],
)
def test_sdk_tool_round_trip(protocol: str, protected: bool, resumed: bool) -> None:
    events = tool_turn(protocol, protected)
    prefix = (
        [text_turn(protocol, "I will read it. ", complete=False)] if resumed else []
    )
    with chat_client(protocol, *prefix, events, text_turn(protocol, "ok")) as (
        client,
        sent,
    ):
        assistant = answer(client)
        assert "tool_calls" in assistant
        (call,) = assistant["tool_calls"]
        assert call["type"] == "function" and call.get("index") == 0
        assert call["function"]["name"] == "read"
        assert decode_object(call["function"]["arguments"]) == {"path": "kept"}
        result = answer(
            client,
            assistant,
            {"role": "tool", "tool_call_id": call["id"], "content": "tool-value"},
        )
        assert result.get("content") == "ok"
    assert len(sent) == len(prefix) + 2
    body = sent[-1]
    assert "tool-value" in json.dumps(body)
    if protocol == "gemini":
        contents = object_array(body["contents"])
        replayed = object_array(contents[-2]["parts"])
        (call_part,) = [part for part in replayed if "functionCall" in part]
        assert call_part["functionCall"] == GEMINI_PARTS[1]["functionCall"]
        (result_part,) = object_array(contents[-1]["parts"])
        assert object_payload(result_part["functionResponse"])["id"] == "call_probe"
        if protected:
            assert replayed == [
                GEMINI_PARTS[0],
                {**GEMINI_PARTS[1], "thoughtSignature": "YWJj"},
            ]
    elif protocol == "messages":
        messages = object_array(body["messages"])
        blocks = object_array(messages[1]["content"])
        (tool,) = [block for block in blocks if block["type"] == "tool_use"]
        assert tool["id"] == "call_probe" and "index" not in tool
        assert object_array(messages[2]["content"])[0]["tool_use_id"] == "call_probe"
        if protected:
            assert blocks.count(native_reasoning(protocol)) == 1
    elif protocol == "responses":
        items = object_array(body["input"])
        tool, output = items[-2:]
        assert tool["call_id"] == output["call_id"] == "call_probe"
        assert "index" not in tool
        if protected:
            assert items.count(native_reasoning(protocol)) == 1
    else:
        messages = object_array(body["messages"])
        assert messages[1]["tool_calls"] == assistant["tool_calls"]
        assert messages[2]["tool_call_id"] == call["id"]
        if protected:
            assert (
                messages[1]["reasoning_details"]
                == native_reasoning(protocol)["reasoning_details"]
            )


@pytest.mark.parametrize("protocol", ["messages", "responses", "gemini"])
def test_sdk_continued_answer_has_one_role(protocol: str) -> None:
    with chat_client(
        protocol,
        text_turn(protocol, "The answer is ", complete=False),
        text_turn(protocol, "The answer is 42."),
        text_turn(protocol, "ok"),
    ) as (client, sent):
        assistant = answer(client)
        assert assistant.get("content") == "The answer is 42."
        assert (
            answer(client, assistant, {"role": "user", "content": "next"}).get(
                "content"
            )
            == "ok"
        )
    assert len(sent) == 3


def test_sdk_parallel_calls_keep_identity_with_reversed_results() -> None:
    with chat_client(
        "responses", parallel_responses(), text_turn("responses", "ok")
    ) as (client, sent):
        assistant = answer(client)
        result = answer(
            client,
            assistant,
            {"role": "tool", "tool_call_id": "call_second", "content": "second"},
            {"role": "tool", "tool_call_id": "call_probe", "content": "first"},
        )
        assert result.get("content") == "ok"
    assert {
        item["call_id"]: item["output"]
        for item in object_array(sent[-1]["input"])
        if item.get("type") == "function_call_output"
    } == {"call_second": "second", "call_probe": "first"}


@pytest.mark.parametrize("native_ids", [False, True])
def test_gemini_replays_parallel_results_in_call_order(native_ids: bool) -> None:
    events = tool_turn("gemini", protected=True)
    calls: list[JsonObject] = [
        {"name": "read", "args": {"path": path}} for path in ("a", "b")
    ]
    if native_ids:
        calls[0]["id"], calls[1]["id"] = "call_z", "call_a"
    parts = [
        {"functionCall": calls[0], "thoughtSignature": "YWJj"},
        {"functionCall": calls[1]},
    ]
    candidate = object_array(events[0]["candidates"])[0]
    object_payload(candidate["content"])["parts"] = parts
    with chat_client("gemini", events, text_turn("gemini", "ok")) as (client, sent):
        assistant = answer(client)
        assert "tool_calls" in assistant
        a, b = assistant["tool_calls"]
        assert a["id"] != b["id"]
        result = answer(
            client,
            assistant,
            {"role": "tool", "tool_call_id": b["id"], "content": "body-b"},
            {"role": "tool", "tool_call_id": a["id"], "content": "body-a"},
        )
        assert result.get("content") == "ok"
    model, user = object_array(sent[-1]["contents"])[-2:]
    assert model["parts"] == parts
    replies = [
        object_payload(part["functionResponse"]) for part in object_array(user["parts"])
    ]
    assert [reply["response"] for reply in replies] == [
        {"output": "body-a"},
        {"output": "body-b"},
    ]
    assert [reply.get("id") for reply in replies] == [call.get("id") for call in calls]


@pytest.mark.asyncio
async def test_chat_detail_positions_follow_visible_runs_after_overlap() -> None:
    async def source() -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        assert state is not None
        first = ChatOutput("public")
        yield completed_output(first.start(), translated_chat=True)
        yield completed_output(
            first.thought("Find ", source="rs_7"), translated_chat=True
        )
        state.begin_continuation()
        resumed = ChatOutput("public")
        for frames in (
            resumed.start(),
            resumed.thought("Find ", source="rs_0"),
            resumed.thought("the ", source="rs_0"),
            resumed.thought("answer.", source="rs_0"),
            resumed.replay("opaque", source="rs_0"),
            resumed.finish("stop"),
        ):
            yield completed_output(frames, translated_chat=True)

    raw = "".join(await public_frames(source(), "chat"))
    assert raw.count("data: [DONE]") == 1
    details = [
        detail
        for event in parse_sse_text(raw.removesuffix("data: [DONE]\n\n"))
        for choice in object_array(event.data["choices"])
        for detail in object_array(
            object_payload(choice["delta"]).get("reasoning_details", [])
        )
    ]
    assert [detail["index"] for detail in details] == [0, 1, 1, 2]
    assert [detail.get("text") for detail in details] == [
        "Find ",
        "the ",
        "answer.",
        None,
    ]
    assert details[0]["id"] != details[1]["id"] == details[3]["id"]
    assert "id" not in details[2]
    assert details[3]["data"] == "opaque"


@pytest.mark.asyncio
async def test_hidden_chat_start_and_mixed_continuation_publish_one_role() -> None:
    async def source() -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        assert state is not None
        yield completed_output(ChatOutput("discarded").start())
        state.begin_attempt()
        first = ChatOutput("public")
        yield completed_output(first.start())
        yield completed_output(first.text("One "))
        state.begin_continuation()
        resumed = ChatOutput("resumed")
        yield completed_output(resumed.delta({"role": "assistant", "content": "two."}))
        yield completed_output(resumed.finish("stop"))

    raw = "".join(await public_frames(source(), "chat"))
    deltas = [
        choice["delta"]
        for event in parse_sse_text(raw.removesuffix("data: [DONE]\n\n"))
        for choice in object_array(event.data["choices"])
    ]
    assert deltas == [
        {"role": "assistant"},
        {"content": "One "},
        {"content": "two."},
        {},
    ]
