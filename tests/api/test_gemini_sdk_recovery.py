"""The real Gemini SDK consumes and returns recovered native replay correctly."""

import base64
import json
import warnings
from copy import deepcopy

import httpx
import pytest
from fastapi.testclient import TestClient

from free_claude_code.core.json_types import JsonObject
from tests.api.support import provider_manager_for_app
from tests.api.test_four_protocol_matrix import matrix_app
from tests.api.test_gemini_continuation_replay import native
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
)

# google-genai 3.0 has a docstring escape warning under Python 3.14.
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message=r".*invalid escape sequence.*", category=SyntaxWarning
    )
    from google import genai
    from google.genai import types


def _candidates(
    responses: list[types.GenerateContentResponse],
) -> list[types.Candidate]:
    return [
        candidate
        for response in responses
        if response.candidates is not None
        for candidate in response.candidates
    ]


def _parts(candidates: list[types.Candidate]) -> list[types.Part]:
    return [
        part
        for candidate in candidates
        if candidate.content is not None and candidate.content.parts is not None
        for part in candidate.content.parts
    ]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("client_api", ["models", "chat_curated", "chat_comprehensive"])
@pytest.mark.parametrize("empty_terminal", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "text",
        "integer",
        "fractional",
        "nested",
        "defaults",
        "native_id",
        "null_fields",
        "unsigned",
        "no_role",
    ],
)
def test_sdk_recovers_and_replays_native_generation(
    streaming: bool,
    client_api: str,
    empty_terminal: bool,
    case: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = {
        "integer": {"amount": 9007199254740993},
        "fractional": {"amount": 1.5},
        "nested": {
            "values": [0.1, -0.0, {"small": 1e-100, "large": 1e100, "empty": None}]
        },
        "defaults": {},
        "native_id": {"amount": 1.5},
        "null_fields": {},
    }.get(case)
    function_call: JsonObject = {"name": "read", "args": args}
    if case == "native_id":
        function_call["id"] = "native-id"
    elif case == "null_fields":
        function_call.update(id=None, args=None)
    signed_parts: list[JsonObject] = [
        {
            **(
                {"text": "Done 🧠."}
                if args is None
                else {"functionCall": function_call}
            ),
            "thoughtSignature": base64.b64encode(b"original-native-signature").decode(),
        }
    ]
    signed: JsonObject = {"role": "model", "parts": signed_parts}
    if case == "unsigned":
        del signed_parts[0]["thoughtSignature"]
    elif empty_terminal:
        signature = signed_parts[0].pop("thoughtSignature")
        signed_parts.append({"thoughtSignature": signature})
    bodies = []

    def upstream(request: httpx.Request) -> httpx.Response:
        value = decode_object(request.content)
        bodies.append(deepcopy(value))
        event: JsonObject
        if len(bodies) == 1:
            event = {**native("Prefix ")}
        elif len(bodies) == 2:
            event = {
                "candidates": [{"index": 0, "content": signed, "finishReason": "STOP"}]
            }
        else:
            if case == "unsigned":
                assert ("Prefix " in json.dumps(value["contents"])) == streaming
                assert "Done" in json.dumps(value["contents"])
            else:
                assert array_payload(value["contents"])[:-2] == bodies[1]["contents"]
                expected = deepcopy(signed)
                if not streaming and case in {"defaults", "null_fields"}:
                    expected_parts = object_array(expected["parts"])
                    function = object_payload(expected_parts[0]["functionCall"])
                    if case == "defaults":
                        function["args"] = {"amount": 1.5}
                    else:
                        del function["args"]
                        del function["id"]
                assert array_payload(value["contents"])[-2] == expected
            event = {
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [{"text": "FOLLOWUP_OK"}],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        events: list[JsonObject] = [deepcopy(event)]
        if len(bodies) == 2:
            if empty_terminal:
                candidate = object_array(events[0]["candidates"])[0]
                content = object_payload(candidate["content"])
                del candidate["finishReason"]
                terminal: JsonObject = {"index": 0, "finishReason": "STOP"}
                if case != "unsigned":
                    terminal["content"] = {
                        "role": "model",
                        "parts": [array_payload(content["parts"]).pop()],
                    }
                events.extend(
                    [
                        {"usageMetadata": {"totalTokenCount": 8}},
                        {"candidates": [terminal]},
                        {"usageMetadata": {"totalTokenCount": 9}},
                    ]
                )
            if case == "no_role":
                del object_payload(object_array(events[0]["candidates"])[0]["content"])[
                    "role"
                ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join("data: " + json.dumps(item) + "\n\n" for item in events),
        )

    app = matrix_app("gemini", native_reply=upstream)
    with TestClient(app) as fcc:

        def bridge(request: httpx.Request) -> httpx.Response:
            return fcc.request(
                request.method,
                str(request.url),
                content=request.content,
                headers=request.headers,
            )

        with genai.Client(
            api_key="test",
            http_options=types.HttpOptions(
                base_url="http://testserver",
                api_version="v1beta",
                client_args={"transport": httpx.MockTransport(bridge)},
            ),
        ) as sdk:
            initial = types.Content(role="user", parts=[types.Part(text="hello")])
            config = types.GenerateContentConfig(
                tools=[
                    types.Tool(
                        function_declarations=[
                            types.FunctionDeclaration(
                                name="read",
                                parameters_json_schema={
                                    "type": "object",
                                    "properties": {
                                        "amount": {"type": "number", "default": 1.5}
                                    },
                                },
                            )
                        ]
                    )
                ]
            )
            chat = sdk.chats.create(model="public", config=config)
            if client_api != "models":
                responses = (
                    list(chat.send_message_stream("hello"))
                    if streaming
                    else [chat.send_message("hello")]
                )
            elif streaming:
                responses = list(
                    sdk.models.generate_content_stream(
                        model="public", contents=[initial], config=config
                    )
                )
            else:
                responses = [
                    sdk.models.generate_content(
                        model="public", contents=[initial], config=config
                    )
                ]
            candidates = _candidates(responses)
            parts = _parts(candidates)
            assert (
                sum(candidate.finish_reason is not None for candidate in candidates)
                == 1
            )
            signatures = [
                part.thought_signature
                for part in parts
                if part.thought_signature not in (None, b"")
            ]
            if case == "unsigned":
                assert signatures == []
            elif not streaming:
                assert signatures == [b"original-native-signature"]
            else:
                assert len(signatures) == 1 and signatures[0].startswith(
                    b"fcc:history:"
                )
            assistant = types.Content(role="model", parts=parts)
            followup = types.Content(role="user", parts=[types.Part(text="next")])
            if args is not None:
                call = next(
                    part.function_call
                    for part in parts
                    if part.function_call is not None
                )
                assert call.args == (None if case == "null_fields" else args)
                if case == "defaults":
                    call.args = {"amount": 1.5}
                followup = types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                name="read", response={"result": "ok"}, id=call.id
                            )
                        )
                    ],
                )
            if client_api == "chat_curated":
                assert followup.parts is not None
                result = chat.send_message(followup.parts[0])
            else:
                history = (
                    [initial, assistant]
                    if client_api == "models"
                    else chat.get_history()
                )
                result = sdk.models.generate_content(
                    model="public", contents=[*history, followup], config=config
                )
            assert result.text == "FOLLOWUP_OK"
        assert provider_manager_for_app(app).active_leases_by_generation() == {}
    assert len(bodies) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("async_client", [False, True])
async def test_sdk_chat_automatic_tool_result_preserves_recovered_history(
    async_client: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = []
    executed = []
    signed = {
        "role": "model",
        "parts": [
            {
                "functionCall": {"name": "read", "args": {"amount": 1.5}},
                "thoughtSignature": "c2lnbmF0dXJl",
            }
        ],
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        value = decode_object(request.content)
        bodies.append(deepcopy(value))
        if len(bodies) == 1:
            event = {**native("Prefix ")}
        elif len(bodies) == 2:
            event = {
                "candidates": [{"index": 0, "content": signed, "finishReason": "STOP"}]
            }
        else:
            assert (
                array_payload(value["contents"])[
                    : len(array_payload(bodies[1]["contents"]))
                ]
                == bodies[1]["contents"]
            )
            assert (
                array_payload(value["contents"])[
                    len(array_payload(bodies[1]["contents"]))
                ]
                == signed
            )
            assert "functionResponse" in json.dumps(value["contents"])
            event = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "FOLLOWUP_OK"}],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="data: " + json.dumps(event) + "\n\n",
        )

    def read(amount: float) -> dict[str, str]:
        """Read the requested amount."""
        executed.append(amount)
        return {"result": "ok"}

    app = matrix_app("gemini", native_reply=upstream)
    with TestClient(app) as fcc:

        def bridge(request: httpx.Request) -> httpx.Response:
            return fcc.request(
                request.method,
                str(request.url),
                content=request.content,
                headers=request.headers,
            )

        async def async_bridge(request: httpx.Request) -> httpx.Response:
            response = bridge(request)
            return httpx.Response(
                response.status_code, headers=response.headers, content=response.content
            )

        with genai.Client(
            api_key="test",
            http_options=types.HttpOptions(
                base_url="http://testserver",
                api_version="v1beta",
                client_args={"transport": httpx.MockTransport(bridge)},
                async_client_args={"transport": httpx.MockTransport(async_bridge)},
            ),
        ) as sdk:
            config = types.GenerateContentConfig(tools=[read])
            if async_client:
                async_chat = sdk.aio.chats.create(model="public", config=config)
                try:
                    responses = [
                        item
                        async for item in await async_chat.send_message_stream("hello")
                    ]
                    followup = await async_chat.send_message("next")
                finally:
                    await sdk.aio.aclose()
            else:
                chat = sdk.chats.create(model="public", config=config)
                responses = list(chat.send_message_stream("hello"))
                followup = chat.send_message("next")
            assert any(
                part.text == "FOLLOWUP_OK" for part in _parts(_candidates(responses))
            )
            assert followup.text == "FOLLOWUP_OK"
            assert executed == [1.5]
        assert provider_manager_for_app(app).active_leases_by_generation() == {}
    assert len(bodies) == 4
    declaration = object_array(
        object_array(bodies[0]["tools"])[0]["functionDeclarations"]
    )[0]
    assert declaration["responseJsonSchema"] == {
        "type": "object",
        "additionalProperties": {"type": "string"},
    }
