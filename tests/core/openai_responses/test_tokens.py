import json
from collections.abc import Mapping, Sequence

import pytest

import free_claude_code.core.openai_responses.tokens as responses_tokens
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    estimate_responses_input_tokens,
)
from free_claude_code.core.token_estimation import (
    estimate_image_tokens,
    estimate_text_tokens,
)


def test_responses_token_estimate_counts_only_input_bearing_fields() -> None:
    base = OpenAIResponsesRequest(
        model="provider/model",
        input="hello",
        instructions="be concise",
        tools=[
            {
                "type": "function",
                "name": "lookup",
                "description": "look up one value",
                "parameters": {"type": "object"},
            }
        ],
        metadata={"large-unrelated-value": "x" * 20_000},
    )
    without_metadata = base.model_copy(update={"metadata": None})

    assert estimate_responses_input_tokens(base) == (
        estimate_responses_input_tokens(without_metadata)
    )


def test_responses_token_estimate_increases_with_input_content() -> None:
    short = OpenAIResponsesRequest(model="provider/model", input="hello")
    long = OpenAIResponsesRequest(
        model="provider/model",
        input="hello " * 1_000,
    )

    assert estimate_responses_input_tokens(short) > 0
    assert estimate_responses_input_tokens(long) > estimate_responses_input_tokens(
        short
    )


def test_structured_estimate_never_serializes_an_unbounded_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_dumps = json.dumps

    def guarded_dumps(value: object, *, ensure_ascii: bool = True) -> str:
        assert not isinstance(value, Mapping)
        assert not (isinstance(value, Sequence) and not isinstance(value, str))
        if isinstance(value, str):
            assert len(value) <= 1_000_000
        return original_dumps(value, ensure_ascii=ensure_ascii)

    monkeypatch.setattr(responses_tokens.json, "dumps", guarded_dumps)
    request = OpenAIResponsesRequest(
        model="provider/model",
        input=[
            {"role": "user", "content": "x" * 1_100_000},
            {"role": "user", "content": "must not be traversed"},
        ],
        tools=[{"type": "function", "name": "lookup"}],
    )

    assert estimate_responses_input_tokens(request) > 0


_SCREENSHOT = "data:image/png;base64," + "A" * 300_000


@pytest.mark.parametrize(
    "url", [_SCREENSHOT, "https://example.com/shot.png"], ids=["data", "link"]
)
@pytest.mark.parametrize("place", ["message", "function output", "computer output"])
def test_image_costs_the_same_as_in_a_messages_request(place: str, url: str) -> None:
    """A screenshot used to be counted as text: 300 KB came out near 300k tokens."""

    def item(image: JsonObject | None) -> JsonObject:
        text: JsonObject = {"type": "input_text", "text": "What is this?"}
        parts = [text] if image is None else [text, image]
        if place == "message":
            return {"type": "message", "role": "user", "content": parts}
        return {"type": "function_call_output", "call_id": "c1", "output": parts}

    def estimate(value: JsonObject) -> int:
        return estimate_responses_input_tokens(
            OpenAIResponsesRequest(model="m", input=[value])
        )

    if place == "computer output":
        output: JsonObject = {"type": "computer_screenshot", "image_url": url}
        call: JsonObject = {"type": "computer_call_output", "call_id": "c1"}
        cost = estimate({**call, "output": output}) - estimate({**call, "output": None})
    else:
        image: JsonObject = {"type": "input_image", "image_url": url}
        cost = estimate(item(image)) - estimate(item(None))

    data = url.removeprefix("data:image/png;base64,")
    expected = estimate_image_tokens(len(data) if data != url else None)
    assert cost == pytest.approx(expected, abs=3)


@pytest.mark.parametrize(
    "image",
    [
        {"type": "input_image", "file_id": "file_1"},
        {"type": "input_image", "image_url": 7},
        {"type": "input_image", "image_url": None},
        {"type": "input_image", "image_url": {"detail": "high"}},
        {"type": "input_image", "image_url": "data:image/png;base64"},
    ],
)
def test_image_without_data_gets_the_flat_cost(image: JsonObject) -> None:
    message: JsonObject = {"type": "message", "role": "user", "content": [image]}
    estimate = estimate_responses_input_tokens(
        OpenAIResponsesRequest(model="m", input=[message])
    )
    assert estimate == pytest.approx(estimate_image_tokens(), abs=30)


@pytest.mark.parametrize(
    "url", [_SCREENSHOT, "https://example.com/shot.png"], ids=["data", "link"]
)
def test_image_url_object_costs_the_same_as_a_string(url: str) -> None:
    def estimate(image_url: JsonValue) -> int:
        image: JsonObject = {"type": "input_image", "image_url": image_url}
        return estimate_responses_input_tokens(
            OpenAIResponsesRequest(
                model="m", input=[{"role": "user", "content": [image]}]
            )
        )

    assert estimate({"url": url, "detail": "high"}) == estimate(url)


def test_images_in_both_content_and_output_are_left_out_of_the_text() -> None:
    image: JsonObject = {"type": "input_image", "image_url": _SCREENSHOT}
    item: JsonObject = {"type": "message", "content": [image], "output": [image]}
    estimate = estimate_responses_input_tokens(
        OpenAIResponsesRequest(model="m", input=[item])
    )
    assert estimate < 1_000


@pytest.mark.parametrize("place", ["message", "item"])
def test_image_in_a_single_input_object_is_priced_as_an_image(place: str) -> None:
    image: JsonObject = {"type": "input_image", "image_url": _SCREENSHOT}
    value: JsonObject = (
        image if place == "item" else {"role": "user", "content": [image]}
    )

    def estimate(value: JsonValue) -> int:
        return estimate_responses_input_tokens(
            OpenAIResponsesRequest(model="m", input=value)
        )

    assert estimate(value) == estimate([value]) < 1_000


@pytest.mark.parametrize("key", ["content", "output"])
def test_text_in_a_computer_output_is_counted_as_text(key: str) -> None:
    text = "a long answer " * 200

    def estimate(text: str) -> int:
        part: JsonObject = {"type": "input_text", "text": text}
        item: JsonObject = {"type": "computer_call_output", "role": "user", key: part}
        return estimate_responses_input_tokens(
            OpenAIResponsesRequest(model="m", input=[item])
        )

    assert estimate(text) - estimate("") == pytest.approx(
        estimate_text_tokens(text), abs=3
    )


def test_image_after_long_text_is_still_counted() -> None:
    text: JsonObject = {
        "type": "function_call_output",
        "call_id": "c1",
        "output": "word " * 250_000,
    }
    image: JsonObject = {"type": "input_image", "image_url": _SCREENSHOT}
    message: JsonObject = {"type": "message", "role": "user", "content": [image]}

    def estimate(*items: JsonObject) -> int:
        return estimate_responses_input_tokens(
            OpenAIResponsesRequest(model="m", input=list(items))
        )

    data = _SCREENSHOT.removeprefix("data:image/png;base64,")
    assert estimate(text, message) - estimate(text) == estimate_image_tokens(len(data))


def test_image_shaped_json_sent_as_text_is_counted_as_text() -> None:
    label = "a long label " * 200
    shaped: JsonObject = {"type": "input_image", "label": label}

    def estimate(value: JsonObject) -> int:
        tool: JsonObject = {
            "type": "function",
            "name": "pick",
            "parameters": {"enum": [value]},
        }
        output: JsonObject = {
            "type": "function_call_output",
            "call_id": "c1",
            "output": value,
        }
        return estimate_responses_input_tokens(
            OpenAIResponsesRequest(model="m", input=[output], tools=[tool])
        )

    assert estimate(shaped) - estimate({}) == pytest.approx(
        2 * estimate_text_tokens(json.dumps(shaped)), abs=10
    )


def test_object_with_an_unhashable_type_is_counted_as_json() -> None:
    request = OpenAIResponsesRequest(model="m", input=[{"type": ["input_image"]}])
    assert 0 < estimate_responses_input_tokens(request) < 30
