"""Executable contracts for Pi's bundled TypeScript extension."""

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest

from free_claude_code.application.reasoning import client_reasoning_policy
from free_claude_code.cli.launchers.pi import pi_extension_path
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import load_json_value
from free_claude_code.providers.github_copilot.types import CopilotEgress
from tests.provider_calls import provider_call
from tests.providers.test_github_copilot_provider import Harness, collect
from tests.wire_payload import decode_object, object_array, object_payload


def test_pi_sends_current_conversation_id_only_on_fcc_requests() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = """
const { default: extension } = await import(process.argv[1]);
const handlers = new Map();
process.env.FCC_PI_BASE_URL = "http://fcc.invalid";
process.env.FCC_PI_API_KEY = "test-key";
process.env.FCC_PI_LAUNCH_ID = "launch:test";
globalThis.fetch = async () => new Response(JSON.stringify({
    object: "list",
    data: [{ id: "opencode_zen/test", provider_model_ref: "opencode_zen/test", contextWindow: 200000 }],
}));
await extension({
    registerProvider() {},
    on(event, handler) { handlers.set(event, handler); },
});
const results = [];
for (const [provider, session] of [
    ["free-claude-code", "conversation-a"],
    ["free-claude-code", "conversation-a"],
    ["free-claude-code", "conversation-b"],
    ["free-claude-code", "conversation-a"],
    ["another-provider", "another-session"],
]) {
    const headers = { "x-existing": "preserve" };
    await handlers.get("before_provider_headers")?.({ headers }, {
        model: { provider },
        sessionManager: { getSessionId() { return session; } },
    });
    results.push(headers);
}
console.log(JSON.stringify(results));
"""
    result = subprocess.run(
        [
            node,
            "--experimental-strip-types",
            "--input-type=module",
            "--eval",
            script,
            pi_extension_path().as_uri(),
        ],
        capture_output=True,
        check=False,
        encoding="utf-8",
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        {
            "x-existing": "preserve",
            "x-opencode-session": "conversation-a",
            "x-fcc-launch-id": "launch:test",
        },
        {
            "x-existing": "preserve",
            "x-opencode-session": "conversation-a",
            "x-fcc-launch-id": "launch:test",
        },
        {
            "x-existing": "preserve",
            "x-opencode-session": "conversation-b",
            "x-fcc-launch-id": "launch:test",
        },
        {
            "x-existing": "preserve",
            "x-opencode-session": "conversation-a",
            "x-fcc-launch-id": "launch:test",
        },
        {"x-existing": "preserve"},
    ]


def _pi_request_payloads(cases: list[dict[str, object]]) -> list[dict[str, object]]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")

    script = """
const { default: extension } = await import(process.argv[1]);
const handlers = new Map();
let level;
process.env.FCC_PI_BASE_URL = "http://fcc.invalid";
process.env.FCC_PI_API_KEY = "test-key";
globalThis.fetch = async () => new Response(JSON.stringify({
    object: "list",
    data: [{ id: "github_copilot/gpt-5.6-luna", provider_model_ref: "github_copilot/gpt-5.6-luna", contextWindow: 200000 }],
}));
await extension({
    registerProvider() {},
    on(event, handler) { handlers.set(event, handler); },
    getThinkingLevel() { return level; },
});
const results = [];
for (const entry of JSON.parse(process.argv[2])) {
    level = entry.level;
    const payload = structuredClone(entry.payload);
    const handler = handlers.get("before_provider_request");
    const replacement = await handler?.({ payload }, { model: entry.model });
    results.push(replacement ?? payload);
}
console.log(JSON.stringify(results));
"""
    result = subprocess.run(
        [
            node,
            "--experimental-strip-types",
            "--input-type=module",
            "--eval",
            script,
            pi_extension_path().as_uri(),
            json.dumps(cases),
        ],
        capture_output=True,
        check=False,
        encoding="utf-8",
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    outcomes: list[dict[str, object]] = json.loads(result.stdout)
    return outcomes


def test_pi_sends_selected_effort_without_an_exact_budget_or_native_thinking_mode() -> (
    None
):
    model = {
        "id": "github_copilot/gpt-5.6-luna",
        "provider": "free-claude-code",
        "api": "anthropic-messages",
        "reasoning": True,
    }
    payload = {
        "model": model["id"],
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16384,
        "stream": True,
        "thinking": {"type": "enabled", "budget_tokens": 8192, "display": "summarized"},
        "output_config": {"format": {"type": "text"}},
    }
    levels = ["minimal", "low", "medium", "high", "xhigh", "max"]
    results = _pi_request_payloads(
        [{"model": model, "payload": payload, "level": level} for level in levels]
    )
    for level, result in zip(levels, results, strict=True):
        assert result == payload | {
            "thinking": {"display": "summarized"},
            "output_config": {"format": {"type": "text"}, "effort": level},
        }


def test_pi_preserves_disabled_thinking_and_requests_outside_its_budget_translation() -> (
    None
):
    model = {
        "id": "github_copilot/gpt-5.6-luna",
        "provider": "free-claude-code",
        "api": "anthropic-messages",
        "reasoning": True,
    }
    payload = {
        "model": model["id"],
        "thinking": {"type": "enabled", "budget_tokens": 8192},
    }
    cases: list[dict[str, object]] = [
        {
            "model": model,
            "level": "off",
            "payload": payload | {"thinking": {"type": "disabled"}},
        },
        {"model": model, "level": "high", "payload": {"model": model["id"]}},
        {
            "model": model,
            "level": "high",
            "payload": payload
            | {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
        },
        {
            "model": model | {"provider": "anthropic"},
            "level": "high",
            "payload": payload,
        },
        {
            "model": model | {"api": "openai-responses"},
            "level": "high",
            "payload": payload,
        },
        {"model": model | {"reasoning": False}, "level": "high", "payload": payload},
        {
            "model": model,
            "level": "high",
            "payload": payload | {"model": "another-model"},
        },
    ]
    assert _pi_request_payloads(cases) == [case["payload"] for case in cases]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "egress,adaptive",
    [
        (CopilotEgress.CHAT, "optional"),
        (CopilotEgress.RESPONSES, "optional"),
        (CopilotEgress.MESSAGES, "required"),
        (CopilotEgress.MESSAGES, "unsupported"),
    ],
)
async def test_pi_named_effort_reaches_each_copilot_transport(
    tmp_path: Path,
    egress: CopilotEgress,
    adaptive: Literal["optional", "required", "unsupported"],
) -> None:
    model_id = "github_copilot/gpt-5.6-luna"
    payload = _pi_request_payloads(
        [
            {
                "model": {
                    "id": model_id,
                    "provider": "free-claude-code",
                    "api": "anthropic-messages",
                    "reasoning": True,
                },
                "level": "high",
                "payload": {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 16384,
                    "stream": True,
                    "thinking": {"type": "enabled", "budget_tokens": 8192},
                },
            }
        ]
    )[0]
    harness = Harness(tmp_path, egress)
    advertised_model = harness.runtime.available[0]
    harness.runtime.available = (
        replace(
            advertised_model,
            messages=replace(advertised_model.messages, adaptive_thinking=adaptive),
        ),
    )
    try:
        request = MessagesRequest.model_validate(
            payload | {"model": harness.runtime.name}
        )
        await collect(
            harness.provider.stream_messages(
                request,
                provider_call(
                    request.model, reasoning=client_reasoning_policy(request)
                ),
            )
        )
        body = decode_object(harness.seen[0].content)
        if egress is CopilotEgress.CHAT:
            assert body["reasoning_effort"] == "high"
        elif egress is CopilotEgress.RESPONSES:
            assert object_payload(body["reasoning"])["effort"] == "high"
        elif adaptive == "required":
            assert body["thinking"] == {"type": "adaptive"}
            assert object_payload(body["output_config"])["effort"] == "high"
        else:
            assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    finally:
        await harness.close()


def test_pi_extension_projects_known_capabilities_and_preserves_unknown_defaults() -> (
    None
):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")

    payload = {
        "object": "list",
        "data": [
            {
                "id": "provider/vision-reasoning",
                "provider_model_ref": "provider/vision-reasoning",
                "supportsReasoning": True,
                "inputModalities": ["text", "image"],
                "contextWindow": 131072,
                "maxCompletionTokens": 8192,
            },
            {
                "id": "claude-3-freecc-no-thinking/provider/text-only",
                "provider_model_ref": "provider/text-only",
                "supportsReasoning": False,
                "inputModalities": ["text"],
                "contextWindow": 65536,
            },
            {
                "id": "provider/unknown ",
                "provider_model_ref": "provider/unknown ",
                "contextWindow": 200000,
            },
        ],
    }
    script = """
const { projectFccModels } = await import(process.argv[1]);
const payload = JSON.parse(process.argv[2]);
console.log(JSON.stringify(projectFccModels(payload)));
"""

    result = subprocess.run(
        [
            node,
            "--experimental-strip-types",
            "--input-type=module",
            "--eval",
            script,
            pi_extension_path().as_uri(),
            json.dumps(payload),
        ],
        capture_output=True,
        check=False,
        encoding="utf-8",
        errors="replace",
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    projected = load_json_value(result.stdout)
    assert [object_payload(model)["id"] for model in object_array(projected)] == [
        "provider/vision-reasoning",
        "claude-3-freecc-no-thinking/provider/text-only",
        "provider/unknown ",
    ]
    assert object_array(projected)[-1]["name"] == "provider/unknown "
    assert [
        (object_payload(model)["reasoning"], object_payload(model)["input"])
        for model in object_array(projected)
    ] == [
        (True, ["text", "image"]),
        (False, ["text"]),
        (True, ["text"]),
    ]
    assert [
        (object_payload(model)["contextWindow"], object_payload(model)["maxTokens"])
        for model in object_array(projected)
    ] == [
        (131072, 8192),
        (65536, 16384),
        (200000, 16384),
    ]
