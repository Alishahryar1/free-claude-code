import json
import subprocess
from collections.abc import Callable, Iterator, Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import override
from unittest.mock import MagicMock

import httpx
import pytest

from free_claude_code.config import env_migrations, paths
from free_claude_code.config.env_migrations import atomic_write_managed_config
from free_claude_code.config.loader import ManagedConfigStore
from free_claude_code.config.settings import Settings
from free_claude_code.core.json_types import JsonObject, is_wire_dict
from smoke.lib import child_process
from smoke.lib import e2e as smoke_e2e
from smoke.lib import http as smoke_http
from smoke.lib import server as smoke_server
from smoke.lib.child_process import (
    cmd_fcc_server,
    cmd_python_c,
    run_captured_text,
)
from smoke.lib.client_environment import isolated_dsh_env, provider_credential_env_keys
from smoke.lib.client_output import (
    access_request_count,
    json_object_lines,
    trace_log_events,
)
from smoke.lib.config import ProviderModel, SmokeConfig
from smoke.lib.e2e import ConversationDriver
from smoke.lib.http import collect_message_stream
from smoke.lib.server import RunningServer
from smoke.product import test_provider_product_live as provider_smoke


def test_isolated_smoke_client_uses_server_token_without_importing_legacy_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    original = paths.managed_env_path()
    _ = atomic_write_managed_config(
        {"ANTHROPIC_AUTH_TOKEN": "server-token"}, path=original
    )
    original_bytes = original.read_bytes()
    server_settings = ManagedConfigStore().read({}).settings
    legacy = tmp_path / "legacy.env"
    _ = legacy.write_text(
        "ANTHROPIC_AUTH_TOKEN=legacy-token\nGROQ_API_KEY=legacy-provider-secret\n"
    )
    legacy_bytes = legacy.read_bytes()
    monkeypatch.setattr(env_migrations, "verified_checkout_env_path", lambda: legacy)
    monkeypatch.delenv("FCC_ENV_FILE", raising=False)

    env = isolated_dsh_env(
        tmp_path=tmp_path,
        server_port=4567,
        auth_token=server_settings.proxy_auth_token,
        credential_env_keys=provider_credential_env_keys(),
    )
    monkeypatch.setattr(paths, "config_dir_path", lambda: Path(env["HOME"]) / ".fcc")
    process = {"ANTHROPIC_AUTH_TOKEN": "conflicting-process-token"}
    store = ManagedConfigStore()
    store.initialize(process)
    snapshot = store.read(process)

    assert snapshot.settings.proxy_auth_token == server_settings.proxy_auth_token
    assert "GROQ_API_KEY" not in snapshot.managed
    assert original.read_bytes() == original_bytes
    assert legacy.read_bytes() == legacy_bytes


def test_smoke_counts_access_records_once_in_mixed_logs() -> None:
    access = '127.0.0.1:1234 - "POST /v1/responses HTTP/1.1" 200'
    record = json.dumps({"text": access + "\n", "record": {"message": access}})
    other_messages = (
        '127.0.0.1:1234 - "GET /v1/responses HTTP/1.1" 200',
        '127.0.0.1:1234 - "POST /v1/responses/extra HTTP/1.1" 200',
        '127.0.0.1:1234 - "POST /v1/chat/completions HTTP/1.1" 200',
    )
    output = "\n".join(
        [access, record, access, record, "{malformed", "[]", "null", '{"record":null}']
        + [json.dumps({"record": {"message": message}}) for message in other_messages]
        + [json.dumps({"text": access, "record": {"message": "unrelated"}})]
    )

    assert access_request_count(output, "POST", "/v1/responses") == 2


def test_smoke_reads_native_trace_events_from_mixed_subprocess_output() -> None:
    output = (
        'INFO: server started\n{"type":"result"}\n'
        '{"text":"ordinary log record\\n","record":{"extra":{}}}\n'
        '{"text":"trace event\\n","record":{"extra":{"trace_payload":'
        '{"stage":"execution","event":"test.completed","source":"test","status":200}}}}\n'
    )
    assert trace_log_events(output) == [
        {
            "stage": "execution",
            "event": "test.completed",
            "source": "test",
            "status": 200,
        }
    ]
    assert {"type": "result"} in json_object_lines(output)


def test_fcc_server_command_uses_cli_entrypoint() -> None:
    assert cmd_fcc_server() == [
        child_process.python_exe(),
        "-c",
        "from smoke.lib.server_runtime import serve; serve()",
    ]


def test_start_server_disables_cli_admin_browser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ManagedConfigStore().initialize({})
    captured: dict[str, object] = {}

    class FakeProcess:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            captured["command"] = command
            captured.update(kwargs)

        def poll(self) -> int | None:
            return None

    config = SmokeConfig(
        root=tmp_path,
        results_dir=tmp_path / "results",
        live=True,
        interactive=False,
        targets=frozenset(),
        provider_matrix=frozenset(),
        timeout_s=1.0,
        prompt="",
        claude_bin="claude",
        worker_id="test",
        settings=Settings(),
    )

    monkeypatch.setattr(smoke_server, "find_free_port", lambda: 4567)
    monkeypatch.setattr(smoke_server.subprocess, "Popen", FakeProcess)

    def replace_wait_for_health(_server: object, *, timeout_s: object) -> None:
        return None

    monkeypatch.setattr(smoke_server, "_wait_for_health", replace_wait_for_health)

    def replace_stop_process(_process: object) -> None:
        return None

    monkeypatch.setattr(smoke_server, "_stop_process", replace_stop_process)

    with smoke_server.start_server(config):
        pass

    env = captured["env"]
    assert is_wire_dict(env)
    assert env["FCC_OPEN_BROWSER"] == "0"
    assert env["HOST"] == "127.0.0.1"
    assert env["PORT"] == "4567"


def test_collect_message_stream_explicitly_requests_sse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def fake_stream(_method: str, _url: str, **kwargs: object) -> _FakeStreamResponse:
        captured.update(kwargs)
        return _FakeStreamResponse()

    monkeypatch.setattr(smoke_http.httpx, "stream", fake_stream)
    payload: JsonObject = {"model": "m", "messages": [], "stream": False}

    events = collect_message_stream(
        _running_server(tmp_path),
        payload,
        _smoke_config(tmp_path),
        headers={"authorization": "Bearer test"},
    )

    assert captured["json"] == {**payload, "stream": True}
    assert payload["stream"] is False
    assert events[-1].event == "message_stop"


def test_conversation_driver_explicitly_requests_sse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def fake_stream(_method: str, _url: str, **kwargs: object) -> _FakeStreamResponse:
        captured.update(kwargs)
        return _FakeStreamResponse()

    monkeypatch.setattr(smoke_e2e.httpx, "stream", fake_stream)
    payload: JsonObject = {"model": "m", "messages": [], "stream": False}

    turn = ConversationDriver(
        _running_server(tmp_path),
        _smoke_config(tmp_path),
    ).stream(payload, headers={"authorization": "Bearer test"})

    assert captured["json"] == {**payload, "stream": True}
    assert payload["stream"] is False
    assert turn.request["stream"] is True
    assert turn.events[-1].event == "message_stop"


def test_smoke_conversation_identity_survives_turns_and_tool_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = []

    def fake_stream(
        _method: str, _url: str, *, headers: Mapping[str, str], **kwargs: object
    ) -> _FakeStreamResponse:
        captured.append(httpx.Headers(headers))
        return _FakeStreamResponse()

    monkeypatch.setattr(smoke_e2e.httpx, "stream", fake_stream)
    server, config = _running_server(tmp_path), _smoke_config(tmp_path)
    conversation = ConversationDriver(server, config)
    _ = conversation.ask("First turn")
    _ = conversation.ask("Second turn")
    _ = conversation.stream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tool-1",
                            "content": "done",
                        }
                    ],
                }
            ]
        }
    )
    _ = ConversationDriver(server, config).ask("Different conversation")

    assert captured[0]["x-opencode-session"] != ""
    assert len({h["x-opencode-session"] for h in captured[:3]}) == 1
    assert captured[3]["x-opencode-session"] != captured[0]["x-opencode-session"]
    assert all(h["user-agent"].startswith("fcc-smoke/") for h in captured)


@pytest.mark.parametrize(
    "helper", [smoke_http.collect_message_stream, smoke_http.post_json]
)
def test_standalone_smoke_requests_identify_themselves_without_changing_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, helper: Callable[..., object]
) -> None:
    captured = []

    def capture(
        *args: object, headers: Mapping[str, str], **kwargs: object
    ) -> _FakeStreamResponse:
        captured.append(httpx.Headers(headers))
        return _FakeStreamResponse()

    monkeypatch.setattr(smoke_http.httpx, "stream", capture)
    monkeypatch.setattr(smoke_http.httpx, "post", capture)
    args: list[object] = [_running_server(tmp_path)]
    if helper is smoke_http.post_json:
        args.append("/v1/messages")
    args += [{"messages": []}, _smoke_config(tmp_path)]
    explicit = {
        "Authorization": "Bearer explicit",
        "X-OpenCode-Session": "caller",
        "User-Agent": "caller/1.0",
    }
    _ = helper(*args)
    _ = helper(*args)
    _ = helper(*args, headers=explicit)
    _ = helper(*args, headers={})

    assert captured[0]["x-opencode-session"] != captured[1]["x-opencode-session"]
    assert captured[0]["user-agent"].startswith("fcc-smoke/")
    assert captured[2] == httpx.Headers(explicit)
    assert "authorization" not in captured[3]
    assert explicit["X-OpenCode-Session"] == "caller"


def test_provider_responses_smoke_sends_conversation_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = []

    class ResponsesStream(_FakeStreamResponse):
        @override
        def iter_lines(self) -> Iterator[str]:
            return iter(
                (
                    "event: response.created",
                    "data: {}",
                    "",
                    "event: response.output_text.delta",
                    'data: {"delta":"ok"}',
                    "",
                    "event: response.completed",
                    "data: {}",
                    "",
                )
            )

    def capture(
        *args: object, headers: Mapping[str, str], **kwargs: object
    ) -> ResponsesStream:
        captured.append(httpx.Headers(headers))
        return ResponsesStream()

    def replace_server_for_provider(*args: object) -> nullcontext[RunningServer]:
        return nullcontext(_running_server(tmp_path))

    monkeypatch.setattr(
        provider_smoke,
        "server_for_provider",
        replace_server_for_provider,
    )
    monkeypatch.setattr(provider_smoke.httpx, "stream", capture)
    model = ProviderModel("opencode_go", "opencode_go/minimax-m2.7", "test")
    for _ in range(2):
        provider_smoke.test_provider_codex_responses_text_e2e(
            _smoke_config(tmp_path), model
        )
    assert captured[0]["x-opencode-session"] != captured[1]["x-opencode-session"]
    assert all(h["user-agent"].startswith("fcc-smoke/") for h in captured)


def test_disconnect_smoke_reuses_identity_for_followup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = []

    def capture(
        *args: object, headers: Mapping[str, str], **kwargs: object
    ) -> _FakeStreamResponse:
        captured.append(httpx.Headers(headers))
        return _FakeStreamResponse()

    def replace_server_for_provider(*args: object) -> nullcontext[RunningServer]:
        return nullcontext(_running_server(tmp_path))

    monkeypatch.setattr(
        provider_smoke,
        "server_for_provider",
        replace_server_for_provider,
    )
    monkeypatch.setattr(provider_smoke.httpx, "stream", capture)

    def replace_get(*args: object, **kwargs: object) -> httpx.Response:
        return httpx.Response(200)

    monkeypatch.setattr(provider_smoke.httpx, "get", replace_get)
    model = ProviderModel("opencode_go", "opencode_go/minimax-m2.7", "test")
    provider_smoke.test_provider_disconnect_e2e(_smoke_config(tmp_path), model)

    assert len(captured) == 2
    assert captured[0]["x-opencode-session"] == captured[1]["x-opencode-session"]
    assert all(h["user-agent"].startswith("fcc-smoke/") for h in captured)


def test_run_captured_text_uses_utf8_replacement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: dict[str, object] = {}

    def fake_run(
        command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        calls["command"] = command
        calls.update(kwargs)
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="ok",
            stderr="",
        )

    monkeypatch.setattr(child_process.subprocess, "run", fake_run)

    result = run_captured_text(
        ("cmd", "arg"),
        cwd=tmp_path,
        env={"FCC_TEST": "1"},
        timeout=1.0,
    )

    assert result.stdout == "ok"
    assert calls["command"] == ["cmd", "arg"]
    assert calls["cwd"] == tmp_path
    assert calls["env"] == {"FCC_TEST": "1"}
    assert calls["capture_output"] is True
    assert calls["text"] is True
    assert calls["encoding"] == "utf-8"
    assert calls["errors"] == "replace"
    assert calls["timeout"] == 1.0
    assert calls["check"] is False


def test_run_captured_text_replaces_invalid_utf8_bytes(tmp_path: Path) -> None:
    result = run_captured_text(
        cmd_python_c(
            "import sys; "
            "sys.stdout.buffer.write(bytes([0x8f])); "
            "sys.stderr.buffer.write(bytes([0x8f]))"
        ),
        cwd=tmp_path,
        timeout=10.0,
    )

    assert result.returncode == 0
    assert result.stdout == "\ufffd"
    assert result.stderr == "\ufffd"


class _FakeStreamResponse:
    status_code = 200

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return

    def iter_lines(self) -> Iterator[str]:
        return iter(
            (
                "event: message_start",
                'data: {"type":"message_start","message":{}}',
                "",
                "event: content_block_start",
                'data: {"type":"content_block_start","index":0,'
                '"content_block":{"type":"text","text":""}}',
                "",
                "event: content_block_delta",
                'data: {"type":"content_block_delta","index":0,'
                '"delta":{"type":"text_delta","text":"ok"}}',
                "",
                "event: content_block_stop",
                'data: {"type":"content_block_stop","index":0}',
                "",
                "event: message_stop",
                'data: {"type":"message_stop"}',
                "",
            )
        )


def _smoke_config(tmp_path: Path) -> SmokeConfig:
    return SmokeConfig(
        root=tmp_path,
        results_dir=tmp_path / "results",
        live=False,
        interactive=False,
        targets=frozenset(),
        provider_matrix=frozenset(),
        timeout_s=1.0,
        prompt="",
        claude_bin="claude",
        worker_id="test",
        settings=Settings(),
    )


def _running_server(tmp_path: Path) -> RunningServer:
    return RunningServer(
        base_url="http://127.0.0.1:1234",
        port=1234,
        log_path=tmp_path / "server.log",
        process=MagicMock(spec=subprocess.Popen),
    )
