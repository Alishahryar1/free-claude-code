import asyncio
import json
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from free_claude_code.application.code_sessions.models import (
    CodeMode,
    HarnessEvent,
)
from free_claude_code.application.code_sessions.ports import (
    EventSink,
    HarnessConnection,
)
from free_claude_code.runtime.claude_code_harness import ClaudeCodeConnection


def _patch_fake_cli_spawn(monkeypatch: pytest.MonkeyPatch, executable: Path) -> None:
    if os.name != "nt":
        return
    subprocess_exec = cast(
        Callable[..., Awaitable[asyncio.subprocess.Process]],
        asyncio.create_subprocess_exec,
    )

    async def spawn(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        if len(args) > 0 and args[0] == str(executable):
            return await subprocess_exec(
                sys.executable, str(executable), *args[1:], **kwargs
            )
        return await subprocess_exec(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)


@dataclass(frozen=True)
class Selection:
    model: str = "provider/model"
    mode: CodeMode = "full_access"
    reasoning_effort: str | None = "high"
    configuration_key: str = "config"

    async def open(self, cwd: str, sink: EventSink) -> HarnessConnection:
        del cwd, sink
        raise AssertionError("This test selection is not used to open a connection")


@pytest.mark.asyncio
async def test_cli_streams_prompt_on_stdin_and_resumes_native_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = tmp_path / "arguments.jsonl"
    inputs = tmp_path / "inputs.jsonl"
    executable = tmp_path / "fake-claude"
    _ = executable.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys

with open(os.environ["FCC_TEST_ARGUMENTS"], "a") as output:
    output.write(json.dumps(sys.argv[1:]) + chr(10))
with open(os.environ["FCC_TEST_INPUTS"], "a") as output:
    output.write(sys.stdin.readline())
session_arg = "--session-id" if "--session-id" in sys.argv else "--resume"
session_id = sys.argv[sys.argv.index(session_arg) + 1]
history = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "work")
os.makedirs(history, exist_ok=True)
open(os.path.join(history, session_id + ".jsonl"), "a").close()
print(json.dumps({"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}}), flush=True)
print(json.dumps({"type":"stream_event","event":{"type":"content_block_stop","index":0}}), flush=True)
print(json.dumps({"type":"result","is_error":False,"result":"Hello"}), flush=True)
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    env = {
        **os.environ,
        "FCC_TEST_ARGUMENTS": str(arguments),
        "FCC_TEST_INPUTS": str(inputs),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude-config"),
    }
    events: list[HarnessEvent] = []
    completed = asyncio.Event()

    async def sink(event: HarnessEvent) -> None:
        events.append(event)
        if event.kind == "turn_completed":
            completed.set()

    connection = ClaudeCodeConnection(
        str(executable), str(tmp_path), env, sink, "config"
    )
    _patch_fake_cli_spawn(monkeypatch, executable)
    native = await connection.create_thread()
    try:
        turn_id = await connection.start_turn(
            "secret prompt text", Selection(), "client", {}
        )
        await asyncio.wait_for(completed.wait(), 3)
        completed.clear()
        second_turn_id = await connection.start_turn(
            "continue", Selection(), "client-2", {}
        )
        await asyncio.wait_for(completed.wait(), 3)

        calls = [json.loads(line) for line in arguments.read_text().splitlines()]
        messages = [json.loads(line) for line in inputs.read_text().splitlines()]
        assert "--session-id" in calls[0]
        assert native.id in calls[0]
        assert "--resume" in calls[1]
        assert native.id in calls[1]
        assert "--model" in calls[0] and "provider/model" in calls[0]
        assert "--dangerously-skip-permissions" in calls[0]
        assert "secret prompt text" not in calls[0]
        assert messages[0]["message"]["content"] == "secret prompt text"
        assert messages[1]["message"]["content"] == "continue"
        assert [event.kind for event in events].count("turn_completed") == 2
        text_items = [
            event.item
            for event in events
            if event.kind == "item" and event.item is not None
        ]
        turn_ids = {event.turn_id for event in events if event.kind == "turn_started"}
        assert turn_ids == {turn_id, second_turn_id}
        assert all(item.turn_id in turn_ids for item in text_items)
        assert text_items[0].text == "Hello"
        assert text_items[-1].complete is True
    finally:
        await connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_first", [False, True])
async def test_first_unsuccessful_turn_reuses_session_id_without_history(
    tmp_path: Path,
    interrupt_first: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arguments = tmp_path / "arguments.jsonl"
    ready = tmp_path / "ready"
    first_run = tmp_path / "first-run"
    executable = tmp_path / "fake-claude"
    _ = executable.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys
import time

with open(os.environ["FCC_TEST_ARGUMENTS"], "a") as output:
    output.write(json.dumps(sys.argv[1:]) + chr(10))
open(os.environ["FCC_TEST_READY"], "w").close()
first = not os.path.exists(os.environ["FCC_TEST_FIRST_RUN"])
open(os.environ["FCC_TEST_FIRST_RUN"], "w").close()
sys.stdin.readline()
if first:
    if os.environ["FCC_TEST_INTERRUPT_FIRST"] == "1":
        time.sleep(30)
    print(json.dumps({"type":"result","is_error":True,"result":"failed"}), flush=True)
    sys.exit(1)
session_arg = "--session-id" if "--session-id" in sys.argv else "--resume"
session_id = sys.argv[sys.argv.index(session_arg) + 1]
history = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "work")
os.makedirs(history, exist_ok=True)
open(os.path.join(history, session_id + ".jsonl"), "a").close()
print(json.dumps({"type":"stream_event","event":{"type":"message_start","message":{}}}), flush=True)
print(json.dumps({"type":"stream_event","event":{"type":"content_block_start","index":0,"content_block":{"type":"text"}}}), flush=True)
print(json.dumps({"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"recovered"}}}), flush=True)
print(json.dumps({"type":"stream_event","event":{"type":"content_block_stop","index":0}}), flush=True)
print(json.dumps({"type":"result","is_error":False,"result":"recovered"}), flush=True)
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    env = {
        **os.environ,
        "FCC_TEST_ARGUMENTS": str(arguments),
        "FCC_TEST_INTERRUPT_FIRST": "1" if interrupt_first else "0",
        "FCC_TEST_READY": str(ready),
        "FCC_TEST_FIRST_RUN": str(first_run),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude-config"),
    }
    events: list[HarnessEvent] = []
    turn_started = asyncio.Event()
    completed = asyncio.Event()

    async def sink(event: HarnessEvent) -> None:
        events.append(event)
        if event.kind == "turn_started":
            turn_started.set()
        elif event.kind == "turn_completed":
            completed.set()

    connection = ClaudeCodeConnection(
        str(executable), str(tmp_path), env, sink, "config"
    )
    _patch_fake_cli_spawn(monkeypatch, executable)
    native = await connection.create_thread()
    try:
        first_turn_id = await connection.start_turn("first", Selection(), "client", {})
        if interrupt_first:
            await asyncio.wait_for(turn_started.wait(), 3)

            async def wait_until_ready() -> None:
                while not ready.exists():
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(wait_until_ready(), 3)
            await connection.interrupt(first_turn_id)
        await asyncio.wait_for(completed.wait(), 3)

        completed.clear()
        second_turn_id = await connection.start_turn(
            "second", Selection(), "client", {}
        )
        await asyncio.wait_for(completed.wait(), 3)

        calls = [json.loads(line) for line in arguments.read_text().splitlines()]
        assert "--session-id" in calls[0] and native.id in calls[0]
        assert "--session-id" in calls[1] and native.id in calls[1]
        completions = [event for event in events if event.kind == "turn_completed"]
        assert [event.status for event in completions] == [
            "interrupted" if interrupt_first else "failed",
            "completed",
        ]
        assert [event.turn_id for event in completions] == [
            first_turn_id,
            second_turn_id,
        ]
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_stream_reader_accepts_large_valid_jsonl_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    large_text = "x" * (128 * 1024)
    executable = tmp_path / "fake-claude"
    _ = executable.write_text(
        f"""#!/usr/bin/env python3
import json
import sys

sys.stdin.readline()
text = {large_text!r}
print(json.dumps({{"type":"stream_event","event":{{"type":"message_start","message":{{}}}}}}), flush=True)
print(json.dumps({{"type":"stream_event","event":{{"type":"content_block_start","index":0,"content_block":{{"type":"text"}}}}}}), flush=True)
print(json.dumps({{"type":"stream_event","event":{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":text}}}}}}), flush=True)
print(json.dumps({{"type":"stream_event","event":{{"type":"content_block_stop","index":0}}}}), flush=True)
print(json.dumps({{"type":"result","is_error":False,"result":"completed"}}), flush=True)
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    events: list[HarnessEvent] = []
    completed = asyncio.Event()

    async def sink(event: HarnessEvent) -> None:
        events.append(event)
        if event.kind == "turn_completed":
            completed.set()

    connection = ClaudeCodeConnection(
        str(executable), str(tmp_path), os.environ, sink, "config"
    )
    _patch_fake_cli_spawn(monkeypatch, executable)
    await connection.create_thread()
    try:
        await connection.start_turn("prompt", Selection(), "client", {})
        await asyncio.wait_for(completed.wait(), 3)
    finally:
        await connection.close()

    text_items = [
        event.item
        for event in events
        if event.kind == "item" and event.item is not None
    ]
    assert len(large_text) > 64 * 1024
    assert text_items[0].text == large_text
    assert text_items[-1].complete is True
    assert next(event for event in events if event.kind == "turn_completed").status == (
        "completed"
    )


@pytest.mark.asyncio
async def test_native_delete_removes_only_the_conversation_transcript(
    tmp_path: Path,
) -> None:
    config = tmp_path / "claude-config"
    project = config / "projects" / "work"
    project.mkdir(parents=True)
    thread_id = str(uuid.uuid4())
    transcript = project / f"{thread_id}.jsonl"
    _ = transcript.write_text("conversation", encoding="utf-8")
    other = project / "other.jsonl"
    _ = other.write_text("keep", encoding="utf-8")

    async def sink(event: HarnessEvent) -> None:
        del event

    connection = ClaudeCodeConnection(
        "claude", str(tmp_path), {"CLAUDE_CONFIG_DIR": str(config)}, sink, "config"
    )
    assert (await connection.read_thread(thread_id)).id == thread_id
    await connection.delete_thread(thread_id)
    assert not transcript.exists()
    assert other.read_text(encoding="utf-8") == "keep"


@pytest.mark.asyncio
async def test_text_items_are_distinct_across_streamed_messages(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "fake-claude"
    _ = executable.write_text(
        """#!/usr/bin/env python3
import json
import sys

sys.stdin.readline()
for text in ("first", "second"):
    print(json.dumps({"type":"stream_event","event":{"type":"message_start","message":{}}}), flush=True)
    print(json.dumps({"type":"stream_event","event":{"type":"content_block_start","index":0,"content_block":{"type":"text"}}}), flush=True)
    print(json.dumps({"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}}}), flush=True)
    print(json.dumps({"type":"stream_event","event":{"type":"content_block_stop","index":0}}), flush=True)
print(json.dumps({"type":"result","is_error":False,"result":"first second"}), flush=True)
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    events: list[HarnessEvent] = []
    completed = asyncio.Event()

    async def sink(event: HarnessEvent) -> None:
        events.append(event)
        if event.kind == "turn_completed":
            completed.set()

    connection = ClaudeCodeConnection(
        str(executable), str(tmp_path), os.environ, sink, "config"
    )
    await connection.create_thread()
    try:
        _ = await connection.start_turn("prompt", Selection(), "client", {})
        await asyncio.wait_for(completed.wait(), 3)
    finally:
        await connection.close()

    items = [
        event.item
        for event in events
        if event.kind == "item" and event.item is not None and event.item.complete
    ]
    assert [item.item_id for item in items] == ["text-1-0", "text-2-0"]
    assert [item.text for item in items] == ["first", "second"]


@pytest.mark.asyncio
async def test_close_during_process_start_does_not_send_turn_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = tmp_path / "fake-claude"
    prompt_file = tmp_path / "prompt"
    _ = executable.write_text(
        f"""#!/usr/bin/env python3
import pathlib
import sys
pathlib.Path({str(prompt_file)!r}).write_text(sys.stdin.readline())
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    events: list[HarnessEvent] = []
    started = asyncio.Event()
    continue_start = asyncio.Event()
    original_create = asyncio.create_subprocess_exec

    async def delayed_create(
        program: str,
        *args: str,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        stdin: int | None = None,
        stdout: int | None = None,
        stderr: int | None = None,
        limit: int = 2**16,
        creationflags: int = 0,
        start_new_session: bool = False,
    ) -> asyncio.subprocess.Process:
        started.set()
        await continue_start.wait()
        return await original_create(
            program,
            *args,
            cwd=cwd,
            env=env,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            limit=limit,
            creationflags=creationflags,
            start_new_session=start_new_session,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_create)

    async def sink(event: HarnessEvent) -> None:
        events.append(event)

    connection = ClaudeCodeConnection(
        str(executable), str(tmp_path), os.environ, sink, "config"
    )
    await connection.create_thread()
    _ = await connection.start_turn("do not send", Selection(), "client", {})
    await started.wait()
    closing = asyncio.create_task(connection.close())
    await asyncio.sleep(0)
    continue_start.set()
    await asyncio.wait_for(closing, 3)

    assert not prompt_file.exists()
    assert all(event.kind != "turn_started" for event in events)
