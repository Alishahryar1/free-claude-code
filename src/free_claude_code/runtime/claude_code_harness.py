"""Claude Code CLI adapter for FCC-owned coding conversations."""

import asyncio
import hashlib
import json
import os
import shutil
import signal
import subprocess
import uuid
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from free_claude_code.application.code_sessions.models import (
    CodeCatalog,
    CodeConflictError,
    CodeMode,
    CodeModel,
    CodeUnavailableError,
    CodeValidationError,
    HarnessEvent,
    ItemUpdate,
    NativeHistoryMissing,
    NativeThread,
    RunStatus,
)
from free_claude_code.application.code_sessions.ports import EventSink, HarnessSelection
from free_claude_code.application.model_catalog import read_model_catalog
from free_claude_code.application.ports import RequestRuntimePort
from free_claude_code.cli.process_registry import register_pid, unregister_pid
from free_claude_code.config.model_refs import split_provider_model_ref
from free_claude_code.config.server_urls import local_proxy_root_url
from free_claude_code.core.json_types import JsonObject, load_json_value
from free_claude_code.harnesses.claude import (
    CLAUDE_BINARY_NAME,
    build_claude_proxy_env,
)

_EFFORTS = ("off", "low", "medium", "high", "xhigh", "max")
_STREAM_READER_LIMIT = 1024 * 1024


class ClaudeCodeConnection:
    def __init__(
        self,
        binary: str,
        cwd: str,
        env: Mapping[str, str],
        sink: EventSink,
        configuration_key: str,
    ) -> None:
        self.generation = str(uuid.uuid4())
        self.thread_id: str | None = None
        self._binary = binary
        self._cwd = cwd
        self._env = dict(env)
        self._sink = sink
        self._configuration_key = configuration_key
        self._process: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task[None] | None = None
        self._turn_id: str | None = None
        self._stopping = False
        self._closed = False
        self._has_run = False
        self._stderr_tail = bytearray()

    def supports(self, selection: HarnessSelection) -> bool:
        return (
            not self._closed and selection.configuration_key == self._configuration_key
        )

    async def create_thread(self) -> NativeThread:
        self.thread_id = str(uuid.uuid4())
        return NativeThread(self.thread_id, permission_defaults={})

    async def resume_thread(self, thread_id: str) -> NativeThread:
        _ = self._transcript_path(thread_id)
        self.thread_id = thread_id
        self._has_run = True
        return NativeThread(thread_id, permission_defaults={})

    async def read_thread(self, thread_id: str) -> NativeThread:
        _ = self._transcript_path(thread_id)
        return NativeThread(thread_id, permission_defaults={})

    async def start_turn(
        self,
        text: str,
        selection: HarnessSelection,
        client_id: str,
        permission_defaults: JsonObject,
    ) -> str:
        del client_id, permission_defaults
        if self._closed or self._task is not None:
            raise CodeConflictError("Claude Code already has an active turn.")
        if self.thread_id is None or self.thread_id == "":
            raise CodeUnavailableError("Claude Code session has not been started.")
        if not self.supports(selection):
            raise CodeUnavailableError(
                "Claude Code configuration changed. Retry the turn."
            )
        turn_id = str(uuid.uuid4())
        self._turn_id = turn_id
        self._stopping = False
        self._task = asyncio.create_task(
            self._run(text, selection, turn_id), name="fcc-claude-code-turn"
        )
        return turn_id

    async def interrupt(self, turn_id: str) -> None:
        process = self._process
        if (
            self._turn_id != turn_id
            or process is None
            or process.returncode is not None
        ):
            return
        self._stopping = True
        if os.name == "nt":
            await _kill_process_tree(process)
        else:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGINT)

    async def emit(self, event: HarnessEvent) -> None:
        await self._sink(event)

    def prepare_answer(self, request_id: str | int, answer: JsonObject) -> JsonObject:
        del request_id, answer
        raise CodeConflictError("Claude Code does not have an active prompt.")

    async def respond(self, request_id: str | int, response: JsonObject) -> None:
        del request_id, response
        raise CodeConflictError("Claude Code does not have an active prompt.")

    async def delete_thread(self, thread_id: str) -> None:
        transcript = self._transcript_path(thread_id)
        try:
            transcript.unlink()
        except FileNotFoundError:
            raise NativeHistoryMissing(
                "Claude Code conversation was not found."
            ) from None
        except OSError as exc:
            raise CodeUnavailableError(
                "Claude Code conversation could not be deleted."
            ) from exc

    async def close(self) -> None:
        self._closed = True
        task = self._task
        if task is None:
            return
        process = self._process
        if process is not None and process.returncode is None:
            self._stopping = True
            await _kill_process_tree(process)
        elif process is None:
            # close() raced with start_turn(): the turn task was created but
            # _run() has not yet assigned _process. Cancel the task so the
            # never-started subprocess is not left running.
            _ = task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _run(self, text: str, selection: HarnessSelection, turn_id: str) -> None:
        status: RunStatus = "completed"
        message: str | None = None
        details: JsonObject = {}
        try:
            if self._closed:
                status = "interrupted"
                message = "Claude Code turn was interrupted."
                return
            self._stderr_tail.clear()
            command = [
                self._binary,
                "--print",
                "--verbose",
                "--output-format",
                "stream-json",
                "--input-format",
                "stream-json",
                "--include-partial-messages",
                "--model",
                selection.model,
            ]
            if selection.mode == "ask":
                command.extend(("--permission-mode", "plan"))
            elif selection.mode == "auto_review":
                command.extend(("--permission-mode", "acceptEdits"))
            elif selection.mode == "full_access":
                command.append("--dangerously-skip-permissions")
            if (
                selection.reasoning_effort is not None
                and selection.reasoning_effort != ""
                and selection.reasoning_effort != "off"
            ):
                command.extend(("--effort", selection.reasoning_effort))
            if self._has_run:
                command.extend(
                    ("--resume", self.thread_id if self.thread_id is not None else "")
                )
            else:
                command.extend(
                    (
                        "--session-id",
                        self.thread_id if self.thread_id is not None else "",
                    )
                )
            self._process = await asyncio.create_subprocess_exec(
                *command,
                cwd=self._cwd,
                env=self._env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
                limit=_STREAM_READER_LIMIT,
            )
            register_pid(self._process.pid)
            if self._closed:
                self._stopping = True
                status = "interrupted"
                message = "Claude Code turn was interrupted."
                return
            assert self._process.stdin is not None
            self._process.stdin.write(
                (
                    json.dumps(
                        {
                            "type": "user",
                            "message": {"role": "user", "content": text},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                ).encode()
            )
            await self._process.stdin.drain()
            self._process.stdin.close()
            await self.emit(
                HarnessEvent(
                    self.generation, self.thread_id, "turn_started", turn_id=turn_id
                )
            )
            assert self._process.stdout is not None
            stderr_task = asyncio.create_task(self._read_stderr(self._process))
            output = _StreamOutput(self, turn_id)
            result_error: str | None = None
            async for line in self._process.stdout:
                if len(line.strip()) == 0:
                    continue
                try:
                    value = load_json_value(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    new_result_error = await output.consume(value)
                    if new_result_error is not None and new_result_error != "":
                        result_error = new_result_error
            return_code = await self._process.wait()
            await stderr_task
            self._has_run = self._has_saved_transcript()
            if self._stopping:
                status = "interrupted"
            elif result_error is not None and result_error != "":
                status, message = "failed", self._redact(result_error)
            elif return_code != 0:
                status = "failed"
                stderr_message = self._redact(
                    self._stderr_tail.decode("utf-8", errors="replace").strip()
                )
                message = (
                    stderr_message
                    if len(stderr_message) > 0
                    else f"Claude Code exited with status {return_code}."
                )
            elif not output.has_text and not output.has_tool:
                status = "failed"
                message = "Claude Code returned no response."
            details = {"exit_code": return_code}
        except asyncio.CancelledError:
            status, message = "interrupted", "Claude Code turn was interrupted."
            raise
        except Exception as exc:
            status = "interrupted" if self._stopping else "failed"
            message = (
                "Claude Code could not start or complete this turn."
                if isinstance(exc, OSError)
                else str(exc)
            )
        finally:
            process = self._process
            if process is not None:
                if process.returncode is None:
                    await _kill_process_tree(process)
                unregister_pid(process.pid)
            if self.thread_id is not None:
                try:
                    self._has_run = self._has_saved_transcript()
                except CodeUnavailableError as error:
                    self._has_run = False
                    status = "failed"
                    message = str(error)
            self._process = None
            self._task = None
            await self.emit(
                HarnessEvent(
                    self.generation,
                    self.thread_id,
                    "turn_completed",
                    turn_id=turn_id,
                    status=status,
                    message=message,
                    error_details=details,
                )
            )

    async def _read_stderr(self, process: asyncio.subprocess.Process) -> None:
        assert process.stderr is not None
        while len(chunk := await process.stderr.read(8192)) > 0:
            self._stderr_tail.extend(chunk)
            del self._stderr_tail[:-8192]

    def _redact(self, text: str) -> str:
        for key, value in self._env.items():
            if len(value) > 0 and any(
                part in key.upper()
                for part in ("TOKEN", "API_KEY", "PASSWORD", "SECRET")
            ):
                text = text.replace(value, "[redacted]")
        return text[-1000:]

    def _transcript_path(self, thread_id: str) -> Path:
        try:
            _ = uuid.UUID(thread_id)
        except ValueError:
            raise NativeHistoryMissing(
                "Claude Code conversation was not found."
            ) from None
        config_dir = Path(self._env.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))
        projects = config_dir / "projects"
        if not projects.is_dir():
            raise NativeHistoryMissing("Claude Code conversation was not found.")
        matches = []
        for project in projects.iterdir():
            if project.is_symlink() or not project.is_dir():
                continue
            transcript = project / f"{thread_id}.jsonl"
            if transcript.is_symlink():
                continue
            if transcript.is_file():
                matches.append(transcript)
        if len(matches) > 1:
            raise CodeUnavailableError(
                "Claude Code conversation ID is ambiguous across project history."
            )
        if len(matches) > 0:
            return matches[0]
        raise NativeHistoryMissing("Claude Code conversation was not found.")

    def _has_saved_transcript(self) -> bool:
        if self.thread_id is None:
            return False
        try:
            _ = self._transcript_path(self.thread_id)
        except NativeHistoryMissing:
            return False
        return True


class _StreamOutput:
    def __init__(self, connection: ClaudeCodeConnection, turn_id: str) -> None:
        self.connection = connection
        self.turn_id = turn_id
        self.message_index: int = 0
        self.blocks: dict[int, tuple[str, str, str]] = {}
        self.texts: dict[int, str] = {}
        self.has_text = False
        self.has_tool = False

    async def consume(self, value: JsonObject) -> str | None:
        kind = value.get("type")
        if kind == "stream_event":
            event = value.get("event")
            if isinstance(event, dict):
                return await self._stream_event(event)
        if kind == "result" and value.get("is_error") is True:
            result = value.get("result")
            return (
                result
                if isinstance(result, str) and len(result) > 0
                else "Claude Code reported an error."
            )
        if kind == "result" and not self.has_text:
            result = value.get("result")
            if isinstance(result, str) and len(result) > 0:
                self.has_text = True
                await self._item(
                    ItemUpdate(
                        self.turn_id, "result", "text", text=result, complete=True
                    )
                )
        return None

    async def _stream_event(self, event: JsonObject) -> str | None:
        kind = event.get("type")
        if kind == "message_start":
            self.message_index += 1
            self.blocks.clear()
            self.texts.clear()
            return None
        index = event.get("index")
        if not isinstance(index, int):
            return None
        if kind == "content_block_start":
            block = event.get("content_block")
            if isinstance(block, dict):
                block_type = block.get("type")
                if block_type == "tool_use":
                    block_id = block.get("id")
                    name = block.get("name")
                    if isinstance(block_id, str) and isinstance(name, str):
                        self.blocks[index] = (block_id, name, "")
            return None
        if kind == "content_block_delta":
            delta = event.get("delta")
            if not isinstance(delta, dict):
                return None
            if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                self.has_text = True
                self.texts[index] = self.texts.get(index, "") + delta["text"]
                await self._item(
                    ItemUpdate(
                        self.turn_id,
                        f"text-{self.message_index}-{index}",
                        "text",
                        text=self.texts[index],
                    )
                )
            elif delta.get("type") == "input_json_delta" and index in self.blocks:
                block_id, name, partial = self.blocks[index]
                partial += str(delta.get("partial_json", ""))
                self.blocks[index] = (block_id, name, partial)
            return None
        if kind == "content_block_stop":
            if index in self.blocks:
                block_id, name, partial = self.blocks.pop(index)
                self.has_tool = True
                await self._item(
                    ItemUpdate(
                        self.turn_id,
                        f"tool-{block_id}",
                        "tool",
                        title=name,
                        detail=partial,
                        complete=True,
                    )
                )
            elif index in self.texts:
                await self._item(
                    ItemUpdate(
                        self.turn_id,
                        f"text-{self.message_index}-{index}",
                        "text",
                        text=self.texts[index],
                        complete=True,
                    )
                )
            return None
        return None

    async def _item(self, item: ItemUpdate) -> None:
        await self.connection.emit(
            HarnessEvent(
                self.connection.generation,
                self.connection.thread_id,
                "item",
                turn_id=self.turn_id,
                item=item,
            )
        )


@dataclass(frozen=True, slots=True)
class _ClaudeCodeSelection:
    binary: str
    cwd_env: Mapping[str, str] = field(repr=False)
    configuration_key: str
    model: str
    reasoning_effort: str | None
    mode: CodeMode

    async def open(self, cwd: str, sink: EventSink) -> ClaudeCodeConnection:
        return ClaudeCodeConnection(
            self.binary, cwd, self.cwd_env, sink, self.configuration_key
        )


class ClaudeCodeHarnessFactory:
    def __init__(
        self,
        runtime: RequestRuntimePort,
        *,
        binary: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._runtime = runtime
        self._binary = binary
        self._env = env

    def availability(self) -> tuple[bool, str | None]:
        if (self._binary is not None and self._binary != "") or shutil.which(
            CLAUDE_BINARY_NAME
        ) is not None:
            return True, None
        return (
            False,
            "Claude Code is not installed. Install it from https://docs.anthropic.com/en/docs/claude-code/overview.",
        )

    def catalog(self) -> CodeCatalog:
        settings = self._runtime.current_settings()
        models = read_model_catalog(self._runtime, settings).models
        return CodeCatalog(
            settings.model,
            tuple(
                _model_option(
                    model.provider_model_ref,
                    model.display_name,
                    model.supports_reasoning,
                    model.context_window_tokens,
                )
                for model in models
            ),
        )

    async def prepare(
        self, model: str, reasoning_effort: str | None, mode: CodeMode
    ) -> _ClaudeCodeSelection:
        binary = (
            self._binary
            if self._binary is not None and self._binary != ""
            else shutil.which(CLAUDE_BINARY_NAME)
        )
        if binary is None:
            _available, unavailable_message = self.availability()
            raise CodeUnavailableError(
                unavailable_message
                if unavailable_message is not None and unavailable_message != ""
                else "Claude Code is not installed."
            )
        snapshot = await self._runtime.wait_for_model_catalog(model)
        settings = snapshot.settings
        catalog = read_model_catalog(snapshot, settings)
        selected = next(
            (entry for entry in catalog.models if entry.provider_model_ref == model),
            None,
        )
        if selected is None:
            raise CodeValidationError(
                "This model is unavailable. Choose another model."
            )
        option = _model_option(
            selected.provider_model_ref,
            selected.display_name,
            selected.supports_reasoning,
            selected.context_window_tokens,
        )
        if (
            reasoning_effort is not None
            and reasoning_effort not in option.reasoning_efforts
        ):
            raise CodeValidationError(
                "This effort is unavailable. Choose another effort."
            )
        effort = (
            reasoning_effort
            if reasoning_effort is not None and reasoning_effort != ""
            else option.default_reasoning_effort
        )
        proxy_root = local_proxy_root_url(settings)
        env = build_claude_proxy_env(
            proxy_root_url=proxy_root,
            auth_token=settings.proxy_auth_token,
            base_env=self._env if self._env is not None else os.environ,
        )
        key = hashlib.sha256(
            json.dumps(
                [proxy_root, settings.proxy_auth_token], separators=(",", ":")
            ).encode()
        ).hexdigest()
        return _ClaudeCodeSelection(
            binary,
            env,
            key,
            model,
            effort,
            mode,
        )

    async def open_history(self, cwd: str, sink: EventSink) -> ClaudeCodeConnection:
        binary = (
            self._binary
            if self._binary is not None and self._binary != ""
            else shutil.which(CLAUDE_BINARY_NAME)
        )
        if binary is None:
            _available, unavailable_message = self.availability()
            raise CodeUnavailableError(
                unavailable_message
                if unavailable_message is not None and unavailable_message != ""
                else "Claude Code is not installed."
            )
        settings = self._runtime.current_settings()
        proxy_root = local_proxy_root_url(settings)
        env = build_claude_proxy_env(
            proxy_root_url=proxy_root,
            auth_token=settings.proxy_auth_token,
            base_env=self._env if self._env is not None else os.environ,
        )
        key = hashlib.sha256(
            json.dumps(
                [proxy_root, settings.proxy_auth_token], separators=(",", ":")
            ).encode()
        ).hexdigest()
        return ClaudeCodeConnection(binary, cwd, env, sink, key)


def _model_option(
    model: str,
    display_name: str,
    supports_reasoning: bool | None,
    context_window_tokens: int | None,
) -> CodeModel:
    provider_id, model_name = split_provider_model_ref(model)
    efforts = _EFFORTS if supports_reasoning is not False else ("off",)
    return CodeModel(
        id=model,
        display_name=display_name,
        provider_id=provider_id,
        model_name=model_name,
        reasoning_efforts=efforts,
        default_reasoning_effort="medium" if "medium" in efforts else "off",
        context_window_tokens=context_window_tokens,
    )


async def _kill_process_tree(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    if os.name == "nt":
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/PID",
            str(process.pid),
            "/T",
            "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        await killer.wait()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    await process.wait()
