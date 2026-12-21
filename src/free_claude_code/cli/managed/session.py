"""Managed Claude Code subprocess session."""

import asyncio
import contextlib
import os
import subprocess
from collections.abc import AsyncGenerator
from pathlib import Path

from loguru import logger

from free_claude_code.cli.process_registry import (
    kill_pid_tree_best_effort,
    register_pid,
    unregister_pid,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.trace import trace_event

from .claude import (
    ManagedClaudeConfig,
    ManagedClaudeParseState,
    ManagedClaudeTaskRequest,
    build_managed_claude_invocation,
    parse_managed_claude_stdout_line,
)
from .diagnostics import classify_managed_claude_stderr

# Cap stderr capture so a runaway child cannot exhaust memory; pipe is still drained.
_MAX_STDERR_CAPTURE_BYTES = 256 * 1024


class ManagedClaudeSession:
    """Manages a single persistent Claude Code subprocess."""

    def __init__(
        self,
        workspace_path: str,
        proxy_root_url: str,
        allowed_dirs: list[str] | None = None,
        claude_bin: str = "claude",
        *,
        auth_token: str,
        log_raw_cli_diagnostics: bool = False,
    ):
        self.config = ManagedClaudeConfig(
            workspace_path=os.path.normpath(os.path.abspath(workspace_path)),
            proxy_root_url=proxy_root_url,
            allowed_dirs=[
                os.path.normpath(d)
                for d in (allowed_dirs if allowed_dirs is not None else [])
            ],
            claude_bin=claude_bin,
            auth_token=auth_token,
        )
        self.workspace = self.config.workspace_path
        self.proxy_root_url = self.config.proxy_root_url
        self.allowed_dirs = self.config.allowed_dirs
        self.claude_bin = self.config.claude_bin
        self.auth_token = self.config.auth_token
        self._log_raw_cli_diagnostics = log_raw_cli_diagnostics
        self.process: asyncio.subprocess.Process | None = None
        self.current_session_id: str | None = None
        self._is_busy = False
        self._cli_lock = asyncio.Lock()
        self._lifecycle_lock = asyncio.Lock()
        self._closed = False

    @staticmethod
    async def _drain_stderr_bounded(
        process: asyncio.subprocess.Process,
        *,
        max_bytes: int = _MAX_STDERR_CAPTURE_BYTES,
    ) -> bytes:
        """Read stderr concurrently with stdout to avoid subprocess pipe deadlocks.

        Retains at most ``max_bytes`` for logging; any excess is discarded, but
        the pipe is read until EOF so a noisy child cannot fill the buffer and
        block forever.
        """
        if process.stderr is None:
            return b""
        parts: list[bytes] = []
        received = 0
        while True:
            chunk = await process.stderr.read(65_536)
            if chunk == b"":
                break
            if received < max_bytes:
                take = min(len(chunk), max_bytes - received)
                if take != 0:
                    parts.append(chunk[:take])
                    received += take
            # If already at cap, keep reading and discarding until EOF.
        return b"".join(parts)

    @property
    def is_busy(self) -> bool:
        """Check if a task is currently running."""
        return self._is_busy

    async def start_task(
        self,
        prompt: str,
        session_id: str | None = None,
        fork_session: bool = False,
        image_path: Path | None = None,
    ) -> AsyncGenerator[JsonObject]:
        """
        Start a new task or continue an existing session.

        Args:
            prompt: The user's message/prompt
            session_id: Optional session ID to resume
            image_path: Optional path to an image to attach to the task

        Yields:
            Event dictionaries from the CLI
        """
        if image_path is not None:
            prompt = _embed_image_in_prompt(prompt, image_path)
        async with self._cli_lock:
            process: asyncio.subprocess.Process | None = None
            termination_confirmed = False
            try:
                async with self._lifecycle_lock:
                    if self._closed:
                        raise RuntimeError("Managed Claude session is closed.")
                    self._is_busy = True
                    invocation = build_managed_claude_invocation(
                        config=self.config,
                        request=ManagedClaudeTaskRequest(
                            prompt=prompt,
                            session_id=session_id,
                            fork_session=fork_session,
                            image_path=image_path,
                        ),
                        base_env=os.environ,
                    )

                    trace_event(
                        stage="claude_cli",
                        event="claude_cli.process.launch",
                        source="claude_cli",
                        **invocation.trace_metadata,
                    )

                    stdin_pipe = (
                        asyncio.subprocess.PIPE if image_path is not None else None
                    )
                    process = await asyncio.create_subprocess_exec(
                        *invocation.argv,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        stdin=stdin_pipe,
                        cwd=invocation.cwd,
                        env=invocation.env,
                        creationflags=subprocess.CREATE_NO_WINDOW
                        if os.name == "nt"
                        else 0,
                    )
                    self.process = process
                    if process.pid != 0:
                        register_pid(process.pid)

                    if image_path is not None and process.stdin is not None:
                        process.stdin.write(prompt.encode("utf-8"))
                        await process.stdin.drain()
                        process.stdin.close()

                if process.stdout is None:
                    yield {"type": "exit", "code": 1}
                    return

                parse_state = ManagedClaudeParseState(
                    log_raw_cli_diagnostics=self._log_raw_cli_diagnostics
                )
                buffer = bytearray()
                stderr_task: asyncio.Task[bytes] | None = None
                if process.stderr is not None:
                    stderr_task = asyncio.create_task(
                        self._drain_stderr_bounded(process)
                    )

                try:
                    while True:
                        chunk = await process.stdout.read(65536)
                        if chunk == b"":
                            if len(buffer) > 0:
                                line_str = buffer.decode(
                                    "utf-8", errors="replace"
                                ).strip()
                                if line_str != "":
                                    async for event in self._handle_line_gen(
                                        line_str, parse_state
                                    ):
                                        yield event
                            break

                        buffer.extend(chunk)

                        while True:
                            newline_pos = buffer.find(b"\n")
                            if newline_pos == -1:
                                break

                            line = buffer[:newline_pos]
                            buffer = buffer[newline_pos + 1 :]

                            line_str = line.decode("utf-8", errors="replace").strip()
                            if line_str != "":
                                async for event in self._handle_line_gen(
                                    line_str, parse_state
                                ):
                                    yield event
                except asyncio.CancelledError:
                    # Cancelling the handler task should not leave a Claude CLI
                    # subprocess running in the background.
                    await asyncio.shield(self.stop())
                    raise
                finally:
                    stderr_bytes = b""
                    if stderr_task is not None:
                        stderr_bytes = await stderr_task

                stderr_text = None
                if stderr_bytes != b"":
                    raw_stderr_text = stderr_bytes.decode(
                        "utf-8", errors="replace"
                    ).strip()
                    if raw_stderr_text != "":
                        diagnostics = classify_managed_claude_stderr(raw_stderr_text)
                        if diagnostics.has_benign:
                            logger.info(
                                "Claude CLI benign stderr diagnostics: lines={}",
                                len(diagnostics.benign_lines),
                            )
                        stderr_text = diagnostics.fatal_text
                    if stderr_text not in (None, ""):
                        if self._log_raw_cli_diagnostics:
                            logger.error("Claude CLI stderr: {}", stderr_text)
                        else:
                            logger.error(
                                "Claude CLI stderr: bytes={} text_chars={}",
                                len(stderr_bytes),
                                len(stderr_text),
                            )
                        logger.info("CLI_SESSION: Yielding error event from stderr")
                        yield {"type": "error", "error": {"message": stderr_text}}

                return_code = await process.wait()
                termination_confirmed = True
                logger.info(
                    f"Claude CLI exited with code {return_code}, stderr_present={bool(stderr_text)}"
                )
                if return_code != 0 and stderr_text in (None, ""):
                    logger.warning(
                        f"CLI_SESSION: Process exited with code {return_code} but no stderr captured"
                    )
                yield {
                    "type": "exit",
                    "code": return_code,
                    "stderr": stderr_text,
                }
            finally:
                self._is_busy = False
                if image_path is not None:
                    with contextlib.suppress(OSError):
                        image_path.unlink(missing_ok=True)
                if (
                    process is not None
                    and process.pid != 0
                    and (termination_confirmed or process.returncode is not None)
                ):
                    unregister_pid(process.pid)

    async def _handle_line_gen(
        self, line_str: str, parse_state: ManagedClaudeParseState
    ) -> AsyncGenerator[JsonObject]:
        """Process a single line and yield events."""
        for event in parse_managed_claude_stdout_line(line_str, parse_state):
            if event.get("type") == "session_info":
                session_id = event.get("session_id")
                if isinstance(session_id, str):
                    self.current_session_id = session_id
            yield event

    async def stop(self) -> bool:
        """Stop the CLI process, retaining PID ownership until exit is confirmed."""
        async with self._lifecycle_lock:
            self._closed = True
            process = self.process
            if process is None:
                return True
            if process.returncode is not None:
                if process.pid != 0:
                    unregister_pid(process.pid)
                return True

            try:
                logger.info(f"Stopping Claude CLI process {process.pid}")
                kill_pid_tree_best_effort(process.pid)
                try:
                    await asyncio.wait_for(process.wait(), timeout=5.0)
                except TimeoutError:
                    process.kill()
                    await process.wait()
                if process.pid != 0:
                    unregister_pid(process.pid)
                return True
            except Exception as e:
                if self._log_raw_cli_diagnostics:
                    logger.error(
                        "Error stopping process: {}: {}",
                        type(e).__name__,
                        e,
                    )
                else:
                    logger.error(
                        "Error stopping process: exc_type={}",
                        type(e).__name__,
                    )
                return False


def _embed_image_in_prompt(prompt: str, image_path: Path) -> str:
    """Reference an image file by path in the prompt text.

    The image has already been downloaded to a temp file by the platform
    adapter and persists until the Claude CLI process reads it. Referencing
    by path avoids base64 data URLs that hit Windows command-line length
    limits and --image flag compatibility issues.
    """
    return f"{prompt}\n\n![image]({image_path})"
