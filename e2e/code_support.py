"""Explicit barriers for Code browser tests, on the application's own loop."""

import asyncio
from collections.abc import Awaitable
from pathlib import Path
from unittest.mock import patch

from free_claude_code.application.code_sessions import CodeService
from free_claude_code.application.code_sessions.models import (
    CodeItem,
    CodeRun,
    CodeSession,
)
from free_claude_code.runtime.code_sessions_sqlite import SQLiteCodeStore
from free_claude_code.runtime.sqlite_database import SQLiteDatabase
from tests.code_sessions_support import FakeConnection, FakeHarness


class CodeControl:
    def __init__(self, directory: Path):
        self.harness = FakeHarness()
        self.folder_picker = FolderPickerControl()
        self.database = SQLiteDatabase(directory / "fcc.db", directory / "code.lock")
        self.service = CodeService(
            SQLiteCodeStore(self.database),
            self.harness,
        )
        self.loop: asyncio.AbstractEventLoop | None = None

    def run[T](self, work: Awaitable[T]) -> T:
        assert self.loop is not None

        async def complete() -> T:
            return await work

        return asyncio.run_coroutine_threadsafe(complete(), self.loop).result(
            timeout=10
        )

    def connection(self) -> FakeConnection:
        self.run(self.harness.started.wait())
        return self.harness.connections[-1]

    async def hold_send(self) -> None:
        self.admission = asyncio.Event()
        original = self.service._store.admit_run

        async def admit(
            session: CodeSession, run: CodeRun, item: CodeItem, expected_revision: int
        ) -> tuple[CodeSession, CodeRun]:
            await self.admission.wait()
            return await original(session, run, item, expected_revision)

        self.admission_patch = patch.object(self.service._store, "admit_run", admit)
        self.admission_patch.start()

    async def release_send(self) -> None:
        self.admission.set()
        self.admission_patch.stop()


type FolderSelection = tuple[str | None, asyncio.Future[str | None], asyncio.Event]


class FolderPickerControl:
    """Substitute the native dialog while retaining its real runtime owner."""

    def __init__(self):
        self.calls: asyncio.Queue[FolderSelection] = asyncio.Queue()

    async def select(self, initial_path: str | None, stop: asyncio.Event) -> str | None:
        result: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        closed = asyncio.Event()
        self.calls.put_nowait((initial_path, result, closed))
        stopped = asyncio.create_task(stop.wait())
        try:
            await asyncio.wait((result, stopped), return_when=asyncio.FIRST_COMPLETED)
            return None if stop.is_set() else result.result()
        finally:
            stopped.cancel()
            await asyncio.gather(stopped, return_exceptions=True)
            closed.set()

    async def finish(self, call: FolderSelection, path: str | None) -> None:
        call[1].set_result(path)
        await call[2].wait()

    async def fail(self, call: FolderSelection) -> None:
        call[1].set_exception(RuntimeError("No desktop available"))
        await call[2].wait()
