import sys
from pathlib import Path
from typing import BinaryIO, Never
from unittest.mock import patch

import pytest

from free_claude_code.core import interprocess_lock


@pytest.mark.parametrize("stage", ["acquire", "wait"])
@pytest.mark.parametrize("error_type", [PermissionError, KeyboardInterrupt])
def test_failed_acquisition_closes_handle_and_allows_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    error_type: type[Exception],
) -> None:
    lock = interprocess_lock.InterprocessFileLock(tmp_path / "lock")
    opened = []
    failure = error_type("acquisition interrupted")

    def try_lock(handle: BinaryIO) -> bool:
        opened.append(handle)
        if stage == "acquire":
            raise failure
        return False

    def sleep(_: float) -> Never:
        raise failure

    try:
        with monkeypatch.context() as patch:
            patch.setattr(interprocess_lock, "_try_lock", try_lock)
            patch.setattr(interprocess_lock.time, "sleep", sleep)
            with pytest.raises(error_type) as caught:
                _ = lock.acquire(wait=stage == "wait")
            assert caught.value is failure
            assert opened[0].closed
        assert lock.acquire()
    finally:
        lock.release()
        for handle in opened:
            handle.close()


def test_empty_file_locked_by_another_handle_is_normal_contention(
    tmp_path: Path,
) -> None:
    if sys.platform == "win32":
        import msvcrt

        path = tmp_path / "lock"
        contender = interprocess_lock.InterprocessFileLock(path)
        with path.open("a+b") as holder:
            # Windows supports locks beyond EOF. Hold byte zero without writing it.
            msvcrt.locking(holder.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                with (
                    path.open("a+b") as blocked,
                    patch.object(Path, "open", return_value=blocked),
                ):
                    assert contender.acquire() is False
                    assert blocked.closed
            finally:
                msvcrt.locking(holder.fileno(), msvcrt.LK_UNLCK, 1)
                contender.release()
        try:
            assert contender.acquire()
            assert path.stat().st_size == 0
        finally:
            contender.release()
    else:
        pytest.skip("Windows byte-range locking")
