"""DSH's cooperative file locks and YAML preservation are native contracts."""

import errno
import os
from pathlib import Path

import pytest
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from free_claude_code.harnesses import dsh_files


def test_lock_uses_native_pid_bytes_and_is_released(tmp_path: Path) -> None:
    path = tmp_path / "package.json.lock"
    with dsh_files.file_lock(path, wait=0):
        assert path.read_bytes() == f"{os.getpid()}\n".encode()
    assert not path.exists()


def test_lock_completes_short_writes_before_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "package.json.lock"
    write = os.write

    def write_byte(fd: int, data: bytes) -> int:
        return write(fd, data[:1])

    monkeypatch.setattr(os, "write", write_byte)
    with dsh_files.file_lock(path, wait=0):
        assert path.read_bytes() == f"{os.getpid()}\n".encode()
    assert not path.exists()


@pytest.mark.parametrize("failure", ["no_progress", "disk_full"])
def test_lock_removes_partial_record_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    path = tmp_path / "package.json.lock"
    write = os.write

    def fail_after_first_byte(fd: int, data: bytes) -> int:
        if os.fstat(fd).st_size == 0:
            return write(fd, data[:1])
        if failure == "disk_full":
            raise OSError(errno.ENOSPC, "Disk full")
        return 0

    monkeypatch.setattr(os, "write", fail_after_first_byte)
    with pytest.raises(OSError) as error, dsh_files.file_lock(path, wait=0):
        pytest.fail("entered with an incomplete PID record")
    assert error.value.errno == (errno.ENOSPC if failure == "disk_full" else errno.EIO)
    assert not path.exists()


def test_lock_does_not_steal_or_remove_an_existing_record(tmp_path: Path) -> None:
    path = tmp_path / "package.json.lock"
    _ = path.write_bytes(b"999999999\n")
    with pytest.raises(TimeoutError), dsh_files.file_lock(path, wait=0):
        pytest.fail("acquired another owner's lock")
    assert path.read_bytes() == b"999999999\n"


def test_lock_release_does_not_remove_a_replacement(tmp_path: Path) -> None:
    path = tmp_path / "package.json.lock"
    with dsh_files.file_lock(path, wait=0):
        _ = path.write_bytes(b"another-owner\n")
    assert path.read_bytes() == b"another-owner\n"


def test_yaml_errors_never_quote_credentials(tmp_path: Path) -> None:
    path = tmp_path / ".credentials.yaml"
    _ = path.write_text("refs: {KEY: super-secret, KEY: another-secret}")
    with pytest.raises(ValueError) as error:
        _ = dsh_files.read_yaml(path, CommentedMap)
    assert "secret" not in str(error.value)


def test_untouched_tags_comments_and_anchors_survive(tmp_path: Path) -> None:
    path = tmp_path / "cordis.patch.yml"
    _ = path.write_text("""# native comment
other: &keep
  expr: !!js "ctx.get('native')"
copy: *keep
""")
    doc = dsh_files.read_yaml(path, CommentedMap)
    doc["added"] = "updated"
    assert dsh_files.write_yaml(path, doc) is True
    result = path.read_text()
    assert "# native comment" in result
    assert "&keep" in result and "*keep" in result
    assert "!!js" in result


def test_empty_yaml_uses_the_requested_root_and_rejects_other_shapes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "profile.yaml"
    assert isinstance(dsh_files.read_yaml(path, CommentedSeq), CommentedSeq)
    assert isinstance(dsh_files.read_yaml(path, CommentedMap), CommentedMap)
    _ = path.write_text("settings: {}\n")
    with pytest.raises(dsh_files.DshConfigError, match="Unexpected document structure"):
        _ = dsh_files.read_yaml(path, CommentedSeq)
