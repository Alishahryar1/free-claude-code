"""Outbound file delivery: path safety, command behaviour, and platform uploads."""

import os
from pathlib import Path
from typing import Any

import pytest

from free_claude_code.messaging.commands import get_file_roots, handle_send_command
from free_claude_code.messaging.models import IncomingMessage
from free_claude_code.messaging.platforms.file_delivery import (
    FileDeliveryError,
    default_file_roots,
    resolve_outbound_file,
    safe_attachment_name,
)


def _write(root: Path, name: str = "doc.pdf", size: int = 32) -> Path:
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"%PDF-1.4" + b"0" * size)
    return target


class TestResolveOutboundFile:
    def test_relative_path_resolves_against_root(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        assert resolved.path == str(target.resolve())
        assert resolved.name == "doc.pdf"
        assert resolved.size == target.stat().st_size

    def test_relative_path_uses_first_root(self, tmp_path: Path) -> None:
        first = tmp_path / "first"
        second = tmp_path / "second"
        target = _write(first)
        _write(second)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(first), str(second)])
        assert resolved.path == str(target.resolve())

    def test_absolute_path_inside_root(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        resolved = resolve_outbound_file(str(target), roots=[str(tmp_path)])
        assert resolved.path == str(target.resolve())

    def test_tilde_is_expanded(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        target = _write(tmp_path)
        resolved = resolve_outbound_file("~/doc.pdf", roots=[str(tmp_path)])
        assert resolved.path == str(target.resolve())

    def test_path_outside_root_is_rejected(self, tmp_path: Path) -> None:
        outside = _write(tmp_path.parent, "outside.pdf")
        with pytest.raises(FileDeliveryError, match="outside"):
            resolve_outbound_file(str(outside), roots=[str(tmp_path)])

    def test_traversal_is_rejected(self, tmp_path: Path) -> None:
        _write(tmp_path.parent, "secret.pdf")
        with pytest.raises(FileDeliveryError, match="outside"):
            resolve_outbound_file("../secret.pdf", roots=[str(tmp_path)])

    def test_symlink_escaping_root_is_rejected(self, tmp_path: Path) -> None:
        outside = _write(tmp_path.parent, "linked.pdf")
        root = tmp_path / "root"
        root.mkdir()
        (root / "link.pdf").symlink_to(outside)
        with pytest.raises(FileDeliveryError, match="outside"):
            resolve_outbound_file("link.pdf", roots=[str(root)])

    def test_missing_file_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(FileDeliveryError, match="not found"):
            resolve_outbound_file("nope.pdf", roots=[str(tmp_path)])

    def test_directory_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(FileDeliveryError, match="not found"):
            resolve_outbound_file(".", roots=[str(tmp_path)])

    def test_too_large_is_rejected(self, tmp_path: Path) -> None:
        _write(tmp_path, size=2048)
        with pytest.raises(FileDeliveryError, match="too large"):
            resolve_outbound_file("doc.pdf", roots=[str(tmp_path)], max_bytes=100)

    def test_empty_file_is_rejected(self, tmp_path: Path) -> None:
        (tmp_path / "empty.pdf").write_bytes(b"")
        with pytest.raises(FileDeliveryError, match="empty"):
            resolve_outbound_file("empty.pdf", roots=[str(tmp_path)])

    def test_no_roots_configured(self) -> None:
        with pytest.raises(FileDeliveryError, match="allowed directory"):
            resolve_outbound_file("doc.pdf", roots=[])

    def test_empty_path(self, tmp_path: Path) -> None:
        with pytest.raises(FileDeliveryError, match="No path"):
            resolve_outbound_file("   ", roots=[str(tmp_path)])

    def test_backticked_path_is_unquoted(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        resolved = resolve_outbound_file("`doc.pdf`", roots=[str(tmp_path)])
        assert resolved.path == str(target.resolve())


class TestResolvedFileOpen:
    def test_open_returns_validated_descriptor(self, tmp_path: Path) -> None:
        target = _write(tmp_path, size=10)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        fd, size = resolved.open()
        try:
            assert size == target.stat().st_size
            assert os.read(fd, 4) == b"%PDF"
        finally:
            os.close(fd)

    def test_open_rejects_file_that_grew(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        with open(target, "ab") as handle:
            handle.write(b"x" * 1024)
        with pytest.raises(FileDeliveryError, match="changed"):
            resolved.open()

    def test_open_rejects_vanished_file(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        target.unlink()
        with pytest.raises(FileDeliveryError, match="could not be read"):
            resolved.open()


class TestSafeAttachmentName:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("report.pdf", "report.pdf"),
            ("my_file.pdf", "myfile.pdf"),
            ("*bold*.pdf", "bold.pdf"),
            ("a|b`c~d.pdf", "abcd.pdf"),
            ("..hidden..pdf..", "hidden..pdf"),
            ("", "file"),
        ],
    )
    def test_sanitises_name(self, raw: str, expected: str) -> None:
        assert safe_attachment_name(raw) == expected

    def test_truncates_long_name(self) -> None:
        assert len(safe_attachment_name("a" * 500 + ".pdf")) == 120

    def test_cannot_inject_path_separator(self) -> None:
        assert "/" not in safe_attachment_name("../../etc/passwd")


class TestDefaultFileRoots:
    def test_missing_configuration_defaults_to_home(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        assert default_file_roots(None, str(tmp_path / "ws")) == [str(tmp_path)]

    def test_empty_configuration_defaults_to_home(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        assert default_file_roots("   ", str(tmp_path / "ws")) == [str(tmp_path)]

    def test_pathsep_separated_entries(self, tmp_path: Path) -> None:
        roots = default_file_roots(
            os.pathsep.join(
                [str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "c")]
            ),
            str(tmp_path / "ws"),
        )
        assert roots == [
            str(tmp_path / "a"),
            str(tmp_path / "b"),
            str(tmp_path / "c"),
        ]

    def test_tilde_entries_expand(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        assert default_file_roots("~/Downloads", "") == [str(tmp_path / "Downloads")]

    def test_only_separators_falls_back_to_fallback(self, tmp_path: Path) -> None:
        assert default_file_roots(os.pathsep, str(tmp_path)) == [str(tmp_path)]


class _FakeOutbound:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.files: list[tuple[str, str, str | None]] = []
        self.fail_files = False

    async def queue_send_message(
        self,
        chat_id: str,
        text: str,
        reply_to: str | None = None,
        parse_mode: str | None = None,
        fire_and_forget: bool = True,
        message_thread_id: str | None = None,
    ) -> str | None:
        self.sent.append(text)
        return "1"

    async def queue_send_file(
        self,
        chat_id: str,
        path: str,
        caption: str | None = None,
        reply_to: str | None = None,
        fire_and_forget: bool = True,
        message_thread_id: str | None = None,
    ) -> str | None:
        if self.fail_files:
            raise RuntimeError("boom")
        self.files.append((path, caption or "", reply_to))
        return "2"


class _FakeContext:
    def __init__(self, workspace: Path, roots: list[str] | None = None) -> None:
        self.outbound = _FakeOutbound()

        class _Manager:
            pass

        self.cli_manager = _Manager()
        self.cli_manager.workspace = str(workspace)  # type: ignore[attr-defined]
        self.recorded: list[tuple[str | None, str]] = []
        self._roots = roots

    def file_roots(self) -> list[str]:
        return list(self._roots or [])

    def format_status(self, emoji: str, label: str, suffix: str | None = None) -> str:
        return " ".join(part for part in (emoji, label, suffix) if part)

    async def record_outgoing_message(
        self,
        platform: str,
        chat_id: str,
        msg_id: str | None,
        kind: str,
    ) -> bool:
        self.recorded.append((msg_id, kind))
        return True


def _incoming(text: str) -> IncomingMessage:
    return IncomingMessage(
        text=text,
        chat_id="42",
        user_id="7",
        message_id="99",
        platform="discord",
    )


class TestGetFileRoots:
    def test_prefers_workflow_roots(self, tmp_path: Path) -> None:
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path / "configured")])
        assert get_file_roots(ctx, str(tmp_path)) == [str(tmp_path / "configured")]

    def test_falls_back_to_home_when_unconfigured(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        ctx = _FakeContext(tmp_path)
        assert get_file_roots(ctx, str(tmp_path)) == [str(tmp_path)]


@pytest.mark.asyncio
class TestSendCommand:
    async def test_sends_existing_file(self, tmp_path: Path) -> None:
        _write(tmp_path, name="raport.pdf")
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path)])
        await handle_send_command(ctx, _incoming("/send raport.pdf"))  # type: ignore[arg-type]
        assert len(ctx.outbound.files) == 1
        path, caption, reply_to = ctx.outbound.files[0]
        assert path.endswith("raport.pdf")
        assert "raport.pdf" in caption
        assert reply_to == "99"
        assert ("2", "file") in ctx.recorded

    async def test_usage_when_no_path(self, tmp_path: Path) -> None:
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path)])
        await handle_send_command(ctx, _incoming("/send"))  # type: ignore[arg-type]
        assert ctx.outbound.files == []
        assert any("Usage" in text for text in ctx.outbound.sent)

    async def test_outside_workspace_is_reported(self, tmp_path: Path) -> None:
        outside = _write(tmp_path.parent, "leak.pdf")
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path)])
        await handle_send_command(ctx, _incoming(f"/send {outside}"))  # type: ignore[arg-type]
        assert ctx.outbound.files == []
        assert any("outside" in text for text in ctx.outbound.sent)

    async def test_path_with_spaces(self, tmp_path: Path) -> None:
        _write(tmp_path, name="my report.pdf")
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path)])
        await handle_send_command(
            ctx,
            _incoming("/send my report.pdf"),  # type: ignore[arg-type]
        )
        assert ctx.outbound.files[0][0].endswith("my report.pdf")

    async def test_platform_failure_is_reported(self, tmp_path: Path) -> None:
        _write(tmp_path)
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path)])
        ctx.outbound.fail_files = True
        await handle_send_command(ctx, _incoming("/send doc.pdf"))  # type: ignore[arg-type]
        assert any("rejected the upload" in text for text in ctx.outbound.sent)
        assert not any(kind == "file" for _, kind in ctx.recorded)

    async def test_dispatched_through_command_table(self) -> None:
        from free_claude_code.messaging.command_dispatcher import _COMMAND_HANDLERS

        assert _COMMAND_HANDLERS["/send"] is handle_send_command


class _FakeChannel:
    """Discord channel double recording the upload kwargs."""

    def __init__(self, sent: dict[str, Any]) -> None:
        self.sent = sent

    async def send(self, **kwargs: Any) -> Any:
        file = kwargs["file"]
        # Read the descriptor while the messenger still owns it.
        self.sent.update(kwargs)
        self.sent["payload"] = file.handle.read()  # type: ignore[attr-defined]
        return type("Msg", (), {"id": 555})()


@pytest.mark.asyncio
class TestDiscordSendFile:
    def _messenger(self, tmp_path: Path, sent: dict[str, Any]) -> Any:
        from free_claude_code.messaging.limiter import MessagingRateLimiter
        from free_claude_code.messaging.platforms.discord_io import DiscordMessenger

        class _File:
            def __init__(self, handle: Any, filename: str) -> None:
                self.handle = handle
                self.filename = filename

            def close(self) -> None:
                self.handle.close()

        class _Discord:
            File = _File
            MessageReference = staticmethod(
                lambda message_id, channel_id: {"message_id": message_id}
            )

        class _Client:
            def get_channel(self, channel_id: int) -> _FakeChannel:
                return _FakeChannel(sent)

        return DiscordMessenger(
            get_client=lambda: _Client(),  # type: ignore[arg-type,return-value]
            get_discord=lambda: _Discord(),  # type: ignore[arg-type,return-value]
            limiter=MessagingRateLimiter(rate_limit=10, rate_window=1.0),
            allowed_roots=lambda: [str(tmp_path)],
        )

    async def test_uploads_file_through_channel(self, tmp_path: Path) -> None:
        target = _write(tmp_path, name="a.pdf")
        sent: dict[str, Any] = {}
        messenger = self._messenger(tmp_path, sent)

        msg_id = await messenger.send_file("42", "a.pdf", caption="hi", reply_to="99")

        assert msg_id == "555"
        assert sent["content"] == "hi"
        assert sent["file"].filename == "a.pdf"
        assert sent["payload"] == target.read_bytes()
        assert sent["reference"] == {"message_id": 99}

    async def test_closes_descriptor_after_upload(self, tmp_path: Path) -> None:
        _write(tmp_path, name="a.pdf")
        sent: dict[str, Any] = {}
        messenger = self._messenger(tmp_path, sent)

        await messenger.send_file("42", "a.pdf")

        assert sent.get("reference") is None
        assert sent["file"].handle.closed

    async def test_rejects_outside_root(self, tmp_path: Path) -> None:
        root = tmp_path / "allowed"
        root.mkdir()
        outside = _write(tmp_path / "elsewhere", "x.pdf")
        sent: dict[str, Any] = {}
        messenger = self._messenger(root, sent)

        with pytest.raises(FileDeliveryError, match="outside"):
            await messenger.send_file("42", str(outside), caption="x")
        assert sent == {}
