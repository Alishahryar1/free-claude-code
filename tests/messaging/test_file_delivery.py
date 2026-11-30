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
    def test_returns_open_descriptor_immediately(self, tmp_path: Path) -> None:
        target = _write(tmp_path, size=10)
        with resolve_outbound_file("doc.pdf", roots=[str(tmp_path)]) as resolved:
            assert resolved.is_open()
            fd, size = resolved.open()
            try:
                assert size == target.stat().st_size
                assert os.read(fd, 4) == b"%PDF"
            finally:
                os.close(fd)

    def test_open_rewinds_for_each_attempt(self, tmp_path: Path) -> None:
        _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        with resolved:
            for _ in range(2):
                fd, _ = resolved.open()
                with os.fdopen(fd, "rb") as handle:
                    assert handle.read(4) == b"%PDF"
            assert resolved.is_open()

    def test_open_returns_independent_duplicates(self, tmp_path: Path) -> None:
        _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        with resolved:
            first, _ = resolved.open()
            assert os.read(first, 6) == b"%PDF-1"
            second, _ = resolved.open()
            try:
                # Each call starts at byte 0 and yields a distinct descriptor.
                assert first != second
                assert os.read(second, 6) == b"%PDF-1"
            finally:
                os.close(first)
                os.close(second)

    def test_swapped_path_does_not_change_upload(self, tmp_path: Path) -> None:
        _write(tmp_path, size=10)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        with resolved:
            # Replace the validated file (and its path) after validation.
            (tmp_path / "doc.pdf").rename(tmp_path / "old.pdf")
            (tmp_path / "doc.pdf").write_bytes(b"SECRET-OUTSIDE-ROOT")
            fd, size = resolved.open()
            assert size == (tmp_path / "old.pdf").stat().st_size
            assert os.read(fd, 6) == b"%PDF-1"

    def test_swapped_symlink_does_not_change_upload(self, tmp_path: Path) -> None:
        root = tmp_path / "allowed"
        root.mkdir()
        _write(root, size=10)
        outside = _write(tmp_path / "outside", "secret.pdf")
        resolved = resolve_outbound_file("doc.pdf", roots=[str(root)])
        with resolved:
            (root / "doc.pdf").unlink()
            (root / "doc.pdf").symlink_to(outside)
            fd, _ = resolved.open()
            assert os.read(fd, 6) == b"%PDF-1"

    def test_growth_after_validation_is_rejected(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        with resolved:
            with open(target, "ab") as handle:
                handle.write(b"x" * 1024)
            # The held descriptor sees the same inode, not a second open.
            with pytest.raises(FileDeliveryError, match="changed"):
                resolved.open()

    def test_vanished_file_still_reads_held_descriptor(self, tmp_path: Path) -> None:
        _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        with resolved:
            (tmp_path / "doc.pdf").unlink()
            fd, _ = resolved.open()
            assert os.read(fd, 4) == b"%PDF"

    def test_open_rejects_vanished_file_without_descriptor(
        self, tmp_path: Path
    ) -> None:
        target = _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        resolved.close()
        target.unlink()
        with pytest.raises(FileDeliveryError, match="could not be read"):
            resolved.open()

    def test_close_is_idempotent_and_rejects_reopen(self, tmp_path: Path) -> None:
        _write(tmp_path)
        resolved = resolve_outbound_file("doc.pdf", roots=[str(tmp_path)])
        resolved.close()
        assert not resolved.is_open()
        resolved.close()  # idempotent
        # Once released, the held descriptor is gone: no path re-open.
        (tmp_path / "doc.pdf").unlink()
        with pytest.raises(FileDeliveryError, match="could not be read"):
            resolved.open()

    def test_regular_files_only(self, tmp_path: Path) -> None:
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        with pytest.raises(FileDeliveryError, match="not found"):
            resolve_outbound_file("pipe", roots=[str(tmp_path)])


class TestDeferredSizeCheck:
    def test_none_skips_the_size_check(self, tmp_path: Path) -> None:
        _write(tmp_path, size=2048)
        with resolve_outbound_file("doc.pdf", roots=[str(tmp_path)], max_bytes=None):
            pass

    def test_limit_is_still_enforced_when_given(self, tmp_path: Path) -> None:
        _write(tmp_path, size=2048)
        with pytest.raises(FileDeliveryError, match="too large"):
            resolve_outbound_file("doc.pdf", roots=[str(tmp_path)], max_bytes=64)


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
        self.parse_modes: list[str | None] = []
        self.fail_files = False
        self.max_bytes: int | None = None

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
        caption_parse_mode: str | None = None,
    ) -> str | None:
        if self.fail_files:
            raise RuntimeError("boom")
        if self.max_bytes is not None and os.path.getsize(path) > self.max_bytes:
            raise FileDeliveryError("File is too large (limit reached).")
        self.files.append((path, caption or "", reply_to))
        self.parse_modes.append(caption_parse_mode)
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
        self._parse_mode: str | None = "MarkdownV2"

    def file_roots(self) -> list[str]:
        return list(self._roots or [])

    def format_status(self, emoji: str, label: str, suffix: str | None = None) -> str:
        return " ".join(part for part in (emoji, label, suffix) if part)

    def parse_mode(self) -> str | None:
        return self._parse_mode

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

    async def test_higher_configured_limit_is_honoured(self, tmp_path: Path) -> None:
        # 12 MB would be rejected by the old hard-coded 10 MB check in /send.
        _write(tmp_path, name="big.pdf", size=12 * 1024 * 1024)
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path)])
        ctx.outbound.max_bytes = 25 * 1024 * 1024
        await handle_send_command(ctx, _incoming("/send big.pdf"))  # type: ignore[arg-type]
        assert ctx.outbound.files, ctx.outbound.sent
        assert any(kind == "file" for _, kind in ctx.recorded)

    async def test_messenger_size_rejection_is_reported(self, tmp_path: Path) -> None:
        _write(tmp_path, name="big.pdf", size=12 * 1024 * 1024)
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path)])
        ctx.outbound.max_bytes = 10 * 1024 * 1024
        await handle_send_command(ctx, _incoming("/send big.pdf"))  # type: ignore[arg-type]
        assert ctx.outbound.files == []
        assert any("too large" in text for text in ctx.outbound.sent)

    async def test_passes_platform_parse_mode_for_caption(self, tmp_path: Path) -> None:
        # parse_mode() is a method: assigning an attribute over it used to
        # hand the bound method to the messenger instead of the string.
        _write(tmp_path)
        ctx = _FakeContext(tmp_path, roots=[str(tmp_path)])
        await handle_send_command(ctx, _incoming("/send doc.pdf"))  # type: ignore[arg-type]
        assert ctx.outbound.parse_modes == ["MarkdownV2"]
        assert isinstance(ctx.outbound.parse_modes[0], str)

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


class _FakeBot:
    """Telegram bot double recording document uploads."""

    def __init__(self, fail_first: int = 0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.payloads: list[bytes] = []
        self.fail_first = fail_first

    async def send_document(self, **kwargs: Any) -> Any:
        handle = kwargs["document"]
        self.calls.append({k: v for k, v in kwargs.items() if k != "document"})
        self.payloads.append(handle.read())
        if len(self.calls) <= self.fail_first:
            raise TimeoutError("network")
        return type("Msg", (), {"message_id": 777})()


@pytest.mark.asyncio
class TestTelegramSendFile:
    def _messenger(self, tmp_path: Path, bot: _FakeBot) -> Any:
        from free_claude_code.messaging.limiter import MessagingRateLimiter
        from free_claude_code.messaging.platforms.telegram_io import TelegramMessenger

        app = type("App", (), {"bot": bot})()
        return TelegramMessenger(
            get_application=lambda: app,  # type: ignore[arg-type,return-value]
            limiter=MessagingRateLimiter(rate_limit=10, rate_window=1.0),
            allowed_roots=lambda: [str(tmp_path)],
        )

    async def test_forwards_caption_parse_mode(self, tmp_path: Path) -> None:
        _write(tmp_path, name="a.pdf")
        bot = _FakeBot()
        messenger = self._messenger(tmp_path, bot)

        msg_id = await messenger.send_file(
            "42", "a.pdf", caption="📎 *a\\.pdf*", caption_parse_mode="MarkdownV2"
        )

        assert msg_id == "777"
        assert bot.calls[0]["parse_mode"] == "MarkdownV2"
        assert bot.calls[0]["caption"] == "📎 *a\\.pdf*"
        assert bot.payloads == [(tmp_path / "a.pdf").read_bytes()]

    async def test_discord_style_profile_sends_no_parse_mode(
        self, tmp_path: Path
    ) -> None:
        _write(tmp_path, name="a.pdf")
        bot = _FakeBot()
        messenger = self._messenger(tmp_path, bot)
        await messenger.send_file(
            "42", "a.pdf", caption="a.pdf", caption_parse_mode=None
        )
        assert bot.calls[0].get("parse_mode") is None
        assert bot.payloads == [(tmp_path / "a.pdf").read_bytes()]

    async def test_retry_reuses_descriptor_and_rewinds(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        _write(tmp_path, name="a.pdf")
        bot = _FakeBot(fail_first=1)
        messenger = self._messenger(tmp_path, bot)
        delays: list[float] = []

        async def _fake_sleep(delay: float) -> None:
            delays.append(delay)

        monkeypatch.setattr(
            "free_claude_code.messaging.platforms.telegram_io.asyncio.sleep",
            _fake_sleep,
        )

        await messenger.send_file("42", "a.pdf", caption="a.pdf")

        assert len(bot.calls) == 2
        # Both attempts uploaded the complete file, not a half-read stream.
        assert bot.payloads[0] == bot.payloads[1] == (tmp_path / "a.pdf").read_bytes()

    async def test_size_limit_is_enforced_by_messenger(self, tmp_path: Path) -> None:
        _write(tmp_path, name="big.pdf", size=2048)
        bot = _FakeBot()
        messenger = self._messenger(tmp_path, bot)
        messenger._max_file_bytes = 64

        with pytest.raises(FileDeliveryError, match="too large"):
            await messenger.send_file("42", "big.pdf")
        assert bot.calls == []
