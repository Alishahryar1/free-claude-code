"""Tests for voice note handling in Telegram and Discord platforms."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from free_claude_code.messaging.models import IncomingMessage
from free_claude_code.messaging.platforms.discord import (
    DISCORD_AVAILABLE,
    DiscordRuntime,
)
from free_claude_code.messaging.platforms.discord_inbound import (
    discord_voice_request_from_event,
    get_audio_attachment,
)
from free_claude_code.messaging.platforms.telegram import TelegramRuntime


@pytest.fixture
def telegram_platform() -> tuple[TelegramRuntime, MagicMock]:
    transcriber = MagicMock()
    transcriber.transcribe = AsyncMock(return_value="Hello from voice")
    transcriber.close = AsyncMock()
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = TelegramRuntime(
            bot_token="test_token",
            allowed_user_id="12345",
            limiter=MagicMock(),
            transcriber=transcriber,
        )
    return platform, transcriber


@pytest.mark.asyncio
async def test_telegram_voice_disabled_sends_reply() -> None:
    """When voice_note_enabled is False, reply with disabled message."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        telegram_platform = TelegramRuntime(
            bot_token="test_token",
            allowed_user_id="12345",
            limiter=MagicMock(),
            transcriber=None,
        )
    mock_update = MagicMock()
    mock_update.message.voice = MagicMock(file_id="f1", mime_type="audio/ogg")
    mock_update.effective_user.id = 12345
    mock_update.effective_chat.id = 6789
    mock_update.message.reply_text = AsyncMock()

    await telegram_platform._on_telegram_voice(mock_update, MagicMock())

    mock_update.message.reply_text.assert_called_once_with("Voice notes are disabled.")


@pytest.mark.asyncio
async def test_telegram_voice_unauthorized_ignored(
    telegram_platform: tuple[TelegramRuntime, MagicMock],
) -> None:
    """Voice from unauthorized user is ignored (no reply)."""
    platform, transcriber = telegram_platform
    mock_update = MagicMock()
    mock_update.message.voice = MagicMock(file_id="f1", mime_type="audio/ogg")
    mock_update.effective_user.id = 99999  # Not 12345
    mock_update.message.reply_text = AsyncMock()

    await platform._on_telegram_voice(mock_update, MagicMock())

    mock_update.message.reply_text.assert_not_called()
    transcriber.transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_telegram_voice_success_invokes_handler(
    telegram_platform: tuple[TelegramRuntime, MagicMock],
) -> None:
    """Successful transcription invokes message handler with transcribed text."""
    platform, transcriber = telegram_platform
    handler = AsyncMock()
    platform.on_message(handler)

    mock_update = MagicMock()
    mock_voice = MagicMock(file_id="f1", mime_type="audio/ogg")
    mock_update.message.voice = mock_voice
    mock_update.message.message_id = 42
    mock_update.message.reply_to_message = None
    mock_update.effective_user.id = 12345
    mock_update.effective_chat.id = 6789
    mock_update.message.reply_text = AsyncMock()

    mock_file = AsyncMock()
    mock_context = MagicMock()
    mock_context.bot.get_file = AsyncMock(return_value=mock_file)

    async def fake_download(custom_path: str | None = None) -> None:
        if custom_path:
            Path(custom_path).write_bytes(b"fake ogg")

    mock_file.download_to_drive = fake_download

    mock_queue_send = AsyncMock(return_value="999")
    with patch.object(
        platform.outbound,
        "queue_send_message",
        mock_queue_send,
    ):
        await platform._on_telegram_voice(mock_update, mock_context)

    mock_queue_send.assert_called_once()
    call_args, call_kw = (
        mock_queue_send.call_args.args,
        mock_queue_send.call_args.kwargs,
    )
    assert "Transcribing voice note" in call_args[1]
    assert call_kw["reply_to"] == "42"
    assert call_kw["fire_and_forget"] is False
    transcriber.transcribe.assert_awaited_once()

    handler.assert_called_once()
    assert handler.call_args is not None
    incoming: object = handler.call_args.args[0]
    assert isinstance(incoming, IncomingMessage)
    assert incoming.text == "Hello from voice"
    assert incoming.chat_id == "6789"
    assert incoming.platform == "telegram"
    assert incoming.status_message_id == "999"


@pytest.mark.asyncio
async def test_telegram_bulk_voice_cancellation_delegates(
    monkeypatch: pytest.MonkeyPatch,
    telegram_platform: tuple[TelegramRuntime, MagicMock],
) -> None:
    platform, _transcriber = telegram_platform
    cancel = AsyncMock(return_value=())
    monkeypatch.setattr(platform._voice_flow, "cancel_all_pending_voices", cancel)

    assert await platform.cancel_all_pending_voices() == ()

    cancel.assert_awaited_once()


@pytest.mark.skipif(not DISCORD_AVAILABLE, reason="discord.py not installed")
class TestDiscordGetAudioAttachment:
    """Tests for _get_audio_attachment helper."""

    def test_returns_none_when_no_attachments(self) -> None:
        from discord import Attachment

        msg = MagicMock()
        msg.attachments = list[Attachment]()
        assert get_audio_attachment(msg) is None

    def test_returns_none_when_no_audio_attachments(self) -> None:
        msg = MagicMock()
        att = MagicMock()
        att.content_type = "image/png"
        att.filename = "pic.png"
        msg.attachments = [att]
        assert get_audio_attachment(msg) is None

    def test_returns_attachment_by_content_type(self) -> None:
        msg = MagicMock()
        att = MagicMock()
        att.content_type = "audio/ogg"
        att.filename = "voice.ogg"
        msg.attachments = [att]
        assert get_audio_attachment(msg) is att

    def test_returns_attachment_by_extension(self) -> None:
        msg = MagicMock()
        att = MagicMock()
        att.content_type = "application/octet-stream"
        att.filename = "voice.ogg"
        msg.attachments = [att]
        assert get_audio_attachment(msg) is att


@pytest.mark.skipif(not DISCORD_AVAILABLE, reason="discord.py not installed")
@pytest.mark.asyncio
async def test_discord_voice_disabled_sends_reply() -> None:
    """When voice_note_enabled is False, reply with disabled message."""
    platform = DiscordRuntime(
        bot_token="token",
        allowed_channel_ids="123",
        limiter=MagicMock(),
        transcriber=None,
    )
    platform._message_handler = None

    mock_message = MagicMock()
    mock_message.author.bot = False
    mock_message.content = None
    mock_message.channel.id = 123
    mock_message.reply = AsyncMock()

    mock_att = MagicMock()
    mock_att.content_type = "audio/ogg"
    mock_att.filename = "voice.ogg"
    mock_message.attachments = [mock_att]

    await platform._on_discord_message(mock_message)

    mock_message.reply.assert_called_once_with("Voice notes are disabled.")


@pytest.mark.skipif(not DISCORD_AVAILABLE, reason="discord.py not installed")
@pytest.mark.asyncio
async def test_discord_bulk_voice_cancellation_delegates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform = DiscordRuntime(
        bot_token="token",
        allowed_channel_ids="123",
        limiter=MagicMock(),
        transcriber=None,
    )
    mock_cancel_all_pending_voices = AsyncMock(return_value=())
    monkeypatch.setattr(
        platform._voice_flow,
        "cancel_all_pending_voices",
        mock_cancel_all_pending_voices,
    )

    assert await platform.cancel_all_pending_voices() == ()

    mock_cancel_all_pending_voices.assert_awaited_once()


def test_discord_voice_status_uses_the_shared_transcribing_status() -> None:
    message = MagicMock()
    message.id = 1
    message.reference = None
    attachment = MagicMock(content_type="audio/ogg", filename="voice.ogg")

    request = discord_voice_request_from_event(message, attachment, "123")

    assert request.status_text == "⏳ **Transcribing voice note...**"
