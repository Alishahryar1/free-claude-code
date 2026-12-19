"""Tests for voice note handling in Telegram and Discord platforms."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import Message, Voice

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
from free_claude_code.messaging.platforms.voice_flow import VoiceNoteFlow
from tests.messaging.telegram_support import (
    dispatch,
    start_telegram,
    telegram_update,
)


@pytest.fixture
def telegram_platform() -> tuple[TelegramRuntime, AsyncMock]:
    transcribe = AsyncMock(return_value="Hello from voice")
    transcriber = MagicMock(transcribe=transcribe, close=AsyncMock())
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = TelegramRuntime(
            bot_token="test_token",
            allowed_user_id="12345",
            limiter=MagicMock(),
            transcriber=transcriber,
        )
    return platform, transcribe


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
    update = telegram_update(
        12345, 6789, voice=Voice("f1", "v1", 1, mime_type="audio/ogg")
    )
    with patch.object(Message, "reply_text", new_callable=AsyncMock) as reply_text:
        handlers = await start_telegram(telegram_platform)
        assert await dispatch(handlers, update, MagicMock())

    reply_text.assert_awaited_once_with("Voice notes are disabled.")


@pytest.mark.asyncio
async def test_telegram_voice_unauthorized_ignored(
    telegram_platform: tuple[TelegramRuntime, AsyncMock],
) -> None:
    """Voice from unauthorized user is ignored (no reply)."""
    platform, transcribe = telegram_platform
    update = telegram_update(
        99999, 6789, voice=Voice("f1", "v1", 1, mime_type="audio/ogg")
    )
    with patch.object(Message, "reply_text", new_callable=AsyncMock) as reply_text:
        handlers = await start_telegram(platform)
        assert await dispatch(handlers, update, MagicMock())

    reply_text.assert_not_awaited()
    transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_telegram_voice_success_invokes_handler(
    telegram_platform: tuple[TelegramRuntime, AsyncMock],
) -> None:
    """Successful transcription invokes message handler with transcribed text."""
    platform, transcribe = telegram_platform
    handler = AsyncMock()
    platform.on_message(handler)

    update = telegram_update(
        12345, 6789, message_id=42, voice=Voice("f1", "v1", 1, mime_type="audio/ogg")
    )

    async def fake_download(custom_path: str | None = None) -> None:
        if custom_path not in (None, ""):
            _ = Path(custom_path).write_bytes(b"fake ogg")

    mock_file = MagicMock(download_to_drive=fake_download)
    mock_context = MagicMock(bot=MagicMock(get_file=AsyncMock(return_value=mock_file)))

    mock_queue_send = AsyncMock(return_value="999")
    with patch.object(
        platform.outbound,
        "queue_send_message",
        mock_queue_send,
    ):
        handlers = await start_telegram(platform)
        assert await dispatch(handlers, update, mock_context)

    mock_queue_send.assert_called_once()
    call_args, call_kw = (
        mock_queue_send.call_args.args,
        mock_queue_send.call_args.kwargs,
    )
    assert "Transcribing voice note" in call_args[1]
    assert call_kw["reply_to"] == "42"
    assert call_kw["fire_and_forget"] is False
    transcribe.assert_awaited_once()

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
    telegram_platform: tuple[TelegramRuntime, AsyncMock],
) -> None:
    platform, _transcriber = telegram_platform
    cancel = AsyncMock(return_value=())
    monkeypatch.setattr(VoiceNoteFlow, "cancel_all_pending_voices", cancel)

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
    reply = AsyncMock()
    mock_message = MagicMock(
        author=MagicMock(bot=False),
        content=None,
        channel=MagicMock(id=123),
        reply=reply,
        attachments=[MagicMock(content_type="audio/ogg", filename="voice.ogg")],
    )

    from tests.messaging.discord_support import connected_discord

    async with connected_discord() as (_, client):
        await client.on_message(mock_message)

    reply.assert_awaited_once_with("Voice notes are disabled.")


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
        VoiceNoteFlow,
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
