"""Discord inbound event normalization."""

from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from free_claude_code.core.text import text_or

from ..models import IncomingMessage
from ..rendering.markdown import DISCORD_MARKDOWN
from .voice_flow import (
    VoiceNoteRequest,
    audio_suffix_from_metadata,
    is_audio_metadata,
)

if TYPE_CHECKING:
    from discord import Attachment, Message


def parse_allowed_channels(raw: str | None) -> set[str]:
    """Parse comma-separated Discord channel IDs."""
    if raw in (None, "") or raw.strip() == "":
        return set()
    return {s.strip() for s in raw.split(",") if s.strip() != ""}


def get_audio_attachment(message: Message) -> Attachment | None:
    """Return the first audio attachment from a Discord message."""
    for att in message.attachments:
        if is_audio_metadata(att.filename, att.content_type):
            return att
    return None


def discord_text_message_from_event(
    message: Message,
    *,
    log_raw_messaging_content: bool,
) -> IncomingMessage:
    """Normalize a Discord message into an incoming text message."""
    channel_id = str(message.channel.id)
    message_id = str(message.id)
    reply_to = (
        str(message.reference.message_id)
        if message.reference is not None
        and message.reference.message_id not in (None, 0)
        else None
    )
    raw_content = text_or(message.content, "")
    if log_raw_messaging_content:
        text_preview = raw_content[:80]
        if len(raw_content) > 80:
            text_preview += "..."
        logger.info(
            "DISCORD_MSG: chat_id={} message_id={} reply_to={} text_preview={!r}",
            channel_id,
            message_id,
            reply_to,
            text_preview,
        )
    else:
        logger.info(
            "DISCORD_MSG: chat_id={} message_id={} reply_to={} text_len={}",
            channel_id,
            message_id,
            reply_to,
            len(raw_content),
        )

    return IncomingMessage(
        text=message.content,
        chat_id=channel_id,
        user_id=str(message.author.id),
        message_id=message_id,
        platform="discord",
        reply_to_message_id=reply_to,
        username=message.author.display_name,
        raw_event=message,
    )


def discord_voice_request_from_event(
    message: Message,
    attachment: Attachment,
    channel_id: str,
) -> VoiceNoteRequest:
    """Normalize a Discord voice/audio attachment into a voice-note request."""
    message_id = str(message.id)
    reply_to = (
        str(message.reference.message_id)
        if message.reference is not None
        and message.reference.message_id not in (None, 0)
        else None
    )

    async def _download_to(tmp_path: Path) -> None:
        await attachment.save(tmp_path)

    async def _reply_text(text: str) -> None:
        await message.reply(text)

    return VoiceNoteRequest(
        platform="discord",
        chat_id=channel_id,
        user_id=str(message.author.id),
        message_id=message_id,
        raw_event=message,
        content_type=text_or(attachment.content_type, "audio/ogg"),
        temp_suffix=audio_suffix_from_metadata(
            filename=attachment.filename,
            content_type=attachment.content_type,
        ),
        status_text=DISCORD_MARKDOWN.format_status("⏳", "Transcribing voice note..."),
        reply_to_message_id=reply_to,
        username=message.author.display_name,
        download_to=_download_to,
        reply_text=_reply_text,
    )
