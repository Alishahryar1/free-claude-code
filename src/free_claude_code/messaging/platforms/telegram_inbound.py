"""Telegram inbound event normalization."""

from pathlib import Path

from loguru import logger
from telegram import Update
from telegram.ext import ContextTypes

from free_claude_code.core.text import text_or

from ..models import IncomingMessage
from ..rendering.markdown import TELEGRAM_MARKDOWN_V2
from .image_flow import ImageRequest, image_suffix_from_metadata
from .voice_flow import VoiceNoteRequest, audio_suffix_from_metadata


def is_allowed_telegram_user(user_id: str, allowed_user_id: str | None) -> bool:
    """Accept only the configured user. Without one, accept nobody."""
    return allowed_user_id is not None and user_id == allowed_user_id.strip()


def telegram_text_message_from_update(
    update: Update,
    *,
    allowed_user_id: str | None,
    log_raw_messaging_content: bool,
) -> IncomingMessage | None:
    """Normalize a Telegram text update into an incoming message."""
    if (
        update.message is None
        or update.message.text in (None, "")
        or update.effective_user is None
        or update.effective_chat is None
    ):
        return None

    user_id = str(update.effective_user.id)
    chat_id = str(update.effective_chat.id)
    if not is_allowed_telegram_user(user_id, allowed_user_id):
        logger.warning("Unauthorized access attempt from {}", user_id)
        return None

    message = update.message
    message_id = str(message.message_id)
    reply_to = (
        str(message.reply_to_message.message_id)
        if message.reply_to_message is not None
        else None
    )
    thread_id = (
        str(message.message_thread_id)
        if getattr(message, "message_thread_id", None) is not None
        else None
    )
    raw_text = text_or(message.text, "")
    if log_raw_messaging_content:
        text_preview = raw_text[:80]
        if len(raw_text) > 80:
            text_preview += "..."
        logger.info(
            "TELEGRAM_MSG: chat_id={} message_id={} reply_to={} text_preview={!r}",
            chat_id,
            message_id,
            reply_to,
            text_preview,
        )
    else:
        logger.info(
            "TELEGRAM_MSG: chat_id={} message_id={} reply_to={} text_len={}",
            chat_id,
            message_id,
            reply_to,
            len(raw_text),
        )

    return IncomingMessage(
        text=raw_text,
        chat_id=chat_id,
        user_id=user_id,
        message_id=message_id,
        platform="telegram",
        reply_to_message_id=reply_to,
        message_thread_id=thread_id,
        raw_event=update,
    )


def telegram_voice_request_from_update(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    *,
    allowed_user_id: str | None,
) -> VoiceNoteRequest | None:
    """Normalize a Telegram voice update into a voice-note request."""
    message = update.message
    effective_user = update.effective_user
    effective_chat = update.effective_chat
    if (
        message is None
        or message.voice is None
        or effective_user is None
        or effective_chat is None
    ):
        return None

    user_id = str(effective_user.id)
    if not is_allowed_telegram_user(user_id, allowed_user_id):
        logger.warning("Unauthorized voice access attempt from {}", user_id)
        return None

    voice = message.voice
    chat_id = str(effective_chat.id)
    message_id = str(message.message_id)
    thread_id = (
        str(message.message_thread_id)
        if getattr(message, "message_thread_id", None) is not None
        else None
    )
    reply_to = (
        str(message.reply_to_message.message_id)
        if message.reply_to_message is not None
        else None
    )

    async def _download_to(tmp_path: Path) -> None:
        tg_file = await context.bot.get_file(voice.file_id)
        await tg_file.download_to_drive(custom_path=str(tmp_path))

    async def _reply_text(text: str) -> None:
        await message.reply_text(text)

    return VoiceNoteRequest(
        platform="telegram",
        chat_id=chat_id,
        user_id=user_id,
        message_id=message_id,
        raw_event=update,
        content_type=text_or(voice.mime_type, "audio/ogg"),
        temp_suffix=audio_suffix_from_metadata(content_type=voice.mime_type),
        status_text=TELEGRAM_MARKDOWN_V2.format_status(
            "⏳", "Transcribing voice note..."
        ),
        status_parse_mode="MarkdownV2",
        message_thread_id=thread_id,
        reply_to_message_id=reply_to,
        username=None,
        download_to=_download_to,
        reply_text=_reply_text,
    )


def telegram_photo_request_from_update(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    *,
    allowed_user_id: str | None,
) -> ImageRequest | None:
    """Normalize a Telegram photo update into an image request."""
    message = update.message
    effective_user = update.effective_user
    effective_chat = update.effective_chat
    if (
        message is None
        or len(message.photo) == 0
        or effective_user is None
        or effective_chat is None
    ):
        return None

    user_id = str(effective_user.id)
    if not is_allowed_telegram_user(user_id, allowed_user_id):
        logger.warning("Unauthorized photo access attempt from {}", user_id)
        return None

    # Telegram sends multiple photo sizes; use the largest available.
    photo = message.photo[-1]
    chat_id = str(effective_chat.id)
    message_id = str(message.message_id)
    thread_id = (
        str(message.message_thread_id)
        if getattr(message, "message_thread_id", None) is not None
        else None
    )
    reply_to = (
        str(message.reply_to_message.message_id)
        if message.reply_to_message is not None
        else None
    )

    async def _download_to(tmp_path: Path) -> None:
        tg_file = await context.bot.get_file(photo.file_id)
        await tg_file.download_to_drive(custom_path=str(tmp_path))

    async def _reply_text(text: str) -> None:
        await message.reply_text(text)

    return ImageRequest(
        platform="telegram",
        chat_id=chat_id,
        user_id=user_id,
        message_id=message_id,
        raw_event=update,
        file_id=photo.file_id,
        mime_type=None,
        temp_suffix=image_suffix_from_metadata(),
        caption=message.caption,
        status_text=TELEGRAM_MARKDOWN_V2.format_status("⏳", "Processing image..."),
        status_parse_mode="MarkdownV2",
        message_thread_id=thread_id,
        reply_to_message_id=reply_to,
        username=None,
        download_to=_download_to,
        reply_text=_reply_text,
    )
