"""Shared image handling flow for messaging platform adapters."""

import asyncio
import contextlib
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from free_claude_code.core.diagnostics import format_user_error_preview

from ..models import IncomingMessage, MessageScope

MAX_IMAGE_SIZE_BYTES = 25 * 1024 * 1024
IMAGE_DISABLED_MESSAGE = "Image support is not configured."
IMAGE_DOWNLOAD_ERROR_MESSAGE = "Could not download image. Please try again."

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")


MessageHandler = Callable[[IncomingMessage], Awaitable[None]]
QueueSend = Callable[..., Awaitable[str | None]]
QueueDeleteMany = Callable[..., Awaitable[None]]


@dataclass(frozen=True)
class ImageRequest:
    """Platform-normalized image input."""

    platform: str
    chat_id: str
    user_id: str
    message_id: str
    raw_event: object
    file_id: str
    mime_type: str | None
    temp_suffix: str
    status_text: str
    download_to: Callable[[Path], Awaitable[None]]
    reply_text: Callable[[str], Awaitable[None]]
    caption: str | None = None
    reply_to_message_id: str | None = None
    status_parse_mode: str | None = None
    message_thread_id: str | None = None
    username: str | None = None

    @property
    def scope(self) -> MessageScope:
        return MessageScope(platform=self.platform, chat_id=self.chat_id)


def image_suffix_from_metadata(
    *,
    filename: str | None = None,
    content_type: str | None = None,
    default: str = ".jpg",
) -> str:
    """Choose a temp-file suffix from platform attachment metadata."""
    normalized_filename = (filename or "").lower()
    normalized_content_type = (content_type or "").lower()

    if "jpeg" in normalized_content_type or "jpg" in normalized_content_type:
        return ".jpg"
    if "png" in normalized_content_type:
        return ".png"
    if "webp" in normalized_content_type:
        return ".webp"
    if "gif" in normalized_content_type:
        return ".gif"
    if "bmp" in normalized_content_type:
        return ".bmp"

    for extension in IMAGE_EXTENSIONS:
        if normalized_filename.endswith(extension):
            return extension
    return default


class ImageFlow:
    """Own common image download and handoff flow."""

    def __init__(
        self,
        *,
        log_raw_messaging_content: bool,
        log_api_error_tracebacks: bool,
    ) -> None:
        self._log_raw_messaging_content = log_raw_messaging_content
        self._log_api_error_tracebacks = log_api_error_tracebacks

    async def handle(
        self,
        request: ImageRequest,
        *,
        message_handler: MessageHandler | None,
        queue_send_message: QueueSend,
        queue_delete_messages: QueueDeleteMany,
    ) -> bool:
        """Download an image and hand the resulting turn to messaging."""
        if message_handler is None:
            return False

        status_msg_id: str | None = None
        tmp_path: Path | None = None
        handed_off = False

        try:
            delivered_status_id = await queue_send_message(
                request.chat_id,
                request.status_text,
                reply_to=request.message_id,
                parse_mode=request.status_parse_mode,
                fire_and_forget=False,
                message_thread_id=request.message_thread_id,
            )
            if delivered_status_id is None:
                raise RuntimeError("Image status delivery returned no message ID.")
            status_msg_id = delivered_status_id

            with tempfile.NamedTemporaryFile(
                suffix=request.temp_suffix, delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)

            await request.download_to(tmp_path)
            _validate_image_file(tmp_path)

            incoming = IncomingMessage(
                text=request.caption or "[image]",
                chat_id=request.chat_id,
                user_id=request.user_id,
                message_id=request.message_id,
                platform=request.platform,
                reply_to_message_id=request.reply_to_message_id,
                message_thread_id=request.message_thread_id,
                username=request.username,
                raw_event=request.raw_event,
                status_message_id=status_msg_id,
                image_path=tmp_path,
                image_file_id=request.file_id,
                image_mime_type=request.mime_type,
            )
            self._log_image(request)

            handed_off = True
            await message_handler(incoming)
            return True
        except asyncio.CancelledError:
            # Only clean up if we never handed off to messaging. Once
            # handed_off is True, ownership of the temp file transfers to
            # the messaging system (node_runner / session cleanup).
            if tmp_path is not None and not handed_off:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
            raise
        except Exception as e:
            # Clean up the temp file only if we never handed off to messaging.
            if tmp_path is not None and not handed_off:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

            if handed_off:
                # message_handler accepted the image but then failed; let the
                # outer handler report the error to the user.
                raise

            # Pre-handoff failure (download, validation, etc.) - reply to user.
            if status_msg_id is not None:
                with contextlib.suppress(Exception):
                    await queue_delete_messages(request.chat_id, [status_msg_id])

            if isinstance(e, (ValueError, OSError)):
                await request.reply_text(format_user_error_preview(e))
            else:
                if self._log_api_error_tracebacks:
                    logger.error("Image handling failed: {}", e)
                else:
                    logger.error(
                        "Image handling failed: exc_type={}", type(e).__name__
                    )
                await request.reply_text(IMAGE_DOWNLOAD_ERROR_MESSAGE)
            return True

    def _log_image(self, request: ImageRequest) -> None:
        label = request.platform.upper()
        if self._log_raw_messaging_content:
            logger.info(
                "{}_IMAGE: chat_id={} message_id={} file_id={} mime_type={}",
                label,
                request.chat_id,
                request.message_id,
                request.file_id,
                request.mime_type,
            )
        else:
            logger.info(
                "{}_IMAGE: chat_id={} message_id={}",
                label,
                request.chat_id,
                request.message_id,
            )


def _validate_image_file(file_path: Path) -> None:
    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    size = file_path.stat().st_size
    if size > MAX_IMAGE_SIZE_BYTES:
        raise ValueError(
            f"Image file too large ({size} bytes). Max {MAX_IMAGE_SIZE_BYTES} bytes."
        )
