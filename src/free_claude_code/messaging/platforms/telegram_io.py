"""Telegram outbound delivery."""

import asyncio
import os
from collections.abc import Awaitable, Callable, Iterable
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Protocol

from loguru import logger

from ..delivery_failures import (
    MAX_ATTEMPTS,
    CallState,
    DeliveryFailure,
    FailureKind,
    Ignore,
    PlatformRateLimited,
    Raise,
    RateLimited,
    Retry,
    RetryPlain,
    decide,
)
from ..limiter import MessagingRateLimiter
from .file_delivery import (
    DEFAULT_MAX_FILE_BYTES,
    FileDeliveryError,
    resolve_outbound_file,
)
from .outbox import PlatformOutbox

TELEGRAM_DELETE_MESSAGES_BATCH_SIZE = 100


class _NoBadRequest(Exception):
    """Stands in for BadRequest when python-telegram-bot is not installed."""


TelegramNetworkError: type[BaseException]
TelegramBadRequest: type[BaseException]
TelegramRetryAfter: type[BaseException]
TelegramBaseError: type[BaseException]
try:
    from telegram.error import (
        BadRequest as _TelegramBadRequest,
    )
    from telegram.error import (
        NetworkError as _TelegramNetworkError,
    )
    from telegram.error import (
        RetryAfter as _TelegramRetryAfter,
    )
    from telegram.error import (
        TelegramError as _TelegramBaseError,
    )

    TelegramNetworkError = _TelegramNetworkError
    TelegramBadRequest = _TelegramBadRequest
    TelegramRetryAfter = _TelegramRetryAfter
    TelegramBaseError = _TelegramBaseError
except ImportError:
    TelegramNetworkError = TimeoutError
    TelegramBadRequest = _NoBadRequest
    TelegramRetryAfter = TimeoutError
    TelegramBaseError = Exception

if TYPE_CHECKING:
    from telegram import Bot


class _TelegramApplication(Protocol):
    @property
    def bot(self) -> Bot: ...


ApplicationGetter = Callable[[], _TelegramApplication | None]

_GONE_MESSAGE_ERRORS = (
    "message to edit not found",
    "message to delete not found",
    "message can't be deleted",
    "message can't be edited",
    "not enough rights to delete",
)


def _failure(error: BaseException) -> DeliveryFailure:
    """Read a failed Telegram call as a platform-neutral delivery failure."""
    text = str(error).lower()
    if isinstance(error, TelegramRetryAfter):
        return DeliveryFailure(
            FailureKind.RATE_LIMITED, _seconds(getattr(error, "retry_after", 0))
        )
    if "message is not modified" in text:
        return DeliveryFailure(FailureKind.UNMODIFIED)
    # BadRequest subclasses NetworkError: a rejection, not a lost call.
    if not isinstance(error, TelegramBadRequest) and isinstance(
        error, (TimeoutError, TelegramNetworkError)
    ):
        return DeliveryFailure(FailureKind.NETWORK)
    if any(phrase in text for phrase in _GONE_MESSAGE_ERRORS):
        return DeliveryFailure(FailureKind.GONE)
    if "can't parse entities" in text:
        return DeliveryFailure(FailureKind.UNPARSEABLE)
    return DeliveryFailure(FailureKind.REJECTED)


def _seconds(retry_after: float | timedelta) -> float:
    if isinstance(retry_after, timedelta):
        return retry_after.total_seconds()
    return float(retry_after)


def _log_retry(
    failure: DeliveryFailure, attempt: int, error: BaseException, delay: float
) -> None:
    if failure.kind is FailureKind.RATE_LIMITED:
        logger.warning("Rate limited by Telegram, waiting {}s...", delay)
        return
    logger.warning(
        "Telegram API network error (attempt {}/{}): {}. Retrying in {}s...",
        attempt,
        MAX_ATTEMPTS,
        error,
        delay,
    )


class TelegramMessenger:
    """Owns Telegram sends, edits, deletes, and queued delivery."""

    def __init__(
        self,
        *,
        get_application: ApplicationGetter,
        limiter: MessagingRateLimiter,
        allowed_roots: Callable[[], Iterable[str]] | None = None,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        self._get_application = get_application
        self._allowed_roots = allowed_roots or (lambda: ())
        self._max_file_bytes = max_file_bytes
        self._outbox = PlatformOutbox(
            limiter=limiter,
            send=self.send_message,
            edit=self.edit_message,
            delete_many=self.delete_messages,
            send_file=self.send_file,
        )

    async def _with_retry[T](
        self,
        func: Callable[[str | None], Awaitable[T]],
        *,
        parse_mode: str | None = None,
        suppress_known_message_errors: bool = True,
    ) -> T | None:
        """Execute a Telegram API call with the platform retry policy.

        Network errors and rate limits share one budget of three calls; a
        plain-text resend after unparseable Markdown does not use it.
        """
        attempts = 1
        while True:
            try:
                return await func(parse_mode)
            except (TimeoutError, TelegramBaseError) as e:
                failure = _failure(e)
                state = CallState(
                    attempts=attempts,
                    formatted=bool(parse_mode),
                    suppress_known=suppress_known_message_errors,
                )
                match decide(failure, state):
                    case Ignore():
                        return None
                    case RetryPlain():
                        logger.warning("Markdown failed, retrying without parse_mode")
                        parse_mode = None
                    case Retry(delay=delay):
                        _log_retry(failure, attempts, e, delay)
                        attempts += 1
                        await asyncio.sleep(delay)
                    case RateLimited(retry_after=retry_after):
                        raise PlatformRateLimited(retry_after) from e
                    case Raise():
                        if failure.kind is FailureKind.NETWORK:
                            logger.error(
                                "Telegram API failed after {} attempts: {}",
                                attempts,
                                e,
                            )
                        raise

    async def send_message(
        self,
        chat_id: str,
        text: str,
        reply_to: str | None = None,
        parse_mode: str | None = "MarkdownV2",
        message_thread_id: str | None = None,
    ) -> str | None:
        """Send a Telegram message immediately."""
        app = self._get_application()
        if not app or not app.bot:
            raise RuntimeError("Telegram application or bot not initialized")

        async def _do_send(parse_mode: str | None) -> str:
            reply_id = int(reply_to) if reply_to else None
            if message_thread_id is None:
                msg = await app.bot.send_message(
                    chat_id=chat_id,
                    text=text,
                    reply_to_message_id=reply_id,
                    parse_mode=parse_mode,
                )
            else:
                msg = await app.bot.send_message(
                    chat_id=chat_id,
                    text=text,
                    reply_to_message_id=reply_id,
                    parse_mode=parse_mode,
                    message_thread_id=int(message_thread_id),
                )
            return str(msg.message_id)

        return await self._with_retry(_do_send, parse_mode=parse_mode)

    async def send_file(
        self,
        chat_id: str,
        path: str,
        caption: str | None = None,
        reply_to: str | None = None,
        message_thread_id: str | None = None,
        caption_parse_mode: str | None = "MarkdownV2",
    ) -> str | None:
        """Send one validated host file as a Telegram document.

        ``caption_parse_mode`` matches the formatting used to build the
        caption; when Telegram rejects it the file is retried without it.
        """
        app = self._get_application()
        if not app or not app.bot:
            raise RuntimeError("Telegram application or bot not initialized")

        resolved = resolve_outbound_file(
            path,
            roots=self._allowed_roots(),
            max_bytes=self._max_file_bytes,
        )
        reply_id = int(reply_to) if reply_to else None

        async def _do_send(_parse_mode: str | None) -> str:
            # Reuse the validated descriptor; open() rewinds it for each retry.
            fd, _size = resolved.open()
            with os.fdopen(fd, "rb") as handle:
                kwargs: dict[str, object] = {
                    "chat_id": chat_id,
                    "document": handle,
                    "filename": resolved.name,
                }
                if caption:
                    kwargs["caption"] = caption
                    kwargs["parse_mode"] = _parse_mode
                if reply_id is not None:
                    kwargs["reply_to_message_id"] = reply_id
                if message_thread_id is not None:
                    kwargs["message_thread_id"] = int(message_thread_id)
                msg = await app.bot.send_document(**kwargs)  # type: ignore[arg-type]
            return str(msg.message_id)

        try:
            # Captions are rendered by the same profile as messages, so send
            # their parse mode; the retry policy re-sends plain on failure.
            msg_id = await self._with_retry(
                _do_send, parse_mode=caption_parse_mode if caption else None
            )
        except TelegramBaseError as exc:
            raise FileDeliveryError(
                "Telegram rejected the upload. The file may exceed Telegram's "
                "50 MB bot upload limit."
            ) from exc
        finally:
            resolved.close()
        if msg_id is None:
            raise FileDeliveryError("Telegram did not accept the upload.")
        return msg_id

    async def edit_message(
        self,
        chat_id: str,
        message_id: str,
        text: str,
        parse_mode: str | None = "MarkdownV2",
    ) -> None:
        """Edit a Telegram message immediately."""
        app = self._get_application()
        if not app or not app.bot:
            raise RuntimeError("Telegram application or bot not initialized")

        async def _do_edit(parse_mode: str | None) -> None:
            await app.bot.edit_message_text(
                chat_id=chat_id,
                message_id=int(message_id),
                text=text,
                parse_mode=parse_mode,
            )

        await self._with_retry(_do_edit, parse_mode=parse_mode)

    async def delete_message(self, chat_id: str, message_id: str) -> None:
        """Delete a Telegram message immediately."""
        app = self._get_application()
        if not app or not app.bot:
            raise RuntimeError("Telegram application or bot not initialized")

        async def _do_delete(_parse_mode: str | None) -> None:
            await app.bot.delete_message(chat_id=chat_id, message_id=int(message_id))

        await self._with_retry(_do_delete)

    async def delete_messages(self, chat_id: str, message_ids: list[str]) -> None:
        """Delete multiple Telegram messages best-effort."""
        if not message_ids:
            return
        app = self._get_application()
        if not app or not app.bot:
            raise RuntimeError("Telegram application or bot not initialized")

        bot = app.bot
        mids: list[int] = []
        for mid in message_ids:
            try:
                mids.append(int(mid))
            except Exception:
                continue
        if not mids:
            return

        if hasattr(bot, "delete_messages"):
            for start in range(0, len(mids), TELEGRAM_DELETE_MESSAGES_BATCH_SIZE):
                chunk = mids[start : start + TELEGRAM_DELETE_MESSAGES_BATCH_SIZE]
                chunk_snapshot = tuple(chunk)

                async def _do_bulk(
                    _parse_mode: str | None, ids: tuple[int, ...] = chunk_snapshot
                ) -> None:
                    await bot.delete_messages(chat_id=chat_id, message_ids=list(ids))

                try:
                    await self._with_retry(
                        _do_bulk,
                        suppress_known_message_errors=False,
                    )
                except PlatformRateLimited:
                    # Single deletes would hit the same limit; the queue waits.
                    raise
                except Exception as e:
                    logger.debug(
                        "Telegram bulk delete failed for chat {}: {}; falling back",
                        chat_id,
                        type(e).__name__,
                    )
                    for mid in chunk:
                        await self.delete_message(chat_id, str(mid))
            return

        for mid in mids:
            await self.delete_message(chat_id, str(mid))

    async def queue_send_message(
        self,
        chat_id: str,
        text: str,
        reply_to: str | None = None,
        parse_mode: str | None = "MarkdownV2",
        fire_and_forget: bool = True,
        message_thread_id: str | None = None,
    ) -> str | None:
        """Queue a Telegram send."""
        return await self._outbox.queue_send_message(
            chat_id,
            text,
            reply_to,
            parse_mode,
            fire_and_forget,
            message_thread_id,
        )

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
        """Queue a Telegram document upload."""
        return await self._outbox.queue_send_file(
            chat_id,
            path,
            caption,
            reply_to,
            fire_and_forget,
            message_thread_id,
            caption_parse_mode=caption_parse_mode,
        )

    async def queue_edit_message(
        self,
        chat_id: str,
        message_id: str,
        text: str,
        parse_mode: str | None = "MarkdownV2",
        fire_and_forget: bool = True,
    ) -> None:
        """Queue a Telegram edit."""
        await self._outbox.queue_edit_message(
            chat_id,
            message_id,
            text,
            parse_mode,
            fire_and_forget,
        )

    async def queue_delete_messages(
        self,
        chat_id: str,
        message_ids: list[str],
        fire_and_forget: bool = True,
    ) -> None:
        """Queue a Telegram bulk delete."""
        await self._outbox.queue_delete_messages(
            chat_id,
            message_ids,
            fire_and_forget,
        )

    def fire_and_forget(self, task: Awaitable[Any]) -> None:
        """Execute a coroutine without awaiting it."""
        self._outbox.fire_and_forget(task)

    async def close(self) -> None:
        """Cancel outstanding outbound work."""
        await self._outbox.close()
