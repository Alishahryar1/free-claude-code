"""Command handlers for messaging platform commands (/stop, /stats, /clear, /send).

Commands depend on MessagingCommandContext instead of the concrete workflow.
"""

from loguru import logger

from .command_context import MessagingCommandContext
from .models import IncomingMessage
from .platforms.file_delivery import (
    FileDeliveryError,
    default_file_roots,
    resolve_outbound_file,
)


async def _send_stop_feedback(
    handler: MessagingCommandContext,
    incoming: IncomingMessage,
    suffix: str,
) -> None:
    """Send stop feedback only when no existing status can represent the result."""
    msg_id = await handler.outbound.queue_send_message(
        incoming.chat_id,
        handler.format_status("⏹", "Stopped.", suffix),
        fire_and_forget=False,
        message_thread_id=incoming.message_thread_id,
    )
    await handler.record_outgoing_message(
        incoming.platform, incoming.chat_id, msg_id, "command"
    )


async def handle_stop_command(
    handler: MessagingCommandContext, incoming: IncomingMessage
) -> None:
    """Handle /stop command from messaging platform."""
    # Reply-scoped stop: reply "/stop" to stop only that task.
    if incoming.is_reply() and incoming.reply_to_message_id:
        outcome = await handler.stop_reply(
            incoming.scope,
            incoming.reply_to_message_id,
        )

        if outcome.cancelled_count == 0:
            await _send_stop_feedback(
                handler,
                incoming,
                "Nothing to stop for that message.",
            )
            return

        if outcome.requires_confirmation(incoming.scope):
            noun = "request" if outcome.cancelled_count == 1 else "requests"
            await _send_stop_feedback(
                handler,
                incoming,
                f"Cancelled {outcome.cancelled_count} {noun}.",
            )
        return

    # Global stop: legacy behavior (stop everything)
    outcome = await handler.stop_all_tasks()
    if outcome.cancelled_count == 0:
        await _send_stop_feedback(handler, incoming, "Nothing to stop.")
    elif outcome.requires_confirmation(incoming.scope):
        noun = "request" if outcome.cancelled_count == 1 else "requests"
        await _send_stop_feedback(
            handler,
            incoming,
            f"Cancelled {outcome.cancelled_count} pending or active {noun}.",
        )


def get_file_roots(handler: MessagingCommandContext, workspace: str) -> list[str]:
    """Return upload roots, letting the workflow supply its configuration."""
    supplied = getattr(handler, "file_roots", None)
    if callable(supplied):
        roots = list(supplied())
        if roots:
            return roots
    return default_file_roots("~", workspace)


async def handle_send_command(
    handler: MessagingCommandContext, incoming: IncomingMessage
) -> None:
    """Handle /send <path> by uploading a host file to the chat."""
    parts = (incoming.text or "").strip().split(maxsplit=1)
    raw_path = parts[1].strip() if len(parts) > 1 else ""

    def _failure(message: str) -> str:
        return handler.format_status("⚠️", "Could not send file.", message)

    if not raw_path:
        await _respond(handler, incoming, _failure("Usage: /send <path>"))
        return

    if not hasattr(handler.outbound, "queue_send_file"):
        await _respond(handler, incoming, _failure("Not supported on this platform."))
        return

    workspace = str(getattr(handler.cli_manager, "workspace", "") or "")
    roots = get_file_roots(handler, workspace)
    try:
        # Size is enforced once, by the messenger using MESSAGING_FILE_MAX_MB,
        # so checking it here too would ignore a configured higher limit.
        resolved = resolve_outbound_file(raw_path, roots=roots, max_bytes=None)
    except FileDeliveryError as exc:
        await _respond(handler, incoming, _failure(exc.user_message))
        return

    caption = handler.format_status("📎", resolved.name, None)
    try:
        msg_id = await handler.outbound.queue_send_file(
            incoming.chat_id,
            resolved.path,
            caption=caption,
            reply_to=incoming.message_id,
            fire_and_forget=False,
            message_thread_id=incoming.message_thread_id,
            caption_parse_mode=_caption_parse_mode(handler),
        )
    except FileDeliveryError as exc:
        await _respond(handler, incoming, _failure(exc.user_message))
        return
    except Exception as exc:
        logger.warning(
            "File delivery failed for chat {}: {}", incoming.chat_id, type(exc).__name__
        )
        await _respond(handler, incoming, _failure("The platform rejected the upload."))
        return
    finally:
        resolved.close()

    await handler.record_outgoing_message(
        incoming.platform, incoming.chat_id, msg_id, "file"
    )


def _caption_parse_mode(handler: MessagingCommandContext) -> str | None:
    """Return the platform's caption markup profile, if it exposes one."""
    supplied = getattr(handler, "parse_mode", None)
    if callable(supplied):
        mode = supplied()
        return mode if isinstance(mode, str) else None
    return None


async def _respond(
    handler: MessagingCommandContext,
    incoming: IncomingMessage,
    text: str,
) -> None:
    """Send a command response and record it as outgoing chat history."""
    msg_id = await handler.outbound.queue_send_message(
        incoming.chat_id,
        text,
        reply_to=incoming.message_id,
        fire_and_forget=False,
        message_thread_id=incoming.message_thread_id,
    )
    await handler.record_outgoing_message(
        incoming.platform, incoming.chat_id, msg_id, "command"
    )


async def handle_stats_command(
    handler: MessagingCommandContext, incoming: IncomingMessage
) -> None:
    """Handle /stats command."""
    stats = handler.cli_manager.get_stats()
    tree_count = handler.get_tree_count()
    ctx = handler.get_render_ctx()
    msg_id = await handler.outbound.queue_send_message(
        incoming.chat_id,
        "📊 "
        + ctx.bold("Stats")
        + "\n"
        + ctx.escape_text(f"• Active CLI: {stats['active_sessions']}")
        + "\n"
        + ctx.escape_text(f"• Message Trees: {tree_count}"),
        fire_and_forget=False,
        message_thread_id=incoming.message_thread_id,
    )
    await handler.record_outgoing_message(
        incoming.platform, incoming.chat_id, msg_id, "command"
    )


async def _delete_message_ids(
    handler: MessagingCommandContext, chat_id: str, msg_ids: set[str]
) -> None:
    """Best-effort delete messages by ID. Sorts numeric IDs descending."""
    if not msg_ids:
        return

    def _as_int(s: str) -> int | None:
        try:
            return int(s)
        except Exception:
            return None

    numeric: list[tuple[int, str]] = []
    non_numeric: list[str] = []
    for mid in msg_ids:
        n = _as_int(mid)
        if n is None:
            non_numeric.append(mid)
        else:
            numeric.append((n, mid))
    numeric.sort(reverse=True)
    non_numeric.sort(reverse=True)
    ordered = [mid for _, mid in numeric] + non_numeric

    failed = 0
    try:
        await handler.outbound.queue_delete_messages(
            chat_id,
            ordered,
            fire_and_forget=False,
        )
    except Exception as e:
        failed = len(ordered)
        logger.debug("Message delete failed for chat {}: {}", chat_id, type(e).__name__)

    if ordered:
        logger.info(
            "Clear delete attempted={} failed={}",
            len(ordered),
            failed,
        )


async def handle_clear_command(
    handler: MessagingCommandContext, incoming: IncomingMessage
) -> None:
    """
    Handle /clear command.

    Reply-scoped: delete the selected message and its literal reply subtree.
    Standalone: reset and delete the invoking chat's managed conversation.
    """
    if incoming.is_reply() and incoming.reply_to_message_id:
        result = await handler.clear_reply(
            incoming.scope,
            incoming.reply_to_message_id,
        )
        if result is None:
            msg_id = await handler.outbound.queue_send_message(
                incoming.chat_id,
                handler.format_status(
                    "🗑", "Cleared.", "Nothing to clear for that message."
                ),
                fire_and_forget=False,
                message_thread_id=incoming.message_thread_id,
            )
            await handler.record_outgoing_message(
                incoming.platform, incoming.chat_id, msg_id, "command"
            )
            return

        delete_message_ids = set(result.delete_message_ids)
        if incoming.message_id is not None:
            delete_message_ids.add(incoming.message_id)
        await _delete_message_ids(handler, incoming.chat_id, delete_message_ids)
        await handler.forget_tracked_message_ids(
            incoming.platform,
            incoming.chat_id,
            delete_message_ids,
        )
        return

    msg_ids = set(await handler.clear_chat(incoming.platform, incoming.chat_id))

    # Also delete the command message itself.
    if incoming.message_id is not None:
        msg_ids.add(incoming.message_id)

    await _delete_message_ids(handler, incoming.chat_id, msg_ids)
