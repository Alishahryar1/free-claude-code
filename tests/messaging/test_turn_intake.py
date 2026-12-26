"""Tests for messaging turn intake admission outcomes."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from free_claude_code.messaging.models import (
    AdmissionToken,
    IncomingMessage,
    MessageScope,
)
from free_claude_code.messaging.trees import AdmissionRejection, QueueDecision
from free_claude_code.messaging.turn_intake import MessagingTurnIntake

_SCOPE = MessageScope(platform="telegram", chat_id="chat")


def _make_intake(decision: QueueDecision) -> MessagingTurnIntake:
    outbound = MagicMock()
    outbound.queue_send_message = AsyncMock(return_value="status_1")
    outbound.queue_edit_message = AsyncMock()
    session_store = AsyncMock()
    return MessagingTurnIntake(
        platform_name="telegram",
        outbound=outbound,
        session_store=session_store,
        command_context=MagicMock(),
        resolve_reply=AsyncMock(return_value=None),
        admit_turn=AsyncMock(return_value=decision),
        format_status=lambda *args: "status",
        get_parse_mode=lambda: None,
    )


@pytest.mark.asyncio
async def test_rejected_admission_deletes_downloaded_image(tmp_path: Path) -> None:
    image_file = tmp_path / "photo.jpg"
    _ = image_file.write_bytes(b"image data")

    decision = QueueDecision(
        claim=None,
        position=None,
        snapshot=None,
        rejection=AdmissionRejection.PARENT_REMOVED,
    )
    intake = _make_intake(decision)

    incoming = IncomingMessage(
        text="describe this",
        chat_id="chat",
        user_id="user",
        message_id="msg_1",
        platform="telegram",
        image_path=image_file,
    )

    delete_messages = AsyncMock()
    with (
        patch.object(intake.outbound, "queue_delete_messages", new=delete_messages),
        patch(
            "free_claude_code.messaging.turn_intake.dispatch_command",
            return_value=False,
        ),
    ):
        await intake.handle_message(
            incoming,
            admission_token=AdmissionToken(stop_generation=0, clear_generation=0),
        )

    assert not image_file.exists()
    delete_messages.assert_awaited_once()
