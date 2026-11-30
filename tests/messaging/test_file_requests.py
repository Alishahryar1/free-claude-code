"""Agent-initiated file delivery: marker parsing and end-of-turn upload."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from free_claude_code.messaging.file_requests import (
    MARKER,
    agent_instructions,
    extract_file_requests,
)
from free_claude_code.messaging.models import IncomingMessage, MessageScope
from free_claude_code.messaging.platforms.file_delivery import (
    DEFAULT_MAX_FILE_BYTES,
)
from free_claude_code.messaging.rendering.profiles import build_rendering_profile
from free_claude_code.messaging.transcript import TranscriptBuffer
from free_claude_code.messaging.workflow import MessagingWorkflow


def _write(root: Path, name: str = "doc.pdf", size: int = 32) -> Path:
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"%PDF-1.4" + b"0" * size)
    return target


class TestExtractFileRequests:
    def test_marker_line_yields_path_and_is_stripped(self) -> None:
        result = extract_file_requests(f"Here you go:\n{MARKER} /tmp/a.pdf\nBye")
        assert result.paths == ("/tmp/a.pdf",)
        assert result.text == "Here you go:\nBye"
        assert MARKER not in result.text

    def test_multiple_paths_in_order(self) -> None:
        text = f"{MARKER} /a.pdf\n{MARKER} /b.pdf"
        assert extract_file_requests(text).paths == ("/a.pdf", "/b.pdf")

    def test_backticked_and_spaced_paths(self) -> None:
        text = f"{MARKER} `~/Docs/my report.pdf`\n{MARKER} /tmp/b.pdf`"
        assert extract_file_requests(text).paths == (
            "~/Docs/my report.pdf",
            "/tmp/b.pdf",
        )

    def test_marker_must_start_the_line(self) -> None:
        text = f"Write {MARKER} /tmp/a.pdf like this."
        result = extract_file_requests(text)
        assert result.paths == ()
        assert result.text == text

    def test_same_line_text_is_not_executed(self) -> None:
        result = extract_file_requests(f"{MARKER} /tmp/a.pdf and more text")
        assert result.paths == ("/tmp/a.pdf and more text",)

    def test_only_blank_whitespace_left(self) -> None:
        assert extract_file_requests(f"\n{MARKER} /tmp/a.pdf\n").text == ""


class TestAgentInstructions:
    def test_lists_roots_and_limit(self) -> None:
        text = agent_instructions(["/home/u/Documents"], 10)
        assert MARKER in text
        assert "/home/u/Documents" in text
        assert "10 MB" in text
        assert "file:///" in text

    def test_no_roots(self) -> None:
        assert "(none configured)" in agent_instructions([], 2.5)


class TestTranscriptCapture:
    def test_text_marker_is_captured_not_rendered(self) -> None:
        transcript = TranscriptBuffer(show_tool_results=False)
        transcript.apply({"type": "text_start", "index": 0})
        transcript.apply(
            {"type": "text_delta", "index": 0, "text": "Sent:\n[fcc:send-file] "}
        )
        transcript.apply({"type": "text_delta", "index": 0, "text": "/tmp/a.pdf"})
        transcript.apply({"type": "text_stop", "index": 0})
        transcript.apply({"type": "complete", "status": "success"})

        assert transcript.requested_files == ["/tmp/a.pdf"]
        from free_claude_code.messaging.rendering.profiles import (
            build_rendering_profile,
        )

        rendered = transcript.render(
            build_rendering_profile("discord").render_ctx,
            limit_chars=4000,
            status="✅ **Complete**",
        )
        assert "fcc:send-file" not in rendered
        assert "Sent:" in rendered

    def test_marker_split_across_deltas(self) -> None:
        transcript = TranscriptBuffer(show_tool_results=False)
        transcript.apply({"type": "text_start", "index": 0})
        for chunk in (
            "Done. [fcc:send",
            "-file] /tmp/a",
            ".pdf\n",
            "Enjoy\n",  # the marker line is only complete once it ends
        ):
            transcript.apply({"type": "text_delta", "index": 0, "text": chunk})
        transcript.apply({"type": "text_stop", "index": 0})
        assert transcript.requested_files == ["/tmp/a.pdf"]

    def test_final_marker_without_newline_is_flushed(self) -> None:
        transcript = TranscriptBuffer(show_tool_results=False)
        transcript.apply({"type": "text_start", "index": 0})
        transcript.apply({"type": "text_delta", "index": 0, "text": "ok\n"})
        transcript.apply(
            {"type": "text_delta", "index": 0, "text": "[fcc:send-file] /tmp/z.pdf"}
        )
        transcript.apply({"type": "text_stop", "index": 0})
        assert transcript.requested_files == ["/tmp/z.pdf"]

    def test_complete_tool_use_path_does_not_touch_text(self) -> None:
        transcript = TranscriptBuffer(show_tool_results=False)
        transcript.apply({"type": "text_chunk", "index": 0, "text": "no marker here\n"})
        assert transcript.requested_files == []


def _workflow(roots: list[str], *, enabled: bool = True) -> MessagingWorkflow:
    outbound = MagicMock()
    outbound.queue_send_file = AsyncMock(return_value="9")
    outbound.queue_send_message = AsyncMock(return_value="8")
    return MessagingWorkflow(
        outbound,
        MagicMock(),
        MagicMock(),
        platform_name="discord",
        file_roots=lambda: roots,
        agent_file_send=enabled,
    )


@pytest.mark.asyncio
class TestWorkflowDelivery:
    async def test_uploads_requested_file(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        wf = _workflow([str(tmp_path)])
        await wf._deliver_requested_files([str(target)], _scope())

        wf.outbound.queue_send_file.assert_awaited_once()
        args = wf.outbound.queue_send_file.await_args
        assert args.args[1].endswith("doc.pdf")
        assert "doc.pdf" in args.kwargs["caption"]
        assert args.kwargs["caption_parse_mode"] is None  # Discord profile
        wf.outbound.queue_send_message.assert_not_awaited()

    async def test_outside_root_reports_status(self, tmp_path: Path) -> None:
        root = tmp_path / "allowed"
        root.mkdir()
        outside = _write(tmp_path / "elsewhere", "x.pdf")
        wf = _workflow([str(root)])
        await wf._deliver_requested_files([str(outside)], _scope())

        wf.outbound.queue_send_file.assert_not_awaited()
        text = wf.outbound.queue_send_message.await_args.args[1]
        assert "outside" in text

    async def test_no_paths_does_nothing(self, tmp_path: Path) -> None:
        wf = _workflow([str(tmp_path)])
        await wf._deliver_requested_files([], _scope())
        wf.outbound.queue_send_file.assert_not_awaited()
        wf.outbound.queue_send_message.assert_not_awaited()

    async def test_platform_failure_is_reported(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        wf = _workflow([str(tmp_path)])
        wf.outbound.queue_send_file = AsyncMock(side_effect=RuntimeError("boom"))
        await wf._deliver_requested_files([str(target)], _scope())
        text = wf.outbound.queue_send_message.await_args.args[1]
        assert "rejected" in text

    async def test_admission_adds_instructions(self, tmp_path: Path) -> None:
        wf = _workflow([str(tmp_path)])
        incoming = IncomingMessage(
            text="send me the report",
            chat_id="c",
            user_id="u",
            message_id="m",
            platform="discord",
        )
        updated = wf._with_agent_instructions(incoming)
        assert updated.text.startswith("FILE DELIVERY:")
        assert updated.text.endswith("send me the report")
        assert str(tmp_path) in updated.text

    async def test_admission_instructions_can_be_disabled(self, tmp_path: Path) -> None:
        wf = _workflow([str(tmp_path)], enabled=False)
        incoming = IncomingMessage(
            text="hi", chat_id="c", user_id="u", message_id="m", platform="discord"
        )
        assert wf._with_agent_instructions(incoming) is incoming


def _scope() -> MessageScope:
    return MessageScope(platform="discord", chat_id="42")


def test_file_max_bytes_default_matches_settings_default() -> None:
    assert DEFAULT_MAX_FILE_BYTES == 10 * 1024 * 1024


@pytest.mark.asyncio
class TestNodeRunnerHook:
    def _runner(self, deliver: Any) -> Any:
        from free_claude_code.messaging.node_runner import MessagingNodeRunner
        from free_claude_code.messaging.trees import (
            NodeClaim,
            NodeUiTarget,
            TreeIdentity,
        )

        queue = MagicMock()
        queue.complete_claim = AsyncMock(return_value=None)
        identity = TreeIdentity(scope=_scope(), root_id="r1")
        runner = MessagingNodeRunner(
            platform_name="discord",
            outbound=MagicMock(),
            cli_manager=MagicMock(),
            get_tree_queue=lambda: queue,
            format_status=lambda *a: "s",
            get_parse_mode=lambda: None,
            get_render_ctx=MagicMock,
            get_limit_chars=lambda: 4000,
            deliver_files=deliver,
        )
        claim = NodeClaim(
            identity=identity,
            claim_id="c1",
            node=NodeUiTarget(
                node_id="n1", scope=identity.scope, status_message_id="s1"
            ),
            prompt="p",
            parent_session_id=None,
        )
        return runner, claim

    async def test_delivers_once_after_completion(self, tmp_path: Path) -> None:
        target = _write(tmp_path)
        wf = _workflow([str(tmp_path)])
        deliver = AsyncMock(wraps=wf._deliver_requested_files)
        runner, claim = self._runner(deliver)
        transcript = TranscriptBuffer(show_tool_results=False)
        transcript.requested_files.append(str(target))

        await runner._complete_claim(claim, None, transcript)
        await runner._complete_claim(claim, None, transcript)

        deliver.assert_awaited_once_with(
            [str(target)], claim.identity.scope, message_thread_id=None
        )
        # The real workflow callback runs, proving the call signature matches.
        wf.outbound.queue_send_file.assert_awaited_once()
        assert transcript.requested_files == []

    async def test_no_request_no_delivery(self) -> None:
        deliver = AsyncMock()
        runner, claim = self._runner(deliver)
        await runner._complete_claim(
            claim, None, TranscriptBuffer(show_tool_results=False)
        )
        deliver.assert_not_awaited()

    async def test_without_transcript_is_a_no_op(self) -> None:
        deliver = AsyncMock()
        runner, claim = self._runner(deliver)
        await runner._complete_claim(claim, None, None)
        deliver.assert_not_awaited()


class TestTranscriptEdgeCases:
    def test_marker_in_message_after_first_chunk_is_delivered(self) -> None:
        transcript = TranscriptBuffer(show_tool_results=False)
        transcript.apply({"type": "text_start", "index": 0})
        text = "Oto plik:\n[fcc:send-file] /tmp/a.pdf\nBye"
        for start in range(0, len(text), 12):
            transcript.apply(
                {"type": "text_delta", "index": 0, "text": text[start : start + 12]}
            )
        transcript.apply({"type": "text_stop", "index": 0})

        assert transcript.requested_files == ["/tmp/a.pdf"]
        rendered = transcript.render(
            build_rendering_profile("discord").render_ctx,
            limit_chars=4000,
            status="",
        )
        assert "fcc:send-file" not in rendered
        assert "Oto plik:" in rendered
        assert "Bye" in rendered

    def test_discard_pending_reevaluates_as_text(self) -> None:
        transcript = TranscriptBuffer(show_tool_results=False)
        transcript.apply({"type": "text_start", "index": 0})
        # The marker line is missing a trailing newline; at text end it is
        # returned as normal text since it never completes as a line.
        transcript.apply({"type": "text_delta", "index": 0, "text": "x [fcc:send-file"})
        transcript.apply({"type": "text_stop", "index": 0})
        rendered = transcript.render(
            build_rendering_profile("discord").render_ctx,
            limit_chars=4000,
            status="",
        )
        assert "fcc:send" in rendered


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 12, 20, 1000])
def test_marker_line_delivered_and_hidden_at_any_chunk_size(chunk: int) -> None:
    transcript = TranscriptBuffer(show_tool_results=False)
    transcript.apply({"type": "text_start", "index": 0})
    text = "Oto plik:\n[fcc:send-file] /tmp/a.pdf\nMiłego dnia!"
    for start in range(0, len(text), chunk):
        transcript.apply(
            {"type": "text_delta", "index": 0, "text": text[start : start + chunk]}
        )
    transcript.apply({"type": "text_stop", "index": 0})

    rendered = transcript.render(
        build_rendering_profile("discord").render_ctx,
        limit_chars=4000,
        status="",
    )
    assert transcript.requested_files == ["/tmp/a.pdf"]
    assert "fcc:" not in rendered
    assert rendered == "Oto plik:\nMiłego dnia!"
