from unittest.mock import MagicMock

import pytest

from free_claude_code.messaging.rendering.markdown import TELEGRAM_MARKDOWN_V2
from free_claude_code.messaging.transcript import RenderCtx, TranscriptBuffer


@pytest.fixture
def handler() -> tuple[MagicMock, MagicMock, MagicMock]:
    platform = MagicMock()
    cli = MagicMock()
    store = MagicMock()
    return (platform, cli, store)


def _ctx() -> RenderCtx:
    return RenderCtx(
        bold=TELEGRAM_MARKDOWN_V2.bold,
        code_inline=TELEGRAM_MARKDOWN_V2.code_inline,
        escape_code=TELEGRAM_MARKDOWN_V2.escape_code,
        escape_text=TELEGRAM_MARKDOWN_V2.escape,
        render_markdown=TELEGRAM_MARKDOWN_V2.render,
    )


def test_truncation_closes_code_blocks(handler: object) -> None:
    """Verify that truncation correctly closes open code blocks."""
    t = TranscriptBuffer()
    t.apply(
        {
            "type": "thinking_chunk",
            "text": "Starting some long thinking process that will definitely cause truncation later on...",
        }
    )
    t.apply(
        {
            "type": "text_chunk",
            "text": "```python\ndef very_long_function():\n    # " + ("A" * 4000),
        }
    )

    msg = t.render(_ctx(), limit_chars=3900, status="✅ *Complete*")

    # The backtick count must be even to be a valid block.
    assert msg.count("```") % 2 == 0
    assert msg.endswith("```") or "✅ *Complete*" in msg.split("```")[-1]


def test_truncation_preserves_status(handler: object) -> None:
    """Verify that status is still appended after truncation."""
    status = "READY_STATUS"
    t = TranscriptBuffer()
    t.apply({"type": "thinking_chunk", "text": "Thinking..."})
    t.apply({"type": "text_chunk", "text": "A" * 5000})
    msg = t.render(_ctx(), limit_chars=3900, status=status)

    assert status in msg


def test_empty_components_with_status(handler: object) -> None:
    """Verify message building with just a status."""
    status = "Simple Status"
    t = TranscriptBuffer()
    msg = t.render(_ctx(), limit_chars=3900, status=status)
    assert msg == "\n\nSimple Status"


def test_render_markdown_unclosed_markdown() -> None:
    """Malformed markdown (e.g. unclosed *) does not crash and produces acceptable output."""
    from free_claude_code.messaging.rendering.markdown import TELEGRAM_MARKDOWN_V2

    md = "*bold without close"
    out = TELEGRAM_MARKDOWN_V2.render(md)
    assert out is not None
    assert "bold" in out


def test_escape_md_v2_unicode_emoji() -> None:
    """Unicode and emoji pass through correctly (no special char escaping needed)."""
    from free_claude_code.messaging.rendering.markdown import TELEGRAM_MARKDOWN_V2

    text = "Hello 世界 🎉 café"
    assert TELEGRAM_MARKDOWN_V2.escape(text) == text
    assert TELEGRAM_MARKDOWN_V2.escape_code(text) == text
