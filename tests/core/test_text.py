"""The proxy preserves whitespace when selecting a fallback for missing text."""

from free_claude_code.core.text import display_text, text_or


def test_text_fallback_distinguishes_empty_from_whitespace() -> None:
    assert text_or(None, "fallback") == "fallback"
    assert text_or("", "fallback") == "fallback"
    assert text_or(" ", "fallback") == " "
    assert text_or("0", None) == "0"
    assert text_or("", None) is None


def test_display_text_preserves_existing_event_and_history_placeholders() -> None:
    assert display_text(None) == ""
    assert display_text(False) == ""
    assert display_text(0) == ""
    assert display_text([], "tool") == "tool"
    assert display_text(" ") == " "
    assert display_text(123) == "123"
