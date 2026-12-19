"""The proxy preserves whitespace when selecting a fallback for missing text."""

from free_claude_code.core.text import text_or


def test_text_fallback_distinguishes_empty_from_whitespace() -> None:
    assert text_or(None, "fallback") == "fallback"
    assert text_or("", "fallback") == "fallback"
    assert text_or(" ", "fallback") == " "
    assert text_or("0", None) == "0"
    assert text_or("", None) is None
