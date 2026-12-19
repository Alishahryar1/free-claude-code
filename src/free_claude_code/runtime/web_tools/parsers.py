"""HTML parsing for web_search / web_fetch."""

import codecs
import re
from html.parser import HTMLParser
from typing import override
from urllib.parse import parse_qs, urlparse

from free_claude_code.core.text import text_or
from free_claude_code.core.web_tools import WebSearchResult


class SearchResultParser(HTMLParser):
    """DuckDuckGo lite HTML: extract result links and titles."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[WebSearchResult] = []
        self._href: str | None = None
        self._title_parts: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if href in (None, "") or "uddg=" not in href:
            return
        parsed = urlparse(href)
        query = parse_qs(parsed.query)
        uddg = query.get("uddg", [""])[0]
        if uddg == "":
            return
        self._href = uddg
        self._title_parts = []

    @override
    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._title_parts.append(data)

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._href is None:
            return
        title = " ".join("".join(self._title_parts).split())
        if title != "" and not any(result.url == self._href for result in self.results):
            self.results.append(WebSearchResult(title=title, url=self._href))
        self._href = None
        self._title_parts = []


_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "br",
        "button",
        "caption",
        "dd",
        "details",
        "dialog",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "header",
        "hgroup",
        "hr",
        "html",
        "legend",
        "li",
        "main",
        "menu",
        "nav",
        "ol",
        "option",
        "p",
        "pre",
        "search",
        "section",
        "select",
        "summary",
        "table",
        "td",
        "textarea",
        "th",
        "tr",
        "ul",
    }
)


class HTMLTextParser(HTMLParser):
    """Strip scripts/styles and collect visible text + title for fetch previews."""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.text_parts: list[str] = []
        self._line: list[str] = []
        self._in_title = False
        self._skip_depth = 0
        self._svg_depth = 0

    def _flush_line(self) -> None:
        text = " ".join("".join(self._line).split())
        self._line = []
        if text != "":
            self.text_parts.append(text)

    @override
    def close(self) -> None:
        super().close()
        self._flush_line()

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif tag == "svg":
            self._svg_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS:
            self._flush_line()

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag == "svg" and self._svg_depth > 0:
            self._svg_depth -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK_TAGS:
            self._flush_line()

    @override
    def handle_data(self, data: str) -> None:
        if self._in_title:
            text = " ".join(data.split())
            # An SVG <title> is an icon tooltip, not the document title.
            if text != "" and self._svg_depth == 0:
                self.title = f"{self.title} {text}".strip()
        elif self._skip_depth == 0:
            self._line.append(data)


_CONTENT_CHARSET = re.compile(r"charset\s*=\s*[\"']?\s*([\w.:-]+)", re.IGNORECASE)


class MetaCharsetParser(HTMLParser):
    """Find the charset the first <meta> declaration names, outside comments and scripts."""

    def __init__(self) -> None:
        super().__init__()
        self.charset: str | None = None

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "meta" or self.charset is not None:
            return
        values = {name: text_or(value, "") for name, value in attrs}
        if values.get("charset", "").strip() != "":
            self.charset = values["charset"].strip()
        elif values.get("http-equiv", "").strip().lower() == "content-type":
            match = _CONTENT_CHARSET.search(values.get("content", ""))
            if match is not None:
                self.charset = match.group(1)


def text_encoding(charset: str | None) -> str:
    """Return a usable text codec name from a charset label, defaulting to utf-8."""
    if isinstance(charset, str) and charset != "":
        try:
            name = codecs.lookup(charset).name
            _ = b"a".decode(name, "replace")  # rejects non-text codecs such as base64
            return name
        except LookupError, ValueError:
            pass
    return "utf-8"


# HTML decodes these labels with a wider codec than Python's codec of the same
# name (WHATWG Encoding Standard), e.g. iso-8859-1 as windows-1252.
_HTML_DECODERS = {
    "ascii": "cp1252",
    "iso8859-1": "cp1252",
    "iso8859-9": "cp1254",
    "iso8859-11": "cp874",
    "tis-620": "cp874",
    "shift_jis": "cp932",
    "gb2312": "gb18030",
    "gbk": "gb18030",
    "euc_kr": "cp949",
    "big5": "big5hkscs",
}
_BOM_CODECS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def declared_html_charset(body: bytes) -> str | None:
    """Return the charset a <meta> tag declares in the first 1024 bytes, as browsers prescan.

    A byte order mark wins over the tag, as in browsers. A page that can
    declare UTF-16 in ASCII bytes is not UTF-16, so that maps to utf-8.
    """
    for bom, codec in _BOM_CODECS:
        if body.startswith(bom):
            return codec
    parser = MetaCharsetParser()
    # latin-1 maps each byte to one character, so ASCII markup reads unchanged.
    parser.feed(body[:1024].decode("latin-1"))
    if parser.charset is None:
        return None
    charset = text_encoding(parser.charset)
    if charset.startswith("utf-16"):
        return "utf-8"
    return _HTML_DECODERS.get(charset, charset)
