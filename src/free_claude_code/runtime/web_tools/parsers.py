"""HTML parsing for web_search / web_fetch."""

import codecs
import re
import sys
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


class HTMLTextParser(HTMLParser):
    """Strip scripts/styles and collect visible text + title for fetch previews."""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.text_parts: list[str] = []
        self._in_title = False
        self._skip_depth = 0
        self._svg_depth = 0

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif tag == "svg":
            self._svg_depth += 1
        elif tag == "title":
            self._in_title = True

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag == "svg" and self._svg_depth > 0:
            self._svg_depth -= 1
        elif tag == "title":
            self._in_title = False

    @override
    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if text == "":
            return
        if self._in_title:
            # An SVG <title> is an icon tooltip, not the document title.
            if self._svg_depth == 0:
                self.title = f"{self.title} {text}".strip()
        elif self._skip_depth == 0:
            self.text_parts.append(text)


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


_TEXT_APPLICATION_TYPES = frozenset(
    {
        "application/ecmascript",
        "application/graphql",
        "application/javascript",
        "application/json",
        "application/jsonl",
        "application/ndjson",
        "application/sql",
        "application/toml",
        "application/x-javascript",
        "application/x-ndjson",
        "application/x-sh",
        "application/x-yaml",
        "application/xml",
        "application/yaml",
    }
)


def is_text_media_type(media_type: str) -> bool:
    """Return whether a lowercase media type without parameters is known to be text."""
    return (
        media_type == ""
        or media_type.startswith("text/")
        or media_type.endswith(("+json", "+xml", "+yaml"))
        or media_type in _TEXT_APPLICATION_TYPES
    )


# PDF readers look for the header in the first 1024 bytes, not only at the start.
# After the start it has to be a line of its own, because text can mention it.
_PDF_HEADER = re.compile(
    rb"\A(?:\xef\xbb\xbf)?\s*%PDF-\d(?:\.\d|[ \t]*[\r\n])"
    rb"|[\r\n]%PDF-\d\.\d[ \t]*[\r\n]"
)
_PDF_HEADER_WINDOW_BYTES = 1024
# Binary Netpbm images (PBM, PGM, PPM, PAM) have an ASCII header, and their
# pixels can be bytes that decode as text. A comment runs to the end of its line,
# so there is only one way to split a run of comments and no backtracking.
_NETPBM_HEADER = re.compile(
    rb"P[456]\s+(?:#[^\r\n]*[\r\n]\s*)*\d+\s+\d+\s"
    rb"|P7\s+(?:#[^\r\n]*[\r\n]\s*)*WIDTH\s"
)
_SURROGATE = re.compile("[\ud800-\udfff]")
_BYTE_ORDER_MARKS = {
    "utf-16": (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE),
    "utf-32": (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE),
}


def _has_pdf_header(body: bytes) -> bool:
    # The header has to start in the window; the rest of its line may be past it.
    match = _PDF_HEADER.search(body, 0, _PDF_HEADER_WINDOW_BYTES + 32)
    return (
        match is not None
        and body.index(b"%PDF-", match.start()) < _PDF_HEADER_WINDOW_BYTES
    )


def is_binary_body(body: bytes, encoding: str, *, truncated: bool = False) -> bool:
    """Return whether a body is a PDF or Netpbm image, or does not decode as text.

    ``truncated`` says the body was cut at the size cap, so its last character
    may be incomplete.
    """
    if _has_pdf_header(body):
        return True
    if _NETPBM_HEADER.match(body) is not None:
        return True
    marks = _BYTE_ORDER_MARKS.get(encoding)
    if marks is not None and not body.startswith(marks):
        # bytes.decode() assumes the native order without a byte order mark; the
        # incremental decoder raises instead unless its name says the order.
        encoding = f"{encoding}-{'le' if sys.byteorder == 'little' else 'be'}"
    try:
        text = codecs.getincrementaldecoder(encoding)().decode(
            body, final=not truncated
        )
    except UnicodeError:
        return True
    return "\0" in text or _SURROGATE.search(_join_surrogate_pairs(text)) is not None


def _join_surrogate_pairs(text: str) -> str:
    """Turn surrogate pairs into the characters they stand for; lone ones stay."""
    if _SURROGATE.search(text) is None:
        return text
    return text.encode("utf-16-le", "surrogatepass").decode(
        "utf-16-le", "surrogatepass"
    )


def decode_text(body: bytes, encoding: str) -> str:
    """Decode a body, with U+FFFD for whatever is not valid text.

    Codecs such as utf-7 and unicode_escape can return surrogates even with
    ``errors="replace"``. A pair is one character; a lone one cannot be encoded in
    a JSON response.
    """
    text = _join_surrogate_pairs(body.decode(encoding, errors="replace"))
    return _SURROGATE.sub("\ufffd", text)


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
