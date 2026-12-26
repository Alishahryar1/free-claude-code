"""Outbound request, parsing, and resource ownership with no network access."""

import asyncio
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Mapping
from types import SimpleNamespace
from typing import override
from urllib.parse import quote

import httpx
import pytest
from aiohttp import TCPConnector
from aiohttp.abc import AbstractResolver

from free_claude_code.core.web_tools import WebSearchResult
from free_claude_code.runtime.web_tools import client as web_client
from free_claude_code.runtime.web_tools.parsers import (
    declared_html_charset,
    decode_text,
    is_binary_body,
    is_text_media_type,
    text_encoding,
)
from tests.assertions import cancel_and_assert_cancelled

_NATIVE_ORDER = "le" if sys.byteorder == "little" else "be"


def _httpx_clients(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
) -> list[httpx.AsyncClient]:
    original_client = httpx.AsyncClient
    clients = []

    def construct(
        *, timeout: float, follow_redirects: bool, headers: Mapping[str, str]
    ) -> httpx.AsyncClient:
        client = original_client(
            timeout=timeout,
            follow_redirects=follow_redirects,
            headers=headers,
            transport=httpx.MockTransport(handler),
        )
        clients.append(client)
        return client

    monkeypatch.setattr(web_client.httpx, "AsyncClient", construct)
    return clients


@pytest.mark.asyncio
async def test_search_request_parsing_limit_and_client_closure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("https://lite.duckduckgo.com/lite/")
        assert request.url.params["q"] == "query & details"
        assert "free-claude-code/" in request.headers["User-Agent"]
        links = [
            f'<a href="/l/?uddg=https%3A%2F%2Fexample.com%2F{index}">Title {index}</a>'
            for index in range(12)
        ]
        links.insert(1, links[0])
        return httpx.Response(200, text="".join(links))

    clients = _httpx_clients(monkeypatch, handle)
    result = await web_client.HTTPWebToolsClient().search("query & details")
    assert result == [
        WebSearchResult(title=f"Title {index}", url=f"https://example.com/{index}")
        for index in range(10)
    ]
    assert len(clients) == 1 and clients[0].is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [500, 65_536])
async def test_search_stops_at_the_response_byte_limit(
    monkeypatch: pytest.MonkeyPatch,
    cap: int,
) -> None:
    link = b'<a href="/l/?uddg=https%3A%2F%2Fexample.com">First</a>'
    later = b'<a href="/l/?uddg=https%3A%2F%2Fother.example">Later</a>'

    class Results(httpx.AsyncByteStream):
        @override
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (link.rjust(cap) + later).ljust(65_536)
            pytest.fail("Search read another chunk after reaching the limit")

    monkeypatch.setattr(web_client.constants, "MAX_WEB_FETCH_RESPONSE_BYTES", cap)
    clients = _httpx_clients(
        monkeypatch, lambda request: httpx.Response(200, stream=Results())
    )
    results = await web_client.HTTPWebToolsClient().search("test")
    assert results == [WebSearchResult(title="First", url="https://example.com")]
    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_search_decodes_result_urls_and_titles_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = [
        "https://en.wikipedia.org/wiki/C%23_(disambiguation)",
        "https://example.com/files/a%2Fb?q=x%26y",
        "https://example.com/100%25",
        "https://example.com/caf%C3%A9",
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        links = [
            f'<a href="/l/?uddg={quote(url, safe="")}&amp;rut=x">Title {index}</a>'
            for index, url in enumerate(targets)
        ]
        links.append(
            '<a href="/l/?uddg=https%3A%2F%2Fexample.com%2Ftags">'
            "Escape &amp;lt;b&amp;gt; in HTML</a>"
        )
        return httpx.Response(200, text="".join(links))

    _ = _httpx_clients(monkeypatch, handle)
    result = await web_client.HTTPWebToolsClient().search("query")
    assert result == [
        *(
            WebSearchResult(title=f"Title {index}", url=url)
            for index, url in enumerate(targets)
        ),
        WebSearchResult(
            title="Escape &lt;b&gt; in HTML", url="https://example.com/tags"
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_body", [False, True])
async def test_search_cancellation_closes_client_and_open_response(
    monkeypatch: pytest.MonkeyPatch, cancel_during_body: bool
) -> None:
    entered = asyncio.Event()

    class Body(httpx.AsyncByteStream):
        closed = False

        @override
        async def __aiter__(self) -> AsyncIterator[bytes]:
            entered.set()
            await asyncio.Event().wait()
            yield b""

        @override
        async def aclose(self) -> None:
            self.closed = True

    body = Body()

    async def handle(request: object) -> httpx.Response:
        if not cancel_during_body:
            entered.set()
            await asyncio.Event().wait()
        return httpx.Response(200, stream=body)

    clients = _httpx_clients(monkeypatch, handle)
    task = asyncio.create_task(web_client.HTTPWebToolsClient().search("held"))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await cancel_and_assert_cancelled(task)
        assert len(clients) == 1 and clients[0].is_closed
        assert body.closed is cancel_during_body
    finally:
        if not task.done():
            _ = task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_fetch_cancellation_closes_response_session_and_connector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from free_claude_code.application.web_tools.ports import WebFetchEgressPolicy

    entered = asyncio.Event()
    response_closed: list[bool] = []
    session_closed: list[bool] = []
    connectors = []
    original_connector = web_client.TCPConnector

    def connector(*, resolver: AbstractResolver, force_close: bool) -> TCPConnector:
        value = original_connector(resolver=resolver, force_close=force_close)
        connectors.append(value)
        return value

    async def chunks(_size: int) -> AsyncIterator[bytes]:
        entered.set()
        await asyncio.Event().wait()
        yield b""

    @asynccontextmanager
    async def response(
        url: str, *, allow_redirects: bool
    ) -> AsyncGenerator[SimpleNamespace]:
        assert url == "https://8.8.8.8/"
        assert allow_redirects is False
        try:
            yield SimpleNamespace(
                status=200,
                url=url,
                headers={},
                charset=None,
                raise_for_status=lambda: None,
                content=SimpleNamespace(iter_chunked=chunks),
            )
        finally:
            response_closed.append(True)

    @asynccontextmanager
    async def session(**kwargs: object) -> AsyncGenerator[SimpleNamespace]:
        assert kwargs["connector"] is connectors[-1]
        try:
            yield SimpleNamespace(get=response)
        finally:
            session_closed.append(True)

    monkeypatch.setattr(web_client, "TCPConnector", connector)
    monkeypatch.setattr(web_client, "ClientSession", session)
    task = asyncio.create_task(
        web_client.HTTPWebToolsClient().fetch(
            "https://8.8.8.8/",
            egress=WebFetchEgressPolicy(False, frozenset({"https"})),
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await cancel_and_assert_cancelled(task)
        assert response_closed == [True]
        assert session_closed == [True]
        assert len(connectors) == 1 and connectors[0].closed
    finally:
        if not task.done():
            _ = task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "charset", "body", "expected_title", "expected_data"),
    [
        (
            {"content-type": "text/html"},
            None,
            b"<html><head><title>Test Title</title></head><body><p>Hello world</p></body></html>",
            "Test Title",
            "Hello world",
        ),
        (
            {"content-type": "text/html"},
            None,
            b"<html><head><title>Test Title</title></head><body>"
            b'<svg viewBox="0 0 24 24"><title>Open menu</title><path d=""/></svg>'
            b"<svg/><p>Hello world</p></body></html>",
            "Test Title",
            "Hello world",
        ),
        (
            {},
            None,
            b"Plain utf-8 body",
            "https://8.8.8.8/",
            "Plain utf-8 body",
        ),
        (
            {"content-type": "text/plain; charset=iso-8859-1"},
            "iso-8859-1",
            b"caf\xe9",
            "https://8.8.8.8/",
            "café",
        ),
        (
            {"content-type": "text/plain; charset=bogus"},
            "bogus",
            b"fallback text",
            "https://8.8.8.8/",
            "fallback text",
        ),
        (
            {"content-type": "application/problem+json"},
            None,
            b'{"title": "ok"}',
            "https://8.8.8.8/",
            '{"title": "ok"}',
        ),
        (
            {"content-type": "application/vnd.apple.mpegurl"},
            None,
            b"#EXTM3U\n",
            "https://8.8.8.8/",
            "#EXTM3U\n",
        ),
        (
            {"content-type": "application/pdf"},
            None,
            b"",
            "https://8.8.8.8/",
            "",
        ),
        (
            {"content-type": "text/html"},
            None,
            '<meta charset="Shift_JIS"><title>\u65e5\u672c\u8a9e</title><p>\u3053\u3093\u306b\u3061\u306f</p>'.encode(
                "shift_jis"
            ),
            "\u65e5\u672c\u8a9e",
            "\u3053\u3093\u306b\u3061\u306f",
        ),
        (
            {"content-type": "text/html"},
            None,
            '<meta charset="Shift_JIS"><title>\u2460 \u65e5\u672c</title>'.encode(
                "cp932"
            ),
            "\u2460 \u65e5\u672c",
            "",
        ),
        (
            {"content-type": "text/html"},
            None,
            "<title>Caf\u00e9</title><p>cr\u00e8me</p>".encode("utf-16"),
            "Caf\u00e9",
            "cr\u00e8me",
        ),
        (
            {"content-type": "text/html"},
            None,
            b'<meta http-equiv="Content-Type" content="text/html; charset=windows-1252">'
            b"<title>Caf\xe9</title><p>cr\xe8me \x80</p>",
            "Caf\u00e9",
            "cr\u00e8me \u20ac",
        ),
        (
            {"content-type": "text/html"},
            None,
            '<!-- <meta charset="windows-1252"> --><meta charset="utf-8">'
            "<title>Caf\u00e9</title>".encode(),
            "Caf\u00e9",
            "",
        ),
        (
            {"content-type": "text/html"},
            None,
            b'<meta charset="base64_codec"><title>Plain</title>',
            "Plain",
            "",
        ),
        (
            {"content-type": "text/html; charset=utf-8"},
            "utf-8",
            '<meta charset="iso-8859-1"><title>Caf\u00e9</title>'.encode(),
            "Caf\u00e9",
            "",
        ),
        (
            {"content-type": "application/octet-stream; charset=utf-16"},
            "utf-16",
            "text".encode(f"utf-16-{_NATIVE_ORDER}"),
            "https://8.8.8.8/",
            "text",
        ),
        (
            {"content-type": "text/plain; charset=unicode_escape"},
            "unicode_escape",
            rb"a\ud800b",
            "https://8.8.8.8/",
            "a\ufffdb",
        ),
        (
            {"content-type": "text/plain"},
            None,
            '<meta charset="iso-8859-1"> caf\u00e9'.encode(),
            "https://8.8.8.8/",
            '<meta charset="iso-8859-1"> caf\u00e9',
        ),
    ],
)
async def test_fetch_charset_and_content_type_handling(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    charset: str | None,
    body: bytes,
    expected_title: str,
    expected_data: str,
) -> None:
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from free_claude_code.application.web_tools.ports import WebFetchEgressPolicy

    async def chunks(_size: int) -> AsyncIterator[bytes]:
        yield body

    def raise_for_unread_encoding() -> str:
        if charset not in (None, ""):
            return charset
        raise RuntimeError("Cannot compute fallback encoding of a not yet read body")

    @asynccontextmanager
    async def response(
        url: str, *, allow_redirects: bool
    ) -> AsyncGenerator[SimpleNamespace]:
        assert url == "https://8.8.8.8/"
        assert allow_redirects is False
        yield SimpleNamespace(
            status=200,
            url=url,
            headers=headers,
            charset=charset,
            get_encoding=raise_for_unread_encoding,
            raise_for_status=lambda: None,
            content=SimpleNamespace(iter_chunked=chunks),
        )

    @asynccontextmanager
    async def session(**kwargs: object) -> AsyncGenerator[SimpleNamespace]:
        yield SimpleNamespace(get=response)

    monkeypatch.setattr(web_client, "ClientSession", session)
    result = await web_client.HTTPWebToolsClient().fetch(
        "https://8.8.8.8/",
        egress=WebFetchEgressPolicy(False, frozenset({"https"})),
    )
    assert result.url == "https://8.8.8.8/"
    assert result.title == expected_title
    assert result.media_type == "text/plain"
    assert result.data == expected_data


@pytest.mark.parametrize(
    ("media_type", "expected"),
    [
        ("", True),
        ("text/plain", True),
        ("text/html", True),
        ("application/json", True),
        ("application/ld+json", True),
        ("application/xml", True),
        ("application/xhtml+xml", True),
        ("application/javascript", True),
        ("application/pdf", False),
        ("application/octet-stream", False),
        ("application/zip", False),
        ("image/png", False),
        ("audio/mpeg", False),
    ],
)
def test_is_text_media_type(media_type: str, expected: bool) -> None:
    assert is_text_media_type(media_type) is expected


@pytest.mark.parametrize(
    ("body", "encoding", "expected"),
    [
        (b"", "utf-8", False),
        (b"#EXTM3U\n", "utf-8", False),
        ("caf\u00e9".encode()[:-1], "utf-8", True),
        ("caf\u00e9".encode("latin-1") + b"\n", "utf-8", True),
        ("caf\u00e9".encode("latin-1"), "latin-1", False),
        ("text".encode("utf-16"), "utf-16", False),
        ("text".encode("utf-32"), "utf-32", False),
        ("text".encode(f"utf-16-{_NATIVE_ORDER}"), "utf-16", False),
        ("text".encode(f"utf-32-{_NATIVE_ORDER}"), "utf-32", False),
        (rb"\u0041", "unicode_escape", False),
        (rb"\ud800", "unicode_escape", True),
        (rb"\ud83d\ude00", "unicode_escape", False),
        (rb"\ude00\ud83d", "unicode_escape", True),
        (b"PK\x03\x04\x00\x00", "utf-8", True),
        (b"PK\x03\x04\x00\x00", "latin-1", True),
        (b"%PDF-1.4\n", "utf-8", True),
        (b"\n%PDF-1.4\n", "utf-8", True),
        (b"\xef\xbb\xbf%PDF-1.4\n", "utf-8", True),
        (b"HTTP/1.1 200 OK\r\n%PDF-1.4\r\n", "utf-8", True),
        (b"# Notes\n\nA file starts with %PDF-1.4 and a comment.\n", "utf-8", False),
        (b"# Notes\n\n%PDF-1.4 is the header of a file.\n", "utf-8", False),
        (b" " * 1023 + b"%PDF-1.4\n", "utf-8", True),
        (b" " * 1023 + b"%PDF-1", "utf-8", False),
        (b"%PDF-1\n1 0 obj\n", "utf-8", True),
        (b" " * 1024 + b"%PDF-1.4\n", "utf-8", False),
        (b"#" * 1022 + b"\n%PDF-1.4\n", "utf-8", True),
        (b"#" * 1023 + b"\n%PDF-1.4\n", "utf-8", False),
        (b"P4\n16 2\nUUUU", "utf-8", True),
        (b"P6\n# made by hand\n1 1\n255\nUUU", "utf-8", True),
        (b"P6\n#\n# two comments\n\n1 1\n255\nUUU", "utf-8", True),
        (b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 1\nMAXVAL 255\nENDHDR\nU", "utf-8", True),
        (b"P1\n2 2\n0 1\n1 0\n", "utf-8", False),
        (b"P4 is a build of Perforce\n", "utf-8", False),
    ],
)
def test_is_binary_body(body: bytes, encoding: str, expected: bool) -> None:
    assert is_binary_body(body, encoding) is expected


@pytest.mark.parametrize("magic", [b"P6", b"P7"])
@pytest.mark.parametrize("filler", [b"# ", b"#\n", b"# a\n ", b" ", b"1", b"1 "])
def test_is_binary_body_is_fast_for_a_long_netpbm_like_header(
    magic: bytes, filler: bytes
) -> None:
    body = magic + b"\n" + filler * 50_000 + b"x"
    started = time.perf_counter()

    _ = is_binary_body(body, "utf-8")

    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_is_binary_body_allows_a_character_cut_at_the_size_cap(encoding: str) -> None:
    body = "caf\u00e9".encode(encoding)[:-1]

    assert is_binary_body(body, encoding, truncated=True) is False
    assert is_binary_body(body, encoding) is True


@pytest.mark.parametrize("encoding", ["unicode_escape", "utf-7"])
def test_decode_text_returns_no_lone_surrogates(encoding: str) -> None:
    body = {"unicode_escape": rb"a\ud800b", "utf-7": b"a+2AA-b"}[encoding]
    assert "\ud800" in body.decode(encoding, errors="replace")

    assert decode_text(body, encoding) == "a\ufffdb"


def test_decode_text_joins_surrogate_pairs() -> None:
    body = rb"a\ud83d\ude00b\ud83d"

    assert decode_text(body, "unicode_escape") == "a\U0001f600b\ufffd"


@pytest.mark.parametrize(
    ("charset", "expected"),
    [
        (None, "utf-8"),
        ("", "utf-8"),
        ("utf-8", "utf-8"),
        ("UTF-8", "utf-8"),
        ("iso-8859-1", "iso8859-1"),
        ("latin-1", "iso8859-1"),
        ("bogus", "utf-8"),
        ("invalid\x00null", "utf-8"),
        ("base64", "utf-8"),
        ("rot13", "utf-8"),
    ],
)
def test_text_encoding(charset: str | None, expected: str) -> None:
    assert text_encoding(charset) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b"<html><head><title>No declaration</title>", None),
        (b'<meta charset="Shift_JIS">', "cp932"),
        (b"<META CHARSET=gbk>", "gb18030"),
        (b"<meta charset='euc-kr'/>", "cp949"),
        (
            b'<meta http-equiv="Content-Type" content="text/html; charset=windows-1252">',
            "cp1252",
        ),
        (b'<meta charset="iso-8859-1">', "cp1252"),
        (b'<meta charset="us-ascii">', "cp1252"),
        (b'<!-- <meta charset="windows-1252"> --><meta charset="utf-8">', "utf-8"),
        (b'<!-- <meta charset="windows-1252">', None),
        (b'<meta name="description" content="<!--"><meta charset="gbk">', "gb18030"),
        (
            b'<script>"<meta charset=windows-1252>"</script><meta charset="gbk">',
            "gb18030",
        ),
        (b'<meta name="description" content="Set charset=latin1">', None),
        (b'<meta charset="base64_codec">', "utf-8"),
        (b'<meta charset="bogus">', "utf-8"),
        (
            b'<meta name="viewport" content="width=device-width"><meta charset="koi8-r">',
            "koi8-r",
        ),
        (b'<meta charset="utf-16">', "utf-8"),
        (b'<meta charset="UTF-16LE">', "utf-8"),
        (b" " * 1024 + b'<meta charset="Shift_JIS">', None),
        (b'\xef\xbb\xbf<meta charset="windows-1252">', "utf-8-sig"),
        (b"\xff\xfe<\x00m\x00", "utf-16"),
        (b"\xfe\xff\x00<\x00m", "utf-16"),
        (b'<metadata charset="gbk">', None),
    ],
)
def test_declared_html_charset(body: bytes, expected: str | None) -> None:
    assert declared_html_charset(body) == expected
