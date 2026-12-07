"""Limits and defaults for outbound web server tool HTTP."""

from free_claude_code.core.version import package_version

REQUEST_TIMEOUT_S = 20.0
MAX_SEARCH_RESULTS = 10
MAX_FETCH_CHARS = 24_000
# Hard cap on raw bytes read from HTTP responses before decode / HTML parse (memory bound).
MAX_WEB_FETCH_RESPONSE_BYTES = 2 * 1024 * 1024
# Drain at most this many bytes from redirect responses before following Location.
REDIRECT_RESPONSE_BODY_CAP_BYTES = 65_536
MAX_WEB_FETCH_REDIRECTS = 10
WEB_FETCH_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

WEB_TOOL_HTTP_HEADERS = {
    "User-Agent": f"Mozilla/5.0 compatible; free-claude-code/{package_version()}",
}
