"""Document navigation assertions shared by the browser tests."""

from playwright.sync_api import Response


def assert_page_loaded(response: Response | None) -> None:
    """Fail at the HTTP request before waiting for controls on an error page."""
    assert response is not None, "Expected a document response"
    assert response.ok, f"{response.url} returned HTTP {response.status}"
