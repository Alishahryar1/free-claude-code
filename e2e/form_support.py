"""Form interactions and browser contracts shared by the admin tests."""

from playwright.sync_api import Locator, Page, Request

from free_claude_code.core.json_types import JsonObject
from tests.wire_payload import decode_object


def request_object(request: Request) -> JsonObject:
    body = request.post_data_buffer
    assert body is not None, "Expected a JSON request body"
    return decode_object(body)


def select_value(control: Locator, value: str) -> None:
    selected = control.select_option(value)
    assert selected == [value]


def assert_autofill_opt_out(page: Page) -> None:
    failures: list[dict[str, str | None]] = page.locator(
        'form, textarea, input:not([type="hidden"]):not([type="checkbox"]):not([type="radio"])'
    ).evaluate_all("""nodes => nodes.flatMap(node => {
      const valid = node.autocomplete === 'off' && node.hasAttribute('data-1p-ignore') &&
        node.hasAttribute('data-bwignore') && node.getAttribute('data-form-type') === 'other';
      return valid ? [] : [{id: node.id, tag: node.tagName, type: node.type}];
    })""")
    assert failures == [], failures
