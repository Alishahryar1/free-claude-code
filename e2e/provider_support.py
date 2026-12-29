"""Interactions with provider settings through the rendered Admin UI."""

import json

from playwright.sync_api import Locator, Page, expect

from e2e.navigation import assert_page_loaded


def open_provider(page: Page, provider_id: str) -> Locator:
    page.locator(f'[data-provider="{provider_id}"] [data-provider-settings]').click()
    dialog = page.locator("#providerDialog")
    expect(dialog).to_be_visible()
    return dialog


def close_provider(page: Page) -> None:
    page.locator("#closeProviderDialog").click()
    expect(page.locator("#providerDialog")).not_to_be_visible()


def api_key_input(page: Page, key: str, index: int = 0) -> Locator:
    editor = page.locator(f".api-key-editor:has(#field-{key})")
    inputs = editor.locator(".api-key-row input")
    while inputs.count() <= index:
        editor.get_by_role("button", name="Add key", exact=True).click()
    return inputs.nth(index)


def open_models(page: Page, admin_base_url: str) -> None:
    page.emulate_media(reduced_motion="reduce")
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    page.get_by_role("button", name="Model Config", exact=True).click()


def fallbacks(editor: Locator) -> list[dict[str, str | int]]:
    value = editor.locator("#field-MODEL_FALLBACKS").input_value()
    return json.loads(value) if value != "" else []
