"""Rendered contracts for Admin asset generation consistency."""

import json
from typing import TypedDict
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Error, Page, Request, Route, expect

from e2e.form_support import assert_autofill_opt_out
from e2e.layout import visible_bounds
from e2e.navigation import assert_page_loaded
from e2e.provider_support import api_key_input, open_provider
from free_claude_code.core.version import package_version


class _Measurements(TypedDict):
    top: float
    bottom: float
    bar: float
    endGap: float | None
    headingGap: float


@pytest.mark.parametrize("width", [1280, 900, 390])
def test_admin_page_spacing_matches_visible_action_bar(
    page: Page, admin_base_url: str, width: int
) -> None:
    page.set_viewport_size({"width": width, "height": 720})
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")

    def assert_spacing() -> None:
        page.wait_for_function("""() => !document.querySelector('.action-bar')
          .getAnimations({subtree: true}).some(animation => animation.playState === 'running')""").dispose()
        # Wait for layout/ResizeObserver delivery, then inspect rendered geometry.
        page.evaluate(
            "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
        )
        measurements: _Measurements = page.evaluate("""() => {
          const main = document.querySelector('.main');
          const style = getComputedStyle(main);
          const bar = document.querySelector('.action-bar');
          const last = document.querySelector('.admin-view:not([hidden]) .form-sections > :last-child');
          const view = last?.closest('.admin-views');
          const viewStyle = view ? getComputedStyle(view) : null;
          const viewBottomInset = viewStyle
            ? parseFloat(viewStyle.paddingBottom) + parseFloat(viewStyle.borderBottomWidth)
            : 0;
          const heading = document.querySelector('#pageTitle');
          const range = document.createRange();
          range.selectNodeContents(heading);
          const text = range.getBoundingClientRect();
          const context = document.createElement('canvas').getContext('2d');
          context.font = getComputedStyle(heading).font;
          const metrics = context.measureText(heading.textContent);
          const inkTop = text.top + (text.height - metrics.fontBoundingBoxAscent - metrics.fontBoundingBoxDescent) / 2
            + metrics.fontBoundingBoxAscent - metrics.actualBoundingBoxAscent;
          return {
            top: parseFloat(style.paddingTop),
            bottom: parseFloat(style.paddingBottom),
            bar: bar.getBoundingClientRect().height,
            endGap: last
              ? main.getBoundingClientRect().bottom - last.getBoundingClientRect().bottom - viewBottomInset
              : null,
            headingGap: inkTop - main.getBoundingClientRect().top,
          };
        }""")
        assert measurements["bottom"] - measurements["bar"] == pytest.approx(
            measurements["top"], abs=1
        )
        # Ink can overshoot the font's cap metric; allow pixel rounding as well.
        assert measurements["headingGap"] == pytest.approx(measurements["top"], abs=2)
        if measurements["endGap"] is not None:
            assert measurements["endGap"] - measurements["bar"] == pytest.approx(
                measurements["top"], abs=1
            )

    for title in ("Providers", "Model Config", "Messaging"):
        page.get_by_role("button", name=title, exact=True).click()
        expect(page.locator("#pageTitle")).to_have_text(title)
        assert_spacing()

    original_height = visible_bounds(page.locator(".action-bar"))["height"]
    page.locator("#messageArea").evaluate(
        "node => node.textContent = 'A longer validation message that wraps onto multiple lines. '.repeat(20)"
    )
    assert_spacing()
    assert visible_bounds(page.locator(".action-bar"))["height"] > original_height
    page.set_viewport_size({"width": 700 if width > 900 else 1200, "height": 720})
    assert_spacing()

    page.get_by_role("button", name="Integrations", exact=True).click()
    expect(page.locator(".action-bar")).to_be_hidden()
    assert_spacing()
    page.get_by_role("button", name="Providers", exact=True).click()
    expect(page.locator(".action-bar")).to_be_visible()
    assert_spacing()


def test_settings_text_fields_opt_out_of_autofill(
    page: Page, admin_base_url: str
) -> None:
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    for title in ("Providers", "Model Config", "Messaging", "Integrations"):
        page.get_by_role("button", name=title, exact=True).click()
        assert_autofill_opt_out(page)
    page.get_by_role("button", name="Providers", exact=True).click()
    _ = open_provider(page, "nvidia_nim")
    assert_autofill_opt_out(page)
    key = api_key_input(page, "NVIDIA_NIM_API_KEY")
    expect(key).to_have_value("")
    expect(key).to_have_attribute("type", "password")
    expect(key).to_have_attribute("autocapitalize", "none")
    expect(key).to_have_attribute("spellcheck", "false")
    expect(key).to_have_attribute("autocorrect", "off")
    expect(page.locator('.field input[type="password"]')).to_have_count(1)
    key.fill("manually-entered-api-key")
    expect(key).to_have_value("manually-entered-api-key")
    expect(page.locator("#saveProvider")).to_be_enabled()


def test_appearance_preferences_persist_and_remain_usable_on_mobile(
    page: Page, admin_base_url: str
):
    page.goto(f"{admin_base_url}/admin")
    root = page.locator("html")
    expect(root).to_have_attribute("data-theme", "bluebird")
    expect(root).to_have_attribute("data-density", "comfortable")
    bluebird_background = root.evaluate(
        "node => getComputedStyle(node).getPropertyValue('--bg').trim()"
    )
    assert "ui-monospace" in page.locator("body").evaluate(
        "node => getComputedStyle(node).fontFamily"
    )

    page.locator("#appearancePanel > summary").click()
    page.get_by_label("Theme").select_option("terminal")
    accent = page.get_by_label("Accent color")
    accent.evaluate("""input => {
      input.value = "#ff38a8";
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }""")
    page.get_by_label("Layout density").select_option("compact")

    expect(root).to_have_attribute("data-theme", "terminal")
    expect(root).to_have_attribute("data-density", "compact")
    assert (
        root.evaluate("node => getComputedStyle(node).getPropertyValue('--bg').trim()")
        != bluebird_background
    )
    assert (
        root.evaluate("node => node.style.getPropertyValue('--user-accent').trim()")
        == "#ff38a8"
    )

    page.reload()
    expect(root).to_have_attribute("data-theme", "terminal")
    expect(root).to_have_attribute("data-density", "compact")
    assert (
        root.evaluate("node => node.style.getPropertyValue('--user-accent').trim()")
        == "#ff38a8"
    )

    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#appearancePanel > summary").click()
    expect(page.get_by_label("Theme")).to_be_visible()
    expect(page.get_by_label("Accent color")).to_be_visible()
    page.get_by_role("button", name="Reset appearance").click()
    expect(root).to_have_attribute("data-theme", "bluebird")
    expect(root).to_have_attribute("data-density", "comfortable")
    assert (
        root.evaluate("node => node.style.getPropertyValue('--user-accent').trim()")
        == ""
    )


def test_selected_admin_tab_survives_refresh_and_browser_navigation(
    page: Page, admin_base_url: str
) -> None:
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    for title, path in (
        ("Model Config", "/admin/model_config"),
        ("Messaging", "/admin/messaging"),
        ("Integrations", "/admin/integrations"),
        ("Providers", "/admin"),
    ):
        page.get_by_role("button", name=title, exact=True).click()
        expect(page).to_have_url(f"{admin_base_url}{path}")
        assert_page_loaded(page.reload())
        expect(page.locator("#pageTitle")).to_have_text(title)
        expect(page.get_by_role("button", name=title, exact=True)).to_have_attribute(
            "aria-current", "page"
        )
    _ = page.go_back()
    expect(page.locator("#pageTitle")).to_have_text("Integrations")
    _ = page.go_forward()
    expect(page.locator("#pageTitle")).to_have_text("Providers")


def test_logs_view_filters_entries_and_streams_live_table(
    page: Page, admin_base_url: str
):
    log_entries = [
        {
            "cursor": "1:2:30",
            "timestamp": "2026-12-11 20:00:00",
            "level": "INFO",
            "source": "fcc.startup",
            "message": "server ready",
        },
        {
            "cursor": "1:2:60",
            "timestamp": "2026-12-11 20:01:00",
            "level": "ERROR",
            "source": "fcc.provider",
            "message": "upstream returned 429",
            "error_type": "RateLimitError",
            "error": "quota exhausted",
            "event": "request.completed",
            "provider_id": "nvidia_nim",
            "model": "model-a",
            "outcome": "failure",
            "duration_ms": 1200,
            "fcc_launch_id": "tmux:%4",
            "request_id": "req_error",
        },
    ]
    live_entry = {
        "cursor": "1:2:90",
        "timestamp": "2026-12-11 20:02:00",
        "level": "INFO",
        "source": "fcc.provider",
        "message": "fallback started",
        "event": "provider.attempt.started",
        "provider_id": "nvidia_nim",
        "model": "model-b",
        "fcc_launch_id": "tmux:%4",
        "request_id": "req_live",
    }

    def log_route(route: Route) -> None:
        if "/stream?" in route.request.url:
            data = json.dumps({"entry": live_entry})
            route.fulfill(
                status=200,
                content_type="text/event-stream",
                body=f"id: {live_entry['cursor']}\nevent: log\ndata: {data}\n\n",
            )
            return
        route.fulfill(status=200, json={"entries": log_entries, "cursor": "1:2:60"})

    page.route("**/admin/api/logs**", log_route)
    page.goto(f"{admin_base_url}/admin/logs")

    expect(page.locator("#pageTitle")).to_have_text("Logs")
    page.locator("#logsWindow").select_option("all")
    expect(page.locator("#logsTableBody .log-row")).to_have_count(3)
    expect(page.locator("#logsTableBody")).to_contain_text("fallback started")
    _ = page.locator("#logsView").select_option("failures")
    _ = page.locator("#logsLevel").select_option("ERROR")
    expect(page.locator("#logsTableBody .log-row")).to_have_count(1)
    expect(page.locator("#logCount429")).to_have_text("1")
    _ = page.locator("#logsProvider").select_option("nvidia_nim")
    _ = page.locator("#logsSession").select_option("tmux:%4")
    page.locator("#logsSearch").fill("quota")
    expect(page.locator("#logsTableBody .log-row")).to_have_count(1)
    page.locator(".log-details-toggle").click()
    expect(page.locator(".log-detail-content")).to_contain_text("quota exhausted")
    page.get_by_text("Columns", exact=True).click()
    page.get_by_label("Source", exact=True).check()
    expect(page.locator("#logsTableHead")).to_contain_text("Source")
    page.locator("#logsSearch").fill("not present")
    expect(page.locator("#logsTableBody .log-row")).to_have_count(0)
    expect(page.locator(".logs-empty")).to_have_text("No entries match these filters.")
    page.locator("#autoRefreshLogs").click()
    expect(page.locator("#autoRefreshLogs")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#autoRefreshLogs")).to_have_text("Resume live")
    page.get_by_text("Columns", exact=True).click()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    )
    assert page.locator("#logsEntries").evaluate(
        "node => node.scrollWidth > node.clientWidth"
    )


def test_provider_search_reduces_the_visible_list(page: Page, admin_base_url: str):
    page.goto(f"{admin_base_url}/admin")
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_visible()
    page.locator("#providerSearch").fill("nvidia_nim")
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_visible()
    expect(page.locator('[data-provider="groq"]')).to_be_hidden()
    expect(page.locator("#providerSearchCount")).to_have_text("1 match")


def test_admin_removes_chat_drafts_and_preserves_other_storage(
    page: Page, admin_base_url: str
) -> None:
    _ = page.add_init_script("""(() => {
      for (let index = 0; index < 16; index++) {
        sessionStorage.setItem(`fcc.chat.draft.${index}`, `old draft ${index}`);
      }
      for (let index = 0; index < 16; index++) {
        sessionStorage.setItem(`fcc.code.${index}`, `keep code draft ${index}`);
      }
      sessionStorage.setItem('fcc.chat.draftWithoutDot', 'keep unrelated key');
      sessionStorage.setItem('other-admin-state', 'keep admin state');
    })();""")
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_visible()
    assert page.evaluate("Object.fromEntries(Object.entries(sessionStorage))") == {
        **{f"fcc.code.{index}": f"keep code draft {index}" for index in range(16)},
        "fcc.chat.draftWithoutDot": "keep unrelated key",
        "other-admin-state": "keep admin state",
    }
    expect(page.locator('.nav-link[data-view="providers"]')).to_have_attribute(
        "aria-current", "page"
    )
    expect(page.get_by_role("button", name="Chat Sessions", exact=True)).to_have_count(
        0
    )
    page.get_by_role("button", name="Code sessions", exact=True).click()
    expect(page).to_have_url(f"{admin_base_url}/admin/code")
    expect(page.get_by_role("button", name="Refresh histories")).to_be_enabled()
    expect(page.get_by_role("button", name="New code session")).to_have_count(0)


def test_admin_storage_denial_keeps_admin_usable(
    page: Page, admin_base_url: str
) -> None:
    errors = []
    warnings = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "console",
        lambda message: (
            warnings.append(message.text) if message.type == "warning" else None
        ),
    )
    _ = page.add_init_script("""Object.defineProperty(window, 'sessionStorage', {
      get() { throw new DOMException('Storage is denied', 'SecurityError'); }
    });""")
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_visible()
    page.get_by_role("button", name="Code sessions", exact=True).click()
    expect(page.get_by_role("button", name="Refresh histories")).to_be_enabled()
    expect(page.get_by_role("button", name="New code session")).to_have_count(0)
    assert errors == []
    assert any("Chat draft cleanup deferred" in message for message in warnings)


def test_admin_loads_current_release_assets_before_rendering_dynamic_content(
    page: Page,
    admin_base_url: str,
) -> None:
    requested_paths: list[str] = []
    page_errors: list[str] = []

    def record_request(request: Request) -> None:
        requested_paths.append(urlsplit(request.url).path)

    def record_page_error(error: Error) -> None:
        page_errors.append(str(error))

    page.on("request", record_request)
    page.on("pageerror", record_page_error)
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))

    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_visible()
    expect(page.locator(".brand p")).to_have_text(
        f"Server Control · v{package_version()}"
    )
    logo_link = page.get_by_role("link", name="Open Free Claude Code on GitHub")
    expect(logo_link).to_be_visible()
    expect(logo_link).to_have_attribute(
        "href", "https://github.com/Alishahryar1/free-claude-code"
    )
    expect(logo_link).to_have_attribute("target", "_blank")

    versioned_root = f"/admin/assets/{package_version()}"
    assert f"{versioned_root}/app-icon.svg" in requested_paths
    assert f"{versioned_root}/admin.css" in requested_paths
    assert f"{versioned_root}/appearance.css" in requested_paths
    assert f"{versioned_root}/appearance.js" in requested_paths
    assert f"{versioned_root}/code_sessions.css" in requested_paths
    assert f"{versioned_root}/model_combobox.js" in requested_paths
    assert f"{versioned_root}/form_controls.js" in requested_paths
    assert f"{versioned_root}/code_sessions.js" in requested_paths
    assert f"{versioned_root}/admin.js" in requested_paths
    assert "/admin/assets/admin.css" not in requested_paths
    assert "/admin/assets/code_sessions.css" not in requested_paths
    assert "/admin/assets/model_combobox.js" not in requested_paths
    assert "/admin/assets/code_sessions.js" not in requested_paths
    assert "/admin/assets/admin.js" not in requested_paths
    assert not any("/chat_sessions." in path for path in requested_paths)
    assert page_errors == []
