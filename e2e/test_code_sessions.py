import json
import re
import sys
import uuid
from pathlib import Path
from typing import TypedDict, cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import BrowserContext, Locator, Page, Route, expect

from e2e.code_support import CodeControl
from e2e.form_support import assert_autofill_opt_out, request_object, select_value
from e2e.layout import visible_bounds
from e2e.navigation import assert_page_loaded
from e2e.provider_support import api_key_input, open_provider
from free_claude_code.application.code_sessions.models import (
    HarnessEvent,
    PromptRequest,
    RunStatus,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.runtime.codex_protocol import CodexProtocol
from tests.code_sessions_support import CodexPackets
from tests.wire_payload import (
    array_payload,
    object_payload,
    response_object,
    response_payload,
    string_payload,
)


class _Bounds(TypedDict):
    x: float
    width: float


def test_model_picker_uses_application_order_and_keeps_configured_selection(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.application.model_metadata import ProviderModelInfo
    from free_claude_code.config.settings import Settings
    from free_claude_code.runtime.codex_app_server import CodexHarnessFactory
    from tests.runtime.test_codex_catalog import FakeRequestRuntime

    refs = (
        "deepseek/other",
        "open_router/Apple",
        "open_router/apple",
        "open_router/Zulu",
    )
    code_control.harness.model = refs[-1]
    code_control.harness.configurations = dict.fromkeys(refs, "capabilities")
    runtime = FakeRequestRuntime(
        settings=Settings().model_copy(update={"model": refs[-1]}),
        cached_infos=tuple(ProviderModelInfo(ref) for ref in reversed(refs)),
    )
    factory = CodexHarnessFactory(runtime, binary="codex")
    monkeypatch.setattr(code_control.harness, "catalog", factory.catalog)
    _ = create_session(page, admin_base_url, tmp_path)
    expect(page.locator("#codeProvider")).to_have_value("open_router")
    expect(page.locator("#codeModel")).to_have_value("Zulu")
    expect(page.locator("#codeProvider option")).to_have_text(
        ["deepseek", "open_router"]
    )
    page.locator("#codeComposer").fill("Keep this draft")
    page.locator("#codeModel").fill("")
    expect(page.locator("#codeModel").locator("..").get_by_role("option")).to_have_text(
        ["Apple", "apple", "Zulu"]
    )
    page.locator("#codeModel").press("Escape")
    page.evaluate("window.CodeSessions.refresh()")
    expect(page.locator("#codeModel")).to_have_value("Zulu")
    expect(page.locator("#codeComposer")).to_have_value("Keep this draft")


def test_catalog_growth_preserves_open_search_selection_and_draft(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    code_control.harness.configurations.update({"provider/model-two": "two"})
    _ = create_session(page, admin_base_url, tmp_path)
    expect(page.locator("#codeSend")).to_be_disabled()
    assert page.evaluate("window.CodeSessions.refresh()") is True
    page.locator("#codeComposer").fill("Keep the composer draft")
    model = page.locator("#codeModel")
    model.fill("model")
    model.press("ArrowDown")
    active = model.get_attribute("aria-activedescendant")
    active_value = page.locator(f"#{active}").get_attribute("data-value")
    effort = page.locator("#codeReasoning").input_value()
    code_control.harness.configurations["provider/model-later"] = "later"
    assert page.evaluate("window.CodeSessions.refresh()") is True
    expect(model).to_be_focused()
    expect(model).to_have_value("model")
    expect(
        model.locator("..").get_by_role("option", name="model-later", exact=True)
    ).to_be_visible()
    active = model.get_attribute("aria-activedescendant")
    assert page.locator(f"#{active}").get_attribute("data-value") == active_value
    expect(page.locator("#codeComposer")).to_have_value("Keep the composer draft")
    expect(page.locator("#codeReasoning")).to_have_value(effort)
    model.press("Escape")
    expect(model).to_have_value("model")
    expect(page.locator("#codeSend")).to_be_enabled()


@pytest.mark.parametrize("width", [1440, 900, 390])
def test_five_header_controls_fit_without_hiding_composer(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    width: int,
) -> None:
    page.set_viewport_size({"width": width, "height": 900})
    _ = create_session(page, admin_base_url, tmp_path)
    expect(page.locator("#codeMode")).to_be_enabled()
    for control in (
        "codeProvider",
        "codeModel",
        "codeReasoning",
        "codeHarness",
        "codeMode",
    ):
        expect(page.locator(f"#{control}")).to_be_visible()
        box = visible_bounds(page.locator(f"#{control}"))
        assert box["x"] >= 0 and box["x"] + box["width"] <= width
    controls = visible_bounds(page.locator(".session-controls"))
    composer = visible_bounds(page.locator("#codeComposer"))
    assert composer["y"] >= controls["y"] + controls["height"]
    assert composer["y"] + composer["height"] <= 900
    _ = page.screenshot(path=str(tmp_path / f"code-modes-{width}.png"))


@pytest.mark.parametrize("width", [1440, 390])
def test_context_usage_is_live_persistent_and_uses_only_raw_provider_capacity(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    width: int,
) -> None:
    code_control.harness.context_windows["provider/model"] = 100_000
    code_control.harness.configurations["provider/unknown"] = "unknown"
    page.set_viewport_size({"width": width, "height": 900})
    _ = create_session(page, admin_base_url, tmp_path)
    usage = page.locator("#codeContextUsage")
    expect(usage).to_be_hidden()

    send(page, "Measure the active context")
    connection = code_control.connection()
    code_control.run(connection.context_usage("turn-1", 90_000))
    expect(usage).to_have_text("90K / 100K (90%)")
    code_control.run(connection.context_usage("turn-1", 12_438))
    expect(usage).to_have_text("12.4K / 100K (12%)")
    expect(usage).to_have_attribute(
        "title", "Context used: 12,438 of 100,000 tokens (12%)"
    )
    expect(usage).to_have_accessible_name(
        "Context used: 12,438 of 100,000 tokens (12%)"
    )
    usage_box = visible_bounds(usage)
    stop_box = visible_bounds(page.locator("#codeStop"))
    assert usage_box["x"] + usage_box["width"] <= stop_box["x"]
    assert stop_box["x"] + stop_box["width"] <= width

    assert_page_loaded(page.reload())
    expect(usage).to_have_text("12.4K / 100K (12%)")
    code_control.run(connection.context_usage("turn-1", 104_000))
    expect(usage).to_have_text("104K / 100K (104%)")
    code_control.run(connection.finish("turn-1"))

    page.locator("#codeModel").fill("unknown")
    page.get_by_role("option", name="unknown", exact=True).click()
    expect(usage).to_have_text("104K")
    expect(usage).to_have_accessible_name("Context used: 104,000 tokens")
    send(page, "Use the model without capacity metadata")
    code_control.run(code_control.harness.wait_inputs(2))
    code_control.run(connection.context_usage("turn-2", 12_438))
    expect(usage).to_have_text("12.4K")
    expect(usage).to_have_attribute("title", "Context used: 12,438 tokens")
    expect(usage).to_have_accessible_name("Context used: 12,438 tokens")
    code_control.run(connection.finish("turn-2"))


def test_delayed_settings_response_cannot_replace_newer_context_usage(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    code_control.harness.context_windows["provider/model"] = 100_000
    _ = create_session(page, admin_base_url, tmp_path)
    send(page, "Start")
    connection = code_control.connection()
    code_control.run(connection.context_usage("turn-1", 10_000))
    code_control.run(connection.finish("turn-1"))
    usage = page.locator("#codeContextUsage")
    expect(usage).to_have_text("10K / 100K (10%)")

    page.evaluate(
        """
        () => {
          const originalFetch = window.fetch;
          window.fetch = async (...args) => {
            const response = await originalFetch(...args);
            const options = args[1] || {};
            if (options.method === "PATCH" && String(args[0]).includes("/sessions/")) {
              await new Promise((resolve) => { window.releaseCodeSettings = resolve; });
            }
            return response;
          };
        }
        """
    )
    title = page.get_by_role("textbox", name="Code title", exact=True)
    title.fill("Renamed while usage changes")
    title.press("Tab")
    page.wait_for_function(
        "() => typeof window.releaseCodeSettings === 'function'"
    ).dispose()

    code_control.run(connection.context_usage("turn-1", 20_000))
    expect(usage).to_have_text("20K / 100K (20%)")
    page.evaluate("window.releaseCodeSettings()")
    expect(title).to_be_enabled()
    expect(usage).to_have_text("20K / 100K (20%)")


def test_header_provider_draft_and_mode_sync(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    code_control.harness.configurations.update(
        {"other/vendor/model": "other", "other/second": "second"}
    )
    url = create_session(page, admin_base_url, tmp_path)
    expect(
        page.locator(
            ".session-controls .session-control > span, .session-controls .session-control > label"
        )
    ).to_have_text(["Provider", "Model", "Effort", "Harness", "Mode"])
    expect(page.locator("#codeHarness")).to_have_value("codex")
    expect(page.locator("#codeMode")).to_have_value("config")
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        page.locator("#codeComposer").fill("Keep this draft")
        select_value(page.locator("#codeProvider"), "other")
        expect(page.locator("#codeModel")).to_have_value("")
        expect(page.locator("#codeSend")).to_be_disabled()
        expect(second.locator("#codeProvider")).to_have_value("provider")
        page.locator("#codeModel").fill("vendor/model")
        page.get_by_role("option", name="vendor/model", exact=True).click()
        expect(second.locator("#codeProvider")).to_have_value("other")
        expect(second.locator("#codeModel")).to_have_value("vendor/model")
        select_value(page.locator("#codeMode"), "auto_review")
        expect(second.locator("#codeMode")).to_have_value("auto_review")
        assert_page_loaded(page.reload())
        expect(page.locator("#codeMode")).to_have_value("auto_review")
        expect(page.locator("#codeComposer")).to_have_value("Keep this draft")
        send(page, "Use the selected mode")
        connection = code_control.connection()
        assert connection.modes == ["auto_review"]
        assert connection.inputs[0][2] == "other/vendor/model"
        for control in ("codeProvider", "codeModel", "codeReasoning", "codeMode"):
            expect(page.locator(f"#{control}")).to_be_disabled()
            expect(second.locator(f"#{control}")).to_be_disabled()
    finally:
        second.close()


@pytest.mark.parametrize("reset", ["refresh", "conflict"])
def test_unfinished_provider_selection_is_discarded_without_losing_message(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    reset: str,
) -> None:
    code_control.harness.configurations["other/model"] = "other"
    url = create_session(page, admin_base_url, tmp_path)
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        page.locator("#codeComposer").fill("Keep me")
        select_value(page.locator("#codeProvider"), "other")
        expect(page.locator("#codeSend")).to_be_disabled()
        if reset == "refresh":
            assert_page_loaded(page.reload())
        else:
            select_value(second.locator("#codeMode"), "ask")
        expect(page.locator("#codeProvider")).to_have_value("provider")
        expect(page.locator("#codeModel")).to_have_value("model")
        expect(page.locator("#codeSend")).to_be_enabled()
        expect(page.locator("#codeComposer")).to_have_value("Keep me")
    finally:
        second.close()


def test_provider_change_in_another_tab_closes_old_model_options(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    code_control.harness.configurations["other/model"] = "other"
    url = create_session(page, admin_base_url, tmp_path)
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        page.locator("#codeModel").fill("mod")
        expect(page.get_by_role("option", name="model", exact=True)).to_be_visible()
        select_value(second.locator("#codeProvider"), "other")
        second.locator("#codeModel").fill("model")
        second.get_by_role("option", name="model", exact=True).click()
        expect(page.locator("#codeProvider")).to_have_value("other")
        expect(page.get_by_role("listbox")).to_be_hidden()
        expect(page.locator("#codeModel")).to_have_value("model")
    finally:
        second.close()


def test_failed_mode_patch_restores_saved_controls_and_keeps_draft(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    path = f"**/admin/api/code/sessions/{url.rsplit('/', 1)[1]}"
    _ = page.route(
        path,
        lambda route: (
            route.fulfill(status=409, json={"detail": "Settings changed"})
            if route.request.method == "PATCH"
            else route.continue_()
        ),
    )
    page.locator("#codeComposer").fill("Keep this message")
    select_value(page.locator("#codeMode"), "full_access")
    expect(page.locator("#codeNotice")).to_contain_text("Settings changed")
    expect(page.locator("#codeMode")).to_have_value("config")
    expect(page.locator("#codeMode")).to_be_enabled()
    expect(page.locator("#codeComposer")).to_have_value("Keep this message")


def test_review_updates_inline_and_unfinished_review_settles_after_restart_view(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Review a command")
    connection = code_control.connection()
    protocol = CodexProtocol(connection.generation)
    payload: JsonObject = {
        "threadId": connection.thread_id,
        "turnId": "turn-1",
        "reviewId": "one",
        "targetItemId": "tool",
        "action": {
            "type": "command",
            "command": "echo harmless",
            "cwd": str(tmp_path),
            "source": "shell",
        },
        "review": {"status": "inProgress"},
    }

    async def notify(method: str, body: JsonObject) -> None:
        event = protocol.notification(method, body)
        assert event is not None
        await connection.sink(event)

    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        code_control.run(notify("item/autoApprovalReview/started", payload))
        review = page.locator('[data-kind="auto_review"]')
        expect(review.locator("summary")).to_have_text("Auto-review: Reviewing")
        review.locator("summary").click()
        code_control.run(
            notify(
                "item/autoApprovalReview/completed",
                {
                    **payload,
                    "review": {
                        "status": "approved",
                        "rationale": "Harmless local action",
                    },
                },
            )
        )
        expect(review.locator("summary")).to_have_text("Auto-review: Approved")
        expect(review.locator("details")).to_have_attribute("open", "")
        expect(review).to_contain_text("Harmless local action")
        expect(second.locator('[data-kind="auto_review"] summary')).to_have_text(
            "Auto-review: Approved"
        )
        code_control.run(
            notify("item/autoApprovalReview/started", {**payload, "reviewId": "two"})
        )
        code_control.run(connection.finish("turn-1", "interrupted"))
        expect(page.locator('[data-kind="auto_review"] summary')).to_have_text(
            ["Auto-review: Approved", "Auto-review: Result unavailable"]
        )
        assert_page_loaded(page.reload())
        expect(page.locator('[data-kind="auto_review"] summary')).to_have_text(
            ["Auto-review: Approved", "Auto-review: Result unavailable"]
        )
    finally:
        second.close()


def test_child_review_outlives_parent_and_updates_in_place_in_both_tabs(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Delegate work")
    connection = code_control.connection()
    packets = CodexPackets(connection)
    code_control.run(packets.spawn())
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        code_control.run(packets.review())
        review = page.locator('[data-kind="subagent_auto_review"]')
        expect(review.locator("summary")).to_have_text(
            "Sub-agent Auto-review: Reviewing"
        )
        identity = review.get_attribute("data-id")
        review.locator("summary").click()
        code_control.run(connection.finish("turn-1"))
        assert_page_loaded(second.reload())
        expect(
            second.locator('[data-kind="subagent_auto_review"] summary')
        ).to_have_text("Sub-agent Auto-review: Reviewing")
        page.locator("#codeComposer").fill("Continue while reviewing")
        expect(page.locator("#codeSend")).to_be_enabled()
        page.locator("#codeSend").click()
        code_control.run(code_control.harness.wait_inputs(2))
        code_control.run(packets.review(status="approved"))
        expect(review.locator("summary")).to_have_text(
            "Sub-agent Auto-review: Approved"
        )
        expect(review).to_have_attribute("data-id", identity)
        expect(review.locator("details")).to_have_attribute("open", "")
        expect(
            second.locator('[data-kind="subagent_auto_review"] summary')
        ).to_have_text("Sub-agent Auto-review: Approved")
        messages = page.locator(".code-item")
        expect(messages).to_have_count(3)
        expect(messages.nth(1)).to_have_attribute("data-id", identity)
        expect(messages.nth(2)).to_contain_text("Continue while reviewing")
        code_control.run(connection.finish("turn-2"))
        code_control.run(packets.review(review_id="pending"))
        code_control.run(packets.warning())
        expect(page.locator('[data-kind="notice"]')).to_contain_text(
            "Sub-agent: Native warning"
        )
        code_control.run(connection.close())
        expected = [
            "Sub-agent Auto-review: Approved",
            "Sub-agent Auto-review: Result unavailable",
        ]
        expect(page.locator('[data-kind="subagent_auto_review"] summary')).to_have_text(
            expected
        )
        expect(
            second.locator('[data-kind="subagent_auto_review"] summary')
        ).to_have_text(expected)
        assert_page_loaded(page.reload())
        expect(page.locator('[data-kind="subagent_auto_review"] summary')).to_have_text(
            expected
        )
    finally:
        second.close()


@pytest.mark.parametrize(
    ("delivery", "status", "title"),
    [
        ("live", "approved", "Approved"),
        ("reconnect", "denied", "Denied"),
        ("stale_snapshot", "approved", "Approved"),
    ],
)
def test_pending_child_review_outside_page_survives_refresh_in_both_tabs(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    delivery: str,
    status: str,
    title: str,
) -> None:
    control_feed(page)
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Delegate")
    connection = code_control.connection()
    packets = CodexPackets(connection)
    code_control.run(packets.spawn())
    code_control.run(packets.review())
    review = page.locator('[data-kind="subagent_auto_review"]')
    expect(review).to_have_count(1)
    identity = review.get_attribute("data-id")
    code_control.run(connection.finish("turn-1"))
    send(page, "Continue")
    code_control.run(code_control.harness.wait_inputs(2))

    for index in range(55):
        code_control.run(
            connection.text("turn-2", str(index), f"Output {index}", complete=True)
        )
    code_control.run(connection.finish("turn-2"))
    assert_page_loaded(page.reload())
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        for tab in (page, second):
            expect(
                tab.locator('[data-kind="subagent_auto_review"] summary')
            ).to_have_text("Sub-agent Auto-review: Reviewing")
            expect(tab.locator(".code-item").first).to_have_attribute(
                "data-id", identity
            )
        review.locator("summary").click()
        page.locator("#codeComposer").fill("Keep draft")
        if delivery == "reconnect":
            page.evaluate("window.dropCodeEvents = ['item.updated']")
        elif delivery == "stale_snapshot":
            endpoint = url.replace(admin_base_url, "").replace(
                "/admin/code/", "/admin/api/code/sessions/"
            )
            hold_code_reads(page, endpoint)
            page.evaluate("void window.codeFeed.onerror(new Event('error'))")
            page.wait_for_function(
                "path => window.codeReadHolds.some(held => held.path === path)",
                arg=endpoint,
            ).dispose()
        code_control.run(packets.review(status=status))
        if delivery == "reconnect":
            page.evaluate(
                "window.dropCodeEvents = []; void window.codeFeed.onerror(new Event('error'))"
            )
        elif delivery == "stale_snapshot":
            expect(review.locator("summary")).to_have_text(
                f"Sub-agent Auto-review: {title}"
            )
            page.evaluate("window.releaseCodeReads()")
        expect(page.locator("#codeSend")).to_be_enabled()
        for tab in (page, second):
            expect(
                tab.locator('[data-kind="subagent_auto_review"] summary')
            ).to_have_text(f"Sub-agent Auto-review: {title}")
            expect(tab.locator(".code-item").first).to_have_attribute(
                "data-id", identity
            )
            expect(tab.locator('[data-kind="subagent_auto_review"]')).to_have_count(1)
        expect(review.locator("details")).to_have_attribute("open", "")
        expect(page.locator("#codeComposer")).to_have_value("Keep draft")
        page.get_by_role("button", name="Load older messages", exact=True).click()
        expect(page.locator(".code-item")).to_have_count(58)
        expect(page.locator('[data-kind="subagent_auto_review"]')).to_have_count(1)
    finally:
        second.close()


def test_reobserved_child_review_outside_page_appears_without_refresh(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Delegate")
    first = code_control.connection()
    packets = CodexPackets(first)
    code_control.run(packets.spawn())
    code_control.run(packets.review())
    review = page.locator('[data-kind="subagent_auto_review"]')
    expect(review).to_have_count(1)
    identity = review.get_attribute("data-id")
    code_control.run(first.finish("turn-1"))
    code_control.run(first.close())
    send(page, "Continue")
    code_control.run(code_control.harness.wait_inputs(2))
    replacement = code_control.harness.connections[-1]

    for index in range(55):
        code_control.run(
            replacement.text("turn-2", str(index), f"Output {index}", complete=True)
        )
    code_control.run(replacement.finish("turn-2"))
    assert_page_loaded(page.reload())
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        for tab in (page, second):
            expect(tab.locator("#codeOlder")).to_be_visible()
            expect(tab.locator('[data-kind="subagent_auto_review"]')).to_have_count(0)
        packets = CodexPackets(replacement)
        code_control.run(packets.spawn())
        code_control.run(packets.review())
        for tab in (page, second):
            expect(
                tab.locator('[data-kind="subagent_auto_review"] summary')
            ).to_have_text("Sub-agent Auto-review: Reviewing")
            expect(tab.locator(".code-item").first).to_have_attribute(
                "data-id", identity
            )
        code_control.run(packets.review(status="approved"))
        for tab in (page, second):
            expect(
                tab.locator('[data-kind="subagent_auto_review"] summary')
            ).to_have_text("Sub-agent Auto-review: Approved")
            expect(tab.locator('[data-kind="subagent_auto_review"]')).to_have_count(1)
    finally:
        second.close()


@pytest.mark.parametrize("change", ["start", "close"])
def test_child_review_liveness_ignores_an_older_detail_snapshot(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    change: str,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Delegate")
    connection = code_control.connection()
    packets = CodexPackets(connection)
    code_control.run(packets.spawn())
    code_control.run(connection.finish("turn-1"))
    if change == "close":
        code_control.run(packets.review())
    path = f"{admin_base_url}/admin/api/code/sessions/{url.rsplit('/', 1)[1]}"
    previous = response_payload(page.request.get(path))
    code_control.run(packets.review() if change == "start" else connection.close())
    title = "Sub-agent Auto-review: " + (
        "Reviewing" if change == "start" else "Result unavailable"
    )
    summary = page.locator('[data-kind="subagent_auto_review"] summary')
    expect(summary).to_have_text(title)
    _ = page.route(path, lambda route: route.fulfill(json=previous))
    page.evaluate("window.CodeSessions.refresh()")
    expect(summary).to_have_text(title)


def create_session(page: Page, base_url: str, directory: Path) -> str:
    assert_page_loaded(page.goto(f"{base_url}/admin/code"))
    page.get_by_role("button", name="New code session", exact=True).click()
    page.get_by_role("textbox", name="Folder", exact=True).fill(str(directory))
    expect(page.get_by_role("combobox", name="Harness", exact=True)).to_have_value(
        "codex"
    )
    page.get_by_role("button", name="Create session", exact=True).click()
    expect(page).to_have_url(re.compile(r"/admin/code/[0-9a-f-]+$"))
    expect(page.get_by_role("textbox", name="Message", exact=True)).to_be_enabled()
    return page.url


def send(page: Page, text: str) -> None:
    page.get_by_role("textbox", name="Message", exact=True).fill(text)
    page.get_by_role("button", name="Send", exact=True).click()
    expect(page.get_by_role("button", name="Stop", exact=True)).to_be_visible()


def open_creation(page: Page, base_url: str) -> Locator:
    assert_page_loaded(page.goto(f"{base_url}/admin/code"))
    page.get_by_role("button", name="New code session", exact=True).click()
    return page.get_by_role("dialog", name="New code session", exact=True)


def test_settings_apply_preserves_open_creation_and_picker(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    pending = []

    def capture_apply(route: Route) -> None:
        pending.append(route)
        page.evaluate("window.applyRequestIntercepted = true")

    _ = page.route("**/admin/api/config/apply", capture_apply)
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    page.locator("#field-PORT").fill("8081")
    page.get_by_role("button", name="Apply", exact=True).click()
    expect(page.locator("#messageArea")).to_have_text("Applying…")
    page.wait_for_function("window.applyRequestIntercepted === true").dispose()
    assert len(pending) == 1
    page.get_by_role("button", name="Code sessions", exact=True).click()
    page.get_by_role("button", name="New code session", exact=True).click()
    form = page.get_by_role("dialog", name="New code session", exact=True)
    form.get_by_role("button", name="Browse…", exact=True).click()
    call = code_control.run(code_control.folder_picker.calls.get())

    pending.pop().fulfill(json={"applied": True, "credential_checks": []})
    expect(page.locator("#messageArea")).to_have_text("Applied")
    expect(form).to_be_visible()
    code_control.run(code_control.folder_picker.finish(call, str(tmp_path)))
    expect(form.get_by_role("textbox", name="Folder", exact=True)).to_have_value(
        str(tmp_path)
    )
    form.get_by_role("button", name="Create session", exact=True).click()
    expect(page).to_have_url(re.compile(r"/admin/code/[0-9a-f-]+$"))
    sessions = response_object(
        page.request.get(f"{admin_base_url}/admin/api/code/sessions")
    )["sessions"]
    assert [object_payload(session)["cwd"] for session in array_payload(sessions)] == [
        str(tmp_path.resolve())
    ]


@pytest.mark.parametrize(
    ("suffix", "display"), [("\nA", "␊A"), ("\rA", "␍A"), ("\r\nA", "␍␊A")]
)
def test_picker_preserves_line_breaks_in_hint_and_submission(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    suffix: str,
    display: str,
) -> None:
    selected = str(tmp_path / f"project{suffix}")
    form = open_creation(page, admin_base_url)
    folder = form.get_by_role("textbox", name="Folder", exact=True)
    browse = form.get_by_role("button", name="Browse…", exact=True)
    browse.click()
    call = code_control.run(code_control.folder_picker.calls.get())
    code_control.run(code_control.folder_picker.finish(call, selected))
    expect(browse).to_be_enabled()
    # Returning to Browse must use the real path, even after a native Cancel.
    browse.click()
    call = code_control.run(code_control.folder_picker.calls.get())
    assert call[0] == selected
    code_control.run(code_control.folder_picker.finish(call, None))
    with page.expect_response("**/admin/api/code/sessions") as submission:
        form.get_by_role("button", name="Create session", exact=True).click()
    submitted = request_object(submission.value.request)
    assert submitted["cwd"] == selected
    # The directory deliberately does not exist; the form stays available.
    expect(folder).to_have_value(str(tmp_path / f"project{display}"))
    expect(folder).not_to_be_editable()


@pytest.mark.parametrize("replacement", ["manual", "browse"])
def test_replacing_line_break_selection_uses_the_new_path(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    replacement: str,
) -> None:
    form = open_creation(page, admin_base_url)
    folder = form.get_by_role("textbox", name="Folder", exact=True)
    browse = form.get_by_role("button", name="Browse…", exact=True)
    browse.click()
    call = code_control.run(code_control.folder_picker.calls.get())
    code_control.run(
        code_control.folder_picker.finish(call, str(tmp_path / "project\nA"))
    )
    expect(browse).to_be_enabled()
    expect(folder).not_to_be_editable()
    if replacement == "manual":
        form.get_by_role("button", name="Enter path manually", exact=True).click()
        expect(folder).to_have_value("")
    else:
        browse.click()
        call = code_control.run(code_control.folder_picker.calls.get())
        code_control.run(code_control.folder_picker.finish(call, str(tmp_path)))
        expect(folder).to_have_value(str(tmp_path))
    expect(folder).to_be_editable()
    expect(
        form.get_by_role("button", name="Enter path manually", exact=True)
    ).to_be_hidden()
    replacement_folder = tmp_path / "manual replacement"
    replacement_folder.mkdir()
    folder.fill(str(replacement_folder))
    form.get_by_role("button", name="Create session", exact=True).click()
    expect(page).to_have_url(re.compile(r"/admin/code/[0-9a-f-]+$"))
    sessions = response_object(
        page.request.get(f"{admin_base_url}/admin/api/code/sessions")
    )["sessions"]
    assert [object_payload(session)["cwd"] for session in array_payload(sessions)] == [
        str(replacement_folder.resolve())
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows forbids CR/LF in names")
def test_picker_creates_in_selected_folder_not_its_line_break_free_neighbor(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    selected = tmp_path / "project\r\nA"
    selected.mkdir()
    (tmp_path / "projectA").mkdir()
    form = open_creation(page, admin_base_url)
    form.get_by_role("button", name="Browse…", exact=True).click()
    call = code_control.run(code_control.folder_picker.calls.get())
    code_control.run(code_control.folder_picker.finish(call, str(selected)))
    form.get_by_role("button", name="Create session", exact=True).click()
    expect(page).to_have_url(re.compile(r"/admin/code/[0-9a-f-]+$"))
    sessions = response_object(
        page.request.get(f"{admin_base_url}/admin/api/code/sessions")
    )["sessions"]
    assert [object_payload(session)["cwd"] for session in array_payload(sessions)] == [
        str(selected.resolve())
    ]


def test_browse_fills_only_its_tab_and_waits_for_create(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    second = context.new_page()
    try:
        other = open_creation(second, admin_base_url)
        other.get_by_role("textbox", name="Folder", exact=True).fill("other tab")
        form = open_creation(page, admin_base_url)
        folder = form.get_by_role("textbox", name="Folder", exact=True)
        folder.fill(str(tmp_path))
        form.get_by_role("button", name="Browse…", exact=True).click()
        call = code_control.run(code_control.folder_picker.calls.get())
        assert call[0] == str(tmp_path)
        expect(folder).to_be_disabled()
        expect(
            form.get_by_role("button", name="Create session", exact=True)
        ).to_be_disabled()
        expect(form.get_by_role("status")).to_be_hidden()
        other.get_by_role("button", name="Browse…", exact=True).click()
        expect(
            other.get_by_text("A folder picker is already open", exact=True)
        ).to_be_visible()
        selected = tmp_path / "project café with spaces"
        selected.mkdir()
        code_control.run(code_control.folder_picker.finish(call, str(selected)))
        expect(folder).to_have_value(str(selected))
        expect(folder).to_be_enabled()
        expect(other.get_by_role("textbox", name="Folder", exact=True)).to_have_value(
            "other tab"
        )
        expect(page).to_have_url(f"{admin_base_url}/admin/code")
        assert (
            response_object(
                page.request.get(f"{admin_base_url}/admin/api/code/sessions")
            )["sessions"]
            == []
        )
        other.get_by_role("button", name="Cancel", exact=True).click()
        form.get_by_role("button", name="Create session", exact=True).click()
        expect(page).to_have_url(re.compile(r"/admin/code/[0-9a-f-]+$"))
        expect(
            second.get_by_role("button", name=re.compile("project café"))
        ).to_be_visible()
        sessions = response_object(
            page.request.get(f"{admin_base_url}/admin/api/code/sessions")
        )["sessions"]
        assert [
            object_payload(session)["cwd"] for session in array_payload(sessions)
        ] == [str(selected.resolve())]
    finally:
        second.close()


@pytest.mark.parametrize("failure", [False, True])
def test_picker_cancel_or_error_preserves_manual_entry(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    failure: bool,
) -> None:
    form = open_creation(page, admin_base_url)
    folder = form.get_by_role("textbox", name="Folder", exact=True)
    folder.fill(str(tmp_path))
    form.get_by_role("button", name="Browse…", exact=True).click()
    call = code_control.run(code_control.folder_picker.calls.get())
    if failure:
        code_control.run(code_control.folder_picker.fail(call))
        expect(
            form.get_by_text(
                "Could not open the folder picker. Enter the path manually.", exact=True
            )
        ).to_be_visible()
    else:
        code_control.run(code_control.folder_picker.finish(call, None))
    expect(folder).to_have_value(str(tmp_path))
    expect(folder).to_be_enabled()
    form.get_by_role("button", name="Create session", exact=True).click()
    expect(page).to_have_url(re.compile(r"/admin/code/[0-9a-f-]+$"))


@pytest.mark.parametrize("leave", ["cancel", "escape", "refresh", "navigate", "view"])
def test_dismissing_creation_closes_native_picker(
    page: Page, admin_base_url: str, code_control: CodeControl, leave: str
) -> None:
    form = open_creation(page, admin_base_url)
    form.get_by_role("button", name="Browse…", exact=True).click()
    call = code_control.run(code_control.folder_picker.calls.get())
    if leave == "cancel":
        form.get_by_role("button", name="Cancel", exact=True).click()
    elif leave == "escape":
        page.keyboard.press("Escape")
    elif leave == "refresh":
        assert_page_loaded(page.reload())
    elif leave == "view":
        page.evaluate(
            "history.pushState({}, '', '/admin'); window.dispatchEvent(new PopStateEvent('popstate'))"
        )
    else:
        # Browser history works even with the modal's background made inert.
        _ = page.go_back()
    _ = code_control.run(call[2].wait())
    expect(form).to_have_count(0)


def test_closed_form_ignores_a_late_picker_response(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    form = open_creation(page, admin_base_url)
    page.evaluate("""() => {
      const original = window.fetch;
      window.fetch = async (...args) => {
        const response = await original(...args);
        if (String(args[0]).endsWith('/folder-picker')) {
          window.pickerCaptured = true;
          await new Promise(resolve => { window.releasePicker = resolve; });
        }
        return response;
      };
    }""")
    form.get_by_role("button", name="Browse…", exact=True).click()
    call = code_control.run(code_control.folder_picker.calls.get())
    code_control.run(code_control.folder_picker.finish(call, str(tmp_path)))
    page.wait_for_function("window.pickerCaptured === true").dispose()
    form.get_by_role("button", name="Cancel", exact=True).click()
    page.get_by_role("button", name="New code session", exact=True).click()
    folder = page.get_by_role("textbox", name="Folder", exact=True)
    folder.fill("new form")
    page.evaluate("window.releasePicker()")
    expect(folder).to_have_value("new form")


def test_existing_session_keeps_streaming_while_folder_picker_is_open(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Keep running")
    connection = code_control.connection()
    observer = context.new_page()
    try:
        assert_page_loaded(observer.goto(url))
        form = open_creation(page, admin_base_url)
        form.get_by_role("button", name="Browse…", exact=True).click()
        call = code_control.run(code_control.folder_picker.calls.get())
        code_control.run(
            connection.text(
                "turn-1", "reply", "Update during folder selection", complete=True
            )
        )
        expect(
            observer.get_by_text("Update during folder selection", exact=True)
        ).to_be_visible()
        code_control.run(connection.finish("turn-1"))
        expect(form).to_be_visible()
        expect(form.get_by_role("textbox", name="Folder", exact=True)).to_be_disabled()
        code_control.run(code_control.folder_picker.finish(call, None))
        expect(form.get_by_role("textbox", name="Folder", exact=True)).to_be_enabled()
    finally:
        observer.close()


def pause_clock(page: Page) -> None:
    # Freeze wall time first so pausing cannot target the past on a busy runner.
    page.clock.set_fixed_time(1000)
    page.clock.pause_at(1000)
    # Let Date.now advance with run_for once the clock is paused.
    page.clock.set_system_time(1000)


@pytest.mark.parametrize("terminal", ["completed", "failed", "interrupted"])
def test_thinking_fills_quiet_gaps_without_changing_transcript(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    terminal: RunStatus,
) -> None:
    _ = create_session(page, admin_base_url, tmp_path)
    pause_clock(page)
    send(page, "Inspect this project")
    connection = code_control.connection()
    expect(page.locator("#codeStop")).to_be_visible()
    activity = page.locator("#codeActivity")
    expect(activity).to_have_count(1)
    expect(page.locator("#codeComposerStatus")).to_have_count(0)
    page.clock.run_for(499)
    expect(activity).to_be_hidden()
    page.clock.run_for(1)
    expect(activity).to_have_text("Thinking…")
    expect(activity).to_be_visible()
    for chunk in ("A", "AB", "ABC"):
        code_control.run(connection.text("turn-1", "text", chunk))
        expect(page.locator('.code-item[data-kind="text"] .code-prose')).to_have_text(
            chunk
        )
        page.clock.run_for(400)
        expect(activity).to_be_hidden()
    for kind in ("text", "reasoning", "tool"):
        for complete, text in ((False, "Streaming"), (True, "Finished")):
            code_control.run(
                connection.text("turn-1", kind, text, complete=complete, kind=kind)
            )
            item = page.locator(f'.code-item[data-kind="{kind}"]')
            expect(item.locator(".code-prose")).to_have_text(text)
            expect(activity).to_be_hidden()
            page.clock.run_for(499)
            expect(activity).to_be_hidden()
            page.clock.run_for(1)
            expect(activity).to_be_visible()
    # A duplicate update and an unrelated composer render are not streaming.
    code_control.run(
        connection.text("turn-1", "tool", "Finished", complete=True, kind="tool")
    )
    page.locator("#codeComposer").fill("Next question")
    expect(activity).to_be_visible()
    assert page.locator(".code-items #codeActivity").count() == 0
    assert (
        activity.evaluate("node => node.previousElementSibling.className")
        == "code-items"
    )
    code_control.run(connection.finish("turn-1", status=terminal))
    expect(page.locator("#codeSend")).to_be_visible()
    expect(activity).to_be_hidden()
    page.clock.run_for(1000)
    expect(activity).to_be_hidden()
    expect(page.locator(".code-item")).to_have_count(4)


@pytest.mark.parametrize("quiet_elapsed", [200, 500])
@pytest.mark.parametrize("recovered_item", ["reply", "new-reply"])
def test_recovered_output_restarts_thinking_quiet_interval(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    quiet_elapsed: int,
    recovered_item: str,
) -> None:
    control_feed(page)
    _ = create_session(page, admin_base_url, tmp_path)
    pause_clock(page)
    send(page, "Inspect")
    connection = code_control.connection()
    code_control.run(
        connection.text("turn-1", "reply", "Before disconnect", complete=True)
    )
    expect(page.get_by_text("Before disconnect", exact=True)).to_be_visible()
    page.clock.run_for(quiet_elapsed)
    activity = page.locator("#codeActivity")
    if quiet_elapsed == 500:
        expect(activity).to_be_visible()
    else:
        expect(activity).to_be_hidden()

    page.evaluate("window.dropCodeEvents = ['item.updated']")
    code_control.run(
        connection.text("turn-1", recovered_item, "Recovered output", complete=True)
    )
    expect(page.get_by_text("Recovered output", exact=True)).to_have_count(0)
    page.evaluate("window.replayCodeReady()")
    expect(page.get_by_text("Recovered output", exact=True)).to_be_visible()
    expect(activity).to_be_hidden()
    page.clock.run_for(499)
    expect(activity).to_be_hidden()
    page.clock.run_for(1)
    expect(activity).to_be_visible()


def test_thinking_respects_prompts_refresh_navigation_and_stop(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    control_feed(page)
    url = create_session(page, admin_base_url, tmp_path)
    pause_clock(page)
    send(page, "Inspect")
    connection = code_control.connection()
    code_control.run(connection.prompt(0))
    expect(page.get_by_role("button", name="Allow", exact=True)).to_be_visible()
    page.clock.run_for(1000)
    expect(page.locator("#codeActivity")).to_be_hidden()
    page.get_by_role("button", name="Allow", exact=True).click()
    expect(page.locator(".code-prompt-state")).to_have_text("Resolved")
    page.clock.run_for(499)
    expect(page.locator("#codeActivity")).to_be_hidden()
    page.clock.run_for(1)
    expect(page.locator("#codeActivity")).to_be_visible()
    code_control.run(
        connection.sink(
            HarnessEvent(
                connection.generation,
                connection.thread_id,
                "error",
                turn_id="turn-1",
                message="Upstream paused",
                will_retry=True,
            )
        )
    )
    notice = page.locator('.code-item[data-kind="notice"] .code-prose')
    expect(notice).to_have_text("Retrying… Upstream paused")
    expect(page.locator("#codeActivity")).to_be_hidden()
    assert_page_loaded(page.reload())
    expect(notice).to_have_text("Retrying… Upstream paused")
    expect(page.locator(".code-prompt-state")).to_have_text("Resolved")
    page.clock.run_for(500)
    expect(page.locator("#codeActivity")).to_be_visible()
    # Replaying the connection snapshot does not count as fresh output.
    page.evaluate("window.replayCodeReady()")
    expect(page.locator("#codeStop")).to_be_enabled()
    expect(page.locator("#codeActivity")).to_be_visible()
    page.get_by_role("button", name="Providers", exact=True).click()
    page.clock.run_for(1000)
    assert page.locator("#codeActivity").evaluate("node => node.hidden")
    page.get_by_role("button", name="Code sessions", exact=True).click()
    # Return through the library if the main tab opens the library route.
    if page.url != url:
        page.locator(".session-card").first.click()
    expect(page.locator("#codeStop")).to_be_enabled()
    page.clock.run_for(499)
    expect(page.locator("#codeActivity")).to_be_hidden()
    page.clock.run_for(1)
    expect(page.locator("#codeActivity")).to_be_visible()
    code_control.harness.interrupt_gate.clear()
    page.locator("#codeStop").click()
    expect(page.locator("#codeStop")).to_be_disabled()
    page.clock.run_for(500)
    expect(page.locator("#codeActivity")).to_be_visible()
    code_control.run(release_interrupt(code_control))
    expect(page.locator(".code-outcome")).to_contain_text("Turn stopped.")
    page.clock.run_for(1000)
    expect(page.locator("#codeActivity")).to_be_hidden()


async def release_interrupt(code_control: CodeControl) -> None:
    code_control.harness.interrupt_gate.set()


def test_thinking_preserves_expanded_items_and_scroll_position(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    _ = create_session(page, admin_base_url, tmp_path)
    pause_clock(page)
    send(page, "Inspect")
    connection = code_control.connection()
    code_control.run(connection.text("turn-1", "reason", "Reading", kind="reasoning"))
    reason = page.locator(".session-thinking")
    expect(reason).to_have_count(1)
    reason.locator("summary").click()
    page.evaluate("window.savedReason = document.querySelector('.session-thinking')")
    code_control.run(connection.text("turn-1", "text", "Paragraph\n\n" * 100))
    expect(page.locator('.code-item[data-kind="text"] .code-prose')).to_contain_text(
        "Paragraph"
    )
    transcript = page.locator("#codeTranscript")
    transcript.evaluate("node => node.scrollTop = 0")
    page.clock.run_for(500)
    expect(page.locator("#codeActivity")).to_be_visible()
    assert transcript.evaluate("node => node.scrollTop") == 0
    assert reason.evaluate("node => node === window.savedReason && node.open")
    transcript.evaluate("node => node.scrollTop = node.scrollHeight")
    code_control.run(
        connection.text("turn-1", "reason", "Reading more", kind="reasoning")
    )
    expect(reason.locator(".code-prose")).to_have_text("Reading more")
    page.clock.run_for(500)
    assert (
        transcript.evaluate(
            "node => node.scrollHeight - node.scrollTop - node.clientHeight"
        )
        < 2
    )
    assert reason.evaluate("node => node === window.savedReason && node.open")


def test_deletion_error_stays_beside_delete_and_survives_refresh(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    _ = create_session(page, admin_base_url, tmp_path)
    send(page, "Inspect")
    connection = code_control.connection()
    code_control.run(connection.finish("turn-1"))
    code_control.harness.delete_error = RuntimeError("Delete failed")
    page.locator("#codeDelete").click()
    page.get_by_role("button", name="Delete session", exact=True).click()
    error = page.locator("#codeDeletionError")
    expect(error).to_contain_text("You can retry deletion")
    assert_page_loaded(page.reload())
    expect(error).to_contain_text("You can retry deletion")
    expect(page.locator("#codeDelete")).to_have_attribute(
        "aria-describedby", "codeDeletionError"
    )
    expect(page.locator("#codeComposerStatus")).to_have_count(0)
    code_control.harness.delete_error = None
    page.locator("#codeDelete").click()
    page.get_by_role("button", name="Delete session", exact=True).click()
    expect(page).to_have_url(f"{admin_base_url}/admin/code")


def test_code_streams_survive_refresh_and_all_viewers_leaving(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Inspect this project")
    connection = code_control.connection()
    code_control.run(
        connection.text(
            "turn-1", "reason", "Reading the files", complete=True, kind="reasoning"
        )
    )
    code_control.run(
        connection.text(
            "turn-1", "command", "directory output", complete=True, kind="tool"
        )
    )
    code_control.run(connection.text("turn-1", "reply", "First finding", complete=True))
    expect(page.get_by_text("First finding", exact=True)).to_be_visible()
    page.locator("summary").filter(has_text="Thinking").click()
    expect(page.get_by_text("Reading the files", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Regenerate", exact=True)).to_have_count(0)
    expect(page.get_by_role("button", name="Edit message", exact=True)).to_have_count(0)
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        expect(second.get_by_text("First finding", exact=True)).to_be_visible()
        _ = page.goto("about:blank")
        second.close()
        code_control.run(
            connection.text("turn-1", "reply", "Final finding", complete=True)
        )
        code_control.run(connection.finish("turn-1"))
        assert_page_loaded(page.goto(url))
        expect(page.get_by_text("Final finding", exact=True)).to_be_visible()
        page.get_by_role("textbox", name="Message", exact=True).fill("Follow up")
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()
        assert_page_loaded(page.reload())
        expect(page.get_by_text("Final finding", exact=True)).to_be_visible()
        assert len(connection.inputs) == 1
    finally:
        if not second.is_closed():
            second.close()


def test_prompt_claim_syncs_tabs_and_stop_keeps_output(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Run a command")
    connection = code_control.connection()
    code_control.run(
        connection.text("turn-1", "reply", "Output before approval", complete=True)
    )
    code_control.run(connection.prompt(0))
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        expect(second.get_by_role("button", name="Allow", exact=True)).to_be_enabled()
        page.get_by_role("button", name="Allow", exact=True).click()
        expect(second.get_by_role("button", name="Allow", exact=True)).to_be_disabled()
        code_control.run(
            connection.text("turn-1", "after", "Output after approval", complete=True)
        )
        expect(
            second.locator(
                "#codeTranscript .code-prose, #codeTranscript .code-prompt h3"
            )
        ).to_have_text(
            [
                "Run a command",
                "Output before approval",
                "Run command?",
                "Output after approval",
            ]
        )
        page.get_by_role("button", name="Stop", exact=True).click()
        page.get_by_role("textbox", name="Message", exact=True).fill("Follow up")
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()
        expect(second.get_by_text("Output before approval", exact=True)).to_be_visible()
        assert len(connection.answers) == 1
    finally:
        second.close()


def test_old_detail_cannot_replace_streamed_output(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "Keep the latest output")
    connection = code_control.connection()
    code_control.run(connection.text("turn-1", "reply", "Old output", complete=True))
    code_control.run(connection.prompt(0))
    expect(page.get_by_text("Old output", exact=True)).to_be_visible()
    _ = page.add_init_script("""(() => {
      const original = window.fetch;
      window.fetch = async (...args) => {
        const result = await original(...args);
        if (/\\/api\\/code\\/sessions\\/[0-9a-f-]+$/.test(new URL(String(args[0]), location.origin).pathname)) {
          window.detailCaptured = true;
          await new Promise(resolve => { window.releaseDetail = resolve; });
        }
        return result;
      };
    })();""")
    assert_page_loaded(page.goto(url))
    page.wait_for_function("window.detailCaptured === true").dispose()
    code_control.run(connection.text("turn-1", "reply", "Newest output", complete=True))
    code_control.run(connection.resolve(0))
    code_control.run(connection.finish("turn-1"))
    page.evaluate("window.releaseDetail()")
    expect(page.get_by_text("Newest output", exact=True)).to_be_visible()
    expect(page.get_by_text("Old output", exact=True)).to_have_count(0)
    expect(page.get_by_role("button", name="Send", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Allow", exact=True)).to_be_disabled()

    expect(page.locator(".code-prompt")).to_have_count(1)
    expect(page.locator(".code-run-items > .code-prompt")).to_have_count(1)
    expect(page.locator(".code-prompt-state")).to_have_text("Resolved")


def test_competing_tabs_keep_the_rejected_draft(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        first_input = page.get_by_role("textbox", name="Message", exact=True)
        other_input = second.get_by_role("textbox", name="Message", exact=True)
        first_input.fill("First tab")
        other_input.fill("Second tab draft")
        expect(second.get_by_role("button", name="Send", exact=True)).to_be_enabled()
        with code_control.hold_send() as arrived:
            page.get_by_role("button", name="Send", exact=True).click()
            _ = code_control.run(arrived.wait())
            second.get_by_role("button", name="Send", exact=True).click()
        expect(page.get_by_role("button", name="Stop", exact=True)).to_be_visible()
        expect(second.get_by_role("button", name="Stop", exact=True)).to_be_visible()
        expect(first_input).to_have_value("")
        expect(other_input).to_have_value("Second tab draft")
        assert_page_loaded(second.reload())
        expect(second.get_by_role("textbox", name="Message", exact=True)).to_have_value(
            "Second tab draft"
        )
        code_control.run(code_control.harness.wait_inputs(1))
        assert (
            sum(
                len(connection.inputs)
                for connection in code_control.harness.connections
            )
            == 1
        )
    finally:
        second.close()


def test_lost_send_response_keeps_later_typing_and_does_not_replay(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    _ = create_session(page, admin_base_url, tmp_path)
    page.evaluate("""() => {
      const original = window.fetch;
      window.fetch = async (...args) => {
        const result = await original(...args);
        if (String(args[0]).endsWith('/turns')) {
          window.sendCaptured = true;
          await new Promise((resolve, reject) => { window.loseSend = () => reject(new TypeError('Connection lost')); });
        }
        return result;
      };
    }""")
    send(page, "Run once")
    page.wait_for_function("window.sendCaptured === true").dispose()
    draft = page.get_by_role("textbox", name="Message", exact=True)
    draft.fill("Keep my next message")
    page.evaluate("window.loseSend()")
    connection = code_control.connection()
    code_control.run(connection.finish("turn-1"))
    assert_page_loaded(page.reload())
    expect(page.get_by_role("textbox", name="Message", exact=True)).to_have_value(
        "Keep my next message"
    )
    expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()
    assert len(connection.inputs) == 1


def test_rename_and_delete_sync_library_without_touching_project(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    project = tmp_path / "project.txt"
    _ = project.write_text("unchanged")
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        page.get_by_role("textbox", name="Code title", exact=True).fill("My project")
        page.get_by_role("textbox", name="Code title", exact=True).press("Enter")
        expect(
            second.get_by_role("textbox", name="Code title", exact=True)
        ).to_have_value("My project")
        page.get_by_role("button", name="Delete", exact=True).click()
        page.get_by_role("button", name="Delete session", exact=True).click()
        expect(page).to_have_url(f"{admin_base_url}/admin/code")
        expect(second).to_have_url(f"{admin_base_url}/admin/code")
        expect(second.locator(".session-card")).to_have_count(0)
        assert project.read_text() == "unchanged"
    finally:
        second.close()


def test_answered_question_keeps_its_place_across_turns_tabs_and_refresh(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "First request")
    connection = code_control.connection()
    code_control.run(
        connection.text("turn-1", "before", "Before question", complete=True)
    )
    prompt = PromptRequest(
        7,
        "questions",
        {
            "title": "Question at this point",
            "questions": [
                {
                    "id": "task",
                    "label": "Which task?",
                    "options": [{"label": "Search", "description": "Search docs"}],
                    "allow_other": False,
                    "secret": False,
                }
            ],
        },
        {},
        "turn-1",
        "question-without-a-native-transcript-item",
    )

    async def ask() -> None:
        connection.requests[7] = prompt
        await connection.sink(
            HarnessEvent(
                connection.generation,
                connection.thread_id,
                "prompt",
                turn_id="turn-1",
                prompt=prompt,
            )
        )

    code_control.run(ask())
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        expect(second.get_by_text("Which task?", exact=True)).to_be_visible()
        page.get_by_role("radio").check()
        page.get_by_role("button", name="Submit answers", exact=True).click()
        expect(second.locator(".code-prompt-state")).to_have_text("Resolved")
        code_control.run(
            connection.text("turn-1", "after", "After answer", complete=True)
        )
        code_control.run(connection.finish("turn-1"))
        send(page, "Second request")
        code_control.run(code_control.harness.wait_inputs(2))
        code_control.run(
            connection.text("turn-2", "reply", "Second reply", complete=True)
        )
        code_control.run(connection.finish("turn-2"))
        expected = [
            "First request",
            "Before question",
            "Which task?",
            "After answer",
            "Second request",
            "Second reply",
        ]
        for tab in (page, second):
            expect(tab.get_by_text("Second reply", exact=True)).to_be_visible()
            entries = tab.locator(
                "#codeTranscript .code-prose, #codeTranscript .code-prompt legend"
            )
            expect(entries).to_have_text(expected)
            assert_page_loaded(tab.reload())
            expect(entries).to_have_text(expected)
            expect(tab.locator(".code-prompt-state")).to_have_text("Resolved")
        assert connection.answers == [(7, {"answers": {"task": ["Search"]}})]
    finally:
        second.close()


def test_question_input_survives_streaming_and_secret_answer_is_not_stored(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    control_feed(page)
    _ = create_session(page, admin_base_url, tmp_path)
    send(page, "Ask me a question")
    connection = code_control.connection()
    assert_autofill_opt_out(page)
    prompt = PromptRequest(
        7,
        "questions",
        {
            "title": "Codex needs your input",
            "questions": [
                {
                    "id": "destination",
                    "label": "Which destination?",
                    "header": "Destination",
                    "options": [
                        {
                            "label": "Default",
                            "description": "Use the current destination",
                        }
                    ],
                    "allow_other": True,
                    "secret": True,
                }
            ],
        },
        {"question": "destination"},
        "turn-1",
    )

    async def ask() -> None:
        connection.requests[7] = prompt
        await connection.sink(
            HarnessEvent(
                connection.generation,
                connection.thread_id,
                "prompt",
                turn_id="turn-1",
                prompt=prompt,
            )
        )

    code_control.run(ask())
    secret = page.get_by_label("Your answer", exact=True)
    secret.fill("private-answer")
    expect(secret).to_have_attribute("type", "password")
    assert_autofill_opt_out(page)
    secret.focus()
    secret.evaluate(
        "input => { window.savedPromptInput = input; input.setSelectionRange(2, 6); }"
    )
    code_control.run(
        connection.text("turn-1", "stream", "Still checking", complete=True)
    )
    expect(page.get_by_text("Still checking", exact=True)).to_be_visible()
    expect(secret).to_have_value("private-answer")
    expect(secret).to_be_focused()
    assert secret.evaluate(
        "input => input === window.savedPromptInput && input.selectionStart === 2 && input.selectionEnd === 6"
    )
    page.evaluate("window.codeFeed.onerror(new Event('error'))")
    expect(
        page.get_by_role("button", name="Submit answers", exact=True)
    ).to_be_enabled()
    expect(secret).to_have_value("private-answer")
    assert secret.evaluate(
        "input => input === window.savedPromptInput && input.selectionStart === 2 && input.selectionEnd === 6"
    )
    expect(
        page.locator("#codeTranscript .code-prompt legend, #codeTranscript .code-prose")
    ).to_have_text(
        [
            "Ask me a question",
            "Which destination?",
            "Still checking",
        ]
    )
    page.get_by_role("button", name="Submit answers", exact=True).click()
    expect(
        page.get_by_role("button", name="Submit answers", exact=True)
    ).to_be_disabled()
    _ = code_control.run(code_control.harness.answered.wait())
    assert connection.answers == [(7, {"answers": {"destination": ["private-answer"]}})]
    assert "private-answer" not in page.evaluate("JSON.stringify(sessionStorage)")
    detail = code_control.run(
        code_control.service.get_detail(page.url.rsplit("/", 1)[1])
    )
    assert all(
        "private-answer" not in value.model_dump_json()
        for value in (*detail.prompts, *detail.items)
    )


def delete_from_other_client(code_control: CodeControl, session_id: str) -> None:
    async def remove() -> None:
        detail = await code_control.service.get_detail(session_id)
        await code_control.service.delete_session(session_id, detail.session.revision)
        await code_control.service.wait_idle(session_id)

    code_control.run(remove())


def hold_deleted_detail(page: Page, code_control: CodeControl, session_id: str) -> None:
    page.evaluate("window.dropCodeEvents = ['session.deleted']")
    delete_from_other_client(code_control, session_id)
    endpoint = f"/admin/api/code/sessions/{session_id}"
    hold_code_reads(page, endpoint)
    page.evaluate("window.replayCodeReady()")
    page.wait_for_function(
        "path => window.codeReadHolds.some(held => held.path === path && held.status === 404)",
        arg=endpoint,
    ).dispose()


@pytest.mark.parametrize("source", ["event", "detail404"])
def test_hidden_code_removal_preserves_providers_and_deleted_history(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    source: str,
) -> None:
    control_feed(page)
    url = create_session(page, admin_base_url, tmp_path)
    session_id = url.rsplit("/", 1)[1]
    if source == "detail404":
        hold_deleted_detail(page, code_control, session_id)
    page.get_by_role("button", name="Providers", exact=True).click()
    providers_url = f"{admin_base_url}/admin"
    expect(page).to_have_url(providers_url)
    _ = open_provider(page, "mistral")
    field = api_key_input(page, "MISTRAL_API_KEY")
    field.fill("Keep this provider edit")
    field.evaluate("input => input.setSelectionRange(2, 7)")
    history_length: int = page.evaluate("history.length")
    if source == "event":
        delete_from_other_client(code_control, session_id)
        page.wait_for_function(
            "id => window.lastCodeDeleted === id", arg=session_id
        ).dispose()
    else:
        page.evaluate("window.releaseCodeReads()")
        expect(page.locator("#codeLibrary")).to_have_count(1)
    expect(page).to_have_url(providers_url)
    assert page.evaluate("history.length") == history_length
    expect(page.locator("#view-providers")).to_be_visible()
    expect(page.locator('.nav-link[data-view="providers"]')).to_have_attribute(
        "aria-current", "page"
    )
    expect(field).to_be_focused()
    expect(field).to_have_value("Keep this provider edit")
    assert field.evaluate("input => [input.selectionStart,input.selectionEnd]") == [
        2,
        7,
    ]
    reads = []
    endpoint = f"/admin/api/code/sessions/{session_id}"
    page.on("request", lambda request: reads.append(request.url))
    _ = page.go_back()
    expect(page).to_have_url(f"{admin_base_url}/admin/code")
    expect(page.locator("#codeNew")).to_be_enabled()
    expect(page.locator("#codeLibrary .session-card")).to_have_count(0)
    assert not any(request.endswith(endpoint) for request in reads)
    assert page.evaluate("history.length") == history_length
    _ = page.go_forward()
    expect(page).to_have_url(providers_url)
    expect(field).to_have_value("Keep this provider edit")


@pytest.mark.parametrize("source", ["event", "detail404", "returned_detail404"])
def test_visible_code_removal_replaces_history(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    source: str,
) -> None:
    control_feed(page)
    url = create_session(page, admin_base_url, tmp_path)
    session_id = url.rsplit("/", 1)[1]
    if source != "event":
        hold_deleted_detail(page, code_control, session_id)
    if source == "returned_detail404":
        page.get_by_role("button", name="Providers", exact=True).click()
        _ = page.go_back()
        expect(page).to_have_url(url)
        expect(page.locator("#view-code")).to_be_visible()
    history_length: int = page.evaluate("history.length")
    if source == "event":
        delete_from_other_client(code_control, session_id)
        page.wait_for_function(
            "id => window.lastCodeDeleted === id", arg=session_id
        ).dispose()
    else:
        page.evaluate("window.releaseCodeReads()")
    expect(page).to_have_url(f"{admin_base_url}/admin/code")
    expect(page.locator("#codeNotice")).to_contain_text("deleted")
    expect(page.locator("#codeNew")).to_be_enabled()
    assert page.evaluate("history.length") == history_length
    if source == "returned_detail404":
        _ = page.go_forward()
        expect(page).to_have_url(f"{admin_base_url}/admin")
        _ = page.go_back()
        expect(page).to_have_url(f"{admin_base_url}/admin/code")
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    _ = page.go_back()
    expect(page).to_have_url(f"{admin_base_url}/admin/code")
    expect(page.locator("#codeNew")).to_be_enabled()
    assert not any(request.endswith(f"/sessions/{session_id}") for request in reads)


@pytest.mark.parametrize("source", ["event", "detail404"])
def test_code_removal_does_not_redirect_another_code_session(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    source: str,
) -> None:
    control_feed(page)
    url = create_session(page, admin_base_url, tmp_path)
    session_id = url.rsplit("/", 1)[1]
    other = code_control.run(
        code_control.service.create_session(str(uuid.uuid4()), str(tmp_path))
    )
    if source == "detail404":
        hold_deleted_detail(page, code_control, session_id)
    page.get_by_role("button", name="← Code sessions", exact=True).click()
    page.locator(f'#codeLibrary [data-id="{other.id}"]').click()
    other_url = f"{admin_base_url}/admin/code/{other.id}"
    expect(page).to_have_url(other_url)
    composer = page.locator("#codeComposer")
    composer.fill("Keep B's draft")
    composer.evaluate("input => input.setSelectionRange(2, 7)")
    history_length: int = page.evaluate("history.length")
    if source == "event":
        delete_from_other_client(code_control, session_id)
        page.wait_for_function(
            "id => window.lastCodeDeleted === id", arg=session_id
        ).dispose()
    else:
        page.evaluate("window.releaseCodeReads()")
    expect(page.locator("#codeSend")).to_be_enabled()
    expect(page).to_have_url(other_url)
    expect(composer).to_have_value("Keep B's draft")
    expect(composer).to_be_focused()
    assert composer.evaluate("input => [input.selectionStart,input.selectionEnd]") == [
        2,
        7,
    ]
    assert page.evaluate("history.length") == history_length
    assert_page_loaded(page.reload())
    expect(page).to_have_url(other_url)
    expect(composer).to_have_value("Keep B's draft")


def control_feed(page: Page) -> None:
    _ = page.add_init_script("""(() => {
      const Native = window.EventSource;
      window.EventSource = class extends Native {
        constructor(...args) {
          super(...args);
          this.isCode = String(args[0]).includes('/api/code/events');
          if (this.isCode) window.codeFeed = this;
        }
        addEventListener(type, listener, ...options) {
          return super.addEventListener(type, event => {
            if (this.isCode && window.dropCodeEvents?.includes(type)) return;
            if (this.isCode && type === 'feed.ready')
              window.replayCodeReady = () => listener(event);
            listener(event);
            if (this.isCode && type === 'run.updated')
              window.lastCodeRun = JSON.parse(event.data).run;
            if (this.isCode && type === 'session.deleted')
              window.lastCodeDeleted = JSON.parse(event.data).session_id;
          }, ...options);
        }
      };
    })();""")


def hold_code_reads(page: Page, endpoint: str | None = None) -> None:
    page.evaluate(
        """endpoint => {
      const original = window.fetch;
      window.codeReadHolds = [];
      window.holdCodeReads = true;
      window.fetch = async (...args) => {
        const response = await original(...args);
        const path = new URL(String(args[0]), location.origin).pathname;
        if (window.holdCodeReads && path.startsWith('/admin/api/code/') &&
            (!endpoint || path === endpoint) &&
            (!args[1]?.method || args[1].method === 'GET'))
          await new Promise(resolve => window.codeReadHolds.push({path, status: response.status, resolve}));
        return response;
      };
      window.releaseCodeReads = () => {
        window.holdCodeReads = false;
        for (const held of window.codeReadHolds.splice(0)) held.resolve();
      };
    }""",
        endpoint,
    )


def send_from_other_client(page: Page, url: str, text: str) -> str:
    endpoint = url.replace("/admin/code/", "/admin/api/code/sessions/")
    detail = response_object(page.request.get(endpoint))
    response = page.request.post(
        f"{endpoint}/turns",
        data={
            "operation_id": str(uuid.uuid4()),
            "expected_revision": object_payload(detail["session"])["revision"],
            "expected_epoch": detail["epoch"],
            "text": text,
        },
    )
    assert response.ok, response.text()
    return string_payload(response_object(response)["id"])


@pytest.mark.parametrize("choice", ["off", "low", "medium", "high", "xhigh", "max"])
def test_effort_options_persist_and_reach_the_harness(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    choice: str,
) -> None:
    _ = create_session(page, admin_base_url, tmp_path)
    effort = page.get_by_role("combobox", name="Effort", exact=True)
    expect(effort.locator("option")).to_have_text(
        ["off", "low", "medium", "high", "xhigh", "max"]
    )
    expect(effort).to_have_value("medium")
    with page.expect_response(
        lambda response: (
            response.request.method == "PATCH" and "/api/code/sessions/" in response.url
        )
    ) as changed:
        select_value(effort, choice)
    assert changed.value.json()["reasoning_effort"] == choice
    assert_page_loaded(page.reload())
    expect(effort).to_have_value(choice)
    send(page, "Use this effort")
    assert code_control.connection().efforts == [choice]


def test_off_clears_effort_when_reasoning_becomes_unavailable(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    effort = page.locator("#codeReasoning")
    with page.expect_response(
        lambda response: (
            response.request.method == "PATCH" and "/api/code/sessions/" in response.url
        )
    ) as changed:
        select_value(effort, "high")
    assert changed.value.json()["reasoning_effort"] == "high"
    expect(effort).to_be_enabled()
    page.locator("#codeComposer").fill("Preserve this draft")
    code_control.harness.efforts = ("off",)
    code_control.harness.default_effort = "off"
    page.evaluate("window.CodeSessions.refresh()")
    expect(page.locator("#codeSelectionError")).to_contain_text("unavailable")
    expect(effort).to_have_value("high")
    expect(effort.locator("option:checked")).to_have_text("high")
    expect(effort.locator("option:disabled")).to_have_text(
        ["low", "medium", "high", "xhigh", "max"]
    )
    expect(page.locator("#codeSend")).to_be_disabled()
    expect(effort).to_be_enabled()
    patches: list[JsonObject] = []
    page.on(
        "request",
        lambda request: (
            patches.append(request_object(request))
            if request.method == "PATCH" and "/api/code/sessions/" in request.url
            else None
        ),
    )
    with page.expect_response(
        lambda response: (
            response.request.method == "PATCH" and "/api/code/sessions/" in response.url
        )
    ) as reset:
        select_value(effort, "off")
    assert reset.value.json()["reasoning_effort"] == "off"
    assert len(patches) == 1 and patches[0]["reasoning_effort"] == "off"
    expect(page.locator("#codeSelectionError")).to_be_hidden()
    expect(page.locator("#codeSend")).to_be_enabled()
    assert_page_loaded(page.reload())
    expect(effort).to_have_value("off")
    expect(page.locator("#codeComposer")).to_have_value("Preserve this draft")
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        expect(second.locator("#codeReasoning")).to_have_value("off")
        expect(second.locator("#codeModel")).to_have_value("model")
        page.locator("#codeSend").click()
        connection = code_control.connection()
        assert connection.efforts == ["off"]
        assert connection.inputs[0][1:] == ("Preserve this draft", "provider/model")
    finally:
        second.close()


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_library_reconnect_retires_missed_completion_and_loads_real_outcome(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    status: RunStatus,
) -> None:
    control_feed(page)
    _ = create_session(page, admin_base_url, tmp_path)
    send(page, "Cached task")
    connection = code_control.connection()
    code_control.run(
        connection.text("turn-1", "reply", "Preserved output", complete=True)
    )
    expect(page.get_by_text("Preserved output", exact=True)).to_be_visible()
    page.locator("#codeComposer").fill("Next draft")
    page.get_by_role("button", name="← Code sessions", exact=True).click()
    card = page.locator("#codeLibrary .session-card")
    expect(card).to_contain_text("Running")
    page.evaluate("window.dropCodeEvents = ['run.updated', 'session.updated']")
    code_control.run(
        connection.finish(
            "turn-1", status, "Actual failure" if status == "failed" else None
        )
    )
    page.evaluate(
        "window.dropCodeEvents = []; void window.codeFeed.onerror(new Event('error'))"
    )
    expect(page.locator("#codeNew")).to_be_enabled()
    expect(card).not_to_contain_text("Running")
    hold_code_reads(page)
    card.click()
    page.wait_for_function(
        "window.codeReadHolds.some(held => /\\/sessions\\/[0-9a-f-]+$/.test(held.path))"
    ).dispose()
    expect(page.locator("#codeSend")).to_be_disabled()
    expect(page.locator("#codeModel")).to_be_disabled()
    expect(page.get_by_text("Preserved output", exact=True)).to_be_visible()
    expect(page.locator("#codeComposer")).to_have_value("Next draft")
    page.evaluate("window.releaseCodeReads()")
    expect(page.locator("#codeSend")).to_be_enabled()
    expect(page.locator(".code-run")).to_have_count(1)
    outcome = page.locator(".code-outcome")
    if status == "failed":
        expect(outcome.locator(".session-generation-status")).to_have_text(
            "Actual failure"
        )
        expect(outcome).to_be_visible()
    else:
        expect(outcome).to_be_hidden()


@pytest.mark.parametrize("snapshot_active", [False, True])
def test_new_run_survives_delayed_reconnect_reads(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    snapshot_active: bool,
) -> None:
    control_feed(page)
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "First run")
    connection = code_control.connection()
    page.get_by_role("button", name="← Code sessions", exact=True).click()
    expect(page.locator("#codeLibrary .session-card")).to_contain_text("Running")
    if not snapshot_active:
        page.evaluate("window.dropCodeEvents = ['run.updated', 'session.updated']")
        code_control.run(connection.finish("turn-1"))
    hold_code_reads(page)
    page.evaluate(
        "window.dropCodeEvents = []; void window.codeFeed.onerror(new Event('error'))"
    )
    page.wait_for_function(
        "window.codeReadHolds.some(held => held.path === '/admin/api/code/sessions')"
    ).dispose()
    if snapshot_active:
        expect(page.locator("#codeLibrary .session-card")).to_contain_text("Running")
        code_control.run(connection.finish("turn-1"))
    run_id = send_from_other_client(page, url, "Newer run")
    code_control.run(code_control.harness.wait_inputs(2))
    page.wait_for_function(
        "id => window.lastCodeRun?.id === id && window.lastCodeRun.status === 'running'",
        arg=run_id,
    ).dispose()
    expect(page.locator("#codeLibrary .session-card")).to_contain_text("Running")
    page.evaluate("window.releaseCodeReads()")
    expect(page.locator("#codeNew")).to_be_enabled()
    expect(page.locator("#codeLibrary .session-card")).to_contain_text("Running")


@pytest.mark.parametrize("source", ["sse", "detail"])
def test_stale_ready_snapshot_preserves_newer_activity(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    source: str,
) -> None:
    control_feed(page)
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "First run")
    connection = code_control.connection()
    code_control.run(connection.finish("turn-1"))
    expect(page.locator("#codeStop")).to_be_hidden()
    page.get_by_role("button", name="← Code sessions", exact=True).click()
    page.evaluate("window.codeFeed.onerror(new Event('error'))")
    expect(page.locator("#codeNew")).to_be_enabled()
    if source == "detail":
        page.evaluate(
            "window.dropCodeEvents = ['run.updated', 'session.updated', 'item.updated']"
        )
    run_id = send_from_other_client(page, url, "Newer run")
    code_control.run(code_control.harness.wait_inputs(2))
    if source == "detail":
        page.locator("#codeLibrary .session-card").click()
        expect(page.locator("#codeStop")).to_be_visible()
        expect(page.get_by_text("Newer run", exact=True)).to_be_visible()
        page.get_by_role("button", name="← Code sessions", exact=True).click()
    else:
        page.wait_for_function(
            "id => window.lastCodeRun?.id === id && window.lastCodeRun.status === 'running'",
            arg=run_id,
        ).dispose()
    expect(page.locator("#codeLibrary .session-card")).to_contain_text("Running")
    hold_code_reads(page)
    page.evaluate("window.replayCodeReady()")
    page.wait_for_function("window.codeReadHolds.length >= 2").dispose()
    expect(page.locator("#codeLibrary .session-card")).to_contain_text("Running")
    page.evaluate("window.releaseCodeReads()")
    expect(page.locator("#codeNew")).to_be_enabled()
    expect(page.locator("#codeLibrary .session-card")).to_contain_text("Running")


@pytest.mark.parametrize("endpoint", ["sessions", "bootstrap"])
def test_first_http_sync_failure_recovers_without_reloading(
    page: Page, admin_base_url: str, endpoint: str
) -> None:
    _ = page.add_init_script(
        """(endpoint => {
      const original = window.fetch;
      window.fetch = async (...args) => {
        if (!window.failedCodeLoad && new URL(String(args[0]), location.origin).pathname === `/admin/api/code/${endpoint}`) {
          window.failedCodeLoad = true;
          throw new TypeError('Initial snapshot failed');
        }
        return original(...args);
      };
    })("""
        + repr(endpoint)
        + ");"
    )
    assert_page_loaded(page.goto(f"{admin_base_url}/admin/code"))
    expect(
        page.get_by_role("button", name="New code session", exact=True)
    ).to_be_enabled(timeout=10_000)
    assert page.evaluate("window.failedCodeLoad")
    expect(page.locator("#codeNotice")).to_be_hidden()


def test_unavailable_feed_shows_reason_and_clears_it_on_recovery(
    page: Page, admin_base_url: str, code_control: CodeControl
) -> None:
    async def availability(available: bool) -> None:
        await code_control.service.start()
        code_control.service._accepting = available
        code_control.service._message = (
            None if available else "Code storage is unavailable"
        )

    code_control.run(availability(False))
    assert_page_loaded(page.goto(f"{admin_base_url}/admin/code"))
    expect(page.locator("#codeNotice")).to_contain_text("Code storage is unavailable")
    expect(page.locator("#codeNew")).to_be_disabled()
    code_control.run(availability(True))
    expect(page.locator("#codeNew")).to_be_enabled()
    expect(page.locator("#codeNotice")).to_be_hidden()


def test_reconnect_retires_out_of_page_prompt_without_discarding_live_form_input(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    control_feed(page)
    _ = create_session(page, admin_base_url, tmp_path)
    send(page, "Work")
    connection = code_control.connection()
    code_control.run(connection.prompt(0, turn_id=None))
    expect(page.get_by_role("button", name="Allow", exact=True)).to_be_enabled()
    page.evaluate("window.dropCodeEvents = ['prompt.updated']")
    code_control.run(connection.resolve(0))
    for index in range(55):
        code_control.run(
            connection.text("turn-1", str(index), f"Line {index}", complete=True)
        )
    code_control.run(connection.finish("turn-1"))
    page.get_by_role("textbox", name="Message", exact=True).fill("Keep draft")
    page.evaluate(
        "window.dropCodeEvents = []; void window.codeFeed.onerror(new Event('error'))"
    )
    expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()
    expect(page.get_by_role("button", name="Allow", exact=True)).to_be_disabled()
    expect(page.get_by_text("No longer active", exact=True)).to_be_visible()
    expect(page.get_by_role("textbox", name="Message", exact=True)).to_have_value(
        "Keep draft"
    )


def test_failed_reply_stays_after_its_output_once_and_not_in_composer(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    url = create_session(page, admin_base_url, tmp_path)
    send(page, "First")
    connection = code_control.connection()
    code_control.run(
        connection.text(
            "turn-1", "reasoning", "Reasoning so far", kind="reasoning", complete=True
        )
    )
    code_control.run(
        connection.text("turn-1", "tool", "Tool so far", kind="tool", complete=True)
    )
    code_control.run(connection.text("turn-1", "reply", "Partial reply", complete=True))
    code_control.run(
        connection.finish("turn-1", "failed", "Provider refused the request")
    )
    expect(
        page.locator(".code-outcome").filter(has_text="Provider refused the request")
    ).to_have_count(1)
    expect(page.locator("#codeComposerStatus")).to_have_count(0)
    expect(page.locator("#codeNotice")).to_be_hidden()
    send(page, "Second")
    code_control.run(connection.finish("turn-2"))
    assert_page_loaded(page.goto(url))
    expect(page.locator(".code-run")).to_have_count(2)
    expect(page.locator(".code-run").first).to_contain_text("Partial reply")
    expect(page.locator(".code-run").first.locator(".code-outcome")).to_contain_text(
        "Provider refused"
    )
    expect(page.locator(".code-run").last).to_contain_text("Second")


@pytest.mark.parametrize("refresh_first", [True, False])
def test_model_effort_picker_syncs_tabs_and_keeps_missing_selection(
    page: Page,
    context: BrowserContext,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    refresh_first: bool,
) -> None:
    code_control.harness.configurations["provider/other"] = "other"
    url = create_session(page, admin_base_url, tmp_path)
    second = context.new_page()
    try:
        assert_page_loaded(second.goto(url))
        page.get_by_role("combobox", name="Selected model", exact=True).fill("other")
        page.get_by_role("option", name="other", exact=True).click()
        expect(second.locator("#codeModel")).to_have_value("other")
        select_value(page.locator("#codeReasoning"), "high")
        expect(second.locator("#codeReasoning")).to_have_value("high")
        send(page, "Use choice")
        connection = code_control.connection()
        assert connection.inputs[0][2] == "provider/other"
        assert connection.efforts == ["high"]
        expect(page.locator("#codeModel")).to_be_disabled()
        expect(second.locator("#codeReasoning")).to_be_disabled()
        code_control.run(connection.finish("turn-1"))
        select_value(page.locator("#codeReasoning"), "medium")
        expect(second.locator("#codeReasoning")).to_have_value("medium")
        page.get_by_role("textbox", name="Message", exact=True).fill("Preserve me")
        page.wait_for_function("!state.startupRequest && !state.startupTimer").dispose()
        del code_control.harness.configurations["provider/other"]
        if refresh_first:
            page.evaluate("window.CodeSessions.refresh()")
        else:
            page.locator("#codeSend").click()
            expect(page.locator("#codeNotice")).to_contain_text("unavailable")
        expect(page.locator("#codeModel")).to_have_value("other")
        expect(page.locator("#codeSend")).to_be_disabled()
        expect(page.locator("#codeComposer")).to_have_value("Preserve me")
        expect(page.locator("#codeSelectionError")).to_contain_text("unavailable")
    finally:
        second.close()


def test_library_reconnect_removes_missed_deletion_and_searches_beyond_first_page(
    page: Page, admin_base_url: str, tmp_path: Path, code_control: CodeControl
) -> None:
    control_feed(page)

    # Start the isolated service before seeding it.
    assert_page_loaded(page.goto(f"{admin_base_url}/admin/code"))
    expect(page.locator("#codeNew")).to_be_enabled()
    # Bound each operation, not the cumulative cost of filling a whole page.
    first = code_control.run(
        code_control.service.create_session(str(uuid.uuid4()), str(tmp_path))
    )
    _ = code_control.run(
        code_control.service.update_settings(
            first.id, first.revision, {"title": "Needle project"}
        )
    )
    for _ in range(26):
        _ = code_control.run(
            code_control.service.create_session(str(uuid.uuid4()), str(tmp_path))
        )
    session_id = first.id
    page.get_by_role("searchbox", name="Search titles and folders").fill("Needle")
    expect(page.locator(".session-card")).to_have_count(1)
    expect(page.locator(".session-card")).to_contain_text("Needle project")
    page.evaluate("window.dropCodeEvents = ['session.deleted']")

    async def remove_seed() -> None:
        detail = await code_control.service.get_detail(session_id)
        await code_control.service.delete_session(session_id, detail.session.revision)
        await code_control.service.wait_idle(session_id)

    code_control.run(remove_seed())
    page.evaluate(
        "window.dropCodeEvents = []; void window.codeFeed.onerror(new Event('error'))"
    )
    expect(page.locator(".session-card")).to_have_count(0)
    expect(page.get_by_text("No matching sessions.", exact=True)).to_be_visible()


@pytest.mark.parametrize("width,height", [(1440, 1000), (390, 844)])
def test_code_composer_fits_viewport_and_preserves_focus(
    page: Page,
    admin_base_url: str,
    tmp_path: Path,
    code_control: CodeControl,
    width: int,
    height: int,
) -> None:
    page.set_viewport_size({"width": width, "height": height})
    _ = create_session(page, admin_base_url, tmp_path)
    composer = page.locator("#codeComposer")
    composer.fill("a draft\nwith a second line")
    composer.evaluate("input => input.setSelectionRange(2, 6)")
    page.locator("#codeModel").click()
    page.keyboard.press("Escape")
    composer.focus()
    composer.evaluate("input => input.setSelectionRange(2, 6)")
    page.evaluate("window.CodeSessions.refresh()")
    expect(composer).to_be_focused()
    assert composer.evaluate("input => [input.selectionStart,input.selectionEnd]") == [
        2,
        6,
    ]
    assert (
        visible_bounds(page.locator("#codeComposer"))["y"]
        + visible_bounds(page.locator("#codeComposer"))["height"]
        <= height
    )


def session(
    session_id: str,
    editor_id: str,
    editor_name: str,
    title: str,
    *,
    cwd: str = "",
) -> dict[str, object]:
    return {
        "id": session_id,
        "editor_id": editor_id,
        "editor_name": editor_name,
        "title": title,
        "cwd": cwd,
        "updated_at": 1_760_000_000_000,
        "source_path": f"/home/user/.{editor_id}/history.jsonl",
        "read_only": True,
        "can_resume": False,
        "prompt_editor": editor_name,
    }


def fulfill(route: Route, payload: object, status: int = 200) -> None:
    route.fulfill(
        status=status,
        content_type="application/json",
        body=json.dumps(payload),
    )


def mock_environment(page: Page) -> None:
    _ = page.route(
        re.compile(r".*/admin/api/environment(?:\?.*)?$"),
        lambda route: fulfill(
            route,
            {
                "editors": [],
                "skills": [],
                "mcp_servers": [],
                "plans": [],
                "warnings": [],
            },
        ),
    )


def mock_sessions(page: Page, entries: list[dict[str, object]]) -> None:
    mock_environment(page)
    _ = page.route(
        re.compile(r".*/admin/api/environment/sessions(?:\?.*)?$"),
        lambda route: fulfill(route, {"sessions": entries}),
    )


def test_sessions_group_filter_and_search_by_editor(
    page: Page, admin_base_url: str
) -> None:
    entries = [
        session("claude_code:one", "claude_code", "Claude Code", "Update migrations"),
        session("codex:two", "codex", "Codex", "Review release notes"),
    ]
    mock_sessions(page, entries)
    _ = page.goto(f"{admin_base_url}/admin/editor-history")

    expect(
        page.get_by_role("heading", name="Editor History", exact=True)
    ).to_be_visible()
    expect(page.locator(".code-session-editor-group")).to_have_count(2)
    expect(page.locator(".code-session-card")).to_have_count(2)
    expect(page.locator(".code-session-status")).to_contain_text("read only")
    expect(page.get_by_role("button", name="Create session")).to_have_count(0)
    expect(page.locator("#codeComposer")).to_have_count(0)

    page.get_by_role("searchbox", name="Search editor histories").fill("release")
    expect(page.locator(".code-session-card")).to_have_count(1)
    expect(page.locator(".code-session-card")).to_contain_text("Review release notes")

    page.get_by_role("searchbox", name="Search editor histories").fill("")
    _ = page.get_by_role("combobox", name="Filter by editor").select_option("codex")
    expect(page.locator(".code-session-card")).to_have_count(1)
    expect(page.locator(".code-session-card")).to_contain_text("Review release notes")


def test_history_and_plan_open_in_read_only_dialog(
    page: Page, admin_base_url: str
) -> None:
    entry = session(
        "claude_code:detail",
        "claude_code",
        "Claude Code",
        "Plan a migration",
        cwd="/workspace/repository",
    )
    mock_sessions(page, [entry])
    _ = page.route(
        re.compile(r".*/admin/api/environment/sessions/[^?]+(?:\?.*)?$"),
        lambda route: fulfill(
            route,
            {
                **entry,
                "content": "User: Plan a migration\nAssistant: Start with schema review.",
                "message": None,
                "plans": [
                    {
                        "id": "plan:migration",
                        "name": "Migration plan",
                        "location": "/workspace/repository/plans/migration.md",
                    }
                ],
            },
        ),
    )
    _ = page.route(
        re.compile(r".*/admin/api/environment/plans/[^?]+(?:\?.*)?$"),
        lambda route: fulfill(
            route,
            {
                "id": "plan:migration",
                "name": "Migration plan",
                "location": "/workspace/repository/plans/migration.md",
                "content": "# Migration plan\nReview the schema first.",
                "message": None,
            },
        ),
    )
    _ = page.goto(f"{admin_base_url}/admin/editor-history")
    page.get_by_role("button", name="View history: Plan a migration").click()

    dialog = page.locator(".code-session-dialog")
    expect(dialog).to_be_visible()
    expect(dialog.locator(".code-session-dialog-content")).to_contain_text(
        "Start with schema review."
    )
    dialog.get_by_role("button", name="View plan: Migration plan").click()
    expect(dialog.locator(".code-session-dialog-content")).to_contain_text(
        "Review the schema first."
    )
    expect(dialog.get_by_role("button", name="Back to history")).to_be_visible()
    dialog.get_by_role("button", name="Close").click()
    expect(dialog).not_to_be_visible()


def test_project_scan_and_refresh_recover_from_errors(
    page: Page, admin_base_url: str
) -> None:
    retry_allowed = False
    requested_scopes: list[str] = []
    entry = session(
        "aider:project",
        "aider",
        "Aider",
        "Project chat history",
        cwd="/workspace/repository",
    )
    mock_environment(page)

    def scan(route: Route) -> None:
        scope = parse_qs(urlsplit(route.request.url).query).get("project_path", [""])[0]
        requested_scopes.append(scope)
        if not retry_allowed:
            fulfill(route, {"detail": "Temporary history scan failure"}, status=503)
        else:
            fulfill(route, {"sessions": [entry] if len(scope) > 0 else []})

    _ = page.route(
        re.compile(r".*/admin/api/environment/sessions(?:\?.*)?$"),
        scan,
    )
    _ = page.goto(f"{admin_base_url}/admin/editor-history")
    expect(page.locator(".code-session-status")).to_contain_text(
        "Temporary history scan failure"
    )

    retry_allowed = True
    page.locator("#codeProjectPath").fill("/workspace/repository")
    page.get_by_role("button", name="Scan project folder").click()
    expect(page.locator(".code-session-card")).to_contain_text("Project chat history")
    assert requested_scopes[-1] == "/workspace/repository"


def test_sessions_layout_aligns_at_desktop_and_mobile_widths(
    page: Page, admin_base_url: str
) -> None:
    mock_sessions(
        page,
        [session("codex:layout", "codex", "Codex", "Responsive history")],
    )
    page.set_viewport_size({"width": 1440, "height": 900})
    _ = page.goto(f"{admin_base_url}/admin/editor-history")
    expect(page.locator(".code-session-card")).to_be_visible()

    for width in (1440, 900, 390):
        page.set_viewport_size({"width": width, "height": 900})
        bounds = cast(
            dict[str, _Bounds],
            page.evaluate(
                """() => {
              const selectors = [
                ".code-session-page",
                ".code-session-header",
                ".code-session-toolbar",
                ".code-session-list-header",
                ".code-session-groups",
              ];
              return Object.fromEntries(selectors.map(selector => {
                const {x, width} = document.querySelector(selector).getBoundingClientRect();
                return [selector, {x, width}];
              }));
            }"""
            ),
        )
        reference: _Bounds = bounds[".code-session-page"]
        for selector, box in bounds.items():
            assert abs(box["x"] - reference["x"]) <= 1, selector
            assert abs(box["width"] - reference["width"]) <= 1, selector
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_deep_links_return_to_read_only_library_without_legacy_code_api(
    page: Page, admin_base_url: str
) -> None:
    legacy_requests: list[str] = []
    page.on(
        "request",
        lambda request: (
            legacy_requests.append(request.url)
            if "/admin/api/code/" in request.url
            else None
        ),
    )
    mock_sessions(page, [])
    _ = page.goto(f"{admin_base_url}/admin/editor-history/legacy-session-id")
    expect(page).to_have_url(re.compile(r".*/admin/editor-history$"))
    expect(page.locator(".code-session-page")).to_be_visible()
    expect(page.locator(".code-session-empty")).to_contain_text(
        "No local editor histories were found"
    )
    assert len(legacy_requests) == 0
