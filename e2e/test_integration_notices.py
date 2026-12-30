from typing import Protocol

import pytest
from playwright.sync_api import Locator, Page, Route, expect

from e2e.navigation import assert_page_loaded
from free_claude_code.core.json_types import is_list_or_tuple
from tests.wire_payload import object_payload, response_object


class ObserveNotice(Protocol):
    def __call__(
        self, phase: str, changed: bool = False, instance: str = "first"
    ) -> None: ...


type Notice = tuple[str, Locator, Locator, ObserveNotice]


@pytest.fixture(
    params=[
        ("vscode-chat", "openVSCodeChatIntegration", "vscodeChatIntegrationMessage"),
        ("claude-vscode", "openClaudeIntegration", "claudeIntegrationMessage"),
        ("codex", "openCodexIntegration", "codexIntegrationMessage"),
        ("jetbrains-acp", "openJetBrainsIntegration", "jetBrainsIntegrationMessage"),
        (
            "claude-desktop",
            "openClaudeDesktopIntegration",
            "claudeDesktopIntegrationMessage",
        ),
        ("dsh-desktop", "openDshDesktopIntegration", "dshDesktopIntegrationMessage"),
    ]
)
def notice(page: Page, admin_base_url: str, request: pytest.FixtureRequest) -> Notice:
    param: object = getattr(request, "param", None)
    assert is_list_or_tuple(param) and len(param) == 3
    integration, button_id, message_id = param
    assert (
        isinstance(integration, str)
        and isinstance(button_id, str)
        and isinstance(message_id, str)
    )
    progress = {"state": "ready", "changed": True, "message": None}
    server = {"instance_id": "first"}

    def startup(route: Route) -> None:
        response = route.fetch()
        payload = response_object(response)
        payload["instance_id"] = server["instance_id"]
        object_payload(object_payload(payload["startup"])["integrations"])[
            integration
        ] = dict(progress)
        route.fulfill(response=response, json=payload)

    def status(route: Route) -> None:
        route.fulfill(
            json={
                "connected": True,
                "configured": True,
                "paths": None,
                "update": dict(progress),
            }
        )

    _ = page.route("**/admin/api/status", startup)
    _ = page.route(f"**/admin/api/integrations/{integration}", status)
    assert_page_loaded(page.goto(f"{admin_base_url}/admin/integrations"))
    button = page.locator(f"#{button_id}")
    message = page.locator(f"#{message_id}")
    # Initial page readiness can exceed five seconds on shared Windows runners.
    expect(button).to_have_text("Disconnect", timeout=10_000)

    def observe(phase: str, changed: bool = False, instance: str = "first") -> None:
        progress.update(
            state=phase,
            changed=changed,
            message="Update failed" if phase == "failed" else None,
        )
        server["instance_id"] = instance
        page.evaluate("() => refreshStartup()")
        page.wait_for_function(
            "([id, phase, changed, instance]) => state.startup?.instance_id === instance && state.startup.startup.integrations[id].state === phase && state.startup.startup.integrations[id].changed === changed",
            arg=[integration, phase, changed, instance],
        ).dispose()

    return integration, button, message, observe


def test_notices_require_a_live_changed_completion(page: Page, notice: Notice) -> None:
    integration, button, message, observe = notice
    expect(message).to_be_hidden()
    observe("starting")
    if integration == "dsh-desktop":
        expect(button).to_be_enabled()
    else:
        expect(button).to_be_disabled()
    observe("ready", changed=True)
    expect(message).to_be_visible()
    expect(message).not_to_have_class("message-area error")
    expect(button).to_be_enabled()
    page.get_by_role("button", name="Providers", exact=True).click()
    page.get_by_role("button", name="Integrations", exact=True).click()
    expect(button).to_be_enabled()
    expect(message).to_be_hidden()
    observe("ready", changed=True)
    expect(message).to_be_hidden()
    assert_page_loaded(page.reload())
    expect(button).to_be_enabled()
    expect(message).to_be_hidden()
    observe("starting")
    observe("ready", changed=False)
    expect(button).to_be_enabled()
    expect(message).to_be_hidden()
    observe("starting")
    observe("failed")
    expect(message).to_have_text("Update failed")
    observe("starting")
    observe("ready", changed=True)
    expect(message).to_be_visible()
    expect(message).not_to_have_text("Update failed")


def test_settled_poll_after_mutation_preserves_next_action(
    page: Page, notice: Notice
) -> None:
    integration, button, message, observe = notice
    observe("ready")
    page.wait_for_function(
        "!state.startupRequest && state.startupTimer === null"
    ).dispose()
    unexpected_reads = []

    def fail_status(route: Route) -> None:
        unexpected_reads.append(route.request)
        route.fulfill(status=503, json={"detail": "Status unavailable"})

    endpoint = f"**/admin/api/integrations/{integration}"
    with page.route(endpoint, fail_status):
        dialog = page.get_by_role("dialog")
        connect_label = "Connect"
        for action, connected in [("Disconnect", False), (connect_label, True)]:
            operation = "connect" if connected else "disconnect"
            _ = page.route(
                f"{endpoint}/{operation}",
                lambda route: route.fulfill(
                    json={
                        "connected": route.request.url.endswith("/connect"),
                        "configured": route.request.url.endswith("/connect"),
                        "disconnect_pending": False,
                        "paths": None,
                    }
                ),
            )
            button.click()
            dialog.get_by_role("button", name=action, exact=True).click()
            expect(dialog).not_to_be_visible()
            next_action = "Disconnect" if connected else connect_label
            expect(button).to_have_text(next_action)
            button.click()
            observe("ready")
            expect(
                dialog.get_by_role("button", name=next_action, exact=True)
            ).to_be_enabled()
            assert unexpected_reads == []
            dialog.get_by_role("button", name="Close", exact=True).click()
    observe("failed")
    expect(message).to_have_text("Update failed")
    observe("ready")
    expect(message).to_be_hidden()


def test_missed_starting_state_still_reconciles_failure_and_recovery(
    page: Page, notice: Notice
) -> None:
    integration, button, message, observe = notice
    expect(message).to_be_hidden()
    observe("failed")
    expect(message).to_have_text("Update failed")
    expect(button).to_be_enabled()
    if integration == "vscode-chat":
        expect(button).to_have_text("Disconnect")
        expect(page.locator("#retryVSCodeChatIntegration")).to_be_visible()
    observe("ready", changed=True)
    expect(message).to_be_hidden()
    expect(button).to_be_enabled()
    if integration == "vscode-chat":
        expect(page.locator("#retryVSCodeChatIntegration")).to_be_hidden()
    # A repeated settled snapshot must not replay a reload notification.
    observe("ready", changed=True)
    expect(message).to_be_hidden()


@pytest.mark.parametrize("revisit_while_busy", [False, True])
def test_busy_status_recovery_preserves_notice_without_replaying_it(
    page: Page, notice: Notice, revisit_while_busy: bool
) -> None:
    integration, button, message, observe = notice
    observe("starting")
    pending = []

    def hold_status(route: Route) -> None:
        pending.append(route)
        page.evaluate("window.integrationStatusIntercepted = true")

    with page.route(f"**/admin/api/integrations/{integration}", hold_status):
        page.get_by_role("button", name="Providers", exact=True).click()
        with page.expect_request(f"**/admin/api/integrations/{integration}"):
            page.get_by_role("button", name="Integrations", exact=True).click()
        page.wait_for_function("window.integrationStatusIntercepted === true").dispose()
        observe("ready", changed=True)
        expect(message).to_be_visible()
        if revisit_while_busy:
            page.get_by_role("button", name="Providers", exact=True).click()
            page.get_by_role("button", name="Integrations", exact=True).click()
            expect(message).to_be_hidden()
        # Release a stale read after the completion poll. The subsequent recovery GET
        # must restore the button without erasing or replaying the completion notice.
    _ = page.route(
        f"**/admin/api/integrations/{integration}",
        lambda route: route.fulfill(
            json={
                "connected": True,
                "configured": True,
                "paths": None,
                "update": {"state": "ready", "changed": True},
            }
        ),
    )
    assert len(pending) == 1
    pending[0].fulfill(
        json={
            "connected": None,
            "paths": None,
            "update": {"state": "starting", "changed": False},
        }
    )
    expect(button).to_be_enabled()
    if revisit_while_busy:
        expect(message).to_be_hidden()
    else:
        expect(message).to_be_visible()
    page.get_by_role("button", name="Providers", exact=True).click()
    page.get_by_role("button", name="Integrations", exact=True).click()
    expect(message).to_be_hidden()


def test_new_server_and_off_page_completions_stay_quiet(
    page: Page, notice: Notice
) -> None:
    _, button, message, observe = notice
    observe("starting")
    observe("ready", changed=True, instance="second")
    expect(button).to_be_enabled()
    expect(message).to_be_hidden()
    observe("starting", instance="second")
    page.get_by_role("button", name="Providers", exact=True).click()
    observe("ready", changed=True, instance="second")
    page.get_by_role("button", name="Integrations", exact=True).click()
    expect(button).to_be_enabled()
    expect(message).to_be_hidden()


def test_missed_transition_during_status_read_is_reconciled(
    page: Page, notice: Notice
) -> None:
    integration, button, message, observe = notice
    pending = []

    def hold_status(route: Route) -> None:
        pending.append(route)

    pattern = f"**/admin/api/integrations/{integration}"
    with page.route(pattern, hold_status):
        page.get_by_role("button", name="Providers", exact=True).click()
        with page.expect_request(pattern):
            page.get_by_role("button", name="Integrations", exact=True).click()
        expect(button).to_be_disabled()
        page.wait_for_function(
            "!state.startupRequest && state.startupTimer === null"
        ).dispose()
        observe("failed")
        assert len(pending) == 1
    pending[0].fulfill(
        json={
            "connected": True,
            "configured": True,
            "paths": None,
            "update": {"state": "ready", "changed": False, "message": None},
        }
    )
    expect(message).to_have_text("Update failed")
    expect(button).to_be_enabled()
