"""Rendered one-step Admin configuration workflow regressions."""

import pytest
from playwright.sync_api import Dialog, Page, Route, expect

from e2e.form_support import request_object
from e2e.navigation import assert_page_loaded
from e2e.provider_support import api_key_input, close_provider, open_provider
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.credential_validation import check_credentials
from tests.wire_payload import object_payload, response_object


@pytest.mark.parametrize(
    "provider_id,key,owners",
    [
        ("nvidia_nim", "NVIDIA_NIM_API_KEY", "NVIDIA NIM"),
        ("opencode_go", "OPENCODE_API_KEY", "OpenCode Zen and OpenCode Go"),
        ("zai_api", "ZAI_API_KEY", "Z.ai Coding Plan and Z.ai API"),
    ],
)
def test_saved_unverified_notice_names_the_credential_owners(
    page: Page,
    admin_base_url: str,
    monkeypatch: pytest.MonkeyPatch,
    provider_id: str,
    key: str,
    owners: str,
) -> None:
    monkeypatch.setattr(
        "free_claude_code.runtime.application.check_credentials", check_credentials
    )
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    dialog = open_provider(page, provider_id)
    api_key_input(page, key).fill("e2e-saved-unverified")
    dialog.get_by_role("button", name="Save", exact=True).click()
    message = f"Key saved. Automatic verification is unavailable for {owners}."
    expect(dialog).to_be_visible()
    expect(dialog.get_by_text(message, exact=True)).to_be_visible()
    expect(page.locator("#messageArea")).to_contain_text(message)
    expect(page.locator("#dirtyState")).to_have_text("No changes")


@pytest.mark.parametrize("provider_edit", [False, True], ids=["setting", "provider"])
def test_reload_warns_only_for_unsaved_edits(
    page: Page, admin_base_url: str, provider_edit: bool
) -> None:
    dialogs: list[str] = []

    def accept_dialog(dialog: Dialog) -> None:
        dialogs.append(dialog.type)
        dialog.accept()

    page.on("dialog", accept_dialog)
    _ = page.goto(f"{admin_base_url}/admin")
    for discard in (False, True):
        dialogs.clear()
        if provider_edit:
            _ = open_provider(page, "mistral")
            api_key_input(page, "MISTRAL_API_KEY").fill("unsaved-test-key")
            if discard:
                close_provider(page)
        else:
            field = page.locator("#field-PROVIDER_MAX_CONCURRENCY")
            field.click()
            original = field.input_value()
            field.fill("27")
            if discard:
                field.fill(original)
        _ = page.reload()
        assert dialogs == ([] if discard else ["beforeunload"])


def test_apply_is_the_only_config_action_and_retains_invalid_edits(
    page: Page,
    admin_base_url: str,
) -> None:
    config_mutations: list[tuple[str, str]] = []

    def record_config_mutation(method: str, url: str) -> None:
        if "/admin/api/config/" in url:
            config_mutations.append((method, url.rsplit("/", maxsplit=1)[-1]))

    page.on(
        "request",
        lambda request: record_config_mutation(request.method, request.url),
    )
    page.emulate_media(reduced_motion="reduce")
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")

    expect(page.get_by_role("button", name="Validate", exact=True)).to_have_count(0)
    apply_button = page.get_by_role("button", name="Apply", exact=True)
    expect(apply_button).to_be_disabled()

    runtime_section = page.locator("#section-runtime")
    concurrency_input = runtime_section.locator("#field-PROVIDER_MAX_CONCURRENCY")
    concurrency_input.fill("0")
    expect(page.locator("#dirtyState")).to_have_text("1 unsaved change")
    expect(apply_button).to_be_enabled()

    apply_button.click()

    expect(page.locator("#messageArea")).to_contain_text("PROVIDER_MAX_CONCURRENCY")
    expect(concurrency_input).to_have_value("0")
    expect(page.locator("#dirtyState")).to_have_text("1 unsaved change")
    expect(apply_button).to_be_enabled()
    assert config_mutations == [("POST", "apply")]


def test_key_rejection_retains_edits_and_restores_focus(
    page: Page, admin_base_url: str
) -> None:
    request_count = 0

    def reject_key(route: Route) -> None:
        nonlocal request_count
        request_count += 1
        expect(page.locator("#messageArea")).to_have_text("Checking API keys…")
        expect(page.locator("#view-providers")).to_have_attribute("inert", "")
        expect(page.locator("#applyButton")).to_be_disabled()
        submitted = request_object(route.request)
        values = object_payload(submitted["values"])
        assert set(values) == {"MISTRAL_API_KEY"}
        assert object_payload(values["MISTRAL_API_KEY"])["entries"] == [
            {"value": "bad-key"}
        ]
        route.fulfill(
            json={
                "applied": False,
                "errors": ["Rejected key"],
                "credential_checks": [
                    {
                        "index": 0,
                        "key": "MISTRAL_API_KEY",
                        "status": "rejected",
                        "message": "Check this API key.",
                    }
                ],
            }
        )

    _ = page.route("**/admin/api/config/apply", reject_key)
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    page.get_by_role("button", name="Model Config", exact=True).click()
    other = page.locator("#field-MODEL_SONNET")
    other.fill("open_router/other-edit")
    page.get_by_role("button", name="Providers", exact=True).click()
    _ = open_provider(page, "mistral")
    key = api_key_input(page, "MISTRAL_API_KEY")
    key.fill("bad-key")
    with page.expect_response("**/admin/api/config/apply"):
        page.get_by_role("button", name="Save", exact=True).click()
    expect(key).to_be_focused()
    expect(key).to_have_attribute("aria-invalid", "true")
    expect(page.locator("#field-MISTRAL_API_KEY-1-result")).to_have_text(
        "Check this API key."
    )
    assert request_count == 1
    expect(key).to_have_value("bad-key")
    expect(other).to_have_value("open_router/other-edit")
    expect(page.locator("#dirtyState")).to_have_text("1 unsaved change")
    key.fill("corrected")
    expect(page.locator("#field-MISTRAL_API_KEY-1-result")).to_be_hidden()
    expect(page.locator("#saveProvider")).to_be_enabled()
    close_provider(page)
    _ = open_provider(page, "open_router")
    expect(page.locator("#field-OPENROUTER_API_KEY")).to_be_disabled()


@pytest.mark.parametrize("restart", [False, True])
def test_unverified_warning_survives_apply(
    page: Page, admin_base_url: str, restart: bool
) -> None:
    availability: list[Route] = []
    _ = page.route(
        "**/admin/api/providers/lmstudio/local-status",
        lambda route: availability.append(route),
    )
    _ = page.route(
        "**/admin/api/config/apply",
        lambda route: route.fulfill(
            json={
                "applied": True,
                "restart": {
                    "required": restart,
                    "automatic": restart,
                    "admin_url": "/admin",
                    "instance_id": "old-server",
                },
                "credential_checks": [
                    {
                        "index": 0,
                        "key": "NVIDIA_NIM_API_KEY",
                        "status": "unverified",
                        "message": "Verification unavailable.",
                    }
                ],
            }
        ),
    )
    _ = page.route(
        "**/admin/api/status",
        lambda route: route.fulfill(
            json={"status": "running", "instance_id": "new-server"}
        ),
    )
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    _ = open_provider(page, "nvidia_nim")
    api_key_input(page, "NVIDIA_NIM_API_KEY").fill("new-key")
    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.locator("#messageArea")).to_contain_text(
        "Key saved. Verification unavailable."
    )
    expect(page.locator("#dirtyState")).to_have_text("No changes")
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_enabled()
    expect(page.locator("#applyButton")).to_have_text("Apply")
    expect(page.locator("#messageArea")).to_contain_text("Verification unavailable.")

    current = page.locator('[data-provider-check-result="lmstudio"]')
    with page.expect_response(
        "**/admin/api/providers/lmstudio/local-status"
    ) as response:
        old = availability.pop(0)
        if restart:
            old.fulfill(status=503, json={"detail": "Old check failed"})
        else:
            payload = response_object(old.fetch())
            payload.update(
                status="offline", label="Offline", message="Old availability result"
            )
            old.fulfill(json=payload)
    response.value.finished()
    page.evaluate("() => new Promise(requestAnimationFrame)")
    expect(current).to_be_hidden()

    if restart:
        availability.pop().fulfill(status=503, json={"detail": "New check failed"})
        expect(current).to_have_text("Availability check failed. Use Test to retry.")
    else:
        availability.pop().continue_()
        expect(current).to_have_text("Reachable: http://localhost:1234/v1")
    expect(page.locator("#messageArea")).to_contain_text("Verification unavailable.")
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_enabled()


def test_apply_network_error_unlocks_form_and_keeps_edits(
    page: Page, admin_base_url: str
) -> None:
    _ = page.route("**/admin/api/config/apply", lambda route: route.abort())
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    _ = open_provider(page, "nvidia_nim")
    key = api_key_input(page, "NVIDIA_NIM_API_KEY")
    key.fill("unsaved-key")
    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.locator("#messageArea")).to_contain_text("Could not apply settings")
    expect(key).to_have_value("unsaved-key")
    expect(key).to_be_editable()
    expect(page.locator("#saveProvider")).to_be_disabled()


def test_restart_waits_for_a_new_running_server(
    page: Page, admin_base_url: str
) -> None:
    status = {"status": "running", "instance_id": "old-server"}
    status_url = f"{admin_base_url}/admin/api/status"
    _ = page.route(
        "**/admin/api/config/apply",
        lambda route: route.fulfill(
            json={
                "applied": True,
                "restart": {
                    "required": True,
                    "automatic": True,
                    "admin_url": "/admin",
                    "fields": ["NVIDIA_NIM_API_KEY"],
                    "instance_id": "old-server",
                },
                "credential_checks": [],
            }
        ),
    )
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    page.wait_for_function("!state.startupRequest && !state.startupTimer").dispose()
    _ = page.route(status_url, lambda route: route.fulfill(json=status))
    _ = open_provider(page, "nvidia_nim")
    api_key_input(page, "NVIDIA_NIM_API_KEY").fill("new-key")
    with page.expect_request("**/admin/api/status"):
        page.get_by_role("button", name="Save", exact=True).click()
    expect(page.locator("#applyButton")).to_have_text("Reconnecting…")
    for next_status in (
        {"status": "running", "instance_id": "old-server"},
        {"status": "stopping", "instance_id": "new-server"},
    ):
        with page.expect_response(
            lambda response, expected=next_status: (
                response.url == status_url and response.json() == expected
            )
        ):
            status = next_status
        expect(page.locator("#view-providers")).to_have_attribute("inert", "")
        expect(page.locator("#dirtyState")).to_have_text("Changes saved")
    status = {"status": "running", "instance_id": "new-server"}
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_enabled()
    expect(page.locator("#dirtyState")).to_have_text("No changes")
    expect(page.locator("#messageArea")).to_have_text("Applied")


@pytest.mark.parametrize("failed", [False, True], ids=["pending", "failed"])
def test_provider_save_keeps_unsubmitted_edits_protected(
    page: Page, admin_base_url: str, failed: bool
) -> None:
    dialogs: list[str] = []

    def accept(dialog: Dialog) -> None:
        dialogs.append(dialog.type)
        dialog.accept()

    def handle_save(route: Route) -> None:
        if failed:
            route.fulfill(status=503, json={"detail": "Save unavailable"})

    page.on("dialog", accept)
    _ = page.route("**/admin/api/config/apply", handle_save)
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    if not failed:
        page.locator("#field-PROVIDER_MAX_CONCURRENCY").fill("27")
    _ = open_provider(page, "nvidia_nim")
    api_key_input(page, "NVIDIA_NIM_API_KEY").fill("new-key")
    with page.expect_request("**/admin/api/config/apply") as request:
        page.locator("#saveProvider").click()
    assert set(object_payload(request_object(request.value)["values"])) == {
        "NVIDIA_NIM_API_KEY"
    }
    if failed:
        expect(page.locator("#providerMessage")).to_contain_text("Save unavailable")
    else:
        expect(page.locator("#saveProvider")).to_have_text("Saving…")
    _ = page.reload()
    assert dialogs == ["beforeunload"]


def test_restart_timeout_can_reconnect_without_resubmitting_keys(
    page: Page, admin_base_url: str
) -> None:
    ready = False
    submissions: list[JsonObject] = []

    def apply_result(route: Route) -> None:
        submissions.append(request_object(route.request))
        route.fulfill(
            json={
                "applied": True,
                "restart": {
                    "required": True,
                    "automatic": True,
                    "admin_url": "/admin",
                    "fields": ["NVIDIA_NIM_API_KEY"],
                    "instance_id": "old-server",
                },
                "credential_checks": [
                    {
                        "index": 0,
                        "key": "NVIDIA_NIM_API_KEY",
                        "status": "unverified",
                        "message": "Verification unavailable.",
                    }
                ],
            }
        )

    def status_result(route: Route) -> None:
        if ready:
            route.fulfill(json={"status": "running", "instance_id": "new-server"})
        else:
            route.abort()

    _ = page.route("**/admin/api/config/apply", apply_result)
    _ = page.route("**/admin/api/status", status_result)
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    page.clock.install()
    concurrency = page.locator("#field-PROVIDER_MAX_CONCURRENCY")
    concurrency.fill("27")
    _ = open_provider(page, "nvidia_nim")
    api_key_input(page, "NVIDIA_NIM_API_KEY").fill("new-key")
    with page.expect_request("**/admin/api/status"):
        page.get_by_role("button", name="Save", exact=True).click()
    expect(page.locator("#applyButton")).to_have_text("Reconnecting…")
    page.clock.fast_forward(31_000)
    page.clock.run_for(1_000)
    reconnect = page.get_by_role("button", name="Reconnect", exact=True)
    expect(reconnect).to_be_enabled()
    expect(page.locator("#messageArea")).to_contain_text("Settings were saved")
    expect(page.locator("#messageArea")).to_contain_text("Verification unavailable.")
    expect(page.locator("#view-providers")).to_have_attribute("inert", "")
    expect(page.get_by_role("link", name="Open Admin")).to_have_attribute(
        "href", f"{admin_base_url}/admin"
    )
    with page.expect_event("dialog") as warning:
        page.close(run_before_unload=True)
    assert warning.value.type == "beforeunload"
    warning.value.dismiss()
    ready = True
    reconnect.click()
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_enabled()
    expect(page.locator("#messageArea")).to_contain_text("Verification unavailable.")
    expect(concurrency).to_have_value("27")
    assert len(submissions) == 1
    assert set(object_payload(submissions[0]["values"])) == {"NVIDIA_NIM_API_KEY"}
    assert object_payload(
        object_payload(submissions[0]["values"])["NVIDIA_NIM_API_KEY"]
    )["entries"] == [{"value": "new-key"}]


def test_restart_to_another_local_origin_keeps_the_warning(
    page: Page, admin_base_url: str
) -> None:
    target = admin_base_url.replace("127.0.0.1", "localhost") + "/admin"
    _ = page.route(
        "**/admin/api/config/apply",
        lambda route: route.fulfill(
            json={
                "applied": True,
                "restart": {
                    "required": True,
                    "automatic": True,
                    "admin_url": target,
                    "fields": ["HOST"],
                    "instance_id": "old-server",
                },
                "credential_checks": [
                    {
                        "index": 0,
                        "key": "NVIDIA_NIM_API_KEY",
                        "status": "unverified",
                        "message": "Verification unavailable.",
                    }
                ],
            }
        ),
    )
    _ = page.route(
        "**/admin/api/status",
        lambda route: route.fulfill(
            headers={"Access-Control-Allow-Origin": admin_base_url},
            json={"status": "running", "instance_id": "new-server"},
        ),
    )
    assert_page_loaded(page.goto(f"{admin_base_url}/admin"))
    expect(page.locator("#messageArea")).to_have_text("")
    _ = open_provider(page, "nvidia_nim")
    api_key_input(page, "NVIDIA_NIM_API_KEY").fill("new-key")
    page.get_by_role("button", name="Save", exact=True).click()
    page.wait_for_url(target)
    expect(page.locator('[data-provider="nvidia_nim"]')).to_be_enabled()
    expect(page.locator("#messageArea")).to_contain_text("Verification unavailable.")
    assert "new-key" not in page.url
    assert_page_loaded(page.reload())
    expect(page.locator("#messageArea")).to_have_text("")


@pytest.mark.parametrize("action", ["stay", "leave", "wrong-instance"])
def test_provider_restart_navigation_with_unsaved_settings(
    page: Page, admin_base_url: str, action: str
) -> None:
    origin = admin_base_url.replace("127.0.0.1", "localhost")
    target = f"{admin_base_url}/admin"
    _ = page.route(
        "**/admin/api/config/apply",
        lambda route: route.fulfill(
            json={
                "applied": True,
                "restart": {
                    "required": True,
                    "automatic": True,
                    "admin_url": target,
                    "fields": ["OPENAI_PROXY"],
                    "instance_id": "old-server",
                },
            }
        ),
        times=1,
    )

    def status_result(route: Route) -> None:
        mismatch = action == "wrong-instance" and route.request.url.startswith(
            origin + "/"
        )
        route.fulfill(
            headers={"Access-Control-Allow-Origin": origin},
            json={
                "status": "running",
                "instance_id": "other" if mismatch else "new-server",
            },
        )

    _ = page.route("**/admin/api/status", status_result)
    assert_page_loaded(page.goto(f"{origin}/admin"))
    concurrency = page.locator("#field-PROVIDER_MAX_CONCURRENCY")
    concurrency.fill("27")
    dialog = open_provider(page, "openai")
    dialog.locator("#field-OPENAI_PROXY").fill("http://localhost:8080")
    with page.expect_event("dialog") as warning:
        page.locator("#saveProvider").click()
    assert warning.value.type == "beforeunload"
    if action == "leave":
        warning.value.accept()
        page.wait_for_url(target)
        return
    warning.value.dismiss()
    expect(page).to_have_url(f"{origin}/admin")
    if action == "wrong-instance":
        expect(page.locator("#messageArea")).to_contain_text(
            "not available at this address"
        )
        expect(page.locator("#applyButton")).to_have_text("Reconnect")
        expect(page.locator("#view-providers")).to_have_attribute("inert", "")
        expect(concurrency).to_have_value("27")
        return
    expect(page.locator("#applyButton")).to_have_text("Apply")
    expect(concurrency).to_have_value("27")
    concurrency.fill("28")
    with page.expect_response("**/admin/api/config/apply") as saved:
        page.locator("#applyButton").click()
    assert response_object(saved.value)["applied"] is True
    expect(page.locator("#dirtyState")).to_have_text("No changes")
    expect(concurrency).to_have_value("28")
