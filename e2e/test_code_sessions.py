import json
import re
from urllib.parse import parse_qs, unquote, urlsplit

from playwright.sync_api import Page, Route, expect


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
    page.route(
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
    page.route(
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
    page.goto(f"{admin_base_url}/admin/code")

    expect(page.get_by_role("heading", name="Code Sessions")).to_be_visible()
    expect(page.locator(".code-session-editor-group")).to_have_count(2)
    expect(page.locator(".code-session-card")).to_have_count(2)
    expect(page.locator(".code-session-status")).to_contain_text("read only")
    expect(page.get_by_role("button", name="Create session")).to_have_count(0)
    expect(page.locator("#codeComposer")).to_have_count(0)

    page.get_by_role("searchbox", name="Search editor histories").fill("release")
    expect(page.locator(".code-session-card")).to_have_count(1)
    expect(page.locator(".code-session-card")).to_contain_text("Review release notes")

    page.get_by_role("searchbox", name="Search editor histories").fill("")
    page.get_by_role("combobox", name="Filter by editor").select_option("codex")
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
    page.route(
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
    page.route(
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
    page.goto(f"{admin_base_url}/admin/code")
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
            fulfill(route, {"sessions": [entry] if scope else []})

    page.route(
        re.compile(r".*/admin/api/environment/sessions(?:\?.*)?$"),
        scan,
    )
    page.goto(f"{admin_base_url}/admin/code")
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
    page.goto(f"{admin_base_url}/admin/code")
    expect(page.locator(".code-session-card")).to_be_visible()

    for width in (1440, 900, 390):
        page.set_viewport_size({"width": width, "height": 900})
        bounds = page.evaluate(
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
        )
        reference = bounds[".code-session-page"]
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
        lambda request: legacy_requests.append(request.url)
        if "/admin/api/code/" in request.url
        else None,
    )
    mock_sessions(page, [])
    page.goto(f"{admin_base_url}/admin/code/legacy-session-id")
    expect(page).to_have_url(re.compile(r".*/admin/code$"))
    expect(page.locator(".code-session-page")).to_be_visible()
    expect(page.locator(".code-session-empty")).to_contain_text(
        "No local editor histories were found"
    )
    assert not legacy_requests
