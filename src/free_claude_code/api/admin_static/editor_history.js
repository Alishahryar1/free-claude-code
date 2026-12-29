(() => {
  "use strict";

  const endpoint = "/admin/api/environment";
  let api = null;
  let root = null;
  let active = false;
  let initialized = false;
  let loaded = false;
  let sessions = [];
  let projectPath = "";
  let searchText = "";
  let editorFilter = "all";
  let loading = false;
  let error = "";
  let scanRequest = 0;
  let detailRequest = 0;
  let controller = null;
  let activeSession = null;
  let page;
  let refreshButton;
  let searchInput;
  let editorSelect;
  let projectInput;
  let status;
  let summary;
  let groups;
  let dialog;
  let dialogTitle;
  let dialogMeta;
  let dialogStatus;
  let dialogContent;
  let dialogPlans;
  let dialogBack;

  function node(tag, className = "", text = "") {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
  }

  function button(label, className, action) {
    const element = node("button", className, label);
    element.type = "button";
    element.addEventListener("click", action);
    return element;
  }

  function query(path, scope = projectPath) {
    const params = new URLSearchParams();
    if (scope) params.set("project_path", scope);
    const encoded = params.toString();
    return encoded ? `${path}?${encoded}` : path;
  }

  function setStatus(message, kind = "") {
    status.textContent = message;
    status.className = `code-session-status${kind ? ` ${kind}` : ""}`;
  }

  function buildDialog() {
    dialog = node("dialog", "code-session-dialog");
    dialog.setAttribute("aria-labelledby", "codeSessionDialogTitle");
    const header = node("header", "code-session-dialog-header");
    const heading = node("div", "code-session-dialog-heading");
    dialogTitle = node("h2", "", "Editor history");
    dialogTitle.id = "codeSessionDialogTitle";
    dialogMeta = node("p", "code-session-dialog-meta");
    heading.append(dialogTitle, dialogMeta);
    const close = button("Close", "secondary-button", () => dialog.close());
    header.append(heading, close);

    dialogStatus = node("p", "code-session-dialog-status");
    dialogStatus.setAttribute("role", "status");
    dialogPlans = node("div", "code-session-plan-links");
    dialogContent = node("pre", "code-session-dialog-content");
    dialogBack = button("Back to history", "secondary-button", () => {
      if (activeSession) void openHistory(activeSession);
    });
    dialogBack.hidden = true;
    dialog.append(header, dialogStatus, dialogPlans, dialogContent, dialogBack);
    dialog.addEventListener("close", () => {
      detailRequest += 1;
      activeSession = null;
    });
    document.body.append(dialog);
  }

  function buildPage() {
    page = node("div", "code-session-page");

    const header = node("header", "code-session-header");
    const intro = node("div", "code-session-intro");
    intro.append(
      node("p", "code-session-eyebrow", "LOCAL HISTORY"),
      node("h1", "", "Editor History"),
      node(
        "p",
        "code-session-description",
        "Browse read-only conversations saved by your coding editors.",
      ),
    );
    refreshButton = button(
      "Refresh",
      "secondary-button code-session-refresh",
      () => void refresh(),
    );
    refreshButton.setAttribute("aria-label", "Refresh editor histories");
    header.append(intro, refreshButton);

    const toolbar = node("form", "code-session-toolbar");
    toolbar.autocomplete = "off";
    toolbar.setAttribute("data-1p-ignore", "");
    toolbar.setAttribute("data-bwignore", "");
    toolbar.setAttribute("data-form-type", "other");
    const searchField = node("label", "code-session-field");
    searchField.append(node("span", "", "Search histories"));
    searchInput = node("input", "code-session-input");
    searchInput.id = "codeSessionSearch";
    searchInput.type = "search";
    searchInput.placeholder = "Title, editor, or folder";
    searchInput.autocomplete = "off";
    searchInput.setAttribute("data-1p-ignore", "");
    searchInput.setAttribute("data-bwignore", "");
    searchInput.setAttribute("data-form-type", "other");
    searchInput.setAttribute("aria-label", "Search editor histories");
    searchField.append(searchInput);

    const editorField = node("label", "code-session-field");
    editorField.append(node("span", "", "Editor"));
    editorSelect = node("select", "code-session-input");
    editorSelect.id = "codeSessionEditorFilter";
    editorSelect.setAttribute("aria-label", "Filter by editor");
    editorField.append(editorSelect);

    const projectField = node("label", "code-session-field code-session-project");
    projectField.append(node("span", "", "Project folder (optional)"));
    projectInput = node("input", "code-session-input");
    projectInput.id = "codeProjectPath";
    projectInput.type = "text";
    projectInput.placeholder = "/path/to/project";
    projectInput.autocomplete = "off";
    projectInput.spellcheck = false;
    projectInput.setAttribute("data-1p-ignore", "");
    projectInput.setAttribute("data-bwignore", "");
    projectInput.setAttribute("data-form-type", "other");
    projectInput.setAttribute("aria-label", "Project folder");
    projectField.append(projectInput);

    const scan = node("button", "primary-button code-session-scan", "Scan folder");
    scan.type = "submit";
    scan.setAttribute("aria-label", "Scan project folder");
    toolbar.append(searchField, editorField, projectField, scan);
    toolbar.addEventListener("submit", (event) => {
      event.preventDefault();
      projectPath = projectInput.value.trim();
      void refresh();
    });
    searchInput.addEventListener("input", () => {
      searchText = searchInput.value.trim().toLocaleLowerCase();
      renderList();
    });
    editorSelect.addEventListener("change", () => {
      editorFilter = editorSelect.value;
      renderList();
    });

    const listHeader = node("div", "code-session-list-header");
    listHeader.append(
      node("h2", "", "Recent histories"),
      (summary = node("span", "code-session-summary")),
    );
    status = node("p", "code-session-status");
    status.setAttribute("role", "status");
    groups = node("div", "code-session-groups");
    groups.id = "codeSessionGroups";
    page.append(header, toolbar, status, listHeader, groups);
    root.replaceChildren(page);
    buildDialog();
    render();
  }

  function editorOptions() {
    const names = new Map(
      sessions.map((session) => [
        session.editor_id,
        session.editor_name || session.editor_id,
      ]),
    );
    return [...names.entries()].sort((left, right) =>
      left[1].localeCompare(right[1]),
    );
  }

  function filteredSessions() {
    return sessions.filter((session) => {
      if (editorFilter !== "all" && session.editor_id !== editorFilter)
        return false;
      const content = [
        session.title,
        session.editor_name,
        session.cwd,
        session.source_path,
        session.prompt_editor,
      ]
        .filter(Boolean)
        .join(" ")
        .toLocaleLowerCase();
      return !searchText || content.includes(searchText);
    });
  }

  function formatDate(value) {
    if (!Number.isFinite(value) || value <= 0) return "Date unavailable";
    return new Date(value).toLocaleString();
  }

  function renderEditorFilter() {
    const current = editorFilter;
    editorSelect.replaceChildren(new Option("All editors", "all"));
    editorOptions().forEach(([id, name]) => {
      editorSelect.add(new Option(name, id));
    });
    editorSelect.value = [...editorSelect.options].some(
      (option) => option.value === current,
    )
      ? current
      : "all";
    editorFilter = editorSelect.value;
  }

  function renderList() {
    if (!groups) return;
    renderEditorFilter();
    const visible = filteredSessions();
    const editorCount = new Set(visible.map((session) => session.editor_id)).size;
    const historyCount =
      visible.length === 1 ? "1 history" : `${visible.length} histories`;
    summary.textContent = `${historyCount} · ${editorCount} editor${editorCount === 1 ? "" : "s"}`;
    groups.replaceChildren();

    if (!visible.length) {
      const empty = node(
        "div",
        "code-session-empty",
        loading
          ? "Scanning local editor histories…"
          : error
            ? "Histories could not be loaded. Refresh to try again."
            : searchText || editorFilter !== "all"
              ? "No histories match these filters."
              : "No local editor histories were found.",
      );
      groups.append(empty);
      return;
    }

    const editorGroups = new Map();
    visible.forEach((session) => {
      const list = editorGroups.get(session.editor_id) || [];
      list.push(session);
      editorGroups.set(session.editor_id, list);
    });
    for (const [editorId, entries] of editorGroups) {
      const section = node("section", "code-session-editor-group");
      section.dataset.editor = editorId;
      const heading = node("header", "code-session-group-header");
      heading.append(
        node("h3", "", entries[0].editor_name || editorId),
        node(
          "span",
          "code-session-group-count",
          `${entries.length} session${entries.length === 1 ? "" : "s"}`,
        ),
      );
      const cards = node("div", "code-session-card-grid");
      entries.forEach((session) => cards.append(renderCard(session)));
      section.append(heading, cards);
      groups.append(section);
    }
  }

  function renderCard(session) {
    const card = node("article", "code-session-card");
    const content = node("div", "code-session-card-content");
    content.append(
      node(
        "h4",
        "",
        session.title || `${session.editor_name || "Editor"} session`,
      ),
      node(
        "p",
        "code-session-location",
        session.cwd || session.source_path || "Workspace unavailable",
      ),
    );
    const metadata = node("div", "code-session-card-meta");
    metadata.append(
      node("span", "", "Read only"),
      node("time", "", formatDate(session.updated_at)),
    );
    const action = button(
      "View history",
      "secondary-button",
      () => void openHistory(session),
    );
    action.setAttribute(
      "aria-label",
      `View history: ${session.title || session.editor_name || "editor session"}`,
    );
    card.append(content, metadata, action);
    return card;
  }

  function render() {
    if (!page) return;
    refreshButton.disabled = loading;
    refreshButton.textContent = loading ? "Scanning…" : "Refresh";
    if (loading) setStatus("Scanning local editor histories…", "loading");
    else if (error) setStatus(error, "error");
    else if (loaded)
      setStatus("History is read only and remains in each editor’s local storage.");
    renderList();
  }

  async function refresh() {
    if (!api || !active) return false;
    controller?.abort();
    const request = ++scanRequest;
    controller = new AbortController();
    loading = true;
    error = "";
    render();
    try {
      const result = await api(query(`${endpoint}/sessions`), {
        signal: controller.signal,
      });
      if (request !== scanRequest) return false;
      sessions = Array.isArray(result.sessions) ? result.sessions : [];
      loaded = true;
      return true;
    } catch (reason) {
      if (request !== scanRequest || reason.name === "AbortError") return false;
      error = `Could not scan local editor histories: ${reason.message}`;
      return false;
    } finally {
      if (request === scanRequest) {
        loading = false;
        controller = null;
        render();
      }
    }
  }

  function showDialogStatus(message, kind = "") {
    dialogStatus.textContent = message;
    dialogStatus.className = `code-session-dialog-status${kind ? ` ${kind}` : ""}`;
  }

  async function openHistory(session) {
    if (!api) return;
    const request = ++detailRequest;
    activeSession = session;
    dialogTitle.textContent = session.title || `${session.editor_name} history`;
    dialogMeta.textContent = `${session.editor_name} · Read only · ${session.source_path || ""}`;
    dialogContent.textContent = "";
    dialogPlans.replaceChildren();
    dialogBack.hidden = true;
    showDialogStatus("Loading local history…", "loading");
    if (!dialog.open) dialog.showModal();
    try {
      const result = await api(
        query(`${endpoint}/sessions/${encodeURIComponent(session.id)}`),
      );
      if (request !== detailRequest || !dialog.open) return;
      dialogTitle.textContent = result.title || `${result.editor_name} history`;
      dialogMeta.textContent = `${result.editor_name} · Read only · ${result.source_path || ""}`;
      dialogContent.textContent = result.content || "";
      showDialogStatus(
        result.message || (result.content ? "History loaded from local storage." : "This history has no readable content."),
        result.message ? "error" : "",
      );
      (result.plans || []).forEach((plan) => {
        const link = button(
          `View plan: ${plan.name || "plan"}`,
          "secondary-button",
          () => void openPlan(plan, result),
        );
        dialogPlans.append(link);
      });
    } catch (reason) {
      if (request !== detailRequest || !dialog.open) return;
      showDialogStatus(
        `Could not open this history: ${reason.message}`,
        "error",
      );
    }
  }

  async function openPlan(plan, session) {
    if (!api) return;
    const request = ++detailRequest;
    dialogTitle.textContent = plan.name || "Project plan";
    dialogMeta.textContent = `Read only · ${plan.location || ""}`;
    dialogContent.textContent = "";
    dialogBack.hidden = false;
    showDialogStatus("Loading project plan…", "loading");
    try {
      const scope = session.cwd || projectPath;
      const result = await api(
        query(
          `${endpoint}/plans/${encodeURIComponent(plan.id)}`,
          scope,
        ),
      );
      if (request !== detailRequest || !dialog.open) return;
      dialogContent.textContent = result.content || "";
      showDialogStatus(
        result.message || "Plan loaded from local storage.",
        result.message ? "error" : "",
      );
    } catch (reason) {
      if (request !== detailRequest || !dialog.open) return;
      showDialogStatus(`Could not open this plan: ${reason.message}`, "error");
    }
  }

  function initializePage() {
    if (!initialized) {
      initialized = true;
      root = document.getElementById("editorHistoryRoot");
      buildPage();
    }
  }

  function initialize(client) {
    api = client;
    if (active) initializePage();
    if (active && !loaded) void refresh();
  }

  function activate(path) {
    const wasActive = active;
    active = true;
    const sessionRoute = /^\/admin\/editor-history\/[^/]+$/.test(path);
    if (sessionRoute) history.replaceState({}, "", "/admin/editor-history");
    if (api) {
      initializePage();
      if (!wasActive || !loaded) void refresh();
    }
  }

  function deactivate() {
    active = false;
    controller?.abort();
    scanRequest += 1;
    loading = false;
    if (dialog?.open) dialog.close();
  }

  window.EditorHistory = {
    initialize,
    activate,
    deactivate,
    refresh,
  };
})();
