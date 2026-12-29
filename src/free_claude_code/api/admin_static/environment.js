(() => {
  "use strict";

  const state = {
    api: null,
    editors: [],
    sessions: [],
    skills: [],
    mcps: [],
    plans: [],
    projectPath: "",
    error: "",
    loading: false,
    initialized: false,
  };

  const byId = (id) => document.getElementById(id);
  let loadFlight = null;
  let loadAgain = false;
  let requestedProjectPath = "";

  function node(tag, text, className) {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    if (className) result.className = className;
    return result;
  }

  function query(path, projectPath = state.projectPath) {
    const params = new URLSearchParams();
    if (projectPath) params.set("project_path", projectPath);
    const search = params.toString();
    return search ? `${path}?${search}` : path;
  }

  function showDetail(
    title,
    meta,
    content,
    message = "",
    artifacts = [],
    artifactProjectPath = state.projectPath,
  ) {
    const dialog = byId("environmentDetailDialog");
    byId("environmentDetailTitle").textContent = title;
    byId("environmentDetailMeta").textContent = meta || "";
    byId("environmentDetailContent").textContent = content || "";
    const artifactContainer = byId("environmentDetailArtifacts");
    artifactContainer.replaceChildren();
    artifacts.forEach((artifact) => {
      const button = node(
        "button",
        `View plan: ${artifact.name || "plan"}`,
        "secondary-button",
      );
      button.type = "button";
      button.addEventListener("click", () =>
        void showPlan(artifact, artifactProjectPath),
      );
      artifactContainer.append(button);
    });
    const messageNode = byId("environmentDetailMessage");
    messageNode.textContent = message;
    messageNode.hidden = !message;
    if (!dialog.open) dialog.showModal();
  }

  async function showSession(session) {
    if (!state.api) return;
    const status = byId("environmentStatus");
    try {
      const path = `/admin/api/environment/sessions/${encodeURIComponent(session.id)}`;
      const detailProjectPath =
        session.editor_id === "aider" ? state.projectPath : "";
      const result = await state.api(query(path, detailProjectPath));
      showDetail(
        result.title || `${result.editor_name} session`,
        `${result.editor_name} · Read-only · ${result.source_path || ""}`,
        result.content,
        result.message || "",
        result.plans || [],
        detailProjectPath || result.cwd || "",
      );
    } catch (error) {
      const message = `Could not open this editor history: ${error.message}`;
      status.textContent = message;
      status.classList.add("error");
      showDetail(
        `${session.editor_name} history`,
        `Read-only local history · ${session.source_path || ""}`,
        "",
        message,
      );
    }
  }

  async function showPlan(plan, projectPath = state.projectPath) {
    if (!state.api) return;
    const path = `/admin/api/environment/plans/${encodeURIComponent(plan.id)}`;
    try {
      const result = await state.api(query(path, projectPath));
      showDetail(
        result.name || "Project plan",
        `Read-only project plan · ${result.location || ""}`,
        result.content,
        result.message || "",
      );
    } catch (error) {
      const message = `Could not open this plan: ${error.message}`;
      const status = byId("environmentStatus");
      status.textContent = message;
      status.classList.add("error");
      showDetail(
        plan.name || "Project plan",
        `Read-only project plan · ${plan.location || ""}`,
        "",
        message,
      );
    }
  }

  function renderEditors() {
    const container = byId("environmentEditors");
    if (!container) return;
    container.replaceChildren();
    const counts = new Map();
    state.sessions.forEach((session) => {
      counts.set(
        session.editor_id,
        (counts.get(session.editor_id) || 0) + 1,
      );
    });
    state.editors.forEach((editor) => {
      const card = node("article", undefined, "environment-editor-card");
      const heading = node("div", undefined, "environment-editor-heading");
      heading.append(
        node("strong", editor.name),
        node(
          "span",
          editor.installed ? "Detected" : "Not detected",
          editor.installed ? "environment-state ready" : "environment-state",
        ),
      );
      card.append(
        heading,
        node(
          "p",
          `${counts.get(editor.id) || 0} local session${counts.get(editor.id) === 1 ? "" : "s"} · read-only`,
        ),
      );
      container.append(card);
    });
  }

  function renderSessionGroups(container, onOpen = showSession, filter = "") {
    if (!container) return;
    container.replaceChildren();
    if (state.error) {
      const error = node(
        "p",
        `Could not scan local editor histories: ${state.error}`,
        "message-area error",
      );
      error.setAttribute("role", "alert");
      container.append(error);
    }
    const normalized = filter.trim().toLocaleLowerCase();
    const sessions = state.sessions.filter((session) => {
      const value = [
        session.title,
        session.editor_name,
        session.cwd,
        session.source_path,
      ]
        .filter(Boolean)
        .join(" ")
        .toLocaleLowerCase();
      return !normalized || value.includes(normalized);
    });
    const groups = new Map();
    sessions.forEach((session) => {
      const group = groups.get(session.editor_id) || [];
      group.push(session);
      groups.set(session.editor_id, group);
    });
    if (!groups.size) {
      container.append(
        node(
          "p",
          state.loading
            ? "Scanning local editor histories…"
            : state.error
              ? "History results are unavailable. Select Refresh histories to retry."
              : "No local editor histories were found in supported locations.",
          "environment-empty",
        ),
      );
      return;
    }
    for (const [editorId, entries] of groups) {
      const editorName = entries[0].editor_name;
      const group = node("section", undefined, "environment-session-group");
      group.append(
        node(
          "h4",
          `${editorName} · ${entries.length} read-only session${entries.length === 1 ? "" : "s"}`,
        ),
      );
      entries.forEach((session) => {
        const card = node("article", undefined, "environment-session-card");
        const info = node("div");
        info.append(
          node("strong", session.title || `${editorName} session`),
          node("span", session.cwd || session.source_path || "", "muted"),
        );
        const button = node("button", "View history", "secondary-button");
        button.type = "button";
        button.addEventListener("click", () => void onOpen(session));
        card.append(info, button);
        group.append(card);
      });
      group.dataset.editor = editorId;
      container.append(group);
    }
  }

  function renderInventoryList(container, entries, kind) {
    container.replaceChildren();
    if (!entries.length) {
      container.append(
        node(
          "p",
          `No supported ${kind} metadata was found.`,
          "environment-empty",
        ),
      );
      return;
    }
    entries.forEach((entry) => {
      const item = node("article", undefined, "environment-inventory-item");
      item.append(
        node("strong", entry.name || "Unnamed"),
        node(
          "span",
          [entry.editor_id, entry.scope, entry.transport, entry.command, entry.host]
            .filter(Boolean)
            .join(" · "),
          "environment-meta",
        ),
      );
      if (entry.description)
        item.append(node("p", entry.description, "environment-description"));
      if (entry.location)
        item.append(node("span", entry.location, "environment-location"));
      container.append(item);
    });
  }

  function renderPlans() {
    const container = byId("environmentPlans");
    if (!container) return;
    container.replaceChildren();
    if (!state.projectPath) {
      container.append(
        node("p", "Choose a project folder to discover plan files.", "environment-empty"),
      );
      return;
    }
    if (!state.plans.length) {
      container.append(
        node("p", "No plan files were found in supported project locations.", "environment-empty"),
      );
      return;
    }
    state.plans.forEach((plan) => {
      const item = node("article", undefined, "environment-inventory-item");
      const name = node("strong", plan.name || "Plan");
      const location = node("span", plan.location || "", "environment-location");
      const button = node("button", "View plan", "secondary-button");
      button.type = "button";
      button.addEventListener("click", () => void showPlan(plan));
      item.append(name, location, button);
      container.append(item);
    });
  }

  function render() {
    renderEditors();
    renderSessionGroups(byId("environmentSessions"));
    renderInventoryList(byId("environmentSkills"), state.skills, "skills");
    renderInventoryList(byId("environmentMcps"), state.mcps, "MCP server");
    renderPlans();
  }

  function load(projectPath = state.projectPath, force = false) {
    if (!state.api) return Promise.resolve(false);
    if (loadFlight) {
      if (force) {
        requestedProjectPath = projectPath;
        loadAgain = true;
      }
      return loadFlight;
    }
    requestedProjectPath = projectPath;
    loadAgain = true;
    loadFlight = (async () => {
      let succeeded = true;
      while (loadAgain) {
        loadAgain = false;
        state.projectPath = requestedProjectPath.trim();
        state.loading = true;
        state.error = "";
        const status = byId("environmentStatus");
        status.textContent = "Scanning local metadata…";
        status.classList.remove("error");
        render();
        document.dispatchEvent(new CustomEvent("fcc-editor-sessions-updated"));
        try {
          const [environment, histories] = await Promise.all([
            state.api(query("/admin/api/environment")),
            state.api(query("/admin/api/environment/sessions")),
          ]);
          state.editors = environment.editors || [];
          state.sessions = histories.sessions || [];
          state.skills = environment.skills || [];
          state.mcps = environment.mcp_servers || [];
          state.plans = environment.plans || [];
          state.error = "";
          status.textContent = environment.warnings?.length
            ? `Scan complete with ${environment.warnings.length} unreadable source${environment.warnings.length === 1 ? "" : "s"}: ${environment.warnings.join(" ")}`
            : "Local read-only scan complete. History and plan contents are only read when opened.";
          succeeded = true;
        } catch (error) {
          state.error = error.message;
          status.textContent = `Could not scan local editor data: ${error.message}`;
          status.classList.add("error");
          succeeded = false;
        } finally {
          state.loading = false;
          render();
          document.dispatchEvent(new CustomEvent("fcc-editor-sessions-updated"));
        }
      }
      return succeeded;
    })().finally(() => {
      loadFlight = null;
    });
    return loadFlight;
  }

  function initialize(client) {
    state.api = client;
    if (state.initialized) return;
    state.initialized = true;
    byId("refreshEnvironment").addEventListener("click", () => {
      void load(byId("environmentProjectPath").value);
    });
    byId("scanProjectEnvironment").addEventListener("click", () => {
      void load(byId("environmentProjectPath").value);
    });
    byId("closeEnvironmentDetail").addEventListener("click", () => {
      byId("environmentDetailDialog").close();
    });
    byId("environmentProjectPath").addEventListener("keydown", (event) => {
      if (event.key === "Enter") void load(event.currentTarget.value);
    });
    if (!byId("view-environment")?.hidden)
      void load(byId("environmentProjectPath").value);
  }

  window.EditorEnvironment = {
    initialize,
    activate() {
      return load(byId("environmentProjectPath").value);
    },
    refresh() {
      return load(byId("environmentProjectPath").value, true);
    },
    mountSessions(container, filter) {
      renderSessionGroups(container, showSession, filter);
    },
    showSession,
  };
})();
