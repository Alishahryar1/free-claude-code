(() => {
  "use strict";
  const base = "/admin/api/routing";
  const POLL_MS = 3000;
  const KPI_REFRESH_POLLS = 20;
  const MAX_TAIL = 50;
  let root = null;
  let active = false;
  let timer = null;
  let offset = null;
  let since = storedSince();
  let tailList = null;
  let pollsSinceFull = 0;
  let sortKey = "requests";
  let sortDesc = true;
  let sessionFilter = "";
  let lastSummary = null;

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function card(label, value, note) {
    const node = el("article", undefined, "provider-strip");
    node.append(el("p", label, "section-heading"), el("h3", value));
    if (note) node.append(el("p", note));
    return node;
  }

  function humanizeInt(value) {
    const n = Number(value || 0);
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
    if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
    return String(n);
  }

  function humanizeMs(value) {
    const n = Number(value || 0);
    return n >= 1000 ? `${(n / 1000).toFixed(1)} s` : `${Math.round(n)} ms`;
  }

  function storedSince() {
    try {
      const saved = sessionStorage.getItem("fcc.routing.since");
      if (saved === "24h" || saved === "7d" || saved === "30d") return saved;
    } catch (error) {
      /* private mode or blocked storage */
    }
    return "24h";
  }

  function rememberSince(value) {
    try {
      sessionStorage.setItem("fcc.routing.since", value);
    } catch (error) {
      /* ignore */
    }
  }

  function usd(value) {
    return `$${Number(value || 0).toFixed(4)}`;
  }

  function costValue(cost, key) {
    if (cost && cost.prices_configured === false) return "not set";
    return usd(cost && cost[key]);
  }

  function message(text, className) {
    if (root) root.replaceChildren(el("p", text, className));
    tailList = null;
  }

  function renderSummary(summary) {
    const wrap = el("div", undefined, "provider-grid");
    const mix = summary.tier_mix || {};
    wrap.append(
      card("Requests", String(summary.window.records), `${summary.window.since} window`),
      card(
        "Tiers",
        `L ${mix.light || 0} · S ${mix.standard || 0} · H ${mix.heavy || 0}`
      ),
      card("Escalations", `${((summary.escalation_rate || 0) * 100).toFixed(1)}%`),
      card("Avg latency", humanizeMs(summary.avg_latency_ms)),
      card(
        "Est. cost",
        costValue(summary.cost, "estimated_usd"),
        summary.cost && summary.cost.prices_configured === false
          ? "set AUTO_ROUTING_PRICES"
          : summary.cost
            ? `${summary.cost.priced_by_model} by model, ${summary.cost.priced_by_tier} by tier`
            : ""
      ),
      card("Saved vs HEAVY", costValue(summary.cost, "saved_usd"))
    );
    return wrap;
  }

  const COLUMNS = [
    ["model", "Model"],
    ["requests", "Requests"],
    ["tiers", "Tiers"],
    ["input_tokens", "Tokens"],
    ["usd_per_1m_input", "$/1M input"],
    ["price_source", "Price"],
  ];

  function sortModels(models) {
    const copy = [...models];
    copy.sort((a, b) => {
      let left = a[sortKey];
      let right = b[sortKey];
      if (sortKey === "tiers") {
        left = Object.keys(left || {}).join(",");
        right = Object.keys(right || {}).join(",");
      }
      if (typeof left === "number" || typeof right === "number") {
        left = Number(left || 0);
        right = Number(right || 0);
      } else {
        left = String(left || "");
        right = String(right || "");
      }
      if (left < right) return sortDesc ? 1 : -1;
      if (left > right) return sortDesc ? -1 : 1;
      return 0;
    });
    return copy;
  }

  function renderModels(summary) {
    const table = el("table");
    table.style.width = "100%";
    table.style.borderCollapse = "collapse";
    table.style.fontSize = "12px";
    table.style.display = "block";
    table.style.overflowX = "auto";
    const head = table.createTHead().insertRow();
    for (const [key, label] of COLUMNS) {
      const th = el("th", label);
      th.style.cursor = "pointer";
      th.style.textAlign = "left";
      th.style.padding = "6px 8px";
      th.style.whiteSpace = "nowrap";
      th.style.borderBottom = "1px solid var(--line-strong)";
      if (key === sortKey) {
        th.setAttribute("aria-sort", sortDesc ? "descending" : "ascending");
        th.textContent = `${label} ${sortDesc ? "\u2193" : "\u2191"}`;
      }
      th.addEventListener("click", () => {
        if (sortKey === key) sortDesc = !sortDesc;
        else {
          sortKey = key;
          sortDesc = true;
        }
        if (lastSummary) {
          const fresh = renderModels(lastSummary);
          table.replaceWith(fresh);
        }
      });
      head.appendChild(th);
    }
    const body = table.createTBody();
    const pricesSet = !!(summary.cost && summary.cost.prices_configured !== false);
    const names = summary.display_names || {};
    for (const row of sortModels(summary.models || [])) {
      const tr = body.insertRow();
      const label = names[row.model] || row.model;
      const modelCell = el("td", label);
      modelCell.title = row.model;
      modelCell.style.padding = "6px 8px";
      modelCell.style.maxWidth = "220px";
      modelCell.style.overflow = "hidden";
      modelCell.style.textOverflow = "ellipsis";
      modelCell.style.whiteSpace = "nowrap";
      tr.appendChild(modelCell);
      for (const value of [
        humanizeInt(row.requests),
        Object.keys(row.tiers || {}).sort().join(", "),
        humanizeInt(row.input_tokens),
      ]) {
        const cell = el("td", value);
        cell.style.padding = "6px 8px";
        cell.style.whiteSpace = "nowrap";
        tr.appendChild(cell);
      }
      for (const value of [
        row.usd_per_1m_input == null || !pricesSet
          ? "n/a"
          : `$${row.usd_per_1m_input}`,
        row.price_source,
      ]) {
        const cell = el("td", value);
        cell.style.padding = "6px 8px";
        cell.style.whiteSpace = "nowrap";
        tr.appendChild(cell);
      }
    }
    return table;
  }

  function tailItem(row, names) {
    const label = (names && names[row.model]) || row.model;
    const item = el(
      "li",
      `${row.ts} · ${row.served} · ${label} · ${(row.reasons || []).join(", ")}`
    );
    item.title = row.model;
    return item;
  }

  function trimTail() {
    if (!tailList) return;
    while (tailList.children.length > MAX_TAIL) tailList.firstElementChild.remove();
  }

  function appendTail(rows, names) {
    if (!tailList || !rows || !rows.length) return;
    for (const row of rows) tailList.appendChild(tailItem(row, names));
    trimTail();
  }

  function windowPicker() {
    const wrap = el("div", undefined, "integration-actions");
    for (const label of ["24h", "7d", "30d"]) {
      const button = el("button", label, "secondary-button");
      button.type = "button";
      const activeWindow = label === since;
      if (activeWindow) button.classList.add("primary-button");
      button.setAttribute("aria-pressed", String(activeWindow));
      button.addEventListener("click", () => {
        if (since === label) return;
        since = label;
        rememberSince(label);
        offset = null;
        pollsSinceFull = 0;
        void loadFull();
        schedule();
      });
      wrap.appendChild(button);
    }
    return wrap;
  }

  function sessionPicker(summary) {
    const sessions = summary.sessions || [];
    if (!sessions.length) return null;
    const select = el("select");
    select.setAttribute("aria-label", "Filter by session");
    select.append(el("option", "All sessions"));
    select.firstElementChild.value = "";
    for (const id of sessions) {
      const option = el("option", id);
      option.value = id;
      select.append(option);
    }
    select.value = sessionFilter;
    select.addEventListener("change", () => {
      sessionFilter = select.value;
      offset = null;
      pollsSinceFull = 0;
      void loadFull();
      schedule();
    });
    const wrap = el("div", undefined, "integration-actions");
    wrap.append(select);
    return wrap;
  }

  function render(summary) {
    lastSummary = summary;
    if (!root) return;
    root.replaceChildren();
    tailList = null;
    if (summary.window.truncated) {
      root.append(
        el(
          "p",
          "Showing a capped slice of a large log; narrow the window if counts look low.",
          "message-area error"
        )
      );
    }
    const controls = el("div", undefined, "integration-actions");
    controls.append(windowPicker());
    const sessionControl = sessionPicker(summary);
    if (sessionControl) controls.append(sessionControl.firstElementChild);
    const live = el("span", "live", "section-heading live");
    live.style.marginLeft = "auto";
    controls.append(live);
    root.append(controls);
    if (summary.window.records === 0) {
      root.append(
        el(
          "p",
          "No auto-routing traffic in this window. Records appear only when a client selects the `auto` model.",
          "message-area"
        )
      );
      return;
    }
    tailList = el("ol");
    for (const row of summary.tail || [])
      tailList.appendChild(tailItem(row, summary.display_names));
    trimTail();
    root.append(renderSummary(summary), renderModels(summary), tailList);
  }

  function queryParams(extra) {
    const params = new URLSearchParams({ since, ...(extra || {}) });
    if (sessionFilter) params.set("session", sessionFilter);
    return params;
  }

  async function fetchSummary(query) {
    const response = await fetch(`${base}?${query}`);
    if (!response.ok) throw new Error(String(response.status));
    return response.json();
  }

  async function loadFull() {
    try {
      const summary = await fetchSummary(queryParams());
      if (!active) return;
      offset = summary.window.after;
      pollsSinceFull = 0;
      render(summary);
      setLive();
    } catch (error) {
      offset = null;
      message(`Routing data unavailable: ${error}`, "message-area error");
    }
  }

  async function pollTail() {
    if (!active || offset == null) return;
    try {
      const summary = await fetchSummary(
        queryParams({ after: String(offset) })
      );
      if (!active) return;
      offset = summary.window.after;
      if (!tailList && (summary.tail || []).length) await loadFull();
      else appendTail(summary.tail, lastSummary && lastSummary.display_names);
    } catch (error) {
      offset = null;
      message(`Routing data unavailable: ${error}`, "message-area error");
    }
  }

  function setLive() {
    const badge = root && root.querySelector(".live");
    if (badge) badge.textContent = "live";
  }

  function schedule() {
    clearTimeout(timer);
    if (!active || document.hidden) return;
    timer = setTimeout(async () => {
      pollsSinceFull += 1;
      if (offset == null || pollsSinceFull >= KPI_REFRESH_POLLS) await loadFull();
      else await pollTail();
      schedule();
    }, POLL_MS);
  }

  function activate() {
    if (!root) root = document.getElementById("routingRoot");
    active = true;
    offset = null;
    void loadFull();
    schedule();
  }

  function deactivate() {
    active = false;
    clearTimeout(timer);
  }

  document.addEventListener("visibilitychange", () => {
    if (!active) return;
    if (document.visibilityState === "visible") {
      void loadFull();
      schedule();
    } else {
      clearTimeout(timer);
    }
  });

  window.RoutingDashboard = { activate, deactivate };
})();
