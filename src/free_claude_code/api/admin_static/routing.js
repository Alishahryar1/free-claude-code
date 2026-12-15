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
  let since = "24h";
  let tailList = null;
  let pollsSinceFull = 0;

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
      card("Avg latency", `${Math.round(summary.avg_latency_ms || 0)} ms`),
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

  function renderModels(summary) {
    const table = el("table");
    const head = table.createTHead().insertRow();
    ["Model", "Requests", "Tiers", "Tokens", "$/1M input", "Price"].forEach((h) =>
      head.appendChild(el("th", h))
    );
    const body = table.createTBody();
    const pricesSet = !!(summary.cost && summary.cost.prices_configured !== false);
    for (const row of summary.models || []) {
      const tr = body.insertRow();
      tr.appendChild(el("td", row.model));
      tr.appendChild(el("td", String(row.requests)));
      tr.appendChild(el("td", Object.keys(row.tiers || {}).sort().join(", ")));
      tr.appendChild(el("td", String(row.input_tokens)));
      tr.appendChild(
        el(
          "td",
          row.usd_per_1m_input == null || !pricesSet
            ? "n/a"
            : `$${row.usd_per_1m_input}`
        )
      );
      tr.appendChild(el("td", row.price_source));
    }
    return table;
  }

  function tailItem(row) {
    return el(
      "li",
      `${row.ts} · ${row.served} · ${row.model} · ${(row.reasons || []).join(", ")}`
    );
  }

  function trimTail() {
    if (!tailList) return;
    while (tailList.children.length > MAX_TAIL) tailList.firstElementChild.remove();
  }

  function appendTail(rows) {
    if (!tailList || !rows || !rows.length) return;
    for (const row of rows) tailList.appendChild(tailItem(row));
    trimTail();
  }

  function windowPicker() {
    const wrap = el("div", undefined, "integration-actions");
    for (const label of ["24h", "7d", "30d"]) {
      const button = el("button", label, "secondary-button");
      button.type = "button";
      if (label === since) button.classList.add("primary-button");
      button.addEventListener("click", () => {
        if (since === label) return;
        since = label;
        offset = null;
        pollsSinceFull = 0;
        void loadFull();
        schedule();
      });
      wrap.appendChild(button);
    }
    return wrap;
  }

  function render(summary) {
    if (!root) return;
    root.replaceChildren();
    tailList = null;
    const picker = windowPicker();
    if (summary.window.truncated) {
      root.append(
        picker,
        el(
          "p",
          "Showing a capped slice of a large log; narrow the window if counts look low.",
          "message-area error"
        )
      );
    } else {
      root.append(picker);
    }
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
    for (const row of summary.tail || []) tailList.appendChild(tailItem(row));
    trimTail();
    root.append(renderSummary(summary), renderModels(summary), tailList);
  }

  async function fetchSummary(query) {
    const response = await fetch(`${base}?${query}`);
    if (!response.ok) throw new Error(String(response.status));
    return response.json();
  }

  async function loadFull() {
    try {
      const summary = await fetchSummary(new URLSearchParams({ since }));
      if (!active) return;
      offset = summary.window.after;
      pollsSinceFull = 0;
      render(summary);
    } catch (error) {
      offset = null;
      message(`Routing data unavailable: ${error}`, "message-area error");
    }
  }

  async function pollTail() {
    if (!active || offset == null) return;
    try {
      const query = new URLSearchParams({ since, after: String(offset) });
      const summary = await fetchSummary(query);
      if (!active) return;
      offset = summary.window.after;
      if (!tailList && (summary.tail || []).length) await loadFull();
      else appendTail(summary.tail);
    } catch (error) {
      offset = null;
      message(`Routing data unavailable: ${error}`, "message-area error");
    }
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
