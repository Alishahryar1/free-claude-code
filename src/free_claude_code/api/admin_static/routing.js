(() => {
  "use strict";
  const base = "/admin/api/routing";
  const POLL_MS = 3000;
  const MAX_TAIL = 50;
  let root = null;
  let active = false;
  let timer = null;
  let offset = null;
  let since = "24h";
  let tailList = null;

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
        usd(summary.cost && summary.cost.estimated_usd),
        summary.cost
          ? `${summary.cost.priced_by_model} by model, ${summary.cost.priced_by_tier} by tier`
          : ""
      ),
      card("Saved vs HEAVY", usd(summary.cost && summary.cost.saved_usd))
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
    for (const row of summary.models || []) {
      const tr = body.insertRow();
      tr.appendChild(el("td", row.model));
      tr.appendChild(el("td", String(row.requests)));
      tr.appendChild(el("td", Object.keys(row.tiers || {}).sort().join(", ")));
      tr.appendChild(el("td", String(row.input_tokens)));
      tr.appendChild(
        el("td", row.usd_per_1m_input == null ? "n/a" : `$${row.usd_per_1m_input}`)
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

  function render(summary) {
    if (!root) return;
    root.replaceChildren();
    tailList = null;
    if (summary.window.truncated) {
      root.append(
        el(
          "p",
          "Showing a capped slice; widen the window or rotate the log.",
          "message-area error"
        )
      );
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
      if (offset == null) await loadFull();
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
