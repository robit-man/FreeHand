/* Private catalog and native overlay inspection. Neither view starts an inference request. */
(() => {
  "use strict";
  const entry = $("memory-panel");
  entry.prepend(icon("branch"));
  const shortId = (id) => id ? id.replace(/^sha256:/, "").slice(0, 12) : "—";
  const number = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 4 }).format;
  const time = (ms) => new Date(ms).toLocaleString();

  function capabilities(target, { binding, workflow, overlay, claimsUnavailable, overlayUnavailable }) {
    const items = el("dl", "memory-capabilities");
    for (const [label, detail] of [
      ["Scoped recall", binding ? binding.model : claimsUnavailable ? "Catalog unavailable" : "Catalog setup required"],
      ["Workflow routing", workflow || "Requires a registered scope"],
      ["Learned overlay", overlay ? `${overlay.ref} · epoch ${overlay.epoch}`
        : overlayUnavailable ? "Overlay unavailable" : "Native store required"],
    ]) items.append(el("dt", "", label), el("dd", "", detail));
    target.replaceChildren(items);
  }

  function claimHistory(target, data) {
    if (!data.binding) {
      target.replaceChildren(el("p", "lede", "Use /memory init in a conversation to create a claim catalog."));
      return;
    }
    const binding = el("p", "memory-binding", data.binding.model);
    binding.title = data.binding.digest;
    const hint = el("p", "lede", "Ollama reads the active claim through constrained decoding. Base weights stay fixed.");
    const list = el("ol", "memory-timeline");
    for (const rev of data.revisions) {
      const card = el("li", "memory-revision");
      card.dataset.active = String(rev.active);
      const title = el("header", "memory-row");
      const state = rev.active ? "Active" : rev.approved ? "Approved" : "Staged";
      title.append(el("strong", "", rev.claim.scope), el("span", "memory-state", state));
      const value = el("div", "memory-value");
      if (rev.before && rev.before.value !== rev.claim.value) {
        value.append(el("del", "", rev.before.value), el("span", "memory-arrow", " → "));
      }
      value.append(el("b", "", rev.claim.value));
      const details = el("details", "memory-details");
      const label = rev.before && rev.before.status !== rev.claim.status
        ? `${rev.before.status} → ${rev.claim.status}` : rev.claim.status;
      details.append(el("summary", "", `${label} · ${shortId(rev.id)}`),
                     el("p", "", `Staged ${time(rev.staged_at)}`));
      if (rev.active) details.append(el("p", "", `Active scope epoch ${rev.epoch}`));
      if (rev.parent) details.append(el("p", "", `Parent ${shortId(rev.parent)}`));
      if (rev.claim.projector) details.append(el("p", "", `Imported projector ${rev.claim.projector}`));
      details.append(el("p", "", rev.claim.source), el("code", "", rev.claim.evidence_digest));
      card.append(title, value, details);
      list.append(card);
    }
    target.replaceChildren(binding, hint, list.childElementCount ? list : el("p", "lede", "No revisions found."));
    if (data.more) target.append(el("p", "lede", "Showing up to 40 revisions. Filter by scope to narrow the view."));
  }

  function overlayDiff(target, { overlay }) {
    if (!overlay) {
      target.replaceChildren(el("p", "lede", "Configure a Neural Commits store to see learned overlay changes here."));
      return;
    }
    const head = el("p", "memory-binding", `${overlay.ref} · epoch ${overlay.epoch} · ${shortId(overlay.head)}`);
    head.title = overlay.head;
    target.replaceChildren(head);
    if (overlay.before) {
      target.append(el("p", "lede", `Compared with ${overlay.transition} ${shortId(overlay.before)}.`));
    }
    if (!overlay.sites.length) target.append(el("p", "lede", "No overlay tensor changes in this comparison."));
    for (const site of overlay.sites) {
      const block = el("section", "memory-site");
      block.append(el("h4", "", `${site.id} · ${site.module}`), el("p", "lede",
        `${site.changed} of ${site.outputs} output coordinates changed · ${Object.keys(site.tensors).join(", ")}`));
      if (site.rows.length) {
        const table = el("table", "memory-deltas");
        const labels = el("tr");
        for (const name of ["Output", "Weight Δ L2", "Bias Δ"]) labels.append(el("th", "", name));
        const heading = el("thead");
        heading.append(labels);
        const body = el("tbody");
        const maxWeight = Math.max(...site.rows.map((row) => row.weight_l2), Number.EPSILON);
        for (const item of site.rows) {
          const row = el("tr");
          const weight = el("td", "memory-magnitude", number(item.weight_l2));
          const bar = el("meter");
          bar.max = maxWeight;
          bar.value = item.weight_l2;
          bar.setAttribute("aria-label", `Output ${item.output} weight change magnitude`);
          weight.append(bar);
          const bias = item.bias_delta;
          const tone = bias > 0 ? "memory-positive" : bias < 0 ? "memory-negative" : "";
          row.append(el("td", "", item.output), weight, el("td", tone, (bias > 0 ? "+" : "") + number(bias)));
          body.append(row);
        }
        table.append(heading, body);
        block.append(table);
        if (site.changed > site.rows.length) block.append(el("p", "lede", "Showing the largest output changes."));
      }
      target.append(block);
    }
  }

  function open() {
    const refresh = el("button", "icon");
    refresh.type = "button";
    refresh.setAttribute("aria-label", "Refresh Neural Commits");
    refresh.append(icon("refresh"));
    const board = el("div", "memory-panel");
    const support = el("div", "memory-content");
    const overlay = el("div", "memory-content");
    const catalog = el("div", "memory-content");
    const search = el("form", "memory-filter");
    const field = el("input");
    field.type = "search";
    field.maxLength = 160;
    field.placeholder = "Filter by exact scope";
    field.setAttribute("aria-label", field.placeholder);
    const filter = el("button", "btn", "Filter");
    search.append(field, filter);
    board.append(el("h3", "", "Capabilities"), support, el("h3", "", "Native overlay"), overlay,
                 el("h3", "", "Claim revisions"), search, catalog);
    openDrawer("memory", "Neural Commits", [refresh], [board]);
    let scope = "", generation = 0, timer;
    const renders = new Map();
    const active = () => view.drawer === "memory" && board.isConnected;
    function render(target, result, draw) {
      const data = result.status === "fulfilled" ? result.value : { error: result.reason.message };
      const key = JSON.stringify(data);
      if (renders.get(target) === key) return;
      renders.set(target, key);
      if (data.error) target.replaceChildren(el("p", "lede", data.error));
      else draw(target, data);
    }
    async function load() {
      clearTimeout(timer);
      if (!active()) return;
      const stamp = ++generation;
      const params = new URLSearchParams({ scope });
      if (view.session) params.set("session", view.session);
      const [claims, state] = await Promise.allSettled([
        api(`/api/memory/catalog?${params}`), api("/api/memory/overlay"),
      ]);
      if (!active() || stamp !== generation) return;
      render(catalog, claims, claimHistory);
      render(overlay, state, overlayDiff);
      render(support, { status: "fulfilled", value: {
        binding: claims.value?.binding, workflow: claims.value?.workflow_scope, overlay: state.value?.overlay,
        claimsUnavailable: claims.status === "rejected", overlayUnavailable: state.status === "rejected",
      } }, capabilities);
      timer = setTimeout(load, document.hidden ? 15000 : 4000);
    }
    refresh.addEventListener("click", load);
    search.addEventListener("submit", (event) => {
      event.preventDefault();
      scope = field.value.trim();
      void load();
    });
    void load();
  }
  entry.addEventListener("click", open);
  window.freehandMemoryPanel = { open };
})();
