/* Private claim, overlay and benchmark inspection without starting inference. */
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

  const accuracy = (correct, total) => (100 * correct / total).toFixed(1) + "%";
  const signed = (value) => (value > 0 ? "+" : "") + number(value);
  const tone = (value) => value > 0 ? "memory-positive" : value < 0 ? "memory-negative" : "";
  const gain = (frozen, active, total) => {
    const points = 100 * (active - frozen) / total;
    return (points > 0 ? "+" : "") + points.toFixed(1) + " pp";
  };

  function benchmarkTable(columns, rows) {
    const table = el("table", "memory-deltas memory-benchmark-table");
    const heading = el("thead"), header = el("tr"), body = el("tbody");
    for (const label of columns) {
      const cell = el("th", "", label);
      cell.scope = "col";
      header.append(cell);
    }
    heading.append(header);
    for (const [label, ...cells] of rows) {
      const row = el("tr"), title = el("th", "", label);
      title.scope = "row";
      row.append(title, ...cells);
      body.append(row);
    }
    table.append(heading, body);
    return table;
  }

  function accuracyTable(label, rows) {
    return benchmarkTable([label, "Frozen", "Commit", "Gain"], rows.map(({ label, frozen, active, total }) => [
      label, el("td", "", `${frozen}/${total}`), el("td", "", `${active}/${total}`),
      el("td", tone(active - frozen), gain(frozen, active, total)),
    ]));
  }

  function benchmarkDetails(title, body) {
    const details = el("details", "memory-benchmark-details");
    details.append(el("summary", "", title), body);
    return details;
  }

  function benchmarkReport(report) {
    const block = el("article", "memory-site memory-benchmark");
    const { frozen, active, total } = report.runs.reduce((sum, row) => ({
      frozen: sum.frozen + row.frozen, active: sum.active + row.active, total: sum.total + row.total,
    }), { frozen: 0, active: 0, total: 0 });
    const score = el("div", "memory-benchmark-score");
    for (const [label, correct] of [["Frozen", frozen], ["Commit", active]]) {
      const line = el("div", "memory-benchmark-bar");
      const meter = el("meter");
      meter.max = total;
      meter.value = correct;
      meter.setAttribute("aria-label", label + " accuracy");
      line.append(el("span", "", label), meter, el("strong", "", accuracy(correct, total)));
      score.append(line);
    }
    const change = el("p", "memory-benchmark-gain " + tone(active - frozen), gain(frozen, active, total));
    const cache = report.cold_cache ? " · KV cleared before each query" : "";
    const revision = el("code", "", report.revision);
    block.append(el("h4", "", report.title), el("p", "lede", report.model), score, change,
      el("p", "lede", `${total} evaluated queries · ${report.processes} processes${cache}`),
      accuracyTable("Run", report.runs));
    if (report.breakdown.length) block.append(benchmarkDetails("Accuracy by category", accuracyTable(
      "Category", [...report.breakdown].sort((a, b) => (a.active - a.frozen) / a.total
        - (b.active - b.frozen) / b.total))));
    const checks = el("ul", "memory-benchmark-checks");
    for (const row of [...report.controls, ...report.rollback]) {
      const value = row.exact ? `${row.active}/${row.total} · exact match`
        : `${row.frozen}/${row.total} → ${row.active}/${row.total}`;
      const check = el("li");
      check.append(el("strong", "", row.label), el("span", "", value));
      checks.append(check);
    }
    if (checks.children.length) block.append(checks);
    if (report.outputs.length) {
      const output = el("div");
      if (report.site) output.append(el("p", "lede", report.site));
      output.append(benchmarkTable(["Output", "Weight Δ L2", "Bias Δ"], report.outputs.map((row) => [
        row.label, el("td", "", number(row.weight_l2)), el("td", tone(row.bias_delta), signed(row.bias_delta)),
      ])));
      block.append(benchmarkDetails("Learned output changes", output));
    }
    const identity = el("div", "memory-details");
    identity.append(el("p", "", report.scope), el("p", "", time(report.finished_at)), revision);
    block.append(benchmarkDetails("Revision details", identity));
    return block;
  }

  function benchmarkHistory(target, { reports, skipped }) {
    target.replaceChildren();
    if (!reports.length && !skipped) return;
    target.append(el("h3", "", "Benchmarks"), ...reports.map(benchmarkReport));
    if (skipped) {
      const noun = skipped === 1 ? "report" : "reports";
      target.append(el("p", "lede", `${skipped} unreadable benchmark ${noun}.`));
    }
  }

  function activityHistory(target, { runs }) {
    target.replaceChildren();
    if (!runs.length) return;
    const list = el("ol", "memory-timeline");
    for (const run of runs) {
      const row = el("li", "memory-run");
      const header = el("header", "memory-row");
      const action = el("button", "link", "Open session");
      action.type = "button";
      action.addEventListener("click", guard(() => openSession(run.session)));
      header.append(el("strong", "", run.model || run.provider), action);
      const count = run.turn - run.start_turn;
      const turns = count > 1 ? `turns ${run.start_turn + 1}–${run.turn}`
        : count ? `turn ${run.turn}` : "0 model turns";
      const timestamp = new Date(run.observed_at * 1000);
      const observed = el("time", "memory-details", time(run.observed_at * 1000));
      observed.dateTime = timestamp.toISOString();
      row.append(header, el("p", "lede", `${run.status.replaceAll("_", " ")} · ${turns} · ${number(run.elapsed_s)} s`),
        observed);
      list.append(row);
    }
    target.append(el("h3", "", "Observed activity"),
      el("p", "lede", "Recorded from session journals. Commit approval requires verified outcomes."), list);
  }

  function verificationHistory(target, checks) {
    if (!checks?.length) return;
    const timeline = el("ol", "memory-timeline");
    for (const check of checks) {
      const card = el("li", "memory-run");
      const header = el("header", "memory-row");
      const open = el("button", "link", "Open session");
      open.type = "button";
      open.addEventListener("click", guard(() => openSession(check.session)));
      const title = {
        admitted: "Revision approved", rejected: "Revision rejected", failed: "Verification failed",
        collecting_evidence: "Collecting independent evidence", queued: "Queued for verification",
      }[check.status] || cap(check.status.replaceAll("_", " "));
      header.append(el("strong", "", title), open);
      card.append(header);
      const progress = check.progress;
      const arm = {frozen: "Frozen", text: "Text", native: "Native"}[progress?.arm];
      if (arm && Number.isSafeInteger(progress.completed) && progress.completed >= 0) {
        const limit = Number.isSafeInteger(progress.total) && progress.total > progress.completed
          ? ` of ${progress.total}` : "";
        card.append(el("p", "lede", `${progress.completed}${limit} evaluations completed · ${arm} running`));
      }
      if (check.revision) card.append(el("code", "memory-details", check.revision));
      const reason = check.receipt?.reason || check.code;
      if (reason) card.append(el("p", "lede", cap(reason.toLowerCase().replaceAll("_", " "))));
      const rows = check.receipt?.rows || [];
      if (rows.length) {
        const arms = [["Frozen", "frozen"], ["Text", "text"], ["Native", "native"]];
        const hasTime = rows.every((row) => arms.every(([, arm]) => Number.isFinite(row[arm].elapsed_s)));
        const columns = ["Arm", "Correct", "Tool calls", ...(hasTime ? ["Seconds"] : [])];
        const details = benchmarkTable(columns, arms.map(([name, arm]) => [
            name, el("td", "", `${rows.filter((row) => row[arm].correct).length}/${rows.length}`),
            el("td", "", number(rows.reduce((total, row) => total + row[arm].tool_calls, 0))),
            ...(hasTime ? [el("td", "", number(rows.reduce((total, row) => total + row[arm].elapsed_s, 0)))] : []),
        ]));
        const scheduled = check.receipt.scheduled ?? rows.length;
        card.append(benchmarkDetails(`${rows.length} of ${scheduled} cold cases evaluated`, details));
      }
      timeline.append(card);
    }
    target.append(el("h4", "", "Independent verification"), timeline);
  }

  function transferHistory(target, { runs, engine }) {
    target.replaceChildren();
    if (!runs.length && !engine) return;
    target.append(el("h3", "", "Behavior transfer"));
    if (engine?.state === "available") {
      const count = engine.approved === 1 ? "approved revision" : "approved revisions";
      target.append(el("p", "lede", `${engine.model} · ${number(engine.context)} context · ${engine.approved} ${count}`));
      if (!engine.automatic_verification) target.append(el("p", "lede", "Awaiting an independent verifier."));
      verificationHistory(target, engine.verification);
    } else if (engine?.state === "trial") {
      target.append(el("p", "lede", `${engine.model} · ${number(engine.context)} context · qualification trial`));
    } else if (engine?.state === "observing") {
      target.append(el("p", "lede", "Recording activity. Start a compatible local engine to qualify and apply revisions."));
    } else if (engine?.state === "disabled") {
      target.append(el("p", "lede", "Behavior transfer is disabled."));
    }
    if (!runs.length) return;
    const timeline = el("ol", "memory-timeline");
    for (const run of runs) {
      const row = el("li", "memory-run");
      const header = el("header", "memory-row");
      const action = el("button", "link", "Open session");
      action.type = "button";
      action.addEventListener("click", guard(() => openSession(run.session)));
      const label = { decision: "Decision observed", outcome: "Run " + run.status, application: "Revision applied" };
      header.append(el("strong", "", label[run.kind] || run.kind), action);
      row.append(header, el("p", "lede", `${run.model} · turn ${run.turn}`));
      if (run.revision) row.append(el("code", "memory-details", run.revision));
      if (run.activation) {
        const { site, width, position_edit: positions } = run.activation;
        const peaks = (positions || run.activation).peaks;
        const peak = Math.max(...peaks.map(({ delta }) => Math.abs(delta)), Number.EPSILON);
        const columns = [...(positions ? ["Position"] : []), "Channel", "Activation Δ", "Magnitude"];
        const channels = benchmarkTable(columns, peaks.map(({ channel, delta, position }) => {
          const magnitude = el("td", "memory-magnitude");
          const bar = el("meter");
          bar.max = peak;
          bar.value = Math.abs(delta);
          const label = positions ? `Prompt position ${position + 1}, channel ${channel}` : `Channel ${channel}`;
          bar.setAttribute("aria-label", label + " activation change magnitude");
          magnitude.append(bar);
          const coordinates = positions ? [position + 1, channel] : [channel];
          return [...coordinates, el("td", tone(delta), signed(delta)), magnitude];
        }));
        const suffix = positions ? ` · ${positions.count} prompt positions` : "";
        row.append(benchmarkDetails(site + ` · ${width} channels` + suffix, channels));
      }
      timeline.append(row);
    }
    target.append(timeline);
  }

  function open() {
    const refresh = el("button", "icon");
    refresh.type = "button";
    refresh.setAttribute("aria-label", "Refresh Neural Commits");
    refresh.append(icon("refresh"));
    const board = el("div", "memory-panel");
    const benchmarks = el("div", "memory-content memory-benchmarks");
    const activity = el("div", "memory-content memory-activity");
    const transfer = el("div", "memory-content");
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
    board.append(benchmarks, activity, transfer, el("h3", "", "Capabilities"), support, el("h3", "", "Native overlay"), overlay,
                 el("h3", "", "Claim revisions"), search, catalog);
    openDrawer("memory", "Neural Commits", [refresh], [board]);
    let scope = "", generation = 0;
    const timers = new Set();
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
    function load() {
      for (const timer of timers) clearTimeout(timer);
      timers.clear();
      const stamp = ++generation;
      const current = () => active() && stamp === generation;
      function watch(paths, draw) {
        async function update() {
          if (!current()) return;
          const params = new URLSearchParams({ scope });
          if (view.session) params.set("session", view.session);
          const results = await Promise.allSettled(paths.map((path) => api(path + (path.endsWith("?") ? params : ""))));
          if (!current()) return;
          draw(results);
          const timer = setTimeout(() => { timers.delete(timer); void update(); }, document.hidden ? 15000 : 4000);
          timers.add(timer);
        }
        void update();
      }
      watch(["/api/memory/benchmarks"], ([result]) => render(benchmarks, result, benchmarkHistory));
      watch(["/api/memory/activity"], ([result]) => render(activity, result, activityHistory));
      watch(["/api/memory/transfer?"], ([result]) => render(transfer, result, transferHistory));
      watch(["/api/memory/catalog?", "/api/memory/overlay"], ([claims, state]) => {
        render(catalog, claims, claimHistory);
        render(overlay, state, overlayDiff);
        render(support, { status: "fulfilled", value: {
          binding: claims.value?.binding, workflow: claims.value?.workflow_scope, overlay: state.value?.overlay,
          claimsUnavailable: claims.status === "rejected", overlayUnavailable: state.status === "rejected",
        } }, capabilities);
      });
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
