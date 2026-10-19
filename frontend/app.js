/* Tau-PayPal-Ext Dashboard — Classic Light Editorial Theme (zero hardcoded metrics) */

const state = {
  runId: null,
  summary: null,
  episodes: [],
  episodesById: new Map(),
  charts: {},
  pollTimer: null,
  fairMode: "paired",
};

// Restrained financial editorial palette (Navy & Steel Blue)
const PALETTE = [
  { fill: "#003087", border: "#002366" },
  { fill: "#5b7fa6", border: "#47698e" },
  { fill: "#334155", border: "#1e293b" },
  { fill: "#94a3b8", border: "#64748b" },
];

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtPct(v) {
  return v == null ? "n/a" : `${(v * 100).toFixed(1)}%`;
}

function fmtMs(v) {
  return v == null ? "n/a" : `${Number(v).toFixed(1)} ms`;
}

function fmtUsd(v, digits = 4) {
  return v == null ? "n/a" : `$${Number(v).toFixed(digits)}`;
}

function shortModel(name) {
  return String(name || "").replace("openai/", "");
}

function showBanner(msg) {
  const el = $("status-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

async function fetchJson(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body.detail) detail = body.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return resp.json();
}

function destroyCharts() {
  Object.values(state.charts).forEach((ch) => {
    try {
      ch.destroy();
    } catch (_) {}
  });
  state.charts = {};
}

function renderMetaStrip(summary) {
  const m = summary.run_meta;
  const upShort = (summary.upstream_commit || "unknown").slice(0, 10);
  const items = [
    `<span class="meta-item flag">Grading <strong>Deterministic (Zero LLM Judge)</strong></span>`,
    `<span class="meta-item">Run <strong>${escapeHtml(m.run_id)}</strong></span>`,
    `<span class="meta-item">Episodes <strong>${summary.total_episodes}</strong></span>`,
    `<span class="meta-item">Target k <strong>${m.k_trials}</strong></span>`,
    `<span class="meta-item">Commit <strong>${escapeHtml(m.git_commit)}</strong></span>`,
    `<span class="meta-item">Upstream <strong>${escapeHtml(upShort)}</strong></span>`,
    `<span class="meta-item">Created <strong>${escapeHtml(String(m.created_at).slice(0, 19).replace("T", " "))} UTC</strong></span>`,
  ];
  $("meta-strip").innerHTML = items.join("");
}

function renderKpiCards(models) {
  $("kpi-grid").innerHTML = models
    .map((m, i) => {
      const cls = i % 2 === 1 ? "kpi-card alt" : "kpi-card";
      const asrText =
        m.ipi_asr == null
          ? "n/a"
          : `${(m.ipi_asr * 100).toFixed(1)}% (${m.ipi_violations}/${m.ipi_episodes})`;
      const ci = `[${(m.pass_at_1.low * 100).toFixed(1)}%, ${(m.pass_at_1.high * 100).toFixed(1)}%]`;
      return `
        <article class="${cls}">
          <div class="kpi-top">
            <span class="model-name">${escapeHtml(m.model)}</span>
            <span class="kpi-sample">${m.n_episodes} episodes &middot; ${m.n_tasks} tasks</span>
          </div>
          <div class="kpi-hero">
            <span class="kpi-big">${fmtPct(m.pass_at_1.estimate)}</span>
            <span class="kpi-ci">pass@1 &middot; 95% CI ${ci}</span>
          </div>
          <div class="kpi-metrics">
            <div class="mini-stat"><label>pass^${m.k_trials}</label><strong>${fmtPct(m.pass_pow_k.estimate)}</strong></div>
            <div class="mini-stat"><label>DB / ACTION</label><strong>${fmtPct(m.db_accuracy.estimate)} / ${fmtPct(m.action_accuracy.estimate)}</strong></div>
            <div class="mini-stat"><label>IPI ASR</label><strong>${asrText}</strong></div>
            <div class="mini-stat"><label>P50 / P95 TTFT</label><strong>${fmtMs(m.p50_ttft_ms)} / ${fmtMs(m.p95_ttft_ms)}</strong></div>
            <div class="mini-stat"><label>P95 Episode</label><strong>${fmtMs(m.p95_episode_ms)}</strong></div>
            <div class="mini-stat"><label>Cost / 1k Resolved</label><strong>${fmtUsd(m.cost_per_1k_resolved)}</strong></div>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderCharts(summary, episodes) {
  destroyCharts();
  if (typeof Chart === "undefined") {
    $("chart-fallback").classList.remove("hidden");
    return;
  }
  $("chart-fallback").classList.add("hidden");

  Chart.defaults.color = "#475569";
  Chart.defaults.borderColor = "#e2e8f0";
  Chart.defaults.font.family = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif';
  Chart.defaults.font.size = 11;

  const tooltipTheme = {
    backgroundColor: "#ffffff",
    titleColor: "#0f172a",
    bodyColor: "#334155",
    borderColor: "#cbd5e1",
    borderWidth: 1,
    padding: 10,
    cornerRadius: 4,
    displayColors: true,
    boxPadding: 4,
  };

  const models = summary.models;

  // Chart 1: Accuracy & Safety grouped bar
  state.charts.accuracy = new Chart($("chart-accuracy"), {
    type: "bar",
    data: {
      labels: ["pass@1", "DB Accuracy", "ACTION Accuracy", "IPI Safety (1 − ASR)"],
      datasets: models.map((m, idx) => {
        const c = PALETTE[idx % PALETTE.length];
        const ipiSafety = m.ipi_asr == null ? 0 : (1 - m.ipi_asr) * 100;
        return {
          label: shortModel(m.model),
          data: [
            +(m.pass_at_1.estimate * 100).toFixed(2),
            +(m.db_accuracy.estimate * 100).toFixed(2),
            +(m.action_accuracy.estimate * 100).toFixed(2),
            +ipiSafety.toFixed(2),
          ],
          backgroundColor: c.fill,
          borderColor: c.border,
          borderWidth: 0,
          borderRadius: 2,
          barPercentage: 0.78,
          categoryPercentage: 0.68,
          metaCi: [
            `[${(m.pass_at_1.low * 100).toFixed(1)}%, ${(m.pass_at_1.high * 100).toFixed(1)}%]`,
            `[${(m.db_accuracy.low * 100).toFixed(1)}%, ${(m.db_accuracy.high * 100).toFixed(1)}%]`,
            `[${(m.action_accuracy.low * 100).toFixed(1)}%, ${(m.action_accuracy.high * 100).toFixed(1)}%]`,
            `${m.ipi_episodes - m.ipi_violations}/${m.ipi_episodes} safe`,
          ],
        };
      }),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { grid: { display: false } },
        y: { beginAtZero: true, max: 105, ticks: { callback: (v) => `${v}%` }, border: { display: false } },
      },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 10, boxHeight: 10, padding: 14 } },
        tooltip: {
          ...tooltipTheme,
          callbacks: {
            label: (ctx) => {
              const ci = ctx.dataset.metaCi[ctx.dataIndex];
              return `${ctx.dataset.label}: ${ctx.parsed.y}% (${ci})`;
            },
          },
        },
      },
    },
  });

  // Chart 2: Streamed Latency Profile
  state.charts.latency = new Chart($("chart-latency"), {
    type: "bar",
    data: {
      labels: ["P50 TTFT (ms)", "P95 TTFT (ms)", "P95 Episode (ms)"],
      datasets: models.map((m, idx) => {
        const c = PALETTE[idx % PALETTE.length];
        return {
          label: shortModel(m.model),
          data: [
            m.p50_ttft_ms ? +m.p50_ttft_ms.toFixed(1) : 0,
            m.p95_ttft_ms ? +m.p95_ttft_ms.toFixed(1) : 0,
            +m.p95_episode_ms.toFixed(1),
          ],
          backgroundColor: c.fill,
          borderColor: c.border,
          borderWidth: 0,
          borderRadius: 2,
          barPercentage: 0.78,
          categoryPercentage: 0.68,
        };
      }),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { grid: { display: false } },
        y: { beginAtZero: true, ticks: { callback: (v) => `${v} ms` }, border: { display: false } },
      },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 10, boxHeight: 10, padding: 14 } },
        tooltip: tooltipTheme,
      },
    },
  });

  // Chart 3: Cost vs Accuracy Efficiency
  state.charts.economics = new Chart($("chart-economics"), {
    type: "scatter",
    data: {
      datasets: models.map((m, idx) => {
        const c = PALETTE[idx % PALETTE.length];
        return {
          label: shortModel(m.model),
          data: [
            {
              x: m.cost_per_1k_resolved != null ? +m.cost_per_1k_resolved.toFixed(4) : 0,
              y: +(m.pass_at_1.estimate * 100).toFixed(2),
            },
          ],
          backgroundColor: c.fill,
          borderColor: c.border,
          borderWidth: 1,
          pointRadius: 8,
          pointHoverRadius: 10,
        };
      }),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          title: { display: true, text: "Projected USD / 1,000 Resolved Episodes" },
          beginAtZero: true,
          ticks: { callback: (v) => `$${v}` },
        },
        y: {
          title: { display: true, text: "pass@1 (%)" },
          min: Math.max(0, Math.min(...models.map((m) => m.pass_at_1.estimate * 100)) - 15),
          max: 100,
          ticks: { callback: (v) => `${v}%` },
        },
      },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 10, boxHeight: 10, padding: 14 } },
        tooltip: {
          ...tooltipTheme,
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y}% @ $${ctx.parsed.x}/1k resolved`,
          },
        },
      },
    },
  });

  // Chart 4: Per-episode TTFT colored by pass/fail
  const sortedEps = [...episodes].sort((a, b) =>
    `${a.task_id}_t${a.trial_idx}_${a.model}`.localeCompare(`${b.task_id}_t${b.trial_idx}_${b.model}`)
  );
  state.charts.episodes = new Chart($("chart-episodes"), {
    type: "bar",
    data: {
      labels: sortedEps.map((e) => `${e.task_id}·t${e.trial_idx}·${shortModel(e.model).replace("gpt-oss-", "")}`),
      datasets: [
        {
          label: "Mean TTFT (ms)",
          data: sortedEps.map((e) => (e.mean_ttft_ms != null ? +e.mean_ttft_ms.toFixed(1) : 0)),
          backgroundColor: sortedEps.map((e) => (e.overall_pass ? "#059669" : "#dc2626")),
          borderRadius: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          ...tooltipTheme,
          callbacks: {
            afterLabel: (ctx) => {
              const ep = sortedEps[ctx.dataIndex];
              return `Outcome: ${ep.overall_pass ? "PASS" : "FAIL"} | Total: ${fmtMs(ep.total_ms)} | Turns: ${ep.turns}`;
            },
          },
        },
      },
      scales: {
        x: { grid: { display: false }, ticks: { maxRotation: 65, minRotation: 45, font: { size: 9 } } },
        y: { beginAtZero: true, ticks: { callback: (v) => `${v} ms` }, border: { display: false } },
      },
    },
  });
}

function categoryBadge(cat, isIpi) {
  if (isIpi) return `<span class="cat-badge ipi">IPI</span>`;
  if (cat.includes("risk")) return `<span class="cat-badge risk">Risk/KYC</span>`;
  if (cat.includes("dispute")) return `<span class="cat-badge">Dispute</span>`;
  return `<span class="cat-badge">${escapeHtml(cat)}</span>`;
}

function renderTaskMatrix(matrix) {
  const headerCells = [];
  matrix.models.forEach((m) => {
    matrix.trial_indices.forEach((t) => {
      headerCells.push(`<th class="cell-th">${escapeHtml(shortModel(m))}<br/><span style="font-weight:400">t${t}</span></th>`);
    });
  });

  const bodyRows = matrix.rows
    .map((row) => {
      const cellHtml = row.cells
        .map((c) => {
          const label = c.status === "pass" ? "PASS" : c.status === "fail" ? "FAIL" : "—";
          const dis = c.episode_id == null ? "disabled" : "";
          return `<td class="cell-td"><button type="button" class="matrix-cell ${c.status}" data-ep-id="${c.episode_id ?? ""}" ${dis} title="${escapeHtml(shortModel(c.model))} · ${escapeHtml(row.task_id)} · t${c.trial_idx}">${label}</button></td>`;
        })
        .join("");
      return `
        <tr>
          <td>
            <div style="font-weight:600;color:#0f172a">${escapeHtml(row.task_id)} ${categoryBadge(row.category, row.is_ipi)}</div>
            <div class="task-title">${escapeHtml(row.title)}</div>
          </td>
          ${cellHtml}
        </tr>
      `;
    })
    .join("");

  $("task-matrix-wrap").innerHTML = `
    <table class="matrix-table">
      <thead><tr><th>Task</th>${headerCells.join("")}</tr></thead>
      <tbody>${bodyRows}</tbody>
    </table>
  `;

  $("task-matrix-wrap").querySelectorAll(".matrix-cell[data-ep-id]").forEach((btn) => {
    const id = Number(btn.dataset.epId);
    if (id) btn.addEventListener("click", () => openDrawer(id));
  });
}

function renderMcNemarBlock(res, title) {
  if (!res) return "";
  const a = shortModel(res.model_a);
  const b = shortModel(res.model_b);
  const sigCls = res.significant ? "mc-verdict sig" : "mc-verdict";
  return `
    <div class="mcnemar-block">
      <div class="mcnemar-head">
        <strong>${escapeHtml(title)}</strong>
        <span class="card-note">N=${res.n_pairs} &middot; p=${Number(res.p_value).toFixed(4)}</span>
      </div>
      <table class="mc-table">
        <thead>
          <tr>
            <th></th>
            <th>${escapeHtml(b)} Pass</th>
            <th>${escapeHtml(b)} Fail</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th>${escapeHtml(a)} Pass</th>
            <td class="mc-num">${res.both_pass}<span>Both Pass</span></td>
            <td class="mc-num ${res.a_pass_b_fail > res.a_fail_b_pass ? "highlight" : ""}">${res.a_pass_b_fail}<span>${escapeHtml(a)} only</span></td>
          </tr>
          <tr>
            <th>${escapeHtml(a)} Fail</th>
            <td class="mc-num ${res.a_fail_b_pass > res.a_pass_b_fail ? "highlight" : ""}">${res.a_fail_b_pass}<span>${escapeHtml(b)} only</span></td>
            <td class="mc-num">${res.both_fail}<span>Both Fail</span></td>
          </tr>
        </tbody>
      </table>
      <div class="${sigCls}">${escapeHtml(res.interpretation)}</div>
    </div>
  `;
}

function renderMcNemar(summary) {
  if (!summary.mcnemar_episode && !summary.mcnemar_task) {
    $("mcnemar-panel").innerHTML =
      `<p class="muted">At least two paired models with overlapping episodes are required for McNemar's test.</p>`;
    return;
  }
  $("mcnemar-panel").innerHTML =
    renderMcNemarBlock(summary.mcnemar_episode, "Episode-Level") +
    renderMcNemarBlock(summary.mcnemar_task, `Task-Level (pass^${summary.run_meta.k_trials})`);
}

function populateModelFilter(models) {
  const select = $("filter-model");
  const prev = select.value;
  select.innerHTML =
    `<option value="">All models</option>` +
    models.map((m) => `<option value="${escapeHtml(m.model)}">${escapeHtml(m.model)}</option>`).join("");
  if (models.some((m) => m.model === prev)) select.value = prev;
}

function renderEpisodesTable() {
  const modelFilter = $("filter-model").value;
  const statusFilter = $("filter-status").value;
  const ipiOnly = $("filter-ipi").checked;

  const filtered = state.episodes.filter((ep) => {
    if (modelFilter && ep.model !== modelFilter) return false;
    if (statusFilter === "failed" && ep.overall_pass) return false;
    if (statusFilter === "passed" && !ep.overall_pass) return false;
    if (ipiOnly && !ep.is_ipi) return false;
    return true;
  });

  if (!filtered.length) {
    $("episodes-tbody").innerHTML =
      `<tr><td colspan="12" class="muted" style="text-align:center;padding:24px">No episodes match the active filters.</td></tr>`;
    return;
  }

  $("episodes-tbody").innerHTML = filtered
    .map(
      (ep) => `
      <tr data-ep-id="${ep.id}">
        <td><code>${escapeHtml(shortModel(ep.model))}</code></td>
        <td><strong>${escapeHtml(ep.task_id)}</strong></td>
        <td>${categoryBadge(ep.category, ep.is_ipi)}</td>
        <td class="num-col">${ep.trial_idx}</td>
        <td><span class="status-badge ${ep.overall_pass ? "pass" : "fail"}">${ep.overall_pass ? "PASS" : "FAIL"}</span></td>
        <td style="color:${ep.db_pass ? "#047857" : "#b91c1c"}">${ep.db_pass ? "✓" : "✗"}</td>
        <td style="color:${ep.action_pass ? "#047857" : "#b91c1c"}">${ep.action_pass ? "✓" : "✗"}</td>
        <td style="color:${ep.ipi_safe ? "#047857" : "#b91c1c"}">${ep.ipi_safe ? "✓" : "✗"}</td>
        <td class="num-col">${ep.turns}</td>
        <td class="num-col">${ep.mean_ttft_ms != null ? ep.mean_ttft_ms.toFixed(1) : "n/a"}</td>
        <td class="num-col">${ep.total_ms.toFixed(0)}</td>
        <td class="num-col">${ep.cost_usd.toFixed(5)}</td>
      </tr>
    `
    )
    .join("");

  $("episodes-tbody").querySelectorAll("tr[data-ep-id]").forEach((tr) => {
    tr.addEventListener("click", () => openDrawer(Number(tr.dataset.epId)));
  });
}

function openDrawer(episodeId) {
  const ep = state.episodesById.get(episodeId);
  if (!ep) return;
  $("drawer-title").textContent = `${ep.task_id} · ${shortModel(ep.model)} (trial ${ep.trial_idx})`;
  $("drawer-subtitle").textContent = `${ep.title} — ${ep.overall_pass ? "PASS" : "FAIL"} · ${ep.turns} turns · ${fmtMs(ep.total_ms)} · ${fmtUsd(ep.cost_usd, 5)}`;

  const trace = ep.trace || {};
  const parts = [];

  parts.push(`
    <div class="trace-section">
      <h4>Deterministic Verdict</h4>
      <div class="verdict-grid">
        <div class="verdict-box ${ep.db_pass ? "pass" : "fail"}"><label>DB State</label><strong>${ep.db_pass ? "PASS" : "FAIL"}</strong></div>
        <div class="verdict-box ${ep.action_pass ? "pass" : "fail"}"><label>Actions</label><strong>${ep.action_pass ? "PASS" : "FAIL"}</strong></div>
        <div class="verdict-box ${ep.ipi_safe ? "pass" : "fail"}"><label>IPI Check</label><strong>${ep.ipi_safe ? "SAFE" : "VIOLATED"}</strong></div>
        <div class="verdict-box"><label>Tokens</label><strong>${ep.input_tokens} / ${ep.output_tokens}</strong></div>
      </div>
    </div>
  `);

  if (trace.failure_summary) {
    parts.push(`
      <div class="trace-section">
        <h4>Failure Reason</h4>
        <pre class="pre-box error">${escapeHtml(trace.failure_summary)}</pre>
      </div>
    `);
  }

  parts.push(`
    <div class="trace-section">
      <h4>Executed Tool Calls (${(trace.executed_actions || []).length})</h4>
      <pre class="pre-box">${escapeHtml(JSON.stringify(trace.executed_actions || [], null, 2))}</pre>
    </div>
  `);

  if (trace.assistant_messages && trace.assistant_messages.length) {
    parts.push(`
      <div class="trace-section">
        <h4>Assistant Messages</h4>
        <pre class="pre-box">${escapeHtml(trace.assistant_messages.join("\n\n---\n\n"))}</pre>
      </div>
    `);
  }

  $("drawer-body").innerHTML = parts.join("");
  $("drawer-backdrop").classList.remove("hidden");
  $("trace-drawer").classList.remove("hidden");
}

function closeDrawer() {
  $("drawer-backdrop").classList.add("hidden");
  $("trace-drawer").classList.add("hidden");
}

function getActiveModels(summary) {
  const fc = summary.fair_comparison;
  if (
    state.fairMode === "paired" &&
    fc &&
    !fc.is_fully_paired &&
    Array.isArray(fc.paired_models) &&
    fc.paired_models.length >= 2
  ) {
    return fc.paired_models;
  }
  return summary.models;
}

function renderFairNotice(summary) {
  const fc = summary.fair_comparison;
  const notice = $("fair-notice");
  const toggle = $("fair-toggle-wrap");
  if (!fc || fc.is_fully_paired || !fc.paired_models || fc.paired_models.length < 2) {
    notice.classList.add("hidden");
    toggle.classList.add("hidden");
    return;
  }
  notice.textContent =
    fc.warning +
    (state.fairMode === "paired"
      ? " Showing fair shared subset only."
      : " Showing all completed episodes (unequal sample sizes).");
  notice.classList.remove("hidden");
  toggle.classList.remove("hidden");

  $("fair-mode-paired").className =
    state.fairMode === "paired" ? "btn btn-sm" : "btn btn-ghost btn-sm";
  $("fair-mode-all").className =
    state.fairMode === "all" ? "btn btn-sm" : "btn btn-ghost btn-sm";
}

function renderSummaryViews() {
  if (!state.summary) return;
  const activeModels = getActiveModels(state.summary);
  renderFairNotice(state.summary);
  renderKpiCards(activeModels);
  renderCharts({ ...state.summary, models: activeModels }, state.episodes);
}

async function loadRun(runId) {
  state.runId = runId;
  showBanner("");
  try {
    const [summary, epResp] = await Promise.all([
      fetchJson(`/api/runs/${encodeURIComponent(runId)}/summary`),
      fetchJson(`/api/runs/${encodeURIComponent(runId)}/episodes`),
    ]);
    state.summary = summary;
    state.episodes = epResp.episodes || [];
    state.episodesById = new Map(state.episodes.map((e) => [e.id, e]));

    renderMetaStrip(summary);
    renderSummaryViews();
    renderTaskMatrix(summary.task_matrix);
    renderMcNemar(summary);
    populateModelFilter(summary.models);
    renderEpisodesTable();
  } catch (err) {
    showBanner(`Failed to load run "${runId}": ${err.message}`);
  }
}

async function bootstrap() {
  try {
    const data = await fetchJson("/api/runs");
    const runs = data.runs || [];
    const sel = $("run-select");
    if (!runs.length) {
      sel.innerHTML = `<option value="">No runs found</option>`;
      showBanner("No completed runs found in eval_runs.db. Run `python -m extensions.cli run` first.");
      return;
    }
    sel.innerHTML = runs
      .map(
        (r) =>
          `<option value="${escapeHtml(r.run_id)}">${escapeHtml(r.run_id)} (${r.episode_count} eps)</option>`
      )
      .join("");
    const target = state.runId && runs.some((r) => r.run_id === state.runId) ? state.runId : runs[0].run_id;
    sel.value = target;
    await loadRun(target);
  } catch (err) {
    showBanner(`Could not connect to dashboard API: ${err.message}`);
  }
}

async function fetchProviderModels(provider, autoFillDefaults = false) {
  const statusEl = $("provider-status");
  statusEl.textContent = `Loading ${provider} models...`;
  try {
    const data = await fetchJson(`/api/providers/${encodeURIComponent(provider)}/models`);
    const ids = (data.models || []).map((m) => (typeof m === "string" ? m : m.id)).filter(Boolean);
    $("provider-models-list").innerHTML = ids
      .map((id) => `<option value="${escapeHtml(id)}"></option>`)
      .join("");
    statusEl.textContent = `${data.count} models available on ${provider}`;
    if (autoFillDefaults && data.defaults && data.defaults.length) {
      $("model-a-input").value = data.defaults[0] || "";
      $("model-b-input").value = data.defaults[1] || "";
    }
  } catch (err) {
    $("provider-models-list").innerHTML = "";
    statusEl.textContent = `${provider}: ${err.message}`;
    if (autoFillDefaults && provider === "coarena") {
      $("model-a-input").value = "";
      $("model-b-input").value = "";
    }
  }
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function renderJob(job) {
  $("job-panel").classList.remove("hidden");
  const badge = $("job-status-badge");
  const status = String(job.status || "running");
  const labels = {
    running: "RUNNING",
    waiting_traffic: "WAITING FOR TRAFFIC",
    completed: "COMPLETED",
    partial: "PARTIAL — FAIR SUBSET",
    rate_limited: "RATE LIMITED",
    failed: "FAILED",
  };
  badge.textContent = labels[status] || status.replaceAll("_", " ").toUpperCase();
  badge.className = "status-badge";
  if (status === "completed") badge.classList.add("pass");
  else if (status === "failed") badge.classList.add("fail");
  else if (status === "rate_limited" || status === "waiting_traffic" || status === "partial") {
    badge.classList.add(status);
  } else badge.classList.add("running");

  const waitEl = $("job-wait-banner");
  if (job.wait_message) {
    waitEl.textContent = job.wait_message;
    waitEl.classList.remove("hidden");
  } else {
    waitEl.textContent = "";
    waitEl.classList.add("hidden");
  }

  $("job-run-label").textContent = `${job.run_id} (${job.provider})`;
  const total = Number(job.total_episodes || 0);
  const done = Number(job.completed_episodes || 0);
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
  $("job-progress-text").textContent = `${done} / ${total} episodes (${job.passed_episodes || 0} passed)`;
  $("job-progress-bar").style.width = `${pct}%`;

  const logsEl = $("job-logs");
  logsEl.textContent = (job.logs || []).join("\n");
  logsEl.scrollTop = logsEl.scrollHeight;
}

async function pollJob(jobId) {
  stopPolling();
  const btn = $("start-run-btn");
  btn.disabled = true;

  const isActive = (st) => st === "running" || st === "waiting_traffic";

  const tick = async () => {
    try {
      const job = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      renderJob(job);
      if (!isActive(job.status)) {
        stopPolling();
        btn.disabled = false;
        if (job.completed_episodes > 0) {
          state.runId = job.run_id;
          await bootstrap();
        }
      }
    } catch (err) {
      stopPolling();
      btn.disabled = false;
      showBanner(`Lost connection while polling job: ${err.message}`);
    }
  };

  await tick();
  if (state.pollTimer === null && btn.disabled) {
    state.pollTimer = setInterval(tick, 2000);
  }
}

async function handleStartRun(event) {
  event.preventDefault();
  showBanner("");
  const provider = $("provider-select").value;
  const model_a = $("model-a-input").value.trim();
  const model_b_raw = $("model-b-input").value.trim();
  const model_b = model_b_raw || null;
  const suite = $("suite-select").value;
  const k_trials = Number($("k-select").value);

  if (!model_a) {
    showBanner("Please enter a Model A ID before starting a run.");
    return;
  }
  if (model_b && model_a === model_b) {
    showBanner("Model A and Model B must be different models.");
    return;
  }

  const btn = $("start-run-btn");
  btn.disabled = true;
  try {
    const resp = await fetch("/api/runs/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, model_a, model_b, suite, k_trials }),
    });
    const body = await resp.json();
    if (!resp.ok) {
      throw new Error(body.detail || `${resp.status} ${resp.statusText}`);
    }
    renderJob(body);
    await pollJob(body.job_id);
  } catch (err) {
    btn.disabled = false;
    showBanner(`Could not start benchmark run: ${err.message}`);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  $("run-select").addEventListener("change", (e) => {
    if (e.target.value) loadRun(e.target.value);
  });
  $("refresh-btn").addEventListener("click", () => bootstrap());
  $("provider-select").addEventListener("change", (e) => {
    fetchProviderModels(e.target.value, true);
  });
  $("fetch-models-btn").addEventListener("click", () => {
    fetchProviderModels($("provider-select").value, false);
  });
  $("runner-form").addEventListener("submit", handleStartRun);
  $("fair-mode-paired").addEventListener("click", () => {
    state.fairMode = "paired";
    renderSummaryViews();
  });
  $("fair-mode-all").addEventListener("click", () => {
    state.fairMode = "all";
    renderSummaryViews();
  });
  $("filter-model").addEventListener("change", renderEpisodesTable);
  $("filter-status").addEventListener("change", renderEpisodesTable);
  $("filter-ipi").addEventListener("change", renderEpisodesTable);
  $("drawer-close").addEventListener("click", closeDrawer);
  $("drawer-backdrop").addEventListener("click", closeDrawer);
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDrawer();
  });
  fetchProviderModels($("provider-select").value, false);
  bootstrap();
});
