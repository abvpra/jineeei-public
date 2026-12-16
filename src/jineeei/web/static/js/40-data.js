async function pageData() {
  main().innerHTML = head("Data", "Collection health, gaps and jobs. Everything here is also scheduled; the buttons run a job now.") + '<div class="loading">Loading…</div>';
  const [d, j, sh] = await Promise.all([api("/api/ops"), api("/api/jobs"), api("/api/schedule-health", { nocache: true }).catch((e) => ({ error: e.message }))]);
  const gapCard = (g) => {
    const ev = Object.entries(g.events || {}), miss = Object.entries(g.missing_symbols || {});
    const blocking = g.missing_sessions.length || g.partial_sessions.length, an = g.anomalies || [], fl = g.flow_gaps || [];
    return `<div class="card"><div class="card-head"><h2>${MKT[g.market]} gap check</h2>${g.ok ? chip("good", "clean") : blocking ? chip("critical", "gaps found") : chip("warning", "notes: nothing missing")}</div>
      <div class="small muted">${fmt.date(g.window_from)} – ${fmt.date(g.window_to)} · checked ${esc(g.checked_at)}</div>
      ${g.missing_sessions.length ? `<p class="err small">Missing sessions: ${g.missing_sessions.map(esc).join(", ")}</p>` : ""}
      ${g.partial_sessions.length ? `<p class="err small">Partial sessions: ${g.partial_sessions.map(esc).join(", ")}</p>` : ""}
      ${miss.length ? `<p class="err small">Missing: ${miss.map(([dte, s]) => `${esc(dte)}: ${s.map(esc).join(", ")}`).join("; ")}</p>` : ""}
      ${an.length ? `<p class="small ink2">Odd prices (${an.length}, reported only; they do not hold back processing): ${an.slice(0, 5).map(esc).join("; ")}${an.length > 5 ? " …" : ""}</p>` : ""}
      ${fl.length ? `<p class="small ink2">FII/DII flows missing for ${fl.map(esc).join(", ")} (reported only)</p>` : ""}
      ${ev.length ? `<p class="small ink2">Exchange events (not gaps): ${ev.slice(-6).map(([dte, s]) => `${esc(dte)}: ${s.map(esc).join(", ")}`).join("; ")}</p>` : ""}</div>`;
  };
  $(".loading").outerHTML = `
    <div id="sched">${scheduleCard(sh)}</div>
    <div class="section-gap"></div>
    <div id="groww-health"></div>
    <div id="live-alerts"></div>
    <div class="card"><div class="card-head"><h2>Run a job now</h2><span class="sub">fixed list · output streams below</span></div>
      <div class="controls">${Object.entries(j.available).map(([k, l]) => `<button class="btn" data-job="${esc(k)}">${esc(l)}</button>`).join("")}</div>
      <div id="jobs"></div></div>
    <div class="section-gap"></div>
    ${fundamentalsCard(d.fundamentals)}
    <div class="section-gap"></div>
    <div class="grid g2">${(d.gaps || []).map(gapCard).join("") || '<div class="card muted">No gap check yet.</div>'}</div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>India · rows per day</h2><span class="sub">all NSE securities stored</span></div><div id="cov-IN"></div></div>
      <div class="card"><div class="card-head"><h2>US · rows per day</h2><span class="sub">a complete day needs ≥ ${fmt.num(d.expected.US)}</span></div><div id="cov-US"></div></div>
    </div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card span2"><div class="card-head"><h2>Collector runs</h2><span class="sub">latest 80</span></div>
        ${table([
          { h: "Started", f: (r) => `<span class="small">${esc(r.started_at)}</span>` },
          { h: "Collector", f: (r) => `<span class="mono">${esc(r.collector)}</span>` },
          { h: "For", f: (r) => fmt.date(r.target_date) }, { h: "Status", f: (r) => runChip(r.status) },
          { h: "Rows", n: 1, f: (r) => fmt.num(r.rows) }, { h: "Secs", n: 1, f: (r) => r.secs == null ? "—" : r.secs.toFixed(1) },
          { h: "Message", f: (r) => `<span class="small muted">${esc((r.message || "").slice(0, 140))}</span>` },
        ], d.runs)}</div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Storage</h2><span class="sub">largest tables</span></div>
      ${table([{ h: "Table", f: (r) => `<span class="mono">${esc(r.table)}</span>` }, { h: "Rows", n: 1, f: (r) => fmt.num(r.rows) }, { h: "Size", n: 1, f: (r) => esc(r.size) }], d.tables)}
      <p class="explain">Grafana (optional, <a href="http://localhost:3000">localhost:3000</a>) shows the same health data as generic time-series panels. This page replaces it for day-to-day use.</p></div>`;
  ["IN", "US"].forEach((m) => {
    const c = d.coverage[m] || [];
    barChart($(`#cov-${m}`), { labels: c.map((r) => r[0]), values: c.map((r) => r[1]), color: cssVar("--s1"), yFmt: (v) => nfCompact.format(v), tipFmt: (v) => fmt.num(v) });
  });
  renderJobs(j.jobs);
  wireSchedule(sh);
  liveAlertsCard();
  api("/api/groww/health", { nocache: true }).then((h) => { const el = $("#groww-health"); const c = growwHealthCard(h); if (el) el.innerHTML = c ? c + '<div class="section-gap"></div>' : ""; }).catch(() => {});
  $$("[data-job]").forEach((b) => b.addEventListener("click", async () => {
    b.disabled = true;
    try { await api(`/api/jobs/${b.dataset.job}`, { method: "POST" }); }
    catch (e) { toast(`Couldn't start "${b.textContent}": ${e.message}`); }
    finally { b.disabled = false; }
    pollJobs();
  }));
  pollJobs();
}
/* Live Telegram alerts: one mute switch per kind (audited server side). */
async function liveAlertsCard() {
  const el = $("#live-alerts");
  if (!el) return;
  try {
    const d = await api("/api/alerts/live", { nocache: true });
    el.innerHTML = `<div class="card"><div class="card-head"><h2>Live alerts</h2><span class="sub">Telegram · sent at most once per stock per kind per day, only while the market is open</span></div>
      ${d.kinds.map((k) => `<div class="mrow"><b>${esc(k.label)}</b> <span class="small muted">${k.sent_24h} sent in 24 h</span>
        <button class="btn" data-alert="${esc(k.kind)}" data-muted="${k.muted ? 1 : 0}">${k.muted ? "Muted · turn on" : "On · mute"}</button></div>`).join("")}</div><div class="section-gap"></div>`;
    el.querySelectorAll("[data-alert]").forEach((b) => b.addEventListener("click", async () => {
      b.disabled = true;
      try { await api(`/api/alerts/live/${b.dataset.alert}`, { method: "POST", body: JSON.stringify({ muted: b.dataset.muted !== "1" }), headersJson: true }); }
      catch (e) { toast(`Couldn't change the alert: ${e.message}`); }
      liveAlertsCard();
    }));
  } catch { el.innerHTML = ""; }
}
/* ------------------------------------------------------------------ Schedule health (Data page) */
const SH_RANK = { failed: 9, killed: 8, blocked: 7, missed: 6, partial: 5, machine_off: 4, late: 3, running: 2, pending: 1, recovered: 0.5, ok: 0, not_expected: -1 };
const SH_LABEL = { ok: "ok", late: "late", missed: "missed", machine_off: "machine off", failed: "failed", partial: "partial", killed: "killed (never finished)", blocked: "blocked", running: "running", pending: "not due yet", recovered: "recovered (made good by a later run)", not_expected: "not expected" };
const shDay = (iso) => new Date(new Date(iso).getTime() + 5.5 * 3600e3).toISOString().slice(0, 10);   // the day in India
const shTime = (iso) => new Date(new Date(iso).getTime() + 5.5 * 3600e3).toISOString().slice(11, 16);
const shMin = (m) => m == null ? "?" : m < 1 ? "under 1 min" : m < 60 ? `${Math.round(m)} min` : `${Math.floor(m / 60)} h ${Math.round(m % 60)} min`;
/* Time to run a list of jobs, from how long each usually takes (run log, else the label's ≈N min). A job being run now counts only what is left of it. */
function shRemaining(sh, jobs, q) {
  const jm = sh.job_minutes || {};
  const now = new Date(sh.now).getTime();
  let total = 0; const unknown = []; const parts = [];
  jobs.forEach((j) => {
    const m = (jm[j] || {}).minutes;
    if (m == null) { unknown.push(j); parts.push(`${j}: ?`); return; }
    let left = m;
    if (q && q.current === j && q.current_started) left = Math.max(0, m - (now - new Date(q.current_started).getTime()) / 60000);
    total += left; parts.push(`${j} ${left < 1 ? "<1" : "~" + Math.round(left)} min`);
  });
  return { total, unknown, parts };
}
/* Data completeness (the headline): per market, expected vs present for every data item over the last N sessions. */
const shShort = (iso) => { const d = new Date(iso + "T00:00:00Z"); return d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", timeZone: "UTC" }); };
const shDates = (l, n = 6) => l.length ? l.slice(0, n).map(shShort).join(", ") + (l.length > n ? ` +${l.length - n} more` : "") : "";
function shCompItem(it) {
  const full = it.expected && it.present === it.expected;
  const tone = !it.expected ? "neutral" : full ? "good" : it.pct >= 90 ? "warning" : "critical";
  const miss = it.kind === "coverage"
    ? (it.missing_count ? `${fmt.num(it.missing_count)} without it, e.g. ${esc(it.missing.slice(0, 6).join(", "))}` : "")
    : (it.missing.length ? `missing: ${esc(shDates(it.missing))}` : "");
  const lost = (it.lost || []).length ? `<div class="small muted" title="${esc(it.note || "")}">${chip("neutral", "lost")} cannot be rebuilt: ${esc(shDates(it.lost))}</div>` : "";
  const f = it.fill;
  const btn = f ? `<button class="btn small" data-fill="${esc(it.market)}|${esc(it.key)}" title="${esc(f.hint || (f.kind === "dated" ? "queues " + f.label : "queues " + f.name))}">Fill missing</button>` : "";
  return `<tr><td>${esc(it.label)}${it.note && !(it.lost || []).length ? `<div class="small muted">${esc(it.note)}</div>` : ""}</td>
    <td class="num">${chip(tone, it.text)}</td><td class="small">${miss}${lost}${f && f.hint ? `<div class="small muted">${esc(f.hint)}</div>` : ""}</td>
    <td class="mono small">${esc(it.job)}</td><td>${btn}</td></tr>`;
}
function shCompleteness(c) {
  if (!c) return "";
  return `<details class="sh-comp"><summary class="small"><b>What each number is made of</b> · ${esc(c.headline)}</summary>
    ${["IN", "US"].map((m) => { const x = c.markets[m]; if (!x || !x.items.length) return ""; return `<h4>${esc(x.name)} <span class="small muted">${esc(x.from || "")} … ${esc(x.to)} · ${x.sessions} sessions</span></h4>
      <table class="tbl"><thead><tr><th>Item</th><th>Present of expected</th><th>Missing</th><th>Filled by</th><th></th></tr></thead><tbody>${x.items.map(shCompItem).join("")}</tbody></table>`; }).join("")}
    <p class="small muted">Expected comes from the market calendar (holidays are not sessions). A day of prices counts only when it is complete. The headline is the average of the items (all equal weight). “Fill missing” queues the job that fills those days; items whose job only knows the latest session say so.</p></details>`;
}
/* Network line: the last DNS / connection failure by host, from the collectors' shared retry policy (netpolicy.py). */
function shNetwork(n) {
  if (!n) return "";
  const hosts = (n.hosts || []).slice(0, 6).map((h) => `${esc(h.host)} ×${fmt.num(h.failures)} (${esc(h.kind)}, last ${esc(new Date(h.last).toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }))})`).join(" · ");
  const tone = n.ok ? "good" : "warning";
  return `<div class="small sh-network">${chip(tone, "network")} ${esc(n.text)}${hosts ? ` <span class="muted">· ${hosts}</span>` : ""}</div>`;
}
function shProgressBlock(sh, fixAll, q) {
  const p = sh.progress, c = sh.completeness;
  if (!c && (!p || !p.due)) return "";
  const left = fixAll && fixAll.jobs.length ? shRemaining(sh, fixAll.jobs, null) : null;
  const run = q && q.state === "running" ? shRemaining(sh, q.jobs.filter((j) => !q.done.some((d) => d.job === j)), q) : null;
  const queued = q && q.state === "running" ? `${q.done.length} of ${q.jobs.length} jobs done` : "";
  const time = `<div class="small sh-progress-time">${run ? `<b>Running now:</b> ${queued} · about <b>${shMin(run.total)}</b> left${run.unknown.length ? ` (no estimate yet for ${esc(run.unknown.join(", "))})` : ""}`
      : left ? `<b>To fix everything:</b> ${fixAll.jobs.length} job${fixAll.jobs.length > 1 ? "s" : ""}, about <b>${shMin(left.total)}</b> in total <span class="muted">(${left.parts.map(esc).join(" → ")})</span>${left.unknown.length ? ` <span class="muted">· ${left.unknown.length} without a time yet are not counted</span>` : ""}`
      : "<b>Nothing left to run.</b>"}</div>`;
  const runs = `<div class="small muted sh-runs">Runs: ${fmt.num(sh.open_problems || 0)} open problem${(sh.open_problems || 0) === 1 ? "" : "s"} · ${fmt.num(sh.recovered || 0)} past slot${(sh.recovered || 0) === 1 ? "" : "s"} missed (made good later)</div>`;
  if (!c) {  // the data check could not be worked out: keep the run percentage as the headline
    const rec = (p.counts || {}).recovered || 0, pct = p.pct, bad = p.due - p.completed - rec;
    return `<div class="sh-progress"><div class="sh-progress-top"><b>${Math.round(pct)}% of scheduled runs completed</b><span class="small muted">${fmt.num(p.completed)} of ${fmt.num(p.due)} due in the last ${sh.days} days${bad ? ` · ${fmt.num(bad)} not completed` : ""}</span></div>
      <div class="bar-track"><div class="bar-fill ${pct >= 99.5 ? "done" : ""}" style="width:${Math.max(2, pct)}%"></div></div>${runs}${shNetwork(sh.network)}${time}</div>`;
  }
  const head = ["IN", "US"].map((m) => { const x = c.markets[m]; return `<span class="${x.shown != null && x.shown < 100 ? "" : "good"}">${esc(x.headline)}</span>`; }).join(" · ");
  const worst = ["IN", "US"].map((m) => c.markets[m]).filter((x) => x.worst).map((x) => `${esc(x.name)}: <b>${esc(x.worst.label)}</b> ${esc(x.worst.text)}`);
  const bars = ["IN", "US"].map((m) => { const x = c.markets[m]; const w = x.pct == null ? 0 : x.pct; return `<div class="bar-track" title="${esc(x.headline)}"><div class="bar-fill ${x.shown === 100 ? "done" : ""}" style="width:${Math.max(2, w)}%"></div></div>`; }).join("");
  return `<div class="sh-progress">
    <div class="sh-progress-top"><b>${head}</b><span class="small muted">(last ${c.sessions} sessions)</span></div>
    ${bars}
    ${worst.length ? `<div class="small sh-worst">Weakest item — ${worst.join(" · ")}</div>` : ""}
    ${runs}${shNetwork(sh.network)}${shCompleteness(c)}${time}</div>`;
}
function scheduleCard(sh) {
  if (!sh || sh.error) return `<div class="card">${errorBox({ message: (sh && sh.error) || "unavailable" }, { title: "Schedule health unavailable", kind: "warning" })}</div>`;
  const worst = (cells) => cells.reduce((w, c) => (SH_RANK[c.status] > SH_RANK[w] ? c.status : w), "not_expected");
  const names = Object.keys(sh.jobs).sort((x, y) => (sh.jobs[y].critical - sh.jobs[x].critical) || x.localeCompare(y));
  const days = []; const end = new Date(sh.now).getTime() + 5.5 * 3600e3;
  for (let i = sh.days - 1; i >= 0; i--) days.push(new Date(end - i * 86400e3).toISOString().slice(0, 10));
  const cellOf = (job, day) => {
    const runs = (sh.jobs[job].runs || []).filter((c) => shDay(c.at) === day);
    return runs.length ? { runs, status: worst(runs) } : null;
  };
  const grid = `<div class="sh-grid" style="--cols:${days.length}"><div class="sh-h"></div>${days.map((d) => `<div class="sh-h" title="${esc(d)}">${esc(d.slice(8))}</div>`).join("")}
    ${names.map((job) => {
      const j = sh.jobs[job];
      if (j.interval) return `<div class="sh-job" title="runs every ~15 min">${esc(job)}</div><div class="sh-int" style="grid-column: span ${days.length}">${j.status === "ok" ? chip("good", "ran " + Math.round(j.age_minutes) + " min ago") : chip("critical", j.last ? "last run " + Math.round(j.age_minutes) + " min ago" : "no run yet")}</div>`;
      return `<div class="sh-job ${j.critical ? "crit" : ""}">${esc(job)}</div>` + days.map((d) => {
        const c = cellOf(job, d);
        return c ? `<button class="sh-cell st-${c.status}" data-sh="${esc(job)}|${d}" title="${esc(job)} ${d}: ${SH_LABEL[c.status]}"></button>` : `<div class="sh-cell st-none"></div>`;
      }).join("");
    }).join("")}</div>
    <div class="sh-legend">${["ok", "recovered", "late", "partial", "failed", "missed", "blocked", "machine_off", "not_expected"].map((s) => `<span><i class="sh-cell st-${s}"></i>${SH_LABEL[s]}</span>`).join("")}</div>`;
  const acts = sh.actions || [];
  const fixAll = acts.find((a) => a.problem === "all");
  const actBtn = (a, cls = "btn") => a.jobs && a.jobs.length ? `<button class="${cls}" data-queue='${esc(JSON.stringify(a.jobs))}'>${esc(a.title)}</button>` : (a.command ? `<span class="small">${esc(a.title)}</span>` : `<span class="small muted">${esc(a.title)}</span>`);
  const probRows = sh.problems.map((p) => {
    const mine = acts.filter((a) => a.problem === p.key);
    return `<tr><td>${chip(p.status === "late" ? "warning" : p.status === "machine_off" || p.status === "blocked" ? "neutral" : "critical", SH_LABEL[p.status])}</td><td>${esc(p.text)}</td>
      <td>${mine.map((a) => actBtn(a) + (a.step_only ? " " + actBtn({ jobs: a.step_only.jobs, title: a.step_only.title }) : "")).join(" ") || '<span class="small muted">—</span>'}</td></tr>`;
  }).join("");
  const stale = (sh.freshness || []).filter((f) => f.stale), oldS = (sh.studies || []).filter((s) => s.stale);
  const q = (sh.queues || [])[0];
  const queueLine = q ? `<p class="small ${q.state === "stopped" ? "err" : "muted"}">Queue: ${q.jobs.map((n) => { const d = q.done.find((x) => x.job === n); return `${esc(n)}${d ? " (" + (d.skipped ? "skipped, data already current" : esc(d.status)) + ")" : q.current === n ? " (running…)" : ""}`; }).join(" → ")}${q.state === "stopped" ? ` — stopped after ${esc(q.stopped_at)} failed, the rest was not started` : q.state === "done" ? " — done" : ""}</p>` : "";
  return `<div class="card"><div class="card-head"><h2>Schedule health</h2><span class="sub">last ${sh.days} days · from the installed timers and the market calendars</span></div>
    <p class="sh-sum ${sh.problems.length || stale.length || oldS.length ? "bad" : "good"}" title="Open problems still have a data impact now. Past slots that a later run made good stay in the grid, shaded.">${esc(sh.summary)}</p>
    ${shProgressBlock(sh, fixAll, q)}
    ${fixAll ? `<div class="controls"><button class="btn primary" data-queue='${esc(JSON.stringify(fixAll.jobs))}'>${esc(fixAll.title)}: ${fixAll.jobs.map(esc).join(" → ")}</button></div>` : ""}
    ${queueLine}
    ${sh.problems.length ? `<table class="tbl"><thead><tr><th>Status</th><th>Problem</th><th>What to run</th></tr></thead><tbody>${probRows}</tbody></table>` : ""}
    ${stale.length ? `<div class="section-gap"></div>${table([{ h: "Stale data", f: (f) => `${esc(f.item)} ${esc(f.market)}` }, { h: "Latest", f: (f) => fmt.date(f.latest) }, { h: "Behind", f: (f) => chip("critical", f.lag) }, { h: "Made by", f: (f) => `<span class="mono small">${esc(f.produced_by)}</span>` }, { h: "What to run", f: (f) => { const a = acts.find((x) => x.problem === `fresh|${f.item}|${f.market}`); return a ? actBtn(a) : ""; } }], stale)}` : ""}
    ${oldS.length ? `<div class="section-gap"></div>${table([{ h: "Study past its limit", f: (s) => `<span class="mono">${esc(s.study)}</span>` }, { h: "Last run", f: (s) => s.last ? esc(shDay(s.last)) + ` · ${Math.round(s.age_days)} days ago` : "never" }, { h: "Limit", n: 1, f: (s) => s.stale_days + " d" }, { h: "", f: (s) => actBtn({ jobs: [s.job], title: `Run ${s.study}${s.minutes ? ` (about ${s.minutes} minutes)` : ""}` }) }], oldS)}` : ""}
    <div class="section-gap"></div>${sh.progress && sh.progress.due ? `<p class="small muted sh-ontime">On-time runs: <b>${Math.round(sh.progress.on_time_pct)}%</b> · ${fmt.num((sh.progress.counts || {}).ok || 0)} of ${fmt.num(sh.progress.due)} due in the last ${sh.days} days started on time and ran to the end${sh.progress.today_due ? ` · today ${sh.progress.today_completed} of ${sh.progress.today_due}` : ""}</p>` : ""}${grid}<div id="sh-detail"></div>
    <div class="section-gap"></div>
    <details><summary class="small">Last ${(sh.manual_runs || []).length} runs started by a button</summary>${(sh.manual_runs || []).length ? table([{ h: "Started", f: (r) => esc(shDay(r.started) + " " + shTime(r.started)) }, { h: "Job", f: (r) => `<span class="mono">${esc(r.job)}</span>` }, { h: "Result", f: (r) => runChip(r.status === "partial" ? "problems" : r.status) }, { h: "Message", f: (r) => `<span class="small muted">${esc((r.message || "").slice(0, 160))}</span>` }], sh.manual_runs) : '<p class="small muted">None yet.</p>'}</details>
    <p class="explain">Each square is one day of a job; the worst run of the day shows. Grey is a market holiday or a run that was not needed; “machine off” means no heartbeat was written around that time (HORCRUX was off or asleep). “Blocked” means an earlier step or job failed first, so fix that one. The buttons queue jobs one after the other in dependency order (collect, then processing) and stop if one fails.</p></div>`;
}
function wireSchedule(sh) {
  if (!sh || sh.error) return;
  $$("[data-queue]").forEach((b) => b.addEventListener("click", async () => {
    b.disabled = true;
    try { await api("/api/schedule-health/run", { method: "POST", body: JSON.stringify({ jobs: JSON.parse(b.dataset.queue) }), headersJson: true }); toast("Queued: " + JSON.parse(b.dataset.queue).join(" → ")); }
    catch (e) { toast(`Couldn't queue: ${e.message}`); }
    finally { b.disabled = false; }
    pollSchedule();
  }));
  $$("[data-fill]").forEach((b) => b.addEventListener("click", async () => {
    const [market, item] = b.dataset.fill.split("|");
    b.disabled = true;
    try {
      const r = await api("/api/completeness/fill", { method: "POST", body: JSON.stringify({ market, item }), headersJson: true });
      toast(`Queued: ${r.queued.label}${r.hint ? " — " + r.hint : ""}`);
    } catch (e) { toast(`Couldn't queue: ${e.message}`); }
    finally { b.disabled = false; }
    pollSchedule();
  }));
  $$("[data-sh]").forEach((b) => b.addEventListener("click", () => {
    const [job, day] = b.dataset.sh.split("|");
    const runs = (sh.jobs[job].runs || []).filter((c) => shDay(c.at) === day);
    $("#sh-detail").innerHTML = `<div class="sh-detail"><b>${esc(job)} · ${esc(day)}</b>${runs.map((c) => `<div class="sh-run">
      <div>${chip(c.status === "ok" || c.status === "recovered" ? "good" : c.status === "late" || c.status === "pending" ? "warning" : c.status === "not_expected" || c.status === "machine_off" ? "neutral" : "critical", SH_LABEL[c.status])} <span class="mono small">${esc(shTime(c.at))} IST</span>
        ${c.run ? `<span class="small muted">started ${esc(shTime(c.run.started))}${c.run.finished ? ", finished " + esc(shTime(c.run.finished)) : ""} · ${esc(c.run.trigger)}</span>` : ""} ${c.detail ? `<span class="small ink2">${esc(c.detail)}</span>` : ""}</div>
      ${c.run && c.run.message ? `<div class="err small">${esc(c.run.message)}</div>` : ""}
      ${(c.steps || []).length ? `<div class="sh-steps">${c.steps.map((s) => `<span class="chip ${s.status === "ok" ? "good" : s.status === "blocked" ? "neutral" : "critical"}" title="${esc(s.message || "")}"><i></i>${esc(s.step)}${s.blocked_by ? " ← " + esc(s.blocked_by) : ""}</span>`).join(" ")}</div>
        ${c.steps.filter((s) => s.message && s.status !== "ok").map((s) => `<div class="small"><b>${esc(s.step)}</b>: ${esc(s.message)}${s.log_tail ? `<details><summary class="small muted">log tail</summary><pre class="log">${esc(s.log_tail)}</pre></details>` : ""}</div>`).join("")}` : ""}
      ${c.run && c.run.log_tail ? `<details><summary class="small muted">job log tail</summary><pre class="log">${esc(c.run.log_tail)}</pre></details>` : ""}</div>`).join("")}</div>`;
  }));
  if ((sh.queues || []).some((q) => q.state === "running")) pollSchedule();
}
/* While a queued job runs, only the job window (pollJobs, above) refreshes. The schedule card and the rest of the page are NOT re-drawn on every tick
   (that reset every open panel and scroll position); this poll only watches for the end, and the card is drawn once, on completion. */
function pollSchedule() {
  const t = setInterval(async () => {
    const sh = await api("/api/schedule-health", { nocache: true }).catch(() => null);
    if (!sh || !$("#sched")) { clearInterval(t); return; }
    if ((sh.queues || []).some((q) => q.state === "running")) return;
    clearInterval(t);
    $("#sched").innerHTML = scheduleCard(sh);
    wireSchedule(Object.assign({}, sh, { queues: [] }));
  }, 4000);
  pageTimers.push(t);
}
function fundamentalsCard(f) {
  if (!f) return "";
  if (f.error) return `<div class="card">${errorBox({ message: f.error }, { title: "India fundamentals status unavailable", kind: "warning" })}</div>`;
  const st = f.state, k = f.stored, pct = (n) => k.symbols ? fmt.pctPlain(n / k.symbols) : "—";
  const reasons = Object.entries(f.reasons || {}).sort((a, b) => b[1] - a[1]).slice(0, 8);
  return `<div class="card"><div class="card-head"><h2>India fundamentals · background</h2>
      ${st.paused ? chip("critical", "paused") : f.due_total ? chip("running", "working through the queue") : chip("good", "up to date")}</div>
    ${st.paused ? `${errorBox({ message: st.reason || "NSE blocked two runs in a row.", hint: "Wait a few hours for NSE to lift the limit, then press Resume (or run: jineeei fundamentals-trickle --resume)." }, { title: "Paused after NSE blocked two runs in a row" })}
      <div class="controls" style="margin-top:10px"><button class="btn primary" data-job="fundamentals-resume">Resume India fundamentals</button></div><div class="section-gap"></div>` : ""}
    <div class="grid g4 mini">
      <div class="tile"><div class="label">P/E + industry (≤30 days old)</div><div class="value sm">${fmt.num(k.quote_30d)} <span class="small muted">of ${fmt.num(k.symbols)}</span></div><div class="meta">${pct(k.quote_30d)}</div></div>
      <div class="tile"><div class="label">Results for ${fmt.date(f.quarters[1])}+</div><div class="value sm">${fmt.num(k.results_latest_q)}</div><div class="meta">${pct(k.results_latest_q)} of liquid stocks</div></div>
      <div class="tile"><div class="label">FII/DII for ${fmt.date(f.quarters[1])}+</div><div class="value sm">${fmt.num(k.holdings_latest_q)}</div><div class="meta">${pct(k.holdings_latest_q)} of liquid stocks</div></div>
      <div class="tile"><div class="label">Still to fetch</div><div class="value sm">${fmt.num(f.due_total)} requests</div><div class="meta">≈${fmt.num(f.slices_needed)} slices of 45, one every 15 min · ${fmt.num(k.pending_files)} files waiting</div></div>
    </div>
    ${reasons.length ? `<div class="section-gap"></div>${table([{ h: "Due because", f: (r) => esc(r[0]) }, { h: "Requests", n: 1, f: (r) => fmt.num(r[1]) }], reasons)}` : ""}
    <p class="explain">Fetched a little at a time (one request every ~6 s, 45 per slice) so NSE doesn't block this IP. Only missing or stale data is fetched: results once a company files them, shareholding once a quarter, P/E monthly (it is recomputed daily from earnings and prices).
      Two failed requests in a row end a slice; two failed slices in a row pause it and send an alert. Last run: ${esc((st.last_run || "never").replace("T", " ").slice(0, 16))} — ${esc(st.last_message || "")}</p></div>`;
}
/* The job window. Updated IN PLACE: the frames are built once per set of jobs, then only the header, the error line and the log text change, and
   only when they differ. A running job's log keeps its scroll position (and follows the newest line while it is at the bottom), so it no longer
   jumps back to the top every 2 seconds. */
function renderJobs(jobs) {
  const el = $("#jobs"); if (!el) return;
  const list = jobs.slice(0, 6);
  if (!list.length) { el.dataset.key = ""; el.innerHTML = '<p class="small muted">No jobs run from this page since the dashboard started.</p>'; return; }
  const key = list.map((x) => x.id).join(",");
  if (el.dataset.key !== key) {
    el.dataset.key = key;
    el.innerHTML = list.map((x) => `<div class="job-box" data-jid="${esc(String(x.id))}"><div class="section-gap"></div><div class="card-head" data-h></div><div data-e></div><pre class="log" data-l></pre></div>`).join("");
  }
  const put = (node, html) => { if (node.dataset.sig !== html) { node.dataset.sig = html; node.innerHTML = html; } };
  list.forEach((x) => {
    const box = [...el.children].find((c) => c.dataset.jid === String(x.id)); if (!box) return;
    put(box.querySelector("[data-h]"), `<div><b>${esc(x.label)}</b> <span class="small muted">${x.started ? `started ${esc(String(x.started).replace("T", " "))}` : `${esc(x.status || "queued")} · requested ${esc(String(x.requested || "").replace("T", " "))}`}</span></div>${runChip(x.status)}`);
    put(box.querySelector("[data-e]"), x.summary ? `<div class="err small">${esc(x.summary)}</div>` : "");
    const pre = box.querySelector("[data-l]"), text = (x.log || []).slice(-60).join("\n") || "…";
    if (pre.textContent !== text) {
      const first = !pre.dataset.seen, atEnd = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24;
      pre.dataset.seen = "1"; pre.textContent = text;
      if (first || atEnd) pre.scrollTop = pre.scrollHeight;
    }
  });
}
function pollJobs() {
  clearTimers();
  const t = setInterval(async () => {
    const j = await api("/api/jobs").catch(() => null);
    if (!j) return;
    renderJobs(j.jobs);
    if (!j.jobs.some((x) => x.status === "running")) clearTimers();
  }, 2000);
  pageTimers.push(t);
}

