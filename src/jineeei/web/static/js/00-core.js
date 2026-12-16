/* Jineeei dashboard — single-page app, no external dependencies. */
"use strict";

/* ------------------------------------------------------------------ utilities */
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ESC[c]);
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : v; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};

/** Errors carry what went wrong (message), what to do (hint) and a code from the server. */
class ApiError extends Error {
  constructor(message, { hint = null, code = "error", status = 0, run = null } = {}) { super(message); this.hint = hint; this.code = code; this.status = status; this.run = run; }
}
async function fetchApi(path, opts = {}) {
  const headers = { Accept: "application/json" };
  if (opts.method && opts.method !== "GET") headers["X-Jineeei-Action"] = "1";
  if (opts.headersJson) headers["Content-Type"] = "application/json";
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), opts.timeout || 120000);
  const page = opts.pageSignal; // the page's own signal: leaving the page cancels what it still waits for
  if (page) { if (page.aborted) ctl.abort(); else page.addEventListener("abort", () => ctl.abort(), { once: true }); }
  let r;
  try {
    const { headersJson, timeout, pageSignal, ...rest } = opts;
    r = await fetch(path, { ...rest, headers, signal: ctl.signal });
  } catch (e) {
    if (page && page.aborted) throw new ApiError("Left the page.", { code: "stale" });
    if (e.name === "AbortError") throw new ApiError("The server took too long to answer.", { code: "timeout", hint: "A heavy query may still be running; try again in a minute." });
    throw new ApiError("The dashboard server isn't answering.", { code: "offline",
      hint: "It may be restarting (wait a few seconds). If it stays down, on the server run: sudo systemctl status jineeei-web" });
  } finally { clearTimeout(timer); }
  const body = await r.json().catch(() => null);
  if (!r.ok) {
    const msg = body?.error || (typeof body?.detail === "string" ? body.detail : null) || `HTTP ${r.status} ${r.statusText}`;
    throw new ApiError(msg, { hint: body?.hint, code: body?.code || "http", status: r.status, run: body?.run || null });
  }
  if (body === null) throw new ApiError("The server sent something that isn't data.", { code: "bad_response", hint: "Reload the page; if it persists, check journalctl -u jineeei-web." });
  return body;
}

/* ------------------------------------------------------------------ loading management
   Every request shows a thin animated bar and a "Loading…/Saving…" pill. Reads are cached (memory and localStorage):
   a page you have seen opens at once from the cache and is refreshed in the background (the page redraws only if
   the data changed). Any save clears the cache. After a save the page stays on screen as it was, under the bar,
   until the new version is ready. */
const BUILD = ((document.currentScript && document.currentScript.src.match(/[?&]v=(\w+)/)) || [])[1] || "0";
const LS_PREFIX = "jc1:", FRESH_MS = 5000, STALE_MAX_MS = 12 * 3600 * 1000, LS_MAX_BYTES = 300000;
const apiCache = new Map(), revalidating = new Set();
const cacheable = (path) => path.startsWith("/api/") && !/\/(prices|symbols|export|intraday)\b|^\/api\/live\//.test(path);  // a saved copy of a live price is never shown
let inflight = 0, inflightWrites = 0, busyShowTimer = null, busyShownAt = 0;
function cacheGet(path) {
  let e = apiCache.get(path);
  if (!e) {
    try { const raw = localStorage.getItem(LS_PREFIX + path); if (raw) { const o = JSON.parse(raw); if (o.b === BUILD) { e = o; apiCache.set(path, e); } } } catch { /* no storage */ }
  }
  return e && Date.now() - e.t <= STALE_MAX_MS ? e : null;
}
function cachePut(path, s) {
  const e = { t: Date.now(), b: BUILD, s };
  apiCache.set(path, e);
  if (s.length > LS_MAX_BYTES) return;
  try { localStorage.setItem(LS_PREFIX + path, JSON.stringify(e)); }
  catch { dropStored(); }
}
function dropStored() { try { Object.keys(localStorage).filter((k) => k.startsWith(LS_PREFIX)).forEach((k) => localStorage.removeItem(k)); } catch { /* no storage */ } }
function dropCache() { apiCache.clear(); dropStored(); }
function busyEl() {
  let el = document.getElementById("busy");
  if (!el) {
    el = document.createElement("div"); el.id = "busy"; el.className = "busy"; el.setAttribute("role", "status"); el.hidden = true;
    el.innerHTML = '<div class="busy-bar"></div><div class="busy-pill"><i class="spin"></i><span id="busy-text">Loading…</span></div>';
    document.body.appendChild(el);
  }
  return el;
}
function busy(d, write) {
  inflight += d; if (write) inflightWrites += d;
  if (inflight > 0) {
    if (!busyShowTimer && busyEl().hidden) busyShowTimer = setTimeout(() => { // short requests never flash the bar
      busyShowTimer = null; if (inflight <= 0) return;
      const el = busyEl(); $("#busy-text", el).textContent = inflightWrites > 0 ? "Saving…" : "Loading…"; el.hidden = false; busyShownAt = Date.now();
    }, 150);
    else if (!busyEl().hidden) $("#busy-text").textContent = inflightWrites > 0 ? "Saving…" : "Loading…";
  } else {
    clearTimeout(busyShowTimer); busyShowTimer = null;
    const el = busyEl();
    if (!el.hidden) setTimeout(() => { if (inflight <= 0) el.hidden = true; }, Math.max(0, 350 - (Date.now() - busyShownAt)));
  }
}
/* Navigation guard: every page read belongs to the page that asked for it. Leaving the page (or rebuilding it) cancels its requests, and a late
   answer is dropped: the old page's code simply never continues, so it can't write into the new page ("Cannot set properties of null").
   Identical reads that are in flight at the same time share one request. `global: true` marks a read that is not tied to a page. */
let pageCtl = new AbortController(), pageEpoch = 0;
const inflightGets = new Map();
const NEVER = () => new Promise(() => {});
function newPage() { pageCtl.abort(); pageCtl = new AbortController(); pageEpoch++; inflightGets.clear(); }
async function api(path, opts = {}) {
  const get = !opts.method || opts.method === "GET";
  if (get && !opts.global) {
    const mine = pageEpoch;
    let p = inflightGets.get(path);
    if (!p) { p = apiRead(path, { ...opts, pageSignal: pageCtl.signal }).finally(() => { if (inflightGets.get(path) === p) inflightGets.delete(path); }); inflightGets.set(path, p); }
    try { const body = await p; return mine === pageEpoch ? body : NEVER(); }
    catch (e) { return mine !== pageEpoch || e.code === "stale" ? NEVER() : Promise.reject(e); }
  }
  return apiRead(path, opts);
}
async function apiRead(path, opts = {}) {
  const get = !opts.method || opts.method === "GET";
  const quiet = opts.quiet || /\/(prices|symbols)\b/.test(path);
  const useCache = get && !opts.nocache && cacheable(path);
  if (useCache) {
    const e = cacheGet(path);
    if (e) { if (Date.now() - e.t > FRESH_MS) revalidate(path, opts); return JSON.parse(e.s); }
  }
  if (!quiet) busy(1, !get);
  try {
    const body = await fetchApi(path, opts);
    if (!get) dropCache(); else if (useCache) cachePut(path, JSON.stringify(body));
    return body;
  } finally { if (!quiet) busy(-1, !get); }
}
/** Refreshes a cached read in the background; if the data changed, the page redraws once (softly). */
async function revalidate(path, opts) {
  if (revalidating.has(path)) return;
  revalidating.add(path);
  try {
    const before = apiCache.get(path), body = await fetchApi(path, opts), s = JSON.stringify(body);
    cachePut(path, s);
    if (before && before.s !== s) softRefresh();
  } catch { /* keep what is on screen */ } finally { revalidating.delete(path); }
}
/* A soft refresh rebuilds the page with fresher data. Panels the reader opened (<details>) must stay open: each is keyed by its section
   (nearest id / data-sec) and its summary text with the numbers taken out, so "India data 93% complete" still matches at 94%. */
function detailsKey(d) {
  const s = d.querySelector(":scope > summary"), host = d.parentElement && d.parentElement.closest("[id],[data-sec]");
  const text = (s ? s.textContent : "").replace(/[\d.,%₹$+−-]+/g, "#").replace(/\s+/g, " ").trim().slice(0, 80);
  return `${host ? host.id || host.dataset.sec || "" : ""}|${text}`;
}
function openDetailsKeys(root) { return new Set([...(root ? root.querySelectorAll("details[open]") : [])].map(detailsKey)); }
function reopenDetails(root, keys) {
  if (!root || !keys || !keys.size) return;
  root.querySelectorAll("details:not([open])").forEach((d) => { if (keys.has(detailsKey(d))) d.open = true; });
}
let softTimer = null;
function softRefresh() {
  clearTimeout(softTimer);
  softTimer = setTimeout(() => {
    const a = document.activeElement;
    if (location.hash !== renderedHash || refreshesThisVisit >= 3 || document.querySelector("dialog[open]") || (a && $("#main").contains(a) && /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName))) return;
    refreshesThisVisit++; route();
  }, 300);
}
function whenIdle(max = 25000) {
  return new Promise((resolve) => {
    const t0 = Date.now(), done = () => inflight <= 0 || Date.now() - t0 > max;
    const check = () => { if (!done()) { setTimeout(check, 50); return; } requestAnimationFrame(() => requestAnimationFrame(() => (done() ? resolve() : check()))); };
    check();
  });
}
/* Research tabs show the last stored run (the dashboard never computes a study). "Run" queues it for the job-runner process, one job at a time, and
   this waits for it by polling the job; the page shows the new result when it is done. */
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function readStudy(path, box, { fresh = false } = {}) {
  let run = null;
  try { const d = await api(path); if (!fresh) return d; run = d.stored?.run || null; }
  catch (e) { if (!fresh || !e.run) throw e; run = e.run; }
  if (!run) throw new ApiError("This study can't be queued from here.", { code: "error" });
  const job = await api("/api/studies/run", { method: "POST", body: JSON.stringify(run), headersJson: true });
  await waitForJob(job.id, box, run.label || "The study");
  return api(path, { nocache: true });
}
async function waitForJob(id, box, label) {
  const t0 = Date.now();
  for (;;) {
    const j = await api(`/api/jobs/${id}`, { quiet: true, nocache: true });
    if (!document.body.contains(box)) return NEVER();
    if (j.status === "ok" || j.status === "problems") { dropCache(); return j; }
    if (j.status === "failed" || j.status === "cancelled") throw new ApiError(`${label} did not finish: ${j.summary || j.status}.`, { code: "job_failed", hint: "See Data > Jobs for the log." });
    const waited = Math.round((Date.now() - t0) / 1000);
    const tail = (j.log || []).slice(-3).join("\n");
    box.innerHTML = `<div class="card loading">${j.status === "queued" ? `Queued for the job runner (${waited} s).${waited > 60 ? " If this stays queued, the job runner may not be running: sudo systemctl status jineeei-jobrunner" : ""}` : `Running in the job runner (${waited} s)…`}${tail ? `<pre class="log">${esc(tail)}</pre>` : ""}</div>`;
    await sleep(3000);
  }
}
/** An error card: message, hint, and an optional retry button. */
function errorBox(e, { title = null, retry = false, runNow = false, kind = "critical" } = {}) {
  const hint = e.hint ? `<div class="hint">${esc(e.hint)}</div>` : "";
  return `<div class="banner ${kind}"><div class="ico">!</div><div class="grow"><b>${esc(title || e.message)}</b>${title ? `<div>${esc(e.message)}</div>` : ""}${hint}</div>${runNow ? '<button class="btn small-btn primary" data-runnow>Run now</button>' : retry ? '<button class="btn small-btn" data-retry>Try again</button>' : ""}</div>`;
}
function showError(el, e, opts = {}) {
  if (!el) return;
  el.innerHTML = errorBox(e, { ...opts, retry: !!opts.retry, runNow: !!opts.runNow });
  const b = $("[data-retry]", el);
  if (b && opts.retry) b.addEventListener("click", opts.retry);
  const r = $("[data-runnow]", el);
  if (r && opts.runNow) r.addEventListener("click", opts.runNow);
}
function toast(msg, kind = "critical") {
  let box = $("#toasts");
  if (!box) { box = document.createElement("div"); box.id = "toasts"; document.body.appendChild(box); }
  const t = document.createElement("div");
  t.className = `toast ${kind}`; t.textContent = msg; box.appendChild(t);
  setTimeout(() => t.remove(), 7000);
}
const setHtml = (el, html) => { if (el && el.innerHTML !== html) el.innerHTML = html; };
/** A toast with one button (the Trades "undo"). The button is disabled while its action runs; a failure is shown in the toast and nothing else changes. */
function toastAction(msg, kind, label, action) {
  let box = $("#toasts");
  if (!box) { box = document.createElement("div"); box.id = "toasts"; document.body.appendChild(box); }
  const t = document.createElement("div");
  t.className = `toast ${kind}`;
  const text = document.createElement("span"); text.textContent = msg + " ";
  const b = document.createElement("button"); b.type = "button"; b.className = "btn sm"; b.textContent = label;
  t.append(text, b); box.appendChild(t);
  let gone = setTimeout(() => t.remove(), 10000);
  b.addEventListener("click", async () => {
    clearTimeout(gone); b.disabled = true; b.textContent = "…";
    try { await action(); t.remove(); }
    catch (e) { text.textContent = `${e.message} `; t.className = "toast critical"; b.remove(); gone = setTimeout(() => t.remove(), 8000); }
  });
}
window.addEventListener("unhandledrejection", (ev) => { toast(ev.reason?.message || String(ev.reason)); });

const nfIN = new Intl.NumberFormat("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const nfUS = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const nfCompact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
const nfInt = new Intl.NumberFormat("en-US");
const fmt = {
  pct(v, d = 1) { return v == null ? "—" : `${v > 0 ? "+" : ""}${(v * 100).toFixed(d)}%`; },
  pctPlain(v, d = 0) { return v == null ? "—" : `${(v * 100).toFixed(d)}%`; },
  price(v, m) { if (v == null) return "—"; return m === "IN" ? `₹${nfIN.format(v)}` : `$${nfUS.format(v)}`; },
  num(v) { return v == null ? "—" : nfInt.format(Math.round(v)); },
  qty(v) { return v == null ? "—" : String(+Number(v).toFixed(4)); }, // shares: whole in India, fractional (up to 4 places) in the US
  compact(v) { return v == null ? "—" : nfCompact.format(v); },
  money(v, m) {
    if (v == null) return "—";
    const in1 = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });
    if (m === "IN") return v >= 1e7 ? `₹${in1.format(v / 1e7)} Cr` : `₹${in1.format(v / 1e5)} L`;
    return `$${nfCompact.format(v)}`;
  },
  x(v) { return v == null ? "—" : `${v.toFixed(1)}×`; },
  date(iso) { if (!iso) return "—"; const d = new Date(iso + "T00:00:00"); return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }); },
};
const delta = (v, d = 1) => v == null ? '<span class="muted">—</span>'
  : `<span class="delta ${v > 0 ? "up" : v < 0 ? "down" : ""}">${v > 0 ? "▲" : v < 0 ? "▼" : "•"} ${fmt.pct(v, d)}</span>`;
// Profit growth for a table cell: the % when it means something; "n/m" (with the margin change in points) when the base is near zero, a loss or a sign flip;
// "—" with the reason on hover when the base quarter is not stored. `why` and `chg` come from the API (services.growth_cell).
const growthCell = (v, why, chg, d = 0) => {
  if (v != null) return delta(v, d);
  const pts = chg == null ? "" : ` <span class="small muted">margin ${chg >= 0 ? "+" : "−"}${Math.abs(chg * 100).toFixed(1)} pts</span>`;
  if (why && why.startsWith("n/m")) return `<span class="muted" title="${esc(why.slice(5))}">n/m</span>${pts}`;
  return `<span class="muted" title="${esc(why || "")}">—</span>`;
};
const chip = (kind, label) => `<span class="chip ${kind}"><i></i>${esc(label)}</span>`;
const runChip = (status) => ({
  ok: chip("good", "ok"), empty: chip("warning", "empty"), not_published: chip("neutral", "not published"),
  error: chip("critical", "error"), running: chip("running", "running"), failed: chip("critical", "failed"),
  problems: chip("warning", "finished · findings to review"),
}[status] || chip("neutral", status || "—"));
const stockLink = (m, s) => `<a href="#/stock/${m}/${encodeURIComponent(s)}">${esc(s)}</a>`;

/* ------------------------------------------------------------------ charts */
const charts = new Set(); // render closures, re-run on resize/theme change
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => charts.forEach((f) => f()), 150);
});
function mount(el, draw) {
  const run = () => { if (document.body.contains(el)) draw(); else charts.delete(run); };
  charts.add(run); run();
}
const SVGNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function niceTicks(min, max, count = 4) {
  if (!isFinite(min) || !isFinite(max)) return [0, 1];
  if (min === max) { const p = Math.abs(min) || 1; min -= p * 0.05; max += p * 0.05; }
  const span = max - min, step0 = span / count, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count + 1);
  const ticks = [];
  for (let v = Math.floor(min / step) * step; ; v += step) { ticks.push(+v.toFixed(10)); if (v >= max - step * 1e-9) break; }
  return ticks;
}
/** The fewest decimals (1 to 5) at which every tick prints as itself and no two ticks print the same. */
function axisDecimals(ticks) {
  for (let dp = 1; dp <= 5; dp++) {
    const L = ticks.map((t) => t.toFixed(dp));
    if (ticks.every((t) => Math.abs(+t.toFixed(dp) - t) < 1e-9) && new Set(L).size === L.length) return dp;
  }
  return 5;
}
function dateTickIdx(dates, width) {
  const maxTicks = Math.max(2, Math.floor(width / 80));
  const idx = [];
  let prevKey = null;
  const spanDays = (new Date(dates.at(-1)) - new Date(dates[0])) / 864e5;
  const byYear = spanDays > 900, byQuarter = spanDays > 400 && !byYear, byDay = spanDays <= 75;
  dates.forEach((d, i) => {
    const y = d.slice(0, 4), mo = +d.slice(5, 7);
    const key = byDay ? d : byYear ? y : byQuarter ? `${y}-${Math.floor((mo - 1) / 3)}` : d.slice(0, 7);
    if (byDay && i === 0) { idx.push(0); prevKey = key; return; }
    if (key !== prevKey) { if (prevKey !== null) idx.push(i); prevKey = key; }
  });
  const every = Math.ceil(idx.length / maxTicks);
  return idx.filter((_, k) => k % every === 0);
}
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const dateLabel = (d, span) => span <= 75 ? `${+d.slice(8, 10)} ${MONTHS[+d.slice(5, 7) - 1]}` : span > 900 ? d.slice(0, 4) : `${MONTHS[+d.slice(5, 7) - 1]}${d.slice(5, 7) === "01" || span > 400 ? " " + d.slice(2, 4) : ""}`;

function tipFor(host) {
  let t = $(".tip", host);
  if (!t) { t = document.createElement("div"); t.className = "tip hidden"; host.appendChild(t); }
  return t;
}
function placeTip(tip, host, x, y) {
  tip.classList.remove("hidden");
  const w = tip.offsetWidth, hw = host.clientWidth;
  tip.style.left = `${Math.min(Math.max(0, x + 14), hw - w)}px`;
  tip.style.top = `${Math.max(0, y - 10)}px`;
}

/** Time-series lines on ONE y-axis. series: [{name, color, values:[]}] aligned to dates. */
function lineChart(host, { dates, series, height = 220, yFmt = (v) => fmt.compact(v), tipFmt, baseline, log = false, tipRows = null, shade = null, legend = true, yDecimals = false }) {
  host.classList.add("chart");
  mount(host, () => {
    host.innerHTML = "";
    if (legend && series.length > 1) {
      host.insertAdjacentHTML("beforeend", `<div class="legend">${series.map((s) =>
        `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div>`);
    }
    const W = host.clientWidth || 600, H = height, m = { l: 56, r: 12, t: 8, b: 22 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b, n = dates.length;
    const all = series.flatMap((s) => s.values).filter((v) => v != null && isFinite(v));
    if (!n || !all.length) { host.insertAdjacentHTML("beforeend", '<div class="muted small">No data yet.</div>'); return; }
    let lo = Math.min(...all), hi = Math.max(...all);
    if (baseline != null) { lo = Math.min(lo, baseline); hi = Math.max(hi, baseline); }
    const useLog = log && lo > 0;
    const ticks = useLog ? [0, 1, 2, 3, 4].map((k) => lo * (hi / lo) ** (k / 4)) : niceTicks(lo, hi);
    const y0 = ticks[0], y1 = ticks.at(-1);
    const dp = yDecimals ? axisDecimals(ticks) : 0;  // a tiny range (a flat line) needs more decimals, or every label reads the same
    const X = (i) => m.l + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
    const Y = useLog ? (v) => m.t + ih - ((Math.log(v) - Math.log(y0)) / (Math.log(y1) - Math.log(y0) || 1)) * ih
      : (v) => m.t + ih - ((v - y0) / (y1 - y0 || 1)) * ih;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, host);
    if (shade && shade.length) {  // regime bands behind the lines: [{from: i0, to: i1, color, opacity, hatch}]
      const defs = svg("defs", {}, s);
      const pat = svg("pattern", { id: "hatch45", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
      svg("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: cssVar("--muted"), "stroke-width": 2 }, pat);
      shade.forEach((b) => {
        const x0 = X(b.from) - (n > 1 ? iw / (n - 1) / 2 : 0), x1 = X(b.to) + (n > 1 ? iw / (n - 1) / 2 : 0);
        svg("rect", { x: Math.max(m.l, x0), y: m.t, width: Math.max(1, Math.min(W - m.r, x1) - Math.max(m.l, x0)), height: ih,
          fill: b.hatch ? "url(#hatch45)" : b.color, opacity: b.opacity ?? 0.14 }, s);
      });
    }
    ticks.forEach((t) => {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid-line" }, s);
      svg("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, s).textContent = yDecimals ? t.toFixed(dp) : yFmt(t);
    });
    if (baseline != null) svg("line", { x1: m.l, x2: W - m.r, y1: Y(baseline), y2: Y(baseline), class: "axis-line" }, s);
    const span = (new Date(dates.at(-1)) - new Date(dates[0])) / 864e5;
    dateTickIdx(dates, iw).forEach((i) => {
      svg("text", { x: X(i), y: H - 4, "text-anchor": "middle" }, s).textContent = dateLabel(dates[i], span);
    });
    series.forEach((se) => {
      let d = "", pen = false;
      se.values.forEach((v, i) => {
        if (v == null || !isFinite(v)) { pen = false; return; }
        d += `${pen ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`; pen = true;
      });
      svg("path", { d, fill: "none", stroke: se.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, s);
    });
    // crosshair + tooltip
    const xh = svg("line", { y1: m.t, y2: m.t + ih, class: "xhair hidden" }, s);
    const dots = series.map((se) => svg("circle", { r: 4, fill: se.color, stroke: cssVar("--surface"), "stroke-width": 2, class: "hidden" }, s));
    const tip = tipFor(host);
    const hit = svg("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, s);
    hit.addEventListener("pointermove", (e) => {
      const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / iw) * (n - 1))));
      xh.setAttribute("x1", X(i)); xh.setAttribute("x2", X(i)); xh.classList.remove("hidden");
      series.forEach((se, k) => {
        const v = se.values[i];
        if (v == null) { dots[k].classList.add("hidden"); return; }
        dots[k].setAttribute("cx", X(i)); dots[k].setAttribute("cy", Y(v)); dots[k].classList.remove("hidden");
      });
      tip.innerHTML = `<div class="t">${fmt.date(dates[i])}</div>` + (tipRows ? tipRows(i) : series.map((se) =>
        `<div class="r"><span><i style="background:${se.color}"></i>${esc(se.name)}</span><b>${(tipFmt || yFmt)(se.values[i])}</b></div>`).join(""));
      placeTip(tip, host, (X(i) / W) * host.clientWidth, (e.clientY - r.top));
    });
    hit.addEventListener("pointerleave", () => { xh.classList.add("hidden"); dots.forEach((d) => d.classList.add("hidden")); tip.classList.add("hidden"); });
  });
}

/** Bars. Diverging around `center` (blue above, red below) or one colour.
 *  labels: dates (time axis) or category strings. */
function barChart(host, { labels, values, height = 180, center = null, yFmt = (v) => fmt.compact(v), tipFmt,
  time = true, directLabels = false, color, tipTitle, line = null, lineName = "", barName = "Value", colors = null }) {
  host.classList.add("chart");
  mount(host, () => {
    host.innerHTML = "";
    const W = host.clientWidth || 600, H = height, m = { l: 56, r: 12, t: directLabels ? 18 : 8, b: 22 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b, n = values.length;
    const vals = values.concat(line || []).filter((v) => v != null && isFinite(v));
    if (!n || !vals.length) { host.innerHTML = '<div class="muted small">No data yet.</div>'; return; }
    if (line) host.insertAdjacentHTML("afterbegin", `<div class="legend"><span><i style="background:${color || cssVar("--s1")};height:8px"></i>${esc(barName)}</span><span><i style="background:${cssVar("--s2")}"></i>${esc(lineName)}</span></div>`);
    const base = center ?? 0;
    const ticks = niceTicks(Math.min(base, ...vals), Math.max(base, ...vals));
    const y0 = ticks[0], y1 = ticks.at(-1);
    const Y = (v) => m.t + ih - ((v - y0) / (y1 - y0 || 1)) * ih;
    const step = iw / n, bw = Math.max(1, Math.min(step - 2, 48));
    const X = (i) => m.l + i * step + (step - bw) / 2;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, host);
    ticks.forEach((t) => {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid-line" }, s);
      svg("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, s).textContent = yFmt(t);
    });
    const up = color || cssVar("--up"), down = color || cssVar("--down");
    const bars = values.map((v, i) => {
      if (v == null || !isFinite(v)) return null;
      const top = Math.min(Y(v), Y(base)), h = Math.max(1, Math.abs(Y(v) - Y(base)));
      const r = Math.min(4, bw / 2, h);
      // rounded data-end, square at the baseline
      const x = X(i), w = bw, isUp = v >= base;
      const d = isUp
        ? `M${x},${top + h}V${top + r}Q${x},${top} ${x + r},${top}H${x + w - r}Q${x + w},${top} ${x + w},${top + r}V${top + h}Z`
        : `M${x},${top}V${top + h - r}Q${x},${top + h} ${x + r},${top + h}H${x + w - r}Q${x + w},${top + h} ${x + w},${top + h - r}V${top}Z`;
      const p = svg("path", { d, fill: colors ? colors[i] : isUp ? up : down }, s);
      if (directLabels) {
        svg("text", { x: x + w / 2, y: isUp ? top - 4 : top + h + 12, "text-anchor": "middle", class: "label-strong" }, s)
          .textContent = (tipFmt || yFmt)(v);
      }
      return p;
    });
    svg("line", { x1: m.l, x2: W - m.r, y1: Y(base), y2: Y(base), class: "axis-line" }, s);
    if (line) {
      let d = "", pen = false;
      line.forEach((v, i) => { if (v == null || !isFinite(v)) { pen = false; return; } d += `${pen ? "L" : "M"}${(X(i) + bw / 2).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; });
      svg("path", { d, fill: "none", stroke: cssVar("--s2"), "stroke-width": 2, "stroke-linejoin": "round" }, s);
    }
    if (time) {
      const span = (new Date(labels.at(-1)) - new Date(labels[0])) / 864e5;
      dateTickIdx(labels, iw).forEach((i) => {
        svg("text", { x: X(i) + bw / 2, y: H - 4, "text-anchor": "middle" }, s).textContent = dateLabel(labels[i], span);
      });
    } else {
      const every = Math.ceil(n / Math.max(1, Math.floor(iw / 44)));
      labels.forEach((l, i) => {
        if (i % every === 0) svg("text", { x: X(i) + bw / 2, y: H - 4, "text-anchor": "middle" }, s).textContent = l;
      });
    }
    const tip = tipFor(host);
    const hit = svg("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, s);
    hit.addEventListener("pointermove", (e) => {
      const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.floor((px - m.l) / step)));
      bars.forEach((b, k) => b && b.setAttribute("opacity", k === i ? 1 : 0.55));
      tip.innerHTML = `<div class="t">${time ? fmt.date(labels[i]) : esc(tipTitle ? tipTitle(i) : labels[i])}</div>
        <div class="r"><span>${esc(barName)}</span><b>${(tipFmt || yFmt)(values[i])}</b></div>` +
        (line ? `<div class="r"><span>${esc(lineName)}</span><b>${(tipFmt || yFmt)(line[i])}</b></div>` : "");
      placeTip(tip, host, (X(i) / W) * host.clientWidth, e.clientY - r.top);
    });
    hit.addEventListener("pointerleave", () => { bars.forEach((b) => b && b.setAttribute("opacity", 1)); tip.classList.add("hidden"); });
  });
}

/** Clustered columns on the left axis with a line on a right axis (e.g. results vs share price).
 *  bars: [{name, values, color}], line: {name, values, color}. */
function comboChart(host, { labels, bars, line, height = 230, yFmt = (v) => fmt.compact(v), y2Fmt = (v) => fmt.compact(v), tipTitle }) {
  host.classList.add("chart");
  mount(host, () => {
    host.innerHTML = "";
    const W = host.clientWidth || 600, H = height, m = { l: 56, r: 56, t: 8, b: 22 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b, n = labels.length;
    const finite = (a) => a.filter((v) => v != null && isFinite(v));
    const bv = finite(bars.flatMap((b) => b.values)), lv = finite(line.values);
    if (!n || !bv.length) { host.innerHTML = '<div class="muted small">No data yet.</div>'; return; }
    host.insertAdjacentHTML("afterbegin", `<div class="legend">${bars.map((b) => `<span><i style="background:${b.color};height:8px"></i>${esc(b.name)}</span>`).join("")}<span><i style="background:${line.color}"></i>${esc(line.name)} (right axis)</span></div>`);
    const t1 = niceTicks(Math.min(0, ...bv), Math.max(0, ...bv)), a0 = t1[0], a1 = t1.at(-1);
    const t2 = lv.length ? niceTicks(Math.min(...lv) * 0.9, Math.max(...lv) * 1.05) : [0, 1], c0 = t2[0], c1 = t2.at(-1);
    const Y1 = (v) => m.t + ih - ((v - a0) / (a1 - a0 || 1)) * ih, Y2 = (v) => m.t + ih - ((v - c0) / (c1 - c0 || 1)) * ih;
    const step = iw / n, gap = Math.min(10, step * 0.25), bw = Math.max(2, Math.min(34, (step - gap) / bars.length));
    const X0 = (i) => m.l + i * step + (step - bw * bars.length) / 2;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, host);
    t1.forEach((t) => {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y1(t), y2: Y1(t), class: "grid-line" }, s);
      svg("text", { x: m.l - 8, y: Y1(t) + 4, "text-anchor": "end" }, s).textContent = yFmt(t);
    });
    t2.forEach((t) => svg("text", { x: W - m.r + 8, y: Y2(t) + 4, "text-anchor": "start" }, s).textContent = y2Fmt(t));
    svg("line", { x1: m.l, x2: W - m.r, y1: Y1(0), y2: Y1(0), class: "axis-line" }, s);
    const rects = bars.map((b, k) => b.values.map((v, i) => {
      if (v == null || !isFinite(v)) return null;
      const y = Math.min(Y1(v), Y1(0)), h = Math.max(1, Math.abs(Y1(v) - Y1(0)));
      return svg("rect", { x: X0(i) + k * bw, y, width: bw - 1, height: h, rx: 2, fill: b.color }, s);
    }));
    let d = "", pen = false;
    line.values.forEach((v, i) => { if (v == null || !isFinite(v)) { pen = false; return; } d += `${pen ? "L" : "M"}${(X0(i) + bw * bars.length / 2).toFixed(1)},${Y2(v).toFixed(1)}`; pen = true; });
    svg("path", { d, fill: "none", stroke: line.color, "stroke-width": 2.5, "stroke-linejoin": "round" }, s);
    line.values.forEach((v, i) => { if (v != null && isFinite(v)) svg("circle", { cx: X0(i) + bw * bars.length / 2, cy: Y2(v), r: 3.5, fill: line.color }, s); });
    labels.forEach((l, i) => svg("text", { x: m.l + i * step + step / 2, y: H - 4, "text-anchor": "middle" }, s).textContent = l);
    const tip = tipFor(host);
    const hit = svg("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, s);
    hit.addEventListener("pointermove", (e) => {
      const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.floor((px - m.l) / step)));
      rects.forEach((row) => row.forEach((x, k) => x && x.setAttribute("opacity", k === i ? 1 : 0.5)));
      tip.innerHTML = `<div class="t">${esc(tipTitle ? tipTitle(i) : labels[i])}</div>`
        + bars.map((b) => `<div class="r"><span>${esc(b.name)}</span><b>${yFmt(b.values[i])}</b></div>`).join("")
        + `<div class="r"><span>${esc(line.name)}</span><b>${line.values[i] == null ? "—" : y2Fmt(line.values[i])}</b></div>`;
      placeTip(tip, host, ((m.l + i * step + step / 2) / W) * host.clientWidth, e.clientY - r.top);
    });
    hit.addEventListener("pointerleave", () => { rects.forEach((row) => row.forEach((x) => x && x.setAttribute("opacity", 1))); tip.classList.add("hidden"); });
  });
}

/** Candlesticks + volume. bars: [date, o, h, l, c, v]. */
function candleChart(host, { bars, market, height = 340 }) {
  host.classList.add("chart");
  mount(host, () => {
    host.innerHTML = "";
    const W = host.clientWidth || 800, H = height, m = { l: 64, r: 12, t: 8, b: 22 };
    const iw = W - m.l - m.r, volH = Math.round((H - m.t - m.b) * 0.2), gap = 10;
    const ph = H - m.t - m.b - volH - gap, n = bars.length;
    if (!n) { host.innerHTML = '<div class="muted small">No prices.</div>'; return; }
    const lows = bars.map((b) => b[3] ?? b[4]), highs = bars.map((b) => b[2] ?? b[4]);
    const ticks = niceTicks(Math.min(...lows), Math.max(...highs), 5);
    const y0 = ticks[0], y1 = ticks.at(-1), vmax = Math.max(...bars.map((b) => b[5] || 0)) || 1;
    const Y = (v) => m.t + ph - ((v - y0) / (y1 - y0 || 1)) * ph;
    const step = iw / n, bw = Math.max(1, Math.min(step * 0.7, n < 60 ? 26 : 10));
    const X = (i) => m.l + i * step + step / 2;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, host);
    ticks.forEach((t) => {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid-line" }, s);
      svg("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, s).textContent = fmt.compact(t);
    });
    const vb = m.t + ph + gap + volH;
    svg("line", { x1: m.l, x2: W - m.r, y1: vb, y2: vb, class: "axis-line" }, s);
    const up = cssVar("--up"), down = cssVar("--down"), muted = cssVar("--axis");
    const span = (new Date(bars.at(-1)[0]) - new Date(bars[0][0])) / 864e5;
    dateTickIdx(bars.map((b) => b[0]), iw).forEach((i) => {
      svg("text", { x: X(i), y: H - 4, "text-anchor": "middle" }, s).textContent = dateLabel(bars[i][0], span);
    });
    const g = svg("g", {}, s);
    bars.forEach((b, i) => {
      const [, o, h, l, c, v] = b, prev = i ? bars[i - 1][4] : o;
      const col = c >= (o ?? prev) ? up : down;
      if (h != null && l != null) svg("line", { x1: X(i), x2: X(i), y1: Y(h), y2: Y(l), stroke: col, "stroke-width": 1 }, g);
      const top = Y(Math.max(o ?? c, c)), bot = Y(Math.min(o ?? c, c));
      svg("rect", { x: X(i) - bw / 2, y: top, width: bw, height: Math.max(1, bot - top), fill: col }, g);
      if (v) { const vh = (v / vmax) * volH; svg("rect", { x: X(i) - bw / 2, y: vb - vh, width: bw, height: vh, fill: muted }, g); }
    });
    const xh = svg("line", { y1: m.t, y2: vb, class: "xhair hidden" }, s);
    const tip = tipFor(host);
    const hit = svg("rect", { x: m.l, y: m.t, width: iw, height: vb - m.t, fill: "transparent" }, s);
    hit.addEventListener("pointermove", (e) => {
      const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.floor((px - m.l) / step)));
      const [d, o, h, l, c, v] = bars[i], prev = i ? bars[i - 1][4] : null;
      xh.setAttribute("x1", X(i)); xh.setAttribute("x2", X(i)); xh.classList.remove("hidden");
      tip.innerHTML = `<div class="t">${fmt.date(d)}</div>` +
        [["Open", fmt.price(o, market)], ["High", fmt.price(h, market)], ["Low", fmt.price(l, market)],
          ["Close", fmt.price(c, market)], ["Change", prev ? fmt.pct(c / prev - 1, 2) : "—"], ["Volume", fmt.compact(v)]]
          .map(([k, val]) => `<div class="r"><span>${k}</span><b>${val}</b></div>`).join("");
      placeTip(tip, host, (X(i) / W) * host.clientWidth, e.clientY - r.top);
    });
    hit.addEventListener("pointerleave", () => { xh.classList.add("hidden"); tip.classList.add("hidden"); });
  });
}

function sparkline(host, values, height = 44) {
  host.classList.add("chart");
  mount(host, () => {
    host.innerHTML = "";
    const v = values.filter((x) => x != null);
    if (v.length < 2) return;
    const W = host.clientWidth || 200, H = height, lo = Math.min(...v), hi = Math.max(...v);
    const X = (i) => (i / (v.length - 1)) * (W - 4) + 2, Y = (x) => H - 3 - ((x - lo) / (hi - lo || 1)) * (H - 6);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, "aria-hidden": "true" }, host);
    const col = v.at(-1) >= v[0] ? cssVar("--up") : cssVar("--down");
    svg("path", { d: v.map((x, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(x).toFixed(1)}`).join(""), fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round" }, s);
    svg("circle", { cx: X(v.length - 1), cy: Y(v.at(-1)), r: 3, fill: col }, s);
  });
}

/** Intraday line vs the previous close. points: [["HH:MM", price, volume|null]]. */
function intradayChart(host, { points, prevClose, market, height = 320 }) {
  host.classList.add("chart");
  mount(host, () => {
    host.innerHTML = "";
    const W = host.clientWidth || 800, H = height, m = { l: 64, r: 12, t: 8, b: 22 };
    const hasVol = points.some((p) => p[2]);
    const iw = W - m.l - m.r, volH = hasVol ? Math.round((H - m.t - m.b) * 0.18) : 0, gap = hasVol ? 10 : 0;
    const ph = H - m.t - m.b - volH - gap, n = points.length;
    const prices = points.map((p) => p[1]);
    const ticks = niceTicks(Math.min(...prices, prevClose ?? Infinity), Math.max(...prices, prevClose ?? -Infinity), 5);
    const y0 = ticks[0], y1 = ticks.at(-1);
    const Y = (v) => m.t + ph - ((v - y0) / (y1 - y0 || 1)) * ph;
    const X = (i) => m.l + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, host);
    ticks.forEach((t) => {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid-line" }, s);
      svg("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, s).textContent = fmt.compact(t);
    });
    const last = prices.at(-1), col = prevClose == null || last >= prevClose ? cssVar("--up") : cssVar("--down");
    if (prevClose != null) {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(prevClose), y2: Y(prevClose), stroke: cssVar("--muted"), "stroke-dasharray": "4 4" }, s);
      svg("text", { x: W - m.r, y: Y(prevClose) - 5, "text-anchor": "end" }, s).textContent = `prev close ${fmt.price(prevClose, market)}`;
    }
    const line = points.map((p, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    svg("path", { d: `${line}L${X(n - 1)},${m.t + ph}L${X(0)},${m.t + ph}Z`, fill: col, opacity: 0.1 }, s);
    svg("path", { d: line, fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round" }, s);
    const every = Math.max(1, Math.ceil(n / Math.max(2, Math.floor(iw / 70))));
    points.forEach((p, i) => { if (i % every === 0) svg("text", { x: X(i), y: H - 4, "text-anchor": "middle" }, s).textContent = p[0]; });
    if (hasVol) {
      const vb = m.t + ph + gap + volH, vmax = Math.max(...points.map((p) => p[2] || 0)) || 1, bw = Math.max(1, iw / n - 1);
      points.forEach((p, i) => { if (p[2]) { const h = (p[2] / vmax) * volH; svg("rect", { x: X(i) - bw / 2, y: vb - h, width: bw, height: h, fill: cssVar("--axis") }, s); } });
    }
    const xh = svg("line", { y1: m.t, y2: m.t + ph, class: "xhair hidden" }, s);
    const dot = svg("circle", { r: 4, fill: col, stroke: cssVar("--surface"), "stroke-width": 2, class: "hidden" }, s);
    const tip = tipFor(host);
    const hit = svg("rect", { x: m.l, y: m.t, width: iw, height: ph + gap + volH, fill: "transparent" }, s);
    hit.addEventListener("pointermove", (e) => {
      const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / iw) * (n - 1))));
      const [t, v, vol] = points[i];
      xh.setAttribute("x1", X(i)); xh.setAttribute("x2", X(i)); xh.classList.remove("hidden");
      dot.setAttribute("cx", X(i)); dot.setAttribute("cy", Y(v)); dot.classList.remove("hidden");
      tip.innerHTML = `<div class="t">${esc(t)}</div><div class="r"><span>Price</span><b>${fmt.price(v, market)}</b></div>` +
        (prevClose ? `<div class="r"><span>vs prev close</span><b>${fmt.pct(v / prevClose - 1, 2)}</b></div>` : "") +
        (vol ? `<div class="r"><span>Volume</span><b>${fmt.compact(vol)}</b></div>` : "");
      placeTip(tip, host, (X(i) / W) * host.clientWidth, e.clientY - r.top);
    });
    hit.addEventListener("pointerleave", () => { xh.classList.add("hidden"); dot.classList.add("hidden"); tip.classList.add("hidden"); });
  });
}

/** Recent prices, then a fan of possible outcomes: 80% and 50% bands with high / middle / low lines. */
function fanChart(host, { dates, closes, outlook, market, height = 300 }) {
  host.classList.add("chart");
  mount(host, () => {
    host.innerHTML = "";
    const hz = outlook.horizons, far = hz.at(-1).days;
    const legend = [["--good", "High (90th pct)"], ["--s1", "Middle"], ["--down", "Low (10th pct)"]];
    host.insertAdjacentHTML("beforeend", `<div class="legend">${legend.map(([c, l]) => `<span><i style="background:${cssVar(c)}"></i>${l}</span>`).join("")}<span><i style="background:${cssVar("--s1")};opacity:.25;height:8px"></i>80% of outcomes</span></div>`);
    const W = host.clientWidth || 800, H = height, m = { l: 64, r: 110, t: 10, b: 22 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b, nh = closes.length;
    const histW = iw * 0.62, futW = iw - histW;
    const knots = [{ days: 0, p: { p10: closes.at(-1), p25: closes.at(-1), p50: closes.at(-1), p75: closes.at(-1), p90: closes.at(-1) } }, ...hz.map((h) => ({ days: h.days, p: h.prices }))];
    const all = closes.concat(hz.flatMap((h) => [h.prices.p10, h.prices.p90]));
    const ticks = niceTicks(Math.min(...all), Math.max(...all), 5);
    const y0 = ticks[0], y1 = ticks.at(-1);
    const Y = (v) => m.t + ih - ((v - y0) / (y1 - y0 || 1)) * ih;
    const XH = (i) => m.l + (nh === 1 ? 0 : (i / (nh - 1)) * histW);
    const XF = (d) => m.l + histW + Math.sqrt(d / far) * futW; // sqrt: spread grows like sqrt(time)
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, host);
    ticks.forEach((t) => {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid-line" }, s);
      svg("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, s).textContent = fmt.compact(t);
    });
    svg("line", { x1: m.l + histW, x2: m.l + histW, y1: m.t, y2: m.t + ih, stroke: cssVar("--axis"), "stroke-dasharray": "3 3" }, s);
    const span = (new Date(dates.at(-1)) - new Date(dates[0])) / 864e5;
    dateTickIdx(dates, histW).forEach((i) => { svg("text", { x: XH(i), y: H - 4, "text-anchor": "middle" }, s).textContent = dateLabel(dates[i], span); });
    hz.forEach((h) => { svg("text", { x: XF(h.days), y: H - 4, "text-anchor": "middle" }, s).textContent = `+${h.label}`; });
    const path = (key) => knots.map((k, i) => `${i ? "L" : "M"}${XF(k.days).toFixed(1)},${Y(k.p[key]).toFixed(1)}`).join("");
    const area = (a, b) => path(a) + knots.slice().reverse().map((k) => `L${XF(k.days).toFixed(1)},${Y(k.p[b]).toFixed(1)}`).join("") + "Z";
    svg("path", { d: area("p90", "p10"), fill: cssVar("--s1"), opacity: 0.12 }, s);
    svg("path", { d: area("p75", "p25"), fill: cssVar("--s1"), opacity: 0.16 }, s);
    svg("path", { d: closes.map((v, i) => `${i ? "L" : "M"}${XH(i).toFixed(1)},${Y(v).toFixed(1)}`).join(""), fill: "none", stroke: cssVar("--ink-2"), "stroke-width": 1.8, "stroke-linejoin": "round" }, s);
    [["p90", "--good"], ["p50", "--s1"], ["p10", "--down"]].forEach(([k, c]) => {
      svg("path", { d: path(k), fill: "none", stroke: cssVar(c), "stroke-width": 2, "stroke-dasharray": k === "p50" ? "5 4" : "" }, s);
      const end = hz.at(-1).prices[k];
      svg("text", { x: W - m.r + 6, y: Y(end) + 4, class: "label-strong" }, s).textContent = `${fmt.price(end, market)} (${fmt.pct(end / closes.at(-1) - 1, 0)})`;
    });
    svg("circle", { cx: XF(0), cy: Y(closes.at(-1)), r: 4, fill: cssVar("--ink"), stroke: cssVar("--surface"), "stroke-width": 2 }, s);
    const tip = tipFor(host);
    const hit = svg("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, s);
    hit.addEventListener("pointermove", (e) => {
      const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      if (px <= m.l + histW) {
        const i = Math.max(0, Math.min(nh - 1, Math.round(((px - m.l) / histW) * (nh - 1))));
        tip.innerHTML = `<div class="t">${fmt.date(dates[i])}</div><div class="r"><span>Close</span><b>${fmt.price(closes[i], market)}</b></div>`;
      } else {
        const h = hz.reduce((a, b) => Math.abs(XF(b.days) - px) < Math.abs(XF(a.days) - px) ? b : a);
        const p = h.prices;
        tip.innerHTML = `<div class="t">In ${esc(h.label)} (${h.days} sessions)</div>` +
          [["High (90th)", p.p90], ["Upper (75th)", p.p75], ["Middle", p.p50], ["Lower (25th)", p.p25], ["Low (10th)", p.p10]]
            .map(([k, v]) => `<div class="r"><span>${k}</span><b>${fmt.price(v, market)} · ${fmt.pct(v / closes.at(-1) - 1, 1)}</b></div>`).join("");
      }
      placeTip(tip, host, (px / W) * host.clientWidth, e.clientY - r.top);
    });
    hit.addEventListener("pointerleave", () => tip.classList.add("hidden"));
  });
}

/* ------------------------------------------------------------------ page helpers */
const main = () => $("#main");
let pageTimers = [];
function clearTimers() { pageTimers.forEach(clearInterval); pageTimers = []; }
/* Live prices for a page. Polls /api/trades/{m}/prices every 60 s while the market is open and calls onUpdate(prices, hours); once when it is closed.
 * One request per batch of 400 symbols. It stops by itself when the route changes: route() bumps window._liveGen and every loop holds the value it started with. */
const LIVE_BATCH = 400;
function livePrices(m, symbols, onUpdate, alive = () => true) {  // `alive`: a page that redraws its own part stops the older loop of that part
  const syms = [...new Set((symbols || []).map((s) => String(s || "").trim().toUpperCase()).filter(Boolean))];
  if (!syms.length) return Promise.resolve();
  const gen = window._liveGen;
  let fails = 0;
  const tick = async () => {
    if (window._liveGen !== gen || !alive()) return;
    const prices = {}; let hours = null;
    try {
      for (let i = 0; i < syms.length; i += LIVE_BATCH) {
        const r = await api(`/api/trades/${m}/prices?symbols=${encodeURIComponent(syms.slice(i, i + LIVE_BATCH).join(","))}`, { timeout: 30000 });
        Object.assign(prices, r.prices || {}); hours = r.hours || hours;
      }
    } catch { if (++fails < 3 && window._liveGen === gen && alive()) setTimeout(tick, 60000); return; }  // the page keeps its last close
    if (window._liveGen !== gen || !alive()) return;
    fails = 0;
    onUpdate(prices, hours || { open: false });
    if (hours?.open) setTimeout(tick, 60000);
  };
  return tick();
}
/** Live move against the last close for one price row (null when it is only the close, i.e. the market is shut or the feeds failed). */
const liveChg = (p) => (p && p.source !== "close" && p.price != null && p.close ? p.price / p.close - 1 : null);
/* One label for a live price, the same on every page: "₹312.40 · Groww live · 14:32:05", "$41.20 · IEX live · 09:31:10", "$41.20 · 15+ min late",
 * "Close 16 Dec". Everything is escaped. o.noPrice drops the price part. The time is the market's own clock. */
function priceTag(p, m, o = {}) {
  if (!p || p.price == null) return "—";
  if (p.source === "close") {
    const d = p.close_date ? new Date(p.close_date + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : "";
    return esc(`Close ${d}`.trim());
  }
  let at = "";
  if (p.as_of) {
    const t = new Date(p.as_of);
    if (!isNaN(t)) at = new Intl.DateTimeFormat("en-GB", { timeZone: m === "IN" ? "Asia/Kolkata" : "America/New_York", hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" }).format(t);
  }
  const src = String(p.source || "");
  const late = /late/i.test(p.label || "");
  const name = late ? p.label : /^Groww/.test(src) ? "Groww live" : /IEX/.test(src) ? "IEX live" : p.label || src;
  return [o.noPrice ? "" : fmt.price(p.price, m), name, late ? "" : at].filter(Boolean).map(esc).join(" · ");
}
function head(title, text, right = "") {
  return `<div class="page-head"><div><h1>${esc(title)}</h1>${text ? `<p>${text}</p>` : ""}</div><div>${right}</div></div>`;
}
function seg(name, options, current) {
  return `<div class="seg" data-seg="${name}">${options.map(([v, l]) =>
    `<button type="button" data-v="${esc(v)}" class="${String(v) === String(current) ? "on" : ""}">${esc(l)}</button>`).join("")}</div>`;
}
function onSeg(root, name, fn) {
  $$(`[data-seg="${name}"] button`, root).forEach((b) => b.addEventListener("click", () => fn(b.dataset.v)));
}
/** A table. Columns with `s: (row) => value` are sortable by clicking their header; with
 *  opts.key the chosen sort is remembered, and opts.sort = [colIndex, "asc"|"desc"] is the default. */
function table(cols, rows, empty = "Nothing here yet.", opts = {}) {
  if (!rows.length) return `<div class="muted small">${esc(empty)}</div>`;
  const sortable = cols.some((c) => c.s);
  let [si, dir] = opts.sort || [-1, "asc"];
  if (sortable && opts.key) {
    const saved = store.get(`sort:${opts.key}`, "");
    if (saved) { const [a, b] = saved.split(":"); if (cols[+a]?.s) { si = +a; dir = b; } }
  }
  if (si >= 0 && cols[si]?.s) rows = sortRows(rows, cols[si].s, dir);
  const sval = (v) => v == null || (typeof v === "number" && !isFinite(v)) ? "" : String(v);
  return `<div class="tbl-wrap"><table${sortable ? ` class="sortable" data-sort-key="${esc(opts.key || "")}"` : ""}><thead><tr>${cols.map((c, i) =>
    `<th class="${c.n ? "n" : ""}${c.s ? " sortable-th" : ""}${i === si ? ` sorted-${dir}` : ""}"${c.s ? ` data-si="${i}" title="Sort by ${esc(c.h)}"` : ""}>${esc(c.h)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td class="${c.n ? "n" : ""} ${c.cls ? c.cls(r) : ""}"${c.s ? ` data-s="${esc(sval(c.s(r)))}"` : ""}>${c.f(r)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function cmpSort(a, b) {
  const ea = a === "" || a == null, eb = b === "" || b == null;
  if (ea || eb) return ea && eb ? 0 : ea ? 1 : -1; // blanks last, whatever the direction
  const na = +a, nb = +b;
  if (isFinite(na) && isFinite(nb) && String(a).trim() !== "" && String(b).trim() !== "") return na - nb;
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: "base" });
}
function sortRows(rows, key, dir) {
  const v = (r) => { const x = key(r); return x == null || (typeof x === "number" && !isFinite(x)) ? "" : x; };
  return rows.map((r, i) => [r, v(r), i]).sort((p, q) => {
    const blank = (p[1] === "") - (q[1] === "");
    if (blank) return blank;
    const c = cmpSort(p[1], q[1]);
    return (dir === "desc" ? -c : c) || p[2] - q[2];
  }).map((x) => x[0]);
}
document.addEventListener("click", (e) => {
  const th = e.target.closest("table.sortable th[data-si]");
  if (!th) return;
  const tableEl = th.closest("table"), si = +th.dataset.si;
  const dir = th.classList.contains("sorted-asc") ? "desc" : th.classList.contains("sorted-desc") ? "asc"
    : (th.classList.contains("n") ? "desc" : "asc"); // numbers start high-to-low
  $$("th", tableEl).forEach((x) => x.classList.remove("sorted-asc", "sorted-desc"));
  th.classList.add(`sorted-${dir}`);
  const body = tableEl.tBodies[0];
  const trs = [...body.rows].map((tr, i) => [tr, tr.cells[si]?.dataset.s ?? "", i]);
  trs.sort((p, q) => {
    const blank = (p[1] === "") - (q[1] === "");
    if (blank) return blank;
    const c = cmpSort(p[1], q[1]);
    return (dir === "desc" ? -c : c) || p[2] - q[2];
  }).forEach(([tr]) => body.appendChild(tr));
  if (tableEl.dataset.sortKey) store.set(`sort:${tableEl.dataset.sortKey}`, `${si}:${dir}`);
});
function fail(e) { showError(main(), e, { title: "Couldn't load this page", retry: route }); }
const MKT = { IN: "India", US: "US" };

/* ------------------------------------------------------------------ Overview */
const pnlTxt = (v, m) => (v == null ? "—" : `${v < 0 ? "−" : "+"}${fmt.price(Math.abs(v), m)}`);
