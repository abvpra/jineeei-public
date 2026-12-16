async function pageMyBook(m = store.get("mb-m", "IN"), view = store.get("mb-v", "book")) {
  m = m === "US" ? "US" : "IN";
  if (view === "jineeei") view = "book";  // Jineeei trades has its own panel now (old #/mybook/IN/jineeei links are redirected in route())
  if (!["book", "themes", "radar", "scoreboard", "log", "history"].includes(view)) view = "book";
  store.set("mb-m", m); store.set("mb-v", view);
  const tabs = seg("mbm", [["IN", "India"], ["US", "US"]], m) + " " + seg("mbv", [["book", "Book"], ["themes", "Themes"], ["radar", "Theme radar"], ["scoreboard", "Me vs the system"], ["log", "Decision log"], ["history", "History tests"]], view);
  main().innerHTML = head("My Book", "Your own method as five buckets: quality on sale, leaders in a panic, FD compounders, luck / penny, future themes. Advice only: nothing here places an order.", tabs) + '<div id="mb-root"><div class="loading">Loading…</div></div>';
  onSeg(main(), "mbm", (v) => { location.hash = `#/mybook/${v}/${view}`; });
  onSeg(main(), "mbv", (v) => { location.hash = `#/mybook/${m}/${v}`; });
  const root = $("#mb-root");
  let d;
  try { d = await api(mbUrl(m)); } catch (e) { showError(root, e, { title: "Couldn't load My Book", retry: route }); return; }
  const cur = d.currency;
  const money = (v) => v == null ? "—" : `${cur}${Math.round(v).toLocaleString("en-IN")}`;
  const act = (btn, fn, ok) => btn.addEventListener("click", async () => {
    btn.disabled = true;
    try { const r = await fn(); if (ok) toast(typeof ok === "function" ? ok(r) : ok, "positive"); route(); }
    catch (e) { toast(e.message || "Not done"); btn.disabled = false; }
  });
  const warnList = (ws) => ws && ws.length ? `<ul class="mb-warn">${ws.map((w) => `<li>${chip("warning", "Warning")} ${esc(typeof w === "string" ? w : w.text)}</li>`).join("")}</ul>` : "";

  if (view === "book") return mbBook(root, m, d, money, act, warnList);
  if (view === "themes") return mbThemes(root, m, d, act);
  if (view === "radar") return mbRadar(root, m, d, act);
  if (view === "scoreboard") return mbScoreboard(root, m, d);
  if (view === "log") return mbLog(root, m, d, money);
  return mbHistory(root, m, d);
}

/* ------------------------------------------------------------------ Jineeei trades (own panel: the AI manager's paper account; the model acts, the owner watches; nothing here reaches a broker) */
const jtUrl = (m, p = "") => `/api/manager-book/${m}${p}`;
const JT_STATUS = { done: ["positive", "done"], running: ["neutral", "running"], issued: ["neutral", "issued"], blocked: ["warning", "blocked"], failed: ["critical", "failed"], usage_limit: ["warning", "usage limit"], killed: ["critical", "killed"] };
const jtOpenAt = (m) => (m === "US" ? "09:30" : "09:15");
const jtCur = (m) => (m === "US" ? "$" : "₹");
const jtNum = (v, d = 2) => v == null ? "—" : Number(v).toLocaleString("en-IN", { maximumFractionDigits: d });
const jtSigned = (v, d = 2, suffix = "") => v == null ? '<span class="muted">—</span>' : `<span class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}${suffix}</span>`;
const jtLinks = (urls) => (urls || []).map((u) => { let h = u; try { h = new URL(u).hostname.replace(/^www\./, ""); } catch { /* not a URL */ } return `<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${esc(h)}</a>`; }).join(" · ");
const jtReason = (t) => t ? `<div class="small muted jt-reason">${esc(t).replace(/\s*\n+\s*/g, " ")}</div>` : "";
function jtLevels(p) {
  if (!p) return '<span class="muted">no plan</span>';
  const bits = [];
  bits.push(p.target_px != null ? `target <b>${jtNum(p.target_px)}</b> <span class="muted">(${jtSigned(p.to_target_pct, 1, "%")} away)</span>` : "no target");
  bits.push(p.stop_px != null ? `stop <b>${jtNum(p.stop_px)}</b> <span class="muted">(${jtSigned(p.to_stop_pct, 1, "%")})</span>` : `<span class="muted">no stop (thesis${p.thesis ? ": " + esc(p.thesis).slice(0, 80) : ""})</span>`);
  if (p.max_hold_days) bits.push(`max hold ${p.max_hold_days} sessions`);
  return bits.join("<br>");
}
function jtCompare(d) {
  const c = d.compare;
  if (!c || !c.accounts) return '<div class="muted small">Nothing to compare until the first session settles.</div>';
  const a = c.accounts, ix = c.index || {}, me = c.me;
  const row = (label, x, extra = {}) => ({ label, ret: x.return_pct, dd: x.max_drawdown_pct, n: x.closed_trades, win: x.win_rate_pct, pf: x.profit_factor, hold: x.avg_hold_days, exp: x.exposure_pct, ...extra });
  const rows = [row("Jineeei manager", a.manager), ...(a.shadow ? [row("Rules-only shadow", a.shadow)] : []), ...(a.control ? [row("Random control", a.control)] : []),
    { label: c.index_name || "Index", ret: ix.return_pct, dd: ix.max_drawdown_pct }, ...(me ? [{ label: "Me (My Book)", ret: me.return_pct }] : [])];
  const dash = '<span class="muted">—</span>';
  return table([
    { h: "", f: (r) => `<b>${esc(r.label)}</b>` }, { h: "Return", n: 1, f: (r) => jtSigned(r.ret, 2, "%") }, { h: "Max drawdown", n: 1, f: (r) => r.dd == null ? dash : `${jtNum(r.dd, 1)}%` },
    { h: "Closed trades", n: 1, f: (r) => r.n ?? dash }, { h: "Win rate", n: 1, f: (r) => r.win == null ? dash : `${jtNum(r.win, 0)}%` }, { h: "Profit factor", n: 1, f: (r) => r.pf ?? dash },
    { h: "Avg hold", n: 1, f: (r) => r.hold == null ? dash : `${jtNum(r.hold, 1)} d` }, { h: "Avg exposure", n: 1, f: (r) => r.exp == null ? dash : `${jtNum(r.exp, 0)}%` },
  ], rows);
}
const JT_BUY = { filled: ["positive", "filled"], waiting: ["neutral", "waiting"], expired: ["warning", "expired"], cancelled: ["warning", "cancelled by you"], rejected: ["critical", "rejected"] };
const JT_EXIT = { target: ["positive", "target"], stop: ["critical", "stop"], "max hold": ["warning", "max hold"], "model sell": ["neutral", "model sell"], "owner override": ["warning", "owner override"], "guard sell": ["neutral", "guard sell"], simulated: ["warning", "simulated"], sold: ["neutral", "sold"] };
const JT_GUARD = { max_position_pct: "Max per position %", max_open: "Max open positions", min_cash_pct: "Min cash %", size_of_free_cash_pct: "Buy size, % of free cash", max_switches_per_week: "Switches a week", max_turnover_pct: "Turnover brake, % of account", max_orders_per_run: "Orders a run", max_hold_days_cap: "Max hold days", max_target_pct: "Max target %", max_stop_pct: "Max stop %" };
const jtSim = '<span class="chip warning" title="A throwaway account: not counted in performance, the baselines, the verdict or Telegram">simulated test</span>';
function jtGuardInputs(c) {
  return Object.keys(JT_GUARD).filter((k) => c.caps[k] != null).map((k) => {
    const lim = k === "min_cash_pct" ? `at least ${c.caps[k]}` : `at most ${c.caps[k]}`;
    return `<label class="small">${esc(JT_GUARD[k])} <span class="muted">(default ${c.defaults[k]}, ${lim})</span><br><input type="number" step="any" data-jt-g="${k}" value="${c.exists && c.guardrails[k] != null && c.guardrails[k] !== c.defaults[k] ? c.guardrails[k] : ""}" placeholder="${c.defaults[k]}"></label>`;
  }).join(" ");
}
function jtModeBox(c) {
  const real = c.modes.options.find((o) => !o.enabled);
  return `<label class="small">Mode <select data-jt-f="mode"><option value="paper" selected>Paper (fake money)</option><option value="real" disabled>Real money — locked</option></select></label>
    <div class="small muted" id="jt-real-lock">${chip("critical", "Real money: locked")} ${esc(real ? real.locked_reason : "")}</div>`;
}
function jtAccount(m, d, money) {
  const c = d.account_ctl, a = d.account && d.account.live ? d.account.live : d.account || d.account_now;
  const opts = (xs, cur) => xs.map((x) => `<option value="${esc(x)}"${x === cur ? " selected" : ""}>${esc(x)}</option>`).join("");
  const sched = { daily: "daily, automatic", manual: "manual only" };
  const schedOpts = (cur) => c.schedules.map((x) => `<option value="${esc(x)}"${x === cur ? " selected" : ""}>${esc(sched[x] || x)}</option>`).join("");
  if (!c.exists) {
    return jtCard(`Create the ${m === "IN" ? "India" : "US"} account`, "one account per market · fake money only", `<div class="jt-form" id="jt-create">
        <label class="small">Name <br><input type="text" data-jt-f="name" maxlength="60" value="${m === "IN" ? "India" : "US"}"></label>
        <label class="small">Start money (${esc(c.currency)}) <br><input type="number" data-jt-f="start_money" min="1" step="any" value="${c.start_money}"></label>
        <label class="small">Model <br><select data-jt-f="model">${opts(c.models, c.model)}</select></label>
        <label class="small">Schedule <br><select data-jt-f="schedule">${schedOpts("daily")}</select></label>
        ${jtModeBox(c)}
        <details><summary class="small"><b>Guardrails</b> <span class="muted">blank = the default; limits can be made stricter, or looser only up to the cap</span></summary><div class="jt-grid">${jtGuardInputs(c)}</div></details>
        <button class="btn primary" data-jt-act="create">Create account</button>
      </div>`);
  }
  const arch = c.status === "archived", paused = c.status === "paused";
  const stat = arch ? chip("neutral", "archived · read-only") : paused ? chip("warning", "paused") : chip("positive", "active");
  const queued = c.requests.length ? `<div class="small">${chip("neutral", "queued")} ${c.requests.map((r) => `${esc(r.mode)} run`).join(", ")}: it starts within a minute and shows in the run log.</div>` : "";
  const btn = (act, label, extra = "") => `<button class="btn sm ${extra}" data-jt-act="${act}">${label}</button>`;
  const audit = c.audit.length ? `<details><summary class="small"><b>Account history</b> <span class="muted">every change you made</span></summary><ul class="small">${c.audit.map((x) => `<li>${esc((x.at || "").replace("T", " ").slice(0, 16))} · ${esc(x.action)} <span class="muted">${esc(JSON.stringify(x.detail || {}).slice(0, 140))}</span></li>`).join("")}</ul></details>` : "";
  return jtCard(`Account: ${esc(jtShortName(c.name, m))}`, `${stat} ${chip("neutral", "paper (fake money)")} ${chip("critical", "real money: locked")}`, `<p class="small">${esc(m)} · model <b>${esc(c.model)}</b> · schedule <b>${esc(sched[c.schedule] || c.schedule)}</b> · start money ${money(c.start_money)}${c.started_on ? ` on ${fmt.date(c.started_on)}` : ""}${a ? ` · cash ${money(a.cash)} (${money(a.available)} free, ${money(a.reserved)} held for waiting buys)` : ""}</p>
    <p class="small muted">${esc(c.modes.options.find((o) => !o.enabled).locked_reason)}.</p>
    <div class="row gap">${arch ? "" : btn("deposit", "Add money") + btn("withdraw", "Withdraw money") + (paused ? btn("resume", "Resume") : btn("pause", "Pause")) + btn("archive", "Archive", "danger")}
      ${arch ? "" : btn("run-normal", "Run now") + btn("run-replay", "Run now (simulated test)")}</div>${queued}
    <div class="small muted">Run now: orders wait and fill at the next session's open. Simulated test: fills at the last stored close at once, in a throwaway account that counts nowhere.</div>
    ${arch ? "" : `<details><summary class="small"><b>Edit</b> <span class="muted">name, model, schedule, guardrails</span></summary><div class="jt-form" id="jt-edit">
      <label class="small">Name <br><input type="text" data-jt-f="name" maxlength="60" value="${esc(c.name)}"></label>
      <label class="small">Model <br><select data-jt-f="model">${opts(c.models, c.model)}</select></label>
      <label class="small">Schedule <br><select data-jt-f="schedule">${schedOpts(c.schedule)}</select></label>
      <div class="jt-grid">${jtGuardInputs(c)}</div><button class="btn sm" data-jt-act="edit">Save changes</button></div></details>`}
    ${audit}`);
}
function jtBuys(m, d, money) {
  return table([
    { h: "Date", f: (b) => fmt.date(b.date), s: (b) => b.date || "" }, { h: "Stock", f: (b) => stockLink(m, b.symbol), s: (b) => b.symbol },
    { h: "Status", f: (b) => { const [k, l] = JT_BUY[b.status] || ["neutral", b.status]; return chip(k, l) + (b.simulated ? " " + jtSim : ""); } },
    { h: "Fill", n: 1, f: (b) => b.fill_px == null ? '<span class="muted">—</span>' : `${jtNum(b.fill_px)}<div class="small muted">${fmt.date((b.fill_date || "").slice(0, 10))}${b.live_open ? ` · live at the ${jtOpenAt(m)} open` : ""}</div>` }, { h: "Qty", n: 1, f: (b) => b.units == null ? "—" : fmt.qty(b.units) },
    { h: "Money", n: 1, f: (b) => b.money != null ? money(b.money) : `<span class="muted">${b.ordered != null ? money(b.ordered) + " ordered" : "—"}</span>` }, { h: "Fees", n: 1, f: (b) => b.fees == null ? "—" : money(b.fees) },
    { h: "Why", f: (b) => `${jtReason(b.reason) || '<span class="muted">—</span>'}${b.status !== "filled" && b.why ? `<div class="small neg">${esc(b.why).slice(0, 160)}</div>` : ""}${b.status === "waiting" && b.fills_on ? `<div class="small muted">fills ${fmt.date((b.fills_on || "").slice(0, 10))}${b.entry === "limit" ? ` at ${jtNum(b.limit_px)} or better` : " at the open"}</div>` : ""}${(b.sources || []).length ? `<div class="small">${jtLinks(b.sources)}</div>` : ""}` },
  ], d.buys || [], "No buy orders yet.", { key: "jt-buys", sort: [0, "desc"] });
}
function jtSells(m, rows, money) {
  return table([
    { h: "Stock", f: (t) => stockLink(m, t.symbol), s: (t) => t.symbol }, { h: "Opened", f: (t) => fmt.date(t.opened), s: (t) => t.opened }, { h: "Sold", f: (t) => fmt.date(t.closed), s: (t) => t.closed },
    { h: "Days", n: 1, f: (t) => t.hold_days }, { h: "Exit", f: (t) => { const [k, l] = JT_EXIT[t.exit] || ["neutral", t.exit]; return chip(k, l) + (t.simulated ? " " + jtSim : ""); } },
    { h: "P&L", n: 1, f: (t) => money(t.pnl), s: (t) => t.pnl }, { h: "%", n: 1, f: (t) => jtSigned(t.pnl_pct, 1, "%"), s: (t) => t.pnl_pct },
  ], rows, "Nothing sold yet.", { key: "jt-sells", sort: [2, "desc"] });
}
/* ---- the positions table: the Trades holdings renderer (same columns, order, formats, sorting), with the manager's own columns after the common ones; the simulated section uses it too ---- */
const jtAsHolding = (p) => ({ id: p.symbol, symbol: p.symbol, name: p.name || "", qty: p.units, entry: p.avg_cost, low_52w: p.low_52w, high_52w: p.high_52w, _p: p });
function jtStopTarget(p) {
  if (!p) return '<span class="muted">no plan</span>';
  const t = p.target_px != null ? `target <b>${jtNum(p.target_px)}</b> <span class="muted">(${jtSigned(p.to_target_pct, 1, "%")})</span>` : "no target";
  const s = p.stop_px != null ? `stop <b>${jtNum(p.stop_px)}</b> <span class="muted">(${jtSigned(p.to_stop_pct, 1, "%")})</span>` : `<span class="muted"${p.thesis ? ` title="${esc(String(p.thesis).slice(0, 200))}"` : ""}>thesis: no stop</span>`;
  return `${s}<br>${t}`;
}
function jtHoldCtx(m, live, o = {}) {
  const lp = (p) => { const l = live && live[p.symbol]; return l && l.price != null && l.source !== "close" ? l.price : null; };
  return {
    m, px: (h) => { const l = lp(h._p); return l != null ? l : h._p.last_px; },
    dayChg: (h) => { const p = h._p, l = lp(p), base = l != null ? p.last_px : p.prev_close; return base ? (l != null ? l : p.last_px) / base - 1 : null; },
    href: (h) => `#/stock/${m}/${encodeURIComponent(h.symbol)}`,
    stockExtra: (h) => o.sim ? "" : `<div><button class="linkbtn small" data-jt-force="${esc(h.symbol)}" title="Owner override: rare, needs a reason, audited">Force sell</button></div>`,
    cols: [["held", "Days held (of max, sessions)", 1, (h) => h._p.days_held], ["levels", "Stop / target", 0, (h) => h._p.plan ? h._p.plan.stop_px : null], ["why", "Why", 0, null]],
    extra: (h) => {
      const p = h._p, pl = p.plan;
      return `<td class="n">${p.days_held}${pl && pl.max_hold_days ? `<div class="small muted">of ${pl.max_hold_days}</div>` : ""}</td><td class="small">${jtStopTarget(pl)}</td>
        <td>${jtReason(p.reason) || '<span class="muted">—</span>'}${(p.sources || []).length ? `<div class="small">${jtLinks(p.sources)}</div>` : ""}</td>`;
    },
  };
}
function jtPositions(m, d, live, money, o = {}) {
  const rows = (d.positions || []).map(jtAsHolding);
  if (!rows.length) return `<div class="muted small">${o.sim ? "Nothing held in the test." : "Nothing held. The model buys when it finds something it wants; its orders wait here until they fill."}</div>`;
  const ctx = jtHoldCtx(m, live, o), cols = HCOL(ctx), ns = o.sim ? "sim" : "", hs = (o.ui && o.ui.hs && o.ui.hs[ns]) || { k: "value", dir: "desc" };
  const col = cols.find((c) => c[0] === hs.k && c[3]) || cols.find((c) => c[0] === "value");
  const sorted = sortRows(rows, col[3], hs.dir);
  const tot = rows.reduce((a, h) => ({ v: a.v + ctx.px(h) * h.qty, c: a.c + h.entry * h.qty }), { v: 0, c: 0 });
  const th = ([k, l, n, f]) => `<th class="${n ? "n " : ""}${f ? "sortable-th" : ""}${k === col[0] ? ` sorted-${hs.dir}` : ""}"${f ? ` data-jt-hk="${k}" data-jt-ns="${ns}" title="Sort by ${esc(l)}"` : ""}>${esc(l)}</th>`;
  return `<div class="tbl-wrap"><table class="jt-hold" id="jt-${ns}hold"><thead><tr>${cols.map(th).join("")}</tr></thead><tbody>${sorted.map((h) => holdRow(h, ctx)).join("")}</tbody>
    <tfoot><tr><td colspan="5" class="small muted">${rows.length} position${rows.length === 1 ? "" : "s"}</td><td class="n" data-lv="fval"><b>${fmt.price(tot.v, m)}</b><div class="small muted">invested ${fmt.price(tot.c, m)}</div></td><td class="n" data-lv="fpnl">${trSigned(tot.v - tot.c, m)}<div class="small">${delta(tot.c ? tot.v / tot.c - 1 : null, 1)}</div></td><td colspan="3"></td></tr></tfoot></table></div>`;
}
/** The simulated test's head: badge, how many runs, the clear button. Its sections (tiles, chart, holdings...) are the same ones the real account uses, named sim-*. */
function jtTestCard(m, d) {
  const t = d.test;
  const body = t.exists
    ? `<p class="small">${jtSim} ${t.runs} simulated run(s). ${esc(t.note)} Everything below is the same page as the real account, from the throwaway account's own data; the shadow, control, Me and verdict are left out.</p>`
    : '<p class="small muted">No simulated test yet. "Run now (simulated test)" runs the manager on the stored prices and fills its orders at once at the last stored close, in a throwaway account.</p>';
  return jtCard("Simulated test", `${jtSim} <span class="small muted">not counted in performance, baselines, verdicts, exports or Telegram</span>`, `${body}${t.exists || t.runs ? '<button class="btn sm danger" data-jt-act="clear">Clear simulated test</button>' : ""}`);
}
/** The simulated account as the same shape the real page reads, so one set of renderers draws both. */
const jtSimData = (d) => { const t = d.test; return { ...t, currency: d.currency, as_of: t.header && t.header.as_of, compare: null, progress: null, account_ctl: {}, notes: [], runs: [], audit: [], stopped: null, warnings: [], muted: false }; };
/* ---- the Jineeei trades page: a top-level panel in the Trades layout (tiles, cards, price ladder, charts, tables; the model acts, the owner watches) ---- */
const JT_DEC = { buy: ["positive", "bought"], sell: ["warning", "sold"], revise: ["neutral", "revised"] };
const JT_DST = { waiting: ["neutral", "waiting"], filled: ["positive", "filled"], expired: ["warning", "expired"], cancelled: ["warning", "cancelled by you"], rejected: ["critical", "rejected"], applied: ["positive", "applied"] };
function jtMoney(d) { const cur = d.currency === "INR" ? "₹" : "$"; return (v, dp = 2) => v == null ? "—" : `${v < 0 ? "−" : ""}${cur}${jtNum(Math.abs(v), dp)}`; }
const jtWhen = (iso) => iso ? `${fmt.date(iso.slice(0, 10))} ${iso.slice(11, 16)}` : "—";
const jtDelta = (v, d = 2) => v == null ? '<span class="muted">—</span>' : `<span class="delta ${v > 0 ? "up" : v < 0 ? "down" : ""}">${v > 0 ? "▲" : v < 0 ? "▼" : "•"} ${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}%</span>`;

/* ---- every section has a head with a chevron that minimises it (the whole head is the button); the choice is remembered per market and section ---- */
const JT_MIN_DEFAULT = Object.fromEntries(["account", "runs", "buys", "sells", "money", "ledger", "audit", "record", "notes", "settings", "sim-record", "sim-buys", "sim-sells", "sim-money", "sim-ledger"].map((k) => [k, true]));  // the tiles, chart, holdings, waiting orders and today's decisions open; the rest is a click away (a remembered choice wins)
const jtMinMem = {};
function jtMinState(m) {  // localStorage is optional: a failing read or write leaves the in-memory choice, and the page works either way
  if (!jtMinMem[m]) { let saved = {}; try { saved = JSON.parse(store.get(`jt-min:${m}`, "{}")) || {}; } catch { saved = {}; } jtMinMem[m] = { ...JT_MIN_DEFAULT, ...saved }; }
  return jtMinMem[m];
}
function jtSetMin(m, name, v) { const st = jtMinState(m); st[name] = !!v; store.set(`jt-min:${m}`, JSON.stringify(st)); return st; }
const jtShortName = (name, m) => String(name || "").replace(/^my (.+) paper account$/i, "$1").replace(/ paper account$/i, "") || (m === "IN" ? "India" : "US");  // "My India paper account" -> "India"
/** A section as parts (title, right-hand text, body); toString gives the old single-card markup, so older callers keep working. */
function jtCard(title, sub, body, cls = "") {
  return { title, sub: sub || "", body, cls, toString() { return `<div class="card${cls ? " " + cls : ""}"><div class="card-head"><h2>${title}</h2>${sub ? `<span class="sub">${sub}</span>` : ""}</div>${body}</div>`; } };
}
/** The shell around a section: a head (chevron, title, right-hand text or, when minimised, the one-line summary) and the body. A minimised section renders NO body. */
function jtShell(name, p, mini, sum) {
  const open = !mini;
  return `<div class="card jt-card${p.cls ? " " + p.cls : ""}${open ? "" : " jt-mini"}" data-card="${esc(name)}"><div class="card-head jt-head" role="button" tabindex="0" aria-expanded="${open}" aria-controls="jt-b-${esc(name)}" data-jt-min="${esc(name)}" title="${open ? "Minimise" : "Open"}"><h2><span class="jt-chev" aria-hidden="true"></span>${p.title}</h2><span class="sub">${open ? p.sub : `<span class="jt-sum">${esc(sum || "")}</span>`}</span></div>${open ? `<div class="jt-body" id="jt-b-${esc(name)}">${p.body}</div>` : ""}</div>`;
}
const jtDT = (iso) => { if (!iso) return "—"; const t = new Date(iso); return isNaN(t) ? "—" : t.toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false }).replace(",", ""); };
const jtHM = (iso) => { const t = iso ? new Date(iso) : null; return !t || isNaN(t) ? "—" : t.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false }); };
const jtSecs = (s) => s == null ? "—" : s < 120 ? `${Math.round(s)} s` : `${(s / 60).toFixed(1)} min`;

/* ---- the run tile: a compact card beside Account (the same height, never taller than the row); "Show all N steps" opens the full list full width below the row ---- */
const JT_STEP_ICO = { done: "✓", failed: "✗", skipped: "–", waiting: "○", active: "" };
const jtStepLi = (x, cls = "") => `<li class="jt-step st-${esc(x.state)}${x.kind === "note" ? " note" : ""}${x.depth ? " sub" : ""}${cls ? " " + cls : ""}" data-k="${esc(x.key)}"><span class="jt-ico" aria-hidden="true">${x.state === "active" ? '<i class="jt-spin"></i>' : JT_STEP_ICO[x.state] || ""}</span>`
  + `<span class="jt-lab">${x.kind === "note" ? `<em>${esc(x.label)}</em>` : esc(x.label)}</span>${x.detail ? `<span class="jt-det small muted"${x.tip ? ` title="${esc(x.tip)}"` : ""}>${esc(x.detail)}</span>` : ""}<span class="visually-hidden"> (${esc(x.state)})</span></li>`;
const jtRunMem = {};
function jtRunView(m) {  // which run's full list is open: per market, remembered; a new run starts compact because its id differs
  if (!jtRunMem[m]) { let v = {}; try { v = JSON.parse(store.get(`jt-run:${m}`, "{}")) || {}; } catch { v = {}; } jtRunMem[m] = { run: v.run == null ? null : v.run, full: !!v.full }; }
  return jtRunMem[m];
}
function jtSetRunView(m, run, full) { const v = jtRunView(m); v.run = run == null ? null : run; v.full = !!full; store.set(`jt-run:${m}`, JSON.stringify(v)); return v; }
const jtRunFull = (m, c) => !!(c && jtRunView(m).full && jtRunView(m).run === (c.run_id == null ? null : c.run_id));
const jtRunHead = (c) => c.open ? chip("neutral", "live") : (JT_STATUS[c.status] ? chip(...JT_STATUS[c.status]) : "");
/** The step the tile shows: the active one, else the last one that happened (the final step once the run is over); the three before it come above it, faded. */
function jtRunNow(c) {
  const st = c.steps || [];
  let i = st.map((x) => x.state).lastIndexOf("active");
  if (i < 0) for (let k = st.length - 1; k >= 0; k--) if (st[k].state !== "waiting") { i = k; break; }
  if (i < 0) return { cur: st[0] || null, before: [] };
  return { cur: st[i], before: st.slice(0, i).filter((x) => x.state !== "waiting" && x.kind !== "note").slice(-3) };
}
/** How many of the newest rows fit in `avail` px: whole rows only, never fewer than the current one. heights are oldest first. */
function jtFitRows(heights, avail) {
  let used = 0, n = 0;
  for (let i = heights.length - 1; i >= 0; i--) { if (used + heights[i] > avail && n > 0) break; used += heights[i]; n++; }
  return n;
}
function jtRunTile(m, d, accMin = jtMinState(m).account) {
  const c = d.progress;
  if (accMin) {  // Account is minimised: the tile is a one-line strip with the same head as every minimised card
    const { cur } = c ? jtRunNow(c) : {};
    const sum = c ? `${jtRunHead(c)} <span class="jt-strip-bar jt-bar${c.failed ? " bad" : ""}" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${c.pct}" aria-label="Run progress (an estimate)"><i style="width:${Math.max(0, Math.min(100, c.pct))}%"></i></span> <span class="jt-sum jt-strip-step">${cur ? esc(cur.label) : ""}</span>` : '<span class="jt-sum">No run yet</span>';
    return `<div class="card jt-card jt-mini jt-prog jt-runtile jt-strip"><div class="card-head jt-head"><h2>${c ? (c.open ? "Run in progress" : `Last run #${c.run_id}`) : "Last run"}</h2><span class="sub">${sum}</span></div></div>`;
  }
  if (!c) return jtCard("Last run", "", '<div class="muted small">No run yet. "Run now" starts one; its steps show here.</div>', "jt-prog jt-runtile").toString();
  const full = jtRunFull(m, c);  // the full list is open below: the tile keeps only its header, the bar and the current step
  const { cur, before } = jtRunNow(c), bad = !!c.failed, n = (c.steps || []).length;
  const fade = full ? "" : before.map((x, i) => jtStepLi(x, `fade f${before.length - i}`)).join("");
  const body = `<div class="jt-run-top small muted">started ${esc(jtHM(c.started_at))} · <span class="jt-el"${c.open ? ' data-ticking="1"' : ""}>${c.open ? "" : esc(jtSecs(c.elapsed_s))}</span></div>
    <div class="jt-bar${bad ? " bad" : ""}" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${c.pct}" aria-label="Run progress (an estimate)"><i style="width:${Math.max(0, Math.min(100, c.pct))}%"></i></div>
    <div class="small muted">${c.pct}% · an estimate from fixed step weights</div>
    <ul class="jt-steps jt-compact">${fade}${cur ? jtStepLi(cur, "now") : ""}</ul>${bad ? `<div class="small neg jt-why">${esc(String(c.failed).slice(0, 160))}</div>` : ""}
    <div class="jt-run-foot"><button class="btn sm" data-jt-runfull="${full ? 0 : 1}" aria-expanded="${full}">${full ? "Hide steps" : `Show all ${n} steps`}</button>${c.stoppable ? `<button class="btn sm danger" data-jt-stop="${c.run_id}">Stop this run</button>` : ""}</div>`;
  return jtCard(c.open ? "Run in progress" : `Last run #${c.run_id}`, jtRunHead(c), body, "jt-prog jt-runtile").toString();
}
function jtRunFullCard(m, d) {
  const c = d.progress;
  if (!c || !jtRunFull(m, c)) return null;
  const bad = !!c.failed;
  return jtCard(`${c.open ? "Run in progress" : `Run #${c.run_id}`}: all ${(c.steps || []).length} steps`, `${jtRunHead(c)} <button class="btn sm" data-jt-runfull="0" aria-expanded="true">Minimise</button>`,
    `<div class="small muted">${esc(c.title)} · started ${esc(jtHM(c.started_at))} · ${c.pct}%</div>${bad ? `<div class="small neg jt-why">${esc(c.failed)}</div>` : ""}${c.stop ? `<div class="small muted">stop requested: ${esc(c.stop.reason || "")}</div>` : ""}
    <ul class="jt-steps">${(c.steps || []).map((x) => jtStepLi(x)).join("")}</ul>`, "jt-prog jt-runfull").toString();
}
/** Should the page poll the run card now? Only while the tab is visible and a run is requested or running; it stops by itself when the run ends. */
const jtPollWanted = (card, visible = true) => !!(card && card.open && visible);

/* ---- the chart under the tiles: the account, the index, the rules-only shadow, the random control and Me, all 100 at the start ---- */
const JT_LINES = { manager: "Jineeei manager", shadow: "Rules-only shadow", control: "Random control", index: "Index", me: "Me" };
const JT_RANGES = [["start", "since the start"], ["1m", "1M"], ["all", "all"]];
function jtChartData(ch, ui = {}, names = JT_LINES) {
  if (!ch || !ch.dates || !ch.dates.length) return { dates: [], series: [], keys: [] };
  const hidden = new Set(ui.hidden || []);
  let dates = ch.dates.slice();
  let ser = Object.keys(ch.series || {}).map((k) => ({ key: k, name: names[k] || k, values: (ch.series[k] || []).slice() }));
  if (ch.pre_settle && ch.next_day && dates.length === 1) { dates.push(ch.next_day); ser.forEach((x) => x.values.push(null)); }  // the frame: the 100 start and the day the first point will come
  if (ui.range === "1m" && dates.length > 2) {
    const from = new Date(new Date(dates.at(-1)).getTime() - 31 * 864e5), i0 = Math.max(0, dates.findIndex((x) => new Date(x) >= from));
    dates = dates.slice(i0);
    ser = ser.map((x) => { const v = x.values.slice(i0), b = v.find((y) => y != null); return { ...x, values: b ? v.map((y) => y == null ? y : +(y / b * 100).toFixed(3)) : v }; });
  }
  return { dates, keys: ser.map((x) => x.key), series: ser.filter((x) => !hidden.has(x.key)) };
}
/** The My Book tiers under the chart: only the tiers that are computed, each with its name; never a "?". */
function jtTiersLine(t) {
  const done = ((t && t.checks) || []).filter((x) => MB_STATUS[x.status] && x.status !== "unknown");
  if (!done.length) return "My Book tiers: not computed yet";
  return `My Book tiers for the manager: ${done.map((x) => `<span class="chip ${MB_STATUS[x.status][0]}" title="${esc(x.text || "")}"><i></i>${MB_STATUS[x.status][1]} ${esc(x.label)}</span>`).join(" ")} <b>${done.filter((x) => x.status === "pass").length}/4</b>`;
}
function jtChartCard(m, d, ui = {}, o = {}) {
  const ch = d.chart, c = d.compare, sim = !!o.sim, U = (sim ? ui.sim : ui) || {}, ns = sim ? "sim" : "";
  if (!ch) return null;
  if (sim && !(ch.dates && ch.dates.length)) return jtCard("Account against the index", "", '<div class="muted small">The chart starts once the simulated orders have filled.</div>');
  const names = sim ? { account: "Simulated account", index: ch.index_name || (d.header && d.header.index_name) || "Index" } : { ...JT_LINES, index: ch.index_name || (c && c.index_name) || "Index" };
  const hidden = new Set(U.hidden || []), keys = Object.keys(ch.series || {});
  const legend = keys.map((k, i) => `<button type="button" class="jt-lg${hidden.has(k) ? " off" : ""}" data-jt-lg="${esc(k)}" data-jt-ns="${ns}" aria-pressed="${!hidden.has(k)}"><i style="background:var(--s${(i % 6) + 1})"></i>${esc(names[k] || k)}</button>`).join("");
  const rng = `<div class="seg jt-rng" role="group" aria-label="Range">${JT_RANGES.map(([v, l]) => `<button type="button" data-jt-rng="${v}" data-jt-ns="${ns}" class="${(U.range || "start") === v ? "on" : ""}" aria-pressed="${(U.range || "start") === v}">${esc(l)}</button>`).join("")}</div>`;
  const note = ch.pre_settle ? `<div class="small muted jt-frame">${esc(ch.note || "")}: until then there is only the 100 start point.</div>` : '<div class="small muted">Every line starts at 100 on the same day with the same fake money, costs and rules; deposits are not profit.</div>';
  return jtCard(sim ? "Account against the index" : "Account against the index and the baselines", "100 = the start", `<div class="controls jt-chart-ctl">${legend}${rng}</div>${sim ? "" : jtCompare(d)}<div id="jt-${ns}chart"></div>${note}${sim ? "" : `<p class="small jt-tiers">${jtTiersLine(c && c.tiers)}</p>`}`, "jt-lazy");
}

/** Live figures for the header tiles: from the held stocks at their live prices (or the last close), so a price tick moves Account value, Total profit, Today,
 *  Current value and Open risk together. With no live prices these equal what the server computed from the last close. */
function jtLiveFigs(d, live) {
  const h = d.header, pos = d.positions || [];
  if (!pos.length) return { live: false, value: h.value, cur: h.current_value, profit: h.profit, profitPct: h.profit_pct, today: h.today.money, todayNote: h.today.note || null, todayPct: h.today.pct, risk: h.risk.money, riskPct: h.risk.pct };
  let cur = 0, move = 0, today = 0, tbase = 0, risk = 0, anyLive = false, counted = 0;
  pos.forEach((p) => {
    const l = live && live[p.symbol], isLive = !!(l && l.price != null && l.source !== "close"), px = isLive ? l.price : p.last_px;
    anyLive = anyLive || isLive;
    cur += px * p.units; move += (px - p.last_px) * p.units;
    let prev = isLive ? p.last_px : p.prev_close;
    if (!isLive && p.opened && p.close_date && p.opened >= p.close_date) prev = null;  // bought after the last close: no session since the buy, so no "Today" and no fee in it
    if (prev) { today += (px - prev) * p.units; tbase += prev * p.units; counted++; }
    const sp = p.plan && p.plan.stop_px;
    if (sp != null) risk += Math.max(0, (px - sp) * p.units);
  });
  const value = h.value + move, profit = value - (h.put_in || 0);
  return { live: anyLive, value, cur, profit, profitPct: h.put_in ? 100 * profit / h.put_in : null, today: counted ? today : null, todayNote: counted ? null : (h.today && h.today.note) || "no session since the buy", todayPct: tbase ? 100 * today / tbase : null, risk, riskPct: value ? 100 * risk / value : null };
}

/** The tiles at the top, ALWAYS (also before the first session settles): the Trades set (account value, return since the start against the index, total profit,
 *  today, current value, invested, cash, open risk) and the manager's own (positions, against the rules-only shadow / the random control / Me, the verdict, fees).
 *  A tile with no data says why. Before the first settle the figures come from the live account and the section says "not settled yet". */
/* The price book's label for the oldest live price shown: "Groww live · 14:32:05". */
const jtLiveTag = (live, m) => { const r = Object.values(live || {}).filter((l) => l && l.source !== "close" && l.price != null && l.as_of).sort((a, b) => (a.as_of < b.as_of ? -1 : 1))[0]; return r ? priceTag(r, m, { noPrice: true }) : ""; };
function jtHeader(m, d, money, live = {}, o = {}) {
  const h = d.header;
  if (!h) return "";
  const f = jtLiveFigs(d, live), why = h.why || {}, dash = '<span class="muted">—</span>';
  const ms = (v) => v == null ? dash : `<span class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : ""}${money(v)}</span>`;
  const T = (key, label, value, meta, lv = false, sm = false) => `<div class="card tile" data-tile="${key}"><div class="label">${esc(label)}</div><div class="value${sm ? " sm" : ""}"${lv ? ` data-lv="${key}-v"` : ""}>${value}</div><div class="meta"${lv ? ` data-lv="${key}-m"` : ""}>${meta}</div></div>`;
  const rival = (name, x, whyText) => x == null ? `${esc(name)} <span class="muted">—</span> <span class="small muted">${esc(whyText || "")}</span>` : `${esc(name)} ${jtSigned(x, 2, "%")}`;
  const gapTile = (key, label, gap, pct, name, whyText) => T(key, label, jtSigned(gap, 2, " pts"), gap == null ? `${esc(whyText || "needs both accounts settled")}` : `${esc(name)} ${jtSigned(pct, 2, "%")}`);
  const v = h.verdict, rk = h.risk || {}, nowTag = f.live ? "live" + (jtLiveTag(live, m) ? ` · ${jtLiveTag(live, m)}` : "") : (h.today && h.today.date ? `last session, ${fmt.date(h.today.date)}` : "since the last close");
  const core = [
    T("value", "Account value", money(f.value), `${h.settled ? `as of ${fmt.date(h.as_of)} close` : esc(h.basis)} · deposits are not profit`, true),
    T("twr", "Return since the start", jtDelta(h.twr_pct, 2), `${rival(h.index_name || "Index", h.index_pct, why.index)}${h.twr_pct == null ? `<div class="small muted">${esc(why.twr || "")}</div>` : ""}`),
    T("profit", "Total profit", ms(f.profit), `${jtDelta(f.profitPct, 2)} on the ${money(h.put_in)} you put in`, true),
    T("today", "Today", ms(f.today), `${f.todayNote ? esc(f.todayNote) : `${jtDelta(f.todayPct, 2)} ${esc(nowTag)}`}${(d.positions || []).length ? "" : " · nothing held"}`, true),
    T("cur", "Current value", money(f.cur), f.live ? "holdings at the live prices" : "holdings at the latest close", true),
    T("inv", "Invested", money(h.invested), `${h.open} open position${h.open === 1 ? "" : "s"}, at cost`),
    T("cash", "Cash", money(h.cash), `${money(h.free)} free · ${money(h.reserved)} reserved for waiting buys`),
    T("risk", "Open risk", money(f.risk), `${f.riskPct != null ? `${jtNum(f.riskPct, 1)}% of the account if every stop hits` : "if every stop hits"}${rk.no_stop ? ` · ${rk.no_stop} thesis position${rk.no_stop === 1 ? "" : "s"} counted as no stop` : ""}`, true)];
  const extra = [
    T("pos", "Positions", `${h.open} of ${h.max_open}`, h.waiting ? `+ ${h.waiting} waiting to fill` : "none waiting"),
    gapTile("vs-shadow", "vs rules-only shadow", h.gap_shadow, h.shadow_pct, "shadow", why.shadow),
    gapTile("vs-control", "vs random control", h.gap_control, h.control_pct, "control", why.control),
    gapTile("vs-me", "vs Me (My Book)", h.gap_me, h.me_pct, "Me", why.me || "My Book has no line for this period"),
    T("verdict", "Verdict", v ? `${v.closed_trades} of ${v.need_trades} closed` : "—", v ? `${v.sessions} of ${v.need_sessions} sessions · ${v.status === "too_early" ? "not judged yet" : esc(v.status)}` : esc(why.verdict || ""), false, true),
    T("fees", "Fees paid", money(h.fees), "costs paid on the paper fills")];
  return `<div class="grid g4 jt-tiles" id="jt-${o.sim ? "sim" : ""}tiles">${core.join("")}</div>${o.sim ? "" : `<div class="grid g6 jt-tiles">${extra.join("")}</div>`}`;
}

/** Today's decisions in place of Trades' advice rows: what the model bought / sold / revised, the run that made it and where it stands. */
function jtDecisions(m, d, money, o = {}) {
  const D = d.decisions || { rows: [], today: null }, rows = D.rows || [];
  const row = (x) => {
    const [k, l] = JT_DEC[x.side] || ["neutral", x.side], [sk, sl] = JT_DST[x.status] || ["neutral", x.status];
    const plan = x.plan || {}, bits = [];
    if (x.money) bits.push(money(x.money));
    if (x.side === "buy") bits.push(plan.thesis ? "thesis: no stop" : `target +${plan.target}% / stop −${plan.stop}%`, plan.max_hold_days ? `max hold ${plan.max_hold_days} sessions` : "");
    if (x.side === "revise") bits.push([plan.target != null ? `target +${plan.target}%` : "", plan.stop != null ? `stop −${plan.stop}%` : "", plan.max_hold_days ? `max hold ${plan.max_hold_days} sessions` : ""].filter(Boolean).join(" · "));
    const codes = x.status === "rejected" ? `<div class="small neg">${(x.codes || []).map((c) => `<code>${esc(c)}</code>`).join(" ")} ${esc(x.detail || "")}</div>` : x.detail && x.status !== "applied" ? `<div class="small muted">${esc(x.detail)}</div>` : "";
    return `<div class="tr-act" data-dec="${x.id}"><div>${chip(k, l)} <b>${stockLink(m, x.symbol)}</b> ${chip(sk, sl)} <span class="small muted">${bits.filter(Boolean).map(esc).join(" · ")}</span>
      ${jtReason(x.reason)}${codes}<div class="small muted">run #${x.run_id} · ${jtWhen(x.at)}${x.confidence != null ? ` · confidence ${x.confidence}` : ""}${x.fill_px != null ? (x.live_open ? ` · filled ${jtNum(x.units, 4)} live at the ${jtOpenAt(m)} open ${jtCur(m)}${jtNum(x.fill_px)}` : ` · filled ${jtNum(x.units, 4)} at ${jtNum(x.fill_px)}`) : ""}</div></div>
      <div class="tr-act-btns"><button class="btn sm" data-jt-why="${x.id}">Why?</button>${x.can_cancel && !o.sim ? `<button class="btn sm danger" data-jt-cancel="${x.exec_id}" data-jt-sym="${esc(x.symbol)}" title="Owner override: rare, needs a reason, audited">Cancel waiting order</button>` : ""}</div></div>`;
  };
  const today = rows.filter((x) => x.date === D.today), earlier = rows.filter((x) => x.date !== D.today);
  const last = !today.length && earlier.length ? earlier.filter((x) => x.date === earlier[0].date) : [];
  const shown = today.length ? today : last;
  const label = today.length ? "today" : last.length ? `last on ${fmt.date(last[0].date)}` : "";
  const rest = earlier.filter((x) => !last.includes(x));
  return jtCard("Today's decisions", `${label ? `${shown.length} ${label}` : "none yet"} · the model decides; you watch`, `
    ${shown.length ? shown.map(row).join("") : '<div class="muted small">The model has not placed an order yet. Decisions appear here after its run, each with its reason and where the order stands.</div>'}
    ${rest.length ? `<details class="fold"><summary class="small"><b>Earlier decisions</b> <span class="muted">${rest.length}</span></summary>${rest.map(row).join("")}</details>` : ""}`);
}

function jtWaitTile(m, o, money, sim = false) {
  const buy = o.side === "buy", pl = o.plan || {};
  return `<div class="card slot" data-oid="${o.id}">
    <div class="slot-head">${chip(buy ? "positive" : "warning", buy ? "buy waiting" : "sell waiting")} <b>${stockLink(m, o.symbol)}</b><span class="grow"></span>${sim ? "" : `<button class="linkbtn small neg" data-jt-cancel="${o.id}" data-jt-sym="${esc(o.symbol)}" title="Owner override: rare, needs a reason, audited">Cancel waiting order</button>`}</div>
    <div class="small">${o.entry === "limit" ? `limit <b>${jtNum(o.limit_px)}</b> or better` : "at the next session's open"} · ${o.sell_all ? "everything held" : money(o.money)}</div>
    <div class="small muted">fills ${fmt.date((o.fills_on || "").slice(0, 10))} · valid until ${fmt.date((o.valid_until || "").slice(0, 10))}${buy ? ` · ${money(o.reserved)} cash reserved` : ""}</div>
    ${buy && (pl.target != null || pl.thesis) ? `<div class="small muted">plan: ${pl.thesis ? "thesis, no stop" : `target +${pl.target}% / stop −${pl.stop}%`}${pl.max_hold_days ? ` · max hold ${pl.max_hold_days} sessions` : ""}</div>` : ""}${jtReason(o.reason)}</div>`;
}

/** The Record, Trades style: the model's trades by exit reason, by lane and by stage at entry; a trade you closed by hand has its own row. */
function jtRecord(d) {
  const r = d.record;
  if (!r) return '<div class="muted small">The record starts with the first closed trade.</div>';
  const dash = '<span class="muted">—</span>', pc = (v) => v == null ? dash : jtSigned(v, 2, "%");
  const cols = (title) => [{ h: title, f: (x) => `<b>${esc(x.label)}</b>${x.n && x.n < 5 ? ' <span class="small muted">(thin)</span>' : ""}` }, { h: "Trades", n: 1, f: (x) => x.n }, { h: "Average", n: 1, f: (x) => pc(x.avg_pct) },
    { h: "Median", n: 1, f: (x) => pc(x.median_pct) }, { h: "Win rate", n: 1, f: (x) => x.win_rate_pct == null ? dash : `${jtNum(x.win_rate_pct, 0)}%` }, { h: "Sessions held", n: 1, f: (x) => x.avg_days == null ? dash : jtNum(x.avg_days, 1) }];
  const all = r.all, o = r.owner_override;
  const sw = r.switches || { n: 0 }, lm = r.limits || { n: 0 };
  const rows = [{ label: "Switches", n: sw.n, a: sw.n ? `${jtNum(sw.win_rate_pct, 0)}% bought beat sold` : "none scored yet", b: sw.n ? `average gap ${pc(sw.avg_gap_pct)} after fees` : `${sw.waiting || 0} waiting for 20 sessions` },
    { label: "Limits vs buying at the open", n: lm.n, a: lm.n ? `${lm.filled} filled (${jtNum(lm.fill_rate_pct, 0)}%) · limit ${pc(lm.limit_avg_pct)} vs open-buy ${pc(lm.open_avg_same_pct)} on the same orders` : "none scored yet", b: lm.n ? `${lm.missed_winners} missed winners (never filled, open-buy over +5%)` : "" }];
  const extra = `<h3 class="small" style="margin:12px 0 4px">Switches and limit orders</h3>${table([{ h: "Row", f: (x) => `<b>${esc(x.label)}</b>` }, { h: "Count", n: 1, f: (x) => x.n }, { h: "Result", f: (x) => esc(x.a) }, { h: "Detail", f: (x) => esc(x.b) }], rows, "")}`;
  return `<p class="small">The model's closed trades: <b>${all.n}</b> · average ${pc(all.avg_pct)} · median ${pc(all.median_pct)} · win rate ${all.win_rate_pct == null ? "—" : jtNum(all.win_rate_pct, 0) + "%"} · ${all.avg_days == null ? "—" : jtNum(all.avg_days, 1)} sessions held</p>
    <div class="grid g3"><div>${table(cols("By exit reason"), r.by_exit, "No closed trades yet.")}</div><div>${table(cols("By lane"), r.by_lane, "No closed trades yet.")}</div><div>${table(cols("By stage at entry"), r.by_stage, "No closed trades yet.")}</div></div>
    ${extra}
    <h3 class="small" style="margin:12px 0 4px">Owner overrides ${chip("warning", "scored separately")}</h3>
    ${o.n ? table([{ h: "Stock", f: (t) => esc(t.symbol) }, { h: "Closed", f: (t) => fmt.date(t.closed) }, { h: "P&L", n: 1, f: (t) => jtNum(t.pnl) }, { h: "%", n: 1, f: (t) => pc(t.pnl_pct) }, { h: "Sessions held", n: 1, f: (t) => t.hold_days }], o.trades, "") : '<div class="muted small">None: you have not closed a trade by hand.</div>'}
    <p class="small muted">${esc(r.note)} Lane and stage are what the model was shown when it bought; a trade bought before that was recorded shows "not recorded".</p>`;
}

function jtMoneyInOut(d, money) {
  const a = d.account || d.account_now || {}, flows = (d.ledger || []).filter((r) => ["initial_credit", "deposit", "withdrawal"].includes(r.kind));
  return `<p class="small">Put in <b>${money(a.net_contributed)}</b>: start ${money(a.start_capital)} + deposits ${money(a.deposits)} − withdrawals ${money(a.withdrawals)}. Profit ${money(a.profit)}. Performance is time-weighted, so a deposit is never profit and a withdrawal never a loss.</p>
    ${table([{ h: "Date", f: (r) => fmt.date(r.date) }, { h: "Kind", f: (r) => esc(r.kind.replace("_", " ")) }, { h: "Amount", n: 1, f: (r) => money(r.amount) }, { h: "Balance", n: 1, f: (r) => money(r.balance) }, { h: "Note", f: (r) => `<span class="small muted">${esc(r.note || "")}</span>` }], flows, "No money moved yet.")}`;
}

/** The page as an ordered list of sections, from ONE set of renderers: the real account, and (`o.sim`) the simulated test, which differs only by its badge, by leaving
 *  out the shadow / control / Me / verdict tiles and the owner overrides, and by its data (`d.test`, read in the same shape). Each section is replaced on its own, and only
 *  when its HTML changed. `mins`: which sections are minimised (name -> true); a minimised section renders its head and a one-line summary and NO body.
 *  `ui`: the chart's range and hidden lines, the holdings sort. */
function jtParts(m, d, live, mins = {}, ui = {}, o = {}) {
  const sim = !!o.sim, pre = sim ? "sim-" : "", money = jtMoney(d), c = d.compare, v = c && c.verdict, S = [], h = d.header, ctl = d.account_ctl || {};
  const stop = d.stopped ? `<div class="banner critical slim"><div class="ico">!</div><div class="grow"><b>The manager is stopped.</b> <span class="small">${esc(d.stopped)}. No run starts and no order is accepted.</span></div></div>` : "";
  const warn = (d.warnings || []).length ? `<ul class="mb-warn">${d.warnings.map((w) => `<li>${chip("warning", "Warning")} ${esc(w)}</li>`).join("")}</ul>` : "";
  const verdict = v && !sim ? `<div class="banner ${v.status === "ahead" ? "positive" : "neutral"} slim"><div class="ico">i</div><div class="grow"><b>Verdict:</b> ${esc(v.text)} <span class="small muted">Judged only after ${v.need_trades} closed trades and ${v.need_sessions} sessions. A trade you close by hand is not counted.</span></div></div>` : "";
  const fold = (title, count, inner) => jtCard(title, count != null ? chip("neutral", String(count)) : "", inner);
  const ledger = table([{ h: "Date", f: (r) => fmt.date(r.date) }, { h: "Kind", f: (r) => esc(r.kind) }, { h: "Stock", f: (r) => r.symbol ? esc(r.symbol) : "" }, { h: "Amount", n: 1, f: (r) => money(r.amount) },
    { h: "Balance", n: 1, f: (r) => money(r.balance) }, { h: "Note", f: (r) => `<span class="small muted">${esc(r.note || "")}</span>` }], d.ledger || [], "No ledger rows.");
  const audit = () => table([{ h: "When", f: (x) => jtWhen(x.at) }, { h: "Action", f: (x) => esc(x.action) }, { h: "By", f: (x) => esc(x.by || "") }, { h: "Detail", f: (x) => `<span class="small muted">${esc(JSON.stringify(x.detail || {})).slice(0, 220)}</span>` }], d.audit || [], "No owner actions yet.");
  const wait = (d.pending || []).length ? `<div class="slots">${d.pending.map((x) => jtWaitTile(m, x, money, sim)).join("")}</div>` : '<div class="muted small">No orders waiting.</div>';
  const run0 = (d.runs || [])[0], pc = (x) => x == null ? "—" : `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)}%`, f = h ? jtLiveFigs(d, live) : null;
  const day = (iso) => iso ? new Date(String(iso).slice(0, 10) + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : "";
  const buys = d.buys || [], sells = d.sells || d.closed || [];
  const sums = {
    account: () => ctl.exists ? `${ctl.status} · ${money(h ? h.value : null)}${run0 ? ` · last run #${run0.id} ${(JT_STATUS[run0.status] || [0, run0.status])[1]}` : " · no run yet"}` : "no account yet",
    header: () => h ? `${money(f.value)} · return ${pc(h.twr_pct)} · today ${f.today == null ? "—" : money(f.today)}${h.settled ? "" : " · not settled yet"}` : "",
    chart: () => d.chart && d.chart.pre_settle ? esc(d.chart.note || "no points yet") : `account ${pc(h && h.twr_pct)} · ${((d.chart || {}).index_name || (h && h.index_name) || "index")} ${pc(h && h.index_pct)}`,
    decisions: () => { const D = d.decisions || { rows: [], today: null }, n = (D.rows || []).filter((x) => x.date === D.today).length; return n ? `${n} today` : (D.rows || []).length ? "none today" : "none yet"; },
    positions: () => `${(d.positions || []).length} open`, waiting: () => `${(d.pending || []).length} waiting`,
    record: () => `${(d.record && d.record.all ? d.record.all.n : 0)} closed trades`,
    buys: () => { if (!buys.length) return "Buys: none yet"; const filled = buys.filter((x) => x.status === "filled"), last = buys.map((x) => x.date || "").sort().at(-1); return `Buys: ${buys.length} · ${filled.length ? `${money(filled.reduce((a, x) => a + (x.money || 0), 0), 0)} invested` : "none filled yet"}${last ? ` · ${day(last)}` : ""}`; },
    sells: () => { if (!sells.length) return "Sells: nothing sold yet"; const t = sells.reduce((a, x) => a + (x.pnl || 0), 0); return `Sells: ${sells.length} · ${t >= 0 ? "+" : "−"}${money(Math.abs(t), 0)}`; },
    money: () => `put in ${money((d.account || d.account_now || {}).net_contributed)}`, ledger: () => `${(d.ledger || []).length} rows`, audit: () => `${(d.audit || []).length} entries`,
    export: () => "5 CSV files · mute", runs: () => run0 ? `last run #${run0.id} · ${run0.simulated ? "simulated" : (run0.trigger_label || run0.trigger)} · ${(JT_STATUS[run0.status] || [0, run0.status])[1]} ${jtDT(run0.finished_at || run0.started_at)}` : "no runs yet",
    notes: () => `${(d.notes || []).length} note${(d.notes || []).length === 1 ? "" : "s"}`, settings: () => "read-only",
  };
  const add = (name, part) => {
    if (!part) return;
    if (sim) part.sub = `${jtSim}${part.sub ? " " + part.sub : ""}`;
    const sm = (sums[name] || (() => ""))();
    S.push([pre + name, jtShell(pre + name, part, !!mins[pre + name], sim && !/^(Buys|Sells):/.test(sm) ? `simulated · ${sm}` : sm)]);
  };
  const raw = (name, html) => S.push([name, html]);
  if (!sim) raw("banners", stop + warn);
  const hdr = h ? jtCard("Account at a glance", h.settled ? `as of ${fmt.date(h.as_of)} close` : `${chip("warning", "not settled yet")} <span class="small muted">from the live account at the last stored close; the settled figures start after the first session</span>`,
    `<div class="jt-glance"><div class="jt-glance-donut"><div id="jt-${sim ? "sim" : ""}donut"></div><div class="jt-glance-cap"><b>Where the money is</b> · by sector, at the last close</div></div><div class="jt-glance-tiles">${jtHeader(m, d, money, live, o)}</div></div>${verdict}`, "jt-bare") : null;
  if (sim) { add("header", hdr); add("chart", jtChartCard(m, d, ui, o)); }
  else if (ctl.exists) { add("header", hdr); add("chart", jtChartCard(m, d, ui)); add("account", jtAccount(m, d, money)); raw("progress", jtRunTile(m, d, !!mins.account)); raw("progress-full", jtRunFullCard(m, d) || ""); }  // tiles, the chart right under them, then Account and the run tile as one row (the full step list full width below it)
  else { add("account", jtAccount(m, d, money)); add("header", hdr); add("chart", jtChartCard(m, d, ui)); }  // no account yet: the create form comes first
  add("decisions", jtDecisions(m, d, money, o));
  if (!d.account) {
    add("waiting", jtCard("Waiting to fill", "", wait));
    if (!sim) { add("runs", jtRuns(m, d)); add("ledger", fold("Ledger", (d.ledger || []).length, ledger)); add("audit", fold("Audit log", (d.audit || []).length, audit())); add("export", jtExport(m, d)); add("settings", jtSettings(d, money)); }
    return S;
  }
  add("positions", jtCard("Positions", `${d.positions.length} open${sim ? "" : " · prices refresh while the market is open (live) and show the close otherwise"}`, jtPositions(m, d, live, money, { sim, ui })));
  add("waiting", jtCard("Waiting to fill", "cash is reserved for waiting buys", wait));
  add("record", jtCard("Record", "the model's trades only", jtRecord(d)));
  add("buys", fold("Buys", buys.length, jtBuys(m, d, money))); add("sells", fold("Sells", sells.length, jtSells(m, sells, money)));
  add("money", fold("Money in and out", null, jtMoneyInOut(d, money))); add("ledger", fold("Ledger", (d.ledger || []).length, ledger));
  if (sim) return S;
  const notes = (d.notes || []).length ? jtCard("Sunday review notes", chip("neutral", "written by the model"), d.notes.map((n) => `<p class="small muted">${fmt.date(n.written.slice(0, 10))}</p><div class="jt-note">${esc(n.text).replace(/\n/g, "<br>")}</div>`).join("")) : null;
  add("audit", fold("Audit log", (d.audit || []).length, audit()));
  add("export", jtExport(m, d)); add("runs", jtRuns(m, d)); add("notes", notes); add("settings", jtSettings(d, money));
  return S;
}
function jtExport(m, d) {
  return jtCard("Export and messages", "", `<div class="controls">${["orders", "fills", "positions", "ledger", "runs"].map((w) => `<a class="btn sm" href="${jtUrl(m, `/export?what=${w}`)}" download>${w}.csv</a>`).join("")}
    <label class="field check"><span>Mute order / fill / exit / NAV messages</span><input type="checkbox" data-jt-mute${d.muted ? " checked" : ""}></label>
    <span class="small muted">Security alerts (a denied tool, a kill switch change, a failed run) are never muted.</span></div>`);
}
/** The whole page: the real account's sections, then the simulated test's (same renderers, own minimise keys `sim-*`). */
function jtSections(m, d, live, mins = {}, ui = {}) {
  const S = jtParts(m, d, live, mins, ui);
  if (d.test) {
    const money = jtMoney(d), t = d.test, sum = t.exists ? `${t.runs} run${t.runs === 1 ? "" : "s"} · account ${t.account ? money(t.account.nav) : "—"}` : "no simulated test";
    S.push(["test", jtShell("test", jtTestCard(m, d), !!mins.test, sum)]);
    if (t.exists && !mins.test) S.push(...jtParts(m, jtSimData(d), {}, mins, ui, { sim: true }));
  }
  return S;
}

/** The run diary: when, trigger, gate, turns, searches, tokens, cost-equivalent, orders with codes, denied tools, the review note, the transcript on demand. */
function jtRuns(m, d) {
  const tok = (r) => r.tokens_in == null && r.tokens_out == null ? "—" : fmt.compact((r.tokens_in || 0) + (r.tokens_out || 0) + (r.tokens_cache || 0));
  const rows = d.runs.map((r) => {
    const [k, l] = JT_STATUS[r.status] || ["neutral", r.status];
    const ords = r.orders.map((o) => `<li>${esc(o.side)} ${esc(o.symbol || "?")} ${o.status === "accepted" ? chip("positive", "accepted") : chip("critical", "rejected")} ${(o.codes || []).map((x) => `<code>${esc(x)}</code>`).join(" ")} ${o.why ? `<span class="small muted">${esc(o.why)}</span>` : ""}${jtReason(o.reason)}</li>`).join("");
    const den = r.denied_tools.length ? `<div class="small">${chip("warning", "denied tool attempts")} ${r.denied_tools.map((x) => `<code>${esc(typeof x === "string" ? x : x.tool || JSON.stringify(x))}</code>`).join(" ")}</div>` : "";
    const gate = r.gate == null ? '<span class="muted">—</span>' : r.gate === "passed" ? chip("positive", "passed") : `${chip("warning", "blocked")}<div class="small muted">${esc(String(r.gate).slice(0, 120))}</div>`;
    return `<tr><td>#${r.id}${r.simulated ? "<br>" + jtSim : ""}</td><td>${esc(jtWhen(r.started_at))}</td><td>${esc(r.trigger_label || r.trigger)}${r.run_mode === "replay" ? '<div class="small muted">replay</div>' : ""}</td><td>${gate}</td>
      <td>${chip(k, l)}${r.note && r.gate !== r.note ? `<div class="small muted">${esc(r.note).slice(0, 140)}</div>` : ""}</td>
      <td class="n">${r.duration_s == null ? "—" : Math.round(r.duration_s) + " s"}</td><td class="n">${r.turns ?? "—"}</td><td class="n">${r.searches ?? r.queries ?? 0}</td><td class="n" title="stocks the manager looked at this run (get_stock / get_stocks)">${r.checked ?? "—"}</td><td class="n" title="searches divided by buys: the guard needs at least 2 company searches for every buy">${r.searches_per_buy == null ? "—" : jtNum(r.searches_per_buy, 1)}</td><td title="extended thinking budget in tokens (the thinking text is never stored or shown)">${r.thinking ? "on · " + fmt.compact(r.thinking) : "off"}</td><td class="n" title="${esc(`${fmt.num(r.tokens_in || 0)} in + ${fmt.num(r.tokens_out || 0)} out + ${fmt.num(r.tokens_cache || 0)} cache`)}">${tok(r)}</td><td class="n" title="what Claude Code reports: the Pro login is not billed per run">${r.cost_usd == null ? "—" : "$" + jtNum(r.cost_usd, 2)}</td>
      <td>${r.orders.length ? `${r.accepted} ok · ${r.rejected} refused<ul class="jt-orders">${ords}</ul>` : '<span class="muted">no orders</span>'}${den}${r.review_note ? `<details><summary class="small"><b>Review note</b></summary><div class="jt-note small">${esc(r.review_note).replace(/\n/g, "<br>")}</div></details>` : ""}</td>
      <td><button class="btn sm" data-jt-tr="${r.id}">Transcript</button><div class="jt-tr" id="jt-tr-${r.id}"></div></td></tr>`;
  }).join("");
  return jtCard("Run diary", `${d.runs.length} latest · cost-equivalent is what Claude Code reports, not a bill`, `${rows ? `<div class="tbl-wrap"><table><thead><tr><th>Run</th><th>Started</th><th>Trigger</th><th>Gate</th><th>Status</th><th class="n">Time</th><th class="n">Turns</th><th class="n">Searches</th><th class="n" title="stocks looked at with get_stock / get_stocks">Stocks checked</th><th class="n" title="web searches divided by buys">Searches per buy</th><th>Thinking on</th><th class="n" title="in + out + cache">Tokens (incl. cache)</th><th class="n">Cost-equiv.</th><th>Orders</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>` : '<div class="muted small">No runs yet.</div>'}`);
}
function jtSettings(d, money) {
  const s = d.settings, g = s.guardrails, b = s.book;
  return jtCard("Settings", '<span class="small muted">read-only; they live in config/manager.toml and are enforced on the server</span>', `<ul class="small"><li>Fake money: ${money(s.start_capital)}, credited once. Paper only: no broker is connected.</li>
    <li>Per position at most ${g.max_position_pct}% of the account · at most ${g.max_open} open · at least ${g.min_cash_pct}% cash · each buy at most ${g.size_of_free_cash_pct}% of free cash · at most ${g.max_switches_per_week} switches a week · turnover at most ${g.max_turnover_pct}% of the account in 5 sessions · ${g.max_orders_per_run} orders a run${g.no_average_down ? " · no averaging down unless planned at entry" : ""}.</li>
    <li>A plan may be revised once a day per stock (${b.revisions_per_day}).</li><li>Judged after ${b.verdict_min_trades} closed trades and ${b.verdict_min_sessions} sessions against ${esc(s.index)}, the rules-only shadow (${b.shadow_size_pct}% of NAV per pick) and a random control.</li>
    <li>Model ${esc(s.model)}, up to ${s.max_turns} turns a run.</li></ul>`);
}

