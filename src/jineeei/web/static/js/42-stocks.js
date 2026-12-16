async function pageStocks(m, h, model) {
  const el = $("#stocks"); if (!el) return;
  let d;
  try { d = await api(`/api/prediction-test/${m}/stocks?horizon=${h}&model=${encodeURIComponent(model)}`); }
  catch (e) { showError(el, e, { title: "No stock-by-stock results yet", kind: e.code === "no_data" ? "warning" : "critical" }); return; }
  const c = d.counts, lk = d.luck, r = d.rules, prof = d.profile, hn = hName(+h).toLowerCase();
  const few = d.median_independent < 10;
  const rule = (x) => fmt.pctPlain(x, 0);
  const cols = [
    { h: "Stock", f: (s) => `<span title="${esc([s.name, s.sector].filter(Boolean).join(" · "))}">${stockLink(m, s.symbol)}</span>` },
    { h: "Calls right", n: 1, cls: (s) => tint(s.hit_rate - 0.5, 0.2), f: (s) => `${fmt.pctPlain(s.hit_rate, 0)}${s.clear ? " ●" : ""}` },
    { h: "Marks", n: 1, f: (s) => s.avg_marks == null ? "—" : s.avg_marks.toFixed(0) },
    { h: "Predicted", n: 1, f: (s) => s.avg_predicted == null ? "—" : fmt.pct(s.avg_predicted, 2) },
    { h: "Actual", n: 1, cls: (s) => tint(s.avg_actual), f: (s) => s.avg_actual == null ? "—" : fmt.pct(s.avg_actual, 2) },
    { h: "Why", f: (s) => BIAS[s.bias] ? chip(BIAS[s.bias][0], BIAS[s.bias][1]) : "" },
  ];
  const worked = d.stocks.filter((s) => s.status === "worked"), failed = d.stocks.filter((s) => s.status === "failed").reverse();
  let all = false;
  const lists = () => {
    const cut = (a) => all ? a : a.slice(0, 25);
    $("#stk-lists").innerHTML = `<div class="grid g2">
      <div><h4>Prediction worked (${worked.length})</h4>${table(cols, cut(worked), "No stock reached the bar.")}</div>
      <div><h4>Prediction failed (${failed.length})</h4>${table(cols, cut(failed), "No stock fell to the bar.")}</div></div>
      ${Math.max(worked.length, failed.length) > 25 ? `<div class="controls" style="margin-top:10px"><button class="btn" id="stk-more">${all ? "Show the top 25 of each" : `Show all ${worked.length} + ${failed.length} stocks`}</button></div>` : ""}`;
    $("#stk-more")?.addEventListener("click", () => { all = !all; lists(); });
  };
  const sec = prof.sectors.filter((s) => s.notable || prof.sectors.indexOf(s) < 5).slice(0, 8);
  el.innerHTML = `<div class="card"><div class="card-head"><h2>Which stocks did the prediction work for?</h2>
      <span class="sub">${fmt.date(d.window.start)} – ${fmt.date(d.window.end)} · ${hn} calls</span>
      <a class="btn" href="/api/prediction-test/${m}/stocks.csv?horizon=${h}&model=${encodeURIComponent(model)}" download>Download CSV</a></div>
    <p class="explain" style="margin-top:0">Each day the marks make a call for every stock: “will it beat the average stock?”. <b>Worked</b> = the call was right on at least ${rule(r.worked)} of the days, <b>failed</b> = right on at most ${rule(r.failed)}. Of ${fmt.num(c.stocks)} stocks, <b>${c.worked}</b> worked and <b>${c.failed}</b> failed.
    ● marks a clear result (about 2+ standard errors from a coin flip). “Predicted” and “Actual” are the average move vs the market per ${h}-session period. Hover a stock for its name and sector; the CSV has every trait.</p>
    <div class="banner ${few ? "warning" : "info"}"><div class="ico">!</div><div class="grow">
      <b>${few ? "Mostly luck at this horizon" : "How much of this is luck?"}</b>
      With a coin-flip model, about <strong>${lk.worked.toFixed(0)}</strong> stocks would land in “worked” and <strong>${lk.failed.toFixed(0)}</strong> in “failed” just by chance, because each stock has only about ${d.median_independent.toFixed(0)} independent ${hn} periods in the window. Only ${c.clear_worked} worked and ${c.clear_failed} failed stocks are clear results. ${few ? "Try the shorter horizons (next day or week) or a longer test (<code>--months 12</code>) before drawing conclusions." : "Read the gap between the real counts and these luck numbers as the signal."}</div></div>
    <div class="section-gap"></div><div id="stk-lists"></div></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>What do the failed stocks have in common?</h2><span class="sub">failed (${prof.failed}) vs worked (${prof.worked})</span></div>
    ${!prof.enough ? `<p class="explain">Needs at least 5 worked and 5 failed stocks to compare. Try another horizon or a longer test.</p>` : `
      ${prof.hints.length ? `<div class="hints">${prof.hints.slice(0, 6).map((x) => `<div class="banner info"><div class="ico">→</div><div class="grow">${esc(x.text)}</div></div>`).join("")}</div>` : `<p class="explain">No trait separates failed from worked stocks clearly yet (nothing above 2 standard errors). That is itself a finding: the misses don't follow the traits we measure, so a new kind of data is likely needed.</p>`}
      <div class="section-gap"></div>
      <div class="grid g2"><div><h4>Traits</h4>${table([
        { h: "Trait", f: (t) => `${t.component ? "mark: " : ""}${esc(t.label)}` },
        { h: "Worked", n: 1, f: (t) => (TRAIT_FMT[t.key] || ((v) => v.toFixed(0)))(t.worked) },
        { h: "Failed", n: 1, f: (t) => (TRAIT_FMT[t.key] || ((v) => v.toFixed(0)))(t.failed) },
        { h: "Differs?", f: (t) => t.notable ? chip("warning", t.z < 0 ? "failed: higher" : "failed: lower") : chip("neutral", "no clear gap") },
      ], prof.traits.slice(0, 14))}</div>
      <div><h4>Sectors</h4>${table([
        { h: "Sector", f: (s) => esc(s.sector) },
        { h: "Stocks", n: 1, f: (s) => String(s.stocks) },
        { h: "Worked", n: 1, f: (s) => String(s.worked) },
        { h: "Failed", n: 1, cls: (s) => tint(-s.z, 3), f: (s) => `${s.failed} (${fmt.pctPlain(s.fail_share, 0)})` },
        { h: "Differs?", f: (s) => s.notable ? chip(s.z > 0 ? "critical" : "good", s.z > 0 ? "fails more" : "fails less") : "" },
      ], sec, "Too few stocks per sector.")}</div></div>`}
    <p class="explain">These are leads, not proof: with only the test window's data some gaps appear by chance. Use them to choose what to try next, then test it with a variant (<code>jineeei predict-eval --market ${m} --model test1 --weights …</code>) and see whether the overall result moves outside the luck band. “Marks too high” stocks are the ones to study: something about them the marks can't see made them lag.</p></div>`;
  lists();
}

async function showDay(m, model, h, day) {
  const el = $("#day");
  el.innerHTML = '<div class="section-gap"></div><div class="loading">Loading…</div>';
  let d;
  try { d = await api(`/api/prediction-test/${m}/day/${day}?horizon=${h}&model=${encodeURIComponent(model)}`); }
  catch (e) { showError(el, e, { title: "Couldn't load that day" }); return; }
  const cols = [
    { h: "#", n: 1, f: (r) => String(r.rank) },
    { h: "Stock", f: (r) => stockLink(m, r.symbol) },
    { h: "Marks", n: 1, f: (r) => r.total == null ? "—" : r.total.toFixed(1) },
    { h: "Predicted", n: 1, f: (r) => r.predicted_excess == null ? "—" : fmt.pct(r.predicted_excess, 2) },
    { h: "Actual vs market", n: 1, cls: (r) => tint(r.actual_excess), f: (r) => r.actual_excess == null ? '<span class="muted">pending</span>' : fmt.pct(r.actual_excess, 2) },
    { h: "Stock move", n: 1, f: (r) => r.actual_return == null ? "—" : fmt.pct(r.actual_return, 2) },
    { h: "Right?", f: (r) => r.hit == null ? "—" : r.hit ? chip("good", "yes") : chip("critical", "no") },
  ];
  const a = d.accuracy;
  el.innerHTML = `<div class="section-gap"></div><h3>${fmt.date(d.as_of)} → ${d.target_date ? fmt.date(d.target_date) : "outcome pending"}</h3>
    <p class="small ink2">${fmt.num(d.n)} stocks${a ? ` · accuracy ${fmt.pctPlain(a.hit_rate, 1)} · correlation ${a.rank_ic == null ? "—" : a.rank_ic.toFixed(3)}` : ""}</p>
    <div class="grid g2"><div><h4>Highest marks</h4>${table(cols, d.top)}</div><div><h4>Lowest marks</h4>${table(cols, d.bottom)}</div></div>`;
  el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function wireRun(m) {
  const btn = $("#acc-run"), name = `predict-eval-${m}`;
  if (!btn) return;
  const watch = (job) => {
    const render = (j) => {
      const el = $("#acc-job"); if (!el) return;
      btn.disabled = j.status === "running";
      el.innerHTML = j.status === "running" ? `${runChip("running")} <span class="muted">${esc((j.log.at(-1) || "starting…").slice(-90))}</span>`
        : j.status === "failed" ? `${runChip("failed")} <span class="muted">${esc(j.summary || "")}</span>` : runChip(j.status);
    };
    render(job);
    if (job.status !== "running") return;
    const t = setInterval(async () => {
      let j;
      try { j = (await api("/api/jobs")).jobs.find((x) => x.id === job.id); } catch { return; }
      if (!j) { clearInterval(t); return; }
      render(j);
      if (j.status !== "running") { clearInterval(t); if (j.status !== "failed") route(); }
    }, 2000);
    pageTimers.push(t);
  };
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try { watch(await api(`/api/jobs/${name}`, { method: "POST" })); }
    catch (e) { toast(e.message || "Couldn't start the test"); btn.disabled = false; }
  });
  api("/api/jobs").then((j) => { const r = j.jobs.find((x) => x.name === name && x.status === "running"); if (r) watch(r); }).catch(() => {});
}

/* ------------------------------------------------------------------ Trades */
/* The real-money test: six slots per market, a frozen buy-day list twice a week, exit advice every night,
   and a record of what was done against what the plan said. Prices shown here are the last close unless the
   market is open (then live for India; for the US live from IEX, or 15+ minutes late for a stock IEX has no print for); nothing here places an order. */
const trUrl = (m, p = "") => `/api/trades/${m}${p}`;
const trPost = (m, p, body = {}) => api(trUrl(m, p), { method: "POST", headersJson: true, body: JSON.stringify(body) });
const trSigned = (v, m) => v == null ? "—" : `<span class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : "−"}${fmt.price(Math.abs(v), m)}</span>`;
/* ---- the holdings table shared by Trades and Jineeei trades: one renderer, so both show the same columns, order, formats and sorting ----
   o = { m: market, px(h): the live price or the last close, dayChg(h): the 1-day move, href(h), stockExtra(h): small text under the name, extra(h): cells after the common ones,
         cols: [[key, label, numeric, sortValue(h)]] the columns after the common ones }
   The 52-week range, the value and the profit carry data-lv so a live price moves them without a rebuild. */
function rangePos(h, p) {  /* where the price sits between its 52-week low and high (0 = the low, 1 = the high); a live price beyond either end moves that end */
  if (h.low_52w == null || h.high_52w == null || p == null) return null;
  const lo = Math.min(h.low_52w, p), hi = Math.max(h.high_52w, p);
  return hi > lo ? (p - lo) / (hi - lo) : 0.5;
}
function rangeBar(h, p, m) {
  const pos = rangePos(h, p);
  if (pos == null) return '<span class="muted">—</span>';
  const lo = Math.min(h.low_52w, p), hi = Math.max(h.high_52w, p);
  const tip = `52-week low ${fmt.price(lo, m)} · now ${fmt.price(p, m)} · high ${fmt.price(hi, m)} · ${fmt.pct(p / hi - 1, 1)} from the high, ${fmt.pct(p / lo - 1, 1)} above the low`;
  return `<div class="rng" title="${esc(tip)}"><span class="rng-l">L</span><span class="rng-track"><i style="left:${(pos * 100).toFixed(1)}%"></i></span><span class="rng-h">H</span></div>
      <div class="small muted rng-pct">${fmt.pctPlain(pos, 0)} of range</div>`;
}
function HCOL(o) {
  return [["symbol", "Stock", 0, (h) => h.symbol], ["qty", "Qty", 1, (h) => h.qty], ["entry", "Average", 1, (h) => h.entry],
    ["price", "Market price (1d%)", 1, (h) => o.dayChg(h)], ["range", "52w range", 1, (h) => rangePos(h, o.px(h))], ["value", "Current (invested)", 1, (h) => o.px(h) * h.qty],
    ["pnl", "Profit", 1, (h) => (o.px(h) - h.entry) * h.qty], ...(o.cols || [])];
}
function holdRow(h, o) {
  const p = o.px(h), pnl = (p - h.entry) * h.qty, pp = h.entry ? p / h.entry - 1 : null, m = o.m;
  return `<tr data-hid="${esc(h.id)}"><td>${o.href ? `<a href="${o.href(h)}">${esc(h.symbol)}</a>` : `<b>${esc(h.symbol)}</b>`}<div class="small muted">${esc((h.name || "").slice(0, 30))}</div>${o.stockExtra ? o.stockExtra(h) : ""}</td><td class="n">${fmt.qty(h.qty)}</td><td class="n">${fmt.price(h.entry, m)}</td>
      <td class="n" data-lv="px">${fmt.price(p, m)}<div class="small">${delta(o.dayChg(h), 2)}</div></td>
      <td class="rng-cell" data-lv="range">${rangeBar(h, p, m)}</td>
      <td class="n" data-lv="val"><b>${fmt.price(p * h.qty, m)}</b><div class="small muted">invested ${fmt.price(h.entry * h.qty, m)}</div></td>
      <td class="n" data-lv="pnl">${trSigned(pnl, m)}<div class="small">${delta(pp, 1)}</div></td>${o.extra ? o.extra(h) : ""}</tr>`;
}
const trWhen = (iso) => iso ? new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "—";
const trDay = (iso) => iso ? new Date(iso + "T00:00:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" }) : "—";
const TR_RULE = { stop: "Stop hit", disaster: "Disaster stop", trail: "Trailing stop", t1: "Take some profit", exhaustion: "Move looks tired",
  news_shock: "Bad news", verdict_red: "Evaluator turned red", results_risk: "Results due", dead_money: "Dead money", max_hold: "Held too long",
  thesis_red: "Thesis: Evaluator red / bad news", thesis_incident: "Thesis: incident you noted", weak_quarters: "Results worse, quarters in a row", thesis_quarters: "Thesis: results worse, quarters in a row", thesis_profit: "Thesis: back in profit", thesis_review: "Review: would you buy it today?" };
const trRule = (r) => TR_RULE[r] || r;
const TR_SERIES = { account: ["Your account", "--s1"], plan: ["Plan: rules applied exactly", "--s3"], skipped: ["Skipped top picks", "--s2"], holdings: ["All holdings (as held now)", "--serious"], shadow_phold: ["Shadow: p_hold exits (same picks)", "--s2"] };

/** A horizontal price ladder: stop · entry · now · target · trail. Zones: red below the entry down to the stop, blue above. */
function trLadder(l, now, m) {
  if (!l || now == null) return "";
  const pts = [["stop", "Stop", l.stop], ["disaster", "Exit", l.disaster], ["entry", "Buy", l.entry], ["now", "Now", now], ["t1", "T1", l.t1], ["trail", "Trail", l.trail]]
    .filter(([, , v]) => v != null && isFinite(v));
  const vals = pts.map((p) => p[2]), lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.08 || hi * 0.02;
  const a = lo - pad, b = hi + pad, X = (v) => ((v - a) / (b - a)) * 100;
  const zone = (from, to, cls) => from != null && to != null && from !== to ? `<i class="lad-zone ${cls}" style="left:${X(Math.min(from, to))}%;width:${Math.abs(X(to) - X(from))}%"></i>` : "";
  const sorted = pts.slice().sort((p, q) => p[2] - q[2]);
  const mk = sorted.map(([k, label, v], i) => {
    const left = Math.min(92, Math.max(8, X(v)));
    return `<i class="lad-mk ${k}" style="left:${X(v)}%"></i><span class="lad-lbl ${i % 2 ? "below" : "above"} ${k}" style="left:${left}%">${label} ${fmt.compact(v)}</span>`;
  }).join("");
  return `<div class="ladder" title="Stop ${fmt.price(l.stop, m)} · Buy ${fmt.price(l.entry, m)} · Now ${fmt.price(now, m)} · T1 ${fmt.price(l.t1, m)}${l.trail != null ? ` · Trail ${fmt.price(l.trail, m)}` : ""}"><div class="lad-track"></div>${zone(l.stop, l.entry, "risk")}${zone(l.entry, Math.max(l.t1 ?? l.entry, now), "gain")}${mk}</div>`;
}

/** Candles with the plan's levels as lines and the fills as arrows. */
function trPositionChart(host, { candles, levels, marks, market, height = 340 }) {
  host.classList.add("chart");
  mount(host, () => {
    host.innerHTML = "";
    const W = host.clientWidth || 800, H = height, m = { l: 64, r: 70, t: 8, b: 22 };
    const n = candles.length;
    if (!n) { host.innerHTML = '<div class="muted small">No prices yet.</div>'; return; }
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const lv = [["Stop", levels?.stop, "--down"], ["Buy", levels?.entry, "--ink-2"], ["T1", levels?.t1, "--good"], ["Exit", levels?.disaster, "--critical"]].filter((x) => x[1] != null);
    const prices = candles.flatMap((c) => [c[2], c[3]]).filter((v) => v != null), pmin = Math.min(...prices), pmax = Math.max(...prices);
    const all = prices.concat(lv.map((x) => x[1]).filter((v) => v > pmin * 0.6 && v < pmax * 1.5)); // a far-off level is named in the text, not drawn
    const ticks = niceTicks(Math.min(...all), Math.max(...all), 5), y0 = ticks[0], y1 = ticks.at(-1);
    const Y = (v) => m.t + ih - ((v - y0) / (y1 - y0 || 1)) * ih, step = iw / n, X = (i) => m.l + i * step + step / 2;
    const bw = Math.max(1, Math.min(step * 0.7, 12));
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, host);
    ticks.forEach((t) => { svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid-line" }, s); svg("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, s).textContent = fmt.compact(t); });
    const span = (new Date(candles.at(-1)[0]) - new Date(candles[0][0])) / 864e5;
    dateTickIdx(candles.map((c) => c[0]), iw).forEach((i) => { svg("text", { x: X(i), y: H - 4, "text-anchor": "middle" }, s).textContent = dateLabel(candles[i][0], span); });
    candles.forEach((c, i) => {
      const [, o, h, l, cl] = c, col = cl >= (o ?? cl) ? cssVar("--up") : cssVar("--down");
      if (h != null && l != null) svg("line", { x1: X(i), x2: X(i), y1: Y(h), y2: Y(l), stroke: col }, s);
      svg("rect", { x: X(i) - bw / 2, y: Y(Math.max(o ?? cl, cl)), width: bw, height: Math.max(1, Math.abs(Y(o ?? cl) - Y(cl))), fill: col }, s);
    });
    lv.filter((x) => x[1] >= y0 && x[1] <= y1).forEach(([label, v, c]) => {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: cssVar(c), "stroke-dasharray": "5 4", "stroke-width": 1.2 }, s);
      svg("text", { x: W - m.r + 4, y: Y(v) + 4, fill: cssVar(c) }, s).textContent = `${label} ${fmt.compact(v)}`;
    });
    (marks || []).forEach((mk) => {
      const i = candles.findIndex((c) => c[0] >= mk.date);
      if (i < 0) return;
      const buy = mk.side === "buy", x = X(i), y = Y(mk.price), col = buy ? cssVar("--good") : cssVar("--critical");
      svg("path", { d: buy ? `M${x},${y - 2}l-6,10h12z` : `M${x},${y + 2}l-6,-10h12z`, fill: col, stroke: cssVar("--surface") }, s)
        .appendChild(Object.assign(svg("title"), { textContent: `${buy ? "Bought" : "Sold"} ${mk.qty} at ${fmt.price(mk.price, market)} on ${mk.date}` }));
    });
    const tip = tipFor(host), hit = svg("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, s);
    hit.addEventListener("pointermove", (e) => {
      const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W, i = Math.max(0, Math.min(n - 1, Math.floor((px - m.l) / step)));
      const [d, o, h, l, c] = candles[i];
      tip.innerHTML = `<div class="t">${fmt.date(d)}</div>` + [["Open", o], ["High", h], ["Low", l], ["Close", c]].map(([k, v]) => `<div class="r"><span>${k}</span><b>${fmt.price(v, market)}</b></div>`).join("");
      placeTip(tip, host, (X(i) / W) * host.clientWidth, e.clientY - r.top);
    });
    hit.addEventListener("pointerleave", () => tip.classList.add("hidden"));
  });
}

/** A donut: slices [{label, value}] with the total in the middle. */
/** The sector donut: a big ring, the large slices named on leader lines, the small ones by hovering; a click on any slice
 *  (or its name) opens its detail through `onSlice(slice, total)`. */
function trDonut(host, slices, centre, onSlice, sub = "in stocks") {
  host.classList.add("chart", "donut-wrap");
  mount(host, () => {
    host.innerHTML = "";
    const tot = slices.reduce((a, x) => a + x.value, 0);
    if (!tot) { host.innerHTML = '<div class="muted small">Nothing held.</div>'; return; }
    const base = ["--s1", "--s2", "--s3", "--s4", "--serious", "--good", "--warning", "--critical"];
    const colour = (x, i) => x.label === "Cash" ? cssVar("--axis") : i < base.length ? cssVar(base[i]) : `color-mix(in srgb, ${cssVar(base[i % base.length])} 55%, white)`;
    const W = 680, H = 300, cx = W / 2, cy = H / 2, R = 104, r = 66, MIN = 0.055;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "donut-svg", role: "img", "aria-label": "Where the money is, by sector" }, host);
    const tip = document.createElement("div"); tip.className = "donut-tip hidden"; host.appendChild(tip);
    const show = (e, x) => {
      const hb = host.getBoundingClientRect();
      tip.innerHTML = `<b>${esc(x.label)}</b> ${fmt.pctPlain(x.value / tot, 1)}<div class="small muted">${x.members && x.members.length ? `${x.members.length} stock${x.members.length === 1 ? "" : "s"} · click for the list` : ""}</div>`;
      tip.classList.remove("hidden");
      tip.style.left = `${e.clientX - hb.left + 12}px`; tip.style.top = `${e.clientY - hb.top + 12}px`;
    };
    const labels = [];
    let ang = -Math.PI / 2;
    slices.forEach((x, i) => {
      const a = (x.value / tot) * Math.PI * 2, e = ang + Math.min(a, Math.PI * 2 - 1e-4), big = a > Math.PI ? 1 : 0, mid = (ang + e) / 2;
      const P = (rad, t) => `${(cx + rad * Math.cos(t)).toFixed(2)},${(cy + rad * Math.sin(t)).toFixed(2)}`;
      const path = svg("path", { d: `M${P(R, ang)}A${R},${R} 0 ${big} 1 ${P(R, e)}L${P(r, e)}A${r},${r} 0 ${big} 0 ${P(r, ang)}Z`, fill: colour(x, i), stroke: cssVar("--surface"), "stroke-width": 2, class: "donut-slice", tabindex: 0 }, s);
      path.addEventListener("mousemove", (ev) => show(ev, x));
      path.addEventListener("mouseleave", () => tip.classList.add("hidden"));
      path.addEventListener("click", () => onSlice && onSlice(x, tot));
      if (a / (Math.PI * 2) >= MIN) labels.push({ x, mid, i, side: Math.cos(mid) >= 0 ? 1 : -1, y: cy + (R + 18) * Math.sin(mid) });
      ang += a;
    });
    // names on leader lines, kept apart on each side
    for (const side of [1, -1]) {
      const L = labels.filter((l) => l.side === side).sort((p, q) => p.y - q.y);
      L.forEach((l, k) => { if (k && l.y - L[k - 1].y < 17) l.y = L[k - 1].y + 17; });
      for (let k = L.length - 1; k >= 0; k--) { if (L[k].y > H - 10) L[k].y = H - 10; if (k < L.length - 1 && L[k + 1].y - L[k].y < 17) L[k].y = L[k + 1].y - 17; }
      L.forEach((l) => {
        const c = colour(l.x, l.i), p0 = [cx + (R + 2) * Math.cos(l.mid), cy + (R + 2) * Math.sin(l.mid)], p1 = [cx + (R + 16) * Math.cos(l.mid), cy + (R + 16) * Math.sin(l.mid)];
        const xe = cx + side * (R + 44);
        svg("polyline", { points: `${p0[0].toFixed(1)},${p0[1].toFixed(1)} ${p1[0].toFixed(1)},${p1[1].toFixed(1)} ${xe.toFixed(1)},${l.y.toFixed(1)}`, fill: "none", stroke: c, "stroke-width": 1.2 }, s);
        const t = svg("text", { x: xe + side * 5, y: l.y + 4, "text-anchor": side > 0 ? "start" : "end", class: "donut-label" }, s);
        t.textContent = `${l.x.label} ${fmt.pctPlain(l.x.value / tot, 0)}`;
        t.addEventListener("click", () => onSlice && onSlice(l.x, tot));
        t.addEventListener("mousemove", (ev) => show(ev, l.x)); t.addEventListener("mouseleave", () => tip.classList.add("hidden"));
      });
    }
    svg("text", { x: cx, y: cy - 2, "text-anchor": "middle", class: "label-strong donut-centre" }, s).textContent = centre;
    svg("text", { x: cx, y: cy + 16, "text-anchor": "middle", class: "donut-sub" }, s).textContent = sub;
  });
}

/* -- dialogs ------------------------------------------------------------------------------ */
/** A small modal form. fields: [{name,label,type,value,options,placeholder,hint}] → resolves with the values, or null if cancelled. */
/** onSubmit(values) saves from inside the dialog: the buttons are disabled while it runs, an error is shown in the dialog (nothing else changes)
    and the dialog stays open; when it resolves the dialog closes and resolves with {...values, _result}. */
function trDialog({ title, intro = "", fields, submit = "Save", danger = false, extra = "", market = "", onSubmit = null, onOpen = null }) {
  return new Promise((resolve) => {
    const dlg = document.createElement("dialog");
    dlg.className = "tr-dialog";
    const input = (f) => {
      const id = `trf-${f.name}`, v = f.value ?? "";
      if (f.type === "select") return `<select id="${id}" name="${f.name}">${f.options.map((o) => `<option value="${esc(o[0] ?? o)}"${String(o[0] ?? o) === String(v) ? " selected" : ""}>${esc(o[1] ?? o)}</option>`).join("")}</select>`;
      if (f.type === "textarea") return `<textarea id="${id}" name="${f.name}" rows="${f.rows || 3}" placeholder="${esc(f.placeholder || "")}">${esc(v)}</textarea>`;
      if (f.type === "checkbox") return `<input id="${id}" name="${f.name}" type="checkbox"${v ? " checked" : ""}>`;
      if (f.symbols) return `<span class="search tr-search"><input id="${id}" name="${f.name}" type="text" value="${esc(v)}" placeholder="${esc(f.placeholder || "type a name or symbol")}" required autocomplete="off"><span class="suggest hidden" data-sug></span></span>`;
      return `<input id="${id}" name="${f.name}" type="${f.type || "text"}" value="${esc(v)}" placeholder="${esc(f.placeholder || "")}"${f.step ? ` step="${f.step}"` : ""}${f.list ? ` list="${f.list}"` : ""}${f.required ? " required" : ""} autocomplete="off">`;
    };
    dlg.innerHTML = `<form method="dialog"><h3>${esc(title)}</h3>${intro ? `<p class="small muted">${intro}</p>` : ""}<div class="tr-fields">${fields.map((f) =>
      `<label class="field${f.type === "checkbox" ? " check" : ""}"><span>${esc(f.label)}</span>${input(f)}${f.hint ? `<span class="small muted">${esc(f.hint)}</span>` : ""}</label>`).join("")}</div>
      ${extra}<div class="tr-err"></div><div class="controls end"><button type="button" class="btn" data-cancel>Cancel</button><button type="submit" class="btn ${danger ? "danger" : "primary"}">${esc(submit)}</button></div></form>`;
    document.body.appendChild(dlg);
    let saving = false;
    const done = (v) => { dlg.close(); dlg.remove(); resolve(v); };
    $("[data-cancel]", dlg).addEventListener("click", () => { if (!saving) done(null); });
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); if (!saving) done(null); });
    $("form", dlg).addEventListener("submit", async (e) => {
      e.preventDefault();
      if (saving) return;
      const out = {};
      fields.forEach((f) => { const el = $(`[name="${f.name}"]`, dlg); out[f.name] = f.type === "checkbox" ? el.checked : el.value.trim(); });
      if (!onSubmit) { done(out); return; }
      const btns = $$("button", dlg), ok = $("button[type=submit]", dlg), label = ok.textContent, err = $(".tr-err", dlg);
      saving = true; err.textContent = ""; btns.forEach((b) => { b.disabled = true; }); ok.textContent = "Saving…";
      try { done({ ...out, _result: await onSubmit(out) }); }
      catch (ex) { saving = false; btns.forEach((b) => { b.disabled = false; }); ok.textContent = label; err.textContent = ex.message || String(ex); }
    });
    fields.filter((f) => f.symbols).forEach((f) => attachSymbolSearch($(`[name="${f.name}"]`, dlg), $("[data-sug]", dlg), market || f.symbols));
    if (onOpen) onOpen(dlg);
    dlg.showModal();
    const first = $("input:not([type=checkbox]), select, textarea", dlg); if (first) first.focus();
  });
}
const trLocalNow = () => { const d = new Date(); d.setMinutes(d.getMinutes() - d.getTimezoneOffset()); return d.toISOString().slice(0, 16); };
const trIso = (local, m) => {
  // a typed time is the market's local time: attach its UTC offset (India +05:30; US from New York's own rules)
  if (!local) return null;
  if (m === "IN") return `${local}:00+05:30`;
  const guess = Date.parse(`${local}:00Z`);
  const parts = Object.fromEntries(new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", hour12: false, year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).formatToParts(new Date(guess)).map((x) => [x.type, x.value]));
  const off = Math.round((Date.UTC(+parts.year, +parts.month - 1, +parts.day, +parts.hour % 24, +parts.minute) - guess) / 6e4), a = Math.abs(off);
  return `${local}:00${off < 0 ? "-" : "+"}${String(Math.floor(a / 60)).padStart(2, "0")}:${String(a % 60).padStart(2, "0")}`;
};

/** Type a name or symbol, pick a match, the box fills itself (the same search as the Stock page). */
function attachSymbolSearch(input, sug, m) {
  let timer, items = [], sel = -1, seq = 0;
  const hide = () => sug.classList.add("hidden");
  const pick = (it) => { input.value = it.symbol; hide(); input.dispatchEvent(new CustomEvent("symbol-picked", { detail: it })); };
  const show = () => {
    sug.innerHTML = items.length ? items.map((it, i) => `<div data-s="${esc(it.symbol)}" class="${i === sel ? "on" : ""}"><b>${esc(it.symbol)}</b><span class="muted small">${esc((it.name || "").slice(0, 34))}${it.liq_rank ? ` · #${it.liq_rank}` : ""}</span></div>`).join("")
      : '<div class="muted small">No matching stock.</div>';
    sug.classList.toggle("hidden", !input.value.trim());
    $$("div[data-s]", sug).forEach((d, i) => d.addEventListener("mousedown", (e) => { e.preventDefault(); pick(items[i]); }));
  };
  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (!q) { items = []; hide(); return; }
    timer = setTimeout(async () => {
      const mine = ++seq;
      let r;
      try { r = await api(`/api/symbols/${m}?q=${encodeURIComponent(q)}`); } catch { r = []; }
      if (mine !== seq) return;
      items = r.slice(0, 8); sel = -1; show();
    }, 150);
  });
  input.addEventListener("keydown", (e) => {
    const open = !sug.classList.contains("hidden") && items.length;
    if (e.key === "ArrowDown" && open) { sel = Math.min(items.length - 1, sel + 1); show(); e.preventDefault(); }
    else if (e.key === "ArrowUp" && open) { sel = Math.max(0, sel - 1); show(); e.preventDefault(); }
    else if (e.key === "Enter" && open) { pick(items[Math.max(0, sel)]); e.preventDefault(); }
    else if (e.key === "Escape" && open) { hide(); e.stopPropagation(); e.preventDefault(); }
  });
  input.addEventListener("blur", () => setTimeout(hide, 150));
}

/** The top recommended stocks of the current buy day, to pick one for the fill form. Resolves with the stock, or null. */
function trPickRecommended(m, bd) {
  return new Promise((resolve) => {
    const dlg = document.createElement("dialog");
    dlg.className = "tr-dialog";
    const top = (bd.top || []).slice(0, 5);
    dlg.innerHTML = `<form method="dialog"><h3>Import from the recommendations</h3>
      <p class="small muted">Top ${top.length} for the ${trDay(bd.buy_session)} buy day, from the ${fmt.date(bd.signal_date)} close${(bd.run_info || {}).stale_signal ? ` (the ${fmt.date(bd.run_info.stale_signal)} run hasn't happened yet; the list is rebuilt when it does)` : ""}. Pick the one you bought; you then enter the quantity and price you actually got.</p>
      <div class="tr-rec">${top.map((c, i) => `<button type="button" class="tr-rec-row" data-i="${i}"><span class="n">${c.wildcard ? "★" : c.top_rank ?? i + 1}</span><span class="grow"><b>${esc(c.symbol)}</b><span class="small muted"> ${esc((c.name || "").slice(0, 30))}</span></span>
        ${c.evaluator ? chip(EV_KIND[c.evaluator.verdict] || "neutral", String(Math.round(c.evaluator.mark))) : ""}${c.timing ? chip(STAGE_KIND[c.timing.stage] || "neutral", c.timing.label) : ""}<span class="small">${fmt.price(c.close, m)}</span><span class="small muted">${c.qty ? `${fmt.qty(c.qty)} sh` : ""}</span></button>`).join("")}</div>
      <div class="controls end"><button type="button" class="btn" data-cancel>Cancel</button></div></form>`;
    document.body.appendChild(dlg);
    const done = (v) => { dlg.close(); dlg.remove(); resolve(v); };
    $("[data-cancel]", dlg).addEventListener("click", () => done(null));
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); done(null); });
    $$(".tr-rec-row", dlg).forEach((b) => b.addEventListener("click", () => done(top[+b.dataset.i])));
    dlg.showModal();
  });
}

/** Records a buy or sell. prefill: {symbol, side, qty, price, advice_id, buy_day_id, origin}. Handles the "7th stock" and "paused" confirmations. */
async function trFillDialog(m, prefill = {}, symbols = []) {
  const cur = m === "IN" ? "₹" : "$";
  const held = (sym) => (window.__trCards || []).filter((c) => c.symbol === String(sym || "").trim().toUpperCase());
  const start = prefill.side === "update" ? held(prefill.symbol)[0] : null;
  const fields = [
    { name: "symbol", label: "Stock", value: prefill.symbol || "", symbols: m, hint: "Type a name or symbol and pick it from the list." },
    { name: "side", label: "Side", type: "select", options: [["buy", "Bought"], ["sell", "Sold"], ["update", "Update (set to the broker's numbers)"]], value: prefill.side || "buy" },
    { name: "qty", label: "Quantity", type: "number", step: "any", value: prefill.qty ?? (start ? start.qty : ""), required: true },
    { name: "price", label: `Price you got (${cur})`, type: "number", step: "any", value: prefill.price ?? (start ? +(+start.entry).toFixed(4) : ""), required: true },
    { name: "filled_at", label: `When (${m === "IN" ? "India" : "New York"} time)`, type: "datetime-local", value: trLocalNow() },
    { name: "fees", label: "Fees and taxes", type: "number", step: "any", placeholder: "blank = estimate from the cost model", hint: "Type the real number from the broker's contract note if you have it." },
    ...(prefill.side === "sell" ? [] : [{ name: "origin", label: "Whose idea", type: "select", options: [["system", "The list (system)"], ["mine", "Mine"]], value: prefill.origin || "system" },
      { name: "thesis", label: "Why (one line)", type: "textarea", value: prefill.thesis || "" }]),
    { name: "target", label: "Which one", type: "select", options: [["trade", "The Trades position"], ["holding", "The existing holding"]], value: prefill.target || "trade" },
    { name: "note", label: "Note (optional)", value: "", placeholder: "e.g. bought more in the app; Groww's average after a bonus" },
  ];
  const confirm = { confirm_over: false, force: false, size_reason: null };
  /* "Update": what the position is now, from the broker. Not a trade: no cash, no record. Shows before -> after and asks to confirm. */
  const plan = (v) => {
    const cards = held(v.symbol), kind = cards.length > 1 ? v.target : cards[0]?.kind, c = cards.find((x) => x.kind === kind) || cards[0];
    const q = +v.qty, a = +v.price;
    if (!c) return { err: `${String(v.symbol).toUpperCase()} is not an open Trades position or an existing holding. Use Bought to open one.` };
    return { c, kind: c.kind, q, a, before: `${fmt.qty(c.qty)} × ${fmt.price(c.entry, m)} = ${fmt.price(c.qty * c.entry, m)} invested`, after: q > 0 && a > 0 ? `${fmt.qty(q)} × ${fmt.price(a, m)} = ${fmt.price(q * a, m)} invested` : "—" };
  };
  /* the save runs inside the dialog; the three "are you sure" answers re-send the same fill with the confirmation */
  const save = async (v) => {
    if (v.side === "update") {
      const p = plan(v);
      if (p.err) throw new Error(p.err);
      if (!(p.q > 0) || !(p.a > 0)) throw new Error("Enter the total quantity and the average price from your broker (both more than zero). To close the position, use Sold.");
      if (!window.confirm(`Update ${v.symbol.toUpperCase()} to the broker's numbers?\n\nBefore: ${p.before}\nAfter:  ${p.after}\n\nThis is an adjustment, not a trade: cash and the record do not change.`)) throw new Error("Not updated.");
      return trPost(m, "/adjust", { symbol: v.symbol.toUpperCase(), qty: p.q, avg: p.a, note: v.note || null, target: held(v.symbol).length > 1 ? v.target : null });
    }
    const body = { symbol: v.symbol.toUpperCase(), side: v.side, qty: +v.qty, price: +v.price, filled_at: trIso(v.filled_at, m), fees: v.fees === "" ? null : +v.fees,
      origin: v.origin || prefill.origin || null, buy_day_id: prefill.buy_day_id ?? null, thesis: v.thesis || null, advice_id: prefill.advice_id ?? null };
    for (;;) {
      try { return await trPost(m, "/fills", { ...body, ...confirm }); }
      catch (e) {
        if (e.code === "no_slot" && !confirm.confirm_over && window.confirm(`${e.message}\n\nBuy it anyway as an extra stock outside the six slots?`)) { confirm.confirm_over = true; continue; }
        if (e.code === "needs_reason" && !confirm.size_reason) {
          const why = (window.prompt(`${e.message}\n\nWhy this size? (kept with the trade and shown in the record)`) || "").trim();
          if (why) { confirm.size_reason = why; continue; }
        }
        if (e.code === "paused" && !confirm.force && window.confirm(`${e.message}\n\nRecord the fill anyway? (It is flagged as bought while paused.)`)) { confirm.force = true; continue; }
        throw e;
      }
    }
  };
  /* the dialog follows the Side choice: Update shows the broker's total and average (and a note), hides fees / time / idea */
  const onOpen = (dlg) => {
    const el = (n) => $(`[name="${n}"]`, dlg), box = (n) => el(n)?.closest("label");
    const view = () => {
      const upd = el("side").value === "update", sell = el("side").value === "sell";
      ["filled_at", "fees", "origin", "thesis"].forEach((n) => box(n)?.classList.toggle("hidden", upd));
      box("note").classList.toggle("hidden", !upd);
      box("target").classList.toggle("hidden", !(upd && held(el("symbol").value).length > 1));
      box("qty").firstElementChild.textContent = upd ? "Total quantity now (from your broker)" : "Quantity";
      box("price").firstElementChild.textContent = upd ? `Average price now (${cur}, from your broker)` : `Price you got (${cur})`;
      $("h3", dlg).textContent = upd ? `Update ${el("symbol").value.toUpperCase() || "a position"}` : sell ? "Record a sale" : "Record a purchase";
      $("button[type=submit]", dlg).textContent = upd ? "Save update" : "Save fill";
      const pv = $("[data-preview]", dlg);
      if (!upd) { pv.innerHTML = ""; return; }
      const p = plan({ symbol: el("symbol").value, target: el("target").value, qty: el("qty").value, price: el("price").value });
      pv.innerHTML = p.err ? `<span class="muted">${esc(p.err)}</span>` : `<b>Before</b> ${esc(p.before)}<br><b>After</b> ${esc(p.after)}<div class="muted">An adjustment, not a trade: cash, the record and realised profit do not change. Undo last fill takes it back.</div>`;
    };
    ["input", "change", "symbol-picked"].forEach((ev) => dlg.addEventListener(ev, view));
    view();
  };
  const v = await trDialog({ title: `${prefill.side === "sell" ? "Record a sale" : "Record a purchase"}`, intro: prefill.intro || "Enter what actually happened at your broker. This is the only way fills reach the record.", fields, submit: "Save fill", market: m, onSubmit: save, onOpen,
    extra: '<div class="tr-preview small" data-preview></div>' });
  return v ? v._result : false;
}

