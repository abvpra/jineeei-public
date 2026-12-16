/* ------------------------------------------------------------------ Signals & Orders */
async function pageSignals() {
  main().innerHTML = head("Signals", "Where daily recommendations will appear once a rule has passed its backtest and paper-trading gates.") + `
    <div class="banner warning"><div class="ico">!</div><div><b>Not recommendations yet</b>No rule has passed the Phase 1 gate. These are today's raw screen hits, listed for study only. Don't trade them.</div></div>
    <div class="section-gap"></div><div class="grid g2" id="sig"><div class="loading">Loading…</div></div>`;
  const res = await Promise.allSettled([api("/api/signals/IN"), api("/api/signals/US")]);
  $("#sig").innerHTML = res.map((x, i) => x.status === "rejected"
    ? `<div class="card">${errorBox(x.reason, { title: `${MKT[["IN", "US"][i]]}: couldn't load candidates` })}</div>` : null).map((h, i) => h ?? sigCard(res[i].value)).join("");
}
function sigCard(s) {
  return [s].map((s) => `<div class="card"><div class="card-head"><h2>${MKT[s.market]} candidates</h2>${chip("warning", "unvalidated")}</div>
    <div class="small muted" style="margin-bottom:8px">${esc(s.rule)} · ${fmt.date(s.last_session)}</div>
    ${table([
      { h: "Stock", f: (r) => stockLink(s.market, r.symbol) }, { h: "Close", n: 1, f: (r) => fmt.price(r.close, s.market) },
      { h: "Day", n: 1, f: (r) => delta(r.ret) }, { h: "Vol ×avg", n: 1, f: (r) => fmt.x(r.vol_ratio) },
      { h: "Tested rule", f: (r) => r.breakout_results ? `<span title="Breakout on ≥ 2× volume within 10 sessions of results the market liked (${r.results_react == null ? "" : fmt.pct(r.results_react, 1)})">★ after results</span>`
        : r.meets_rule ? '<span title="Breakout on at least 2× volume: the tested rule">✓</span>' : '<span class="muted" title="Below 2× volume: not the tested rule">below 2×</span>' },
    ], s.candidates, "No candidates today.")}
    ${s.rules_note ? `<p class="small muted">${esc(s.rules_note)}</p>` : ""}</div>`).join("");
}
async function pageOrders() {
  const o = await api("/api/orders");
  main().innerHTML = head("Orders", "Order placement opens in Phase 3, one market at a time, after its gates pass.") + `
    <div class="card"><div class="card-head"><div class="lock">🔒</div>${chip("neutral", "locked")}</div>
      <h2>Order execution is switched off</h2>
      <p class="ink2">Nothing on this dashboard can place an order. These have to be true first:</p>
      <ul class="checklist">${(o.preconditions || []).map((p) => `<li><span class="box"></span><span>${esc(p)}</span></li>`).join("")}</ul>
      <p class="explain">When this opens it will show positions, orders and P&amp;L against the monthly target, with every order confirmed by hand and hard loss limits enforced on the server.</p></div>`;
}


/* ------------------------------------------------------------------ Prediction test */
const H_LABEL = { 1: "Next day", 5: "Next week (5 sessions)", 20: "Next month (20 sessions)" };
const hName = (h) => H_LABEL[h] || `${h} sessions`;
const rolling = (vals, n) => vals.map((_, i) => {
  const w = vals.slice(Math.max(0, i - n + 1), i + 1).filter((v) => v != null && isFinite(v));
  return w.length >= Math.min(n, 5) ? w.reduce((a, b) => a + b, 0) / w.length : null;
});
function verdictKind(v = "") {
  return v.startsWith("better") ? "good" : v.startsWith("worse") ? "critical" : "warning";
}
function verdictTitle(v = "") {
  if (v.startsWith("better")) return "Working: better than luck";
  if (v.startsWith("worse")) return "Pointing the wrong way: worse than luck";
  if (v.startsWith("too few")) return "Too early to tell";
  if (v.startsWith("inside")) return "Not working yet: no better than luck";
  return v || "Not enough data yet";
}
const pctAuto = (v) => fmt.pct(v, Math.abs(v) < 0.001 && v !== 0 ? 3 : Math.abs(v) < 0.02 ? 2 : 1);
const inBand = (v, b) => v != null && b && v >= b[0] && v <= b[1];
const bandNote = (v, b, f) => !b ? "" : `luck band ${f(b[0])} to ${f(b[1])} · ${v == null ? "" : inBand(v, b) ? "inside" : v > b[1] ? "<strong>above</strong>" : "<strong>below</strong>"}`;

async function pageAccuracy(m = store.get("acc-m", "US"), h = store.get("acc-h", "20"), model = store.get("acc-model", "marks")) {
  m = (m || "US").toUpperCase(); store.set("acc-m", m); store.set("acc-h", h); store.set("acc-model", model);
  const go = (mm = m, hh = h, mo = model) => { location.hash = `#/accuracy/${mm}/${hh}/${encodeURIComponent(mo)}`; };
  main().innerHTML = head("Is the prediction working?",
    "Every past trading day the marks are recomputed with only what was known that day, turned into a predicted move, and checked against what the stock actually did.",
    seg("am", [["IN", "India"], ["US", "US"]], m)) + '<div id="acc"><div class="loading">Loading the test results…</div></div>';
  onSeg(main(), "am", (v) => go(v));
  const box = $("#acc");
  let d;
  try { d = await api(`/api/prediction-test/${m}?horizon=${h}&model=${encodeURIComponent(model)}`); }
  catch (e) {
    showError(box, e, { title: "No test results yet", retry: () => pageAccuracy(m, h, model), kind: e.code === "no_data" ? "warning" : "critical" });
    if (e.code === "no_data") { box.insertAdjacentHTML("beforeend", `<div class="section-gap"></div><div class="controls"><button class="btn primary" id="acc-run">Run the test now</button><span id="acc-job" class="small"></span></div>`); wireRun(m); }
    return;
  }
  h = String(d.horizon);
  const s = d.summary || {}, P = (v) => fmt.pct(v, 2), H = (v) => fmt.pctPlain(v, 1), C = (v) => v == null ? "—" : (v > 0 ? "+" : "") + v.toFixed(3);
  const excluded = (d.run.params.excluded || []).join(", ");
  const ex = d.run.params.extras || {}, EXN = { news_pos: "good news", news_neg: "bad news", pre_event: "day before an event" };
  const extrasNote = Object.keys(ex).length ? ` · stored data behind the news / event sliders: ${Object.entries(ex).map(([k, v]) => `${EXN[k] || k} ${fmt.pctPlain(v, 0)}`).join(", ")} of stock-days` : "";
  box.innerHTML = `
    <div class="controls">
      <div class="field">Predicting${seg("ah", d.horizons.map((x) => [String(x), hName(x)]), h)}</div>
      ${d.models.length > 1 ? `<div class="field">Variant<select id="acc-model">${d.models.map((x) => `<option ${x === d.model ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></div>` : ""}
      <div class="grow"></div>
      <button class="btn" id="acc-run">Run the test now</button><span id="acc-job" class="small"></span>
    </div>
    <div class="section-gap"></div>
    <div class="banner ${verdictKind(s.verdict)}"><div class="ico">${verdictKind(s.verdict) === "good" ? "✓" : "!"}</div><div class="grow">
      <b>${esc(verdictTitle(s.verdict))}</b>
      ${s.days ? `Over ${s.days} trading days (${fmt.date(s.from)} – ${fmt.date(s.to)}), the call “will this stock beat the average stock over the ${esc(hName(+h).toLowerCase())}?” was right <strong>${H(s.hit_rate)}</strong> of the time. A coin flip gets 50%; the same test with shuffled marks got ${H(s.hit_band?.[0])} to ${H(s.hit_band?.[1])}.
      ${s.independent_periods < 10 ? ` Only ${s.independent_periods} non-overlapping ${h}-session periods so far, so any verdict here is fragile.` : ""}` : "The test window has no finished outcomes for this horizon yet."}
      <span class="muted">Test run ${esc((d.run.created || "").slice(0, 10))} · ${fmt.num(d.run.params.eligible_per_day)} stocks a day${excluded ? ` · left out: ${esc(excluded)} (no stored history)` : ""}${extrasNote}.</span></div></div>
    <div class="section-gap"></div>
    <div class="grid g3">
      <div class="tile"><div class="label">Accuracy (direction vs market)</div><div class="value">${H(s.hit_rate)}</div><div class="meta">${bandNote(s.hit_rate, s.hit_band, H)}</div></div>
      <div class="tile"><div class="label">Marks-vs-move correlation</div><div class="value">${C(s.rank_ic)}</div><div class="meta">${bandNote(s.rank_ic, s.ic_band, C)} · up on ${fmt.pctPlain(s.ic_positive_days)} of days</div></div>
      <div class="tile"><div class="label">Best 10% minus worst 10%</div><div class="value">${delta(s.spread, 2)}</div><div class="meta">by marks · average per ${h}-session period</div></div>
    </div>
    <div class="section-gap"></div>
    <div class="grid">
      <div class="card"><div class="card-head"><h2>Do higher marks bring bigger moves?</h2><span class="sub">stocks split into 10 groups by marks each day</span></div>
        <div id="ch-dec"></div>
        <p class="explain">Bars: what each group actually did vs the average stock over the ${esc(hName(+h).toLowerCase())}. Line: what the model predicted. If marks work, the bars climb from left (lowest marks) to right (highest).</p></div>
    </div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>Daily accuracy</h2><span class="sub">share of stocks whose direction vs the market was right</span></div><div id="ch-hit"></div></div>
      <div class="card"><div class="card-head"><h2>Daily correlation</h2><span class="sub">marks vs actual move, by day · line = 20-day average</span></div><div id="ch-ic"></div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Which parts of the marks help?</h2><span class="sub">each component on its own, same days and stocks</span></div>
      <div id="ch-comp"></div><div class="section-gap"></div><div id="comp"></div>
      <p class="explain">Correlation of each component's score with the actual moves, averaged over days. Positive helps, negative hurts. “Clear” needs |t| ≥ 2 on non-overlapping periods; with only a few periods most results are unclear. Use this to try a variant: <code>jineeei predict-eval --market ${m} --model test1 --weights momentum=30,low_vol=0</code>.</p></div>
    <div class="section-gap"></div>
    <div id="stocks"><div class="loading">Loading the stock lists…</div></div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>Latest predictions</h2><span class="sub">${d.latest_as_of ? `made ${fmt.date(d.latest_as_of)} · waiting for the outcome` : ""}</span></div><div id="latest"></div>
        <p class="explain">${fmt.num(d.pending.predictions)} predictions over ${d.pending.days} day${d.pending.days === 1 ? "" : "s"} are still waiting for their ${h}-session outcome; the nightly run fills them in.</p></div>
      <div class="card"><div class="card-head"><h2>Test runs</h2><span class="sub">variant “${esc(d.model)}” · latest first</span></div><div id="runs"></div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Day by day</h2><span class="sub">click a day to see its stocks</span></div><div id="days"></div><div id="day"></div></div>
    <p class="explain">How to read this: <b>accuracy</b> is the share of stock-days where the predicted direction vs the average stock was right. <b>Correlation</b> (−1 to +1) asks whether higher marks went with bigger moves. Pros are pleased with +0.03 to +0.05 held for years. The <b>luck band</b> is the same test with each stock's marks swapped with another's: results inside it can't be told apart from chance.</p>`;

  onSeg(box, "ah", (v) => go(m, v, d.model));
  $("#acc-model")?.addEventListener("change", (e) => go(m, h, e.target.value));
  wireRun(m);

  // deciles
  const dec = d.deciles;
  barChart($("#ch-dec"), { labels: dec.map((r) => String(r.decile)), values: dec.map((r) => r.actual), line: dec.map((r) => r.predicted),
    time: false, barName: "Actual vs market", lineName: "Predicted", yFmt: pctAuto, tipFmt: (v) => fmt.pct(v, 2), height: 220,
    tipTitle: (i) => `Group ${dec[i].decile} of 10 · avg marks ${dec[i].marks?.toFixed(0)} · ${fmt.num(dec[i].n)} stock-days · right ${H(dec[i].hit_rate)}` });
  // daily accuracy & correlation
  const days = d.daily.map((r) => r.as_of), hits = d.daily.map((r) => r.hit_rate), ics = d.daily.map((r) => r.rank_ic);
  lineChart($("#ch-hit"), { dates: days, series: [
    { name: "Daily", color: cssVar("--s1"), values: hits },
    { name: "20-day average", color: cssVar("--s2"), values: rolling(hits, 20) }],
    baseline: 0.5, height: 200, yFmt: (v) => fmt.pctPlain(v, 0), tipFmt: (v) => fmt.pctPlain(v, 1) });
  barChart($("#ch-ic"), { labels: days, values: ics, line: rolling(ics, 20), barName: "Correlation", lineName: "20-day average",
    yFmt: (v) => v.toFixed(2), tipFmt: (v) => C(v), height: 200 });
  // components
  const comp = d.components;
  const cs = comp.filter((c) => c.key !== "total");
  barChart($("#ch-comp"), { labels: cs.map((c) => SHORT[c.key] || c.label), values: cs.map((c) => c.ic), time: false, height: 180,
    barName: "Correlation", yFmt: (v) => v.toFixed(2), tipFmt: (v) => C(v), tipTitle: (i) => cs[i].label });
  $("#comp").innerHTML = table([
    { h: "Component", f: (c) => c.key === "total" ? "<b>Total marks</b>" : `${c.source === "you" ? "★ " : ""}${esc(c.label)}` },
    { h: "Weight", n: 1, f: (c) => c.key === "total" ? "" : String(d.run.weights[c.key] ?? 0) },
    { h: "Correlation", n: 1, cls: (c) => tint(c.ic, 0.03), f: (c) => C(c.ic) },
    { h: "Days positive", n: 1, f: (c) => fmt.pctPlain(c.positive_days) },
    { h: "t", n: 1, f: (c) => c.t == null ? "—" : c.t.toFixed(1) },
    { h: "Signal", f: (c) => c.t == null ? chip("neutral", "too few periods") : Math.abs(c.t) >= 2 ? chip(c.t > 0 ? "good" : "critical", c.t > 0 ? "clear: helps" : "clear: hurts") : chip("neutral", "unclear") },
    { h: "Stocks scored", n: 1, f: (c) => fmt.pctPlain(c.coverage) },
  ], comp, "No outcomes yet to judge components.");
  // latest
  $("#latest").innerHTML = table([
    { h: "#", n: 1, f: (r) => String(r.rank) },
    { h: "Stock", f: (r) => stockLink(m, r.symbol) },
    { h: "Marks", f: (r) => marksBar(r.total) },
    { h: `Predicted vs market`, n: 1, f: (r) => r.predicted_excess == null ? '<span class="muted">not calibrated yet</span>' : delta(r.predicted_excess, 2) },
  ], d.latest, "No predictions stored yet.");
  // runs
  $("#runs").innerHTML = table([
    { h: "Run", f: (r) => esc((r.created || "").slice(0, 10)) },
    { h: "Up to", f: (r) => fmt.date(r.end) },
    { h: "Accuracy", n: 1, f: (r) => H(r.hit_rate) },
    { h: "Correlation", n: 1, f: (r) => C(r.rank_ic) },
    { h: "Verdict", f: (r) => chip(verdictKind(r.verdict), verdictTitle(r.verdict)) },
  ], d.history.slice(0, 10));
  // day by day
  const rows = [...d.daily].reverse();
  let allDays = false;
  const renderDays = () => {
  $("#days").innerHTML = table([
    { h: "Day", f: (r) => `<a href="#" data-day="${r.as_of}">${fmt.date(r.as_of)}</a>` },
    { h: "Stocks", n: 1, f: (r) => fmt.num(r.n) },
    { h: "Accuracy", n: 1, cls: (r) => tint(r.hit_rate == null ? null : r.hit_rate - 0.5, 0.05), f: (r) => H(r.hit_rate) },
    { h: "Correlation", n: 1, cls: (r) => tint(r.rank_ic, 0.1), f: (r) => C(r.rank_ic) },
    { h: "Best−worst 10%", n: 1, f: (r) => delta(r.spread, 2) },
    { h: "Avg error", n: 1, f: (r) => r.mae == null ? "—" : fmt.pctPlain(r.mae, 2) },
  ], allDays ? rows : rows.slice(0, 20), "No finished outcomes yet.") + (rows.length > 20
    ? `<div class="controls" style="margin-top:10px"><button class="btn" id="days-more">${allDays ? "Show the latest 20" : `Show all ${rows.length} days`}</button></div>` : "");
  $$("[data-day]", box).forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); showDay(m, d.model, h, a.dataset.day); }));
  $("#days-more")?.addEventListener("click", () => { allDays = !allDays; renderDays(); });
  };
  renderDays();
  pageStocks(m, h, d.model);
}

const BIAS = { overrated: ["critical", "marks too high"], underrated: ["warning", "marks too low"], timing: ["neutral", "wrong timing"] };
const TRAIT_FMT = { vol: (v) => fmt.pctPlain(v, 0), window_return: (v) => fmt.pctPlain(v, 1), coverage: (v) => fmt.pctPlain(v, 0), beta: (v) => v.toFixed(2),
  big_moves: (v) => v.toFixed(1), size_pct: (v) => v.toFixed(0), liq_rank: (v) => v.toFixed(0), results_in_window: (v) => fmt.pctPlain(v, 0) };

