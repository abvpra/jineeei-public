async function pagePredictions(root, m = store.get("pr-m", "IN")) {
  root.innerHTML = '<div class="card loading">Loading…</div>';
  let d;
  try { d = await api("/api/predictions?status=all"); }
  catch (e) { showError(root, e, { title: "Couldn't load your predictions", retry: () => pagePredictions(root, m) }); return; }
  const today = new Date().toISOString().slice(0, 10), week = new Date(Date.now() + 7 * 864e5).toISOString().slice(0, 10);
  const legRow = (i) => `<div class="controls pr-leg" data-leg="${i}">
      <div class="field">What happens<select data-f="kind">${Object.entries(PR_KIND).map(([k, l]) => `<option value="${k}">${l}</option>`).join("")}</select></div>
      <div class="field"><span data-f="lbl">Price</span><input type="number" step="any" min="0" data-f="v" style="width:110px" placeholder="e.g. 631"></div>
      <div class="field">From<input type="date" data-f="ws" value="${today}"></div>
      <div class="field">To<input type="date" data-f="we" value="${week}"></div>
      <button class="btn" data-rm="${i}" title="Remove this leg">✕</button></div>`;
  const open = d.predictions.filter((p) => p.status === "open"), done = d.predictions.filter((p) => p.status !== "open");
  const rec = d.record, o = rec.overall;
  const verdict = o.legs === 0 ? "Nothing scored yet." : `${o.hits} of ${o.legs} legs hit (${fmt.pctPlain(o.hit_rate)}).${o.luck_band ? ` Luck alone would give ${prPct(o.luck_rate)} (95% range ${prPct(o.luck_band[0])} to ${prPct(o.luck_band[1])}).` : ""}`;
  const todayIso = new Date().toISOString().slice(0, 10);
  const predTable = (rows, canCancel) => table([
    { h: "Stock", f: (p) => `${stockLink(p.market, p.symbol)} <span class="chip neutral">${p.market}</span><div class="small muted">${p.back_entered ? chip("warning", "back-entered") + " " : ""}saved ${esc(prWhen(p.created_at, p.market))}${p.back_entered ? ` · said ${esc(prWhen(p.stated_at, p.market))}` : ""} ${p.market === "IN" ? "IST" : "ET"}</div>`, s: (p) => p.symbol },
    { h: "Forecast", f: (p) => p.legs.map((lg) => prLegHtml(lg, p.market)).join("") + (p.thesis ? `<div class="small ink2">${esc(p.thesis)}</div>` : "") + (p.tags.length ? `<div>${p.tags.map((t) => chip("neutral", t)).join(" ")}</div>` : "") },
    { h: "Last close", n: 1, f: (p) => p.last_close == null ? "—" : fmt.price(p.last_close, p.market) },
    { h: "Trade plan", f: (p) => prPlanHtml(p, p.market) },
    ...(canCancel ? [{ h: "", f: (p) => p.legs.every((lg) => lg.starts_in > 0) ? `<button class="btn" data-cancel="${p.id}">Cancel</button>` : "" }] : []),
  ], rows, canCancel ? "No open forecasts. Add one above." : "Nothing scored yet.");
  const tagRows = Object.entries(rec.by_tag).map(([t, g]) => ({ t, ...g }));
  root.innerHTML = `
    <div class="card"><div class="card-head"><h2>New forecast</h2><span class="sub">saved with the server's clock · cannot be edited · scored every night</span></div>
      <div class="controls">
        <div class="field">Market${seg("prm", [["IN", "India"], ["US", "US"]], m)}</div>
        <div class="field">Stock<input type="text" id="pr-sym" list="pr-syms" autocomplete="off" placeholder="e.g. ${m === "IN" ? "TIMEX" : "MDB"}" style="width:150px"><datalist id="pr-syms"></datalist></div>
        <div class="field">Tags<span class="inline" id="pr-tags">${PR_TAGS.map((t) => `<label class="small"><input type="checkbox" value="${t}"> ${t}</label>`).join(" ")}</span></div>
      </div>
      <div id="pr-legs">${legRow(0)}</div>
      <div class="controls"><button class="btn" id="pr-add">+ Add a leg</button></div>
      <div class="controls"><div class="field grow">Why (optional)<input type="text" id="pr-thesis" maxlength="500" placeholder="your reasoning, in a line"></div></div>
      <details class="help"><summary>Trade plan and "made on" (optional)</summary>
        <div class="controls">
          <div class="field">Buy at (blank = next open)<input type="number" step="any" min="0" id="pr-entry" style="width:110px"></div>
          <div class="field">Target (sell when the high reaches it)<input type="number" step="any" min="0" id="pr-target" style="width:110px"></div>
          <div class="field">Stop (sell on a close at or below)<input type="number" step="any" min="0" id="pr-stop" style="width:110px"></div>
          <div class="field">Out by<input type="date" id="pr-exit"></div>
          <div class="field">Made on (only if you said it earlier)<input type="datetime-local" id="pr-stated"></div></div>
        <p class="explain">The plan is replayed like My trades: buy at the typed price when a session's range reaches it, otherwise the next open; costs taken off. A forecast saved with a "made on" time is shown as back-entered, so the honest ones stay separate.</p></details>
      <div class="controls"><button class="btn primary" id="pr-save">Save forecast</button><button class="btn" id="pr-score">Update scores now</button><span class="small" id="pr-msg"></span></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Open forecasts</h2><span class="sub">${open.length}</span></div>${predTable(open, true)}</div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Your record</h2><span class="sub">hit rate against how often a random forecast of that size hits in the same stock</span></div>
      <div class="banner ${o.verdict === "above luck" && o.legs >= rec.min_scored ? "good" : "warning"}"><div class="ico">${o.verdict === "above luck" && o.legs >= rec.min_scored ? "✓" : "!"}</div><div class="grow"><b>${esc(!o.legs ? "Nothing scored yet" : o.legs < rec.min_scored ? "Too early to judge" : o.verdict)}</b> ${esc(verdict)}
        ${o.legs && o.legs < rec.min_scored ? ` Fewer than ${rec.min_scored} scored legs: a hint, not a verdict.` : ""}</div></div>
      ${tagRows.length ? `<div class="section-gap"></div>` + table([
        { h: "Tag", f: (r) => esc(r.t) }, { h: "Legs scored", n: 1, f: (r) => String(r.legs) },
        { h: "Hit rate", n: 1, f: (r) => fmt.pctPlain(r.hit_rate) },
        { h: "Luck alone", n: 1, f: (r) => r.luck_rate == null ? "—" : `${prPct(r.luck_rate)} <span class="small muted">(${prPct(r.luck_band[0])} to ${prPct(r.luck_band[1])})</span>` },
        { h: "Verdict", f: (r) => esc(r.verdict) },
      ], tagRows) : ""}
      <p class="explain">A leg that hits is only evidence if it hits more often than luck would: a far-away level in a calm stock rarely hits by chance, a near level often does. Touch legs use the day's high and low; close legs use closing prices; direction legs compare the window's last close with the close before it.</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Scored and cancelled</h2><span class="sub">${done.length}</span></div>${predTable(done, false)}</div>`;

  onSeg(root, "prm", (v) => { store.set("pr-m", v); pagePredictions(root, v); });
  const msg = (t, bad) => { const el = $("#pr-msg"); el.textContent = t; el.className = `small ${bad ? "err" : ""}`; };
  const syncLbl = (row) => { const k = $('[data-f="kind"]', row).value; $('[data-f="lbl"]', row).textContent = k.startsWith("direction") ? "Move (%)" : "Price"; };
  const bindLeg = (row) => { $('[data-f="kind"]', row).addEventListener("change", () => syncLbl(row)); $("[data-rm]", row).addEventListener("click", () => { if ($$(".pr-leg", root).length > 1) row.remove(); }); };
  $$(".pr-leg", root).forEach(bindLeg);
  $("#pr-add").addEventListener("click", () => { const i = Date.now(); $("#pr-legs").insertAdjacentHTML("beforeend", legRow(i)); bindLeg($(`[data-leg="${i}"]`, root)); });
  let t; $("#pr-sym").addEventListener("input", (e) => { clearTimeout(t); t = setTimeout(async () => {
    try { const r = await api(`/api/symbols/${m}?q=${encodeURIComponent(e.target.value)}`); $("#pr-syms").innerHTML = r.slice(0, 15).map((x) => `<option value="${esc(x.symbol)}">${esc((x.name || "").slice(0, 30))}</option>`).join(""); } catch { /* the typed symbol is checked on save */ }
  }, 200); });
  $("#pr-score").addEventListener("click", async () => {
    try { const r = await api("/api/predictions/score", { method: "POST" }); toast(`${r.legs_scored} leg(s) scored`, "good"); pagePredictions(root, m); } catch (e) { msg(e.message, true); }
  });
  $("#pr-save").addEventListener("click", async () => {
    const num = (id) => { const v = $(id).value; return v === "" ? null : +v; };
    const legs = $$(".pr-leg", root).map((row) => {
      const kind = $('[data-f="kind"]', row).value, v = $('[data-f="v"]', row).value;
      return { kind, window_start: $('[data-f="ws"]', row).value, window_end: $('[data-f="we"]', row).value,
        ...(kind.startsWith("direction") ? { pct: v === "" ? null : +v / 100 } : { level: v === "" ? null : +v }) };
    });
    const stated = $("#pr-stated").value;
    const body = { market: m, symbol: $("#pr-sym").value.trim(), legs, thesis: $("#pr-thesis").value, tags: $$("#pr-tags input:checked", root).map((c) => c.value),
      plan: { entry: num("#pr-entry"), target: num("#pr-target"), stop: num("#pr-stop"), exit_by: $("#pr-exit").value || null }, stated_at: stated ? new Date(stated).toISOString() : null };
    if (!body.symbol) { msg("Type the stock first.", true); return; }
    try {
      const r = await api("/api/predictions", { method: "POST", headersJson: true, body: JSON.stringify(body) });
      toast(`Saved ${body.symbol.toUpperCase()} at ${new Date(r.created_at).toLocaleTimeString()} (last close ${fmt.price(r.ref_price, m)})`, "good");
      pagePredictions(root, m);
    } catch (e) { msg(e.message, true); }
  });
  $$("[data-cancel]", root).forEach((b) => b.addEventListener("click", async () => {
    try { await api(`/api/predictions/${b.dataset.cancel}/cancel`, { method: "POST" }); toast("Cancelled", "good"); pagePredictions(root, m); } catch (e) { toast(e.message); }
  }));
}

/* ------------------------------------------------------------------ Recommended stocks */
const POOL_MODEL = { logistic: "Logistic regression", lgbm_shallow: "LightGBM · small trees", lgbm_deep: "LightGBM · deep trees",
  int_logistic: "Integrated · logistic (pool + studies)", int_lgbm: "Integrated · LightGBM (pool + studies)",
  ensemble_int: "Integrated ensemble (challenger)", ensemble_base: "Previous ensemble (before the integrated one took over)",
  marks_rule: "Rule: top Marks", momentum_rule: "Rule: 12-1 momentum", breakout_rule: "Rule: breakout on volume", volatility_rule: "Baseline: the most volatile stocks", ensemble: "Ensemble · vote of the models that beat luck", returns: "2-week return model (expected return)" };
const POOL_SRC = { movers: "Movers", algo: "Algo", event_rule: "Event rule", results: "Strong results", nowcast: "Nowcast", prediction: "My forecast", manual: "Added by me" };
const poolVerdict = (v, text) => !v ? "—" : v.startsWith("above") ? (text && text.includes("not better") ? chip("warning", text) : chip("good", text || "above luck")) : v.startsWith("below") ? chip("critical", "below luck")
  : v.startsWith("inside") ? chip("neutral", "inside the luck band") : chip("warning", v);

/* ------------------------------------------------------------------ Lane registry (focus plan 2026-11-02, section 1) */
/** The one list behind this page's "Top 10", the Trades buy day and Telegram (pool_eval.recommended_top): sector caps applied, held stocks marked. */
const heldChip = (h) => !h ? "" : ` <span title="${h === "slot" ? "An open position in your Trades account" : "In your Existing holdings"}">${chip("info", "already held")}</span>`;
/** "Expected 2-week return": the return model's median with its 10th to 90th percentile range, after costs (minus the benchmark when the model's target is relative). */
function expTitle(ex) {
  if (!ex) return "The return model has not scored this stock yet.";
  const rel = ex.relative ? ` minus ${ex.benchmark}'s return over the same days` : "";
  return `The model's median 2-week return (buy the next open, sell the close of session 10, after costs)${rel}; below it the range between its 10th and 90th percentile. ${ex.trusted ? "Its held-out weeks beat random stocks and the most volatile stocks." : `Not proven yet: ${ex.why || "no verdict"}`}`;
}
function expCell(e, ex) {
  if (!e) return '<span class="muted small">—</span>';
  return `<span title="${esc(expTitle(ex))}"><b class="${e.q50 >= 0 ? "pos" : "neg"}">${fmt.pct(e.q50, 1)}</b></span><div class="small muted">${fmt.pct(e.q10, 0)} to ${fmt.pct(e.q90, 0)}</div>${ex && !ex.trusted ? `<div>${chip("warning", "unproven")}</div>` : ""}`;
}
const expSort = (r) => (r.exp ? r.exp.q50 : null);
/** The market's own forecast, kept apart from the stocks' expected returns. */
function marketForecastLine(mf, ex) {
  if (!mf || !(mf.horizons || []).length) return "";
  const bits = mf.horizons.map((h) => `${esc(h.horizon)}: ${h.edge ? "" : "no edge over the base rate, "}${fmt.pctPlain(h.p_up, 0)} chance of a rise, expected ${fmt.pct(h.expected_move, 1)} (80% range ${fmt.pct(h.lo, 1)} to ${fmt.pct(h.hi, 1)})`);
  return `<p class="small"><b>Market forecast${ex && ex.relative ? ` (${esc(ex.benchmark)}), separate from the stock figures above` : ""}:</b> ${bits.join(" · ")} <span class="muted">as of ${esc(fmt.date(mf.as_of))}</span></p>`;
}
/** The 2-week return model's own report: verdict, rank correlation, calibration by decile, the basket against random stocks, the most volatile stocks and the current ranking. */
function returnModelCard(d) {
  const r = d.run && d.run.returns, ex = d.expected;
  if (!r) return "";
  const pcx = (v) => (v == null ? "—" : fmt.pct(v, 2));
  const head = !r.ok ? `<p class="small">${chip("warning", "not judged yet")} ${esc(r.reason || "")}</p>` : `<p class="small">${r.status === "passed" ? chip("good", "passed") : r.status === "failed" ? chip("neutral", "did not pass") : chip("warning", "too few weeks")} ${esc(r.why || "")}</p>`;
  if (!r.ok) return `<div class="section-gap"></div><div class="card"><div class="card-head"><h2>2-week return model</h2></div>${head}</div>`;
  const ic = r.ic || {}, dec = r.deciles || {}, cov = r.coverage || {};
  const rows = [["The model's top " + r.k, r.model], ["Random liquid stocks", r.random], ["Most volatile stocks", r.volatility], ["Current ranking (ensemble)", r.current]].filter((x) => x[1]).map(([n, v]) => ({ n, ...v }));
  const tbl = table([{ h: `Weekly basket of ${r.k} picked by`, f: (x) => `<b>${esc(x.n)}</b>` }, { h: "Weeks", n: 1, f: (x) => fmt.num(x.weeks) },
    { h: "Mean", n: 1, f: (x) => pcx(x.mean) }, { h: "Median", n: 1, f: (x) => pcx(x.median) }, { h: "Worst 10% of weeks", n: 1, f: (x) => pcx(x.worst10_mean) }, { h: "Weeks up", n: 1, f: (x) => (x.share_pos == null ? "—" : fmt.pctPlain(x.share_pos, 0)) }], rows, "");
  return `<div class="section-gap"></div><div class="card" id="rm-card"><div class="card-head"><h2>2-week return model · expected return and how it did on held-out weeks</h2><span class="sub">${esc(r.kind || "")} · predicts ${esc(r.target)}${ex && ex.relative ? ` (minus ${esc(ex.benchmark)})` : ""} · ranks by ${r.rank_by === "per_risk" ? "return per risk" : "the predicted median"}</span></div>
    ${head}${tbl}
    <p class="small"><b>Rank correlation</b> (stock by stock, each day) ${ic.mean == null ? "—" : ic.mean.toFixed(3)}, positive on ${ic.share_pos == null ? "—" : fmt.pctPlain(ic.share_pos, 0)} of ${fmt.num(ic.days || 0)} days. <b>10–90 range</b> held the outcome ${cov.coverage == null ? "—" : fmt.pctPlain(cov.coverage, 0)} of the time (it should be ${fmt.pctPlain(cov.nominal || 0.8, 0)}). Top tenth minus bottom tenth: ${dec.top_minus_bottom == null ? "—" : fmt.pct(dec.top_minus_bottom, 2)} (decile slope ${dec.slope == null ? "—" : dec.slope.toFixed(2)}, 1.00 = predictions are honest).</p>
    ${dec.rows && dec.rows.length ? '<div id="rm-dec"></div>' : ""}
    <p class="explain">Bars: what stocks in each tenth of the model's predicted median actually returned (after costs). Line: what the model predicted. Bars on the line mean the number can be trusted. A pass needs the weekly top-${r.k} basket to beat random stocks <b>and</b> the most volatile stocks on both the mean and the median, with ${fmt.pctPlain(0.8, 0)} of resamples agreeing. Each month's numbers come from a model trained only on days whose 10 sessions had already ended. Nothing here reorders Recommended until you approve it (<span class="mono">jineeei observe --approve returns</span>) and it passes in several weekly runs.</p></div>`;
}
function drawReturnModel(d) {
  const r = d.run && d.run.returns, host = document.getElementById("rm-dec");
  if (r && host && r.deciles && r.deciles.rows.length) barChart(host, { labels: r.deciles.rows.map((x) => String(x.decile)), values: r.deciles.rows.map((x) => x.realized), line: r.deciles.rows.map((x) => x.predicted), lineName: "Predicted", barName: "Realised", time: false, yFmt: (v) => fmt.pctPlain(v, 1), tipFmt: (v) => fmt.pctPlain(v, 2), height: 190 });
}
function recommendedCard(d, m) {
  const rows = d.recommended || [], dv = d.diversify || {};
  if (!rows.length) return "";
  const moved = d.sector_skipped || [];
  const dw = d.driver_warning ? `<div class="banner warning slim"><div class="ico">!</div><div class="grow"><b>Ranking dominated by volatility.</b> ${esc(d.driver_warning.text)} (${d.driver_warning.stocks.map((x) => `${esc(x.symbol)}: ${esc(x.driver)}`).join(", ")}). Volatile stocks are easy for a model to find; read “How each model did” for whether it beats plain picks of the most volatile stocks.</div></div><div class="section-gap"></div>` : "";
  const cap = dv.enabled ? `At most ${dv.top5_per_sector} stocks of one sector in the top 5 and ${dv.top10_per_sector} in the top 10 (<span class="mono">config/recommended.toml [diversify]</span>); a stock skipped for that moves down and says <b>sector cap</b>. ` : "";
  return `<div class="section-gap"></div><div class="card" id="rec-top"><div class="card-head"><h2>Recommended top ${rows.length}</h2><span class="sub">the list Trades and Telegram use${d.recommended_order === "returns" ? " · pool stocks ordered by the 2-week return model (approved)" : d.recommended_order === "meta" ? " · pool stocks ordered by the meta model (approved)" : d.recommended_order === "calibrated" ? " · pool stocks ordered by the recalibrated chance (approved)" : ""}</span></div>
    ${dw}${table([
      { h: "#", n: 1, f: (r) => String(r.rank), s: (r) => r.rank },
      { h: "Stock", f: (r) => `${stockLink(m, r.symbol)}${heldChip(r.held)}${r.skip_reason ? ` <span title="Moved down from #${r.orig_rank} to keep the sector within its cap">${chip("warning", `${r.skip_reason} · was #${r.orig_rank}`)}</span>` : ""}${r.name ? `<div class="small muted">${esc(r.name.slice(0, 32))}</div>` : ""}`, s: (r) => r.symbol },
      { h: "Sector", f: (r) => r.sector ? `<span class="small">${esc(r.sector)}</span>` : '<span class="muted small">—</span>', s: (r) => r.sector || "" },
      { h: "Lane", f: (r) => laneCell(r.lanes), s: laneSort },
      { h: "Stage", f: (r) => stageCell(r.timing), s: stageSort },
      { h: "Entry", f: (r) => hintCell(r.timing) },
      { h: "Models agree", n: 1, f: (r) => (r.agree == null ? "—" : `${r.agree} of ${r.voters}`) },
      { h: "Expected 2-week return", n: 1, f: (r) => expCell(r.exp, d.expected), s: expSort },
      { h: "Chance of +10%", n: 1, f: (r) => (r.chance ? `<span title="${r.chance.calibrated ? `Recalibrated (approved). The models' own number was ${fmt.pctPlain(r.chance.raw, 0)}. Display only: it does not change the order.` : "The models' mean chance of +10% before −5%"}">${fmt.pctPlain(r.chance.shown, 0)}${r.chance.calibrated ? "*" : ""}</span>` : "—"), s: (r) => (r.chance ? r.chance.shown : null) },
    ], rows, "Nothing ranked yet.")}
    ${marketForecastLine(d.market_forecast, d.expected)}
    <p class="explain">${cap}A stock you already hold (an open Trades position or an Existing holding) stays on the list with a chip and is not offered as a buy.${(d.stage_excluded || []).length ? ` Left out for their stage (<span class="mono">config/recommended.toml [exclude]</span>; they stay in the pool below): ${d.stage_excluded.map((x) => `${esc(x.symbol)} (${esc(x.label)}, was #${x.orig_rank})`).join(", ")}.` : ""}${moved.length ? ` Skipped for a sector and not on the list: ${moved.map((x) => `${esc(x.symbol)} (was #${x.orig_rank})`).join(", ")}.` : ""}</p></div>`;
}
const LANE_KIND = { trusted: "good", lead: "info", experimental: "neutral", failed: "critical" };
const LANE_NAME = { trusted: "Trusted", lead: "Lead", experimental: "Experimental", failed: "Failed" };
const LANE_RANK = { trusted: 3, lead: 2, experimental: 1, failed: 0 };
/** Status chip of a row: the best status of the lanes that put it there; hover lists each lane (no text under the chip). */
function laneCell(l) {
  if (!l) return '<span class="muted small">—</span>';
  const names = (l.items || []).map((i) => `${i.label}: ${LANE_NAME[i.status] || i.status}`).join("\n");
  return `<span title="${esc(names)}">${chip(LANE_KIND[l.status] || "neutral", LANE_NAME[l.status] || l.status)}</span>`;
}
const laneSort = (p) => (p.lanes ? LANE_RANK[p.lanes.status] ?? -1 : -1);
function laneEvidence(ln) {
  const e = ln.evidence || {}, bits = [];
  if (e.check_avg_trade != null) bits.push(`check ${fmt.pct(e.check_avg_trade, 2)}${e.trades ? ` · ${fmt.num(e.trades)} trades` : ""}`);
  if (e.luck_band) bits.push(`luck band ${fmt.pct(e.luck_band[0], 2)} to ${fmt.pct(e.luck_band[1], 2)}`);
  const note = e.note ? `<div class="small muted">${esc(e.study ? e.study + ": " : "")}${esc(e.note)}</div>` : e.study ? `<div class="small muted">${esc(e.study)}</div>` : "";
  return (bits.length ? `<div class="small">${esc(bits.join(" · "))}</div>` : "") + note || '<span class="muted small">none yet</span>';
}
function laneRecord(r) {
  const pa = r.paper, ca = r.control, tr = r.trades;
  if (!pa.n && !tr.n) return '<span class="muted small">no closed trades yet</span>';
  const line = (name, x) => x.n ? `<div class="small">${name} ${x.n} · ${fmt.pct(x.avg, 2)}${x.win != null ? ` · win ${fmt.pctPlain(x.win)}` : ""}</div>` : "";
  return line("paper", pa) + line("control", ca) + line("trades", tr)
    + (r.diff != null ? `<div class="small ${r.diff >= 0 ? "pos" : "neg"}">vs control ${fmt.pct(r.diff, 2)}</div>` : "");
}
function lanesPanel(d, m) {
  const v = d.lane_registry;
  if (!v) return "";
  const shown = v.lanes.filter((l) => l.status !== "experimental" || l.record.closed || l.changed);
  const rest = v.lanes.filter((l) => !shown.includes(l));
  const cols = [
    { h: "Lane", f: (l) => `<b>${esc(l.label)}</b><div class="small muted mono">${esc(l.id)}${l.registered ? "" : " · not in lanes.toml"}</div>`, s: (l) => l.label },
    { h: "Status", f: (l) => chip(LANE_KIND[l.status], LANE_NAME[l.status]) + (l.changed ? `<div class="small muted" title="${esc(l.changed.reason)}">${esc(l.changed.actor)} · ${esc(fmt.date(l.changed.at.slice(0, 10)))}</div>` : l.approved_by_owner ? '<div class="small muted">seed, approved</div>' : ""), s: (l) => LANE_RANK[l.status] },
    { h: "Evidence", f: laneEvidence },
    { h: "Live record", f: (l) => laneRecord(l.record) },
    { h: "Next review", n: 1, f: (l) => l.record.closed ? `${l.record.progress} / ${l.record.review_every} closed${l.record.reviews_done ? `<div class="small muted">${l.record.reviews_done} review${l.record.reviews_done > 1 ? "s" : ""} due so far</div>` : ""}` : `0 / ${l.record.review_every}`, s: (l) => l.record.closed },
    { h: "", f: (l) => `<button class="btn sm" data-lane-pick="${esc(l.id)}">Change</button>` },
  ];
  const log = (v.log || []).slice(0, 8).map((r) => `<div class="small"><span class="muted">${esc(fmt.date(r.at.slice(0, 10)))}</span> <span class="mono">${esc(r.lane)}</span> ${esc(r.old_status)} → <b>${esc(r.new_status)}</b> by ${esc(r.actor)}: ${esc(r.reason)}</div>`).join("");
  const props = (v.proposals || []).map((r) => `<div class="tr-act" data-rev="${r.id}"><div>${chip("warning", "Review proposal")} <b class="mono">${esc(r.lane)}</b>
      ${chip(LANE_KIND[r.current_status], LANE_NAME[r.current_status])} → ${chip(LANE_KIND[r.proposed_status], LANE_NAME[r.proposed_status])}
      <div class="small">${esc(r.summary)}</div><div class="small muted">Proposal only: nothing changes until you approve. Review #${r.id}, milestone ${r.milestone}.</div></div>
      <div class="tr-act-btns"><input type="text" data-rev-note="${r.id}" maxlength="500" placeholder="note (needed to dismiss)" style="width:220px" aria-label="Note">
      <button class="btn sm primary" data-rev-go="approve" data-rev-id="${r.id}">Approve</button><button class="btn sm" data-rev-go="dismiss" data-rev-id="${r.id}">Dismiss</button></div></div>`).join("");
  return `<div class="section-gap"></div>
    <div class="card" id="lanes-card"><div class="card-head"><h2>Lanes · what is trusted</h2><span class="sub">Trades buy days take: ${esc(v.allowed.map((a) => LANE_NAME[a]).join(", "))} · Recommended still shows the rest, as research</span></div>
      ${props ? `<div class="banner warning slim"><div class="ico">!</div><div class="grow"><b>${v.proposals.length} live-review proposal${v.proposals.length === 1 ? "" : "s"} waiting for you</b></div></div>${props}` : ""}
      ${table(cols, shown, "Every lane is still experimental.", { key: "lanes-main", sort: [1, "desc"] })}
      ${rest.length ? `<details class="help"><summary>${rest.length} experimental lanes with no closed trades yet</summary>${table(cols, rest, "", { key: "lanes-rest" })}</details>` : ""}
      <div class="controls" id="lane-form">
        <div class="field">Lane<select id="lane-id">${v.lanes.map((l) => `<option value="${esc(l.id)}">${esc(l.id)}</option>`).join("")}</select></div>
        <div class="field">Status<select id="lane-status">${v.statuses.map((x) => `<option value="${x}">${LANE_NAME[x]}</option>`).join("")}</select></div>
        <div class="field">Why<input type="text" id="lane-why" maxlength="500" style="width:340px" placeholder="required: logged with who and when"></div>
        <button class="btn primary" id="lane-set">Set status</button><span class="small" id="lane-msg"></span></div>
      ${log ? `<details class="help"><summary>Change log</summary>${log}</details>` : ""}
      <p class="explain"><b>Trusted</b>: above the luck band on held-out data after costs, and you approved it. <b>Lead</b>: above the band, but many variants were tried or it isn't confirmed. <b>Experimental</b>: untested, or inside the band. <b>Failed</b>: below the band, or dropped by the live review. A stock's chip is the best status of the lanes that put it in the list. Only you change a status: a study or the live review (after every ${v.lanes[0] ? v.lanes[0].record.review_every : 30} closed trades) can only propose. Starting statuses and evidence are in <span class="mono">config/lanes.toml</span>; <span class="mono">jineeei lanes</span> prints this table.</p></div>`;
}
function onLanesPanel(root, m, redraw) {
  $$("[data-rev-go]", root).forEach((b) => b.addEventListener("click", async () => {
    const id = b.dataset.revId, note = ($(`[data-rev-note="${id}"]`, root).value || "").trim();
    if (b.dataset.revGo === "dismiss" && !note) { toast("Say why you dismiss it: the note is kept with the review.", "warning"); return; }
    b.disabled = true;
    try {
      await api(`/api/lanes/${m}/review/${id}`, { method: "POST", headersJson: true, body: JSON.stringify({ decision: b.dataset.revGo, note }) });
      toast(b.dataset.revGo === "approve" ? "Status changed and logged" : "Proposal dismissed", "good");
      redraw();
    } catch (e) { b.disabled = false; toast(e.message); }
  }));
  $$("[data-lane-pick]", root).forEach((b) => b.addEventListener("click", () => {
    const sel = $("#lane-id", root); if (!sel) return;
    sel.value = b.dataset.lanePick;
    $("#lane-why", root).focus();
    $("#lane-form", root).closest("details.fold")?.setAttribute("open", "");
    $("#lane-form", root).scrollIntoView({ block: "center", behavior: "smooth" });
  }));
  const go = $("#lane-set", root);
  if (!go) return;
  go.addEventListener("click", async () => {
    const msg = $("#lane-msg", root), why = $("#lane-why", root).value.trim();
    if (!why) { msg.textContent = "Say why: every change is logged."; msg.className = "small err"; return; }
    go.disabled = true;
    try {
      await api(`/api/lanes/${m}/status`, { method: "POST", headersJson: true, body: JSON.stringify({ lane: $("#lane-id", root).value, status: $("#lane-status", root).value, reason: why }) });
      toast("Lane status saved and logged", "good");
      redraw();
    } catch (e) { go.disabled = false; msg.textContent = e.message; msg.className = "small err"; }
  });
}

/* ------------------------------------------------------------------ Evaluator (marks + checklist card) */
const EV_KIND = { red: "critical", amber: "warning", green: "good" };
const EV_STATUS = { red: ["critical", "Red"], amber: ["warning", "Caution"], unknown: ["neutral", "No data"], info: ["neutral", "Note"], green: ["good", "OK"], support: ["good", "Support"] };
const EV_ORDER = ["support", "red", "amber", "unknown", "info", "green"];
/* Stage chip and entry hint (hub plan, phase A): how late is this stock? Read from prices up to the pick day. */
const STAGE_KIND = { early: "good", base: "neutral", running: "warning", late: "critical", rebound: "warning", falling: "critical" };
const STAGE_ORDER = ["early", "base", "running", "rebound", "late", "falling"];
function stageCell(t) {
  if (!t) return '<span class="muted small">—</span>';
  return `${chip(STAGE_KIND[t.stage] || "neutral", t.label)}<div class="small muted" title="${esc((t.why || []).join("; "))}">5d ${fmt.pct(t.ret5, 0)} · 10d ${fmt.pct(t.ret10, 0)}</div>`;
}
const hintCell = (t) => t ? `<span class="small${["skip", "knife"].includes(t.hint.action) ? " warn-text" : ""}">${esc(t.hint.text)}</span>` : '<span class="muted small">—</span>';
const stageSort = (p) => (p.timing ? STAGE_ORDER.indexOf(p.timing.stage) : -1);
/** The two list filters shared by Recommended and the Trades buy day: remembered, applied on the page. */
const recFilters = () => ({ late: store.get("rec-hide-late", "0") === "1", falling: store.get("rec-hide-falling", "0") === "1", red: store.get("rec-hide-red", "0") === "1" });
const recKeep = (f, timing, evaluation) => !(f.late && timing && timing.stage === "late") && !(f.falling && timing && timing.stage === "falling") && !(f.red && evaluation && (evaluation.verdict === "red"));
function recFilterControls(f) {
  return `<label class="field inline"><input type="checkbox" data-recf="late"${f.late ? " checked" : ""}> Hide Late</label>
    <label class="field inline"><input type="checkbox" data-recf="falling"${f.falling ? " checked" : ""}> Hide Falling</label>
    <label class="field inline"><input type="checkbox" data-recf="red"${f.red ? " checked" : ""}> Hide red</label>`;
}
function onRecFilters(root, redraw) {
  $$("[data-recf]", root).forEach((b) => b.addEventListener("change", () => { store.set(`rec-hide-${b.dataset.recf}`, b.checked ? "1" : "0"); redraw(); }));
}
const EV_GROUP = { A: "Event risk", B: "Results reaction and quality", C: "News and incidents", D: "Supply overhang", E: "Trend and valuation", F: "Tradability", G: "Where the pick came from", H: "Supports" };
function evalCell(e, sym, asOf) {
  if (!e) return '<span class="muted small">not evaluated</span>';
  const parts = [e.n_red ? `${e.n_red} red` : "", e.n_amber ? `${e.n_amber} caution${e.n_amber > 1 ? "s" : ""}` : "", `${e.n_support} support${e.n_support === 1 ? "" : "s"}`, e.n_unknown ? `${e.n_unknown} unknown` : ""].filter(Boolean).join(" · ");
  const was = e.first_verdict && e.first_verdict !== e.verdict ? `<div class="small">was ${chip(EV_KIND[e.first_verdict] || "neutral", e.first_verdict)}</div>` : "";
  const old = asOf && e.as_of !== asOf ? `<div class="small muted">from ${esc(fmt.date(e.as_of))} close</div>` : "";
  return `<button class="ev-mark" data-eval="${esc(sym)}" title="${esc(parts)} · open the checklist">${chip(EV_KIND[e.verdict] || "neutral", String(Math.round(e.mark)))}</button>${was}${old}`;
}
const evalSort = (p) => p.evaluation ? p.evaluation.mark : -1;
function evalRow(c) {
  const [kind, label] = EV_STATUS[c.status] || ["neutral", c.status];
  const links = (c.links || []).map((l) => `<a href="${esc(l.url)}" target="_blank" rel="noopener">${esc(l.label || "source")}</a>`).join(" · ");
  return `<div class="ev-row"><div class="ev-st">${chip(kind, label)}</div><div class="grow"><b class="small">${esc(c.id)} · ${esc(c.name)}</b><div class="small">${esc(c.evidence)}${links ? ` <span class="muted">${links}</span>` : ""}</div></div></div>`;
}
function renderEvalCard(box, m, d) {
  const by = {};
  d.checks.forEach((c) => { (by[c.status] = by[c.status] || []).push(c); });
  const show = ["support", "red", "amber", "unknown", "info"].flatMap((k) => by[k] || []);
  const ok = by.green || [];
  const hist = (d.history || []).slice(0, 8).map((h) => `${esc(fmt.date(h.as_of))} ${chip(EV_KIND[h.verdict] || "neutral", String(Math.round(h.mark)))}`).join(" ");
  box.innerHTML = `<div class="card ev-card"><div class="card-head"><h2>Evaluator · ${stockLink(m, d.symbol)}</h2>
      <span class="sub">${esc(d.text)} · ${esc(fmt.date(d.as_of))} close · ${d.hold}-session hold · checklist v${d.version}</span></div>
    <div class="ev-top"><div class="ev-big ${EV_KIND[d.verdict]}">${Math.round(d.mark)}<span class="small muted"> / 100</span></div>
      <div class="grow">${chip(EV_KIND[d.verdict], d.verdict === "red" ? "Red: avoid unless you know why" : d.verdict === "amber" ? "Amber: read the cautions first" : d.n_unknown >= 3 ? `Green so far, but ${d.n_unknown} checks had no data` : "Green: no warnings")}
        <div class="small muted">The mark starts at 70, adds 6 for each support, takes off 12 for each caution and 30 for each red; a red caps it at 39 and a caution at 79. Missing data costs 2 each. It warns; it never removes a stock.</div>
        ${hist ? `<div class="small" style="margin-top:6px">Earlier: ${hist}</div>` : ""}</div>
      <button class="btn" id="ev-redo" data-sym="${esc(d.symbol)}">Evaluate again now</button></div>
    ${show.map(evalRow).join("") || '<div class="muted small">Nothing to report.</div>'}
    ${ok.length ? `<details class="help"><summary>${ok.length} check${ok.length > 1 ? "s" : ""} passed</summary>${ok.map(evalRow).join("")}</details>` : ""}
    <p class="explain">Grey “No data” lines are checks that could not be made because the data isn't stored; they are never counted as passed. Source: stored prices, results filings, announcements and shareholding. Thresholds are in <span class="mono">config/evaluator.toml</span>.</p></div>`;
}
/** The checklist of a stock in a popup over the page, so a mark can be read where it is without scrolling away. */
function evalDialog() {
  let dlg = $("#ev-dialog");
  if (!dlg) {
    dlg = document.createElement("dialog");
    dlg.id = "ev-dialog"; dlg.className = "ev-dialog";
    dlg.innerHTML = '<button type="button" class="btn sm ev-x" data-close aria-label="Close">Close ✕</button><div id="ev-body"></div>';
    document.body.appendChild(dlg);
    dlg.addEventListener("click", (e) => { if (e.target === dlg || e.target.closest("[data-close], a[href^='#']")) dlg.close(); });
  }
  return dlg;
}
async function openEvalCard(m, sym, rerun = false, hold = "20") {
  const dlg = evalDialog(), body = $("#ev-body", dlg);
  body.innerHTML = '<div class="card loading">Loading the checklist…</div>';
  if (!dlg.open) dlg.showModal();
  let d;
  try {
    d = rerun ? await api(`/api/evaluate/${m}/${encodeURIComponent(sym)}?hold=${hold}`, { method: "POST" }) : await api(`/api/evaluate/${m}/${encodeURIComponent(sym)}`);
  } catch (e) {
    if (e.code === "not_found" && !rerun) return openEvalCard(m, sym, true, hold);
    dlg.close(); toast(`${e.message}${e.hint ? " " + e.hint : ""}`); return;
  }
  renderEvalCard(body, m, d);
  $("#ev-redo", body).addEventListener("click", () => openEvalCard(m, sym, true, hold));
}
// marks on the Trades page (slots, holdings): the tile is a link, so a click on the mark opens the popup instead
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-evm]");
  if (!b) return;
  e.preventDefault(); e.stopPropagation();
  openEvalCard(b.dataset.evm, b.dataset.sym, false, "20");
}, true);

/** Exit plan of a position: where it stands against each exit rule, as a chip (like the evaluator mark) and a popup. */
const EXIT_KIND = { ok: "good", near: "warning", hit: "critical", na: "neutral" };
const EXIT_LABEL = { ok: "OK", near: "Close", hit: "Triggered", na: "Not yet", info: "Info" };
/* One decision per stock row (research/resolver.py): a chip, one line, a short why. The popup has everything else. */
const ACT_KIND = { red: "critical", green: "good", grey: "neutral", amber: "warning" };
function decisionCell(c) {
  const d = c.decision;
  if (!d) return '<span class="muted small">—</span>';
  const label = chip(ACT_KIND[d.tone] || "neutral", d.label);
  const head = c.kind ? `<button type="button" class="ev-mark" data-decide="${c.kind}:${c.id}" title="Click for every rule, the price ladder, the other engine's view and the history">${label}</button>` : label;
  return `<div class="dec">${head}<div class="dec-line">${esc(d.line)}</div><div class="small muted dec-why">${esc(d.why)}</div></div>`;
}
const DEC_ORDER = { SELL: 6, SELL_IF: 5, REVIEW: 4.5, ADD: 4, BUY: 4, WAIT: 2, HOLD: 1 };
function openDecision(c, m) {
  const dlg = evalDialog(), body = $("#ev-body", dlg), d = c.decision;
  const rule = (x) => `<div class="ev-row"><div class="ev-st">${chip(EXIT_KIND[x.status] || "neutral", EXIT_LABEL[x.status] || x.status)}</div><div class="grow"><b class="small">${esc(x.name)}${x.deciding ? " · decides" : ""}</b><div class="small">${esc(x.evidence)}</div>${x.distance != null ? `<div class="small muted">${x.distance >= 0 ? "level is" : "level is"} ${fmt.pct(x.distance, 1)} from the last close</div>` : ""}</div></div>`;
  const eng = d.engine === "thesis" ? "thesis mode" : (d.engine || "");
  const other = d.other ? `<h3 class="small" style="margin:14px 0 4px">What the other engine says (${esc(d.other.label)}) · information only</h3><div class="ev-row"><div class="ev-st">${chip(EXIT_KIND[d.other.status] || "neutral", EXIT_LABEL[d.other.status] || "OK")}</div><div class="grow small">${esc(d.other.text)}</div></div>` : "";
  const sg = c.suggest ? `<h3 class="small" style="margin:14px 0 4px">On a research list</h3><div class="small">${(c.suggest.why || []).map(esc).join(" · ")}${c.suggest.stage_line ? `<div class="muted">${esc(c.suggest.stage_line)}</div>` : ""}</div>` : "";
  const hist = (d.history || []).map((a) => `<tr><td>${trDay(a.advice_date)}</td><td>${esc(a.name || trRule(a.rule))}</td><td>${esc(a.headline || a.action)}</td><td>${esc(a.state)}</td></tr>`).join("");
  const lad = c.ladder ? trLadder({ ...c.ladder, entry: c.ladder.entry ?? c.entry }, c.close, m) : "";
  const btns = d.advice_id && c.kind
    ? `<div class="tr-act-btns" style="margin-top:12px"><button class="btn sm primary" data-dsell="${d.advice_id}">Record the sale</button>
       <button class="btn sm" data-ddis="${d.advice_id}">I disagree</button>
       <select data-dwhy aria-label="Why ignore">${(window.__trIgnore || []).map((r) => `<option>${esc(r)}</option>`).join("")}</select><button class="btn sm" data-dign="${d.advice_id}">Ignore</button></div>`
    : "";
  body.innerHTML = `<div class="card ev-card"><div class="card-head"><h2>${esc(c.symbol)} · ${esc(d.label)}</h2><span class="sub">${esc(c.kind === "holding" ? "holding" : "open trade")} · decided by ${esc(eng)}${c.day != null ? ` · session ${c.day}` : ""}</span></div>
    <div class="ev-top"><div class="grow">${chip(ACT_KIND[d.tone] || "neutral", d.label)} <b>${esc(d.line)}</b><div class="small">${esc(d.why)}</div>
      <div class="small muted">One decision from one engine. The advice is raised each night after the close from its rules (config/exits.toml, config/resolver.toml for the order). Research, not advice.</div></div></div>
    ${btns}${lad ? `<div style="margin:14px 0">${lad}</div>` : ""}
    <h3 class="small" style="margin:14px 0 4px">Every rule of ${esc(eng)}</h3>${(d.rules || []).map(rule).join("") || '<div class="small muted">No rule list for this position.</div>'}
    ${other}${sg}
    <h3 class="small" style="margin:14px 0 4px">Advice history</h3>${hist ? `<div class="tbl-wrap"><table><thead><tr><th>Date</th><th>Rule</th><th>Advice</th><th>State</th></tr></thead><tbody>${hist}</tbody></table></div>` : '<div class="small muted">No advice yet.</div>'}</div>`;
  if (!dlg.open) dlg.showModal();
  const after = () => { dlg.close(); if (window.__trReload) window.__trReload(); };
  $("[data-dsell]", body)?.addEventListener("click", async () => {
    if (c.kind === "holding") { dlg.close(); toast("Selling an existing holding: reduce its quantity on the holding's page (Edit) after you sell at the broker."); location.hash = `#/trades/${m}/pos/holding/${c.id}`; return; }
    dlg.close();
    const r = await trFillDialog(m, { symbol: c.symbol, side: "sell", qty: d.qty, price: c.close, advice_id: d.advice_id, intro: `${esc(d.line)}` }, [c.symbol]);
    if (r) (window.__trAfter ? window.__trAfter(r) : window.__trReload?.());
  });
  const ign = async (reason) => {
    try { const r = await trPost(m, `/advice/${d.advice_id}`, { state: "ignored", reason }); dlg.close(); if (window.__trAfter) window.__trAfter(r); else { toast("Marked as ignored. The record keeps what happened next.", "good"); after(); } }
    catch (e) { toast(e.message); }
  };
  $("[data-ddis]", body)?.addEventListener("click", () => ign((window.__trIgnore || [])[0] || "I disagree with the rule"));
  $("[data-dign]", body)?.addEventListener("click", () => ign($("[data-dwhy]", body).value));
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-decide]");
  if (!b) return;
  e.preventDefault(); e.stopPropagation();
  const [kind, id] = b.dataset.decide.split(":"), list = window.__trCards || [];
  const c = list.find((x) => x.kind === kind && String(x.id) === id);
  if (c) openDecision(c, window.__trMarket || "IN");
}, true);

/** Every section of the Recommended page except the control bar starts folded (the choice is remembered per section), so it opens on the controls
 *  and a list of titles. Nodes are moved, not rebuilt, so every handler and chart keeps working. */
function recFoldSections(root) {
  [...root.children].filter((c) => c.classList && c.classList.contains("card")).slice(1).forEach((card) => {
    const head = card.querySelector(":scope > .card-head"), h2 = head && head.querySelector("h2");
    if (!h2) return;
    const key = "rec:" + (card.id || card.dataset.lane || h2.textContent).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40);
    const det = document.createElement("details");
    det.className = "card fold"; det.dataset.fold = key;
    if (card.id) det.id = card.id;
    if (card.dataset.lane) det.dataset.lane = card.dataset.lane;
    if (store.get(`fold:${key}`, "") === "1") det.open = true;
    const sum = document.createElement("summary"), sub = head.querySelector(":scope > .sub");
    sum.appendChild(h2);
    if (sub && !sub.querySelector("button, input, select, textarea, a")) { sub.classList.add("small", "muted"); sum.appendChild(sub); }
    if (!head.children.length && !head.textContent.trim()) head.remove();
    const body = document.createElement("div"); body.className = "fold-body";
    while (card.firstChild) body.appendChild(card.firstChild);
    det.append(sum, body);
    det.addEventListener("toggle", () => { store.set(`fold:${key}`, det.open ? "1" : ""); if (det.open) window.dispatchEvent(new Event("resize")); });
    card.replaceWith(det);
  });
}

