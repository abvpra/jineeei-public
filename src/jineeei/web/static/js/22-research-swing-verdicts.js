async function pageSwing(root) {
  const m = store.get("sw-m", "US");
  const pc = (v, d = 1) => (v == null ? "—" : fmt.pct(v, d));
  root.innerHTML = `<div class="card"><div class="card-head"><h2>Swing desk · sell after a rise, buy back after a dip</h2></div>
    <details class="help"><summary>What this is and how to read it</summary><p class="explain">For stocks you trust, such as the MongoDB way: <b>sell</b> when the stock closes up a set % on the day (or that % above your last buy), <b>buy back</b> when it closes a set % below your sell. The desk tells you each evening when a stock is in a sell or buy zone, with the price level, and warns about results coming and about what the Evaluator dislikes before a re-buy. Zones are saved before the outcome, and the record below shows what followed.
    <b>Study</b> replays the rule on the stock's whole history <b>against simply holding it</b> (a rising stock often beats constant selling): the first 60% of the days picks the % levels, the last 40% is the honest test, and the <b>luck band</b> is what the same daily moves give in a shuffled order, with no mean reversion. Costs: India 0.35%, US 0.10% a round trip. Research, not advice.
    Set <b>state</b> to what you actually did (holding with your last buy price, or out with your last sell price). Nightly Telegram message when a stock is in a zone.</p></details>
    <div class="controls">
      <div class="field">Market${seg("swm", [["US", "US"], ["IN", "India"]], m)}</div>
      <div class="field">Stock<input id="sw-sym" list="sw-syms" placeholder="symbol" autocomplete="off" style="width:130px"><datalist id="sw-syms"></datalist></div>
      <div class="field">Sell after +<input id="sw-up" type="number" step="0.5" min="0.5" max="100" value="7" style="width:70px">%</div>
      <div class="field">Re-buy after −<input id="sw-dn" type="number" step="0.5" min="0.5" max="99" value="5" style="width:70px">%</div>
      <div class="field">Sell on${seg("swmode", [["day", "a +% day"], ["run", "+% from my buy"]], "day")}</div>
      <button class="btn primary" id="sw-add">Add</button><span class="small err" id="sw-msg"></span>
    </div></div><div class="section-gap"></div><div id="sw-range"></div><div class="section-gap"></div><div id="sw-out"><div class="loading">Loading…</div></div>`;
  onSeg(root, "swm", (v) => { store.set("sw-m", v); pageSwing(root); });
  let mode = "day";
  onSeg(root, "swmode", (v) => { mode = v; });
  let t; $("#sw-sym").addEventListener("input", (e) => { clearTimeout(t); t = setTimeout(async () => {
    try { const r = await api(`/api/symbols/${m}?q=${encodeURIComponent(e.target.value)}`); $("#sw-syms").innerHTML = r.slice(0, 15).map((x) => `<option value="${esc(x.symbol)}">${esc((x.name || "").slice(0, 30))}</option>`).join(""); } catch { /* checked on add */ }
  }, 200); });
  const post = (path, body) => api(path, { method: "POST", headersJson: true, body: body ? JSON.stringify(body) : undefined });
  $("#sw-add").addEventListener("click", async () => {
    const sym = $("#sw-sym").value.trim(); if (!sym) return;
    try { await post("/api/swing/watch", { market: m, symbol: sym, sell_up: +$("#sw-up").value / 100, rebuy_down: +$("#sw-dn").value / 100, mode }); toast(`${sym.toUpperCase()} added`, "good"); pageSwing(root); }
    catch (e) { $("#sw-msg").textContent = e.message; }
  });
  const out = $("#sw-out", root);
  let d, rec;
  try { [d, rec] = await Promise.all([api("/api/swing", { nocache: true }), api("/api/swing/record", { nocache: true })]); } catch (e) { showError(out, e, { retry: () => pageSwing(root) }); return; }
  const watchTable = d.watch.length ? table([
    { h: "Stock", f: (w) => `<b>${esc(w.symbol)}</b> <span class="muted small">${esc(w.market)}</span>` },
    { h: "Rule", f: (w) => w.mode === "range" ? `<span class="small">range ${rfPx(w.range_floor, w.market)}–${rfPx(w.range_ceiling, w.market)}<br>buy ≤ ${rfPx(w.rebuy_level, w.market)} · sell ≥ ${rfPx(w.sell_level, w.market)}<br>stop ≤ ${rfPx(w.stop_level, w.market)}</span>` : `<span class="small">sell ${w.mode === "day" ? "a +" : "+"}${fmt.pctPlain(w.sell_up, 1)}${w.mode === "day" ? " day" : " from buy"}<br>re-buy −${fmt.pctPlain(w.rebuy_down, 1)}</span>` },
    { h: "You", f: (w) => `<select data-state="${w.id}"><option value="holding" ${w.state === "holding" ? "selected" : ""}>holding</option><option value="out" ${w.state === "out" ? "selected" : ""}>out</option></select>
        <input data-ref="${w.id}" type="number" step="any" value="${w.ref_price ?? ""}" style="width:90px" title="${w.state === "holding" ? "your last buy price" : "your last sell price"}"> <button class="btn" data-save="${w.id}">Save</button>` },
    { h: "Price", n: 1, f: (w) => (w.signal ? fmt.price(w.signal.price, w.market) : "—") },
    { h: "Decision", f: (w) => `<div style="min-width:240px">${decisionCell(w)}</div>` },
    { h: "", f: (w) => `${w.mode === "range" ? "" : `<button class="btn" data-study="${w.market}:${esc(w.symbol)}:${w.sell_up}:${w.rebuy_down}:${w.mode}">Study</button> `}<button class="btn" data-rm="${w.market}:${esc(w.symbol)}" title="remove">✕</button>` },
  ], d.watch) : '<div class="muted">Nothing on the watchlist yet. Add a stock above.</div>';
  const recTable = rec.rows.length ? table([
    { h: "Date", f: (r) => fmt.date(r.as_of) },
    { h: "Stock", f: (r) => `<b>${esc(r.symbol)}</b>` },
    { h: "Signal", f: (r) => esc(r.signal) },
    { h: "At", n: 1, f: (r) => fmt.price(r.price, r.market) },
    { h: "+1", n: 1, f: (r) => pc(r.d1) }, { h: "+3", n: 1, f: (r) => pc(r.d3) }, { h: "+5 sessions", n: 1, f: (r) => pc(r.d5) },
    { h: "Warnings", f: (r) => `<span class="small">${esc((r.warnings || []).join("; "))}</span>` },
  ], rec.rows) : '<div class="muted">No sell or buy zones saved yet. After a zone, a sell should be followed by a fall and a buy by a rise.</div>';
  out.innerHTML = `<div class="card"><div class="card-head"><h2>Watchlist</h2></div>${watchTable}</div><div class="section-gap"></div><div id="sw-study"></div>
    <div class="card"><div class="card-head"><h2>Record · zones and what followed</h2></div>${recTable}</div>`;
  rangeFinder($("#sw-range", root), m, new Set(d.watch.filter((w) => w.market === m).map((w) => w.symbol)), () => pageSwing(root));
  $$("[data-save]", out).forEach((b) => b.addEventListener("click", async () => {
    const w = d.watch.find((x) => String(x.id) === b.dataset.save);
    const ref = $(`[data-ref="${w.id}"]`, out).value;
    try { await post("/api/swing/watch", { market: w.market, symbol: w.symbol, state: $(`[data-state="${w.id}"]`, out).value, ref_price: ref ? +ref : undefined }); toast("Saved", "good"); pageSwing(root); } catch (e) { toast(e.message); }
  }));
  $$("[data-rm]", out).forEach((b) => b.addEventListener("click", async () => {
    const [mk, sym] = b.dataset.rm.split(":");
    try { await post(`/api/swing/${mk}/${sym}/remove`); pageSwing(root); } catch (e) { toast(e.message); }
  }));
  $$("[data-study]", out).forEach((b) => b.addEventListener("click", async () => {
    const [mk, sym, up, dn, md] = b.dataset.study.split(":");
    const host = $("#sw-study", out);
    host.innerHTML = '<div class="card"><div class="loading">Replaying the rule on history…</div></div><div class="section-gap"></div>';
    let s;
    try { s = await api(`/api/swing/${mk}/${sym}/study?sell_up=${up}&rebuy_down=${dn}&mode=${md}`, { timeout: 180000 }); } catch (e) { showError(host, e, {}); return; }
    host.innerHTML = swingStudy(sym, mk, s) + '<div class="section-gap"></div>';
  }));
}

/* -- Range finder (Research > Swing desk): stocks that swing between a floor and a ceiling ------------- */
const rfPx = (v, m) => (v == null ? "—" : fmt.price(v, m));
const RF_ZONE = { near_floor: ["good", "near floor"], middle: ["neutral", "middle"], near_ceiling: ["warning", "near ceiling"] };
const RF_EVAL = { green: "good", amber: "warning", red: "critical" };
const rfChip = (cls, label) => `<span class="chip tint ${cls}"><i></i>${esc(label)}</span>`;
async function rangeFinder(host, m, watching, reload) {
  const pc = (v, d = 1) => (v == null ? "—" : fmt.pct(v, d));
  host.innerHTML = '<div class="card"><div class="card-head"><h2>Range finder · stocks that swing between a floor and a ceiling</h2></div><div class="loading">Loading…</div></div>';
  let d;
  try { d = await api(`/api/range-finder/${m}`, { nocache: true }); } catch (e) { showError(host, e, { title: "No range list yet", retry: () => rangeFinder(host, m, watching, reload) }); return; }
  const help = `<details class="help"><summary>What this is and how to read it</summary><p class="explain">The MongoDB case: a stock that kept falling to about $330 and rising to about $390, three round trips in three months while holding it was worth about −2%. This lists liquid stocks that look like that <b>today</b>, scored on the last 60, 90 or 120 sessions (the best window counts): a range 20–50% wide, at least 2 separate visits to its <b>bottom</b> and <b>top</b> zone (the lowest and highest 15% of the range; a long stay is one visit), no trend (under 10% in 90 sessions, ADX under 25, the price crossing its 50-day average), mean reversion (5- and 10-day returns tend to reverse, variance ratio under 1), daily volatility 2.5–5%, not loss-making (or with positive cash flow) and an Evaluator that is not red. The floor and ceiling come from the ${esc({ minmax: "lowest / highest close", percentile: "10th / 90th percentile of the closes", zigzag: "median swing low / swing high" }[d.method] || d.method)} (hover a level for the detail), so one spike does not set the range; results days and moves beyond 3 sigma are left out of the volatility and the variance ratio (<b>gap days</b>). Thresholds are in <span class="mono">config/range_finder.toml</span>. Missing a stock you expected? Use <b>Why not?</b> below.
    <b>Position</b> is where the price sits between the floor (0%) and the ceiling (100%). <b>Add</b> puts the stock on the watchlist below as <i>out</i>: sell at the ceiling zone, re-buy at the floor zone, and a close ${d.cfg?.stop_pct != null ? fmt.pctPlain(d.cfg.stop_pct, 0) : "5%"} below the floor means the range broke (sell, and no re-buy). Whether a high score predicts anything is the <b>Study</b>. Research, not advice.</p></details>`;
  const bar = `<div class="controls"><div class="field">Show${seg("rfz", [["all", "All"], ["near_floor", "Near floor"], ["near_ceiling", "Near ceiling"]], store.get("rf-z", "all"))}</div>
    <button class="btn study" id="rf-study">Study: does the score predict?</button>
    <div class="field">Why not?<input id="rf-why-sym" placeholder="symbol, e.g. MDB" autocomplete="off" style="width:130px"></div><button class="btn" id="rf-why">Check</button></div>`;
  const draw = () => {
    const z = store.get("rf-z", "all");
    const rows = d.rows.filter((r) => z === "all" || r.zone === z);
    $("#rf-table", host).innerHTML = rows.length ? table([
      { h: "Stock", f: (r) => `<b>${esc(r.symbol)}</b><div class="muted small">${esc((r.name || "").slice(0, 28))}</div>` },
      { h: "Score", n: 1, f: (r) => `<b>${r.score.toFixed(0)}</b> <span class="muted small">${r.window}d</span>${r.old_score != null && r.trips ? `<div class="muted small" title="the old score (touches, reversion, trend ...), kept for comparison">old ${r.old_score.toFixed(0)}</div>` : ""}` },
      { h: "Round trips", n: 1, f: rfTripCell },
      { h: "Floor", n: 1, f: (r) => `<span title="${esc(r.range_from || "")}">${rfPx(r.floor, m)}</span>${r.method && r.method !== "minmax" ? `<div class="muted small">lowest ${rfPx(r.raw_floor, m)}</div>` : ""}` },
      { h: "Ceiling", n: 1, f: (r) => `<span title="${esc(r.range_from || "")}">${rfPx(r.ceiling, m)}</span>${r.method && r.method !== "minmax" ? `<div class="muted small">highest ${rfPx(r.raw_ceiling, m)}</div>` : ""}` },
      { h: "Now", n: 1, f: (r) => rfPx(r.price, m) },
      { h: "In range", f: (r) => `${r.position.toFixed(0)}% ${rfChip(RF_ZONE[r.zone][0], RF_ZONE[r.zone][1])}` },
      { h: "Touches", n: 1, f: (r) => `${r.touches_bottom} / ${r.touches_top} <span class="muted small">${r.swings} swings</span>` },
      { h: "Days in range", n: 1, f: (r) => (r.days_in_range > 250 ? "250+" : r.days_in_range) },
      { h: "Width", n: 1, f: (r) => fmt.pctPlain(r.width, 0) },
      { h: "Gap days", n: 1, f: (r) => (r.gap_days ? `<span title="${esc((r.gaps || []).map((g) => `${g.date} ${fmt.pct(g.move, 1)} ${g.kind}`).join("\n"))}">${r.gap_days}</span>` : '<span class="muted">0</span>') },
      { h: "Next results", f: (r) => (r.next_results ? `${esc(fmt.date(r.next_results.date))} <span class="muted small">${r.next_results.sessions}d</span>` : '<span class="muted">—</span>') },
      { h: "Evaluator", f: (r) => (r.evaluator?.verdict ? rfChip(RF_EVAL[r.evaluator.verdict] || "neutral", r.evaluator.verdict + (r.evaluator.mark != null ? " " + Math.round(r.evaluator.mark) : "")) : '<span class="muted">—</span>') },
      { h: "", f: (r) => (watching.has(r.symbol) ? '<span class="muted small">watching</span>' : `<button class="btn good" data-radd="${esc(r.symbol)}" title="sell ≥ ${rfPx(r.sell, m)}, re-buy ≤ ${rfPx(r.buy, m)}, stop ≤ ${rfPx(r.stop, m)}">Add</button>`) },
    ], rows) : '<div class="muted">Nothing in this zone today.</div>';
    $$("[data-radd]", host).forEach((b) => b.addEventListener("click", async () => {
      try { await api("/api/range-finder/add", { method: "POST", headersJson: true, body: JSON.stringify({ market: m, symbol: b.dataset.radd }) }); toast(`${b.dataset.radd} added to the watchlist`, "good"); reload(); } catch (e) { toast(e.message); }
    }));
  };
  const f = d.funnel?.[String(d.cfg?.windows?.[1] ?? 90)];
  host.innerHTML = `<div class="card"><div class="card-head"><h2>Range finder · stocks that swing between a floor and a ceiling</h2><span class="sub">${esc(m)} · close of ${esc(fmt.date(d.as_of))} · ${d.rows.length} listed of ${d.members} liquid stocks${f ? ` · gates (90d): volatility ${f.vol} › trend ${f.trend} › ADX ${f.adx} › width ${f.width} › variance ratio ${f.reversion} › crossings ${f.crossings} › quality ${f.quality} › touches ${f.touches}${f.trips != null ? ` › round trips ${f.trips}` : ""}` : ""}</span></div>
    ${help}${bar}<div id="rf-table"></div>${rfRedFold(d, m)}</div><div class="section-gap"></div><div id="rf-why-out"></div><div id="rf-study-out"></div>`;
  draw();
  onSeg(host, "rfz", (v) => { store.set("rf-z", v); draw(); });
  const runWhy = async () => {
    const sym = $("#rf-why-sym", host).value.trim(); if (!sym) return;
    const out = $("#rf-why-out", host);
    out.innerHTML = '<div class="card"><div class="loading">Checking every gate…</div></div><div class="section-gap"></div>';
    let r;
    try { r = await api(`/api/range-finder/${m}/why?symbol=${encodeURIComponent(sym)}`, { nocache: true, timeout: 120000 }); } catch (e) { showError(out, e, {}); return; }
    out.innerHTML = rangeWhy(r, m) + '<div class="section-gap"></div>';
  };
  $("#rf-why", host).addEventListener("click", runWhy);
  $("#rf-why-sym", host).addEventListener("keydown", (e) => { if (e.key === "Enter") runWhy(); });
  $("#rf-study", host).addEventListener("click", async () => {
    const out = $("#rf-study-out", host);
    out.innerHTML = '<div class="card"><div class="loading">Loading the study…</div></div><div class="section-gap"></div>';
    let s;
    try { s = await api(`/api/range-finder/${m}/study`, { nocache: true }); } catch (e) { showError(out, e, { title: "No range study yet" }); return; }
    out.innerHTML = rangeStudy(s) + '<div class="section-gap"></div>';
  });
}

function rfTripCell(r) {
  const t = r.trips;
  if (!t) return '<span class="muted">—</span>';
  const tip = t.trips.map((x) => `${x.buy} → ${x.sell}  ${(x.gain * 100).toFixed(1)}%  (${x.sessions} sessions)`).concat(t.open ? [`open: bought ${t.open.buy} at ${t.open.buy_px.toFixed(2)}, now ${(t.open.gain * 100).toFixed(1)}%`] : []).join("\n");
  return `<span title="${esc(tip)}"><b>${t.completed}</b>${t.avg_gain != null ? ` <span class="muted small">avg ${fmt.pct(t.avg_gain, 0)} · ${Math.round(t.days_per_trip)} sessions</span>` : ""}${t.open ? ` ${rfChip("neutral", "1 open")}` : ""}</span><div class="muted small">${t.per_month.toFixed(2)} a month</div>`;
}

function rfTripBlock(d) {
  const t = d.trips;
  if (!t) return "";
  const rows = t.trips.map((x) => `<div class="small">${esc(x.buy)} bought ${x.buy_px.toFixed(2)} → ${esc(x.sell)} sold ${x.sell_px.toFixed(2)} <b>${fmt.pct(x.gain, 1)}</b> <span class="muted">(${x.sessions} sessions)</span></div>`).join("");
  const o = t.open ? `<div class="small">open: bought ${esc(t.open.buy)} at ${t.open.buy_px.toFixed(2)}, now ${t.open.mark.toFixed(2)} (${fmt.pct(t.open.gain, 1)}), ${t.open.sessions} sessions</div>` : "";
  return `<div class="muted small">round trips (${t.intraday ? "day lows / highs" : "closes"}): buy ≤ ${t.buy_limit.toFixed(2)}, sell ≥ ${t.sell_limit.toFixed(2)}</div>${t.completed ? `<div class="small"><b>${t.completed}</b> completed (${t.good} with ≥ ${fmt.pctPlain(t.min_gain, 0)}), avg ${fmt.pct(t.avg_gain, 1)}, ${Math.round(t.days_per_trip)} sessions a trip</div>` : '<div class="small">none completed</div>'}${rows}${o}`;
}

function rfRedFold(d, m) {
  const x = d.excluded_red || [];
  if (!x.length) return "";
  const rows = x.map((r) => `<tr><td><b>${esc(r.symbol)}</b>${r.name ? `<div class="muted small">${esc(r.name)}</div>` : ""}</td><td class="num">${Math.round(r.score)}</td><td class="num">${rfPx(r.price, m)}</td>
    <td>${rfPx(r.floor, m)} – ${rfPx(r.ceiling, m)} <span class="muted small">${r.position.toFixed(0)}%</span></td>
    <td>${((r.evaluator && r.evaluator.red) || []).map((c) => `<div><b>${esc(c.id)} ${esc(c.name)}</b><div class="muted small">${esc(c.evidence || "")}</div></div>`).join("") || '<span class="muted">red check not named</span>'}</td></tr>`).join("");
  return `<details class="fold" style="margin-top:12px"><summary><b>Excluded: Evaluator red (${x.length})</b> <span class="muted small">pass the range gates, left off the list because the Evaluator is red</span></summary>
    <div class="tbl-wrap"><table><thead><tr><th>Stock</th><th class="num">Score</th><th class="num">Now</th><th>Range</th><th>Red check</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
}

function rangeWhy(r, m) {
  if (!r.ok) return `<div class="card"><div class="card-head"><h2>Why not? · ${esc(r.symbol || "")}</h2></div><div class="muted">${esc(r.reason || "Nothing to show.")}</div></div>`;
  const wins = Object.keys(r.windows);
  const val = (g) => {
    const v = g.value;
    if (typeof v === "boolean") return v ? "yes" : "no";
    if (v == null) return "—";
    if (typeof v === "string") return v;
    if (["vol", "trend", "width"].includes(g.key)) return fmt.pctPlain(v, 1);
    return String(v);
  };
  const first = r.windows[wins[0]].gates;
  const rows = first.map((g0, i) => `<tr><td>${esc(g0.label)}<div class="muted small">needs ${esc(g0.threshold)}</div></td>${wins.map((w) => {
    const g = r.windows[w].gates[i];
    return `<td>${rfChip(g.ok ? "good" : "critical", val(g))}${g.also ? `<div class="muted small">${esc(g.also)}</div>` : ""}</td>`;
  }).join("")}</tr>`).join("");
  const lv = wins.map((w) => {
    const d = r.windows[w], l = d.levels;
    const gaps = (d.gaps || []).length ? `<div class="muted small">left out: ${d.gaps.map((g) => `${esc(fmt.date(g.date))} ${fmt.pct(g.move, 1)} (${esc(g.kind)})`).join(", ")}</div>` : "";
    return `<td>${l ? `<b>${rfPx(l.floor, m)} – ${rfPx(l.ceiling, m)}</b> <span class="muted small">now ${l.position.toFixed(0)}%</span><div class="muted small">buy ≤ ${rfPx(l.buy, m)} · sell ≥ ${rfPx(l.sell, m)} · stop ≤ ${rfPx(l.stop, m)}</div><div class="muted small">${esc(l.from)}</div>` : '<span class="muted">no range by this method</span>'}${rfTripBlock(d)}${gaps}</td>`;
  }).join("");
  const ev = r.evaluator ? ` · Evaluator ${esc(r.evaluator.verdict || "—")}${r.evaluator.mark != null ? " " + Math.round(r.evaluator.mark) : ""}` : "";
  const reds = ((r.evaluator && r.evaluator.red) || []).map((c) => `<li><b>${esc(c.id)} ${esc(c.name)}</b>: ${esc(c.evidence || "")}</li>`).join("");
  const redBox = reds ? `<p class="explain"><b>Evaluator red:</b></p><ul class="small">${reds}</ul>` : "";
  return `<div class="card"><div class="card-head"><h2>Why not? · ${esc(r.symbol)}${r.name ? " · " + esc(r.name) : ""}</h2><span class="sub">${esc(m)} · close of ${esc(fmt.date(r.as_of))} · ${rfPx(r.price, m)}${ev}</span></div>
    <p class="explain"><b>${esc(r.summary)}</b></p>${redBox}
    <div class="tbl-wrap"><table><thead><tr><th>Gate</th>${wins.map((w) => `<th>${w} sessions${+w === r.best_window ? " ★" : ""}</th>`).join("")}</tr></thead><tbody>${rows}
      <tr><td><b>Levels it would use</b><div class="muted small">${esc(r.method)} range</div></td>${lv}</tr></tbody></table></div>
    <p class="muted small">Every gate is shown against its threshold whether or not an earlier one failed. ★ = the window closest to passing. Thresholds: <span class="mono">config/range_finder.toml</span>.</p></div>`;
}

function rangeStudy(s) {
  const pc = (v, d = 1) => (v == null ? "—" : fmt.pct(v, d));
  if (!s.ok) return `<div class="card"><div class="card-head"><h2>Range study</h2></div><div class="muted">${esc(s.reason || "Not enough history.")}</div></div>`;
  const V = { above: ["good", "above luck"], inside: ["neutral", "inside luck"], below: ["critical", "below luck"], too_few: ["neutral", "too few"] };
  const vchip = (v) => rfChip((V[v] || ["neutral", v])[0], (V[v] || ["neutral", v])[1]);
  const cc = s.cell_counts, br = s.breaks, rs = s.results, ct = s.controls;
  const cells = table([
    { h: "Ahead · score", f: (c) => `<b>${c.horizon}d</b> · ${c.cutoff}+${s.leads.includes(c.key) ? " ★" : ""}` },
    { h: "Fit n", n: 1, f: (c) => c.fit.n }, { h: "Fit edge", n: 1, f: (c) => pc(c.fit.edge) },
    { h: "Check n", n: 1, f: (c) => c.check.n }, { h: "Rule", n: 1, f: (c) => pc(c.check.strategy) }, { h: "Holding", n: 1, f: (c) => pc(c.check.hold) },
    { h: "Edge", n: 1, f: (c) => pc(c.check.edge) },
    { h: "Luck band", n: 1, f: (c) => (c.check.band ? `${pc(c.check.band[0])} to ${pc(c.check.band[2])}` : "—") },
    { h: "Range held", n: 1, f: (c) => (c.check.held == null ? "—" : fmt.pctPlain(c.check.held, 0)) },
    { h: "Verdict", f: (c) => vchip(c.check.verdict) },
  ], s.cells);
  const brk = br ? `<p class="explain"><b>Breaks</b> (${esc(s.reference)}, ${br.n} stock-dates): the range broke <b>down</b> in ${pc(br.down, 0)}, <b>up</b> in ${pc(br.up, 0)}, held in ${pc(br.none, 0)}; random stocks of the same volatility and width: down ${pc(br.pool_down, 0)}, up ${pc(br.pool_up, 0)}, held ${pc(br.pool_none, 0)}. The break stop sold ${br.stop_trades} times at ${pc(br.stop_trade_avg)} on average; ranges that broke down ended ${pc(br.broke_down_strategy)} with the rule against ${pc(br.broke_down_hold)} for holding.</p>` : "";
  const res = rs ? `<p class="explain"><b>Results days:</b> ${rs.with_results} of ${br ? br.n : "?"} episodes (${pc(rs.share, 0)}) had results inside the horizon; the move over the results days averaged ${pc(rs.avg_gap)} against ${pc(rs.avg_daily_move)} on a normal day. Edge with results ${pc(rs.edge_with)}, without ${pc(rs.edge_without)}. ${rs.breaks_at_results} of ${rs.breaks_down} down-breaks came within 2 sessions of results.</p>` : "";
  const sf = s.shuffle;
  const shuf = sf && sf.band ? `<p class="explain"><b>Luck band, same stocks shuffled</b> (as the Swing desk does: each stock's daily moves in a random order, same total return, no range): in the check period the rule's edge over holding was ${pc(sf.edge)} on ${sf.n} stock-dates; shuffled it gives ${pc(sf.band[0])} to ${pc(sf.band[2])} → ${vchip(sf.verdict)}. A rule that beats this band is using the range structure, not just the stocks' own drift.</p>` : "";
  const ctl = ct ? `<p class="explain"><b>Controls</b> (same horizon): the selected stocks returned ${pc(ct.selected.strategy)} with the rule against ${pc(ct.selected.hold)} holding (range held ${ct.selected.held == null ? "—" : fmt.pctPlain(ct.selected.held, 0)}); random stocks of the same volatility and width that failed the other gates ${pc(ct.vol_matched.strategy)} against ${pc(ct.vol_matched.hold)} (held ${fmt.pctPlain(ct.vol_matched.held, 0)}).</p>` : "";
  const vs = s.variants || [];
  const variants = vs.length > 1 ? `<div class="section-gap"></div><div class="card-head"><h2>Variants · one setting changed at a time</h2><span class="sub">same history, luck bands and fit/check split</span></div>${table([
    { h: "Variant", f: (v) => `<b>${esc(v.name)}</b><div class="muted small" style="max-width:340px">${esc(v.label)}</div>` },
    { h: "Stock-dates", n: 1, f: (v) => (v.selected == null ? "—" : v.selected) },
    { h: "Chosen cell", f: (v) => (v.check ? `h${v.horizon}d · ${v.cutoff}+` : '<span class="muted small">' + esc(v.reason || "no cell with enough stock-dates in both periods") + "</span>") },
    { h: "Fit edge", n: 1, f: (v) => (v.fit ? `${pc(v.fit.edge)} <span class="muted small">n ${v.fit.n}</span>` : "—") },
    { h: "Check edge", n: 1, f: (v) => (v.check ? `${pc(v.check.edge)} <span class="muted small">n ${v.check.n}</span>` : "—") },
    { h: "Luck band", n: 1, f: (v) => (v.check && v.check.band ? `${pc(v.check.band[0])} to ${pc(v.check.band[2])}` : "—") },
    { h: "Verdict", f: (v) => (v.check ? vchip(v.check.verdict) : "—") },
    { h: "Above in both", n: 1, f: (v) => (v.tested ? `${v.above_both} / ${v.tested}` : "—") },
  ], vs)}` : "";
  const stg = s.settings;
  const settings = stg ? `<p class="muted small">Settings: ${esc(stg.range_method)} range, width ${fmt.pctPlain(stg.width_min, 0)}–${fmt.pctPlain(stg.width_max, 0)}, variance ratio &lt; ${stg.vr_max}, gap filter ${stg.gap_filter ? "on (" + stg.gap_sigma + " sigma, results days)" : "off"}, touches from ${stg.intraday_touches ? "day lows / highs" : "closes"}${stg.trips && stg.trips.enabled ? `, round trips (buy within ${fmt.pctPlain(stg.trips.tol, 0)} of the floor, sell within ${fmt.pctPlain(stg.trips.tol, 0)} of the ceiling, ${stg.trips.min_trips}+ with ${fmt.pctPlain(stg.trips.min_gain, 0)}+)` : ""}, trend by ${esc(stg.trend_method || "endpoint")} (under ${fmt.pctPlain(stg.trend_max ?? 0.1, 0)}).</p>` : "";
  const fifths = s.fifths ? `<div class="section-gap"></div>${table([
    { h: "Score fifth", f: (f) => `<b>${f.fifth}</b> <span class="muted small">${f.range[0] == null ? "" : f.range[0].toFixed(0)}–${f.range[1] == null ? "" : f.range[1].toFixed(0)}</span>` },
    { h: "Fit n", n: 1, f: (f) => f.fit.n }, { h: "Fit edge", n: 1, f: (f) => pc(f.fit.edge) }, { h: "Fit held", n: 1, f: (f) => (f.fit.held == null ? "—" : fmt.pctPlain(f.fit.held, 0)) },
    { h: "Check n", n: 1, f: (f) => f.check.n }, { h: "Check edge", n: 1, f: (f) => pc(f.check.edge) }, { h: "Check held", n: 1, f: (f) => (f.check.held == null ? "—" : fmt.pctPlain(f.check.held, 0)) },
    { h: "Broke down", n: 1, f: (f) => (f.check.down == null ? "—" : fmt.pctPlain(f.check.down, 0)) },
  ], s.fifths)}` : "";
  return `<div class="card"><div class="card-head"><h2>Range study · does a high range score predict range behaviour?</h2><span class="sub">${esc(s.market)} · ${esc(fmt.date(s.window[0]))} to ${esc(fmt.date(s.window[1]))} · ${s.sample_dates} sample dates, fit before ${esc(fmt.date(s.split))} · ${s.selected} stock-dates pass the gates · costs ${fmt.pctPlain(s.cost, 2)} a round trip, trades at the next close</span></div>
    <p class="explain"><b>${esc(s.conclusion.text)}</b></p>
    <p class="explain">${cc.tested} cells tested (${cc.with_both_periods} with enough stock-dates in both periods); ${cc.above_check} above the luck band in the check period, ${cc.above_both} in both (★). About ${cc.expected_above_one_period} would be above in one period by luck alone. Rule: buy at a close in the floor zone, sell in the ceiling zone, sell on a range break (a close ${fmt.pctPlain(s.stop_pct ?? 0.05, 0)} below the floor) or after ${s.max_hold} sessions. <b>Edge</b> is the rule's return minus holding the same stock; the <b>luck band</b> is what random stocks of the same volatility and width (that failed the other range gates) give with the same rule.</p>
    ${cells}${brk}${res}${shuf}${ctl}${fifths}${variants}${settings}
    <p class="muted small">${esc(s.evaluator_note || "")} Run ${esc(fmt.date(s.as_of))}.</p></div>`;
}

function swingStudy(sym, mk, s) {
  if (!s.ok) return `<div class="card"><div class="card-head"><h2>${esc(sym)} · study</h2></div><div class="muted">${esc(s.reason || "Not enough history.")}</div></div>`;
  const pc = (v, d = 1) => (v == null ? "—" : fmt.pct(v, d));
  const verdict = { beats_holding: ["good", "beats holding, beyond luck"], worse_than_luck: ["bad", "worse than holding"], inside: ["", "no better than luck"], too_few: ["", "too few cycles"] };
  const row = (label, j) => {
    const [cls, txt] = verdict[j.verdict] || ["", j.verdict];
    return { label, rule: `${j.params.mode === "day" ? "a +" : "+"}${fmt.pctPlain(j.params.sell_up, 1)}${j.params.mode === "day" ? " day" : " from buy"} / −${fmt.pctPlain(j.params.rebuy_down, 1)}`, j, cls, txt };
  };
  const rows = [row("Your rule · check period", s.owner.check)];
  if (s.learned) rows.push(row(`Best on the first 60% · check period`, s.learned.check));
  const tbl = table([
    { h: "", f: (r) => `<b>${esc(r.label)}</b>` },
    { h: "Sell / re-buy", f: (r) => esc(r.rule) },
    { h: "Rule", n: 1, f: (r) => pc(r.j.strategy) }, { h: "Holding", n: 1, f: (r) => pc(r.j.hold) },
    { h: "Edge over holding", n: 1, f: (r) => pc(r.j.edge) },
    { h: "Luck band", n: 1, f: (r) => `${pc(r.j.band[0])} to ${pc(r.j.band[2])}` },
    { h: "Cycles", n: 1, f: (r) => `${r.j.cycles}${r.j.cycle_hit == null ? "" : ` <span class="muted small">(${fmt.pctPlain(r.j.cycle_hit, 0)} sold higher)</span>`}` },
    { h: "Avg. cycle gain", n: 1, f: (r) => pc(r.j.avg_cycle) },
    { h: "Time in stock", n: 1, f: (r) => fmt.pctPlain(r.j.invested, 0) },
    { h: "Verdict", f: (r) => `<span class="chip ${r.cls}">${esc(r.txt)}</span>` },
  ], rows);
  const p = s.profile, au = p.after_up_day, ad = p.after_dip;
  const fwd = (a) => ["d1", "d3", "d5", "d10"].map((k) => `<td class="n">${pc(a[k]?.avg)}<div class="muted small">${a[k]?.up == null ? "" : fmt.pctPlain(a[k].up, 0) + " up"}</div></td>`).join("");
  return `<div class="card"><div class="card-head"><h2>${esc(sym)} · study</h2><span class="sub">${s.days} sessions, ${esc(fmt.date(s.from))} to ${esc(fmt.date(s.to))} · check period from ${esc(fmt.date(s.split.check_from))} (${s.split.check_days} sessions) · holding the stock over it: ${pc(s.hold.check)}</span></div>
    ${tbl}
    <p class="explain">A rule counts only if its edge over holding is above the top of the luck band and it had enough cycles. The best-on-fit row tried ${s.grid.tried} combinations on the first 60% and is judged on the last 40% it never saw. Your own rule over the whole history: ${pc(s.owner.all.strategy)} against holding ${pc(s.owner.all.hold)}.</p>
    <div class="section-gap"></div>
    <div class="tbl-wrap"><table><thead><tr><th>What followed</th><th class="n">n</th><th class="n">+1 session</th><th class="n">+3</th><th class="n">+5</th><th class="n">+10</th></tr></thead><tbody>
      <tr><td>Any day (base)</td><td></td>${fwd(p.base)}</tr>
      <tr><td>A +${fmt.pctPlain(s.owner_params.sell_up, 1)} day</td><td class="n">${au.n}</td>${fwd(au)}</tr>
      <tr><td>A −${fmt.pctPlain(s.owner_params.rebuy_down, 1)} dip in an uptrend (first day)</td><td class="n">${ad.n}</td>${fwd(ad)}</tr></tbody></table></div>
    <p class="explain">Daily moves: typical ±${fmt.pctPlain(p.daily_std, 1)} (5th to 95th percentile ${pc(p.p5)} to ${pc(p.p95)}). ${au.n < 10 ? "Few big up days: read the rows above with care." : ""}</p></div>`;
}

async function pageDirection(root) {
  const m = store.get("r-mdm", "IN");
  root.innerHTML = `<div class="card"><div class="card-head"><h2>Market direction · does the market's mood tell which way it goes next?</h2><span class="sub">${seg("mdm", [["IN", "India"], ["US", "US"]], m)}</span></div>
    <details class="help"><summary>What this is and how to read it</summary><p class="explain">The stock <b>range of outcomes</b> assumes no drift: it says how far a price may move, not which way. This asks whether the benchmark's direction over the next 1 day, 1 week and 1 month can be forecast from the regime (index trend, VIX, breadth, new highs and lows, dispersion, FII/DII flows). If it can, the stock's range is shifted by beta × the forecast, so the % move becomes absolute.
    Models: <b>base</b> (how often the market rose in training: the number to beat), <b>trend</b> (above / below the 200-day average), <b>logit</b>, <b>lgbm</b>. Walk-forward: each model is refitted every 21 sessions on past outcomes only. The last 40% of days are judged.
    <b>AUC</b> 0.5 = luck; the band is what the same outcomes give when moved to a different date range (keeping their overlap). A model is <b>above</b> only if it beats the band and the base rate's Brier score. <b>80% score</b> (lower is better) measures the 80% range with the model's centre against the base's centre. Windows overlap, so "independent windows" is the honest count. When nothing beats luck the stock page keeps the no-drift range. Run it with <span class="mono">jineeei market-direction</span>.</p></details></div>
    <div class="section-gap"></div><div id="md-out"><div class="loading">Loading…</div></div>`;
  onSeg(root, "mdm", (v) => { store.set("r-mdm", v); pageResearch(); });
  const out = $("#md-out", root);
  let d;
  try { d = await api(`/api/research/market-direction/${m}`); } catch (e) { showError(out, e, { title: "No market-direction run yet", retry: () => pageDirection(root) }); return; }
  if (!d.ok) { out.innerHTML = `<div class="card"><div class="muted">${esc(d.reason || "Nothing to show.")}</div></div>`; return; }
  const chip = (v) => `<span class="chip ${v === "above" || v === "better" ? "good" : v === "below" || v === "worse" ? "bad" : ""}">${esc(v)}</span>`;
  const f2 = (v, k = 2) => (v == null ? "—" : (+v).toFixed(k));
  out.innerHTML = Object.entries(d.horizons).map(([label, h]) => {
    if (!h.ok) return `<div class="card"><div class="card-head"><h2>${esc(label)}</h2></div><div class="muted">${esc(h.reason || "")}</div></div>`;
    const rows = Object.entries(h.models || {}).map(([k, v]) => ({ k, ...v }));
    const now = h.use ? h.now.models[h.use] : null;
    return `<div class="card"><div class="card-head"><h2>${esc(label)}</h2><span class="sub">${h.n_check} check days from ${esc(h.check_from)} · ≈${h.independent_check} independent windows · market up ${fmt.pctPlain(h.up_share_check, 0)} of them</span></div>
      ${table([
        { h: "Model", f: (x) => `<b>${esc(x.k)}</b>` },
        { h: "AUC", n: 1, f: (x) => f2(x.auc, 3) },
        { h: "Luck band", n: 1, f: (x) => (x.auc_band ? `${f2(x.auc_band[0])}–${f2(x.auc_band[2])}` : "—") },
        { h: "Brier skill", n: 1, f: (x) => (x.brier_skill == null ? "—" : (x.brier_skill >= 0 ? "+" : "") + f2(x.brier_skill, 3)) },
        { h: "80% score (base)", n: 1, f: (x) => `${f2(x.winkler)} <span class="muted small">(${f2(x.winkler_base)})</span>` },
        { h: "80% range held", n: 1, f: (x) => fmt.pctPlain(x.coverage80, 0) },
        { h: "Direction", f: (x) => chip(x.verdict) },
        { h: "Range", f: (x) => chip(x.range_verdict) },
      ], rows)}
      <p class="explain" style="margin-top:8px">${now
        ? `Now (${esc(h.now.as_of)}): <b>${esc(h.use)}</b> says the market is up over ${h.days} session${h.days > 1 ? "s" : ""} with probability <b>${fmt.pctPlain(now.p_up, 0)}</b>; expected move ${fmt.pct(now.expected_move, 2)}, 8 in 10 between ${fmt.pct(now.lo, 1)} and ${fmt.pct(now.hi, 1)}.`
        : "No model beat luck here: there is no usable direction edge, so stock ranges keep the no-drift middle."}</p></div><div class="section-gap"></div>`;
  }).join("");
}

async function pageNewsReader(root) {
  const model = store.get("nr-model", "");
  root.innerHTML = `<div class="card"><div class="card-head"><h2>News reader · is the local model reading headlines right?</h2></div>
    <details class="help"><summary>What this is and how to read it</summary><p class="explain">A local model (Ollama) labels each headline or filing with a <b>type</b> (results, order win, guidance, …) and a <b>sentiment</b> from −2 to +2. It only reads: LightGBM makes the predictions. Mark about 100 labels per model <b>right</b> or <b>wrong</b>; the accuracy below says which model to trust before its labels become features. Items from the bake-off sample (the same items for every model) come first.
    Label on the server with <span class="mono">jineeei news-classify --bakeoff 300</span>, then <span class="mono">jineeei news-features</span> and <span class="mono">jineeei news-decay</span>.</p></details></div>
    <div class="section-gap"></div><div id="nr-out"><div class="loading">Loading…</div></div>`;
  const out = $("#nr-out", root);
  let d;
  try { d = await api(`/api/research/news-reader?model=${encodeURIComponent(model)}`, { nocache: true }); } catch (e) { showError(out, e, { retry: () => pageNewsReader(root) }); return; }
  const models = d.models || [];
  const summary = models.length
    ? table([
      { h: "Model", f: (x) => `<b>${esc(x.model)}</b>` },
      { h: "Labels", n: 1, f: (x) => x.labels.toLocaleString() },
      { h: "Seconds / item", n: 1, f: (x) => (x.seconds_per_item == null ? "—" : x.seconds_per_item.toFixed(2)) },
      { h: "Checked", n: 1, f: (x) => `${x.checked}${x.enough ? "" : " / 100"}` },
      { h: "Right", n: 1, f: (x) => (x.accuracy == null ? "—" : `${fmt.pctPlain(x.accuracy, 0)} <span class="muted small">(${x.right} of ${x.checked})</span>`) },
      { h: "Type right", n: 1, f: (x) => (x.type_accuracy == null ? "—" : `${fmt.pctPlain(x.type_accuracy, 0)} <span class="muted small">(of ${x.parts_checked})</span>`) },
      { h: "Sentiment right", n: 1, f: (x) => (x.sentiment_accuracy == null ? "—" : `${fmt.pctPlain(x.sentiment_accuracy, 0)} <span class="muted small">(of ${x.parts_checked})</span>`) },
      { h: "Direction right", n: 1, f: (x) => (x.direction_accuracy == null ? "—" : fmt.pctPlain(x.direction_accuracy, 0)) },
    ], models, "No labels yet.")
    : '<div class="muted">No labels yet. Run <span class="mono">jineeei news-classify --bakeoff 300</span> on the server (Ollama must be running).</div>';
  const it = d.next;
  const filter = seg("nrm", [["", "All models"], ...models.map((x) => [x.model, x.model])], model);
  const card = it
    ? `<div class="card"><div class="card-head"><h2>Is this label right?</h2><span class="sub">${esc(it.market)} · ${esc(it.symbol)} · ${esc((it.published_at || "").slice(0, 10))} · ${esc(it.model)}</span></div>
        <p style="font-size:1.05em"><b>${esc(it.headline)}</b></p>
        ${it.summary && it.summary !== it.headline ? `<p class="muted">${esc(it.summary.slice(0, 600))}</p>` : ""}
        <p>Label: <span class="chip">${esc(it.type)}</span> <span class="chip ${it.sentiment > 0 ? "good" : it.sentiment < 0 ? "bad" : ""}">sentiment ${it.sentiment > 0 ? "+" : ""}${it.sentiment}</span>
        ${it.confidence == null ? "" : `<span class="muted small">confidence ${(+it.confidence).toFixed(2)}</span>`} ${it.url ? `<a href="${esc(it.url)}" target="_blank" rel="noopener">open</a>` : ""}</p>
        <div class="controls"><button class="btn primary" id="nr-right">Right</button>
        <button class="btn" id="nr-wrong">Wrong</button>
        <select id="nr-type" title="the correct type, if the type was the mistake"><option value="">type was fine</option>${d.all_types.map((t) => `<option>${esc(t)}</option>`).join("")}</select>
        <select id="nr-sent" title="the correct sentiment, if the sentiment was the mistake"><option value="">sentiment was fine</option>${[-2, -1, 0, 1, 2].map((v) => `<option value="${v}">sentiment ${v > 0 ? "+" : ""}${v}</option>`).join("")}</select></div>
        <p class="muted small">Wrong: pick the correct type and/or sentiment; a part left as "fine" counts as right. Wrong with both left as "fine" isn't counted in either.</p></div>`
    : '<div class="card"><div class="muted">Nothing left to check.</div></div>';
  out.innerHTML = `<div class="card"><div class="card-head"><h2>Models</h2><span class="sub">${(d.items || 0).toLocaleString()} news items stored</span></div>${summary}</div><div class="section-gap"></div>
    <div class="controls">${filter}</div>${card}`;
  onSeg(out, "nrm", (v) => { store.set("nr-model", v); pageNewsReader(root); });
  const send = async (verdict) => {
    const body = { news_id: it.news_id, model: it.model, verdict, correct_type: verdict === "wrong" && $("#nr-type", out).value ? $("#nr-type", out).value : null,
      correct_sentiment: verdict === "wrong" && $("#nr-sent", out).value !== "" ? +$("#nr-sent", out).value : null };
    try { await api("/api/research/news-reader/check", { method: "POST", headersJson: true, body: JSON.stringify(body) }); pageNewsReader(root); } catch (e) { toast(e.message || "Could not save"); }
  };
  if (it) { $("#nr-right", out).addEventListener("click", () => send("right")); $("#nr-wrong", out).addEventListener("click", () => send("wrong")); }
}

const VD_VERDICT = { above: ["good", "above luck"], inside: ["neutral", "inside the luck band"], below: ["critical", "below luck"], too_few: ["warning", "too few to judge"], confirmed: ["good", "confirmed"], not_confirmed: ["warning", "not confirmed"] };
function vdNumbers(n) {
  const pc = (v) => (v == null ? null : fmt.pct(v, 2));
  const bits = [];
  for (const [k, label] of [["check_avg_trade", "check average"], ["avg", "average"], ["monthly", "per month"], ["hit", "won"], ["hit_rate", "hit rate"], ["net_mean", "net per trade"], ["lift", "lift"], ["p0_monthly", "P0 per month"], ["v0_monthly", "v0 per month"], ["share_down", "down"], ["earlier_share", "before the 10-Q"]]) {
    if (n[k] == null) continue;
    bits.push(`${label} ${k === "lift" ? (+n[k]).toFixed(1) + "×" : k === "hit" || k === "share_down" || k === "earlier_share" ? fmt.pctPlain(n[k], 0) : pc(n[k])}`);
  }
  for (const [k, label] of [["trades", "trades"], ["n", "trades"], ["weeks", "weeks"], ["events", "events"]]) if (n[k] != null) { bits.push(`${fmt.num(n[k])} ${label}`); break; }
  if (n.median_gap_days != null) bits.push(`median ${n.median_gap_days} days earlier`);
  return bits.join(" · ");
}
async function pageVerdicts(root) {
  const m = store.get("r-vm", "IN");
  root.innerHTML = `<div class="card"><div class="card-head"><h2>Verdicts · one row per study and lane</h2><span class="sub">${seg("vdm", [["IN", "India"], ["US", "US"]], m)}</span></div>
    <details class="help"><summary>What this is and how to read it</summary><p class="explain">Each row is the newest result of one history study for one lane: when it ran, the verdict against luck (above, inside, below, or too few trades to say), the key numbers, and what it changed or would change. <b>Nothing here is applied.</b> A proposal stays a proposal until you approve it where it lives (lanes, entry.toml, exits.toml, mover_model.toml). A study older than the limit is marked stale. Run it on the server with <span class="mono">jineeei verdicts --market ${m}</span> (about once a week); each study runs in its own process, so one that runs out of memory loses only itself.</p></details></div>
    <div class="section-gap"></div><div id="vd-out"><div class="loading">Loading…</div></div>`;
  onSeg(root, "vdm", (v) => { store.set("r-vm", v); pageResearch(); });
  const out = $("#vd-out", root);
  let d;
  try { d = await api(`/api/research/verdicts/${m}`); } catch (e) { showError(out, e, { title: "No verdicts yet", retry: () => pageVerdicts(root) }); return; }
  const warn = d.any_stale ? `<div class="banner warning"><div class="ico">!</div><div class="grow"><b>Some verdicts are older than ${d.stale_days} days, missing, or failed on their last run.</b><div>Run <span class="mono">jineeei verdicts --market ${esc(m)}</span> to refresh them.</div></div></div><div class="section-gap"></div>` : "";
  const blocks = d.studies.map((s) => {
    const head = `<div class="card-head"><h2>${esc(s.label)}</h2><span class="sub"><a href="#" data-vd-link="${esc(s.link)}">Open the study</a></span></div>`;
    const attempt = s.attempt ? `<p class="small">${chip("critical", s.attempt.status === "killed" ? "killed" : "failed")} The last attempt, ${s.attempt.age_days} days ago: ${esc(s.attempt.headline)}${s.rows.length ? " The rows below are from the run before." : ""}</p>` : "";
    if (s.never) return `<div class="card">${head}<p class="small">${chip("warning", "never run")} Not run yet for this market.</p></div>`;
    const tbl = table([
      { h: "Lane", f: (r) => `<div style="min-width:200px"><b>${esc(r.label)}</b><div class="small muted mono">${esc(r.lane)}</div></div>` },
      { h: "Last run", f: (r) => `${esc(String(r.ran_at).slice(0, 10))}<div class="small ${r.stale ? "" : "muted"}">${r.stale ? chip("warning", `${r.age_days} days old`) : `${r.age_days} days ago`}</div>` },
      { h: "Verdict", f: (r) => { if (r.status === "skipped") return chip("neutral", "not judged"); const [kind, txt] = VD_VERDICT[r.verdict] || ["neutral", r.verdict || "—"]; return chip(kind, txt); } },
      { h: "Key numbers", f: (r) => `<div style="min-width:240px" class="small">${esc(r.headline || "")}${vdNumbers(r.numbers || {}) ? `<div class="muted">${esc(vdNumbers(r.numbers || {}))}</div>` : ""}</div>` },
      { h: "What it changed or would change", f: (r) => `<div style="min-width:220px" class="small">${esc(r.changed || "")}</div>` },
    ], s.rows, "No rows.");
    return `<div class="card">${head}${attempt}${tbl}</div>`;
  }).join('<div class="section-gap"></div>');
  out.innerHTML = warn + blocks;
  $$("[data-vd-link]", out).forEach((a) => a.addEventListener("click", (ev) => {
    ev.preventDefault();
    const [kind, tab] = a.dataset.vdLink.split(":");
    if (kind === "research") { store.set("r-tab", tab); pageResearch(); } else location.hash = "#/recommended";
  }));
}

/* -- News catalysts: Markets-page cards and the Research tab (advice / research only; nothing here places an order) ---------- */
const NC_TIMING = { pre_open: "before the open", market_hours: "during the session", after_close: "after the close", holiday: "on a holiday" };
const NC_BUCKET = { transformational: "critical", large: "warning", meaningful: "neutral", small: "neutral", unsized: "neutral" };
const NC_VERDICT = {  // the study's verdict words, in plain language
  above: ["good", "Better than luck"], below: ["critical", "Worse than luck"], inside: ["neutral", "Within luck"], too_few: ["warning", "Too few events to judge"],
  mixed: ["warning", "Fit and check disagree"], small_gap_runs_more: ["good", "A small gap runs more"], large_gap_runs_more: ["neutral", "A large gap runs more"],
  no_difference: ["neutral", "No difference between small and large gaps"], confirmed: ["good", "Confirmed"], not_confirmed: ["neutral", "Not confirmed"],
};
const ncVerdict = (v) => chip(...(NC_VERDICT[v] || ["neutral", v ? String(v).replace(/_/g, " ") : "No verdict yet"]));
function ncPast(p) { return p && p.n ? `${p.n} past: gap ${fmt.pct(p.median_gap, 1)}, day-1 ${fmt.pct(p.median_day1, 1)}, 5-day ${fmt.pct(p.median_drift5, 1)}` : "no past reactions"; }
function ncEval(e) { return e && e.computed && e.mark != null ? `${esc(String(Math.round(e.mark)))}<div class="small muted">${esc(e.verdict || "")}</div>` : `<span class="muted small">not computed</span>`; }
function ncNewsCell(r) {
  const who = [r.counterparty_name ? "from " + esc(r.counterparty_name) : "", r.period_text ? "over " + esc(r.period_text) : ""].filter(Boolean).join(" ");
  return `<div style="min-width:260px"><b>${esc((r.type || "").replace(/_/g, " "))}</b> ${r.amount_text ? esc(r.amount_text) : ""} ${who} ${chip(NC_BUCKET[r.bucket] || "neutral", r.bucket === "unsized" ? "size unknown" : r.bucket || "unsized")}
    <div class="small muted">${esc(r.headline || "")}</div><div class="small muted">${esc(NC_TIMING[r.timing] || r.timing || "")}${r.already_moved ? " · already moved " + fmt.pct(r.moved_pct, 1) : ""}${r.size_note ? " · " + esc(r.size_note) : ""}</div></div>`;
}
function ncCols(m) {
  return [
    { h: "Stock", f: (r) => stockLink(m, r.symbol) },
    { h: "News", f: ncNewsCell },
    { h: "Its own past reactions", f: (r) => `<span class="small">${esc(ncPast(r.past))}</span>` },
    { h: "Stage", f: (r) => `<span class="small">${esc(r.stage || "—")}</span>` },
    { h: "Evaluator", n: 1, f: (r) => ncEval(r.evaluator) },
    ...catLiveCols(m, (r) => r.symbol),
  ];
}
/* Live columns for a table of catalyst stocks: the move from the previous close and (India) the opening-range state. catLive() fills the slots. */
function catLiveCols(m, sym) {
  const cols = [{ h: "Today", n: 1, f: (r) => `<span data-ncl="${esc(sym(r))}"><span class="muted">—</span></span>` }];
  if (m === "IN") cols.push({ h: "First 15 min", f: (r) => `<span data-ncr="${esc(sym(r))}"><span class="muted">—</span></span>` });
  return cols;
}
function catTodayHtml(p, hours, m) {
  const c = liveChg(p);
  return c != null ? `<span title="${priceTag(p, m)}">${delta(c, 2)}</span>` : hours && !hours.open ? '<span class="muted small">closed</span>' : '<span class="muted">—</span>';
}
const CAT_RANGE = { above: ["good", "above range"], inside: ["neutral", "inside range"], below: ["critical", "below range"], forming: ["warning", "range forming"] };
function catRangeHtml(r, hours) {
  if (hours && !hours.open) return '<span class="muted small">closed</span>';
  const k = r && CAT_RANGE[r.state];
  return k ? `<span title="first 15 minutes ${r.low} to ${r.high}, last ${r.last}">${chip(k[0], k[1])}</span>` : '<span class="muted">—</span>';
}
function catLive(root, m) {
  const tok = (root._catLive = Date.now() + Math.random());
  const syms = [...new Set([...root.querySelectorAll("[data-ncl]")].map((e) => e.dataset.ncl))];
  if (!syms.length) return;
  livePrices(m, syms, async (prices, hours) => {
    root.querySelectorAll("[data-ncl]").forEach((e) => { e.innerHTML = catTodayHtml(prices[e.dataset.ncl], hours, m); });
    let rng = {};
    if (m === "IN" && hours.open) { try { rng = (await api(`/api/live/IN/range?symbols=${encodeURIComponent(syms.join(","))}`, { timeout: 20000 })).range || {}; } catch { /* the state stays "—" */ } }
    if (root._catLive !== tok) return;
    root.querySelectorAll("[data-ncr]").forEach((e) => { e.innerHTML = catRangeHtml(rng[e.dataset.ncr], hours); });
  }, () => root._catLive === tok);
}
async function newsCards(m, root) {
  root.innerHTML = '<div class="card"><div class="card-head"><h2>Tomorrow\'s catalysts</h2><span class="sub">news that can move a stock at the next open · advice only</span></div><div class="loading">Loading…</div></div><div class="section-gap"></div><div id="mv-ex"></div>';
  const box = $(".loading", root);
  try {
    const c = await api(`/api/market/${m}/catalysts`);
    if (!c.rows.length) box.outerHTML = `<div class="muted small">${esc(c.note || "No catalyst news for the next session yet.")}</div>`;
    else box.outerHTML = table(ncCols(m), c.rows, "Nothing yet.") + `<p class="explain">For the session of ${esc(c.target || "—")}. Ranked by the size of the news first (transformational, large, meaningful, small), then by how liquid the stock is; news whose size is unknown comes last. The gap is not tradable; the studies on the Research tab test what is. Paper only: nothing is ordered.</p>`;
    if ((c.moved || []).length) root.insertAdjacentHTML("beforeend", `<div class="section-gap"></div><div class="card"><div class="card-head"><h2>Already moved</h2><span class="sub">news that came during the last session (${esc(c.last_session || "")}) · the open of the next one may already hold it</span></div>${table(ncCols(m), c.moved, "")}</div>`);
    if (c.intraday && (c.intraday.open || c.intraday.closed)) {
      const i = c.intraday;
      root.insertAdjacentHTML("beforeend", `<div class="section-gap"></div><div class="card"><div class="card-head"><h2>Day-1 intraday paper test</h2><span class="sub">lane ${esc(i.lane)} · ${esc(i.status)}</span></div>
        <p class="small">${i.closed} closed, ${i.open} open; average ${fmt.pct(i.avg, 2)} after intraday costs${i.hit != null ? `, hit ${(i.hit * 100).toFixed(0)}%` : ""}.</p>
        ${table([{ h: "Day", f: (r) => esc(String(r.day)) }, { h: "Stock", f: (r) => stockLink(m, r.symbol) }, { h: "Rule", f: (r) => esc(r.rule) },
          { h: "Entry", n: 1, f: (r) => fmt.price(r.entry, m) }, { h: "Exit", n: 1, f: (r) => (r.exit_price ? `${fmt.price(r.exit_price, m)} <span class="small muted">${esc(r.exit_reason || "")}</span>` : "open") },
          { h: "After costs", n: 1, f: (r) => (r.ret == null ? "—" : delta(r.ret, 2)) }], i.recent.slice(0, 12), "None.")}</div>`);
    }
  } catch (e) { box.outerHTML = `<div class="muted small">${esc(e.message || "Could not load.")}</div>`; }
  catLive(root, m);
  const ex = $("#mv-ex", root);
  try {
    const d = await api(`/api/market/${m}/movers-explained`);
    const KIND = { none: "warning", exchange_query: "warning", sector: "neutral", news: "neutral", results: "neutral" };
    const side = (rows) => table([{ h: "Stock", f: (r) => stockLink(m, r.symbol) }, { h: "Day", n: 1, f: (r) => delta(r.ret) },
      { h: "Cause", f: (r) => `<div style="min-width:240px" class="small">${chip(KIND[r.cause] || "neutral", r.cause_label || r.cause)} ${esc(r.cause_text || "")}</div>` }], rows, "None.");
    const wk = (d.weekly || [])[0];
    const c = d.counts || {};
    ex.innerHTML = `<div class="card"><div class="card-head"><h2>Movers explained</h2><span class="sub">${esc(d.as_of)} · top gainers and losers against the index, with the news since the previous session's close</span></div>
      <div class="grid g2"><div>${side(d.gain.slice(0, 12))}</div><div>${side(d.loss.slice(0, 12))}</div></div>
      <p class="explain">${c.news || 0} with company news, ${c.results || 0} results, ${c.exchange_query || 0} exchange queries (no news), ${c.sector || 0} sector moves, ${c.none || 0} with no news found${wk ? `. This week: ${wk.large} large movers, ${wk.no_news} with no news found.` : "."} Company news and results come before a sector move; a sector explains a move only when there is no company item and the stock moved about as much as its industry's median.</p></div>`;
  } catch (e) { ex.innerHTML = `<div class="muted small">${esc(e.message || "")}</div>`; }
}
function ncStat(o) {
  if (!o || !o.n) return "no trades";
  return `n ${o.n}, avg ${fmt.pct(o.avg, 2)}${o.band ? `, luck band ${fmt.pct(o.band[0], 2)} to ${fmt.pct(o.band[2], 2)}` : ""} ${ncVerdict(o.verdict)}`;
}
async function pageNewsCatalysts(root) {
  const m = store.get("r-ncm", "IN");
  root.innerHTML = `<div class="card"><div class="card-head"><h2>News catalysts</h2><span class="sub">${seg("ncm", [["IN", "India"], ["US", "US"]], m)}</span></div>
    <details class="help"><summary>What this is and how to read it</summary><p class="explain">News is read nightly and before the open; every number is checked against the filing text. The study asks what is tradable AFTER the gap (the open already holds the news): buy the day-1 open or close and hold, skip big gaps, and the day-1 run from the open to the close after intraday costs, each against random liquid stocks on the same days (the luck band). The first 60% of the events choose, the last 40% check; fewer than 30 events gives no verdict. The minute-bar rules (opening-range breakout, VWAP hold) need stored 1-minute bars and grow as sessions pass. <b>Nothing here is applied or ordered.</b> Run: <span class="mono">jineeei news-study --market ${m}</span>, <span class="mono">news-intraday-study</span>, <span class="mono">news-minute-study</span>.</p></details></div>
    <div class="section-gap"></div><div id="nc-out"><div class="loading">Loading…</div></div>`;
  onSeg(root, "ncm", (v) => { store.set("r-ncm", v); pageResearch(); });
  const out = $("#nc-out", root);
  let d;
  try { d = await api(`/api/research/news-catalysts/${m}`); } catch (e) { showError(out, e, { title: "No news-catalyst studies yet", retry: () => pageNewsCatalysts(root) }); return; }
  const blocks = [];
  const pr = d.progress;
  if (pr) {
    const pct = pr.total ? Math.round((pr.read / pr.total) * 100) : 0;
    const why = Object.entries(pr.unsized_why || {}).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, v]) => `${esc(k)} (${fmt.num(v)})`).join(" · ");
    blocks.push(`<div class="card"><div class="card-head"><h2>Reading the news backlog</h2><span class="sub">${esc(pr.since)} to now · ${fmt.num(pr.stocks)} stocks (liquid + the next 500) · stored ${esc(String(pr.as_of || "").slice(0, 16).replace("T", " "))}</span></div>
      <p><b>${fmt.num(pr.read)}</b> read · <b>${fmt.num(pr.to_read)}</b> to read of ${fmt.num(pr.total)} items that pass the pre-filter (${pct}%)${pr.nights_left ? `, about ${fmt.num(pr.nights_left)} more nights at ${fmt.num(pr.nightly_batch)} a night` : ""}.</p>
      <div class="bar" style="height:8px;background:var(--line,#ddd);border-radius:4px;overflow:hidden"><div style="width:${pct}%;height:100%;background:var(--accent,#3b82f6)"></div></div>
      <p class="small muted">Found: ${fmt.num(pr.items)} catalysts, ${fmt.num(pr.with_amount)} with an amount, ${fmt.num(pr.sized)} sized, ${fmt.num(pr.unsized)} not sized${pr.amount_unreachable ? `, ${fmt.num(pr.amount_unreachable)} whose PDF could not be read for the amount` : ""}.${why ? ` Not sized because: ${why}.` : ""} News stored ${esc(pr.news_from || "—")} to ${esc(pr.news_to || "—")}${pr.news_from && pr.news_from > pr.since ? " — older news is not stored; run jineeei news-backfill" : ""}. Last read ${esc(String(pr.last_read || "—").slice(0, 16).replace("T", " "))}.</p></div>`);
  } else blocks.push(`<div class="card"><div class="card-head"><h2>Reading the news backlog</h2></div><p class="small muted">The nightly run has not read anything yet. It reads the newest items first, ${m === "IN" ? "and reads the attachment PDF for the amount" : "headline and summary"}; this card then shows read / to read. Run now: <span class="mono">jineeei news-extract --market ${m}</span>.</p></div>`);
  const g = d.study;
  if (g && g.ok) blocks.push(`<div class="card"><div class="card-head"><h2>After the gap</h2><span class="sub">${g.events} events, ${esc(g.window[0])} to ${esc(g.window[1])}</span></div>
    <p class="small">Headline (${esc(g.headline.label)}): ${g.headline.events} events → ${ncVerdict(g.headline.verdict)}</p>
    <p class="small">fit: ${ncStat(g.headline.fit)}<br>check: ${ncStat(g.headline.check)}</p><p class="explain">Median gap ${fmt.pct((g.gap_all || {}).median, 1)}; the gap itself is not tradable.</p></div>`);
  else blocks.push(`<div class="card"><div class="card-head"><h2>After the gap</h2></div><p class="small">${esc(g ? g.reason || "No result." : "Not run yet: it runs after the nightly reading once there are events (jineeei news-study --market " + m + ").")}</p></div>`);
  const i = d.intraday;
  if (i && i.ok) {
    const e = (i.gap_effect || {}).all || {};
    blocks.push(`<div class="card"><div class="card-head"><h2>Day 1 on daily bars (open to close, after intraday costs)</h2><span class="sub">${i.events} events · cost ${(i.cost * 100).toFixed(2)}%</span></div>
      <p class="small">All events: ${ncStat(i.all.oc)}<br>Open to high ${fmt.pct((i.all.oh || {}).avg, 2)} · open to low ${fmt.pct((i.all.ol || {}).avg, 2)} · close vs high ${fmt.pct((i.all.ch || {}).avg, 2)} · days above +3% ${((i.all.p3 || {}).avg * 100 || 0).toFixed(0)}% · above +5% ${((i.all.p5 || {}).avg * 100 || 0).toFixed(0)}%</p>
      <p class="small">Headline cell → ${ncVerdict(i.headline.verdict)} (${i.headline.events} events)</p>
      <p class="small">Does a small gap (below ${((e.check || {}).small_gap * 100 || 2).toFixed(0)}%) run more? ${ncVerdict(e.verdict || "too_few")}</p></div>`);
  } else blocks.push(`<div class="card"><div class="card-head"><h2>Day 1 on daily bars (open to close, after intraday costs)</h2></div><p class="small">${esc(i ? i.reason || "No result." : "Not run yet: it runs after the nightly reading once there are events (jineeei news-intraday-study --market " + m + ").")}</p></div>`);
  const mn = d.minute;
  if (mn && mn.ok) {
    const rows = mn.rules.map((r) => ({ rule: r, label: mn.labels[r], x: ((mn.groups.all || {}).rules || {})[r] }));
    blocks.push(`<div class="card"><div class="card-head"><h2>Minute-bar rules</h2><span class="sub">${mn.events} catalyst days with minute bars</span></div>${table([
      { h: "Rule", f: (r) => `<div style="min-width:260px" class="small">${esc(r.label)}</div>` },
      { h: "Check period", f: (r) => `<span class="small">${ncStat(r.x.check)}</span>` },
      { h: "Versus buying the open", f: (r) => (r.x.check.paired_ci ? `<span class="small">${fmt.pct(r.x.check.paired_avg, 2)} [${fmt.pct(r.x.check.paired_ci[0], 2)}, ${fmt.pct(r.x.check.paired_ci[1], 2)}]</span>` : "—") },
    ], rows, "")}</div>`);
  } else blocks.push(`<div class="card"><div class="card-head"><h2>Minute-bar rules</h2></div><p class="small">${esc(mn ? mn.reason || "No result." : "Not run yet: it needs stored 1-minute bars, which grow as catalyst days pass (jineeei news-minute-study --market " + m + ").")}</p></div>`);
  if (d.paper && (d.paper.open || d.paper.closed)) blocks.push(`<div class="card"><div class="card-head"><h2>Live paper entries</h2><span class="sub">lane ${esc(d.paper.lane)} · ${esc(d.paper.status)}</span></div><pre class="small mono">${esc(d.paper_text || JSON.stringify(d.paper.by_rule, null, 1))}</pre></div>`);
  out.innerHTML = blocks.join('<div class="section-gap"></div>');
}

/* -- Observation tracker (Research > Observation): every candidate watched for 10 sessions with no trade rules ------------ */
const OB_DIMS = [["lane", "Lane"], ["source", "Source"], ["stage", "Stage"], ["eval_band", "Evaluator mark"], ["score_band", "Model score"], ["sector", "Sector"], ["market", "Entered through"]];
const OB_BASIS = { pool: "Whole pool", top10: "Recommended top 10", "pool+top10": "Pool and top 10", signals: "Models' weekly top (history)", baseline: "Random liquid stocks" };
function obQ(o, k) { return o && o[k] != null ? fmt.pct(o[k], 1) : "—"; }
function obCells() {
  return [{ h: "Rows", n: 1, f: (x) => `${fmt.num(x.n)}${x.thin ? ' <span class="chip warning"><i></i>thin</span>' : ""}`, s: (x) => x.n },
    { h: "2-week return after costs (10th · median · 90th)", n: 1, f: (x) => (x.ret10 ? `${obQ(x.ret10, "q10")} · <b>${obQ(x.ret10, "q50")}</b> · ${obQ(x.ret10, "q90")}<div class="small muted">mean ${obQ(x.ret10, "mean")} · up ${x.ret10.share_pos == null ? "—" : fmt.pctPlain(x.ret10.share_pos, 0)}</div>` : "—"), s: (x) => x.ret10 && x.ret10.q50 },
    { h: "Beyond the market (median)", n: 1, f: (x) => (x.ret10_x ? `<b>${obQ(x.ret10_x, "q50")}</b><div class="small muted">mean ${obQ(x.ret10_x, "mean")} · beat it ${x.ret10_x.share_pos == null ? "—" : fmt.pctPlain(x.ret10_x.share_pos, 0)}</div>` : "—"), s: (x) => x.ret10_x && x.ret10_x.q50 },
    { h: "Market, same windows (median)", n: 1, f: (x) => (x.bench10 ? `${obQ(x.bench10, "q50")}<div class="small muted">mean ${obQ(x.bench10, "mean")} · ${fmt.num(x.bench10.n)} of ${fmt.num(x.n)} rows</div>` : "—"), s: (x) => x.bench10 && x.bench10.q50 },
    { h: "Won (+10% before −5%)", n: 1, f: (x) => (x.win_rate == null ? "—" : fmt.pctPlain(x.win_rate, 0)), s: (x) => x.win_rate },
    { h: "Best gain (25th · median · 75th)", n: 1, f: (x) => `${obQ(x.best_gain, "q25")} · <b>${obQ(x.best_gain, "q50")}</b> · ${obQ(x.best_gain, "q75")}`, s: (x) => x.best_gain && x.best_gain.q50 },
    { h: "Worst drop (25th · median · 75th)", n: 1, f: (x) => `${obQ(x.worst_drop, "q25")} · <b>${obQ(x.worst_drop, "q50")}</b> · ${obQ(x.worst_drop, "q75")}`, s: (x) => x.worst_drop && x.worst_drop.q50 },
    { h: "Day 10 (25th · median · 75th)", n: 1, f: (x) => `${obQ(x.ret_d10, "q25")} · <b>${obQ(x.ret_d10, "q50")}</b> · ${obQ(x.ret_d10, "q75")}`, s: (x) => x.ret_d10 && x.ret_d10.q50 },
    { h: "Touched +10%", n: 1, f: (x) => (x.touch_up10 == null ? "—" : fmt.pctPlain(x.touch_up10, 0)), s: (x) => x.touch_up10 },
    { h: "Touched −5%", n: 1, f: (x) => (x.touch_dn5 == null ? "—" : fmt.pctPlain(x.touch_dn5, 0)), s: (x) => x.touch_dn5 }];
}
