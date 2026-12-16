async function pageWorld() {
  const st = wState();
  main().innerHTML = head("Markets", "World indices, how they move together, and whether one market leads another. Daily closes, point in time; every close carries its own time zone.",
    seg("mkt", [["IN", "India"], ["US", "US"], ["WORLD", "World"]], "WORLD")) + '<div class="loading">Loading world markets…</div>';
  onSeg(main(), "mkt", (v) => { location.hash = `#/markets/${v}`; });
  const cat = await api("/api/world/catalog");
  if (!cat.has_data) {
    $(".loading").outerHTML = `<div class="card"><div class="card-head"><h2>No world data yet</h2></div>
      <p class="explain">Run the world collector once (it loads about 10 years of history for 19 series), then reload.</p>
      <button class="btn sm" data-job="world">Run world collector</button></div>`;
    $$("[data-job]").forEach((b) => b.addEventListener("click", async () => { b.disabled = true; try { await api("/api/jobs/world", { method: "POST" }); toast("Started: see Data > Jobs; reload when it finishes", "positive"); } catch (e) { toast(e.message || "Couldn't start"); b.disabled = false; } }));
    return;
  }
  const by = Object.fromEntries(cat.series.map((s) => [s.key, s]));
  $(".loading").outerHTML = `<div id="w-card"></div><div class="section-gap"></div><div class="card" id="w-chart"></div><div class="section-gap"></div>
    <div class="card" id="w-corr"></div><div class="section-gap"></div><div class="card" id="w-roll"></div><div class="section-gap"></div><div class="card" id="w-dec"></div>`;
  const chips = (sel, picked, name) => cat.series.map((s) => `<label class="chip neutral" style="cursor:pointer"><input type="checkbox" data-${name}="${s.key}" ${picked.includes(s.key) ? "checked" : ""}>
    <span title="${esc(s.name)}: closes ${esc(s.close_time)} ${esc(s.tz)}${s.stand_in ? " (stand-in data)" : ""}${s.stale ? " (stale)" : ""}">${esc(WSHORT[s.key] || s.key)}${s.stale ? " ⚠" : ""}</span></label>`).join("");
  const opts = (sel) => cat.series.map((s) => `<option value="${s.key}" ${s.key === sel ? "selected" : ""}>${esc(s.name)}</option>`).join("");

  // ---- the chart
  const chartCard = $("#w-chart");
  chartCard.innerHTML = `<div class="card-head"><h2>World indices</h2><span class="sub">pick any series · gaps are days a market was shut</span></div>
    <div class="wrow">
      ${seg("wview", [["rebased", "Rebased to 100"], ["pct", "% change"], ["ratio", "Ratio"]], st.view)}
      ${seg("wrange", cat.ranges.map((r) => [r, r]), st.range)}
      <label class="small"><input type="checkbox" id="w-log" ${st.log ? "checked" : ""}> Log scale</label>
    </div>
    <div id="w-pick" class="wrow tight">${chips("keys", st.keys, "wk")}</div>
    <div id="w-ratio" class="wrow hidden">
      <select id="w-num">${opts(st.num)}</select> <span class="muted">÷</span> <select id="w-den">${opts(st.den)}</select>
      <label class="small"><input type="checkbox" id="w-rebase" ${st.rebase ? "checked" : ""}> start at 100</label>
      ${cat.presets.map((p, i) => `<button class="btn sm" data-preset="${i}">${esc(p.label)}</button>`).join("")}
    </div>
    <div id="w-ch"></div><div id="w-chnote" class="explain small"></div>`;
  async function drawChart() {
    wSave(st);
    $("#w-ratio").classList.toggle("hidden", st.view !== "ratio");
    $("#w-pick").classList.toggle("hidden", st.view === "ratio");
    $("#w-log").disabled = st.view === "pct";
    const q = new URLSearchParams({ keys: st.keys.join(","), range: st.range, view: st.view, log: st.log && st.view !== "pct", rebase: st.rebase });
    if (st.view === "ratio") { q.set("num", st.num); q.set("den", st.den); }
    let d;
    try { d = await api(`/api/world/chart?${q}`); } catch (e) { $("#w-ch").innerHTML = `<div class="muted small">${esc(e.message || "Couldn't load the chart")}</div>`; return; }
    if (!d.dates.length) { $("#w-ch").innerHTML = '<div class="muted small">Pick at least one series with stored data.</div>'; $("#w-chnote").textContent = d.note || ""; return; }
    const ser = d.series.map((s) => ({ name: s.name, color: wColor(s.key, st.view === "ratio" ? [s.key] : st.keys), values: s.values, raw: s.raw, chg: s.chg, kind: s.kind, unit: s.unit, tip: s.tip }));
    const yf = st.view === "pct" ? (v) => `${v > 0 ? "+" : ""}${v.toFixed(0)}${ser[0].unit === "pp" ? " pp" : "%"}` : (v) => wNum.format(v);
    lineChart($("#w-ch"), { dates: d.dates, series: ser, height: 300, yFmt: yf, log: d.log, baseline: st.view === "pct" ? 0 : undefined,
      tipRows: (i) => ser.map((s) => {
        const main = s.values[i];
        if (main == null) return `<div class="r"><span><i style="background:${s.color}"></i>${esc(s.name)}</span><b class="muted">shut</b></div>`;
        const shown = st.view === "rebased" ? `${wNum.format(s.raw[i])} · ${main.toFixed(1)}` : st.view === "pct" ? `${wNum.format(s.raw[i])} · ${yf(main)}` : wNum.format(s.raw[i]);
        let h = `<div class="r"><span><i style="background:${s.color}"></i>${esc(s.name)}</span><b>${shown} ${s.kind === "yield" ? wChg(s.chg[i], "yield") : delta(s.chg[i], 2)}</b></div>`;
        (s.tip || []).forEach((t, k) => { h += `<div class="r small"><span class="muted">${esc(t.name)}</span><b>${t.raw[i] == null ? "shut" : wNum.format(t.raw[i])} ${t.raw[i] == null ? "" : wChg(t.chg[i], "")}</b></div>`; });
        return h;
      }).join("") });
    const stale = d.series.filter((s) => s.stale).map((s) => s.name);
    $("#w-chnote").innerHTML = [
      d.base_date ? `Rebased on ${fmt.date(d.base_date)}, the first day every chosen series has a close.` : "",
      d.note ? esc(d.note) : "", stale.length ? `Stale (no recent close): ${esc(stale.join(", "))}.` : "",
      st.view === "ratio" ? "A ratio is drawn only on days both series have a close; a day either market was shut is a gap." : "A holiday is a gap, never a zero return: the change after one spans both days.",
    ].filter(Boolean).join(" ");
  }
  onSeg(chartCard, "wview", (v) => { st.view = v; $$('[data-seg="wview"] button', chartCard).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); drawChart(); });
  onSeg(chartCard, "wrange", (v) => { st.range = v; $$('[data-seg="wrange"] button', chartCard).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); drawChart(); });
  $("#w-log").addEventListener("change", (e) => { st.log = e.target.checked; drawChart(); });
  $$("[data-wk]", chartCard).forEach((c) => c.addEventListener("change", () => {
    const k = c.dataset.wk;
    if (c.checked) { if (st.keys.length >= 8) { c.checked = false; toast("Up to 8 series at a time"); return; } st.keys.push(k); } else st.keys = st.keys.filter((x) => x !== k);
    drawChart();
  }));
  $("#w-num").addEventListener("change", (e) => { st.num = e.target.value; drawChart(); });
  $("#w-den").addEventListener("change", (e) => { st.den = e.target.value; drawChart(); });
  $("#w-rebase").addEventListener("change", (e) => { st.rebase = e.target.checked; drawChart(); });
  $$("[data-preset]", chartCard).forEach((b) => b.addEventListener("click", () => {
    const p = cat.presets[+b.dataset.preset]; st.view = "ratio"; st.num = p.num; st.den = p.den; $("#w-num").value = p.num; $("#w-den").value = p.den;
    $$('[data-seg="wview"] button', chartCard).forEach((x) => x.classList.toggle("on", x.dataset.v === "ratio")); drawChart();
  }));

  // ---- correlations: same date and aligned, side by side
  const corrCard = $("#w-corr");
  corrCard.innerHTML = `<div class="card-head"><h2>Correlations</h2><span class="sub">returns over the chosen window · same date vs aligned to the Indian clock</span></div>
    <div class="wrow">
      ${seg("cwin", cat.windows.map((r) => [r, r]), st.cwin)} ${seg("cfreq", [["daily", "Daily"], ["weekly", "Weekly"], ["monthly", "Monthly"]], st.cfreq)}</div>
    <div id="c-pick" class="wrow tight">${chips("ckeys", st.ckeys, "ck")}</div>
    <div id="c-body"><div class="loading">Loading…</div></div>`;
  const heat = (m, keys, other, nn, title) => {
    const cell = (v) => v == null ? '<td class="hm none">—</td>' : `<td class="hm" style="background:color-mix(in srgb, var(${v >= 0 ? "--s1" : "--s2"}) ${Math.round(Math.min(1, Math.abs(v)) * 85)}%, var(--surface))">${v.toFixed(2)}</td>`;
    return `<div class="hm-wrap"><h3 class="small">${esc(title)}</h3><table class="hm-table"><thead><tr><th></th>${keys.map((k) => `<th>${esc(WSHORT[k] || k)}</th>`).join("")}</tr></thead><tbody>
      ${m.map((row, i) => `<tr><th>${esc(WSHORT[keys[i]] || keys[i])}</th>${row.map((v, j) => cell(v).replace("<td ", `<td title="${esc(by[keys[i]].name)} × ${esc(by[keys[j]].name)}: ${v == null ? "not enough data" : v.toFixed(2)} (n=${nn[i][j]})${other[i][j] == null ? "" : ` · other view ${other[i][j].toFixed(2)}`}" `)).join("")}</tr>`).join("")}</tbody></table></div>`;
  };
  async function drawCorr() {
    wSave(st);
    if (st.ckeys.length < 2) { $("#c-body").innerHTML = '<div class="muted small">Pick at least two series.</div>'; return; }
    let d;
    try { d = await api(`/api/world/correlations?${new URLSearchParams({ keys: st.ckeys.join(","), window: st.cwin, freq: st.cfreq })}`); } catch (e) { $("#c-body").innerHTML = `<div class="muted small">${esc(e.message || "Couldn't load")}</div>`; return; }
    if (d.empty || !d.keys.length) { $("#c-body").innerHTML = `<div class="muted small">${esc(d.empty || "Not enough data yet.")}</div>`; return; }
    $("#c-body").innerHTML = `<div class="hm-grid${d.keys.length > 7 ? " wide" : ""}">${heat(d.same, d.keys, d.aligned, d.n_same, "Same date")}${heat(d.aligned, d.keys, d.same, d.n_aligned, "Aligned (Indian day ↔ the session that had already closed)")}</div>
      <div class="legend" style="margin-top:8px"><span><i style="background:${cssVar("--s1")};height:8px"></i>move together (+1)</span><span><i style="background:${cssVar("--s2")};height:8px"></i>move opposite (−1)</span><span class="muted">${esc(d.start)} to ${esc(d.end)}</span></div>
      <p class="explain">${esc(d.note)}</p>`;
  }
  onSeg(corrCard, "cwin", (v) => { st.cwin = v; $$('[data-seg="cwin"] button', corrCard).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); drawCorr(); });
  onSeg(corrCard, "cfreq", (v) => { st.cfreq = v; $$('[data-seg="cfreq"] button', corrCard).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); drawCorr(); });
  $$("[data-ck]", corrCard).forEach((c) => c.addEventListener("change", () => { const k = c.dataset.ck; st.ckeys = c.checked ? [...st.ckeys, k] : st.ckeys.filter((x) => x !== k); drawCorr(); }));

  // ---- rolling correlation with regime shading
  const rollCard = $("#w-roll");
  rollCard.innerHTML = `<div class="card-head"><h2>Rolling ${cat.rolling_days}-day correlation</h2><span class="sub">one pair · shaded where the VIX is in its top third or the S&P 500 is over 10% below its high</span></div>
    <div class="wrow"><select id="r-a">${opts(st.ra)}</select><span class="muted">vs</span><select id="r-b">${opts(st.rb)}</select>
      ${seg("rbasis", [["aligned", "Aligned"], ["same", "Same date"]], st.rbasis)} ${seg("rspan", cat.ranges.filter((r) => ["1Y", "3Y", "5Y", "10Y"].includes(r)).map((r) => [r, r]), st.rspan)}</div>
    <div id="r-ch"></div><div id="r-note" class="explain small"></div>`;
  async function drawRoll() {
    wSave(st);
    let d;
    try { d = await api(`/api/world/rolling?${new URLSearchParams({ a: st.ra, b: st.rb, window: cat.rolling_days, span: st.rspan, basis: st.rbasis })}`); } catch (e) { $("#r-ch").innerHTML = `<div class="muted small">${esc(e.message || "Couldn't load")}</div>`; return; }
    if (!d.dates.length) { $("#r-ch").innerHTML = `<div class="muted small">${esc(d.empty || "Not enough overlapping days yet.")}</div>`; $("#r-note").textContent = ""; return; }
    const idx = (iso) => d.dates.indexOf(iso);
    const band = (runs, color, opacity, hatch) => runs.map(([a, b]) => ({ from: Math.max(0, idx(a)), to: Math.max(0, idx(b)), color, opacity, hatch }));
    const shade = [...band(d.shade.vix, cssVar("--s2"), 0.16, false), ...band(d.shade.drawdown, null, 1, true)];
    lineChart($("#r-ch"), { dates: d.dates, series: [{ name: `${d.names[0]} vs ${d.names[1]}`, color: cssVar("--s1"), values: d.corr }], height: 240, baseline: 0, shade,
      yFmt: (v) => v.toFixed(1), tipFmt: (v) => v == null ? "—" : v.toFixed(2) });
    const s = d.stats || {};
    const m = (v) => v == null ? "—" : v.toFixed(2);
    $("#r-note").innerHTML = `<span class="legend"><span><i style="background:${cssVar("--s2")};opacity:.5;height:8px"></i>VIX in its top third${s.vix_cut ? ` (≥ ${s.vix_cut.toFixed(1)})` : ""}</span><span><i style="background:repeating-linear-gradient(45deg,${cssVar("--muted")} 0 2px,transparent 2px 5px);height:8px"></i>S&amp;P 500 more than 10% below its high</span></span><br>
      Average correlation: VIX calm ${m(s.vix_mean_out)} vs VIX high ${m(s.vix_mean_in)} · no drawdown ${m(s.drawdown_mean_out)} vs in drawdown ${m(s.drawdown_mean_in)}. ${d.basis === "aligned" ? "Aligned: each Indian day is paired with the session that had already closed." : "Same date: India is paired with a US day that closes after India has shut."}`;
  }
  $("#r-a").addEventListener("change", (e) => { st.ra = e.target.value; drawRoll(); });
  $("#r-b").addEventListener("change", (e) => { st.rb = e.target.value; drawRoll(); });
  onSeg(rollCard, "rbasis", (v) => { st.rbasis = v; $$('[data-seg="rbasis"] button', rollCard).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); drawRoll(); });
  onSeg(rollCard, "rspan", (v) => { st.rspan = v; $$('[data-seg="rspan"] button', rollCard).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); drawRoll(); });

  drawChart(); drawCorr(); drawRoll();
  worldDecoupling($("#w-dec"));
  worldLeadlagCard($("#w-card"));
}

async function worldDecoupling(card) {
  card.innerHTML = '<div class="card-head"><h2>Decoupling: NIFTY 50 vs S&amp;P 500</h2><span class="sub">months and quarters they moved in opposite directions</span></div><div class="loading">Loading…</div>';
  let d;
  try { d = await api("/api/world/decoupling"); } catch (e) { $(".loading", card).textContent = e.message || "Couldn't load"; return; }
  const parts = Object.entries(d.windows || {});
  if (!parts.length) { $(".loading", card).outerHTML = `<div class="muted small">${esc(d.note || "Not enough data yet.")}</div>`; return; }
  const flow = (w) => w.fii_net_cr == null ? `<span class="muted" title="${(w.flow_coverage * 100).toFixed(0)}% of the sessions have a stored flow">no flow stored</span>` : `${fmt.num(w.fii_net_cr)} cr`;
  const dir = (w) => `${w.ret_a > 0 ? "India up" : "India down"}, ${w.ret_b > 0 ? "US up" : "US down"}`;
  $(".loading", card).outerHTML = parts.map(([name, p]) => `<h3 class="small" style="margin:10px 0 4px">${name === "1M" ? "Calendar months" : "Calendar quarters"}: ${p.opposite} of ${p.windows} moved in opposite directions${p.share == null ? "" : ` (${(p.share * 100).toFixed(0)}%)`}</h3>
    ${table([
      { h: "Period", f: (w) => `${fmt.date(w.start)} → ${fmt.date(w.end)}` },
      { h: "What happened", f: (w) => dir(w) },
      { h: "NIFTY 50", n: 1, f: (w) => delta(w.ret_a, 1) },
      { h: "S&P 500", n: 1, f: (w) => delta(w.ret_b, 1) },
      { h: "FII net", n: 1, f: flow },
      { h: "DII net", n: 1, f: (w) => w.dii_net_cr == null ? '<span class="muted">—</span>' : `${fmt.num(w.dii_net_cr)} cr` },
    ], p.rows.slice(0, 24), "No months moved in opposite directions by enough.")}
    <p class="explain small">${p.flow_windows ? `Average FII net: ${p.fii_mean_opposite == null ? "—" : fmt.num(p.fii_mean_opposite) + " cr"} in the opposite-direction windows vs ${p.fii_mean_other == null ? "—" : fmt.num(p.fii_mean_other) + " cr"} in the others (${p.flow_windows} windows with a stored flow).` : "No window has a stored FII figure yet."}</p>`).join("")
    + `<p class="explain">Both must have moved at least ${(d.min_move * 100).toFixed(0)}% for a window to count. ${esc(d.note)}</p>`;
}

async function worldLeadlagCard(card) {
  card.innerHTML = '<div class="card"><div class="card-head"><h2>Tomorrow / next week</h2></div><div class="loading">Loading…</div></div>';
  let d;
  try { d = await api("/api/world/leadlag"); } catch (e) { $(".loading", card).textContent = e.message || "Couldn't load"; return; }
  const tag = d.lane.experimental ? chip("warning", `experimental · lane ${d.lane.id} not approved`) : chip("good", `lane ${d.lane.id}: ${d.lane.status}`);
  const runBtn = '<button class="btn sm" data-job="world-study">Run the study (≈5 min)</button>';
  let body;
  if (!d.has_run) body = `<p class="explain">${esc(d.message || "")}</p>${runBtn}`;
  else {
    const pass = (d.passing || []).map((p) => {
      const live = p.live;
      const waiting = p.scored && p.scored.source === "waiting";
      const dirTxt = waiting ? `waiting for the ${esc(p.scored.waiting_for.map((k) => k.toUpperCase()).join(", "))} close` : live ? `${live.direction === "up" ? "▲ up" : "▼ down"}${p.is_prob ? ` (${((0.5 + live.signal) * 100).toFixed(0)}% chance up)` : ` (${fmt.pct(live.signal, 2)} expected)`}` : "no prediction yet";
      return `<tr><td>${esc(p.when)}</td><td>${esc(p.target.split(":")[0].toUpperCase())}: ${esc(p.label)}<div class="muted small">${esc(p.model)}${live && live.stale ? " · inputs stale" : ""}${live && live.asia_gap_missing ? " · Asia's open not stored yet, treated as neutral" : ""}${live && (live.inputs_pending || []).length ? ` · ${esc(live.inputs_pending.map((k) => k.toUpperCase()).join(", "))} close not in yet, treated as neutral` : ""}${waiting ? ` · scored ${esc(fmt.date(p.scored.as_of))} on closes through ${esc(fmt.date(p.scored.closes_through))} · model fitted ${esc(fmt.date(p.scored.fit_date))}` : ""}</div></td>
        <td><b>${dirTxt}</b>${p.scored && !waiting ? `<div class="muted small">for ${esc(fmt.date(live.for_date))} · scored ${esc(fmt.date(p.scored.as_of))}${p.scored.closes_through ? ` on closes through ${esc(fmt.date(p.scored.closes_through))}` : ""} · model fitted ${esc(fmt.date(p.scored.fit_date))}${p.scored.source === "study" ? " (study run, no nightly score yet)" : ""}</div>` : ""}</td><td class="num">${(p.hit * 100).toFixed(1)}% <span class="muted small">(+${(p.edge * 100).toFixed(1)} pp vs best baseline)</span></td>
        <td class="num">${p.ic == null ? "—" : p.ic.toFixed(2)}</td><td class="num">${fmt.pct(p.avg_trade, 2)}</td><td class="num">${p.independent}</td>
        <td class="small">${(p.calibration || []).map((b) => `${(b.up_rate * 100).toFixed(0)}%`).join(" · ")}</td></tr>`;
    }).join("");
    const cand = (d.candidates || []).map((c) => `<tr><td>${esc(c.target)}</td><td>${esc(c.model)}</td><td class="num">${(c.hit * 100).toFixed(1)}%</td><td class="num">${(c.edge * 100).toFixed(1)} pp</td><td>${esc(c.why)}</td></tr>`).join("");
    const inv = Object.entries((d.inverse || {}).periods || {}).map(([k, p]) => {
      const c = p.corr || {}, a = p.us_strong_vs_weak;
      return `<li>${k === "1M" ? "Months" : "Quarters"} (${p.n}): India vs US correlation ${c.value == null ? "—" : c.value.toFixed(2)} (luck up to ${c.luck_upper == null ? "—" : c.luck_upper.toFixed(2)})` +
        (a ? `; after a strong US ${k === "1M" ? "month" : "quarter"} India next ${fmt.pct(a.strong_mean, 1)} vs ${fmt.pct(a.weak_mean, 1)} after a weak one (luck ${fmt.pct(a.luck[0], 1)} to ${fmt.pct(a.luck[1], 1)}) → ${a.inverse ? "inverse effect found" : a.positive ? "positive effect found" : "inside the luck band"}` : "") +
        ` · ${esc(p.why)}</li>`;
    }).join("");
    body = `<p class="small muted">Study run ${esc((d.run.stored_at || "").slice(0, 16).replace("T", " "))}, data ${esc((d.run.window || []).join(" to "))}. Check period = the last ${Math.round((1 - d.run.config.fit_share) * 100)}% of dates, walk-forward; luck band = ${d.run.config.random_draws} shuffles, best of all models. It never changes a trade.</p>
      ${pass ? `<div style="overflow-x:auto"><table><thead><tr><th>When</th><th>Target / model</th><th>Prediction</th><th class="num">Check hit rate</th><th class="num">IC</th><th class="num">Avg trade after costs</th><th class="num">Events</th><th>Calibration (up-rate by fifth)</th></tr></thead><tbody>${pass}</tbody></table></div>`
        : `<p class="explain"><b>No model passes the luck band after costs.</b> Nothing here is a signal. The closest candidates:</p>
          <div style="overflow-x:auto"><table><thead><tr><th>Target</th><th>Model</th><th class="num">Hit rate</th><th class="num">Edge vs best baseline</th><th>Why not</th></tr></thead><tbody>${cand}</tbody></table></div>`}
      ${inv ? `<h3 class="small" style="margin:12px 0 4px">Does a strong US month predict a weak India month?</h3><ul class="small">${inv}</ul>` : ""}
      <ul class="small muted">${(d.notes || []).map((n) => `<li>${esc(n)}</li>`).join("")}</ul>${runBtn}`;
  }
  card.innerHTML = `<div class="card"><div class="card-head"><h2>Tomorrow / next week</h2><span class="sub">${tag}</span></div>${body}</div>`;
  $$("[data-job]", card).forEach((b) => b.addEventListener("click", async () => { b.disabled = true; try { await api(`/api/jobs/${b.dataset.job}`, { method: "POST" }); toast("Started: see Data > Jobs; reload when it finishes", "positive"); } catch (e) { toast(e.message || "Couldn't start"); b.disabled = false; } }));
}

