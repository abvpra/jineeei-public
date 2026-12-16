async function pageStock(m = store.get("market", "IN"), sym = "", tab = "") {
  m = (m || "IN").toUpperCase();
  let range = store.get("stock-range", "6M");
  if (!RANGES.some(([v]) => v === range)) range = "6M";
  const mode = store.get("stock-mode", "adj");
  main().innerHTML = head("Stock", "Prices adjusted for splits and bonuses, recent growth against the market, liquidity, news and a measured range of outcomes.",
    seg("mkt", [["IN", "India"], ["US", "US"]], m)) + `
    <div class="card" data-card="controls"><div class="controls">
      <div class="field search">Symbol or company<input type="text" id="q" autocomplete="off" placeholder="e.g. ${m === "IN" ? "RELIANCE" : "AAPL"}" value="${esc(sym)}"><div class="suggest hidden" id="sug"></div></div>
      <div class="field">Range${seg("rng", RANGES, range)}</div>
      <div class="field ${range === "1D" ? "hidden" : ""}">Prices${seg("mode", [["adj", "Adjusted"], ["raw", "As traded"]], mode)}</div>
    </div><div id="popular" class="small muted" style="margin-top:10px"></div></div>
    <div class="section-gap"></div><div id="stock-body"></div>`;
  onSeg(main(), "mkt", (v) => { store.set("market", v); location.hash = `#/stock/${v}`; });
  onSeg(main(), "rng", (v) => { store.set("stock-range", v); pageStock(m, sym, tab); });
  onSeg(main(), "mode", (v) => { store.set("stock-mode", v); pageStock(m, sym); });
  const q = $("#q"), sug = $("#sug");
  let timer, items = [], sel = -1;
  const show = () => {
    sug.innerHTML = items.length ? items.map((it, i) => `<div data-s="${esc(it.symbol)}" class="${i === sel ? "on" : ""}"><b>${esc(it.symbol)}</b><span class="muted small">${esc((it.name || "").slice(0, 34))}${it.liq_rank ? ` · #${it.liq_rank}` : ""}</span></div>`).join("")
      : (q.value.trim() ? '<div class="muted small">No matching stock.</div>' : "");
    sug.classList.toggle("hidden", !q.value.trim());
    $$("div[data-s]", sug).forEach((d) => d.addEventListener("mousedown", () => { location.hash = `#/stock/${m}/${encodeURIComponent(d.dataset.s)}`; }));
  };
  q.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      try { items = q.value.trim() ? await api(`/api/symbols/${m}?q=${encodeURIComponent(q.value)}`) : []; }
      catch (e) { items = []; sug.innerHTML = `<div class="err small">${esc(e.message)}</div>`; sug.classList.remove("hidden"); return; }
      sel = -1; show();
    }, 150);
  });
  q.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { sel = Math.min(items.length - 1, sel + 1); show(); e.preventDefault(); }
    if (e.key === "ArrowUp") { sel = Math.max(0, sel - 1); show(); e.preventDefault(); }
    if (e.key === "Enter") { const it = items[Math.max(0, sel)]; const s = it ? it.symbol : q.value.trim().toUpperCase(); if (s) location.hash = `#/stock/${m}/${encodeURIComponent(s)}`; }
  });
  q.addEventListener("blur", () => setTimeout(() => sug.classList.add("hidden"), 150));
  api(`/api/symbols/${m}?q=`).then((top) => {
    $("#popular").innerHTML = top.length ? "Most liquid: " + top.slice(0, 12).map((t) => stockLink(m, t.symbol)).join(" · ") : "";
  }).catch(() => {});
  const body = $("#stock-body");
  if (!sym) { body.innerHTML = '<div class="muted">Pick a stock to see its chart.</div>'; return; }
  const tabs = `<div class="tabs">${[["", "Overview"], ["marks", "Marks"], ["ranking", "Ranking"], ["chat", "Chat"]].map(([t, l]) =>
    `<a href="#/stock/${m}/${encodeURIComponent(sym)}${t ? "/" + t : ""}" class="${t === tab ? "on" : ""}">${l}</a>`).join("")}</div>`;
  if (tab === "chat") {
    body.innerHTML = tabs + '<div id="chat-body"></div>';
    $$('.controls .field', main()).slice(1).forEach((f) => f.classList.add("hidden"));
    renderStockChat(m, sym, $("#chat-body"));
    return;
  }
  if (tab === "ranking") {
    body.innerHTML = tabs + '<div id="rank-body"></div>';
    $$('.controls .field', main()).slice(1).forEach((f) => f.classList.add("hidden"));
    renderStockRanking(m, sym, $("#rank-body"));
    return;
  }
  if (tab === "marks") {
    body.innerHTML = tabs + '<div id="marks-body"></div>';
    $$('.controls .field', main()).slice(1).forEach((f) => f.classList.add("hidden"));
    renderStockMarks(m, sym, $("#marks-body"));
    return;
  }
  body.innerHTML = '<div class="loading">Loading prices…</div>';
  const years = range === "MAX" ? 30 : range === "5Y" ? 5 : range === "2Y" ? 2 : 1;
  let d;
  try { d = await api(`/api/stock/${m}/${encodeURIComponent(sym)}?years=${years}`); }
  catch (e) { showError(body, e, { retry: () => pageStock(m, sym) }); return; }
  let bars = d.bars;
  const lastIso = bars.length ? bars.at(-1)[0] : d.last_session;
  if (range !== "1D" && bars.length) { const cut = rangeStart(range, lastIso); bars = bars.filter((b) => b[0] >= cut); }
  if (mode === "raw") bars = bars.map((b) => { const f = b[4] ? b[7] / b[4] : 1; return [b[0], b[1] && b[1] * f, b[2] && b[2] * f, b[3] && b[3] * f, b[7], b[5], b[6], b[7]]; });
  const st = d.stats, inf = d.info, rk = d.risk || {};
  const stale = d.stale_days != null && d.stale_days > 5;
  body.innerHTML = tabs + `
    ${stale ? `<div class="banner warning"><div class="ico">!</div><div><b>No trades since ${fmt.date(lastIso)}</b>The market's last session is ${fmt.date(d.last_session)}. The stock may be suspended, renamed or delisted; figures below end on its last trading day.</div></div><div class="section-gap"></div>` : ""}
    <div class="card" data-card="header">
      <div class="card-head"><div><h2>${esc(inf.symbol)} <span class="ink2">· ${esc(inf.name || "")}</span></h2>
        <div class="small muted">${[inf.asset_type, inf.industry, inf.exchange, inf.series && `series ${inf.series}`, inf.isin, inf.listed_on && `listed ${fmt.date(inf.listed_on)}`].filter(Boolean).map(esc).join(" · ")}</div></div>
        ${d.liq_rank ? chip("good", `#${d.liq_rank} in ${m}_LIQ`) : chip("neutral", "not in liquid universe")}
        ${d.listing ? chip("info", `Listed ${d.listing.age} sessions ago${d.listing.near_high_l != null ? ` · ${(d.listing.near_high_l * 100).toFixed(0)}% of its high since listing` : ""}${d.listing.lockups.length ? ` · lock-up ${fmt.date(d.listing.lockups[0].date)}${d.listing.lockups[0].estimated ? " (est.)" : ""}` : ""}`) : ""}</div>
      <div class="grid g4">
        <div class="tile" id="stk-live"><div class="label">Last close · ${fmt.date(lastIso)}</div><div class="value">${fmt.price(st.last, m)}</div><div class="meta">${delta(st.chg_1d, 2)} on the day</div></div>
        <div class="tile"><div class="label">52-week range</div><div class="value sm num">${fmt.price(st.low_52w, m)} – ${fmt.price(st.high_52w, m)}</div>
          <div class="meta">${st.high_52w && st.last ? fmt.pct(st.last / st.high_52w - 1) + " from the high" : ""}</div></div>
        <div class="tile"><div class="label">Volatility (annualised)</div><div class="value sm">${fmt.pctPlain(rk.vol_20d)} <span class="muted small">last 20 days</span></div><div class="meta">${fmt.pctPlain(rk.vol_1y)} over 1 year · beta ${rk.beta_1y == null ? "—" : rk.beta_1y.toFixed(2)}</div></div>
        <div class="tile"><div class="label">Avg daily turnover (20d)</div><div class="value">${fmt.money(st.avg_turnover_20d, m)}</div><div class="meta">${fmt.compact(st.avg_volume_20d)} shares · max fall in 1y ${fmt.pct(rk.max_dd_1y, 0)}</div></div>
      </div>
      <div class="section-gap"></div>
      <div id="ch-main"></div>
      <p class="explain" id="ch-note">${range === "1D" ? "" : mode === "adj" ? "Adjusted: earlier prices are scaled for splits and bonuses so the chart has no artificial jumps." : "As traded: the prices printed on each day. Splits and bonuses appear as sudden drops."}</p>
    </div>
    <div id="stk-pred" data-card="forecasts"></div>
    <div class="section-gap"></div>
    <div class="card" data-card="fund"><div class="card-head"><h2>Results &amp; valuation</h2><span class="sub">last 8 quarters · results against the share price · P/E · EPS · against peers</span></div><div id="fund"><div class="loading">Loading…</div></div></div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card" data-card="perf"><div class="card-head"><h2>Recent growth</h2><span class="sub">vs ${m === "IN" ? "NIFTY 100" : "SPY"} and the liquid universe</span></div><div id="perf"></div></div>
      <div class="card" data-card="liq"><div class="card-head"><h2>Liquidity · is money coming in?</h2><span class="sub">daily traded value</span></div><div id="liq"></div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card" data-card="outlook"><div class="card-head"><h2>Range of outcomes</h2><span class="sub">how far the price may move · not a forecast of direction</span></div><div id="outlook"></div></div>
    <div class="section-gap"></div>
    <div class="grid ${m === "US" ? "g2" : ""}">
      <div class="card" data-card="news"><div class="card-head"><h2>${m === "IN" ? "Company filings" : "News"} and the market's reaction</h2><span class="sub" id="news-src"></span></div><div id="news"><div class="loading">Loading…</div></div></div>
      ${m === "US" ? '<div class="card" data-card="analysts"><div class="card-head"><h2>Analyst consensus</h2><span class="sub">Alpha Vantage · cached 7 days</span></div><div id="analysts"><div class="loading">Loading…</div></div></div>' : ""}
    </div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card" data-card="unusual"><div class="card-head"><h2>Unusual days</h2><span class="sub">last 6 months · moves ≥2.5× its usual size or volume ≥3× average</span></div><div id="unusual"></div></div>
      <div class="card" data-card="actions"><div class="card-head"><h2>Corporate actions</h2><span class="sub">${m === "IN" ? "from NSE announcements" : "applied via Alpaca's adjusted prices"}</span></div>
        ${table([
          { h: "Ex-date", f: (r) => fmt.date(r.ex_date) },
          { h: "Type", f: (r) => esc(r.kind) },
          { h: "Price factor", n: 1, f: (r) => r.factor == null ? "—" : (+r.factor).toFixed(4) },
          { h: "Announcement", f: (r) => `<span class="small ink2">${esc(r.subject)}</span>` },
        ], d.actions.slice(0, 12), m === "IN" ? "None recorded." : "US corporate actions aren't stored separately.")}
        <h3 class="sub-h" data-card="results_history">Quarterly results release dates · last 8 quarters</h3>
        ${d.results_dates && d.results_dates.upcoming ? `<p class="small" style="margin:0 0 6px">Next results: <b>${fmt.date(d.results_dates.upcoming.date)}</b> <span class="muted">(${esc(d.results_dates.upcoming.source === "notice" ? "board-meeting notice" : d.results_dates.upcoming.source)})</span></p>` : ""}
        ${table([
          { h: "Quarter ended", f: (r) => fmt.date(r.period_end) },
          { h: "Released", f: (r) => `${fmt.date(r.released)}${r.real ? "" : ` ${chip("warning", "estimated")}`}` },
          { h: "Profit q/q · y/y", n: 1, f: (r) => `${growthCell(r.qoq, r.qoq_why, r.margin_chg_qoq)} <span class="muted">·</span> ${growthCell(r.yoy, r.yoy_why, r.margin_chg_yoy)}` },
          { h: "Run-up 10 · 5", n: 1, f: (r) => `${delta(r.runup_10, 1)} <span class="muted">·</span> ${delta(r.runup_5, 1)}` },
          { h: "Drift 5 · 20", n: 1, f: (r) => `${delta(r.drift_5, 1)} <span class="muted">·</span> ${delta(r.drift_20, 1)}` },
          { h: "Reaction", n: 1, f: (r) => r.react == null ? '<span class="muted">—</span>' : `${delta(r.react, 1)} <span class="small muted">${fmt.x(r.react_vol)}</span>` },
        ], (d.results_dates && d.results_dates.quarters) || [], "No quarterly results stored yet (Fundamentals job).")}
        ${resultsSummaryLine(d.results_dates && d.results_dates.summary)}
        <p class="explain">Released = the results filing date. “Estimated” means no filing date is stored, so the SEBI deadline (India) or 45/75 days after the quarter (US) is shown. Reaction = close the day before release → first close after it, with volume ÷ 20-day average.</p></div>
    </div>
    ${m === "IN" ? '<div class="section-gap"></div><div class="card" data-card="delivery"><div class="card-head"><h2>Delivery %</h2><span class="sub">share of traded quantity actually delivered (bought to hold, not intraday)</span></div><div id="ch-deliv"></div></div>' : ""}`;

  // main chart
  if (range === "1D") renderIntraday(m, sym, d);
  else if (bars.length) candleChart($("#ch-main"), { bars, market: m });
  else $("#ch-main").innerHTML = '<div class="muted">No prices in this range.</div>';
  renderFundamentals(m, sym);
  loadStockPredictions(m, sym);
  renderPerformance(d, m);
  renderLiquidity(d, m);
  renderOutlook(d, m);
  renderUnusual(d, m);
  if (m === "IN") {
    const dbars = d.bars.slice(-130), dv = dbars.map((b) => b[6]);
    const avg = dv.map((_, i) => { const w = dv.slice(Math.max(0, i - 19), i + 1).filter((x) => x != null); return i >= 19 && w.length ? w.reduce((a, b) => a + b, 0) / w.length : null; });
    lineChart($("#ch-deliv"), { dates: dbars.map((b) => b[0]), height: 200, yFmt: (v) => v == null ? "—" : `${v.toFixed(0)}%`,
      series: [{ name: "Delivery %", color: cssVar("--s1"), values: dv }, { name: "20-day average", color: cssVar("--s2"), values: avg }] });
  }
  loadNews(m, sym, d);
  if (m === "US") loadAnalysts(sym, st.last);
  stockLive(m, sym, st.last, (window._stkLive = `${m}:${sym}:${Date.now()}`));
}

/* The "Last close" tile turns into the live price while the market is open (India: Groww; US: Alpaca IEX), refreshed every minute. */
async function stockLive(m, sym, last, tok) {
  try {
    const x = await api(`/api/trades/${m}/prices?symbols=${encodeURIComponent(sym)}`, { timeout: 20000 });
    const el = $("#stk-live"), p = x.prices?.[sym];
    if (!el || window._stkLive !== tok) return;
    if (x.hours?.open && p && p.source !== "close" && p.price != null) {
      const chg = last ? p.price / last - 1 : null;
      el.innerHTML = `<div class="label">Live</div><div class="value">${fmt.price(p.price, m)}</div>
        <div class="meta">${delta(chg, 2)} vs the last close ${fmt.price(last, m)} · ${priceTag(p, m, { noPrice: true })}</div>`;
    }
    if (x.hours?.open) setTimeout(() => { if (window._stkLive === tok && $("#stk-live")) stockLive(m, sym, last, tok); }, 60000);
  } catch { /* the last close stays */ }
}

async function renderIntraday(m, sym, d) {
  const el = $("#ch-main"), note = $("#ch-note");
  el.innerHTML = '<div class="loading">Fetching intraday prices…</div>';
  try {
    const x = await api(`/api/stock/${m}/${encodeURIComponent(sym)}/intraday`, { timeout: 45000 });
    // previous close: the last stored daily close before the intraday session (as traded)
    const prev = d.bars.filter((b) => b[0] < x.date).at(-1);
    intradayChart(el, { points: x.points, prevClose: prev ? prev[7] : null, market: m });
    const lastP = x.points.at(-1);
    note.textContent = `${fmt.date(x.date)}, ${x.points[0][0]}–${lastP[0]} ${x.tz} time, from ${x.source}${m === "US" ? " (chart: 5-minute bars, 15+ min late · tile: live)" : x.note ? ` (${x.note})` : " (as shown on nseindia.com)"}.${x.source === "Groww" ? "" : " Intraday prices are fetched live and not stored."}`;
  } catch (e) {
    showError(el, e, { title: "Intraday prices aren't available right now", retry: e.status === 503 ? null : () => renderIntraday(m, sym, d), kind: "warning" });
    const recent = d.bars.slice(-5);
    if (recent.length) {
      el.insertAdjacentHTML("beforeend", '<div class="section-gap"></div><div class="small muted">Last 5 sessions instead:</div><div id="ch-fallback"></div>');
      candleChart($("#ch-fallback"), { bars: recent, market: m, height: 260 });
    }
    note.classList.add("hidden");
  }
}

function renderPerformance(d, m) {
  const rows = d.performance || [];
  const pbar = (p) => p == null ? '<span class="muted">—</span>' : `<span class="pbar" title="beats ${fmt.pctPlain(p)} of liquid stocks"><i style="width:${Math.round(p * 100)}%"></i></span> ${fmt.pctPlain(p)}`;
  $("#perf").innerHTML = table([
    { h: "Period", f: (r) => `<b>${esc(r.window)}</b>` },
    { h: "Since", f: (r) => `<span class="small muted">${r.since ? fmt.date(r.since) : "—"}</span>` },
    { h: "Stock", n: 1, f: (r) => fmt.pct(r.ret), cls: (r) => tint(r.ret, 0.1) },
    { h: "Index", n: 1, f: (r) => fmt.pct(r.bench) },
    { h: "vs index", n: 1, f: (r) => delta(r.excess) },
    { h: "Beats % of liquid stocks", f: (r) => pbar(r.pctile) },
  ], rows) + `<p class="explain">Growth over each period ending ${fmt.date(d.bars.at(-1)?.[0])}. "Beats" ranks the stock against every stock in today's liquid universe over the same period; above 80% is strong relative momentum, which research finds tends to persist for 3–12 months, while 1-week leaders often give some back.</p>`;
}

function renderLiquidity(d, m) {
  const q = d.liquidity || {};
  if (!q.series) { $("#liq").innerHTML = '<div class="muted small">No turnover data.</div>'; return; }
  const arrow = (v, good = 0.15) => v == null ? "—" : `${v > good ? "▲" : v < -good ? "▼" : "•"} ${fmt.pct(v, 0)}`;
  const tiles = [
    ["Today vs 20-day average", q.vs_20d == null ? "—" : `${q.vs_20d.toFixed(1)}×`, `${fmt.money(q.today, m)} traded`],
    ["20-day vs 6-month average", arrow(q.trend), "rising = more money moving through it"],
    ["Traded on up days (20d)", fmt.pctPlain(q.up_share_20d), "above 60% = buying pressure"],
  ];
  if (q.deliv_today != null) tiles.push(["Delivery today", `${q.deliv_today.toFixed(0)}%`, `20-day avg ${q.deliv_avg_20d == null ? "—" : q.deliv_avg_20d.toFixed(0) + "%"} · delivered value ${arrow(q.deliv_value_trend)}`]);
  $("#liq").innerHTML = `<div class="grid g2 mini">${tiles.map(([l, v, mt]) => `<div class="tile"><div class="label">${l}</div><div class="value sm">${v}</div><div class="meta">${mt}</div></div>`).join("")}</div>
    <div class="section-gap"></div><div id="ch-liq"></div>`;
  const s = q.series;
  const up = cssVar("--up"), down = cssVar("--down");
  const bars = d.bars.slice(-s.length), colors = s.map((x, i) => { const b = bars[i]; const p = bars[i - 1]; return b && p && b[4] < p[4] ? down : up; });
  barChart($("#ch-liq"), { labels: s.map((x) => x[0]), values: s.map((x) => x[1]), line: s.map((x) => x[2]), colors,
    barName: "Traded value", lineName: "20-day average", height: 190, yFmt: (v) => fmt.money(v, m) });
}

function renderOutlook(d, m) {
  const o = d.outlook, el = $("#outlook");
  if (!o || !o.ok) { el.innerHTML = `<div class="muted small">Not enough history for a range (${esc(o?.reason || "no prices")}).</div>`; return; }
  const hz = o.horizons, cal = hz.find((h) => h.label === "1M")?.calibration;
  const closes = d.bars.slice(-126);
  const pct = (h, a, b) => `${fmt.price(h.prices[a], m)} – ${fmt.price(h.prices[b], m)}<div class="small muted">${fmt.pct(h.moves[a], 1)} to ${fmt.pct(h.moves[b], 1)}</div>`;
  const held = (c, k) => c?.n ? `${fmt.pctPlain(c[k])}` : "—";
  el.innerHTML = `<div id="ch-fan"></div>
    <div class="section-gap"></div>
    ${table([
      { h: "In", f: (h) => `<b>${esc(h.label)}</b><div class="small muted">${h.days} sessions</div>` },
      { h: "Half of outcomes (25th–75th)", f: (h) => pct(h, "p25", "p75") },
      { h: "8 in 10 outcomes (10th–90th)", f: (h) => pct(h, "p10", "p90") },
      { h: "Extremes (5th–95th)", f: (h) => pct(h, "p05", "p95") },
      { h: "Held in past tests", n: 1, f: (h) => `${held(h.calibration, "in80")}<div class="small muted">of ${fmt.num(h.calibration?.n)} checks (aim 80%)</div>` },
    ], hz)}
    ${(d.market_view || []).length ? `<p class="explain"><b>Market view:</b> ${d.market_view.map((v) => `${esc(v.horizon)}: the ${esc(v.model)} model gives the market a ${fmt.pctPlain(v.p_up, 0)} chance of rising (expected ${fmt.pct(v.market_move, 1)}), which tilts this stock's middle by ${v.stock_shift == null ? "an unknown amount (no beta)" : fmt.pct(v.stock_shift, 1)}`).join("; ")}. Only horizons where the model beat luck in testing are shown.</p>` : ""}
    <p class="explain">The middle line assumes no drift: this shows <b>how far</b> ${esc(d.info.symbol)} tends to move from here, not which way. It scales the stock's volatility now (${fmt.pctPlain(o.vol_now)} a year, vs ${fmt.pctPlain(o.vol_long)} long-run) by the real, fat-tailed spread of its past moves.
    ${cal?.n ? `Tested walk-forward on its own history, the 1-month 80% band contained ${fmt.pctPlain(cal.in80)} of outcomes.` : ""}
    Earnings, results and news can push prices outside any band.</p>`;
  fanChart($("#ch-fan"), { dates: closes.map((b) => b[0]), closes: closes.map((b) => b[4]), outlook: o, market: m });
}

function renderUnusual(d, m) {
  const rows = d.unusual || [];
  $("#unusual").innerHTML = table([
    { h: "Date", f: (r) => fmt.date(r.date) },
    { h: "Move", n: 1, f: (r) => delta(r.ret) },
    { h: "vs index", n: 1, f: (r) => fmt.pct(r.excess) },
    { h: "× usual", n: 1, f: (r) => r.z == null ? "—" : `${Math.abs(r.z).toFixed(1)}×` },
    { h: "Volume ×avg", n: 1, f: (r) => fmt.x(r.vol_ratio) },
    { h: "Likely cause", f: (r) => {
      const cs = (r.causes || []).map((c) => `<div class="small ink2" title="${esc(c.time ? fmt.date(c.time.slice(0, 10)) : "")}${c.source ? " · " + esc(c.source) : ""}">${c.kind === "results" ? chip("info", "results") + " " : ""}${c.url ? `<a href="${esc(c.url)}" target="_blank" rel="noopener noreferrer">${esc(c.text.slice(0, 90))}</a>` : esc(c.text.slice(0, 90))}</div>`).join("");
      return cs + `<span class="small ink2" data-cause="${esc(r.date)}">${cs ? "" : "—"}</span>`;
    } },
  ], rows, "No unusual days in the last 6 months.");
}

async function loadNews(m, sym, d) {
  const el = $("#news");
  try {
    const x = await api(`/api/stock/${m}/${encodeURIComponent(sym)}/news`, { timeout: 60000 });
    $("#news-src").textContent = x.source;
    const items = x.items || [];
    if (!items.length) { el.innerHTML = '<div class="muted small">Nothing in the last 6 months.</div>'; return; }
    const react = (r) => {
      if (!r) return '<span class="chip neutral"><i></i>not traded yet</span>';
      const ex = r.excess ?? r.ret;
      const kind = ex == null ? "neutral" : Math.abs(ex) < 0.01 ? "neutral" : ex > 0 ? "good" : "critical";
      return `<span class="chip ${kind}" title="${esc(fmt.date(r.date))}"><i></i>${fmt.pct(ex, 1)} vs index${r.vol_ratio ? ` · ${r.vol_ratio.toFixed(1)}× vol` : ""}</span>`;
    };
    el.innerHTML = `<div class="news">${items.slice(0, 25).map((n) => `<div class="news-item">
        <div class="news-meta"><span class="small muted">${esc(n.local_time || n.time.slice(0, 16).replace("T", " "))} · ${esc(n.source)}</span>${react(n.reaction)}</div>
        <div>${n.url ? `<a href="${esc(n.url)}" target="_blank" rel="noopener noreferrer">${esc(n.headline)}</a>` : esc(n.headline)}</div>
        ${n.summary ? `<div class="small ink2 clamp">${esc(n.summary)}</div>` : ""}</div>`).join("")}</div>
      <p class="explain">The chip is the stock's move against the index on the first session that could react (items after the close count on the next session), with volume vs its 20-day average. Large reactions on heavy volume are the news the market cared about.</p>`;
    // annotate unusual days with the headline that most likely caused them
    items.forEach((n) => {
      const c = n.reaction && $(`[data-cause="${CSS.escape(n.reaction.date)}"]`);
      if (c && c.textContent === "—" && !c.previousElementSibling) c.textContent = n.headline.slice(0, 80);  // the live feed fills only days with no stored cause
    });
  } catch (e) {
    showError(el, e, { title: `Couldn't load ${m === "IN" ? "filings" : "news"}`, retry: e.status === 503 ? null : () => loadNews(m, sym, d), kind: "warning" });
  }
}

async function loadAnalysts(sym, last) {
  const el = $("#analysts");
  try {
    const a = await api(`/api/stock/US/${encodeURIComponent(sym)}/analysts`, { timeout: 30000 });
    const r = a.ratings, n = a.analysts || 0;
    const buy = (r.StrongBuy + r.Buy) / (n || 1), hold = r.Hold / (n || 1), sell = (r.Sell + r.StrongSell) / (n || 1);
    const up = a.target && last ? a.target / last - 1 : null;
    el.innerHTML = n || a.target ? `
      <div class="grid g2 mini">
        <div class="tile"><div class="label">Consensus target</div><div class="value">${fmt.price(a.target, "US")}</div><div class="meta">${up == null ? "" : `${fmt.pct(up, 1)} from the last close`}</div></div>
        <div class="tile"><div class="label">Ratings</div><div class="value sm">${n} analysts</div><div class="meta">${r.StrongBuy} strong buy · ${r.Buy} buy · ${r.Hold} hold · ${r.Sell + r.StrongSell} sell</div></div>
      </div>
      <div class="ratings"><i class="b" style="flex:${buy}"></i><i class="h" style="flex:${hold}"></i><i class="s" style="flex:${sell}"></i></div>
      <div class="small ink2">Buy ${fmt.pctPlain(buy)} · Hold ${fmt.pctPlain(hold)} · Sell ${fmt.pctPlain(sell)}</div>
      <dl class="kv" style="margin-top:10px">${[["Sector", a.sector], ["Industry", a.industry], ["P/E", a.pe?.toFixed(1)], ["Forward P/E", a.forward_pe?.toFixed(1)], ["Beta", a.beta?.toFixed(2)], ["Market cap", a.market_cap ? fmt.money(a.market_cap, "US") : null]]
        .filter(([, v]) => v != null && v !== "").map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>
      <p class="explain">Treat targets as sentiment, not a forecast: across 1999–2011, consensus targets implied about 13 percentage points a year more return than stocks delivered, and higher implied upside did not lead to higher returns. Agreement among analysts matters more than the average. Fetched ${esc(a.fetched.replace("T", " "))}.</p>`
      : '<div class="muted small">No analyst coverage reported.</div>';
  } catch (e) {
    showError(el, e, { title: "Analyst data unavailable", retry: e.code === "source" && ![429, 503, 404].includes(e.status) ? () => loadAnalysts(sym, last) : null, kind: "warning" });
  }
}

/* ------------------------------------------------------------------ Research */
const R_KEYS = { m: "r-m", years: "r-years", vol: "r-vol", horizon: "r-h", deliv: "r-deliv" };
function researchParams() {
  return { m: store.get("r-m", "IN"), years: store.get("r-years", "3"), vol: store.get("r-vol", "2"),
    horizon: store.get("r-h", "20"), deliv: store.get("r-deliv", "") };
}
const R_TABS = [["movers", "Movers · 10% a month"], ["results", "Results"], ["strong", "Strong results"], ["nowcast", "Results nowcast"], ["exits", "Exits"], ["observe", "Observation"], ["verdicts", "Verdicts"], ["predictions", "My predictions"], ["event", "Event study"], ["news", "News reader"], ["newscat", "News catalysts"], ["intraday", "Intraday: catalysts"], ["direction", "Market direction"], ["swing", "Swing desk"], ["check", "Research check"]];
