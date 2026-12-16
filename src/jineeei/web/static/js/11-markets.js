/* ------------------------------------------------------------------ Markets */
async function pageMarkets(m = store.get("market", "IN")) {
  m = (m || "IN").toUpperCase();
  if (m === "WORLD") return pageWorld();
  store.set("market", m);
  main().innerHTML = head("Markets", "Today's picture of each market, using its liquid universe (India: top 500 stocks, US: top 1,000 by traded value).",
    seg("mkt", [["IN", "India"], ["US", "US"], ["WORLD", "World"]], m)) + '<div class="loading">Loading market…</div>';
  onSeg(main(), "mkt", (v) => { location.hash = `#/markets/${v}`; });
  const d = await api(`/api/market/${m}`);
  const tok = (window._mktLive = Date.now());
  setTimeout(() => marketsLive(m, d.last_session, tok), 0);
  if (!d.last_session) { $(".loading").textContent = "No data for this market yet."; $(".loading").classList.add("still"); return; }
  const up = d.breadth.length ? d.breadth.at(-1)[1] : null;
  const bench = d.benchmark.series, b1 = bench.length > 1 ? bench.at(-1)[1] / bench.at(-2)[1] - 1 : null;
  const cols = [
    { h: "Stock", f: (r) => stockLink(m, r.symbol) },
    { h: "Close", n: 1, f: (r) => fmt.price(r.close, m) },
    { h: "Day", n: 1, f: (r) => delta(r.ret) },
    { h: "Vol ×avg", n: 1, f: (r) => fmt.x(r.vol_ratio) },
    ...(m === "IN" ? [{ h: "Delivery", n: 1, f: (r) => r.deliv_pct == null ? "—" : `${r.deliv_pct.toFixed(0)}%` }] : []),
  ];
  $(".loading").outerHTML = `
    <div class="grid g4">
      <div class="card tile" id="mkt-live"><div class="label">Last session</div><div class="value">${fmt.date(d.last_session)}</div></div>
      <div class="card tile"><div class="label">${esc(d.benchmark.name)}</div><div class="value">${delta(b1, 2)}</div><div class="meta">on the day</div></div>
      <div class="card tile"><div class="label">Stocks up</div><div class="value">${fmt.pctPlain(up)}</div><div class="meta">of ${fmt.num(d.universe_size)} liquid stocks</div></div>
      <div class="card tile"><div class="label">New 52-week highs</div><div class="value">${fmt.num(d.high_count)}</div><div class="meta">in the liquid universe</div></div>
    </div>
    <div class="section-gap"></div>
    <div id="mkt-idx"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>${esc(d.benchmark.name)} — 1 year</h2><span class="sub">${m === "IN" ? "index close" : "adjusted close"}</span></div><div id="ch-bench"></div></div>
      <div class="card"><div class="card-head"><h2>Breadth</h2><span class="sub">share of liquid stocks closing up, per day</span></div><div id="ch-breadth"></div>
        <p class="explain">Above 50% (blue) more stocks rose than fell. Breadth that diverges from the index is a classic warning sign.</p></div>
    </div>
    <div class="section-gap"></div>
    <div id="mkt-movers"></div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>Top gainers</h2><span class="sub">liquid universe, today</span></div>${table(cols, d.gainers)}</div>
      <div class="card"><div class="card-head"><h2>Top losers</h2><span class="sub">liquid universe, today</span></div>${table(cols, d.losers)}</div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>At a 52-week high</h2><span class="sub">sorted by volume vs 20-day average</span></div>${table(cols, d.highs, "No new highs today.")}</div>
    <div class="section-gap"></div>
    <div id="mkt-extra"></div><div class="section-gap"></div><div id="mkt-news"></div>`;
  lineChart($("#ch-bench"), { dates: bench.map((p) => p[0]), series: [{ name: d.benchmark.name, color: cssVar("--s1"), values: bench.map((p) => p[1]) }],
    yFmt: (v) => v == null ? "—" : nfCompact.format(v), tipFmt: (v) => v == null ? "—" : (m === "IN" ? nfIN.format(v) : fmt.price(v, m)) });
  barChart($("#ch-breadth"), { labels: d.breadth.map((p) => p[0]), values: d.breadth.map((p) => p[1]), center: 0.5, yFmt: (v) => fmt.pctPlain(v) });
  newsCards(m, $("#mkt-news"));
  marketsMovers(m, tok);
  const extra = $("#mkt-extra");
  if (m === "IN") {
    extra.innerHTML = `<div class="grid g2">
      <div class="card"><div class="card-head"><h2>FII net flow</h2><span class="sub">₹ crore per day</span></div><div id="ch-fii"></div></div>
      <div class="card"><div class="card-head"><h2>DII net flow</h2><span class="sub">₹ crore per day</span></div><div id="ch-dii"></div></div></div>
      <p class="explain">NSE publishes only the latest day, so this history starts on the first day the collector ran and grows daily.</p>`;
    const f = d.flows || [];
    barChart($("#ch-fii"), { labels: f.map((r) => r.date), values: f.map((r) => r.fii), yFmt: (v) => nfCompact.format(v) });
    barChart($("#ch-dii"), { labels: f.map((r) => r.date), values: f.map((r) => r.dii), yFmt: (v) => nfCompact.format(v) });
  } else {
        extra.innerHTML = `<div class="card"><div class="card-head"><h2>Benchmarks and sectors</h2><span class="sub">adjusted returns · sorted by 1 month</span></div>
      ${table([
        { h: "ETF", f: (r) => stockLink("US", r.symbol) },
        { h: "Name", f: (r) => `<span class="ink2">${esc(r.name || "")}</span>` },
        { h: "1 day", n: 1, f: (r) => fmt.pct(r.r1d), cls: (r) => tint(r.r1d) },
        { h: "1 week", n: 1, f: (r) => fmt.pct(r.r1w), cls: (r) => tint(r.r1w) },
        { h: "1 month", n: 1, f: (r) => fmt.pct(r.r1m), cls: (r) => tint(r.r1m) },
        { h: "3 months", n: 1, f: (r) => fmt.pct(r.r3m), cls: (r) => tint(r.r3m) },
      ], d.sectors || [])}</div>`;
  }
}

/* ------------------------------------------------------------------ Stock */
const RANGES = [["1D", "1D"], ["1W", "1W"], ["2W", "2W"], ["1M", "1M"], ["3M", "3M"], ["6M", "6M"], ["YTD", "YTD"], ["1Y", "1Y"], ["2Y", "2Y"], ["5Y", "5Y"], ["MAX", "Max"]];
const RANGE_DAYS = { "1W": 7, "2W": 14, "1M": 31, "3M": 92, "6M": 183, "1Y": 365, "2Y": 731, "5Y": 1827 };
function rangeStart(range, lastIso) {
  const last = new Date(lastIso + "T00:00:00");
  if (range === "YTD") return `${lastIso.slice(0, 4)}-01-01`;
  if (range === "MAX") return "0000";
  return new Date(last - (RANGE_DAYS[range] || 365) * 864e5).toISOString().slice(0, 10);
}
const tint = (v, big = 0.05) => v == null ? "" : v > big ? "cell-pos2" : v > 0 ? "cell-pos" : v < -big ? "cell-neg2" : v < 0 ? "cell-neg" : "";

const resultsSummaryLine = (S) => {
  if (!S) return "";
  if (S.verdict === "too few to judge") return `<p class="small muted">Too few to judge: ${S.n} real release${S.n === 1 ? "" : "s"} with a price reaction (${S.min_releases} needed).</p>`;
  const pc = (v, dg = 1) => v == null ? "—" : `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(dg)}%`;
  const ms = S.market_study, l10 = ms && ms.available && (ms.lanes || []).find((l) => l.lane === "results:runup10");
  const studyLine = l10 ? `<p class="small muted">Market-wide study, buy 10 sessions before results: ${l10.n || 0} filings in the check period, average ${pc(l10.avg, 2)}, ${esc(String(l10.verdict || "").replace("_", " "))}${ms.lane_status ? ` · lane “${esc(ms.lane_status.lane)}” is ${esc(ms.lane_status.status)}` : ""}.</p>` : "";
  return `<p class="small ink2">${S.up} up · ${S.down} down on the release; average ${pc(S.avg_react)}, median ${pc(S.median_react)}, typical size ${pc(S.avg_move).replace(/^[+−]/, "")}.
    Run-up over 10 sessions averaged ${pc(S.avg_runup_10)} (${S.share_positive_runup_10 == null ? "—" : Math.round(S.share_positive_runup_10 * 100)}% positive).</p>${studyLine}`;
};

/* Live index charts under the tiles (India from the Groww feed, US from Alpaca IEX), refreshed every 30 s while the market is open. India's first tile
   also shows NIFTY 50 live. Outside hours the last session's lines stay, marked "closed". */
function indexCards(list, market, open, session) {
  const el = $("#mkt-idx");
  if (!el) return;
  if (!list.length) { el.innerHTML = ""; return; }
  const px = (v) => v.toLocaleString(market === "IN" ? "en-IN" : "en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  el.innerHTML = `<div class="grid g3">${list.map((x, k) => `<div class="card"><div class="card-head"><h2>${esc(x.name)}</h2><span class="sub">${open ? "live" : `closed · ${esc(fmt.date(session))}`}</span></div>
      <div class="tile"><div class="value">${px(x.price)}</div><div class="meta">${x.chg == null ? "" : delta(x.chg, 2) + " today"}</div></div><div id="ix-${k}"></div></div>`).join("")}</div><div class="section-gap"></div>`;
  list.forEach((x, k) => intradayChart($(`#ix-${k}`), { points: x.points, prevClose: x.prev_close, market, height: 140 }));
}

async function marketsLive(m, lastSession, tok) {
  const again = () => setTimeout(() => { if (window._mktLive === tok && $("#mkt-idx")) marketsLive(m, lastSession, tok); }, 30000);
  try {
    const x = await api(`/api/live/${m}`, { timeout: 15000 });
    if (!$("#mkt-idx") || window._mktLive !== tok) return;
    const open = m === "IN" ? !!(x.feed || {}).in_session : !!(x.hours || {}).open;
    indexCards(x.indices || [], m, open, x.session);
    if (m === "IN") {
      const el = $("#mkt-live"), i = x.index, f = x.feed || {};
      if (el && f.in_session && i && i.price != null) {
        el.innerHTML = `<div class="label">${esc(i.name)} · live</div><div class="value">${i.price.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div>
          <div class="meta">${i.chg == null ? "" : delta(i.chg, 2) + " today · "}Groww ${f.stale ? "feed stale" : `${i.age_min < 1 ? "now" : Math.round(i.age_min) + "m ago"}`} · last close ${fmt.date(lastSession)}</div>`;
      }
    }
    if (open) again();
  } catch { if (window._mktLive === tok) again(); /* the last-session tiles stay; try again */ }
}

/* Live movers and breadth now (both markets): refreshed every 60 s while the market is open, else the last session's. `tok` is window._mktLive. */
async function marketsMovers(m, tok) {
  const el = $("#mkt-movers");
  if (!el || window._mktLive !== tok) return;
  try {
    const x = await api(`/api/live/${m}/movers`, { timeout: 20000 });
    const box = $("#mkt-movers");
    if (!box || window._mktLive !== tok) return;
    const live = x.source === "live", b = x.breadth || {}, pc = (v) => v == null ? "—" : `${(v * 100).toFixed(0)}%`;
    const sub = live ? "live · refreshes every minute" : `close · ${x.as_of ? fmt.date(x.as_of) : "last session"}`;
    const cols = [
      { h: "Stock", f: (r) => stockLink(m, r.symbol) },
      { h: "Price", n: 1, f: (r) => fmt.price(r.price, m) },
      { h: "Today", n: 1, f: (r) => delta(r.chg) },
      { h: "Vol ×avg", n: 1, f: (r) => fmt.x(r.vol_ratio) },
    ];
    const seg = (v, c) => v ? `<div style="width:${(v * 100).toFixed(1)}%;background:${c};height:100%"></div>` : "";
    box.innerHTML = `<div class="grid g2">
      <div class="card"><div class="card-head"><h2>Live movers · gainers</h2><span class="sub">${esc(sub)}</span></div>${table(cols, x.gainers || [], "No gainers.")}</div>
      <div class="card"><div class="card-head"><h2>Live movers · losers</h2><span class="sub">${esc(sub)}</span></div>${table(cols, x.losers || [], "No losers.")}</div></div>
      <div class="section-gap"></div>
      <div class="card"><div class="card-head"><h2>Breadth now</h2><span class="sub">${fmt.num(b.n || 0)} stocks counted · ${live ? "live" : "last session"}</span></div>
        <div style="display:flex;height:14px;border-radius:7px;overflow:hidden;background:var(--surface-2)">${seg(b.up_pct, "var(--up)")}${seg(b.flat_pct, "var(--neutral)")}${seg(b.down_pct, "var(--down)")}</div>
        <p class="small ink2">${pc(b.up_pct)} up (${fmt.num(b.up || 0)}) · ${pc(b.flat_pct)} flat (${fmt.num(b.flat || 0)}) · ${pc(b.down_pct)} down (${fmt.num(b.down || 0)})</p></div>`;
    if (x.in_session) setTimeout(() => marketsMovers(m, tok), 60000);
  } catch { /* the daily cards below stay */ }
}
