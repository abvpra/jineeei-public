async function pageOverview() {
  const d = await api("/api/overview");
  sideStatus(d);
  const g = d.goal || {};
  const lo = g.annual_return_low, hi = g.annual_return_high;
  const mlo = lo != null ? (1 + lo) ** (1 / 12) - 1 : null, mhi = hi != null ? (1 + hi) ** (1 / 12) - 1 : null;
  const marketCard = (m) => {
    const x = d.markets[m] || {};
    if (!x.last_session) return `<div class="card"><h2>${esc(x.name || m)}</h2><p class="muted">No data yet.</p></div>`;
    const b = x.benchmark, br = x.breadth, tot = br.up + br.down + br.flat || 1, gate = x.gate;
    const done = gate.streak >= gate.required;
    return `<div class="card">
      <div class="card-head"><h2>${esc(x.name)}</h2><span class="sub">last session ${fmt.date(x.last_session)}</span></div>
      <div class="tile mkt-head"><div><div class="label">${esc(b.name)}</div>
          <div class="value num">${m === "IN" ? nfIN.format(b.close ?? 0) : fmt.price(b.close, m)}</div></div>
        <div class="small">${delta(b.chg_1d, 2)} today &nbsp; ${delta(b.chg_1m)} 1 month &nbsp; ${delta(b.chg_ytd)} YTD</div></div>
      <div class="spark" data-spark="${m}"></div>
      <div class="section-gap"></div>
      <div class="small ink2">Liquid universe today: <b>${br.up}</b> up · <b>${br.down}</b> down · ${br.flat} flat</div>
      <div class="strip"><div class="u" style="flex:${br.up}"></div><div class="f" style="flex:${br.flat}"></div><div class="d" style="flex:${br.down}"></div></div>
      <div class="section-gap"></div>
      <div class="card-head"><h3>Phase 0 gate · clean sessions in a row</h3>${done ? chip("good", "gate met") : chip("warning", `${gate.streak} of ${gate.required}`)}</div>
      <div class="bar-track"><div class="bar-fill ${done ? "done" : ""}" style="width:${Math.min(100, (gate.streak / gate.required) * 100)}%"></div></div>
      ${gate.last_incomplete ? `<div class="small muted" style="margin-top:6px">Last incomplete session: ${fmt.date(gate.last_incomplete)}</div>` : ""}
      ${x.phase ? `<div class="section-gap"></div><div class="card-head"><h3>Phase now: ${x.phase.id} · ${esc(x.phase.name)}</h3>${chip("neutral", "from stored evidence")}</div>
        <ul class="small ink2">${x.phase.checks.map((c) => `<li>${c.met === true ? chip("good", "met") : c.met === false ? chip("warning", "not yet") : chip("neutral", c.id === 3 ? "yours to judge" : "not computed")} Phase ${c.id}: ${esc(c.text)}</li>`).join("")}</ul>` : ""}
      <div class="section-gap"></div>
      ${x.trades ? `<div class="card-head"><h3>Trades (real money)</h3><span class="sub">as of ${fmt.date(x.trades.as_of)}</span></div>
        <div class="grid g3"><div class="tile"><div class="label">Profit / loss</div><div class="value ${x.trades.pnl >= 0 ? "pos" : "neg"}">${pnlTxt(x.trades.pnl, m)}</div><div class="meta">${x.trades.pnl_pct == null ? "—" : fmt.pct(x.trades.pnl_pct, 1)} on ${fmt.price(x.trades.invested, m)} put in</div></div>
          <div class="tile"><div class="label">Return earned</div><div class="value">${x.trades.twr == null ? "—" : fmt.pct(x.trades.twr, 1)}</div><div class="meta">time-weighted; deposits are not profit</div></div>
          <div class="tile"><div class="label">Positions</div><div class="value">${x.trades.open} open</div><div class="meta">${x.trades.closed} closed</div></div></div>`
        : `<div class="small muted">Trades: no real account or cash recorded for this market yet.</div>`}
      <div id="ov-live-${m}"></div>
    </div>`;
  };
  const phases = (d.phases || []).map((p) => { const here = ["IN", "US"].filter((k) => (d.markets[k]?.phase?.id ?? 0) === p.id).map((k) => (k === "IN" ? "India" : "US"));
    return `<div class="step ${here.length ? "now" : ""}">
      <div class="ph">Phase ${p.id}${here.length ? ` · now: ${here.join(", ")}` : ""}</div><h3>${esc(p.name)}</h3><p>${esc(p.gate)}</p></div>`; }).join("");
  main().innerHTML = head("Overview", "Where the project stands against its goal, and the state of both markets.") + `
    <div class="card">
      <div class="card-head"><h2>${esc(g.title || "Goal")}</h2><span class="sub">from config/goals.toml</span></div>
      <div class="grid g4">
        <div class="tile"><div class="label">Subscription to fund</div><div class="value">$${g.subscription_now_usd ?? "—"} → $${g.subscription_target_usd ?? "—"}</div><div class="meta">per month</div></div>
        <div class="tile"><div class="label">Return target</div><div class="value">${fmt.pctPlain(lo)}–${fmt.pctPlain(hi)}</div><div class="meta">per year · ≈${fmt.pctPlain(mlo, 1)}–${fmt.pctPlain(mhi, 1)} per month</div></div>
        <div class="tile"><div class="label">Starting capital</div><div class="value">$${nfInt.format(g.capital_usd_low ?? 0)}–${nfInt.format(g.capital_usd_high ?? 0)}</div><div class="meta">allocated per market at Phase 3</div></div>
        ${(() => { const parts = ["IN", "US"].map((k) => [k, (d.markets[k] || {}).trades]).filter(([, t]) => t);
          return `<div class="tile"><div class="label">Profit so far (Trades)</div><div class="value ${parts.length ? "" : "muted"}">${parts.length ? parts.map(([k, t]) => `${k} ${pnlTxt(t.pnl, k)}`).join(" · ") : "—"}</div><div class="meta">${parts.length ? "real money, per market; deposits are not profit" : "no real Trades account yet"}</div></div>`; })()}
      </div>
      <p class="explain">The target sets ambition, not position size. Going live is decided by measured evidence: each market must pass every gate below on its own.</p>
    </div>
    <div class="section-gap"></div>
    <div class="steps">${phases}</div>
    <div class="section-gap"></div>
    <div class="grid g2">${marketCard("IN")}${marketCard("US")}</div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Collectors — latest run of each</h2><a href="#/data" class="small">Data operations →</a></div>
      ${table([
        { h: "Collector", f: (r) => `<span class="mono">${esc(r.collector)}</span>` },
        { h: "Status", f: (r) => runChip(r.status) },
        { h: "For date", f: (r) => fmt.date(r.target_date) },
        { h: "Finished", f: (r) => esc((r.finished_at || "").replace("T", " ").slice(0, 16)) },
        { h: "Rows", n: 1, f: (r) => fmt.num(r.rows) },
        { h: "Note", f: (r) => `<span class="small muted">${esc((r.message || "").slice(0, 110))}</span>` },
      ], d.runs || [])}
    </div>`;
  ["IN", "US"].forEach((m) => {
    const el = $(`[data-spark="${m}"]`); const x = d.markets[m];
    if (el && x?.benchmark) sparkline(el, x.benchmark.series.map((p) => p[1]), 60);
  });
  ["IN", "US"].forEach((m) => { if ($(`#ov-live-${m}`)) ovLive(m); });
}

/* "Today, live": what each book gained or lost today, from the held quantities × (live price − last close). Outside hours: the last session's change. */
const OV_BOOKS = [{ key: "mybook", name: "My Book" }, { key: "trades", name: "Trades" }, { key: "jineeei", name: "Jineeei trades" }];
function ovLiveTile(name, rows, prices, hours, m) {
  if (!rows.length) return `<div class="tile"><div class="label">${esc(name)}</div><div class="value muted">—</div><div class="meta">nothing held</div></div>`;
  const live = hours && hours.open ? rows.filter((r) => liveChg(prices[r.symbol]) != null) : [];
  if (live.length) {
    const chg = live.reduce((a, r) => a + r.qty * (prices[r.symbol].price - prices[r.symbol].close), 0);
    const base = live.reduce((a, r) => a + r.qty * prices[r.symbol].close, 0);
    return `<div class="tile"><div class="label">${esc(name)} · today, live</div><div class="value ${chg >= 0 ? "pos" : "neg"}">${pnlTxt(chg, m)}</div>
      <div class="meta">${delta(base ? chg / base : null, 2)} since the last close · <span title="${priceTag(prices[live[0].symbol], m)}">${live.length} of ${rows.length} priced live</span></div></div>`;
  }
  const part = rows.filter((r) => r.close != null && r.prev_close != null);
  const chg = part.reduce((a, r) => a + r.qty * (r.close - r.prev_close), 0);
  const base = part.reduce((a, r) => a + r.qty * r.prev_close, 0);
  return `<div class="tile"><div class="label">${esc(name)} · today</div><div class="value ${part.length ? (chg >= 0 ? "pos" : "neg") : "muted"}">${part.length ? pnlTxt(chg, m) : "—"}</div>
    <div class="meta">market closed · last session ${part.length ? `${pnlTxt(chg, m)} ${delta(base ? chg / base : null, 2)}` : "—"}</div></div>`;
}
function ovLiveHtml(books, prices, hours, m) {
  return `<div class="section-gap"></div><div class="card-head"><h3>Today, live</h3><span class="sub">${hours && hours.open ? "refreshed every minute" : "market closed"}</span></div>
    <div class="grid g3">${OV_BOOKS.map((b) => ovLiveTile(b.name, books[b.key] || [], prices, hours, m)).join("")}</div>`;
}
async function ovLive(m) {
  let b;
  const gen = window._liveGen;
  try { b = (await api(`/api/live/${m}/books`, { timeout: 30000 })).books; } catch { return; }
  if (window._liveGen !== gen) return;  // the reader already left this page
  const syms = OV_BOOKS.flatMap((o) => (b[o.key] || []).map((r) => r.symbol));
  if (!syms.length) return;
  let drew = false;
  const draw = (prices, hours) => { const el = $(`#ov-live-${m}`); if (el) { el.innerHTML = ovLiveHtml(b, prices, hours, m); drew = true; } };
  await livePrices(m, syms, draw);
  if (!drew) draw({}, { open: false });  // the price feed failed: still show the last session
}

function sideStatus(d) {
  const el = $("#side-status"); if (!el || !d?.markets) return;
  el.innerHTML = ["IN", "US"].map((m) => {
    const x = d.markets[m] || {};
    return `<div>${MKT[m]} · ${x.last_session ? fmt.date(x.last_session) : "no data"}</div>`;
  }).join("") + '<div id="side-live"></div>';
  sideLive();
}

/* Sidebar: is the Groww live feed working? (running / stale / market closed), every minute. */
async function sideLive() {
  clearTimeout(window._sideLiveT);
  try {
    const x = await api("/api/live/IN", { timeout: 15000 });
    const el = $("#side-live"); if (!el) return;
    const f = x.feed || {};
    el.innerHTML = !x.live ? "" : f.state === "running"
      ? `<span class="pos">●</span> Groww live · ${fmt.num(f.fresh_stocks)} stocks · ${f.age_min < 1 ? "now" : Math.round(f.age_min) + "m ago"}`
      : f.state === "stale" ? `<span class="neg">●</span> Groww feed stale · ${f.age_min == null ? "no ticks" : Math.round(f.age_min) + "m"}`
      : `<span class="muted">●</span> Groww · market closed`;
  } catch { /* leave it */ }
  window._sideLiveT = setTimeout(sideLive, 60000);
}

