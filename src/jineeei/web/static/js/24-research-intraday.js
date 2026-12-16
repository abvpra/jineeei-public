async function pageIntradayStudy(root) {
  root.innerHTML = `<div class="card"><div class="card-head"><h2>Intraday: catalysts · minute-bar rules on Tomorrow's catalysts</h2><span class="sub">India · research only</span></div>
    <details class="help"><summary>What this is and how to read it</summary><p class="explain">Every stored "Tomorrow's catalysts" card gives the day's picks; a random control of liquid stocks is drawn the same way. Each stock-day with stored 1-minute bars is traded long only by each rule and sold at 15:15 (half at +2%, the rest at +5% or 15:15), after costs. <b>OPEN</b> buys the open. <b>ORB 5 / 10 / 15</b> buys the open of the minute after the first close above the high of the first 5 / 10 / 15 minutes, stop at the range low; <b>v</b> adds: only when that period's volume is at least 2× the average of the same minutes over the previous 20 sessions (fewer than 10 sessions with bars: skipped). <b>VWAP</b>: after 09:30, the first close back above VWAP once a bar touched it, stop 0.5% under VWAP. <b>A / B / C</b> are the paper test's variants.
    The <b>luck band</b> is the same rule on random liquid stocks of the same days (as many per day as there were picks). The fit months choose, the judged months check: a variant is <b>above</b> only when the picks' average beats the top of the band with 30+ trades in the judged months. <b>Nothing here is applied or ordered.</b> Run: <span class="mono">jineeei intraday-study --market IN</span> (also on the Sunday chain).</p></details></div>
    <div class="section-gap"></div><div id="is-out"><div class="loading">Loading…</div></div>`;
  const out = $("#is-out", root);
  let d;
  try { d = await api("/api/research/intraday-study/IN"); } catch (e) { showError(out, e, { title: "No intraday study yet", retry: () => pageIntradayStudy(root) }); return; }
  if (!d.ok) { out.innerHTML = `<div class="card"><div class="muted">${esc(d.reason || "Nothing to show.")}</div></div>`; return; }
  const chip = (v) => `<span class="chip ${v === "above" ? "good" : v === "below" ? "bad" : ""}">${esc((v || "—").replace("_", " "))}</span>`;
  const p2 = (v) => (v == null ? "—" : fmt.pct(v, 2));
  const rs = (v) => (v == null ? "—" : `₹${Math.round(v).toLocaleString("en-IN")}`);
  const band = (b) => (b ? `${p2(b[0])} … ${p2(b[2])}` : "—");
  const h = d.headline || {};
  const head = `<div class="card"><div class="card-head"><h2>Verdict</h2><span class="sub">${esc(d.window[0])} to ${esc(d.window[1])} · fit ${esc(d.start)} … ${esc(d.fit_end)} · judged from ${esc(d.judged_from)} · stored ${esc(String(d.stored_at || "").slice(0, 16).replace("T", " "))}</span></div>
    <p>${h.variant ? `Best in the fit months: <b>${esc(h.label)}</b>; judged months: ${chip(h.verdict)}${h.reason ? ` <span class="muted small">(${esc(h.reason)})</span>` : ""}.` : esc(h.reason || "No variant has enough trades in the fit months yet.")}</p>
    <p class="small muted">A verdict needs ${d.min_trades}+ trades of the picks in the judged months. ${fmt.num(d.reps)} luck draws. The ₹5,000 size is the paper test's.</p></div><div class="section-gap"></div>`;
  const cov = `<div class="card"><div class="card-head"><h2>Coverage</h2><span class="sub">stock-days with minute bars, per month</span></div>${table([
    { h: "Month", f: (x) => esc(x.month) },
    { h: "Card days", n: 1, f: (x) => fmt.num(x.days) },
    { h: "Picks with bars", n: 1, f: (x) => `${fmt.num(x.picks_bars)} / ${fmt.num(x.picks)}` },
    { h: "Control with bars", n: 1, f: (x) => `${fmt.num(x.control_bars)} / ${fmt.num(x.control)}` },
  ], d.coverage, "No card days yet.")}</div><div class="section-gap"></div>`;
  const P = d.sizings[0];
  const stat = (o) => (o && o.n ? `${p2(o.avg)} <span class="muted small">med ${p2(o.median)}</span>` : "—");
  const tab = (p) => table([
    { h: "Variant", f: (v) => `<b>${esc(v)}</b> <span class="muted small">${esc(d.variants[v].label)}</span>` },
    { h: "Picks trades", n: 1, f: (v) => { const o = d.variants[v].sizing[P].picks[p]; return `${fmt.num(o.n)} <span class="muted small">(no trade ${fmt.num(o.no_trades)})</span>`; } },
    { h: "Picks avg / trade", n: 1, f: (v) => stat(d.variants[v].sizing[P].picks[p]) },
    { h: "Hit", n: 1, f: (v) => fmt.pctPlain(d.variants[v].sizing[P].picks[p].hit, 0) },
    { h: "Avg win / loss", n: 1, f: (v) => { const o = d.variants[v].sizing[P].picks[p]; return o.n ? `${p2(o.avg_win)} / ${p2(o.avg_loss)}` : "—"; } },
    { h: "Worst day", n: 1, f: (v) => p2(d.variants[v].sizing[P].picks[p].worst_day) },
    { h: "Control trades", n: 1, f: (v) => fmt.num(d.variants[v].sizing[P].control[p].n) },
    { h: "Control avg / trade", n: 1, f: (v) => stat(d.variants[v].sizing[P].control[p]) },
    { h: "Luck band", n: 1, f: (v) => band(d.variants[v].luck[p]) },
    { h: "Verdict", f: (v) => chip(d.variants[v].verdict[p]) },
  ], d.order);
  const periods = `<div class="card"><div class="card-head"><h2>Judged months · picks vs control vs luck</h2><span class="sub">from ${esc(d.judged_from)} · ₹${fmt.num(d.sizes[0])} a position · after costs</span></div>${tab("judged")}</div><div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Fit months · picks vs control vs luck</h2><span class="sub">${esc(d.start)} … ${esc(d.fit_end)}</span></div>${tab("fit")}</div><div class="section-gap"></div>`;
  const sizeName = (k) => (k === "risk" ? `Risk-based (${(d.risk.risk_pct * 100).toFixed(1)}% of ₹${fmt.num(d.risk.account)}, cap ${(d.risk.cap_pct * 100).toFixed(0)}%)` : `₹${fmt.num(+k)}`);
  const sizes = `<div class="card"><div class="card-head"><h2>Position size and costs</h2><span class="sub">picks, judged months: average per trade after costs (₹ per trade) · the minimum brokerage weighs on the small sizes</span></div>${table([
    { h: "Variant", f: (v) => `<b>${esc(v)}</b>` },
    ...d.sizings.map((k) => ({ h: sizeName(k), n: 1, f: (v) => { const o = d.variants[v].sizing[k].picks.judged; return o.n ? `${p2(o.avg)} <span class="muted small">${rs(o.avg_rupees)} · fees ${rs(o.avg_fees)}</span>` : "—"; } })),
  ], d.order)}<p class="small muted">Risk-based: quantity = risk ÷ (entry − stop), at most the cap of the account. OPEN has no stop, so it takes the cap.</p></div>`;
  out.innerHTML = head + cov + periods + sizes;
}
