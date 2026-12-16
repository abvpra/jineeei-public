async function pageResults(root) {
  const m = store.get("rs-m", "IN"), years = store.get("rs-years", "5");
  root.innerHTML = `
    <div class="card">
      <div class="card-head"><h2>Results · what prices do around a quarterly filing</h2><span class="sub">liquid universe, adjusted prices, costs on trades</span></div>
      <div class="controls">
        <div class="field">Market${seg("rsm", [["IN", "India"], ["US", "US"]], m)}</div>
        <div class="field">History${seg("rsy", [["3", "3y"], ["5", "5y"], ["8", "8y"]], years)}</div>
        <button class="btn primary" id="rs-run">Run study</button>
      </div>
      <details class="help"><summary>How to read this</summary>
        <p class="explain"><b>Timing:</b> only the filing <i>date</i> is stored, not the time. The <b>day before</b> is the last close before the filing date; its price cannot contain the news. The <b>first close after</b> is the first session after the filing date, so the reaction (day before → first close after) covers a filing during market hours and one after the close.
        <b>Run-up:</b> buy 1 or 2 weeks before the filing, sell the day before. <b>Drift:</b> buy the first close after the filing, sell 1 week to 1 month later, split by how the stock reacted.
        Trades have round-trip costs deducted (India ≈0.35%, US ≈0.10%); the reaction is a measurement, so no cost.
        <b>Luck band:</b> random liquid stocks over the very same days, 300 times. <b>Fit / check:</b> filings before the split date vs after it; only the check period counts. Below ${30} filings no verdict is shown.
        India filing dates come from the results filings and board-meeting notices; US dates from SEC 8-K earnings releases (<span class="mono">jineeei us-events</span>).</p></details>
    </div>
    <div class="section-gap"></div><div id="rs-out"></div>
    <div class="section-gap"></div><div id="rs-eve"></div>
    <div class="section-gap"></div><div id="rs-low"></div>
    <div class="section-gap"></div><div id="rs-pb"></div>`;
  onSeg(root, "rsm", (v) => { store.set("rs-m", v); pageResults(root); });
  onSeg(root, "rsy", (v) => { store.set("rs-years", v); pageResults(root); });
  $("#rs-run", root).addEventListener("click", () => runResults(m, years, true));
  runResults(m, years);
  rsEve(m);
  rsLow(m);
  pbCard($("#rs-pb"), m, "results");
}

/* ------------------------------------------------------------------ Buy the half pullback after a strong results jump
   The stored run of `jineeei pullback` (the exit engine replays every trade, too heavy for a request); one card on the Strong-results,
   Results and Entry-timing pages. */
const PB_POL = { v0: "v0", p_hold: "p_hold" };
async function pbCard(box, m, source) {
  if (!box) return;
  const tag = String((pbCard.n = (pbCard.n || 0) + 1));
  box.dataset.pb = tag;
  box.innerHTML = '<div class="card loading">Loading the half-pullback study…</div>';
  const head = '<div class="card-head"><h2>Buy the half pullback after a strong results jump</h2></div>';
  let d;
  try { d = await api(`/api/research/pullback/${m}?source=${source}`); }
  catch (e) {
    if (box.dataset.pb !== tag || !document.body.contains(box)) return;
    box.innerHTML = `<div class="card">${head}<div class="muted small">${esc(e.message || "Not available")}${e.hint ? ` · <span class="mono">${esc(e.hint)}</span>` : ""}</div></div>`;
    return;
  }
  if (box.dataset.pb !== tag || !document.body.contains(box)) return;
  if (!d.ok) { box.innerHTML = `<div class="card">${head}<div class="muted small">${esc(d.reason || "Not enough events yet.")}</div></div>`; return; }
  box.innerHTML = renderPullback(d, m);
}
function renderPullback(d, m) {
  const pols = d.policies, [f0, w0] = d.default, pc = (v) => (v == null ? "—" : fmt.pctPlain(v, 0));
  const find = (f, w) => d.cells.find((c) => c.f === f && c.window === w);
  const chosen = (pol) => d.chosen[pol] ? find(d.chosen[pol][0], d.chosen[pol][1]) : null;
  const cellRows = d.cells.map((c) => ({ c, f: c.f, w: c.window }));
  const gridCols = [
    { h: "Limit: share of the jump given back · valid", s: (r) => r.f * 100 + r.w / 100, f: (r) => `<b>${Math.round(r.f * 100)}%</b> · ${r.w} sessions${pols.map((p) => (d.chosen[p] && d.chosen[p][0] === r.f && d.chosen[p][1] === r.w) ? ` ${chip("good", `${PB_POL[p]}: chosen on fit`)}` : "").join("")}${r.f === f0 && r.w === w0 ? ` ${chip("info", "half, 10 sessions")}` : ""}` },
    { h: "Filled", n: 1, s: (r) => r.c[pols[0]].all.fill_rate, f: (r) => { const a = r.c[pols[0]].all; return a.fill_rate == null ? "—" : `${pc(a.fill_rate)} <span class="small muted">${a.filled}/${a.events}</span>`; } },
  ];
  for (const p of pols) {
    gridCols.push(
      { h: `${PB_POL[p]} · avg trade (check)`, n: 1, s: (r) => r.c[p].check.trades.avg, cls: (r) => tint(r.c[p].check.trades.avg, 0.03), f: (r) => { const t = r.c[p].check.trades; return t.n ? `${delta(t.avg, 2)} <span class="small muted">${t.n}</span>` : "—"; } },
      { h: `${PB_POL[p]} · vs the next open, same events`, n: 1, s: (r) => { const t = r.c[p].check; return t.trades.n && t.same_events.open_t1.n ? t.trades.avg - t.same_events.open_t1.avg : null; }, f: (r) => { const t = r.c[p].check; return t.trades.n && t.same_events.open_t1.n ? delta(t.trades.avg - t.same_events.open_t1.avg, 2) : "—"; } },
      { h: `${PB_POL[p]} · luck band`, n: 1, s: (r) => r.c[p].check.band?.[2], f: (r) => rsBand(r.c[p].check.band) },
      { h: `${PB_POL[p]} · verdict`, s: (r) => ({ above: 0, inside: 1, too_few: 2, below: 3 })[r.c[p].check.verdict], f: (r) => mvChip(r.c[p].check.verdict || "too_few") },
    );
  }
  const grid = table(gridCols, cellRows, "", { key: "pb-grid" });
  // the cell read in full: the pullback and every other way of buying the same events (check period)
  const fullFor = (p) => {
    const cell = chosen(p) || find(f0, w0), chk = cell[p].check, st = (x) => (x && x.n ? x : null);
    const row = (name, x, note = "") => ({ name, x: st(x), note });
    return { cell, rows: [row(`This entry: limit ${Math.round(cell.f * 100)}% back, ${cell.window} sessions`, chk.trades, "bold"),
      ...Object.entries(d.comparators).map(([k, lab]) => row(lab, chk.same_events[k])), row("Skipped events (never filled), bought at the next open", chk.missed)] };
  };
  const cmpTables = pols.map((p) => {
    const { cell, rows } = fullFor(p);
    return `<div class="card"><div class="card-head"><h2>${PB_POL[p]} exits · ${d.chosen[p] ? "the cell chosen on the fit" : "the half pullback (no cell has enough fit trades)"}</h2><span class="sub">check period · limit ${Math.round(cell.f * 100)}%, ${cell.window} sessions · filled ${pc(cell[p].check.fill_rate)}</span></div>${table([
      { h: "Same events, bought…", f: (r) => r.note ? `<b>${esc(r.name)}</b>` : esc(r.name) },
      { h: "Trades", n: 1, s: (r) => r.x?.n, f: (r) => (r.x ? fmt.num(r.x.n) : "—") },
      { h: "Average", n: 1, s: (r) => r.x?.avg, cls: (r) => tint(r.x?.avg, 0.03), f: (r) => (r.x ? delta(r.x.avg, 2) : "—") },
      { h: "Win rate", n: 1, s: (r) => r.x?.hit, f: (r) => (r.x ? pc(r.x.hit) : "—") },
      { h: "Worst 5%", n: 1, s: (r) => r.x?.worst5, f: (r) => (r.x ? delta(r.x.worst5, 1) : "—") },
      { h: "Under −15% at some close", n: 1, s: (r) => r.x?.deep, f: (r) => (r.x ? pc(r.x.deep) : "—") },
      { h: "Sold on a failed story", n: 1, s: (r) => r.x?.story_exit, f: (r) => (r.x ? pc(r.x.story_exit) : "—") },
      { h: "Held (sessions)", n: 1, s: (r) => r.x?.days, f: (r) => (r.x ? r.x.days.toFixed(0) : "—") },
    ], rows, "", { key: `pb-cmp-${p}` })}</div>`;
  }).join("");
  const af = d.after_fill.default.all, afBy = Object.entries(d.after_fill.by_f).map(([f, x]) => ({ f: +f, x }));
  const after = `<div class="card"><div class="card-head"><h2>After the fill</h2><span class="sub">20 sessions on, whatever the exit</span></div>
    <div class="grid g3"><div class="card tile"><div class="label">Became a full reversal</div><div class="value">${pc(af.reversal)}</div><div class="meta">a close at or below the day before the jump · ${fmt.num(af.n)} fills (half, ${w0} sessions)</div></div>
      <div class="card tile"><div class="label">Jump recovered</div><div class="value">${pc(af.recovered)}</div><div class="meta">a close at or above the T0 close</div></div>
      <div class="card tile"><div class="label">Fell 15% under the fill</div><div class="value">${pc(af.deep)}</div><div class="meta">at some close (the VRT case, −18%)</div></div></div>
    ${table([{ h: "Limit", f: (r) => `${Math.round(r.f * 100)}% back` }, { h: "Fills read", n: 1, f: (r) => fmt.num(r.x.n) }, { h: "Full reversal", n: 1, s: (r) => r.x.reversal, f: (r) => pc(r.x.reversal) },
      { h: "Recovered", n: 1, s: (r) => r.x.recovered, f: (r) => pc(r.x.recovered) }, { h: "15% under the fill", n: 1, s: (r) => r.x.deep, f: (r) => pc(r.x.deep) }], afBy, "", { key: "pb-after" })}</div>`;
  const dc = d.date_check, grp = Object.entries(dc.by_group).map(([k, x]) => ({ k, x }));
  const dateCard = `<div class="card"><div class="card-head"><h2>Date check</h2><span class="sub">${fmt.num(dc.flagged)} of ${fmt.num(dc.events)} events (${pc(dc.share)}) have their biggest-volume day within ±${d.params.peak_sessions} sessions somewhere other than T0</span></div>
    <p class="explain">Only the filing date is stored, so T0 can be a day early (DASH: 5 Nov looks like the real reaction, not the 29 Oct filing). Half pullback, ${w0} sessions, the same exits:</p>
    ${table([{ h: "Group", f: (r) => `<b>${esc(r.k)}</b>` }, { h: "Events", n: 1, f: (r) => fmt.num(r.x.events) }, { h: "Filled", n: 1, f: (r) => fmt.num(r.x.filled) },
      ...pols.flatMap((p) => [{ h: `${PB_POL[p]} avg`, n: 1, s: (r) => r.x[p].trades.avg, f: (r) => (r.x[p].trades.n ? `${delta(r.x[p].trades.avg, 2)} <span class="small muted">${r.x[p].trades.n}</span>` : "—") },
        { h: `${PB_POL[p]}: next open, same`, n: 1, s: (r) => r.x[p].open_t1.avg, f: (r) => (r.x[p].open_t1.n ? delta(r.x[p].open_t1.avg, 2) : "—") }])], grp, "", { key: "pb-date" })}
    ${dc.redated ? `<p class="explain"><b>Re-dated to the volume peak</b> (${fmt.num(dc.redated.events)} flagged events, T0 moved, T-1 the session before it): ${pols.map((p) => `${PB_POL[p]} ${dc.redated[p].trades.n ? `${delta(dc.redated[p].trades.avg, 2)} (${dc.redated[p].trades.n} trades) vs the next open ${dc.redated[p].open_t1.n ? delta(dc.redated[p].open_t1.avg, 2) : "—"}` : "no trades"}`).join(" · ")}.</p>` : ""}
    ${dc.examples.length ? `<details class="help"><summary>Latest flagged events</summary>${table([{ h: "Stock", f: (r) => stockLink(m, r.symbol) }, { h: "T0 used", f: (r) => fmt.date(r.t0) }, { h: "Volume peak", f: (r) => fmt.date(r.peak) },
      { h: "Sessions away", n: 1, f: (r) => (r.offset > 0 ? `+${r.offset}` : r.offset) }, { h: "Reaction at T0", n: 1, f: (r) => delta(r.react, 1) }], dc.examples, "", { key: "pb-flags" })}</details>` : ""}</div>`;
  const recent = `<details class="help"><summary>Latest events with the half-pullback limit (the DASH / XEL / VRT / SOFI view)</summary>${table([
    { h: "Stock", f: (r) => stockLink(m, r.symbol) }, { h: "T0", f: (r) => fmt.date(r.t0) }, { h: "Reaction", n: 1, s: (r) => r.react, f: (r) => delta(r.react, 1) },
    { h: "Limit", n: 1, f: (r) => fmt.price(r.limit, m) }, { h: "Filled", f: (r) => (r.filled_on ? fmt.date(r.filled_on) : '<span class="muted">not yet</span>') },
    { h: "Fill price", n: 1, f: (r) => (r.fill == null ? "—" : fmt.price(r.fill, m)) }, { h: "Now vs fill", n: 1, s: (r) => r.vs_fill, f: (r) => (r.vs_fill == null ? "—" : delta(r.vs_fill, 1)) },
    { h: "T0 date", f: (r) => (r.flagged ? chip("warning", `volume peak ${fmt.date(r.peak)}`) : "") },
  ], d.recent, "", { key: "pb-recent" })}</details>`;
  const ns = d.no_story && d.no_story.v0 ? `Without the story-failed stop (half, ${w0} sessions, check): ${pols.map((p) => (d.no_story[p]?.check?.n ? `${PB_POL[p]} ${delta(d.no_story[p].check.avg, 2)}, ${pc(d.no_story[p].check.deep)} fell 15%` : "")).filter(Boolean).join(" · ")}.` : "";
  return `<div class="card"><div class="card-head"><h2>Buy the half pullback after a strong results jump</h2><span class="sub">${esc(d.label)} · ${fmt.num(d.events)} events with a positive reaction, ${fmt.date(d.window[0])}–${fmt.date(d.window[1])} · fit ${fmt.num(d.split.fit)}, check ${fmt.num(d.split.check)}</span></div>
    <p class="explain">Limit buy at <b>close(T0) − f × (close(T0) − close(T-1))</b>, f = 38 / 50 / 62%, valid 5 / 10 / 15 sessions after T0; filled at the limit (the intraday low touched it) or at the open if the stock gaps below; never filled = skipped. Exits are the market's exit engine, <b>v0</b> and <b>p_hold</b>, plus a <b>story-failed stop</b>: a close below close(T-1) sells at the next open. The cell is chosen on the fit period only; the check period and the luck band (random liquid stocks that also rose over the same two closes, bought and exited the same way) are the honest numbers. No verdict under ${d.params.min_trades} trades. ${esc(ns)}</p>
    ${grid}</div>
    <div class="section-gap"></div><div class="grid g2">${cmpTables}</div>
    <div class="section-gap"></div>${after}
    <div class="section-gap"></div>${dateCard}
    <div class="section-gap"></div><div class="card"><div class="card-head"><h2>Latest events</h2></div>${recent}
      <ul class="small muted">${d.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>
      <div class="small muted">Stored ${esc((d.stored_at || d.computed || "").replace("T", " "))} · replays the real exit engine, so a run takes minutes: <span class="mono">jineeei pullback --market ${esc(d.market)}</span></div></div>`;
}

/** "Rally the day before results": the stored run of `jineeei eve-rally` (too heavy to run inside a request). */
async function rsEve(m) {
  const box = $("#rs-eve");
  if (!box) return;
  const seq = (rsEve.seq = (rsEve.seq || 0) + 1);
  let d;
  try { d = await api(`/api/research/eve-rally/${m}`); }
  catch (e) {
    if (seq !== rsEve.seq) return;
    box.innerHTML = `<div class="card"><div class="card-head"><h2>Rally the day before results</h2></div><div class="muted small">${esc(e.message || "Not available")}${e.hint ? ` · <span class="mono">${esc(e.hint)}</span>` : ""}</div></div>`;
    return;
  }
  if (seq !== rsEve.seq || !document.body.contains(box)) return;
  const c = d.counts || {};
  if (!d.ok) {
    box.innerHTML = `<div class="card"><div class="card-head"><h2>Rally the day before results</h2><span class="sub">stored run ${esc((d.stored_at || "").replace("T", " "))}</span></div>
      <p class="explain">${esc(d.reason || "No result.")}${c.filings != null ? ` ${fmt.num(c.no_release_time || 0)} of ${fmt.num(c.filings)} filings have no release time.` : ""}</p></div>`;
    return;
  }
  const cc = d.cell_counts, byk = Object.fromEntries(d.cells.map((x) => [x.key, x]));
  const per = (p) => p ? `${delta(p.avg, 2)} <span class="small muted">n ${fmt.num(p.n)}${p.win != null ? ` · won ${fmt.pctPlain(p.win)}` : ""}</span>` : "—";
  const cellCols = [
    { h: "Cell", s: (x) => x.label, f: (x) => `${esc(x.label)}${d.leads.includes(x.key) ? " ★" : ""}${x.tradable ? "" : ' <span class="small muted">(not tradable yet)</span>'}` },
    { h: "Fit", n: 1, s: (x) => x.fit.avg, f: (x) => per(x.fit) },
    { h: "Check", n: 1, s: (x) => x.check.avg, f: (x) => per(x.check) },
    { h: "Luck band (check)", n: 1, f: (x) => rsBand(x.check.band) },
    { h: "Verdict", f: (x) => mvChip(x.check.verdict) },
  ];
  const top = d.cells.filter((x) => x.fit.n >= 30 && x.check.n >= 30).slice(0, 15);
  const chosen = d.chosen ? byk[d.chosen] : null;
  const ctl = d.controls.flatMap((r) => ["react", ...Object.keys(r).filter((k) => /^drift\d+$/.test(k))].map((k) => ({ label: r.label, k, events: r.events, ...r[k] })));
  const bd = d.breakdown, inc = d.incremental || {}, mdl = inc.model, vp = d.volume_pattern;
  const grp = (title, rows) => rows?.length ? `<div class="small"><b>${esc(title)}</b>: ${rows.map((g) => `${esc(g.group)} ${g.avg == null ? "—" : fmt.pct(g.avg, 1)} <span class="muted">(${fmt.num(g.n)}${g.thin ? ", too few" : ""})</span>`).join(" · ")}</div>` : "";
  $("#rs-eve").innerHTML = `
    <div class="card"><div class="card-head"><h2>Rally the day before results</h2><span class="sub">T-1 excess return on volume · release time from the filing timestamp · stored run ${esc((d.stored_at || "").replace("T", " "))}</span></div>
      <p class="explain">${fmt.num(d.events)} results events (${fmt.num(d.fit_events)} fit before ${fmt.date(d.split)}, ${fmt.num(d.check_events)} check). ${fmt.num(c.with_release_time || 0)} of ${fmt.num(c.filings || 0)} filings have a release time; <b>${fmt.num(c.no_release_time || 0)} dropped</b> for none${c.no_prices ? `, ${fmt.num(c.no_prices)} more had no prices` : ""}.
      Released ${Object.entries(d.timing).map(([k, v]) => `${esc(k.replace("_", " "))} ${fmt.pctPlain(v.share)}`).join(" · ")}. Costs ${fmt.pct(d.cost, 2)} on trades.</p>
      <p class="explain"><b>${fmt.num(cc.tested)} cells tested</b>, ${fmt.num(cc.with_both_periods)} with 30+ events in both periods; ${fmt.num(cc.above_check)} above the luck band in the check period, <b>${fmt.num(cc.above_both)} in both</b>; about ${cc.expected_above_one_period} would be above in one period by chance.</p>
      <p class="explain">${d.proposal.passed ? chip("good", "lead") : chip("neutral", "nothing changed")} ${esc(d.proposal.reason)}</p>
      ${chosen ? `<h3>Chosen on the fit period</h3>${table(cellCols, [chosen], "", {})}` : ""}
      <h3>Best cells by the fit period</h3>${table(cellCols, top, "No cell has 30+ events in both periods.", { key: "rs-eve-cells" })}
      <p class="explain">★ above the band in both periods. B1/B2 buy at the T-1 close, which is not known live yet, so they are measurements only; B3 buys the T0 open for results released after the close or before the open.</p>
      <h3>Controls</h3>${table([
        { h: "Control", s: (r) => r.label, f: (r) => `${esc(r.label)} <span class="small muted">${fmt.num(r.events)} events</span>` },
        { h: "Outcome", f: (r) => r.k === "react" ? "T0 reaction" : `T0+${r.k.slice(5)} drift` },
        { h: "All", n: 1, s: (r) => r.all?.avg, f: (r) => per(r.all) },
        { h: "Check", n: 1, s: (r) => r.check?.avg, f: (r) => per(r.check) },
        { h: "Luck band (check)", n: 1, f: (r) => rsBand(r.check?.band) },
        { h: "Verdict", f: (r) => mvChip(r.check?.verdict) },
      ], ctl, "", { key: "rs-eve-ctl" })}
      ${bd ? `<h3>Breakdown of the reference cell</h3><div class="small muted">${esc(byk[bd.cell]?.label || "")} · ${fmt.num(bd.events)} events · patterns, no band</div>${grp("Year", bd.by_year)}${grp("Size", bd.by_size)}${grp("Sector", bd.by_sector)}${grp("Release timing", bd.by_timing)}` : ""}
      ${mdl ? `<h3>Beyond the 10-session run-up?</h3><p class="explain">Chance the T0 reaction is positive, check period (${fmt.num(mdl.check_n)} events): AUC without the eve inputs <b>${mdl.without.auc.toFixed(3)}</b>, with <b>${mdl.with.auc.toFixed(3)}</b> (shuffled band ${mdl.with.band[0].toFixed(3)} … ${mdl.with.band[2].toFixed(3)}, ${esc(mdl.verdict_with)}). Adds anything: <b>${mdl.adds ? "yes" : "no"}</b>.</p>` : ""}
      ${vp ? `<h3>Volume with no stored news (India)</h3><p class="explain">${Object.entries(vp.groups).filter(([, g]) => g.share_no_news != null).map(([k, g]) => `${esc(k.replace(/_/g, " "))}: ${fmt.num(g.no_news)} of ${fmt.num(g.events)} (${fmt.pctPlain(g.share_no_news)})`).join(" · ")}. ${esc(vp.note)}</p>` : ""}
      <div class="small muted">Text version: <span class="mono">jineeei eve-rally --market ${esc(m)}</span></div></div>`;
}

/** "52-week-low break": the stored run of `jineeei low-break` (what follows a close below the yearly low). */
async function rsLow(m) {
  const box = $("#rs-low");
  if (!box) return;
  const seq = (rsLow.seq = (rsLow.seq || 0) + 1);
  const head = (sub) => `<div class="card-head"><h2>52-week-low break</h2>${sub ? `<span class="sub">${sub}</span>` : ""}</div>`;
  let d;
  try { d = await api(`/api/research/low-break/${m}`); }
  catch (e) {
    if (seq !== rsLow.seq) return;
    box.innerHTML = `<div class="card">${head("")}<div class="muted small">${esc(e.message || "Not available")}${e.hint ? ` · <span class="mono">${esc(e.hint)}</span>` : ""}</div></div>`;
    return;
  }
  if (seq !== rsLow.seq || !document.body.contains(box)) return;
  const stored = `stored run ${esc((d.stored_at || "").replace("T", " "))}`;
  if (!d.ok) { box.innerHTML = `<div class="card">${head(stored)}<p class="explain">${esc(d.reason || "No result.")}</p></div>`; return; }
  const g = store.get("rs-low-g") || "all", names = { all: "All liquid", top: `Top ${d.top_n} by value`, rest: "The rest" };
  const rows = d.rows.filter((r) => r.group === g), cc = d.cell_counts, cl = d.clustering, pl = d.plan;
  const share = (p) => p && p.n ? `${fmt.pctPlain(p.avg, 0)} <span class="small muted">n ${fmt.num(p.n)}</span>` : "—";
  const ret = (p) => p && p.n ? `${delta(p.avg, 2)} <span class="small muted">n ${fmt.num(p.n)} · worst 5% ${fmt.pct(p.p5, 1)}</span>` : "—";
  const withV = (p, f) => `${f(p)} ${p && p.verdict && p.verdict !== "too_few" ? mvChip(p.verdict) : ""}${p && p.band ? `<div class="small muted">luck ${rsBand(p.band)}</div>` : ""}`;
  const depthCol = { h: "Depth below the old low", s: (r) => r.depth, f: (r) => `${r.depth ? `at least ${r.depth} weekly moves` : "every break"} <span class="small muted">${fmt.num(r.events.all)} (fit ${fmt.num(r.events.fit)}, check ${fmt.num(r.events.check)})</span>` };
  const rec = table([depthCol, ...[5, 10, 20].map((w) => ({ h: `Back above in ${w}`, n: 1, f: (r) => r.outcomes[`reclaim${w}`] ? withV(r.outcomes[`reclaim${w}`].check, share) : "—" }))], rows, "No breaks.", {});
  const hs = [...new Set(Object.keys(rows[0]?.outcomes || {}).filter((k) => k.startsWith("hold")).map((k) => k.slice(4)))];
  const flat = rows.flatMap((r) => hs.map((h) => ({ r, h })));
  const rets = table([
    { h: "Depth", f: (x) => `${x.r.depth ? `≥ ${x.r.depth}` : "all"} <span class="small muted">${x.h} sessions</span>` },
    { h: "(a) sell, vs holding", n: 1, f: (x) => withV(x.r.outcomes[`sell${x.h}`].check, ret) },
    { h: "(b) hold", n: 1, f: (x) => withV(x.r.outcomes[`hold${x.h}`].check, ret) + (x.r.outcomes[`hold${x.h}`].check.excess_avg != null ? `<div class="small muted">vs market ${fmt.pct(x.r.outcomes[`hold${x.h}`].check.excess_avg, 1)}</div>` : "") },
    { h: "(c) buy back on the reclaim", n: 1, f: (x) => withV(x.r.outcomes[`buy${x.h}`].check, ret) },
    { h: "(d) add a third", n: 1, f: (x) => withV(x.r.outcomes[`add${x.h}`].check, ret) },
  ], flat, "No breaks.", {});
  const pp = (p) => `${esc(p.reason || "")}`;
  box.innerHTML = `<div class="card">${head(`first close below the 252-session low · stored run ${esc((d.stored_at || "").replace("T", " "))}`)}
    <p class="explain">${fmt.num(d.events)} breaks (${fmt.num(d.fit_events)} fit before ${fmt.date(d.split)}, ${fmt.num(d.check_events)} check), ${fmt.date(d.window[0])} to ${fmt.date(d.window[1])}. Depth is measured in the stock's normal weekly move (${esc(d.weekly_move_note)}). Costs ${fmt.pct(d.cost, 2)} on trades; no verdict under 30 events. The luck band is random days of the same stocks with the old low the same distance above the close.</p>
    <p class="explain">${fmt.num(cc.with_both_periods)} cells with 30+ events in both periods: <b>${fmt.num(cc.above_both)}</b> above the band in both, <b>${fmt.num(cc.below_both)}</b> below in both; about ${cc.expected_one_period} would be above in one period by chance. The 10 busiest days hold ${fmt.pctPlain(cl.busiest_10_days_share, 0)} of the breaks (busiest ${esc(cl.busiest_day)}: ${fmt.num(cl.busiest_day_events)}), so read (b) with its “vs market” line.</p>
    ${(d.cases || []).map((c) => `<div class="small">${c.found ? `<b>${esc(c.symbol)}</b>: broke ${fmt.date(c.break_date)}, ${fmt.pct(c.depth_pct, 1)} below its old low (${c.units.toFixed(1)} weekly moves); ${c.reclaimed_after ? `back above after ${c.reclaimed_after} sessions` : `not back above in ${c.sessions_since} sessions`}` : `<b>${esc(c.symbol)}</b>: no break found near ${esc(c.date)} in the stored data`}</div>`).join("")}
    <div class="row-gap">${seg("rslg", Object.entries(names).map(([k, v]) => [k, v]), g)}</div>
    <h3>Back above the old low (check period)</h3>${rec}
    <h3>What to do at the break: returns from the break close (check period)</h3>${rets}
    <p class="explain">All returns are per unit of the position's value at the break close. (a) is the sale compared with holding; (c) sells at the break close and buys back on the first close above the old low within ${d.buyback_window || 20} sessions (cash if none); (d) adds a third of the position at the break close.</p>
    <h3>Holding-plan defaults (proposal; nothing changes until you run <span class="mono">jineeei low-break-approve</span>)</h3>
    <div class="small"><b>Proof-line depth</b>: ${pl.proof_depth != null ? `${pl.proof_depth} weekly moves` : "none proven"} · ${pp(pl.proof)}</div>
    <div class="small"><b>Buy-back window</b>: ${pl.buyback_window != null ? `${pl.buyback_window} sessions` : "none proven"} · ${pp(pl.buyback)}</div>
    <div class="small muted">Text version: <span class="mono">jineeei low-break --market ${esc(m)}</span></div></div>`;
  onSeg(box, "rslg", (v) => { store.set("rs-low-g", v); rsLow(m); });
}

/** "Results-day direction": can the sign of the results-day move be guessed the day before? */
function rsDirection(dr) {
  const b = dr.base, sh = (x) => (x == null ? "—" : fmt.pctPlain(x, 1));
  const inputs = dr.inputs.map((i) => ({ ...i }));
  const models = Object.entries(dr.models).map(([k, m]) => ({ k, ...m }));
  const driverName = (f) => (dr.inputs.find((i) => i.feature === f) || {}).label || f;
  return `<div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Results-day direction</h2><span class="sub">can the move on the report day be guessed the day before? · expected to be weak</span></div>
      <p class="explain">Every filing: was the first reaction (day before → first close after) negative, and was it a big move (more than ${dr.big_mult}× the stock's usual results move)?
      Overall <b>${sh(b.all.share_neg)}</b> of reactions were negative (${fmt.num(b.all.n)} filings; fit ${sh(b.fit.share_neg)}, check ${sh(b.check.share_neg)}), and ${sh(b.all.share_big)} were big moves.
      If nothing below beats its luck band, that is itself the answer: don't hold through results on a hunch.</p>
      ${table([
        { h: "Known the day before", s: (i) => i.label, f: (i) => `${esc(i.label)}${i.missing ? ' <span class="small muted">(not available yet)</span>' : ""}` },
        { h: "Negative reactions · bottom fifth → top fifth (check)", n: 1, f: (i) => (i.missing ? "—" : `${sh(i.rows[0].check.neg)} → ${sh(i.rows[i.rows.length - 1].check.neg)}`) },
        { h: "Top minus bottom", n: 1, s: (i) => i.gap_neg_check, f: (i) => (i.gap_neg_check == null ? "—" : delta(i.gap_neg_check, 1)) },
        { h: "Luck band for that gap", n: 1, f: (i) => (i.gap_band ? rsBand(i.gap_band) : "—") },
        { h: "Verdict", s: (i) => ({ above: 0, inside: 1, too_few: 2, below: 3 })[i.verdict ?? "too_few"], f: (i) => (i.missing ? "" : mvChip(i.verdict)) },
      ], inputs, "", { key: "rs-dir-inputs" })}
      <p class="explain">Fifth edges are set on the fit filings and applied unchanged to the check filings. A gap only counts if it is outside the band of the same gap with the labels shuffled. Fewer than ${30} filings in a fifth: no verdict.${dr.pending_inputs.length ? " Free cash flow inputs need the quarterly cash-flow tables (not stored yet)." : ""}</p>
      ${table([
        { h: "Model (logistic, fitted on fit, scored on check)", s: (m) => m.label, f: (m) => `<b>${esc(m.label)}</b> <span class="small muted">· ${fmt.num(m.fit_n)} fit · ${fmt.num(m.check_n)} check</span>` },
        { h: "AUC (0.5 = coin flip)", n: 1, s: (m) => m.auc, f: (m) => (m.auc == null ? "—" : m.auc.toFixed(3)) },
        { h: "Band if labels shuffled", n: 1, f: (m) => (m.auc_band ? `<span class="nowrap num">${m.auc_band[0].toFixed(3)} … ${m.auc_band[2].toFixed(3)}</span>` : "—") },
        { h: "Low → high predicted (actual rate)", n: 1, f: (m) => (m.by_prob ? m.by_prob.map((g) => sh(g.actual)).join(" → ") : "—") },
        { h: "Strongest inputs", f: (m) => (m.drivers ? m.drivers.slice(0, 3).map((x) => `<span class="small">${esc(driverName(x.feature))}</span>`).join(" · ") : "") },
        { h: "Verdict", s: (m) => ({ above: 0, inside: 1, too_few: 2, below: 3 })[m.verdict], f: (m) => mvChip(m.verdict) },
      ], models, "", { key: "rs-dir-models" })}
    </div>`;
}

async function runResults(m, years, fresh = false) {
  const box = $("#rs-out");
  if (!box) return;
  const seq = (runResults.seq = (runResults.seq || 0) + 1);
  box.innerHTML = `<div class="card loading">${fresh ? "Queuing the study for the job runner…" : "Loading the last stored run…"}</div>`;
  let d;
  try { d = await readStudy(`/api/research/results/${m}?years=${years}`, box, { fresh }); }
  catch (e) {
    if (seq !== runResults.seq) return;
    showError(box, e, { title: e.code === "no_data" ? "Nothing to study yet" : "The study didn't run", runNow: () => runResults(m, years, true), kind: e.code === "no_data" ? "warning" : "critical" });
    return;
  }
  if (seq !== runResults.seq || !document.body.contains(box)) return;
  const sn = d.sell_news, after = [];
  Object.entries(d.after).forEach(([b, x]) => Object.entries(x.drifts).forEach(([h, y]) => after.push({ k: `${b}:${h}`, bucket: b, h, events: x.events, ...y })));
  const cond = d.conditions.filter((c) => !c.missing);
  const lastRow = (c, half, col) => c.rows[c.rows.length - 1][half][col], firstRow = (c, half, col) => c.rows[0][half][col];
  const dk = `drift${Math.max(...d.params.drifts)}`, rk = `runup${Math.max(...d.params.runups)}`;
  box.innerHTML = `
    <div class="grid g4">
      <div class="card tile"><div class="label">Results filings studied</div><div class="value">${fmt.num(d.events)}</div><div class="meta">${fmt.date(d.window[0])} – ${fmt.date(d.window[1])}</div></div>
      <div class="card tile"><div class="label">Fit / check split</div><div class="value">${fmt.date(d.split)}</div><div class="meta">${fmt.num(d.fit_events)} fit · ${fmt.num(d.check_events)} check</div></div>
      <div class="card tile"><div class="label">Average reaction</div><div class="value">${delta(d.react.all.avg, 2)}</div><div class="meta">day before → first close after</div></div>
      <div class="card tile"><div class="label">Big moves on results</div><div class="value">${fmt.num(d.buckets.gain)} up · ${fmt.num(d.buckets.weak)} down</div><div class="meta">±5% on ≥2× volume · ${fmt.num(d.buckets.drop)} fell ≥10%</div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Run-up into results</h2><span class="sub">buy 1–2 weeks before the filing, sell the day before · after costs</span></div>
      ${table(rsCols({ h: "Bought", f: (r) => `<b>${esc(rsH(r.k))}</b>` }), rsWinRows(d.runup), "", { key: "rs-runup" })}
      <p class="explain">Does buying before results pay? The "before results" Movers rule and the new “Strong stock 5–10 sessions before results” rule (Movers tab, with “Sell before results”) pick the stocks; this row is every liquid stock.</p></div>
    <div class="section-gap"></div>
    <div>
      <div class="card"><div class="card-head"><h2>Sell the news?</h2><span class="sub">reaction · no cost</span></div>
        ${table(rsCols({ h: "Filings", f: (r) => `<b>${esc(r.label)}</b>` }), [
          { label: "All filings", ...d.react },
          ...(sn.hot ? [{ label: `After a 20-session run-up ≥ ${fmt.pct(sn.edge, 1)} (top fifth)`, ...sn.hot }] : []),
          { label: "The other four fifths", ...sn.rest },
        ], "", { key: "rs-sell" })}
        <p class="explain">If the stocks that ran up most react worse than the rest, the run-up was the market buying the result in advance.</p></div>
      <div class="section-gap"></div>
      <div class="card"><div class="card-head"><h2>How stocks reacted</h2><span class="sub">filings by reaction</span></div><div id="rs-hist"></div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>After the reaction</h2><span class="sub">buy the first close after the filing · after costs</span></div>
      ${table(rsCols({ h: "Reaction · held", s: (r) => r.k, f: (r) => `<b>${esc(RS_BUCKET[r.bucket])}</b> <span class="small muted">· ${fmt.num(r.events)} filings · ${esc(rsH(r.h))}</span>` }), after, "", { key: "rs-after" })}
      <p class="explain">“Rose on volume” is the Movers lead <i>Up on volume right after results</i> (earnings drift). “Fell ≥ 10%” asks whether a J&K-style drop rebounds or keeps falling; “Fell ≥ 5% on volume” is the new avoid list. Below the luck band = worse than random stocks.</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>What separates them</h2><span class="sub">bottom vs top fifth of each condition; fifth edges set on fit, applied to check</span></div>
      ${table([
        { h: "Condition (known the day before)", s: (c) => c.label, f: (c) => `${esc(c.label)}${c.after_only ? ' <span class="small muted">(known only after the filing)</span>' : ""}` },
        { h: `${rsH(dk)} after · fit bottom → top`, n: 1, f: (c) => `${delta(firstRow(c, "fit", dk), 1)} → ${delta(lastRow(c, "fit", dk), 1)}` },
        { h: "check bottom → top", n: 1, s: (c) => (lastRow(c, "check", dk) ?? 0) - (firstRow(c, "check", dk) ?? 0), f: (c) => `${delta(firstRow(c, "check", dk), 1)} → ${delta(lastRow(c, "check", dk), 1)}` },
        { h: "Same direction both halves?", f: (c) => c.same_sign == null ? "—" : c.same_sign ? chip("good", "yes") : chip("neutral", "no") },
        { h: "Reaction · check bottom → top", n: 1, f: (c) => `${delta(firstRow(c, "check", "react"), 1)} → ${delta(lastRow(c, "check", "react"), 1)}` },
        { h: `Run-up ${rsH(rk)} · check bottom → top`, n: 1, f: (c) => c.after_only ? "—" : `${delta(firstRow(c, "check", rk), 1)} → ${delta(lastRow(c, "check", rk), 1)}` },
      ], cond, "No condition has enough data yet.", { key: "rs-cond" })}
      <p class="explain">A condition only matters if top beats bottom (or the reverse) in <b>both</b> halves. ${d.conditions.filter((c) => c.missing).map((c) => esc(c.label)).join(", ") || "None"} ${d.conditions.some((c) => c.missing) ? "had too little data (results history, or the feature table for P/E vs peers)." : ""}</p></div>
    ${d.direction ? rsDirection(d.direction) : ""}
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Latest filings</h2><span class="sub">newest first</span></div>
      ${table([
        { h: "Stock", s: (r) => r.symbol, f: (r) => stockLink(m, r.symbol) },
        { h: "Filed", s: (r) => r.filing_date, f: (r) => fmt.date(r.filing_date) },
        { h: "Run-up (20 sessions)", n: 1, s: (r) => r.prerun20, f: (r) => delta(r.prerun20, 1) },
        { h: "Reaction", n: 1, s: (r) => r.react, cls: (r) => tint(r.react, 0.05), f: (r) => `${delta(r.react, 1)} <span class="small muted">${fmt.x(r.react_vol)}</span>` },
        { h: "Own past reactions", n: 1, s: (r) => r.past_react, f: (r) => delta(r.past_react, 1) },
        { h: "1 week after", n: 1, s: (r) => r.drift5, f: (r) => delta(r.drift5, 1) },
        { h: "1 month after", n: 1, s: (r) => r.drift20, f: (r) => delta(r.drift20, 1) },
        { h: "Group", f: (r) => `<span class="small">${esc(RS_BUCKET[r.bucket])}</span>` },
      ], d.latest, "", { key: "rs-latest" })}</div>
    <div class="section-gap"></div>
    <div class="small muted">Computed ${esc(d.computed.replace("T", " "))} · ${Object.entries(d.sources).map(([k, v]) => `${esc(k)} ${fmt.num(v)}`).join(" · ")} · text version: <span class="mono">jineeei results-study --market ${m}</span></div>`;
  const h = d.react_dist, e = h.edges;
  barChart($("#rs-hist", box), { labels: h.counts.map((_, i) => i === 0 ? `< ${fmt.pct(e[1], 0)}` : i === h.counts.length - 1 ? `> ${fmt.pct(e[i], 0)}` : `${fmt.pct(e[i], 0)}…${fmt.pct(e[i + 1], 0)}`),
    values: h.counts, time: false, color: cssVar("--s1"), yFmt: (v) => fmt.num(v), height: 200 });
}

/* ------------------------------------------------------------------ Research · Strong results */
const SR_KEYS = { m: "sr-m", years: "sr-years", growth: "sr-growth", drop: "sr-drop", target: "sr-target", stop: "sr-stop", hold: "sr-hold", entry: "sr-entry" };
const SR_DEF = { m: "IN", years: "5", growth: "0.3", drop: "0.2", target: "0.15", stop: "0.08", hold: "20", entry: "close_t0" };
const SR_SET = { good: "Good results (G1–G6)", good_q1: "Good results + revenue backs it (Q1)", turnaround: "Turnaround: loss → profit", all: "All results filings (baseline)" };
const SR_BR = { year: "Year", size: "Profit size", prerun: "Run-up before (Q5)", confirmed: "Market reaction (Q4)", sector: "Sector", valuation: "P/E vs peers (Q8)",
  q1: "Revenue (Q1)", dilution: "Dilution filings (Q7)", falls: "Own reaction history (Q6)",
  oneoff: "Other income / one-offs (Q2)", bank_core: "Bank core income (Q3)" };
const srParams = () => Object.fromEntries(Object.entries(SR_KEYS).map(([k, key]) => [k, store.get(key, SR_DEF[k])]));
const srMoney = (v, m) => v == null ? "—" : m === "IN" ? `₹${(v / 1e7).toLocaleString("en-IN", { maximumFractionDigits: 0 })} cr` : `$${fmt.compact(v)}`;
function srBars(qs) {
  const v = (qs || []).map((x) => x == null ? 0 : x), mx = Math.max(1e-9, ...v.map(Math.abs));
  return `<span class="qbars" title="Profit, oldest (q-5) to newest (q)">${v.map((x, i) => `<i class="${x < 0 ? "neg" : ""}${i === v.length - 1 ? " last" : ""}" style="height:${Math.max(2, Math.round(Math.abs(x) / mx * 18))}px"></i>`).join("")}</span>`;
}
function srFlags(r) {
  const f = [];
  if (!r.q1) f.push(chip("warning", "revenue doesn't back it"));
  if (r.flag_dilution) f.push(chip("critical", "pending dilution"));
  if (r.flag_falls) f.push(chip("warning", "falls on results"));
  if (r.flag_oneoff) f.push(chip("warning", "profit from other income"));
  if (r.flag_bank) f.push(chip("warning", "weak bank core income"));
  if (r.flag_next_results) f.push(chip("warning", "results in hold"));
  return f.join(" ") || '<span class="small muted">none</span>';
}

async function pageStrong(root) {
  const p = srParams();
  const set = (k, v) => { p[k] = v; store.set(SR_KEYS[k], v); };
  root.innerHTML = `
    <div class="card">
      <div class="card-head"><h2>Strong results · does a big profit jump lead to +${fmt.pctPlain(+p.target)} in a month?</h2><span class="sub">your rule, tested on stored history</span></div>
      <div class="controls">
        <div class="field">Market${seg("srm", [["IN", "India"], ["US", "US"]], p.m)}</div>
        <div class="field">History${seg("sry", [["3", "3y"], ["5", "5y"], ["8", "8y"]], p.years)}</div>
        <div class="field">Profit growth q/q and y/y above${seg("srg", [["0.2", "20%"], ["0.3", "30%"], ["0.5", "50%"]], p.growth)}</div>
        <div class="field">Largest fall allowed in last 4 quarters${seg("srd", [["0.15", "15%"], ["0.2", "20%"], ["0.3", "30%"]], p.drop)}</div>
      </div>
      <div class="controls">
        <div class="field">Buy at${seg("sre", [["close_t0", "close after results"], ["open_t1", "next open"], ["confirm", "day after, if confirmed"]], p.entry)}</div>
        <div class="field">Take profit${seg("srt", [["0.1", "+10%"], ["0.15", "+15%"], ["0.2", "+20%"]], p.target)}</div>
        <div class="field">Stop${seg("srs", [["0", "none"], ["0.05", "−5%"], ["0.08", "−8%"], ["0.1", "−10%"]], p.stop)}</div>
        <div class="field">Hold at most${seg("srh", [["10", "2 weeks"], ["20", "1 month"], ["40", "2 months"]], p.hold)}</div>
        <button class="btn primary" id="sr-run">Run study</button>
      </div>
      <details class="help"><summary>The rule and how to read this</summary>
        <p class="explain"><b>Good results</b> for quarter q, filed on date F: net profit up more than the chosen % on the previous quarter <b>(G1)</b> and on the same quarter last year <b>(G2)</b>; profit positive in q, q-1 and q-4 <b>(G3)</b>; profit at least ₹10 cr / $5 M and the stock liquid the day before F <b>(G4)</b>; no loss and no quarter-on-quarter fall above the chosen % in the last four quarters <b>(G5)</b>; consolidated figures compared with consolidated, standalone only when there are none <b>(G6)</b>.
        J&K Bank checks: revenue up ≥10% y/y and ≥ a third of the profit growth <b>(Q1)</b>; the market's reaction <b>(Q4)</b>; the run-up before <b>(Q5)</b>; the stock's own reaction to its last four results <b>(Q6)</b>; a QIP / OFS / preferential / rights / promoter-sale filing in the 180 days before without an allotment or completion notice <b>(Q7)</b>; P/E vs peers <b>(Q8)</b>. Other income / one-offs (Q2) and bank NII vs loans (Q3) need fields the results parser doesn't store yet.
        <b>Trade:</b> buy as chosen; sell at the first daily close at the take profit or the stop, else after the holding period; costs deducted. <b>Compared with</b> every results filing of the same stocks (is it <i>good</i> results, or just results?) and random liquid stocks bought the same way on the same days (luck band). <b>Fit / check:</b> filings before the split date choose; only the check period counts.
        <b>Filing dates:</b> quarters without a real filing date (India: the stored date equals the SEBI deadline and no results date is known; US: no 8-K earnings release found) are left out.</p></details>
    </div>
    <div class="section-gap"></div><div id="sr-out"></div>
    <div class="section-gap"></div><div id="sr-pb"></div>`;
  onSeg(root, "srm", (v) => { set("m", v); pageStrong(root); });
  [["sry", "years"], ["srg", "growth"], ["srd", "drop"], ["sre", "entry"], ["srt", "target"], ["srs", "stop"], ["srh", "hold"]].forEach(([n, k]) =>
    onSeg(root, n, (v) => { set(k, v); $$(`[data-seg="${n}"] button`, root).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); }));
  $("#sr-run", root).addEventListener("click", () => runStrong(p, true));
  runStrong(p);
  pbCard($("#sr-pb"), p.m, "strong");
}

async function runStrong(p, fresh = false) {
  const box = $("#sr-out"), btn = $("#sr-run");
  if (!box) return;
  const seq = (runStrong.seq = (runStrong.seq || 0) + 1);
  btn.disabled = true;
  box.innerHTML = `<div class="card loading">${fresh ? "Queuing the study for the job runner…" : "Loading the last stored run…"}</div>`;
  const qs = new URLSearchParams({ years: p.years, growth: p.growth, drop: p.drop, target: p.target, stop: p.stop, hold: p.hold, entry: p.entry });
  let d;
  try { d = await readStudy(`/api/research/strong-results/${p.m}?${qs}`, box, { fresh }); }
  catch (e) {
    if (seq !== runStrong.seq) return;
    showError(box, e, { title: e.code === "no_data" ? "Nothing to study yet" : "The study didn't run", runNow: () => runStrong(p, true), kind: e.code === "no_data" ? "warning" : "critical" });
    return;
  } finally { if (seq === runStrong.seq) btn.disabled = false; }
  if (seq !== runStrong.seq || !document.body.contains(box)) return;
  renderStrong(box, d, p);
}

function renderStrong(box, d, p) {
  const m = p.m, P = d.params || {}, cov = d.coverage || {};
  const cur = d.current || [];
  const curCard = `<div class="card"><div class="card-head"><h2>Qualifying now</h2><span class="sub">filed in the last ${d.pool_days || 14} days · liquid the day before</span></div>
    ${table([
      { h: "Stock", s: (r) => r.symbol, f: (r) => `${stockLink(m, r.symbol)}${r.in_pool ? ` ${chip("good", "in pool")}` : ""}` },
      { h: "Quarter to", s: (r) => r.period_end, f: (r) => fmt.date(r.period_end) },
      { h: "Filed", s: (r) => r.filing_date, f: (r) => fmt.date(r.filing_date) },
      { h: "Profit", n: 1, s: (r) => r.profit, f: (r) => srMoney(r.profit, m) },
      { h: "q/q", n: 1, s: (r) => r.qoq, f: (r) => delta(r.qoq, 0) },
      { h: "y/y", n: 1, s: (r) => r.yoy, f: (r) => delta(r.yoy, 0) },
      { h: "Revenue y/y", n: 1, s: (r) => r.rev_yoy, f: (r) => delta(r.rev_yoy, 0) },
      { h: "Last 6 quarters", f: (r) => srBars(r.quarters) },
      { h: "Reaction", n: 1, s: (r) => r.react, f: (r) => r.react == null ? '<span class="small muted">not yet</span>' : `${delta(r.react, 1)} <span class="small muted">${fmt.x(r.react_vol)}</span>${r.confirmed ? "" : ` ${chip("neutral", "not confirmed")}`}` },
      { h: "Run-up before", n: 1, s: (r) => r.prerun20, f: (r) => delta(r.prerun20, 1) },
      { h: "Close", n: 1, s: (r) => r.close, f: (r) => fmt.price(r.close, m) },
      { h: "Checks", f: (r) => srFlags(r) },
    ], cur, "No stock passes the rule with results filed in the last two weeks.", { key: "sr-cur", sort: [5, "desc"] })}
    <div class="controls"><button class="btn" id="sr-pool" ${cur.length ? "" : "disabled"}>＋ Put these in Recommended stocks</button>
      <span class="small muted">The nightly job adds them too. Each stays in the pool two weeks; the models then score it with the rest. Research, not advice: the study below says whether the rule has beaten luck.</span></div></div>`;
  if (!d.ok) {
    box.innerHTML = `<div class="banner warning"><div class="ico">!</div><div><b>Not enough history to test the rule</b>${esc(d.reason || "")}</div></div><div class="section-gap"></div>${curCard}`;
    wireStrongPool(box, d, p);
    return;
  }
  const g = d.sets.good, gc = g.check, best = d.grid.best;
  const ok = gc.verdict === "above";
  const banner = `<div class="banner ${ok ? "good" : gc.verdict === "too_few" ? "warning" : "info"}"><div class="ico">${ok ? "✓" : "i"}</div><div>
    <b>${ok ? "Good results beat luck on the check period — confirm before trusting it" : gc.verdict === "too_few" ? `Too few good-results trades on the check period for a verdict (${fmt.num(gc.n)} of ${d.min_events} needed)` : gc.verdict === "below" ? "Good results did worse than random stocks on the check period" : "No edge yet: good results did no better than random stocks on the check period"}</b>
    ${fmt.num(g.events)} filings passed the rule. On the check period (from ${fmt.date(d.split)}) they averaged <strong>${fmt.pct(gc.avg, 2)}</strong> per trade (${fmt.num(gc.n)} trades) vs a luck band of ${rsBand(gc.band)};
    ${fmt.pctPlain(g.all.hit_target)} of all their trades touched +${fmt.pctPlain(P.target)} within ${P.hold} sessions, against ${fmt.pctPlain(d.sets.all.all.hit_target)} for all results filings.
    ${best ? `<br>Best grid cell on fit (growth &gt; ${fmt.pctPlain(best.growth)}, +${fmt.pctPlain(best.target)} / ${best.stop ? "−" + fmt.pctPlain(best.stop) : "no stop"} / ${best.hold} sessions): check ${fmt.pct(best.check.avg, 2)} (${fmt.num(best.check.n)}) vs ${rsBand(best.check_band)} — ${mvChip(best.check_verdict)}.` : ""}
  </div></div>`;
  const setRows = Object.entries(d.sets).map(([k, x]) => ({ k, ...x }));
  const hold = +p.hold;
  const cells = d.grid.cells.filter((c) => c.hold === hold);
  const exits = [];
  d.grid.dims.target.forEach((t) => d.grid.dims.stop.forEach((s) => exits.push([t, s])));
  const isBest = (c) => best && c.growth === best.growth && c.hold === best.hold && c.target === best.target && c.stop === best.stop;
  const gridHtml = `<div class="tbl-wrap"><table><thead><tr><th>Growth above</th>${exits.map(([t, s]) => `<th class="n">+${fmt.pctPlain(t)} / ${s ? "−" + fmt.pctPlain(s) : "no stop"}</th>`).join("")}</tr></thead><tbody>
    ${d.grid.dims.growth.map((gr) => `<tr><td><b>${fmt.pctPlain(gr)}</b></td>${exits.map(([t, s]) => { const c = cells.find((x) => x.growth === gr && x.target === t && x.stop === s); const a = c && c.all;
      return `<td class="n ${a && a.n ? tint(a.avg, 0.03) : ""}${c && isBest(c) ? " cell-best" : ""}" title="${c ? `fit ${fmt.pct(c.fit.avg, 2)} (${c.fit.n || 0}) · check ${fmt.pct(c.check.avg, 2)} (${c.check.n || 0})` : ""}">${a && a.n ? `${fmt.pct(a.avg, 1)}<div class="small muted">${a.n}</div>` : "—"}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>`;
  const brRows = [];
  Object.entries(d.breakdowns).forEach(([k, rows]) => rows.forEach((r, i) => brRows.push({ br: k, first: i === 0, ...r })));
  box.innerHTML = `${banner}<div class="section-gap"></div>${curCard}<div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Good results vs all results vs luck</h2><span class="sub">${esc(d.entries[P.entry])} · +${fmt.pctPlain(P.target)} / ${P.stop ? "−" + fmt.pctPlain(P.stop) : "no stop"} / ${P.hold} sessions · costs ${fmt.pct(P.cost, 2)}</span></div>
      ${table([
        { h: "Filings", f: (r) => `<b>${esc(SR_SET[r.k])}</b>` },
        { h: "Trades", n: 1, s: (r) => r.all.n, f: (r) => fmt.num(r.all.n) },
        { h: `Touched +${fmt.pctPlain(P.target)}`, n: 1, s: (r) => r.all.hit_target, f: (r) => fmt.pctPlain(r.all.hit_target) },
        { h: "Touched −10%", n: 1, s: (r) => r.all.hit_down10, f: (r) => fmt.pctPlain(r.all.hit_down10) },
        { h: "Average trade", n: 1, s: (r) => r.all.avg, cls: (r) => tint(r.all.avg, 0.03), f: (r) => delta(r.all.avg, 2) },
        { h: "Median", n: 1, s: (r) => r.all.median, f: (r) => delta(r.all.median, 1) },
        { h: "Win rate", n: 1, s: (r) => r.all.win, f: (r) => fmt.pctPlain(r.all.win) },
        { h: "Worst", n: 1, s: (r) => r.all.worst, f: (r) => delta(r.all.worst, 1) },
        { h: "Fit avg", n: 1, s: (r) => r.fit.avg, f: (r) => delta(r.fit.avg, 2) },
        { h: "Check avg", n: 1, s: (r) => r.check.avg, cls: (r) => tint(r.check.avg, 0.03), f: (r) => `${delta(r.check.avg, 2)} <span class="small muted">${fmt.num(r.check.n)}</span>` },
        { h: "Luck band (check)", n: 1, f: (r) => rsBand(r.check.band) },
        { h: "Verdict", f: (r) => mvChip(r.check.verdict) },
      ], setRows, "", { key: "sr-sets" })}
      <p class="explain">"Touched" counts a daily close at that level within the holding period, whatever the stop did. The question that matters: is <b>Good results</b> above both <b>All results filings</b> and the luck band on the check period?</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Thresholds × exits · average trade, ${hold} sessions</h2><span class="sub">good results, whole period · hover a cell for fit / check</span></div>
      ${gridHtml}
      <p class="explain">Outlined: the cell chosen on the fit period alone (by the lower 95% bound of its average). The best-looking cell in a grid is always optimistic; only the chosen cell's check result, in the banner, is evidence.</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Which checks matter</h2><span class="sub">good-results trades split by each J&K check · whole period</span></div>
      ${table([
        { h: "Split by", f: (r) => r.first ? `<b>${esc(SR_BR[r.br] || r.br)}</b>` : "" },
        { h: "Group", f: (r) => esc(r.group) },
        { h: "Good: trades", n: 1, f: (r) => fmt.num(r.good?.n) },
        { h: `Good: touched +${fmt.pctPlain(P.target)}`, n: 1, f: (r) => fmt.pctPlain(r.good?.hit_target) },
        { h: "Good: avg trade", n: 1, cls: (r) => tint(r.good?.avg, 0.03), f: (r) => delta(r.good?.avg, 2) },
        { h: "All filings: trades", n: 1, f: (r) => fmt.num(r.all?.n) },
        { h: "All filings: avg trade", n: 1, f: (r) => delta(r.all?.avg, 2) },
      ], brRows, "")}
      <p class="explain">Small groups (under ~30 trades) are noise. A check earns its place only if it separates good from bad trades here <i>and</i> later in the paper record.</p></div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>From results stored to good results</h2><span class="sub">every quarter, ${esc(m === "IN" ? "India" : "US")}</span></div>
        ${table([{ h: "Step", f: (r) => esc(r.step) }, { h: "Quarters", n: 1, f: (r) => fmt.num(r.n) }], d.funnel, "")}</div>
      <div class="card"><div class="card-head"><h2>Results history stored</h2><span class="sub">the rule needs q to q-5 before every filing</span></div>
        <p class="small">${fmt.num(cov.quarters)} quarters of ${fmt.num(cov.stocks)} stocks · median ${cov.median_quarters ?? "—"} per stock · ${fmt.num(cov.stocks_6plus)} stocks with 6+ · ${fmt.date(cov.earliest)} – ${fmt.date(cov.latest)} · real filing dates ${fmt.pctPlain(cov.real_dates)}</p>
        ${table([{ h: "Year", f: (r) => String(r.year) }, { h: "Quarters", n: 1, f: (r) => fmt.num(r.quarters) }, { h: "Real filing date", n: 1, f: (r) => fmt.num(r.real_dates) }, { h: "With 6 quarters", n: 1, f: (r) => fmt.num(r.with_6) }], cov.by_year || [], "")}
        <p class="explain">${m === "IN" ? "India history grows as the background collector fills older quarters (Data page). More years → more filings → a firmer verdict." : "US history comes from SEC; run <span class=\"mono\">jineeei fundamentals --market US --history 24</span> for more quarters and <span class=\"mono\">jineeei us-events --from 2021-01-01</span> for filing dates."}</p></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Latest good-results filings and what followed</h2><span class="sub">newest first</span></div>
      ${table([
        { h: "Stock", s: (r) => r.symbol, f: (r) => stockLink(m, r.symbol) },
        { h: "Filed", s: (r) => r.filing_date, f: (r) => fmt.date(r.filing_date) },
        { h: "Profit", n: 1, s: (r) => r.profit, f: (r) => srMoney(r.profit, m) },
        { h: "q/q", n: 1, s: (r) => r.qoq, f: (r) => delta(r.qoq, 0) },
        { h: "y/y", n: 1, s: (r) => r.yoy, f: (r) => delta(r.yoy, 0) },
        { h: "Last 6 quarters", f: (r) => srBars(r.quarters) },
        { h: "Reaction", n: 1, s: (r) => r.react, f: (r) => `${delta(r.react, 1)} <span class="small muted">${fmt.x(r.react_vol)}</span>` },
        { h: "Trade", n: 1, s: (r) => r.net, cls: (r) => tint(r.net, 0.05), f: (r) => r.final ? `${delta(r.net, 1)} <span class="small muted">${r.held} d</span>` : '<span class="small muted">open</span>' },
        { h: `Touched +${fmt.pctPlain(P.target)}`, f: (r) => r.touch == null ? "—" : r.touch ? chip("good", "yes") : "no" },
        { h: "Checks", f: (r) => srFlags(r) },
      ], d.examples, "", { key: "sr-ex" })}</div>
    <div class="section-gap"></div>
    <div class="small muted">Computed ${esc(d.computed.replace("T", " "))} · filings ${fmt.date(d.window[0])} – ${fmt.date(d.window[1])} · daily closes only · text version: <span class="mono">jineeei strong-results --market ${m}</span></div>`;
  wireStrongPool(box, d, p);
}

function wireStrongPool(box, d, p) {
  const b = $("#sr-pool", box);
  if (!b) return;
  b.addEventListener("click", async () => {
    b.disabled = true;
    try {
      const r = await api(`/api/pool/${p.m}/strong-results`, { method: "POST" });
      toast(r.added ? `Added ${r.added} stock${r.added > 1 ? "s" : ""} to Recommended stocks` : r.found ? "Already in Recommended stocks" : (r.reason || "Nothing qualifies today"), "good");
      runStrong(p);
    } catch (e) { b.disabled = false; toast(`${e.message}${e.hint ? " " + e.hint : ""}`); }
  });
}

/* ------------------------------------------------------------------ Research · Results nowcast */
const NC_KEYS = { years: "nc-years", growth: "nc-growth", accel: "nc-accel", margin: "nc-margin" };
const NC_DEF = { years: "5", growth: "0.25", accel: "1", margin: "1" };
const NC_SET = { strong: "Strong nowcast (the rule)", strong_trusted: "Strong nowcast, trusted companies only", strong_any: "Growth only (no other checks)",
  weak: "Weak nowcast (bottom of fit)", all: "Every complete quarter (baseline)", strong_k2: "Strong with only 2 of 3 months known" };
const NC_WIN = { react_u: "Update-day reaction (day before → entry close)", r1: "Buy at the update, sell before results", r2: "Buy at the update, sell at the results-day close",
  r3_10: "…held 10 sessions after results", r3_20: "…held 20 sessions after results", react_r: "Results-day reaction (the gap)",
  r1_b: "Same, entry one session later", r2_b: "Same, entry one session later (to results day)" };
const NC_METRIC = { revenue: "revenue", units: "units", advances: "advances", deposits: "deposits", casa: "CASA" };
const ncParams = () => Object.fromEntries(Object.entries(NC_KEYS).map(([k, key]) => [k, store.get(key, NC_DEF[k])]));
const ncCr = (v) => v == null ? "—" : `₹${(+v).toLocaleString("en-IN", { maximumFractionDigits: 1 })} cr`;

/* -- Exit study (Research > Exits): same entries, different exits ------------------------------ */
const EX_VERDICT = { above: ["good", "above luck"], inside: ["neutral", "inside luck"], below: ["critical", "below luck"], too_few: ["warning", "no verdict: too few trades"] };
