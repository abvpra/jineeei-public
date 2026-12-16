async function pageResearch() {
  let tab = store.get("r-tab", "movers");
  if (!R_TABS.some((t) => t[0] === tab)) tab = "movers"; // "Recommended" and "Paper test" have their own pages now
  const tabs = `<div class="tabs-row">${seg("rtab", R_TABS, tab)}</div><div class="section-gap"></div>`;
  if (tab === "predictions") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="pr-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pagePredictions($("#pr-root"));
  }
  if (tab === "swing") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="sw-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageSwing($("#sw-root"));
  }
  if (tab === "direction") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="md-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageDirection($("#md-root"));
  }
  if (tab === "news") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="nr-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageNewsReader($("#nr-root"));
  }
  if (tab === "newscat") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="nc-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageNewsCatalysts($("#nc-root"));
  }
  if (tab === "intraday") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="is-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageIntradayStudy($("#is-root"));
  }
  if (tab === "verdicts") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="vd-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageVerdicts($("#vd-root"));
  }
  if (tab === "observe") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="ob-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageObserve($("#ob-root"));
  }
  if (tab === "exits") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="ex-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageExits($("#ex-root"));
  }
  if (tab === "movers") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="mv-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return pageMovers($("#mv-root"));
  }
  if (tab === "results" || tab === "strong" || tab === "nowcast") {
    main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + '<div id="rs-root"></div>';
    onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
    return tab === "results" ? pageResults($("#rs-root")) : tab === "nowcast" ? pageNowcast($("#rs-root")) : pageStrong($("#rs-root"));
  }
  const p = researchParams();
  main().innerHTML = head("Research", "Test an idea on history before trusting it. Each result is compared with what luck alone produces.") + tabs + `
    <div class="card ${tab === "event" ? "" : "hidden"}">
      <div class="card-head"><h2>Event study · 52-week-high breakout</h2><span class="sub">liquid universe, adjusted prices</span></div>
      <div class="controls">
        <div class="field">Market${seg("rm", [["IN", "India"], ["US", "US"]], p.m)}</div>
        <div class="field">History${seg("ry", [["1", "1y"], ["2", "2y"], ["3", "3y"], ["5", "5y"]], p.years)}</div>
        <div class="field"><span class="inline">Volume ≥ <b id="vol-v">${(+p.vol).toFixed(1)}×</b> 20-day avg</span><input type="range" id="vol" min="1" max="6" step="0.5" value="${esc(p.vol)}"></div>
        <div class="field">Hold for${seg("rh", [["5", "1 week"], ["10", "2 weeks"], ["20", "1 month"], ["60", "3 months"]], p.horizon)}</div>
        <div class="field ${p.m === "IN" ? "" : "hidden"}" id="deliv-f">Delivery % vs 20-day avg ≥ (pts)<input type="number" id="deliv" step="5" min="-100" max="100" placeholder="any" value="${esc(p.deliv)}"><span class="err small hidden" id="deliv-err">Enter a number from −100 to 100, or leave empty.</span></div>
        <button class="btn primary" id="run">Run study</button>
      </div>
      <details class="help"><summary>How to read this</summary>
        <p class="explain"><b>Signal:</b> a stock closes above its highest close of the past year, on volume at least the chosen multiple of its 20-day average.
        <b>Event:</b> the first signal per stock per holding window (repeats would double-count the same move).
        <b>Excess return:</b> the stock's return over the holding period minus the average of all liquid stocks over the same days.
        <b>Luck band:</b> the range of excess returns you get from random stocks picked on the same days, 300 times over. A result inside the band is indistinguishable from chance.
        Entry is at the signal day's close; there are no costs or slippage yet, so a real edge must clear the band by a margin (India delivery costs ≈0.3–0.4% a round trip).</p></details>
    </div>
    <div class="section-gap"></div><div id="study" class="${tab === "event" ? "" : "hidden"}"></div>
    <div class="card ${tab === "check" ? "" : "hidden"}"><div class="card-head"><h2>Research check</h2><span class="sub" id="rep-when"></span></div>
      <p class="small ink2" style="margin-top:0">End-to-end test that the collected data can be analysed: coverage, corporate actions, features, a screen, an event study and outlook-band calibration per market.</p>
      <div class="controls"><button class="btn" id="rep-run">Run research check (≈1–2 min)</button><span id="rep-job" class="small"></span></div>
      <div id="rep-status"></div>
      <div class="section-gap"></div><pre class="report" id="rep">Loading…</pre></div>`;
  const set = (k, v) => { p[k] = v; store.set(R_KEYS[k], v); };
  onSeg(main(), "rtab", (v) => { store.set("r-tab", v); pageResearch(); });
  onSeg(main(), "rm", (v) => { set("m", v); pageResearch(); });
  onSeg(main(), "ry", (v) => { set("years", v); $$('[data-seg="ry"] button').forEach((b) => b.classList.toggle("on", b.dataset.v === v)); });
  onSeg(main(), "rh", (v) => { set("horizon", v); $$('[data-seg="rh"] button').forEach((b) => b.classList.toggle("on", b.dataset.v === v)); });
  $("#vol").addEventListener("input", (e) => { set("vol", e.target.value); $("#vol-v").textContent = `${(+e.target.value).toFixed(1)}×`; });
  $("#deliv").addEventListener("input", (e) => {
    const v = e.target.value.trim(), bad = v !== "" && (!isFinite(+v) || +v < -100 || +v > 100);
    $("#deliv-err").classList.toggle("hidden", !bad); $("#run").disabled = bad;
    if (!bad) set("deliv", v);
  });
  $("#run").addEventListener("click", () => runStudy(p, true));
  if (tab === "event") runStudy(p);
  loadReport();
  $("#rep-run").addEventListener("click", startCheck);
  // resume watching a check that is already running (e.g. after a page reload)
  api("/api/jobs").then((j) => { const r = j.jobs.find((x) => x.name === "research-check"); if (r) watchCheck(r); }).catch(() => {});
}

async function startCheck() {
  const btn = $("#rep-run");
  btn.disabled = true;
  try { watchCheck(await api("/api/jobs/research-check", { method: "POST" })); }
  catch (e) { showError($("#rep-status"), e, { title: "Couldn't start the research check" }); btn.disabled = false; }
}
function watchCheck(job) {
  const render = (j) => {
    const btn = $("#rep-run"); if (!btn) return;
    $("#rep-job").innerHTML = `${runChip(j.status)} <span class="muted">started ${esc(j.started.slice(11, 16))}${j.finished ? `, finished ${esc(j.finished.slice(11, 16))}` : ""}</span>`;
    btn.disabled = j.status === "running";
    const box = $("#rep-status");
    if (j.status === "running") {
      box.innerHTML = `<pre class="log">${esc(j.log.slice(-12).join("\n")) || "starting…"}</pre>`;
    } else if (j.status === "failed") {
      box.innerHTML = errorBox({ message: j.summary || `exit code ${j.exit_code}`, hint: "The report below is from the previous successful run. Last lines of output:" }, { title: "The research check crashed" })
        + `<pre class="log">${esc(j.log.slice(-25).join("\n"))}</pre>`;
    } else box.innerHTML = "";
  };
  render(job);
  if (job.status !== "running") return;
  let misses = 0;
  const t = setInterval(async () => {
    let js;
    try { js = (await api("/api/jobs")).jobs.find((x) => x.id === job.id); misses = 0; }
    catch (e) {
      if (++misses >= 3) $("#rep-job").innerHTML = `${chip("warning", "lost contact")} <span class="muted">${esc(e.message)} Retrying…</span>`;
      return;
    }
    if (!js) { clearInterval(t); $("#rep-job").innerHTML = chip("neutral", "job no longer listed (dashboard restarted?)"); $("#rep-run").disabled = false; return; }
    render(js);
    if (js.status !== "running") { clearInterval(t); loadReport(); }
  }, 2000);
  pageTimers.push(t);
}

async function loadReport() {
  const pre = $("#rep");
  let r;
  try { r = await api("/api/research/report"); }
  catch (e) { pre.textContent = ""; showError($("#rep-status"), e, { title: "Couldn't load the last report", retry: loadReport }); return; }
  pre.textContent = r.text || "No report yet. Run it once to create one.";
  $("#rep-when").textContent = r.updated ? `last run ${r.updated.replace("T", " ")}` : "";
  const probs = r.problems || [];
  const old = $("#rep-findings"); if (old) old.remove();
  if (r.text) {
    pre.insertAdjacentHTML("beforebegin", `<div id="rep-findings">${probs.length
      ? `<div class="banner warning"><div class="ico">!</div><div class="grow"><b>${probs.length} finding${probs.length > 1 ? "s" : ""} to review</b>
          <ol class="findings">${probs.map((x) => `<li><div>${esc(x.text)}</div>${x.fix ? `<div class="hint">What to do: ${esc(x.fix)}</div>` : ""}</li>`).join("")}</ol>
          <div class="small muted">Findings are data-quality warnings, not crashes: the check finished and the full report is below.</div></div></div>`
      : '<div class="banner good"><div class="ico">✓</div><div><b>No problems found</b>The data passed every check in the report below.</div></div>'}</div><div class="section-gap"></div>`);
  }
}

async function runStudy(p, fresh = false) {
  const box = $("#study"), btn = $("#run");
  const seq = (runStudy.seq = (runStudy.seq || 0) + 1);
  btn.disabled = true;
  box.innerHTML = `<div class="card loading">${fresh ? "Queuing the study for the job runner…" : "Loading the last stored run…"}</div>`;
  const qs = new URLSearchParams({ years: p.years, vol: p.vol, horizon: p.horizon });
  if (p.m === "IN" && p.deliv !== "") qs.set("deliv", p.deliv);
  let d;
  try { d = await readStudy(`/api/research/event-study/${p.m}?${qs}`, box, { fresh }); }
  catch (e) {
    if (seq !== runStudy.seq) return;
    btn.disabled = false;
    showError(box, e, { title: e.code === "no_data" ? "Nothing to study yet" : "The study didn't run", runNow: () => runStudy(p, true), kind: e.code === "no_data" ? "warning" : "critical" });
    return;
  } finally { if (seq === runStudy.seq) btn.disabled = false; }
  if (seq !== runStudy.seq) return; // a newer run started meanwhile
  const funnel = (open) => `<details class="help" ${open ? "open" : ""}><summary>How the events were selected</summary>
    <div class="funnel">${d.funnel.map((f, i) => `<div class="f-row"><span class="f-lbl">${esc(f.step)}</span><span class="f-bar"><i style="width:${Math.max(0.5, (Math.log10(f.n + 1) / Math.log10(d.funnel[0].n + 1)) * 100)}%"></i></span><b class="num">${fmt.num(f.n)}</b></div>`).join("")}</div>
    <div class="small muted">Bar lengths are on a log scale.</div></details>`;
  if (d.status === "too_few") {
    const sug = d.suggestions || [];
    box.innerHTML = `<div class="card">
      <div class="banner warning"><div class="ico">!</div><div class="grow"><b>${esc(d.note)}</b>
        ${fmt.num(d.signals)} signals became ${fmt.num(d.events)} events between ${fmt.date(d.window[0])} and ${fmt.date(d.window[1])}. Below ${d.min_events} events, one lucky stock can decide the average and the luck band can't be trusted, so no verdict is shown.</div></div>
      ${sug.length ? `<div class="section-gap"></div><div class="small ink2">Change one setting (counts are real, from the same data${sug.some((x) => x.estimate) ? "; ≈ = estimate" : ""}):</div>
        <div class="controls sugg">${sug.map((x, i) => `<button class="btn ${x.events >= d.min_events ? "" : "dim"}" data-sug="${i}">${esc(x.label)} → ${x.estimate ? "≈" : ""}${fmt.num(x.events)} events</button>`).join("")}</div>` : ""}
      ${funnel(true)}</div>`;
    $$("[data-sug]", box).forEach((b) => b.addEventListener("click", () => {
      const ch = sug[+b.dataset.sug].change;
      for (const [k, v] of Object.entries(ch)) store.set(R_KEYS[k], v == null ? "" : String(v));
      pageResearch();
    }));
    return;
  }
  const [lo, hi] = d.placebo, outside = d.verdict === "outside";
  const span = Math.max(Math.abs(lo), Math.abs(hi), Math.abs(d.excess)) * 1.25 || 0.01;
  const pos = (v) => `${((v + span) / (2 * span)) * 100}%`;
  const hz = { 5: "1 week", 10: "2 weeks", 20: "1 month", 60: "3 months" }[d.params.horizon] || `${d.params.horizon} days`;
  box.innerHTML = `
    <div class="banner ${outside && d.excess > 0 ? "good" : outside ? "critical" : "info"}"><div class="ico">${outside ? "!" : "i"}</div><div>
      <b>${outside ? (d.excess > 0 ? "Outside the luck band — worth a proper backtest" : "Outside the luck band — on the negative side") : "Inside the luck band — no evidence of an edge"}</b>
      ${MKT[d.market]}, ${fmt.date(d.window[0])} to ${fmt.date(d.window[1])}: ${fmt.num(d.events)} events from ${fmt.num(d.signals)} signals. Holding ${hz}, excess return ${fmt.pct(d.excess, 2)} vs a luck band of ${fmt.pct(lo, 2)} to ${fmt.pct(hi, 2)}.
      ${outside ? "Next: costs, slippage and an out-of-sample split (Phase 1)." : ""}</div></div>
    ${(d.warnings || []).map((w) => `<div class="section-gap"></div><div class="banner warning slim"><div class="ico">!</div><div>${esc(w)}</div></div>`).join("")}
    <div class="section-gap"></div>
    <div class="grid g4">
      <div class="card tile"><div class="label">Events</div><div class="value">${fmt.num(d.events)}</div><div class="meta">${fmt.num(d.signals)} raw signals</div></div>
      <div class="card tile"><div class="label">Average return, ${hz}</div><div class="value">${fmt.pct(d.mean_fwd, 2)}</div><div class="meta">median ${fmt.pct(d.median_fwd, 2)}</div></div>
      <div class="card tile"><div class="label">vs liquid universe</div><div class="value">${delta(d.excess, 2)}</div><div class="meta">beat it ${fmt.pctPlain(d.beat_rate)} of the time</div></div>
      <div class="card tile"><div class="label">Luck band (95%)</div><div class="value sm num">${fmt.pct(lo, 2)} to ${fmt.pct(hi, 2)}</div>
        <div class="band"><div class="rail"></div><div class="zone" style="left:${pos(lo)};width:calc(${pos(hi)} - ${pos(lo)})"></div><div class="zero" style="left:${pos(0)}"></div><div class="dot" style="left:${pos(d.excess)}" title="result"></div></div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card">${funnel(false)}</div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>Excess return by year</h2><span class="sub">consistency matters more than the average</span></div><div id="ch-year"></div></div>
      <div class="card"><div class="card-head"><h2>Spread of outcomes</h2><span class="sub">events per excess-return bucket</span></div><div id="ch-hist"></div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Most recent events</h2><span class="sub">with their realised ${hz} return</span></div>
      ${table([
        { h: "Date", f: (r) => fmt.date(r.trade_date) }, { h: "Stock", f: (r) => stockLink(d.market, r.symbol) },
        { h: "Close", n: 1, f: (r) => fmt.price(r.close, d.market) }, { h: "Vol ×avg", n: 1, f: (r) => fmt.x(r.vol_ratio) },
        { h: "Return", n: 1, f: (r) => delta(r.fwd) }, { h: "vs universe", n: 1, f: (r) => delta(r.excess) },
      ], d.recent)}</div>`;
  barChart($("#ch-year"), { labels: d.by_year.map((r) => String(r.year)), values: d.by_year.map((r) => r.excess), time: false,
    directLabels: true, yFmt: (v) => fmt.pct(v, 1), tipFmt: (v) => fmt.pct(v, 2), height: 200,
    tipTitle: (i) => `${d.by_year[i].year} · ${d.by_year[i].n} events` });
  const e = d.hist.edges, c = d.hist.counts;
  barChart($("#ch-hist"), { labels: c.map((_, i) => fmt.pct((e[i] + e[i + 1]) / 2, 0)), values: c, time: false, color: cssVar("--s1"),
    yFmt: (v) => fmt.num(v), height: 200, tipTitle: (i) => `${fmt.pct(e[i], 1)} to ${fmt.pct(e[i + 1], 1)}` });
}

/* ------------------------------------------------------------------ Research · Movers study */
const MV_KEYS = { m: "mv-m", years: "mv-years", target: "mv-target", stop: "mv-stop", top: "mv-top", horizon: "mv-h", exit_before: "mv-exit" };
const MV_DEF = { m: "IN", years: "5", target: "0.10", stop: "0.05", top: "5", horizon: "20", exit_before: "0" };
const mvParams = () => Object.fromEntries(Object.entries(MV_KEYS).map(([k, key]) => [k, store.get(key, MV_DEF[k])]));
const MV_VERDICT = {
  above: ["good", "above luck"], inside: ["neutral", "inside luck band"], below: ["critical", "below luck"],
  too_few: ["warning", "too few trades"],
};
const mvChip = (v) => chip(...(MV_VERDICT[v] || ["neutral", v || "—"]));
const mvBand = (b) => b && b.avg_trade ? `<span class="nowrap num">${fmt.pct(b.avg_trade[0], 1)} … ${fmt.pct(b.avg_trade[2], 1)}</span>` : "—";

async function pageMovers(root) {
  const p = mvParams();
  const set = (k, v) => { p[k] = v; store.set(MV_KEYS[k], v); };
  root.innerHTML = `
    <div class="card">
      <div class="card-head"><h2>Movers study · can we pick the stocks that rise ${fmt.pctPlain(+p.target)} in a month?</h2><span class="sub">liquid universe, adjusted prices, costs included</span></div>
      <div class="controls">
        <div class="field">Market${seg("mvm", [["IN", "India"], ["US", "US"]], p.m)}</div>
        <div class="field">History${seg("mvy", [["3", "3y"], ["5", "5y"], ["8", "8y"]], p.years)}</div>
        <div class="field">Take profit at${seg("mvt", [["0.05", "+5%"], ["0.08", "+8%"], ["0.10", "+10%"], ["0.15", "+15%"], ["0.20", "+20%"]], p.target)}</div>
        <div class="field">Stop loss at${seg("mvs", [["0", "none"], ["0.03", "−3%"], ["0.05", "−5%"], ["0.08", "−8%"], ["0.10", "−10%"]], p.stop)}</div>
        <div class="field">Stocks per pick${seg("mvk", [["2", "2"], ["3", "3"], ["5", "5"], ["10", "10"]], p.top)}</div>
        <div class="field">Hold at most${seg("mvh", [["10", "2 weeks"], ["20", "1 month"], ["40", "2 months"]], p.horizon)}</div>
        <div class="field">Results inside the hold${seg("mvx", [["0", "hold through"], ["1", "sell the day before"]], p.exit_before)}</div>
        <button class="btn primary" id="mv-run">Run study</button>
      </div>
      <div class="controls mv-send"><button class="btn" id="mv-send" disabled>＋ Paper test: send all picks</button>
        <span class="small muted" id="mv-send-note">Run the study first. Sends the latest picks of every rule to Paper test as a list tracked with this run's take profit, stop and holding period; use + next to a rule to send only that rule.</span></div>
      <details class="help"><summary>How to read this</summary>
        <p class="explain"><b>The idea being tested:</b> every month some liquid stocks rise ${fmt.pctPlain(+p.target)}+. If a rule can pick a few of them in advance, buying them, selling at the target and repeating could reach the goal.
        <b>Start days</b> are every week. On each one a rule ranks the liquid stocks using only what was known at that day's close and buys its top picks at the close.
        <b>Trade:</b> sell at the first daily close at the take-profit level or at the stop loss, otherwise after the holding period. Round-trip costs are deducted (India ≈0.35%, US ≈0.10%).
        <b>Fit / check:</b> the first 60% of history is used to choose (the best rule and the learned "fingerprint"); the later 40% is never used for choosing. Only the check period counts.
        <b>Luck band:</b> the same number of random liquid stocks bought on the same days, 300 times. A rule shows an edge only if its check-period average trade is above the band.
        <b>Base rate:</b> how often a random liquid stock touches the target within the holding period. A rule's hit rate means nothing unless it beats this, and the stop-out rate rises with it for volatile stocks.</p></details>
    </div>
    <div class="section-gap"></div><div id="mv-out"></div>`;
  onSeg(root, "mvm", (v) => { set("m", v); pageMovers(root); });
  [["mvy", "years"], ["mvt", "target"], ["mvs", "stop"], ["mvk", "top"], ["mvh", "horizon"], ["mvx", "exit_before"]].forEach(([n, k]) =>
    onSeg(root, n, (v) => { set(k, v); $$(`[data-seg="${n}"] button`, root).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); }));
  $("#mv-run", root).addEventListener("click", () => runMovers(p, true));
  runMovers(p);
}

async function runMovers(p, fresh = false) {
  const box = $("#mv-out"), btn = $("#mv-run");
  if (!box) return;
  const seq = (runMovers.seq = (runMovers.seq || 0) + 1);
  btn.disabled = true;
  box.innerHTML = `<div class="card loading">${fresh ? "Queuing the study for the job runner…" : "Loading the last stored run…"}</div>`;
  const qs = new URLSearchParams({ years: p.years, target: p.target, stop: p.stop, top: p.top, horizon: p.horizon, exit_before: p.exit_before === "1" });
  let d;
  try { d = await readStudy(`/api/research/movers/${p.m}?${qs}`, box, { fresh }); }
  catch (e) {
    if (seq !== runMovers.seq) return;
    showError(box, e, { title: e.code === "no_data" ? "Nothing to study yet" : "The study didn't run", runNow: () => runMovers(p, true), kind: e.code === "no_data" ? "warning" : "critical" });
    return;
  } finally { if (seq === runMovers.seq) btn.disabled = false; }
  if (seq !== runMovers.seq || !document.body.contains(box)) return; // superseded or page left
  renderMovers(box, d);
  const avoid = new Set(d.rules.filter((r) => r.avoid).map((r) => r.rule));
  const n = new Set(Object.entries(d.latest.picks || {}).filter(([k]) => !avoid.has(k)).flatMap(([, v]) => v)).size;
  const send = $("#mv-send");
  if (send) {
    send.disabled = !n;
    send.onclick = () => sendToPaper(d, null, send);
    $("#mv-send-note").textContent = n ? `Saves the ${fmt.date(d.latest.date)} picks (${n} stocks across all rules) as a list tracked with ${mvExits(d.params)}. You then choose your own picks in Paper test.` : "No rule has picks today.";
  }
}

function renderMovers(box, d) {
  const P = d.params, m = d.market, b = d.base, need = (d.needed.monthly || [])[0];
  const hz = { 10: "2 weeks", 20: "1 month", 40: "2 months" }[P.horizon] || `${P.horizon} sessions`;
  const best = d.rules.find((r) => r.rule === d.best);
  const above = d.rules.filter((r) => r.check.verdict === "above");
  const bc = best ? best.check : null;
  let banner;
  if (!best) banner = `<div class="banner warning"><div class="ico">!</div><div><b>No rule had enough trades in the fit period to be judged</b>Try a longer history or more stocks per pick.</div></div>`;
  else {
    const ok = bc.verdict === "above", reach = ok && need != null && bc.avg_trade >= need;
    banner = `<div class="banner ${ok ? "good" : bc.verdict === "too_few" ? "warning" : "info"}"><div class="ico">${ok ? "✓" : "i"}</div><div>
      <b>${ok ? (reach ? "An edge that reaches the target on paper — confirm it before trusting it" : "An edge above luck, but smaller than the target needs")
        : bc.verdict === "too_few" ? "The best rule on the fit period made too few trades later to judge"
        : "No edge: the rule chosen on the fit period did no better than random picks later"}</b>
      The honest pick, <strong>${esc(best.label)}</strong> (best on ${fmt.date(d.fit_window[0])}–${fmt.date(d.fit_window[1])}), averaged
      <strong>${fmt.pct(bc.avg_trade, 2)}</strong> per trade on the check period (${fmt.date(d.check_window[0])}–${fmt.date(d.check_window[1])}, ${fmt.num(bc.trades)} trades)
      vs a luck band of ${mvBand(bc.band)}. ${need != null ? `The goal needs ≈${fmt.pct(need, 1)} per month-long trade.` : ""}
      ${above.length > 1 || (above.length === 1 && above[0].rule !== d.best) ? `<br>${above.length} rule${above.length > 1 ? "s" : ""} beat the band on the check period (${above.map((r) => esc(r.label)).join(", ")}). Rules picked after looking at the check period are not evidence — with ${d.rules.length} rules and several settings, one or two will beat a 95% band by luck.` : ""}
    </div></div>`;
  }
  const latest = d.latest.picks || {};
  const rows = d.rules.map((r) => ({ ...r, latest: latest[r.rule] || [] }));
  const curve = (vals) => { let v = 1; return vals.map((x) => (v *= 1 + (x || 0))); };
  const cv = d.curves;
  box.innerHTML = banner + `
    <div class="section-gap"></div>
    <div class="grid g4">
      <div class="card tile"><div class="label">Random stock touches ${fmt.pct(P.target, 0)} within ${hz}</div><div class="value">${fmt.pctPlain(b.hit_up, 1)}</div><div class="meta">base rate · ${fmt.num(b.stock_starts)} stock-starts</div></div>
      <div class="card tile"><div class="label">…and touches ${fmt.pct(-P.target, 0)}</div><div class="value">${fmt.pctPlain(b.hit_down, 1)}</div><div class="meta">moves are two-sided</div></div>
      <div class="card tile"><div class="label">Random trade, after costs</div><div class="value">${delta(b.avg_trade, 2)}</div><div class="meta">take profit ${fmt.pct(P.target, 0)} · stop ${P.stop ? fmt.pct(-P.stop, 0) : "none"}</div></div>
      <div class="card tile"><div class="label">Needed per month-long trade</div><div class="value">${need != null ? fmt.pct(need, 1) : "—"}</div><div class="meta">for ${fmt.pctPlain(d.needed.annual[0])}/year (config/goals.toml)</div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Rules · average trade after costs</h2><span class="sub">${P.top} stocks per start day · fit ${fmt.date(d.fit_window[0])}–${fmt.date(d.fit_window[1])} · check ${fmt.date(d.check_window[0])}–${fmt.date(d.check_window[1])}</span></div>
      ${table([
        { h: "Rule", s: (r) => r.label, f: (r) => `<div>${(latest[r.rule] || []).length && !r.avoid ? `<button class="btn plus" data-send="${esc(r.rule)}" title="Send this rule's ${(latest[r.rule] || []).length} picks to Paper test (tracked with ${mvExits(P)})">+</button> ` : '<span class="plus-gap"></span>'}<b>${esc(r.label)}</b>${r.rule === d.best ? ` ${chip("good", "chosen on fit")}` : ""}${r.avoid ? ` ${chip("warning", "avoid list")}` : ""}</div><div class="small muted">${esc(r.why)}${r.combo ? ` Uses: ${r.combo.map((c) => `${esc(c.label)} (${c.direction})`).join(", ")}.` : ""}</div>` },
        { h: "Fit avg", n: 1, s: (r) => r.unavailable ? null : r.fit.avg_trade, f: (r) => r.unavailable ? "—" : delta(r.fit.avg_trade, 2) },
        { h: "Check avg", n: 1, s: (r) => r.unavailable ? null : r.check.avg_trade, cls: (r) => tint(r.check.avg_trade, 0.03), f: (r) => r.unavailable ? "—" : delta(r.check.avg_trade, 2) },
        { h: `Hit ${fmt.pct(P.target, 0)}`, n: 1, s: (r) => r.check.trades ? r.check.hit_up : null, f: (r) => r.check.trades ? fmt.pctPlain(r.check.hit_up) : "—" },
        { h: `Hit ${fmt.pct(-P.target, 0)}`, n: 1, s: (r) => r.check.trades ? r.check.hit_down : null, f: (r) => r.check.trades ? fmt.pctPlain(r.check.hit_down) : "—" },
        { h: "Win rate", n: 1, s: (r) => r.check.trades ? r.check.win_rate : null, f: (r) => r.check.trades ? fmt.pctPlain(r.check.win_rate) : "—" },
        { h: "Trades", n: 1, s: (r) => r.check.trades || null, f: (r) => fmt.num(r.check.trades) },
        { h: "Luck band", n: 1, s: (r) => r.check.band?.avg_trade?.[2], f: (r) => mvBand(r.check.band) },
        { h: "Verdict", s: (r) => r.unavailable ? null : ({ above: 0, inside: 1, too_few: 2, below: 3 })[r.check.verdict], f: (r) => r.unavailable ? `<span class="small muted">needs ${r.rule === "sector_wave" ? "sectors (Fundamentals job)" : r.rule === "post_drop_rebound" || r.rule === "post_results_weak" ? "results dates and a heavy-volume reaction" : "event dates (results/dividends)"}</span>` : mvChip(r.check.verdict) },
        { h: `Picks on ${fmt.date(d.latest.date)} (#rank)`, f: (r) => r.latest.length ? `<span class="small">${r.latest.map((s, i) => `<span class="nowrap"><b class="rank">#${i + 1}</b> ${stockLink(m, s)}</span>`).join(" · ")}</span>` : '<span class="small muted">none</span>' },
      ], rows, "", { key: "mv-rules" })}
      <p class="explain">Click a column header to sort. "Check avg" is the only column that counts as evidence. #1, #2… are each rule's ranks, the same numbers shown in "Picked by" on Paper test. Hit rates are shares of trades that touched the target / the opposite move at a close; base rate ${fmt.pctPlain(d.base_check.hit_up, 1)} / ${fmt.pctPlain(d.base_check.hit_down, 1)} on the check period. Today's picks are research, not advice: no outcome exists yet.</p>
    </div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>Growth of 1 · non-overlapping ${hz} trades</h2><span class="sub">check period starts ${fmt.date(cv.split)}</span></div><div id="mv-curve"></div>
        <p class="explain">Each point buys ${best ? `the chosen rule's ${P.top} picks` : "picks"} (or all liquid stocks) and sells by the rules above, one holding period at a time. The fit part of the line was used to choose the rule, so only the part after the check date is fair.</p></div>
      <div class="card"><div class="card-head"><h2>Base rate over time</h2><span class="sub">share of liquid stocks touching ±${fmt.pctPlain(P.target)} within ${hz}</span></div><div id="mv-base"></div>
        <p class="explain">Big moves cluster in volatile markets, in both directions. A rule that only works when everything moves isn't picking stocks.</p></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Fingerprint · what movers looked like at the start</h2><span class="sub">top fifth of each feature (or flag = yes) vs bottom fifth</span></div>
      ${table([
        { h: "Feature at the start day", s: (r) => r.label, f: (r) => esc(r.label) },
        { h: `Fit: hit ${fmt.pct(P.target, 0)}`, n: 1, s: (r) => r.top.hit_up, cls: (r) => mvTint(r.top.hit_up, d.base_fit.hit_up), f: (r) => fmt.pctPlain(r.top.hit_up) },
        { h: "Fit: avg trade", n: 1, s: (r) => r.top.avg_trade, f: (r) => delta(r.top.avg_trade, 1) },
        { h: `Check: hit ${fmt.pct(P.target, 0)}`, n: 1, s: (r) => r.chk?.top.hit_up, cls: (r) => mvTint(r.chk?.top.hit_up, d.base_check.hit_up), f: (r) => fmt.pctPlain(r.chk?.top.hit_up) },
        { h: `Check: hit ${fmt.pct(-P.target, 0)}`, n: 1, s: (r) => r.chk?.top.hit_down, cls: (r) => mvTint(r.chk?.top.hit_down, d.base_check.hit_down, true), f: (r) => fmt.pctPlain(r.chk?.top.hit_down) },
        { h: "Check: avg trade", n: 1, s: (r) => r.chk?.top.avg_trade, f: (r) => delta(r.chk?.top.avg_trade, 1) },
        { h: "Check: bottom fifth avg", n: 1, s: (r) => r.chk?.bot.avg_trade, f: (r) => delta(r.chk?.bot.avg_trade, 1) },
        { h: "Same sign both halves?", f: (r) => mvStable(r) },
      ], mvFingerprint(d), "", { key: "mv-fp" })}
      <p class="explain">Base rate: fit ${fmt.pctPlain(d.base_fit.hit_up, 1)} up / ${fmt.pctPlain(d.base_fit.hit_down, 1)} down; check ${fmt.pctPlain(d.base_check.hit_up, 1)} up / ${fmt.pctPlain(d.base_check.hit_down, 1)} down. A feature is only interesting if its top fifth beats its bottom fifth on average trade in <b>both</b> halves; one that raises the up-hit rate but also the down-hit rate only finds volatile stocks.</p>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Last complete window's biggest movers</h2><span class="sub">bought ${fmt.date(d.movers.start)}, checked ${fmt.date(d.movers.end)}</span></div>
      ${table([
        { h: "Stock", s: (r) => r.symbol, f: (r) => stockLink(m, r.symbol) },
        { h: "Return", n: 1, s: (r) => r.end, f: (r) => delta(r.end, 1) },
        { h: "Last week before", n: 1, s: (r) => r.features.ret5?.value, f: (r) => mvFeat(r, "ret5") },
        { h: "Volume last week", n: 1, s: (r) => r.features.vol_ratio5?.value, f: (r) => mvFeat(r, "vol_ratio5") },
        { h: "vs 52w high", n: 1, s: (r) => r.features.near_high?.value, f: (r) => mvFeat(r, "near_high") },
        { h: "12-1 momentum", n: 1, s: (r) => r.features.mom12_1?.value, f: (r) => mvFeat(r, "mom12_1") },
        { h: "Event soon", f: (r) => { const e = r.features.event_soon; return e && e.value != null ? (e.value ? "yes" : "no") : "—"; } },
        { h: "Picked by", f: (r) => r.picked_by.length ? r.picked_by.map((k) => `<span class="chip neutral small">${esc((d.rules.find((x) => x.rule === k) || {}).label || k)}</span>`).join(" ") : '<span class="small muted">no rule</span>' },
      ], d.movers.rows, "", { key: "mv-movers" })}
      <p class="explain">Small grey numbers are the stock's percentile among liquid stocks that day (100 = highest). Movers that no rule picked show what hindsight sees and foresight doesn't.</p>
    </div>
    <div class="section-gap"></div>
    <div class="card" id="et-card"><div class="card-head"><h2>Entry timing · do picks dip right after we buy?</h2><span class="sub">same signals, different entries; proposes, never switches anything</span></div>
      <p class="explain">The Recommended picks are often bought after a jump and then pull back for 2–4 sessions, which a ${P.stop ? fmt.pctPlain(P.stop) + " stop" : "stop"} turns into a loss. This measures the dip after every rule's picks (and the stored Recommended ranking) on years of history, then tries seven entries: next open (today), a limit below the signal close, the first down close, waiting 3 sessions, skipping stocks that already ran, a 3-session grace on the stop, and buying only when the market is above its 20-day average. Variants are chosen on the fit period only; the check period decides. It takes a minute.</p>
      <div class="controls"><button class="btn primary" id="et-run">Run entry timing study</button><span class="small muted" id="et-note"></span></div>
      <div id="et-root"></div></div>
    <div class="section-gap"></div>
    <div class="small muted">Computed ${esc(d.computed.replace("T", " "))} · ${fmt.num(d.start_days)} start days ${fmt.date(d.window[0])}–${fmt.date(d.window[1])} · costs ${fmt.pct(P.cost, 2)} round trip · daily closes only (intraday touches not counted)${P.exit_before_event ? " · trades sold at the close before a results filing inside the hold" : ""}. Text version for a chat: <span class="mono">jineeei movers --market ${m}</span></div>`;
  $$("[data-send]", box).forEach((b) => b.addEventListener("click", () => sendToPaper(d, [b.dataset.send], b)));
  if (cv.dates.length) {
    const series = [{ name: "All liquid stocks", color: cssVar("--muted"), values: curve(cv.universe) }];
    if (cv.best) series.unshift({ name: best ? best.label : "Chosen rule", color: cssVar("--s1"), values: curve(cv.best) });
    lineChart($("#mv-curve", box), { dates: cv.dates, series, height: 220, baseline: 1, yFmt: (v) => v.toFixed(2), tipFmt: (v) => v == null ? "—" : `${v.toFixed(2)}×` });
  }
  $("#et-run", box).addEventListener("click", () => runEntryTiming(box, d, true));
  runEntryTiming(box, d); // the last stored run, if there is one
  const per = b.per_start;
  lineChart($("#mv-base", box), { dates: per.map((x) => x.date), series: [
    { name: `Touched ${fmt.pct(P.target, 0)}`, color: cssVar("--s1"), values: per.map((x) => x.hit_up) },
    { name: `Touched ${fmt.pct(-P.target, 0)}`, color: cssVar("--s2"), values: per.map((x) => x.hit_down) },
  ], height: 220, yFmt: (v) => fmt.pctPlain(v), tipFmt: (v) => fmt.pctPlain(v, 1) });
}

const mvExits = (P) => `+${fmt.pctPlain(P.target)} / ${P.stop ? `−${fmt.pctPlain(P.stop)}` : "no stop"} / ${{ 5: "1 week", 10: "2 weeks", 20: "1 month", 40: "2 months" }[P.horizon] || `${P.horizon} sessions`}`;
async function sendToPaper(d, rules, btn) {
  const P = d.params;
  btn.disabled = true;
  try {
    const r = await api(`/api/paper/${d.market}/from-study`, { method: "POST", headersJson: true,
      body: JSON.stringify({ years: +d.years, target: P.target, stop: P.stop, top: P.top, horizon: P.horizon, rules }) });
    toast(`${r.added ? `Added ${r.added} stock${r.added > 1 ? "s" : ""}` : "Already there"} · ${r.label}, ${fmt.date(r.signal_date)} close (${r.algo} picks, ${r.control} random control). Open Paper test to choose yours.`, "good");
    if (btn.classList.contains("plus")) { btn.textContent = "✓"; btn.title = "Sent to Paper test"; } else btn.disabled = false;
  } catch (e) { btn.disabled = false; toast(`${e.message}${e.hint ? " " + e.hint : ""}`); }
}
/* ------------------------------------------------------------------ Recommended · lanes beside the top 10 ("Before the rally") */
const LANE_STATUS = { experimental: ["warning", "Experimental"], passed_gate: ["info", "Passed the gate · awaiting your approval"], approved: ["good", "Approved"], not_run: ["neutral", "Not run yet"] };
function poolLanes(d, m, keep, pc, reason) {
  return (d.lanes || []).map((L) => {
    const [kind, label] = LANE_STATUS[L.status] || ["neutral", L.status];
    const head = `<div class="card-head"><h2>${esc(L.title)}</h2><span class="sub">${chip(kind, label)} ${L.as_of ? `· scored on the ${esc(fmt.date(L.as_of))} close` : ""}</span></div>`;
    if (L.kind === "catalyst") return catalystLane(L, d, m, keep, head);
    if (L.kind === "listings") return listingsLane(L, d, m, keep, head);
    if (L.status === "not_run" || !L.ok) {
      return `<div class="section-gap"></div><div class="card" data-lane="${esc(L.key)}">${head}<div class="banner warning"><div class="ico">!</div><div class="grow"><b>${L.status === "not_run" ? "The mover model has not been run yet." : "Not enough history to judge it yet."}</b> ${esc(L.reason || "")} Run <code>jineeei mover-model --market ${m}</code> (needs <code>mover-features</code> and the ${m === "IN" ? "IN_MOVER" : "US_MOVER"} universe).</div></div></div>`;
    }
    const h = L.hold || {}, b = L.baselines || {}, g = L.gate || { checks: [] };
    const band = h.luck ? `${pc(h.luck.hit[0], 0)} to ${pc(h.luck.hit[1], 0)}` : "—";
    const bl = (k, nm) => b[k] && b[k].hit_rate != null ? `${nm} ${pc(b[k].hit_rate, 1)}` : null;
    const verdictBanner = `<div class="banner ${g.passed ? "good" : "info"}"><div class="ico">${g.passed ? "✓" : "i"}</div><div class="grow">
      <b>${g.passed ? "It passed the held-out tests — you decide whether to trust it" : "Experimental: it has not beaten luck, momentum and volatility-only on the months it never saw"}</b>
      Held out since ${esc(fmt.date(L.held_out_from))} (${h.weeks || 0} weeks): the model's top ${d.top_k || 5} each week reached +${fmt.pctPlain(L.target, 0)} before −${fmt.pctPlain(L.stop, 0)} within ${L.horizon} sessions
      <b>${pc(h.hit_rate, 1)}</b> of the time (any stock ${pc(h.base_hit, 1)}; luck alone ${band}${[bl("momentum", "momentum"), bl("volatility", "volatility only"), bl("marks", "Marks")].filter(Boolean).length ? "; " + [bl("momentum", "momentum"), bl("volatility", "volatility only"), bl("marks", "Marks")].filter(Boolean).join(", ") : ""}),
      average trade after costs <b>${h.net_mean == null ? "—" : fmt.pct(h.net_mean, 2)}</b>. Break-even needs about 29%.</div></div>`;
    const checks = (g.checks || []).map((c) => `<span class="${c.ok ? "pos" : "neg"}">${c.ok ? "✓" : "✗"}</span> ${esc(c.name)}`).join(" &nbsp; ");
    const sh = L.shadow || {}, sa = sh.algo || {}, sc = sh.control || {};
    const shadow = sh.lists ? `Paper shadow: ${sh.lists} saved lists · its picks ${sa.closed ? fmt.pct(sa.avg, 2) + " per closed trade (" + sa.closed + " closed, " + (sa.open || 0) + " open)" : "none closed yet"}${sc && sc.closed ? `, random control ${fmt.pct(sc.avg, 2)} (${sc.closed} closed)` : ""}.` : "Paper shadow: the first list is saved with the next run, before the open.";
    const rows = (L.picks || []).filter((p) => keep(p));
    const tbl = table([
      { h: "#", n: 1, f: (p) => String(L.picks.indexOf(p) + 1) },
      { h: "Stock", f: (p) => `${stockLink(m, p.symbol)}${p.name ? `<div class="small muted">${esc(p.name.slice(0, 32))}</div>` : ""}`, s: (p) => p.symbol },
      { h: "Chance of +10%", n: 1, f: (p) => `${pc(p.p, 1)}<div class="small muted">top ${Math.max(0.1, Math.round((1 - p.pct) * 1000) / 10)}% of ${m === "IN" ? "India" : "US"} movers' universe</div>`, s: (p) => p.p },
      { h: "Stage", f: (p) => stageCell(p.timing), s: stageSort },
      { h: "Entry", f: (p) => hintCell(p.timing) },
      { h: "Evaluator mark", n: 1, f: (p) => evalCell(p.evaluation, p.symbol, d.as_of), s: evalSort },
      { h: "What drives it", f: (p) => (p.why || []).slice(0, 4).map((w) => `<div class="small">${reason(w)}</div>`).join("") || "—" },
      { h: "Results", n: 1, f: (p) => p.days_to_event == null ? "—" : `in ${Math.round(p.days_to_event)} d` },
    ], rows, "No picks (or all hidden by the filters).", { key: `lane-${L.key}` });
    return `<div class="section-gap"></div><div class="card" data-lane="${esc(L.key)}">${head}${verdictBanner}<div class="section-gap"></div>${tbl}
      <p class="small muted">${checks}</p><p class="small muted">${shadow}</p>
      ${challengersBlock(m, L.horizon)}
      <p class="explain">The mover model looks for stocks <i>before</i> they run: a tight squeeze, building volume, a breakout just starting. It trains on every stock above ${m === "IN" ? "₹2 crore" : "$20 million"} a day (not only the liquid top), one session a week, and is tested month by month on data it had not seen; the last 6 months were held out and read only by the gate. It stays <b>experimental</b> and out of the top 10 until it beats luck, momentum and a plain "most volatile" pick on those months <i>and</i> you approve it in <code>config/mover_model.toml</code>. Every run's picks are saved as a Paper test list with a random control, whatever the verdict. Stage and Entry are the same as everywhere else: a stock that already ran is marked Late. Text version: <code>jineeei mover-model --market ${m}</code>.</p></div>`;
  }).join("");
}

/* Challengers (report only): TabICL / TabPFN on the mover model's walk-forward. Loaded when the box is opened; never changes a pick. */
function challengersBlock(m, horizon) {
  return `<details class="help" data-chal="${esc(m)}" data-chal-h="${esc(String(horizon))}"><summary>Challengers (report only)</summary><div class="small muted" data-chal-body>Open to load.</div></details>`;
}
function challengersTable(m, h, d) {
  const run = (d.runs || []).find((r) => String(r.horizon) === String(h));
  if (!run || !run.ok) return `<p class="small muted">No challenger run yet for this horizon. By hand: <code>jineeei ml-challengers --market ${esc(m)} --horizon ${esc(String(h))}</code> (needs <code>pip install -e .[challengers]</code>).</p>`;
  const nm = (k) => esc((d.names || {})[k] || k), pc = (v) => fmt.pctPlain(v, 1), tr = (v) => (v == null ? "—" : fmt.pct(v, 2));
  const rows = Object.entries(run.models || {}).map(([k, v]) => ({ k, ...v }));
  const tbl = table([
    { h: "Model", f: (r) => nm(r.k) },
    { h: "Dev hit / trade", n: 1, f: (r) => `${pc(r.dev.hit_rate)} / ${tr(r.dev.net_mean)}` },
    { h: "Held-out hit / trade", n: 1, f: (r) => `${pc(r.hold.hit_rate)} / ${tr(r.hold.net_mean)}` },
    { h: "Luck verdict", f: (r) => esc(String(r.hold.verdict || "—")) },
    { h: "Seconds", n: 1, f: (r) => String(r.seconds ?? "—") },
    { h: "Rows", n: 1, f: (r) => String(r.rows_used ?? "—") },
  ], rows, "No model was judged.");
  const off = Object.entries(run.unavailable || {}).map(([k, why]) => `<div class="small muted">${nm(k)}: ${esc(why)}</div>`).join("");
  const bad = Object.entries(run.errors || {}).map(([k, why]) => `<div class="small muted">${nm(k)} failed: ${esc(why)}</div>`).join("");
  return `<p class="small muted"><b>${esc(d.headline || "Report only: challengers never change picks")}</b> · as of ${esc(fmt.date(run.as_of))}, tested ${esc(fmt.date(run.from))} to ${esc(fmt.date(run.to))}, held out from ${esc(run.held_out_from ? fmt.date(run.held_out_from) : "—")}</p>${tbl}${off}${bad}`;
}
document.addEventListener("toggle", async (ev) => {
  const el = ev.target;
  if (!el || !el.matches || !el.matches("details[data-chal]") || !el.open || el.dataset.loaded) return;
  el.dataset.loaded = "1";
  const body = el.querySelector("[data-chal-body]");
  try {
    const d = await api(`/api/ml-challengers/${el.dataset.chal}`);
    body.innerHTML = challengersTable(el.dataset.chal, el.dataset.chalH, d);
  } catch (e) { delete el.dataset.loaded; body.textContent = e.message || "Could not load."; }
}, true);

function listingsLane(L, d, m, keep, head) {
  const rows = (L.picks || []).filter((p) => keep(p));
  const sh = L.shadow || {}, sa = sh.algo || {}, sc = sh.control || {};
  const shadow = sh.lists ? `Wildcard paper record: ${sh.lists} lists · ${sa.closed ? fmt.pct(sa.avg, 2) + " per closed trade (" + sa.closed + " closed, " + (sa.open || 0) + " open)" : "none closed yet"}${sc && sc.closed ? `, random control ${fmt.pct(sc.avg, 2)} (${sc.closed} closed)` : ""}.` : "Wildcard paper record: the first list is saved with the next buy day, bought or not.";
  const RULE = { listing_breakout: "IPO-base breakout", listing_momentum: "Strongest since listing" };
  const tbl = table([
    { h: "Stock", f: (p) => `${stockLink(m, p.symbol)}${p.wildcard ? ` ${chip("info", "★ wildcard")}` : ""}${p.name ? `<div class="small muted">${esc(p.name.slice(0, 32))}</div>` : ""}`, s: (p) => p.symbol },
    { h: "Why", f: (p) => `${esc(RULE[p.rule] || p.rule)}<div class="small muted">${esc(p.listing_kind || "unknown")} · picked ${esc(fmt.date(p.added_on))}</div>`, s: (p) => p.rule },
    { h: "Listed", n: 1, f: (p) => p.features.age == null ? "—" : `${Math.round(p.features.age)} sessions ago`, s: (p) => p.features.age },
    { h: "Close ÷ high since listing", n: 1, f: (p) => p.features.near_high_l == null ? "—" : `${(p.features.near_high_l * 100).toFixed(0)}%<div class="small muted">base ${p.features.base_len == null ? "—" : Math.round(p.features.base_len) + " sessions"}${p.features.base_depth == null ? "" : ", fell " + (p.features.base_depth * 100).toFixed(0) + "%"}</div>`, s: (p) => p.features.near_high_l },
    { h: "Lock-ups ahead", f: (p) => (p.lockups || []).length ? p.lockups.map((x) => `<div class="small">${esc(fmt.date(x.date))} ${x.estimated ? '<span class="muted">(est.)</span>' : ""}<div class="muted">${esc(x.what)}</div></div>`).join("") : '<span class="muted small">none</span>' },
    { h: "Stage", f: (p) => stageCell(p.timing), s: stageSort },
    { h: "Entry", f: (p) => hintCell(p.timing) },
    { h: "Evaluator mark", n: 1, f: (p) => evalCell(p.evaluation, p.symbol, d.as_of), s: evalSort },
  ], rows, "No new listing is breaking out of its first base or leading since listing right now (or all are hidden by the filters).", { key: "lane-listings" });
  return `<div class="section-gap"></div><div class="card" data-lane="listings">${head}
    <div class="banner info"><div class="ico">i</div><div class="grow"><b>Untested lane, kept out of the model ranking</b> Young stocks have too little history for the models, so they are shown here on their own two rules and judged on their own record.
    ${L.wildcard_count ? `The first one that is not red, not held and has no lock-up expiry inside the hold is the <b>★ wildcard</b>: it appears on the Trades buy day as an extra row (it can be one of your buys) and is tracked on paper either way.` : "The wildcard is switched off (config/trades.toml)."}</div></div><div class="section-gap"></div>${tbl}
    <p class="small muted">${shadow}</p>
    <p class="explain">Rules: <i>${RULE.listing_breakout}</i> (listed 20–252 sessions ago, closes above its high since listing on 1.5×+ volume after a base of 15+ sessions) and <i>${RULE.listing_momentum}</i> (listed 60–252 sessions ago and within 10% of that high). Lock-up dates are estimates from typical rules unless marked otherwise; set a stock's kind with <code>jineeei new-listings --set-kind</code>. Study: <code>jineeei new-listings --market ${m}</code>.</p></div>`;
}
function catalystLane(L, d, m, keep, head) {
  const pc = (v, dp = 1) => (v == null ? "—" : `${(v * 100).toFixed(dp)}%`);
  if (!L.ok) return `<div class="section-gap"></div><div class="card" data-lane="catalyst">${head}<div class="banner warning"><div class="ico">!</div><div class="grow"><b>Nothing to show yet.</b> ${esc(L.reason || "")}</div></div></div>`;
  const sh = L.shadow || {}, sa = sh.algo || {}, sc = sh.control || {}, sk = L.skipped || {};
  const shadow = sh.lists ? `Paper shadow: ${sh.lists} saved lists · its picks ${sa.closed ? fmt.pct(sa.avg, 2) + " per closed trade (" + sa.closed + " closed, " + (sa.open || 0) + " open)" : "none closed yet"}${sc && sc.closed ? `, random control ${fmt.pct(sc.avg, 2)} (${sc.closed} closed)` : ""}.` : "Paper shadow: the first list is saved with the next nightly run, before the open.";
  const rows = (L.picks || []).filter((p) => keep(p));
  const tbl = table([
    { h: "#", n: 1, f: (p) => String(L.picks.indexOf(p) + 1) },
    { h: "Stock", f: (p) => `${stockLink(m, p.symbol)}${p.name ? `<div class="small muted">${esc(p.name.slice(0, 32))}</div>` : ""}`, s: (p) => p.symbol },
    { h: "Results", f: (p) => `${esc(fmt.date(p.results_date))}<div class="small muted">in ${p.sessions_ahead} sessions</div>`, s: (p) => p.sessions_ahead },
    { h: "Sell at the close of", f: (p) => `${esc(fmt.date(p.exit_date))}<div class="small muted">the session before results</div>`, s: (p) => p.exit_date },
    { h: "12-1 momentum", n: 1, f: (p) => `${p.mom12_1 >= 0 ? "+" : ""}${pc(p.mom12_1, 0)}<div class="small muted">top ${Math.max(1, Math.round((1 - p.mom_pct) * 100))}%</div>`, s: (p) => p.mom12_1 },
    { h: "Stage", f: (p) => stageCell(p.timing), s: stageSort },
    { h: "Entry", f: (p) => hintCell(p.timing) },
    { h: "Evaluator mark", n: 1, f: (p) => evalCell(p.evaluation, p.symbol, d.as_of), s: evalSort },
    { h: "Support", f: (p) => p.nowcast_strong ? chip("good", "Strong nowcast") : "—" },
  ], rows, "No stock is a momentum leader with a confirmed results date 8–12 sessions ahead today (or all are hidden by the filters).", { key: "lane-catalyst" });
  return `<div class="section-gap"></div><div class="card" data-lane="catalyst">${head}
    <div class="banner info"><div class="ico">i</div><div class="grow"><b>Experimental: the paper shadow is the test</b> ${esc(L.note || "")}</div></div><div class="section-gap"></div>${tbl}
    <p class="small muted">Today: ${sk.leaders || 0} momentum leaders · ${sk.dated || 0} with a results date ahead · ${sk.unconfirmed || 0} unconfirmed (${m === "US" ? "date does not fit the company's quarterly cadence" : "more than one date in its notices"}) · ${sk.outside_window || 0} outside ${L.window[0]}–${L.window[1]} sessions.</p>
    <p class="small muted">${shadow}</p>
    <p class="explain">Buy the next open, sell at the close of the session before results, so a results gap is never held. A results date counts only when it is confirmed: ${m === "US" ? "Alpha Vantage's calendar date that fits the company's own quarterly cadence after its last SEC 8-K earnings release" : "a board-meeting notice that names the date"}. It stays out of the top 10 until you switch it on in <code>config/catalyst.toml</code>. Text version: <code>jineeei catalyst --market ${m}</code>.</p></div>`;
}

/* ------------------------------------------------------------------ Research · Movers · Entry timing */
async function runEntryTiming(box, d, fresh = false) {
  const P = d.params, btn = $("#et-run", box), root = $("#et-root", box), note = $("#et-note", box);
  btn.disabled = true; note.textContent = fresh ? "Queued for the job runner…" : "Loading the last stored run…";
  try {
    const e = await readStudy(`/api/research/entry-timing/${d.market}?years=${d.years}&target=${P.target}&stop=${P.stop}&top=${P.top}&horizon=${P.horizon}`, root, { fresh });
    note.textContent = `Computed ${e.computed.replace("T", " ")}`;
    renderEntryTiming(root, e);
  } catch (err) {
    root.innerHTML = "";
    if (!fresh && err.code === "no_data" && /has not been run/.test(err.message)) { note.textContent = "Not run yet with these settings: press the button."; return; }
    showError(root, err, { title: err.code === "no_data" ? "Nothing to study yet" : "The study didn't run", kind: err.code === "no_data" ? "warning" : "critical" }); note.textContent = "";
  } finally { btn.disabled = false; }
}
const ET_SET_ORDER = (a, b) => (a.set === "ALL" ? -1 : b.set === "ALL" ? 1 : a.set === "recommended" ? -1 : b.set === "recommended" ? 1 : 0);
function renderEntryTiming(root, e) {
  const P = e.params, sets = e.sets.filter((s) => !s.unavailable).sort(ET_SET_ORDER);
  const pr = e.proposal, chosen = store.get("et-set", "ALL");
  const cur = sets.find((s) => s.set === chosen) || sets[0];
  const kind = pr.ok ? (pr.above_luck ? "good" : "info") : "warning";
  const vname = (c) => `${c} · ${esc(e.variants[c]?.label || "")}`;
  const banner = `<div class="banner ${kind}"><div class="ico">${pr.ok ? "✓" : "i"}</div><div>
    <b>${pr.ok ? `Proposal: ${vname(pr.variant)}` : "Proposal: keep today's rule (next open)"}</b>
    ${esc(pr.reason)}. ${pr.ok ? `On the check period ${fmt.pct(pr.check.avg_trade, 2)} per trade vs ${fmt.pct(pr.e0_check.avg_trade, 2)} for the next open (${fmt.num(pr.check.trades)} trades).` : ""}
    The best cell of a grid is optimistic. Nothing changes until <span class="mono">config/entry.toml</span> says <span class="mono">approved = true</span>; run <span class="mono">jineeei entry-timing --market ${e.market}</span> to get the file.</div></div>`;
  const profRows = sets.map((s) => ({ s, pk: s.profile.check.picks, fit: s.profile.fit.picks }));
  const ctl = sets[0].profile.check.control;
  const ex = (pk, i) => pk.path_excess ? pk.path_excess[i] : null;
  const dipTable = table([
    { h: "Signal set", s: (r) => r.s.label, f: (r) => `<b>${esc(r.s.label)}</b>` },
    { h: "Picks", n: 1, s: (r) => r.pk.n, f: (r) => fmt.num(r.pk.n) },
    { h: "T+1 vs avg stock", n: 1, s: (r) => ex(r.pk, 0), cls: (r) => tint(ex(r.pk, 0), 0.02), f: (r) => delta(ex(r.pk, 0), 1) },
    { h: "T+3", n: 1, s: (r) => ex(r.pk, 2), cls: (r) => tint(ex(r.pk, 2), 0.02), f: (r) => delta(ex(r.pk, 2), 1) },
    { h: "T+5", n: 1, s: (r) => ex(r.pk, 4), cls: (r) => tint(ex(r.pk, 4), 0.02), f: (r) => delta(ex(r.pk, 4), 1) },
    { h: "T+10", n: 1, s: (r) => ex(r.pk, 9), cls: (r) => tint(ex(r.pk, 9), 0.02), f: (r) => delta(ex(r.pk, 9), 1) },
    { h: "Touch −3% in 5", n: 1, s: (r) => r.pk.mae_touch?.["3%"], f: (r) => r.pk.n ? fmt.pctPlain(r.pk.mae_touch["3%"]) : "—" },
    { h: "−5%", n: 1, s: (r) => r.pk.mae_touch?.["5%"], f: (r) => r.pk.n ? fmt.pctPlain(r.pk.mae_touch["5%"]) : "—" },
    { h: "−8%", n: 1, s: (r) => r.pk.mae_touch?.["8%"], f: (r) => r.pk.n ? fmt.pctPlain(r.pk.mae_touch["8%"]) : "—" },
    { h: "Stopped, above entry at T+20", n: 1, s: (r) => r.pk.recover_share, f: (r) => r.pk.recover_share == null ? "—" : `${fmt.pctPlain(r.pk.recover_share)} <span class="small muted">of ${fmt.num(r.pk.stopped)}</span>` },
    { h: "…their avg T+20", n: 1, s: (r) => r.pk.recover_avg, f: (r) => delta(r.pk.recover_avg, 1) },
  ], profRows, "", { key: "et-dip" });
  const vRows = Object.entries(cur.variants).map(([code, c]) => ({ code, fit: c.fit, chk: c.check }))
    .filter((r) => r.code === "E0" || r.fit.trades || r.chk.trades); // E7 (half pullback after results) only has trades for the results-jump set
  const varTable = table([
    { h: "Entry", s: (r) => r.code, f: (r) => `<b>${esc(r.code)}</b> <span class="small muted">${esc(e.variants[r.code].label)}</span>${r.code === pr.candidate ? ` ${chip("good", "chosen on fit")}` : ""}` },
    { h: "Fit avg", n: 1, s: (r) => r.fit.avg_trade, f: (r) => delta(r.fit.avg_trade, 2) },
    { h: "Check avg", n: 1, s: (r) => r.chk.avg_trade, cls: (r) => tint(r.chk.avg_trade, 0.03), f: (r) => delta(r.chk.avg_trade, 2) },
    { h: "vs E0, same picks", n: 1, s: (r) => r.chk.gain_vs_e0, f: (r) => delta(r.chk.gain_vs_e0, 2) },
    { h: "Win rate", n: 1, s: (r) => r.chk.win_rate, f: (r) => r.chk.win_rate == null ? "—" : fmt.pctPlain(r.chk.win_rate) },
    { h: "Worst 5%", n: 1, s: (r) => r.chk.worst5, f: (r) => delta(r.chk.worst5, 1) },
    { h: "Trades", n: 1, s: (r) => r.chk.trades, f: (r) => fmt.num(r.chk.trades) },
    { h: "Bought", n: 1, s: (r) => r.chk.fill_rate, f: (r) => r.chk.fill_rate == null ? "—" : fmt.pctPlain(r.chk.fill_rate) },
    { h: "Skipped picks' avg (next open)", n: 1, s: (r) => r.chk.missed_avg, f: (r) => r.chk.skipped ? `${delta(r.chk.missed_avg, 1)} <span class="small muted">${fmt.num(r.chk.skipped)}</span>` : "—" },
    { h: "Luck band", n: 1, s: (r) => r.chk.band?.avg_trade?.[2], f: (r) => mvBand(r.chk.band) },
    { h: "Verdict", s: (r) => ({ above: 0, inside: 1, too_few: 2, below: 3 })[r.chk.verdict], f: (r) => mvChip(r.chk.verdict) },
  ], vRows, "", { key: "et-var" });
  const sliceTable = (key) => {
    const sl = e.by[key];
    const rows = sl.rows.map((r) => ({ name: r.value, a: r.check.all, p: r.check.picks }));
    return `<div class="card"><div class="card-head"><h2>${esc(sl.title)}</h2><span class="sub">check period</span></div>${table([
      { h: "", s: (r) => r.name, f: (r) => `<b>${esc(r.name)}</b>` },
      { h: "Picks", n: 1, s: (r) => r.p.n, f: (r) => fmt.num(r.p.n || 0) },
      { h: "Picks: T+3 vs avg", n: 1, s: (r) => r.p.path_excess?.[2], f: (r) => delta(r.p.path_excess?.[2], 1) },
      { h: "Picks touch −5% in 5", n: 1, s: (r) => r.p.mae_touch?.["5%"], f: (r) => r.p.n ? fmt.pctPlain(r.p.mae_touch["5%"]) : "—" },
      { h: "Picks: next-open trade", n: 1, s: (r) => r.p.e0_avg, f: (r) => delta(r.p.e0_avg, 2) },
      { h: "All stocks touch −5%", n: 1, s: (r) => r.a.mae_touch?.["5%"], f: (r) => r.a.n ? fmt.pctPlain(r.a.mae_touch["5%"]) : "—" },
      { h: "All stocks: next-open trade", n: 1, s: (r) => r.a.e0_avg, f: (r) => delta(r.a.e0_avg, 2) },
    ], rows, "", { key: `et-${key}` })}</div>`;
  };
  root.innerHTML = banner + `<div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>The dip after the signal · check period ${fmt.date(e.check_window[0])}–${fmt.date(e.check_window[1])}</h2><span class="sub">returns are vs the average liquid stock on the same day</span></div>${dipTable}
      <p class="explain">"Touch −x% in 5" is the share of picks whose lowest close in the 5 sessions after the buy was that far under the buy price; every liquid stock does it some of the time (${ctl.mae_touch ? `${fmt.pctPlain(ctl.mae_touch["3%"])} / ${fmt.pctPlain(ctl.mae_touch["5%"])} / ${fmt.pctPlain(ctl.mae_touch["8%"])}` : "—"} for −3 / −5 / −8%), so only the gap to that is the dip. "Stopped, above entry at T+20" answers "after the sell, some rise": of the picks the −${fmt.pctPlain(P.stop)} stop sold within 5 sessions, the share that were above the buy price again a month on.</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Entry variants</h2><span class="sub"><select id="et-set">${sets.map((s) => `<option value="${esc(s.set)}" ${s.set === cur.set ? "selected" : ""}>${esc(s.label)}</option>`).join("")}</select></span></div>${varTable}
      <p class="explain">Same signals, only the entry changes; exits are +${fmt.pctPlain(P.target)} / −${fmt.pctPlain(P.stop)} / ${P.horizon} sessions on daily closes, costs ${fmt.pct(P.cost, 2)} included. "Luck band" is random liquid stocks bought the same way on the same days. "Bought" is the share of picks the entry actually bought (a limit that never fills, a filter that skips); the next column is what the next open would have made on the picks it skipped — if that is high, the entry skipped winners. No verdict under ${e.min_trades} trades. The luck band and the check period decide, not the fit column.</p></div>
    <div class="section-gap"></div><div id="et-pb"></div>
    <div class="section-gap"></div>
    <div class="grid g2">${sliceTable("fifth_ret5")}${sliceTable("fifth_rsi")}${sliceTable("above20")}${sliceTable("vix3")}</div>
    <div class="small muted">${fmt.num(e.start_days)} start days ${fmt.date(e.window[0])}–${fmt.date(e.window[1])}, every ${P.step} sessions · fit ${fmt.date(e.fit_window[0])}–${fmt.date(e.fit_window[1])}. Text version for a chat: <span class="mono">jineeei entry-timing --market ${e.market}</span></div>`;
  const sel = $("#et-set", root);
  if (sel) sel.addEventListener("change", () => { store.set("et-set", sel.value); renderEntryTiming(root, e); });
  pbCard($("#et-pb", root), e.market, "results");
}
function mvFingerprint(d) {
  const chk = Object.fromEntries(d.fingerprint.check.map((x) => [x.feature, x]));
  return d.fingerprint.fit.map((r) => ({ ...r, chk: chk[r.feature] }));
}
function mvTint(v, base, bad = false) {
  if (v == null || base == null) return "";
  const lift = v - base;
  return (bad ? -lift : lift) > 0.05 ? "cell-pos" : (bad ? -lift : lift) < -0.05 ? "cell-neg" : "";
}
function mvStable(r) {
  const a = r.top.avg_trade, b = r.bot.avg_trade, c = r.chk?.top.avg_trade, e = r.chk?.bot.avg_trade;
  if ([a, b, c, e].some((x) => x == null)) return '<span class="muted">—</span>';
  const s1 = Math.sign(a - b), s2 = Math.sign(c - e);
  if (s1 !== s2) return chip("neutral", "no, flips");
  return chip(s1 > 0 ? "good" : "warning", s1 > 0 ? "yes, top better" : "yes, bottom better");
}
function mvFeat(r, k) {
  const f = r.features[k];
  if (!f || f.value == null) return '<span class="muted">—</span>';
  const v = k === "vol_ratio5" ? fmt.x(f.value) : k === "near_high" ? fmt.pctPlain(f.value) : fmt.pct(f.value, 1);
  return `${v}${f.pct != null ? ` <span class="small muted">${Math.round(f.pct * 100)}</span>` : ""}`;
}

/* ------------------------------------------------------------------ Research · Results studies */
const RS_BUCKET = { gain: "Rose ≥ 5% on ≥ 2× volume", weak: "Fell ≥ 5% on ≥ 2× volume", drop: "Fell ≥ 10% (the J&K case)",
  middle: "Everything else", all: "All filings" };
const rsBand = (b) => b ? `<span class="nowrap num">${fmt.pct(b[0], 1)} … ${fmt.pct(b[2], 1)}</span>` : "—";
const rsH = (k) => ({ runup5: "1 week before", runup10: "2 weeks before", drift5: "1 week", drift10: "2 weeks", drift20: "1 month" }[k] || k);
const rsWinRows = (obj) => Object.entries(obj).map(([k, x]) => ({ k, ...x }));
const rsCols = (first) => [
  first,
  { h: "Filings", n: 1, s: (r) => r.all.n, f: (r) => fmt.num(r.all.n) },
  { h: "Average", n: 1, s: (r) => r.all.avg, cls: (r) => tint(r.all.avg, 0.03), f: (r) => delta(r.all.avg, 2) },
  { h: "Fit avg", n: 1, s: (r) => r.fit.avg, f: (r) => delta(r.fit.avg, 2) },
  { h: "Check avg", n: 1, s: (r) => r.check.avg, cls: (r) => tint(r.check.avg, 0.03), f: (r) => delta(r.check.avg, 2) },
  { h: "Check win rate", n: 1, s: (r) => r.check.win, f: (r) => fmt.pctPlain(r.check.win) },
  { h: "Luck band (check)", n: 1, s: (r) => r.check.band?.[2], f: (r) => rsBand(r.check.band) },
  { h: "Verdict", s: (r) => ({ above: 0, inside: 1, too_few: 2, below: 3 })[r.check.verdict], f: (r) => mvChip(r.check.verdict) },
];

