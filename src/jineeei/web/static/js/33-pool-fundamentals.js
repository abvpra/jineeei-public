async function pagePool(root, m = store.get("pl-m", "IN")) {
  root.innerHTML = '<div class="card loading">Loading…</div>';
  let d;
  try { d = await api(`/api/pool/${m}`); }
  catch (e) { showError(root, e, { title: "Couldn't load the Recommended stocks", retry: () => pagePool(root, m) }); return; }
  const run = d.run, hist = (run && run.models) || {}, ens = hist.ensemble;
  const rf = recFilters();
  const keep = (p) => recKeep(rf, p.timing, p.evaluation);
  const allChosen = d.pool.filter((p) => p.chosen), chosen = allChosen.filter(keep), rest = d.pool.filter((p) => !p.chosen);
  const hiddenN = d.pool.filter((p) => !keep(p)).length + (d.top || []).filter((t) => !keep(t)).length;
  const pc = (x, n = 0) => x == null ? "—" : fmt.pctPlain(x, n);
  const srcChips = (p) => p.sources.map((k) => chip(k === "prediction" ? "warning" : "neutral", POOL_SRC[k] || k)).join(" ");
  const srcTitle = (p) => p.entries.map((e) => `${d.labels[e.source] || e.source}${e.detail ? " · " + e.detail : ""} · ${e.added_on}`).join("\n");
  const goal = `${fmt.pctPlain(d.target, 0)} up at a daily close within ${d.horizon} sessions (about a month), before a ${fmt.pctPlain(d.stop, 0)} fall`;
  const reason = (w) => `<span class="${w[1] >= 0 ? "pos" : "neg"}" title="${w[1] >= 0 ? "pushes the chance up" : "pushes the chance down"}">${w[1] >= 0 ? "▲" : "▼"} ${esc(w[0])}</span>`;
  const when = run ? `ranked on ${fmt.date(run.as_of)} close · run ${esc(new Date(run.created_at).toLocaleString())}` : "not ranked yet";

  const picksTable = table([
    { h: "Stock", f: (p) => `${stockLink(m, p.symbol)}${p.rec_rank ? ` ${chip("good", `Top 10 · #${p.rec_rank}`)}` : ""}${heldChip(p.held)}${p.name ? `<div class="small muted">${esc(p.name.slice(0, 32))}</div>` : ""}`, s: (p) => p.symbol },
    { h: "Why it is in the pool", f: (p) => `<span title="${esc(srcTitle(p))}">${srcChips(p)}</span>`, s: (p) => p.sources.length },
    { h: "Evaluator mark", n: 1, f: (p) => evalCell(p.evaluation, p.symbol, d.as_of), s: evalSort },
    { h: "Close", n: 1, f: (p) => (p.close == null ? "—" : fmt.price(p.close, m)) + `<div class="small muted" data-livepx="${esc(p.symbol)}"></div>`, s: (p) => p.close },
    { h: "Lane", f: (p) => laneCell(p.lanes), s: laneSort },
    { h: "Stage", f: (p) => stageCell(p.timing), s: stageSort },
    { h: "Entry", f: (p) => hintCell(p.timing) },
    { h: "Models agree", n: 1, f: (p) => `${p.agree} of ${p.voters}${p.weak ? "<div>" + chip("warning", "weak: filler") + "</div>" : ""}`, s: (p) => p.agree },
    { h: "Rank today", n: 1, f: (p) => `top ${Math.max(1, Math.round((1 - p.ensemble_pct) * 100))}%`, s: (p) => p.ensemble_pct },
    { h: "Expected 2-week return", n: 1, f: (p) => expCell(p.exp, d.expected), s: expSort },
    { h: "Chance of +10%", f: (p) => Object.entries(p.p || {}).map(([k, v]) => `<div class="small"><span class="muted">${esc((POOL_MODEL[k] || k).replace("LightGBM · ", "LGBM "))}</span> ${pc(v)}</div>`).join("") },
    { h: "What drives it", f: (p) => (p.why || []).map((w) => `<div class="small">${reason(w)}</div>`).join("") || "—" },
    { h: "Results", n: 1, f: (p) => p.days_to_event == null ? "—" : `in ${Math.round(p.days_to_event)} d` },
  ], chosen, run ? "No stock in the pool could be scored. Is the feature table up to date?" : "Press “Rank with the models”.", { key: "pool-picks" });

  const rowFor = (k) => { const v = hist[k]; return v ? { ...v, id: k } : null; };
  const keys = [...Object.keys(POOL_MODEL).filter((k) => hist[k] && !["marks_rule", "momentum_rule", "breakout_rule", "volatility_rule", "ensemble", "ensemble_int", "ensemble_base"].includes(k)), "ensemble", "ensemble_base", "ensemble_int", "marks_rule", "momentum_rule", "breakout_rule", "volatility_rule"];
  const modelRows = keys.map(rowFor).filter(Boolean);
  if (run && run.random) modelRows.push({ ...run.random, id: "random" });
  const histTable = table([
    { h: "Method", f: (r) => esc(r.id === "random" ? "Random picks (control)" : POOL_MODEL[r.id] || r.id) },
    { h: "Test weeks", n: 1, f: (r) => String(r.weeks) },
    { h: `Success of its top ${d.top_k}`, n: 1, f: (r) => pc(r.hit_rate, 1), s: (r) => r.hit_rate },
    { h: "Any stock", n: 1, f: (r) => pc(r.base_hit, 1) },
    { h: "Lift", n: 1, f: (r) => r.lift == null ? "—" : `${r.lift.toFixed(1)}×`, s: (r) => r.lift },
    { h: "Avg trade after costs", n: 1, cls: (r) => tint(r.net_mean), f: (r) => r.net_mean == null ? "—" : fmt.pct(r.net_mean, 2), s: (r) => r.net_mean },
    { h: "Luck alone", n: 1, f: (r) => r.luck ? `${pc(r.luck.hit[0], 0)} to ${pc(r.luck.hit[1], 0)}` : "—" },
    { h: "Verdict", f: (r) => poolVerdict(r.verdict, r.verdict_text) },
  ], modelRows, "No history test yet.");

  const ig = run && run.integrated;
  const integratedNote = !ig ? "" : `<div class="banner ${ig.status === "approved" ? "good" : "info"}"><div class="ico">${ig.status === "approved" ? "✓" : "i"}</div><div class="grow"><b>${ig.status === "approved"
    ? "The integrated LightGBM is choosing these stocks" : ig.passed ? "The integrated LightGBM passed its gate, but its switch is off" : "The integrated LightGBM is a challenger and has not earned the ranking yet"}</b>
    It sees the pool's inputs plus the studies' (breakout and volume detail, history length). Gate, on the last ${ig.held_out_months || 6} months held out from ${esc(ig.held_out_from || "")}: ${(ig.checks || []).map((c) => `${c.ok ? "✓" : "✗"} ${esc(c.name)}`).join(" · ")}.</div></div>`;
  // "above luck" is only an edge if picking the most volatile stocks did not do as well (server wording: pool_eval.wording)
  const boxText = (ens && (ens.verdict_text || ens.verdict)) || "";
  const boxKind = ens && ens.verdict === "above luck" && ens.vs_volatility && ens.vs_volatility.beats === false ? "warning" : "good";
  const banner = !run ? `<div class="banner warning"><div class="ico">!</div><div class="grow"><b>Not ranked yet.</b> Press “Rank with the models” (needs the feature table: <code>jineeei features</code>).</div></div>`
    : run.note ? `<div class="banner warning"><div class="ico">!</div><div class="grow"><b>Read with care.</b> ${esc(run.note)}</div></div>`
    : `<div class="banner ${boxKind}"><div class="ico">${boxKind === "good" ? "✓" : "!"}</div><div class="grow"><b>${esc(boxText)}</b>${ens && ens.hit_rate != null ? ` In history the models' top ${d.top_k} each week reached the target ${pc(ens.hit_rate, 0)} of the time; a random stock ${pc(ens.base_hit, 0)}${ens.vs_volatility && ens.vs_volatility.hit_rate != null ? `; the most volatile stocks ${pc(ens.vs_volatility.hit_rate, 0)} (average trade ${fmt.pct(ens.vs_volatility.net_mean, 2)} against the models' ${fmt.pct(ens.net_mean, 2)})` : ""}.` : ""}</div></div>`;

  root.innerHTML = `
    <div class="card"><div class="card-head"><h2>Recommended stocks · ${m === "IN" ? "India" : "US"}</h2><span class="sub">goal: ${esc(goal)}</span></div>
      <div class="controls">
        <div class="field">Market${seg("plm", [["IN", "India"], ["US", "US"]], m)}</div>
        <button class="btn" id="pl-refresh">Fill the pool now</button>
        <button class="btn primary" id="pl-rank">Rank with the models</button>
        <button class="btn" id="pl-retest" title="Throw away the saved history test and run it again">Retest on history</button>
        <button class="btn" id="pl-eval" title="Run the risk checklist on every pool stock and the models' top list, and give each a 0–100 mark">Evaluate</button>
        <div class="field">Hold${seg("plh", [["10", "10"], ["20", "20"], ["40", "40"]], store.get("pl-hold", "20"))}</div>
        ${recFilterControls(rf)}${hiddenN ? `<span class="small muted">${hiddenN} hidden</span>` : ""}
        <button class="btn" id="pl-paper" ${chosen.length && d.paper.ok ? "" : "disabled"} title="Saves the chosen stocks as a Paper test list, next to a random control, to check them on what happens next">＋ Send chosen to Paper test</button>
        <span class="small" id="pl-job"></span></div>
      <details class="help"${d.paper.ok ? "" : " open"}><summary>What this is and how to read it</summary>
      <p class="small muted" id="pl-eval-note">${d.evaluated_at ? `Evaluated ${esc(new Date(d.evaluated_at).toLocaleString())}. ` : "Not evaluated yet. "}Evaluate checks results dates, falls on past results, news shocks, pending share sales, trend and liquidity, and gives each stock a mark out of 100 with the evidence. Click a mark to read it. It never removes a stock.</p>
      <p class="explain"><b>Stage</b> says how late a stock is, from prices up to the ranking day: ${chip("good", "Early")} a fresh up-move: a breakout or a 3%+ day in the last ${d.stage_rules.early_sessions} sessions, a 5-day return of at least ${fmt.pctPlain(d.stage_rules.early_min_ret5, 0)} and under ${fmt.pctPlain(d.stage_rules.running_ret5, 0)}; ${chip("neutral", "Base")} no move yet; ${chip("warning", "Running")} a 5-day gain of ${fmt.pctPlain(d.stage_rules.running_ret5, 0)}–${fmt.pctPlain(d.stage_rules.late_ret5, 0)}; ${chip("critical", "Late")} over ${fmt.pctPlain(d.stage_rules.late_ret5, 0)} in 5 sessions or ${fmt.pctPlain(d.stage_rules.late_ret10, 0)} in 10, 2-day RSI over ${d.stage_rules.late_rsi2} after a week up, or an upper-circuit close; ${chip("critical", "Falling")} a 5-day return of ${fmt.pctPlain(d.stage_rules.falling_ret5, 0)} or worse, or ${fmt.pctPlain(d.stage_rules.falling_ret10, 0)} in 10 (a falling knife: wait, and Trades does not buy it unless <span class="mono">allow_falling</span> is on); ${chip("warning", "Rebound")} a falling stock with an up day of ${fmt.pctPlain(d.stage_rules.rebound_day_ret, 0)} or more, or a close back above its ${d.stage_rules.rebound_ma_days}-day average. <b>Entry</b> is a suggestion from the last close only: buy at the open, wait for a limit ${fmt.pctPlain(d.stage_rules.limit_below, 1)} below it, or skip. Neither changes a stock's rank. The thresholds are in <span class="mono">config/recommended.toml</span> until the Entry timing study proposes better ones.</p>
      <p class="small ${d.paper.ok ? "muted" : "warn-text"}" id="pl-paper-note">${d.paper.ok ? `Each night's picks are also saved to Paper test automatically, before the ${esc(fmt.date(d.paper.entry_date))} open.` : esc(d.paper.why || "")}</p>
      <p class="explain">Six sources feed the pool (Movers study rules, the weekly Algos, the Event-study rule — a 52-week-high breakout on 2× volume — Strong results — profit up over 30% q/q and y/y, filed in the last two weeks — Nowcast — monthly sales or provisional numbers pointing to strong results, added only when you press the button on the Results nowcast tab — and your open bullish forecasts) and you can add stocks yourself. A stock stays two weeks after its signal. Every model is then trained on the stocks' own history (${d.lightgbm ? "logistic regression and LightGBM" : "logistic regression; install LightGBM for the tree models"}), tested month by month on data it had not seen, with costs taken off, and compared with random picks. The pool is ranked against every liquid stock that day; only stocks the models agree on are chosen.</p>
      </details></div>
    <div id="pl-card"></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Picks for the next month</h2><span class="sub">${esc(when)}</span></div>${banner}<div class="section-gap"></div>${picksTable}
      <p class="explain">“Chance of +10%” is each model's own estimate. They are trained on all stocks, so a typical stock sits near ${pc(ens && ens.base_hit, 0) === "—" ? "the base rate" : pc(ens.base_hit, 0)}; look at the rank and agreement, not one number. ▲/▼ are what pushes a model's number up or down for that stock.</p></div>
    ${recommendedCard(d, m)}
    ${returnModelCard(d)}
    ${lanesPanel(d, m)}
    ${poolLanes(d, m, keep, pc, reason)}
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Top stocks by the models · whole universe</h2><span class="sub">${esc(when)}</span></div>
      ${table([
        { h: "#", n: 1, f: (t) => String(d.top.indexOf(t) + 1) },
        { h: "Stock", f: (t) => `${stockLink(m, t.symbol)}${heldChip(t.held)}${t.skip_reason ? ` ${chip("warning", t.skip_reason)}` : ""}${t.name ? `<div class="small muted">${esc(t.name.slice(0, 32))}</div>` : ""}`, s: (t) => t.symbol },
        { h: "In the pool?", f: (t) => t.sources.length ? t.sources.map((k) => chip(k === "prediction" ? "warning" : "neutral", POOL_SRC[k] || k)).join(" ") : `<button class="btn" data-addpool="${esc(t.symbol)}" title="Add to the pool so it can be sent to Paper test">＋ Add</button>`, s: (t) => t.sources.length },
        { h: "Evaluator mark", n: 1, f: (t) => evalCell(t.evaluation, t.symbol, d.as_of), s: evalSort },
        { h: "Close", n: 1, f: (t) => (t.close == null ? "—" : fmt.price(t.close, m)) + `<div class="small muted" data-livepx="${esc(t.symbol)}"></div>`, s: (t) => t.close },
        { h: "Today", n: 1, f: (t) => recTodayCell(t, d.top.indexOf(t)) },
        { h: "Lane", f: (t) => laneCell(t.lanes), s: laneSort },
        { h: "Stage", f: (t) => stageCell(t.timing), s: stageSort },
        { h: "Entry", f: (t) => hintCell(t.timing) },
        { h: "Models agree", n: 1, f: (t) => `${t.agree} of ${t.voters}`, s: (t) => t.agree },
        { h: "Rank today", n: 1, f: (t) => `top ${Math.max(0.1, Math.round((1 - t.ensemble_pct) * 1000) / 10)}%`, s: (t) => t.ensemble_pct },
        { h: "Expected 2-week return", n: 1, f: (t) => expCell(t.exp, d.expected), s: expSort },
        { h: "Chance of +10%", f: (t) => Object.entries(t.p || {}).map(([k, v]) => `<div class="small"><span class="muted">${esc((POOL_MODEL[k] || k).replace("LightGBM · ", "LGBM "))}</span> ${pc(v)}</div>`).join("") },
        { h: "What drives it", f: (t) => (t.why || []).map((w) => `<div class="small">${reason(w)}</div>`).join("") || "—" },
        { h: "Results", n: 1, f: (t) => t.days_to_event == null ? "—" : `in ${Math.round(t.days_to_event)} d` },
      ], (d.top || []).filter(keep), run ? "No ranking stored with this run. Rank again." : "Press “Rank with the models”.", { key: "pool-top" })}
      <p class="explain">The models' ${d.top ? d.top.length : 0} best-ranked stocks out of every liquid stock, whether or not any source put them in the pool. These are what the history test measures; the pool is a narrower, rule-selected list. Use “＋ Add” to put one in the pool and send it to Paper test.</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>How each model did on history</h2><span class="sub">${run && run.from ? `${esc(fmt.date(run.from))} to ${esc(fmt.date(run.to))} · ${run.folds} test months` : "no test yet"}</span></div>
      ${histTable}${integratedNote}
      <p class="explain">Each week of the test, the method picks its top ${d.top_k} stocks and buys at the next open with a ${fmt.pctPlain(d.target, 0)} target and ${fmt.pctPlain(d.stop, 0)} stop. Each month's picks come from a model trained only on days whose outcome was already known. “Luck alone” is the 95% range of random picks on the same days; above it counts as skill, anything else does not.</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Whole pool</h2><span class="sub">${d.pool.length} stocks · ${allChosen.length} chosen</span></div>
      <div class="controls"><div class="field">Add a stock<input type="text" id="pl-sym" list="pl-syms" autocomplete="off" placeholder="symbol" style="width:150px"><datalist id="pl-syms"></datalist></div>
        <div class="field">Note<input type="text" id="pl-note" maxlength="200" style="width:220px" placeholder="optional"></div><button class="btn" id="pl-add">Add</button><span class="small" id="pl-msg"></span></div>
      ${table([
        { h: "Stock", f: (p) => `${stockLink(m, p.symbol)}${p.name ? `<div class="small muted">${esc(p.name.slice(0, 32))}</div>` : ""}`, s: (p) => p.symbol },
        { h: "Source", f: (p) => `<span title="${esc(srcTitle(p))}">${srcChips(p)}</span>`, s: (p) => p.sources.length },
        { h: "In since", f: (p) => fmt.date(p.first_added), s: (p) => p.first_added },
        { h: "Evaluator mark", n: 1, f: (p) => evalCell(p.evaluation, p.symbol, d.as_of), s: evalSort },
        { h: "Lane", f: (p) => laneCell(p.lanes), s: laneSort },
        { h: "Stage", f: (p) => stageCell(p.timing), s: stageSort },
        { h: "Entry", f: (p) => hintCell(p.timing) },
        { h: "Rank today", n: 1, f: (p) => p.scored ? `top ${Math.max(1, Math.round((1 - p.ensemble_pct) * 100))}%` : '<span class="muted">not ranked</span>', s: (p) => p.ensemble_pct },
        { h: "Models agree", n: 1, f: (p) => p.scored ? `${p.agree} of ${p.voters}` : "—" },
        { h: "", f: (p) => `<button class="btn" data-rm="${esc(p.symbol)}">Remove</button>` },
      ], d.pool.filter(keep), "The pool is empty. Press “Fill the pool now”.", { key: "pool-all", sort: [5, "desc"] })}</div>`;

  onSeg(root, "plm", (v) => { store.set("pl-m", v); pagePool(root, v); });
  onRecFilters(root, () => pagePool(root, m));
  drawReturnModel(d);
  recFoldSections(root);
  onLanesPanel(root, m, () => pagePool(root, m));
  const post = async (path, body) => api(`/api/pool/${m}/${path}`, { method: "POST", headersJson: true, body: JSON.stringify(body || {}) });
  onSeg(root, "plh", (v) => { store.set("pl-hold", v); $$('[data-seg="plh"] button', root).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); });
  $("#pl-eval").addEventListener("click", async (e) => {
    const b = e.currentTarget;
    b.disabled = true; b.textContent = "Evaluating…";
    try {
      const r = await api(`/api/evaluate/${m}?hold=${store.get("pl-hold", "20")}`, { method: "POST", timeout: 180000 });
      toast(`Evaluated ${r.stocks} stocks: ${r.verdicts.red} red, ${r.verdicts.amber} amber, ${r.verdicts.green} green`, "good");
      pagePool(root, m);
    } catch (err) { b.disabled = false; b.textContent = "Evaluate"; toast(`${err.message}${err.hint ? " " + err.hint : ""}`); }
  });
  $$("[data-eval]", root).forEach((b) => b.addEventListener("click", () => openEvalCard(m, b.dataset.eval, false, store.get("pl-hold", "20"))));
  $("#pl-refresh").addEventListener("click", async () => {
    try { const r = await post("refresh"); toast(`Added ${Object.values(r.added).reduce((a, b) => a + b, 0)} new signals`, "good"); pagePool(root, m); } catch (e) { toast(e.message); }
  });
  $("#pl-add").addEventListener("click", async () => {
    const sym = $("#pl-sym").value.trim(); if (!sym) return;
    try { await post("add", { symbol: sym, note: $("#pl-note").value }); toast(`${sym.toUpperCase()} added`, "good"); pagePool(root, m); }
    catch (e) { const el = $("#pl-msg"); el.textContent = e.message; el.className = "small err"; }
  });
  $$("[data-rm]", root).forEach((b) => b.addEventListener("click", async () => {
    try { await post("remove", { symbol: b.dataset.rm }); pagePool(root, m); } catch (e) { toast(e.message); }
  }));
  let t; $("#pl-sym").addEventListener("input", (e) => { clearTimeout(t); t = setTimeout(async () => {
    try { const r = await api(`/api/symbols/${m}?q=${encodeURIComponent(e.target.value)}`); $("#pl-syms").innerHTML = r.slice(0, 15).map((x) => `<option value="${esc(x.symbol)}">${esc((x.name || "").slice(0, 30))}</option>`).join(""); } catch { /* checked on add */ }
  }, 200); });

  $$("[data-addpool]", root).forEach((b) => b.addEventListener("click", async () => {
    try { await post("add", { symbol: b.dataset.addpool }); toast(`${b.dataset.addpool} added to the pool`, "good"); pagePool(root, m); } catch (e) { toast(e.message); }
  }));
  $("#pl-paper").addEventListener("click", async (e) => {
    e.target.disabled = true;
    try {
      const r = await post("to-paper");
      toast(`${r.added ? `Added ${r.added} stock${r.added > 1 ? "s" : ""}` : "Already there"} · ${r.label}, ${fmt.date(r.signal_date)} close (${r.algo} picks, ${r.control} random control). Open Paper test to follow it.`, "good");
      e.target.textContent = "✓ In Paper test";
    } catch (err) { e.target.disabled = false; toast(`${err.message}${err.hint ? " " + err.hint : ""}`); }
  });

  // the two heavy buttons run as background jobs and refresh the page when done
  const btns = ["#pl-rank", "#pl-retest"].map((q) => $(q));
  const show = (j) => {
    const el = $("#pl-job"); if (!el) return;
    btns.forEach((b) => { b.disabled = j.status === "running"; });
    el.innerHTML = j.status === "running" ? `${runChip("running")} <span class="muted">${esc((j.log.at(-1) || "starting…").slice(-90))}</span>`
      : j.status === "failed" ? `${runChip("failed")} <span class="muted">${esc(j.summary || "")}</span>` : runChip(j.status);
  };
  const watch = (job) => {
    show(job);
    if (job.status !== "running") return;
    const tm = setInterval(async () => {
      let j;
      try { j = (await api("/api/jobs")).jobs.find((x) => x.id === job.id); } catch { return; }
      if (!j) { clearInterval(tm); return; }
      show(j);
      if (j.status !== "running") { clearInterval(tm); if (j.status !== "failed") pagePool(root, m); }
    }, 2000);
    pageTimers.push(tm);
  };
  const start = (name) => async () => {
    btns.forEach((b) => { b.disabled = true; });
    try { watch(await api(`/api/jobs/${name}`, { method: "POST" })); } catch (e) { toast(e.message || "Couldn't start"); btns.forEach((b) => { b.disabled = false; }); }
  };
  $("#pl-rank").addEventListener("click", start(`pool-${m}`));
  $("#pl-retest").addEventListener("click", start(`pool-retest-${m}`));
  api("/api/jobs").then((j) => { const r = j.jobs.find((x) => x.name.startsWith("pool-") && x.name.endsWith(m) && x.status === "running"); if (r) watch(r); }).catch(() => {});
  recLivePrices(root, m);
}
/** The "Today" column of the top 20: the live move against the last close, filled by recLivePrices; "closed" outside hours. */
const REC_TODAY = 20;
const recTodayCell = (t, rank) => (rank >= 0 && rank < REC_TODAY ? `<span data-today="${esc(t.symbol)}"><span class="muted">—</span></span>` : '<span class="muted">—</span>');
function recTodayHtml(p, hours) {
  const c = liveChg(p);
  return c != null ? delta(c, 2) : hours && !hours.open ? '<span class="muted small">closed</span>' : '<span class="muted">—</span>';
}
/** Recommended: the live price under each close and the Today column while the market is open. India only with Groww's live plan on
 * (config groww.live), so the NSE feed is not asked for 40 stocks a minute; without it the page keeps the close. US: Alpaca IEX. */
async function recLivePrices(root, m) {
  const gen = window._liveGen;
  if (m === "IN") {
    let st;
    try { st = await api("/api/groww/status"); } catch { return; }
    if (!st.live) return;
  }
  if (window._liveGen !== gen) return;
  const syms = [...new Set([...root.querySelectorAll("[data-today]")].map((e) => e.dataset.today).concat([...root.querySelectorAll("[data-livepx]")].map((e) => e.dataset.livepx)))].slice(0, 60);  // the top 20 first
  await livePrices(m, syms, (prices, hours) => {
    root.querySelectorAll("[data-livepx]").forEach((e) => {
      const x = prices[e.dataset.livepx];
      e.innerHTML = x && x.source !== "close" ? `now ${priceTag(x, m)}` : "";
    });
    root.querySelectorAll("[data-today]").forEach((e) => { e.innerHTML = recTodayHtml(prices[e.dataset.today], hours); });
  });
}

async function loadStockPredictions(m, sym) {
  const el = $("#stk-pred");
  if (!el) return;
  let d;
  try { d = await api(`/api/stock/${m}/${encodeURIComponent(sym)}/predictions`); } catch { return; }
  if (!d.predictions.length || !$("#stk-pred")) return;
  el.innerHTML = `<div class="section-gap"></div><div class="card"><div class="card-head"><h2>Your forecasts on ${esc(sym)}</h2><a class="small" href="#/research" id="stk-pred-go">Open My predictions</a></div>
    ${d.predictions.map((p) => `<div class="small muted" style="margin-top:6px">saved ${esc((p.created_at || "").slice(0, 10))}${p.back_entered ? " · back-entered" : ""}</div>${p.legs.map((lg) => prLegHtml(lg, m)).join("")}`).join("")}</div>`;
  $("#stk-pred-go").addEventListener("click", () => store.set("r-tab", "predictions"));
}

/* ------------------------------------------------------------------ Stock · results & valuation (Overview) */
async function renderFundamentals(m, sym) {
  const el = $("#fund");
  if (!el) return;
  let d;
  try { d = await api(`/api/stock/${m}/${encodeURIComponent(sym)}/fundamentals`, { timeout: 30000 }); }
  catch (e) { showError(el, e, { title: "No results & valuation", retry: () => renderFundamentals(m, sym), kind: "warning" }); return; }
  if (!$("#fund")) return; // the page changed while loading
  const v = d.valuation, t = d.ttm, pr = d.peers, mk = d.marks;
  const mny = (x) => x == null ? "—" : x < 0 ? `−${fmt.money(-x, m)}` : fmt.money(x, m);
  const eps = (x) => x == null ? "—" : x < 0 ? `−${fmt.price(-x, m)}` : fmt.price(x, m);
  const mon = (iso) => fmt.date(iso).replace(/^\d+ /, "").replace(/ 20(\d\d)$/, " $1");

  // headline numbers
  const peTile = v.loss_making
    ? `<div class="value sm">${chip("warning", "loss-making")}</div><div class="meta">no GAAP P/E: the last four quarters' EPS is ${eps(v.eps_used)}${v.forward_pe ? `<br><span title="${esc(v.forward_pe_source)}">forward P/E ${v.forward_pe.toFixed(1)}× (analysts' estimates)</span>` : ""}</div>`
    : v.pe == null
      ? `<div class="value">—</div><div class="meta">no P/E stored. Type one on the Marks tab.</div>`
      : `<div class="value">${v.pe.toFixed(1)}×</div><div class="meta">${esc(v.pe_source)}${v.sector_pe ? ` · exchange sector P/E ${v.sector_pe.toFixed(1)}×` : ""}${v.forward_pe ? `<br><span title="${esc(v.forward_pe_source)}">forward P/E ${v.forward_pe.toFixed(1)}× (analysts' estimates; the figure above is GAAP, trailing)</span>` : ""}</div>`;
  const growthMeta = t.eps_growth != null ? `${delta(t.eps_growth, 0)} vs the year before` : (t.eps_prev != null && t.eps_prev <= 0 ? "year before was a loss: no growth %" : "year-before quarters not stored");
  const epsTile = t.eps != null
    ? `<div class="value">${eps(t.eps)}</div><div class="meta">${growthMeta} · to ${fmt.date(t.to)}</div>`
    : v.eps_used != null ? `<div class="value">${eps(v.eps_used)}</div><div class="meta">${esc("from the exchange page")} · fewer than four consecutive quarters stored</div>`
      : `<div class="value">—</div><div class="meta">fewer than four consecutive quarters stored</div>`;
  const peerTile = !pr || pr.median_pe == null
    ? `<div class="value">—</div><div class="meta">${pr ? "too few profitable peers with a P/E" : "no Marks snapshot yet"}</div>`
    : `<div class="value">${pr.median_pe.toFixed(1)}×</div><div class="meta">${pr.premium == null ? "this stock has no P/E to compare" : `<span class="delta ${pr.premium > 0 ? "down" : "up"}">${fmt.pctPlain(Math.abs(pr.premium), 0)} ${pr.premium > 0 ? "dearer" : "cheaper"}</span> than the median${pr.cheaper_than != null ? ` · cheaper than ${fmt.pctPlain(pr.cheaper_than, 0)} of peers` : ""}`}</div>`;
  const peerLabel = pr ? `Peer median P/E · ${pr.n} peers${pr.whole_market ? " · whole market" : ""}` : "Peer median P/E";
  const capTile = `<div class="value">${mk ? `#${mk.rank} <span class="muted small">of ${mk.of}</span>` : "—"}</div>
    <div class="meta">${mk ? `Marks ${mk.total == null ? "—" : Math.round(mk.total)}` : "not in the Marks snapshot"}${v.market_cap != null ? ` · market value ${fmt.money(v.market_cap, m)}` : ""}</div>`;

  // 8 quarters, oldest to newest
  const qs = d.quarters.slice().reverse();
  const rowDefs = [
    ["Revenue", (r) => mny(r.revenue)],
    ["Net profit", (r) => `<span class="${r.net_profit != null && r.net_profit < 0 ? "err" : ""}">${mny(r.net_profit)}</span>`],
    ["Net margin", (r) => fmt.pctPlain(r.margin, 1)],
    ["EPS", (r) => eps(r.eps)],
    ["Revenue y/y", (r) => delta(r.rev_yoy, 0)], ["Revenue q/q", (r) => delta(r.rev_qoq, 0)],
    ["Profit y/y", (r) => growthCell(r.np_yoy, r.np_yoy_why, r.margin_chg_yoy)], ["Profit q/q", (r) => growthCell(r.np_qoq, r.np_qoq_why, r.margin_chg_qoq)],
    ["EPS y/y", (r) => delta(r.eps_yoy, 0)],
    ["Share price (quarter end)", (r) => r.price == null ? "—" : fmt.price(r.price, m)],
    ["Price move in the quarter", (r) => delta(r.price_qoq, 0)],
    ["Price, 5 sessions after results", (r) => `<span title="${r.released ? `from the release on ${esc(fmt.date(r.released))}${r.released_real ? "" : " (estimated date)"}: the same date as the results card` : ""}">${delta(r.react_5d, 1)}</span>`],
  ];
  const cols = [{ h: "", f: (row) => `<b class="small">${row[0]}</b>` },
    ...qs.map((q, i) => ({ h: mon(q.period_end), n: 1, f: (row) => row[1](qs[i]) }))];
  const chartHtml = qs.length ? '<div id="fund-ch" style="margin-top:6px"></div>' : "";
  const qTable = qs.length ? table(cols, rowDefs, "") : '<div class="muted small">No quarterly results stored for this stock.</div>';
  const short = d.stored_quarters < d.wanted;

  // sector peers
  const sp = d.sector_peers;
  const peerRows = sp ? sp.rows.concat(sp.me ? [sp.me] : []) : [];
  const peerTable = peerRows.length ? table([
    { h: "Same industry", f: (r) => r.symbol === sym ? `<b>${esc(r.symbol)}</b>` : stockLink(m, r.symbol) },
    { h: sp.by === "market value" ? "Mkt cap" : "Traded", n: 1, f: (r) => sp.by === "market value" && r.cap != null ? fmt.money(r.cap, m) : `#${r.size_rank}` },
    { h: "P/E", n: 1, f: (r) => r.pe == null ? "—" : `${r.pe.toFixed(1)}×` },
    { h: "Marks", n: 1, f: (r) => r.total == null ? "—" : r.total.toFixed(0) },
    { h: "1M", n: 1, f: (r) => delta(r.ret_1m, 0) },
  ], peerRows) : '<div class="muted small">No sector stored yet. Run Fundamentals on the Data page.</div>';

  // ownership (India)
  const h = d.holding;
  setTimeout(() => {
    const host = $("#fund-ch");
    if (!host || !qs.length) return;
    comboChart(host, { labels: qs.map((q) => mon(q.period_end)), height: 240,
      bars: [{ name: "Revenue", color: cssVar("--s1"), values: qs.map((q) => q.revenue) }, { name: "Net profit", color: cssVar("--s3") || cssVar("--up"), values: qs.map((q) => q.net_profit) }],
      line: { name: "Share price", color: cssVar("--s2"), values: qs.map((q) => q.price) },
      yFmt: (v) => v == null ? "—" : v < 0 ? `−${fmt.money(-v, m)}` : fmt.money(v, m), y2Fmt: (v) => fmt.price(v, m),
      tipTitle: (i) => `Quarter to ${fmt.date(qs[i].period_end)}` });
  }, 0);
  const own = h ? `<div class="small ink2" style="margin-top:10px">Ownership to ${fmt.date(h.period_end)}: ${[["Promoter", "promoter"], ["FII", "fii"], ["DII", "dii"], ["Mutual funds", "mf"], ["Public", "public"]].filter(([, k]) => h[k] != null)
    .map(([l, k]) => `${l} <b>${(+h[k]).toFixed(1)}%</b>${h[k + "_chg"] != null && Math.abs(h[k + "_chg"]) >= 0.05 ? ` <span class="${h[k + "_chg"] > 0 ? "delta up" : "delta down"}">${h[k + "_chg"] > 0 ? "+" : "−"}${Math.abs(h[k + "_chg"]).toFixed(1)}</span>` : ""}`).join(" · ")}</div>` : "";
  const ev = d.next_event ? `${chip("neutral", `next ${d.next_event.kind}: ${fmt.date(d.next_event.date)}`)}` : "";
  const tags = [...new Set([v.sector, v.industry, v.basic_industry].filter(Boolean))];

  el.innerHTML = `
    <div class="grid g4">
      <div class="tile"><div class="label">P/E</div>${peTile}</div>
      <div class="tile"><div class="label">EPS · last 4 quarters</div>${epsTile}</div>
      <div class="tile"><div class="label">${esc(peerLabel)}</div>${peerTile}</div>
      <div class="tile"><div class="label">Marks rank</div>${capTile}</div>
    </div>
    <div class="small muted" style="margin:10px 0 6px">${d.statement ? `${esc(d.statement[0].toUpperCase() + d.statement.slice(1))} results` : ""}${t.margin != null ? ` · net margin over the last 4 quarters ${fmt.pctPlain(t.margin, 1)}` : ""}${t.profitable_quarters != null ? ` · ${t.profitable_quarters} of 4 quarters profitable` : ""} ${ev}</div>
    ${chartHtml}
    ${qTable}
    <div class="section-gap"></div>
    <div class="grid g2">
      <div>${peerTable}</div>
      <div class="small ink2">${tags.length ? `<div>${tags.map((x) => chip("neutral", x)).join(" ")}</div>` : ""}${own}</div>
    </div>
    <p class="explain">P/E is price ÷ the last four quarters' EPS when four consecutive quarters are stored, otherwise the exchange's own figure. y/y compares with the same quarter a year earlier and q/q with the quarter before; where that quarter is missing, or was a loss, no % is shown instead of a wrong one. The share price is the split-adjusted close on the quarter's last day; “5 sessions after results” runs from the close before the filing day, and some filing dates are estimates.${short ? ` Only ${d.stored_quarters} of ${d.wanted} quarters are stored for this stock; run Fundamentals with a longer history on the Data page to fill more.` : ""} Peers are the same industry in the liquid universe${pr && pr.whole_market ? " (too few, so the whole liquid market is used)" : ""}; the Marks tab explains how the P/E is scored.${d.marks_as_of ? ` Peer figures from the Marks snapshot of ${fmt.date(d.marks_as_of)}.` : ""}</p>`;
}

/* ------------------------------------------------------------------ Data */
/** Data page: Groww (India, read-only): the live feed's age, today's 1-minute bars, API usage against the rate limits, the catalyst backfill. */
function growwHealthCard(h) {
  if (!h || !h.enabled) return "";
  const f = h.feed || {}, b = h.bars_today, bf = h.backfill || {};
  const feedChip = f.state === "running" ? chip("good", "running") : f.state === "stale" ? chip("critical", "stale") : chip("neutral", f.state || "—");
  const age = f.age_min == null ? "no tick yet" : f.age_min < 1 ? "under a minute ago" : `${Math.round(f.age_min)} min ago`;
  const KL = { live_data: "Live data (LTP, quotes)", historical: "Historical candles", non_trading: "Holdings, order list, profile", auth: "Logins / WebSocket token" };
  const share = (u) => u.peak_share == null ? "—" : `<span class="pbar"><i style="width:${Math.min(100, Math.round(u.peak_share * 100))}%"></i></span> ${Math.round(u.peak_share * 100)}%`;
  const rows = (h.usage || []).map((u) => ({ ...u, label: KL[u.kind] || u.kind }));
  const sum = (k) => rows.reduce((a, u) => a + (u[k] || 0), 0);
  const by = bf.by || {}, n = (r, s) => (by[r] || {})[s] || 0, tot = (r) => Object.values(by[r] || {}).reduce((a, x) => a + x, 0);
  const waiting = n("catalyst", "pending") + n("control", "pending"), empty = n("catalyst", "empty") + n("control", "empty");
  const bfLine = tot("catalyst")
    ? `Catalyst day-1 minute bars: <b>${fmt.num(n("catalyst", "ok"))}</b> of ${fmt.num(tot("catalyst"))} stock-days stored, control ${fmt.num(n("control", "ok"))} of ${fmt.num(tot("control"))}`
      + (waiting ? ` · ${fmt.num(waiting)} waiting` : "") + (empty ? ` · ${fmt.num(empty)} with no data at Groww` : "") + (bf.first ? ` · ${fmt.date(bf.first)} – ${fmt.date(bf.last)}` : "")
    : 'Catalyst day-1 minute bars: not fetched yet (<span class="mono">jineeei news-minute-sync --study</span>).';
  const login = h.configured ? (h.logged_in_today ? "logged in today" : "not logged in yet today") : "not set up";
  return `<div class="card"><div class="card-head"><h2>Groww · India</h2><span class="sub">read-only · live data ${h.live ? "on" : "off"} · ${login}${h.login_failed_at ? " · " + chip("critical", "login failed") : ""}</span></div>
    <div class="grid g3 mini">
      <div class="tile"><div class="label">Live feed</div><div class="value sm">${feedChip}</div><div class="meta">last tick ${esc(age)} · ${fmt.num(f.fresh_stocks || 0)} stocks in the last 2 min${f.in_session ? ` · stale after ${f.stale_after_min} min` : ""}</div></div>
      <div class="tile"><div class="label">1-minute bars today</div><div class="value sm">${b ? fmt.num(b.stocks) + " stocks" : "—"}</div><div class="meta">${b && b.last ? `newest ${esc(new Date(b.last).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }))} · ${fmt.num(b.candles)} from candles, ${fmt.num(b.from_feed)} from the feed` : "none yet"}</div></div>
      <div class="tile"><div class="label">Throttled today (HTTP 429)</div><div class="value sm">${fmt.num(sum("throttled"))}</div><div class="meta">${fmt.num(sum("errors"))} errors in ${fmt.num(sum("today"))} calls</div></div>
    </div>
    <div class="section-gap"></div>
    ${table([
      { h: "API usage today", f: (u) => esc(u.label) },
      { h: "Calls", n: 1, f: (u) => fmt.num(u.today) + (u.per_day ? ` <span class="small muted">/ ${fmt.num(u.per_day)} a day</span>` : "") },
      { h: "Last hour", n: 1, f: (u) => fmt.num(u.last_hour) },
      { h: "Busiest minute", n: 1, f: (u) => `${fmt.num(u.peak_min)} <span class="small muted">/ ${fmt.num(u.per_min)}</span>` },
      { h: "Of the limit", f: share },
      { h: "Limit / s", n: 1, f: (u) => fmt.num(u.per_sec) },
      { h: "Errors · 429", n: 1, f: (u) => `${fmt.num(u.errors)} · ${fmt.num(u.throttled)}` },
    ], rows)}
    <p class="small">${bfLine}</p>
    <p class="explain">Counted per minute by every Jineeei process (timers, the nightly job, this dashboard). Groww's limits are per type, per second and per minute (config/groww.toml). Jineeei never calls an order endpoint.</p></div>`;
}

