async function pageObserve(root) {
  const m = store.get("r-obm", "IN"), dim = store.get("r-obd", "lane");
  root.innerHTML = `<div class="card"><div class="card-head"><h2>Observation · what the price did, whatever anyone would have done</h2><span class="sub">${seg("obm", [["IN", "India"], ["US", "US"]], m)}</span></div>
    <details class="help"><summary>What this is and how to read it</summary><p class="explain">Every stock that enters the whole pool or the Recommended top 10 is watched for 10 sessions from the next open, with <b>no stop, no target and no exit</b>. The row keeps what was known that night (sources, lanes, model scores, stage, Evaluator mark, sector, volatility, days to results) and then the path: the highest high and lowest low against the entry price, which came first, the close at day 5 and 10, and whether +5 / +10 / +15% or −5 / −8% were touched. <b>Won</b> = +10% reached on an earlier day than −5% (a day that reaches both counts as a loss). Rows marked <i>history</i> were rebuilt from stored pool runs and the models' weekly out-of-sample ranks. Reports use <i>fresh</i> rows only (a stock already being watched is not counted again). The random baseline is liquid stocks drawn on the same days.
    <b>The main number is now the 2-week return:</b> the close of session 10 against the next open, minus the round-trip cost (<i>after costs</i>), and the same beyond the market (NIFTY 500 / SPY from the same entry day to the same exit day, the same cost taken off both). The won / touched columns stay as secondary reading.
    <b>Nothing here is applied.</b> The recalibration, the meta-labeling model, the stage threshold and the widths are proposals on the Verdicts page. Run it on the server with <span class="mono">jineeei observe --market ${m}</span> (nightly after the pool step; add <span class="mono">--backfill</span> the first time).</p></details></div>
    <div class="section-gap"></div><div id="ob-out"><div class="loading">Loading…</div></div>`;
  onSeg(root, "obm", (v) => { store.set("r-obm", v); pageResearch(); });
  const out = $("#ob-out", root);
  let d;
  try { d = await api(`/api/research/observe/${m}`); } catch (e) { showError(out, e, { title: "No observations yet", retry: () => pageObserve(root) }); return; }
  if (!d.n_rows) { out.innerHTML = `<div class="card"><div class="muted">${esc(d.note || "No completed rows yet: the first paths finish 10 sessions after the first entries. Run with --backfill to read the past.")}</div></div>`; return; }
  const cnt = d.counts || {};
  const open = Object.entries(cnt).filter(([k]) => k.includes("/open/")).reduce((a, [, v]) => a + v, 0);
  const summary = `<div class="card"><div class="card-head"><h2>Where things stand</h2><span class="sub">analysis of ${esc(String(d.ran_at || "").slice(0, 16).replace("T", " "))} · ${d.span ? `${esc(d.span[0])} to ${esc(d.span[1])}` : ""}</span></div>
    <p class="small">${fmt.num(d.n_rows)} completed rows (${fmt.num(d.n_cohort)} cohort, ${fmt.num(d.n_fresh)} fresh) · ${fmt.num(open)} still open.</p>${(() => {
      const b = d.baseline || {}, pt = d.partition || {}, mx = pt.matrix || {};
      const of = (v, f) => (v && v.n ? { ...v, of_fresh: f && f.n != null ? f.n : null } : null);
      const rows = [["Cohort (fresh)", b.cohort], ["Cohort, every row", b.all], ["Repeats (a stock already watched)", b.repeats], ["Whole pool", b.pool], ["Recommended top 10", b.top10],
        ["Live (nightly)", of(b.live, b.live_fresh)], ["History (backfilled)", of(b.history, b.history_fresh)], ["Random liquid stocks", b.baseline]].filter((r) => r[1] && r[1].n).map(([name, v]) => ({ name, ...v }));
      const note = pt.cohort ? `<p class="small muted">The ${fmt.num(pt.cohort)} completed cohort rows split two ways: <b>${fmt.num(pt.history)} history</b> (backfilled) + <b>${fmt.num(pt.live)} live</b>, and <b>${fmt.num(pt.fresh)} fresh</b> + <b>${fmt.num(pt.repeat)} repeats</b>. Fresh is not the same as live: history ${fmt.num(mx.history_fresh)} fresh · ${fmt.num(mx.history_repeat)} repeat, live ${fmt.num(mx.live_fresh)} fresh · ${fmt.num(mx.live_repeat)} repeat. Still open (not counted above): ${fmt.num((d.pending && d.pending.history) || 0)} history · ${fmt.num((d.pending && d.pending.live) || 0)} live. Every group above uses the same completed rows.</p>` : "";
      return table([{ h: "Group", f: (x) => `<b>${esc(x.name)}</b>` }, ...obCells().map((c, i) => (i === 0 ? { ...c, f: (x) => `${c.f(x)}${x.of_fresh != null ? `<div class="small muted">${fmt.num(x.of_fresh)} fresh</div>` : ""}` } : c))], rows, "No completed rows yet.") + note;
    })()}</div>`;
  const dist = (d.dist && d.dist[dim]) || [];
  const distCard = `<div class="card"><div class="card-head"><h2>Distributions</h2><span class="sub">${seg("obd", OB_DIMS, dim)}</span></div>${table([{ h: OB_DIMS.find((x) => x[0] === dim)[1], f: (x) => `<b>${esc(x.group)}</b>` }, ...obCells()], dist, "No groups yet.", { key: "ob-dist", sort: [1, "desc"] })}<p class="small muted">Rows under ${fmt.num(20)} are marked thin and not to be judged. A stock in several lanes or sources counts in each of them.</p></div>`;
  const cal = d.calibration || {};
  let calBody = `<p class="small">${esc(cal.note || "Not enough completed rows with a stored score yet.")}</p>`;
  if (cal.table && cal.table.length) {
    calBody = `<div id="ob-cal"></div><p class="small">Bars: the share that won (+10% before −5%) in each tenth of the models' predicted chance. Line: the predicted chance. Bars on the line mean the score is honest. ${cal.status === "proposal" ? chip("good", "recalibration proposed") : cal.status === "no_gain" ? chip("neutral", "raw score is fine") : chip("warning", "too few to judge")}
      ${cal.brier_before != null ? `<br>Fitted on the older ${fmt.num(cal.n_train)} rows (${esc(cal.method)}), checked on the newer ${fmt.num(cal.n_test)} (from ${esc(cal.split)}): Brier score ${cal.brier_before.toFixed(4)} → ${cal.brier_after.toFixed(4)}.` : ""}</p>`;
  }
  const dip = d.dip || {};
  const dipBody = dip.n_winners ? `<p class="small"><b>${fmt.pctPlain(dip.share_dip, 0)}</b> of the ${fmt.num(dip.n_winners)} stocks that reached +10% first fell 5% or more. The dip before the rise: 25th ${obQ(dip.dip_q, "q25")} · median <b>${obQ(dip.dip_q, "q50")}</b> · 75th ${obQ(dip.dip_q, "q75")} (days before the +10% day only).</p>${table([{ h: "Stage", f: (x) => `<b>${esc(x.group)}</b>` }, { h: "Winners", n: 1, f: (x) => fmt.num(x.n) }, { h: "Fell ≥ 5% first", n: 1, f: (x) => fmt.pctPlain(x.share_dip, 0) }, { h: "Median dip", n: 1, f: (x) => obQ({ q: x.median_dip }, "q") }], dip.by_stage || [], "")}` : '<p class="small muted">No stock has reached +10% yet.</p>';
  const W = d.widths || {};
  const wrows = [...Object.entries(W.lane || {}).map(([k, v]) => ({ k: `lane ${k}`, ...v })), ...Object.entries(W.stage || {}).map(([k, v]) => ({ k: `stage ${k}`, ...v }))];
  const widthsBody = table([{ h: "Where", f: (x) => `<b>${esc(x.k)}</b>` }, { h: "Paths", n: 1, f: (x) => `${fmt.num(x.n)}${x.thin ? ' <span class="chip warning"><i></i>thin</span>' : ""}`, s: (x) => x.n },
    { h: "Best gain (25th · median · 75th)", n: 1, f: (x) => `${obQ(x.best_gain, "q25")} · <b>${obQ(x.best_gain, "q50")}</b> · ${obQ(x.best_gain, "q75")}` },
    { h: "Worst drop (25th · median · 75th)", n: 1, f: (x) => `${obQ(x.worst_drop, "q25")} · <b>${obQ(x.worst_drop, "q50")}</b> · ${obQ(x.worst_drop, "q75")}` },
    { h: "Suggested target", n: 1, f: (x) => (x.thin || x.target == null ? "—" : `<b>${fmt.pct(x.target, 1)}</b>`) },
    { h: "Suggested stop", n: 1, f: (x) => (x.thin || x.stop == null ? "—" : `<b>−${fmt.pctPlain(x.stop, 1)}</b>`) }], wrows, "No paths yet.", { key: "ob-widths", sort: [1, "desc"] });
  const st = d.stages || {};
  const stageBody = `<p class="small">Win rate by the stock's 5-day return before entry (cohort ${st.base_win_rate == null ? "—" : fmt.pctPlain(st.base_win_rate, 0)}). Today's Late line is ${st.current_late_ret5 == null ? "—" : fmt.pct(st.current_late_ret5, 0)}; ${st.suggested_late_ret5 == null ? "no bin is clearly worse than the rest." : `the win rate stays clearly below the cohort's from <b>${fmt.pct(st.suggested_late_ret5, 0)}</b> up (a proposal on the Verdicts page).`}</p>${table([{ h: "5-day return", f: (x) => `<b>${esc(x.group)}</b>` }, ...obCells().slice(0, 2), ...obCells().slice(2, 5)], st.bins || [], "")}`;
  const foldPlan = (meta) => {
    const pl = meta.plan;
    if (!pl || !pl.days) return "";
    const fl = (meta.folds && meta.folds.length ? meta.folds : pl.folds) || [];
    const head = `<p class="small muted">Folds: ${fmt.num(pl.rows)} completed pool rows on ${fmt.num(pl.days)} entry days (${esc(pl.first_day)} to ${esc(pl.last_day)}); expanding window cut by rows, ${fmt.num(pl.purge_sessions)}-session purge gap, at least ${fmt.num(pl.min_train_rows)} training and ${fmt.num(pl.min_test_rows)} test rows per fold, at most ${fmt.num(pl.max_folds)} folds.${pl.reason ? ` <b>No fold fits:</b> ${esc(pl.reason)}` : ""}</p>`;
    if (!fl.length) return head;
    return head + table([{ h: "Fold", f: (x) => `<b>${fmt.num(x.fold)}</b>${x.skipped ? ` <span class="chip warning"><i></i>${esc(x.why || "skipped")}</span>` : ""}` }, { h: "Held-out days", f: (x) => `${esc(x.test_from)} → ${esc(x.test_to)}` },
      { h: "Train rows", n: 1, f: (x) => fmt.num(x.n_train) }, { h: "Purged rows", n: 1, f: (x) => fmt.num(x.n_purged ?? 0) }, { h: "Test rows", n: 1, f: (x) => fmt.num(x.n_test) }], fl, "");
  };
  const meta = d.meta || {};
  const mc = meta.compare || {};
  const retMeta = meta.objective === "returns";
  const nj = (extra) => `${chip("warning", "not judged")} ${esc(extra || "")}`;
  let metaBody = `<p class="small">${nj(meta.note || "Not enough completed pool rows yet.")}</p>${foldPlan(meta)}`;
  if (retMeta && mc.model) {
    const pcx = (v) => (v == null ? "—" : fmt.pct(v, 2));
    const rows = [["The meta model's top " + mc.k, mc.model], ["Any pool candidate (random)", mc.random], ["Most volatile first", mc.volatility], ["Current ranking (ensemble)", mc.current]].filter((x) => x[1]).map(([n, v]) => ({ n, ...v }));
    metaBody = `<p class="small">${meta.status === "passed" ? chip("good", "beat both baselines") : meta.status === "failed" ? chip("neutral", "did not beat both") : nj(meta.why)}</p>${table([{ h: "Top " + mc.k + " picked by", f: (x) => `<b>${esc(x.n)}</b>` }, { h: "Days", n: 1, f: (x) => fmt.num(x.weeks) }, { h: "Mean 2-week return", n: 1, f: (x) => pcx(x.mean) }, { h: "Median", n: 1, f: (x) => pcx(x.median) }, { h: "Worst 10% of days", n: 1, f: (x) => pcx(x.worst10_mean) }], rows, "")}
      <p class="small">Rank correlation ${mc.ic && mc.ic.mean != null ? mc.ic.mean.toFixed(3) : "—"} (positive on ${mc.ic && mc.ic.share_pos != null ? fmt.pctPlain(mc.ic.share_pos, 0) : "—"} of ${fmt.num((mc.ic && mc.ic.days) || 0)} days) · 10–90 range held ${mc.coverage && mc.coverage.coverage != null ? fmt.pctPlain(mc.coverage.coverage, 0) : "—"} of outcomes${mc.liquid_baseline ? ` · random liquid stocks on the same days: mean ${pcx(mc.liquid_baseline.mean)}, median ${pcx(mc.liquid_baseline.median)}` : ""}.</p>
      ${foldPlan(meta)}
      <p class="small muted">${fmt.num(mc.days)} held-out entry days, walk-forward with a ${meta.purge_sessions}-session gap, predicting ${esc(meta.target || "ret10_x")}. Trained on pool candidates only. It reorders nothing by itself: Recommended changes only if you approve it on the server (<span class="mono">jineeei observe --approve meta</span>, or <span class="mono">approved = true</span> in config/observe.toml) and the verdict passes in several weekly runs.</p>`;
  } else if (mc.days) {
    metaBody = `<p class="small">${meta.status === "passed" ? chip("good", "beat both") : meta.status === "failed" ? chip("neutral", "did not beat both") : nj(meta.why)}</p>${table([{ h: "Top " + mc.top_k + " picked by", f: (x) => `<b>${esc(x.n)}</b>` }, { h: "Won", n: 1, f: (x) => fmt.pctPlain(x.w, 1) }, { h: "Day 10", n: 1, f: (x) => (x.r == null ? "—" : fmt.pct(x.r, 1)) }],
      [{ n: "The meta model", w: mc.win_meta, r: mc.ret_meta }, { n: "Current ranking (ensemble)", w: mc.win_current, r: mc.ret_current }, { n: "Most volatile first", w: mc.win_vol, r: mc.ret_vol }, { n: "Any pool candidate", w: mc.win_all, r: null }], "")}
      <p class="small muted">${fmt.num(mc.days)} held-out entry days, walk-forward with a ${meta.purge_sessions}-session gap. Trained on pool candidates only. It reorders nothing by itself: Recommended changes only if you approve it on the server (<span class="mono">jineeei observe --approve meta</span>, or <span class="mono">approved = true</span> in config/observe.toml) and the verdict passes in several weekly runs.</p>`;
  }
  const ch = d.champion || {}, gt = ch.gate || {}, h2 = ch.head2head || {};
  const retCh = (ch.kind || gt.kind) === "returns";
  const rowH = (name, v) => (v ? { name, win: v.win, ret: v.ret_d10, drop: v.worst_drop, r10: v.ret10, r10m: v.ret10_median } : null);
  const newName = retCh ? "New order (2-week return model)" : "New order (meta model)";
  const h2rows = [rowH(newName, h2.new), rowH("Old order (ensemble ranking)", h2.old), rowH("Random liquid stocks, same days", h2.baseline)].filter(Boolean);
  const share = (k) => (h2.new_better_share && h2.new_better_share[k] != null ? `${fmt.pctPlain(h2.new_better_share[k], 0)} of draws favour the new order` : "");
  const inCharge = retCh ? "2-week return model in charge" : "meta model in charge";
  const h2cols = retCh
    ? [{ h: "First " + (h2.top_k || 5) + " stocks of", f: (x) => `<b>${esc(x.name)}</b>` }, { h: "Mean 2-week return", n: 1, f: (x) => (x.r10 == null ? "—" : fmt.pct(x.r10, 2)) }, { h: "Median", n: 1, f: (x) => (x.r10m == null ? "—" : fmt.pct(x.r10m, 2)) }, { h: "Worst drop", n: 1, f: (x) => (x.drop == null ? "—" : fmt.pct(x.drop, 1)) }]
    : [{ h: "First " + (h2.top_k || 5) + " stocks of", f: (x) => `<b>${esc(x.name)}</b>` }, { h: "Won", n: 1, f: (x) => (x.win == null ? "—" : fmt.pctPlain(x.win, 1)) }, { h: "Day 10", n: 1, f: (x) => (x.ret == null ? "—" : fmt.pct(x.ret, 1)) }, { h: "Worst drop", n: 1, f: (x) => (x.drop == null ? "—" : fmt.pct(x.drop, 1)) }];
  const metricKey = retCh ? "ret10" : "ret_d10";
  const approveKey = retCh ? "returns" : "meta";
  const champBody = `<p class="small">${gt.open ? chip("good", inCharge) : chip("neutral", "old ranking in charge")} ${esc(gt.why || "")}</p>
    <p class="small muted">The last ${gt.needed || 3} weekly verdicts: ${(gt.weeks || []).length ? (gt.weeks || []).map((w) => `${esc(w.week)} <b>${esc(w.status === "not_judged" ? "not judged" : w.status)}</b>`).join(" · ") : "none yet"}. ${ch.nights ? `${fmt.num(ch.nights.stored)} nights stored with both orders (${fmt.num(ch.nights.live)} live, ${fmt.num(ch.nights.complete)} with outcomes).` : ""}${retCh ? ' Approve it with <span class="mono">jineeei observe --approve returns</span> once it has passed.' : ""}</p>
    ${h2.days ? `<p class="small">${h2.status === "revert_proposed" ? chip("critical", "revert proposed") : h2.status === "ahead" ? chip("good", "new order ahead") : h2.status === "level" ? chip("neutral", "no clear difference") : chip("warning", "too few live days")} ${esc(h2.why || "")}</p>
    ${table(h2cols, h2rows, "")}
    <p class="small muted">${fmt.num(h2.days)} live entry days${h2.since ? ` from ${esc(h2.since)}` : ""}, each stock counted once while its window is open. New minus old: ${retCh ? `2-week return ${h2.diff ? fmt.pct(h2.diff.ret10, 2) : "—"} (${share("ret10")})` : `win rate ${h2.diff ? fmt.pct(h2.diff.win, 1) : "—"} (${share("win")}), day 10 ${h2.diff ? fmt.pct(h2.diff.ret_d10, 1) : "—"} (${share("ret_d10")})`}, worst drop ${h2.diff ? fmt.pct(h2.diff.worst_drop, 1) : "—"} (${share("worst_drop")}). Judged on ${esc(h2.metric || metricKey)}. Nothing is reverted automatically: a revert is a proposal on the Verdicts page and a Telegram message, and you take it with <span class="mono">jineeei observe --revoke ${approveKey}</span> (or <span class="mono">approved = false</span> in config/observe.toml).</p>`
    : `<p class="small muted">${esc(h2.why || "No live entry days yet.")} The head-to-head counts only nights the new order was really in force, from the approval date on; nights with the new order as a shadow are stored but not counted.</p>`}`;
  const mdec = ((meta.compare || {}).deciles || {}).rows || [];
  const decCard = retMeta && mdec.length ? `<div class="card"><div class="card-head"><h2>Calibration by decile · predicted 2-week return against what happened</h2><span class="sub">held-out days · ${esc(meta.target || "ret10_x")}</span></div><div id="ob-dec"></div>
    <p class="small muted">Bars: the average realised return in each tenth of the model's predicted median. Line: the average prediction. Bars on the line mean the forecast is honest; a flat bar series means it cannot tell good from bad.${(meta.compare.deciles.slope != null) ? ` Slope ${meta.compare.deciles.slope.toFixed(2)} (1.0 = calibrated)${meta.compare.deciles.monotone ? ", rising from the lowest decile to the highest" : ", not steadily rising"}.` : ""}</p></div>` : "";
  out.innerHTML = [summary, distCard,
    `<div class="card"><div class="card-head"><h2>Calibration · predicted chance of +10% before −5% against what happened</h2></div>${calBody}</div>`,
    `<div class="card"><div class="card-head"><h2>Dip before the rise</h2></div>${dipBody}</div>`,
    `<div class="card"><div class="card-head"><h2>Suggested target and stop widths</h2><span class="sub">target = median best gain · stop = the dip 3 of 4 winners stayed above · suggestions only</span></div>${widthsBody}</div>`,
    `<div class="card"><div class="card-head"><h2>Stage thresholds</h2></div>${stageBody}</div>`,
    `<div class="card"><div class="card-head"><h2>${retMeta ? "2-week return model · held-out judgement" : "Meta-labeling model"}</h2></div>${metaBody}</div>`,
    decCard,
    `<div class="card"><div class="card-head"><h2>Champion / challenger · live head-to-head</h2></div>${champBody}</div>`].filter(Boolean).join('<div class="section-gap"></div>');
  onSeg(out, "obd", (v) => { store.set("r-obd", v); pageObserve(root); });
  if (mdec.length && $("#ob-dec", out)) barChart($("#ob-dec", out), { labels: mdec.map((x) => String(x.decile)), values: mdec.map((x) => x.realized), line: mdec.map((x) => x.predicted), lineName: "Predicted", barName: "Realised", time: false, yFmt: (v) => fmt.pct(v, 1), tipFmt: (v) => fmt.pct(v, 2), height: 200 });
  if (cal.table && cal.table.length) barChart($("#ob-cal", out), { labels: cal.table.map((x) => fmt.pctPlain(x.predicted, 0)), values: cal.table.map((x) => x.observed), line: cal.table.map((x) => x.predicted), lineName: "Predicted chance", barName: "Won", time: false, yFmt: (v) => fmt.pctPlain(v, 0), tipFmt: (v) => fmt.pctPlain(v, 1), height: 200 });
}

async function pageExits(root) {
  const m = store.get("r-exm", "IN"), setName = store.get("r-exs", "pooled");
  root.innerHTML = `<div class="card"><div class="card-head"><h2>Exit study · same entries, different exits</h2><span class="sub">${seg("exm", [["IN", "India"], ["US", "US"]], m)}</span></div>
    <details class="help"><summary>What this is and how to read it</summary><p class="explain">Every stock a ranking picked is bought at the next open and then followed by each exit policy: the old fixed +10% / −5% / 20-session rule (P0), the v0 exit engine, and the v0 engine with one number changed at a time. Only the exit differs. Costs are the broker's, per sell, on a small position, so partial exits pay their real charges.
    <b>Fit / check:</b> the first 60% of the dates choose, the last 40% are the honest number. <b>Luck band:</b> what exits on random days give on the same entries; a policy only counts if it clears the band. <b>No verdict below 30 trades.</b>
    <b>Capture</b> is what was kept of the best close reached during the trade; <b>give-back</b> is the best close minus the exit. The proposal is only a suggestion for you to approve: nothing here changes the live exit rules. Run it on the server with <span class="mono">jineeei exit-study</span>.</p></details></div>
    <div class="section-gap"></div><div id="ex-out"><div class="loading">Loading…</div></div>`;
  onSeg(root, "exm", (v) => { store.set("r-exm", v); pageResearch(); });
  const out = $("#ex-out", root);
  let d;
  try { d = await api(`/api/research/exits/${m}`); } catch (e) { showError(out, e, { title: "No Exit study yet", retry: () => pageExits(root) }); return; }
  if (!d.ok) { out.innerHTML = `<div class="card"><div class="muted">${esc(d.reason || "The study found nothing.")}</div></div>`; return; }
  const sn = d.sets[setName] && d.sets[setName].n_entries ? setName : "pooled";
  const S = d.sets[sn], labels = Object.fromEntries(d.policies.map((x) => [x.key, x.label]));
  const pc = (v) => (v == null ? "—" : delta(v, 2));
  const band = S.bands && S.bands.check;
  const opts = Object.entries(d.sets).filter(([, v]) => v.n_entries).map(([k, v]) => [k, `${v.label.split(" (")[0]} · ${v.n_entries}`]);
  const rows = Object.entries(S.policies).map(([k, p]) => ({ k, ...p }));
  const tbl = table([
    { h: "Policy", f: (x) => `<div style="min-width:230px"><b>${esc(labels[x.k])}</b>${x.k === S.best_on_fit ? ' <span class="chip good">best on fit</span>' : ""}</div>` },
    { h: "Fit, per month", n: 1, f: (x) => pc(x.fit.monthly), s: (x) => x.fit.monthly },
    { h: "Check: average trade", n: 1, f: (x) => pc(x.check.avg), s: (x) => x.check.avg },
    { h: "Median", n: 1, f: (x) => pc(x.check.median) },
    { h: "Won", n: 1, f: (x) => (x.check.hit == null ? "—" : fmt.pctPlain(x.check.hit, 0)) },
    { h: "Worst 5%", n: 1, f: (x) => pc(x.check.worst5) },
    { h: "Days held", n: 1, f: (x) => (x.check.days == null ? "—" : x.check.days.toFixed(1)) },
    { h: "Check, per month", n: 1, f: (x) => pc(x.check.monthly), s: (x) => x.check.monthly },
    { h: "Capture", n: 1, f: (x) => (x.check.capture == null ? "—" : fmt.pctPlain(x.check.capture, 0)) },
    { h: "Give-back", n: 1, f: (x) => pc(x.check.giveback) },
    { h: "Trades", n: 1, f: (x) => fmt.num(x.check.n || 0) },
    { h: "Against luck", f: (x) => { const [kind, txt] = EX_VERDICT[x.verdict] || ["neutral", x.verdict]; return chip(kind, txt); } },
  ], rows, "No trades.");
  const hrows = Object.entries(S.hold || {}).map(([k, h]) => ({ k, ...h }));
  const holdCard = hrows.length ? `<div class="section-gap"></div><div class="card"><div class="card-head"><h2>P_hold · no stop, sell on a small gain</h2><span class="sub">check period · P0 and v0 on the same entries</span></div>
    <p class="small muted">The thesis style: never sold at a loss by a price rule, so the cost shows up as time under water, not as stopped-out losses. Judged against P0 and v0 on the same entries (the luck band is for exits within 40 sessions and does not apply). Which exit mode a holding uses stays your choice.</p>
    ${table([
      { h: "Variant", f: (x) => `<b>${esc(x.label)}</b>` },
      { h: "Trades", n: 1, f: (x) => fmt.num(x.check.hold.n || 0) },
      { h: "Average trade", n: 1, f: (x) => pc(x.check.hold.avg) },
      { h: "Won", n: 1, f: (x) => (x.check.hold.hit == null ? "—" : fmt.pctPlain(x.check.hold.hit, 0)) },
      { h: "Per month", n: 1, f: (x) => pc(x.check.hold.monthly), s: (x) => x.check.hold.monthly },
      { h: "P0 per month", n: 1, f: (x) => pc(x.check.p0.monthly) },
      { h: "v0 per month", n: 1, f: (x) => pc(x.check.v0.monthly) },
      { h: "Hold 10 sessions per month", n: 1, f: (x) => pc((x.check.h10 || {}).monthly) },
      { h: "Worst 5%", n: 1, f: (x) => pc(x.check.hold.worst5) },
      { h: "Under water, average / worst", n: 1, f: (x) => (x.check.hold.under_avg == null ? "—" : `${x.check.hold.under_avg.toFixed(0)} / ${x.check.hold.under_worst} sessions`) },
      { h: "Still under at the cap", n: 1, f: (x) => (x.check.hold.still_under == null ? "—" : fmt.pctPlain(x.check.hold.still_under, 0)) },
    ], hrows, "No P_hold trades.")}</div>` : "";
  const pk = store.get("r-exp", "v0"), pol = S.policies[pk] || S.policies.v0;
  const br = Object.entries(pol.by_rule).map(([k, v]) => ({ k, ...v })), by = Object.entries(pol.by_year).map(([k, v]) => ({ k, ...v }));
  const pr = d.proposal || {};
  const propose = pr.policy ? `<div class="card"><div class="card-head"><h2>Proposed exits.toml [${esc(d.market || m)}] v${d.exit_version + 1}</h2><span class="sub">for you to approve · never applied automatically</span></div>
      <p class="small">${esc(pr.reason || "")}</p>
      ${pr.toml ? `<details><summary>Show the file</summary><pre class="mono small" style="overflow:auto;max-height:420px">${esc(pr.toml)}</pre></details><p class="small muted">To adopt it: replace <span class="mono">config/exits.toml</span> on the server, then pull and restart. Only the [${esc(d.market || m)}] table and its version change; the other market keeps its own. Each stored advice keeps the version it was made with.</p>` : ""}</div>`
    : `<div class="card"><div class="card-head"><h2>Proposal</h2></div><p class="small">${esc(pr.reason || "No proposal.")}</p></div>`;
  out.innerHTML = `<div class="card"><div class="card-head"><h2>${esc(S.label)}</h2><span class="sub">${seg("exs", opts, sn)}</span></div>
    <p class="small muted">${fmt.num(S.n_entries)} entries ${d.window[0]} to ${d.window[1]} · fit ${fmt.num(S.fit_n)} / check ${fmt.num(S.check_n)}${S.check_window ? ` (${esc(S.check_window[0])} to ${esc(S.check_window[1])})` : ""} · position ${fmt.price(d.capital, m)} · ${esc(d.cost_model)} · exit rules v${d.exit_version}${d.exit_policy === "p0" ? " (fixed rule P0)" : ""}
    ${band ? ` · exits on random days averaged ${pc(band[1])} per trade (luck band ${pc(band[0])} to ${pc(band[2])})` : ""}</p>
    ${tbl}</div>
    ${d.small_position ? `<div class="section-gap"></div><div class="card"><div class="card-head"><h2>Small positions at the first target</h2><span class="sub">keep all and trail, or sell all · same entries</span></div><p class="small">${esc(d.small_position.text)}</p></div>` : ""}
    ${holdCard}
    <div class="section-gap"></div>${propose}<div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Inside one policy</h2><span class="sub"><select id="ex-pol">${d.policies.map((x) => `<option value="${esc(x.key)}"${x.key === pk ? " selected" : ""}>${esc(x.label)}</option>`).join("")}</select></span></div>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr))"><div><h4>By the rule that closed the trade</h4>${table([{ h: "Rule", f: (x) => esc(TR_RULE[x.k] || ({ time_cap: "Held to the cap, then sold", results: "Results soon", horizon: "Horizon reached", target: "Target hit", none: "—" })[x.k] || x.k) }, { h: "Trades", n: 1, f: (x) => fmt.num(x.n) }, { h: "Average", n: 1, f: (x) => pc(x.avg) }], br, "—")}</div>
      <div><h4>By year of entry</h4>${table([{ h: "Year", f: (x) => esc(x.k) }, { h: "Trades", n: 1, f: (x) => fmt.num(x.n) }, { h: "Average", n: 1, f: (x) => pc(x.avg) }], by, "—")}</div></div></div>
    <div class="section-gap"></div><div class="small muted">Computed ${esc((d.computed || d.stored_at || "").replace("T", " "))} · ${fmt.num(d.entries_followed)} entries followed, ${fmt.num(d.entries_dropped)} left out. ${d.notes.map(esc).join(" ")}</div>`;
  onSeg(out, "exs", (v) => { store.set("r-exs", v); pageExits(root); });
  const sel = $("#ex-pol", out);
  if (sel) sel.addEventListener("change", () => { store.set("r-exp", sel.value); pageExits(root); });
}

async function pageNowcast(root) {
  const p = ncParams();
  const set = (k, v) => { p[k] = v; store.set(NC_KEYS[k], v); };
  root.innerHTML = `
    <div class="card">
      <div class="card-head"><h2>Results nowcast · monthly sales and provisional numbers before the results</h2><span class="sub">India · read from NSE announcement PDFs</span></div>
      <div class="controls">
        <div class="field">History${seg("ncy", [["3", "3y"], ["5", "5y"], ["8", "8y"]], p.years)}</div>
        <div class="field">Quarter growth at least${seg("ncg", [["0.15", "15%"], ["0.25", "25%"], ["0.35", "35%"]], p.growth)}</div>
        <div class="field">Faster than last quarter${seg("nca", [["1", "required"], ["0", "not needed"]], p.accel)}</div>
        <div class="field">Margin not falling${seg("ncm", [["1", "required"], ["0", "not needed"]], p.margin)}</div>
        <button class="btn primary" id="nc-run">Run study</button>
      </div>
      <details class="help"><summary>The rule and how to read this</summary>
        <p class="explain">Some companies publish monthly sales (Shri Shakti Sheet-metal / SSWL on the 1st of each month, car and two-wheeler makers) or provisional quarterly deposits and advances (banks) weeks before the results. The nowcast reads those numbers, compares them with the same months last year, and estimates the quarter's growth.
        <b>Strong nowcast:</b> growth ≥ the chosen % over the months known, faster than last reported quarter's revenue growth, net margin not falling, profit positive last quarter, stock liquid. <b>Entry:</b> the close that first prices the update (filed before 15:15 on a session day: that day, else the next session). <b>Exits:</b> the close before the results, the results-day close, or 10 / 20 sessions after; no target or stop.
        <b>Luck band:</b> random liquid stocks bought on the same days, 300 times. <b>Fit / check:</b> the first 60% of updates choose, the last 40% count; below 30 events no verdict. Costs deducted on trades.
        <b>Accuracy:</b> the nowcast of each finished quarter against the reported revenue; a company is <i>trusted</i> only if its median error is within 5%.
        A parser can misread a PDF. Numbers it is unsure of (below 70% confidence) wait in the review queue and are not used until confirmed.</p></details>
    </div>
    <div class="section-gap"></div><div id="nc-out"></div>`;
  [["ncy", "years"], ["ncg", "growth"], ["nca", "accel"], ["ncm", "margin"]].forEach(([n, k]) =>
    onSeg(root, n, (v) => { set(k, v); $$(`[data-seg="${n}"] button`, root).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); }));
  $("#nc-run", root).addEventListener("click", () => runNowcast(p, true));
  runNowcast(p);
}

async function runNowcast(p, fresh = false) {
  const box = $("#nc-out"), btn = $("#nc-run");
  if (!box) return;
  const seq = (runNowcast.seq = (runNowcast.seq || 0) + 1);
  btn.disabled = true;
  box.innerHTML = `<div class="card loading">${fresh ? "Queuing the study for the job runner…" : "Loading the last stored run…"}</div>`;
  const qs = new URLSearchParams({ years: p.years, growth: p.growth, need_accel: p.accel === "1", need_margin: p.margin === "1" });
  let d;
  try { d = await readStudy(`/api/research/nowcast/IN?${qs}`, box, { fresh }); }
  catch (e) {
    if (seq !== runNowcast.seq) return;
    showError(box, e, { title: e.code === "no_data" ? "Nothing to study yet" : "The study didn't run", runNow: () => runNowcast(p, true), kind: e.code === "no_data" ? "warning" : "critical" });
    return;
  } finally { if (seq === runNowcast.seq) btn.disabled = false; }
  if (seq !== runNowcast.seq || !document.body.contains(box)) return;
  renderNowcast(box, d, p);
}

function ncCoverage(d) {
  const c = d.coverage || {}, f = c.files || {};
  return `<div class="card"><div class="card-head"><h2>What has been read</h2><span class="sub">business updates from NSE announcements</span></div>
    <div class="grid g4">
      <div class="card tile"><div class="label">Numbers stored</div><div class="value">${fmt.num(c.rows || 0)}</div><div class="meta">${fmt.num(c.companies || 0)} companies · ${c.earliest ? `${fmt.date(c.earliest)} – ${fmt.date(c.latest)}` : "none yet"}</div></div>
      <div class="card tile"><div class="label">PDFs read</div><div class="value">${fmt.num(f.ok || 0)}</div><div class="meta">${fmt.num(f.no_numbers || 0)} without numbers · ${fmt.num(f.failed || 0)} failed</div></div>
      <div class="card tile"><div class="label">Waiting to be read</div><div class="value">${fmt.num(c.waiting_to_read || 0)}</div><div class="meta"><span class="mono">jineeei business-updates</span> reads a batch</div></div>
      <div class="card tile"><div class="label">Needs your check</div><div class="value">${fmt.num(c.review_queue || 0)}</div><div class="meta">low-confidence numbers, not used yet</div></div>
    </div></div>`;
}

function ncCurrent(d) {
  const cur = d.current || [];
  return `<div class="card"><div class="card-head"><h2>Strong nowcast now</h2><span class="sub">business updates in the last ${d.pool_days || 14} days · results not out yet</span></div>
    ${table([
      { h: "Stock", s: (r) => r.symbol, f: (r) => `${stockLink("IN", r.symbol)}${r.in_pool ? ` ${chip("good", "in pool")}` : ""}` },
      { h: "Quarter to", s: (r) => r.quarter_end, f: (r) => fmt.date(r.quarter_end) },
      { h: "Months known", n: 1, s: (r) => r.k, f: (r) => `${r.k} of 3` },
      { h: "Nowcast growth", n: 1, s: (r) => r.growth, f: (r) => delta(r.growth, 0) },
      { h: "Last quarter's", n: 1, s: (r) => r.prev_rev_yoy, f: (r) => delta(r.prev_rev_yoy, 0) },
      { h: "Months", f: (r) => (r.months || []).map((x) => `<span class="small nowrap">${esc(x.month)} ${x.value == null ? "—" : fmt.num(Math.round(x.value))}${x.yoy == null ? "" : ` (${fmt.pct(x.yoy, 0)})`}</span>`).join("<br>") },
      { h: "Reaction so far", n: 1, s: (r) => r.react_u, f: (r) => r.react_u == null ? '<span class="small muted">not yet</span>' : delta(r.react_u, 1) },
      { h: "Run-up before", n: 1, s: (r) => r.prerun20, f: (r) => delta(r.prerun20, 1) },
      { h: "Results", s: (r) => r.next_results || "", f: (r) => r.next_results ? fmt.date(r.next_results) : '<span class="small muted">date unknown</span>' },
      { h: "Close", n: 1, s: (r) => r.close, f: (r) => fmt.price(r.close, "IN") },
      { h: "Checks", f: (r) => [r.margin_ok ? "" : chip("warning", "margin falling"), r.flag_dilution ? chip("critical", "pending dilution") : "", r.flag_falls ? chip("warning", "falls on results") : ""].join(" ") || '<span class="small muted">none</span>' },
    ], cur, "No stock passes the rule with a recent business update and results still to come.", { key: "nc-cur", sort: [3, "desc"] })}
    <div class="controls"><button class="btn" id="nc-pool" ${cur.length ? "" : "disabled"}>＋ Put these in Recommended stocks</button>
      <span class="small muted">Added only when you press this, never overnight, until the study below shows the rule beats luck. Each stays in the pool two weeks.</span></div></div>`;
}

function ncReview(rows) {
  if (!rows || !rows.length) return "";
  return `<div class="card"><div class="card-head"><h2>Review queue</h2><span class="sub">numbers the reader is unsure of · open the PDF, then confirm, correct or reject</span></div>
    <div class="tbl-wrap"><table><thead><tr><th>Stock</th><th>Period</th><th>Metric</th><th class="n">Value</th><th class="n">y/y %</th><th class="n">Confidence</th><th>Text it was read from</th><th></th></tr></thead><tbody>
    ${rows.map((r, i) => `<tr data-i="${i}"><td>${stockLink("IN", r.symbol)}</td><td>${fmt.date(r.period_end)} <span class="small muted">${esc(r.kind)}</span></td>
      <td>${esc(r.metric)}${r.segment ? ` <span class="small muted">${esc(r.segment)}</span>` : ""}</td>
      <td class="n"><input class="nc-v" type="number" step="any" value="${r.value ?? ""}" style="width:7rem"> <span class="small muted">${esc(r.unit || "")}</span></td>
      <td class="n"><input class="nc-g" type="number" step="any" value="${r.yoy_pct ?? ""}" style="width:5rem"></td>
      <td class="n">${fmt.pctPlain(r.confidence)}</td>
      <td class="small">${esc((r.quote || "").slice(0, 160))} ${r.source_url ? `<a href="${esc(r.source_url)}" target="_blank" rel="noopener">PDF</a>` : ""}</td>
      <td class="nowrap"><button class="btn nc-ok">Confirm</button> <button class="btn nc-no">Reject</button></td></tr>`).join("")}</tbody></table></div></div>`;
}

function renderNowcast(box, d, p) {
  const cov = ncCoverage(d), cur = ncCurrent(d), acc = d.accuracy || {};
  const accCard = acc.companies && acc.companies.length ? `<div class="card"><div class="card-head"><h2>How accurate is the nowcast?</h2><span class="sub">finished quarters · nowcast against reported revenue · trust gate ${fmt.pctPlain(acc.gate)}</span></div>
    <p class="small">${fmt.num(acc.quarters)} quarters · overall median revenue error ${acc.overall?.level_err == null ? "—" : fmt.pctPlain(acc.overall.level_err)} · growth error ${acc.overall?.growth_err == null ? "—" : `${(acc.overall.growth_err * 100).toFixed(1)} points`}</p>
    ${table([
      { h: "Stock", s: (r) => r.symbol, f: (r) => stockLink("IN", r.symbol) },
      { h: "Metric", f: (r) => esc(NC_METRIC[r.metric] || r.metric) },
      { h: "Quarters", n: 1, s: (r) => r.quarters, f: (r) => fmt.num(r.quarters) },
      { h: "Revenue error (median)", n: 1, s: (r) => r.level_err, f: (r) => r.level_err == null ? "—" : fmt.pctPlain(r.level_err) },
      { h: "Growth error (points)", n: 1, s: (r) => r.growth_err, f: (r) => r.growth_err == null ? "—" : (r.growth_err * 100).toFixed(1) },
      { h: "Trusted", f: (r) => r.trusted ? chip("good", "yes") : chip("neutral", "no") },
    ], acc.companies, "", { key: "nc-acc" })}</div>` : "";
  const fil = (d.filers || []).length ? `<div class="card"><div class="card-head"><h2>Who files what</h2><span class="sub">companies with stored updates</span></div>
    ${table([
      { h: "Stock", s: (r) => r.symbol, f: (r) => stockLink("IN", r.symbol) },
      { h: "Kind", f: (r) => esc(r.kind) },
      { h: "Periods", n: 1, s: (r) => r.periods, f: (r) => fmt.num(r.periods) },
      { h: "Regular", n: 1, s: (r) => r.regular, f: (r) => r.regular == null ? "—" : fmt.pctPlain(r.regular) },
      { h: "From", s: (r) => r.first, f: (r) => fmt.date(r.first) },
      { h: "To", s: (r) => r.last, f: (r) => fmt.date(r.last) },
      { h: "Numbers", f: (r) => esc((r.metrics || []).join(", ")) },
    ], d.filers, "", { key: "nc-fil" })}</div>` : "";
  if (!d.ok) {
    box.innerHTML = `<div class="banner warning"><div class="ico">!</div><div><b>Not enough to test the rule yet</b>${esc(d.reason || "")}</div></div><div class="section-gap"></div>${cov}<div class="section-gap"></div>${cur}${accCard ? `<div class="section-gap"></div>${accCard}` : ""}<div class="section-gap"></div><div id="nc-review"></div>`;
    wireNowcast(box, p);
    return;
  }
  const s = d.sets.strong, sc = (s.windows.r1 || {}).check || {}, gp = (d.gap || {}).strong?.check, gw = (d.gap || {}).weak?.check;
  const ok = sc.verdict === "above";
  const banner = `<div class="banner ${ok ? "good" : sc.verdict === "too_few" || !sc.verdict ? "warning" : "info"}"><div class="ico">${ok ? "✓" : "i"}</div><div>
    <b>${ok ? "A strong nowcast beat luck on the check period — confirm before trusting it" : sc.verdict === "too_few" || !sc.verdict ? `Too few strong-nowcast trades on the check period for a verdict (${fmt.num(sc.n || 0)} of ${d.min_events} needed)` : sc.verdict === "below" ? "A strong nowcast did worse than random stocks on the check period" : "No edge yet: a strong nowcast did no better than random stocks on the check period"}</b>
    ${fmt.num(s.events)} of ${fmt.num(d.events)} complete quarters (${fmt.num(d.companies)} companies) passed the rule. Buying at the update and selling before the results averaged <strong>${fmt.pct(sc.avg, 2)}</strong> on the check period (${fmt.num(sc.n || 0)} trades) vs a luck band of ${rsBand(sc.band)}.
    ${gp ? `<br>On results day the strong ones moved ${fmt.pct(gp.avg, 2)} (${fmt.num(gp.n)}) ${gw && gw.avg != null ? `vs ${fmt.pct(gw.avg, 2)} for weak nowcasts` : ""}.` : ""}
  </div></div>`;
  const setRows = Object.entries(d.sets).filter(([, x]) => x.windows && x.windows.r1).map(([k, x]) => ({ k, events: x.events, ...x.windows.r1 }));
  const winRows = (k) => Object.entries(d.sets[k].windows || {}).filter(([, v]) => v).map(([w, v]) => ({ k: w, ...v }));
  const winCard = (k) => `<div class="card"><div class="card-head"><h2>${esc(NC_SET[k])} · when the money is made</h2><span class="sub">${fmt.num(d.sets[k].events)} events · after costs on trades</span></div>
    ${table(rsCols({ h: "Window", f: (r) => `<b>${esc(NC_WIN[r.k] || r.k)}</b>` }), winRows(k), "Too few events.", { key: `nc-win-${k}` })}</div>`;
  const gapRows = Object.entries(d.gap || {}).map(([k, x]) => ({ k, ...x }));
  const cond = (d.conditions || []).filter((c) => !c.missing);
  const lastRow = (c, half, col) => c.rows[c.rows.length - 1][half][col], firstRow = (c, half, col) => c.rows[0][half][col];
  box.innerHTML = `${banner}<div class="section-gap"></div>${cur}<div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Strong nowcast vs the rest vs luck</h2><span class="sub">buy at the update, sell before the results · costs ${fmt.pct(d.params.cost, 2)} · ${fmt.date(d.window[0])} – ${fmt.date(d.window[1])}</span></div>
      ${table(rsCols({ h: "Events", f: (r) => `<b>${esc(NC_SET[r.k])}</b>` }), setRows, "Too few events.", { key: "nc-sets" })}
      <p class="explain">The question that matters: is <b>Strong nowcast</b> above both the baseline and the luck band on the check period (from ${fmt.date(d.split)}; ${fmt.num(d.fit_events)} fit · ${fmt.num(d.check_events)} check events)?</p></div>
    <div class="section-gap"></div>${winCard("strong")}
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Can the nowcast guess the results-day gap?</h2><span class="sub">close before results → results-day close · no cost</span></div>
      ${table([
        { h: "Nowcast", f: (r) => `<b>${esc(NC_SET[r.k])}</b>` },
        { h: "Events", n: 1, s: (r) => r.all.n, f: (r) => fmt.num(r.all.n) },
        { h: "Average gap", n: 1, s: (r) => r.all.avg, cls: (r) => tint(r.all.avg, 0.03), f: (r) => delta(r.all.avg, 2) },
        { h: "Positive", n: 1, s: (r) => r.all.positive, f: (r) => r.all.positive == null ? "—" : fmt.pctPlain(r.all.positive) },
        { h: "Check avg", n: 1, s: (r) => r.check.avg, f: (r) => delta(r.check.avg, 2) },
        { h: "Luck band (check)", n: 1, f: (r) => rsBand(r.check.band) },
        { h: "Verdict", f: (r) => mvChip(r.check.verdict) },
      ], gapRows, "Too few events.", { key: "nc-gap" })}
      <p class="explain">If the strong group gaps up more on results day than the weak group, the market had not priced the monthly numbers, which is the whole idea. If the update-day reaction already moved the price, the gap is smaller.</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>What separates them</h2><span class="sub">bottom vs top fifth; edges set on fit, applied to check</span></div>
      ${table([
        { h: "Condition", s: (c) => c.label, f: (c) => esc(c.label) },
        { h: "Before results · check bottom → top", n: 1, f: (c) => `${delta(firstRow(c, "check", "r1"), 1)} → ${delta(lastRow(c, "check", "r1"), 1)}` },
        { h: "Results-day gap · check bottom → top", n: 1, f: (c) => `${delta(firstRow(c, "check", "react_r"), 1)} → ${delta(lastRow(c, "check", "react_r"), 1)}` },
        { h: "Same direction both halves?", f: (c) => c.same_sign == null ? "—" : c.same_sign ? chip("good", "yes") : chip("neutral", "no") },
      ], cond, "No condition has enough data yet.", { key: "nc-cond" })}</div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>By months known</h2><span class="sub">strong nowcast, buy at the update, sell before results</span></div>
        ${table([{ h: "Months known", f: (r) => `${r.k} of 3` }, { h: "Events", n: 1, f: (r) => fmt.num(r.events) }, { h: "Average", n: 1, cls: (r) => tint(r.r1.avg, 0.03), f: (r) => r.r1.n ? delta(r.r1.avg, 2) : "—" }, { h: "Win rate", n: 1, f: (r) => r.r1.n ? fmt.pctPlain(r.r1.win) : "—" }], d.by_k || [], "")}</div>
      <div class="card"><div class="card-head"><h2>By year</h2><span class="sub">strong nowcast</span></div>
        ${table([{ h: "Year", f: (r) => esc(r.group) }, { h: "Events", n: 1, f: (r) => fmt.num(r.events) }, { h: "Before results", n: 1, f: (r) => r.r1.n ? delta(r.r1.avg, 2) : "—" }, { h: "Results-day gap", n: 1, f: (r) => r.react_r.n ? delta(r.react_r.avg, 2) : "—" }], (d.groups || {}).year || [], "")}</div>
    </div>
    <div class="section-gap"></div>${accCard}${accCard ? '<div class="section-gap"></div>' : ""}${cov}<div class="section-gap"></div>${fil}${fil ? '<div class="section-gap"></div>' : ""}
    <div class="card"><div class="card-head"><h2>Latest complete quarters</h2><span class="sub">newest first</span></div>
      ${table([
        { h: "Stock", s: (r) => r.symbol, f: (r) => stockLink("IN", r.symbol) },
        { h: "Quarter to", s: (r) => r.quarter_end, f: (r) => fmt.date(r.quarter_end) },
        { h: "Nowcast growth", n: 1, s: (r) => r.growth, f: (r) => delta(r.growth, 0) },
        { h: "Acceleration", n: 1, s: (r) => r.accel, f: (r) => delta(r.accel, 0) },
        { h: "Rule", f: (r) => r.signal ? chip("good", "strong") : '<span class="small muted">no</span>' },
        { h: "Update-day reaction", n: 1, s: (r) => r.react_u, f: (r) => delta(r.react_u, 1) },
        { h: "To results", n: 1, s: (r) => r.r1, cls: (r) => tint(r.r1, 0.05), f: (r) => delta(r.r1, 1) },
        { h: "Results-day gap", n: 1, s: (r) => r.react_r, f: (r) => delta(r.react_r, 1) },
      ], d.latest, "", { key: "nc-latest" })}</div>
    <div class="section-gap"></div><div id="nc-review"></div>
    <div class="section-gap"></div>
    <div class="small muted">Computed ${esc(d.computed.replace("T", " "))} · daily closes only · text version: <span class="mono">jineeei nowcast</span></div>`;
  wireNowcast(box, p);
}

async function wireNowcast(box, p) {
  const b = $("#nc-pool", box);
  if (b) b.addEventListener("click", async () => {
    b.disabled = true;
    try {
      const r = await api("/api/pool/IN/nowcast", { method: "POST" });
      toast(r.added ? `Added ${r.added} stock${r.added > 1 ? "s" : ""} to Recommended stocks` : r.found ? "Already in Recommended stocks" : (r.reason || "Nothing qualifies today"), "good");
      runNowcast(p);
    } catch (e) { b.disabled = false; toast(`${e.message}${e.hint ? " " + e.hint : ""}`); }
  });
  const rv = $("#nc-review", box);
  if (!rv) return;
  let q;
  try { q = await api("/api/nowcast/IN/review"); } catch { return; }
  if (!document.body.contains(rv)) return;
  const rows = q.rows || [];
  rv.innerHTML = ncReview(rows);
  $$("tr[data-i]", rv).forEach((tr) => {
    const r = rows[+tr.dataset.i];
    const send = async (reject) => {
      const num = (sel) => { const v = $(sel, tr).value; return v === "" ? null : +v; };
      const body = { symbol: r.symbol, kind: r.kind, period_end: r.period_end, metric: r.metric, segment: r.segment || "", reject,
        value: reject ? null : num(".nc-v"), yoy_pct: reject ? null : num(".nc-g"), prior_value: null };
      try { await api(`/api/nowcast/IN/review`, { method: "POST", headersJson: true, body: JSON.stringify(body) }); tr.remove(); toast(reject ? "Rejected" : "Confirmed", "good"); }
      catch (e) { toast(`${e.message}${e.hint ? " " + e.hint : ""}`); }
    };
    $(".nc-ok", tr).addEventListener("click", () => send(false));
    $(".nc-no", tr).addEventListener("click", () => send(true));
  });
}

/* ------------------------------------------------------------------ Paper test (next-buy lists) */
const NB_SHORT = { momentum: "Momentum", post_event: "After results", pre_event: "Before results", breakout_volume: "Breakout", breakout_results: "Breakout after results",
  early_move: "Early move", trend_quality: "Near high, calm", rebound: "Rebound", sector_wave: "Sector wave", high_vol: "High vol",
  results_runup: "Run-up to results", post_drop_rebound: "Results-drop rebound", post_results_weak: "Fell on results", reversal_dip: "Dip in uptrend", oversold_uptrend: "Oversold in uptrend", fingerprint: "Fingerprint" };
const NB_GROUPS = [["mine", "My picks", "your stocks, closed by the list's rules"], ["mine_exits", "My picks · my exits", "your stocks, closed your way (manual or auto)"], ["algo", "All algo picks", "every stock in every list"],
  ["skipped", "Algo picks I skipped", "the rest of the lists you picked from"], ["control", "Random control", "random liquid stocks, same count, same exits"]];
/* rule order = the Movers study's order (d.rules keys); a pick's sort key = its best (rule, rank) */
const nbRuleOrder = (d) => Object.keys(d.rules || {});
function nbRuleList(d, p) {
  const order = nbRuleOrder(d), ranks = p.reasons?.ranks || {};
  return [...(p.rules || [])].sort((a, b) => (order.indexOf(a) - order.indexOf(b)) || ((ranks[a] || 99) - (ranks[b] || 99)));
}
function nbRuleKey(d, p) {
  const r = nbRuleList(d, p)[0], ranks = p.reasons?.ranks || {};
  return r == null ? "" : nbRuleOrder(d).indexOf(r) * 100 + (ranks[r] || 99);
}
const nbRules = (d, p) => nbRuleList(d, p).map((r) => `<span class="rule-chip" title="${esc(d.rules[r]?.why || "")}">${esc(d.rules[r]?.label || r)}${p.reasons?.ranks?.[r] ? ` <b>#${p.reasons.ranks[r]}</b>` : ""}</span>`).join("");
function nbPE(v) {
  if (!v) return '<span class="muted">—</span>';
  if (v.loss) return `<span class="small">loss-making</span><br><span class="small muted">score 0</span>`;
  if (v.pe == null) return `<span class="muted" title="No P/E yet: the fundamentals job hasn't reached this stock">—</span>`;
  const cheap = v.peer_median != null && v.pe < v.peer_median;
  const tip = `P/E ${v.pe.toFixed(1)}${v.estimated ? " (estimated from recent quarters)" : ""}${v.manual ? " (typed in by you)" : ""} vs a median of ${v.peer_median != null ? v.peer_median.toFixed(1) : "—"} for ${v.peers} profitable peers in "${v.group || "whole market"}". Score ${v.score != null ? Math.round(v.score) : "—"}/100: higher = cheaper than peers. Marks of ${v.as_of}.`;
  return `<span title="${esc(tip)}" class="nowrap"><b>${v.pe.toFixed(1)}</b>${v.estimated ? "*" : ""} <span class="small muted">vs ${v.peer_median != null ? v.peer_median.toFixed(1) : "—"}</span></span>
    <br><span class="small ${v.score == null ? "muted" : cheap ? "pe-cheap" : "pe-dear"}">${v.score != null ? `${Math.round(v.score)}/100 ${cheap ? "cheaper" : "dearer"}` : "no score"}</span>`;
}
const nbStatus = (p) => ({
  pending: p.entry_limit != null ? `<span title="limit ${esc(String(p.entry_limit))}">${chip("neutral", `waiting for fill until ${fmt.date(p.entry_expires)}`)}</span>` : chip("neutral", "waiting for entry"),
  no_fill: chip("warning", "limit not filled"), open: chip("running", "open"), no_entry: chip("warning", "no entry bar"),
  closed: chip(p.exit_reason === "target" ? "good" : p.exit_reason === "stop" ? "critical" : "neutral",
    p.exit_reason === "target" ? "take profit" : p.exit_reason === "stop" ? "stop loss" : "time exit"),
}[p.status] || chip("neutral", p.status || "—"));
const nbEvent = (r) => {
  const e = r.next_event || r.last_event; if (!e) return '<span class="muted">—</span>';
  const when = r.next_event ? "next" : "last";
  return `<span class="small">${when} ${esc(e.kind)} ${fmt.date(e.date)}<br><span class="muted">${esc(e.source)}</span></span>`;
};

/* List picker: a Date dropdown (every day with a list) and a Rule dropdown (the lists saved on that day).
   Changing the date keeps the same rule when that day has it, else falls back to the day's first list. */
function nbPicker(d) {
  const s = d.selected || d.lists[0];
  const dates = [...new Set(d.lists.map((x) => x.signal_date))];
  const perDay = d.lists.filter((x) => x.signal_date === s.signal_date);
  const opt = (v, text, on) => `<option value="${esc(v)}" ${on ? "selected" : ""}>${esc(text)}</option>`;
  return `<div class="field">Date<select id="nb-date">${dates.map((x) => {
      const n = d.lists.filter((l) => l.signal_date === x).length;
      return opt(x, `${fmt.date(x)} close${n > 1 ? ` · ${n} lists` : ""}`, x === s.signal_date); }).join("")}</select></div>
    <div class="field">Rule<select id="nb-rule">${perDay.map((x) => opt(x.list_key, x.label || x.list_key, x.list_key === s.list_key)).join("")}</select></div>`;
}
function nbPick(d, date, key) {
  const day = d.lists.filter((x) => x.signal_date === date);
  const hit = day.find((x) => x.list_key === key) || day[0];
  return hit ? `${hit.signal_date}|${hit.list_key}` : null;
}

