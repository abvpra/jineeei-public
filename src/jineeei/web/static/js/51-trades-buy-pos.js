/* -- buy-day screen ---------------------------------------------------------------------- */
async function pageTradesBuy(m, tabs) {
  main().innerHTML = head("Buy day", `<a href="#/trades/${m}">← Trades</a> · The list below was frozen at the open and cannot change afterwards. Tick what you will buy, then enter the fills.`, tabs) + '<div id="tr-root"><div class="loading">Loading…</div></div>';
  onSeg(main(), "trm", (v) => { location.hash = `#/trades/${v}/buy`; });
  const root = $("#tr-root");
  let d;
  try { d = await api(trUrl(m, "/buy-day")); } catch (e) { showError(root, e, { title: "Couldn't load the buy day", retry: route }); return; }
  const bd = d.buy_day;
  if (!bd) {
    root.innerHTML = `<div class="card"><div class="card-head"><h2>No buy day yet</h2></div><p class="explain">The list is built after the nightly run on the evening before a buy day (Monday and Thursday). Next buy day: <b>${trDay(d.next_buy_session)}</b>. You can build it now from the latest ranking.</p><button class="btn primary" id="tr-build">Build the list now</button></div>`;
    $("#tr-build").addEventListener("click", async () => { try { await trPost(m, "/buy-day/build", { latest: true }); route(); } catch (e) { toast(e.message); } });
    return;
  }
  const info = bd.run_info || {}, choice = bd.current_choice, chosen = new Set(choice ? choice.symbols : []);
  const lock = trWhen(bd.locked_at);
  const bn = [];
  if (info.driver_warning) bn.push(`<div class="banner warning slim"><div class="ico">!</div><div class="grow"><b>Ranking dominated by volatility.</b> ${esc(info.driver_warning.text)}.</div></div>`);
  if (info.paused) bn.push(`<div class="banner critical"><div class="ico">!</div><div class="grow"><b>Buying is paused</b>${esc(info.paused)}</div></div>`);
  bn.push(`<div class="banner ${bd.locked ? "warning" : "info"} slim"><div class="ico">i</div><div class="grow">${bd.locked ? `The list locked at ${lock}. Choosing now is allowed, but it is recorded as <b>chosen after the open</b> and counted separately.` : `The list locks at ${lock} (the market open). Choices made before then count as made without hindsight.`}</div></div>`);
  const top = bd.top;
  const rf = recFilters();
  const au = bd.audit || {};
  if (au.older_code) bn.push(`<div class="banner critical slim"><div class="ico">!</div><div class="grow"><b>Built by older code: lane/stage filters not applied.</b> ${au.exposed.map(esc).join(", ")} ${au.exposed.length === 1 ? "was" : "were"} listed as eligible with no lane or stage on record, so the "allowed lanes only" and "never Late" rules never judged ${au.exposed.length === 1 ? "it" : "them"}. The list stays frozen; check ${au.exposed.length === 1 ? "that stock" : "those stocks"} yourself before buying.</div></div>`);
  if (au.lock_ok === false) bn.push(`<div class="banner warning slim"><div class="ico">!</div><div class="grow"><b>Lock time differs from the market open.</b> Stored ${esc(trWhen(au.lock_stored))}, expected ${esc(trWhen(au.lock_expected))}. Run <span class="mono">jineeei buy-day --check</span>.</div></div>`);
  const nLane = bd.candidates.filter((c) => c.excluded_kind === "lane").length, nLate = bd.candidates.filter((c) => c.excluded_kind === "stage").length;
  const ranked = top.filter((c) => !c.wildcard).length, want = bd.buys_wanted ?? 3;
  if (ranked < want || nLane || nLate) bn.push(`<div class="banner info slim"><div class="ico">i</div><div class="grow">${ranked < want ? `<b>Only ${ranked} Recommended pick${ranked === 1 ? "" : "s"} qualify</b> (a buy day takes up to ${want}); the list is not filled up with untested picks. ` : ""}Allowed lanes: <b>${esc((bd.lanes_allowed || ["trusted"]).join(", "))}</b>; stage Late or unknown is never bought. ${nLane ? `${nLane} in other lanes and ` : ""}${nLate ? `${nLate} Late or of unknown stage ` : ""}${nLane || nLate ? "are listed under “Other ranked stocks” with the reason, and tracked on paper." : ""}</div></div>`);
  const rows = top.map((c) => `<tr${recKeep(rf, c.timing, c.evaluator) ? "" : ' style="display:none"'}><td><input type="checkbox" data-pick="${esc(c.symbol)}"${chosen.has(c.symbol) ? " checked" : ""} aria-label="Buy ${esc(c.symbol)}"></td><td class="n">${c.wildcard ? chip("info", "★ new listing") + '<div class="small muted">untested lane</div>' : c.top_rank}</td>
    <td>${stockLink(m, c.symbol)}<div class="small muted">${esc((c.name || "").slice(0, 34))}</div>${trOriginTag(c, bd)}${c.warning ? `<div class="small">${chip("warning", c.warning)}</div>` : ""}</td>
    <td>${c.evaluator ? chip(EV_KIND[c.evaluator.verdict] || "neutral", String(Math.round(c.evaluator.mark))) : '<span class="muted small">not evaluated</span>'}</td><td>${laneCell(c.lanes)}</td><td class="small">${esc(c.sector || "—")}</td>
    <td class="n">${fmt.price(c.close, m)}</td><td>${decisionCell(c)}</td><td class="n">${fmt.qty(c.qty)}</td><td class="n small">${c.est_cost ? `${fmt.price(c.est_cost.total, m)}<div class="muted">${fmt.pctPlain(c.est_cost.pct, 1)} of the buy</div>` : "—"}</td>
    <td class="n small">${fmt.price(c.stop, m)}<div class="muted">T1 ${fmt.price(c.t1, m)}</div></td><td class="n small">${c.ensemble_pct != null ? `top ${Math.max(1, Math.round((1 - c.ensemble_pct) * 100))}%` : "—"}</td></tr>`).join("");
  const others = bd.candidates.filter((c) => !c.in_top);
  root.innerHTML = `${bn.join("")}<div class="card"><div class="card-head"><h2>${trDay(bd.buy_session)}</h2><span class="sub">from the ${fmt.date(bd.signal_date)} close · source ${esc(bd.source)} · ${bd.free_slots} free slot${bd.free_slots === 1 ? "" : "s"} · <b>buy up to ${bd.buys}</b></span></div>
    ${top.length ? `<div class="tbl-wrap"><table><thead><tr><th></th><th class="n">#</th><th>Stock</th><th>Mark</th><th>Lane</th><th>Sector</th><th class="n">Close</th><th>Decision</th><th class="n">Shares</th><th class="n">Est. round-trip cost</th><th class="n">Stop</th><th class="n">Rank</th></tr></thead><tbody>${rows}</tbody></table></div>` : '<div class="muted small">No eligible stock today (Evaluator red, already held, cooldown, sector limit or too expensive for a slot).</div>'}
    <div class="controls">${recFilterControls(rf)}<span class="small muted" id="tr-pickcount"></span><span class="grow"></span><button class="btn primary" id="tr-save"${bd.buys ? "" : " disabled"}>Save my choice</button></div>
    ${choice ? `<p class="small">Saved choice: <b>${choice.symbols.length ? choice.symbols.map(esc).join(", ") : "none"}</b> at ${trWhen(choice.at)}${choice.after_open ? " — after the open" : ""}. ${choice.symbols.map((s) => `<button class="btn sm" data-buy="${esc(s)}">Record fill: ${esc(s)}</button>`).join(" ")}</p>` : ""}
    <p class="small muted">Stocks in the list you do not take are tracked as <b>skipped picks</b>, so the record shows whether your choosing helped or hurt.</p></div>
    <div class="section-gap"></div>
    <details class="card"><summary><b>Other ranked stocks (${others.length})</b> <span class="small muted">and why each is not in the list</span></summary>${others.length ? table([
    { h: "Rank", n: 1, f: (c) => c.wildcard ? "new listing" : String(c.rank) }, { h: "Stock", f: (c) => `${stockLink(m, c.symbol)}<div class="small muted">${esc((c.name || "").slice(0, 34))}</div>${trOriginTag(c, bd)}` },
    { h: "Lane", f: (c) => laneCell(c.lanes) }, { h: "Close", n: 1, f: (c) => fmt.price(c.close, m) }, { h: "Decision", f: (c) => decisionCell(c) }], others) : '<div class="muted small">None.</div>'}</details>
    ${(bd.chosen || []).length > 1 ? `<div class="section-gap"></div><div class="card"><div class="card-head"><h2>Choice history</h2></div>${bd.chosen.map((c) => `<div class="small">${trWhen(c.at)} — ${c.symbols.map(esc).join(", ") || "none"}${c.after_open ? " (after the open)" : ""}</div>`).join("")}</div>` : ""}`;
  onRecFilters(root, () => pageTradesBuy(m, tabs));
  const count = () => { const n = $$("[data-pick]:checked", root).length; $("#tr-pickcount").textContent = `${n} of ${bd.buys} ticked`; return n; };
  $$("[data-pick]", root).forEach((b) => b.addEventListener("change", () => { if (count() > bd.buys) { b.checked = false; count(); toast(`This buy day allows ${bd.buys}.`, "warning"); } }));
  count();
  $("#tr-save").addEventListener("click", async () => {
    try { await trPost(m, "/buy-day/choose", { buy_day_id: bd.id, symbols: $$("[data-pick]:checked", root).map((b) => b.dataset.pick) }); toast("Choice saved.", "good"); route(); } catch (e) { toast(e.message); }
  });
  $$("[data-buy]", root).forEach((btn) => btn.addEventListener("click", async () => {
    const c = bd.candidates.find((x) => x.symbol === btn.dataset.buy) || { symbol: btn.dataset.buy, qty: "", close: "" };
    if (await trFillDialog(m, { symbol: c.symbol, side: "buy", qty: c.qty || "", price: c.close || "", buy_day_id: bd.id, origin: "system", intro: "Enter the quantity and price you actually got." }, top.map((x) => x.symbol))) location.hash = `#/trades/${m}`;
  }));
}

/* -- position view ----------------------------------------------------------------------- */
async function pageTradesPos(m, kind, id, tabs) {
  main().innerHTML = head("Position", `<a href="#/trades/${m}">← Trades</a>`, tabs) + '<div id="tr-root"><div class="loading">Loading…</div></div>';
  onSeg(main(), "trm", (v) => { location.hash = `#/trades/${v}`; });
  const root = $("#tr-root");
  let d;
  try { d = await api(trUrl(m, `/position/${kind}/${id}`)); } catch (e) { showError(root, e, { title: "Couldn't load this position", retry: route }); return; }
  const it = d.item, card = d.card, lv = d.levels || {}, sym = it.symbol, isT = kind === "trade";
  const entry = isT ? it.entry_avg : it.avg_price, qty = isT ? it.qty_open : it.qty;
  const closed = isT && it.status === "closed";
  const now = card ? card.close : null;
  const adviceRows = d.advice.map((x) => `<tr><td>${trDay(x.advice_date)}</td><td>${chip(x.action === "sell" ? (x.rule === "stop" || x.rule === "disaster" ? "critical" : "warning") : "neutral", trRule(x.rule))}</td>
    <td>${esc(x.headline)}<div class="small muted">${esc(x.reason || "")}</div></td><td class="n">${x.qty ? fmt.qty(x.qty) : "—"}</td><td>${x.state === "done" ? chip("good", "done") : x.state === "ignored" ? chip("neutral", "ignored") : x.state === "partly" ? chip("warning", "partly") : x.state === "info" ? chip("neutral", "note") : chip("warning", "waiting")}</td></tr>`).join("");
  const fills = isT ? it.fills.map((f) => `<tr><td>${trWhen(f.filled_at)}</td><td>${f.side === "buy" ? chip("good", "bought") : f.side === "adjust" ? chip("info", "update") : chip("critical", "sold")}</td><td class="n">${fmt.qty(f.qty)}</td><td class="n">${fmt.price(f.price, m)}</td><td class="n">${fmt.price(f.fees, m)}</td><td class="small">${esc(f.source || "")}</td>
    <td>${f.side === "adjust" ? "" : `<button class="btn sm" data-fedit="${f.id}">Correct</button> `}<button class="btn sm danger" data-fdel="${f.id}">${f.side === "adjust" ? "Undo" : "Remove"}</button></td></tr>`).join("") : "";
  const ev = d.evaluator;
  root.innerHTML = `<div class="card"><div class="card-head"><h2>${esc(sym)} <span class="small muted">${esc(card?.name || "")}</span></h2>
    <span class="sub">${isT ? (it.origin === "mine" ? chip("neutral", "mine") : chip("neutral", "system")) : chip("neutral", "holding")} ${closed ? chip("neutral", `closed ${fmt.date(it.closed_on)}`) : ""}
    ${it.moved_to_holding_id ? `<a class="chip neutral" href="#/trades/${m}/pos/holding/${it.moved_to_holding_id}" title="This position now sits in Existing holdings">moved to holdings</a>` : ""}
    ${isT && !closed ? '<button class="btn sm primary" id="tr-sell">Record a sale</button> <button class="btn sm info" id="tr-upd" title="Set it to your broker\'s total quantity and average price: an adjustment, not a trade">Update</button> <button class="btn sm" id="tr-move" title="Keep the shares but take them out of the Trades test: frees the slot, keeps your buy price and date">Move to Existing holdings</button>' : ""} ${!isT && it.active ? '<button class="btn sm info" id="tr-upd" title="Set it to your broker\'s total quantity and average price: an adjustment, not a trade">Update</button> <button class="btn sm" id="tr-hedit">Edit</button> <button class="btn sm" id="tr-hinc">Note an incident</button> <button class="btn sm danger" id="tr-hrem">Remove</button>' : ""}</span></div>
    <dl class="kv"><dt>Quantity</dt><dd>${fmt.qty(qty)}${isT ? ` of ${fmt.qty(it.qty_bought)} bought` : ""}</dd><dt>Average buy</dt><dd>${fmt.price(entry, m)}</dd>
    ${card ? `<dt>Last close</dt><dd>${fmt.price(card.close, m)} ${delta(card.day_change, 2)}</dd><dt>Profit now</dt><dd>${trSigned(card.pnl, m)} ${delta(card.pnl_pct, 1)}</dd><dt>Day of the plan</dt><dd>${card.day ?? "—"}</dd>${card.decision && !closed ? `<dt>Decision</dt><dd>${decisionCell({ decision: card.decision })}</dd>` : ""}` : ""}
    ${closed ? `<dt>Realised</dt><dd>${trSigned(it.realised_pnl, m)}</dd>` : ""}
    ${!isT && it.exit_mode === "thesis"
      ? `<dt>Exit mode</dt><dd>${chip("neutral", "thesis · no price stop")} <span class="small muted">advice only on Evaluator red, bad news or an incident you note, two weak quarters in a row, the review date, and when it is back in profit</span></dd>
         <dt>Review date</dt><dd>${it.review_date ? fmt.date(it.review_date) : "—"} <span class="small muted">would you buy it today at this price?</span></dd>${it.thesis ? `<dt>Why you hold it</dt><dd>${esc(it.thesis)}</dd>` : ""}
         ${(it.incidents || []).map((x) => `<dt>Incident</dt><dd>${fmt.date(x.noted_on)}: ${esc(x.note)} ${x.handled_on ? chip("neutral", "advised") : chip("warning", "advice tonight")}</dd>`).join("")}`
      : `<dt>Plan levels</dt><dd>stop ${fmt.price(lv.stop, m)} · first target ${fmt.price(lv.t1, m)} · exit ${fmt.price(lv.disaster, m)}${card?.ladder?.trail != null ? ` · trailing ${fmt.price(card.ladder.trail, m)}` : ""}</dd>`}
    ${d.next_results ? `<dt>Next results</dt><dd>${trDay(d.next_results)}</dd>` : ""}${!isT && it.buy_date ? `<dt>Bought</dt><dd>${fmt.date(it.buy_date)}${card?.long_term_on ? ` · long-term from ${fmt.date(card.long_term_on)}` : ""}</dd>` : ""}
    <dt>Evaluator</dt><dd>${ev ? `<button class="ev-mark" data-eval="${esc(sym)}">${chip(EV_KIND[ev.verdict] || "neutral", String(Math.round(ev.mark)))}</button> <span class="small muted">${esc(ev.text || "")}</span>` : '<span class="muted">not evaluated</span>'}</dd></dl></div>
    <div id="pl-card"></div><div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Price, plan levels and your fills</h2><span class="sub">green ▲ bought · red ▼ sold</span></div><div id="tr-pos-chart"></div></div><div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Plan timeline</h2><span class="sub">what the exit rules said each night, kept as written then</span></div>${adviceRows ? `<div class="tbl-wrap"><table><thead><tr><th>Night</th><th>Rule</th><th>Advice</th><th class="n">Qty</th><th>What happened</th></tr></thead><tbody>${adviceRows}</tbody></table></div>` : '<div class="muted small">No advice yet — nothing has triggered.</div>'}</div>
    ${isT ? `<div class="section-gap"></div><div class="card"><div class="card-head"><h2>Fills</h2></div><div class="tbl-wrap"><table><thead><tr><th>When</th><th>Side</th><th class="n">Qty</th><th class="n">Price</th><th class="n">Fees</th><th>Source</th><th></th></tr></thead><tbody>${fills}</tbody></table></div>
      ${d.audit.length ? `<h4>Corrections</h4>${d.audit.map((a) => `<div class="small muted">${trWhen(a.at)} · fill #${a.row} · ${a.field === "*" ? `entered ${esc(a.new ?? "")}` : `${esc(a.field)}: ${esc(a.old ?? "")} → ${esc(a.new ?? "")}`} ${a.reason ? `· ${esc(a.reason)}` : ""}</div>`).join("")}` : ""}</div>
      <div class="section-gap"></div><div class="card"><div class="card-head"><h2>Why I bought it, and notes</h2>${it.sizing ? `<span class="sub">size ${(+it.sizing.ratio).toFixed(2)}× a slot${it.sizing.over_slot || it.sizing.over_budget ? ` · ${it.sizing.over_budget ? "over budget" : "above the limit"}: ${esc(it.sizing.reason || "no reason stored")}` : ""}</span>` : ""}</div><div class="controls"><label class="field grow"><span>Thesis</span><textarea id="tr-thesis" rows="2">${esc(it.thesis || "")}</textarea></label><label class="field grow"><span>Notes</span><textarea id="tr-notes" rows="2">${esc(it.notes || "")}</textarea></label><button class="btn" id="tr-nsave">Save</button></div>
      <h4>Journal</h4>${d.journal.map((j) => `<div class="tr-jr"><span class="small muted">${trWhen(j.at)}</span> ${j.tag ? chip(j.tag === "plan" ? "good" : "warning", j.tag) : ""} ${esc(j.note)}</div>`).join("") || '<div class="muted small">Nothing yet.</div>'}
      <div class="controls"><label class="field grow"><span>Add a note</span><input type="text" id="tr-jnote" maxlength="2000"></label><label class="field"><span>Feeling</span><select id="tr-jtag"><option value="">—</option><option value="plan">stuck to the plan</option><option value="fear">fear</option><option value="greed">greed</option><option value="fomo">fomo</option></select></label><button class="btn" id="tr-jadd">Add</button></div></div>` : ""}`;
  trPositionChart($("#tr-pos-chart"), { candles: d.candles, levels: lv, marks: d.marks, market: m });
  $$("[data-eval]", root).forEach((b) => b.addEventListener("click", () => openEvalCard(m, b.dataset.eval, false, "20")));
  const syms = [sym];
  const sell = $("#tr-sell");
  if (sell) sell.addEventListener("click", async () => { if (await trFillDialog(m, { symbol: sym, side: "sell", qty, price: now ?? "" }, syms)) route(); });
  const upd = $("#tr-upd");
  if (upd) upd.addEventListener("click", async () => { if (await trFillDialog(m, { symbol: sym, side: "update", target: isT ? "trade" : "holding" }, syms)) route(); });
  $$("[data-fedit]", root).forEach((b) => b.addEventListener("click", async () => {
    const f = it.fills.find((x) => x.id === +b.dataset.fedit);
    const v = await trDialog({ title: "Correct a fill", intro: "The old values stay in the audit log.", fields: [{ name: "qty", label: "Quantity", type: "number", step: "any", value: f.qty }, { name: "price", label: "Price", type: "number", step: "any", value: f.price },
      { name: "fees", label: "Fees and taxes", type: "number", step: "any", value: f.fees }, { name: "reason", label: "Why (required)", required: true }] });
    if (!v) return;
    try { await trPost(m, `/fills/${f.id}/edit`, { qty: +v.qty, price: +v.price, fees: +v.fees, reason: v.reason }); toast("Corrected.", "good"); route(); } catch (e) { toast(e.message); }
  }));
  $$("[data-fdel]", root).forEach((b) => b.addEventListener("click", async () => {
    const v = await trDialog({ title: "Remove this fill", intro: "It stops counting; the audit log keeps it.", fields: [{ name: "reason", label: "Why (required)", required: true }], submit: "Remove", danger: true });
    if (!v) return;
    try { await trPost(m, `/fills/${b.dataset.fdel}/delete`, { reason: v.reason }); toast("Removed.", "good"); route(); } catch (e) { toast(e.message); }
  }));
  const ns = $("#tr-nsave");
  if (ns) ns.addEventListener("click", async () => { try { await trPost(m, `/trade/${id}/note`, { thesis: $("#tr-thesis").value, notes: $("#tr-notes").value }); toast("Saved.", "good"); } catch (e) { toast(e.message); } });
  const ja = $("#tr-jadd");
  if (ja) ja.addEventListener("click", async () => {
    const note = $("#tr-jnote").value.trim(); if (!note) return;
    try { await trPost(m, `/trade/${id}/journal`, { note, tag: $("#tr-jtag").value || null }); route(); } catch (e) { toast(e.message); }
  });
  const mv = $("#tr-move");
  if (mv) mv.addEventListener("click", async () => {
    const v = await trDialog({ title: `Move ${sym} to Existing holdings`, intro: "Nothing is sold. The slot is freed and the trade leaves the test record from now on; your buy price, date and history stay. The account's return does not move.",
      fields: [{ name: "mode", label: "How to exit it", type: "select", value: "thesis", options: [["thesis", "Thesis: no price stop; advice on red, bad news, two weak quarters, review date, back in profit"], ["v0", "v0: the exit engine (stop, targets, trail)"]] },
        { name: "thesis", label: "Why you hold it (optional)", type: "textarea", rows: 2 }], submit: "Move" });
    if (!v) return;
    try { const r = await trPost(m, `/trade/${id}/move`, { mode: v.mode, thesis: v.thesis || null }); toast("Moved to Existing holdings.", "good"); location.hash = `#/trades/${m}/pos/holding/${r.holding.id}`; } catch (e) { toast(e.message); }
  });
  const hi = $("#tr-hinc");
  if (hi) hi.addEventListener("click", async () => {
    const v = await trDialog({ title: `Note an incident for ${sym}`, intro: "Something happened that may break the reason you hold it (a fraud, a fire, a regulator). In thesis mode tonight's run turns it into one advice.", fields: [{ name: "note", label: "What happened", required: true }] });
    if (!v) return;
    try { await trPost(m, `/holdings/${id}/incident`, { note: v.note }); toast("Noted. The advice comes with tonight's run.", "good"); route(); } catch (e) { toast(e.message); }
  });
  const he = $("#tr-hedit");
  if (he) he.addEventListener("click", async () => {
    const v = await trDialog({ title: "Edit this holding", fields: [{ name: "qty", label: "Quantity", type: "number", step: "any", value: it.qty }, { name: "avg_price", label: "Average buy price", type: "number", step: "any", value: it.avg_price }, { name: "buy_date", label: "Buy date", type: "date", value: it.buy_date || "" },
      { name: "exit_mode", label: "Exit mode", type: "select", value: it.exit_mode || "v0", options: [["v0", "v0: the exit engine"], ["thesis", "Thesis: no price stop"]] },
      { name: "review_date", label: "Review date (thesis mode)", type: "date", value: it.review_date || "", hint: "Default: six months after the buy." },
      { name: "thesis", label: "Why you hold it", type: "textarea", rows: 2, value: it.thesis || "" }] });
    if (!v) return;
    try { await trPost(m, `/holdings/${id}/edit`, { qty: +v.qty, avg_price: +v.avg_price, buy_date: v.buy_date || null, exit_mode: v.exit_mode, review_date: v.review_date || null, thesis: v.thesis || null }); route(); } catch (e) { toast(e.message); }
  });
  const hr = $("#tr-hrem");
  if (hr) hr.addEventListener("click", async () => {
    const v = await trDialog({ title: "Remove this holding", intro: "Do this after you sold it. Advice for it stops.", fields: [{ name: "reason", label: "Why", value: "sold" }], submit: "Remove", danger: true });
    if (!v) return;
    try { await trPost(m, `/holdings/${id}/remove`, { reason: v.reason }); location.hash = `#/trades/${m}`; } catch (e) { toast(e.message); }
  });
}

