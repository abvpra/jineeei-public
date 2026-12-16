/* -- the page ---------------------------------------------------------------------------- */
async function pageTrades(m = store.get("tr-m", "IN"), view = "", a = "", b = "") {
  m = m === "US" ? "US" : "IN";
  store.set("tr-m", m);
  window.__trAfter = null; window.__trApply = null; // set below by the Trades page itself
  const tabs = seg("trm", [["IN", "India · Groww"], ["US", "US · INDmoney"]], m);
  if (view === "buy") return pageTradesBuy(m, tabs);
  if (view === "pos") return pageTradesPos(m, a, +b, tabs);
  main().innerHTML = head("Trades", "Six slots a market, a frozen list on Monday and Thursday, advice every night. You place the orders at your broker and enter the fills here; the record compares what you did with what the plan said.", tabs) + '<div id="tr-root"><div class="loading">Loading…</div></div>';
  onSeg(main(), "trm", (v) => { location.hash = `#/trades/${v}`; });
  const root = $("#tr-root");
  let d;
  try { d = await api(trUrl(m)); } catch (e) { showError(root, e, { title: "Couldn't load Trades", retry: route }); return; }
  if (!d.account) return trSetup(root, m, d);

  const acct = d.account, live = {};
  window.__trCards = [...d.cards, ...d.holdings]; window.__trMarket = m; window.__trIgnore = d.ignore_reasons; window.__trReload = () => route();
  const symbolsAll = () => [...d.cards, ...d.holdings].map((c) => c.symbol);
  const px = (c) => live[c.symbol]?.price ?? c.close;
  const priceLabel = (c) => { const l = live[c.symbol]; return l && l.source !== "close" ? priceTag(l, m, { noPrice: true }) : `close ${trDay(c.close_date)}`; };

  /* header */
  const headerHtml = () => { const vi = acct.vs_index; return `<div class="grid g5">
    <div class="card tile"><div class="label">Account value</div><div class="value">${fmt.price(acct.value, m)}</div><div class="meta">as of ${trDay(acct.as_of)} close · cash ${fmt.price(acct.cash, m)}</div></div>
    <div class="card tile"><div class="label">Return since the start</div><div class="value">${delta(acct.twr, 1)}</div><div class="meta">${vi ? `${esc(vi.name)} ${fmt.pct(vi.index, 1)}` : "index not loaded"} · money you put in is not counted as profit</div></div>
    <div class="card tile"><div class="label">Last day</div><div class="value">${delta(acct.day_change, 2)}</div><div class="meta">${trSigned(acct.day_pnl, m)}</div></div>
    <div class="card tile"><div class="label">Slots</div><div class="value">${acct.slots.used} of ${acct.slots.total}</div><div class="meta">${fmt.price(acct.slot_size, m)} each · ${acct.slots.free} free · you put in ${fmt.price(acct.put_in ?? acct.invested, m)}</div></div>
    <div class="card tile"><div class="label">Verdict</div><div class="value sm">${d.verdict.closed_system} of ${d.verdict.need_trades} closed trades</div><div class="meta">${d.verdict.months} of ${d.verdict.need_months} months · ${d.verdict.ready ? "ready to judge" : "too early to judge"}</div></div></div>`; };
  const bannersHtml = () => { const gr = acct.guardrail || {}; return [
    gr.paused ? `<div class="banner critical"><div class="ico">!</div><div class="grow"><b>New buying is paused</b>${esc(gr.reason || `The account is below ${fmt.price(gr.floor, m)}.`)} Exits and advice continue as normal.</div></div>` : "",
    !d.hours.session_today ? "" : d.hours.open ? `<div class="banner info slim"><div class="ico">i</div><div class="grow">Market open — prices below refresh while this page is open${m === "US" ? " (US prices: live from IEX where it has a print, otherwise marked “15+ min late”)" : ""}.</div></div>` : "",
  ].join(""); };

  /* today: the buy day, the limit orders and the sells; its rows are rebuilt on their own after a write */
  const bd = d.buy_day;
  const todayRows = () => {
  const today = [];
  if (bd) {
    const state = bd.choice ? `${bd.choice.symbols.length} chosen${bd.choice_after_open ? " (after the open)" : ""}` : bd.locked ? "list locked" : "not chosen yet";
    today.push(`<div class="tr-act"><div>${chip(bd.upcoming ? "warning" : "neutral", bd.upcoming ? "Buy day" : "Last buy day")} <b>${trDay(bd.buy_session)}</b>
      <span class="small muted">top ${bd.n_top} from the ${fmt.date(bd.signal_date)} close · up to ${bd.buys} buy${bd.buys === 1 ? "" : "s"} · ${bd.free_slots} free slot${bd.free_slots === 1 ? "" : "s"} · ${state}${bd.paused ? " · buying paused" : ""}</span></div>
      <a class="btn sm primary" href="#/trades/${m}/buy">${bd.upcoming ? "Open the buy-day screen" : "See that list"}</a></div>`);
  }
  (d.limit_orders || []).forEach((o) => {
    today.push(`<div class="tr-act"><div>${chip(o.state === "cancel" ? "critical" : "info", o.state === "cancel" ? "Limit not filled: cancel" : "Limit order")} ${stockLink(m, o.symbol)}
      <div class="small">${esc(o.text)}</div><div class="small muted">The approved entry plan: a buy below the last close, never chased. A limit that is not touched is not a trade; the record counts it.</div></div></div>`);
  });
  const sells = [...d.cards, ...d.holdings].filter((c) => c.decision && c.decision.action === "SELL");
  sells.forEach((c) => {
    const x = c.decision.advice_id ? d.advice.find((a) => a.id === c.decision.advice_id) : null;
    today.push(`<div class="tr-act"${x ? ` data-adv="${x.id}"` : ""}><div>${decisionCell(c)}<span class="small muted">${stockLink(m, c.symbol)} ${c.kind === "holding" ? "holding" : c.origin === "mine" ? "yours" : ""}${x ? ` · advised ${trDay(x.advice_date)}${x.state === "partly" ? ` · ${fmt.qty(x.qty_done)} already sold` : ""}` : ""}</span></div>
      ${x ? `<div class="tr-act-btns"><button class="btn sm primary" data-sell="${x.id}">Record the sale</button>
      <select data-why="${x.id}" aria-label="Why ignore">${d.ignore_reasons.map((r) => `<option>${esc(r)}</option>`).join("")}</select><button class="btn sm" data-ignore="${x.id}">Ignore</button></div>` : ""}</div>`);
  });
  return { html: today.join("") || '<div class="muted small">Nothing to do. Advice appears here after the nightly run.</div>', n: sells.length };
  };
  const todayCount = (n) => (n ? `${n} to sell` : "nothing to sell");
  const todayCard = `<div class="card"><div class="card-head"><h2>Today</h2><span class="sub"><span id="tr-today-count">${todayCount(todayRows().n)}</span> <button class="btn sm" id="tr-runadv" title="Check every open trade and holding against the exit rules at the last close (the nightly step, on demand)">Check exit rules now</button>${m === "IN" ? ` <button class="btn sm" id="tr-groww" title="Read-only: Groww holdings into Existing holdings, executed trades into fills (matched to what you typed; never twice)">Sync from Groww</button>` : ""}</span></div><div id="tr-today-list">${todayRows().html}</div></div>`;

  /* curve */
  const curveCard = `<div class="tr-sect" id="tr-sect-chart"><div class="card"><div class="card-head"><h2>Account against the index and the plan</h2><span class="sub">100 = the start · deposits are not profit · the holdings line follows the shares you already owned, as a basket</span></div><div id="tr-curve"><div class="muted small">Loading…</div></div></div></div>`;

  /* slots & holdings render with live prices */
  const slotTile = (c) => {
    const p = px(c), pnl = (p - c.entry) * c.qty, pct = c.entry ? p / c.entry - 1 : null, ladder = c.ladder && { ...c.ladder, entry: c.ladder.entry ?? c.entry };
    const adv = `<div class="tr-flag">${decisionCell(c)}</div>`;
    return `<a class="card slot" data-tid="${c.id}" href="#/trades/${m}/pos/trade/${c.id}">
      <div class="slot-head"><b>${esc(c.symbol)}</b>${c.origin === "mine" ? chip("neutral", "mine") : ""}${c.over_slot ? chip("warning", `${c.slot_ratio.toFixed(1)}× slot`) : ""}${c.evaluator ? `<span class="ev-mark" data-evm="${m}" data-sym="${esc(c.symbol)}" title="Why this mark? Click to read the checklist">${chip(EV_KIND[c.evaluator.verdict] || "neutral", String(Math.round(c.evaluator.mark)))}</span>` : ""}<span class="grow"></span><span class="small muted">day ${c.day ?? "—"}</span></div>
      <div class="small muted">${[c.name ? esc(c.name.slice(0, 34)) : "", c.sector ? esc(c.sector) : "", c.adjusted ? "set by you" : ""].filter(Boolean).join(" · ") || "&nbsp;"}</div>
      <div class="slot-row"><div class="slot-px" data-lv="px"><span class="big">${fmt.price(p, m)}</span> ${delta(c.day_change, 2)}<div class="small muted">${priceLabel(c)}</div></div>
        <div class="slot-spent"><span class="small muted">Spent</span><b>${fmt.price(c.qty * c.entry, m)}</b><span class="small muted">${fmt.qty(c.qty)} sh × ${fmt.price(c.entry, m)}</span></div></div>
      <div class="slot-pnl" data-lv="pnl">${trSigned(pnl, m)} <span class="small">${delta(pct, 1)}</span> <span class="small muted">since you bought</span></div>
      <div data-lv="ladder">${trLadder(ladder, p, m)}</div>${adv}${c.next_results ? `<div class="small muted">Results ${trDay(c.next_results)}</div>` : ""}</a>`;
  };
  const emptyTile = () => `<div class="card slot empty"><b class="muted">Free slot</b><div class="small muted">${fmt.price(acct.slot_size, m)} for the next buy day${bd && bd.upcoming ? ` (${trDay(bd.buy_session)})` : ""}</div></div>`;
  const renderSlots = () => {
    const tiles = d.cards.map(slotTile);
    for (let i = 0; i < Math.max(0, acct.slots.total - d.cards.length); i++) tiles.push(emptyTile());
    $("#tr-slots").innerHTML = tiles.join("");
  };
  /* after a write: only the cards of that stock are replaced (or added, or removed); the free-slot tiles follow the count */
  const patchSlots = () => {
    const box = $("#tr-slots"), ids = new Set(d.cards.map((c) => String(c.id)));
    $$("[data-tid]", box).forEach((el) => { if (!ids.has(el.dataset.tid)) el.remove(); });
    $$(".slot.empty", box).forEach((el) => el.remove());
    d.cards.forEach((c) => {
      const el = $(`[data-tid="${c.id}"]`, box);
      if (el) el.outerHTML = slotTile(c); else box.insertAdjacentHTML("beforeend", slotTile(c));
    });
    for (let i = 0; i < Math.max(0, acct.slots.total - d.cards.length); i++) box.insertAdjacentHTML("beforeend", emptyTile());
  };
  /* existing holdings: sortable, filterable; "Market price" with its 1-day move, "Current" with what was invested */
  const dayChg = (c) => { const l = live[c.symbol]; return l && l.source !== "close" && c.close ? l.price / c.close - 1 : c.day_change; };
  const hs = { k: "value", dir: "desc", q: "", adv: "", pl: "" };
  const holdCtx = { m, px, dayChg, href: (h) => `#/trades/${m}/pos/holding/${h.id}`, stockExtra: (h) => adjNote(h),
    cols: [["advice", "Decision", 0, (h) => DEC_ORDER[h.decision?.action] ?? 0], ["mark", "Mark", 1, (h) => h.evaluator ? h.evaluator.mark : null]],
    extra: (h) => `<td class="dec-cell">${decisionCell(h)}</td><td>${h.evaluator ? `<span class="ev-mark" data-evm="${m}" data-sym="${esc(h.symbol)}" title="Why this mark? Click to read the checklist">${chip(EV_KIND[h.evaluator.verdict] || "neutral", String(Math.round(h.evaluator.mark)))}</span>` : ""}</td>
      <td class="hold-act"><button type="button" class="ev-mark" data-hbuy="${h.id}" title="Record a purchase: more shares of ${esc(h.symbol)}">${chip("good", "Buy")}</button><div style="margin-top:4px"><button type="button" class="ev-mark" data-hsell="${h.id}" title="Record a sale of ${esc(h.symbol)}">${chip("critical", "Sell")}</button></div><div style="margin-top:4px"><button type="button" class="ev-mark" data-hupd="${h.id}" title="Set ${esc(h.symbol)} to your broker's numbers (total quantity and average price): an adjustment, not a trade">${chip("info", "Update")}</button></div></td>` };
  const HC = HCOL(holdCtx), holdRowTr = (h) => holdRow(h, holdCtx);
  /* a holding the owner set to the broker's numbers by hand: if Groww's sync disagreed it kept the hand numbers and asks which to use */
  const adjNote = (h) => {
    const a = h.adjust;
    if (!a) return "";
    const g = a.groww;
    return g ? `<div class="small adj-note">Groww says ${fmt.qty(g.qty)} @ ${fmt.price(g.avg, m)}, you set ${fmt.qty(a.qty)} @ ${fmt.price(a.avg, m)}: <button type="button" class="linkbtn" data-gw="groww" data-aid="${a.id}">use Groww's</button> · <button type="button" class="linkbtn" data-gw="mine" data-aid="${a.id}">keep mine</button></div>`
      : `<div class="small muted" title="${esc(a.note || "")}">set by you ${trDay(String(a.at).slice(0, 10))}</div>`;
  };
  const renderHold = () => {
    const el = $("#tr-hold");
    if (!el) return;
    const q = hs.q.trim().toLowerCase();
    let rows = d.holdings.filter((h) => (!q || h.symbol.toLowerCase().includes(q) || (h.name || "").toLowerCase().includes(q))
      && (!hs.adv || (hs.adv === "sell" ? ["SELL", "SELL_IF"].includes(h.decision?.action) : hs.adv === "add" ? h.decision?.action === "ADD" : !["SELL", "SELL_IF", "ADD"].includes(h.decision?.action))) && (!hs.pl || (hs.pl === "profit") === ((px(h) - h.entry) * h.qty >= 0)));
    const col = HC.find((c) => c[0] === hs.k) || HC[4];
    rows = sortRows(rows, col[3], hs.dir);
    const count = $("#tr-hcount");
    if (count) count.textContent = `${rows.length} of ${d.holdings.length}`;
    el.innerHTML = `<div class="tbl-wrap"><table><thead><tr>${HC.map(([k, l, n]) => `<th class="${n ? "n " : ""}sortable-th${k === hs.k ? ` sorted-${hs.dir}` : ""}" data-hk="${k}" title="Sort by ${esc(l)}">${esc(l)}</th>`).join("")}<th>Buy / Sell</th></tr></thead>
      <tbody>${rows.map(holdRowTr).join("") || '<tr><td colspan="10" class="muted small">No holding matches the filters.</td></tr>'}</tbody>
      ${rows.length > 1 ? `<tfoot><tr><td><b>Total</b></td><td></td><td></td><td></td><td></td>${holdFoot(rows)}<td></td><td></td><td></td></tr></tfoot>` : ""}</table></div>`;
  };
  const holdFoot = (rows) => {
    const inv = rows.reduce((a, h) => a + h.entry * h.qty, 0), cur = rows.reduce((a, h) => a + px(h) * h.qty, 0);
    return `<td class="n" data-lv="fval"><b>${fmt.price(cur, m)}</b><div class="small muted">invested ${fmt.price(inv, m)}</div></td><td class="n" data-lv="fpnl">${trSigned(cur - inv, m)}<div class="small">${delta(inv ? cur / inv - 1 : null, 1)}</div></td>`;
  };

  /* "All holdings" already includes the stocks you opened as trades, so a symbol in both is counted once (the holding's row) */
  const allStocks = () => { const held = new Set(d.holdings.map((h) => h.symbol)); return [...d.holdings, ...d.cards.filter((c) => !held.has(c.symbol))]; };
  /* where the money is: the sector donut, and what is invested in all stocks */
  /* open risk = what the open trades would lose if every stop hit, from the cards on screen (so a patch moves it too) */
  const openRisk = () => d.cards.reduce((a, c) => a + (c.risk || 0), 0);
  const riskSub = () => { const r = openRisk(), pc = acct.value ? r / acct.value : null; return `by sector, every stock counted once · open risk ${fmt.price(r, m)}${pc != null ? ` (${fmt.pctPlain(pc, 1)} of the account)` : ""} if every stop hits`; };
  const moneyFig = () => {
    const all = allStocks();
    const inv = all.reduce((a, c) => a + c.entry * c.qty, 0), cur = all.reduce((a, c) => a + px(c) * c.qty, 0);
    const prevOf = (c) => { const l = live[c.symbol]; return l && l.source !== "close" ? c.close : (c.day_change != null ? c.close / (1 + c.day_change) : null); };
    const dayPnl = all.reduce((a, c) => { const pv = prevOf(c); return pv ? a + (px(c) - pv) * c.qty : a; }, 0), dayBase = cur - dayPnl;
    const pnl = cur - inv, r = openRisk(), rp = acct.value ? r / acct.value : null;
    return [["inv", "Invested in all stocks", fmt.price(inv, m), `${all.length} stock${all.length === 1 ? "" : "s"}, each counted once`],
      ["cur", "Current value", fmt.price(cur, m), "at the latest price"],
      ["pnl", "Total profit", `${trSigned(pnl, m)}`, `${delta(inv ? cur / inv - 1 : null, 1)} on what is invested`],
      ["day", "Today", trSigned(dayPnl, m), `${delta(dayBase ? dayPnl / dayBase : null, 2)} since the last close`],
      ["risk", "Open risk", fmt.price(r, m), rp != null ? `${fmt.pctPlain(rp, 1)} of the account if every stop hits` : "if every stop hits"],
      ["cash", "Cash", acct.cash == null ? "—" : fmt.price(acct.cash, m), `account value ${fmt.price(acct.value, m)}`]];
  };
  /* built once, then only the numbers inside the tiles change (a live price, a patch): the tiles are never rebuilt */
  const renderMoney = () => {
    const el = $("#tr-money");
    if (!el) return;
    const figs = moneyFig();
    if (!$("[data-mk]", el)) el.innerHTML = figs.map(([k, label]) => `<div class="card tile" data-mk="${k}"><div class="label">${label}</div><div class="value"></div><div class="meta"></div></div>`).join("");
    figs.forEach(([k, , value, meta]) => { const t = $(`[data-mk="${k}"]`, el); setHtml($(".value", t), value); setHtml($(".meta", t), meta); });
    setHtml($("#tr-risk-sub"), riskSub());
  };

  const slotsCard = `<div class="card"><div class="card-head"><h2>The six slots</h2><span class="sub"><button class="btn sm" id="tr-imp">Import from recommendations</button> <button class="btn sm" id="tr-add">Record a fill</button> <button class="btn sm" id="tr-undo">Undo last fill</button></span></div><div id="tr-slots" class="slots"></div></div>`;
  const riskCard = `<div class="tr-sect" id="tr-sect-allocation"><div class="card"><div class="card-head"><h2>Where the money is</h2><span class="sub" id="tr-risk-sub">${riskSub()}</span></div>
    <div class="money"><div id="tr-donut"><div class="muted small">Loading…</div></div><div id="tr-money" class="grid g3"></div></div></div></div>`;
  /* logs, holdings and notes start folded (the choice is remembered per section) so the page opens on what matters */
  const trFold = (key, title, count, inner) => `<details class="card fold" data-fold="${key}"${store.get(`fold:${key}`, "") === "1" ? " open" : ""}><summary><h2>${title}</h2>${count != null ? chip("neutral", String(count)) : ""}</summary><div class="fold-body">${inner}</div></details>`;
  const holdCard = trFold("holdings", "All holdings", d.holdings.length, `<div class="controls"><button class="btn sm" id="tr-hadd">Add one</button> <button class="btn sm" id="tr-hmany">Add several</button> <button class="btn sm" id="tr-hup">Import a broker file</button></div>
    ${d.holdings.length ? `<div class="controls hold-filters"><label class="field"><span>Find</span><input type="search" id="tr-hq" placeholder="symbol or name" style="width:170px"></label>
      <label class="field"><span>Advice</span><select id="tr-hadv"><option value="">All</option><option value="sell">Sell / sell if</option><option value="add">Add</option><option value="hold">Hold / wait</option></select></label>
      <label class="field"><span>Result</span><select id="tr-hpl"><option value="">All</option><option value="profit">In profit</option><option value="loss">In loss</option></select></label>
      <span class="small muted" id="tr-hcount"></span></div><div id="tr-hold"></div>` : '<div class="muted small">None added. Add the shares you hold so the nightly advice covers them too.</div>'}<input type="file" id="tr-file" accept=".csv,.xlsx,.xls" class="hidden">`);

  const recordCard = '<div class="tr-sect" id="tr-sect-record"><div class="card"><div class="card-head"><h2>Record</h2></div><div class="muted small">Loading…</div></div></div>';
  const ledgerInner = () => `<div class="controls"><button class="btn sm" id="tr-cash">Add a deposit or withdrawal</button></div>
    ${d.ledger.length ? table([{ h: "Date", f: (e) => fmt.date(e.date) }, { h: "What", f: (e) => esc(e.kind) }, { h: "Amount", n: 1, f: (e) => e.adjust ? '<span class="muted">no cash</span>' : trSigned(e.amount, m) }, { h: "Note", f: (e) => esc(e.note || "") },
      { h: "", f: (e) => e.ledger_id && e.kind !== "start" ? `<button class="btn sm" data-lundo="${e.ledger_id}">Remove</button>` : "" }], d.ledger.slice().reverse()) : '<div class="muted small">Nothing yet.</div>'}`;
  const ledgerCard = trFold("ledger", "Money in and out", d.ledger.length, ledgerInner());
  const journalCard = trFold("journal", "Journal", d.journal.length, `<p class="small muted">Notes you wrote on a trade — add them on the trade's page.</p>${d.journal.length ? d.journal.map((j) =>
    `<div class="tr-jr"><span class="small muted">${trWhen(j.at)}</span> <a href="#/trades/${m}/pos/trade/${j.trade_id}">${esc(j.symbol)}</a> ${j.tag ? chip(j.tag === "plan" ? "good" : "warning", j.tag) : ""} ${esc(j.note)}</div>`).join("") : '<div class="muted small">No notes yet.</div>'}`);
  const auditInner = () => `<p class="small muted">Every entry and correction to fills and holdings; it cannot be edited.</p>${d.audit.length ? table([{ h: "When", f: (x) => trWhen(x.at) }, { h: "Row", f: (x) => `${esc(x.table)} #${x.row}` }, { h: "Field", f: (x) => x.field === "*" ? "entered" : esc(x.field) },
    { h: "Was", f: (x) => esc(x.old ?? "") }, { h: "Now", f: (x) => esc(x.new ?? "") }, { h: "Why", f: (x) => esc(x.reason || "") }], d.audit) : '<div class="muted small">No corrections.</div>'}`;
  const auditCard = trFold("audit", "Audit log", d.audit.length, auditInner());
  const exportCard = `<div class="card"><div class="card-head"><h2>Export and settings</h2></div><div class="controls">${["trades", "fills", "holdings", "advice", "ledger"].map((w) =>
    `<a class="btn sm" href="${trUrl(m, `/export?what=${w}`)}" download>${w}.csv</a>`).join("")}
    <label class="field check"><span>Mute Telegram messages</span><input type="checkbox" id="tr-mute"${acct.settings.mute ? " checked" : ""}></label>
    <label class="field"><span>Max open stocks per sector</span><input type="number" id="tr-seccap" min="1" max="${acct.slots.total}" value="${acct.settings.sector_cap ?? d.config.sector_cap ?? 2}" style="width:80px"></label>
    <span class="small muted">Exit rules version ${esc(String(d.exit_version))} · buy days: ${d.config.buys} buys from the top ${d.config.top_n} · broker ${esc(acct.broker || "")}</span></div></div>`;

  root.innerHTML = `<div id="tr-banners">${bannersHtml()}</div><div id="tr-header">${headerHtml()}</div><div class="section-gap"></div>${todayCard}<div class="section-gap"></div>${slotsCard}<div class="section-gap"></div>${curveCard}<div class="section-gap"></div>
    ${riskCard}<div class="section-gap"></div>${holdCard}<div class="section-gap"></div>${recordCard}<div class="section-gap"></div>${journalCard}<div class="section-gap"></div>${ledgerCard}<div class="section-gap"></div>${auditCard}<div class="section-gap"></div>${exportCard}`;
  renderSlots(); renderHold(); renderMoney();
  $$("details[data-fold]", root).forEach((el) => el.addEventListener("toggle", () => store.set(`fold:${el.dataset.fold}`, el.open ? "1" : "")));
  $("#tr-hold")?.addEventListener("click", (e) => {
    const th = e.target.closest("th[data-hk]");
    if (!th) return;
    hs.dir = hs.k === th.dataset.hk ? (hs.dir === "asc" ? "desc" : "asc") : (HC.find((c) => c[0] === th.dataset.hk)[2] ? "desc" : "asc");
    hs.k = th.dataset.hk; renderHold();
  });
  [["#tr-hq", "q", "input"], ["#tr-hadv", "adv", "change"], ["#tr-hpl", "pl", "change"]].forEach(([sel, key, ev]) => $(sel)?.addEventListener(ev, (e) => { hs[key] = e.target.value; renderHold(); }));
  const drawDonut = (risk) => trDonut($("#tr-donut"), risk.donut, fmt.compact(risk.donut.reduce((a, x) => a + x.value, 0)), (sl, tot) => {
    const dlg = evalDialog(), body = $("#ev-body", dlg), mem = sl.members || [];
    body.innerHTML = `<div class="card ev-card"><div class="card-head"><h2>${esc(sl.label)}</h2><span class="sub">${fmt.pctPlain(sl.value / tot, 1)} of what you hold · ${fmt.price(sl.value, m)}</span></div>
      ${mem.length ? table([{ h: "Stock", f: (x) => `${stockLink(m, x.symbol)}<div class="small muted">${esc((x.name || "").slice(0, 34))}</div>` }, { h: "", f: (x) => chip("neutral", x.kind === "trade" ? "open trade" : x.also_trade ? "holding · open trade" : "holding") },
        { h: "Value", n: 1, f: (x) => fmt.price(x.value, m), s: (x) => x.value }, { h: "In this sector", n: 1, f: (x) => fmt.pctPlain(x.value / sl.value, 0) }, { h: "Of everything", n: 1, f: (x) => fmt.pctPlain(x.value / tot, 1) }], mem) : '<div class="muted small">Cash is not a stock.</div>'}
      <p class="explain">Values are at the last close. Sector names come from the stored company data; a stock without one shows as "Sector unknown".</p></div>`;
    if (!dlg.open) dlg.showModal();
  });
  if ($("#tr-groww")) api("/api/groww/status").then((st) => {
    const b = $("#tr-groww"); if (!b) return;
    if (!st.configured) { b.title = "Groww isn't set up: add GROWW_API_KEY and GROWW_TOTP_SECRET to /opt/jineeei/.env (see the build note)."; return; }
    if (st.last) b.insertAdjacentHTML("afterend", ` <span class="small muted">${esc(st.last_line)}</span>`);
  }).catch(() => {});
  $("#tr-groww")?.addEventListener("click", async (e) => {
    const b = e.currentTarget; b.disabled = true; b.textContent = "Syncing…";
    try {
      const r = await api("/api/groww/sync", { method: "POST", headersJson: true, body: "{}" });
      toast(r.line, r.status === "ok" ? "good" : r.status === "skipped" ? "info" : "warning");
      if (r.status !== "failed" && r.status !== "skipped") reload();
      else { b.disabled = false; b.textContent = "Sync from Groww"; }
    } catch (er) { toast(er.message); b.disabled = false; b.textContent = "Sync from Groww"; }
  });
  $("#tr-runadv")?.addEventListener("click", async (e) => {
    const b = e.currentTarget; b.disabled = true; b.textContent = "Checking…";
    try {
      const r = await trPost(m, "/advice/run", {});
      const sells = r.created.filter((x) => x.action === "sell").length, holds = r.created.length - sells;
      toast(`Checked ${fmt.date(r.as_of)} close: ${sells ? `${sells} new sell advice` : "no new sell advice"}${holds ? `, ${holds} hold note${holds === 1 ? "" : "s"}` : ""}${r.skipped.length ? `; skipped ${r.skipped.map((x) => `${x.symbol} (${x.reason})`).join(", ")}` : ""}.`, sells ? "warning" : "good");
      reload();
    } catch (er) { toast(er.message); b.disabled = false; b.textContent = "Check exit rules now"; }
  });
  const drawCurve = (cv) => {
    const host = $("#tr-curve");
    if (!host) return;
    host.innerHTML = "";
    if (!(cv.dates || []).length || cv.dates.length < 2) { host.innerHTML = '<div class="muted small">The curve starts after the first full session with money in the account.</div>'; return; }
    const ser = Object.keys(cv.series || {}).map((k) => { const [nm, col] = TR_SERIES[k] || (k === "index" ? [cv.index_name || "Index", "--axis"] : [`Shadow: ${k.replace(/^shadow_/, "")}`, "--s4"]); return { name: nm, color: cssVar(col), values: cv.series[k] }; });
    lineChart(host, { dates: cv.dates, series: ser, height: 240, yFmt: (v) => v == null ? "—" : v.toFixed(1), baseline: 100 });
  };
  const drawTax = (t) => {
    const host = $("#tr-tax");
    if (host) host.innerHTML = !t ? "" : `<h4>India tax view (estimate, this financial year)</h4><p class="small">Short-term gains ${trSigned(t.st_gain, m)} (${fmt.pctPlain(t.short_rate, 1)}) · long-term gains ${trSigned(t.lt_gain, m)} (${fmt.pctPlain(t.long_rate, 1)} above the yearly exemption) · estimated tax ${fmt.price(t.est_tax, m)}. Not tax advice; confirm with a CA.</p>`;
  };
  const drawRecord = (r) => {
    const host = $("#tr-sect-record");
    if (!host) return;
    d.verdict = r.verdict; renderHeader();
    const rd = { ...d, exit_policy: r.exit_policy, record: r.record, verdict: r.verdict, exit_version: r.exit_version };
    host.innerHTML = trExitPolicyCard(rd, m) + '<div class="section-gap"></div>' + trAdviceCard() + '<div class="section-gap"></div>' + trRecordCard(rd, m);
    trAdviceLoad($("#adv-sc"), m);
    onExitReview(host, m, route);
    lz.tax.loaded = false; lz.tax.stale = false; bindSection("tax"); // the tax paragraph sits inside the Record card: it was just replaced
  };

  /* Lazy sections: loaded after the first paint, only when on screen (IntersectionObserver); after a write they are marked stale and refreshed
     a few seconds later, each on its own and only if visible, with a "refreshing…" hint on the section (CSS) and no page spinner. */
  const lz = {
    chart: { host: "#tr-sect-chart", draw: (r) => drawCurve(r.curve) },
    allocation: { host: "#tr-sect-allocation", draw: (r) => drawDonut(r.risk) },
    record: { host: "#tr-sect-record", draw: drawRecord },
    tax: { host: "#tr-tax", draw: (r) => drawTax(r.tax) },
  };
  Object.entries(lz).forEach(([k, x]) => Object.assign(x, { name: k, loaded: false, stale: false, busy: false, vis: false, gen: 0, timer: null, seen: null }));
  const lzEl = (x) => $(x.host);
  const fire = async (x) => {
    if (x.busy) return;
    const el = lzEl(x);
    if (!el) return;
    x.busy = true;
    const gen = x.gen;
    try {
      const r = await api(trUrl(m, `/section/${x.name}`), { nocache: true, quiet: true });
      if (!lzEl(x)) return;
      x.draw(r);
      x.loaded = true; x.stale = gen !== x.gen; // a write during the fetch: this answer may predate it
    } catch { x.stale = false; /* the old content stays; no spinner, no error on the page */ }
    finally { x.busy = false; const e2 = lzEl(x); if (e2) e2.classList.toggle("tr-stale", x.stale); if (x.stale && x.vis) later(x, 1500); }
  };
  const later = (x, ms) => { clearTimeout(x.timer); x.timer = setTimeout(() => { x.timer = null; if (x.vis) fire(x); }, ms); pageTimers.push(x.timer); };
  const io = new IntersectionObserver((entries) => entries.forEach((e) => {
    const x = Object.values(lz).find((v) => lzEl(v) === e.target);
    if (!x) return;
    x.vis = e.isIntersecting;
    if (x.vis && (!x.loaded || x.stale) && !x.timer) fire(x);
  }), { rootMargin: "300px" });
  const bindSection = (name) => { const x = lz[name], el = lzEl(x); if (x.seen && x.seen !== el) io.unobserve(x.seen); x.seen = el; if (el) io.observe(el); };
  const markStale = (names) => (names || []).forEach((n, i) => {
    const x = lz[n];
    if (!x || !x.loaded) return; // not loaded yet: it will load fresh when it comes into view
    x.stale = true; x.gen++;
    const el = lzEl(x); if (el) el.classList.add("tr-stale");
    later(x, 3000 + i * 700);
  });
  Object.keys(lz).filter((k) => k !== "tax").forEach(bindSection);

  /* The patch after a write: replace that stock's cards and advice rows, update the header tiles, toast. No page re-render, no scroll jump. */
  const renderHeader = () => { setHtml($("#tr-header"), headerHtml()); setHtml($("#tr-banners"), bannersHtml()); };
  const renderToday = () => { const t = todayRows(); setHtml($("#tr-today-list"), t.html); setHtml($("#tr-today-count"), todayCount(t.n)); };
  const foldCount = (key, n) => setHtml($(`[data-fold="${key}"] summary .chip`), String(n));
  const renderFolds = (p) => {
    foldCount("holdings", d.holdings.length);
    if (p.ledger) { setHtml($('[data-fold="ledger"] .fold-body'), ledgerInner()); foldCount("ledger", d.ledger.length); }
    if (p.audit) { setHtml($('[data-fold="audit"] .fold-body'), auditInner()); foldCount("audit", d.audit.length); }
  };
  const upsertCards = (list, fresh, sym) => {
    const out = [], seen = new Set();
    list.forEach((c) => { if (c.symbol !== sym) { out.push(c); return; } const n = fresh.find((x) => x.id === c.id); if (n) { out.push(n); seen.add(n.id); } });
    fresh.forEach((n) => { if (!seen.has(n.id)) out.push(n); });
    return out;
  };
  const applyPatch = (p) => {
    if (p.symbol) {
      const hadHoldings = d.holdings.length > 0;
      d.cards = upsertCards(d.cards, p.trades, p.symbol);
      d.holdings = upsertCards(d.holdings, p.holdings, p.symbol);
      d.advice = d.advice.filter((a) => a.symbol !== p.symbol).concat(p.advice);
      window.__trCards = [...d.cards, ...d.holdings];
      if (hadHoldings !== d.holdings.length > 0) { reload(); return; } // the first holding changes the card's layout: the one case that redraws
    }
    if (p.header) { Object.assign(acct, p.header.account); d.verdict = p.header.verdict; }
    if (p.ledger) d.ledger = p.ledger;
    if (p.audit) d.audit = p.audit;
    renderHeader(); renderToday(); patchSlots(); renderHold(); renderMoney(); renderFolds(p);
    markStale(p.stale);
  };
  const doneText = (x) => {
    if (!x) return "";
    const q = (v) => fmt.qty(v);
    if (x.kind === "fill") return `${x.side === "sell" ? "Sold" : "Bought"} ${q(x.qty)} ${x.symbol} at ${fmt.price(x.price, m)}`;
    if (x.kind === "holding_trade") return `${x.side === "sell" ? "Sold" : "Bought"} ${q(x.qty)} ${x.symbol} at ${fmt.price(x.price, m)}. ${x.left ? `${q(x.left)} left` : "Closed"}`;
    if (x.kind === "undo") return `Last fill removed${x.symbol ? `: ${x.symbol} updated` : ""}`;
    if (x.kind === "adjust") return `${x.symbol} set to ${q(x.qty)} @ ${fmt.price(x.price, m)}`;
    if (x.kind === "undo_adjust") return `Update undone: ${x.symbol} is back to its previous numbers`;
    if (x.kind === "groww_choice") return x.choice === "groww" ? `${x.symbol}: now Groww's numbers` : `${x.symbol}: keeping your numbers`;
    if (x.kind === "advice") return x.state === "undone" ? "Advice is open again" : "Marked as ignored. The record keeps what happened next";
    if (x.kind === "cash") return "Saved";
    if (x.kind === "cash_removed") return "Removed";
    if (x.kind === "holding") return `Added ${x.symbol}`;
    return "";
  };
  /* what every write calls with its response: patch the page in place; without a patch (the server could not build one) reload as before */
  const afterWrite = (r) => {
    const p = r && r.patch;
    if (!p) { reload(); return; }
    applyPatch(p);
    const msg = doneText(p.done), u = p.done && p.done.undo;
    if (!msg) return;
    if (u) toastAction(`${msg} ·`, "good", "undo", async () => { afterWrite(await trPost(m, u.path, u.body || {})); });
    else toast(`${msg}.`, "good");
  };
  window.__trApply = applyPatch; window.__trAfter = (r) => afterWrite(r);
  const inlineErr = (btn, msg) => {
    let e = btn.parentElement.querySelector(".tr-inline-err");
    if (!e) { e = document.createElement("span"); e.className = "tr-inline-err small"; btn.parentElement.appendChild(e); }
    e.textContent = msg;
  };
  /* a button that saves: disabled while it runs; a failure is written next to it and nothing else changes */
  const saveWith = async (btn, fn) => {
    const label = btn.textContent; btn.disabled = true; btn.textContent = "Saving…";
    btn.parentElement.querySelector(".tr-inline-err")?.remove();
    try { afterWrite(await fn()); } catch (e) { inlineErr(btn, e.message); } finally { btn.disabled = false; btn.textContent = label; }
  };
  /* live prices: only the numbers move (price, day change, profit, the ladder's "now", the totals); no card is rebuilt */
  const swapLive = (el, html) => {
    const tmp = document.createElement("div");
    tmp.innerHTML = el.tagName === "TR" ? `<table><tbody>${html}</tbody></table>` : html;
    $$("[data-lv]", el).forEach((t) => { const n = $(`[data-lv="${t.dataset.lv}"]`, tmp); if (n && t.innerHTML !== n.innerHTML) t.innerHTML = n.innerHTML; });
  };
  const liveUpdate = () => {
    d.cards.forEach((c) => { const el = $(`#tr-slots [data-tid="${c.id}"]`); if (el) swapLive(el, slotTile(c)); });
    const rowsOn = [];
    d.holdings.forEach((h) => { const tr = $(`#tr-hold tr[data-hid="${h.id}"]`); if (tr) { rowsOn.push(h); swapLive(tr, holdRowTr(h)); } });
    const ft = $("#tr-hold tfoot tr");
    if (ft) swapLive(ft, `<tr>${holdFoot(rowsOn)}</tr>`);
    renderMoney();
  };

  /* actions */
  const knownSyms = () => [...new Set([...symbolsAll(), ...(bd ? (bd.choice?.symbols || []) : [])])];
  const reload = () => route();
  $("#tr-add").addEventListener("click", async () => { const r = await trFillDialog(m, {}, knownSyms()); if (r) afterWrite(r); });
  $("#tr-imp").addEventListener("click", async () => {
    let r;
    try { r = await api(trUrl(m, "/buy-day")); } catch (e) { toast(e.message); return; }
    let b = r.buy_day;
    // The list is normally built the evening before a buy day. Build it now from the newest model run when there is none,
    // when the one found is for a buy day that already opened (frozen from an older run), or when it waits for a run that hasn't happened.
    if (!b || b.locked || (b.run_info || {}).stale_signal) {
      try { b = await trPost(m, "/buy-day/build", { latest: true }); toast(`Built the list from the latest model run (${fmt.date(b.signal_date)} close).`, "good"); }
      catch (e) { if (!b) { toast(e.message); return; } }
    }
    if (!(b.top || []).length) { toast("The recommended list has no eligible stock right now (Evaluator red, already held, cooldown, sector limit or too expensive for a slot).", "warning"); return; }
    const c = await trPickRecommended(m, b);
    if (!c) return;
    const fr = await trFillDialog(m, { symbol: c.symbol, side: "buy", qty: c.qty || "", price: c.close || "", buy_day_id: b.id, origin: "system", intro: `${esc(c.symbol)} ${c.wildcard ? "is the new-listing wildcard (an untested lane, tracked on paper whether you buy it or not)" : `is #${c.top_rank ?? 1} on the recommended list`}. The quantity and price are suggestions (the list's close): enter what you actually got.` }, knownSyms());
    if (fr) afterWrite(fr);
  });
  $("#tr-undo").addEventListener("click", (e) => {
    if (!window.confirm("Remove the fill you entered most recently? The correction is kept in the audit log.")) return;
    saveWith(e.currentTarget, () => trPost(m, "/fills/undo"));
  });
  /* the Today rows are rebuilt after a write, so their buttons are handled from the list */
  $("#tr-today-list").addEventListener("click", async (e) => {
    const sell = e.target.closest("[data-sell]"), ign = e.target.closest("[data-ignore]");
    if (sell) {
      const adv = d.advice.find((x) => x.id === +sell.dataset.sell), c = [...d.cards, ...d.holdings].find((x) => x.symbol === adv.symbol);
      if (adv.kind === "holding") { toast("Selling an existing holding: reduce its quantity on the holding's page (Edit) after you sell at the broker."); location.hash = `#/trades/${m}/pos/holding/${adv.holding_id}`; return; }
      const r = await trFillDialog(m, { symbol: adv.symbol, side: "sell", qty: adv.qty_left, price: c ? px(c) : "", advice_id: adv.id, intro: `${esc(trRule(adv.rule))}: ${esc(adv.headline)}` }, knownSyms());
      if (r) afterWrite(r);
    } else if (ign) {
      const id = +ign.dataset.ignore, why = $(`[data-why="${id}"]`, root).value;
      saveWith(ign, () => trPost(m, `/advice/${id}`, { state: "ignored", reason: why }));
    }
  });
  /* the ledger is rebuilt after a cash write: delegated too */
  root.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-lundo]");
    if (!btn) return;
    if (!window.confirm("Remove this entry from the money ledger?")) return;
    saveWith(btn, () => trPost(m, `/cash/${btn.dataset.lundo}/delete`, { reason: "removed on the Trades page" }));
  });
  root.addEventListener("click", async (e) => {
    if (!e.target.closest("#tr-cash")) return;
    const v = await trDialog({ title: "Money in or out", fields: [{ name: "kind", label: "What", type: "select", options: [["deposit", "Deposit"], ["withdrawal", "Withdrawal"], ["dividend", "Dividend"], ["fee", "Other fee"], ["adjustment", "Adjustment"]] },
      { name: "amount", label: `Amount (${m === "IN" ? "₹" : "$"}, positive)`, type: "number", step: "any", required: true }, { name: "on", label: "Date", type: "date", value: new Date().toISOString().slice(0, 10) }, { name: "note", label: "Note" }],
      /* the server applies the sign (a withdrawal or fee goes out); only an adjustment may be negative */
      onSubmit: (x) => trPost(m, "/cash", { kind: x.kind, amount: x.kind === "adjustment" ? +x.amount : Math.abs(+x.amount), on: x.on || null, note: x.note || null }) });
    if (v) afterWrite(v._result);
  });
  $("#tr-seccap").addEventListener("change", async (e) => {
    const v = Math.max(1, Math.round(+e.target.value || 0));
    try { await trPost(m, "/account", { settings: { sector_cap: v } }); toast(`Sector limit set to ${v}. It applies to the next list and the next choice.`, "good"); } catch (er) { toast(er.message); }
  });
  $("#tr-mute").addEventListener("change", async (e) => { try { await trPost(m, "/account", { settings: { mute: e.target.checked } }); toast(e.target.checked ? "Telegram messages muted." : "Telegram messages on.", "good"); } catch (er) { toast(er.message); } });
  $("#tr-hadd").addEventListener("click", async () => {
    const v = await trDialog({ title: "Add a share you already own", intro: "Advice starts from the close of the day you add it, not from your average price.", fields: [
      { name: "symbol", label: "Stock", symbols: m }, { name: "qty", label: "Quantity", type: "number", step: "any", required: true },
      { name: "avg_price", label: "Your average buy price", type: "number", step: "any", required: true }, { name: "buy_date", label: "Buy date (for the India tax hold; blank if unsure)", type: "date" }], market: m,
      onSubmit: (x) => trPost(m, "/holdings", { symbol: x.symbol.toUpperCase(), qty: +x.qty, avg_price: +x.avg_price, buy_date: x.buy_date || null }) });
    if (v) afterWrite(v._result);
  });
  /* Buy / Sell on a holding row: a purchase re-averages the price, a sale reduces the quantity (all of it closes the holding) */
  $("#tr-hold")?.addEventListener("click", async (e) => {
    const gw = e.target.closest("[data-gw]"), up = e.target.closest("[data-hupd]");
    if (gw) { saveWith(gw, () => trPost(m, `/adjust/${gw.dataset.aid}/groww`, { choice: gw.dataset.gw })); return; }
    if (up) {
      const h = d.holdings.find((x) => x.id === +up.dataset.hupd);
      if (!h) return;
      const r = await trFillDialog(m, { symbol: h.symbol, side: "update", target: "holding" }, knownSyms());
      if (r) afterWrite(r);
      return;
    }
    const b = e.target.closest("[data-hbuy], [data-hsell]");
    if (!b) return;
    const sell = b.hasAttribute("data-hsell"), h = d.holdings.find((x) => x.id === +(b.dataset.hbuy || b.dataset.hsell));
    if (!h) return;
    const v = await trDialog({ title: `${sell ? "Sell" : "Buy"} ${h.symbol}`, intro: sell
      ? `You hold <b>${fmt.qty(h.qty)}</b> at an average of ${fmt.price(h.entry, m)}. Record what you sold at your broker; selling all closes this holding. Existing holdings are outside the test budget, so cash is not changed.`
      : `You hold <b>${fmt.qty(h.qty)}</b> at an average of ${fmt.price(h.entry, m)}. Record what you bought at your broker: the average price becomes the weighted average. Existing holdings are outside the test budget, so cash is not changed.`,
      fields: [{ name: "qty", label: sell ? "Quantity sold" : "Quantity bought", type: "number", step: "any", required: true, value: sell ? String(h.qty) : "" },
        { name: "price", label: sell ? "Sell price" : "Buy price", type: "number", step: "any", required: true, value: String(+px(h).toFixed(2)) }],
      submit: sell ? "Record sale" : "Record purchase", danger: sell, market: m,
      onSubmit: (x) => trPost(m, `/holdings/${h.id}/trade`, { side: sell ? "sell" : "buy", qty: +x.qty, price: +x.price }) });
    if (v) afterWrite(v._result);
  });
  $("#tr-hmany").addEventListener("click", async () => {
    let text = "";
    for (;;) { // one line per share: SYMBOL quantity average-price [buy date]; lines that don't read are shown and the box reopens
      const v = await trDialog({ title: "Add several shares you already own", intro: "One share per line: <b>SYMBOL quantity average-price</b>, and optionally a buy date (2026-10-01, 2026-10-1 or 1/10/2026, day first) for the India tax hold. Spaces, commas or tabs between the parts; you can paste from a sheet. Advice starts from the close of the day you add them.", fields: [
        { name: "lines", label: "Your shares", type: "textarea", rows: 10, value: text, placeholder: "RELIANCE 10 2450.5\nTCS, 5, 3900, 2024-02-14\nINFY\t20\t1500" }], market: m, submit: "Add them" });
      if (!v) return;
      text = v.lines;
      const rows = [], bad = [];
      text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).forEach((l) => {
        const parts = l.split(/[\s,;\t]+/).filter(Boolean), num = (x) => +String(x ?? "").replace(/[₹$,]/g, "");
        const [sym, q, a, dte] = parts;
        const pad = (x) => String(x).padStart(2, "0"), dm = dte && (dte.match(/^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$/) || dte.match(/^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$/));
        const iso = !dm ? null : dm[1].length === 4 ? `${dm[1]}-${pad(dm[2])}-${pad(dm[3])}` : `${dm[3]}-${pad(dm[2])}-${pad(dm[1])}`; // 2026-10-1, 1/10/2026 (day first)
        const okDate = !dte || (iso && !isNaN(new Date(iso)) && new Date(iso).toISOString().slice(0, 10) === iso);
        if (parts.length >= 3 && /^[A-Za-z0-9&.\-^]+$/.test(sym) && num(q) > 0 && num(a) > 0 && okDate) rows.push({ symbol: sym.toUpperCase(), qty: num(q), avg_price: num(a), buy_date: iso });
        else bad.push(l);
      });
      if (bad.length) { toast(`Can't read ${bad.length} line${bad.length === 1 ? "" : "s"}: ${bad.slice(0, 3).join(" | ")}${bad.length > 3 ? " …" : ""}`, "warning"); continue; }
      if (!rows.length) { toast("Nothing to add yet."); continue; }
      try {
        const r = await trPost(m, "/holdings/import", { rows });
        toast(`Added ${r.added.length}${r.failed.length ? `, ${r.failed.length} failed: ${r.failed.map((f) => `${f.symbol} (${f.error})`).join(", ")}` : ""}.`, r.failed.length ? "warning" : "good");
        reload(); return;
      } catch (e) { toast(e.message); }
    }
  });
  $("#tr-hup").addEventListener("click", () => $("#tr-file").click());
  $("#tr-file").addEventListener("change", (e) => trImport(m, e.target.files[0], reload));

  /* live prices */
  const poll = async () => {
    if (!symbolsAll().length) return;
    try {
      const r = await api(trUrl(m, `/prices?symbols=${encodeURIComponent([...new Set(symbolsAll())].join(","))}`));
      Object.assign(live, r.prices); liveUpdate();
      if (!r.hours.open && pageTimers.length) { clearTimers(); }
    } catch { /* keep the last prices on screen */ }
  };
  if (d.hours.open) { poll(); pageTimers.push(setInterval(poll, (m === "IN" ? 60 : 120) * 1000)); }
}

/** First visit: the account does not exist yet. */
function trSetup(root, m, d) {
  const df = d.defaults;
  root.innerHTML = `<div class="card"><div class="card-head"><h2>Set up the ${m === "IN" ? "India" : "US"} test account</h2></div>
    <p class="explain">This is a small account of real money, kept apart from everything else, so the system's picks can be judged by what actually happened — fees included. Nothing here places an order: you trade at ${m === "IN" ? "Groww" : "INDmoney"} and enter the fills.</p>
    <form id="tr-setup" class="controls"><label class="field"><span>Start capital (${m === "IN" ? "₹" : "$"})</span><input type="number" name="start_capital" value="${df.start_capital}" step="any" min="1"></label>
      <label class="field"><span>Slots</span><input type="number" name="slots" value="${df.slots}" min="1" max="50"></label>
      <label class="field"><span>Money per slot</span><input type="number" name="slot_size" value="${df.slot_size}" step="any" min="1"></label>
      <label class="field"><span>Broker</span><input type="text" name="broker" value="${esc(df.broker || "")}"></label>
      <button class="btn primary" type="submit">Create the account</button></form></div>`;
  $("#tr-setup").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    try { await trPost(m, "/account", { start_capital: +f.get("start_capital"), slots: +f.get("slots"), slot_size: +f.get("slot_size"), broker: f.get("broker") || null }); route(); } catch (er) { toast(er.message); }
  });
}

/** Broker file → preview → import. */
async function trImport(m, file, done) {
  if (!file) return;
  const b64 = await new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(String(r.result).split(",")[1] || ""); r.onerror = rej; r.readAsDataURL(file); });
  let p;
  try { p = await trPost(m, "/holdings/parse", { filename: file.name, content: b64 }); } catch (e) { toast(e.message); return; }
  if (!p.ok) { toast(p.reason || "Couldn't read that file."); return; }
  const rows = p.rows.filter((r) => r.symbol);
  const miss = p.rows.filter((r) => !r.symbol);
  const v = await trDialog({ title: `Import ${rows.length} holding${rows.length === 1 ? "" : "s"}`, intro: `${rows.map((r) => `${esc(r.symbol)} ${fmt.qty(r.qty)} @ ${fmt.price(r.avg_price, m)}`).join("<br>")}${miss.length ? `<br><b>Skipped (no matching stock):</b> ${miss.map((r) => esc(r.name)).join(", ")}` : ""}`, fields: [], submit: "Import" });
  if (!v) return;
  try {
    const r = await trPost(m, "/holdings/import", { rows: rows.map((x) => ({ symbol: x.symbol, qty: x.qty, avg_price: x.avg_price, buy_date: x.buy_date })) });
    toast(`Added ${r.added.length}${r.failed.length ? `, ${r.failed.length} failed: ${r.failed.map((f) => f.symbol).join(", ")}` : ""}.`, r.failed.length ? "warning" : "good"); done();
  } catch (e) { toast(e.message); }
}

/** The exit policy: what the market runs, v0 against the p_hold shadow on the same picks, and the 30-trade review (you approve). */
function trExitPolicyCard(d, m) {
  const x = d.exit_policy, c = d.record?.exit_compare, tn = d.record?.tied_now;
  if (!x) return "";
  const h = x.p_hold;
  const guard = [h.red_exit ? "Evaluator red / bad news" : "", h.weak_quarters_exit ? "two weak quarters in a row" : ""].filter(Boolean).join(" · ") || "none";
  const sell = `sell at +${fmt.pctPlain(h.gain, 0)}${h.use_v0_target ? " or the v0 first target (the lower)" : ""}, no price stop, at most ${h.months} months; guard: ${guard}`;
  const side = (name, s) => !s || !s.n ? "" : `<tr><td><b>${esc(name)}</b></td><td class="num">${fmt.num(s.n)}<div class="small muted">${s.closed} closed · ${s.open} open</div></td>
    <td class="num">${delta(s.avg_all, 2)}<div class="small muted">closed ${s.avg_closed == null ? "—" : delta(s.avg_closed, 2)}${s.win_closed == null ? "" : " · won " + fmt.pctPlain(s.win_closed, 0)}</div></td>
    <td class="num">${s.monthly == null ? "—" : delta(s.monthly, 2)}<div class="small muted">profit ${trSigned(s.pnl, m)}</div></td>
    <td class="num">${s.days.toFixed(0)}</td>
    <td class="num">${s.under_avg.toFixed(1)} sessions<div class="small muted">${fmt.pctPlain(s.under_share, 0)} of the time · worst ${s.under_worst}</div></td>
    <td class="num">${fmt.compact(s.tied)} × months<div class="small muted">open now ${fmt.price(s.open_tied, m)}${s.open_under_n ? `, ${s.open_under_n} under water (${fmt.price(s.open_under_tied, m)})` : ""}</div></td></tr>`;
  const tbl = c && (c.live.n || c.hold.n) ? `<div class="tbl-wrap"><table><thead><tr><th>Exit policy</th><th class="num">Picks</th><th class="num">Average trade</th><th class="num">Per month of money tied up</th><th class="num">Days held</th><th class="num">Time under water</th><th class="num">Money tied up</th></tr></thead>
    <tbody>${side(`${c.live_policy} (the account runs this)`, c.live)}${side("p_hold (shadow, same picks and entries)", c.hold)}</tbody></table></div>
    <p class="small muted">${fmt.num(c.pairs)} top-list picks from the frozen buy-day lists, bought the same way (the approved entry plan when there is one), costs of the account. Every pick counts, an open one at the last close, so a policy that sits on losers shows up here. ${c.closed_hold} closed p_hold trades · review after every ${c.review_every} (${c.progress} / ${c.review_every} to the next).</p>` : `<p class="small muted">${x.shadow ? "The p_hold shadow is saved with the next buy day's list; the comparison appears when its picks have been bought." : "No p_hold shadow runs for this market (config/exits.toml [" + m + ".p_hold] shadow)."}</p>`;
  const open = (x.reviews || []).filter((r) => r.state === "open").map((r) => `<div class="tr-act" data-xrev="${r.id}"><div>${chip("warning", "Review proposal")} <b>${esc(r.current_policy)}</b> → <b>${esc(r.proposed_policy)}</b>
    <div class="small">${esc(r.summary)}</div><div class="small muted">Proposal only: nothing changes until you approve and edit the config. Review #${r.id}, after ${r.closed} closed trades.</div></div>
    <div class="tr-act-btns"><input type="text" data-xrev-note="${r.id}" maxlength="500" placeholder="note (needed to dismiss)" style="width:220px" aria-label="Note">
    <button class="btn sm primary" data-xrev-go="approve" data-xrev-id="${r.id}">Approve</button><button class="btn sm" data-xrev-go="dismiss" data-xrev-id="${r.id}">Dismiss</button></div></div>`).join("");
  const past = (x.reviews || []).filter((r) => r.state !== "open").slice(0, 4).map((r) => `<div class="small"><span class="muted">${esc(fmt.date(String(r.at).slice(0, 10)))}</span> ${chip(r.state === "approved" ? "good" : "neutral", r.state)} ${esc(r.summary)}${r.decision_note ? ` <span class="muted">Owner: ${esc(r.decision_note)}</span>` : ""}${r.state === "approved" ? ` <b>To switch: ${esc(x.edit)}</b>` : ""}</div>`).join("");
  const tied = tn && tn.n ? `<p class="small">Open system trades: ${fmt.price(tn.tied, m)} tied up in ${tn.n}${tn.under_n ? `, ${tn.under_n} under the buy price now (${fmt.price(tn.under_tied, m)})` : ""}${tn.longest_days != null ? `, the longest held ${tn.longest_days} sessions` : ""}.</p>` : "";
  return `<div class="card" id="xpol-card"><div class="card-head"><h2>Exit policy · ${esc(x.policy)}</h2><span class="sub">version ${x.version} · p_hold: ${esc(sell)}</span></div>
    ${open ? `<div class="banner warning slim"><div class="ico">!</div><div class="grow"><b>${x.reviews.filter((r) => r.state === "open").length} exit policy proposal waiting for you</b></div></div>${open}` : ""}
    ${tbl}${tied}${past}
    <p class="explain">The account keeps the <b>${esc(x.policy)}</b> exits. The p_hold shadow tests, on the same picks, holding until a profit instead of selling at a stop; it also shows how long each is under water and how much money it ties up. After ${x.review.every_closed} closed shadow trades the review proposes a switch if p_hold earns more per month of money tied up; you approve it here, then the market changes when <span class="mono">config/exits.toml</span> is edited (${esc(x.edit)}).</p></div>`;
}
function onExitReview(root, m, redraw) {
  $$("[data-xrev-go]", root).forEach((b) => b.addEventListener("click", async () => {
    const id = b.dataset.xrevId, note = ($(`[data-xrev-note="${id}"]`, root).value || "").trim();
    if (b.dataset.xrevGo === "dismiss" && !note) { toast("Say why you dismiss it: the note is kept with the review.", "warning"); return; }
    b.disabled = true;
    try {
      const r = await api(`/api/trades/${m}/exit-review/${id}`, { method: "POST", headersJson: true, body: JSON.stringify({ decision: b.dataset.xrevGo, note }) });
      if (b.dataset.xrevGo === "approve") { toast(`Recorded. ${r.edit || ""}`, "good"); } else toast("Proposal dismissed", "good");
      redraw();
    } catch (e) { b.disabled = false; toast(e.message); }
  }));
}

/** Record: system vs skipped vs mine vs shadows vs plan vs index; spec section 12. */
/** Advice scorecard: what the price did after every exit advice (5 / 10 / 20 sessions), following it vs not following it, per rule. Loaded on its own. */
function trAdviceCard() {
  return `<div class="card" id="adv-sc"><div class="card-head"><h2>Advice scorecard</h2><span class="sub">what the price did after each exit advice</span></div><div class="muted small">Loading…</div></div>`;
}
const advScore = {};  // market -> {c: stored scorecard} | {err: text}; a redraw (price refresh, route) draws from here and is never cancelled
const advScoreLoading = new Set();
function trAdviceLoad(el, m) {
  if (!el) return;
  const have = advScore[m];
  if (have) trAdviceDraw(el, m, have);
  if (advScoreLoading.has(m)) return;
  advScoreLoading.add(m);
  // global: true = not tied to the page epoch, so a redraw cannot cancel it; the result goes into whichever #adv-sc is on screen now
  api(`/api/trades/${m}/advice-scorecard`, { global: true })
    .then((c) => { advScore[m] = { c }; }, (e) => { advScore[m] = have || { err: (e && e.message) || "The scorecard could not be loaded." }; })
    .finally(() => { advScoreLoading.delete(m); const cur = $("#adv-sc"); if (cur) trAdviceDraw(cur, m, advScore[m]); });
}
function trAdviceDraw(el, m, st) {
  if (st.err) { el.innerHTML = `<div class="card-head"><h2>Advice scorecard</h2></div><div class="muted small">${esc(st.err)}</div>`; return; }
  const c = st.c;
  const hz = c.horizons || [];
  const cell = (a) => !a || !a.n ? `<span class="muted">${a && a.pending ? `${a.pending} pending` : "—"}</span>` : `${delta(a.gain, 2)}<div class="small muted">n=${a.n}${a.pending ? ` · ${a.pending} pending` : ""} · helped ${fmt.pctPlain(a.helped, 0)}</div>`;
  const cols = [{ h: "Rule", f: (r) => `<b>${esc(r.name)}</b><div class="small muted">${esc(r.action)} · ${r.n} given</div>` }]
    .concat(hz.map((n) => ({ h: `After ${n} sessions`, n: 1, f: (r) => cell((r.h || {})[n]), s: (r) => (((r.h || {})[n]) || {}).gain })));
  const tot = [{ name: "All advice", action: "", n: c.advice, h: c.total.h }, { name: "Sell advice only", action: "sell", n: c.sell_advice, h: c.sells.h }];
  const rec = c.recent || [];
  const recCols = [{ h: "Advice", f: (x) => fmt.date(x.date) }, { h: "Stock", f: (x) => stockLink(m, x.symbol) }, { h: "Rule", f: (x) => `${esc(x.rule)} <span class="small muted">${esc(x.action)}</span>` },
    { h: "Next open", n: 1, f: (x) => x.next_open == null ? "—" : fmt.price(x.next_open, m) }]
    .concat(hz.map((n) => ({ h: `${n}: following vs not`, n: 1, f: (x) => { const a = (x.h || {})[n]; return a ? `${delta(a.followed, 1)} vs ${delta(a.not_followed, 1)}` : '<span class="muted">pending</span>'; } })));
  el.innerHTML = `<div class="card-head"><h2>Advice scorecard</h2><span class="sub">${c.advice} advice (${c.sell_advice} sell) · as of ${esc(fmt.date(c.as_of))} · stored ${esc((c.computed_at || "").replace("T", " ").slice(0, 16))}</span></div>
    ${c.follow && c.follow.base ? `<p class="small">Sell advice followed: ${fmt.pctPlain(c.follow.rate, 0)} (${c.follow.states.done} done, ${c.follow.states.partly} partly, ${c.follow.states.ignored} ignored, ${c.follow.states.open} still open and not followed${c.follow.states.superseded ? `; ${c.follow.states.superseded} replaced by newer advice are left out` : ""}).</p>` : ""}
    ${c.advice < c.warn_below ? `<div class="banner warning slim"><div class="ico">!</div><div class="grow">Only ${c.advice} advice so far: too few to judge a rule.</div></div>` : ""}
    ${c.advice ? table(cols, c.rules.concat(tot), "No advice yet.") : '<div class="muted small">No advice yet.</div>'}
    <p class="small muted">Gain = what following the advice earned minus what not following it earned, over the stated sessions after the next open (sell cost ${fmt.pctPlain(c.sell_cost_leg, 2)} on a sale). ${esc(c.note)}</p>
    ${rec.length ? `<details class="fold"><summary><h3>Last ${rec.length} advice</h3></summary>${table(recCols, rec)}</details>` : ""}`;
}

function trRecordCard(d, m) {
  const r = d.record;
  if (!r) return `<div class="card"><div class="card-head"><h2>Record</h2></div><div class="muted small">Comparisons with the plan, the skipped picks and the index appear once the account has trades.</div></div>`;
  const warn = (r.warnings || []).map((w) => `<div class="banner warning slim"><div class="ico">!</div><div class="grow">${esc(w)}</div></div>`).join("");
  const grp = (x) => `<b>${esc(x.label)}</b>${x.note ? `<div class="small muted">${esc(x.note)}</div>` : ""}`;
  const cols = (first) => [
    { h: first, f: grp },
    { h: "Closed", n: 1, f: (x) => `${fmt.num(x.n)}${x.open ? `<div class="small muted">${x.open} open</div>` : ""}` },
    { h: "Average", n: 1, f: (x) => x.avg == null ? "—" : delta(x.avg, 2), s: (x) => x.avg },
    { h: "Median", n: 1, f: (x) => x.median == null ? "—" : delta(x.median, 2), s: (x) => x.median },
    { h: "Won", n: 1, f: (x) => x.hit == null ? "—" : fmt.pctPlain(x.hit, 0), s: (x) => x.hit },
    { h: "Profit", n: 1, f: (x) => x.pnl == null ? "—" : trSigned(x.pnl, m), s: (x) => x.pnl },
    { h: "Days held", n: 1, f: (x) => x.days == null ? "—" : x.days.toFixed(0), s: (x) => x.days },
    { h: "Under water", n: 1, f: (x) => x.under_avg == null ? "—" : `${x.under_avg.toFixed(1)} sessions<div class="small muted">${fmt.pctPlain(x.under_share, 0)} of the time · worst ${x.under_worst}</div>`, s: (x) => x.under_avg },
    { h: "Money tied up", n: 1, f: (x) => x.tied == null ? "—" : `${fmt.compact(x.tied)} × months<div class="small muted">${x.monthly == null ? "" : delta(x.monthly, 2) + " a month"}</div>`, s: (x) => x.tied },
  ];
  const rows = r.rows || [];
  const mx = Math.max(0.0001, ...rows.map((x) => Math.abs(x.avg || 0)));
  const bars = rows.filter((x) => x.avg != null).map((x) => `<div class="rec-row"><div class="rec-lab small">${esc(x.label)}</div><div class="rec-track"><div class="rec-bar ${x.avg >= 0 ? "pos" : "neg"}" style="width:${Math.max(2, Math.round(Math.abs(x.avg) / mx * 100))}%"></div></div><div class="rec-val small">${delta(x.avg, 2)} <span class="muted">n=${x.n}</span></div></div>`).join("");
  const h = r.histogram, hm = h ? Math.max(1, ...h.counts) : 1;
  const hist = h && h.counts.some((c) => c) ? `<h4>How the closed trades ended</h4><div class="rec-hist">${h.labels.map((l, k) => `<div class="rec-col" title="${esc(l)}: ${h.counts[k]}"><div class="rec-cbar ${k < 4 ? "neg" : "pos"}" style="height:${Math.round(h.counts[k] / hm * 70)}px"></div><div class="small">${h.counts[k]}</div><div class="rec-clab">${esc(l)}</div></div>`).join("")}</div>` : "";
  const f = r.follow || {}, st = f.states || {};
  const extra = [
    f.rate != null ? `You followed the sell advice ${fmt.pctPlain(f.rate, 0)} of the time (${st.done || 0} done, ${st.partly || 0} partly, ${st.ignored || 0} ignored, ${st.open || 0} still open and not followed).${f.rate_decided != null && st.open ? ` Counting only what you have decided: ${fmt.pctPlain(f.rate_decided, 0)}.` : ""}` : "",
    f.ignored && f.ignored.n ? `Where you ignored it, the shares did ${delta(f.ignored.avg, 2)} better than selling at the next open on average (${f.ignored.helped} of ${f.ignored.n} times ignoring helped).` : "",
    r.costs_pct_gross != null ? `Fees took ${fmt.pctPlain(r.costs_pct_gross, 0)} of the gross profit on closed system trades.` : "",
    r.real_vs_plan != null ? `Your real fills against the plan (the advice done exactly at the next open): ${delta(r.real_vs_plan, 2)} per trade over ${r.real_vs_plan_n} trades.` : "",
  ].filter(Boolean).map((t) => `<p class="small">${t}</p>`).join("");
  const split = (title, g) => g && g.length ? `<h4>${title}</h4>${table(cols("Group"), g)}` : "";
  const tax = '<div class="tr-sect" id="tr-tax"></div>'; // filled by the lazy tax section
  return `<div class="card"><div class="card-head"><h2>Record</h2><span class="sub">${r.closed_system ?? 0} closed system trades${d.verdict && d.verdict.ready ? "" : " · too few to judge yet"} · exit rules v${esc(String(r.exit_version))}</span></div>${warn}
    ${bars ? `<div class="rec-bars">${bars}</div>` : ""}${table(cols("Group"), rows, "No closed trades yet.")}${hist}${extra}${split("By Evaluator verdict (system trades)", r.by_verdict)}${split("By ranking source (system trades)", r.by_source)}${split("By stage when the list was frozen (system trades)", r.by_stage)}${split("Every top-list pick by stage when frozen (paper, bought or not)", r.by_stage_shadow)}${r.sizing && (r.sizing.above_n || r.sizing.reasons.length) ? `<p class="small">${chip("warning", "Sizing")} ${fmt.num(r.sizing.above_n)} of ${fmt.num(r.sizing.closed)} closed trades were above ${r.sizing.tolerance} slots or over budget${r.sizing.above_share != null ? `, ${fmt.pctPlain(r.sizing.above_share, 0)} of the profit came from them` : ""}${r.sizing.above_avg != null && r.sizing.within_avg != null ? ` (they averaged ${fmt.pct(r.sizing.above_avg, 2)}, the others ${fmt.pct(r.sizing.within_avg, 2)})` : ""}. ${r.sizing.reasons.map((x) => `${esc(x.symbol)} ${x.ratio.toFixed(2)}×${x.reason ? `: ${esc(x.reason)}` : ""}`).join(" · ")}</p>` : r.sizing?.closed ? `<p class="small muted">Sizing: every closed trade was within ${r.sizing.tolerance} slots and inside the budget.</p>` : ""}${r.entry?.limit_picks ? `<p class="small muted">Entry plan (limit orders) on the shadow lists: ${fmt.num(r.entry.filled)} filled, ${fmt.num(r.entry.not_filled)} never touched the limit${r.entry.waiting ? `, ${fmt.num(r.entry.waiting)} still waiting` : ""}${r.entry.fill_rate != null ? ` (fill rate ${fmt.pctPlain(r.entry.fill_rate, 0)})` : ""}. A limit that is not touched is not a trade: read the averages above with this.</p>` : ""}${tax}</div>`;
}

/** Where a buy-day candidate came from: the model's chosen pool, the top of the whole universe, the New listings wildcard, or another ranking source. */
const trOrigin = (c, bd) => c.wildcard ? "New listings wildcard" : c.origin === "chosen" ? "Chosen pool" : c.origin === "top" ? "Universe top"
  : bd && bd.source && bd.source !== "recommended" ? `Source: ${bd.source}` : "origin not stored (older list)";
const trOriginTag = (c, bd) => `<div class="small muted">${esc(trOrigin(c, bd))}</div>`;

