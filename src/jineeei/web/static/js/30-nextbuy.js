async function pageNextBuy(root, m = store.get("nb-m", "IN"), sel = null) {
  root.innerHTML = '<div class="card loading">Loading…</div>';
  let d;
  const qs = sel ? `?${new URLSearchParams({ date: sel.split("|")[0], key: sel.split("|")[1] })}` : "";
  try { d = await api(`/api/paper/${m}${qs}`); }
  catch (e) { showError(root, e, { title: "Couldn't load the next-buy list", retry: () => pageNextBuy(root, m, sel), kind: e.code === "no_data" ? "warning" : "critical" }); return; }
  const cur = d.selected ? `${d.selected.signal_date}|${d.selected.list_key}` : null;
  const listKey = d.selected?.list_key || "weekly";
  const P = d.params, det = d.detail, b = det?.batch;
  const algo = det ? det.picks.filter((p) => p.kind === "algo") : [];
  const ctrl = det ? det.picks.filter((p) => p.kind === "control") : [];
  const mineN = algo.filter((p) => p.owner_pick).length;
  const locked = b ? b.locked : true;
  const lockTxt = b ? new Date(b.lock_at).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "";
  const create = d.can_create ? `<div class="banner ${d.week_end ? "info" : "warning"}"><div class="ico">i</div><div class="grow">
      <b>No weekly list saved yet for the ${fmt.date(d.last_session)} close</b>
      ${d.week_end ? `This is the week's last session: the nightly job saves the list automatically; you can save it now.` :
        `Lists are saved automatically on the week's last session (the tested cadence). Saving one mid-week adds an extra list to the record.`}
      Picks are for buying on <b>${fmt.date(d.next_session)}</b>; your selection stays open until that session's open (${esc(d.opens.time)} ${esc(d.opens.tz)}).</div>
      <button class="btn primary" id="nb-create">Save list for ${fmt.date(d.last_session)}</button></div><div class="section-gap"></div>` : "";
  const hasLast = d.lists.some((x) => x.signal_date === d.last_session && x.list_key === "weekly");
  const staleNote = d.stale && !hasLast ? `<div class="banner info slim"><div class="ico">i</div><div>The ${fmt.date(d.last_session)} picks were for buying at the ${fmt.date(d.next_session)} open, which has passed, so no new list can be made from them (it would be decided with hindsight). After tonight's data update, the next session's picks appear here and in the Movers study.</div></div><div class="section-gap"></div>` : "";
  const rl = (k) => esc(d.rules[k]?.label || k);
  root.innerHTML = `
    <div class="card">
      <div class="controls">
        <div class="field">Market${seg("nbm", [["IN", "India"], ["US", "US"]], m)}</div>
        ${d.lists.length ? nbPicker(d) : ""}
        <button class="btn" id="nb-track">Update outcomes</button>
      </div>
      <details class="help"><summary>How this works</summary>
        <p class="explain">Each week the lead rules from the Movers study (${d.lead_rules.map(rl).join(", ")}) pick up to 5 stocks each from the last session's close. The list is saved <b>before</b> anyone knows how it turns out, with the same number of random liquid stocks as a control.
        Do your research and press <b>Add to my list</b> on the ones you would buy. Your list locks when the entry session opens, so it can't be changed with hindsight; notes stay editable.
        Every pick is then tracked with real prices: bought at the entry session's open, sold at the first close at +${fmt.pctPlain(P.target)} or −${fmt.pctPlain(P.stop)}, else after ${P.horizon} sessions, costs deducted.
        The record compares your picks with the algo picks you skipped, the random control and every liquid stock: if yours beat the skipped ones over many weeks, your research adds something. Research only, not advice.</p></details>
    </div>
    <div class="section-gap"></div>${create}${staleNote}
    ${det ? `<div class="card">
      <div class="card-head"><h2>Picks for ${fmt.date(b.entry_date)} <span class="sub">from the ${fmt.date(b.signal_date)} close · ${esc(b.label || b.list_key)}</span></h2>
        <span>${locked ? chip("neutral", `locked at open, ${lockTxt}`) : chip("good", `open for your picks until ${lockTxt}`)} &nbsp; <b>${mineN}</b> of ${algo.length} in my list
          ${locked ? "" : ` &nbsp; <button class="btn sm danger" id="nb-del" title="Delete this list and its picks (possible until it locks)">Delete list</button>`}</span></div>
      ${table([
        { h: "Stock", s: (p) => p.symbol, f: (p) => `<div class="nowrap"><b>${stockLink(m, p.symbol)}</b>${p.owner_pick ? ` ${chip("good", "mine")}` : ""}</div>${locked ? "" :
          `<button class="btn ${p.owner_pick ? "" : "primary"} sm" data-pick="${esc(p.symbol)}" data-v="${p.owner_pick ? "0" : "1"}">${p.owner_pick ? "Remove" : "Add to my list"}</button>`}` },
        { h: "Picked by (rule #rank)", s: (p) => nbRuleKey(d, p), f: (p) => nbRules(d, p) },
        { h: "Close", n: 1, s: (p) => p.signal_close, f: (p) => fmt.price(p.signal_close, m) },
        { h: `Target / stop`, n: 1, s: (p) => p.target_price, f: (p) => `<span class="nowrap">${fmt.price(p.target_price, m)}</span><br><span class="small muted nowrap">${fmt.price(p.stop_price, m)}</span>` },
        { h: "12-1 mom.", n: 1, s: (p) => p.reasons?.mom12_1, f: (p) => fmt.pct(p.reasons?.mom12_1, 0) },
        { h: "Last wk", n: 1, s: (p) => p.reasons?.ret5, f: (p) => fmt.pct(p.reasons?.ret5, 1) },
        { h: "Vol.", n: 1, s: (p) => p.reasons?.vol_ratio5, f: (p) => fmt.x(p.reasons?.vol_ratio5) },
        { h: "52w hi", n: 1, s: (p) => p.reasons?.near_high, f: (p) => fmt.pctPlain(p.reasons?.near_high) },
        { h: "P/E vs peers", n: 1, s: (p) => p.valuation?.score, f: (p) => nbPE(p.valuation) },
        { h: "Event", s: (p) => (p.reasons?.next_event || p.reasons?.last_event)?.date, f: (p) => nbEvent(p.reasons || {}) },
        { h: "Outcome", n: 1, s: (p) => p.ret_net, f: (p) => `${nbStatus(p)}${p.ret_net != null ? `<br>${delta(p.ret_net, 1)}` : ""}${p.days_held ? ` <span class="small muted">${p.days_held}d</span>` : ""}${p.status === "open" ? nbLiveSlot(p.symbol, p.entry_price) : ""}` },
        { h: "My note", f: (p) => p.owner_pick || p.owner_note ? `<input type="text" class="nb-note" data-note="${esc(p.symbol)}" maxlength="500" placeholder="why I picked it" value="${esc(p.owner_note || "")}">` : "" },
      ], algo, "No algo picks in this list.", { key: "nb-picks", sort: [1, "asc"] })}
      <p class="explain">Sorted by rule and rank by default (the same rule order and #numbers as the Movers study); click any column header to sort by it. "P/E vs peers": the stock's P/E vs the median P/E of its profitable peers (same industry, liquid universe), and the Marks score for it (0–100, higher = cheaper than peers; * = estimated from recent quarters; hover for details). Target (+${fmt.pctPlain(b.target)}) and stop (−${fmt.pctPlain(b.stop)}) prices are from the signal close, as a guide; the record uses the entry session's actual open. "Event" is the next (or a just-passed) results/dividend date and where it came from.</p>
      <details class="help"><summary>Random control for this list (${ctrl.length} stocks)</summary>
        ${table([{ h: "Stock", s: (p) => p.symbol, f: (p) => stockLink(m, p.symbol) }, { h: "Outcome", n: 1, s: (p) => p.ret_net, f: (p) => `${nbStatus(p)}${p.ret_net != null ? ` ${delta(p.ret_net, 1)}` : ""}` }], ctrl, "", { key: "nb-ctrl" })}</details>
    </div><div class="section-gap"></div>` : ""}
    ${det ? nbMyTrades(d, m, b, algo.filter((p) => p.owner_pick)) : ""}
    ${nbRecord(d, m)}`;
  onSeg(root, "nbm", (v) => { store.set("nb-m", v); pageNextBuy(root, v); });
  $("#nb-date", root)?.addEventListener("change", (e) => pageNextBuy(root, m, nbPick(d, e.target.value, $("#nb-rule", root).value)));
  $("#nb-rule", root)?.addEventListener("change", (e) => pageNextBuy(root, m, nbPick(d, $("#nb-date", root).value, e.target.value)));
  const again = () => pageNextBuy(root, m, cur);
  nbLivePrices(root, m);
  if (det) nbWireMyTrades(root, m, d, b, listKey, again);
  $("#nb-del", root)?.addEventListener("click", async (e) => {
    if (!confirm(`Delete the ${fmt.date(b.signal_date)} list "${b.label || b.list_key}" with its ${algo.length} picks, ${ctrl.length} control stocks and your selection?`)) return;
    e.target.disabled = true;
    try {
      await api(`/api/paper/${m}/delete`, { method: "POST", headersJson: true, body: JSON.stringify({ key: listKey, date: b.signal_date }) });
      toast("List deleted.", "good"); pageNextBuy(root, m);
    } catch (err) { e.target.disabled = false; toast(`${err.message}${err.hint ? " " + err.hint : ""}`); }
  });
  $("#nb-create", root)?.addEventListener("click", async (e) => {
    e.target.disabled = true;
    try { await api(`/api/paper/${m}/create`, { method: "POST" }); pageNextBuy(root, m); }
    catch (err) { e.target.disabled = false; toast(`${err.message}${err.hint ? " " + err.hint : ""}`); }
  });
  $("#nb-track", root).addEventListener("click", async (e) => {
    e.target.disabled = true;
    try { const t = await api(`/api/paper/${m}/track`, { method: "POST" }); toast(`Updated ${t.updated} picks.`, "good"); again(); }
    catch (err) { e.target.disabled = false; toast(err.message); }
  });
  $$("[data-pick]", root).forEach((btn) => btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      await api(`/api/paper/${m}/pick`, { method: "POST", body: JSON.stringify({ key: listKey, date: d.selected.signal_date, symbol: btn.dataset.pick, pick: btn.dataset.v === "1" }), headersJson: true });
      again();
    } catch (err) { btn.disabled = false; toast(`${err.message}${err.hint ? " " + err.hint : ""}`); }
  }));
  $$(".nb-note", root).forEach((inp) => inp.addEventListener("change", async () => {
    try { await api(`/api/paper/${m}/pick`, { method: "POST", body: JSON.stringify({ key: listKey, date: d.selected.signal_date, symbol: inp.dataset.note, note: inp.value }), headersJson: true }); toast("Note saved.", "good"); }
    catch (err) { toast(err.message); }
  }));
}

/* My trades: the owner's own exits for the stocks in his list */
/* Live P&L of the open paper trades: price / entry − 1 while the market is open, "market closed" after it. The slots are filled by nbLivePrices. */
const nbLiveSlot = (sym, entry) => (entry ? `<div class="small" data-nblive="${esc(sym)}" data-entry="${+entry}"><span class="muted">live …</span></div>` : "");
function nbLiveHtml(p, entry, hours, m) {
  const c = liveChg(p);
  if (c != null && entry) return `live ${delta(p.price / entry - 1, 2)} <span class="muted">now ${priceTag(p, m)}</span>`;
  return hours && !hours.open ? '<span class="muted">market closed</span>' : '<span class="muted">no live price</span>';
}
function nbLivePrices(root, m) {
  const tok = (root._nbLive = Date.now() + Math.random());
  const syms = [...root.querySelectorAll("[data-nblive]")].map((e) => e.dataset.nblive);
  if (!syms.length) return;
  livePrices(m, syms, (prices, hours) => {
    root.querySelectorAll("[data-nblive]").forEach((e) => { e.innerHTML = nbLiveHtml(prices[e.dataset.nblive], +e.dataset.entry, hours, m); });
  }, () => root._nbLive === tok);
}
const MY_EXIT_LABEL = { target: "Take profit", stop: "Stop loss", time: "Time limit" };
const todayIn = (tz) => new Intl.DateTimeFormat("en-CA", { timeZone: tz, year: "numeric", month: "2-digit", day: "2-digit" }).format(new Date());
function nbMyTrades(d, m, b, mine) {
  if (!mine.length) return "";
  const hz = { 5: "1 week", 10: "2 weeks", 20: "1 month", 40: "2 months" }[b.horizon] || `${b.horizon} sessions`;
  const today = todayIn(d.opens.tz);
  const rows = mine.map((p, i) => {
    const auto = p.my_auto || {};
    const on = (k) => (auto[k]?.on ?? true);
    const entry = p.my_entry_price ?? p.entry_price;
    const closed = p.my_status === "closed";
    const sw = Object.keys(MY_EXIT_LABEL).map((k) => `<div class="my-sw"><span class="small muted">${MY_EXIT_LABEL[k]}</span>${seg(`my-${i}-${k}`, [["1", "Auto"], ["0", "Manual"]], on(k) ? "1" : "0")}</div>`).join("");
    const st = !p.my_status || p.my_status === "pending" ? chip("neutral", "waiting for entry")
      : p.my_status === "open" ? chip("running", "open")
      : p.my_exit_reason === "manual" ? chip(p.my_ret_net >= 0 ? "good" : "critical", "closed by you") : nbStatus({ status: "closed", exit_reason: p.my_exit_reason });
    const result = `${st}${p.my_ret_net != null ? ` ${delta(p.my_ret_net, 1)}` : ""}${p.my_exit_date ? `<div class="small muted">${fmt.date(p.my_exit_date)}${p.my_exit_price ? ` at ${fmt.price(p.my_exit_price, m)}` : ""}${p.my_days_held ? ` · ${p.my_days_held}d` : ""}</div>` : p.my_status === "open" && p.my_days_held ? `<div class="small muted">${p.my_days_held} of ${b.horizon} sessions</div>` : ""}`;
    const close = closed
      ? (p.my_exit_reason === "manual" ? `<button class="btn sm" data-my-reopen="${i}">Undo close</button>` : '<span class="small muted">closed by its rule</span>')
      : `<div class="my-close"><input type="date" data-my-cdate="${i}" value="${today}" max="${today}" min="${esc(b.entry_date)}">
          <input type="number" step="0.05" min="0" data-my-cprice="${i}" placeholder="sell price"><button class="btn sm primary" data-my-close="${i}">Close</button></div>`;
    return `<tr>
      <td><b>${stockLink(m, p.symbol)}</b><div class="small muted">rules: ${nbStatus(p)}${p.ret_net != null ? ` ${delta(p.ret_net, 1)}` : ""}</div></td>
      <td><input type="number" step="0.05" min="0" class="my-entry" data-my-entry="${i}" placeholder="${p.entry_price ? `open ${fmt.price(p.entry_price, m)}` : "buy price"}" value="${p.my_entry_price != null ? (+p.my_entry_price).toFixed(2) : ""}">
        <div class="small muted">${entry ? `target ${fmt.price(entry * (1 + b.target), m)} · stop ${b.stop ? fmt.price(entry * (1 - b.stop), m) : "none"}` : `bought at the ${fmt.date(b.entry_date)} open`}</div></td>
      <td><div class="my-sws">${sw}</div></td>
      <td>${result}${p.my_status === "open" ? nbLiveSlot(p.symbol, entry) : ""}</td>
      <td>${close}</td></tr>`;
  }).join("");
  return `<div class="card"><div class="card-head"><h2>My trades · this list</h2><span class="sub">your own exits for the ${mine.length} stock${mine.length > 1 ? "s" : ""} in your list · +${fmt.pctPlain(b.target)} / ${b.stop ? `−${fmt.pctPlain(b.stop)}` : "no stop"} / ${hz}</span></div>
    <details class="help"><summary>How my trades work</summary>
      <p class="explain">Each stock you picked is also tracked the way <b>you</b> handle it, next to the rule result. <b>Auto</b>: that exit closes the trade at the first daily close that reaches it (take profit, stop loss, or the end of the holding period). <b>Manual</b>: that exit is ignored and the trade waits for you.
      To close a trade yourself, enter the date and the price you sold at and press <b>Close</b> (typed for now; live prices come with a live feed). A close you type for a day wins over that day's automatic exit.
      Optional: type your real <b>buy price</b> if your fill differed from the open. Switching an exit only counts from the next session, so it can't change a result that already happened. These results show as "My picks · my exits" in the record; "My picks" there stays on the rules, so you can see whether your own timing helps.</p></details>
    <div class="tbl-wrap"><table><thead><tr><th>Stock</th><th>My buy price</th><th>Exits</th><th>My result</th><th>Close</th></tr></thead><tbody>${rows}</tbody></table></div></div><div class="section-gap"></div>`;
}
function nbWireMyTrades(root, m, d, b, key, again) {
  const mine = (d.detail?.picks || []).filter((p) => p.kind === "algo" && p.owner_pick);
  const send = async (i, body, okMsg) => {
    try {
      const r = await api(`/api/paper/${m}/my-trade`, { method: "POST", headersJson: true,
        body: JSON.stringify({ key, date: b.signal_date, symbol: mine[i].symbol, ...body }) });
      toast(okMsg(r), "good"); again();
    } catch (e) { toast(`${e.message}${e.hint ? " " + e.hint : ""}`); }
  };
  mine.forEach((p, i) => {
    Object.keys(MY_EXIT_LABEL).forEach((k) => onSeg(root, `my-${i}-${k}`, (v) =>
      send(i, { auto: { [k]: v === "1" } }, () => `${p.symbol}: ${MY_EXIT_LABEL[k]} set to ${v === "1" ? "Auto" : "Manual"} (from the next session).`)));
  });
  $$("[data-my-entry]", root).forEach((inp) => inp.addEventListener("change", () => {
    const i = +inp.dataset.myEntry, v = inp.value.trim();
    send(i, v ? { entry_price: +v } : { clear_entry: true }, () => v ? `${mine[i].symbol}: buy price saved.` : `${mine[i].symbol}: using the open as buy price.`);
  }));
  $$("[data-my-close]", root).forEach((btn) => btn.addEventListener("click", () => {
    const i = +btn.dataset.myClose;
    const price = +$(`[data-my-cprice="${i}"]`, root).value, date = $(`[data-my-cdate="${i}"]`, root).value;
    if (!price) { toast("Enter the price you sold at."); return; }
    btn.disabled = true;
    send(i, { close_date: date, close_price: price }, (r) => `${mine[i].symbol} closed${r.ret != null ? ` at ${fmt.pct(r.ret, 1)} after costs` : ""}.`);
  }));
  $$("[data-my-reopen]", root).forEach((btn) => btn.addEventListener("click", () =>
    send(+btn.dataset.myReopen, { reopen: true }, () => `${mine[+btn.dataset.myReopen].symbol}: close undone.`)));
}

/* hit target x/n with the median sessions it took; marked-to-market average of every traded pick; open picks under water and the worst drop of an open pick */
const nbHit = (x) => x.hit_of ? `<b>${x.hit}/${x.hit_of}</b>${x.hit_days != null ? ` <span class="small muted">median ${+x.hit_days.toFixed(1)}d</span>` : ""}` : '<span class="muted">—</span>';
const nbOpenRisk = (x) => x.open ? `<b>${x.under_water}/${x.open}</b> <span class="small muted">worst ${x.worst_open_dd != null ? fmt.pct(x.worst_open_dd, 1) : "—"}</span>` : '<span class="muted">none open</span>';
const nbMtm = (x) => x.mtm_avg != null ? delta(x.mtm_avg, 1) : '<span class="muted">—</span>';
function nbHoldSummary(r) {
  const h = r.p_hold; if (!h || !h.lists) return "";
  const b = h.bench, bn = esc(b?.name || "benchmark");
  const rows = [{ name: "Algo picks", x: h.algo, ex: b?.algo_excess }, { name: "Random control", x: h.control, ex: b?.control_excess }, { name: b?.name || "Benchmark", bench: b }];
  return `<div class="section-gap"></div><h4>Lists with the hold-until-profit exit (p_hold), since ${fmt.date(h.since)} · ${h.lists} list${h.lists > 1 ? "s" : ""}</h4>${table([
    { h: "Group", f: (r) => `<b>${esc(r.name)}</b>` },
    { h: "Hit target", n: 1, f: (r) => r.x ? nbHit(r.x) : "—" },
    { h: "Closed avg (biased)", n: 1, f: (r) => r.x && r.x.closed ? `${delta(r.x.avg, 1)} <span class="small muted">${r.x.closed} closed</span>` : "—" },
    { h: "All trades, marked to market", n: 1, f: (r) => r.x ? `${nbMtm(r.x)} <span class="small muted">${r.x.closed + r.x.open} trades</span>` : (r.bench?.avg != null ? delta(r.bench.avg, 1) : "—") },
    { h: `vs ${bn}`, n: 1, f: (r) => r.ex != null ? delta(r.ex, 1) : "—" },
    { h: "Open under water / worst drop", n: 1, f: (r) => r.x ? nbOpenRisk(r.x) : "—" },
  ], rows, "", { key: "nb-rec-phold" })}
    <p class="small muted">With this exit only winners close, so the closed average looks better than the trades really are. "Marked to market" counts every traded pick, the open ones at the last close${b ? ` (to ${fmt.date(b.last)})` : ""}. "Worst drop" is the deepest fall below the buy price any open pick has had since entry. ${b ? `${esc(b.name)} is held over each list's own days from its buying open, after the same cost, averaged over ${b.lists} list${b.lists > 1 ? "s" : ""}; "vs" is the average of each list's difference.` : "No benchmark prices for these lists yet."}</p>`;
}
function nbListTable(r) {
  const g = (x) => `${nbHit(x)}`;
  return table([
    { h: "List (close)", s: (x) => x.signal_date, f: (x) => `${fmt.date(x.signal_date)}<br><span class="small muted">${esc(x.label || x.list_key)}${x.exit_policy === "p_hold" ? " · p_hold" : ""}</span>` },
    { h: "Hit target · algo", n: 1, s: (x) => x.algo.hit, f: (x) => g(x.algo) }, { h: "· control", n: 1, s: (x) => x.control.hit, f: (x) => g(x.control) },
    { h: "Marked to market · algo", n: 1, s: (x) => x.algo.mtm_avg, f: (x) => nbMtm(x.algo) }, { h: "· control", n: 1, s: (x) => x.control.mtm_avg, f: (x) => nbMtm(x.control) },
    { h: "Open under water / worst drop · algo", n: 1, s: (x) => x.algo.under_water, f: (x) => nbOpenRisk(x.algo) }, { h: "· control", n: 1, s: (x) => x.control.under_water, f: (x) => nbOpenRisk(x.control) },
  ], r.batches.slice(0, 20), "", { key: "nb-rec-hold" });
}

function nbRecord(d, m) {
  const r = d.record || {}, g = r.groups || {};
  if (!r.batches || !r.batches.length) return "";
  const totalClosed = (g.algo?.closed || 0) + (g.control?.closed || 0);
  const tile = ([k, label, what]) => { const x = g[k] || {};
    const counts = [x.closed ? `${x.closed} closed` : null, x.open ? `${x.open} open` : null, x.waiting ? `${x.waiting} waiting to be bought` : null].filter(Boolean).join(" · ");
    return `<div class="card tile"><div class="label">${esc(label)} <span class="muted">· ${fmt.num(x.picks)} stocks</span></div>
    <div class="value">${x.avg != null ? delta(x.avg, 2) : '<span class="muted sm-val">no closed trades yet</span>'}</div>
    <div class="meta">${x.win != null ? `win ${fmt.pctPlain(x.win)} · ` : ""}${counts || "nothing yet"}${x.open ? `<br>open trades now ${delta(x.open_avg, 1)}` : ""}</div>
    <div class="meta">${esc(what)}</div></div>`; };
  const pr = r.paired || {};
  const banner = !totalClosed
    ? `<div class="banner info slim"><div class="ico">i</div><div><b>Nothing has closed yet, so there are no results to compare.</b>
        Picks are bought at the open of the buying day. Each night, after that day's prices are collected, every pick is checked (<i>Update outcomes</i> re-checks now, using the prices already collected):
        it shows as <i>open</i> with its gain or loss so far, then <i>closes</i> when a close reaches its take profit or stop, or when its holding period ends (2 weeks or 1 month after buying).
        The averages fill in as trades close.</div></div><div class="section-gap"></div>`
    : (g.mine?.closed ?? 0) < 30 ? `<div class="banner warning slim"><div class="ico">!</div><div>${g.mine?.closed ? `Only ${g.mine.closed} of your picks have closed.` : "None of your picks has closed yet."} Below ~30 closed trades per group, differences are mostly luck; it takes a few months of weekly lists.</div></div><div class="section-gap"></div>` : "";
  return `<div class="card"><div class="card-head"><h2>Paper record · ${MKT[m]}</h2><span class="sub">average return per closed trade, after costs</span></div>
    <details class="help"><summary>How to read the paper record</summary>
      <p class="explain">This is the scoreboard of every list you see above. Each stock in a list is treated as a pretend trade: bought at the open of the buying day, sold by that list's rules (take profit, stop loss or end of the holding period), costs deducted. No real money is involved.
      The boxes split those trades into groups: <b>My picks</b> (the ones you added, closed by the list's rules), <b>My picks · my exits</b> (the same stocks, closed the way you handle them in "My trades"), <b>All algo picks</b> (every stock the rules picked, whether you chose it or not), <b>Algo picks I skipped</b> (the rest of the lists you chose from, so they cover the same days as yours) and <b>Random control</b> (random stocks bought the same way, the "luck" benchmark).
      What to look for over time: <b>All algo</b> above <b>Random control</b> means the rules work; <b>My picks</b> above <b>Algo picks I skipped</b> means your research adds value; <b>my exits</b> above <b>My picks</b> means your own timing helps. The tables below break the results down by rule and by list.</p></details>
    ${banner}
    <div class="grid g5">${NB_GROUPS.map(tile).join("")}</div>
    <div class="section-gap"></div>
    <div class="small ink2">Every liquid stock bought the same way: ${g.universe?.avg != null ? `${delta(g.universe.avg, 2)} over ${fmt.num(g.universe.batches)} finished lists` : "appears once a list's holding period has ended"}.
      ${pr.batches ? ` List by list, your picks beat the full list in ${pr.mine_better} of ${pr.batches} (average difference ${fmt.pct(pr.avg_diff, 2)}).` : ""}</div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div>${table([
        { h: "Rule", s: (x) => x.label, f: (x) => esc(x.label) }, { h: "Stocks", n: 1, s: (x) => x.picks, f: (x) => fmt.num(x.picks) }, { h: "Closed", n: 1, s: (x) => x.closed, f: (x) => fmt.num(x.closed) },
        { h: "Avg", n: 1, s: (x) => x.avg, f: (x) => delta(x.avg, 2) }, { h: "Win", n: 1, s: (x) => x.win, f: (x) => fmt.pctPlain(x.win) },
        { h: "Hit target / stop", n: 1, f: (x) => x.closed ? `${fmt.pctPlain(x.target)} / ${fmt.pctPlain(x.stop)}` : "—" },
      ], r.rules || [], "", { key: "nb-rec-rules" })}</div>
      <div>${table([
        { h: "List (close)", s: (x) => x.signal_date, f: (x) => `${fmt.date(x.signal_date)}<br><span class="small muted">${esc(x.label || x.list_key)}</span>` },
        { h: "Algo", n: 1, s: (x) => x.algo.avg, f: (x) => `${delta(x.algo.avg, 1)} <span class="small muted">${x.algo.closed}/${x.algo.picks} closed</span>` },
        { h: "Mine", n: 1, s: (x) => x.mine.avg, f: (x) => x.mine.picks ? `${delta(x.mine.avg, 1)} <span class="small muted">${x.mine.closed}/${x.mine.picks}</span>` : '<span class="muted">—</span>' },
        { h: "Control", n: 1, s: (x) => x.control.avg, f: (x) => delta(x.control.avg, 1) }, { h: "All liquid", n: 1, s: (x) => x.universe_avg, f: (x) => delta(x.universe_avg, 1) },
      ], r.batches.slice(0, 20), "", { key: "nb-rec-lists" })}</div>
    </div>
    ${nbHoldSummary(r)}
    <div class="section-gap"></div><h4>Every list: hits, all trades marked to market, open risk</h4>${nbListTable(r)}
    <p class="small muted">Hit target is x of the picks that could be bought, with the median sessions to hit. Marked to market counts open picks at the last close, so a list that only closes winners is not flattered. Open under water = open picks below their buy price now; worst drop = the deepest fall below the buy price of any open pick since entry.</p>
    ${(r.by_stage || []).length ? `<div class="section-gap"></div><h4>Algo picks by stage when picked</h4>${table([
      { h: "Stage", s: (x) => x.label, f: (x) => chip(STAGE_KIND[x.stage] || "neutral", x.label) }, { h: "Stocks", n: 1, s: (x) => x.picks, f: (x) => fmt.num(x.picks) }, { h: "Closed", n: 1, s: (x) => x.closed, f: (x) => fmt.num(x.closed) },
      { h: "Avg", n: 1, s: (x) => x.avg, f: (x) => delta(x.avg, 2) }, { h: "Win", n: 1, s: (x) => x.win, f: (x) => fmt.pctPlain(x.win) },
      { h: "Hit target / stop", n: 1, f: (x) => x.closed ? `${fmt.pctPlain(x.target)} / ${fmt.pctPlain(x.stop)}` : "—" },
    ], r.by_stage, "", { key: "nb-rec-stage" })}<p class="small muted">${r.no_stage ? `${fmt.num(r.no_stage)} earlier picks were made before the stage was recorded and are not counted here. ` : ""}Do the Late picks lose? Under ~30 closed trades a group is noise.</p>` : ""}
    ${r.by_entry?.plan ? `<div class="section-gap"></div><h4>By entry (open vs the approved limit plan)</h4>${table([
      { h: "Entry", f: (x) => x.label }, { h: "Group", f: (x) => x.group }, { h: "Picks", n: 1, f: (x) => fmt.num(x.picks) }, { h: "Closed", n: 1, f: (x) => fmt.num(x.closed) },
      { h: "Limit not filled", n: 1, f: (x) => (x.label === "Limit plan" ? fmt.num(x.no_fill) : "—") }, { h: "Avg", n: 1, f: (x) => delta(x.avg, 2) }, { h: "Win", n: 1, f: (x) => fmt.pctPlain(x.win) },
    ], Object.entries(r.by_entry).flatMap(([k, v]) => [["algo", "Algo picks"], ["control", "Random control"]].map(([g, name]) => ({ ...v[g], label: k === "plan" ? "Limit plan" : "Next open", group: name }))), "", { key: "nb-rec-entry" })}<p class="small muted">Picks that never touched their limit are not trades; they are counted here and the comparison is only fair when the fill rate is read with it.</p>` : ""}
    </div>`;
}

/* ------------------------------------------------------------------ Prediction (marks) */
const SHORT = { valuation: "P/E", fii: "FII", dii: "DII", results: "Results", comeback: "Comeback", momentum: "Mom.",
  quality: "Quality", near_high: "52w hi", low_vol: "Low vol", delivery: "Deliv.", news: "News",
  news_pos: "News +", news_neg: "News −", pre_event: "Pre-event", bank: "Bank" };
const DEDUCT = new Set(["news_neg"]);          // scored 0–100 "badness"; takes marks off the total
const EXTRA = new Set(["news_pos", "news_neg", "pre_event"]);
const OPTIONAL = new Set(["news_pos", "pre_event", "bank"]); // only some stocks have it on a given day: never counts against coverage
const heatNeg = (v) => v == null ? '<span class="heat none">—</span>'
  : `<span class="heat neg" style="--h:${Math.round(12 + v * 0.7)}%">${v > 0 ? "−" : ""}${Math.round(v)}</span>`;
const covNote = (cv) => cv == null ? "" : `<span class="cov">${cv < 0.005 ? "no data yet" : `${Math.round(cv * 100)}% of stocks`}</span>`;
const heat = (v) => v == null ? '<span class="heat none">—</span>'
  : `<span class="heat" style="--h:${Math.round(12 + v * 0.7)}%">${Math.round(v)}</span>`;
const marksBar = (v) => v == null ? "—" : `<span class="nowrap"><span class="mbar"><i style="width:${Math.max(2, v)}%"></i></span><b class="num">${v.toFixed(1)}</b></span>`;
function rescore(rows, w) {
  // mirrors marks.combine: weighted average of the parts a stock has data for, minus the deductions
  const on = Object.keys(w).filter((k) => w[k] > 0), pos = on.filter((k) => !DEDUCT.has(k)), ded = on.filter((k) => DEDUCT.has(k));
  const req = pos.filter((k) => !OPTIONAL.has(k)), reqs = req.length ? req : pos;
  const posTot = pos.reduce((a, k) => a + w[k], 0) || 1, reqTot = reqs.reduce((a, k) => a + w[k], 0) || 1;
  return rows.map((r) => {
    let s = 0, have = 0, hr = 0, pen = 0;
    pos.forEach((k) => { const v = r.scores[k]; if (v != null) { s += v * w[k]; have += w[k]; if (reqs.includes(k)) hr += w[k]; } });
    ded.forEach((k) => { pen += (r.scores[k] ?? 0) * w[k] / posTot; });
    return { ...r, total: have ? Math.min(100, Math.max(0, s / have - pen)) : null, coverage: hr / reqTot };
  });
}
function loadWeights(m, comps) {
  let saved = {};
  try { saved = JSON.parse(store.get(`marks-w-${m}`, "{}")) || {}; } catch { saved = {}; }
  return Object.fromEntries(comps.map((c) => [c.key, saved[c.key] != null ? +saved[c.key] : c.weight]));
}

