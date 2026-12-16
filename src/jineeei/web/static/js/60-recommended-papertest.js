/* ------------------------------------------------------------------ router & theme */
async function pageRecommended() {
  main().innerHTML = head("Recommended stocks", "Stocks from the Movers study, the Algos, the event-study rule, Strong results, the Nowcast and your forecasts, ranked by models that are tested on history against luck.") + '<div id="pl-root"></div>';
  return pagePool($("#pl-root"));
}
async function pagePaperTest() {
  main().innerHTML = head("Paper test", "Lists of picks saved before the market opens and tracked afterwards, next to a random control: the honest check of whether a method works.") + '<div id="nb-root"></div><div class="section-gap"></div><div id="ci-root"></div>';
  await pageNextBuy($("#nb-root"));
  return renderCatalystIntraday($("#ci-root"));
}
/* The catalyst-intraday paper test (owner's rule, India): a list frozen at 09:10, three variants and a baseline, each next to a random control. Paper only. */
const CI_TYPES = { order_win: "order win", sales_update: "sales update", approval: "approval", acquisition: "acquisition", buyback: "buyback", fund_raise: "fund raise", guidance: "guidance" };
const CI_VERDICT = { not_yet: ["neutral", "Not yet"], beats_both: ["good", "Beats control and baseline"], beats_control: ["warning", "Beats control only"], beats_baseline: ["warning", "Beats baseline only"], no_better: ["neutral", "Not shown to beat either"] };
const ciMoney = (v) => v == null ? "—" : `${v >= 0 ? "+" : "−"}₹${Math.abs(Math.round(v)).toLocaleString("en-IN")}`;
const ciShare = (v) => v == null ? "—" : `${Math.round(v * 100)}%`;
/** Refresh: scores the finished sessions again from the latest stored prices (no Telegram), then redraws the card from the answer. */
function ciRefreshBtn(root) { return `<button class="btn sm" id="ci-refresh" title="Score the finished sessions again from the latest stored prices, then reload this card">↻ Refresh</button>`; }
function ciWireRefresh(root) {
  const b = $("#ci-refresh", root);
  if (!b) return;
  b.addEventListener("click", async () => {
    b.disabled = true; b.textContent = "Refreshing…";
    try {
      const r = await api("/api/paper/IN/catalyst-intraday/refresh", { method: "POST", timeout: 120000 });
      const n = (r.refresh.scored || []).length;
      toast(`Refreshed: ${n} session${n === 1 ? "" : "s"} scored again${r.refresh.in_progress ? `, ${r.refresh.in_progress} still in progress (scored after 15:45)` : ""}.`, "good");
      return renderCatalystIntraday(root, r);
    } catch (e) {
      if (e.code === "no_data") return renderCatalystIntraday(root);
      b.disabled = false; b.textContent = "↻ Refresh"; toast(e.message || "Couldn't refresh the catalyst-intraday test.");
    }
  });
}
async function renderCatalystIntraday(root, fresh) {
  if (!root) return;
  let d = fresh;
  try { if (!d) d = await api("/api/paper/IN/catalyst-intraday"); }
  catch (e) {
    root.innerHTML = `<div class="card" data-card="ci_empty"><div class="card-head"><h2>Catalyst intraday (owner's rule) <span class="sub">India · paper only</span></h2><span class="sub">${ciRefreshBtn(root)}</span></div><div class="muted small">${esc(e.code === "no_data" ? (e.message || "No list has been frozen yet.") : "Couldn't load the catalyst-intraday test.")}</div></div>`;
    ciWireRefresh(root);
    return;
  }
  const names = d.variants, r = d.rule, rv = d.review;
  const rows = (kind) => ["A", "B", "C", "OPEN"].map((v) => [v, d.groups[kind][v]]);
  const statCols = [
    { h: "Variant", f: ([v]) => `<b>${esc(names[v])}</b>` },
    { h: "Trades", n: 1, f: ([, s]) => s.trades || 0 },
    { h: "Hit +2%", n: 1, f: ([, s]) => ciShare(s.hit2) }, { h: "Hit +5%", n: 1, f: ([, s]) => ciShare(s.hit5) }, { h: "Stopped", n: 1, f: ([, s]) => ciShare(s.stopped) },
    { h: "Avg after costs", n: 1, f: ([, s]) => s.trades ? delta(s.avg, 2) : "—" }, { h: "Median", n: 1, f: ([, s]) => s.trades ? delta(s.median, 2) : "—" },
    { h: "Worst day", n: 1, f: ([, s]) => s.trades ? `${delta(s.worst_day, 2)} <span class="small muted">${ciMoney(s.worst_day_rs)}</span>` : "—" },
    { h: "Profit", n: 1, f: ([, s]) => s.trades ? `<span class="${s.profit >= 0 ? "pos" : "neg"}">${ciMoney(s.profit)}</span>` : "—" },
    { h: "No trade", n: 1, f: ([, s]) => s.no_trade || 0 },
  ];
  const ls = d.latest;
  const stocks = ls ? ls.stocks : [];
  const tr = (s, v) => { const t = s.trades?.[v]; return !t ? '<span class="muted">—</span>' : t.status === "traded" ? `${delta(t.ret, 2)}${t.approx ? ' <span class="small muted" title="scored from 15-minute snapshots">≈</span>' : ""} <span class="small muted">${esc(t.exit_reason || "")}</span>` : `<span class="small muted" title="${esc(t.no_trade_reason || "")}">${t.status === "no_data" ? "no data" : "no trade"}</span>`; };
  const latest = ls ? `<h4>${esc(ls.label)} <span class="small muted">frozen ${esc(new Date(ls.frozen_at).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }))}${ls.source === "card_0840" ? " from the 08:40 card" : " (rebuilt: no stored 08:40 card)"}${ls.scored ? "" : " · not scored yet"}</span></h4>
    ${table([{ h: "Stock", f: (s) => `<b>${stockLink("IN", s.symbol)}</b> ${s.kind === "control" ? chip("neutral", "control") : ""}` },
      { h: "Catalyst", f: (s) => s.kind === "control" ? '<span class="muted">random liquid stock</span>' : `${esc(CI_TYPES[s.type] || s.type || "")} · ${esc(s.bucket || "")}${s.amount != null ? ` (${s.amount_unit === "INR_cr" ? "₹" : "$"}${Math.round(s.amount).toLocaleString("en-IN")}${s.amount_unit === "INR_cr" ? " cr" : "M"})` : ""}` },
      { h: "Liquidity", n: 1, f: (s) => s.liquidity == null ? "—" : `${Math.round(s.liquidity * 100)}th` },
      ...catLiveCols("IN", (s) => s.symbol),
      { h: "A", n: 1, f: (s) => tr(s, "A") }, { h: "B", n: 1, f: (s) => tr(s, "B") }, { h: "C", n: 1, f: (s) => tr(s, "C") }, { h: "Open → 15:15", n: 1, f: (s) => tr(s, "OPEN") },
    ], stocks, "No stocks.")}
    ${(ls.skipped || []).length ? `<details class="help"><summary>Card stocks left out (${ls.skipped.length})</summary>${table([{ h: "Stock", f: (s) => `<b>${esc(s.symbol)}</b>` }, { h: "Why", f: (s) => esc(s.why) }], ls.skipped)}</details>` : ""}` : "";
  const rvRows = Object.entries(rv.variants).map(([v, i]) => `<div class="mrow"><b>${esc(i.label)}</b> ${chip(...(CI_VERDICT[i.verdict] || ["neutral", i.verdict]))} <span class="small muted">${esc(i.text)}${i.vs_control ? ` · vs control ${delta(i.vs_control.diff, 2)} (${delta(i.vs_control.lo, 2)} to ${delta(i.vs_control.hi, 2)}) · vs baseline ${i.vs_baseline ? delta(i.vs_baseline.diff, 2) : "—"}` : ""}${i.split ? ` · sized ${i.split.sized.trades} trades${i.split.sized.avg != null ? ` ${delta(i.split.sized.avg, 2)}` : ""}, unsized ${i.split.unsized.trades}${i.split.unsized.avg != null ? ` ${delta(i.split.unsized.avg, 2)}` : ""}` : ""}</span></div>`).join("");
  root.innerHTML = `<div class="card" data-card="ci_record">
    <div class="card-head"><h2>Catalyst intraday (owner's rule) <span class="sub">India · paper only · lane IN:news:intraday ${chip("neutral", "experimental")}</span></h2><span class="sub">${ciRefreshBtn(root)}</span></div>
    <details class="help"><summary>How this works</summary><p class="explain">Each session at 09:10 the top 5 catalysts of the 08:40 card with materiality “meaningful” or above (not unsized, not already moved, not Evaluator red, liquid enough) are frozen as a list, next to 5 random liquid stocks. Each stock gets ₹${Math.round(r.budget).toLocaleString("en-IN")}: bought at the 09:15 open, half sold at +${r.tp1 * 100}%, the rest at +${r.tp2 * 100}%, whatever is left at ${esc(r.exit_time)}. <b>A</b> stops at −1% on what remains, <b>B</b> at −2%, <b>C</b> buys only on a break above the first 15 minutes' high (none by 13:00 = no trade) and stops below its low. The last row is the same picks bought at the open and sold at 15:15. Prices come from Groww's 1-minute bars (the live feed's minutes if the candles are missing), else the 15-minute watch (≈ = approximate). A stop or target crossed between checks fills at the first price seen beyond it, never at the level; if a bar touches both, the stop counts first. After Groww intraday costs. Nothing here places an order.</p></details>
    <h4>Picks</h4>${table(statCols, rows("pick"), "No trades yet.")}
    <h4>Picks · sized catalysts <span class="small muted">the filing states an amount</span></h4>${table(statCols, rows("pick_sized"), "No trades yet.")}
    <h4>Picks · unsized catalysts <span class="small muted">no amount stated, positive news</span></h4>${table(statCols, rows("pick_unsized"), "No trades yet.")}
    <h4>Random control <span class="small muted">same rule, no catalyst</span></h4>${table(statCols, rows("control"), "No trades yet.")}
    <h4>Review at ${rv.min_trades} trades per variant</h4>${rvRows}<p class="small ${rv.proposal && rv.proposal.startsWith("Variant") ? "" : "muted"}">${esc(rv.proposal || "")}</p>
    ${latest}<p class="small muted">${esc(d.note)}${d.refresh ? ` Refreshed ${esc(new Date(d.refresh.as_of).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }))}.` : ""}</p></div>`;
  ciWireRefresh(root);
  catLive(root, "IN");
}
/* ------------------------------------------------------------------ My Book */
/* The owner's own method as five buckets. Advice only: nothing here places an order. */
const mbUrl = (m, p = "") => `/api/mybook/${m}${p}`;
const mbPost = (m, p, body = {}) => api(mbUrl(m, p), { method: "POST", headersJson: true, body: JSON.stringify(body) });
const mbPct = (v, d = 1) => v == null ? "—" : fmt.pct(v, d);
const mbSign = (v, d = 1) => v == null ? '<span class="muted">—</span>' : `<span class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : "−"}${(Math.abs(v) * 100).toFixed(d)}%</span>`;
const MB_STATUS = { pass: ["positive", "✓"], fail: ["critical", "✗"], unknown: ["neutral", "?"] };
const mbCrit = (c) => `<li title="${esc(c.text)}"><span class="chip ${MB_STATUS[c.status]?.[0] || "neutral"}"><i></i>${MB_STATUS[c.status]?.[1] || "?"}</span> <b>${esc(c.label)}</b> <span class="small muted">${esc(c.text)}</span></li>`;
const MB_VERDICT = { above: ["positive", "above luck"], inside: ["neutral", "inside luck"], below: ["critical", "below luck"], too_few: ["neutral", "too few events"] };
const mbVerdict = (v) => { const [k, l] = MB_VERDICT[v] || ["neutral", v || "—"]; return chip(k, l); };
const MB_TIERS = [["me", "Beats Me"], ["index", "Beats the index (after costs and tax)"], ["dd", "Drawdown no worse than the index"], ["quarters", "Wins most quarters"]];
function mbTiers(t) {
  if (!t) return '<span class="muted">—</span>';
  return `<span title="${esc(t.text)}">${(t.checks || []).map((c) => `<span class="chip ${MB_STATUS[c.status]?.[0] || "neutral"}" title="${esc(c.label + ": " + c.text)}"><i></i>${MB_STATUS[c.status]?.[1] || "?"}</span>`).join(" ")} <b>${t.tier}/4</b></span>`;
}

