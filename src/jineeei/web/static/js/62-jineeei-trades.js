/** The "Jineeei trades" page: the model acts, the owner watches. Built from the Trades page's pieces; sections are replaced one by one and only when they changed,
 *  live prices move only the numbers on the position cards. */
async function pageJineeei(m = store.get("jt-m", "IN"), rest = "") {
  m = m === "US" ? "US" : "IN";
  store.set("jt-m", m);
  const tabs = seg("jtm", [["IN", "India · Groww"], ["US", "US · Alpaca IEX"]], m);
  main().innerHTML = head("Jineeei trades", "The AI manager's paper account (fake money, always). The model decides and the orders fill by the rules; you watch, and you can rarely override. Nothing here can reach a broker.", tabs) + '<div id="jt-bar"></div><div id="jt-body"><div class="loading">Loading…</div></div>';
  onSeg(main(), "jtm", (v) => { location.hash = `#/jineeei/${v}`; });
  const root = main(), bar = $("#jt-bar", root), body = $("#jt-body", root);
  const live = {}, keys = {}, drawn = {};
  let d = null, hours = null, vis = { chart: false, header: false, "sim-chart": false, "sim-header": false }, progTimer = null, tickTimer = null, progT0 = Date.now();
  const lsJson = (k, dflt) => { try { const x = JSON.parse(store.get(k, "")); return x == null ? dflt : x; } catch { return dflt; } };
  const ui = { range: store.get(`jt-rng:${m}`, "start"), hidden: lsJson(`jt-hid:${m}`, []), hs: { "": lsJson(`jt-hs:${m}`, null) || { k: "value", dir: "desc" }, sim: lsJson(`jt-hs-sim:${m}`, null) || { k: "value", dir: "desc" } },
    sim: { range: store.get(`jt-rng-sim:${m}`, "start"), hidden: lsJson(`jt-hid-sim:${m}`, []) } };  // the simulated section has its own chart choices and sort
  const post = (p, b) => api(jtUrl(m, p), { method: "POST", headersJson: true, body: JSON.stringify(b || {}) });

  const drawOne = (sim, dd) => {
    const P = sim ? "sim-" : "", ns = sim ? "sim" : "", U = sim ? ui.sim : ui, ch = dd.chart;
    const names = sim ? { account: "Simulated account", index: (ch && ch.index_name) || (dd.header && dd.header.index_name) || "Index" } : { ...JT_LINES, index: (ch && ch.index_name) || "Index" };
    const cd = jtChartData(ch, U, names), ck = JSON.stringify([cd, U.range]), el = $(`#jt-${ns}chart`, body);
    if (vis[`${P}chart`] && cd.dates.length && el && drawn[`${P}chart`] !== ck) {
      drawn[`${P}chart`] = ck;
      lineChart(el, { dates: cd.dates, series: cd.series.map((x) => ({ name: x.name, values: x.values, color: cssVar(`--s${(cd.keys.indexOf(x.key) % 6) + 1}`) })), height: sim ? 220 : 240, baseline: 100, legend: false, yDecimals: true, yFmt: (v) => v == null ? "—" : v.toFixed(2) });
    }
    const sk = JSON.stringify(dd.sectors), dn = $(`#jt-${ns}donut`, body);
    if (vis[`${P}header`] && dn && drawn[`${P}sectors`] !== sk) {
      drawn[`${P}sectors`] = sk;
      const sl = (dd.sectors || []).map((x) => ({ label: x.label, value: x.value, pct: x.pct }));
      const allCash = sl.length > 0 && sl.every((x) => x.label === "Cash");  // the ring is the whole account, so its centre is the account value, not "in stocks"
      if (sl.length) trDonut(dn, sl, fmt.compact(sl.reduce((a, x) => a + x.value, 0)), null, allCash ? "all cash" : "account value"); else dn.innerHTML = '<div class="muted small">Nothing held and no cash to show.</div>';
    }
  };
  const draw = () => {  // the charts are drawn only when on screen and open (a minimised section has no body), and again only when their data changed
    if (!d) return;
    drawOne(false, d);
    if (d.test && d.test.exists) drawOne(true, jtSimData(d));
  };
  const io = new IntersectionObserver((es) => es.forEach((e) => { const k = e.target.dataset.sec; if (k in vis) { vis[k] = e.isIntersecting; draw(); } }), { rootMargin: "300px" });

  /* prices only: the holdings rows' price, 52w marker, value and profit, and the tiles that depend on a price, move; no row or card is rebuilt */
  const patchLv = (el, tmp) => $$("[data-lv]", el).forEach((t) => { const n = $$("[data-lv]", tmp).find((x) => x.dataset.lv === t.dataset.lv); if (n && t.innerHTML !== n.innerHTML) t.innerHTML = n.innerHTML; });
  const liveUpdate = () => {
    if (!d || !d.positions) return;
    const money = jtMoney(d), ps = $('[data-sec="positions"]', body);
    if (ps && d.positions.length) {
      const tmp = document.createElement("div");
      tmp.innerHTML = jtPositions(m, d, live, money, { ui });
      const rows = $$("tr[data-hid]", tmp);
      $$("tr[data-hid]", ps).forEach((tr) => { const n = rows.find((x) => x.dataset.hid === tr.dataset.hid); if (n) patchLv(tr, n); });
      const ft = $("tfoot", ps), nf = $("tfoot", tmp);
      if (ft && nf) patchLv(ft, nf);
    }
    const hs = $('[data-sec="header"]', body);  // a minimised or rebuilt section has none to move
    if (hs && d.header) {
      const tmp = document.createElement("div");
      tmp.innerHTML = jtHeader(m, d, money, live);
      patchLv(hs, tmp);
    }
  };
  const poll = async () => {
    if (!d || !(d.live_symbols || []).length) return;
    try {
      const r = await api(jtUrl(m, "/prices"), { nocache: true, quiet: true });
      hours = r.hours; Object.assign(live, r.prices || {}); liveUpdate();
    } catch { /* the last prices stay on screen */ }
  };

  const jtFitTile = (root) => {  // whole rows only: drop the older rows of the compact tile until the rest fit
    const ul = $(".jt-runtile .jt-steps.jt-compact", root);
    if (!ul) return;
    const lis = [...ul.children];
    lis.forEach((x) => { x.hidden = false; });
    const n = jtFitRows(lis.map((x) => x.offsetHeight), ul.clientHeight);
    lis.forEach((x, i) => { x.hidden = i < lis.length - n; });
  };
  const render = (nd) => {
    d = nd;
    const ae = document.activeElement, typing = ae && body.contains(ae) && /^(INPUT|SELECT|TEXTAREA)$/.test(ae.tagName) && !ae.matches("[data-jt-mute]");
    const secs = jtSections(m, d, {}, jtMinState(m), ui);  // the key never contains a live price, so a price tick never replaces a card; a minimised section stays minimised on every pass
    if (!$("[data-sec]", body)) body.innerHTML = "";
    const have = new Map($$(":scope > [data-sec]", body).map((x) => [x.dataset.sec, x]));
    let prev = null;
    secs.forEach(([name, html]) => {
      let el = have.get(name);
      if (!el) { el = document.createElement("div"); el.className = "jt-sec"; el.dataset.sec = name; body.insertBefore(el, prev ? prev.nextSibling : body.firstChild); keys[name] = null; if (name in vis) io.observe(el); }
      prev = el; have.delete(name);
      if (keys[name] === html) return;
      if (typing && el.contains(ae)) return;  // the owner is typing in this section: it refreshes on the next pass
      const open = new Set($$("details[open] > summary", el).map((x) => x.textContent.trim().slice(0, 40)));
      const trs = $$(".jt-tr", el).filter((x) => x.innerHTML).map((x) => [x.id, x.innerHTML]);
      el.innerHTML = html; keys[name] = html;
      $$("details", el).forEach((x) => { if (open.has(x.querySelector("summary").textContent.trim().slice(0, 40))) x.open = true; });
      trs.forEach(([id, h]) => { const t = $("#" + id, el); if (t) t.innerHTML = h; });
      if (name in vis) { drawn[name] = null; drawn[name.replace(/header$/, "sectors")] = null; }  // the ring lives in the header card: a rebuilt card redraws it
    });
    body.classList.toggle("jt-two", secs.some(([n]) => n === "progress"));  // the run card sits beside Account on a wide screen, below it on a narrow one
    have.forEach((el, name) => { el.remove(); delete keys[name]; });
    bar.innerHTML = `<div class="banner slim"><div class="ico">i</div><div class="grow small"><b>Paper money only.</b> The manager trades fake money; there is no broker client anywhere. ${d.stopped ? "" : chip("positive", "running")} ${d.muted ? chip("neutral", "messages muted") : ""}</div>
      <button class="btn sm ${d.stopped ? "" : "danger"}" id="jt-kill">${d.stopped ? "Start the manager" : "Stop the manager"}</button></div>`;
    const acc = $('[data-sec="account"]', body);
    const accMin = !!jtMinState(m).account && secs.some(([n]) => n === "progress");
    body.classList.toggle("jt-acc-min", accMin);  // Account minimised: the run tile is the one-line strip at the same height
    body.style.setProperty("--jt-tile-h", "0px");  // measure Account's own height, not the row the old tile height stretched
    body.style.setProperty("--jt-tile-h", accMin ? "0px" : `${Math.max(260, acc && acc.offsetHeight || 0)}px`);  // 260 only when Account is shorter
    jtFitTile(body);
    draw(); liveUpdate(); syncProg();
  };
  /* the run card: polled every 2 s while the tab is visible and a run is open; the seconds tick in the browser only, never through a re-render */
  const tick = () => { if (!d || !d.progress || !d.progress.open) return; const el = $(".jt-el[data-ticking]", body); if (el) el.textContent = jtSecs((Date.now() - progT0) / 1000); };
  const progFetch = async () => {
    const was = d && d.progress;
    if (!jtPollWanted(was, document.visibilityState !== "hidden")) return;
    try {
      const r = was.run_id ? await api(jtUrl(m, `/run/${was.run_id}/progress`), { nocache: true, quiet: true }) : (await api(jtUrl(m, "/progress"), { nocache: true, quiet: true })).card;
      if (!r) return;
      progT0 = Date.now() - (r.elapsed_s || 0) * 1000;
      const changed = was.sig !== r.sig || was.run_id !== r.run_id;
      d.progress = r;
      if (changed) render(d);  // identical steps: nothing is replaced
      if (was.open && !r.open) await refresh();  // the run ended: tiles, orders and the run diary changed too
    } catch { /* the last card stays; the next poll tries again */ }
  };
  const syncProg = () => {
    const open = !!(d && d.progress && d.progress.open);
    if (open && !progTimer) { progTimer = setInterval(progFetch, 2000); pageTimers.push(progTimer); }
    if (!open && progTimer) { clearInterval(progTimer); progTimer = null; }
    if (open && !tickTimer) { tickTimer = setInterval(tick, 1000); pageTimers.push(tickTimer); }
    if (!open && tickTimer) { clearInterval(tickTimer); tickTimer = null; }
    tick();
  };
  const load = async () => {
    let nd;
    try { nd = await api(jtUrl(m), { nocache: true, quiet: true }); } catch (e) { if (!d) showError(body, e, { title: "Couldn't load Jineeei trades", retry: route }); return; }
    if (nd.progress) progT0 = Date.now() - (nd.progress.elapsed_s || 0) * 1000;
    render(nd);
    if (!hours) await poll();
  };
  const refresh = async () => { await load(); };
  const toggleMin = (name) => {
    jtSetMin(m, name, !jtMinState(m)[name]);
    render(d);  // only that section's html changed, so only it is replaced; nothing is fetched
    const h = $(`[data-jt-min="${name}"]`, body);
    if (h && h.focus) h.focus();
  };
  const stopRun = async (rid) => {
    const r = await trDialog({
      title: `Stop run #${rid}?`, danger: true, submit: "Stop this run",
      intro: "Stops this run only: Claude Code is ended within seconds. The manager stays on and the next run is not affected. Audited.",
      fields: [{ name: "reason", label: "Why? (one line, required)", type: "text", required: true, placeholder: "e.g. it keeps searching the same thing" }],
      onSubmit: async (f) => { if (!f.reason) throw new Error("Write the reason in one line."); return post(`/run/${rid}/stop`, { reason: f.reason }); },
    });
    if (!r) return;
    toast("Stopping: the run ends within seconds.", "good");
    await progFetch();
  };

  /* owner overrides: rare, a one-line reason is required, a confirmation dialog, audited; the trade is scored separately */
  const override = async (what, ref, sym) => {
    const sell = what === "sell";
    const r = await trDialog({
      title: sell ? `Force sell ${sym}?` : `Cancel the waiting order for ${sym}?`, danger: true, submit: sell ? "Force sell" : "Cancel the order",
      intro: sell ? "Owner override. Everything held is sold: at the live print while the market is open, otherwise at the next open. This trade is tagged <b>owner override</b> and scored on its own row; it does not count in the model's record or the verdict. Audited."
        : "Owner override. The order is cancelled, its cash is released, and the plan it carried is voided. Audited.",
      fields: [{ name: "reason", label: "Why? (one line, required)", type: "text", required: true, placeholder: "e.g. results in 2 days, I do not want the risk" }],
      onSubmit: async (f) => {
        if (!f.reason) throw new Error("Write the reason in one line.");
        return sell ? post("/override/sell", { symbol: sym, reason: f.reason }) : post("/override/cancel", { order_id: Number(ref), reason: f.reason });
      },
    });
    if (!r) return;
    const x = r._result || {};
    toast(sell ? (x.mode === "live_print" ? `Sold at the live print ${jtNum(x.price)}.` : "Sell queued for the next open.") : "Waiting order cancelled.", "good");
    await refresh();
  };
  const why = (id) => {
    const x = [d.decisions, d.test && d.test.decisions].flatMap((D) => (D && D.rows) || []).find((r) => r.id === id);
    if (!x) return;
    const dlg = evalDialog(), b = $("#ev-body", dlg), pl = x.plan || {};
    b.innerHTML = `<div class="card"><div class="card-head"><h2>${esc(x.side)} ${esc(x.symbol)}: why</h2><span class="sub">run #${x.run_id} · ${esc(jtWhen(x.at))}${x.confidence != null ? ` · confidence ${esc(String(x.confidence))}` : ""}</span></div>
      <div class="jt-note">${esc(x.reason_full || "No reason was given.").replace(/\n/g, "<br>")}</div>
      ${(x.sources || []).length ? `<p class="small"><b>Sources</b> ${jtLinks(x.sources)}</p>` : '<p class="small muted">No sources cited.</p>'}
      <p class="small muted">${Object.keys(pl).length ? `Plan: ${pl.thesis ? "thesis, no stop" : `target +${pl.target}% / stop −${pl.stop}%`}${pl.max_hold_days ? ` · max hold ${pl.max_hold_days} sessions` : ""}` : ""} ${x.status === "rejected" ? `· rejected: ${(x.codes || []).map(esc).join(", ")} ${esc(x.detail || "")}` : `· ${esc(x.status)}`}</p></div>`;
    if (!dlg.open) dlg.showModal();
  };

  root.addEventListener("click", async (e) => {
    const kill = e.target.closest("#jt-kill"), tr = e.target.closest("[data-jt-tr]"), ac = e.target.closest("[data-jt-act]"), w = e.target.closest("[data-jt-why]");
    const cx = e.target.closest("[data-jt-cancel]"), fs = e.target.closest("[data-jt-force]");
    const mn = e.target.closest("[data-jt-min]"), lg = e.target.closest("[data-jt-lg]"), rg = e.target.closest("[data-jt-rng]"), sp = e.target.closest("[data-jt-stop]");
    if (mn) { toggleMin(mn.dataset.jtMin); return; }
    const hk = e.target.closest("[data-jt-hk]"), rf = e.target.closest("[data-jt-runfull]");
    if (rf) { jtSetRunView(m, d.progress && d.progress.run_id, rf.dataset.jtRunfull === "1"); render(d); return; }
    if (hk) { const ns = hk.dataset.jtNs, cur = ui.hs[ns], k = hk.dataset.jtHk; ui.hs[ns] = { k, dir: cur.k === k ? (cur.dir === "asc" ? "desc" : "asc") : (hk.classList.contains("n") ? "desc" : "asc") }; store.set(`jt-hs${ns ? "-sim" : ""}:${m}`, JSON.stringify(ui.hs[ns])); render(d); return; }
    if (lg) { const sim = lg.dataset.jtNs === "sim", U = sim ? ui.sim : ui, k = lg.dataset.jtLg, i = U.hidden.indexOf(k); if (i >= 0) U.hidden.splice(i, 1); else U.hidden.push(k); store.set(`jt-hid${sim ? "-sim" : ""}:${m}`, JSON.stringify(U.hidden)); render(d); return; }
    if (rg) { const sim = rg.dataset.jtNs === "sim", U = sim ? ui.sim : ui; U.range = rg.dataset.jtRng; store.set(`jt-rng${sim ? "-sim" : ""}:${m}`, U.range); render(d); return; }
    if (sp) { await stopRun(Number(sp.dataset.jtStop)); return; }
    if (w) { why(Number(w.dataset.jtWhy)); return; }
    if (cx) { await override("cancel", cx.dataset.jtCancel, cx.dataset.jtSym); return; }
    if (fs) { await override("sell", null, fs.dataset.jtForce); return; }
    if (ac) {
      const act = ac.dataset.jtAct;
      const form = (box) => { const o = {}, g = {}; $$("[data-jt-f]", box).forEach((x) => { o[x.dataset.jtF] = x.value; }); $$("[data-jt-g]", box).forEach((x) => { if (x.value !== "") g[x.dataset.jtG] = Number(x.value); }); return { ...o, guardrails: g }; };
      const amount = (what) => { const v = prompt(`${what} (fake money)`); if (v == null) return null; const n = Number(String(v).replace(/,/g, "")); if (!(n > 0)) { toast("Enter an amount above zero"); return null; } return n; };
      try {
        let ok = null;
        if (act === "create") { const f = form($("#jt-create", root)); f.start_money = Number(f.start_money); f.mode = "paper"; await post("/account", f); ok = "Account created"; }
        else if (act === "edit") { await post("/account/edit", form($("#jt-edit", root))); ok = "Saved"; }
        else if (act === "deposit") { const n = amount("Add how much?"); if (n == null) return; await post("/account/deposit", { amount: n }); ok = "Money added: the baselines got the same amount on the same day"; }
        else if (act === "withdraw") { const n = amount("Withdraw how much? Only free cash can leave"); if (n == null) return; await post("/account/withdraw", { amount: n }); ok = "Money withdrawn"; }
        else if (act === "pause" || act === "resume") { await post(`/account/${act}`); ok = act === "pause" ? "Paused: no run starts" : "Resumed"; }
        else if (act === "archive") { if (!confirm("Archive this account? It becomes read-only for good.")) return; await post("/account/archive"); ok = "Archived"; }
        else if (act === "run-normal" || act === "run-replay") {
          const replay = act === "run-replay";
          if (!replay && !confirm("Run the manager now? Its orders wait and fill at the next session's open.")) return;
          const r = await post("/run", { mode: replay ? "replay" : "normal" }); ok = r.note;
        } else if (act === "clear") { if (!confirm("Delete the simulated test (its orders, fills, ledger rows and runs)? Real rows are not touched.")) return; await post("/account/clear-simulated"); ok = "Simulated test cleared"; }
        if (ok) toast(ok, "good");
        await refresh();
      } catch (err) { toast(err.message || "Not done"); }
      return;
    }
    if (kill) {
      const stopping = !/Start/.test(kill.textContent);
      if (stopping && !confirm("Stop the manager? No run will start and no order will be accepted until you start it again.")) return;
      kill.disabled = true;
      try { await api(`/api/manager/${stopping ? "stop" : "start"}`, { method: "POST", headersJson: true, body: JSON.stringify({ note: "dashboard", by: "owner" }) }); toast(stopping ? "Manager stopped" : "Manager started", "positive"); await refresh(); }
      catch (err) { toast(err.message || "Not done"); kill.disabled = false; }
    } else if (tr) {
      const box = $(`#jt-tr-${tr.dataset.jtTr}`, root);
      if (box.innerHTML) { box.innerHTML = ""; return; }
      box.innerHTML = '<span class="muted small">Loading…</span>';
      try {
        const t = await api(jtUrl(m, `/run/${tr.dataset.jtTr}/transcript`), { nocache: true });
        box.innerHTML = `<div class="jt-lines">${t.lines.map((l) => `<div class="jt-line ${esc(l.kind)}"><span class="small muted">${esc(l.role)}</span> ${esc(l.text)}</div>`).join("") || '<span class="muted small">Empty transcript.</span>'}</div>`;
      } catch (err) { box.innerHTML = `<span class="neg small">${esc(err.message || "Not loaded")}</span>`; }
    }
  });
  root.addEventListener("keydown", (e) => {  // the head is a button: Enter and Space work
    if ((e.key === "Enter" || e.key === " ") && e.target.matches && e.target.matches("[data-jt-min]")) { e.preventDefault(); toggleMin(e.target.dataset.jtMin); }
  });
  root.addEventListener("change", async (e) => {
    const mu = e.target.closest("[data-jt-mute]");
    if (!mu) return;
    mu.disabled = true;
    try { await post("/mute", { mute: mu.checked }); toast(mu.checked ? "Messages muted (security alerts still come)" : "Messages on", "good"); await refresh(); }
    catch (err) { toast(err.message || "Not done"); mu.checked = !mu.checked; }
    finally { mu.disabled = false; }
  });
  await load();
  pageTimers.push(setInterval(load, 60 * 1000));
  if (d && (d.live_symbols || []).length) pageTimers.push(setInterval(() => { if (hours && hours.open) poll(); }, (m === "IN" ? 60 : 120) * 1000));
}

function mbHoldingRow(h, d, money) {
  const bits = [];
  if (h.ladder) {
    const l = h.ladder;
    bits.push(l.next ? `Next add <b>${l.next.price.toLocaleString("en-IN", { maximumFractionDigits: 2 })}</b> (${mbPct(l.next.pct, 0)} from first buy)${l.reached ? " · reached" : ""}` : "All adds used");
    bits.push(l.room_value != null ? `room under the ${mbPct(l.cap, 0)} cap: ${money(l.room_value)}` : "");
  }
  if (h.panic) bits.push(`panic ${mbPct(h.panic.depth, 0)} · ${esc(h.panic.text)}`);
  if (h.business) bits.push(h.business.break ? chip("critical", "Business thesis break") : `${h.business.negative_in_a_row} negative quarter(s) in a row`);
  if (h.supply && (h.supply.items.length || h.supply.mps)) {
    const mps = h.supply.mps;
    bits.push(`<span class="muted" title="${esc(h.supply.label)}">Supply (info only): ${h.supply.items.map((i) => esc(i.id + " " + i.name)).join(", ") || "none flagged"}${mps ? ` · promoter ${mps.promoter_pct.toFixed(1)}% of ${mps.limit}% limit — ${esc(mps.text)}` : ""}</span>`);
  }
  return bits.filter(Boolean).join("<br>");
}

function mbReconcileCard(d) {
  const r = d.reconcile;
  if (!r || r.reconciled) return r && r.from_history ? `<div class="banner slim"><div class="ico">i</div><div class="grow small">The log agrees with your broker (${r.from_history} trade${r.from_history === 1 ? "" : "s"} came from its order history).</div></div>` : "";
  const lines = (r.warnings || []).map((w) => `<li>${esc(w)}</li>`).join("");
  return `<div class="banner warning slim"><div class="ico">!</div><div class="grow"><b>${esc(r.summary || "The log is not reconciled with your broker.")}</b>
    <details class="small"><summary>What is different</summary><ul>${lines}</ul></details>
    <span class="small muted">Buys and sells found in the Groww order history are added with the broker's date and price. What no trade explains is an assumed opening balance. If you know it is right, confirm it.</span></div>
    ${(r.assumed || []).length ? `<button class="btn sm" id="mb-accept">Confirm the assumed ones</button>` : ""}</div>`;
}

function mbBook(root, m, d, money, act, warnList) {
  const b = d.book, tw = b.twr;
  const tiles = `<div class="grid g4">
    <div class="card tile"><div class="label">Book value</div><div class="value">${money(b.value)}</div><div class="meta">${b.positions} holding${b.positions === 1 ? "" : "s"} · as of ${fmt.date(d.as_of)}</div></div>
    <div class="card tile"><div class="label">Time-weighted return${b.provisional ? " · provisional" : ""}</div><div class="value">${tw == null ? "—" : mbSign(tw)}</div><div class="meta">${b.since ? `since ${fmt.date(b.since)} · buying more is not a gain` : "starts when the first position is logged"}</div></div>
    <div class="card tile"><div class="label">Worst drawdown</div><div class="value">${b.worst_drawdown ? mbPct(b.worst_drawdown.max_dd) : "—"}</div><div class="meta">peak to trough of the book</div></div>
    <div class="card tile"><div class="label">Unassigned</div><div class="value">${d.unassigned.length}</div><div class="meta">holdings without a bucket</div></div></div>`;
  const un = d.unassigned.length ? `<div class="card"><div class="card-head"><h2>Give each holding a bucket</h2><span class="sub">you decide; the system only checks the plan</span></div>${table([
    { h: "Stock", f: (h) => stockLink(m, h.symbol) }, { h: "Qty", n: 1, f: (h) => fmt.qty(h.qty) }, { h: "Avg cost", n: 1, f: (h) => fmt.price(h.avg_price, m) }, { h: "Price", n: 1, f: (h) => fmt.price(h.price, m) },
    { h: "Gain", n: 1, f: (h) => mbSign(h.gain) },
    { h: "Bucket", f: (h) => `<select data-ub="${h.holding_id}">${d.buckets.map((x) => `<option value="${x.key}">${esc(x.label)}</option>`).join("")}</select>${""}<button class="btn sm" data-assign="${h.holding_id}">Assign</button>` }], d.unassigned)}</div>` : "";
  const cards = d.buckets.map((x) => {
    const over = x.over_target ? chip("warning", "Over target") : "";
    const share = x.share == null ? "—" : `${(x.share * 100).toFixed(0)}%`;
    const rows = x.holdings;
    const hold = rows.length ? table([
      { h: "Stock", f: (h) => stockLink(m, h.symbol) + (h.theme ? ` <span class="small muted">${esc(h.theme)}</span>` : ""), s: (h) => h.symbol },
      { h: "Value", n: 1, f: (h) => money(h.value), s: (h) => h.value }, { h: "Share", n: 1, f: (h) => mbPct(h.share), s: (h) => h.share },
      { h: "Gain", n: 1, f: (h) => mbSign(h.gain), s: (h) => h.gain }, { h: "From 52w high", n: 1, f: (h) => mbPct(h.from_high, 0), s: (h) => h.from_high },
      { h: "Plan", f: (h) => mbHoldingRow(h, d, money) || '<span class="muted">—</span>' },
      { h: "", f: (h) => `<button class="btn sm" data-log="${h.holding_id}" data-sym="${esc(h.symbol)}" data-bucket="${x.key}">Log a trade</button>` }], rows, "No holdings.") : '<div class="muted small">No holdings in this bucket yet.</div>';
    const crit = rows.filter((h) => h.criteria).map((h) => `<details><summary>${esc(h.symbol)}: why it is in this bucket</summary><ul class="mb-crit">${h.criteria.map(mbCrit).join("")}</ul></details>`).join("");
    const cand = x.key === "luck" || x.key === "theme" ? "" : (x.candidates.length ? `<h3>Candidates from the screen <span class="small muted">${d.screen_run ? "run " + esc(d.screen_run.created_at.slice(0, 16).replace("T", " ")) : ""}</span></h3>` + table([
      { h: "Stock", f: (c) => stockLink(m, c.symbol) }, { h: "Price", n: 1, f: (c) => fmt.price(c.price, m) },
      { h: x.key === "panic_leader" ? "Panic / trigger" : "From 52w high", f: (c) => x.key === "panic_leader" ? `${mbPct(c.panic_depth, 0)} · ${esc(c.bounce_text)}${c.signal?.signal ? " " + chip("positive", "Bounce signal") : ""}` : `${mbPct(c.from_high, 0)}` },
      { h: "Not yet known", f: (c) => (c.missing || []).length ? `<span class="small muted">${esc(c.missing.join(", "))}</span>` : "" },
      { h: "", f: (c) => `<button class="btn sm" data-new="${esc(c.symbol)}" data-bucket="${x.key}" data-price="${c.price}">Add to my book</button>` }], x.candidates) : '<div class="muted small">No candidates stored. Press “Run screens”.</div>');
    const note = x.note ? `<p class="small muted">${esc(x.note)}</p>` : "";
    const perf = x.twr != null ? `time-weighted ${mbSign(x.twr)} vs index ${mbSign(x.index_same_days)} · worst drawdown ${mbPct(x.worst_drawdown?.max_dd)}` : "no return yet";
    return `<div class="card"><div class="card-head"><h2>${esc(x.label)}</h2><span class="sub">${share} of the book · target ${(x.target * 100).toFixed(0)}% ${over} · ${perf}</span></div>${warnList(x.warnings)}${hold}${crit}${note}${cand}</div>`;
  }).join("");
  const form = `<div class="card"><div class="card-head"><h2>Log a trade or add a stock</h2><span class="sub">A buy, add or sell beyond the bucket's plan needs a typed reason. The system's view is stored with it.</span></div>
    <div class="mb-form"><label>Stock <input id="mb-sym" placeholder="e.g. INFY" list="mb-held"></label><datalist id="mb-held">${d.buckets.flatMap((x) => x.holdings).map((h) => `<option value="${esc(h.symbol)}" data-id="${h.holding_id}">`).join("")}</datalist>
    <label>Action <select id="mb-kind"><option value="add">Add</option><option value="sell">Sell</option><option value="new">New stock (first buy)</option></select></label>
    <label>Bucket (new stock) <select id="mb-bucket">${d.buckets.map((x) => `<option value="${x.key}">${esc(x.label)}</option>`).join("")}</select></label>
    <label>Quantity <input id="mb-qty" type="number" min="0" step="any"></label><label>Price <input id="mb-price" type="number" min="0" step="any"></label>
    <label class="grow">Reason <input id="mb-reason" maxlength="1000" placeholder="needed when beyond the plan"></label>
    <button class="btn" id="mb-preview">Check against the plan</button><button class="btn primary" id="mb-save">Record</button></div><div id="mb-out" class="small"></div></div>
    <div class="card"><div class="card-head"><h2>Facts the system cannot collect</h2><span class="sub">debt / equity, ROE, pledged shares, surveillance list, gross margin, order inflow, export orders — typed once, used by the screens and theme cards</span></div>
    <div class="mb-form"><label>Stock <input id="mf-sym"></label><label>Fact <select id="mf-key">${["debt_equity", "roe", "pledged_pct", "surveillance", "gross_margin", "order_inflow", "order_book", "export_orders"].map((k) => `<option>${k}</option>`).join("")}</select></label>
    <label>Value <input id="mf-val" placeholder="0.4 or ASM"></label><button class="btn" id="mf-save">Save</button></div></div>`;
  root.innerHTML = tiles + mbReconcileCard(d) + warnList((d.warnings || []).filter((w) => w.kind !== "reconcile")) + un + `<div class="card"><div class="card-head"><h2>Screens</h2><span class="sub">candidates for buckets 1-3 from the liquid universe</span><button class="btn sm" id="mb-run">Run screens</button></div><p class="small muted">${d.screen_run?.notes ? esc(d.screen_run.notes.join(" ")) : "Not run yet."}</p></div>` + cards + form;
  $$("[data-assign]", root).forEach((b) => act(b, () => mbPost(m, "/assign", { holding_id: +b.dataset.assign, bucket: $(`[data-ub="${b.dataset.assign}"]`, root).value }), "Assigned"));
  act($("#mb-run", root), () => mbPost(m, "/screen"), "Screens updated");
  if ($("#mb-accept", root)) act($("#mb-accept", root), () => mbPost(m, "/reconcile/accept", {}), "Confirmed");
  $$("[data-log]", root).forEach((b) => b.addEventListener("click", () => { $("#mb-sym").value = b.dataset.sym; $("#mb-kind").value = "add"; $("#mb-qty").focus(); $("#mb-sym").scrollIntoView({ behavior: "smooth", block: "center" }); }));
  $$("[data-new]", root).forEach((b) => b.addEventListener("click", () => { $("#mb-sym").value = b.dataset.new; $("#mb-kind").value = "new"; $("#mb-bucket").value = b.dataset.bucket; $("#mb-price").value = b.dataset.price; $("#mb-qty").focus(); $("#mb-sym").scrollIntoView({ behavior: "smooth", block: "center" }); }));
  const holdingId = (sym) => d.buckets.flatMap((x) => x.holdings).find((h) => h.symbol === sym.toUpperCase())?.holding_id;
  const body = (preview) => {
    const sym = $("#mb-sym").value.trim(), kind = $("#mb-kind").value;
    const b = { qty: +$("#mb-qty").value, price: +$("#mb-price").value, reason: $("#mb-reason").value.trim() || null };
    return kind === "new" ? [`/position`, { ...b, symbol: sym, bucket: $("#mb-bucket").value }] : ["/log", { ...b, holding_id: holdingId(sym), kind, preview }];
  };
  $("#mb-preview").addEventListener("click", async () => {
    const [p, b] = body(true), out = $("#mb-out");
    if (p === "/position") { out.innerHTML = '<span class="muted">A new stock is checked against its bucket when you record it; a first buy that does not fit the screen needs a reason.</span>'; return; }
    if (!b.holding_id) { out.textContent = "Pick one of your holdings, or choose New stock."; return; }
    try { const r = await mbPost(m, p, b); out.innerHTML = r.warnings.length ? warnList(r.warnings) + `<p class="small">Beyond the plan: type a reason (${d.config.reason_min_chars}+ characters) to record it.</p>` : '<span class="pos">Within the plan.</span>'; } catch (e) { out.textContent = e.message; }
  });
  act($("#mb-save"), async () => { const [p, b] = body(false); if (p === "/log" && !b.holding_id) throw new Error("Pick one of your holdings, or choose New stock."); return mbPost(m, p, b); }, (r) => r.beyond_plan ? "Recorded, marked beyond the plan" : "Recorded");
  act($("#mf-save"), () => { const v = $("#mf-val").value.trim(), key = $("#mf-key").value; const num = key !== "surveillance" ? parseFloat(v) : null; return mbPost(m, "/fact", { symbol: $("#mf-sym").value.trim(), key, value: num, text: key === "surveillance" ? v : null }); }, "Saved");
}

function mbThemes(root, m, d, act) {
  const T = d.themes;
  const HEALTH = { "playing out": "positive", mixed: "warning", "not yet": "neutral" };
  const cards = T.map((t) => {
    const bk = ["m1", "m3", "m6", "m12"].map((k) => `<td class="n">${mbSign(t.basket[k]?.excess)}</td>`).join("");
    const mem = table([
      { h: "Stock", f: (v) => stockLink(m, v.symbol) + ` <span class="small muted">${esc(v.source)}</span>` }, { h: "Revenue y/y", n: 1, f: (v) => mbPct(v.quarters?.at(-1)?.rev_yoy, 0) }, { h: "Margin Δ", n: 1, f: (v) => mbPct(v.quarters?.at(-1)?.margin_chg, 1) },
      { h: "P/E vs peers", n: 1, f: (v) => v.valuation?.vs_peers != null ? mbSign(v.valuation.vs_peers, 0) : "—" }, { h: "Own-history P/E", n: 1, f: (v) => v.valuation?.vs_own_history != null ? `${(v.valuation.vs_own_history * 100).toFixed(0)}th pct` : "—" },
      { h: "Notes", f: (v) => `${(v.warnings || []).map((w) => `<div class="small">${chip("warning", "Liquidity / risk")} ${esc(w)}</div>`).join("")}${v.supply && (v.supply.items.length || v.supply.mps) ? `<div class="small muted">Supply (info only): ${v.supply.items.map((i) => esc(i.id)).join(", ") || "—"}${v.supply.mps ? " · " + esc(v.supply.mps.text) : ""}</div>` : ""}` },
      { h: "", f: (v) => `<button class="btn sm" data-rm="${t.id}" data-sym="${esc(v.symbol)}">Remove</button>` }], t.members, "No members yet.");
    const peers = t.peers.length ? `<h3>Suggested peers</h3>${table([{ h: "Stock", f: (p) => stockLink(m, p.symbol) }, { h: "Why", f: (p) => esc(p.reasons.join("; ")) }, { h: "", f: (p) => `<button class="btn sm" data-add="${t.id}" data-sym="${esc(p.symbol)}">Add</button>` }], t.peers)}` : "";
    const q = t.quarters.length ? `<p class="small">${t.quarters.slice(-4).map((x) => `${esc(x.quarter)}: ${(x.share_up * 100).toFixed(0)}% of ${x.members} members up y/y${x.negative ? " " + chip("critical", "negative") : ""}`).join(" · ")}</p>` : "";
    return `<div class="card"><div class="card-head"><h2>${esc(t.name)}</h2><span class="sub">${chip(HEALTH[t.health] || "neutral", t.health)} ${t.thesis_break ? chip("critical", "Thesis break") : ""} ${t.review_due ? chip("warning", "Review due") : ""} <span class="small">${esc(t.health_why)}</span></span></div>
      <p class="small" style="white-space:pre-wrap">${esc(t.thesis)}</p>${q}
      <div class="tbl-wrap"><table><thead><tr><th>Basket vs index</th><th class="n">1 mo</th><th class="n">3 mo</th><th class="n">6 mo</th><th class="n">12 mo</th></tr></thead><tbody><tr><td>excess return</td>${bk}</tr></tbody></table></div>
      <p class="small muted">Theme ${mbPct(t.caps.theme_share, 1)} of the book (cap ${(t.caps.theme_cap * 100).toFixed(0)}%) · per-stock cap ${(t.caps.stock_cap * 100).toFixed(0)}%${t.caps.over ? " " + chip("warning", "Over the theme cap") : ""}${t.caps.stocks_over.length ? " " + chip("warning", "Over the stock cap: " + t.caps.stocks_over.join(", ")) : ""}${t.review_date ? ` · review ${fmt.date(t.review_date)}` : ""}</p>
      ${mem}${peers}
      <div class="mb-form"><label>Add a stock <input data-addsym="${t.id}" placeholder="symbol"></label><button class="btn sm" data-addbtn="${t.id}">Add</button></div></div>`;
  }).join("");
  root.innerHTML = `<div class="card"><div class="card-head"><h2>New theme</h2><span class="sub">your conviction themes: a written thesis, then members; the system tracks the evidence from results every quarter</span></div>
    <div class="mb-form"><label>Name <input id="mt-name" maxlength="80"></label><label class="grow">Thesis <input id="mt-thesis" maxlength="4000" placeholder="why this theme should work, what would prove it"></label><label>Words (news / filings) <input id="mt-kw" placeholder="defence, drone"></label><button class="btn primary" id="mt-save">Create</button></div>
    <p class="small muted">Supply items (OFS, QIP, promoter selling) are shown as information only; a thesis break comes from the business: two negative quarters of revenue, profit, margin or the evidence you type (gross margin, order inflow, export orders).</p></div>` + (cards || '<div class="card muted">No themes yet. Create one, or add one from the Theme radar.</div>');
  act($("#mt-save", root), () => mbPost(m, "/theme", { name: $("#mt-name").value.trim(), thesis: $("#mt-thesis").value.trim(), keywords: $("#mt-kw").value.split(",").map((x) => x.trim()).filter(Boolean) }), "Theme created");
  $$("[data-addbtn]", root).forEach((b) => act(b, () => mbPost(m, `/theme/${b.dataset.addbtn}/member`, { symbol: $(`[data-addsym="${b.dataset.addbtn}"]`, root).value.trim() }), "Added"));
  $$("[data-add]", root).forEach((b) => act(b, () => mbPost(m, `/theme/${b.dataset.add}/member`, { symbol: b.dataset.sym }), "Added"));
  $$("[data-rm]", root).forEach((b) => act(b, () => mbPost(m, `/theme/${b.dataset.rm}/member`, { symbol: b.dataset.sym, add: false }), "Removed"));
}

/** The radar's own history test, said plainly above the live radar: how many themes it flagged before the price had already recognised them. */
function mbRadarRecord(RS) {
  if (!RS) return `<div class="banner warning"><div class="ico">!</div><div class="grow"><b>The radar has not been tested on history yet.</b> Until it is, treat a flag as an idea to look at, not as a signal. Run it on the History tab.</div></div>`;
  const ld = RS.lead || {}, h = RS.horizons || {}, last = Object.keys(h).sort((a, b) => parseInt(a) - parseInt(b)).pop(), i = last ? h[last] : null;
  if (!ld.moves) return `<div class="banner info"><div class="ico">i</div><div class="grow">History test: no theme moved enough for the lead time to be measured${RS.reason ? ` (${esc(RS.reason)})` : ""}.</div></div>`;
  const bad = !ld.caught_before;
  const vs = i && i.flagged && i.flagged.all && i.random_sector_avg != null ? ` At ${esc(last)} sessions the flagged themes returned ${mbSign(i.flagged.all.avg)} after costs against ${mbSign(i.random_sector_avg)} for random sector baskets.` : "";
  return `<div class="banner ${bad ? "critical" : "warning"}"><div class="ico">!</div><div class="grow"><b>History test: the radar flagged ${ld.caught_before || 0} of ${ld.moves} themes before the price had recognised them${ld.median_lead_sessions != null ? ` (median lead ${ld.median_lead_sessions} sessions)` : ""}.</b>${bad ? " It has not shown that it leads the market: it describes what already moved." : ""}${vs} Read a flag as an idea to look at, never as a signal to buy.</div></div>`;
}

function mbRadar(root, m, d, act) {
  const r = d.radar;
  const ST = { emerging: ["positive", "Emerging"], watch: ["warning", "Watch"], quiet: ["neutral", "Quiet"], unknown: ["neutral", "Not enough data"] };
  const head2 = `<div class="card"><div class="card-head"><h2>Theme radar</h2><span class="sub">${r ? `as of ${fmt.date(r.as_of)}` : "not run yet"} <button class="btn sm primary" id="rd-run">Run radar</button></span></div>
    <p class="small muted">Finds sectors, industries and keyword themes where earnings are accelerating across the group, order books grow, institutions are buying, policy items appear, mentions rise and capital arrives — each from data public on the day. You decide; adding a theme only creates a thesis draft and a watch list in bucket 5.</p></div>`;
  const record = mbRadarRecord(d.radar_study);
  if (!r || !r.units) { root.innerHTML = head2 + record; act($("#rd-run", root), () => mbPost(m, "/radar"), "Radar updated"); return; }
  const units = r.units.filter((u) => u.status === "emerging" || u.status === "watch");
  const rest = r.units.filter((u) => u.status !== "emerging" && u.status !== "watch");
  const card = (u) => {
    const [k, l] = ST[u.status] || ST.unknown;
    const sig = (u.signals || []).map((s) => `<li><span class="chip ${s.known ? (s.score >= 0.5 ? "positive" : "neutral") : "neutral"}"><i></i>${s.known ? (s.score * 100).toFixed(0) : "?"}</span> <b>${esc(s.label)}</b> <span class="small muted">${esc(s.text)}</span></li>`).join("");
    const mem = (u.members_ranked || []).length ? table([
      { h: "#", n: 1, f: (x) => x.rank }, { h: "Stock", f: (x) => stockLink(m, x.symbol) }, { h: "Revenue y/y", n: 1, f: (x) => mbPct(x.rev_yoy, 0) }, { h: "Profit y/y", n: 1, f: (x) => mbPct(x.np_yoy, 0) },
      { h: "Screen", f: (x) => x.screened_in ? chip("positive", "Passes") : chip("neutral", "Not screened in") },
      { h: "Why / flags", f: (x) => `<span class="small">${esc(x.why.join("; "))}</span>${x.flags.map((f) => " " + chip("warning", f)).join("")}${x.liquid ? "" : " " + chip("warning", "Thin volume")}` }], u.members_ranked) : "";
    const b = u.basket || {};
    return `<details class="card" ${u.status === "emerging" ? "open" : ""}><summary><b>${esc(u.name)}</b> <span class="small muted">${esc(u.kind)} · ${u.members} stocks</span> ${chip(k, l)} <b>${u.score == null ? "—" : (u.score * 100).toFixed(0) + "%"}</b>
      ${u.already_moved ? chip("warning", "Already moved: 6 months " + mbSign(b.m6 - b.m6_idx, 0) + " vs index") : ""}</summary>
      <ul class="mb-crit">${sig}</ul>${mem}
      ${(u.suggested || []).length ? `<div class="mb-form"><span class="small">Add the theme with its top ${u.suggested.length}: <b>${u.suggested.map(esc).join(", ")}</b></span><button class="btn primary sm" data-adopt="${esc(u.key)}">Add to bucket 5</button></div>` : ""}</details>`;
  };
  root.innerHTML = head2 + record + (units.map(card).join("") || '<div class="card muted">No theme is emerging or on watch right now.</div>') +
    (rest.length ? `<details class="card"><summary>Other units (${rest.length})</summary>${table([{ h: "Unit", f: (u) => esc(u.name), s: (u) => u.name }, { h: "Kind", f: (u) => esc(u.kind) }, { h: "Stocks", n: 1, f: (u) => u.members }, { h: "Strength", n: 1, f: (u) => u.score == null ? "—" : (u.score * 100).toFixed(0) + "%", s: (u) => u.score }, { h: "Status", f: (u) => chip(...(ST[u.status] || ST.unknown)) }, { h: "Why", f: (u) => `<span class="small muted">${esc((u.reasons || [])[0] || "")}</span>` }], rest, "", { sort: [3, "desc"] })}</details>` : "") +
    `<p class="small muted">${(r.limits || []).map(esc).join(" ")}</p>`;
  act($("#rd-run", root), () => mbPost(m, "/radar"), "Radar updated");
  $$("[data-adopt]", root).forEach((b) => act(b, () => mbPost(m, "/radar/adopt", { key: b.dataset.adopt }), (x) => `${x.created ? "Theme created" : "Theme updated"} with ${x.members.length} stock(s): see Themes`));
}

function mbScoreboard(root, m, d) {
  const sb = d.scoreboard;
  if (!sb.rows.length) { root.innerHTML = `<div class="card muted">${esc(sb.note || "No positions logged yet.")}</div>`; return; }
  const wins = sb.windows || [];
  const t = table([
    { h: "", f: (r) => `<b>${esc(r.name)}</b>${r.kind === "index" ? ' <span class="small muted">index</span>' : r.kind === "system" ? ' <span class="small muted">system</span>' : ""}` },
    { h: "Since start", n: 1, f: (r) => mbSign(r.since), s: (r) => r.since },
    ...wins.map((w) => ({ h: `${w} sessions`, n: 1, f: (r) => mbSign(r[String(w)]), s: (r) => r[String(w)] })),
    { h: "Worst drawdown", n: 1, f: (r) => mbPct(r.max_dd), s: (r) => r.max_dd }, { h: "vs index", n: 1, f: (r) => r.vs_index != null ? mbSign(r.vs_index) : "—" },
    { h: "Tiers", f: (r) => mbTiers(r.tiers) }], sb.rows);
  const key = `<ul class="small"><li><b>1</b> beats Me (your whole book, same days)</li><li><b>2</b> beats the index by the margin after costs and tax</li><li><b>3</b> drawdown no worse than the index</li><li><b>4</b> ahead of the index in most calendar quarters. The tier counts passes in a row; hover a mark for the numbers. System rows are already after costs; your book and buckets are charged half a round trip on every logged trade.</li></ul>`;
  const avg = (sb.average_two_week || []).length ? `<div class="card"><div class="card-head"><h2>Average 2-week return</h2><span class="sub">mean 10-session return, after costs where the source has them</span></div>${table([{ h: "", f: (r) => esc(r.name) }, { h: "Average", n: 1, f: (r) => mbSign(r.ret, 2) }, { h: "Cases", n: 1, f: (r) => r.n ?? "" }], sb.average_two_week)}</div>` : "";
  const prov = sb.provisional ? `<div class="banner warning slim"><div class="ico">!</div><div class="grow">${esc(sb.provisional)} <span class="small muted">Details on the Book tab.</span></div></div><div class="section-gap"></div>` : "";
  root.innerHTML = prov + `<div class="card"><div class="card-head"><h2>Me vs the system</h2><span class="sub">100 = the start of your log · buying more is not a gain · ${fmt.date(sb.start)} to ${fmt.date(sb.end)}</span></div><div id="mb-chart"></div>${t}${key}</div>` + avg;
  const s = sb.series;
  if (s && s.dates.length > 1) lineChart($("#mb-chart", root), { dates: s.dates, series: Object.entries(s).filter(([k]) => k !== "dates").map(([k, v], i) => ({ name: k, values: v, color: cssVar(`--s${(i % 6) + 1}`) })), height: 240, yFmt: (v) => v == null ? "—" : v.toFixed(1), baseline: 100 });
}

function mbLog(root, m, d, money) {
  const rows = d.log;
  const out = (o, k) => o && o[k] ? `${mbSign(o[k].ret)} <span class="small muted">vs index ${mbSign(o[k].excess)}</span>` : '<span class="muted">not yet</span>';
  root.innerHTML = `<div class="card"><div class="card-head"><h2>Decision log</h2><span class="sub">your buys, adds and sells with your reason, the system's view at that moment, and what the stock did after 20 and 60 sessions</span></div>${table([
    { h: "Date", f: (r) => fmt.date(r.event_date), s: (r) => r.event_date }, { h: "Stock", f: (r) => stockLink(m, r.symbol) }, { h: "Bucket", f: (r) => esc(d.labels[r.bucket] || "—") },
    { h: "Action", f: (r) => esc(r.kind) }, { h: "Qty × price", n: 1, f: (r) => `${fmt.qty(r.qty)} × ${fmt.price(r.price, m)}` },
    { h: "Plan", f: (r) => r.beyond_plan ? chip("warning", "Beyond plan") + `<div class="small">${(r.warnings || []).map(esc).join("; ")}</div>` : chip("positive", "In plan") },
    { h: "Your reason", f: (r) => `<span class="small">${esc(r.reason || "")}</span>` },
    { h: "System's view then", f: (r) => { const v = r.system_view || {}; return `<span class="small muted">${[v.evaluator ? "Evaluator " + esc(v.evaluator.verdict) : "", v.marks_rank ? "Marks rank " + v.marks_rank : "", v.pool_rank ? "pool rank " + v.pool_rank : ""].filter(Boolean).join(" · ") || "—"}</span>`; } },
    { h: "After 20 sessions", f: (r) => out(r.outcomes, "20") }, { h: "After 60 sessions", f: (r) => out(r.outcomes, "60") }], rows, "Nothing logged yet. Record a buy, add or sell on the Book tab.")}</div>`;
}

function mbHistory(root, m, d) {
  const S = d.study, RS = d.radar_study;
  const job = (name, label) => `<button class="btn sm" data-job="${name}">${label}</button>`;
  const blocks = (blk) => ["fit", "check"].map((p) => `${p === "fit" ? "choose" : "check"}: ${blk[p].n ? `${mbSign(blk[p].avg)} (index ${mbSign(blk[p].index_avg)}) ` : ""}${mbVerdict(blk[p].verdict)}`).join(" · ");
  const rowsOf = (hz) => Object.entries(hz).flatMap(([h, v]) => Object.entries(v).filter(([, b]) => b && b.all).map(([name, b]) => ({ h, name, b })));
  const NAMES = { single: "One buy", ladder: "Add ladder", on_signal: "Enter on the bounce signal", on_panic_day: "Enter on the first panic day", hold: "Hold one year from the screen" };
  let study = '<div class="muted small">Not run yet.</div>';
  if (S) {
    if (!S.ok && !S.buckets) study = `<p>${esc(S.reason)}</p>`;
    else study = Object.entries(S.buckets).map(([k, b]) => {
      if (!b.ok) return `<h3>${esc(d.labels[k])}</h3><p class="small muted">${esc(b.reason || "")}</p>`;
      const extra = k === "quality_sale" ? Object.entries(b.horizons).map(([h, v]) => `<p class="small">${h} sessions: the ladder minus one buy ${mbSign(v.ladder_minus_single)}; ${((v.ladder_deeper_than_first || 0) * 100).toFixed(0)}% of ladders ended behind a single buy.</p>`).join("")
        : k === "panic_leader" ? `<p class="small">${b.episodes} panic episodes, ${b.with_signal} with a bounce signal.</p>` : k === "compounder" && b.cohort_summary ? `<p class="small">${b.cohort_summary.n} quarterly screens: ahead of the index in ${b.cohort_summary.beat_index}, ahead of random stocks in ${b.cohort_summary.beat_random}.</p>` : "";
      return `<h3>${esc(d.labels[k])} <span class="small muted">${b.events} events · ${esc((b.window || []).join(" to "))}</span></h3>${extra}` + table([
        { h: "Method", f: (r) => esc(NAMES[r.name] || r.name) + ` <span class="small muted">${r.h} sessions</span>` }, { h: "Events", n: 1, f: (r) => r.b.all.n },
        { h: "Average (after costs)", n: 1, f: (r) => mbSign(r.b.all.avg) }, { h: "vs index", n: 1, f: (r) => mbSign(r.b.all.excess) }, { h: "Worst 5%", n: 1, f: (r) => mbPct(r.b.all.worst5) },
        { h: "Fit / check against luck", f: (r) => blocks(r.b) }], rowsOf(b.horizons));
    }).join("") + `<ul class="small muted">${(S.limits || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
  }
  let radar = '<div class="muted small">Not run yet.</div>';
  if (RS) {
    const h = RS.horizons || {};
    radar = (RS.reason ? `<p>${esc(RS.reason)}</p>` : "") + (RS.events ? `<p class="small">${RS.events} flagged themes of ${RS.units} units on ${RS.radar_dates} radar dates (${esc((RS.window || []).join(" to "))}).</p>` : "") + table([
      { h: "Hold", f: (r) => `${r.h} sessions` }, { h: "Hit rate", n: 1, f: (r) => r.i.hit_rate == null ? "—" : `${(r.i.hit_rate * 100).toFixed(0)}% <span class="small muted">(any theme ${(r.i.base_rate * 100).toFixed(0)}%)</span>` },
      { h: "False alarms", n: 1, f: (r) => r.i.false_alarm_rate == null ? "—" : `${(r.i.false_alarm_rate * 100).toFixed(0)}%` }, { h: "Return after costs", n: 1, f: (r) => mbSign(r.i.flagged?.all?.avg) }, { h: "Index", n: 1, f: (r) => mbSign(r.i.flagged?.all?.index_avg) },
      { h: "Random sectors", n: 1, f: (r) => mbSign(r.i.random_sector_avg) }, { h: "Drawdown (avg / worst)", n: 1, f: (r) => r.i.drawdown ? `${mbPct(r.i.drawdown.basket_avg, 0)} / ${mbPct(r.i.drawdown.basket_worst, 0)}` : "—" },
      { h: "Fit / check", f: (r) => r.i.flagged ? blocks(r.i.flagged) : "—" }], Object.entries(h).map(([k, i]) => ({ h: k, i })), "No flagged themes.");
    const ld = RS.lead || {};
    if (ld.moves) radar += `<p class="small">Themes price recognised (6-month basket beat the index by ${(RS.thresholds.recognise_excess * 100).toFixed(0)}%): <b>${ld.moves}</b>; flagged earlier: <b>${ld.caught_before}</b>${ld.median_lead_sessions != null ? `; median lead <b>${ld.median_lead_sessions}</b> sessions` : ""}.${ld.already_running ? ` ${ld.already_running} more were already running when the test started and are not counted.` : ""}</p>` + table([
      { h: "Theme", f: (x) => esc(x.name) }, { h: "Flagged", f: (x) => x.flagged ? fmt.date(x.flagged) : chip("critical", "missed") }, { h: "Price recognised", f: (x) => fmt.date(x.recognised) }, { h: "Lead (sessions)", n: 1, f: (x) => x.lead_sessions ?? "—" }], ld.detail);
    radar += `<ul class="small muted">${(RS.limits || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
  }
  root.innerHTML = `<div class="card"><div class="card-head"><h2>History tests: buckets 1-3</h2><span class="sub">${S ? "run " + esc((S.created_at || "").slice(0, 16).replace("T", " ")) : ""} ${job("mybook-study", "Run (both markets, ≈10 min)")}</span></div>
    <p class="small muted">Point in time, the same rules as the live screens. The first 60% of events choose, the last 40% check. “Above / inside / below luck” compares the average with random liquid stocks bought the same days. Bucket 4 (luck / penny) is tracked only: delisted and suspended stocks drop out of the data, so a history test would flatter it.</p>${study}</div>
    <div class="card"><div class="card-head"><h2>History test: Theme radar</h2><span class="sub">${RS ? "run " + esc((RS.created_at || "").slice(0, 16).replace("T", " ")) : ""} ${job("mybook-radar-study", "Run (≈15 min)")}</span></div>
    <p class="small muted">Did the radar flag themes before their big moves, how early, and what did it get wrong? Baskets are bought the day after the flag, after costs, against the index and random sector baskets.</p>${radar}</div>`;
  $$("[data-job]", root).forEach((b) => b.addEventListener("click", async () => { b.disabled = true; try { await api(`/api/jobs/${b.dataset.job}`, { method: "POST" }); toast("Started: see Data > Jobs; reload this tab when it finishes", "positive"); } catch (e) { toast(e.message || "Couldn't start"); b.disabled = false; } }));
}

/* ------------------------------------------------------------------ Markets > World */
const WSHORT = { nifty50: "N50", niftybank: "BANK", nifty500: "N500", niftyit: "IT", indiavix: "iVIX", spx: "SPX", ixic: "COMP", ndx: "NDX", dji: "DJI", rut: "R2K",
  vix: "VIX", n225: "N225", hsi: "HSI", kospi: "KOSPI", usdinr: "INR", dxy: "DXY", us10y: "10Y", brent: "BRENT", gold: "GOLD" };
// Categorical slots in fixed order (the first four are the theme's own series colours); a series keeps its slot while it is selected.
const WSLOTS = ["--s1", "--s2", "--s3", "--s4", "#e87ba4", "#0ca30c", "#6250d6", "#e34948"];
const wColor = (key, keys) => { const i = keys.indexOf(key) % WSLOTS.length; const c = WSLOTS[i < 0 ? 0 : i]; return c.startsWith("--") ? cssVar(c) : c; };
const wNum = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const wChg = (v, kind) => v == null ? "—" : kind === "yield" ? `${v > 0 ? "+" : ""}${(v * 100).toFixed(0)} bp` : fmt.pct(v, 2);
const W_DEFAULT = { keys: ["nifty50", "spx"], view: "rebased", range: "1Y", log: false, num: "nifty50", den: "spx", rebase: false,
  ckeys: ["nifty50", "niftybank", "spx", "ixic", "rut", "vix", "indiavix", "n225", "hsi", "usdinr", "us10y", "brent", "gold"], cwin: "1Y", cfreq: "daily",
  ra: "nifty50", rb: "spx", rbasis: "aligned", rspan: "3Y" };
const wState = () => { try { return { ...W_DEFAULT, ...JSON.parse(store.get("world", "{}")) }; } catch { return { ...W_DEFAULT }; } };
const wSave = (st) => store.set("world", JSON.stringify(st));

