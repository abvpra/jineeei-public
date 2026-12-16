async function pagePrediction(m = store.get("pred-m", "IN")) {
  m = (m || "IN").toUpperCase(); store.set("pred-m", m);
  main().innerHTML = head("Prediction", "Stocks ranked by Marks: a 0–100 score from valuation, institutional buying, results, comeback record, momentum, quality and news.",
    seg("pm", [["IN", "India"], ["US", "US"]], m)) + '<div id="pred"><div class="loading">Scoring the liquid universe… (first time up to ~30 s)</div></div>';
  onSeg(main(), "pm", (v) => { location.hash = `#/prediction/${v}`; });
  const box = $("#pred");
  let d;
  try { d = await api(`/api/prediction/${m}`, { timeout: 180000 }); }
  catch (e) { showError(box, e, { title: "Couldn't compute marks", retry: () => pagePrediction(m), kind: e.code === "no_data" ? "warning" : "critical" }); return; }
  const comps = d.components, defaults = Object.fromEntries(comps.map((c) => [c.key, c.weight]));
  let w = loadWeights(m, comps), showAll = false;
  const bt = d.backtest;
  const btLine = !bt ? "The price-based marks haven't been tested yet (the nightly Marks job runs the test)."
    : !bt.ok ? `Test not possible yet: ${esc(bt.reason)}.`
    : `Tested on history (${esc(bt.components.map((k) => comps.find((c) => c.key === k)?.label || k).join(", "))}): the top ${bt.top} each month beat the liquid universe by ${fmt.pct(bt.top_excess, 2)} a month on average, vs a luck band of ${fmt.pct(bt.band[0], 2)} to ${fmt.pct(bt.band[1], 2)}: <strong>${bt.verdict === "outside" && bt.top_excess > 0 ? "better than luck" : bt.verdict === "outside" ? "worse than luck" : "no better than luck"}</strong>.`;
  box.innerHTML = `
    <div class="banner warning"><div class="ico">!</div><div class="grow"><b>A ranking to research, not buy advice</b>
      ${btLine} Fundamental and news marks have no track record yet; the nightly snapshot builds one. Ranking as of ${fmt.date(d.as_of)} · ${esc(d.source)}.</div></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2 id="top-title">Marks ranking</h2><span class="sub">liquid universe · click a stock for its full breakdown</span></div>
      <div id="top"></div>
      <div class="controls" style="margin-top:10px"><button class="btn" id="more">Show top 100</button><span class="small muted" id="partial"></span></div></div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><h2>Weights</h2><span class="sub">try your own · saved in this browser</span></div><div id="weights"></div>
        <div class="controls" style="margin-top:10px"><button class="btn" id="reset">Reset to defaults</button></div>
        <p class="explain">Defaults come from config/marks.toml. Research on Indian stocks (1995–2021) found quality and momentum the strongest factors and low P/E slightly negative, so those carry the most and least weight. Components marked ★ are yours.</p></div>
      <div class="card"><div class="card-head"><h2>Has it worked?</h2><span class="sub">price-based marks, monthly, walk-forward</span></div><div id="bt"></div></div>
    </div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Data behind the marks</h2><span class="sub">share of liquid stocks each component could score</span></div><div id="fresh"></div></div>`;

  const renderTop = () => {
    const rows = rescore(d.rows, w).sort((a, b) => (b.coverage >= d.eligible_coverage) - (a.coverage >= d.eligible_coverage) || (b.total ?? -1) - (a.total ?? -1));
    const n = showAll ? 100 : 25, shown = rows.slice(0, n), partial = shown.filter((r) => r.coverage < d.eligible_coverage).length;
    const active = comps.filter((c) => w[c.key] > 0);
    $("#top-title").textContent = `Marks ranking · top ${n}`;
    $("#top").innerHTML = table([
      { h: "#", n: 1, f: (r) => String(rows.indexOf(r) + 1) },
      { h: "Stock", f: (r) => `<a href="#/stock/${m}/${encodeURIComponent(r.symbol)}/marks">${esc(r.symbol)}</a><div class="small muted">${esc((r.name || "").slice(0, 28))}</div>` },
      { h: "Marks", f: (r) => marksBar(r.total) + (r.coverage < d.eligible_coverage ? ` ${chip("warning", "partial data")}` : "") },
      ...active.map((c) => ({ h: SHORT[c.key] || c.label, n: 1, f: (r) => DEDUCT.has(c.key) ? heatNeg(r.scores[c.key]) : heat(r.scores[c.key]) })),
      { h: "Close", n: 1, f: (r) => fmt.price(r.detail.close, m) },
      { h: "1M", n: 1, f: (r) => delta(r.detail.ret_1m) },
    ], shown);
    $("#partial").textContent = partial ? `${partial} shown with partial data (under ${fmt.pctPlain(d.eligible_coverage)} of the weight has data).` : "";
  };
  const renderWeights = () => {
    const row = (c) => `<label class="wrow" title="${esc(c.hint || "")}"><span>${c.source === "you" ? "★ " : ""}${esc(c.label)}${OPTIONAL.has(c.key) || DEDUCT.has(c.key) ? covNote(c.coverage) : ""}</span>
      <input type="range" min="0" max="30" step="1" value="${w[c.key]}" data-w="${c.key}"><b class="num" id="wv-${c.key}">${w[c.key]}</b></label>`;
    const main_ = comps.filter((c) => !EXTRA.has(c.key)), extra = comps.filter((c) => EXTRA.has(c.key));
    $("#weights").innerHTML = `<div class="weights">${main_.map(row).join("")}</div>`
      + (extra.length ? `<h4 style="margin:14px 0 6px">News and events</h4><div class="weights">${extra.map(row).join("")}</div>
        <p class="explain"><b>Positive news</b> adds marks for stocks with good-news headlines in the last 3 weeks. <b>Negative news</b> scores each stock 0–100 for bad news and <u>takes marks off</u>: weight 10 of a total 100 = up to 10 marks off. <b>Day before an event</b> scores stocks with results or a dividend date tomorrow by how they usually moved around their own past ones. All three start at 0 until the test shows they help.</p>` : "");
    $$("[data-w]").forEach((el) => el.addEventListener("input", () => {
      w[el.dataset.w] = +el.value; $(`#wv-${el.dataset.w}`).textContent = el.value;
      store.set(`marks-w-${m}`, JSON.stringify(w)); renderTop();
    }));
  };
  renderTop(); renderWeights();
  $("#more").addEventListener("click", () => { showAll = !showAll; $("#more").textContent = showAll ? "Show top 25" : "Show top 100"; renderTop(); });
  $("#reset").addEventListener("click", () => { w = { ...defaults }; store.set(`marks-w-${m}`, "{}"); renderWeights(); renderTop(); });

  // validation
  const b = $("#bt");
  if (bt?.ok) {
    let cum = 0; const cs = bt.series.map(([dte, x]) => [dte, (cum = (1 + cum) * (1 + x) - 1)]);
    b.innerHTML = `<div class="grid g3 mini">
        <div class="tile"><div class="label">Top ${bt.top} vs universe</div><div class="value sm">${delta(bt.top_excess, 2)}</div><div class="meta">per month · ${bt.months} months</div></div>
        <div class="tile"><div class="label">Luck band (95%)</div><div class="value sm num">${fmt.pct(bt.band[0], 2)} to ${fmt.pct(bt.band[1], 2)}</div><div class="meta">random ${bt.top} stocks each month</div></div>
        <div class="tile"><div class="label">Months beating it</div><div class="value sm">${fmt.pctPlain(bt.hit_rate)}</div><div class="meta">${fmt.date(bt.from)} – ${fmt.date(bt.to)}</div></div></div>
      <div class="section-gap"></div><div id="ch-bt"></div>
      <p class="explain">Cumulative excess return of the monthly top ${bt.top}, before costs. Only price-based marks can be tested now; fundamentals, holdings and news join the test as nightly snapshots accumulate. Last computed ${esc((bt.computed || "").replace("T", " "))}.</p>`;
    lineChart($("#ch-bt"), { dates: cs.map((x) => x[0]), series: [{ name: "Top 10 minus universe", color: cssVar("--s1"), values: cs.map((x) => x[1]) }], baseline: 0, height: 180, yFmt: (v) => fmt.pct(v, 0), tipFmt: (v) => fmt.pct(v, 1) });
  } else b.innerHTML = `<div class="muted small">${bt ? esc(bt.reason || "Not enough history.") : "Not run yet. Data page → “Compute marks”, or wait for the nightly run."}</div>`;

  // data coverage
  $("#fresh").innerHTML = table([
    { h: "Component", f: (c) => `${c.source === "you" ? "★ " : ""}${esc(c.label)}` },
    { h: "Weight", n: 1, f: (c) => String(c.weight) },
    { h: "Stocks scored", f: (c) => `<span class="pbar"><i style="width:${Math.round(c.coverage * 100)}%"></i></span> ${fmt.pctPlain(c.coverage)}` },
    { h: "If missing", f: (c) => c.coverage < 0.5 ? `<span class="small ink2">${esc(c.hint || "")}</span>` : '<span class="small muted">—</span>' },
  ], comps) + `<div class="section-gap"></div>` + table([
    { h: "Source", f: (r) => esc(r.what) }, { h: "Stocks / items", n: 1, f: (r) => fmt.num(r.n) }, { h: "Latest", f: (r) => fmt.date(r.latest) },
  ], d.freshness);
}

/* -- Stock > Ranking: where this stock stands in every ranking the system keeps ------------------ */
const RK_KIND = { marks: ["info", "Marks"], rule: ["neutral", "Movers rule"], model: ["good", "Model"], ensemble: ["good", "Ensemble"] };
// ---------------------------------------------------------------------------------------------------------------- Stock > Chat
// Advice only: the rules write the verdict, the model (local Ollama by default, or Anthropic) writes the explanation. Nothing here places an order.
const CHAT_HEADS = ["Why", "Risks / what would change it", "Levels", "Your position", "Sources", "Case against (not the verdict)"];
function chatHtml(text, spans = []) {
  const link = (h) => h.replace(/https?:\/\/[^\s<)]+/g, (u) => `<a href="${u}" target="_blank" rel="noopener noreferrer">${u}</a>`);
  let out = "", at = 0;
  for (const s of [...spans].sort((a, b) => a.start - b.start)) {
    if (s.start < at) continue;
    out += link(esc(text.slice(at, s.start))) + `<mark class="unverified" title="Not found in the fact pack or the tool results">${esc(text.slice(s.start, s.end))}</mark>`;
    at = s.end;
  }
  out += link(esc(text.slice(at)));
  const heads = CHAT_HEADS.map((h) => esc(h).replace(/[()/]/g, "\\$&")).join("|");
  return out.replace(new RegExp(`(^|\\n)\\s*(${heads}):`, "g"), (_, a, h) => `${a}<b class="chat-h">${h}:</b>`);
}
function chatVerdictHead(v, m) {
  const kind = { Buy: "good", Add: "good", Hold: "neutral", Review: "warning", "Hold, don't add yet": "warning", Trim: "serious", Sell: "critical", Avoid: "critical" }[v.action] || "neutral";
  return `<div class="chat-verdict">${chip(kind, v.action)} <b>${esc(v.line)}</b></div>`;
}
function chatFoot(v, meta, provider) {
  const rules = (v.rules || []).map((r) => r.label).join("; ");
  const bits = [];
  if (meta?.unverified_n) bits.push(`<span class="chip warning"><i></i>${meta.unverified_n} number${meta.unverified_n === 1 ? "" : "s"} unverified</span>`);
  if (meta?.conflicts?.length) bits.push(`<span class="chip serious"><i></i>the rules' verdict stands: ${esc(v.action)}</span>`);
  return `<div class="chat-foot small muted">Verdict (rules): <b>${esc(v.action)}</b>${rules ? ` · fired: ${esc(rules)}` : ""}${bits.length ? `<div>${bits.join(" ")}</div>` : ""}
    <div>Not financial advice.${provider && provider !== "none" ? ` · ${esc(provider)}` : ""}</div></div>`;
}
async function chatStream(path, body, onEvent) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 300000);
  try {
    const r = await fetch(path, { method: "POST", signal: ctl.signal, headers: { "Content-Type": "application/json", "X-Jineeei-Action": "1", Accept: "text/event-stream" }, body: JSON.stringify(body) });
    if (!r.ok) { const j = await r.json().catch(() => null); throw new ApiError(j?.error || `HTTP ${r.status}`, { hint: j?.hint, code: j?.code, status: r.status }); }
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).split("\n").find((l) => l.startsWith("data:"));
        buf = buf.slice(i + 2);
        if (line) { try { onEvent(JSON.parse(line.slice(5))); } catch { /* a broken chunk is skipped */ } }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") throw new ApiError("The answer took too long.", { code: "timeout" });
    throw e;
  } finally { clearTimeout(timer); }
}
async function renderStockChat(m, sym, el) {
  el.innerHTML = '<div class="loading">Reading the data…</div>';
  const base = `/api/stock/${m}/${encodeURIComponent(sym)}/chat`;
  let st, vd;
  try { [st, vd] = await Promise.all([api(base, { nocache: true }), api(`${base}/verdict`, { method: "POST" })]); }
  catch (e) { showError(el, e, { title: "No verdict for this stock", retry: () => renderStockChat(m, sym, el), kind: e.code === "not_found" ? "warning" : "critical" }); return; }
  let provider = store.get("chat-provider", st.providers.default);
  if (!["ollama", "anthropic"].includes(provider)) provider = "ollama";
  let thread = st.thread, busy = false, usage = st.usage, hit = vd.hit_rate || st.hit_rate;
  const V = vd.verdict, price = V.price;
  const chips = st.chips.map((c) => c.replace("{N}", "10").replace("{P}", price ? price.toFixed(2) : "")).filter((c) => price || !c.includes("{"));
  const provNote = () => {
    const p = st.providers;
    if (provider === "anthropic") return `<div class="banner warning"><div class="ico">!</div><div><b>Anthropic (${esc(p.anthropic.model)}) is selected.</b> Your question, this stock's fact pack and your holdings in it are sent to Anthropic. ${p.anthropic.key_set ? "" : "<b>No API key is set on the server</b> (add the Anthropic key to the server's .env file), so it will not answer."}</div></div>`;
    return `<div class="small muted">Local model (${esc(p.ollama.model)}) in use: your holdings stay on this machine.${p.ollama.reachable === false ? ' <b class="down-text">Ollama is not reachable right now; the rules will answer alone.</b>' : ""}</div>`;
  };
  const usageLine = () => `Questions today ${usage.questions_today} of ${usage.daily_cap} · Anthropic ${usage.month} $${usage.month_usd.toFixed(2)} of $${usage.monthly_budget_usd.toFixed(2)}`;
  const hz = Object.keys(hit?.horizons || {});
  const tiles = hz.map((h) => { const x = hit.horizons[h]; return `<div class="tile"><div class="label">Hit rate after ${h} sessions</div><div class="value sm">${x.enough ? fmt.pctPlain(x.hit_rate, 0) : "too few"}</div><div class="meta">${x.n} scored${x.enough ? "" : ` (needs ${hit.min_n})`}${x.mean_excess == null ? "" : ` · mean ${fmt.pct(x.mean_excess, 1)} vs index`}</div></div>`; }).join("");
  const outCell = (h) => (r) => { const o = (r.outcomes || {})[h]; return o ? `${o.excess == null ? "—" : fmt.pct(o.excess, 1)} ${o.hit == null ? "" : o.hit ? '<span class="up-text">✓</span>' : '<span class="down-text">✗</span>'}` : '<span class="muted">pending</span>'; };
  const levels = (V.levels || []).map((l) => `<tr><td>${esc(l.label)}</td><td class="num">${fmt.price(l.px, m)}</td></tr>`).join("");
  const li = (a) => (a && a.length ? `<ul>${a.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : '<div class="muted small">none</div>');
  el.innerHTML = `
    <div class="card"><div class="card-head"><h2>Verdict · ${esc(sym)} <span class="ink2">${esc(vd.name || "")}</span></h2><span class="sub">fixed rules · closes of ${fmt.date(V.as_of)} · the chat model cannot change it</span></div>
      ${chatVerdictHead(V, m)}
      <div class="grid g2" style="margin-top:10px">
        <div><div class="label">Rules that fired</div>${V.rules.length ? `<ul class="chat-rules">${V.rules.map((r) => `<li><b>${esc(r.label)}</b> — ${esc(r.text)}</li>`).join("")}</ul>` : '<div class="muted small">None: the base reading stands.</div>'}
          ${V.plan_after_results ? `<p class="small">${esc(V.plan_after_results)}</p>` : ""}${(V.context || []).map((c) => `<div class="small muted">${esc(c)}</div>`).join("")}</div>
        <div><div class="label">What would improve the view</div>${li(V.triggers_up)}<div class="label">What would worsen it</div>${li(V.triggers_down)}</div>
      </div>
      ${levels ? `<div class="label" style="margin-top:8px">Price levels</div><table class="t chat-levels"><tbody>${levels}</tbody></table>` : ""}
      ${(vd.gaps || []).length ? `<p class="small muted">Not in the data: ${vd.gaps.map(esc).join("; ")}.</p>` : ""}
      <p class="small muted">Not financial advice. Valuation and the market's drawdown are context only, never a trigger.</p></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Ask about ${esc(sym)}</h2><span class="sub" id="chat-usage">${usageLine()}</span></div>
      <div class="controls"><div class="field">Model${seg("chatprov", [["ollama", "Local (Ollama)"], ["anthropic", "Anthropic"]], provider)}</div>
        <button class="btn" id="chat-new" type="button">New chat</button><button class="btn" id="chat-news" type="button" title="Runs the news collector for this symbol only">Refresh news</button></div>
      <div id="chat-prov">${provNote()}</div>
      <div id="chat-log" class="chat-log" aria-live="polite"></div><div id="chat-status" class="small muted"></div>
      <div class="chat-chips">${chips.map((c) => `<button class="btn chip-btn" type="button" data-chip="${esc(c)}">${esc(c)}</button>`).join("")}</div>
      <div class="chat-input"><textarea id="chat-q" rows="2" maxlength="1000" placeholder="Ask about ${esc(sym)}: it answers only from the fact pack and read-only lookups"></textarea><button class="btn primary" id="chat-send" type="button">Send</button></div></div>
    <div class="section-gap"></div>
    <div class="card"><div class="card-head"><h2>Past verdicts for ${esc(sym)}</h2><span class="sub">scored against the index after 10, 20 and 60 sessions · never used to tune a rule</span></div>
      ${tiles ? `<div class="grid g3">${tiles}</div><div class="section-gap"></div>` : ""}
      ${table([{ h: "Shown", f: (r) => fmt.date(r.as_of) }, { h: "Verdict", f: (r) => `<b>${esc(r.action)}</b>` }, { h: "Close", f: (r) => fmt.price(r.price, m) },
        { h: "Rules fired", f: (r) => esc((r.rules || []).join(", ") || "—") }, { h: "10 sessions vs index", f: outCell("10") }, { h: "20", f: outCell("20") }, { h: "60", f: outCell("60") }], vd.verdicts || st.verdicts || [], "No verdicts stored yet.")}</div>`;
  const log = $("#chat-log", el), status = $("#chat-status", el), q = $("#chat-q", el), send = $("#chat-send", el);
  const bubble = (role, html) => { const d = document.createElement("div"); d.className = `chat-msg ${role}`; d.innerHTML = html; log.appendChild(d); log.scrollTop = log.scrollHeight; return d; };
  const draw = (r) => {
    if (r.role === "user") return bubble("user", `<div>${esc(r.text)}</div>`);
    const v = r.verdict || V, meta = r.meta || {};
    return bubble("assistant", `${chatVerdictHead(v, m)}<div class="chat-text">${chatHtml(r.text, meta.unverified || [])}</div>${meta.fallback ? "" : chatFoot(v, meta, r.provider)}
      <div class="small muted">${esc(r.provider || "")}${r.model ? ` · ${esc(r.model)}` : ""}${r.tokens ? ` · ${fmt.num(r.tokens)} tokens` : ""}${r.cost ? ` · $${(+r.cost).toFixed(4)}` : ""}</div>`);
  };
  st.history.forEach(draw);
  if (!st.history.length) bubble("note", '<div class="muted small">No questions yet for this stock. Try a chip below. The fact pack is rebuilt from the data for every question.</div>');
  onSeg(el, "chatprov", (v) => { provider = v; store.set("chat-provider", v); $$('[data-seg="chatprov"] button', el).forEach((b) => b.classList.toggle("on", b.dataset.v === v)); $("#chat-prov", el).innerHTML = provNote(); });
  const ask = async (text) => {
    text = text.trim();
    if (!text || busy) return;
    busy = true; send.disabled = true; q.value = "";
    $$(".chat-msg.note", log).forEach((n) => n.remove());
    draw({ role: "user", text });
    let acc = "", box = null, startEv = null, spans = [];
    const paint = () => { if (box) box.querySelector(".chat-text").innerHTML = chatHtml(acc, spans); log.scrollTop = log.scrollHeight; };
    try {
      await chatStream(base, { question: text, provider, thread }, (e) => {
        if (e.type === "start") {
          startEv = e; thread = e.thread;
          box = bubble("assistant", `${chatVerdictHead(e.verdict, m)}<div class="chat-text"></div><div class="small muted">${esc(e.provider)} · ${esc(e.model)}${e.sends_holdings_off_machine ? " · sent to Anthropic" : " · local"}</div>`);
          status.textContent = "Writing…";
        } else if (e.type === "text") { acc += e.t; paint(); }
        else if (e.type === "tool") status.textContent = `Looking up: ${e.name}…`;
        else if (e.type === "fallback") {
          acc = e.text; box = box || bubble("assistant", '<div class="chat-text"></div>'); paint();
          box.insertAdjacentHTML("afterbegin", `<div class="banner warning"><div class="ico">!</div><div>${esc(e.notice)}</div></div>`);
        } else if (e.type === "check") {
          if (e.text != null) acc = e.text;
          spans = e.unverified || []; paint();
          if (box) box.insertAdjacentHTML("beforeend", chatFoot(startEv.verdict, { unverified_n: e.unverified_n, conflicts: e.conflicts }, startEv.provider));
          if (e.note && box) box.insertAdjacentHTML("beforeend", `<div class="banner warning"><div class="ico">!</div><div>${esc(e.note)}</div></div>`);
        } else if (e.type === "refused") { bubble("note", `<div class="banner warning"><div class="ico">!</div><div>${esc(e.message)}</div></div>`); usage = e.usage || usage; }
        else if (e.type === "error") bubble("note", `<div class="banner critical"><div class="ico">!</div><div>${esc(e.message)}</div></div>`);
        else if (e.type === "end") { usage = e.usage || usage; if (e.error && box) box.insertAdjacentHTML("beforeend", `<div class="small down-text">The answer was cut off: ${esc(e.error)}</div>`); }
      });
    } catch (e) { bubble("note", `<div class="banner critical"><div class="ico">!</div><div>${esc(e.message)}${e.hint ? ` <span class="muted">${esc(e.hint)}</span>` : ""}</div></div>`); }
    status.textContent = ""; $("#chat-usage", el).textContent = usageLine(); busy = false; send.disabled = false; q.focus();
  };
  send.addEventListener("click", () => ask(q.value));
  q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(q.value); } });
  $$("[data-chip]", el).forEach((b) => b.addEventListener("click", () => ask(b.dataset.chip)));
  $("#chat-new", el).addEventListener("click", async () => {
    if (busy) return;
    try { thread = (await api(`${base}/new`, { method: "POST" })).thread; } catch (e) { toast(e.message); return; }
    log.innerHTML = ""; bubble("note", '<div class="muted small">New chat. The earlier chats are kept; reload shows the latest one that has messages.</div>');
  });
  $("#chat-news", el).addEventListener("click", async () => {
    if (busy) return;
    status.textContent = "Refreshing the news for this stock…";
    try { const r = await api(`${base}/refresh-news`, { method: "POST", timeout: 90000 }); toast(`News refreshed: ${r.stored} row${r.stored === 1 ? "" : "s"} stored for ${sym}`, "good"); }
    catch (e) { toast(e.message); }
    status.textContent = "";
  });
}

async function renderStockRanking(m, sym, el) {
  el.innerHTML = '<div class="loading">Loading rankings…</div>';
  let d;
  try { d = await api(`/api/stock/${m}/${encodeURIComponent(sym)}/ranking`); }
  catch (e) { showError(el, e, { title: "No rankings for this stock", retry: () => renderStockRanking(m, sym, el), kind: e.code === "no_data" ? "warning" : "critical" }); return; }
  Object.assign(RULE_LABEL, d.rule_labels || {});
  const topPct = (p) => (p == null ? "—" : `top ${Math.max(1, Math.ceil(100 - p + 1e-9))}%`);
  const chg = (a) => {
    if (a.rank == null || a.prev_rank == null) return '<span class="muted">—</span>';
    const dlt = a.prev_rank - a.rank;
    return dlt === 0 ? '<span class="muted">same</span>' : dlt > 0 ? `<span class="up-text">▲ ${dlt}</span>` : `<span class="down-text">▼ ${-dlt}</span>`;
  };
  const rows = [];
  d.algos.filter((a) => a.satisfied).forEach((a) => rows.push({ kind: a.kind, label: a.label, about: a.about, avoid: a.avoid, pct: a.pct,
    where: `#${fmt.num(a.rank)} of ${fmt.num(a.of)}`, chg: chg(a), score: a.score }));
  const ml = (d.models || []).slice().sort((a, b) => (b.pct ?? -1) - (a.pct ?? -1));
  ml.forEach((x) => rows.push({ kind: "model", label: POOL_MODEL[x.key] || x.key, about: x.key === "returns" ? "Expected 2-week return (not a chance of +10%), ranked among the whole universe by this model." : "Chance of a +10% move, ranked among the whole universe by this model.", pct: x.pct,
    where: x.top50 ? `#${x.top50.rank} of its top 50` : x.pct != null ? topPct(x.pct) + " of the universe" : "not in its top 50", chg: '<span class="muted">—</span>', score: x.key === "returns" ? x.expected : x.p }));
  const e = d.ensemble;
  if (e) rows.push({ kind: "ensemble", label: POOL_MODEL.ensemble, about: `${e.voters ? `${e.agree} of ${e.voters} models put it in their top fifth` : "model votes not stored for this stock"}${e.chosen ? "; chosen as a pick" : ""}.`, pct: e.pct != null ? 100 * e.pct : null,
    where: e.top50 ? `#${e.top50.rank} of top 50` : e.rank_in_top ? `#${e.rank_in_top} of the universe top list` : e.pct != null ? topPct(100 * e.pct) : "—", chg: '<span class="muted">—</span>', score: null });
  rows.sort((a, b) => (b.pct ?? -1) - (a.pct ?? -1));
  const unmet = d.algos.filter((a) => !a.satisfied);
  const tile = (label, value, meta, hue) => `<div class="card tile" data-card="ranking_tiles"><div class="label">${label}</div><div class="value">${value}</div><div class="meta">${meta}</div></div>`;
  const mk = d.algos.find((a) => a.key === "marks_default");
  const best = rows.find((r) => r.pct != null);
  const ev = d.evaluation;
  const EVK = { green: "good", amber: "warning", red: "critical" };
  el.innerHTML = `
    <div class="grid g4">
      ${tile("Marks rank", mk && mk.rank ? `#${fmt.num(mk.rank)}` : "—", mk && mk.rank ? `of ${fmt.num(mk.of)} liquid stocks · ${topPct(mk.pct)}` : "no marks today", 1)}
      ${tile("Movers rules satisfied", String(d.satisfied), `of ${d.algos.filter((a) => a.kind === "rule" && !a.avoid).length} rules today`, 2)}
      ${tile("Models", e && e.pct != null ? topPct(100 * e.pct) : "—", e ? `${e.voters ? `${e.agree} of ${e.voters} models agree` : "model votes not stored"}${e.chosen ? " · chosen" : ""}` : "not scored in the last model run", 3)}
      ${tile("Top-decile rankings", String(d.in_top_decile), best ? `best: ${esc(best.label)}` : "none", 4)}
    </div>
    <div class="section-gap"></div>
    <div class="card" data-card="ranking_all"><div class="card-head"><h2>Every ranking this stock is in, best first</h2><span class="sub">${esc(sym)} · features as of ${fmt.date(d.as_of)}${d.run_as_of ? ` · models as of ${fmt.date(d.run_as_of)}` : ""}</span></div>
      ${table([
        { h: "Ranking", f: (r) => `<b title="${esc(r.about || "")}">${esc(r.label)}</b>${r.avoid ? ` ${chip("warning", "avoid list")}` : ""}` },
        { h: "Type", f: (r) => chip(...RK_KIND[r.kind]) },
        { h: "Position", f: (r) => esc(r.where) },
        { h: "Standing (100 = best)", f: (r) => (r.pct == null ? "—" : marksBar(r.pct)), s: (r) => r.pct },
        { h: "vs 5 sessions ago", f: (r) => r.chg },
      ], rows, "This stock is not ranked by anything today.")}
      <p class="explain">Position is the stock's place among everything that ranking scored that day. Movers rules rank only the stocks that satisfy them; the models rank every liquid stock by their chance of a +10% move. Hover a name to see what it means.
      Rules marked <i>avoid</i> are lists to stay away from, so a high standing there is a warning, not a pick.</p></div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card" data-card="ranking_models"><div class="card-head"><h2>Models</h2><span class="sub">last run ${d.run_as_of ? fmt.date(d.run_as_of) : "—"}</span></div>
        ${ml.length ? table([
          { h: "Model", f: (x) => `<b>${esc(POOL_MODEL[x.key] || x.key)}</b>` },
          { h: "Chance of +10%", n: 1, f: (x) => (x.p == null ? "—" : fmt.pctPlain(x.p, 0)) },
          { h: "Expected 2-week return", n: 1, f: (x) => (x.expected == null ? "—" : delta(x.expected, 1)) },
          { h: "Among all stocks", f: (x) => (x.pct == null ? "—" : topPct(x.pct)) },
          { h: "Top 50", f: (x) => (x.top50 ? `#${x.top50.rank}` : "—") },
        ], ml) : '<div class="muted small">The models did not score this stock. Only pool stocks and the models\' top lists are stored.</div>'}
        ${e && e.why && e.why.length ? `<h4>Why the model likes it</h4><div class="small">${e.why.map((w) => `<div>${esc(w[0])} <span class="muted">${(w[1] >= 0 ? "+" : "") + Number(w[1]).toFixed(2)}</span></div>`).join("")}</div>` : ""}</div>
      <div class="card" data-card="ranking_picked"><div class="card-head"><h2>Picked by research studies</h2><span class="sub">active in the Recommended pool</span></div>
        ${d.pool.length ? table([
          { h: "Source", f: (x) => chip("info", POOL_SRC[x.source] || x.source) },
          { h: "Rule", f: (x) => esc(x.detail ? (RULE_LABEL[x.detail] || x.detail) : "—") },
          { h: "Rank", n: 1, f: (x) => (x.rank == null ? "—" : `#${x.rank}`) },
          { h: "Signal day", f: (x) => fmt.date(x.added_on) },
        ], d.pool) : '<div class="muted small">No study has put this stock in the pool in the last two weeks.</div>'}
        <h4>Evaluator</h4>
        ${ev ? `<div>${chip(EVK[ev.verdict] || "neutral", `${ev.verdict} · mark ${Math.round(ev.mark)}`)} <span class="small muted">${ev.reds} red · ${ev.cautions} cautions · ${ev.supports} supports · as of ${fmt.date(ev.as_of)}</span></div>` : '<div class="muted small">Not evaluated yet (Recommended page → Evaluate).</div>'}
        <h4>Paper test lists</h4>
        ${d.lists.length ? table([{ h: "Day", f: (x) => fmt.date(x.signal_date) }, { h: "List", f: (x) => esc(x.label) }, { h: "Rules", f: (x) => esc((x.rules || []).map((r) => RULE_LABEL[r] || r).join(", ")) }], d.lists) : '<div class="muted small">Not on any paper-test list.</div>'}</div>
    </div>
    ${unmet.length ? `<div class="section-gap"></div><details class="card" data-card="ranking_unmet"><summary><b>Rules this stock does not satisfy today (${unmet.length})</b></summary>${table([{ h: "Rule", f: (a) => `<b>${esc(a.label)}</b>` }, { h: "What it looks for", f: (a) => esc(a.about || "") }], unmet)}</details>` : ""}`;
}
const RULE_LABEL = {};
async function renderStockMarks(m, sym, el) {
  el.innerHTML = '<div class="loading">Scoring… (first time up to ~30 s)</div>';
  let d;
  try { d = await api(`/api/stock/${m}/${encodeURIComponent(sym)}/marks`, { timeout: 180000 }); }
  catch (e) { showError(el, e, { title: "No marks for this stock", retry: () => renderStockMarks(m, sym, el), kind: e.code === "no_data" ? "warning" : "critical" }); return; }
  const x = d.detail, s = d.scores, P = (v, dgt = 1) => fmt.pct(v, dgt), NM = (v, w) => v != null ? P(v) : w && String(w).startsWith("n/m") ? "n/m" : "n/a";
  const fall = (x.episodes || []);
  const why = {
    valuation: x.loss_making ? "Loss-making over the last year: no valuation marks." : x.pe ? `P/E ${x.pe.toFixed(1)}${x.pe_estimated ? " (estimated from the quarters reported so far)" : ""}${x.pe_manual ? " (typed by you)" : ""} vs peer median ${d.peer_median_pe ? d.peer_median_pe.toFixed(1) : "—"} (${esc(d.peer_group || "")}${d.peer_group === "whole market" ? ": too few peers, so ranked against all liquid stocks" : ""}). Lower is better.` : null,
    fii: x.fii_pct != null ? `FII hold ${x.fii_pct.toFixed(2)}%, ${x.fii_chg == null ? "no earlier quarter" : `${x.fii_chg >= 0 ? "+" : ""}${x.fii_chg.toFixed(2)} pts`} in the quarter to ${fmt.date(x.period_end)}.` : null,
    dii: x.dii_pct != null ? `DII hold ${x.dii_pct.toFixed(2)}%, ${x.dii_chg == null ? "no earlier quarter" : `${x.dii_chg >= 0 ? "+" : ""}${x.dii_chg.toFixed(2)} pts`} last quarter${x.mf_pct != null ? ` (mutual funds ${x.mf_pct.toFixed(2)}%)` : ""}.` : null,
    results: x.growth != null ? `Quarter to ${fmt.date(x.period_end)}: revenue ${P(x.rev_qoq)} q/q, ${P(x.rev_yoy)} y/y; profit ${NM(x.np_qoq, x.np_qoq_why)} q/q, ${NM(x.np_yoy, x.np_yoy_why)} y/y (n/m = a loss or a near-zero base quarter, where a % means nothing). Scored vs all stocks and vs peers.` : null,
    quality: x.margin != null ? `Net margin ${fmt.pctPlain(x.margin, 1)} over 4 quarters; ${x.profit_quarters} of 4 quarters profitable.` : null,
    comeback: x.comeback != null ? (fall.length ? `${fall.length} fall${fall.length > 1 ? "s" : ""} of 20%+ in the history; ${fall.filter((e) => e.recover_date).length} fully recovered.` : "No fall of 20% or more in the price history.") : null,
    momentum: x.momentum != null ? `${P(x.momentum)} over the 12 months to a month ago.` : null,
    near_high: x.near_high != null ? `${fmt.pct(x.near_high - 1)} from its 52-week high.` : null,
    low_vol: x.vol_1y != null ? `${fmt.pctPlain(x.vol_1y)} annual volatility.` : null,
    delivery: x.deliv_trend != null ? `Delivery ${x.deliv_trend >= 0 ? "+" : ""}${x.deliv_trend.toFixed(1)} pts vs its 6-month average.` : null,
    news: x.news_count ? `${x.news_count} item${x.news_count > 1 ? "s" : ""} in 3 weeks; volume-weighted reaction ${P(x.news_reaction)} vs the index.` : null,
    news_pos: x.news_pos_n ? `${x.news_pos_n} good-news item${x.news_pos_n > 1 ? "s" : ""} in 3 weeks (${x.news_pos_pts.toFixed(1)} recency-weighted points). Percentile among stocks with good news.` : null,
    news_neg: s.news_neg != null ? (x.news_neg_n ? `${x.news_neg_n} bad-news item${x.news_neg_n > 1 ? "s" : ""} in 3 weeks (${x.news_neg_pts.toFixed(1)} points): ${Math.round(s.news_neg)} of 100 bad, taken off the total in proportion to its weight.` : "No bad news found in the last 3 weeks: nothing deducted.") : null,
    pre_event: x.pre_event_date ? `${x.pre_event_kind === "results" ? "Results" : "Dividend ex-date"} on ${fmt.date(x.pre_event_date)}; ${x.pre_event_avg == null ? `only ${x.pre_event_n || 0} past ones stored, so no read yet` : `over ${x.pre_event_n} past ones it moved ${P(x.pre_event_avg)} vs the market around the event`}.` : null,
  };
  const shown = d.components.filter((c) => !EXTRA.has(c.key) || d.weights[c.key] > 0 || s[c.key] != null);
  const peForm = `<div class="pe-form"><div class="small ink2">No P/E is stored for this stock. Type one (lower P/E = more marks, ranked against its peers or, with too few peers, against all liquid stocks):</div>
    <div class="controls"><input type="number" id="pe-in" min="0.1" max="999" step="0.1" placeholder="P/E, e.g. 18.5" aria-label="P/E"><button class="btn" id="pe-save">Save P/E</button><span class="small muted" id="pe-msg"></span></div></div>`;
  const peTyped = () => `<div class="pe-form"><div class="small ink2">${chip("neutral", "typed by you")} P/E ${d.manual_pe.pe} on ${fmt.date(d.manual_pe.entered_on)}${x.pe_manual ? "" : " (not used: real data exists)"}.
    <button class="btn" id="pe-clear">Remove</button> <span class="small muted" id="pe-msg"></span></div></div>`;
  el.innerHTML = `
    <div class="card" data-card="marks_head"><div class="marks-head">
      <div><div class="label small ink2">Marks</div><div class="big num">${d.total == null ? "—" : d.total.toFixed(1)}</div></div>
      <div><div class="label small ink2">Rank</div><div class="value">#${d.rank} <span class="small muted">of ${d.of}</span></div></div>
      <div><div class="label small ink2">Data coverage</div><div class="value">${fmt.pctPlain(d.coverage)}</div></div>
      <div><div class="label small ink2">Peer group</div><div class="value sm">${esc(d.peer_group || "—")}</div></div>
      <div class="small muted grow">As of ${fmt.date(d.as_of)} · ${esc(d.source)}. Each mark is a percentile among liquid stocks: 100 = best.</div></div></div>
    <div class="section-gap"></div>
    <div class="grid g3">${shown.map((c) => `<div class="card comp" data-card="marks_components">
      <div class="card-head"><h3>${c.source === "you" ? "★ " : ""}${esc(c.label)}</h3><span class="sub">${c.deduct ? "deducts · " : ""}weight ${d.weights[c.key]}</span></div>
      ${s[c.key] == null ? `<div class="muted">${EXTRA.has(c.key) ? "Nothing for this stock today" : "No data"}</div><div class="small ink2">${esc(c.hint || "")}</div>${c.key === "valuation" && !x.loss_making ? peForm : ""}`
        : `<div class="mrow">${marksBar(s[c.key])}</div><div class="small ink2">${why[c.key] || ""}</div>${c.key === "valuation" && d.manual_pe ? peTyped() : ""}`}</div>`).join("")}</div>
    <div class="section-gap"></div>
    <div class="grid ${m === "IN" ? "g3" : "g2"}">
      <div class="card compact" data-card="marks_results"><div class="card-head"><h3>Quarterly results</h3><span class="sub">${m === "IN" ? "NSE" : "SEC"} · latest first</span></div><div id="mk-res"></div></div>
      <div class="card compact" data-card="marks_sector"><div class="card-head"><h3>Same industry · top 5</h3><span class="sub">${esc(d.sector_peers.sector || "")}</span></div><div id="mk-sec"></div></div>
      ${m === "IN" ? '<div class="card compact" data-card="marks_holdings"><div class="card-head"><h3>Shareholding</h3><span class="sub">% of shares</span></div><div id="mk-hold"></div></div>' : ""}
    </div>
    <div class="section-gap"></div>
    <div class="grid g2">
      <div class="card" data-card="marks_falls"><div class="card-head"><h2>Downfalls and comebacks</h2><span class="sub">falls of 20%+ from a peak</span></div><div id="mk-falls"></div></div>
      <div class="card" data-card="marks_news"><div class="card-head"><h2>Recent news</h2><span class="sub">stored, last 3 weeks</span></div><div id="mk-news"></div></div>
    </div>`;
  const sendPe = async (qs) => {
    const msg = $("#pe-msg"); if (msg) msg.textContent = "Saving…";
    try { await api(`/api/stock/${m}/${encodeURIComponent(sym)}/pe?${qs}`, { method: "POST", timeout: 30000 }); renderStockMarks(m, sym, el); }
    catch (e) { if (msg) msg.textContent = e.message || "Couldn't save."; }
  };
  $("#pe-save")?.addEventListener("click", () => { const v = parseFloat($("#pe-in").value); if (!(v > 0 && v < 1000)) { $("#pe-msg").textContent = "Enter a P/E between 0 and 1000."; return; } sendPe(`value=${v}`); });
  $("#pe-in")?.addEventListener("keydown", (e) => { if (e.key === "Enter") $("#pe-save").click(); });
  $("#pe-clear")?.addEventListener("click", () => sendPe("clear=1"));
  const money = (v) => v == null ? "—" : v < 0 ? `−${fmt.money(-v, m)}` : fmt.money(v, m);
  $("#mk-res").innerHTML = d.results.length ? `<div id="ch-res"></div>` + table([
    { h: "Quarter to", f: (r) => fmt.date(r.period_end) },
    { h: "Revenue", n: 1, f: (r) => money(r.revenue) },
    { h: "Profit", n: 1, f: (r) => money(r.net_profit) },
    { h: "EPS", n: 1, f: (r) => r.eps == null ? "—" : r.eps.toFixed(2) },
  ], d.results.slice(0, 4)) : '<div class="muted small">No results stored yet. Run Fundamentals on the Data page.</div>';
  if (d.results.length) {
    const rr = d.results.slice(0, 8).reverse();
    barChart($("#ch-res"), { labels: rr.map((r) => fmt.date(r.period_end).replace(/^\d+ /, "").replace(/ 20(\d\d)$/, " $1")), values: rr.map((r) => r.net_profit), time: false, height: 96,
      barName: "Net profit", yFmt: (v) => money(v), tipTitle: (i) => `Quarter to ${fmt.date(rr[i].period_end)}` });
  }
  const sp = d.sector_peers, secRow = (r, mine) => ({ ...r, mine });
  const secRows = sp.rows.map((r) => secRow(r, r.symbol === d.symbol));
  $("#mk-sec").innerHTML = sp.rows.length ? table([
    { h: "Stock", f: (r) => r.mine ? `<b>${esc(r.symbol)}</b>` : `<a href="#/stock/${m}/${encodeURIComponent(r.symbol)}/marks">${esc(r.symbol)}</a>` },
    { h: sp.by === "market value" ? "Mkt cap" : "Traded", n: 1, f: (r) => sp.by === "market value" && r.cap != null ? fmt.money(r.cap, m) : `#${r.size_rank}` },
    { h: "Marks", n: 1, f: (r) => r.total == null ? "—" : r.total.toFixed(0) },
    { h: "1M", n: 1, f: (r) => delta(r.ret_1m, 0) },
  ], secRows.concat(sp.me ? [secRow(sp.me, true)] : [])) + `<p class="explain">${sp.me ? `This stock is #${sp.me.size_rank} of ${sp.stocks} in its sector. ` : ""}Largest by ${esc(sp.by)}${sp.by === "traded value" ? (m === "US" ? " (US share counts aren't collected yet)" : " (share counts missing: run Fundamentals on the Data page)") : ""}.</p>`
    : '<div class="muted small">No sector stored for this stock yet. Run Fundamentals on the Data page.</div>';
  if (m === "IN") {
    const h = d.holdings;
    $("#mk-hold").innerHTML = h.length ? `<div id="ch-hold"></div>` + table([
      { h: "Quarter", f: (r) => fmt.date(r.period_end) }, { h: "Promoter", n: 1, f: (r) => r.promoter_pct == null ? "—" : r.promoter_pct.toFixed(2) },
      { h: "FII", n: 1, f: (r) => r.fii_pct == null ? "—" : r.fii_pct.toFixed(2) }, { h: "DII", n: 1, f: (r) => r.dii_pct == null ? "—" : r.dii_pct.toFixed(2) },
      { h: "MF", n: 1, f: (r) => r.mf_pct == null ? "—" : r.mf_pct.toFixed(2) },
    ], h.slice(0, 4)) : '<div class="muted small">No shareholding stored yet. Run Fundamentals on the Data page.</div>';
    if (h.length > 1) {
      const hh = h.slice(0, 8).reverse();
      lineChart($("#ch-hold"), { dates: hh.map((r) => r.period_end), height: 96, yFmt: (v) => v == null ? "—" : `${v.toFixed(0)}%`, tipFmt: (v) => v == null ? "—" : `${v.toFixed(2)}%`,
        series: [{ name: "FII", color: cssVar("--s1"), values: hh.map((r) => r.fii_pct) }, { name: "DII", color: cssVar("--s2"), values: hh.map((r) => r.dii_pct) }] });
    }
  }
  $("#mk-falls").innerHTML = table([
    { h: "Peak", f: (e) => fmt.date(e.peak_date) }, { h: "Fall", n: 1, f: (e) => `<span class="err">−${(e.fall * 100).toFixed(0)}%</span>` },
    { h: "Low", f: (e) => fmt.date(e.trough_date) },
    { h: "Comeback", f: (e) => e.recover_date ? `${chip("good", "recovered")} <span class="small muted">${fmt.date(e.recover_date)} · ${e.days} sessions</span>` : `${chip("warning", "not yet")} <span class="small muted">${fmt.pctPlain(e.regained)} regained</span>` },
  ], fall.slice().reverse(), "No falls of 20% or more — nothing to come back from.");
  $("#mk-news").innerHTML = d.news.length ? `<div class="news">${d.news.map((n) => `<div class="news-item"><div class="news-meta"><span class="small muted">${esc(n.local_time || "")} · ${esc(n.source)}</span>${n.sent ? `<span class="chip ${n.sent > 0 ? "good" : "critical"}"><i></i>${n.sent > 0 ? "good news" : "bad news"}</span>` : ""}${n.reaction ? `<span class="chip ${Math.abs(n.reaction.excess ?? 0) < 0.01 ? "neutral" : (n.reaction.excess ?? 0) > 0 ? "good" : "critical"}"><i></i>${fmt.pct(n.reaction.excess ?? n.reaction.ret, 1)} vs index</span>` : ""}</div>
      <div>${n.url ? `<a href="${esc(n.url)}" target="_blank" rel="noopener noreferrer">${esc(n.headline)}</a>` : esc(n.headline)}</div></div>`).join("")}</div>`
    : '<div class="muted small">No stored news in the last 3 weeks. The Overview tab fetches live news.</div>';
}


/* ------------------------------------------------------------------ Research · my predictions */
const PR_KIND = { touch_below: "touches or falls below", touch_above: "touches or rises above", close_below: "closes at or below",
  close_above: "closes at or above", direction_up: "rises by at least", direction_down: "falls by at least" };
const PR_TAGS = ["results", "technical", "news", "swing", "other"];
const prLegText = (lg, m) => `${PR_KIND[lg.kind]} ${lg.level ? fmt.price(lg.level, m) : `${(lg.pct * 100).toFixed(1)}%`}`;
const prPct = (v) => v == null ? "—" : v > 0 && v < 0.005 ? "<1%" : fmt.pctPlain(v);
const prWhen = (iso, m) => !iso ? "" : new Date(iso).toLocaleString("en-GB", { timeZone: m === "IN" ? "Asia/Kolkata" : "America/New_York", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
const prWindow = (lg) => lg.window_start === lg.window_end ? fmt.date(lg.window_start) : `${fmt.date(lg.window_start)} – ${fmt.date(lg.window_end)}`;
function prLegHtml(lg, m) {
  const luck = lg.base_rate != null ? ` · luck alone hits ${prPct(lg.base_rate)}` : "";
  const st = lg.state === "hit" ? chip("good", `hit ${fmt.date(lg.hit_date)}`)
    : lg.state === "missed" ? chip("critical", "missed")
    : lg.starts_in > 0 ? chip("neutral", `starts in ${lg.starts_in}d`) : chip("warning", `waiting · ${lg.days_left}d left`);
  const off = lg.state === "missed" ? ` · best ${lg.best_price == null ? "—" : lg.kind.startsWith("direction") ? "" : fmt.price(lg.best_price, m)}${lg.miss_by_pct != null ? ` (short by ${fmt.pctPlain(Math.abs(lg.miss_by_pct), 1)})` : ""}${lg.days_off ? `, happened ${Math.abs(lg.days_off)} session${Math.abs(lg.days_off) > 1 ? "s" : ""} ${lg.days_off > 0 ? "late" : "early"}` : ""}` : "";
  const away = lg.state === "waiting" && lg.away_pct != null ? ` · ${fmt.pct(lg.away_pct, 1)} from the last close` : "";
  return `<div style="margin:2px 0">${st} <b>${esc(prLegText(lg, m))}</b> <span class="small muted">${esc(prWindow(lg))}${esc(off)}${away}${luck}</span></div>`;
}
function prPlanHtml(p, m) {
  const r = p.plan_result;
  if (!p.plan_target && !p.plan_stop && !p.plan_entry && !p.plan_exit_by) return '<span class="muted small">no trade plan</span>';
  const bits = [p.plan_entry && `buy ${fmt.price(p.plan_entry, m)}`, p.plan_target && `target ${fmt.price(p.plan_target, m)}`, p.plan_stop && `stop (close) ${fmt.price(p.plan_stop, m)}`, p.plan_exit_by && `out by ${fmt.date(p.plan_exit_by)}`].filter(Boolean).join(" · ");
  const res = !r ? "" : r.status === "closed" ? `<div>${chip(r.pnl_pct > 0 ? "good" : "critical", `${r.exit_reason}: ${fmt.pct(r.pnl_pct, 1)} after costs`)}</div>`
    : r.status === "open" ? `<div>${chip("neutral", `open ${fmt.pct(r.pnl_pct, 1)} after costs`)}</div>`
    : `<div>${chip("neutral", r.status === "not_filled" ? "never filled" : "waiting")}</div>`;
  return `<div class="small ink2">${esc(bits)}</div>${res}`;
}

