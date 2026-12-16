const ROUTES = { overview: pageOverview, mybook: pageMyBook, jineeei: pageJineeei, markets: pageMarkets, stock: pageStock, research: pageResearch, recommended: pageRecommended, papertest: pagePaperTest, trades: pageTrades, prediction: pagePrediction, accuracy: pageAccuracy, data: pageData, signals: () => { location.hash = "#/recommended"; }, orders: pageOrders };  // Signals is merged into Recommended: the old link still lands there
let renderedHash = null, refreshesThisVisit = 0, ghostEl = null;
/** A frozen picture of the page as it is, laid over the real one while the real one is rebuilt (no blank page, no jump). */
function makeGhost(m) {
  dropGhost();
  const g = m.cloneNode(true);
  g.removeAttribute("id"); g.querySelectorAll("[id]").forEach((e) => e.removeAttribute("id"));
  g.classList.add("ghost"); g.setAttribute("aria-hidden", "true");
  m.before(g); m.style.minHeight = `${m.offsetHeight}px`; m.classList.add("soft");
  ghostEl = g; return g;
}
function dropGhost() {
  if (ghostEl) { ghostEl.remove(); ghostEl = null; }
  const m = main(); if (m) { m.classList.remove("soft"); m.style.minHeight = ""; }
}
async function route() {
  const hash = location.hash, m = main();
  // the same page again (after a save, a retry, a background refresh): keep it on screen while it is rebuilt
  const soft = hash === renderedHash && m.children.length > 0 && !$(".loading", m) && !$("[data-retry]", m);
  clearTimers(); window._liveGen = (window._liveGen || 0) + 1; charts.clear(); newPage();
  const [page = "overview", ...args] = hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  if (page === "mybook" && args[1] === "jineeei") { location.replace(`#/jineeei/${args[0] === "US" ? "US" : "IN"}`); return; }  // the old My Book tab
  const fn = ROUTES[page] || pageOverview;
  $$("#nav a").forEach((a) => a.classList.toggle("on", a.dataset.page === (ROUTES[page] ? page : "overview")));
  let ghost = null;
  const keepY = soft ? window.scrollY : 0; // a rebuild of the same page must not throw the reader back to the top
  const keepOpen = soft ? openDetailsKeys(m) : null; // ... nor close the panels the reader opened
  if (soft) ghost = makeGhost(m);
  else { dropGhost(); refreshesThisVisit = 0; m.innerHTML = '<div class="loading">Loading…</div>'; }
  renderedHash = hash;
  try { await fn(...args); } catch (e) { fail(e); }
  reopenDetails(main(), keepOpen);
  if (ghost) {
    window.scrollTo(0, keepY);
    await whenIdle(); if (ghostEl === ghost) dropGhost();
    reopenDetails(main(), keepOpen); // parts drawn after the page function (cards loaded on their own) too
    window.scrollTo(0, keepY); requestAnimationFrame(() => window.scrollTo(0, keepY));
  } else window.scrollTo(0, 0);
}
const THEMES = [["prism", "Prism (multi-colour)"], ["prismlight", "Prism light"], ["dark", "Dark"], ["midnight", "Midnight (navy + orange)"], ["forest", "Forest (green + amber)"], ["plum", "Plum (purple + teal)"], ["ember", "Ember (orange + blue)"], ["ocean", "Ocean (teal + coral)"], ["rose", "Rose (pink + sky)"], ["light", "Light"], ["auto", "Auto (device)"]];
const MULTI = { prism: "6", prismlight: "6", midnight: "2", forest: "2", plum: "2", ember: "2", ocean: "2", rose: "2" };
function applyTheme(t) {
  if (!THEMES.some((x) => x[0] === t)) t = "prism";
  if (t === "auto") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = t;
  const multi = MULTI[t]; // 6 = a different colour per panel, 2 = two alternating colours, none = plain
  if (multi) document.documentElement.dataset.multi = multi; else delete document.documentElement.dataset.multi;
  const sel = $("#theme-btn");
  if (sel.value !== t) sel.value = t;
  charts.forEach((f) => f());
}
$("#theme-btn").innerHTML = THEMES.map(([k, l]) => `<option value="${k}">${l}</option>`).join("");
$("#theme-btn").addEventListener("change", (e) => { store.set("theme", e.target.value); applyTheme(e.target.value); });
/* Prism gives every panel its own colour: the cards in a page cycle through six hues, and the tiles in a row differ. */
function paintHues() {
  const root = main();
  if (!root) return;
  let i = 0;
  root.querySelectorAll(".card").forEach((c) => {
    if (c.classList.contains("tile")) { c.dataset.hue = String([...c.parentElement.children].filter((x) => x.classList.contains("tile")).indexOf(c) % 6); return; }
    c.dataset.hue = String(i++ % 6);
  });
}
new MutationObserver(() => paintHues()).observe(main(), { childList: true, subtree: true });
applyTheme(store.get("theme", "prism")); // Prism unless the viewer picked otherwise
window.addEventListener("hashchange", route);
route();
if (!location.hash.startsWith("#/overview") && location.hash) api("/api/overview", { global: true }).then(sideStatus).catch(() => {});
