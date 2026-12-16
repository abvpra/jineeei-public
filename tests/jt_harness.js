// Loads src/jineeei/web/static/app.js in a stubbed browser (no DOM) and evaluates one expression with `d` (the panel data) and `live` in scope.
// usage: node tests/jt_harness.js app.js data.json "<expression>"   -> prints JSON (the expression may be async)
const fs = require("fs"), vm = require("vm");
const stub = () => { const f = function () { return p; }; const p = new Proxy(f, { get: (t, k) => k === Symbol.toPrimitive ? () => "" : k === "length" ? 0 : k === "then" ? undefined : k === "classList" ? { add() {}, remove() {}, toggle() {}, contains: () => false } : k === "style" || k === "dataset" ? {} : k === "children" ? [] : k === "value" || k === "innerHTML" ? "" : p, apply: () => p, set: () => true }); return p; };
const doc = stub(), mem = {};
const ctx = { document: doc, window: { addEventListener() {}, scrollTo() {}, matchMedia: () => ({ matches: false, addEventListener() {} }), location: { hash: "" } }, location: { hash: "#/x" },
  localStorage: { getItem: (k) => mem[k] ?? null, setItem: (k, v) => { mem[k] = String(v); } }, MutationObserver: class { observe() {} }, IntersectionObserver: class { observe() {} unobserve() {} }, ResizeObserver: class { observe() {} },
  console, setInterval: () => 0, setTimeout: () => 0, clearTimeout() {}, clearInterval() {}, AbortController: class { constructor() { this.signal = {}; } abort() {} },
  fetch: async () => ({ ok: true, json: async () => ({}), text: async () => "" }), requestAnimationFrame() {}, Intl, Date, JSON, Math, Number, URL, FormData: class {}, navigator: { userAgent: "" }, CSS: { supports: () => false } };
ctx.window.document = doc; ctx.self = ctx.window; ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), ctx, { filename: "app.js" });
const d = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
ctx.__d = d;
// an expression may be async (a promise is awaited) and may replace globals of the bundle (api, setTimeout) to plant data
vm.runInContext(`(async () => { const d = __d, live = d.__live || {}; return JSON.stringify(await (${process.argv[4]})); })()`, ctx).then((out) => console.log(out), (e) => { console.error(e); process.exit(1); });
