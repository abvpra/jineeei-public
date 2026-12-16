"""Live run progress: what the "Run in progress" card on the Jineeei trades panel shows. Paper only; nothing here places or changes an order.

Three writers fill `manager_run_steps` (append-only; a step may be written again as it moves waiting -> active -> done, and the reader keeps the LAST row of
each `key`, in the order the keys first appeared):
  * the prepare step (`prepare_steps`): waiting for the runner, safety checks, "all data is present" with the real per-area figures, starting the model;
  * `steps_from(lines, st)`: a PURE parser of Claude Code's stream-json, called by `state.append_events` for every uploaded batch, in the same locked
    transaction. The model's tool calls become steps; its own text between tool calls becomes a one-sentence 'note' row;
  * the orders endpoint (`order_rows`): one sub-row per order from the guard's decision, so the model's raw tool input is never shown.

What may be shown, and what never is: the stock symbol of a get_stock call, the query of a WebSearch (only domains of what came back), the first sentence
of the model's text (at most 160 characters), the guard's verdicts. Never thinking blocks, never any other tool input, never the run token
(`scrub` removes anything shaped like one, wherever it appears). Text from a web page is data: the page escapes every string with esc(), never as HTML.

The percentage is an honest, labelled ESTIMATE with fixed weights (WEIGHTS), not a measurement. Stdlib only apart from the database helpers."""

from __future__ import annotations

import datetime as dt
import json
import re
from urllib.parse import urlparse

from . import transcript as T

WEIGHTS = {"picked": 5, "checks": 10, "data": 20, "model": 25, "brief": 40, "stocks_to": 80, "orders": 90, "done": 100}
NOTE_MAX = 160
QUERY_MAX = 80
DETAIL_MAX = 200
STATES = ("waiting", "active", "done", "failed", "skipped")
SYMBOL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9&._-]{0,19}$")
# a run token (v1.<run>.<IN|US>.<expiry>.<nonce>.<64 hex>) or any bare 64-hex string (a signature, a hash): removed from everything that reaches a step
TOKEN = re.compile(r"v1\.\d+\.(?:IN|US)\.\d+\.[^\s\"'<>]*|\b[0-9a-fA-F]{64}\b")
SENTENCE = re.compile(r"^(.+?[.!?])(?:\s|$)", re.DOTALL)
MODES = {"normal": "normal", "replay": "simulated test", "review": "weekly review"}


def scrub(text) -> str:
    return TOKEN.sub("[token removed]", str(text if text is not None else ""))


def one_sentence(text, cap: int = NOTE_MAX) -> str:
    """The first sentence of the model's text, in one line, at most `cap` characters (an ellipsis when cut), the token removed. Markdown marks are dropped."""
    t = scrub(text)
    t = re.sub(r"[`*_#>]+", "", t)
    t = " ".join(t.split())
    if not t:
        return ""
    m = SENTENCE.match(t)
    s = m.group(1) if m else t
    return s if len(s) <= cap else s[: cap - 1].rstrip() + "…"


def _clip(s, n: int = DETAIL_MAX) -> str:
    s = scrub(s)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def new_progress(trigger: str = "cli", mode: str = "normal", fill_date: str | None = None) -> dict:
    """The parser's own state (kept in manager_runs.state['progress'])."""
    return {"pending": {}, "cur": None, "pct": WEIGHTS["model"], "notes": 0, "stocks": 0, "searches": 0, "review": trigger == "review", "sim": mode == "replay",
            "fill_date": fill_date, "wrote_note": False}  # fmt: skip


def _step(key: str, label: str, detail: str | None = None, state: str = "done", pct: int | None = None, kind: str = "step", parent: str | None = None, tip: str | None = None) -> dict:
    return {"key": key, "label": _clip(label, 160), "detail": _clip(detail) if detail else None, "state": state, "pct": pct, "kind": kind, "parent": parent, "tip": _clip(tip) if tip else None}


def _domains(content) -> tuple[int, list[str]]:
    """(how many distinct results came back, up to three bare domains): only domains are shown, never a URL, title or snippet."""
    urls = []
    for u in T._urls_in(content):
        if u not in urls:
            urls.append(u)
    doms: list[str] = []
    for u in urls:
        h = (urlparse(u).hostname or "").lower()
        h = h.removeprefix("www.")
        if h and re.fullmatch(r"[a-z0-9.-]{1,60}", h) and h not in doms:
            doms.append(h)
    return len(urls), doms[:3]


def _tool_kind(name: str) -> str | None:
    n = str(name or "")
    if n.endswith("get_brief"):
        return "brief"
    if n.endswith("get_stocks"):
        return "stocks"
    if n.endswith("get_stock"):
        return "stock"
    if n.endswith("submit_paper_orders"):
        return "orders"
    if n in ("WebSearch", "web_search"):
        return "search"
    return None  # ToolSearch and anything else: no row


def _result_error(block: dict) -> bool:
    return bool(block.get("is_error"))


def _fmt_dur(s) -> str:
    try:
        s = float(s)
    except (TypeError, ValueError):
        return ""
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.1f} min"


def _bump(st: dict) -> int:
    """Each stock moves half of the remaining distance toward the 80 mark (never past it)."""
    p = int(st.get("pct") or WEIGHTS["brief"])
    st["pct"] = min(WEIGHTS["stocks_to"], p + max(1, (WEIGHTS["stocks_to"] - p) // 2)) if p < WEIGHTS["stocks_to"] else p
    return st["pct"]


def _milestone(st: dict, pct: int) -> int:
    st["pct"] = max(int(st.get("pct") or 0), pct)
    return st["pct"]


def steps_from(lines, st: dict) -> list[dict]:
    """Steps for the stream-json `lines`, given the parser state `st` (from new_progress(); mutated). Returns the rows to append, in order. Pure: no I/O.
    Unknown events and fields are ignored; one bad line never stops the rest."""
    out: list[dict] = []
    pend = st.setdefault("pending", {})
    for raw in lines:
        raw = (raw or "").strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("type")
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        if kind == "system" and ev.get("subtype") == "init":
            tools = [str(t) for t in (ev.get("tools") or []) if isinstance(t, (str, int))]
            n = sum(1 for t in tools if t.startswith("mcp__jineeei__"))
            web = any(t in ("WebSearch", "web_search") for t in tools)
            bits = [f"{n} tools" + (" + web search" if web else "")] if tools else []
            if ev.get("model"):
                bits.append(str(ev["model"]))
            out.append(_step("model", "Starting the sandboxed model", " · ".join(bits) or "started", "done", _milestone(st, WEIGHTS["model"])))
        elif kind == "assistant":
            blocks = msg.get("content") if isinstance(msg.get("content"), list) else []
            for b in blocks:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "text":
                    s = one_sentence(b.get("text"))
                    if not s:
                        continue
                    if st.get("review") and st.get("wrote_note") is False and st.get("cur") == "brief_done":
                        st["wrote_note"] = True
                        out.append(_step("note_text", "Writing the Sunday note", None, "active", st["pct"]))
                        st["cur"] = "note_text"
                    st["notes"] = int(st.get("notes") or 0) + 1
                    out.append(_step(f"note:{st['notes']}", s, None, "done", None, "note", st.get("cur")))
                elif bt in ("tool_use", "server_tool_use"):
                    k = _tool_kind(b.get("name"))
                    tid = str(b.get("id") or "")
                    inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                    if k == "brief":
                        label = "Reading the week's record" if st.get("review") else "Reading the research panel"
                        detail = ("the week's paper record · positions · notes" if st.get("review")
                                  else "Recommended top 10 · lanes 6 · exit evidence · movers · catalysts (optional)")
                        pend[tid] = {"k": "brief"}
                        st["cur"] = "brief"
                        out.append(_step("brief", label, _brief_detail(st) or detail, "active", st["pct"]))
                    elif k == "stock":
                        sym = str(inp.get("symbol") or "").strip()
                        sym = sym.upper() if SYMBOL.match(sym) else "?"
                        key = f"stock:{sym}"
                        pend[tid] = {"k": "stock", "key": key, "sym": sym}
                        st["cur"] = key
                        out.append(_step(key, f"Checking {sym}", "reading the fact pack", "active", st["pct"]))
                    elif k == "stocks":
                        syms = [x.strip().upper() for x in (inp.get("symbols") if isinstance(inp.get("symbols"), list) else []) if isinstance(x, str) and SYMBOL.match(x.strip())][:8]
                        key = f"stocks:{tid or len(pend)}"
                        pend[tid] = {"k": "stocks", "key": key, "syms": syms}
                        st["cur"] = key
                        out.append(_step(key, f"Checking {len(syms)} stocks", ", ".join(syms) or "reading the fact packs", "active", st["pct"]))
                    elif k == "search":
                        q = inp.get("query") if isinstance(inp.get("query"), str) else ""
                        q = _clip(q, QUERY_MAX)
                        st["searches"] = int(st.get("searches") or 0) + 1
                        key = f"search:{tid or st['searches']}"
                        parent = st.get("cur") if str(st.get("cur") or "").startswith("stock:") else None
                        pend[tid] = {"k": "search", "key": key, "q": q, "parent": parent}
                        out.append(_step(key, f"News: '{q}'", "searching", "active", st["pct"], "step", parent))
                    elif k == "orders":
                        pend[tid] = {"k": "orders"}
                        st["cur"] = "orders"
                        out.append(_step("orders", "Placing paper orders", "checking each order against the rules", "active", _milestone(st, WEIGHTS["orders"])))
                elif bt == "web_search_tool_result":
                    _result(out, st, str(b.get("tool_use_id") or ""), b.get("content"), False)
        elif kind == "user":
            blocks = msg.get("content") if isinstance(msg.get("content"), list) else []
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    _result(out, st, str(b.get("tool_use_id") or ""), b.get("content"), _result_error(b))
        elif kind == "result":
            out.append(_done_step(ev, st))
    return out


BRIEF_SECTIONS = ("manager", "data", "market", "recommended", "before_the_rally", "verdicts", "system_numbers", "paper_record", "prediction_test", "exit_evidence", "catalysts", "my_book_screens")


def _brief_note(st: dict, text: str) -> None:
    """Adds one get_brief reply to what the run actually read: the part number, how many parts there are, the characters and the section names."""
    b = st.setdefault("brief", {"read": [], "n": None, "chars": 0, "secs": []})
    part, n, secs = 1, 1, []
    try:
        j = json.loads(text)
        if isinstance(j, dict):
            part = int(j["part"]) if isinstance(j.get("part"), int) else 1
            n = int(j["parts"]) if isinstance(j.get("parts"), int) else 1
            secs = [k for k in BRIEF_SECTIONS if k in j]
    except (ValueError, TypeError):
        pass
    if part not in b["read"]:
        b["read"].append(part)
        b["chars"] = int(b.get("chars") or 0) + len(text)
        b["secs"] = list(b.get("secs") or []) + [x for x in secs if x not in (b.get("secs") or [])]
    b["n"] = max(int(b.get("n") or 0), n)


def _brief_detail(st: dict) -> str | None:
    """The 'Reading the research panel' detail from what was actually served: 'parts read 2 of 4 · 38,120 chars · manager, data, ...'. None before any part."""
    b = st.get("brief")
    if not b or not b.get("read"):
        return None
    return f"parts read {len(b['read'])} of {b.get('n') or '?'} · {int(b.get('chars') or 0):,} chars · " + ", ".join(b.get("secs") or [])


def _result(out: list, st: dict, tid: str, content, is_err: bool) -> None:
    p = st["pending"].pop(tid, None)
    if not p:
        return
    k = p["k"]
    text = T._text(content)
    big = T.too_large_chars(text)
    if big is not None:  # Claude Code kept the reply out of the model's sight (it has no file tool): never show it as read
        st["too_large"] = (list(st.get("too_large") or []) + [{"kind": k, "chars": big}])[-5:]
        what = {"brief": "Reading the research panel", "stock": f"Checking {p.get('sym')}", "stocks": f"Checking {len(p.get('syms') or [])} stocks", "orders": "Placing paper orders"}.get(k, "A tool reply")
        out.append(_step(p.get("key") or k, what, f"the reply was too large for the model to read ({big:,} chars)", "failed", st["pct"]))
        return
    if k == "brief":
        if is_err:
            out.append(_step("brief", "Reading the research panel", _clip(text, 120) or "the brief was refused", "failed", st["pct"]))
            return
        review = bool(st.get("review"))
        label = "Reading the week's record" if review else "Reading the research panel"
        _brief_note(st, text)
        b = st["brief"]
        complete = bool(b.get("n")) and len(b["read"]) >= int(b["n"])
        st["cur"] = "brief_done" if review else "brief"
        out.append(_step("brief", label, _brief_detail(st), "done" if complete else "active", _milestone(st, WEIGHTS["brief"]) if complete else st["pct"]))
    elif k == "stock":
        if is_err:
            out.append(_step(p["key"], f"Checking {p['sym']}", _clip(text, 100) or "not found", "failed", st["pct"]))
            return
        st["stocks"] = int(st.get("stocks") or 0) + 1
        out.append(_step(p["key"], f"Checking {p['sym']}", "fact pack read", "done", _bump(st)))
    elif k == "stocks":
        syms = p.get("syms") or []
        if is_err:
            out.append(_step(p["key"], f"Checking {len(syms)} stocks", _clip(text, 100) or "refused", "failed", st["pct"]))
            return
        got, missing = len(syms), 0
        try:
            j = json.loads(text)
            if isinstance(j, dict) and isinstance(j.get("stocks"), list):
                got, missing = len(j["stocks"]), len(j.get("missing") or [])
        except ValueError:
            pass
        st["stocks"] = int(st.get("stocks") or 0) + got
        out.append(_step(p["key"], f"Checking {len(syms)} stocks", ", ".join(syms) + (f" · {missing} not found" if missing else ""), "done", _bump(st)))
    elif k == "search":
        n, doms = _domains(content)
        detail = (f"{n} result{'s' if n != 1 else ''} · {', '.join(doms)}" if doms else (f"{n} results" if n else "no results"))
        if is_err:
            detail = "the search failed"
        out.append(_step(p["key"], f"News: '{p['q']}'", detail, "failed" if is_err else "done", st["pct"], "step", p.get("parent")))
    elif k == "orders":
        acc = rej = None
        try:
            j = json.loads(text)
            if isinstance(j, dict):
                acc, rej = len(j.get("accepted") or []), len(j.get("rejected") or [])
        except ValueError:
            pass
        if is_err and acc is None:
            out.append(_step("orders", "Placing paper orders", _clip(text, 120) or "refused", "failed", st["pct"]))
        else:
            d = f"{acc} accepted · {rej} rejected" if acc is not None else "submitted"
            out.append(_step("orders", "Placing paper orders", d, "done", _milestone(st, WEIGHTS["orders"])))


def _done_step(ev: dict, st: dict) -> dict:
    res = ev.get("result") if isinstance(ev.get("result"), str) else ""
    err = bool(ev.get("is_error")) or str(ev.get("subtype", "")).startswith("error")
    if err:
        why = "usage limit reached" if T.is_limit(res) else (str(ev.get("subtype") or "error").replace("_", " "))
        return _step("done", "Stopped", why, "failed", st.get("pct"))
    b = st.get("brief") or {}
    if st.get("too_large"):
        t = st["too_large"][-1]
        return _step("done", "Stopped", f"a tool reply was too large for the model ({t['chars']:,} chars): it could not read it", "failed", st.get("pct"))
    if not b.get("read"):
        return _step("done", "Stopped", "the model read no part of the brief", "failed", st.get("pct"))
    if len(b["read"]) < int(b.get("n") or 1):
        return _step("done", "Stopped", f"the model read {len(b['read'])} of {b['n']} parts of the brief", "failed", st.get("pct"))
    u = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}
    ut = T.usage_totals({"result": {"usage": u}})
    tok = T.tokens_total(ut["tokens_in"], ut["tokens_out"], ut["tokens_cache"])  # in + out + cache: the one definition
    tip = T.tokens_split(ut["tokens_in"], ut["tokens_out"], ut["tokens_cache"]) if tok else None
    bits = []
    if ev.get("num_turns"):
        bits.append(f"{int(ev['num_turns'])} turns")
    bits.append(f"checked {int(st.get('stocks') or 0)} stocks")
    bits.append(f"{int(st.get('searches') or 0)} searches")
    if tok:
        bits.append(f"{tok:,} tokens (incl. cache)")
    if ev.get("total_cost_usd") is not None:
        try:
            bits.append(f"${float(ev['total_cost_usd']):.2f} cost-equivalent")
        except (TypeError, ValueError):
            pass
    if ev.get("duration_ms"):
        bits.append(_fmt_dur(float(ev["duration_ms"]) / 1000))
    if not st.get("review"):
        bits.append(f"simulated: filled at the {st.get('fill_date') or 'last stored'} close" if st.get("sim") else "orders fill at the next open")
    return _step("done", "Done", " · ".join(bits), "done", WEIGHTS["done"], tip=("tokens (incl. cache) = " + tip) if tip else None)


# ----------------------------------------------------------------------------- the database side
def add(conn, run_id: int, steps: list[dict], commit: bool = True) -> int:
    """Appends rows for `run_id` (seq continues from the last). Returns how many were written."""
    if not steps:
        return 0
    conn.execute("SELECT 1 FROM manager_runs WHERE id = %s FOR UPDATE", (run_id,))  # one writer at a time per run: seq never collides
    seq = conn.execute("SELECT coalesce(max(seq), 0) FROM manager_run_steps WHERE run_id = %s", (run_id,)).fetchone()[0]
    for s in steps:
        seq += 1
        state = s.get("state") if s.get("state") in STATES else "done"
        conn.execute("INSERT INTO manager_run_steps (run_id, seq, key, label, detail, state, pct, kind, parent, tip) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                     (run_id, seq, str(s["key"])[:80], _clip(s["label"], 160), _clip(s["detail"]) if s.get("detail") else None, state,
                      None if s.get("pct") is None else max(0, min(100, int(s["pct"]))), "note" if s.get("kind") == "note" else "step", s.get("parent"), _clip(s["tip"]) if s.get("tip") else None))
    if commit:
        conn.commit()
    return len(steps)


def collapse(rows: list[dict]) -> list[dict]:
    """The last row of each key, in the order the keys first appeared."""
    first: dict[str, int] = {}
    last: dict[str, dict] = {}
    for r in rows:
        first.setdefault(r["key"], r["seq"])
        last[r["key"]] = r
    return [last[k] for k in sorted(first, key=first.get)]


def _group(steps: list[dict]) -> list[dict]:
    """Children (a search under its stock, an order under 'Placing paper orders', a note under its step) right after their parent."""
    keys = {s["key"] for s in steps}
    kids: dict[str, list[dict]] = {}
    tops: list[dict] = []
    for s in steps:
        if s.get("parent") and s["parent"] in keys:
            kids.setdefault(s["parent"], []).append(s)
        else:
            tops.append(s)
    out: list[dict] = []
    for s in tops:
        out.append({**s, "depth": 0})
        out += [{**c, "depth": 1} for c in kids.get(s["key"], [])]
    return out


def step_rows(conn, run_id: int) -> list[dict]:
    cols = ["seq", "at", "key", "label", "detail", "state", "pct", "kind", "parent", "tip"]
    return [dict(zip(cols, r, strict=True)) for r in conn.execute(
        "SELECT seq, at, key, label, detail, state, pct, kind, parent, tip FROM manager_run_steps WHERE run_id = %s ORDER BY seq", (run_id,))]


def ensure(conn, run_id: int, step: dict) -> None:
    """Writes `step` only when its key is not there yet (the orders endpoint makes sure 'Placing paper orders' exists before it writes its sub-rows)."""
    if not conn.execute("SELECT 1 FROM manager_run_steps WHERE run_id = %s AND key = %s", (run_id, step["key"])).fetchone():
        add(conn, run_id, [step], commit=False)


def _iso(t) -> str | None:
    return t.isoformat() if isinstance(t, (dt.datetime, dt.date)) else (str(t) if t else None)


OPEN = ("issued", "running")


def card(conn, run_id: int, market: str | None = None) -> dict | None:
    """The card for one run, from the steps table and the run row's light columns (never the transcript or the parsed state)."""
    r = conn.execute("SELECT id, market, trigger, status, simulated, started_at, finished_at, stop_requested_at, stop_reason, note FROM manager_runs WHERE id = %s", (run_id,)).fetchone()
    if r is None or (market and r[1] != market):
        return None
    rid, _m, trigger, status, sim, started, finished, stop_at, stop_reason, note = r
    mode = "review" if trigger == "review" else ("replay" if sim else "normal")
    rows = step_rows(conn, rid)
    steps = collapse(rows)
    is_open = status in OPEN
    pct = max([int(x["pct"]) for x in rows if x["pct"] is not None] or [0])
    if status == "done":
        pct = 100
    failed = None
    if status not in OPEN and status != "done":
        failed = _clip(note or status, 200)
    now = dt.datetime.now(dt.UTC)
    end = finished or (now if is_open else started)
    return {"run_id": rid, "market": _m, "mode": mode, "mode_label": MODES[mode], "title": f"Run #{rid} · {MODES[mode]}", "status": status, "open": is_open,
            "started_at": _iso(started), "finished_at": _iso(finished), "elapsed_s": max(0, int((end - started).total_seconds())) if started and end else 0,
            "server_now": _iso(now), "pct": pct, "pct_note": "estimate", "failed": failed, "stoppable": is_open and not stop_at,
            "stop": {"requested_at": _iso(stop_at), "reason": stop_reason} if stop_at else None,
            "steps": [{"key": s["key"], "label": s["label"], "detail": s["detail"], "state": s["state"], "kind": s["kind"], "depth": s["depth"], "at": _iso(s["at"]), "tip": s.get("tip")} for s in _group(steps)],
            "sig": f"{rid}:{status}:{rows[-1]['seq'] if rows else 0}:{1 if stop_at else 0}"}  # fmt: skip


def pending_card(conn, market: str, cfg: dict) -> dict | None:
    """A request waiting for the root-side timer has no run yet: a card with the one step it is on."""
    r = conn.execute("SELECT id, mode, status, requested_at FROM manager_run_requests WHERE market = %s AND status IN ('pending', 'claimed') ORDER BY id LIMIT 1", (market,)).fetchone()
    if r is None:
        return None
    rid, mode, status, at = r
    now = dt.datetime.now(dt.UTC)
    every = int((cfg.get("run") or {}).get("requests_check_seconds") or 60)
    m = "replay" if mode == "replay" else "normal"
    detail = f"requested {max(0, int((now - at).total_seconds()))} s ago · the runner checks every {every} s"
    steps = [{"key": "wait", "label": "Waiting for the runner", "detail": detail, "state": "active", "kind": "step", "depth": 0, "at": _iso(at)}]
    return {"run_id": None, "request_id": rid, "market": market, "mode": m, "mode_label": MODES[m], "title": f"Run requested · {MODES[m]}", "status": "requested", "open": True,
            "started_at": _iso(at), "finished_at": None, "elapsed_s": max(0, int((now - at).total_seconds())), "server_now": _iso(now), "pct": 0, "pct_note": "estimate",
            "failed": None, "stoppable": False, "stop": None, "steps": steps, "sig": f"req{rid}:{status}"}  # fmt: skip


def latest(conn, market: str, cfg: dict) -> dict | None:
    """The card the page shows: a waiting request, else the newest run (open or finished)."""
    p = pending_card(conn, market, cfg)
    if p:
        return p
    r = conn.execute("SELECT id FROM manager_runs WHERE market = %s ORDER BY id DESC LIMIT 1", (market,)).fetchone()
    return card(conn, r[0], market) if r else None


# ----------------------------------------------------------------------------- the prepare step
def _fmt_age(s: float) -> str:
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.1f} min"


def data_detail(d: dict | None) -> tuple[str, bool]:
    """('prices 100% · news 95% · fundamentals 92% → passed', passed) from brief.data_section's per-area figures."""
    d = d or {}
    areas = [f"{a['label'].lower()} {a['pct']:.0f}%" for a in (d.get("areas") or []) if a.get("pct") is not None][:6]
    head = " · ".join(areas) if areas else (f"completeness {d['pct']:.1f}%" if d.get("pct") is not None else "no figures")
    if d.get("blocked"):
        return f"{head} → blocked: {d['blocked']}", False
    return f"{head} → passed", True


def prepare_steps(conn, run_id: int, market: str, trigger: str, mode: str, req: dict | None, report: dict, why: str | None, cfg: dict, last_close: str | None = None) -> None:
    """The steps before the model starts. `report` is what runner.gate collected (which stage it stopped at, the data section). `req`: the claimed request
    (with its age) or None for a scheduled run."""
    every = int((cfg.get("run") or {}).get("requests_check_seconds") or 60)
    steps: list[dict] = []
    if req:
        age = req.get("age_s")
        steps.append(_step("wait", "Waiting for the runner", f"request picked up after {_fmt_age(float(age))} · the runner checks every {every} s" if age is not None else f"the runner checks every {every} s",
                           "done", WEIGHTS["picked"]))
    else:
        steps.append(_step("wait", "Waiting for the runner", ("started by the retry schedule" if trigger == "retry" else "started by the schedule") if trigger != "review" else "weekly review: started by the schedule", "skipped", WEIGHTS["picked"]))
    checks = ["kill switch off"]
    if trigger != "review" and mode != "replay":
        checks.append("account active")
    if trigger not in ("review", "manual"):
        checks.append("trading day")
    if mode == "replay":
        checks.append(f"replay at the last stored close, {last_close or 'no date yet'}")
    stage = report.get("stage")
    if stage == "safety":
        steps.append(_step("checks", "Safety checks", _clip(why or "refused"), "failed", WEIGHTS["picked"]))
        add(conn, run_id, steps)
        return
    steps.append(_step("checks", "Safety checks", " · ".join(checks), "done", WEIGHTS["checks"]))
    detail, passed = data_detail(report.get("data"))
    if report.get("data") is None and why:
        detail, passed = f"{_clip(why)}", False
    steps.append(_step("data", "Checking all data is present", detail, "done" if passed else "failed", WEIGHTS["data"] if passed else WEIGHTS["checks"]))
    if passed:
        steps.append(_step("model", "Starting the sandboxed model", "starting", "active", WEIGHTS["data"]))
    add(conn, run_id, steps)


SYMBOLS = {"INR": "₹", "USD": "$"}


def money_text(amount, currency: str = "INR") -> str:
    """₹9,000 / $900 (Indian digit grouping for rupees), never "INR9,000"."""
    sym = SYMBOLS.get(str(currency).upper(), "")
    n = round(abs(float(amount)))
    s = str(n)
    if sym == "₹" and len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join([*parts, tail])
    else:
        s = f"{n:,}"
    return f"{'−' if float(amount) < 0 else ''}{sym}{s}" if sym else f"{'−' if float(amount) < 0 else ''}{s} {currency}"


def order_rows(conn, run_id: int, decisions, currency: str) -> None:
    """One sub-row per order from the guard's decisions: 'BUY VIJAYA ₹8,182 accepted' or 'BUY X ₹5,000 rejected: max_open, cash_floor'. Money and side come
    from the normalised decision, never from the model's raw tool input."""
    ensure(conn, run_id, _step("orders", "Placing paper orders", "checking each order against the rules", "active", WEIGHTS["orders"]))
    rows = []
    for d in decisions:
        side = str((d.order or {}).get("side") or "").upper() or "ORDER"
        money = f" {money_text(d.money, currency)}" if d.money else ""
        tail = "accepted" if d.status == "accepted" else "rejected: " + (", ".join(d.codes) or "see the run log")
        rows.append(_step(f"order:{d.seq}", f"{side} {d.symbol or '?'}{money} {tail}", None, "done" if d.status == "accepted" else "failed", None, "step", "orders"))
    add(conn, run_id, rows)


def close_run(conn, run_id: int, status: str, note: str | None = None, note_stored: bool | None = None, review: bool = False) -> None:
    """The last rows of a run: anything still active becomes failed unless the run is done; a failed, killed or usage-limit run gets a closing row with the
    reason, and the bar stops where it was. A review that stored its note gets 'Note stored'."""
    cur = collapse(step_rows(conn, run_id))
    out: list[dict] = []
    for s in cur:
        if s["state"] == "active":
            out.append(_step(s["key"], s["label"], s["detail"], "done" if status == "done" else "failed", s["pct"], s["kind"], s["parent"]))
    if status == "done":
        if not any(s["key"] == "done" for s in cur):
            out.append(_step("done", "Done", None, "done", WEIGHTS["done"]))
        if review:
            out.append(_step("note_text", "Writing the Sunday note", None, "done", None))
            out.append(_step("note_stored", "Note stored" if note_stored else "Note not stored", None, "done" if note_stored else "failed", WEIGHTS["done"]))
    else:
        label = {"killed": "Stopped", "usage_limit": "Usage limit reached", "blocked": "Blocked"}.get(status, "Run failed")
        out.append(_step("end", label, _clip(note or status, 200), "failed", None))
    add(conn, run_id, out)
