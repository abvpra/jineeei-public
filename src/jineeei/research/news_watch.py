"""News catalysts, intraday part 3: the LIVE paper watch (lane IN:news:intraday, experimental). Never an order: advice / records only.

The 08:40 "Tomorrow's catalysts" list is stored as the session's watchlist (`news_intraday_watch`). Each run of the 15-minute trades-watch calls
`watch()` while the market is open. For every watchlist stock it takes today's bars up to NOW (Groww 1-minute bars when stored, else the NSE chart's
minute prices; a price point stands for a bar with open = high = low = close), and with nothing from after now:

  range break   the first 15 / 30 minutes' high and low are complete and the price traded above the range high after that: PAPER entry `orb15` /
                `orb30` at the price seen now (what a person could have done at the alert, not the modelled fill), stop at the range low, target
                +`target_pct`, time exit 15:15. A stock back under the range high or already through the stop gets no entry.
  VWAP hold     after `vwap_after` minutes a bar closed above the running VWAP and the day's open and the price is still above the VWAP: PAPER entry
                `vwap` at the price seen now; it ends when a bar closes under the VWAP.
  fading        a stock that broke the range is now under the range high and under its VWAP: told once, and the open entries of the stock end.

An open entry ends at the stop, the target, a fade or 15:15 (the first watch run at or after 15:15, else the nightly scoring from the day's bars).
Telegram once per entry and once per fade. Every entry is scored after intraday costs against buying the open and selling at the same time
(`open_ret`) and shown like the Paper test: `record()`. Nothing here places an order or changes a status.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import logging

import numpy as np
import pandas as pd

from . import news_minute as nm
from . import paper
from .news_extract import load_config

log = logging.getLogger("jineeei.news_watch")
LANE = "IN:news:intraday"
MARKET = "IN"


def live_cfg(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    return {"enabled": True, "ranges": [15, 30], "target_pct": 0.03, "telegram": True, **(cfg.get("live") or {})}


def cost() -> float:
    return nm.cost_of(MARKET)


def minute_of(ts: dt.datetime) -> int:
    t = ts.astimezone(nm.IST)
    return t.hour * 60 + t.minute - nm.OPEN_MIN


# ----------------------------------------------------------------------------- today's bars up to now
def points_day(points: list, upto: int | None = None) -> nm.Day | None:
    """A Day from the NSE chart's [HH:MM, price, _] minute points: each is a bar whose open = high = low = close = the price."""
    m, p = [], []
    for t, price, *_ in points or []:
        hh, mm = (int(x) for x in str(t).split(":"))
        k = hh * 60 + mm - nm.OPEN_MIN
        if 0 <= k < nm.CLOSE_MIN - nm.OPEN_MIN and (upto is None or k <= upto) and price is not None:
            m.append(k)
            p.append(float(price))
    if not m:
        return None
    o = np.asarray(p)
    order = np.argsort(m)
    mm_, o = np.asarray(m)[order], o[order]
    return nm.Day(mm_, o, o.copy(), o.copy(), o.copy(), np.zeros(len(o)), 1)


def bars_day(conn, symbol: str, day: dt.date, upto: int | None = None) -> nm.Day | None:
    """The stock's stored 1-minute bars of that IST day, up to `upto` minutes after the open."""
    rows = conn.execute(
        """SELECT ts, open, high, low, close, volume FROM bars_1m WHERE market = %s AND symbol = %s
           AND (ts AT TIME ZONE 'Asia/Kolkata')::date = %s ORDER BY ts""", (MARKET, symbol, day)).fetchall()  # fmt: skip
    if not rows:
        return None
    d = nm.to_day(pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]))
    if d is None or upto is None:
        return d
    keep = d.m <= upto
    return nm.Day(d.m[keep], d.o[keep], d.h[keep], d.l[keep], d.c[keep], d.v[keep], 1) if keep.any() else None


def fetch_points(symbol: str) -> list:
    from ..web import live

    return (live.intraday(MARKET, symbol) or {}).get("points") or []


def todays_day(conn, symbol: str, day: dt.date, upto: int, points: list | None = None) -> tuple[nm.Day | None, str]:
    """(Day, source): stored 1-minute bars when they reach the latest minutes, else the NSE minute prices."""
    b = bars_day(conn, symbol, day, upto)
    if b is not None and len(b) and upto - int(b.m[-1]) <= 20:
        return b, "bars"
    pts = points_day(points if points is not None else fetch_points(symbol), upto)
    return (pts, "ticks") if pts is not None else (b, "bars" if b is not None else "none")


# ----------------------------------------------------------------------------- the signals (a partial day: nothing after now is read)
def signals(day: nm.Day, now_min: int, lc: dict) -> dict:
    """What the day so far shows: per range the break (entry price = the last price), the VWAP-hold state and the fade."""
    ex = nm.exit_minute({"exit_time": lc.get("exit_time", "15:15")})
    out: dict = {"last": float(day.c[-1]), "open": float(day.o[0]), "orb": {}, "vwap": None, "fade": False}
    vw = nm.vwap_series(day)
    out["vwap_now"] = float(vw[-1])
    broke_any = False
    for r in lc["ranges"]:
        if now_min < r:
            continue
        res = nm.run_orb(day, ex, int(r), None)  # time exit = still open at the last bar
        if res is None:
            continue
        broke_any = True
        stopped = res["reason"] == "stop"
        rh, rl = res["range_high"], res["range_low"]
        out["orb"][int(r)] = {"range_high": rh, "range_low": rl, "stopped": stopped, "inside": out["last"] <= rh, "idx_min": int(day.m[res["idx"]])}
    res = nm.run_vwap(day, ex, int(lc.get("vwap_after", 15)))
    if res is not None and res["reason"] != "fade":
        out["vwap"] = {"idx_min": int(day.m[res["idx"]]), "above": out["last"] > out["vwap_now"]}
    if broke_any and out["last"] < out["vwap_now"] and any(o["inside"] for o in out["orb"].values()):
        out["fade"] = True
    return out


# ----------------------------------------------------------------------------- paper entries
def _open_entries(conn, day: dt.date, symbol: str | None = None) -> list[dict]:
    q = "SELECT * FROM news_intraday_paper WHERE market = %s AND day = %s AND status = 'open'" + (" AND symbol = %s" if symbol else "") + " ORDER BY id"
    cur = conn.execute(q, (MARKET, day, symbol) if symbol else (MARKET, day))
    cols = [d.name for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def _enter(conn, day, symbol, rule, now, price, stop, target, rh, rl, opn, source, w) -> int | None:
    r = conn.execute(
        """INSERT INTO news_intraday_paper (market, day, symbol, rule, entered_at, entry, stop, target, range_high, range_low, open_price, source,
                                            news_id, type, bucket) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT (market, day, symbol, rule) DO NOTHING RETURNING id""",
        (MARKET, day, symbol, rule, now, price, stop, target, rh, rl, opn, source, w.get("news_id"), w.get("type"), w.get("bucket"))).fetchone()  # fmt: skip
    conn.commit()
    return r[0] if r else None


def _close(conn, e: dict, at: dt.datetime, price: float, reason: str, open_px_at_exit: float | None, approx: bool = False) -> None:
    c = cost()
    ret = float(np.clip(price / e["entry"] - 1 - c, -0.95, 3.0))
    open_ret = None
    if open_px_at_exit and e.get("open_price"):
        open_ret = float(np.clip(open_px_at_exit / e["open_price"] - 1 - c, -0.95, 3.0))
    conn.execute("UPDATE news_intraday_paper SET status = 'closed', exit_at = %s, exit_price = %s, exit_reason = %s, ret = %s, open_ret = %s, approx = %s "
                 "WHERE id = %s", (at, price, reason, ret, open_ret, approx, e["id"]))  # fmt: skip
    conn.commit()


def _state(conn, day, symbol, state) -> bool:
    r = conn.execute("INSERT INTO news_intraday_state (market, day, symbol, state) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING 1",
                     (MARKET, day, symbol, state)).fetchone()  # fmt: skip
    conn.commit()
    return r is not None


def _px(v) -> str:
    return f"{v:,.2f}"


def entry_text(symbol: str, rule: str, e: dict, w: dict) -> str:
    what = f"broke its first-{rule.removeprefix('orb')}-minute range" if rule.startswith("orb") else "is holding above VWAP"
    tgt = f", target {_px(e['target'])}" if e.get("target") else ""
    why = f" ({w.get('type') or 'catalyst'}{', ' + w['bucket'] if w.get('bucket') else ''})"
    return (f"📈 PAPER {symbol} {what}{why}: entry {_px(e['entry'])}, stop {_px(e['stop'])}{tgt}, exit by 15:15. "
            f"Recorded in lane {LANE}; not an order, nothing is placed.")  # fmt: skip


def fade_text(symbol: str, sig: dict) -> str:
    return (f"📉 PAPER {symbol} is fading: {_px(sig['last'])}, back under its range high and under VWAP {_px(sig['vwap_now'])}. "
            f"The paper entries of {symbol} end here; not an order.")  # fmt: skip


# ----------------------------------------------------------------------------- the watch
def watchlist(conn, day: dt.date) -> list[dict]:
    cur = conn.execute("SELECT symbol, news_id, type, bucket, score, ref_close FROM news_intraday_watch WHERE market = %s AND day = %s ORDER BY score DESC NULLS LAST",
                       (MARKET, day))  # fmt: skip
    cols = [d.name for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def watch(conn, now: dt.datetime | None = None, *, send=None, fetch=None, cfg: dict | None = None) -> dict:
    """One run during the session. `fetch(symbol)` returns NSE-style minute points (injected in tests). Never raises."""
    res: dict = {"entries": [], "closed": [], "fading": []}
    try:
        cfg = cfg or load_config()
        lc = live_cfg(cfg)
        if not lc["enabled"]:
            return res | {"skipped": "disabled"}
        paper.float_numeric(conn)
        now = now or paper.now_utc()
        local = now.astimezone(nm.IST)
        day = local.date()
        now_min = minute_of(now)
        if not 0 <= now_min < nm.CLOSE_MIN - nm.OPEN_MIN:
            return res | {"closed": True}
        wl = watchlist(conn, day)
        if not wl:
            return res | {"skipped": "no watchlist for today"}
        send = send or (lambda t: _tell(conn, t, lc))
        ex = nm.exit_minute({"exit_time": lc.get("exit_time", "15:15")})
        for w in wl:
            sym = w["symbol"]
            try:
                pts = fetch(sym) if fetch else None
                d, src = todays_day(conn, sym, day, now_min, pts)
            except Exception as e:  # noqa: BLE001 - one stock's feed must not stop the others
                res.setdefault("errors", []).append(f"{sym}: {type(e).__name__}")
                continue
            if d is None or not len(d):
                continue
            conn.execute("INSERT INTO news_intraday_ticks (market, symbol, ts, price, source) VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                         (MARKET, sym, now.replace(second=0, microsecond=0), float(d.c[-1]), src))  # fmt: skip
            conn.commit()
            sig = signals(d, now_min, lc)
            last = sig["last"]
            for r, o in sig["orb"].items():
                if o["stopped"] or o["inside"]:
                    continue
                price = last
                if not o["range_low"] < price:
                    continue
                rule = f"orb{r}"
                tgt = price * (1 + float(lc["target_pct"]))
                eid = _enter(conn, day, sym, rule, now, price, o["range_low"], tgt, o["range_high"], o["range_low"], sig["open"], src, w)
                if eid:
                    e = {"entry": price, "stop": o["range_low"], "target": tgt}
                    res["entries"].append(f"{sym}:{rule}")
                    _state(conn, day, sym, "range_break")
                    send(entry_text(sym, rule, e, w))
            if sig["vwap"] and sig["vwap"]["above"]:
                eid = _enter(conn, day, sym, "vwap", now, last, sig["vwap_now"], None, None, None, sig["open"], src, w)
                if eid:
                    res["entries"].append(f"{sym}:vwap")
                    send(entry_text(sym, "vwap", {"entry": last, "stop": sig["vwap_now"], "target": None}, w))
            # open entries: stop / target / fade / time, from the bars since the entry
            opens = _open_entries(conn, day, sym)
            for e in opens:
                em = minute_of(e["entered_at"])
                after = d.m >= em
                lo = float(d.l[after].min()) if after.any() else last
                hi = float(d.h[after].max()) if after.any() else last
                why = px = None
                if e["rule"].startswith("orb") and lo <= e["stop"]:
                    why, px = "stop", float(e["stop"])
                elif e["target"] and hi >= e["target"]:
                    why, px = "target", float(e["target"])
                elif e["rule"] == "vwap" and last < sig["vwap_now"] or sig["fade"] and e["rule"].startswith("orb"):
                    why, px = "fade", last
                elif now_min >= ex:
                    why, px = "time", last
                if why:
                    _close(conn, e, now, px, why, last)
                    res["closed"].append(f"{sym}:{e['rule']}:{why}")
            if sig["fade"] and _state(conn, day, sym, "fading"):
                res["fading"].append(sym)
                send(fade_text(sym, sig))
    except Exception as e:
        log.exception("news intraday watch failed")
        res["error"] = f"{type(e).__name__}: {e}"[:200]
        with contextlib.suppress(Exception):
            conn.rollback()
    return res


def _tell(conn, text: str, lc: dict) -> bool:
    if not lc.get("telegram", True):
        return False
    try:
        from .. import notify

        return bool(notify.send(text))
    except Exception:
        log.exception("news intraday message failed")
        return False


# ----------------------------------------------------------------------------- scoring after the close
def score_day(conn, day: dt.date) -> dict:
    """Ends every still-open entry of the day at 15:15 from the day's bars (stored minute bars, else the watch's prices, else the daily bar: then
    `approx`) and fills `open_ret` of the entries the watch closed without a comparison."""
    paper.float_numeric(conn)
    lc = live_cfg()
    ex = nm.exit_minute({"exit_time": lc.get("exit_time", "15:15")})
    out = {"closed": 0, "approx": 0, "compared": 0}
    d_bars = {}
    for e in _open_entries(conn, day):
        sym = e["symbol"]
        if sym not in d_bars:
            d_bars[sym] = bars_day(conn, sym, day)
        d = d_bars[sym]
        em = minute_of(e["entered_at"])
        if d is not None and usable(d, ex):
            L = nm.last_index(d, ex)
            after = d.m >= em
            lo, hi = (float(d.l[after].min()), float(d.h[after].max())) if after.any() else (e["entry"], e["entry"])
            if e["rule"].startswith("orb") and lo <= e["stop"]:
                why, px = "stop", float(e["stop"])
            elif e["target"] and hi >= e["target"]:
                why, px = "target", float(e["target"])
            else:
                why, px = "time", float(d.c[L])
            _close(conn, e, dt.datetime.combine(day, dt.time(15, 15), tzinfo=nm.IST), px, why, float(d.c[L]))
            out["closed"] += 1
            continue
        row = conn.execute("""SELECT o.open, o.high, o.low, o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
                              WHERE i.market = %s AND i.symbol = %s AND o.trade_date = %s""", (MARKET, sym, day)).fetchone()  # fmt: skip
        if not row or row[3] is None:
            continue
        _o, h_, l_, c_ = (float(x) for x in row)
        if e["rule"].startswith("orb") and l_ <= e["stop"]:
            why, px = "stop", float(e["stop"])
        elif e["target"] and h_ >= e["target"]:
            why, px = "target", float(e["target"])
        else:
            why, px = "time", c_
        _close(conn, e, dt.datetime.combine(day, dt.time(15, 30), tzinfo=nm.IST), px, why, c_, approx=True)
        out["closed"] += 1
        out["approx"] += 1
    # entries closed by the watch without a same-time open comparison: use the stored bars when they exist
    cur = conn.execute("SELECT id, symbol, exit_at, open_price, exit_price FROM news_intraday_paper WHERE market = %s AND day = %s AND status = 'closed' "
                       "AND open_ret IS NULL AND open_price IS NOT NULL", (MARKET, day))  # fmt: skip
    for pid, sym, exit_at, op, _xp in cur.fetchall():
        d = bars_day(conn, sym, day)
        if d is None or exit_at is None:
            continue
        k = np.flatnonzero(d.m <= minute_of(exit_at))
        if not len(k):
            continue
        c = cost()
        conn.execute("UPDATE news_intraday_paper SET open_ret = %s WHERE id = %s", (float(np.clip(d.c[k[-1]] / op - 1 - c, -0.95, 3.0)), pid))
        out["compared"] += 1
    conn.commit()
    return out


def usable(d: nm.Day, ex: int) -> bool:
    return bool((d.m + d.bar <= ex).sum() >= 0.8 * ex / d.bar and (d.m + d.bar <= ex).any())


# ----------------------------------------------------------------------------- the record (like the Paper test)
def record(conn, days: int = 60) -> dict:
    cut = (dt.datetime.now(dt.UTC) - dt.timedelta(days=days)).date()
    cur = conn.execute("SELECT day, symbol, rule, entry, exit_price, exit_reason, ret, open_ret, approx, status, type, bucket FROM news_intraday_paper "
                       "WHERE market = %s AND day >= %s ORDER BY day DESC, id", (MARKET, cut))  # fmt: skip
    cols = [d.name for d in cur.description]
    rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
    closed = [r for r in rows if r["status"] == "closed" and r["ret"] is not None]
    by_rule: dict = {}
    for rule in sorted({r["rule"] for r in closed}):
        x = np.array([r["ret"] for r in closed if r["rule"] == rule], float)
        y = np.array([r["open_ret"] for r in closed if r["rule"] == rule and r["open_ret"] is not None], float)
        by_rule[rule] = {"trades": len(x), "avg": float(x.mean()), "hit": float((x > 0).mean()), "open_avg": float(y.mean()) if len(y) else None,
                         "open_n": len(y)}  # fmt: skip
    allx = np.array([r["ret"] for r in closed], float)
    return {"lane": LANE, "status": "experimental", "open": sum(r["status"] == "open" for r in rows), "closed": len(closed),
            "approx": sum(bool(r["approx"]) for r in closed), "avg": float(allx.mean()) if len(allx) else None,
            "hit": float((allx > 0).mean()) if len(allx) else None, "by_rule": by_rule, "recent": rows[:30],
            "note": "paper entries at the price seen at the alert; after intraday costs; open_ret = bought the open and sold at the same time"}  # fmt: skip


def record_text(r: dict) -> str:
    if not r["closed"] and not r["open"]:
        return f"Lane {LANE} (experimental): no paper entries yet."
    pc = lambda v: "—" if v is None else f"{v * 100:+.2f}%"
    head = (f"Lane {LANE} (experimental): {r['closed']} closed, {r['open']} open; average {pc(r['avg'])} after costs"
            + (f", hit {r['hit'] * 100:.0f}%" if r["hit"] is not None else "") + (f"; {r['approx']} scored from the daily bar" if r["approx"] else ""))  # fmt: skip
    lines = [head]
    for rule, x in r["by_rule"].items():
        lines.append(f"  {rule}: {x['trades']} trades, avg {pc(x['avg'])}, hit {x['hit'] * 100:.0f}%, buy-the-open same time {pc(x['open_avg'])} (n {x['open_n']})")
    return "\n".join(lines)
