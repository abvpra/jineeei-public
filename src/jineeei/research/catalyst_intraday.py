"""The catalyst-intraday paper test (owner's rule of 27 Nov 2026), lane IN:news:intraday (experimental). India only. PAPER ONLY: nothing here
places an order; it freezes a list, simulates trades on the day's prices and records the result.

Daily list    08:40 card -> the top `top` stocks with materiality `meaningful` or above (not unsized, not "already moved" during the previous
              session, not Evaluator risk red, liquidity at least `min_liquidity`), frozen at 09:10 and kept as "catalyst-intraday <date>", with a
              random control of liquid stocks under the same rule. The rows never change after the freeze (a trigger refuses it).
Variants      A  Rs 5,000 per stock, qty = floor(5000 / entry), entry at the first trade price (09:15 open), sell half at entry +2%, the rest at
                 entry +5%, stop at entry -1% on the whole remaining position, anything left at 15:15.
              B  as A with the stop at entry -2%.
              C  entry only on the first price above the high of the first 15 minutes (none by 13:00 = no trade), stop at the low of the first
                 15 minutes, the same +2% / +5% halves, 15:15 exit.
              OPEN (baseline)  the same stock bought at the open and sold at 15:15.
Costs         config/costs.toml [groww_intraday], one order per fill: the buy, each sell leg (so a half sold at +2% and the rest at 15:15 pays two
              sell orders, each with its own brokerage minimum).
Fills         Minute bars (groww-bars / the live feed) when they cover the session; otherwise the 15-minute watch snapshots, marked `approx`
              (the entry is then the day's daily-bar open, the true first trade price). A stop, target or breakout crossed between two observations
              fills at the first observed price beyond the level, never at the level itself: a gap at the open of the bar, else the bar's extreme in
              the direction of the cross (its low for a stop, its high for a target or a breakout). When one bar touches both the stop and a
              target, the stop counts first. Targets and breakouts filled at a bar's extreme are slightly generous, stops slightly harsh: they
              roughly cancel, and the same convention applies to every variant, the control and the baseline.
              Variant C starts watching for the stop in the bar AFTER the breakout bar (the order inside a bar is unknown).
Review        After `min_trades` executed trades of a variant: which variant (if any) beats the control and the baseline after costs (a bootstrap
              of the mean difference); the owner decides. Nothing here changes a lane's status.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import logging
import tomllib
from dataclasses import dataclass

import numpy as np

from ..config import CONFIG_DIR
from . import costs
from . import news_minute as nm

log = logging.getLogger("jineeei.catalyst_intraday")
LANE = "IN:news:intraday"
MARKET = "IN"
VARIANTS = ("A", "B", "C")
ALL = (*VARIANTS, "OPEN")
BUCKET_RANK = {"unsized": 0, "small": 1, "meaningful": 2, "large": 3, "transformational": 4}
IST = nm.IST


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "catalyst_intraday.toml", "rb") as f:
        return tomllib.load(f)


def _hm(s: str) -> int:
    """Minutes after the 09:15 open of a clock time "HH:MM"."""
    h, m = (int(x) for x in str(s).split(":"))
    return h * 60 + m - nm.OPEN_MIN


def _at(day: dt.date, minute: int) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(9, 15), tzinfo=IST) + dt.timedelta(minutes=int(minute))


# ============================================================================= the day's prices
@dataclass
class Path:
    """A stock-day as observations: bars (O, H, L, C of each minute) or snapshots (one price: O = H = L = C)."""

    day: dt.date
    m: np.ndarray      # minutes after 09:15 of each observation (a bar's start)
    o: np.ndarray
    h: np.ndarray
    lo: np.ndarray
    c: np.ndarray
    source: str        # bars | snapshots
    approx: bool
    open_price: float  # the first trade price of the session
    range_high: float | None = None   # high / low of the first `range_minutes` (None = not known)
    range_low: float | None = None

    def __len__(self) -> int:
        return len(self.m)


def path_from_bars(day: dt.date, d: nm.Day, cfg: dict) -> Path | None:
    """A Path from minute bars when they cover the session up to the exit time (else None: the snapshots are used)."""
    ex = _hm(cfg["trade"]["exit_time"])
    if d is None or not len(d) or int(d.m[0]) > 10:
        return None
    if (d.m < ex).sum() < float(cfg["fills"]["min_bar_coverage"]) * ex / max(d.bar, 1):
        return None
    rm = int(cfg["variants"]["C"]["range_minutes"])
    inside = d.m < rm
    rh = rl = None
    if inside.any() and int(d.m[inside].max()) >= rm - 3:  # the first range is complete
        rh, rl = float(d.h[inside].max()), float(d.l[inside].min())
    return Path(day, d.m.astype(int), d.o.astype(float), d.h.astype(float), d.l.astype(float), d.c.astype(float), "bars", False, float(d.o[0]), rh, rl)


def path_from_ticks(day: dt.date, rows: list, daily_open: float | None, cfg: dict) -> Path | None:
    """A Path from the watch's snapshots [(ts, price, day_high, day_low)]. Marked approx. The entry is the daily bar's open when it is known."""
    pts = []
    for ts, price, hi, low in rows:
        k = round((ts.astimezone(IST) - _at(day, 0)).total_seconds() / 60)
        if 0 <= k < nm.CLOSE_MIN - nm.OPEN_MIN and price is not None:
            pts.append((k, float(price), hi, low))
    if not pts:
        return None
    pts.sort()
    m = np.array([p[0] for p in pts])
    px = np.array([p[1] for p in pts])
    rm = int(cfg["variants"]["C"]["range_minutes"])
    rh = rl = None
    for k, _p, hi, low in pts:  # the first snapshot after the first range closed carries the day's high / low of exactly that range
        if rm <= k <= rm + 12 and hi is not None and low is not None:
            rh, rl = float(hi), float(low)
            break
    return Path(day, m, px, px.copy(), px.copy(), px.copy(), "snapshots", True, float(daily_open) if daily_open else float(px[0]), rh, rl)


def load_path(conn, symbol: str, day: dt.date, cfg: dict) -> Path | None:
    """Minute bars when stored and complete (Groww's candles, or the live feed's minutes when the candles are missing), else the watch's
    snapshots (approx), else None."""
    from . import news_watch

    b = None
    with contextlib.suppress(Exception):
        b = news_watch.bars_day(conn, symbol, day)
    p = path_from_bars(day, b, cfg) if b is not None else None
    if p is not None:
        with contextlib.suppress(Exception):
            n = conn.execute("SELECT count(*) FILTER (WHERE source = 'ticks') FROM bars_1m WHERE market = %s AND symbol = %s "
                             "AND (ts AT TIME ZONE 'Asia/Kolkata')::date = %s", (MARKET, symbol, day)).fetchone()[0]  # fmt: skip
            if n:
                p.source = "live"  # minutes built from the WebSocket ticks: every tick seen, not a 15-minute sample
        return p
    rows = conn.execute("SELECT ts, price, day_high, day_low FROM catalyst_intraday_ticks WHERE market = %s AND symbol = %s "
                        "AND (ts AT TIME ZONE 'Asia/Kolkata')::date = %s ORDER BY ts", (MARKET, symbol, day)).fetchall()  # fmt: skip
    if not rows:
        return None
    o = conn.execute("""SELECT o.open FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND i.symbol = %s
                        AND o.trade_date = %s""", (MARKET, symbol, day)).fetchone()  # fmt: skip
    return path_from_ticks(day, rows, float(o[0]) if o and o[0] else None, cfg)


# ============================================================================= the simulation
def _exit_obs(p: Path, ex: int) -> tuple[int, float, bool]:
    """(index, price, stale) of the 15:15 sale: the first observation at or after the exit time (a bar's open); else the last one (stale)."""
    after = np.flatnonzero(p.m >= ex)
    if len(after):
        i = int(after[0])
        return i, float(p.o[i]), False
    i = len(p) - 1
    limit = 5 if p.source in ("bars", "live") else 20
    return i, float(p.c[i]), bool(ex - int(p.m[i]) > limit)


def _fees(ccfg: dict, model: str, qty: int, entry: float, legs: list[dict]) -> float:
    total = costs.fee(ccfg, model, "buy", qty, entry)["total"]
    for g in legs:
        total += costs.fee(ccfg, model, "sell", g["qty"], g["price"])["total"]
    return round(total, 2)


def _finish(p: Path, entry: float, entry_m: int, qty: int, legs: list[dict], flags: dict, cfg: dict, ccfg: dict) -> dict:
    model = cfg["trade"]["cost_model"]
    gross = sum(g["qty"] * (g["price"] - entry) for g in legs)
    fees = _fees(ccfg, model, qty, entry, legs)
    net = gross - fees
    invested = qty * entry
    return {"status": "traded", "no_trade_reason": None, "source": p.source, "approx": bool(p.approx or flags.get("stale")),
            "entry_at": _at(p.day, entry_m), "entry": float(entry), "qty": int(qty), "legs": legs, "exit_reason": legs[-1]["reason"],
            "hit2": bool(flags.get("hit2")), "hit5": bool(flags.get("hit5")), "stopped": legs[-1]["reason"] == "stop",
            "gross": round(gross, 2), "fees": fees, "net": round(net, 2), "ret": float(net / invested)}  # fmt: skip


def _no_trade(p: Path | None, reason: str, status: str = "no_trade") -> dict:
    return {"status": status, "no_trade_reason": reason, "source": p.source if p else None, "approx": bool(p.approx) if p else False, "entry_at": None,
            "entry": None, "qty": None, "legs": None, "exit_reason": None, "hit2": None, "hit5": None, "stopped": None, "gross": None, "fees": None,
            "net": None, "ret": None}  # fmt: skip


def _walk(p: Path, start: int, entry: float, qty: int, stop: float, cfg: dict) -> tuple[list[dict], dict]:
    """The exits of an open position from observation `start` on: stop first, then +tp1 (half) and +tp2 (the rest), else the time exit."""
    t = cfg["trade"]
    ex = _hm(t["exit_time"])
    lv1, lv2 = entry * (1 + float(t["tp1"])), entry * (1 + float(t["tp2"]))
    half = int(qty * float(t["half"]))
    rem = qty
    legs: list[dict] = []
    flags = {"hit2": False, "hit5": False, "stale": False}

    def sell(i: int, n: int, price: float, reason: str) -> None:
        legs.append({"at": _at(p.day, int(p.m[i])).isoformat(), "price": float(price), "qty": int(n), "reason": reason})

    for i in range(start, len(p)):
        if p.m[i] >= ex:
            break
        o, h, lo = float(p.o[i]), float(p.h[i]), float(p.lo[i])
        if lo <= stop or o <= stop:  # the stop counts first, even when the same bar also reached a target
            sell(i, rem, o if o <= stop else lo, "stop")
            return legs, flags
        if not flags["hit2"] and h >= lv1:
            flags["hit2"] = True
            if half > 0:
                sell(i, half, o if o >= lv1 else h, "tp1")
                rem -= half
        if not flags["hit5"] and h >= lv2:
            flags["hit5"] = True
            sell(i, rem, o if o >= lv2 else h, "tp2")
            return legs, flags
    i, price, stale = _exit_obs(p, ex)
    flags["stale"] = stale
    sell(i, rem, price, "time")
    return legs, flags


def simulate(p: Path | None, variant: str, cfg: dict | None = None, ccfg: dict | None = None) -> dict:
    """One stock-day for a variant (A, B, C or OPEN): the trade, its sells, and the result after costs. `no_data` / `no_trade` carry a reason."""
    cfg = cfg or load_config()
    ccfg = ccfg or costs.load_config()
    if p is None or not len(p):
        return _no_trade(None, "no prices for the day", "no_data")
    t = cfg["trade"]
    ex = _hm(t["exit_time"])
    if variant == "C":
        v = cfg["variants"]["C"]
        if p.range_high is None or p.range_low is None:
            return _no_trade(p, "first 15 minutes not known (needs minute bars or the 09:30 watch)")
        last = _hm(v["no_break_after"])
        idx = np.flatnonzero((p.m >= int(v["range_minutes"])) & (p.m <= last) & (p.h > p.range_high))
        if not len(idx):
            return _no_trade(p, f"no break above the first {int(v['range_minutes'])} minutes' high by {v['no_break_after']}")
        i = int(idx[0])
        entry = float(p.o[i]) if p.o[i] > p.range_high else float(p.h[i])
        qty = int(float(t["budget"]) // entry)
        if qty < 1:
            return _no_trade(p, "price above the budget per stock")
        stop = float(p.range_low) * (1 - float(v.get("stop_buffer", 0.0)))
        legs, flags = _walk(p, i + 1, entry, qty, stop, cfg)
        return _finish(p, entry, int(p.m[i]), qty, legs, flags, cfg, ccfg)
    entry = float(p.open_price)
    qty = int(float(t["budget"]) // entry) if entry > 0 else 0
    if qty < 1:
        return _no_trade(p, "price above the budget per stock")
    if variant == "OPEN":
        i, price, stale = _exit_obs(p, ex)
        legs = [{"at": _at(p.day, int(p.m[i])).isoformat(), "price": price, "qty": qty, "reason": "time"}]
        return _finish(p, entry, int(p.m[0]), qty, legs, {"stale": stale}, cfg, ccfg) | {"hit2": None, "hit5": None, "stopped": False}
    legs, flags = _walk(p, 0, entry, qty, entry * (1 - float(cfg["variants"][variant]["stop"])), cfg)
    return _finish(p, entry, int(p.m[0]), qty, legs, flags, cfg, ccfg)


# ============================================================================= the daily list
def _jsonable(o):
    if isinstance(o, dt.datetime | dt.date):
        return o.isoformat()
    if hasattr(o, "__float__"):
        return float(o)
    return str(o)


def select_picks(card: dict, cfg: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(picks, skipped) from the card's rows: the card order (materiality, then liquidity), the first `top` that pass every rule. `skipped` says why
    each other card stock was left out."""
    cfg = cfg or load_config()
    lc = cfg["list"]
    floor = BUCKET_RANK[lc["min_bucket"]]
    moved = {r["symbol"] for r in card.get("moved") or []}
    picks, skipped = [], []
    for r in card.get("rows") or []:
        why = []
        if r["symbol"] in moved:
            why.append("already moved during the previous session")
        if r.get("bucket") == "unsized":
            if not lc.get("allow_unsized", False):
                why.append("unsized")
            elif not (r.get("direction") or 0):
                why.append("unsized and not clearly positive")
        elif BUCKET_RANK.get(r.get("bucket"), 0) < floor:
            why.append(f"{r.get('bucket')} is below {lc['min_bucket']}")
        if (r.get("direction") or 0) < 0:
            why.append("negative news")
        e = r.get("evaluator") or {}
        if e.get("computed") and e.get("verdict") == "red":
            why.append("Evaluator risk red")
        liq = r.get("liq")
        if liq is None or liq < float(lc["min_liquidity"]):
            why.append("liquidity " + ("unknown" if liq is None else f"{liq * 100:.0f}th percentile") + f", below {float(lc['min_liquidity']) * 100:.0f}th")
        if not why and len(picks) >= int(lc["top"]):
            why.append(f"beyond the top {int(lc['top'])}")
        if why:
            skipped.append({"symbol": r["symbol"], "why": "; ".join(why)})
        else:
            picks.append(r)
    return picks, skipped


def draw_control(conn, day: dt.date, card: dict, picks: list[dict], cfg: dict | None = None, as_of: dt.date | None = None, marks_fn=None) -> list[dict]:
    """`control_n` random liquid stocks under the same rule (liquidity floor, not Evaluator red), without the catalyst: not a pick and not on the card.
    Seeded by the day, so the same day gives the same draw."""
    from . import news_catalyst

    cfg = cfg or load_config()
    lc = cfg["list"]
    n = int(lc["control_n"])
    taken = {r["symbol"] for r in picks} | {r["symbol"] for r in (card.get("rows") or []) + (card.get("moved") or [])}
    pool = sorted(r[0] for r in conn.execute("SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ'") if r[0] not in taken)
    liq = news_catalyst.liquidity_percentiles(conn, MARKET, pool, int(news_catalyst.load_catalyst_config()["liquidity_window"]))
    pool = [s for s in pool if liq.get(s) is not None and liq[s] >= float(lc["min_liquidity"])]
    seed = int(hashlib.sha256(f"catalyst-intraday{MARKET}{day}".encode()).hexdigest()[:8], 16)
    order = list(np.random.default_rng(seed).permutation(pool)) if pool else []
    marks_fn = marks_fn or news_catalyst.evaluator_marks
    out: list[dict] = []
    for k in range(0, len(order), 10):
        chunk = [str(s) for s in order[k:k + 10]]
        marks = marks_fn(conn, MARKET, chunk, as_of)
        for s in chunk:
            e = marks.get(s) or {}
            if e.get("computed") and e.get("verdict") == "red":
                continue
            out.append({"symbol": s, "liq": liq[s], "evaluator": e})
            if len(out) >= n:
                return out
    return out


def stored_card(conn, day: dt.date) -> dict | None:
    row = conn.execute("SELECT result FROM news_catalyst_runs WHERE kind = 'card' AND market = %s AND window_end = %s ORDER BY created_at DESC, id DESC LIMIT 1",
                       (MARKET, day)).fetchone()  # fmt: skip
    return row[0] if row else None


def money(v: float | None) -> str:
    return "—" if v is None else f"{'+' if v >= 0 else '−'}₹{abs(v):,.0f}"


def pct(v: float | None, d: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{d}f}%"


def list_text(day: dt.date, label: str, picks: list[dict], control: list[dict], source: str, cfg: dict) -> str:
    from . import news_catalyst as nc

    t = cfg["trade"]
    L = [f"🗒 {label} · frozen {cfg['list']['freeze_at']} · paper only"]
    if not picks:
        L.append("No stock passed the rule today (nothing to simulate).")
    for i, r in enumerate(picks, 1):
        amt = nc.amount_text(r)
        L.append(f"{i}. {r['symbol']} · {nc.TYPE_LABEL.get(r.get('type'), r.get('type'))} · {r.get('bucket')}" + (f" ({amt})" if amt else " (amount not stated)" if r.get("bucket") == "unsized" else "")
                 + (f" · liquidity {r['liq'] * 100:.0f}th pct" if r.get("liq") is not None else ""))  # fmt: skip
    if control:
        L.append("Control (random liquid stocks): " + ", ".join(c["symbol"] for c in control))
    if source != "card_0840":
        L.append("Note: no stored 08:40 card, so this list was rebuilt at the freeze.")
    L.append(f"Rule A: ₹{float(t['budget']):,.0f} each, buy the {t['entry_time']} open, sell half at +{float(t['tp1']) * 100:g}%, the rest at +{float(t['tp2']) * 100:g}%, "
             f"stop −{float(cfg['variants']['A']['stop']) * 100:g}%, out at {t['exit_time']}. B: stop −{float(cfg['variants']['B']['stop']) * 100:g}%. "
             f"C: only on a break of the first {int(cfg['variants']['C']['range_minutes'])}-minute high. Paper only, never orders ({LANE}, experimental).")  # fmt: skip
    return "\n".join(L)[:3900]


def freeze(conn, day: dt.date, now: dt.datetime | None = None, send=None, cfg: dict | None = None, marks_fn=None) -> dict:
    """09:10: freezes the day's list from the stored 08:40 card (else a card built now), draws the control, sends the list. Once per day: an
    existing list is never changed."""
    from ..calendars import expected_sessions
    from . import news_catalyst, paper

    cfg = cfg or load_config()
    paper.float_numeric(conn)
    now = now or paper.now_utc()
    if conn.execute("SELECT 1 FROM catalyst_intraday_lists WHERE market = %s AND day = %s", (MARKET, day)).fetchone():
        return {"skipped": "already frozen", "day": day}
    if not expected_sessions(conn, MARKET, day, day):
        return {"skipped": "not a session", "day": day}
    card = stored_card(conn, day)
    source = "card_0840"
    if card is None:
        card = news_catalyst.build(conn, MARKET, now)
        source = "rebuilt"
        if card.get("target") != day.isoformat():
            card = {"rows": [], "moved": [], "target": day.isoformat(), "generated_at": now.isoformat(), "last_session": card.get("last_session")}
    picks, skipped = select_picks(card, cfg)
    as_of = dt.date.fromisoformat(card["last_session"]) if card.get("last_session") else None
    control = draw_control(conn, day, card, picks, cfg, as_of, marks_fn) if picks else []
    label = cfg["list"]["label"].format(day=day.isoformat())
    cfg_json = json.dumps(cfg, default=_jsonable)
    gen = card.get("generated_at")
    conn.execute("INSERT INTO catalyst_intraday_lists (market, day, label, frozen_at, source, card_generated_at, config, skipped) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                 (MARKET, day, label, now, source, gen, cfg_json, json.dumps(skipped)))  # fmt: skip
    for i, r in enumerate(picks, 1):
        e = r.get("evaluator") or {}
        conn.execute("INSERT INTO catalyst_intraday_picks (market, day, symbol, kind, rank, news_id, type, bucket, amount, amount_unit, headline, liquidity, "
                     "evaluator_verdict, evaluator_mark) VALUES (%s,%s,%s,'pick',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                     (MARKET, day, r["symbol"], i, r.get("news_id"), r.get("type"), r.get("bucket"), _f(r.get("amount")), r.get("amount_unit"), r.get("headline"),
                      _f(r.get("liq")), e.get("verdict"), _f(e.get("mark"))))  # fmt: skip
    for i, c in enumerate(control, 1):
        e = c.get("evaluator") or {}
        conn.execute("INSERT INTO catalyst_intraday_picks (market, day, symbol, kind, rank, liquidity, evaluator_verdict, evaluator_mark) VALUES (%s,%s,%s,'control',%s,%s,%s,%s)",
                     (MARKET, day, c["symbol"], i, _f(c.get("liq")), e.get("verdict"), _f(e.get("mark"))))  # fmt: skip
    conn.commit()
    sent = False
    if cfg["list"].get("telegram", True):
        text = list_text(day, label, picks, control, source, cfg)
        sent = bool((send or _notify)(text))
        if sent:
            conn.execute("UPDATE catalyst_intraday_lists SET telegram_list_at = now() WHERE market = %s AND day = %s", (MARKET, day))
            conn.commit()
    return {"day": day, "label": label, "source": source, "picks": [r["symbol"] for r in picks], "control": [c["symbol"] for c in control],
            "skipped": skipped, "sent": sent}  # fmt: skip


def _f(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _notify(text: str) -> bool:
    try:
        from .. import notify

        return bool(notify.send(text))
    except Exception:
        log.exception("catalyst-intraday message failed")
        return False


def fetch_bars(conn, day: dt.date) -> dict:
    """With groww.live: the frozen stocks' 1-minute candles for the day from Groww (only those without a near-full day). Never raises."""
    try:
        from ..groww import client as gclient
        from ..groww import live as glive

        if not gclient.live_enabled():
            return {"skipped": "groww.live is false"}
        return glive.ensure_bars(conn, day, frozen_symbols(conn, day))
    except Exception as e:  # noqa: BLE001 - scoring falls back to the snapshots
        log.warning("catalyst-intraday bars unavailable: %s", type(e).__name__)
        with contextlib.suppress(Exception):
            conn.rollback()
        return {"errors": [f"{type(e).__name__}"]}


def frozen_symbols(conn, day: dt.date) -> list[str]:
    """Today's picks and control (what the feed, the bars and the snapshots follow)."""
    try:
        return [r[0] for r in conn.execute("SELECT symbol FROM catalyst_intraday_picks WHERE market = %s AND day = %s ORDER BY (kind = 'control'), rank", (MARKET, day))]
    except Exception:  # noqa: BLE001 - a database without the table yet
        conn.rollback()
        return []


# ============================================================================= the watch's snapshots (the fallback when minute bars are missing)
def snapshot(conn, now: dt.datetime | None = None, fetch=None) -> dict:
    """Called by every 15-minute watch run during the session: one price (and the day's high / low so far) per frozen stock. `fetch(symbol)`
    returns NSE-style minute points [[HH:MM, price, _]] (injected in tests). Never raises."""
    from . import news_watch, paper

    res: dict = {"stored": 0}
    try:
        now = now or paper.now_utc()
        local = now.astimezone(IST)
        k = local.hour * 60 + local.minute - nm.OPEN_MIN
        if not 0 <= k < nm.CLOSE_MIN - nm.OPEN_MIN:
            return res | {"closed": True}
        use_live = _live_on()
        for sym in frozen_symbols(conn, local.date()):
            pts = []
            if not use_live or _live_now(conn, sym, local.date(), now) is None:
                try:
                    pts = (fetch or news_watch.fetch_points)(sym)
                except Exception:  # noqa: BLE001 - one feed failing must not stop the others
                    pts = []
            price = hi = lo = None
            src = "nse"
            live = _live_now(conn, sym, local.date(), now) if use_live else None
            if live:  # the Groww feed: latest tick, and the day's high / low so far from its minutes
                price, hi, lo = live
                src = "live"
            else:
                prices = [float(x[1]) for x in pts or [] if len(x) > 1 and x[1] is not None]
                if prices:
                    price, hi, lo = prices[-1], max(prices), min(prices)
                else:
                    r = conn.execute("SELECT price, ts FROM live_ticks WHERE market = %s AND symbol = %s", (MARKET, sym)).fetchone()
                    if r and (now - r[1]).total_seconds() <= 180:
                        price, src = float(r[0]), "live"
            if price is None:
                continue
            conn.execute("INSERT INTO catalyst_intraday_ticks (market, symbol, ts, price, day_high, day_low, source) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                         (MARKET, sym, now.replace(second=0, microsecond=0), price, hi, lo, src))  # fmt: skip
            res["stored"] += 1
        conn.commit()
    except Exception as e:
        log.exception("catalyst-intraday snapshot failed")
        res["error"] = f"{type(e).__name__}: {e}"[:200]
        with contextlib.suppress(Exception):
            conn.rollback()
    return res


def _live_on() -> bool:
    try:
        from ..groww import client as gclient

        return gclient.live_enabled()
    except Exception:  # noqa: BLE001
        return False


def _live_now(conn, sym: str, day: dt.date, now: dt.datetime, max_age_s: int = 180) -> tuple[float, float | None, float | None] | None:
    """(price, day high, day low) from the Groww feed: a tick no older than `max_age_s`, the high / low of the day's stored minutes."""
    try:
        r = conn.execute("SELECT price, ts FROM live_ticks WHERE market = %s AND symbol = %s", (MARKET, sym)).fetchone()
        if not r or (now - r[1]).total_seconds() > max_age_s:
            return None
        hl = conn.execute("SELECT max(high), min(low) FROM bars_1m WHERE market = %s AND symbol = %s AND ts >= %s AND ts <= %s",
                          (MARKET, sym, _at(day, 0), now)).fetchone()  # fmt: skip
        px = float(r[0])
        hi = max(float(hl[0]), px) if hl and hl[0] is not None else None
        lo = min(float(hl[1]), px) if hl and hl[1] is not None else None
        return px, hi, lo
    except Exception:  # noqa: BLE001 - an old database: the NSE feed is used
        conn.rollback()
        return None


# ============================================================================= scoring the day
def _list_rows(conn, day: dt.date) -> list[tuple[str, str]]:
    return [(r[0], r[1]) for r in conn.execute("SELECT symbol, kind FROM catalyst_intraday_picks WHERE market = %s AND day = %s ORDER BY (kind = 'control'), rank", (MARKET, day))]


def _store(conn, day: dt.date, symbol: str, kind: str, variant: str, r: dict) -> None:
    conn.execute(
        """INSERT INTO catalyst_intraday_trades (market, day, symbol, kind, variant, status, no_trade_reason, source, approx, entry_at, entry, qty, legs,
               exit_reason, hit2, hit5, stopped, gross, fees, net, ret, scored_at)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, now())
           ON CONFLICT (market, day, symbol, variant) DO UPDATE SET status = EXCLUDED.status, no_trade_reason = EXCLUDED.no_trade_reason,
               source = EXCLUDED.source, approx = EXCLUDED.approx, entry_at = EXCLUDED.entry_at, entry = EXCLUDED.entry, qty = EXCLUDED.qty,
               legs = EXCLUDED.legs, exit_reason = EXCLUDED.exit_reason, hit2 = EXCLUDED.hit2, hit5 = EXCLUDED.hit5, stopped = EXCLUDED.stopped,
               gross = EXCLUDED.gross, fees = EXCLUDED.fees, net = EXCLUDED.net, ret = EXCLUDED.ret, scored_at = now()""",
        (MARKET, day, symbol, kind, variant, r["status"], r["no_trade_reason"], r["source"], r["approx"], r["entry_at"], r["entry"], r["qty"],
         None if r["legs"] is None else json.dumps(r["legs"]), r["exit_reason"], r["hit2"], r["hit5"], r["stopped"], r["gross"], r["fees"], r["net"], r["ret"]))  # fmt: skip


def score_day(conn, day: dt.date, send=None, cfg: dict | None = None, now: dt.datetime | None = None) -> dict:
    """Simulates every frozen stock for A, B, C and the baseline from the day's prices and stores the trades (a re-run replaces them, so a day first
    scored from snapshots is improved when the minute bars arrive). Sends the one-line end-of-day result once."""
    from . import paper

    cfg = cfg or load_config()
    paper.float_numeric(conn)
    ccfg = costs.load_config()
    stocks = _list_rows(conn, day)
    if not stocks:
        return {"skipped": "no list for the day", "day": day}
    out = {"day": day, "stocks": len(stocks), "bars": 0, "live": 0, "snapshots": 0, "no_data": 0}
    for sym, kind in stocks:
        p = load_path(conn, sym, day, cfg)
        if p is None:
            out["no_data"] += 1
        else:
            out[p.source] += 1
        for v in ALL:
            _store(conn, day, sym, kind, v, simulate(p, v, cfg, ccfg))
    conn.execute("UPDATE catalyst_intraday_lists SET scored_at = now() WHERE market = %s AND day = %s", (MARKET, day))
    conn.commit()
    row = conn.execute("SELECT telegram_eod_at FROM catalyst_intraday_lists WHERE market = %s AND day = %s", (MARKET, day)).fetchone()
    got = conn.execute("SELECT count(*) FROM catalyst_intraday_trades WHERE market = %s AND day = %s AND status <> 'no_data'", (MARKET, day)).fetchone()[0]
    if row and row[0] is None and got and cfg["list"].get("telegram", True) and (send or _notify)(eod_text(conn, day, cfg)):
        conn.execute("UPDATE catalyst_intraday_lists SET telegram_eod_at = now() WHERE market = %s AND day = %s", (MARKET, day))
        conn.commit()
        out["sent"] = True
    return out


def score_recent(conn, days: int = 3, send=None) -> list[dict]:
    """Scores the last `days` listed sessions again (the nightly: daily-bar opens and minute bars that arrived late improve earlier approx days)."""
    rows = [r[0] for r in conn.execute("SELECT day FROM catalyst_intraday_lists WHERE market = %s ORDER BY day DESC LIMIT %s", (MARKET, days))]
    return [score_day(conn, d, send=send) for d in rows]


def refresh(conn, days: int = 5, now: dt.datetime | None = None) -> dict:
    """The page's Refresh button: scores the last `days` listed sessions again from the prices stored since (no Telegram). A session still in progress is
    left alone until the 15:45 close, so a half-day is never scored as if the 15:15 exit had happened."""
    now = (now or dt.datetime.now(IST)).astimezone(IST)
    done = now.date() if now.time() >= dt.time(15, 45) else now.date() - dt.timedelta(days=1)
    rows = [r[0] for r in conn.execute("SELECT day FROM catalyst_intraday_lists WHERE market = %s AND day <= %s ORDER BY day DESC LIMIT %s", (MARKET, done, days))]
    out = [score_day(conn, d, send=lambda _t: False, now=now) for d in rows]
    waiting = conn.execute("SELECT count(*) FROM catalyst_intraday_lists WHERE market = %s AND day > %s", (MARKET, done)).fetchone()[0]
    return {"scored": [str(x["day"]) for x in out if "skipped" not in x], "in_progress": int(waiting), "as_of": now.isoformat()}


def day_rows(conn, day: dt.date) -> list[dict]:
    cur = conn.execute("SELECT symbol, kind, variant, status, no_trade_reason, source, approx, entry, qty, exit_reason, hit2, hit5, stopped, gross, fees, net, ret "
                       "FROM catalyst_intraday_trades WHERE market = %s AND day = %s ORDER BY kind, symbol, variant", (MARKET, day))  # fmt: skip
    cols = [d.name for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def eod_text(conn, day: dt.date, cfg: dict | None = None) -> str:
    rows = day_rows(conn, day)
    label = (cfg or load_config())["list"]["label"].format(day=day.isoformat())
    bits = []
    for v in ALL:
        x = [r for r in rows if r["kind"] == "pick" and r["variant"] == v and r["status"] == "traded"]
        name = "buy-open-sell-15:15" if v == "OPEN" else v
        bits.append(f"{name} {pct(float(np.mean([r['ret'] for r in x])) if x else None)} ({len(x)} trades, {money(sum(r['net'] for r in x)) if x else '—'})")
    c = [r for r in rows if r["kind"] == "control" and r["variant"] == "A" and r["status"] == "traded"]
    approx = any(r["approx"] for r in rows if r["status"] == "traded")
    return (f"📊 {label}: picks " + " · ".join(bits) + f" · control A {pct(float(np.mean([r['ret'] for r in c])) if c else None)} ({len(c)} trades)"
            + (" · approx (15-minute snapshots)" if approx else "") + ". After costs, paper only.")  # fmt: skip


# ============================================================================= the record
def _stats(rows: list[dict]) -> dict:
    x = [r for r in rows if r["status"] == "traded" and r["ret"] is not None]
    if not x:
        return {"trades": 0, "no_trade": sum(r["status"] == "no_trade" for r in rows), "no_data": sum(r["status"] == "no_data" for r in rows)}
    rets = np.array([r["ret"] for r in x], float)
    by_day: dict = {}
    for r in x:
        by_day.setdefault(r["day"], []).append(r)
    day_mean = {d: float(np.mean([q["ret"] for q in v])) for d, v in by_day.items()}
    day_rs = {d: float(sum(q["net"] for q in v)) for d, v in by_day.items()}
    worst = min(day_mean, key=day_mean.get)
    return {"trades": len(x), "hit2": float(np.mean([bool(r["hit2"]) for r in x])) if x[0]["hit2"] is not None else None,
            "hit5": float(np.mean([bool(r["hit5"]) for r in x])) if x[0]["hit5"] is not None else None,
            "stopped": float(np.mean([bool(r["stopped"]) for r in x])), "avg": float(rets.mean()), "median": float(np.median(rets)),
            "worst_day": day_mean[worst], "worst_day_rs": day_rs[worst], "worst_day_date": worst.isoformat(), "profit": float(sum(r["net"] for r in x)),
            "approx": sum(bool(r["approx"]) for r in x), "days": len(day_mean), "no_trade": sum(r["status"] == "no_trade" for r in rows),
            "no_data": sum(r["status"] == "no_data" for r in rows)}  # fmt: skip


def _all_trades(conn, days: int | None = None) -> list[dict]:
    q = ("SELECT t.day, t.symbol, t.kind, t.variant, t.status, t.approx, t.hit2, t.hit5, t.stopped, t.net, t.ret, p.bucket "
         "FROM catalyst_intraday_trades t LEFT JOIN catalyst_intraday_picks p ON p.market = t.market AND p.day = t.day AND p.symbol = t.symbol "
         "WHERE t.market = %s" + (" AND t.day >= current_date - %s" if days else "") + " ORDER BY t.day, t.symbol, t.variant")
    cur = conn.execute(q, (MARKET, days) if days else (MARKET,))
    cols = [d.name for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def _boot_diff(a: np.ndarray, b: np.ndarray | None, reps: int, conf: float, paired: bool) -> dict:
    """Mean of `a` minus mean of `b` (or of the paired differences) with a bootstrap interval of the given confidence."""
    rng = np.random.default_rng(20261127)
    if paired:
        d = a - b
        idx = rng.integers(0, len(d), size=(reps, len(d)))
        boots = d[idx].mean(axis=1)
        mean = float(d.mean())
    else:
        ia = rng.integers(0, len(a), size=(reps, len(a)))
        ib = rng.integers(0, len(b), size=(reps, len(b)))
        boots = a[ia].mean(axis=1) - b[ib].mean(axis=1)
        mean = float(a.mean() - b.mean())
    lo, hi = np.quantile(boots, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    return {"diff": mean, "lo": float(lo), "hi": float(hi)}


def review(conn, cfg: dict | None = None, trades: list[dict] | None = None) -> dict:
    """After `min_trades` executed trades of a variant: does it beat the random control and the buy-the-open baseline after costs? The baseline is the
    same stocks on the same days, bought at the open and sold at 15:15 (a paired comparison); the control runs the same variant on random liquid
    stocks. A variant "beats" a comparison when the lower end of the bootstrap interval of the mean difference is above zero. A proposal only: the
    owner decides, and the lane stays experimental."""
    cfg = cfg or load_config()
    rv = cfg["review"]
    need, reps, conf = int(rv["min_trades"]), int(rv["reps"]), float(rv["confidence"])
    trades = trades if trades is not None else _all_trades(conn)
    ok = [r for r in trades if r["status"] == "traded" and r["ret"] is not None]
    open_ret = {(r["day"], r["symbol"]): r["ret"] for r in ok if r["variant"] == "OPEN"}
    out: dict = {"lane": LANE, "lane_status": "experimental", "min_trades": need, "variants": {}, "proposal": None}
    best = None
    for v in VARIANTS:
        pk = [r for r in ok if r["kind"] == "pick" and r["variant"] == v]
        ct = [r for r in ok if r["kind"] == "control" and r["variant"] == v]
        info: dict = {"label": cfg["variants"][v]["label"], "trades": len(pk), "control_trades": len(ct), "needed": need,
                      "split": {k: {"trades": len(x), "avg": float(np.mean([r["ret"] for r in x])) if x else None}
                                for k, x in (("sized", [r for r in pk if r.get("bucket") != "unsized"]), ("unsized", [r for r in pk if r.get("bucket") == "unsized"]))}}  # fmt: skip
        if len(pk) < need or len(ct) < need:
            info |= {"verdict": "not_yet", "text": f"{len(pk)} of {need} trades (control {len(ct)} of {need})"}
            out["variants"][v] = info
            continue
        a = np.array([r["ret"] for r in pk], float)
        matched = [(r["ret"], open_ret[(r["day"], r["symbol"])]) for r in pk if (r["day"], r["symbol"]) in open_ret]
        vs_ctl = _boot_diff(a, np.array([r["ret"] for r in ct], float), reps, conf, False)
        vs_base = _boot_diff(np.array([m[0] for m in matched], float), np.array([m[1] for m in matched], float), reps, conf, True) if len(matched) >= 2 else None
        beats_ctl, beats_base = vs_ctl["lo"] > 0, bool(vs_base and vs_base["lo"] > 0)
        verdict = "beats_both" if beats_ctl and beats_base else "beats_control" if beats_ctl else "beats_baseline" if beats_base else "no_better"
        info |= {"verdict": verdict, "avg": float(a.mean()), "median": float(np.median(a)), "vs_control": vs_ctl, "vs_baseline": vs_base,
                 "baseline_avg": float(np.mean([m[1] for m in matched])) if matched else None, "control_avg": float(np.mean([r["ret"] for r in ct])),
                 "text": {"beats_both": "beats the control and the baseline after costs", "beats_control": "beats the control, not the baseline",
                          "beats_baseline": "beats the baseline, not the control", "no_better": "not shown to beat either"}[verdict]}  # fmt: skip
        out["variants"][v] = info
        if verdict == "beats_both" and (best is None or info["avg"] > out["variants"][best]["avg"]):
            best = v
    ready = [v for v, i in out["variants"].items() if i["verdict"] != "not_yet"]
    if best:
        out["proposal"] = (f"Variant {best} ({cfg['variants'][best]['label']}) beats the random control and buying the open after costs over "
                           f"{out['variants'][best]['trades']} trades. Your decision; lane {LANE} stays experimental until you change it.")  # fmt: skip
    elif ready:
        out["proposal"] = f"No variant beats both the control and the baseline after costs yet. Lane {LANE} stays experimental."
    else:
        out["proposal"] = f"Not yet: the review runs at {need} trades per variant. Lane {LANE} stays experimental."
    return out


def record(conn, days: int | None = None, cfg: dict | None = None) -> dict:
    """The Paper test record: per variant, for the picks and for the control: trades, share hitting +2% / +5%, share stopped, average and median
    after costs, worst day, profit in rupees; and the same picks bought at the open and sold at 15:15."""
    cfg = cfg or load_config()
    trades = _all_trades(conn, days)
    groups: dict = {"pick": {}, "control": {}, "pick_sized": {}, "pick_unsized": {}}   # sized / unsized: the picks split by the catalyst's bucket
    for kind, g in groups.items():
        for v in ALL:
            g[v] = _stats([r for r in trades if r["variant"] == v and (r["kind"] == kind or r["kind"] == "pick" and (r.get("bucket") == "unsized") == (kind == "pick_unsized") and kind.startswith("pick_"))])
    lists = [{"day": d.isoformat(), "label": lb, "source": src, "frozen_at": fa.isoformat(timespec="seconds"), "scored": sc is not None}
             for d, lb, src, fa, sc in conn.execute("SELECT day, label, source, frozen_at, scored_at FROM catalyst_intraday_lists WHERE market = %s ORDER BY day DESC LIMIT 30", (MARKET,))]  # fmt: skip
    recent = []
    for ls in lists[:15]:
        d = dt.date.fromisoformat(ls["day"])
        rows = [r for r in trades if r["day"] == d]
        row = {"day": ls["day"], "stocks": [r[0] for r in conn.execute("SELECT symbol FROM catalyst_intraday_picks WHERE market = %s AND day = %s AND kind = 'pick' ORDER BY rank", (MARKET, d))]}
        for v in ALL:
            for kind in ("pick", "control"):
                x = [r["ret"] for r in rows if r["kind"] == kind and r["variant"] == v and r["status"] == "traded"]
                row[f"{kind}_{v}"] = float(np.mean(x)) if x else None
        recent.append(row)
    return {"lane": LANE, "status": "experimental", "lists": lists, "groups": groups, "recent": recent, "review": review(conn, cfg, trades),
            "variants": {v: cfg["variants"][v]["label"] for v in VARIANTS} | {"OPEN": "Same picks: buy the open, sell at 15:15 (baseline)"},
            "rule": {"budget": cfg["trade"]["budget"], "tp1": cfg["trade"]["tp1"], "tp2": cfg["trade"]["tp2"], "exit_time": cfg["trade"]["exit_time"]},
            "note": "paper only; after Groww intraday costs; minute bars when stored, else 15-minute snapshots (approx)"}  # fmt: skip


def latest_list(conn, day: dt.date | None = None) -> dict | None:
    """The newest (or the given day's) frozen list with its stocks and, once scored, each stock's simulated trades (what the Paper test page shows)."""
    row = conn.execute("SELECT day, label, source, frozen_at, skipped, scored_at FROM catalyst_intraday_lists WHERE market = %s "
                       + ("AND day = %s " if day else "") + "ORDER BY day DESC LIMIT 1", (MARKET, day) if day else (MARKET,)).fetchone()  # fmt: skip
    if row is None:
        return None
    d = row[0]
    cur = conn.execute("SELECT symbol, kind, rank, type, bucket, amount, amount_unit, headline, liquidity, evaluator_verdict, evaluator_mark "
                       "FROM catalyst_intraday_picks WHERE market = %s AND day = %s ORDER BY (kind = 'control'), rank", (MARKET, d))  # fmt: skip
    cols = [c.name for c in cur.description]
    stocks = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
    trades = day_rows(conn, d)
    for s in stocks:
        s["trades"] = {t["variant"]: {k: t[k] for k in ("status", "no_trade_reason", "exit_reason", "ret", "net", "approx")} for t in trades if t["symbol"] == s["symbol"]}
    return {"day": d.isoformat(), "label": row[1], "source": row[2], "frozen_at": row[3].isoformat(timespec="seconds"), "skipped": row[4],
            "scored": row[5] is not None, "stocks": stocks}  # fmt: skip


def record_text(r: dict) -> str:
    L = [f"Catalyst-intraday paper test ({LANE}, experimental): {len(r['lists'])} listed session(s)."]
    for kind, name in (("pick", "Picks"), ("control", "Random control")):
        for v in ALL:
            s = r["groups"][kind][v]
            if not s["trades"]:
                continue
            L.append(f"  {name} {v}: {s['trades']} trades, +2% hit {pct(s.get('hit2'), 0)}, +5% hit {pct(s.get('hit5'), 0)}, stopped {pct(s.get('stopped'), 0)}, "
                     f"avg {pct(s['avg'])}, median {pct(s['median'])}, worst day {pct(s['worst_day'])}, profit {money(s['profit'])}")  # fmt: skip
    L.append(r["review"]["proposal"])
    return "\n".join(L)
