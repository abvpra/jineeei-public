"""The owner's predictions log.

He records a forecast (a stock, one or more legs such as "touches <= 631 by 22 Oct", an optional
trade plan). The server stamps it, and every night it is scored against the real daily bars.
Each leg is also compared with its **base rate**: how often a random forecast of that size, in a
window that long, would have hit in that stock's own last two years. A hit only means something
above that rate.

Rules: touch legs use the day's high / low (his levels are intraday); `close_*` legs use daily
closes; `direction_*` compares the close at the window end with the close before the window.
Prices are as traded (his levels are traded prices); the base rate uses split-adjusted bars.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..calendars import expected_sessions
from . import data
from .movers import COSTS

TZ = {"IN": "Asia/Kolkata", "US": "America/New_York"}
KINDS = (
    "touch_below",
    "touch_above",
    "close_below",
    "close_above",
    "direction_up",
    "direction_down",
)
PRICE_KINDS = KINDS[:4]
MAX_LEGS = 8
LOOK_AROUND = 10  # sessions either side of a missed window searched for a late / early touch
BASE_HISTORY_DAYS = 760  # about two years of sessions for base rates
MIN_BASE_STARTS = 60
MIN_SCORED = 20  # legs before a record is more than a hint


def now_utc() -> dt.datetime:
    """The clock (patched in tests)."""
    return dt.datetime.now(dt.UTC)


def market_today(market: str, now: dt.datetime | None = None) -> dt.date:
    return (now or now_utc()).astimezone(ZoneInfo(TZ[market])).date()


class Invalid(ValueError):
    """Bad input; the message says what to fix."""


class Locked(ValueError):
    """The change isn't allowed any more."""


# ----------------------------------------------------------------------------- bars


def _bars(conn, market: str, symbol: str, since: dt.date) -> pd.DataFrame:
    """Daily bars as traded (open/high/low/close) plus a split adjustment ratio, oldest first."""
    px = data.prices(
        market, since, dt.date.today() + dt.timedelta(days=7), symbols=[symbol], conn=conn
    )
    if px.empty:
        return px
    px = px.sort_values("trade_date").reset_index(drop=True)
    px["trade_date"] = pd.to_datetime(px["trade_date"]).dt.date
    px["adj"] = (px["adj_close"] / px["close"]).where(px["close"] > 0)
    return px


def _last_close(px: pd.DataFrame, on_or_before: dt.date) -> float | None:
    sub = px.loc[px["trade_date"] <= on_or_before, "close"].dropna()
    return float(sub.iloc[-1]) if len(sub) else None


# ----------------------------------------------------------------------------- base rates


def base_rate(px: pd.DataFrame, kind: str, move: float, sessions: int) -> float | None:
    """How often, over this stock's own history, a window of `sessions` sessions right after a
    random day's close saw the forecast come true. `move` is the distance from that close as a
    fraction (touch/close kinds: level / reference - 1; direction kinds: the required move, > 0).
    None if the history is too short."""
    if px.empty or sessions < 1:
        return None
    f = px["adj"].ffill().bfill().to_numpy(float)
    c = px["close"].to_numpy(float) * f
    hi, lo = px["high"].to_numpy(float) * f, px["low"].to_numpy(float) * f
    n = len(px)
    starts = range(max(0, n - BASE_HISTORY_DAYS), n - sessions)
    hits = []
    for i in starts:
        if not np.isfinite(c[i]) or c[i] <= 0:
            continue
        a, b = i + 1, i + 1 + sessions
        if kind == "touch_above":
            ok = np.nanmax(hi[a:b]) >= c[i] * (1 + move)
        elif kind == "touch_below":
            ok = np.nanmin(lo[a:b]) <= c[i] * (1 + move)
        elif kind == "close_above":
            ok = np.nanmax(c[a:b]) >= c[i] * (1 + move)
        elif kind == "close_below":
            ok = np.nanmin(c[a:b]) <= c[i] * (1 + move)
        elif kind == "direction_up":
            ok = c[b - 1] >= c[i] * (1 + move)
        else:
            ok = c[b - 1] <= c[i] * (1 - move)
        hits.append(bool(ok))
    return float(np.mean(hits)) if len(hits) >= MIN_BASE_STARTS else None


def _window_sessions(market: str, start: dt.date, end: dt.date) -> int:
    return max(1, len(expected_sessions(None, market, start, end)))


# ----------------------------------------------------------------------------- creating


def _clean_leg(i: int, leg: dict) -> dict:
    kind = leg.get("kind")
    if kind not in KINDS:
        raise Invalid(f"Leg {i}: choose what should happen (one of {', '.join(KINDS)}).")
    try:
        ws, we = (
            dt.date.fromisoformat(str(leg["window_start"])),
            dt.date.fromisoformat(str(leg["window_end"])),
        )
    except (KeyError, ValueError) as e:
        raise Invalid(f"Leg {i}: give the window as two dates (start and end).") from e
    if we < ws:
        raise Invalid(f"Leg {i}: the window ends before it starts.")
    out = {
        "leg_no": i,
        "kind": kind,
        "window_start": ws,
        "window_end": we,
        "level": None,
        "pct": None,
    }
    if kind in PRICE_KINDS:
        lv = leg.get("level")
        if lv is None or not float(lv) > 0:
            raise Invalid(f"Leg {i}: give the price level (more than 0).")
        out["level"] = float(lv)
    else:
        p = leg.get("pct")
        if p is None or not 0 < float(p) <= 1:
            raise Invalid(f"Leg {i}: give the move as a fraction, e.g. 0.05 for 5% (more than 0).")
        out["pct"] = float(p)
    return out


def create(
    conn, market: str, symbol: str, legs: list[dict], thesis: str = "", tags: list[str] | None = None,
    plan: dict | None = None, stated_at: dt.datetime | None = None, now: dt.datetime | None = None,
) -> dict:  # fmt: skip
    """Saves a forecast and returns it. Server time is the record; `stated_at` marks one the
    owner is back-entering ("I said this on Thursday")."""
    now = now or now_utc()
    symbol = symbol.strip().upper()
    if market not in TZ:
        raise Invalid("Market must be IN or US.")
    if not legs or len(legs) > MAX_LEGS:
        raise Invalid(f"Give between 1 and {MAX_LEGS} legs.")
    ok = conn.execute(
        "SELECT 1 FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)
    ).fetchone()
    if not ok:
        raise Invalid(
            f"No stock called {symbol} in {'India' if market == 'IN' else 'the US'}. Check the spelling."
        )
    clean = [_clean_leg(i + 1, leg) for i, leg in enumerate(legs)]
    today = market_today(market, now)
    stated = stated_at.astimezone(dt.UTC) if stated_at else None
    if stated and stated > now:
        raise Invalid("The 'made on' time is in the future.")
    anchor = market_today(market, stated) if stated else today
    for leg in clean:
        if leg["window_end"] < anchor:
            raise Invalid(f"Leg {leg['leg_no']}: the window has already ended.")
        if not stated and leg["window_start"] < today:
            raise Invalid(f"Leg {leg['leg_no']}: a forecast must start today or later. "
                          "If you made it earlier, fill in 'made on' to enter it as back-dated.")  # fmt: skip
    plan = plan or {}
    for k in ("entry", "target", "stop"):
        if plan.get(k) is not None and not float(plan[k]) > 0:
            raise Invalid(f"Trade plan: {k} must be more than 0.")
    px = _bars(conn, market, symbol, today - dt.timedelta(days=30))
    ref = _last_close(px, today) if len(px) else None
    if ref is None:
        raise Invalid(f"No prices stored for {symbol}, so it can't be scored. Check the Data page.")
    row = conn.execute(
        "INSERT INTO predictions (market, symbol, created_at, stated_at, ref_price, thesis, tags, plan_entry, "
        "plan_target, plan_stop, plan_exit_by) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
        (market, symbol, now, stated, ref, thesis.strip()[:2000], sorted({t.strip().lower() for t in (tags or []) if t.strip()}),
         plan.get("entry"), plan.get("target"), plan.get("stop"), plan.get("exit_by")),
    ).fetchone()  # fmt: skip
    pid = row[0]
    for leg in clean:
        conn.execute(
            "INSERT INTO prediction_legs (prediction_id, leg_no, kind, level, pct, window_start, window_end) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (
                pid,
                leg["leg_no"],
                leg["kind"],
                leg["level"],
                leg["pct"],
                leg["window_start"],
                leg["window_end"],
            ),
        )
    conn.commit()
    return {"id": pid, "ref_price": ref, "created_at": now}


def cancel(conn, pid: int, now: dt.datetime | None = None) -> dict:
    """Withdraws a forecast, only before its first window starts (later it stays as a miss)."""
    now = now or now_utc()
    row = conn.execute("SELECT market, status FROM predictions WHERE id = %s", (pid,)).fetchone()
    if not row:
        raise KeyError(f"No prediction #{pid}.")
    market, status = row
    if status != "open":
        raise Locked(f"Prediction #{pid} is already {status}.")
    first = conn.execute(
        "SELECT min(window_start) FROM prediction_legs WHERE prediction_id = %s", (pid,)
    ).fetchone()[0]
    if first <= market_today(market, now):
        raise Locked("Its first window has started, so it stays in the record. Let it be scored.")
    conn.execute(
        "UPDATE predictions SET status = 'cancelled', cancelled_at = %s WHERE id = %s", (now, pid)
    )
    conn.commit()
    return {"id": pid, "status": "cancelled"}


# ----------------------------------------------------------------------------- scoring one leg


def score_leg(
    px: pd.DataFrame, leg: dict, ref_close: float | None, last_bar: dt.date
) -> dict | None:
    """The outcome of one leg from the bars, or None while it is still waiting.
    A touch / close leg is decided as soon as it hits; otherwise when its window is over."""
    ws, we, kind = leg["window_start"], leg["window_end"], leg["kind"]
    win = px.loc[(px["trade_date"] >= ws) & (px["trade_date"] <= we)]
    over = last_bar >= we
    start_close = _last_close(px, ws - dt.timedelta(days=1)) or ref_close
    if kind.startswith("direction"):
        if not over or win.empty or start_close is None:
            return None
        end_close = float(win["close"].iloc[-1])
        move = end_close / start_close - 1
        want = leg["pct"]
        hit = move >= want if kind == "direction_up" else move <= -want
        best = end_close
        miss = None if hit else (want - move if kind == "direction_up" else want + move)
        return {"hit": bool(hit), "hit_date": win["trade_date"].iloc[-1] if hit else None, "best_price": best,
                "miss_by_pct": None if miss is None else float(miss), "days_off": None}  # fmt: skip
    lv = leg["level"]
    col, op = {"touch_below": ("low", "le"), "touch_above": ("high", "ge"),
               "close_below": ("close", "le"), "close_above": ("close", "ge")}[kind]  # fmt: skip
    cond = (lambda s: s <= lv) if op == "le" else (lambda s: s >= lv)
    hits = win.loc[cond(win[col])]
    if len(hits):
        d = hits["trade_date"].iloc[0]
        best = float(win[col].min() if op == "le" else win[col].max())
        return {
            "hit": True,
            "hit_date": d,
            "best_price": best,
            "miss_by_pct": None,
            "days_off": None,
        }
    if not over:
        return None
    best = float(win[col].min() if op == "le" else win[col].max()) if len(win) else None
    miss = None
    if best is not None:
        miss = (best / lv - 1) if op == "le" else (1 - best / lv)
    # did it happen just outside the window? (early negative, late positive, in sessions)
    off = None
    dates = list(px["trade_date"])
    first_idx = next((i for i, d in enumerate(dates) if d >= ws), len(dates))
    last_idx = max((i for i, d in enumerate(dates) if d <= we), default=-1)
    best_k = None
    for k in range(1, LOOK_AROUND + 1):
        for idx, sign in ((last_idx + k, k), (first_idx - k, -k)):
            if 0 <= idx < len(px) and bool(cond(pd.Series([px[col].iloc[idx]])).iloc[0]):
                best_k = sign if best_k is None or abs(sign) < abs(best_k) else best_k
        if best_k is not None:
            break
    off = best_k
    return {"hit": False, "hit_date": None, "best_price": best,
            "miss_by_pct": None if miss is None else float(miss), "days_off": off}  # fmt: skip


# ----------------------------------------------------------------------------- the trade plan


def score_plan(px: pd.DataFrame, pred: dict, market: str, last_bar: dt.date) -> dict | None:
    """Replays the plan like My trades: buy at the typed price (when a session's range reaches it)
    or at the next open; exit at the target (high reaches it), on a close at or below the stop, or
    at the close of `exit_by`. Net of the market's round-trip cost. None if the plan has no exits."""
    entry, target, stop, exit_by = (
        pred.get(k) for k in ("plan_entry", "plan_target", "plan_stop", "plan_exit_by")
    )
    if target is None and stop is None and exit_by is None:
        return None
    anchor = pred["stated_at"] or pred["created_at"]
    day = anchor.astimezone(ZoneInfo(TZ[market])).date()
    after = px.loc[px["trade_date"] >= day] if entry is not None else px.loc[px["trade_date"] > day]
    if after.empty:
        return {"status": "waiting", "note": "no session yet"}
    buy = None
    rows = after.reset_index(drop=True)
    for _, r in rows.iterrows():
        if exit_by is not None and r["trade_date"] > exit_by:
            break
        if buy is None:
            if entry is None:
                buy = float(r["open"])
            elif r["low"] <= entry <= r["high"]:
                buy = float(entry)
            else:
                continue
            # on the entry day only the close-based exits can apply (the order of the day's moves is unknown)
            if stop is not None and r["close"] <= stop:
                return _closed(buy, float(r["close"]), r["trade_date"], "stop", market)
            if exit_by is not None and r["trade_date"] >= exit_by:
                return _closed(buy, float(r["close"]), r["trade_date"], "time", market)
            continue
        if stop is not None and r["close"] <= stop:
            return _closed(buy, float(r["close"]), r["trade_date"], "stop", market)
        if target is not None and r["high"] >= target:
            return _closed(buy, float(target), r["trade_date"], "target", market)
        if exit_by is not None and r["trade_date"] >= exit_by:
            return _closed(buy, float(r["close"]), r["trade_date"], "time", market)
    if buy is None:
        done = exit_by is not None and last_bar >= exit_by
        return {
            "status": "not_filled" if done else "waiting",
            "note": "price never reached the entry" if done else "waiting for the entry",
        }
    last = float(rows["close"].iloc[-1])
    return {"status": "open", "entry": buy, "mark": last, "pnl_pct": last / buy - 1 - COSTS[market]}


def _closed(buy: float, sell: float, day: dt.date, why: str, market: str) -> dict:
    return {"status": "closed", "entry": buy, "exit": sell, "exit_date": day.isoformat(), "exit_reason": why,
            "pnl_pct": sell / buy - 1 - COSTS[market]}  # fmt: skip


# ----------------------------------------------------------------------------- nightly scoring


def load(conn, status: str = "open", pid: int | None = None) -> list[dict]:
    q = ("SELECT id, market, symbol, created_at, stated_at, ref_price, thesis, tags, status, cancelled_at, plan_entry, "
         "plan_target, plan_stop, plan_exit_by, plan_result FROM predictions")  # fmt: skip
    cols = ["id", "market", "symbol", "created_at", "stated_at", "ref_price", "thesis", "tags", "status", "cancelled_at",
            "plan_entry", "plan_target", "plan_stop", "plan_exit_by", "plan_result"]  # fmt: skip
    if pid is not None:
        rows = conn.execute(q + " WHERE id = %s", (pid,)).fetchall()
    elif status == "all":
        rows = conn.execute(q + " ORDER BY id DESC").fetchall()
    else:
        rows = conn.execute(q + " WHERE status = %s ORDER BY id", (status,)).fetchall()
    out = [dict(zip(cols, r, strict=True)) for r in rows]
    for p in out:
        for k in ("ref_price", "plan_entry", "plan_target", "plan_stop"):
            p[k] = None if p[k] is None else float(p[k])
        legs = conn.execute(
            "SELECT leg_no, kind, level, pct, window_start, window_end, hit, hit_date, best_price, miss_by_pct, days_off, base_rate "
            "FROM prediction_legs WHERE prediction_id = %s ORDER BY leg_no", (p["id"],)).fetchall()  # fmt: skip
        keys = ["leg_no", "kind", "level", "pct", "window_start", "window_end", "hit", "hit_date", "best_price",
                "miss_by_pct", "days_off", "base_rate"]  # fmt: skip
        p["legs"] = [dict(zip(keys, lg, strict=True)) for lg in legs]
        for lg in p["legs"]:
            for k in ("level", "pct", "best_price", "miss_by_pct", "base_rate"):
                lg[k] = None if lg[k] is None else float(lg[k])
    return out


def score_all(conn, now: dt.datetime | None = None) -> dict:
    """Scores every open prediction against the stored bars. Safe to run any time, any number of
    times: a leg already decided keeps its result."""
    now = now or now_utc()
    n_legs = n_done = 0
    for p in load(conn, "open"):
        market = p["market"]
        earliest = min(
            [lg["window_start"] for lg in p["legs"]] + [(p["stated_at"] or p["created_at"]).date()]
        )
        px = _bars(conn, market, p["symbol"], earliest - dt.timedelta(days=BASE_HISTORY_DAYS + 40))
        if px.empty:
            continue
        last_bar = px["trade_date"].iloc[-1]
        for lg in p["legs"]:
            ws, we = lg["window_start"], lg["window_end"]
            ref = _last_close(px, ws - dt.timedelta(days=1)) or p["ref_price"]
            if lg["base_rate"] is None and ref:
                move = (lg["level"] / ref - 1) if lg["level"] else lg["pct"]
                hist = (
                    px.loc[px["trade_date"] < ws] if ws <= last_bar else px
                )  # nothing from the window itself
                lg_base = base_rate(hist, lg["kind"], move, _window_sessions(market, ws, we))
                if lg_base is not None:
                    conn.execute("UPDATE prediction_legs SET base_rate = %s WHERE prediction_id = %s AND leg_no = %s",
                                 (round(lg_base, 4), p["id"], lg["leg_no"]))  # fmt: skip
            if lg["hit"] is not None:
                continue
            n_legs += 1
            res = score_leg(px, lg, p["ref_price"], last_bar)
            if res is None:
                continue
            conn.execute(
                "UPDATE prediction_legs SET hit = %s, hit_date = %s, best_price = %s, miss_by_pct = %s, days_off = %s, "
                "scored_at = %s WHERE prediction_id = %s AND leg_no = %s",
                (res["hit"], res["hit_date"], res["best_price"], res["miss_by_pct"], res["days_off"], now, p["id"], lg["leg_no"]),
            )  # fmt: skip
            n_done += 1
        plan = score_plan(px, p, market, last_bar)
        if plan is not None:
            conn.execute(
                "UPDATE predictions SET plan_result = %s WHERE id = %s", (json.dumps(plan), p["id"])
            )
        legs_now = conn.execute("SELECT count(*) FILTER (WHERE hit IS NULL) FROM prediction_legs WHERE prediction_id = %s",
                                (p["id"],)).fetchone()[0]  # fmt: skip
        plan_open = plan is not None and plan.get("status") in ("open", "waiting")
        if legs_now == 0 and not plan_open:
            conn.execute("UPDATE predictions SET status = 'scored' WHERE id = %s", (p["id"],))
    conn.commit()
    return {"legs_waiting": n_legs, "legs_scored": n_done}


# ----------------------------------------------------------------------------- the record


def _binom_band(ps: list[float]) -> tuple[float, float]:
    """95% range for the hit rate you'd get by luck given each leg's base rate."""
    n = len(ps)
    mu = sum(ps) / n
    sd = math.sqrt(sum(p * (1 - p) for p in ps)) / n
    return max(0.0, mu - 1.96 * sd), min(1.0, mu + 1.96 * sd)


def _group(legs: list[dict]) -> dict:
    scored = [lg for lg in legs if lg["hit"] is not None]
    based = [lg for lg in scored if lg["base_rate"] is not None]
    out = {"legs": len(scored), "hits": sum(1 for lg in scored if lg["hit"]),
           "hit_rate": (sum(1 for lg in scored if lg["hit"]) / len(scored)) if scored else None,
           "luck_rate": None, "luck_band": None, "verdict": "no scored legs yet"}  # fmt: skip
    if based:
        ps = [float(lg["base_rate"]) for lg in based]
        hr = sum(1 for lg in based if lg["hit"]) / len(based)
        lo, hi = _binom_band(ps)
        out.update(luck_rate=sum(ps) / len(ps), luck_band=[lo, hi], hit_rate_based=hr)
        if len(scored) < MIN_SCORED:
            out["verdict"] = f"only {len(scored)} scored legs: a hint, not a verdict"
        else:
            out["verdict"] = (
                "above luck" if hr > hi else "below luck" if hr < lo else "inside the luck band"
            )
    return out


def record(preds: list[dict]) -> dict:
    """Hit rate against the base rate, overall and by tag, market, horizon and move size."""
    legs = []
    for p in preds:
        for lg in p["legs"]:
            sessions = max(1, (lg["window_end"] - lg["window_start"]).days)
            move = abs(lg["pct"]) if lg["pct"] else None
            legs.append({**lg, "market": p["market"], "tags": p["tags"], "status": p["status"], "days": sessions,
                         "size": move})  # fmt: skip
    legs = [lg for lg in legs if lg["status"] != "cancelled"]
    out = {
        "overall": _group(legs),
        "min_scored": MIN_SCORED,
        "by_tag": {},
        "by_market": {},
        "by_horizon": {},
    }
    for t in sorted({t for p in preds for t in p["tags"]}):
        out["by_tag"][t] = _group([lg for lg in legs if t in lg["tags"]])
    for m in ("IN", "US"):
        g = [lg for lg in legs if lg["market"] == m]
        if g:
            out["by_market"][m] = _group(g)
    for name, lo, hi in (("within a week", 0, 7), ("1–3 weeks", 8, 21), ("longer", 22, 10_000)):
        g = [lg for lg in legs if lo <= lg["days"] <= hi]
        if g:
            out["by_horizon"][name] = _group(g)
    return out
