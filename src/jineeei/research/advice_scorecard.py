"""Advice scorecard: for every exit advice ever given, what the price did afterwards, so each rule can be judged by what following it
would have done against not following it.

Point in time: an advice is read as stored (the evening it was made, its rule, fraction and quantity) and is never changed; only
prices after that evening are looked at. For each advice the reference price is the open of the next session (where the advice is
filled), and the return after N sessions is that session's N-th close (the next session counts as 1) against the reference open.

  sell advice   followed = the advised share is sold at that open: it earns nothing more and pays the sell cost (half the market's
                round-trip cost);  not followed = the stock's return R over the same N sessions.
  hold advice   followed = it is kept: R;  not followed = it is sold at that open: the sell cost.
  gain          followed minus not followed, on the advised share (positive = following the advice paid).

The numbers are per advice, equally weighted, on the advised share of the position; they say nothing about position size. An advice
whose N sessions have not passed yet is "pending" for that horizon and left out of its average (never filled in). Prices are adjusted
for splits and bonuses, so a corporate action is not a gain or a loss."""

from __future__ import annotations

import datetime as dt
import tomllib
from collections import OrderedDict

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import movers, trades

CONFIG_PATH = CONFIG_DIR / "advice_scorecard.toml"
RULE_ORDER = ["t1", "t1_trail", "exhaustion", "trail", "stop", "red", "weak_quarters", "results", "results_supported", "dead_money", "max_hold",
              "thesis_red", "thesis_incident", "thesis_quarters", "thesis_profit", "thesis_review", "tax_hold"]  # fmt: skip


def load_config(path=None) -> dict:
    with open(path or CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


def _advice_rows(conn, market: str, since: dt.date | None) -> list[dict]:
    q = """SELECT a.id, a.advice_date, a.rule, a.action, a.frac, a.qty, a.headline, coalesce(t.symbol, h.symbol),
                  (SELECT x.state FROM exit_advice_actions x WHERE x.advice_id = a.id ORDER BY x.at DESC, x.id DESC LIMIT 1)
           FROM exit_advice a LEFT JOIN trades t ON t.id = a.trade_id LEFT JOIN holdings_existing h ON h.id = a.holding_id
           WHERE a.market = %s""" + (" AND a.advice_date >= %s" if since else "") + " ORDER BY a.advice_date, a.id"
    rows = conn.execute(q, (market, since) if since else (market,)).fetchall()
    cols = ("id", "date", "rule", "action", "frac", "qty", "headline", "symbol", "state")
    return [dict(zip(cols, r, strict=True)) for r in rows]


def after_advice(bars: pd.DataFrame, advice_date: dt.date, horizons: list[int], leg: float) -> dict | None:
    """The reference open (next session) and, per horizon, the stock's return R from that open to the N-th close, as
    {"open": o, "date": d, "ret": {N: R or None}}; None when there is no session after the advice date yet."""
    if bars is None or bars.empty:
        return None
    pos = int(bars.index.searchsorted(pd.Timestamp(advice_date), side="right"))  # first session after the advice evening
    if pos >= len(bars):
        return None
    o = float(bars["open"].iloc[pos])
    if not np.isfinite(o) or o <= 0:
        return None
    out = {}
    for n in horizons:
        j = pos + n - 1
        out[n] = float(bars["close"].iloc[j] / o - 1) if j < len(bars) else None
    return {"open": o, "date": bars.index[pos].date().isoformat(), "ret": out}


def score_one(a: dict, after: dict | None, horizons: list[int], leg: float) -> dict:
    """One advice with its numbers per horizon: stay (the stock's return), followed, not followed, gain."""
    out = dict(a) | {"next_open": None, "open_date": None, "h": {}}
    if after is None:
        out["h"] = {n: None for n in horizons}
        return out
    out["next_open"], out["open_date"] = after["open"], after["date"]
    sell = a["action"] == "sell"
    for n in horizons:
        r = after["ret"].get(n)
        if r is None:
            out["h"][n] = None
            continue
        followed, not_followed = (-leg, r) if sell else (r, -leg)
        out["h"][n] = {"stay": r, "followed": followed, "not_followed": not_followed, "gain": followed - not_followed}
    return out


def _agg(items: list[dict], n: int) -> dict:
    got = [x["h"][n] for x in items if x["h"].get(n)]
    out = {"n": len(got), "pending": len(items) - len(got)}
    if got:
        g = np.array([x["gain"] for x in got])
        out |= {"followed": float(np.mean([x["followed"] for x in got])), "not_followed": float(np.mean([x["not_followed"] for x in got])),
                "gain": float(g.mean()), "helped": float((g > 0).mean()), "stay": float(np.mean([x["stay"] for x in got]))}  # fmt: skip
    return out


def scorecard(conn, market: str, *, asof: dt.date | None = None, cfg: dict | None = None) -> dict:
    """Every advice of the market (from `since_days` back, config), scored; per rule and in total."""
    cfg = cfg or load_config()
    horizons = [int(h) for h in cfg["horizons"]]
    leg = movers.COSTS.get(market, 0.002) / 2
    asof = asof or dt.date.today()
    since = asof - dt.timedelta(days=int(cfg["since_days"])) if cfg.get("since_days") else None
    adv = [a for a in _advice_rows(conn, market, since) if a["date"] <= asof]
    cache: dict[str, pd.DataFrame] = {}
    items = []
    for a in adv:
        sym = a["symbol"]
        if sym not in cache:
            cache[sym] = trades.load_bars(conn, market, sym, asof, n=int(cfg["bars"]), adjust=True)
        items.append(score_one({**a, "frac": float(a["frac"]), "qty": float(a["qty"])}, after_advice(cache[sym], a["date"], horizons, leg), horizons, leg))
    by: OrderedDict[str, list[dict]] = OrderedDict()
    for r in sorted({x["rule"] for x in items}, key=lambda r: (RULE_ORDER.index(r) if r in RULE_ORDER else 99, r)):
        by[r] = [x for x in items if x["rule"] == r]
    names = {}
    try:
        from . import exits

        names = exits.RULE_NAMES
    except ImportError:  # pragma: no cover
        pass
    rules = [{"rule": r, "name": names.get(r, r), "action": xs[0]["action"], "n": len(xs),
              "states": {s: sum((x["state"] or "new") == s for x in xs) for s in sorted({x["state"] or "new" for x in xs})},
              "h": {n: _agg(xs, n) for n in horizons}} for r, xs in by.items()]  # fmt: skip
    total = {n: _agg(items, n) for n in horizons}
    sells = [x for x in items if x["action"] == "sell"]
    keep = int(cfg["recent"])
    return {"market": market, "as_of": asof.isoformat(), "horizons": horizons, "advice": len(items), "sell_advice": len(sells), "rules": rules,
            "total": {"h": total}, "sells": {"h": {n: _agg(sells, n) for n in horizons}}, "follow": follow_counts([x["state"] for x in sells]),
            "recent": [_slim(x, horizons) for x in items[-keep:][::-1]], "sell_cost_leg": leg,
            "note": ("Per advice, equally weighted, on the advised share; position size is not part of it. Reference = the next session's open; "
                     "the return after N sessions is that session's N-th close (the next session counts as 1). Advice is never changed."),
            "warn_below": int(cfg["warn_below"])}  # fmt: skip


def follow_counts(states: list[str | None]) -> dict:
    """How often sell advice was followed, with advice still open and not followed counted in the base.
    followed = done + partly; ignored; open = no action yet (new) or an action undone; superseded advice (replaced by a newer one) is left out.
    `rate` = followed / (followed + ignored + open); `rate_decided` = followed / (followed + ignored), the old figure that ignored open advice."""
    c = {"done": 0, "partly": 0, "ignored": 0, "open": 0, "superseded": 0}
    for s in states:
        s = s or "new"
        c["open" if s in ("new", "undone") else s] = c.get("open" if s in ("new", "undone") else s, 0) + 1
    followed = c["done"] + c["partly"]
    base = followed + c["ignored"] + c["open"]
    decided = followed + c["ignored"]
    return {"states": c, "followed": followed, "base": base, "rate": followed / base if base else None,
            "rate_decided": followed / decided if decided else None}  # fmt: skip


def _slim(x: dict, horizons: list[int]) -> dict:
    return {k: (x[k].isoformat() if isinstance(x[k], dt.date) else x[k]) for k in ("id", "date", "symbol", "rule", "action", "frac", "headline", "state", "next_open", "open_date")} | {
        "h": {n: x["h"].get(n) for n in horizons}}  # fmt: skip


# ----------------------------------------------------------------------------- Telegram weekly summary
def _pc(v) -> str:
    return "n/a" if v is None else f"{v * 100:+.1f}%"


def weekly_text(cards: dict[str, dict], cfg: dict | None = None) -> str | None:
    """One message for the markets that have advice: per rule the 10-session gain from following, and the total. None if no advice."""
    cfg = cfg or load_config()
    n = int(cfg["telegram_horizon"])
    L = []
    for m, c in cards.items():
        if not c or not c["advice"]:
            continue
        L.append(f"{m}: {c['advice']} advice ({c['sell_advice']} sell). After {n} sessions, following vs not following:")
        for r in c["rules"]:
            a = r["h"].get(n) or r["h"].get(str(n)) or {}
            if not a.get("n"):
                L.append(f"  {r['name']}: {r['n']} given, none matured yet")
                continue
            L.append(f"  {r['name']}: {a['n']} matured, following {_pc(a['gain'])} on average, helped {a['helped'] * 100:.0f}%")
        t = c["total"]["h"].get(n) or c["total"]["h"].get(str(n)) or {}
        if t.get("n"):
            L.append(f"  All: {t['n']} matured, following {_pc(t['gain'])} on average, helped {t['helped'] * 100:.0f}%")
        if c["advice"] < c["warn_below"]:
            L.append(f"  (only {c['advice']} advice so far: too few to judge a rule)")
    return ("Weekly advice scorecard\n" + "\n".join(L)) if L else None


def send_weekly(conn, markets: list[str], *, asof: dt.date | None = None, cfg: dict | None = None) -> dict:
    """Builds the scorecards and sends the weekly Telegram message (the weekly timer calls it once a week). Returns what was done."""
    from .. import notify

    cfg = cfg or load_config()
    cards = {m: scorecard(conn, m, asof=asof, cfg=cfg) for m in markets}
    text = weekly_text(cards, cfg)
    if text is None:
        return {"sent": False, "reason": "no advice yet", "cards": cards}
    return {"sent": bool(notify.send(text)), "text": text, "cards": cards}


# ----------------------------------------------------------------------------- stored nightly result (the page reads this, it never computes)
KIND = "advice-scorecard"


def _safe(v):
    """JSON-safe copy (dates to text, int keys to text, numpy numbers to float)."""
    if isinstance(v, dict):
        return {str(k): _safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_safe(x) for x in v]
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, (np.floating, np.integer)):
        return float(v)
    return v


def store(conn, market: str, *, asof: dt.date | None = None, cfg: dict | None = None) -> dict:
    """Computes the scorecard and keeps it as the market's stored result (one row, replaced each time)."""
    import json

    card = _safe(scorecard(conn, market, asof=asof, cfg=cfg))
    conn.execute("DELETE FROM study_runs WHERE kind = %s AND market = %s", (KIND, market))
    conn.execute(
        "INSERT INTO study_runs (kind, market, params_key, params, result, computed_at) VALUES (%s,%s,%s,%s::jsonb,%s::jsonb, now())",
        (KIND, market, "{}", json.dumps({}), json.dumps(card)),
    )
    return card


def stored(conn, market: str) -> dict | None:
    """The last stored scorecard of the market with when it was computed ("computed_at"), or None when none was stored yet."""
    r = conn.execute("SELECT result, computed_at FROM study_runs WHERE kind = %s AND market = %s ORDER BY computed_at DESC, id DESC LIMIT 1",
                     (KIND, market)).fetchone()  # fmt: skip
    if not r:
        return None
    res = r[0] if isinstance(r[0], dict) else __import__("json").loads(r[0])
    return res | {"computed_at": r[1].isoformat() if hasattr(r[1], "isoformat") else str(r[1])}
