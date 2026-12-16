"""Focus plan section 6: the `thesis` exit mode of an existing holding ("hold until profit").

No price stop. Advice appears only on:
  * Evaluator red or a news shock (the same inputs the v0 engine uses);
  * an incident note the owner wrote for the stock (each fires once);
  * results worse two quarters in a row (revenue and profit both down on the same quarter a year earlier);
  * a review date (default six months after the buy): "would you buy it today at this price?" (a question, not a sale);
  * back in profit: the close is `profit_exit_pct` over the buy price after estimated costs (0 turns it off). That is the exit
    this style is for; it is the only rule that looks at the price, and it only looks upwards.
A fall in price alone never produces advice. The numbers are in config/trades.toml [thesis]; quarters are point in time
(only results already available on the evening count).
"""

from __future__ import annotations

import calendar
import datetime as dt
import itertools

import pandas as pd

from . import costs, exits, paper, trades

MODES = ("v0", "thesis")


def load_config() -> dict:
    return trades.load_config()["thesis"]


def add_months(d: dt.date, months: int) -> dt.date:
    m = d.month - 1 + months
    y, m = d.year + m // 12, m % 12 + 1
    return dt.date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def default_review(h_or_date, cfg: dict | None = None) -> dt.date:
    """Six months (config) after the buy date, or after the day it was added when the buy date is not known."""
    cfg = cfg or load_config()
    if isinstance(h_or_date, dt.date):
        base = h_or_date
    else:
        base = h_or_date.get("buy_date") or h_or_date["added_on"]
    return add_months(base, int(cfg["review_months"]))


# ----------------------------------------------------------------------------- quarters
def quarter_rows(conn, market: str, symbol: str) -> list[tuple]:
    """(period_end, consolidated, revenue, net_profit, available_on) of every stored quarter with a profit; the date a quarter was
    public is its `available_on`, or 60 days after its end when that is not stored."""
    paper.float_numeric(conn)
    return [(pe, cons, rev, npf, av or pe + dt.timedelta(days=60)) for pe, cons, rev, npf, av in conn.execute(
        "SELECT period_end, consolidated, revenue, net_profit, available_on FROM quarterly_results WHERE market = %s AND symbol = %s "
        "AND net_profit IS NOT NULL ORDER BY period_end", (market, symbol)).fetchall()]  # fmt: skip


def weak_from_rows(rows: list[tuple], asof: dt.date, cfg: dict | None = None) -> dict:
    """The last `weak_quarters` quarters public on `asof` against the same quarter a year earlier, on the latest quarter's basis
    (consolidated or not). weak = revenue and profit both down. `known` is False when there are not enough stored quarters to say."""
    cfg = cfg or load_config()
    n, tol = int(cfg["weak_quarters"]), int(cfg["match_days"])
    out = {"n": n, "known": False, "weak": False, "quarters": []}
    rows = [r for r in rows if r[4] <= asof]
    if not rows:
        return out
    df = pd.DataFrame([r[:4] for r in rows], columns=["period_end", "consolidated", "revenue", "net_profit"])
    df["period_end"] = pd.to_datetime(df["period_end"])
    basis = df.iloc[-1]["consolidated"]
    df = df[df["consolidated"] == basis].drop_duplicates("period_end", keep="last").sort_values("period_end")
    recent = df.tail(n)
    if len(recent) < n:
        return out
    ends = list(recent["period_end"])
    if any(not 60 <= (b - a).days <= 125 for a, b in itertools.pairwise(ends)):
        return out  # a gap in the stored quarters: not "in a row"
    qs = []
    for _, r in recent.iterrows():
        ya = df.loc[(df["period_end"] - (r["period_end"] - pd.Timedelta(days=365))).abs() <= pd.Timedelta(days=tol)]
        if ya.empty:
            return out
        ya = ya.iloc[-1]
        rev, rev0, npf, np0 = (None if pd.isna(v) else float(v) for v in (r["revenue"], ya["revenue"], r["net_profit"], ya["net_profit"]))
        if rev is None or rev0 is None or npf is None or np0 is None:
            return out
        qs.append({"period_end": r["period_end"].date().isoformat(), "revenue": rev, "revenue_ya": rev0, "profit": npf, "profit_ya": np0,
                   "rev_yoy": (rev / rev0 - 1) if rev0 > 0 else None, "np_yoy": (npf - np0) / abs(np0) if np0 else None,
                   "weak": rev < rev0 and npf < np0})  # fmt: skip
    return out | {"known": True, "quarters": qs, "weak": all(q["weak"] for q in qs)}


def weak_quarters(conn, market: str, symbol: str, asof: dt.date, cfg: dict | None = None) -> dict:
    """`weak_from_rows` for a stock, read from the database (only quarters already public on `asof` count)."""
    return weak_from_rows(quarter_rows(conn, market, symbol), asof, cfg)


def _quarter_line(wq: dict, market: str) -> str:
    pct = lambda v: "n/a" if v is None else f"{v * 100:+.0f}%"
    return "; ".join(f"{q['period_end']}: sales {pct(q['rev_yoy'])}, profit {pct(q['np_yoy'])}" for q in wq["quarters"])


# ----------------------------------------------------------------------------- incidents
def add_incident(conn, market: str, holding_id: int, note: str, on: dt.date | None = None) -> dict:
    """The owner's note about a holding ("promoter arrested", "plant fire"). In thesis mode it produces advice that evening."""
    note = (note or "").strip()
    if not note:
        raise trades.Invalid("Write what happened.")
    h = conn.execute("SELECT id FROM holdings_existing WHERE id = %s AND market = %s AND active", (holding_id, market)).fetchone()
    if h is None:
        raise trades.NotFound("No such holding.")
    on = on or trades.local_date(market, paper.now_utc())
    iid = conn.execute("INSERT INTO holding_incidents (holding_id, noted_on, note) VALUES (%s,%s,%s) RETURNING id",
                       (holding_id, on, note[:500])).fetchone()[0]  # fmt: skip
    trades.audit(conn, "holdings_existing", holding_id, "incident", None, note[:500])
    conn.commit()
    return {"id": iid, "holding_id": holding_id, "noted_on": on, "note": note[:500]}


def incidents(conn, holding_id: int, open_only: bool = False) -> list[dict]:
    rows = conn.execute(
        f"SELECT id, noted_on, note, handled_on FROM holding_incidents WHERE holding_id = %s {'AND handled_on IS NULL' if open_only else ''} "
        "ORDER BY noted_on, id", (holding_id,)).fetchall()  # fmt: skip
    return [{"id": i, "noted_on": d, "note": n, "handled_on": h} for i, d, n, h in rows]


def mark_incidents_handled(conn, holding_id: int, d: dt.date) -> None:
    conn.execute("UPDATE holding_incidents SET handled_on = %s WHERE holding_id = %s AND handled_on IS NULL", (d, holding_id))


# ----------------------------------------------------------------------------- the advice
def net_gain(market: str, qty: float, avg: float, close: float, ccfg: dict | None = None, model: str | None = None) -> float:
    """Return on the money paid, after the estimated fees of the buy and of selling at `close`."""
    ccfg = ccfg or costs.load_config()
    cost = costs.cost_fn(ccfg, model or costs.model_for(market, None, ccfg))
    basis = qty * avg + cost("buy", qty, avg, False)
    return (qty * close - cost("sell", qty, close, True)) / basis - 1 if basis > 0 else 0.0


def _sell(rule: str, h: dict, close: float, why: str, D: dt.date, xcfg: dict, st: dict) -> dict:
    qty = float(h["qty"])
    return {"rule": rule, "name": exits.RULE_NAMES[rule], "action": "sell", "frac": 1.0, "qty": qty, "close": close, "reason": why,
            "headline": f"Sell 100%: {qty:g} at the next open", "soft": rule in exits.SOFT_RULES, "state": st,
            "version": xcfg["version"], "day": D.isoformat(), "partial_note": None}  # fmt: skip


def _review(rule: str, h: dict, close: float, why: str, D: dt.date, xcfg: dict, st: dict) -> dict:
    """A risk alert on a holding that has no My Book bucket: something to look at, never a sell advice."""
    qty = float(h["qty"])
    return {"rule": rule, "name": exits.RULE_NAMES[rule], "action": "hold", "frac": 0.0, "qty": 0.0, "close": close,
            "headline": "Review: " + why.split(":")[0].split(".")[0][:80], "soft": False, "state": st | {"risk_only": True},
            "reason": why + f" You hold {qty:g}; this holding is not in a My Book bucket, so no sell is advised: put it in a bucket or decide for yourself.",
            "version": xcfg["version"], "day": D.isoformat(), "partial_note": None}  # fmt: skip


def review_due(h: dict, D: dt.date, cfg: dict | None = None) -> dt.date | None:
    """The review date when it has come, else None."""
    rd = h.get("review_date") or default_review(h, cfg)
    return rd if D >= rd else None


def evaluate(conn, market: str, h: dict, close: float, D: dt.date, ctx: dict | None, xcfg: dict, *, cfg: dict | None = None,
             ccfg: dict | None = None, risk_only: bool = False) -> dict | None:  # fmt: skip
    """The advice for one holding in thesis mode on the evening `D`, or None. First rule that fires wins.
    `risk_only` (a holding in no My Book bucket): only the two risk alerts, Evaluator red and weak quarters, and as a "review", not a sale."""
    cfg = cfg or load_config()
    ctx = ctx or {}
    avg = float(h["avg_price"])
    gain = net_gain(market, float(h["qty"]), avg, close, ccfg)
    st = {"mode": "thesis", "close": close, "entry": avg, "net_gain": gain, "review_date": (h.get("review_date") or default_review(h, cfg)).isoformat()}
    money = lambda v: exits._money(v, market)

    if ctx.get("verdict") == "red" or ctx.get("news_shock"):
        what = "News shock (C1)" if ctx.get("news_shock") else "Evaluator verdict red"
        return (_review if risk_only else _sell)("thesis_red", h, close, f"{what}: {ctx.get('reason') or 'a serious warning on this stock'}. The reason you bought it may be gone: "
                     "decide whether to hold.", D, xcfg, st)  # fmt: skip
    inc = [] if risk_only else incidents(conn, h["id"], open_only=True)
    if inc:
        last = inc[-1]
        return _sell("thesis_incident", h, close, f"You noted on {last['noted_on']:%d %b}: “{last['note']}”. Does the reason you bought it still stand?", D, xcfg, st)
    wq = weak_quarters(conn, market, h["symbol"], D, cfg)
    if wq["known"] and wq["weak"]:
        st["quarters"] = wq["quarters"]
        return (_review if risk_only else _sell)("thesis_quarters", h, close, f"Results worse for {wq['n']} quarters in a row (sales and profit both down on a year earlier): "
                     f"{_quarter_line(wq, market)}. The reason you bought it may be gone.", D, xcfg, st)  # fmt: skip
    if risk_only:
        return None
    pct = float(cfg["profit_exit_pct"])
    if pct > 0 and gain >= pct / 100:
        return _sell("thesis_profit", h, close, f"Back in profit: {money(close)} is {gain * 100:+.1f}% over your {money(avg)} after estimated costs "
                     f"(your target is {pct:g}%).", D, xcfg, st)  # fmt: skip
    rd = review_due(h, D, cfg)
    if rd is not None:
        nxt = add_months(rd, int(cfg["review_months"]))
        return {"rule": "thesis_review", "name": exits.RULE_NAMES["thesis_review"], "action": "hold", "frac": 0.0, "qty": 0.0, "close": close,
                "headline": "Review: would you buy it today at this price?",
                "reason": f"Review date {rd:%d %b %Y}. You hold {float(h['qty']):g} at {money(avg)}; the close is {money(close)} ({(close / avg - 1) * 100:+.1f}%). "
                          f"If you would not buy it today, sell; if you would, keep it. The next review is {nxt:%d %b %Y} unless you change it.",
                "soft": False, "state": st | {"next_review": nxt.isoformat()}, "version": xcfg["version"], "day": D.isoformat(),
                "partial_note": None, "review_next": nxt.isoformat()}  # fmt: skip
    return None


def after_stored(conn, market: str, h: dict, adv: dict, D: dt.date) -> None:
    """Housekeeping once an advice was stored: an incident fires once; a review moves to the next date."""
    if adv["rule"] == "thesis_incident":
        mark_incidents_handled(conn, h["id"], D)
    elif adv["rule"] == "thesis_review" and adv.get("review_next"):
        old = h.get("review_date")
        conn.execute("UPDATE holdings_existing SET review_date = %s WHERE id = %s", (adv["review_next"], h["id"]))
        trades.audit(conn, "holdings_existing", h["id"], "review_date", old, adv["review_next"], "review advice given")


def _low_break_row(conn, market: str, symbol: str, D: dt.date) -> str | None:
    """One information line when the owner approved the low-break plan (config/low_break_plan.toml) and the stock closed below its
    252-session low recently. Never advice, and never fails the card."""
    try:
        from . import low_break

        plan = low_break.load_plan(market)
        if not plan:
            return None
        r = low_break.holding_line(conn, market, symbol, D, plan)
        return r["text"] if r else None
    except Exception:  # noqa: BLE001  (an information line must never break the card)
        return None


def checklist(conn, market: str, h: dict, close: float, D: dt.date, ev: dict | None, cfg: dict | None = None) -> list[dict]:
    """The thesis rows for the holding popup: status ok / near / hit and one line of evidence."""
    cfg = cfg or load_config()
    avg = float(h["avg_price"])
    gain = net_gain(market, float(h["qty"]), avg, close)
    out: list[dict] = []

    def add(rid, name, status, evidence):
        out.append({"id": rid, "name": name, "status": status, "evidence": evidence, "level": None})

    xc = exits.load_config(market=market)
    v = exits.risk_verdict(ev, xc)
    add("red", "Evaluator red / news shock", "hit" if v == "red" else "ok", f"Evaluator mark {round(ev['mark'])} ({v}; risk checks only)" if ev else "not evaluated yet")
    info = exits.split_checks((ev or {}).get("checks"), xc)["entry_info"]
    if info:
        from .trade_advice import entry_info_line

        add("entry_quality", "Entry-quality checks (information)", "info", entry_info_line(info))
    inc = incidents(conn, h["id"], open_only=True)
    add("incident", "Incident you noted", "hit" if inc else "ok", f"“{inc[-1]['note']}”" if inc else "none open")
    wq = weak_quarters(conn, market, h["symbol"], D, cfg)
    if not wq["known"]:
        add("quarters", f"{wq['n']} weak quarters in a row", "na", "not enough stored quarters (needs each quarter and the one a year before)")
    else:
        add("quarters", f"{wq['n']} weak quarters in a row", "hit" if wq["weak"] else "near" if wq["quarters"][-1]["weak"] else "ok", _quarter_line(wq, market))
    rd = h.get("review_date") or default_review(h, cfg)
    days = (rd - D).days
    add("review", "Review date", "hit" if days <= 0 else "near" if days <= 14 else "ok",
        f"{rd:%d %b %Y}" + (" (today or past)" if days <= 0 else f" ({days} days)") + ": would you buy it today at this price?")  # fmt: skip
    lb = _low_break_row(conn, market, h["symbol"], D)
    if lb:
        add("lowbreak", "Broke its 52-week low", "info", lb)
    pct = float(cfg["profit_exit_pct"])
    if pct > 0:
        add("profit", "Back in profit", "hit" if gain >= pct / 100 else "near" if gain >= pct / 200 else "ok",
            f"{gain * 100:+.1f}% after estimated costs; the suggestion comes at +{pct:g}%")  # fmt: skip
    return out
