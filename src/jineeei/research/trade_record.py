"""Shadows and the Trades record.

Shadows are paper lists saved *before* a buy day's open (source `trades_shadow`, so they also show in the Paper test):
the buy day's frozen top list and the top list of each extra ranking source the account follows. Which of the top
stocks you bought or skipped is read afterwards from the choice you recorded, so nothing is decided with hindsight.
Their outcomes are replayed with the v0 exit engine and the account's cost model (advice done at the next open).

The record compares: system trades you bought, the skipped top picks, your own stocks, each ranking source, the plan
(the engine's advice executed exactly, on your real entries) and the index; real against plan; how often you followed
the advice and what ignoring it did; costs as a share of gross profit; by Evaluator verdict and by ranking source."""

from __future__ import annotations

import datetime as dt
import logging
import statistics

import numpy as np
import pandas as pd

from . import costs, entry_plan, exits, movers, paper, stage, thesis_exit, trade_advice, trades
from . import events as events_mod

log = logging.getLogger(__name__)
SOURCE = "trades_shadow"
PREFIX = "tsh-"
MAIN = "top"  # list kind of the buy day's own top list
WILD = "wildcard"  # the New listings wildcard row: its own shadow, never part of the top list's record
PHOLD = "phold"  # the buy day's top list again, exited by the p_hold policy (same picks, same entries): compared with the live policy
_MEMO: dict = {}


def shadow_key(buy_session: dt.date, kind: str) -> str:
    return f"{PREFIX}{buy_session:%Y%m%d}-{kind}"


def parse_key(key: str) -> tuple[dt.date, str] | None:
    if not key.startswith(PREFIX):
        return None
    d, _, kind = key[len(PREFIX) :].partition("-")
    try:
        return dt.datetime.strptime(d, "%Y%m%d").date(), kind
    except ValueError:
        return None


def _label(kind: str, bd: dict) -> str:
    what = (f"top {len([c for c in bd['research_top'] if not c.get('wildcard')])} · {bd['source']}" if kind == MAIN
            else "New listings wildcard" if kind == WILD else "p_hold exits on the top list" if kind == PHOLD else f"{kind} top list")  # fmt: skip
    return f"Trades shadow: {what} (buy day {bd['buy_session']:%d %b})"


# ----------------------------------------------------------------------------- shadows
def _save(conn, market: str, signal_date: dt.date, key: str, label: str, kind: str, symbols: list[str],
          now: dt.datetime | None, *, params: dict | None = None, exit_policy: str = "fixed") -> dict:  # fmt: skip
    """Saves (or, before the lock, replaces) one shadow list from symbols in rank order."""
    if not symbols:
        return {"key": key, "saved": 0, "reason": "no stocks"}
    got = paper.latest_picks(
        conn, market, signal_date, chosen={kind if kind != MAIN else "recommended": symbols}
    )
    if not got["picks"]:
        return {"key": key, "saved": 0, "reason": "none in the liquid universe"}
    have = {r[0] for r in conn.execute(
        "SELECT symbol FROM paper_picks WHERE market = %s AND signal_date = %s AND list_key = %s AND kind = 'algo'",
        (market, signal_date, key))}  # fmt: skip
    if have == {p["symbol"] for p in got["picks"]}:
        return {"key": key, "saved": 0, "reason": "unchanged"}
    try:
        if have:
            paper.delete_list(conn, market, signal_date, key, now=now)
        r = paper.save_list(
            conn,
            market,
            signal_date,
            key,
            label,
            SOURCE,
            dict(params or paper.PARAMS),
            got["picks"],
            got["eligible"],
            now=now,
            entry="plan",  # the approved entry plan when there is one (else the open): the shadow is bought like the buy day
            exit_policy=exit_policy,
        )
    except paper.Locked:
        conn.rollback()
        return {"key": key, "saved": 0, "reason": "locked"}
    return {"key": key, "saved": r.get("added", 0)}


def _save_wildcard(conn, market: str, signal_date: dt.date, key: str, label: str, cands: list[dict],
                   now: dt.datetime | None) -> dict:  # fmt: skip
    """The wildcard is tracked on paper whether it is bought or not. It is usually outside the liquid universe, so the list is
    built from the candidate itself and its random control comes from the liquid stocks."""
    if not cands:
        return {"key": key, "saved": 0, "reason": "no wildcard"}
    have = {r[0] for r in conn.execute(
        "SELECT symbol FROM paper_picks WHERE market = %s AND signal_date = %s AND list_key = %s AND kind = 'algo'",
        (market, signal_date, key))}  # fmt: skip
    if have == {c["symbol"] for c in cands}:
        return {"key": key, "saved": 0, "reason": "unchanged"}
    items = [{"symbol": c["symbol"], "rules": [WILD], "ranks": {WILD: i + 1}, "close": c["close"],
              "reasons": {"lane": {"new_listing": c.get("lane_rule")}}} for i, c in enumerate(cands)]  # fmt: skip
    eligible = paper.latest_picks(conn, market, signal_date, chosen={})["eligible"]
    try:
        if have:
            paper.delete_list(conn, market, signal_date, key, now=now)
        r = paper.save_list(conn, market, signal_date, key, label, SOURCE, dict(paper.PARAMS), items, eligible, now=now, entry="plan")
    except paper.Locked:
        conn.rollback()
        return {"key": key, "saved": 0, "reason": "locked"}
    return {"key": key, "saved": r.get("added", 0)}


def hold_shadow(market: str) -> dict | None:
    """The p_hold shadow's list parameters (gain as target, no stop, the maximum hold in sessions), or None when the market has no p_hold
    shadow: it is switched off in exits.toml, or the market already runs p_hold (the top list's own exits are then the p_hold ones)."""
    x = exits.load_config(market=market, policy=False)
    h = x["p_hold"]
    if not h.get("shadow", False) or x["policy"] == "p_hold":
        return None
    return {"target": float(h["gain"]), "stop": 0.0, "horizon": int(h["months"]) * int(h.get("sessions_per_month", exits.SESSIONS_PER_MONTH))}


def ensure_shadows(conn, market: str, *, now: dt.datetime | None = None) -> dict:
    """For each upcoming, unlocked buy day: the frozen top list and each extra source's top list as shadow lists."""
    paper.float_numeric(conn)
    out: dict = {"lists": [], "errors": []}
    acct = trades.get_account(conn, market)
    if acct is None:
        return out
    now = now or paper.now_utc()
    today = trades.local_date(market, now)
    cfg = trades.load_config()
    for (bid,) in conn.execute(
        "SELECT id FROM buy_days WHERE account_id = %s AND buy_session >= %s ORDER BY buy_session", (acct["id"], today)).fetchall():  # fmt: skip
        bd = trades.buy_day_view(conn, market, bid, now=now)
        if bd["locked"]:
            continue
        # the shadows follow the research list (before the lane and stage filters): excluded picks are still tracked on paper
        syms = [c["symbol"] for c in bd["research_top"] if not c.get("wildcard")]
        try:
            out["lists"].append(
                _save(
                    conn,
                    market,
                    bd["signal_date"],
                    shadow_key(bd["buy_session"], MAIN),
                    _label(MAIN, bd),
                    MAIN,
                    syms,
                    now,
                )
            )
        except Exception as e:
            log.exception("shadow %s failed", bd["buy_session"])
            conn.rollback()
            out["errors"].append(f"{bd['buy_session']} top: {type(e).__name__}: {e}"[:200])
        hold = hold_shadow(market)
        if hold:
            try:
                out["lists"].append(_save(conn, market, bd["signal_date"], shadow_key(bd["buy_session"], PHOLD), _label(PHOLD, bd), PHOLD, syms, now,
                                          params=hold, exit_policy="p_hold"))  # fmt: skip
            except Exception as e:
                log.exception("p_hold shadow %s failed", bd["buy_session"])
                conn.rollback()
                out["errors"].append(f"{bd['buy_session']} p_hold: {type(e).__name__}: {e}"[:200])
        try:
            out["lists"].append(_save_wildcard(conn, market, bd["signal_date"], shadow_key(bd["buy_session"], WILD), _label(WILD, bd),
                                               [c for c in bd["research_top"] if c.get("wildcard")], now))  # fmt: skip
        except Exception as e:
            log.exception("wildcard shadow %s failed", bd["buy_session"])
            conn.rollback()
            out["errors"].append(f"{bd['buy_session']} wildcard: {type(e).__name__}: {e}"[:200])
        lock = bd["locked_at"]
        for src in acct["settings"].get("shadows") or cfg["buy_day"]["shadows"]:
            if src == bd["source"]:
                continue
            try:
                _, cands, _ = trades.candidates_for(
                    conn, acct, market, src, bd["buy_session"], bd["signal_date"], lock
                )
                top = [c["symbol"] for c in cands if c.get("in_research_top", c["in_top"])]
                out["lists"].append(
                    _save(
                        conn,
                        market,
                        bd["signal_date"],
                        shadow_key(bd["buy_session"], src),
                        _label(src, bd),
                        src,
                        top,
                        now,
                    )
                )
            except trades.TradesError as e:  # no signal that day: nothing to follow, not a failure
                conn.rollback()
                out["lists"].append(
                    {"key": shadow_key(bd["buy_session"], src), "saved": 0, "reason": str(e)[:120]}
                )
            except Exception as e:
                log.exception("shadow %s %s failed", bd["buy_session"], src)
                conn.rollback()
                out["errors"].append(f"{bd['buy_session']} {src}: {type(e).__name__}: {e}"[:200])
    return out


def update(conn, market: str, *, now: dt.datetime | None = None) -> dict:
    """The nightly step: shadow lists for the upcoming buy days."""
    _MEMO.clear()
    res = ensure_shadows(conn, market, now=now)
    if res["errors"]:
        raise RuntimeError("; ".join(res["errors"]))
    return res


# ----------------------------------------------------------------------------- replays
def _results_for(
    conn, market: str, symbol: str, start: dt.date, end: dt.date
) -> list[pd.Timestamp]:
    """The symbol's results dates over the whole replay window (not just around today)."""
    ev = events_mod.load_events(
        conn, market, start - dt.timedelta(days=3), end + dt.timedelta(days=21)
    )
    if len(ev):
        ev = ev.loc[ev["symbol"] == symbol]
    rd = movers.results_dates(ev)
    return [pd.Timestamp(r["filing_date"]) for _, r in rd.iterrows() if r["symbol"] == symbol]


def _ctx_fn(conn, market: str, symbol: str, ind: pd.DataFrame, all_results: list[pd.Timestamp], xcfg: dict | None = None):
    """What the engine knew each evening: the stored Evaluator verdict of that day (if any), results dates, next sessions, and (for a
    policy with the weak-quarters guard) whether the last two public quarters were both worse than a year earlier."""
    qrows = thesis_exit.quarter_rows(conn, market, symbol) if xcfg and xcfg["rules"].get("weak_quarters_exit") else None

    def fn(ts):
        d = ts.date()
        ev = trades.eval_for(conn, market, symbol, d)
        later = [x.date() for x in ind.index[ind.index > ts][:2]]
        if len(later) < 2:
            later = trades.sessions(
                conn, market, d + dt.timedelta(days=1), d + dt.timedelta(days=14)
            )[:2]
        return trade_advice.build_ctx(ev, [r for r in all_results if r.date() > d], later,
                                      None if qrows is None else thesis_exit.weak_from_rows(qrows, d))

    return fn


class _Fees:
    """Wraps a cost function and remembers each fee in call order (the replay's fills are in the same order)."""

    def __init__(self, fn):
        self.fn, self.log = fn, []

    def __call__(self, side, qty, price, new_sell_day=True):
        f = float(self.fn(side, qty, price, new_sell_day))
        self.log.append(f)
        return f


def _path(res: dict, fees: list[float], ind: pd.DataFrame) -> pd.Series:
    """Profit of the replayed trade at each close from its entry, after costs (flat after it closed)."""
    idx = ind.index
    closes = ind["close"].to_numpy()
    entry_i = res["entry_i"]
    cost0 = res["qty"] * res["entry"] + fees[0]
    out = {}
    held = res["qty"]
    sold = 0.0
    k = 1
    fills = res["fills"][1:]
    for i in range(entry_i, len(idx)):
        while k - 1 < len(fills) and fills[k - 1]["i"] <= i:
            f = fills[k - 1]
            sold += f["qty"] * f["price"] - fees[k]
            held = round(held - f["qty"], 6)
            k += 1
        out[idx[i]] = sold + held * float(closes[i]) - cost0
    return pd.Series(out, dtype=float)


def _held(ind: pd.DataFrame, res: dict) -> dict:
    """Days in the trade, sessions the close sat under the buy price, and the money in it (cost of what was bought)."""
    closes = ind["close"].to_numpy()
    span = closes[res["entry_i"] : res["exit_i"]] if res["closed"] else closes[res["entry_i"] :]  # a sell at an open: that day's close was not held
    return {"days": max(len(span), 1), "under": int((span < res["entry"]).sum()), "cost": float(res["qty"] * res["entry"])}


def _replay(conn, market: str, symbol: str, signal_date: dt.date, capital: float, cost_fn, *, entry_price: float | None = None,
            qty: float | None = None, upto: dt.date | None = None, limit: float | None = None, limit_close: float | None = None,
            expires: dt.date | None = None, policy: str | None = None) -> dict | None:  # fmt: skip
    """`limit` (+ `limit_close`, the raw signal close, and `expires`): the approved entry plan. The trade starts on the first
    valid session that touches the limit, at the limit (or the open if it gapped below); never touched = None (not a trade)."""
    xcfg = exits.load_config(market=market, as_policy=policy)
    bars = trades.load_bars(
        conn, market, symbol, upto or paper.last_session(conn, market), n=400, adjust=True
    )
    if len(bars) < 30:
        return None
    ind = exits.indicators(bars, xcfg)
    si = int(ind.index.searchsorted(pd.Timestamp(signal_date), side="right")) - 1
    if si < 0 or ind.index[si].date() != signal_date and entry_price is None:
        return None
    if limit is not None and expires is not None:
        k = ind.index.searchsorted(pd.Timestamp(expires), side="right")  # rows up to and including the last valid day
        w = ind.iloc[si + 1 : k]
        lim = float(limit) * (float(ind["close"].iloc[si]) / float(limit_close) if limit_close else 1.0)  # bars are split-adjusted
        got = entry_plan.fill(w["open"].to_numpy(dtype=float), w["low"].to_numpy(dtype=float), lim)
        if got is None:
            return None
        si, entry_price = si + got[0], got[1]  # signal on the eve of the fill session, bought at the fill
    fees = _Fees(cost_fn)
    cap = capital if qty is None else qty * (entry_price or 1.0) * (1 + 1e-9)
    res = exits.replay(ind, si, xcfg, market=market, capital=cap,
                       ctx_fn=_ctx_fn(conn, market, symbol, ind, _results_for(conn, market, symbol, signal_date, ind.index[-1].date()), xcfg),
                       cost_fn=fees, entry_price=entry_price)  # fmt: skip
    if res is None:
        return None
    return res | {
        "held": _held(ind, res),
        "path": _path(res, fees.log, ind),
        "fees_list": fees.log,
        "symbol": symbol,
        "dates": ind.index,
    }


def _cost_fn(acct: dict):
    ccfg = costs.load_config()
    return costs.cost_fn(ccfg, costs.model_for(acct["market"], acct["settings"], ccfg))


def _shadow_runs(conn, market: str, acct: dict) -> list[dict]:
    """Every shadow pick replayed: {kind, symbol, buy_session, signal_date, chosen (True/False/None), res}."""
    last = paper.last_session(conn, market)
    rows = conn.execute(
        "SELECT p.list_key, p.signal_date, p.symbol, p.entry_limit, p.entry_expires, p.signal_close FROM paper_picks p JOIN paper_batches b ON b.market = p.market AND b.signal_date = p.signal_date "
        "AND b.list_key = p.list_key WHERE p.market = %s AND b.source = %s AND p.kind = 'algo' ORDER BY p.signal_date, p.list_key, p.symbol", (market, SOURCE)).fetchall()  # fmt: skip
    chosen: dict[dt.date, set[str] | None] = {}
    on_list: dict[tuple[dt.date, str], bool] = {}  # (buy day, stock) -> was it on the buy list (not only the research list)
    for bs, ch, cands in conn.execute(
        "SELECT buy_session, chosen, candidates FROM buy_days WHERE account_id = %s", (acct["id"],)
    ).fetchall():
        chosen[bs] = set(ch[-1]["symbols"]) if ch else None
        for c in cands:
            on_list[(bs, c["symbol"])] = bool(c.get("in_top"))
    cf = _cost_fn(acct)
    out = []
    for key, sd, sym, lim, exp, sclose in rows:
        pk = parse_key(key)
        if pk is None:
            continue
        bs, kind = pk
        res = _replay(conn, market, sym, sd, float(acct["slot_size"]), cf, upto=last, policy="p_hold" if kind == PHOLD else None,
                      limit=None if lim is None else float(lim), limit_close=None if sclose is None else float(sclose), expires=exp)  # fmt: skip
        if res is None:
            continue
        ch = chosen.get(bs)
        left_out = kind in (MAIN, WILD) and not on_list.get((bs, sym), True)  # kept off the buy list by a lane or stage rule
        out.append({"kind": kind, "symbol": sym, "buy_session": bs, "signal_date": sd, "res": res, "left_out": left_out,
                    "chosen": None if kind not in (MAIN, WILD) or ch is None or left_out else sym in ch})  # fmt: skip
    return out


def _held_real(conn, market: str, tv: dict, last: dt.date, closed: bool, cost: float) -> dict | None:
    """Days in a real trade (sessions from the first buy to the last sell, or to the last close when open) and the sessions the close sat
    under the average buy price."""
    bars = trades.load_bars(conn, market, tv["symbol"], last, n=400)
    if bars.empty:
        return None
    d0 = pd.Timestamp(tv["opened_on"])
    d1 = pd.Timestamp(tv["closed_on"]) if closed and tv.get("closed_on") else None
    span = bars.loc[(bars.index >= d0) & (bars.index < d1) if d1 is not None else bars.index >= d0, "close"].to_numpy()
    return {"days": max(len(span), 1), "under": int((span < float(tv["entry_avg"])).sum()), "cost": float(cost)}


def _real_trades(conn, market: str, acct: dict) -> list[dict]:
    """Every real trade with its fills summarised, and its plan replay (the advice done exactly at the next open)."""
    last = paper.last_session(conn, market)
    cf = _cost_fn(acct)
    out = []
    for t in conn.execute(
        "SELECT id FROM trades WHERE account_id = %s AND moved_to_holding_id IS NULL ORDER BY opened_on, id", (acct["id"],)
    ).fetchall():
        tv = trades.trade_view(conn, market, t[0])
        fills = [f for f in tv["fills"] if f["side"] in ("buy", "sell")]  # an "Update" (adjust fill) is not a trade: the record never sees it
        buys = [f for f in fills if f["side"] == "buy"]
        sells = [f for f in fills if f["side"] == "sell"]
        if not buys:
            continue
        if tv.get("adjusted"):  # judge the real buys and sells only; a position whose real fills don't add up (sold shares that were only added by an update) is left out
            real_open = sum(f["qty"] for f in buys) - sum(f["qty"] for f in sells)
            if real_open < -1e-9:
                continue
            tv = tv | {"fills": fills, "qty_open": real_open, "entry_avg": sum(f["qty"] * f["price"] for f in buys) / sum(f["qty"] for f in buys),
                       "status": "closed" if real_open <= 1e-9 else tv["status"]}  # fmt: skip
        cost = sum(f["qty"] * f["price"] + f["fees"] for f in buys)
        proceeds = sum(f["qty"] * f["price"] - f["fees"] for f in sells)
        qty_b = sum(f["qty"] for f in buys)
        closed = tv["status"] == "closed"
        mark = None
        if not closed:
            lc = trades.last_close(conn, market, tv["symbol"], last)
            mark = lc[1] * tv["qty_open"] if lc else None
        pnl = proceeds + (mark or 0.0) - cost
        plan = _replay(conn, market, tv["symbol"], trades.previous_session(conn, market, tv["opened_on"]), 0.0, cf,
                       entry_price=float(tv["entry_avg"]), qty=qty_b, upto=last)  # fmt: skip
        held = _held_real(conn, market, tv, last, closed, cost)
        out.append({"t": tv, "closed": closed, "ret": pnl / cost if cost else None, "pnl": pnl, "cost": cost, "plan": plan, "held": held,
                    "fees": sum(f["fees"] for f in fills), "gross": pnl + sum(f["fees"] for f in fills)})  # fmt: skip
    return out


def _runs(conn, market: str) -> dict:
    acct = trades.get_account(conn, market)
    key = (
        market, paper.last_session(conn, market), exits.load_config(market=market)["version"], exits.load_config(market=market)["policy"],
        conn.execute("SELECT count(*) FROM paper_picks WHERE market = %s AND list_key LIKE %s", (market, PREFIX + "%")).fetchone()[0],
        tuple(conn.execute(
            "SELECT count(*), coalesce(sum(f.qty * f.price), 0)::float, coalesce(max(f.id), 0) FROM fills f "
            "JOIN trades t ON t.id = f.trade_id WHERE t.account_id = %s AND f.deleted_at IS NULL", (acct["id"],)).fetchone()),
        conn.execute("SELECT coalesce(sum(jsonb_array_length(chosen)), 0) FROM buy_days WHERE account_id = %s", (acct["id"],)).fetchone()[0],
    )  # fmt: skip
    if key not in _MEMO:
        _MEMO.clear()
        _MEMO[key] = {
            "shadow": _shadow_runs(conn, market, acct),
            "real": _real_trades(conn, market, acct),
        }
    return _MEMO[key]


# ----------------------------------------------------------------------------- numbers
def hold_numbers(held: list[dict | None], pnls: list[float]) -> dict:
    """Time in the trade and money tied up. `held`: per trade {days, under, cost}. days: average sessions held; under: average sessions the
    close sat under the buy price and the share of all sessions held; tied: money x months in the trades (cost x sessions / 21);
    monthly: the profit per month of the money tied up (profit over `tied`)."""
    h = [(x, p) for x, p in zip(held, pnls, strict=False) if x]
    if not h:
        return {"days": None, "under_avg": None, "under_worst": None, "under_share": None, "tied": None, "monthly": None}
    days = np.array([x["days"] for x, _ in h], float)
    under = np.array([x["under"] for x, _ in h], float)
    tied = float(sum(x["cost"] * x["days"] for x, _ in h) / exits.SESSIONS_PER_MONTH)
    return {"days": float(days.mean()), "under_avg": float(under.mean()), "under_worst": int(under.max()), "under_share": float(under.sum() / days.sum()),
            "tied": tied, "monthly": float(sum(p for _, p in h) / tied) if tied else None}  # fmt: skip


def _row(
    label: str, rets: list[float], pnls: list[float], open_n: int = 0, note: str | None = None, held: list[dict | None] | None = None
) -> dict:
    n = len(rets)
    return {"label": label, "note": note, "n": n, "open": open_n, "avg": float(np.mean(rets)) if n else None,
            "median": float(statistics.median(rets)) if n else None, "hit": float(np.mean([r > 0 for r in rets])) if n else None,
            "pnl": float(sum(pnls)) if n else None} | hold_numbers(held or [], pnls)  # fmt: skip


def _hist(rets: list[float]) -> dict:
    edges = [-1e9, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.20, 1e9]
    names = [
        "under −10%",
        "−10 to −5%",
        "−5 to −2%",
        "−2 to 0%",
        "0 to 2%",
        "2 to 5%",
        "5 to 10%",
        "10 to 20%",
        "over 20%",
    ]
    counts = [0] * len(names)
    for r in rets:
        for i in range(len(names)):
            if edges[i] <= r < edges[i + 1]:
                counts[i] += 1
                break
    return {"labels": names, "counts": counts}


def _index_return(conn, market: str, d0: dt.date, d1: dt.date) -> float | None:
    s = trades.index_curve(conn, market, d0 - dt.timedelta(days=7), d1)
    if len(s) < 2:
        return None
    a = s[s.index <= pd.Timestamp(d0)]
    b = s[s.index <= pd.Timestamp(d1)]
    if not len(a) or not len(b) or float(a.iloc[-1]) == 0:
        return None
    return float(b.iloc[-1] / a.iloc[-1] - 1)


def _follow(conn, market: str) -> dict:
    """How often the sell advice was followed, and what ignoring it did (the advised quantity sold at the next open
    against what those shares were eventually sold for, or the last close while still held)."""
    acct = trades.need_account(conn, market)
    adv = [
        a
        for a in trade_advice._advice_for(
            conn, "a.market = %s AND a.action = 'sell' AND a.trade_id IS NOT NULL", (market,)
        )
    ]
    from . import advice_scorecard

    fc = advice_scorecard.follow_counts([a["state"] for a in adv])  # advice still open and not followed counts in the base
    st = fc["states"]
    gains = []
    last = paper.last_session(conn, market)
    for a in adv:
        if a["state"] != "ignored":
            continue
        tv = trades.trade_view(conn, market, a["trade_id"])
        if tv["account_id"] != acct["id"]:
            continue
        bars = trades.load_bars(conn, market, tv["symbol"], last, n=400, adjust=False)
        after = bars[bars.index > pd.Timestamp(a["advice_date"])]
        if after.empty:
            continue
        sell_px = float(after["open"].iloc[0])
        later = [
            f
            for f in tv["fills"]
            if f["side"] == "sell" and trades.local_date(market, f["filled_at"]) > a["advice_date"]
        ]
        if later:
            eventual = sum(f["qty"] * f["price"] for f in later) / sum(f["qty"] for f in later)
        elif tv["status"] == "open":
            eventual = float(bars["close"].iloc[-1])
        else:
            continue
        gains.append((eventual / sell_px - 1) * float(a["frac"] or 1.0))
    return {"states": st, "rate": fc["rate"], "rate_decided": fc["rate_decided"],
            "ignored": {"n": len(gains), "avg": float(np.mean(gains)) if gains else None,
                        "helped": int(sum(g > 0 for g in gains))}}  # fmt: skip


def _tax(conn, market: str, acct: dict, real: list[dict], today: dt.date) -> dict | None:
    """Realised gains this financial year, split short- and long-term (India). An estimate, not advice."""
    if market != "IN":
        return None
    xt = exits.load_config(market=market)["tax"]
    fy0 = dt.date(today.year if today.month >= 4 else today.year - 1, 4, 1)
    st = lt = 0.0
    for r in real:
        t = r["t"]
        buys = [f for f in t["fills"] if f["side"] == "buy"]
        if not buys:
            continue
        first = trades.local_date(market, buys[0]["filled_at"])
        qb = sum(f["qty"] for f in buys)
        fee_in = sum(f["fees"] for f in buys)
        basis = float(t["entry_avg"])
        for f in t["fills"]:
            if f["side"] != "sell":
                continue
            d = trades.local_date(market, f["filled_at"])
            if d < fy0:
                continue
            g = (f["price"] - basis) * f["qty"] - f["fees"] - fee_in * f["qty"] / qb
            if (d - first).days < xt["long_term_days"]:
                st += g
            else:
                lt += g
    est = max(0.0, st) * xt["short_rate"] + max(0.0, lt - xt["long_exemption"]) * xt["long_rate"]
    return {
        "fy_start": fy0.isoformat(),
        "st_gain": st,
        "lt_gain": lt,
        "est_tax": est,
        "short_rate": xt["short_rate"],
        "long_rate": xt["long_rate"],
    }


# ----------------------------------------------------------------------------- the record
def record(conn, market: str) -> dict | None:
    paper.float_numeric(conn)
    acct = trades.get_account(conn, market)
    if acct is None:
        return None
    cfg = trades.load_config()
    runs = _runs(conn, market)
    real, shadow = runs["real"], runs["shadow"]
    live_policy = exits.load_config(market=market)["policy"]
    slot = float(acct["slot_size"])
    closed_sys = [
        r for r in real if r["closed"] and r["t"]["origin"] == "system" and r["ret"] is not None
    ]
    closed_mine = [
        r for r in real if r["closed"] and r["t"]["origin"] == "mine" and r["ret"] is not None
    ]
    open_sys = sum(1 for r in real if not r["closed"] and r["t"]["origin"] == "system")
    open_mine = sum(1 for r in real if not r["closed"] and r["t"]["origin"] == "mine")
    rows = [_row("System picks you bought", [r["ret"] for r in closed_sys], [r["pnl"] for r in closed_sys], open_sys,
                 "real fills, after fees", [r["held"] for r in closed_sys])]  # fmt: skip
    # skipped: top-list picks you did not choose on days you recorded a choice
    sk = [x for x in shadow if x["kind"] == MAIN and x["chosen"] is False and x["res"]["closed"]]
    sk_open = sum(
        1 for x in shadow if x["kind"] == MAIN and x["chosen"] is False and not x["res"]["closed"]
    )
    rows.append(_row("Skipped top picks (shadow)", [x["res"]["ret"] for x in sk], [x["res"]["ret"] * slot for x in sk], sk_open,
                     f"paper, {live_policy} exits, model costs", [x["res"]["held"] for x in sk]))  # fmt: skip
    # kept off the buy list by the lane / Late rules (focus plan): did they cost us winners?
    lo = [x for x in shadow if x["kind"] == MAIN and x["left_out"] and x["res"]["closed"]]
    if lo or any(x["left_out"] for x in shadow):
        rows.append(_row("Left out by lane / Late rules (shadow)", [x["res"]["ret"] for x in lo], [x["res"]["ret"] * slot for x in lo],
                         sum(1 for x in shadow if x["kind"] == MAIN and x["left_out"] and not x["res"]["closed"]),
                         f"paper, {live_policy} exits, model costs; research, not bought", [x["res"]["held"] for x in lo]))  # fmt: skip
    rows.append(
        _row(
            "Your own stocks",
            [r["ret"] for r in closed_mine],
            [r["pnl"] for r in closed_mine],
            open_mine,
            "real fills",
            [r["held"] for r in closed_mine],
        )
    )
    for kind in sorted({x["kind"] for x in shadow if x["kind"] != MAIN}):
        xs = [x for x in shadow if x["kind"] == kind and x["res"]["closed"]]
        name = "New listings wildcard" if kind == WILD else "p_hold exits on the same top picks" if kind == PHOLD else movers.RULES.get(kind, {}).get("label", kind)
        rows.append(_row(f"Shadow: {name}", [x["res"]["ret"] for x in xs], [x["res"]["ret"] * slot for x in xs],
                         sum(1 for x in shadow if x["kind"] == kind and not x["res"]["closed"]),
                         "paper, p_hold exits, model costs" if kind == PHOLD else f"paper, {live_policy} exits, model costs", [x["res"]["held"] for x in xs]))  # fmt: skip
    plans = [r for r in closed_sys if r["plan"] is not None]
    rows.append(_row("Plan on your system entries", [r["plan"]["ret"] for r in plans], [r["plan"]["ret"] * r["cost"] for r in plans], 0,
                     "the advice done exactly at the next open", [r["plan"]["held"] for r in plans]))  # fmt: skip
    idx = []
    for r in closed_sys:
        x = _index_return(conn, market, r["t"]["opened_on"], r["t"]["closed_on"])
        if x is not None:
            idx.append(x)
    rows.append(
        _row(
            f"{cfg['index'][market]} over the same days",
            idx,
            [x * slot for x in idx],
            0,
            "index, no costs",
        )
    )
    gap = [r["ret"] - r["plan"]["ret"] for r in closed_sys if r["plan"] is not None]
    gross = sum(r["gross"] for r in closed_sys)
    fees = sum(r["fees"] for r in closed_sys)

    def by(keyfn) -> list[dict]:
        groups: dict[str, list[dict]] = {}
        for r in closed_sys:
            k = keyfn(r)
            if k:
                groups.setdefault(k, []).append(r)
        return [
            _row(k, [r["ret"] for r in v], [r["pnl"] for r in v]) for k, v in sorted(groups.items())
        ]

    verdicts, sources, stages, stages_by_day = {}, {}, {}, {}
    for bid, src, cands, bsess in conn.execute(
        "SELECT id, source, candidates, buy_session FROM buy_days WHERE account_id = %s", (acct["id"],)
    ).fetchall():
        sources[bid] = src
        for c in cands:
            verdicts[(bid, c["symbol"])] = (c.get("evaluator") or {}).get("verdict")
            # the stage at pick time, frozen with the list (lists from before the chip existed have none)
            stages[(bid, c["symbol"])] = stages_by_day[(bsess, c["symbol"])] = (c.get("timing") or {}).get("stage")
    by_verdict = by(
        lambda r: (v := verdicts.get((r["t"]["buy_day_id"], r["t"]["symbol"]))) and f"Evaluator {v}"
    )
    by_source = by(lambda r: (s := sources.get(r["t"]["buy_day_id"])) and f"Source: {s}")
    by_stage = by(lambda r: (s := stages.get((r["t"]["buy_day_id"], r["t"]["symbol"]))) and stage.LABELS.get(s))
    by_stage.sort(key=lambda g: list(stage.LABELS.values()).index(g["label"]))
    shadow_stage: dict[str, list[float]] = {}
    for x in shadow:  # every top-list pick, bought or not, by its stage when the list was frozen
        s = x["kind"] == MAIN and x["res"]["closed"] and stages_by_day.get((x["buy_session"], x["symbol"]))
        if s:
            shadow_stage.setdefault(stage.LABELS[s], []).append(x["res"]["ret"])
    by_stage_shadow = [_row(k, shadow_stage[k], [r * slot for r in shadow_stage[k]], note="paper, v0 exits, model costs")
                       for k in stage.LABELS.values() if k in shadow_stage]  # fmt: skip
    warn_n = cfg["verdict"]["warn_trades"]
    small = [
        g["label"]
        for g in rows
        if g["n"] < warn_n and not g["label"].startswith(("Plan ", cfg["index"][market]))
    ]
    warnings = (
        [
            f"Fewer than {warn_n} closed trades in: {', '.join(small)}. Treat every comparison as anecdote, not proof."
        ]
        if small
        else []
    )
    return {
        "market": market, "closed_system": len(closed_sys), "rows": rows, "by_verdict": by_verdict, "by_source": by_source,
        "by_stage": by_stage, "by_stage_shadow": by_stage_shadow,
        "histogram": _hist([r["ret"] for r in [*closed_sys, *closed_mine]]), "real_vs_plan": float(np.mean(gap)) if gap else None,
        "real_vs_plan_n": len(gap), "follow": _follow(conn, market), "costs_pct_gross": (fees / gross) if gross and gross > 0 else None,
        "tax": _tax(conn, market, acct, real, trades.local_date(market, paper.now_utc())), "warnings": warnings,
        "exit_version": exits.load_config(market=market)["version"], "exit_policy": live_policy, "exit_compare": exit_compare(shadow, market),
        "tied_now": _tied_now(real), "entry": _entry_counts(conn, market),
        "sizing": _sizing(real, float(acct["slot_size"])),
    }  # fmt: skip


def _side(xs: list[dict]) -> dict:
    """One policy's side of the exit comparison over the same picks: every pick counts (an open one is marked at the last close), so a
    policy that sits on losers cannot hide them. `monthly` = profit per month of the money tied up."""
    if not xs:
        return {"n": 0}
    res = [x["res"] for x in xs]
    closed = [r for r in res if r["closed"]]
    opens = [r for r in res if not r["closed"]]
    cost = [r["held"]["cost"] for r in res]
    pnl = [r["ret"] * c for r, c in zip(res, cost, strict=True)]
    hn = hold_numbers([r["held"] for r in res], pnl)
    under_now = [r for r in opens if r["last_close"] < r["entry"]]
    return {"n": len(res), "closed": len(closed), "open": len(opens), "avg_all": float(np.mean([r["ret"] for r in res])),
            "avg_closed": float(np.mean([r["ret"] for r in closed])) if closed else None,
            "win_closed": float(np.mean([r["ret"] > 0 for r in closed])) if closed else None,
            "worst5": float(np.percentile([r["ret"] for r in res], 5)), "pnl": float(sum(pnl)),
            "open_under_n": len(under_now), "open_tied": float(sum(r["held"]["cost"] for r in opens)),
            "open_under_tied": float(sum(r["held"]["cost"] for r in under_now)), "open_pnl": float(sum(r["ret"] * r["held"]["cost"] for r in opens))} | hn  # fmt: skip


def exit_compare(shadow: list[dict], market: str) -> dict | None:
    """The live exit policy against p_hold on the same picks and entries (the top list and its p_hold shadow, per buy day and stock): average
    trade, win rate, profit per month of the money tied up, time under water, money tied up, how many are still open and under water.
    Judged on closed p_hold trades; every pick counts, an open one at the last close. None when there is no p_hold shadow."""
    ph = {(x["buy_session"], x["symbol"]): x for x in shadow if x["kind"] == PHOLD}
    if not ph:
        return None
    base = {(x["buy_session"], x["symbol"]): x for x in shadow if x["kind"] == MAIN}
    keys = sorted(k for k in ph if k in base)
    live = exits.load_config(market=market)["policy"]
    a, b = [base[k] for k in keys], [ph[k] for k in keys]
    sa, sb = _side(a), _side(b)
    closed_hold = sb.get("closed", 0)
    every = review_every(market)
    return {"market": market, "live_policy": live, "other": "p_hold", "pairs": len(keys), "closed_hold": closed_hold, "review_every": every,
            "progress": closed_hold % every if closed_hold else 0, "live": sa, "hold": sb,
            "edge_monthly": (sb["monthly"] - sa["monthly"]) if sa.get("monthly") is not None and sb.get("monthly") is not None else None,
            "edge_avg": (sb["avg_all"] - sa["avg_all"]) if sa.get("n") and sb.get("n") else None}  # fmt: skip


def review_every(market: str | None = None) -> int:
    return int(exits.load_config(market=market, policy=False).get("review", {}).get("every_closed", 30))


def _tied_now(real: list[dict]) -> dict:
    """Your open system trades: the money in them, how much of it sits under the buy price, and the oldest."""
    op = [r for r in real if not r["closed"] and r["t"]["origin"] == "system"]
    under = [r for r in op if r["ret"] is not None and r["ret"] < 0]
    return {"n": len(op), "tied": float(sum(r["cost"] for r in op)), "under_n": len(under), "under_tied": float(sum(r["cost"] for r in under)),
            "longest_days": max((r["held"]["days"] for r in op if r["held"]), default=None)}  # fmt: skip


def _sizing(real: list[dict], slot: float) -> dict:
    """Equal, small positions (focus plan section 5): how many trades were above the tolerated size (1.2 slots) or over budget,
    why, and how much of the result came from them. Older trades with no stored sizing are measured against today's slot."""
    tol = trades.sizing_tolerance()

    def ratio(r: dict) -> float:
        sz = r["t"].get("sizing")
        return float(sz["ratio"]) if sz else float(r["t"]["entry_avg"]) * float(r["t"]["qty_bought"]) / slot if slot else 0.0

    def big(r: dict) -> bool:
        sz = r["t"].get("sizing") or {}
        return ratio(r) > tol + 1e-9 or bool(sz.get("over_budget"))

    closed = [r for r in real if r["closed"] and r["ret"] is not None]
    above = [r for r in closed if big(r)]
    within = [r for r in closed if not big(r)]
    total = sum(r["pnl"] for r in closed)
    above_pnl = sum(r["pnl"] for r in above)

    def mean(xs: list[dict]) -> float | None:
        return float(np.mean([r["ret"] for r in xs])) if xs else None

    return {"slot": slot, "tolerance": tol, "closed": len(closed), "above_n": len(above), "within_n": len(within),
            "above_pnl": above_pnl, "total_pnl": total, "above_share": (above_pnl / total) if total else None,
            "above_avg": mean(above), "within_avg": mean(within),
            "reasons": [{"symbol": r["t"]["symbol"], "opened_on": str(r["t"]["opened_on"]), "ratio": ratio(r), "closed": r["closed"],
                         "over_budget": bool((r["t"].get("sizing") or {}).get("over_budget")),
                         "reason": (r["t"].get("sizing") or {}).get("reason")} for r in real if big(r)]}  # fmt: skip


def _entry_counts(conn, market: str) -> dict:
    """Shadow picks bought with the approved limit plan: how many were filled, are still waiting, or never touched their limit.
    A limit that is never touched is not a trade, so the average of the filled ones must be read with this fill rate."""
    n = {st: c for st, c in conn.execute(
        "SELECT p.status, count(*) FROM paper_picks p JOIN paper_batches b ON b.market = p.market AND b.signal_date = p.signal_date "
        "AND b.list_key = p.list_key WHERE p.market = %s AND b.source = %s AND b.exit_policy = 'fixed' AND p.kind = 'algo' AND p.entry_limit IS NOT NULL "
        "GROUP BY p.status", (market, SOURCE))}  # fmt: skip
    total = sum(n.values())
    filled = sum(c for st, c in n.items() if st in ("open", "closed"))
    nf = n.get("no_fill", 0)
    return {"plan": entry_plan.plan(market) is not None, "limit_picks": total, "filled": filled, "waiting": n.get("pending", 0),
            "not_filled": nf, "fill_rate": filled / (filled + nf) if filled + nf else None}  # fmt: skip


def shadow_curves(conn, market: str, dates: list[str]) -> dict[str, list[float | None]]:
    """The plan and the skipped / source shadows as lines for the equity curve: 100 plus the group's profit after costs
    (each pick sized as one slot) as a share of the account's starting capital. Real account: same scale."""
    acct = trades.get_account(conn, market)
    if acct is None or not dates:
        return {}
    start = float(acct["start_capital"])
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    runs = _runs(conn, market)

    def level(paths: list[pd.Series]) -> list[float | None]:
        if not paths:
            return []
        tot = pd.Series(0.0, index=idx)
        for p in paths:
            a = p.reindex(idx.union(p.index)).ffill().reindex(idx)
            tot = tot + a.fillna(0.0)
        return [float(100 * (1 + v / start)) for v in tot]

    out: dict[str, list[float | None]] = {}
    plans = [
        r["plan"]["path"]
        for r in runs["real"]
        if r["plan"] is not None and r["t"]["origin"] == "system"
    ]
    if plans:
        out["plan"] = level(plans)
    sk = [x["res"]["path"] for x in runs["shadow"] if x["kind"] == MAIN and x["chosen"] is False]
    if sk:
        out["skipped"] = level(sk)
    for kind in sorted({x["kind"] for x in runs["shadow"] if x["kind"] != MAIN}):
        ps = [x["res"]["path"] for x in runs["shadow"] if x["kind"] == kind]
        if ps:
            out[f"shadow_{kind}"] = level(ps)
    return out
