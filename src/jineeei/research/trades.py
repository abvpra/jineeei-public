"""Trades: the real-money test (accounts, cash ledger, buy days, fills, slots, equity curve).

Spec: claude/jineeei-trades-spec.md. Separate from the paper test. Rules this module keeps:

  * point in time: a buy day's candidates are frozen at the buy session's open (the clock is
    `paper.now_utc`, patched in tests); later changes are refused. The owner's choice is appended, never edited.
  * every fill is audited (`trade_audit`): creation, each edited field with old and new value, deletion.
  * cash is derived: manual ledger rows (deposit, withdrawal, dividend, fee) plus the fills, so they can't disagree.
  * returns are time-weighted: a deposit is a flow, not a profit.

Advice (the nightly exit engine), existing holdings and Telegram live in trade_advice.py / trade_messages.py.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import tomllib
from zoneinfo import ZoneInfo

import pandas as pd

from ..calendars import expected_sessions
from ..config import CONFIG_DIR
from . import (
    costs,
    entry_plan,
    evaluator,
    exits,
    lanes,
    movers,
    paper,
    pool_eval,
    resolver,
    sic,
    stage,
)


class TradesError(Exception):
    pass


class Locked(TradesError):
    pass


class Paused(TradesError):
    pass


class NoSlot(TradesError):
    pass


class Oversize(TradesError):
    """A buy above the slot tolerance, or over the budget, with no reason given."""


class Invalid(TradesError):
    pass


MOVE_FILL_MSG = "That is the move to Existing holdings; the holding keeps the position now. Change it from the holding."


class NotFound(TradesError):
    pass


def load_config() -> dict:
    with open(CONFIG_DIR / "trades.toml", "rb") as f:
        return tomllib.load(f)


def _tz(market: str) -> ZoneInfo:
    return ZoneInfo(paper.OPENS[market][0])


def local_date(market: str, ts: dt.datetime) -> dt.date:
    return ts.astimezone(_tz(market)).date()


def _j(obj) -> str:
    return json.dumps(obj, default=str)


def audit(conn, table: str, row_id: int, field: str, old, new, reason: str | None = None) -> None:
    conn.execute(
        "INSERT INTO trade_audit (table_name, row_id, field, old, new, reason) VALUES (%s,%s,%s,%s,%s,%s)",
        (
            table,
            row_id,
            field,
            None if old is None else str(old),
            None if new is None else str(new),
            reason,
        ),
    )


# ----------------------------------------------------------------------------- accounts
ACCOUNT_COLS = "id, market, broker, currency, start_capital, slots, slot_size, settings, created_at"


def default_settings(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    b = cfg["buy_day"]
    return {"ranking_source": b["ranking_source"], "shadows": list(b["shadows"]), "cost_model": None,
            "mute": False, "paused": False, "buys": b["buys"], "top_n": b["top_n"], "rank_depth": b["rank_depth"],
            "cooldown_sessions": b["cooldown_sessions"], "sector_cap": b["sector_cap"], "fx_now": None,
            "lanes_allowed": list(b.get("lanes_allowed", ["trusted"])), "exclude_stages": list(b.get("exclude_stages", ["late"]))}  # fmt: skip


def _account_row(r) -> dict:
    a = dict(zip(ACCOUNT_COLS.split(", "), r, strict=True))
    a["settings"] = default_settings() | (a["settings"] or {})
    # config/trades.toml is the one source of the slot count; the size is what the account started with, divided by it. The stored row
    # can be older than the config (a US account created with 10 slots of $30 while the header and the buy rule said 6): every reader
    # sees the config's numbers, and sync_slots() writes them back.
    cfg = load_config()["accounts"].get(a["market"])
    a["stored_slots"], a["stored_slot_size"] = a["slots"], a["slot_size"]
    if cfg and int(cfg["slots"]) > 0 and int(cfg["slots"]) != int(a["slots"]):
        a["slots"] = int(cfg["slots"])
        a["slot_size"] = float(a["start_capital"]) / a["slots"]
    return a


def sync_slots(conn, market: str) -> dict | None:
    """Writes the config's slot count and size onto the account row (audited). Returns what changed, or None."""
    a = get_account(conn, market)
    if a is None or (int(a["stored_slots"]) == int(a["slots"]) and abs(float(a["stored_slot_size"]) - float(a["slot_size"])) < 1e-9):
        return None
    conn.execute("UPDATE trade_accounts SET slots = %s, slot_size = %s WHERE id = %s", (a["slots"], a["slot_size"], a["id"]))
    audit(conn, "trade_accounts", a["id"], "slots", a["stored_slots"], a["slots"], "config/trades.toml is the source of the slot count")
    audit(conn, "trade_accounts", a["id"], "slot_size", a["stored_slot_size"], a["slot_size"], "start capital / slots")
    conn.commit()
    return {"slots": (a["stored_slots"], a["slots"]), "slot_size": (a["stored_slot_size"], a["slot_size"])}


def get_account(conn, market: str) -> dict | None:
    paper.float_numeric(conn)
    r = conn.execute(
        f"SELECT {ACCOUNT_COLS} FROM trade_accounts WHERE market = %s", (market,)
    ).fetchone()
    return _account_row(r) if r else None


def need_account(conn, market: str) -> dict:
    a = get_account(conn, market)
    if a is None:
        raise NotFound(f"There is no {market} Trades account yet. Create it first.")
    return a


def ensure_account(conn, market: str, *, today: dt.date | None = None, **over) -> dict:
    """The account for a market, created with the config's starting capital (and a deposit for it) when new."""
    a = get_account(conn, market)
    if a:
        return a
    cfg = load_config()["accounts"][market]
    today = today or local_date(market, paper.now_utc())
    capital = float(over.get("start_capital", cfg["start_capital"]))
    slots = int(over.get("slots", cfg["slots"]))
    settings = {"start_date": today.isoformat()} | (over.get("settings") or {})
    conn.execute(
        "INSERT INTO trade_accounts (market, broker, currency, start_capital, slots, slot_size, settings) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb)",
        (
            market,
            over.get("broker", cfg["broker"]),
            cfg["currency"],
            capital,
            slots,
            capital / slots,
            _j(settings),
        ),
    )
    a = get_account(conn, market)
    conn.execute(
        "INSERT INTO cash_ledger (account_id, entry_date, kind, amount, note) VALUES (%s,%s,'deposit',%s,'starting capital')",
        (a["id"], today, capital),
    )
    conn.commit()
    return a


SETTING_KEYS = set(default_settings()) | {"start_date"}


def update_account(conn, market: str, changes: dict) -> dict:
    """Settings, slot size, broker. Every change is logged."""
    a = need_account(conn, market)
    for k, v in changes.items():
        if k in ("slots", "slot_size", "broker"):
            old = a[k]
            if k == "slots" and int(v) < 1:
                raise Invalid("Slots must be at least 1.")
            if k == "slot_size" and float(v) <= 0:
                raise Invalid("Slot size must be positive.")
            conn.execute(f"UPDATE trade_accounts SET {k} = %s WHERE id = %s", (v, a["id"]))
            audit(conn, "trade_accounts", a["id"], k, old, v)
        elif k in SETTING_KEYS:
            old = a["settings"].get(k)
            if k == "cost_model" and v:
                costs.model_for(market, {"cost_model": v}, costs.load_config())
            if k == "ranking_source" and not v:
                raise Invalid("A ranking source is needed.")
            if k == "lanes_allowed" and (not isinstance(v, list) or not v or any(x not in lanes.RANK for x in v)):
                raise Invalid(f"Lanes allowed must be a non-empty list of: {', '.join(lanes.STATUSES)}.")
            if k == "exclude_stages" and (not isinstance(v, list) or any(x not in stage.STAGES for x in v)):
                raise Invalid(f"Excluded stages must be a list of: {', '.join(stage.STAGES)}.")
            conn.execute(
                "UPDATE trade_accounts SET settings = settings || %s::jsonb WHERE id = %s",
                (_j({k: v}), a["id"]),
            )
            audit(conn, "trade_accounts", a["id"], f"settings.{k}", _j(old), _j(v))
        else:
            raise Invalid(f"Unknown setting: {k}.")
    conn.commit()
    return need_account(conn, market)


# ----------------------------------------------------------------------------- cash
def add_cash(conn, market: str, kind: str, amount: float, on: dt.date | None = None, fx_rate: float | None = None,
             note: str | None = None) -> int:  # fmt: skip
    """A deposit, withdrawal, dividend or manual fee. Give a positive amount; withdrawals and fees go out."""
    a = need_account(conn, market)
    if kind not in ("deposit", "withdrawal", "dividend", "fee", "adjustment"):
        raise Invalid(f"Unknown cash movement: {kind}.")
    amount = float(amount)
    if kind != "adjustment" and amount <= 0:
        raise Invalid("Give the amount as a positive number.")
    signed = -amount if kind in ("withdrawal", "fee") else amount
    on = on or local_date(market, paper.now_utc())
    rid = conn.execute(
        "INSERT INTO cash_ledger (account_id, entry_date, kind, amount, fx_rate, note) VALUES (%s,%s,%s,%s,%s,%s) RETURNING id",
        (a["id"], on, kind, signed, fx_rate, note),
    ).fetchone()[0]
    audit(conn, "cash_ledger", rid, "*", None, _j({"kind": kind, "amount": signed, "date": on}))
    conn.commit()
    return rid


def delete_cash(conn, market: str, ledger_id: int, reason: str | None = None) -> None:
    a = need_account(conn, market)
    r = conn.execute(
        "SELECT deleted_at FROM cash_ledger WHERE id = %s AND account_id = %s", (ledger_id, a["id"])
    ).fetchone()
    if r is None:
        raise NotFound("No such cash entry.")
    conn.execute("UPDATE cash_ledger SET deleted_at = now() WHERE id = %s", (ledger_id,))
    audit(conn, "cash_ledger", ledger_id, "deleted_at", None, "deleted", reason)
    conn.commit()


# ----------------------------------------------------------------------------- prices
def load_closes(conn, market: str, symbols: list[str], start: dt.date, upto: dt.date, adjust: bool = True) -> dict[str, pd.Series]:
    """{symbol: daily closes from `start` to `upto`} in ONE query (the same row choice as load_bars: the EQ series first), adjusted for splits and
    bonuses like load_bars(adjust=True). Bounded by date, so a compressed hypertable reads only the chunks it needs."""
    paper.float_numeric(conn)
    syms = sorted(set(symbols))
    if not syms:
        return {}
    rows = conn.execute(
        """SELECT DISTINCT ON (i.symbol, o.trade_date) i.symbol, o.trade_date, o.close
           FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
           WHERE i.market = %s AND i.symbol = ANY(%s) AND o.trade_date >= %s AND o.trade_date <= %s
           ORDER BY i.symbol, o.trade_date, (i.series = 'EQ') DESC, i.id""",
        (market, syms, start, upto),
    ).fetchall()
    by: dict[str, list] = {}
    for sym, d, c in rows:
        if c is not None:
            by.setdefault(sym, []).append((pd.Timestamp(d), float(c)))
    out = {sym: pd.Series([c for _, c in v], index=pd.DatetimeIndex([d for d, _ in v], name="date"), dtype=float) for sym, v in by.items()}
    if adjust and out:
        acts = conn.execute(
            "SELECT symbol, ex_date, factor FROM corporate_actions WHERE market = %s AND symbol = ANY(%s) AND factor IS NOT NULL "
            "AND factor <> 1 AND ex_date <= %s", (market, list(out), upto)).fetchall()  # fmt: skip
        for sym, ex, f in acts:
            c = out[sym]
            c[c.index < pd.Timestamp(ex)] *= float(f)
    return out


def load_bars(
    conn, market: str, symbol: str, upto: dt.date, n: int = 400, adjust: bool = False
) -> pd.DataFrame:
    """Daily bars up to and including `upto`; index = date. Raw prices, as the fills are, unless `adjust`: then
    splits and bonuses are applied to the days before them (so a halving at a 2-for-1 split isn't a crash), which
    is what the exit engine needs for positions whose quantity and average price were adjusted the same way."""
    paper.float_numeric(conn)
    rows = conn.execute(
        """SELECT DISTINCT ON (o.trade_date) o.trade_date, o.open, o.high, o.low, o.close, o.volume
           FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
           WHERE i.market = %s AND i.symbol = %s AND o.trade_date <= %s
           ORDER BY o.trade_date DESC, (i.series = 'EQ') DESC, i.id LIMIT %s""",
        (market, symbol, upto, n),
    ).fetchall()
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df.set_index(pd.DatetimeIndex([], name="date"))
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    df["open"] = df["open"].fillna(df["close"])
    df["high"] = df["high"].fillna(df[["open", "close"]].max(axis=1))
    df["low"] = df["low"].fillna(df[["open", "close"]].min(axis=1))
    df["volume"] = df["volume"].fillna(0)
    df = df.astype(float)
    if adjust:
        acts = conn.execute(
            "SELECT ex_date, factor FROM corporate_actions WHERE market = %s AND symbol = %s AND factor IS NOT NULL "
            "AND factor <> 1 AND ex_date <= %s", (market, symbol, upto)).fetchall()  # fmt: skip
        for ex, f in acts:
            before = df.index < pd.Timestamp(ex)
            df.loc[before, ["open", "high", "low", "close"]] *= float(f)
            df.loc[before, "volume"] /= float(f)
    return df


def last_close(
    conn, market: str, symbol: str, upto: dt.date | None = None
) -> tuple[dt.date, float] | None:
    upto = upto or paper.last_session(conn, market)
    b = load_bars(conn, market, symbol, upto, n=1)
    return (b.index[-1].date(), float(b["close"].iloc[-1])) if len(b) else None


def sector_of(conn, market: str, symbol: str) -> str | None:
    r = conn.execute(
        "SELECT coalesce(sector, industry) FROM fundamentals WHERE market = %s AND symbol = %s "
        "AND coalesce(sector, industry) IS NOT NULL ORDER BY as_of DESC LIMIT 1",
        (market, symbol),
    ).fetchone()
    return (sic.label(r[0], None) if market == "US" else r[0]) if r else None


def _sector_label(conn, market: str, symbol: str, sector: str) -> str:
    """The sector with its description where the sector is only a code (US: 'SIC 36' -> 'SIC 36, Semiconductors...')."""
    r = conn.execute(
        "SELECT industry FROM fundamentals WHERE market = %s AND symbol = %s AND industry IS NOT NULL "
        "ORDER BY as_of DESC LIMIT 1", (market, symbol)).fetchone()  # fmt: skip
    sector = (sic.label(sector, r[0] if r else None) if market == "US" else sector) or sector
    return f"{sector}, e.g. {r[0]}" if r and r[0] and r[0] != sector else sector


def entry_levels(conn, market: str, symbol: str, entry: float, signal_date: dt.date,
                 xcfg: dict | None = None) -> dict | None:  # fmt: skip
    """The frozen ladder (stop, T1, disaster) for a buy at `entry`, from the indicators of the last close on or
    before `signal_date`. None when the stock has too little history."""
    xcfg = xcfg or exits.load_config(market=market)
    bars = load_bars(conn, market, symbol, signal_date, n=200, adjust=True)
    if len(bars) < 30:
        return None
    ind = exits.indicators(bars, xcfg)
    return exits.make_levels(ind, len(ind) - 1, float(entry), xcfg) | {
        "signal_date": bars.index[-1].date().isoformat()
    }


# ----------------------------------------------------------------------------- sessions and buy days
def sessions(conn, market: str, start: dt.date, end: dt.date) -> list[dt.date]:
    return expected_sessions(conn, market, start, end)


def previous_session(conn, market: str, d: dt.date) -> dt.date:
    s = sessions(conn, market, d - dt.timedelta(days=20), d - dt.timedelta(days=1))
    return s[-1]


def buy_sessions(
    conn, market: str, start: dt.date, end: dt.date, cfg: dict | None = None
) -> list[dt.date]:
    """The sessions on which buying happens: the Monday and Thursday sessions, each moved to the next session
    when it is a holiday; never two buy days in one session."""
    cfg = cfg or load_config()
    days = set(cfg["buy_day"]["weekdays"])
    allsess = sessions(conn, market, start - dt.timedelta(days=10), end + dt.timedelta(days=12))
    out = set()
    d = start - dt.timedelta(days=10)
    while d <= end:
        if d.weekday() in days:
            s = d if d in allsess else next((x for x in allsess if x > d), None)
            if s and start <= s <= end:
                out.add(s)
        d += dt.timedelta(days=1)
    return sorted(out)


def next_buy_session(conn, market: str, after: dt.date, cfg: dict | None = None) -> dt.date:
    """The first buy session strictly after `after`."""
    return buy_sessions(
        conn, market, after + dt.timedelta(days=1), after + dt.timedelta(days=14), cfg
    )[0]


def is_buy_session(conn, market: str, d: dt.date, cfg: dict | None = None) -> bool:
    return d in buy_sessions(conn, market, d, d, cfg)


# ----------------------------------------------------------------------------- slots
def open_trades(conn, account_id: int) -> list[dict]:
    paper.float_numeric(conn)
    cols = ("id", "symbol", "origin", "buy_day_id", "opened_on", "entry_avg", "qty_bought", "qty_open", "levels",
            "exit_plan_version", "sector", "thesis", "notes", "adjusted")  # fmt: skip
    rows = conn.execute(
        f"SELECT {', '.join(cols)} FROM trades WHERE account_id = %s AND status = 'open' ORDER BY opened_on, id",
        (account_id,),
    ).fetchall()
    return [dict(zip(cols, r, strict=True)) for r in rows]


def slots_status(conn, acct: dict) -> dict:
    n = len(open_trades(conn, acct["id"]))
    return {
        "used": n,
        "total": acct["slots"],
        "free": max(0, acct["slots"] - n),
        "over": n > acct["slots"],
    }


def guardrail(conn, acct: dict, upto: dt.date | None = None) -> dict:
    """Buying pauses when the account value is 20% under starting capital plus net deposits (exits go on)."""
    cfg = load_config()["guardrail"]
    m = acct["market"]
    curve = account_curve(conn, m, upto)
    if not curve["days"]:
        return {"paused": False, "value": None, "floor": None, "reason": None}
    last = curve["days"][-1]
    base = last.get("guard_base", last["invested"])  # what is still in the test: shares moved out in kind take their cost with them
    if base <= 1e-9:  # nothing is left in the test to lose 20% of (a negative base would turn the floor into a gain)
        return {"paused": False, "value": last["value"], "floor": None, "invested": base, "reason": None}
    floor = (1 - cfg["drop"]) * base
    paused = last["value"] < floor
    return {"paused": paused, "value": last["value"], "floor": floor, "invested": base,
            "reason": f"The account is {cfg['drop'] * 100:.0f}% or more under what was put in; buying is paused (exits go on)." if paused else None}  # fmt: skip


# ----------------------------------------------------------------------------- the candidate list
def _rank_rows(
    conn, market: str, source: str, signal_date: dt.date, lock: dt.datetime, depth: int
) -> dict:
    """The ranked stocks of the source for the signal day: [{rank, symbol, ...}] and where they came from."""
    if source == "recommended":
        rec = pool_eval.recommended_top(conn, market, depth, created_before=lock)
        run = rec["run"]
        if run is None:
            raise Invalid("The Recommended stocks haven't been ranked yet.")
        if run["as_of"] != signal_date:
            raise Invalid(
                f"The last model run is for the {run['as_of']} close, not {signal_date}. Run process first."
            )
        return {"rows": rec["rows"], "info": {"kind": "recommended", "run": run, "driver_warning": rec.get("driver_warning")}}
    if source in movers.RULES:
        got = paper.latest_picks(conn, market, signal_date, rules=(source,), top=depth)
        rows = sorted(got["picks"], key=lambda p: p["ranks"][source])
        return {"rows": [{"rank": k + 1, "symbol": p["symbol"], "close": p.get("close")} for k, p in enumerate(rows)],
                "info": {"kind": "movers", "rule": source}}  # fmt: skip
    rows = conn.execute(
        "SELECT symbol, score, rank FROM signals_daily WHERE market = %s AND signal = %s AND as_of = %s "
        "ORDER BY rank, symbol LIMIT %s", (market, source, signal_date, depth)).fetchall()  # fmt: skip
    if not rows:
        raise Invalid(f"No '{source}' signal for the {signal_date} close.")
    return {"rows": [{"rank": k + 1, "symbol": s, "score": sc} for k, (s, sc, _) in enumerate(rows)],
            "info": {"kind": "signal", "signal": source}}  # fmt: skip


def eval_for(
    conn, market: str, symbol: str, as_of: dt.date, before: dt.datetime | None = None
) -> dict | None:
    q = ("SELECT verdict, mark, checks, as_of, created_at FROM evaluations WHERE market = %s AND symbol = %s "
         "AND as_of = %s")  # fmt: skip
    args: list = [market, symbol, as_of]
    if before is not None:
        q += " AND created_at < %s"
        args.append(before)
    r = conn.execute(q + " ORDER BY created_at DESC LIMIT 1", args).fetchone()
    if r is None:
        return None
    return {
        "verdict": r[0],
        "mark": float(r[1]),
        "checks": r[2] or [],
        "as_of": r[3],
        "created_at": r[4],
    }


def ensure_evals(
    conn, market: str, symbols: list[str], as_of: dt.date, before: dt.datetime | None = None
) -> dict:
    """The Evaluator's verdict for each symbol on the signal day, evaluating (and storing) the missing ones."""
    out = {s: eval_for(conn, market, s, as_of, before) for s in symbols}
    missing = [s for s, v in out.items() if v is None]
    if missing:
        info, run = evaluator.pool_targets(conn, market, as_of)
        rows = evaluator.evaluate(conn, market, missing, as_of, pool_info=info, run=run)
        evaluator.store(conn, market, rows, {s: info.get(s) or {"context": "manual"} for s in missing},
                        evaluator.load_config()["version"])  # fmt: skip
        out |= {s: eval_for(conn, market, s, as_of) for s in missing}
    return out


def sizing_tolerance() -> float:
    """A position may cost up to this many slots without a reason ([sizing] slot_tolerance in config/trades.toml)."""
    return float(load_config().get("sizing", {}).get("slot_tolerance", 1.2))


def planned_qty(market: str, slot_size: float, price: float) -> float:
    """floor(slot / price) whole shares in India (US: fractional). One share that costs more than the slot but no more than the
    tolerance (1.2 slots) is still one share; dearer than that, the stock is too expensive for a slot."""
    if not price or price <= 0:
        return 0.0
    if market != "IN":
        return round(slot_size / price, 4)
    q = float(math.floor(slot_size / price))
    return q if q >= 1 or price > slot_size * sizing_tolerance() else 1.0


def buy_day_row(
    conn, account_id: int, buy_session: dt.date | None = None, buy_day_id: int | None = None
) -> dict | None:
    cols = ("id", "account_id", "buy_session", "signal_date", "source", "candidates", "free_slots", "buys",
            "run_info", "locked_at", "rebuilds", "chosen", "created_at")  # fmt: skip
    if buy_day_id is not None:
        r = conn.execute(
            f"SELECT {', '.join(cols)} FROM buy_days WHERE id = %s", (buy_day_id,)
        ).fetchone()
    else:
        r = conn.execute(f"SELECT {', '.join(cols)} FROM buy_days WHERE account_id = %s AND buy_session = %s",
                         (account_id, buy_session)).fetchone()  # fmt: skip
    return dict(zip(cols, r, strict=True)) if r else None


def candidates_for(conn, acct: dict, market: str, source: str, buy_session: dt.date, signal_date: dt.date,
                   lock: dt.datetime) -> tuple[dict, list[dict], int]:  # fmt: skip
    """The ranked stocks of `source` with eligibility applied in rank order (used for the buy day and for the shadows):
    (ranked info, candidates, number in the top list)."""
    cfg = load_config()
    s = acct["settings"]
    depth, top_n = int(s["rank_depth"]), int(s["top_n"])
    ranked = _rank_rows(conn, market, source, signal_date, lock, depth)
    rows = ranked["rows"][:depth]
    symbols = [r["symbol"] for r in rows]
    evals = ensure_evals(conn, market, symbols, signal_date, lock)
    held = {t["symbol"]: t for t in open_trades(conn, acct["id"])}
    existing_holdings = {r[0] for r in conn.execute(
        "SELECT symbol FROM holdings_existing WHERE market = %s AND active", (market,))}  # fmt: skip
    closed = dict(conn.execute(
        "SELECT symbol, max(closed_on) FROM trades WHERE account_id = %s AND status = 'closed' AND closed_on IS NOT NULL "
        "GROUP BY symbol", (acct["id"],)).fetchall())  # fmt: skip
    sector_n: dict[str, int] = {}
    for t in held.values():
        if t["origin"] == "system" and t["sector"]:
            sector_n[t["sector"]] = sector_n.get(t["sector"], 0) + 1
    xcfg = exits.load_config(market=market)
    ccfg = costs.load_config()
    model = costs.model_for(market, s, ccfg)
    names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = %s AND symbol = ANY(%s)",
                              (market, symbols)).fetchall()) if symbols else {}  # fmt: skip
    # the New listings wildcard (hub plan phase E): lane stocks after the ranked ones, only on the Recommended source
    wild: list[dict] = []
    if source == "recommended" and pool_eval.wildcard_count() > 0:
        wild = [c for c in pool_eval.wildcards(conn, market, signal_date, created_before=lock) if c["symbol"] not in symbols]
        if wild:
            evals |= ensure_evals(conn, market, [c["symbol"] for c in wild], signal_date, lock)
            names |= dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = %s AND symbol = ANY(%s)",
                                       (market, [c["symbol"] for c in wild])).fetchall())  # fmt: skip
    cands, n_top = [], 0
    timing = {r["symbol"]: r["timing"] for r in rows if r.get("timing")}
    need = [x for x in [*symbols, *[c["symbol"] for c in wild]] if x not in timing]
    if need:  # a source other than Recommended, or the wildcard rows: the same chip and hint, from the signal close
        timing |= stage.annotate(conn, market, signal_date, need)
    wild_left = wild_left_r = pool_eval.wildcard_count()
    n_res = 0  # the research list: the first top_n stocks passing the old rules (no lane or stage filter), plus the buy list
    allowed = set(lanes.allowed_statuses(s))
    excl_stages = set(s.get("exclude_stages") or [])
    if not cfg["buy_day"].get("allow_falling", False):
        excl_stages.add("falling")  # a falling knife is not bought (config/trades.toml allow_falling)
    eplan = entry_plan.plan(market)  # the approved entry plan (config/entry.toml), else None: every buy is at the open
    reg = lanes.registry(conn, market)  # the lane behind each candidate, frozen with the list (focus plan section 1)
    src_lanes = None if source == "recommended" else lanes.for_rule_source(market, source, reg)
    for r in [*rows, *({"rank": None, "symbol": c["symbol"], "wildcard": c} for c in wild)]:
        sym = r["symbol"]
        is_wild = "wildcard" in r
        lc = last_close(conn, market, sym, signal_date)
        close = lc[1] if lc else r.get("close")
        ev = evals.get(sym)
        sector = sector_of(conn, market, sym)
        why = None
        lock_hit = pool_eval.lockup_in_hold(conn, market, sym, signal_date) if is_wild else None
        if ev is None:
            why = "no Evaluator verdict (no prices?)"
        elif ev["verdict"] in cfg["buy_day"]["skip_verdicts"]:
            why = f"Evaluator verdict {ev['verdict']}"
        elif sym in held:
            why = "already held in this account"
        elif cfg["buy_day"].get("exclude_held") and sym in existing_holdings:
            why = "already in your Existing holdings"
        elif lock_hit:
            why = f"lock-up expiry on {lock_hit['date']:%d %b} inside the hold ({lock_hit['what']}, estimated)"
        elif (
            sym in closed
            and len(sessions(conn, market, closed[sym] + dt.timedelta(days=1), buy_session))
            <= s["cooldown_sessions"]
        ):
            why = (
                f"sold on {closed[sym]:%d %b}, inside the {s['cooldown_sessions']}-session cooldown"
            )
        elif sector and sector_n.get(sector, 0) + 1 > s["sector_cap"]:
            why = f"{s['sector_cap']} open stocks already in {sector}"
        elif close is None:
            why = "no price"
        elif market == "IN" and close > acct["slot_size"] * sizing_tolerance():
            why = f"too expensive for a slot: one share costs {close:,.2f}, more than {sizing_tolerance():g} times the {acct['slot_size']:,.0f} slot"
        qty = planned_qty(market, acct["slot_size"], close) if close else 0.0
        if why is None and qty <= 0:
            why = "the slot buys less than one share"
        eligible_base = why is None
        lane_info = (lanes.describe(market, ["lane:new_listings", f"rule:{r['wildcard']['rule']}"], reg) if is_wild
                     else src_lanes or r.get("lanes"))  # fmt: skip
        if not lane_info or not lane_info.get("status"):  # fail closed: a row with no lane info counts as experimental, and says so
            lane_info = lanes.describe(market, [], reg)
        kind = None
        if eligible_base:  # focus plan: only allowed lanes, and never a stock that has already run (or whose stage is unknown)
            parts = []
            if lane_info["status"] not in allowed:
                behind = ", ".join(i["label"] for i in lane_info["items"] if i["id"] != f"{market}:model:ensemble")[:90]
                parts.append(f"lane {lane_info['status']}{f' ({behind})' if behind else ''}: Trades takes {', '.join(sorted(allowed))} only")
                kind = "lane"
            st = (timing.get(sym) or {}).get("stage")
            if st is None:
                parts.append("stage unknown")
                kind = kind or "stage"
            elif st in excl_stages:
                parts.append(f"stage {stage.LABELS[st]}: " + ("falling knife, not bought" if st == "falling" else "it has already run"))
                kind = kind or "stage"
            if parts:
                why = "; ".join(parts)
        eligible = why is None
        if is_wild:  # the wildcard row(s) sit on top of the top list and do not use its places
            in_top = eligible and wild_left > 0
            wild_left -= 1 if in_top else 0
            first = eligible_base and wild_left_r > 0
            wild_left_r -= 1 if first else 0
            in_res = first or in_top
        else:
            in_top = eligible and n_top < top_n
            if in_top:
                n_top += 1
            first = eligible_base and n_res < top_n
            n_res += 1 if eligible_base else 0
            in_res = first or in_top  # never fewer than the buy list: every real buy has its shadow
        lv = entry_levels(conn, market, sym, close, signal_date, xcfg) if close else None
        est = costs.round_trip(ccfg, model, qty, close) if close and qty else None
        cands.append({
            "rank": r["rank"], "symbol": sym, "name": names.get(sym), "eligible": eligible, "excluded": why,
            "in_top": bool(in_top), "top_rank": n_top if in_top and not is_wild else None, "close": close, "qty": qty,
            "est_cost": est, "stop": lv and lv["stop"], "t1": lv and lv["t1"], "disaster": lv and lv["disaster"],
            "sector": sector, "warning": "also in your existing holdings" if sym in existing_holdings and eligible else None,
            "held": "slot" if sym in held else "holding" if sym in existing_holdings else None, "sector_skip": r.get("skip_reason"),
            "evaluator": ev and {"verdict": ev["verdict"], "mark": ev["mark"]},
            "ensemble_pct": r.get("ensemble_pct"), "origin": r.get("origin"), "score": r.get("score"),
            "timing": timing.get(sym),
            "lanes": lane_info, "in_research_top": bool(in_res), "excluded_kind": kind,
            "entry": _entry_of(conn, market, signal_date, timing.get(sym), eplan),
            **({"wildcard": True, "lane": "new_listing", "lane_rule": r["wildcard"]["rule"]} if is_wild else {}),
        })  # fmt: skip
    return ranked, cands, n_top


def _latest_signal_date(conn, market: str, source: str, signal_date: dt.date, lock: dt.datetime) -> dt.date:
    """The day of the newest model run made before `lock` when it is older than `signal_date` (tonight's run hasn't
    happened yet); otherwise `signal_date`. Only the Recommended source has a run to fall back to."""
    if source == "recommended":
        run = pool_eval.recommended_top(conn, market, 1, created_before=lock)["run"]
        if run is not None and run["as_of"] < signal_date:
            return run["as_of"]
    return signal_date


def build_buy_day(conn, market: str, buy_session: dt.date, *, now: dt.datetime | None = None,
                  source: str | None = None, latest: bool = False) -> dict:  # fmt: skip
    """Builds (or, before the lock, rebuilds) the frozen candidate list for a buy session from the last
    processing run before its open. After the open the stored list is returned unchanged; a list that was never
    built can't be made then (it would be decided with hindsight)."""
    paper.float_numeric(conn)
    acct = need_account(conn, market)
    cfg = load_config()
    s = acct["settings"]
    now = now or paper.now_utc()
    lock = paper.opens_at(market, buy_session)
    existing = buy_day_row(conn, acct["id"], buy_session)
    if now >= lock:
        if existing:
            return buy_day_view(conn, market, existing["id"], now=now)
        raise Locked(
            f"The {buy_session:%d %b} buy day opened already, so a list made now would be decided with hindsight."
        )
    if not is_buy_session(conn, market, buy_session, cfg):
        raise Invalid(f"{buy_session} is not a buy day (Monday and Thursday sessions).")
    signal_date = previous_session(conn, market, buy_session)
    source = source or s["ranking_source"]
    expected = signal_date
    if latest:  # no run for the expected day yet: use the newest one (the list is rebuilt when the fresh run arrives)
        signal_date = _latest_signal_date(conn, market, source, signal_date, lock)
    ranked, cands, n_top = candidates_for(conn, acct, market, source, buy_session, signal_date, lock)
    xcfg = exits.load_config(market=market)
    model = costs.model_for(market, s, costs.load_config())
    slots = slots_status(conn, acct)
    gr = guardrail(conn, acct, signal_date)
    n_wild = sum(1 for c in cands if c.get("wildcard") and c["in_top"])
    buys = 0 if gr["paused"] else min(int(s["buys"]), slots["free"], n_top + n_wild)
    info = ranked["info"] | {"built_at": now.isoformat(timespec="seconds"), "cost_model": model,
                             "exit_version": xcfg["version"], "paused": gr["reason"],
                             "stale_signal": expected.isoformat() if signal_date != expected else None}  # fmt: skip
    if existing:
        conn.execute(
            "UPDATE buy_days SET candidates = %s::jsonb, free_slots = %s, buys = %s, run_info = %s::jsonb, source = %s, "
            "signal_date = %s, locked_at = %s, rebuilds = rebuilds + 1 WHERE id = %s",
            (_j(cands), slots["free"], buys, _j(info), source, signal_date, lock, existing["id"]))  # fmt: skip
        bid = existing["id"]
    else:
        bid = conn.execute(
            "INSERT INTO buy_days (account_id, buy_session, signal_date, source, candidates, free_slots, buys, run_info, locked_at) "
            "VALUES (%s,%s,%s,%s,%s::jsonb,%s,%s,%s::jsonb,%s) RETURNING id",
            (acct["id"], buy_session, signal_date, source, _j(cands), slots["free"], buys, _j(info), lock)).fetchone()[0]  # fmt: skip
    conn.commit()
    return buy_day_view(conn, market, bid, now=now)


def check_buy_days(conn, market: str, *, now: dt.datetime | None = None, rebuild: bool = True) -> dict:
    """`jineeei buy-day --check`: every stored buy day of the market, audited (lanes, stage, lock time). A list that is not locked yet is
    rebuilt with the current code (and its lock time reset to the open); a locked list stays frozen and is only reported."""
    acct = get_account(conn, market)
    if acct is None:
        return {"market": market, "account": False, "days": []}
    now = now or paper.now_utc()
    rows = conn.execute("SELECT id FROM buy_days WHERE account_id = %s ORDER BY buy_session DESC", (acct["id"],)).fetchall()
    days = []
    for (bid,) in rows:
        row = buy_day_row(conn, acct["id"], buy_day_id=bid)
        before = audit_buy_day(market, row)
        locked = now >= paper.opens_at(market, row["buy_session"])
        out = {"id": bid, "buy_session": row["buy_session"], "locked": locked, "candidates": len(row["candidates"] or []), "before": before,
               "action": "frozen" if locked else "none"}  # fmt: skip
        if not locked and rebuild:
            try:
                build_buy_day(conn, market, row["buy_session"], now=now, source=row["source"],
                              latest=bool((row["run_info"] or {}).get("stale_signal")))  # fmt: skip
                out |= {"action": "rebuilt", "after": audit_buy_day(market, buy_day_row(conn, acct["id"], buy_day_id=bid))}
            except (Invalid, Locked, NotFound) as e:
                out |= {"action": "rebuild failed", "error": str(e)}
        days.append(out)
    return {"market": market, "account": True, "days": days}


def _entry_of(conn, market: str, signal_date: dt.date, timing: dict | None, eplan: dict | None) -> dict | None:
    """The suggested limit and its last valid day, frozen with the candidate (None = buy at the open)."""
    e = entry_plan.pick_entry(conn, market, signal_date, timing, eplan)
    if e is None or eplan is None:
        return None
    return {"variant": eplan["variant"], "limit": e["limit"], "valid_sessions": e["valid_sessions"], "expires": e["expires"].isoformat()}


def audit_buy_day(market: str, row: dict) -> dict:
    """What a stored list is missing, for the check command and the page. `missing_lanes` / `missing_stage`: candidates stored without
    lane info / a stage chip. `exposed`: of those, the ones the list called eligible, i.e. that passed "allowed lanes only" and
    "never Late" without being judged (a list built before the filters failed closed). `lock_ok`: locked_at is the market open."""
    cands = row.get("candidates") or []
    no_lane = [c["symbol"] for c in cands if not c.get("lanes")]
    no_stage = [c["symbol"] for c in cands if not (c.get("timing") or {}).get("stage")]
    exposed = [c["symbol"] for c in cands if c.get("eligible") and (not c.get("lanes") or not (c.get("timing") or {}).get("stage"))]
    expected = paper.opens_at(market, row["buy_session"])
    return {"missing_lanes": no_lane, "missing_stage": no_stage, "exposed": exposed, "older_code": bool(exposed),
            "lock_ok": row["locked_at"] == expected, "lock_expected": expected, "lock_stored": row["locked_at"]}  # fmt: skip


def buy_day_view(conn, market: str, buy_day_id: int, now: dt.datetime | None = None) -> dict:
    acct = need_account(conn, market)
    row = buy_day_row(conn, acct["id"], buy_day_id=buy_day_id)
    if row is None:
        raise NotFound("No such buy day.")
    now = now or paper.now_utc()
    chosen = row["chosen"][-1] if row["chosen"] else None
    decide_candidates(conn, market, row)
    return row | {"market": market, "locked": now >= row["locked_at"], "top": [c for c in row["candidates"] if c["in_top"]],
                  # what the shadows follow: the list before the lane and stage filters (days frozen earlier have no such filter)
                  "research_top": [c for c in row["candidates"] if c.get("in_research_top", c["in_top"])],
                  "buys_wanted": int(acct["settings"]["buys"]), "lanes_allowed": lanes.allowed_statuses(acct["settings"]),
                  "current_choice": chosen, "choice_after_open": bool(chosen and chosen["after_open"]),
                  "audit": audit_buy_day(market, row)}  # fmt: skip


def decide_candidates(conn, market: str, row: dict) -> None:
    """Sets `decision` (BUY or WAIT, one line and a reason) on every candidate of a buy day. A view only: it is never stored."""
    try:
        rc = next_buy_session(conn, market, row["buy_session"])
    except Exception:  # noqa: BLE001 - no calendar ahead: the line just has no re-check date
        rc = None
    top_n = load_config()["buy_day"]["top_n"]
    for c in row.get("candidates") or []:
        c["decision"] = resolver.resolve_candidate(c, top_n=top_n, recheck=str(rc) if rc else None)


def limit_orders(conn, market: str, now: dt.datetime | None = None) -> list[dict]:
    """Under the approved entry plan, the chosen buys that were to be placed as a limit order and have no buy recorded:
    "wait" while the limit is valid, "cancel" once its last session has closed ("limit not filled: cancel")."""
    acct = get_account(conn, market)
    if acct is None:
        return []
    now = now or paper.now_utc()
    today, last = local_date(market, now), paper.last_session(conn, market)
    out = []
    for bd_id, bs, chosen, cands in conn.execute(
        "SELECT id, buy_session, chosen, candidates FROM buy_days WHERE account_id = %s AND buy_session >= %s ORDER BY buy_session DESC",
        (acct["id"], today - dt.timedelta(days=14))).fetchall():  # fmt: skip
        if not chosen:
            continue
        picked = set(chosen[-1]["symbols"])
        for c in cands:
            e = c.get("entry")
            if c["symbol"] not in picked or not e:
                continue
            exp = dt.date.fromisoformat(e["expires"])
            bought = conn.execute("SELECT 1 FROM trades WHERE account_id = %s AND symbol = %s AND (buy_day_id = %s OR opened_on >= %s) LIMIT 1",
                                  (acct["id"], c["symbol"], bd_id, bs)).fetchone()  # fmt: skip
            if bought:
                continue
            over = last is not None and last >= exp
            if over and (today - exp).days > 5:
                continue
            word = f"{c['symbol']} limit {e['limit']:,.2f}"
            out.append({"buy_day_id": bd_id, "symbol": c["symbol"], "limit": e["limit"], "expires": e["expires"], "state": "cancel" if over else "wait",
                        "text": (f"{word} was not filled by {exp:%d %b}: cancel the order" if over
                                 else f"{word}: place it as a limit buy, good until {exp:%d %b} ({e['valid_sessions']} sessions)")})  # fmt: skip
    return out


def current_buy_day(conn, market: str, now: dt.datetime | None = None) -> dict | None:
    """The buy day to act on now: the latest one whose session hasn't passed (or is today)."""
    acct = need_account(conn, market)
    now = now or paper.now_utc()
    today = local_date(market, now)
    r = conn.execute("SELECT id FROM buy_days WHERE account_id = %s AND buy_session >= %s ORDER BY buy_session LIMIT 1",
                     (acct["id"], today)).fetchone()  # fmt: skip
    if r is None:
        r = conn.execute("SELECT id FROM buy_days WHERE account_id = %s ORDER BY buy_session DESC LIMIT 1",
                         (acct["id"],)).fetchone()  # fmt: skip
    return buy_day_view(conn, market, r[0], now=now) if r else None


def plan_next_buy_day(conn, market: str, *, now: dt.datetime | None = None) -> dict | None:
    """The nightly step: if the next session is a buy day, build its list from tonight's run."""
    acct = get_account(conn, market)
    if acct is None:
        return None
    last = paper.last_session(conn, market)
    if last is None:
        return None
    nxt = paper.next_session(conn, market, last)
    if not is_buy_session(conn, market, nxt):
        return None
    try:
        return build_buy_day(conn, market, nxt, now=now)
    except (Invalid, Locked) as e:
        return {"ok": False, "buy_session": nxt, "reason": str(e)}


def choose_buys(
    conn, market: str, buy_day_id: int, symbols: list[str], *, now: dt.datetime | None = None
) -> dict:
    """Records the owner's choice from the frozen top list (append-only). Choices made after the open are flagged."""
    acct = need_account(conn, market)
    row = buy_day_row(conn, acct["id"], buy_day_id=buy_day_id)
    if row is None:
        raise NotFound("No such buy day.")
    now = now or paper.now_utc()
    symbols = [s.upper() for s in dict.fromkeys(symbols)]
    top = {c["symbol"]: c for c in row["candidates"] if c["in_top"]}
    bad = [s for s in symbols if s not in top]
    if bad:
        raise Invalid(f"Not in this day's top list: {', '.join(bad)}.")
    if len(symbols) > row["buys"]:
        raise Invalid(f"This buy day allows {row['buys']} stock(s); you ticked {len(symbols)}.")
    cap = acct["settings"]["sector_cap"]
    sector_n: dict[str, int] = {}
    members: dict[str, list[str]] = {}
    for t in open_trades(conn, acct["id"]):
        if t["origin"] == "system" and t["sector"]:
            sector_n[t["sector"]] = sector_n.get(t["sector"], 0) + 1
            members.setdefault(t["sector"], []).append(f"{t['symbol']} (held)")
    for s in symbols:
        sec = top[s]["sector"]
        if sec:
            sector_n[sec] = sector_n.get(sec, 0) + 1
            members.setdefault(sec, []).append(s)
            if sector_n[sec] > cap:
                raise Invalid(
                    f"That would put {sector_n[sec]} open stocks in {_sector_label(conn, market, s, sec)}: "
                    f"{', '.join(members[sec])}. The limit is {cap} per sector; tick fewer of them, or raise "
                    "\"Max open stocks per sector\" in the settings at the bottom of the Trades page."
                )
    rec = {
        "at": now.isoformat(timespec="seconds"),
        "symbols": symbols,
        "after_open": now >= row["locked_at"],
    }
    conn.execute(
        "UPDATE buy_days SET chosen = chosen || %s::jsonb WHERE id = %s", (_j([rec]), buy_day_id)
    )
    conn.commit()
    return buy_day_view(conn, market, buy_day_id, now=now)


# ----------------------------------------------------------------------------- fills
def _lot_state_adjusted(fills: list[dict]) -> dict:
    """The same numbers for a trade the owner has updated to the broker's figures ("adjust" fills). Fills are applied in the order they were
    entered: a buy adds shares at its price, a sell takes shares out at the running average (realised P&L is against that average), and an
    update sets the total quantity and average (no P&L, no cash). Without an update `_lot_state` keeps its original formulas."""
    qty = cost = val = bfee = sfee = sq = realised = last_avg = 0.0  # cost includes buy fees; val is price only
    for f in sorted(fills, key=lambda x: x["id"]):
        q, p, fee = float(f["qty"]), float(f["price"]), float(f["fees"])
        if f["side"] == "buy":
            qty += q
            cost += q * p + fee
            val += q * p
            bfee += fee
        elif f["side"] == "sell":
            ac, av = (cost / qty, val / qty) if qty > 1e-9 else (0.0, 0.0)
            realised += q * p - fee - q * ac
            cost -= q * ac
            val -= q * av
            qty -= q
            sq += q
            sfee += fee
        else:  # adjust: the broker's total quantity and average price
            qty, cost, val = q, q * p, q * p
        if qty > 1e-9:
            last_avg = val / qty
    return {"qty_bought": qty + sq, "qty_sold": sq, "qty_open": round(qty, 6), "entry_avg": last_avg, "realised": realised,
            "buy_fees": bfee, "sell_fees": sfee}  # fmt: skip


def _lot_state(fills: list[dict]) -> dict:
    """Quantities, average buy price and realised P&L (after fees) from a trade's live fills."""
    if any(f["side"] == "adjust" for f in fills):
        return _lot_state_adjusted(fills)
    bq = sum(f["qty"] for f in fills if f["side"] == "buy")
    bval = sum(f["qty"] * f["price"] for f in fills if f["side"] == "buy")
    bfee = sum(f["fees"] for f in fills if f["side"] == "buy")
    sq = sum(f["qty"] for f in fills if f["side"] == "sell")
    sval = sum(f["qty"] * f["price"] for f in fills if f["side"] == "sell")
    sfee = sum(f["fees"] for f in fills if f["side"] == "sell")
    avg = bval / bq if bq else 0.0
    cost_avg = (bval + bfee) / bq if bq else 0.0
    return {"qty_bought": bq, "qty_sold": sq, "qty_open": round(bq - sq, 6), "entry_avg": avg,
            "realised": sval - sfee - sq * cost_avg, "buy_fees": bfee, "sell_fees": sfee}  # fmt: skip


def trade_fills(conn, trade_id: int, with_deleted: bool = False) -> list[dict]:
    paper.float_numeric(conn)
    cols = (
        "id",
        "trade_id",
        "side",
        "filled_at",
        "qty",
        "price",
        "fees",
        "fees_detail",
        "source",
        "advice_id",
        "deleted_at",
        "adjust",
    )
    rows = conn.execute(
        f"SELECT {', '.join(cols)} FROM fills WHERE trade_id = %s {'' if with_deleted else 'AND deleted_at IS NULL'} "
        "ORDER BY filled_at, id", (trade_id,)).fetchall()  # fmt: skip
    return [dict(zip(cols, r, strict=True)) for r in rows]


def rebuild_trade(conn, trade_id: int) -> dict:
    """Recomputes a trade from its live fills (after a fill was added, edited or removed)."""
    t = conn.execute(
        "SELECT account_id, opened_on FROM trades WHERE id = %s", (trade_id,)
    ).fetchone()
    market = conn.execute("SELECT market FROM trade_accounts WHERE id = %s", (t[0],)).fetchone()[0]
    fills = trade_fills(conn, trade_id)
    st = _lot_state(fills)
    if not any(f["side"] in ("buy", "adjust") for f in fills):
        conn.execute("UPDATE trades SET status = 'closed', qty_open = 0, qty_bought = 0, closed_on = opened_on, "
                     "realised_pnl = 0, notes = coalesce(notes, '') || ' (all fills removed)' WHERE id = %s", (trade_id,))  # fmt: skip
        return st
    first_buy = min(f["filled_at"] for f in fills if f["side"] in ("buy", "adjust"))
    last = max(f["filled_at"] for f in fills)
    closed = st["qty_open"] <= 1e-9
    conn.execute(
        "UPDATE trades SET entry_avg = %s, qty_bought = %s, qty_open = %s, opened_on = %s, status = %s, closed_on = %s, "
        "realised_pnl = %s, adjusted = %s WHERE id = %s",
        (st["entry_avg"], st["qty_bought"], max(0.0, st["qty_open"]), local_date(market, first_buy),
         "closed" if closed else "open", local_date(market, last) if closed else None, st["realised"],
         any(f["side"] == "adjust" for f in fills), trade_id))  # fmt: skip
    return st


def _fill_fees(conn, market: str, acct: dict, side: str, qty: float, price: float, filled_at: dt.datetime,
               symbol: str, exclude_fill: int | None = None) -> dict:  # fmt: skip
    new_day = True
    if side == "sell":
        day = local_date(market, filled_at)
        for (ts, fid) in conn.execute(
            "SELECT f.filled_at, f.id FROM fills f JOIN trades t ON t.id = f.trade_id WHERE t.account_id = %s AND t.symbol = %s "
            "AND f.side = 'sell' AND f.deleted_at IS NULL", (acct["id"], symbol)):  # fmt: skip
            if fid != exclude_fill and local_date(market, ts) == day:
                new_day = False
    ccfg = costs.load_config()
    return costs.fee(
        ccfg, costs.model_for(market, acct["settings"], ccfg), side, qty, price, new_day
    )


def sizing_check(conn, acct: dict, market: str, cost: float, new_outlay: float) -> dict:
    """How big a buy is against the slot and the money put in. `cost` = what the position cost in all (earlier fills of the day
    included); `new_outlay` = cash leaving the account with this fill (price x quantity + fees)."""
    slot, tol = float(acct["slot_size"]), sizing_tolerance()
    cash = sum(e["amount"] for e in cash_events(conn, market))
    ratio = cost / slot if slot else 0.0
    cash_after = cash - new_outlay
    return {"slot": slot, "tolerance": tol, "cost": round(cost, 2), "ratio": round(ratio, 4), "over_slot": ratio > tol + 1e-9,
            "over_budget": cash_after < -1e-6, "cash_after": round(cash_after, 2)}  # fmt: skip


def record_fill(conn, market: str, *, symbol: str, side: str, qty: float, price: float, filled_at: dt.datetime | None = None,
                fees: float | None = None, origin: str | None = None, buy_day_id: int | None = None,
                thesis: str | None = None, advice_id: int | None = None, confirm_over: bool = False,
                force: bool = False, now: dt.datetime | None = None, source: str = "manual",
                size_reason: str | None = None, commit: bool = True) -> dict:  # fmt: skip
    """A buy or sell the owner made at the broker. Buys open a trade (or add a partial fill to today's);
    a sell reduces an open trade. Fees default to the broker cost model and stay editable."""
    paper.float_numeric(conn)
    acct = need_account(conn, market)
    side = side.lower()
    symbol = symbol.upper().strip()
    qty, price = float(qty), float(price)
    if side not in ("buy", "sell"):
        raise Invalid("Side must be buy or sell.")
    if qty <= 0 or price <= 0:
        raise Invalid("Quantity and price must be positive.")
    if market == "IN" and abs(qty - round(qty)) > 1e-9:
        raise Invalid("Indian shares are bought and sold whole.")
    if not conn.execute(
        "SELECT 1 FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)
    ).fetchone():
        raise NotFound(f"No stock called {symbol}.")
    now = now or paper.now_utc()
    filled_at = filled_at or now
    if filled_at.tzinfo is None:
        filled_at = filled_at.replace(tzinfo=_tz(market))
    day = local_date(market, filled_at)
    open_t = conn.execute("SELECT id, opened_on, qty_open, origin, entry_avg * qty_bought, sizing, adjusted FROM trades WHERE account_id = %s AND symbol = %s AND status = 'open'",
                          (acct["id"], symbol)).fetchone()  # fmt: skip
    if side == "buy":
        if not force and (acct["settings"].get("paused") or guardrail(conn, acct)["paused"]):
            raise Paused("Buying is paused for this account (it is far under what was put in).")
        if open_t and open_t[1] != day:
            raise Invalid(
                f"{symbol} is already held; this test doesn't add to a position (only partial fills on the day)."
            )
        if not open_t:
            slots = slots_status(conn, acct)
            if slots["free"] <= 0 and not confirm_over:
                raise NoSlot(f"All {slots['total']} slots are used: this would make it {slots['used'] + 1}/{slots['total']}. Confirm to go over.")  # fmt: skip
    else:
        if not open_t:
            raise Invalid(f"No open {symbol} position to sell.")
        if qty > float(open_t[2]) + 1e-9:
            raise Invalid(f"Only {float(open_t[2]):g} of {symbol} is open.")
    fee_est = _fill_fees(conn, market, acct, side, qty, price, filled_at, symbol)
    fee_total = float(fees) if fees is not None else fee_est["total"]
    detail = fee_est["detail"] | {
        "estimated": fees is None,
        "model": fee_est["model"],
        "costs_version": fee_est["version"],
    }
    sizing = None
    if side == "buy" and not (open_t and open_t[6]):  # equal, small positions (focus plan section 5): a big or over-budget buy needs a stored reason
        sizing = sizing_check(conn, acct, market, float(open_t[4] if open_t else 0) + qty * price, qty * price + fee_total)
        reason = (size_reason or "").strip() or ((open_t[5] or {}).get("reason") if open_t else None)
        if (sizing["over_slot"] or sizing["over_budget"]) and not reason:
            what = []
            if sizing["over_slot"]:
                what.append(f"{symbol} would cost {sizing['cost']:,.0f}, {sizing['ratio']:.2f} times the {sizing['slot']:,.0f} slot (the limit is {sizing['tolerance']:g})")
            if sizing["over_budget"]:
                what.append(f"it would take cash to {sizing['cash_after']:,.0f}, more than the money put in")
            msg = "; ".join(what)
            raise Oversize(msg[0].upper() + msg[1:] + ". Give a reason to record it.")
        sizing |= {"reason": reason if (sizing["over_slot"] or sizing["over_budget"]) else None}
    if open_t:
        trade_id = open_t[0]
        if sizing is not None:
            conn.execute("UPDATE trades SET sizing = %s::jsonb WHERE id = %s", (_j(sizing), trade_id))
    else:
        if origin is None:
            origin = _origin_for(conn, acct, symbol, day, buy_day_id)
        xcfg = exits.load_config(market=market)
        signal = previous_session(conn, market, day)
        lv = entry_levels(conn, market, symbol, price, signal, xcfg)
        if lv is None:
            raise Invalid(f"Not enough price history for {symbol} to set stop and target levels.")
        trade_id = conn.execute(
            "INSERT INTO trades (account_id, symbol, origin, buy_day_id, opened_on, entry_avg, qty_bought, qty_open, levels, "
            "exit_plan_version, sector, thesis, sizing) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s::jsonb) RETURNING id",
            (acct["id"], symbol, origin, buy_day_id, day, price, qty, qty, _j(lv), xcfg["version"],
             sector_of(conn, market, symbol), thesis, _j(sizing))).fetchone()[0]  # fmt: skip
    fid = conn.execute(
        "INSERT INTO fills (trade_id, side, filled_at, qty, price, fees, fees_detail, source, advice_id) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s) RETURNING id",
        (trade_id, side, filled_at, qty, price, fee_total, _j(detail), source, advice_id)).fetchone()[0]  # fmt: skip
    audit(conn, "fills", fid, "*", None, _j({"trade": trade_id, "side": side, "qty": qty, "price": price, "fees": fee_total,
                                             "at": filled_at}))  # fmt: skip
    if sizing and (sizing["over_slot"] or sizing["over_budget"]):
        audit(conn, "trades", trade_id, "sizing", None, _j(sizing), sizing["reason"])
    rebuild_trade(conn, trade_id)
    if advice_id:
        from . import trade_advice

        trade_advice.record_fill_result(conn, advice_id, fid, qty, now)
    if commit:
        conn.commit()
    return trade_view(conn, market, trade_id)


def _origin_for(conn, acct: dict, symbol: str, day: dt.date, buy_day_id: int | None) -> str:
    """'system' when the owner chose this stock on that day's buy day, else 'mine'."""
    if buy_day_id is not None:
        return "system"
    bd = buy_day_row(conn, acct["id"], day)
    if bd and bd["chosen"] and symbol in bd["chosen"][-1]["symbols"]:
        return "system"
    return "mine"


def edit_fill(conn, market: str, fill_id: int, changes: dict, reason: str | None = None) -> dict:
    """Corrects a fill (quantity, price, fees, time). Each changed field gets an audit row."""
    acct = need_account(conn, market)
    paper.float_numeric(conn)
    r = conn.execute(
        "SELECT f.trade_id, f.qty, f.price, f.fees, f.filled_at, f.deleted_at, f.source, f.side FROM fills f JOIN trades t ON t.id = f.trade_id "
        "WHERE f.id = %s AND t.account_id = %s", (fill_id, acct["id"])).fetchone()  # fmt: skip
    if r is None:
        raise NotFound("No such fill.")
    if r[5] is not None:
        raise Invalid("That fill was removed.")
    if r[7] == "adjust":
        raise Invalid("An update can't be edited. Undo it and enter the right numbers.")
    if r[6] == "move":
        raise Invalid(MOVE_FILL_MSG)
    old = {"qty": r[1], "price": r[2], "fees": r[3], "filled_at": r[4]}
    new = dict(old)
    for k, v in changes.items():
        if k not in old:
            raise Invalid(f"Can't change {k}.")
        if v is None:
            continue
        new[k] = (
            float(v) if k != "filled_at" else (v if v.tzinfo else v.replace(tzinfo=_tz(market)))
        )
    if new["qty"] <= 0 or new["price"] <= 0 or new["fees"] < 0:
        raise Invalid("Quantity and price must be positive.")
    if market == "IN" and abs(new["qty"] - round(new["qty"])) > 1e-9:
        raise Invalid("Indian shares are bought and sold whole.")
    for k, before in old.items():
        if new[k] != before:
            audit(conn, "fills", fill_id, k, before, new[k], reason)
    conn.execute("UPDATE fills SET qty = %s, price = %s, fees = %s, filled_at = %s, "
                 "fees_detail = fees_detail || %s::jsonb WHERE id = %s",
                 (new["qty"], new["price"], new["fees"], new["filled_at"],
                  _j({"estimated": False} if new["fees"] != old["fees"] else {}), fill_id))  # fmt: skip
    st = _lot_state(trade_fills(conn, r[0]))
    if st["qty_open"] < -1e-9:
        conn.rollback()
        raise Invalid("After that change more would be sold than was bought.")
    rebuild_trade(conn, r[0])
    conn.commit()
    return trade_view(conn, market, r[0])


def delete_fill(conn, market: str, fill_id: int, reason: str | None = None) -> dict:
    acct = need_account(conn, market)
    r = conn.execute("SELECT f.trade_id, f.side, f.deleted_at, f.source FROM fills f JOIN trades t ON t.id = f.trade_id "
                     "WHERE f.id = %s AND t.account_id = %s", (fill_id, acct["id"])).fetchone()  # fmt: skip
    if r is None:
        raise NotFound("No such fill.")
    if r[2] is not None:
        raise Invalid("That fill was already removed.")
    if r[3] == "move":
        raise Invalid(MOVE_FILL_MSG)
    conn.execute("UPDATE fills SET deleted_at = now() WHERE id = %s", (fill_id,))
    st = _lot_state(trade_fills(conn, r[0]))
    if st["qty_open"] < -1e-9:
        conn.rollback()
        raise Invalid(
            "Removing that buy would leave more sold than bought. Remove the later sells first."
            if r[1] != "adjust" else "Undoing that update would leave more sold than held. Remove the later sells first.")  # fmt: skip
    audit(conn, "fills", fill_id, "deleted_at", None, "deleted", reason)
    rebuild_trade(conn, r[0])
    if r[1] == "adjust":  # an undone update gives back the previous quantity and average (the fills decide) and the previous ladder
        conn.execute("UPDATE position_adjustments SET undone_at = now() WHERE fill_id = %s AND undone_at IS NULL", (fill_id,))
        if not any(f["side"] == "adjust" for f in trade_fills(conn, r[0])):
            before = (conn.execute("SELECT adjust FROM fills WHERE id = %s", (fill_id,)).fetchone()[0] or {}).get("levels_before")
            if before:
                conn.execute("UPDATE trades SET levels = %s::jsonb WHERE id = %s", (_j(before), r[0]))
    conn.commit()
    return trade_view(conn, market, r[0])


def undo_last_fill(conn, market: str) -> dict:
    """Removes the most recently entered live fill (with its audit row)."""
    acct = need_account(conn, market)
    r = conn.execute("SELECT f.id FROM fills f JOIN trades t ON t.id = f.trade_id WHERE t.account_id = %s "
                     "AND f.deleted_at IS NULL AND f.source <> 'move' ORDER BY f.created_at DESC, f.id DESC LIMIT 1", (acct["id"],)).fetchone()  # fmt: skip
    if r is None:
        raise NotFound("There is no fill to undo.")
    return delete_fill(conn, market, r[0], "undo")


def adjust_trade(conn, market: str, trade_id: int, *, qty: float, avg: float, note: str | None = None, by: str = "owner",
                 now: dt.datetime | None = None, commit: bool = True) -> dict:  # fmt: skip
    """"Update": set an open Trades position to the broker's total quantity and average price. An adjustment, not a trade: stored as a fill of
    side 'adjust' (old and new numbers, note, who, when), so cash, the record, realised P&L, the tax view and the sizing rules never see it.
    The stop / target ladder is recomputed on the new average (the old one is kept for the undo). Undo last fill removes it again."""
    paper.float_numeric(conn)
    acct = need_account(conn, market)
    qty, avg = float(qty), float(avg)
    if qty <= 0 or avg <= 0:
        raise Invalid("Quantity and average price must be more than zero. To close the position, record a sale.")
    if market == "IN" and abs(qty - round(qty)) > 1e-9:
        raise Invalid("Indian shares are held whole.")
    r = conn.execute("SELECT symbol, status, entry_avg, qty_open, levels, opened_on FROM trades WHERE id = %s AND account_id = %s", (trade_id, acct["id"])).fetchone()
    if r is None:
        raise NotFound("No such position.")
    symbol, status, old_avg, old_qty, levels, opened_on = r[0], r[1], float(r[2]), float(r[3]), r[4], r[5]
    if status != "open":
        raise Invalid(f"{symbol} is closed. Record a purchase to open it again.")
    if abs(qty - old_qty) <= 1e-9 and abs(avg - old_avg) <= max(0.005, avg * 1e-6):
        raise Invalid(f"Those are already the numbers on file for {symbol}.")
    now = now or paper.now_utc()
    xcfg = exits.load_config(market=market)
    new_levels = entry_levels(conn, market, symbol, avg, previous_session(conn, market, opened_on), xcfg) or levels
    adj = {"old_qty": old_qty, "old_avg": old_avg, "new_qty": qty, "new_avg": avg, "note": (note or "").strip() or None, "by": by,
           "levels_before": levels}  # fmt: skip
    fid = conn.execute("INSERT INTO fills (trade_id, side, filled_at, qty, price, fees, fees_detail, source, adjust) "
                       "VALUES (%s,'adjust',%s,%s,%s,0,'{}'::jsonb,'manual',%s::jsonb) RETURNING id", (trade_id, now, qty, avg, _j(adj))).fetchone()[0]  # fmt: skip
    audit(conn, "fills", fid, "*", None, _j({"trade": trade_id, "side": "adjust", "qty": qty, "avg": avg, "was": [old_qty, old_avg], "by": by}), adj["note"])
    conn.execute("UPDATE trades SET levels = %s::jsonb WHERE id = %s", (_j(new_levels), trade_id))
    rebuild_trade(conn, trade_id)
    aid = conn.execute("INSERT INTO position_adjustments (market, kind, trade_id, fill_id, symbol, old_qty, old_avg, new_qty, new_avg, note, made_by, at) "
                       "VALUES (%s,'trade',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                       (market, trade_id, fid, symbol, old_qty, old_avg, qty, avg, adj["note"], by, now)).fetchone()[0]  # fmt: skip
    if commit:
        conn.commit()
    return trade_view(conn, market, trade_id) | {"adjustment_id": aid, "fill_id": fid}


def trade_view(conn, market: str, trade_id: int) -> dict:
    paper.float_numeric(conn)
    cols = (
        "id",
        "account_id",
        "symbol",
        "origin",
        "buy_day_id",
        "opened_on",
        "entry_avg",
        "qty_bought",
        "qty_open",
        "levels",
        "exit_plan_version",
        "sector",
        "status",
        "closed_on",
        "realised_pnl",
        "thesis",
        "notes",
        "sizing",
        "moved_to_holding_id",
        "adjusted",
    )
    r = conn.execute(f"SELECT {', '.join(cols)} FROM trades WHERE id = %s", (trade_id,)).fetchone()
    if r is None:
        raise NotFound("No such trade.")
    t = dict(zip(cols, r, strict=True))
    t["market"] = market
    t["fills"] = trade_fills(conn, trade_id)
    return t


def update_trade(
    conn, market: str, trade_id: int, *, thesis: str | None = None, notes: str | None = None
) -> dict:
    acct = need_account(conn, market)
    t = conn.execute(
        "SELECT thesis, notes FROM trades WHERE id = %s AND account_id = %s", (trade_id, acct["id"])
    ).fetchone()
    if t is None:
        raise NotFound("No such trade.")
    for k, v, old in (("thesis", thesis, t[0]), ("notes", notes, t[1])):
        if v is not None and v != old:
            conn.execute(f"UPDATE trades SET {k} = %s WHERE id = %s", (v, trade_id))
            audit(conn, "trades", trade_id, k, old, v)
    conn.commit()
    return trade_view(conn, market, trade_id)


def add_journal(conn, market: str, trade_id: int, note: str, tag: str | None = None) -> int:
    acct = need_account(conn, market)
    if not conn.execute(
        "SELECT 1 FROM trades WHERE id = %s AND account_id = %s", (trade_id, acct["id"])
    ).fetchone():
        raise NotFound("No such trade.")
    if tag not in (None, "plan", "fear", "greed", "fomo"):
        raise Invalid("Tag must be plan, fear, greed or fomo.")
    if not note.strip():
        raise Invalid("Write a note.")
    jid = conn.execute("INSERT INTO trade_journal (trade_id, note, tag) VALUES (%s,%s,%s) RETURNING id",
                       (trade_id, note.strip(), tag)).fetchone()[0]  # fmt: skip
    conn.commit()
    return jid


# ----------------------------------------------------------------------------- cash and equity
def cash_events(conn, market: str) -> list[dict]:
    """Every cash movement, oldest first: manual rows plus buys, sells and their fees from the fills."""
    paper.float_numeric(conn)
    acct = need_account(conn, market)
    ev = []
    for lid, d, kind, amt, fx, note, eod, basis in conn.execute(
        "SELECT id, entry_date, kind, amount, fx_rate, note, end_of_day, basis FROM cash_ledger WHERE account_id = %s AND deleted_at IS NULL "
        "ORDER BY entry_date, id", (acct["id"],)):  # fmt: skip
        ev.append({"date": d, "kind": kind, "amount": float(amt), "fx_rate": fx and float(fx), "note": note,
                   "ledger_id": lid, "flow": kind in ("deposit", "withdrawal", "adjustment"), "eod": bool(eod),
                   "basis": basis and float(basis)})  # fmt: skip
    for fid, tid, sym, side, ts, qty, price, fees, source, t_avg, adj in conn.execute(
        "SELECT f.id, t.id, t.symbol, f.side, f.filled_at, f.qty, f.price, f.fees, f.source, t.entry_avg, f.adjust FROM fills f JOIN trades t ON t.id = f.trade_id "
        "WHERE t.account_id = %s AND f.deleted_at IS NULL ORDER BY f.filled_at, f.id", (acct["id"],)):  # fmt: skip
        d = local_date(market, ts)
        if side == "adjust":  # the owner set the position to the broker's numbers: no cash moves; the ledger shows it as an adjustment
            a = adj or {}
            ev.append({"date": d, "kind": "adjust", "amount": 0.0, "symbol": sym, "fill_id": fid, "trade_id": tid, "flow": False, "adjust": True,
                       "shares": float(a.get("new_qty", qty)) - float(a.get("old_qty", qty)),
                       "note": f"{sym} set to {float(qty):g} @ {float(price):g} (was {float(a.get('old_qty', 0)):g} @ {float(a.get('old_avg', 0)):g})"
                               + (f": {a['note']}" if a.get("note") else "")})  # fmt: skip
            continue
        gross = float(qty) * float(price)
        ev.append({"date": d, "kind": side, "amount": -gross if side == "buy" else gross, "symbol": sym, "fill_id": fid,
                   "trade_id": tid, "flow": False, "note": f"{side} {float(qty):g} {sym} @ {float(price):g}"})  # fmt: skip
        if fees:
            ev.append({"date": d, "kind": "fee", "amount": -float(fees), "symbol": sym, "fill_id": fid, "trade_id": tid,
                       "flow": False, "note": f"fees on {side} of {sym}"})  # fmt: skip
        if source == "move" and side == "sell" and t_avg is not None:
            # Shares moved out in kind take their market value with them (the withdrawal), but what they cost stays in the test budget:
            # the slot is free and the money that bought them is available again. Without this every move shrank the budget by the
            # cost of the shares and a re-buy overdrew the cash (value and "put in" went negative and tripped the -20% guard).
            # Derived from the move fill, so rows written before this fix are corrected too and nothing needs repairing. Fees stay spent.
            ev.append({"date": d, "kind": "cost_returned", "amount": float(qty) * float(t_avg), "fx_rate": None, "ledger_id": None,
                       "flow": True, "eod": True, "basis": None, "returned": True, "symbol": sym, "trade_id": tid,
                       "note": f"what {sym} cost stays in the test (the shares moved to Existing holdings)"})  # fmt: skip
    ev.sort(key=lambda e: e["date"])
    return ev


_CURVE_CACHE: dict = {}


def account_curve(conn, market: str, upto: dt.date | None = None) -> dict:
    """Daily account value (cash + holdings at the close), net money put in, and the time-weighted index
    (100 at the start; deposits and withdrawals are flows, not profit)."""
    paper.float_numeric(conn)
    acct = need_account(conn, market)
    ev = cash_events(conn, market)
    if not ev:
        return {"days": [], "twr": None}
    upto = upto or paper.last_session(conn, market) or ev[-1]["date"]
    start = ev[0]["date"]
    days = sessions(conn, market, start, max(upto, start))
    if not days:
        return {"days": [], "twr": None}
    pos_ev = []  # (symbol, filled_at, side, qty): an update is the change in shares it made (new total - old total), applied as an in-kind flow
    for sym_, at_, side_, q_, adj_ in conn.execute(
        "SELECT t.symbol, f.filled_at, f.side, f.qty, f.adjust FROM fills f JOIN trades t ON t.id = f.trade_id "
        "WHERE t.account_id = %s AND f.deleted_at IS NULL ORDER BY f.filled_at, f.id", (acct["id"],)).fetchall():  # fmt: skip
        if side_ == "adjust":
            a_ = adj_ or {}
            pos_ev.append((sym_, at_, "adjust", float(a_.get("new_qty", q_)) - float(a_.get("old_qty", q_))))
        else:
            pos_ev.append((sym_, at_, side_, q_))
    symbols = sorted({p[0] for p in pos_ev})
    key = (market, acct["id"], upto, repr(ev), repr(pos_ev))  # the same account, day and history give the same curve (Trades asks for it twice a page)
    if key in _CURVE_CACHE:
        return copy.deepcopy(_CURVE_CACHE[key])
    got = load_closes(conn, market, symbols, start - dt.timedelta(days=30), upto, adjust=False)  # one bounded query (it was 2000 bars per stock: ~20 s on HORCRUX)
    closes: dict[str, pd.Series] = {s: got.get(s, pd.Series(dtype=float)) for s in symbols}
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in days])
    px = pd.DataFrame(
        {s: closes[s].reindex(idx.union(closes[s].index)).ffill().reindex(idx) for s in symbols},
        index=idx,
    )
    out, cash, invested, prev_v, level, ei, pi = [], 0.0, 0.0, 0.0, 100.0, 0, 0
    put_in = 0.0  # deposits less withdrawals you made yourself (shares moved out in kind are not money you took out)
    gap = 0.0  # in-kind transfers out: value left minus the cost basis that left (see guardrail)
    pos: dict[str, float] = {}
    for d, ts in zip(days, idx, strict=True):
        flow = eod = 0.0
        while ei < len(ev) and ev[ei]["date"] <= d:
            e = ev[ei]
            cash += e["amount"]
            if e["flow"]:
                if e.get("eod"):  # leaves after the day's move (a move to Existing holdings): that day's return is before it
                    eod += e["amount"]
                    if e.get("basis") is not None:
                        gap += -e["amount"] - e["basis"]
                else:
                    flow += e["amount"]
                    put_in += e["amount"]
                invested += e["amount"]
            ei += 1
        while pi < len(pos_ev) and local_date(market, pos_ev[pi][1]) <= d:
            sym, _, side, q = pos_ev[pi]
            if side == "adjust":  # shares appear or vanish without cash: their value at this close is a flow, not a gain or a loss
                pos[sym] = pos.get(sym, 0.0) + float(q)
                v = float(q) * float(px.at[ts, sym]) if sym in px.columns and pd.notna(px.at[ts, sym]) else 0.0
                eod += v  # at the close, after the day's move: that day's return is measured before it
                invested += v
            else:
                pos[sym] = pos.get(sym, 0.0) + (float(q) if side == "buy" else -float(q))
            pi += 1
        held = sum(
            q * float(px.at[ts, s]) for s, q in pos.items() if q > 1e-9 and pd.notna(px.at[ts, s])
        )
        value = cash + held
        base = prev_v + flow
        before = value - eod  # the value before an end-of-day transfer out
        r = (before / base - 1) if base > 1e-9 and out else 0.0
        level *= 1 + r
        out.append({"date": d, "value": value, "cash": cash, "positions": held, "invested": invested, "put_in": put_in, "flow": flow + eod, "guard_base": invested + gap,
                    "twr": level, "day_change": r if out else 0.0, "day_pnl": before - base if out else 0.0})  # fmt: skip
        prev_v = value
    result = {"days": out, "twr": out[-1]["twr"] / 100 - 1 if out else None}
    _CURVE_CACHE.clear()
    _CURVE_CACHE[key] = copy.deepcopy(result)
    return result


def index_curve(conn, market: str, start: dt.date, end: dt.date) -> pd.Series:
    """The market index close from `start` to `end` (Nifty 50 / S&P 500 via SPY)."""
    name = load_config()["index"][market]
    if market == "IN":
        rows = conn.execute("SELECT trade_date, close FROM index_daily WHERE market = 'IN' AND index_name = %s "
                            "AND trade_date BETWEEN %s AND %s ORDER BY 1", (name, start, end)).fetchall()  # fmt: skip
        return pd.Series({pd.Timestamp(d): float(c) for d, c in rows}, dtype=float)
    b = load_bars(conn, "US", name, end, n=3000)
    s = b["close"] if len(b) else pd.Series(dtype=float)
    return s[s.index >= pd.Timestamp(start)]


def summary(conn, market: str, today: dt.date | None = None) -> dict:
    """The header strip: value, return, cash, slots, guardrail, vs the index."""
    acct = need_account(conn, market)
    curve = account_curve(conn, market, today)
    days = curve["days"]
    slots = slots_status(conn, acct)
    gr = guardrail(conn, acct, today)
    out = {"market": market, "currency": acct["currency"], "broker": acct["broker"], "slots": slots,
           "slot_size": acct["slot_size"], "start_capital": acct["start_capital"], "guardrail": gr,
           "settings": acct["settings"], "value": None, "cash": None, "twr": None, "day_change": None,
           "day_pnl": None, "vs_index": None, "invested": None, "put_in": None}  # fmt: skip
    if not days:  # opened on a weekend / before the first session: only the money put in so far
        ev = cash_events(conn, market)
        if ev:
            cash = sum(e["amount"] for e in ev)
            out |= {"value": cash, "cash": cash, "invested": sum(e["amount"] for e in ev if e["flow"]),
                    "put_in": sum(e["amount"] for e in ev if e["flow"] and not e.get("eod")), "twr": 0.0,
                    "day_change": 0.0, "day_pnl": 0.0, "as_of": ev[-1]["date"]}  # fmt: skip
    if days:
        last = days[-1]
        out |= {"value": last["value"], "cash": last["cash"], "invested": last["invested"], "put_in": last["put_in"], "twr": curve["twr"],
                "day_change": last["day_change"], "day_pnl": last["day_pnl"], "as_of": last["date"]}  # fmt: skip
        ix = index_curve(conn, market, days[0]["date"], days[-1]["date"])
        if len(ix) > 1:
            out["vs_index"] = {
                "index": float(ix.iloc[-1] / ix.iloc[0] - 1),
                "name": load_config()["index"][market],
            }
    return out
