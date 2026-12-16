"""The "Jineeei trades" paper account (TASK 3): ONE function, `account(conn, market, as_of)`, says what the account holds and is worth. The guard, the
brief, the panel, the Telegram lines and the tests all read it, so they cannot disagree.

Paper only, fake money, no broker: nothing here talks to anything but the database.

Source of truth = `manager_fills` (units and price of every fill) + `manager_ledger` (every money movement, with the cash after it: initial_credit, buy,
sell, fee, dividend, split_adjust, correction). `account()` replays them in order (day by day: splits, then dividends, then the day's fills), FIFO.
`manager_lots` and `manager_equity_daily` are written from that same replay (`sync`), never read back by it.

Units: India trades whole shares; the US is fractional to 4 decimals (config [book]). A buy gives a money budget (fees included); the fill turns it
into units at a price taken from stored bars or the live feed, never from the model. Cost of a lot includes its buy fee; a sell's realised result is
proceeds - fees - the FIFO cost of the lots it used."""

from __future__ import annotations

import datetime as dt
import json
import math
from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

from ..research import costs, paper
from . import config as mcfg

CUR = {"IN": "INR", "US": "USD"}
TZ = {"IN": "Asia/Kolkata", "US": "America/New_York"}
KINDS = ("manager", "shadow", "control")  # the accounts that are settled nightly, compared and judged
TEST = "test"  # the simulated test account (a Replay run): never compared, judged, exported or sent to Telegram (it IS marked to market by the settle)
SETTLED = KINDS + (TEST,)  # settled every night: the simulated test is marked to market and its plan exits applied too, but it is never compared or judged
OVERRIDE = "owner_override"  # the exit_reason of a trade the owner closed by hand: scored on its own row, left out of the model's record and the verdict
FLOW_KINDS = ("initial_credit", "deposit", "withdrawal")  # money that crosses the account's border: not performance
EPS = 1e-9


def _j(x) -> str:
    return json.dumps(x, default=str, allow_nan=False)


def r4(x: float) -> float:
    return round(float(x) + 0.0, 4)


# ----------------------------------------------------------------------------- units, fees, sizing
def step(market: str, cfg: dict | None = None) -> float:
    """The smallest tradable amount: 1 share in India, 0.0001 in the US."""
    if market == "IN":
        return 1.0
    return 10.0 ** -int((cfg or mcfg.load())["book"]["us_units_dp"])


def floor_units(x: float, market: str, cfg: dict | None = None) -> float:
    s = step(market, cfg)
    return round(math.floor(max(x, 0.0) / s + 1e-9) * s, 4)


def cost_model(market: str) -> tuple[dict, str]:
    c = costs.load_config()
    return c, costs.model_for(market, None, c)


def fee_for(market: str, side: str, units: float, price: float, new_sell_day: bool = True) -> dict:
    """The costs of one fill from config/costs.toml (Groww delivery for India, INDmoney Global for the US): {total, detail}."""
    c, model = cost_model(market)
    f = costs.fee(c, model, side, units, price, new_sell_day)
    return {"total": r4(f["total"]), "detail": f["detail"], "model": model}


def size_buy(market: str, money: float, price: float, cfg: dict | None = None) -> tuple[float, dict]:
    """The most units whose cost (units x price + fees) fits in `money`: (units, fee). (0, {}) when not even one step fits."""
    if price <= 0 or money <= 0:
        return 0.0, {"total": 0.0, "detail": {}}
    st = step(market, cfg)
    u = floor_units(money / price, market, cfg)
    for _ in range(12):
        if u <= 0:
            break
        f = fee_for(market, "buy", u, price)
        u2 = floor_units((money - f["total"]) / price, market, cfg)
        if u2 >= u - EPS:
            break
        u = u2
    while u > 0 and u * price + fee_for(market, "buy", u, price)["total"] > money + 1e-6:
        u = round(u - st, 4)
    if u <= 0:
        return 0.0, {"total": 0.0, "detail": {}}
    return u, fee_for(market, "buy", u, price)


def local_today(market: str, now: dt.datetime | None = None) -> dt.date:
    return (now or dt.datetime.now(dt.UTC)).astimezone(ZoneInfo(TZ[market])).date()


# ----------------------------------------------------------------------------- the account (read side)
@dataclass
class Lot:
    fill_id: int
    symbol: str
    opened_on: dt.date
    units_orig: float
    units_left: float
    cost_left: float
    fees_paid: float
    closed_on: dt.date | None = None


@dataclass
class Holding:
    symbol: str
    units: float
    cost: float  # what the units still held cost, buy fees included
    last_px: float | None
    value: float
    opened_on: dt.date
    days_held: int
    plan: dict | None = None

    @property
    def avg_cost(self) -> float | None:
        return self.cost / self.units if self.units > EPS else None

    @property
    def unrealised(self) -> float:
        return self.value - self.cost

    @property
    def underwater(self) -> bool:
        a = self.avg_cost
        return bool(a and self.last_px is not None and self.last_px < a - EPS)


@dataclass
class ClosedTrade:
    """One sell fill and what it consumed: the unit of the win rate, profit factor and average hold."""

    fill_id: int
    symbol: str
    opened_on: dt.date
    closed_on: dt.date
    units: float
    cost: float
    net: float  # proceeds after fees
    pnl: float
    pnl_pct: float
    hold_days: int
    exit_reason: str | None = None
    order_id: int | None = None


@dataclass
class Account:
    market: str
    kind: str
    currency: str
    start_capital: float
    as_of: dt.date
    exists: bool
    account_id: int | None
    cash: float
    reserved: float  # money held back for buy orders not yet filled
    holdings: dict[str, Holding] = field(default_factory=dict)
    pending: list[dict] = field(default_factory=list)  # orders accepted or pending as of `as_of`
    realised: float = 0.0
    fees: float = 0.0
    dividends: float = 0.0
    closed: list[ClosedTrade] = field(default_factory=list)
    lots: list[Lot] = field(default_factory=list)
    deposits: float = 0.0
    withdrawals: float = 0.0

    @property
    def available(self) -> float:
        return r4(self.cash - self.reserved)

    @property
    def invested(self) -> float:
        return r4(sum(h.cost for h in self.holdings.values()))

    @property
    def market_value(self) -> float:
        return r4(sum(h.value for h in self.holdings.values()))

    @property
    def unrealised(self) -> float:
        return r4(self.market_value - self.invested)

    @property
    def nav(self) -> float:
        return r4(self.cash + self.market_value)

    @property
    def exposure_pct(self) -> float | None:
        return round(100 * self.market_value / self.nav, 3) if self.nav > 0 else None

    @property
    def net_contributed(self) -> float:
        """The fake money put in: the start money and the deposits, less the withdrawals."""
        return r4(self.start_capital + self.deposits - self.withdrawals)

    @property
    def profit(self) -> float:
        return r4(self.nav - self.net_contributed)

    @property
    def return_pct(self) -> float | None:
        """Profit on the money put in. With deposits or withdrawals the performance figure is the time-weighted return (`twr`), not this."""
        return round(100 * self.profit / self.net_contributed, 3) if self.net_contributed > 0 else None

    def summary(self) -> dict:
        return {"cash": self.cash, "reserved": self.reserved, "available": self.available, "invested": self.invested, "market_value": self.market_value,
                "realised": r4(self.realised), "unrealised": self.unrealised, "nav": self.nav, "exposure_pct": self.exposure_pct, "return_pct": self.return_pct,
                "fees": r4(self.fees), "dividends": r4(self.dividends), "open": len(self.holdings), "deposits": r4(self.deposits),
                "withdrawals": r4(self.withdrawals), "net_contributed": self.net_contributed, "profit": self.profit}


ROW_COLS = ("id", "currency", "start_capital", "started_on", "processed_to", "warnings", "name", "model", "schedule", "guardrails", "mode", "status", "simulated", "mute")


def account_row(conn, market: str, kind: str = "manager") -> dict | None:
    paper.float_numeric(conn)
    r = conn.execute(f"SELECT {', '.join(ROW_COLS)} FROM manager_accounts WHERE market = %s AND kind = %s", (market, kind)).fetchone()
    return dict(zip(ROW_COLS, r, strict=True)) if r else None


def first_fill_date(conn, account_id: int) -> dt.date | None:
    """The day of the account's first fill (the fill session): where the index comparison starts from."""
    r = conn.execute("SELECT min(trade_date) FROM manager_fills WHERE account_id = %s", (account_id,)).fetchone()
    return r[0] if r else None


def price_on(conn, market: str, symbol: str, as_of: dt.date) -> float | None:
    """The close on `as_of` or the last one before it (raw, as stored: a split is applied to the units, not to the old prices)."""
    r = conn.execute("SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND i.symbol = %s AND o.trade_date <= %s "
                     "AND o.close IS NOT NULL ORDER BY o.trade_date DESC, (i.series = 'EQ') DESC LIMIT 1", (market, symbol, as_of)).fetchone()
    return float(r[0]) if r else None


class Sessions:
    """Counts a market's trading SESSIONS (weekends and exchange holidays do not count): the one unit "days held" and "max hold" are both measured in.
    `between(a, b)` is how many sessions fall after `a` up to and including `b`: a stock filled on Friday 4 Dec is held 0 sessions until Monday's close and 1 after it."""

    def __init__(self, conn, market: str, start: dt.date | None, end: dt.date | None):
        from ..calendars import expected_sessions

        self.days: list[dt.date] = []
        if conn is not None and start is not None and end is not None and end >= start:
            try:
                self.days = sorted(expected_sessions(conn, market, start, end))
            except Exception:  # noqa: BLE001 - a calendar that cannot be read falls back to weekdays below
                self.days = []
        self.market, self.start, self.end = market, start, end

    def between(self, a: dt.date, b: dt.date) -> int:
        if b <= a:
            return 0
        if self.days and self.start is not None and self.end is not None and a >= self.start and b <= self.end:
            return bisect_right(self.days, b) - bisect_right(self.days, a)
        # outside the window we loaded (or no calendar): count the weekdays, the closest honest fallback
        n, d = 0, a + dt.timedelta(days=1)
        while d <= b:
            n += d.weekday() < 5
            d += dt.timedelta(days=1)
        return n


def replay(fills: list[dict], events: list[dict], days=None) -> tuple[list[Lot], list[ClosedTrade], float]:
    """FIFO replay. fills: {id, trade_date, symbol, side, units, price, gross, fees, order_id}; events: ledger rows of kind split_adjust (meta.factor) in
    date order. Returns (every lot with its state, the closed trades, realised). A split multiplies the units of the open lots by 1 / factor
    and leaves their cost alone; the day's splits come before the day's fills."""
    items = [(e["trade_date"], 0, e["id"], "split", e) for e in events if e["kind"] == "split_adjust"]
    items += [(f["trade_date"], 1, f["id"], "fill", f) for f in fills]
    items.sort(key=lambda t: t[:3])
    books: dict[str, deque[Lot]] = defaultdict(deque)
    lots: list[Lot] = []
    closed: list[ClosedTrade] = []
    realised = 0.0
    for day, _, _, kind, it in items:
        if kind == "split":
            fac = float((it.get("meta") or {}).get("factor") or 1.0)
            if fac > 0 and abs(fac - 1) > EPS:
                for lot in books[it["symbol"]]:
                    lot.units_orig = r4(lot.units_orig / fac)
                    lot.units_left = r4(lot.units_left / fac)
            continue
        sym = it["symbol"]
        if it["side"] == "buy":
            lot = Lot(it["id"], sym, day, r4(it["units"]), r4(it["units"]), r4(it["gross"] + it["fees"]), r4(it["fees"]))
            lots.append(lot)
            books[sym].append(lot)
            continue
        need = float(it["units"])
        total = float(it["units"])
        cost = 0.0
        first: dt.date | None = None
        weighted_days = 0.0
        dq = books[sym]
        while need > EPS and dq:
            lot = dq[0]
            take = min(need, lot.units_left)
            frac = take / lot.units_left if lot.units_left > EPS else 1.0
            part = lot.cost_left * frac
            cost += part
            lot.cost_left = r4(lot.cost_left - part)
            lot.units_left = r4(lot.units_left - take)
            first = first or lot.opened_on
            weighted_days += (days(lot.opened_on, day) if days else (day - lot.opened_on).days) * take
            need -= take
            if lot.units_left <= EPS:
                lot.units_left, lot.cost_left, lot.closed_on = 0.0, 0.0, day
                dq.popleft()
        sold = total - max(need, 0.0)  # units actually found in lots (a sell of more than is held cannot happen; the engine refuses it)
        share = sold / total if total > EPS else 0.0
        net = (float(it["gross"]) - float(it["fees"])) * share
        pnl = net - cost
        realised += pnl
        closed.append(ClosedTrade(it["id"], sym, first or day, day, r4(sold), r4(cost), r4(net), r4(pnl), round(100 * pnl / cost, 3) if cost > EPS else 0.0,
                                  round(weighted_days / sold) if sold > EPS else 0, it.get("exit_reason"), it.get("order_id")))
    return lots, closed, realised


def account(conn, market: str, as_of: dt.date | None = None, kind: str = "manager", cfg: dict | None = None) -> Account:
    """What the account holds and is worth at the close of `as_of` (default: today). Pending buys reserve cash. An account that has not been
    opened yet (no initial credit) reads as the start capital in cash. Held stocks are valued at the last stored close on or before `as_of`."""
    paper.float_numeric(conn)
    cfg = cfg or mcfg.load()
    as_of = as_of or local_today(market)
    row = account_row(conn, market, kind)
    cap = float(row["start_capital"]) if row else float(cfg["account"]["start_capital"][market])
    cur = row["currency"] if row else CUR[market]
    if row is None:
        return Account(market, kind, cur, cap, as_of, False, None, cap, 0.0)
    aid = row["id"]
    led = conn.execute("SELECT id, trade_date, kind, symbol, amount, balance, meta, fill_id, order_id FROM manager_ledger WHERE account_id = %s AND trade_date <= %s "
                       "ORDER BY trade_date, id", (aid, as_of)).fetchall()
    events = [dict(zip(("id", "trade_date", "kind", "symbol", "amount", "balance", "meta", "fill_id", "order_id"), r, strict=True)) for r in led]
    cash = float(events[-1]["balance"]) if events else 0.0
    fills = [dict(zip(("id", "trade_date", "symbol", "side", "units", "price", "gross", "fees", "order_id", "exit_reason"), r, strict=True)) for r in conn.execute(
        "SELECT f.id, f.trade_date, f.symbol, f.side, f.units, f.price, f.gross, f.fees, f.order_id, "
        "COALESCE(o.exit_reason, CASE o.origin WHEN 'manager' THEN 'manager_sell' ELSE 'sell' END) FROM manager_fills f "
        "JOIN manager_exec_orders o ON o.id = f.order_id WHERE f.account_id = %s AND f.trade_date <= %s ORDER BY f.trade_date, f.id", (aid, as_of))]
    first_day = min([f["trade_date"] for f in fills] or [as_of])
    sess = Sessions(conn, market, first_day, as_of)
    lots, closed, realised = replay(fills, events, sess.between)
    last_close = paper.last_session(conn, market)  # a session counts as held only once its close is stored: 0 until Monday's close for a Friday fill
    plans = {p["symbol"]: p for p in plans_open(conn, aid)}
    held: dict[str, list[Lot]] = defaultdict(list)
    for lot in lots:
        if lot.units_left > EPS:
            held[lot.symbol].append(lot)
    holdings: dict[str, Holding] = {}
    for sym, ls in held.items():
        units = r4(sum(x.units_left for x in ls))
        cost = r4(sum(x.cost_left for x in ls))
        px = price_on(conn, market, sym, as_of)
        opened = min(x.opened_on for x in ls)
        holdings[sym] = Holding(sym, units, cost, px, r4(units * px) if px is not None else cost, opened, sess.between(opened, min(as_of, last_close) if last_close else as_of), plans.get(sym))
    pend = [dict(zip(("id", "symbol", "side", "state", "money", "sell_all", "entry_type", "eligible_from", "expires_on", "origin", "accepted_at"), r, strict=True)) for r in conn.execute(
        "SELECT id, symbol, side, state, money, sell_all, entry_type, eligible_from, expires_on, origin, accepted_at FROM manager_exec_orders WHERE account_id = %s "
        "AND accepted_at::date <= %s AND (state IN ('accepted', 'pending') OR resolved_on > %s) ORDER BY id", (aid, as_of, as_of))]
    reserved = r4(sum(float(p["money"] or 0) for p in pend if p["side"] == "buy"))
    return Account(market, kind, cur, cap, as_of, True, aid, r4(cash), reserved, holdings, pend, r4(realised), r4(sum(f["fees"] for f in fills)),
                   r4(sum(float(e["amount"]) for e in events if e["kind"] == "dividend")), closed, lots,
                   r4(sum(float(e["amount"]) for e in events if e["kind"] == "deposit")), r4(-sum(float(e["amount"]) for e in events if e["kind"] == "withdrawal")))


def plans_open(conn, account_id: int) -> list[dict]:
    cols = ("id", "symbol", "state", "target_pct", "stop_pct", "thesis", "max_hold_days", "add_plan", "entry_px", "target_px", "stop_px", "opened_on", "reason", "sources", "run_id")
    return [dict(zip(cols, r, strict=True)) for r in conn.execute(
        f"SELECT {', '.join(cols)} FROM manager_plans WHERE account_id = %s AND state IN ('pending', 'open') ORDER BY id", (account_id,))]


# ----------------------------------------------------------------------------- the account (write side)
def ensure_account(conn, market: str, kind: str = "manager", cfg: dict | None = None, today: dt.date | None = None, start_money: float | None = None,
                   name: str | None = None, model: str | None = None, schedule: str | None = None, guardrails: dict | None = None) -> dict:
    """Opens the account and makes its ONE initial credit (the start money, default config [account] start_capital). Safe to call again: it changes
    nothing. A baseline account starts on the manager's start day with the manager's start money. The test account (kind 'test') is simulated."""
    paper.float_numeric(conn)
    cfg = cfg or mcfg.load()
    row = account_row(conn, market, kind)
    if row:
        return row
    started = today or local_today(market)
    cap = float(start_money) if start_money is not None else float(cfg["account"]["start_capital"][market])
    if kind in ("shadow", "control"):
        m = account_row(conn, market, "manager")
        started = m["started_on"] if m else started
        cap = float(m["start_capital"]) if m else cap
    aid = conn.execute("INSERT INTO manager_accounts (market, kind, currency, start_capital, started_on, name, model, schedule, guardrails, simulated) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s) "
                       "ON CONFLICT (market, kind) DO NOTHING RETURNING id",
                       (market, kind, CUR[market], cap, started, name, model or cfg["run"]["model"], schedule or "daily", _j(guardrails or {}), kind == TEST)).fetchone()
    if aid is None:  # another process opened it first
        conn.rollback()
        return account_row(conn, market, kind)
    post(conn, aid[0], started, "initial_credit", cap, note=f"start money {cap:,.2f} {CUR[market]} (fake money)" + (" - simulated test" if kind == TEST else ""))
    conn.commit()
    return account_row(conn, market, kind)


def ensure_test_account(conn, market: str, cfg: dict | None = None) -> dict:
    """The simulated test account (Replay runs): fake money like the real account's free cash (or the start money when there is none), credited on the last
    stored session so the replay fills are inside its calendar. Thrown away by "Clear simulated test"."""
    row = account_row(conn, market, TEST)
    if row:
        return row
    cfg = cfg or mcfg.load()
    m = account_row(conn, market, "manager")
    cap = account(conn, market, None, "manager", cfg).available if m else float(cfg["account"]["start_capital"][market])
    last = paper.last_session(conn, market)
    return ensure_account(conn, market, TEST, cfg, today=last or local_today(market), start_money=max(cap, 1.0), name="Simulated test", model=(m or {}).get("model"))


# ----------------------------------------------------------------------------- money in and out, and the time-weighted return
def flows(conn, account_id: int, upto: dt.date | None = None) -> list[tuple[dt.date, float]]:
    """(date, amount) of the money that crossed the border: the start money and deposits (+), withdrawals (-), in order."""
    q = "SELECT trade_date, amount FROM manager_ledger WHERE account_id = %s AND kind = ANY(%s)" + (" AND trade_date <= %s" if upto else "") + " ORDER BY trade_date, id"
    return [(d, float(a)) for d, a in conn.execute(q, (account_id, list(FLOW_KINDS)) + ((upto,) if upto else ()))]


def twr_levels(eq: list[dict], fl: list[tuple[dt.date, float]]) -> list[tuple[dt.date, float]]:
    """The time-weighted return as a level (100 = the start): each settled day's growth is NAV / (the day before's NAV + the money that came in or went
    out since), so a deposit is not profit and a withdrawal is not a loss. `eq`: equity rows with date and nav, in date order."""
    out: list[tuple[dt.date, float]] = []
    level, prev_nav, prev_day = 100.0, 0.0, None
    for e in eq:
        d, nav = e["date"], float(e["nav"])
        f = sum(a for fd, a in fl if (prev_day is None or fd > prev_day) and fd <= d)
        base = prev_nav + f
        if base > EPS:
            level *= nav / base
        out.append((d, round(level, 6)))
        prev_nav, prev_day = nav, d
    return out


def twr_pct(eq: list[dict], fl: list[tuple[dt.date, float]]) -> float | None:
    lv = twr_levels(eq, fl)
    return round(lv[-1][1] - 100, 3) if lv else None


def post(conn, account_id: int, day: dt.date, kind: str, amount: float, symbol: str | None = None, fill_id: int | None = None, order_id: int | None = None,
         meta: dict | None = None, note: str | None = None) -> int | None:
    """One ledger row; the balance after it is computed under a lock on the account row, so two writers never interleave. Returns the row id, or None
    when a one-per-key row (initial credit, a dividend or split on a day) already exists."""
    conn.execute("SELECT 1 FROM manager_accounts WHERE id = %s FOR UPDATE", (account_id,))
    last = conn.execute("SELECT balance FROM manager_ledger WHERE account_id = %s ORDER BY id DESC LIMIT 1", (account_id,)).fetchone()
    bal = float(last[0]) if last else 0.0
    r = conn.execute("INSERT INTO manager_ledger (account_id, trade_date, kind, symbol, amount, balance, fill_id, order_id, meta, note) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s) "
                     "ON CONFLICT DO NOTHING RETURNING id", (account_id, day, kind, symbol, r4(amount), r4(bal + amount), fill_id, order_id, _j(meta or {}), note)).fetchone()
    return r[0] if r else None


def correct(conn, market: str, amount: float, note: str, kind: str = "manager", day: dt.date | None = None) -> int | None:
    """The only way to change the money after the fact: a signed `correction` row with a note. (Fills and ledger rows are never edited.)"""
    row = account_row(conn, market, kind)
    if row is None:
        raise ValueError("no account")
    rid = post(conn, row["id"], day or local_today(market), "correction", amount, note=note)
    conn.commit()
    return rid


def record_fill(conn, acct_id: int, market: str, order: dict, day: dt.date, units: float, price: float, source: str = "bar") -> dict:
    """Writes a fill and its ledger rows (the trade, then the fee). A sell's realised result is the FIFO result against the lots as they stand. Returns
    {id, units, price, gross, fees, realised}. `order` is the exec order row (id, symbol, side)."""
    side, sym = order["side"], order["symbol"]
    gross = r4(units * price)
    new_sell_day = True
    if side == "sell":
        new_sell_day = conn.execute("SELECT NOT EXISTS (SELECT 1 FROM manager_fills WHERE account_id = %s AND symbol = %s AND side = 'sell' AND trade_date = %s)", (acct_id, sym, day)).fetchone()[0]
    fee = fee_for(market, side, units, price, new_sell_day)
    realised = None
    if side == "sell":  # FIFO against what is held now, before this fill is stored
        prior = [dict(zip(("id", "trade_date", "symbol", "side", "units", "price", "gross", "fees", "order_id", "exit_reason"), r, strict=True)) for r in conn.execute(
            "SELECT f.id, f.trade_date, f.symbol, f.side, f.units, f.price, f.gross, f.fees, f.order_id, NULL FROM manager_fills f WHERE f.account_id = %s ORDER BY f.trade_date, f.id", (acct_id,))]
        evs = [dict(zip(("id", "trade_date", "kind", "symbol", "meta"), r, strict=True)) for r in conn.execute(
            "SELECT id, trade_date, kind, symbol, meta FROM manager_ledger WHERE account_id = %s AND kind = 'split_adjust' ORDER BY trade_date, id", (acct_id,))]
        probe = prior + [{"id": 2**62, "trade_date": day, "symbol": sym, "side": "sell", "units": units, "price": price, "gross": gross, "fees": fee["total"], "order_id": order["id"], "exit_reason": None}]
        _, closed, _ = replay(probe, evs)
        realised = closed[-1].pnl if closed and closed[-1].fill_id == 2**62 else 0.0
    fid = conn.execute("INSERT INTO manager_fills (account_id, order_id, trade_date, symbol, side, units, price, gross, fees, fee_detail, realised, source) "
                       "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s) RETURNING id",
                       (acct_id, order["id"], day, sym, side, r4(units), r4(price), gross, fee["total"], _j(fee["detail"]), realised, source)).fetchone()[0]
    post(conn, acct_id, day, side, -gross if side == "buy" else gross, sym, fid, order["id"], {"units": r4(units), "price": r4(price)})
    if fee["total"]:
        post(conn, acct_id, day, "fee", -fee["total"], sym, fid, order["id"], fee["detail"], f"{fee['model']} costs")
    return {"id": fid, "units": r4(units), "price": r4(price), "gross": gross, "fees": fee["total"], "realised": realised, "side": side, "symbol": sym}


def sync(conn, market: str, kind: str, days: list[dt.date], cfg: dict | None = None) -> None:
    """Rewrites manager_lots from the replay and stores the end-of-day figures for each of `days` (manager_equity_daily). Both come from account()."""
    row = account_row(conn, market, kind)
    if row is None:
        return
    cfg = cfg or mcfg.load()
    last = account(conn, market, max(days) if days else None, kind, cfg)
    conn.execute("DELETE FROM manager_lots WHERE account_id = %s", (row["id"],))
    for lot in last.lots:
        conn.execute("INSERT INTO manager_lots (account_id, fill_id, symbol, opened_on, units_orig, units_left, cost_left, fees_paid, closed_on) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                     (row["id"], lot.fill_id, lot.symbol, lot.opened_on, lot.units_orig, lot.units_left, lot.cost_left, lot.fees_paid, lot.closed_on))
    for d in days:
        a = account(conn, market, d, kind, cfg)
        conn.execute("INSERT INTO manager_equity_daily (account_id, trade_date, cash, invested, market_value, realised, unrealised, nav, exposure_pct) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                     "ON CONFLICT (account_id, trade_date) DO UPDATE SET cash = EXCLUDED.cash, invested = EXCLUDED.invested, market_value = EXCLUDED.market_value, realised = EXCLUDED.realised, "
                     "unrealised = EXCLUDED.unrealised, nav = EXCLUDED.nav, exposure_pct = EXCLUDED.exposure_pct",
                     (row["id"], d, a.cash, a.invested, a.market_value, r4(a.realised), a.unrealised, a.nav, a.exposure_pct))
    conn.commit()


def equity_curve(conn, market: str, kind: str = "manager") -> list[dict]:
    paper.float_numeric(conn)
    row = account_row(conn, market, kind)
    if row is None:
        return []
    return [dict(zip(("date", "cash", "invested", "market_value", "realised", "unrealised", "nav", "exposure_pct"), r, strict=True)) for r in conn.execute(
        "SELECT trade_date, cash, invested, market_value, realised, unrealised, nav, exposure_pct FROM manager_equity_daily WHERE account_id = %s ORDER BY trade_date", (row["id"],))]


def model_trades(closed) -> list:
    """The closed trades the model made (an owner override is not one of them)."""
    return [t for t in closed if t.exit_reason != OVERRIDE]


def override_trades(closed) -> list:
    return [t for t in closed if t.exit_reason == OVERRIDE]
