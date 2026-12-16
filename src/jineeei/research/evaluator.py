"""Stock Evaluator: a fixed checklist of risks and supports for each recommended stock, a traffic
light and a 0-100 mark. Spec: claude/jineeei-algo-evaluator.md (Project docs).

It warns; it never removes a pick. Every check is red, amber, green, info, support or unknown (missing
data is shown, never counted as passed), with the evidence behind it. Thresholds are in
config/evaluator.toml; every stored evaluation carries the config version.

Phase 1 (this module): checks from data already stored. Not built yet: the owner's review form and
incident notes (C5) and the study of which checks predict outcomes. B5 (profit lifted by other income or
one-offs), B6 (bank core income) and B8 (cash burn) use the quarterly lines stored by the filing parsers
and the SEC cash-flow step; a stock without those lines simply gets no row for them.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import tomllib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import events as events_mod
from . import movers, paper
from . import strong_results as sr

GROUPS = {"A": "Event risk", "B": "Results reaction and quality", "C": "News and incidents",
          "D": "Supply overhang", "E": "Trend and valuation", "F": "Tradability",
          "G": "Where the pick came from", "H": "Supports"}  # fmt: skip
STATUS_ORDER = {"red": 0, "amber": 1, "unknown": 2, "info": 3, "green": 4, "support": 5}
PRICE = re.compile(r"(?:rs\.?|₹|inr)\s*([\d,]+(?:\.\d+)?)", re.IGNORECASE)


def load_config() -> dict:
    with open(CONFIG_DIR / "evaluator.toml", "rb") as f:
        return tomllib.load(f)


def hold_calendar_days(sessions: int) -> int:
    return math.ceil(sessions * 7 / 5)


def chk(cid: str, name: str, status: str, evidence: str, value=None, links: list[dict] | None = None) -> dict:
    return {"id": cid, "group": cid[0], "name": name, "status": status, "evidence": evidence,
            "value": value, "links": links or []}  # fmt: skip


# ----------------------------------------------------------------------------- loading


@dataclass
class Ctx:
    """Everything the checks need about one stock, as of one close."""

    market: str
    symbol: str
    as_of: pd.Timestamp
    hold: int
    px: pd.DataFrame  # index = trade_date; open high low close adj volume turnover prev_close
    filings: pd.DataFrame  # symbol, filing_date, source (every results filing / announced date)
    quarters: pd.DataFrame  # strong_results.quarter_table rows (+ screen columns)
    news: pd.DataFrame
    holding: pd.DataFrame  # period_end, promoter_pct
    actions: pd.DataFrame
    feat: dict
    pool: dict = field(default_factory=dict)
    run: dict = field(default_factory=dict)
    cfg: dict = field(default_factory=dict)
    quality: pd.DataFrame = field(default_factory=pd.DataFrame)  # quarterly other income, one-offs, bank lines
    cash: pd.DataFrame = field(default_factory=pd.DataFrame)  # quarterly operating cash flow, capex, free cash flow
    listing: dict = field(default_factory=dict)  # listed_on, kind
    lockups: pd.DataFrame = field(default_factory=pd.DataFrame)  # unlock_date, kind, estimated (inside the hold, or just passed)
    listing_hit: bool = False  # the IPO-base breakout rule fired in the last 5 sessions

    @property
    def n(self) -> int:
        return len(self.px)

    @property
    def a(self) -> np.ndarray:
        return self.px["adj"].to_numpy(dtype=float)

    @property
    def hold_days(self) -> int:
        return hold_calendar_days(self.hold)


def _frame(rows, cols) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=cols)


def load(conn, market: str, symbols: list[str], as_of: dt.date, hold: int, cfg: dict) -> dict[str, Ctx]:
    """One bounded query set for the whole list (about 18 months of prices, filings, news)."""
    if not symbols:
        return {}
    end = pd.Timestamp(as_of)
    px = _frame(conn.execute(
        """SELECT i.symbol, o.trade_date, o.open, o.high, o.low, o.close, o.adj_close, o.prev_close, o.volume, o.turnover
           FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
           WHERE i.market = %s AND i.symbol = ANY(%s) AND o.trade_date BETWEEN %s AND %s
           ORDER BY i.symbol, o.trade_date""",
        (market, symbols, as_of - dt.timedelta(days=560), as_of)).fetchall(),
        ["symbol", "trade_date", "open", "high", "low", "close", "adj", "prev_close", "volume", "turnover"])  # fmt: skip
    for c in ("open", "high", "low", "close", "adj", "prev_close", "volume", "turnover"):
        px[c] = pd.to_numeric(px[c], errors="coerce")
    px["adj"] = px["adj"].fillna(px["close"])
    px["trade_date"] = pd.to_datetime(px["trade_date"])

    ev = events_mod.load_events(conn, market, as_of - dt.timedelta(days=520), as_of + dt.timedelta(days=100))
    if len(ev):
        ev = ev.loc[ev["symbol"].isin(symbols)]
    filings = movers.results_dates(ev)
    q = _frame(conn.execute(
        "SELECT symbol, period_end, consolidated, revenue, net_profit, available_on, source FROM quarterly_results "
        "WHERE market = %s AND symbol = ANY(%s) AND net_profit IS NOT NULL", (market, symbols)).fetchall(),
        ["symbol", "period_end", "consolidated", "revenue", "net_profit", "available_on", "source"])  # fmt: skip
    for c in ("revenue", "net_profit"):
        q[c] = pd.to_numeric(q[c], errors="coerce")
    qt = sr.quarter_table(q, ev, market)
    if len(qt):
        qt = sr.screen(qt, sr.SParams().resolved(market))
    news = _frame(conn.execute(
        "SELECT symbol, published_at, headline, coalesce(summary, ''), coalesce(url, ''), kind FROM news_items "
        "WHERE market = %s AND symbol = ANY(%s) AND published_at >= %s AND published_at < %s",
        (market, symbols, as_of - dt.timedelta(days=370), as_of + dt.timedelta(days=1))).fetchall(),
        ["symbol", "published_at", "headline", "summary", "url", "kind"])  # fmt: skip
    if len(news):
        news["t"] = pd.to_datetime(news["published_at"], utc=True).dt.tz_localize(None)
    sh = _frame(conn.execute(
        "SELECT symbol, period_end, promoter_pct FROM shareholding WHERE market = %s AND symbol = ANY(%s) "
        "AND promoter_pct IS NOT NULL AND period_end <= %s ORDER BY period_end", (market, symbols, as_of)).fetchall(),
        ["symbol", "period_end", "promoter_pct"])  # fmt: skip
    sh["promoter_pct"] = pd.to_numeric(sh["promoter_pct"], errors="coerce")
    acts = _frame(conn.execute(
        "SELECT symbol, ex_date, kind, subject FROM corporate_actions WHERE market = %s AND symbol = ANY(%s) "
        "AND ex_date > %s AND ex_date <= %s", (market, symbols, as_of, as_of + dt.timedelta(days=hold_calendar_days(hold) + 5))).fetchall(),
        ["symbol", "ex_date", "kind", "subject"])  # fmt: skip
    qual = _frame(conn.execute(
        "SELECT symbol, period_end, consolidated, revenue, net_profit, other_income, exceptional, interest_earned, "
        "interest_expended, advances, gnpa_pct, nnpa_pct, available_on FROM quarterly_results "
        "WHERE market = %s AND symbol = ANY(%s) AND net_profit IS NOT NULL AND (available_on IS NULL OR available_on <= %s)",
        (market, symbols, as_of)).fetchall(),
        ["symbol", "period_end", "consolidated", "revenue", "net_profit", "other_income", "exceptional", "interest_earned",
         "interest_expended", "advances", "gnpa_pct", "nnpa_pct", "available_on"])  # fmt: skip
    for c in qual.columns.difference(["symbol", "period_end", "consolidated", "available_on"]):
        qual[c] = pd.to_numeric(qual[c], errors="coerce")
    cash = _frame(conn.execute(
        "SELECT symbol, period_end, ocf, capex, fcf, available_on FROM quarterly_cashflow "
        "WHERE market = %s AND symbol = ANY(%s) AND (available_on IS NULL OR available_on <= %s) ORDER BY symbol, period_end",
        (market, symbols, as_of)).fetchall(), ["symbol", "period_end", "ocf", "capex", "fcf", "available_on"])  # fmt: skip
    for c in ("ocf", "capex", "fcf"):
        cash[c] = pd.to_numeric(cash[c], errors="coerce")
    feats = _frame(conn.execute(
        """SELECT DISTINCT ON (symbol) symbol, as_of, mk_valuation, mk_momentum, mk_news_neg, marks_total
           FROM features_daily WHERE market = %s AND symbol = ANY(%s) AND as_of <= %s AND as_of >= %s
           ORDER BY symbol, as_of DESC""", (market, symbols, as_of, as_of - dt.timedelta(days=7))).fetchall(),
        ["symbol", "as_of", "mk_valuation", "mk_momentum", "mk_news_neg", "marks_total"])  # fmt: skip
    inst = _frame(conn.execute(
        "SELECT symbol, listed_on, listing_kind FROM instruments WHERE market = %s AND symbol = ANY(%s)", (market, symbols)).fetchall(),
        ["symbol", "listed_on", "listing_kind"])  # fmt: skip
    lock = _frame(conn.execute(
        "SELECT symbol, unlock_date, kind, share_pct, estimated FROM lockups WHERE market = %s AND symbol = ANY(%s) AND unlock_date BETWEEN %s AND %s",
        (market, symbols, as_of - dt.timedelta(days=3), as_of + dt.timedelta(days=hold_calendar_days(hold) + 5))).fetchall(),
        ["symbol", "unlock_date", "kind", "share_pct", "estimated"])  # fmt: skip
    hits = {r[0] for r in conn.execute(
        "SELECT DISTINCT symbol FROM features_daily WHERE market = %s AND symbol = ANY(%s) AND as_of BETWEEN %s AND %s "
        "AND rule_listing_breakout IS NOT NULL", (market, symbols, as_of - dt.timedelta(days=8), as_of)).fetchall()}
    out = {}
    for s in symbols:
        p = px.loc[px["symbol"] == s].drop(columns="symbol").set_index("trade_date").sort_index()
        if p.empty:
            continue
        li = inst.loc[inst["symbol"] == s]
        f = feats.loc[feats["symbol"] == s]
        feat = {k: (None if f.empty or pd.isna(f.iloc[0][k]) else float(f.iloc[0][k]))
                for k in ("mk_valuation", "mk_momentum", "mk_news_neg", "marks_total")}  # fmt: skip
        out[s] = Ctx(market, s, end, hold, p, filings.loc[filings["symbol"] == s] if len(filings) else filings,
                     qt.loc[qt["symbol"] == s] if len(qt) else qt, news.loc[news["symbol"] == s] if len(news) else news,
                     sh.loc[sh["symbol"] == s], acts.loc[acts["symbol"] == s], feat, cfg=cfg,
                     quality=qual.loc[qual["symbol"] == s], cash=cash.loc[cash["symbol"] == s],
                     listing={} if li.empty else {"listed_on": li.iloc[0]["listed_on"], "kind": li.iloc[0]["listing_kind"]},
                     lockups=lock.loc[lock["symbol"] == s], listing_hit=s in hits)  # fmt: skip
    return out


# ----------------------------------------------------------------------------- price helpers


def day_returns(c: Ctx) -> np.ndarray:
    a = c.a
    r = np.full(len(a), np.nan)
    r[1:] = a[1:] / a[:-1] - 1
    return r


def circuit(c: Ctx, i: int) -> str | None:
    """'upper' / 'lower' when session i looks locked at a price band (India only: the band is not
    stored, so a close at the day's high/low within 0.6 points of a 5/10/20% move counts)."""
    if c.market != "IN" or i < 1:
        return None
    px = c.px
    cl, hi, lo = (float(px[k].iloc[i]) for k in ("close", "high", "low"))
    pc = px["prev_close"].iloc[i]
    pc = float(pc) if pd.notna(pc) and pc > 0 else float(px["close"].iloc[i - 1])
    if not (pc > 0 and np.isfinite(cl)):
        return None
    r = cl / pc - 1
    if r >= 0.048 and cl >= hi * 0.9995 and any(abs(r - b) <= 0.006 for b in (0.05, 0.10, 0.20)):
        return "upper"
    if r <= -0.048 and cl <= lo * 1.0005 and any(abs(r + b) <= 0.006 for b in (0.05, 0.10, 0.20)):
        return "lower"
    return None


def reactions(c: Ctx, last: int = 4) -> list[dict]:
    """Results reactions: close of the last session before the filing date to the close of the first
    session after it (the project's definition; the filing time isn't stored)."""
    p = c.filings.loc[c.filings["filing_date"] <= c.as_of] if len(c.filings) else c.filings
    if p.empty or c.n < 30:
        return []
    idx = c.px.index
    pre, t0 = movers.filing_sessions(idx, p["filing_date"])
    a, v = c.a, c.px["volume"].to_numpy(dtype=float)
    out = []
    for fd, a0, a1 in zip(p["filing_date"], pre, t0, strict=True):
        if a0 < 0 or a1 >= c.n:
            continue
        base = np.nanmean(v[max(0, a0 - 20):a0]) if a0 > 3 else np.nan
        vr = float(np.nanmax(v[a0 + 1:a1 + 1]) / base) if base and np.isfinite(base) and base > 0 else np.nan
        out.append({"date": pd.Timestamp(fd).date(), "react": float(a[a1] / a[a0] - 1), "vol": vr, "ago": c.n - 1 - int(a1)})
    return sorted(out, key=lambda x: x["date"])[-last:]


def rsi(a: np.ndarray, n: int = 14) -> float | None:
    if len(a) < n + 1:
        return None
    d = np.diff(a[-(n + 1):])
    up, dn = d[d > 0].sum(), -d[d < 0].sum()
    return 100.0 if dn == 0 else float(100 - 100 / (1 + up / dn))


def pct(x: float | None, d: int = 0) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


# ----------------------------------------------------------------------------- the checks


def check_event(c: Ctx) -> list[dict]:
    out = []
    horizon = c.as_of + pd.Timedelta(days=c.hold_days)
    nxt = c.filings.loc[c.filings["filing_date"] > c.as_of] if len(c.filings) else c.filings
    if len(nxt):
        d = pd.Timestamp(nxt["filing_date"].min())
        days = (d - c.as_of).days
        if d <= horizon:
            out.append(chk("A1", "Results inside the holding period", "amber",
                           f"Results expected {d:%d %b %Y} ({days} days away), inside the {c.hold}-session hold. "
                           "A bad result can undo a month's gain in a day.", value=str(d.date())))  # fmt: skip
        else:
            out.append(chk("A1", "Results inside the holding period", "green",
                           f"Next results {d:%d %b %Y}, after the {c.hold}-session hold.", value=str(d.date())))
        return out + _corporate_actions(c)
    # no announced date: for India the SEBI deadline tells when it must be out
    if c.market == "IN":
        qend = _last_quarter_end(c.as_of)
        filed = c.quarters.loc[c.quarters["period_end"] == qend] if len(c.quarters) else c.quarters
        have = len(filed) and bool(filed["date_real"].any())
        have = have or (len(c.filings) and bool((c.filings["filing_date"] > qend).any()))
        if have:
            out.append(chk("A2", "Results date unknown but due", "green",
                           f"The quarter to {qend:%d %b %Y} is already out; the next ones come after the hold."))
        else:
            deadline = qend + pd.Timedelta(days=60 if qend.month == 3 else 45)
            if (c.as_of - qend).days < 30 and deadline > horizon:
                out.append(chk("A2", "Results date unknown but due", "info",
                               f"Quarter ended {qend:%d %b %Y}; no results date announced yet. The deadline "
                               f"({deadline:%d %b}) is after the hold."))  # fmt: skip
            elif deadline <= horizon:
                late = "and has passed" if deadline < c.as_of else "falls inside the hold"
                out.append(chk("A2", "Results date unknown but due", "amber",
                               f"The quarter to {qend:%d %b %Y} isn't reported and no date is announced. The SEBI "
                               f"deadline ({deadline:%d %b}) {late}: results can land at any time.",
                               value=str(deadline.date())))  # fmt: skip
            else:
                out.append(chk("A2", "Results date unknown but due", "info",
                               f"No results date announced; the deadline ({deadline:%d %b}) is after the hold."))
    else:
        out.append(chk("A2", "Results date unknown", "unknown",
                       "No earnings date stored for this stock (US dates come from SEC 8-Ks and the earnings "
                       "calendar), so results inside the hold can't be ruled out."))  # fmt: skip
    return out + _corporate_actions(c)


def _last_quarter_end(d: pd.Timestamp) -> pd.Timestamp:
    for m, day in ((12, 31), (9, 30), (6, 30), (3, 31)):
        e = pd.Timestamp(year=d.year, month=m, day=day)
        if e <= d:
            return e
    return pd.Timestamp(year=d.year - 1, month=12, day=31)


def _corporate_actions(c: Ctx) -> list[dict]:
    if c.actions.empty:
        return [chk("A3", "Corporate action in the hold", "green", "No ex-date (bonus, split, rights, dividend) in the hold.")]
    items = [f"{r.kind} {r.subject} (ex {pd.Timestamp(r.ex_date):%d %b})" for r in c.actions.itertuples()]
    return [chk("A3", "Corporate action in the hold", "info", "; ".join(items)[:300])]


def check_results(c: Ctx) -> list[dict]:
    out = []
    cfg = c.cfg["results"]
    rx = reactions(c)
    if not rx:
        out.append(chk("B1", "Falls on results", "unknown",
                       "No results filing date with prices around it is stored, so the stock's reaction to results isn't known."))
    else:
        r = [x["react"] for x in rx]
        avg = float(np.mean(r))
        bad = sum(x <= cfg["fall_each"] for x in r)
        line = ", ".join(f"{x['date']:%b %y} {pct(x['react'], 1)}" for x in rx)
        if avg <= cfg["fall_avg"] or bad >= 2:
            out.append(chk("B1", "Falls on results", "amber",
                           f"Average reaction to its last {len(r)} results {pct(avg, 1)} ({line}).", value=avg))
        else:
            out.append(chk("B1", "Falls on results", "green",
                           f"Average reaction to its last {len(r)} results {pct(avg, 1)} ({line}).", value=avg))
        last = rx[-1]
        weak = last["react"] <= cfg["weak_react"] and (last["vol"] or 0) >= cfg["weak_volume"] and last["ago"] <= cfg["recent_sessions"]
        if weak:
            out.append(chk("B2", "Weak reaction to the last results", "red",
                           f"Results of {last['date']:%d %b}: {pct(last['react'], 1)} on {last['vol']:.1f}× volume, "
                           f"{last['ago']} sessions ago. Stocks that fall like this tend to keep falling.", value=last["react"]))  # fmt: skip
        if len(rx) >= 2 and rx[-1]["react"] <= cfg["weak_react"] and rx[-2]["react"] <= cfg["weak_react"]:
            out.append(chk("B3", "Repeated disappointment", "red",
                           f"The last two results both disappointed: {pct(rx[-2]['react'], 1)} then {pct(rx[-1]['react'], 1)}."))
    if c.quarters.empty:
        out.append(chk("B4", "Profit not backed by sales", "unknown", "No quarterly results stored."))
        out.append(chk("B7", "Losses", "unknown", "No quarterly results stored."))
    else:
        q = c.quarters.sort_values("period_end").iloc[-1]
        npy, ry = q["np_yoy"], q["rev_yoy"]
        if np.isfinite(npy) and np.isfinite(ry):
            if npy >= cfg["profit_growth"] and ry < cfg["revenue_growth"]:
                out.append(chk("B4", "Profit not backed by sales", "amber",
                               f"Quarter to {pd.Timestamp(q['period_end']):%d %b %Y}: profit {pct(npy)} y/y but revenue "
                               f"only {pct(ry)}. Profit that outgrows sales often comes from costs, other income or one-offs.",
                               value=npy))  # fmt: skip
            else:
                out.append(chk("B4", "Profit not backed by sales", "green",
                               f"Quarter to {pd.Timestamp(q['period_end']):%d %b %Y}: profit {pct(npy)}, revenue {pct(ry)} y/y."))
        else:
            out.append(chk("B4", "Profit not backed by sales", "unknown", "Needs the same quarter last year; not stored."))
        last4 = [q[k] for k in ("P0", "P1", "P2", "P3")]
        if np.isfinite(q["P0"]) and q["P0"] <= 0:
            out.append(chk("B7", "Losses", "info", "The latest quarter is a loss."))
        elif all(np.isfinite(x) for x in last4) and sum(last4) <= 0:
            out.append(chk("B7", "Losses", "info", "Loss-making over the last 4 quarters."))
        else:
            out.append(chk("B7", "Losses", "green", "Profitable in the latest quarter."))
    return out


def _num(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def _growth(new, old) -> float | None:
    new, old = _num(new), _num(old)
    return None if new is None or old is None or old <= 0 else new / old - 1


def _quality_rows(c: Ctx):
    """(latest quarter, the same quarter a year earlier or None) on one basis (the latest quarter's), or (None, None)."""
    q = c.quality
    if q is None or q.empty:
        return None, None
    q = q.assign(period_end=pd.to_datetime(q["period_end"])).sort_values("period_end")
    last = q.iloc[-1]
    same = q.loc[q["consolidated"] == last["consolidated"]]
    ya = same.loc[
        (same["period_end"] - (last["period_end"] - pd.Timedelta(days=365))).abs()
        <= pd.Timedelta(days=20)
    ]
    return last, (ya.iloc[-1] if len(ya) else None)


def _cr(v: float, market: str) -> str:
    """An amount in crore (India) or billion (US) for evidence lines."""
    return f"₹{v / 1e7:,.0f} cr" if market == "IN" else f"${v / 1e9:,.1f} bn"


def check_quality(c: Ctx) -> list[dict]:
    """B5 profit lifted by other income or one-offs; B6 bank core income; B8 cash burn. Each appears only when the
    quarterly lines it needs are stored; a stock without them gets no row (nothing is said about it)."""
    out: list[dict] = []
    cfg = c.cfg.get("quality", {})
    last, ya = _quality_rows(c)
    if last is not None:
        end = pd.Timestamp(last["period_end"]).strftime("%b %Y")
        profit = _num(last["net_profit"])
        oi, ex = _num(last["other_income"]), _num(last["exceptional"])
        ie, ix = _num(last["interest_earned"]), _num(last["interest_expended"])
        bank = ie is not None
        if not bank and profit is not None and (oi is not None or ex is not None):
            lift = (oi or 0.0) + max(ex or 0.0, 0.0)
            share = lift / profit if profit > 0 else None
            drv = None
            if (
                ya is not None
                and _num(ya["net_profit"]) is not None
                and oi is not None
                and _num(ya["other_income"]) is not None
            ):
                dp, do = profit - float(ya["net_profit"]), oi - float(ya["other_income"])
                if (
                    dp > 0
                    and float(ya["net_profit"]) > 0
                    and dp / float(ya["net_profit"]) >= cfg.get("min_profit_growth", 0.15)
                ):
                    drv = do / dp
            bits = []
            if share is not None:
                bits.append(f"other income and exceptional gains were {share:.0%} of the profit")
            if drv is not None:
                bits.append(f"other income explains {drv:.0%} of the profit growth y/y")
            if (share is not None and share >= cfg.get("oneoff_share", 0.40)) or (
                drv is not None and drv >= cfg.get("growth_from_other", 0.60)
            ):
                out.append(chk("B5", "Profit lifted by other income or one-offs", "amber",
                               f"Quarter to {end}: {'; '.join(bits)}. Profit that isn't from the business can't be counted on to repeat.", value=share))  # fmt: skip
            elif bits:
                out.append(
                    chk(
                        "B5",
                        "Profit lifted by other income or one-offs",
                        "green",
                        f"Quarter to {end}: {'; '.join(bits)}.",
                        value=share,
                    )
                )
        if bank:
            nii = ie - (ix or 0.0) if ix is not None else None
            core = nii if nii is not None else ie
            what = (
                "net interest income"
                if nii is not None
                else "interest earned (interest expended isn't stored)"
            )
            g_core = None
            if ya is not None and _num(ya["interest_earned"]) is not None:
                old = _num(ya["interest_earned"]) - (_num(ya["interest_expended"]) or 0.0) if nii is not None and _num(ya["interest_expended"]) is not None else (
                    _num(ya["interest_earned"]) if nii is None else None)  # fmt: skip
                g_core = _growth(core, old)
            g_adv = _growth(last["advances"], ya["advances"]) if ya is not None else None
            bits, flags = [], []
            if g_core is not None:
                bits.append(f"{what} {pct(g_core)} y/y")
            if g_adv is not None:
                bits.append(f"loans {pct(g_adv)}")
                if (
                    g_core is not None
                    and g_adv > 0
                    and g_core < cfg.get("core_vs_loans", 0.5) * g_adv
                ):
                    flags.append("core income is growing at under half the pace of lending")
            if oi is not None and core is not None and core + oi > 0:
                share = oi / (core + oi)
                bits.append(f"other income {share:.0%} of operating income")
                if share > cfg.get("bank_other_share", 0.25):
                    flags.append("a large part of income is not interest income")
            g1, g0 = _num(last["gnpa_pct"]), _num(ya["gnpa_pct"]) if ya is not None else None
            if g1 is not None and g0 is not None:
                bits.append(f"gross NPA {g0:g} → {g1:g}")
                if g1 - g0 >= cfg.get("npa_rise", 0.5):
                    flags.append("gross NPAs rose")
            if bits:
                out.append(chk("B6", "Bank core income", "amber" if flags else "green",
                               f"Quarter to {end}: {'; '.join(bits)}." + (f" Warning: {'; '.join(flags)}." if flags else ""),
                               value=g_core))  # fmt: skip
    out += _cash_burn(c)
    return out


def _cash_burn(c: Ctx) -> list[dict]:
    """B8: free cash flow (operating cash flow less capex) negative and falling, or capex growing much faster than
    the cash the business makes."""
    cash = c.cash
    if cash is None or cash.empty:
        return []
    cfg = c.cfg.get("cash", {})
    q = (
        cash.assign(period_end=pd.to_datetime(cash["period_end"]))
        .sort_values("period_end")
        .reset_index(drop=True)
    )
    q = q.loc[q["fcf"].notna()].reset_index(drop=True)
    if len(q) < 2:
        return []
    f0, f1 = float(q["fcf"].iloc[-1]), float(q["fcf"].iloc[-2])
    tail = q.tail(4)
    fmtq = lambda r: (f"{pd.Timestamp(r.period_end):%b %y} ocf {_cr(r.ocf, c.market)} · capex {_cr(r.capex, c.market)} · fcf {_cr(r.fcf, c.market)}")  # fmt: skip
    table = "; ".join(fmtq(r) for r in tail.itertuples())
    # capex growth against operating cash flow growth (y/y), for each of the last two quarters
    slow = 0
    for k in (1, 2):
        if len(q) > 4 + k - 1:
            now, ya = q.iloc[-k], q.iloc[-k - 4]
            gc, go = _growth(now["capex"], ya["capex"]), _growth(now["ocf"], ya["ocf"])
            if (
                gc is not None
                and gc > 0
                and (go is None or go <= 0 or gc > cfg.get("capex_multiple", 2.0) * go)
            ):
                slow += 1
    if f0 < 0 and f0 < f1:
        return [
            chk(
                "B8",
                "Cash burn",
                "amber",
                f"Free cash flow is negative and fell: {_cr(f1, c.market)} then {_cr(f0, c.market)}. Last quarters: {table}.",
                value=f0,
            )
        ]
    if slow >= cfg.get("capex_quarters", 2):
        return [chk("B8", "Cash burn", "amber",
                    f"Capex is growing more than {cfg.get('capex_multiple', 2.0):g}× as fast as operating cash flow (y/y) for {slow} quarters. Last quarters: {table}.", value=f0)]  # fmt: skip
    if f0 < 0:
        return [
            chk(
                "B8",
                "Cash burn",
                "info",
                f"Free cash flow is negative ({_cr(f0, c.market)}), up from {_cr(f1, c.market)}. Last quarters: {table}.",
                value=f0,
            )
        ]
    if f1 < 0 <= f0:
        return [
            chk(
                "B8",
                "Cash burn",
                "green",
                f"Free cash flow turned positive: {_cr(f1, c.market)} then {_cr(f0, c.market)}. Last quarters: {table}.",
                value=f0,
            )
        ]
    return [
        chk(
            "B8",
            "Cash burn",
            "green",
            f"Free cash flow positive. Last quarters: {table}.",
            value=f0,
        )
    ]


def check_news(c: Ctx) -> list[dict]:
    out = []
    cfg = c.cfg["news"]
    a, n = c.a, c.n
    r = day_returns(c)
    # C1 news shock
    shock = None
    for t in range(max(3, n - cfg["shock_lookback"]), n):
        for w in range(1, cfg["shock_sessions"] + 1):
            if t - w >= 0 and a[t] / a[t - w] - 1 <= cfg["shock_drop"]:
                drop = a[t] / a[t - w] - 1
                if shock is None or drop < shock[0]:
                    shock = (drop, t, w, a[t - w])
    c1 = False
    if n < 25:
        out.append(chk("C1", "News shock", "unknown", "Less than 25 sessions of prices."))
    elif shock and a[-1] < shock[3] * (1 - cfg["shock_recovered"]):
        drop, t, w, _ = shock
        c1 = True
        out.append(chk("C1", "News shock", "red",
                       f"Fell {pct(drop)} within {w} session{'s' if w > 1 else ''} (to {c.px.index[t]:%d %b}) and hasn't "
                       f"recovered: now {pct(a[-1] / shock[3] - 1)} from before the fall. A fall like this usually has a "
                       "reason that isn't in price history; read the news first.", value=drop))  # fmt: skip
    else:
        out.append(chk("C1", "News shock", "green", f"No fall of {pct(cfg['shock_drop'])} in {cfg['shock_sessions']} sessions in the last {cfg['shock_lookback']}."))
    # C2 circuit / big down day
    hits = []
    for i in range(max(1, n - cfg["circuit_lookback"]), n):
        if circuit(c, i) == "lower":
            hits.append(f"lower circuit {c.px.index[i]:%d %b}")
        elif r[i] <= cfg["big_down_day"]:
            hits.append(f"{pct(r[i])} on {c.px.index[i]:%d %b}")
    if hits:
        out.append(chk("C2", "Circuit or crash day", "amber", "In the last 10 sessions: " + "; ".join(hits) + "."))
    else:
        out.append(chk("C2", "Circuit or crash day", "green", "No lower circuit or 10% down day in the last 10 sessions."))
    # C3 negative filings
    neg = _negative_news(c)
    if c.news.empty:
        out.append(chk("C3", "Negative filings or news", "unknown", "No news or filings stored for this stock in the last year."))
    elif neg:
        out.append(chk("C3", "Negative filings or news", "red" if c1 else "amber",
                       f"{len(neg)} filing(s)/headline(s) in the last {cfg['negative_days']} days with warning words: "
                       + "; ".join(f"{x['date']} {x['headline'][:90]}" for x in neg[:3]),
                       links=[{"label": x["headline"][:60], "url": x["url"]} for x in neg[:3] if x["url"]]))  # fmt: skip
    else:
        out.append(chk("C3", "Negative filings or news", "green", f"Nothing with warning words in the last {cfg['negative_days']} days."))
    nn = c.feat.get("mk_news_neg")
    if nn is None:
        out.append(chk("C4", "News sentiment", "unknown", "Marks news score not stored for this day."))
    elif nn >= cfg["news_neg_amber"]:
        out.append(chk("C4", "News sentiment", "amber", f"Bad-news score {nn:.0f} of 100 (amber from {cfg['news_neg_amber']}).", value=nn))
    else:
        out.append(chk("C4", "News sentiment", "green", f"Bad-news score {nn:.0f} of 100.", value=nn))
    return out


def _negative_news(c: Ctx) -> list[dict]:
    if c.news.empty:
        return []
    cfg = c.cfg["news"]
    n = c.news.loc[c.news["t"] >= c.as_of - pd.Timedelta(days=cfg["negative_days"])]
    words = [w.lower() for w in cfg["negative_keywords"]]
    out = []
    for r in n.sort_values("t", ascending=False).itertuples():
        text = f"{r.headline} {r.summary}".lower()
        hit = [w for w in words if w in text]
        if hit:
            out.append({"date": f"{r.t:%d %b}", "headline": r.headline, "url": r.url, "words": hit})
    return out


def check_supply(c: Ctx) -> list[dict]:
    out = []
    cfg = c.cfg["supply"]
    n = c.news
    if n.empty:
        out.append(chk("D1", "Pending dilution", "unknown", "No news or filings stored for this stock in the last year."))
        out.append(chk("D2", "Recent big supply", "unknown", "No news or filings stored for this stock in the last year."))
    else:
        txt = (n["headline"] + " " + n["summary"])
        sup = n.assign(s=txt.str.contains(sr.DILUTION), d=txt.str.contains(sr.DONE))
        w = sup.loc[sup["t"] >= c.as_of - pd.Timedelta(days=cfg["dilution_days"])].sort_values("t")
        pend = w.loc[w["s"] & ~w["d"]]
        pending = False
        if len(pend):
            last = pend["t"].iloc[-1]
            pending = not bool((w.loc[w["t"] > last, "d"]).any())
        if pending:
            r = pend.iloc[-1]
            out.append(chk("D1", "Pending dilution", "amber",
                           f"{pd.Timestamp(r['t']):%d %b %Y}: {r['headline'][:140]}. No allotment/completion notice since. "
                           "New shares or a promoter sale can cap the price.", links=[{"label": r["headline"][:60], "url": r["url"]}] if r["url"] else []))  # fmt: skip
        else:
            out.append(chk("D1", "Pending dilution", "green", f"No QIP / OFS / preferential / rights / promoter sale pending in the last {cfg['dilution_days']} days."))
        w2 = sup.loc[(sup["t"] >= c.as_of - pd.Timedelta(days=cfg["recent_supply_days"])) & sup["s"]].sort_values("t")
        if len(w2):
            priced = [x for _, x in w2.iterrows() if PRICE.search(f"{x['headline']} {x['summary']}")]
            r = priced[-1] if priced else w2.iloc[-1]  # the latest filing that states a price, else the latest
            m = PRICE.search(f"{r['headline']} {r['summary']}")
            close = float(c.px["close"].iloc[-1])
            extra, status = "", "info"
            if m:
                try:
                    issue = float(m.group(1).replace(",", ""))
                    if issue > 0:
                        gap = close / issue - 1
                        extra = f" Issue/floor price ₹{issue:g}; the stock is {pct(gap)} from it."
                        status = "amber" if close >= 2 * issue else "info"
                except ValueError:
                    pass
            out.append(chk("D2", "Recent big supply", status,
                           f"{pd.Timestamp(r['t']):%d %b %Y}: {r['headline'][:140]}.{extra}",
                           links=[{"label": r["headline"][:60], "url": r["url"]}] if r["url"] else []))  # fmt: skip
        else:
            out.append(chk("D2", "Recent big supply", "green", "No OFS / QIP / promoter sale in the last 12 months."))
    if c.market != "IN":
        return out
    h = c.holding.sort_values("period_end")
    if len(h) < 2:
        out.append(chk("D3", "Promoter selling", "unknown", "Fewer than two shareholding patterns stored."))
    else:
        d = float(h["promoter_pct"].iloc[-1] - h["promoter_pct"].iloc[-2])
        line = f"Promoter holding {h['promoter_pct'].iloc[-2]:.2f}% → {h['promoter_pct'].iloc[-1]:.2f}% ({d:+.2f} points) in the quarter to {pd.Timestamp(h['period_end'].iloc[-1]):%d %b %Y}."
        if d <= cfg["promoter_sell"]:
            out.append(chk("D3", "Promoter selling", "amber", line, value=d))
        elif d >= cfg["promoter_buy"]:
            out.append(chk("D4", "Promoter buying", "support", line, value=d))
            out.append(chk("D3", "Promoter selling", "green", "Promoter holding went up."))
        else:
            out.append(chk("D3", "Promoter selling", "green", line, value=d))
    return out


def check_trend(c: Ctx) -> list[dict]:
    out = []
    cfg = c.cfg["trend"]
    a, n = c.a, c.n
    sma50 = float(np.mean(a[-50:])) if n >= 50 else None
    sma200 = float(np.mean(a[-200:])) if n >= 200 else None
    ret20 = a[-1] / a[-21] - 1 if n > 21 else None
    if sma50 is None or sma200 is None or ret20 is None:
        out.append(chk("E1", "Falling knife", "unknown", "Needs 200 sessions of prices."))
    elif a[-1] < sma50 and a[-1] < sma200 and ret20 <= cfg["knife_ret20"]:
        out.append(chk("E1", "Falling knife", "amber",
                       f"Below its 50- and 200-day averages and {pct(ret20)} in 20 sessions. A rebound bet against a strong downtrend.", value=ret20))
    else:
        out.append(chk("E1", "Falling knife", "green", f"20-session return {pct(ret20)}; " + ("above" if sma200 and a[-1] >= sma200 else "below") + " the 200-day average."))
    val, mom = c.feat.get("mk_valuation"), c.feat.get("mk_momentum")
    if val is None or mom is None:
        out.append(chk("E2", "Value trap risk", "unknown", "P/E-vs-peers or momentum score not stored for this day."))
    elif val >= cfg["cheap_score"] and (mom <= cfg["weak_momentum"] or (sma200 and a[-1] < sma200)):
        out.append(chk("E2", "Value trap risk", "amber",
                       f"Looks cheap against peers (score {val:.0f}) but the trend is weak (momentum score {mom:.0f}). Cheap and falling is often cheap for a reason."))
    else:
        out.append(chk("E2", "Value trap risk", "green", f"Valuation score {val:.0f}, momentum score {mom:.0f}."))
    rs = rsi(a)
    signs = []
    if rs is not None and rs > cfg["overext_rsi"]:
        signs.append(f"RSI {rs:.0f}")
    if sma200 and a[-1] / sma200 - 1 >= cfg["overext_ma200"]:
        signs.append(f"{pct(a[-1] / sma200 - 1)} above the 200-day average")
    if n >= 253 and a[-1] / a[-253] - 1 >= cfg["overext_year"]:
        signs.append(f"{a[-1] / a[-253]:.1f}× its price a year ago")
    if len(signs) >= 2:
        out.append(chk("E3", "Overextended", "amber", "; ".join(signs) + "."))
    elif signs:
        out.append(chk("E3", "Overextended", "info", "; ".join(signs) + "."))
    else:
        out.append(chk("E3", "Overextended", "green", "Not stretched on RSI, the 200-day average or a year's gain."))
    if val is not None and val <= cfg["dear_score"]:
        out.append(chk("E4", "Expensive vs peers", "info", f"P/E-vs-peers score {val:.0f} of 100 (low = expensive).", value=val))
    return out


def check_trade(c: Ctx) -> list[dict]:
    out = []
    cfg = c.cfg["trade"]
    n = c.n
    cir = circuit(c, n - 1)
    r = day_returns(c)
    if cir == "upper":
        out.append(chk("F1", "Can't trade today", "red",
                       f"Closed at the upper circuit ({pct(r[-1], 1)}) on {c.px.index[-1]:%d %b}: sellers are absent, so a buy order "
                       "will not fill at that price and the next open can gap either way."))  # fmt: skip
    elif cir == "lower":
        out.append(chk("F1", "Can't trade today", "amber",
                       f"Closed at the lower circuit ({pct(r[-1], 1)}) on {c.px.index[-1]:%d %b}: an exit may not be possible."))
    else:
        out.append(chk("F1", "Can't trade today", "green", "Not locked at a price band on the last close."))
    t = c.px["turnover"].to_numpy(dtype=float)
    tv = np.where(np.isfinite(t), t, c.px["close"].to_numpy(dtype=float) * c.px["volume"].to_numpy(dtype=float))
    avg = float(np.nanmean(tv[-20:])) if n >= 10 else None
    floor = cfg["min_turnover_in"] if c.market == "IN" else cfg["min_turnover_us"]
    cur = "₹" if c.market == "IN" else "$"
    scale, unit = (1e7, " cr") if c.market == "IN" else (1e6, " M")
    if avg is None or not np.isfinite(avg):
        out.append(chk("F2", "Thin liquidity", "unknown", "No traded value stored."))
    elif avg < floor:
        out.append(chk("F2", "Thin liquidity", "amber", f"Average traded value {cur}{avg / scale:.2f}{unit} a day, below {cur}{floor / scale:g}{unit}.", value=avg))
    else:
        out.append(chk("F2", "Thin liquidity", "green", f"Average traded value {cur}{avg / scale:.1f}{unit} a day.", value=avg))
    if n > 1 and abs(r[-1]) >= cfg["gap_move"]:
        out.append(chk("F3", "Big move on the signal day", "info", f"{pct(r[-1], 1)} on {c.px.index[-1]:%d %b}: the next open may differ a lot from this close."))
    return out


def check_source(c: Ctx) -> list[dict]:
    out = []
    rv = c.cfg.get("rule_verdicts", {})
    entries = c.pool.get("entries") or []
    known = [(e.get("detail"), rv[e["detail"]]) for e in entries if e.get("detail") in rv]
    if known:
        bad = [d for d, v in known if v == "below"]
        ins = [d for d, v in known if v == "inside"]
        if bad:
            out.append(chk("G1", "Source tested", "red", f"Picked by rule '{bad[0]}', which tested below the luck band on history."))
        elif ins:
            out.append(chk("G1", "Source tested", "amber", f"Picked by rule '{ins[0]}', which tested inside the luck band (no proven edge)."))
        else:
            out.append(chk("G1", "Source tested", "support", f"Picked by rule '{known[0][0]}', which tested above the luck band."))
    elif c.pool:
        winners = c.run.get("voters") or []
        out.append(chk("G1", "Source tested", "info",
                       f"No stored test of the source rule. Pool models above luck on history: {len(winners)}." if c.run
                       else "No stored test of the source rule, and the pool hasn't been ranked yet."))  # fmt: skip
    if c.pool:
        agree = c.pool.get("agree")
        if c.pool.get("scored") and agree is not None and agree < 2:
            out.append(chk("G2", "Model agreement", "info", f"Only {agree} of the pool's models back this stock."))
        elif not c.pool.get("scored"):
            out.append(chk("G2", "Model agreement", "info", "The pool's models have not scored this stock (too little history or not ranked yet)."))
    return out


def check_listing(c: Ctx) -> list[dict]:
    """G4 new listing, A4 lock-up expiry inside the hold, H7 IPO-base breakout (new-listings spec section 6)."""
    out: list[dict] = []
    listed = c.listing.get("listed_on")
    first = c.px.index[0] if c.n else None
    within = first is not None and first > c.as_of - pd.Timedelta(days=540) + pd.Timedelta(days=10)  # the whole life is in the window
    age = None
    if listed is not None and pd.notna(listed):
        age = int((c.px.index >= pd.Timestamp(listed)).sum())
    elif within:
        age = c.n
    if age is not None and age < 252:
        out.append(chk("G4", "New listing", "amber" if age < 20 else "info",
                       f"Listed {age} sessions ago{f' ({pd.Timestamp(listed):%d %b %Y})' if listed is not None and pd.notna(listed) else ''}: "
                       "checks that need a year of history (12-1 momentum, the 52-week high, results history) have no data.", value=age))  # fmt: skip
    if len(c.lockups):
        end = c.as_of + pd.Timedelta(days=c.hold_days)
        ins = c.lockups.loc[(pd.to_datetime(c.lockups["unlock_date"]) > c.as_of - pd.Timedelta(days=3)) & (pd.to_datetime(c.lockups["unlock_date"]) <= end)]
        if len(ins):
            from .new_listings import LOCKUP_NAMES

            r = ins.sort_values("unlock_date").iloc[0]
            est = " (an estimate from the usual rules)" if bool(r["estimated"]) else ""
            out.append(chk("A4", "Lock-up expiry in the hold", "amber",
                           f"{LOCKUP_NAMES.get(r['kind'], r['kind'])} ends {pd.Timestamp(r['unlock_date']):%d %b}{est}: more shares can be sold, "
                           f"inside the {c.hold}-session hold.", value=str(r["unlock_date"])))  # fmt: skip
    if c.listing_hit:
        out.append(chk("H7", "IPO-base breakout", "support",
                       "Closed above its high since listing on rising volume after a base in the last 5 sessions (the listing_breakout rule)."))  # fmt: skip
    return out


def check_supports(c: Ctx) -> list[dict]:
    out = []
    cfg = c.cfg["results"]
    if len(c.quarters):
        q = c.quarters.sort_values("period_end").iloc[-1]
        fd = pd.Timestamp(q["filing_date"])
        if bool(q.get("good")) and bool(q.get("q1")) and (c.as_of - fd).days <= 60:
            out.append(chk("H1", "Strong results", "support",
                           f"Quarter to {pd.Timestamp(q['period_end']):%d %b %Y}: profit {pct(q['qoq'])} q/q and {pct(q['yoy'])} y/y, "
                           f"revenue {pct(q['rev_yoy'])} y/y, filed {fd:%d %b}. Passes the Strong-results rule."))  # fmt: skip
    if "nowcast" in (c.pool.get("sources") or []):
        out.append(chk("H2", "Strong nowcast", "support", "Monthly business updates point to a strong quarter (Results nowcast rule)."))
    rx = reactions(c)
    if rx:
        last = rx[-1]
        if last["react"] >= cfg["strong_react"] and (last["vol"] or 0) >= cfg["weak_volume"] and last["ago"] <= cfg["recent_sessions"]:
            out.append(chk("H3", "Up on volume after results", "support",
                           f"Results of {last['date']:%d %b}: {pct(last['react'], 1)} on {last['vol']:.1f}× volume, {last['ago']} sessions ago."))
    t = c.cfg["trend"]
    mom, val = c.feat.get("mk_momentum"), c.feat.get("mk_valuation")
    a = c.a
    hi = float(np.max(a[-252:])) if c.n >= 60 else None
    near = a[-1] / hi if hi else None
    if mom is not None and near is not None and mom >= t["leader_momentum"] and near >= t["leader_near_high"]:
        out.append(chk("H4", "Momentum leader", "support", f"12-1 momentum score {mom:.0f} and {near * 100:.0f}% of its 52-week high."))
    sma200 = float(np.mean(a[-200:])) if c.n >= 200 else None
    if val is not None and sma200 and val >= t["cheap_score"] and a[-1] > sma200:
        out.append(chk("H6", "Cheap vs peers, trend up", "support", f"P/E-vs-peers score {val:.0f} and above the 200-day average."))
    return out


CHECKS = (check_event, check_results, check_quality, check_news, check_supply, check_trend, check_trade, check_source, check_listing,
          check_supports)


# ----------------------------------------------------------------------------- verdict and mark


def mark_counts(checks: list[dict], cfg: dict) -> dict:
    """Counts of red / amber / support / unknown for the MARK. Checks that read the same event (a price crash is seen by C1, E1, C2 and, through
    the models, G3) count once, at the worst of their red / amber statuses (`[mark] same_event`). The verdict and the check list still show every
    check; only the 0-100 mark stops counting one crash three or four times."""
    fam = [set(f) for f in cfg["mark"].get("same_event", [])]
    cnt = {k: sum(x["status"] == k for x in checks if not any(x.get("id") in f and x["status"] in ("red", "amber") for f in fam))
           for k in ("red", "amber", "support", "unknown")}  # fmt: skip
    for f in fam:
        st = {x["status"] for x in checks if x.get("id") in f}
        if "red" in st:
            cnt["red"] += 1
        elif "amber" in st:
            cnt["amber"] += 1
    return cnt


def computable(checks: list[dict], cfg: dict) -> bool:
    """False when most of the checks that can be decided have no data (`[mark] max_unknown_share`): then there is no mark, never a 0."""
    decided = [x for x in checks if x["status"] != "info"]
    share = cfg["mark"].get("max_unknown_share")
    return not (decided and share is not None and sum(x["status"] == "unknown" for x in decided) / len(decided) > share)


def verdict(checks: list[dict], cfg: dict) -> dict:
    m = cfg["mark"]
    cnt = {k: sum(x["status"] == k for x in checks) for k in ("red", "amber", "support", "unknown")}
    mc = mark_counts(checks, cfg)
    score = m["start"] + m["support"] * mc["support"] - m["amber"] * mc["amber"] - m["red"] * mc["red"] - m["unknown"] * min(mc["unknown"], m["unknown_cap"])
    if cnt["red"]:
        score = min(score, m["red_cap"])
    elif cnt["amber"]:
        score = min(score, m["amber_cap"])
    v = "red" if cnt["red"] else "amber" if cnt["amber"] else "green"
    return {"verdict": v, "mark": float(max(0, min(100, round(score)))), "n_red": cnt["red"], "n_amber": cnt["amber"],
            "n_support": cnt["support"], "n_unknown": cnt["unknown"]}  # fmt: skip


def summary_line(r: dict) -> str:
    parts = [r["verdict"].capitalize()]
    if r["n_red"]:
        parts.append(f"{r['n_red']} red")
    if r["n_amber"]:
        parts.append(f"{r['n_amber']} caution{'s' if r['n_amber'] > 1 else ''}")
    parts.append(f"{r['n_support']} support{'s' if r['n_support'] != 1 else ''}")
    if r["n_unknown"]:
        parts.append(f"{r['n_unknown']} unknown")
    return " · ".join(parts)


def _red_with_shock(checks: list[dict]) -> list[dict]:
    """A falling knife with a news shock is red (spec E1)."""
    ids = {x["id"]: x for x in checks}
    if ids.get("C1", {}).get("status") == "red" and ids.get("E1", {}).get("status") == "amber":
        ids["E1"]["status"] = "red"
        ids["E1"]["evidence"] += " Together with the news shock this is the classic falling knife."
    return checks


def _stale_models(c: Ctx, checks: list[dict]) -> list[dict]:
    ids = {x["id"]: x for x in checks}
    fired = ids.get("C1", {}).get("status") == "red" or ids.get("E1", {}).get("status") in ("amber", "red")
    if fired and c.pool.get("chosen"):
        checks.append(chk("G3", "Models haven't caught up", "amber",
                          "The pool's models chose this stock, but they use slow features (1-year momentum and volatility) "
                          "and a fresh collapse (C1/E1) hasn't reached them yet."))  # fmt: skip
    return checks


def evaluate_ctx(c: Ctx) -> dict:
    checks: list[dict] = []
    for fn in CHECKS:
        checks += fn(c)
    checks = _stale_models(c, _red_with_shock(checks))
    checks.sort(key=lambda x: (STATUS_ORDER[x["status"]] if x["status"] != "support" else -1, x["id"]))
    res = verdict(checks, c.cfg)
    if not computable(checks, c.cfg):  # most checks have no data: no verdict and no mark (never stored, never shown as 0)
        return {"symbol": c.symbol, "market": c.market, "as_of": c.as_of.date().isoformat(), "hold": c.hold, "checks": checks, "verdict": None, "mark": None,
                "text": "Not computed: most checks have no data for this stock yet.", "n_red": res["n_red"], "n_amber": res["n_amber"],
                "n_support": res["n_support"], "n_unknown": res["n_unknown"]}  # fmt: skip
    return {"symbol": c.symbol, "market": c.market, "as_of": c.as_of.date().isoformat(), "hold": c.hold,
            "checks": checks, "text": "", **res} | {"text": summary_line(res)}  # fmt: skip


# ----------------------------------------------------------------------------- running


def evaluate(conn, market: str, symbols: list[str], as_of: dt.date | None = None, hold: int | None = None,
             pool_info: dict[str, dict] | None = None, run: dict | None = None) -> list[dict]:  # fmt: skip
    cfg = load_config()
    hold = hold or cfg["hold"]["sessions"]
    as_of = as_of or paper.last_session(conn, market)
    if as_of is None:
        return []
    symbols = sorted({s.upper() for s in symbols})
    ctxs = load(conn, market, symbols, as_of, hold, cfg)
    out = []
    for s in symbols:
        c = ctxs.get(s)
        if c is None:
            out.append({"symbol": s, "market": market, "as_of": as_of.isoformat(), "hold": hold, "checks": [], "verdict": None,
                        "mark": None, "text": "No prices stored for this stock.", "n_red": 0, "n_amber": 0, "n_support": 0, "n_unknown": 0})  # fmt: skip
            continue
        c.pool = (pool_info or {}).get(s, {})
        c.run = run or {}
        out.append(evaluate_ctx(c))
    return out


def pool_targets(conn, market: str, as_of: dt.date, point_in_time: bool = False) -> tuple[dict[str, dict], dict]:
    """Every stock to evaluate: the active pool plus the models' top list, with who put it there."""
    from . import pool as pool_mod

    info: dict[str, dict] = {}
    for e in pool_mod.active(conn, market, as_of):
        info[e["symbol"]] = {"context": "pool", "sources": e["sources"], "entries": e["entries"]}
    if point_in_time:  # a rebuild of a past day reads the pool run made for that day (or the newest before it), never a later one
        row = conn.execute("SELECT picks, top, walk FROM pool_runs WHERE market = %s AND as_of <= %s ORDER BY as_of DESC, created_at DESC LIMIT 1",
                           (market, as_of)).fetchone()  # fmt: skip
    else:
        row = conn.execute("SELECT picks, top, walk FROM pool_runs WHERE market = %s ORDER BY created_at DESC LIMIT 1", (market,)).fetchone()
    run: dict = {}
    if row:
        picks, top, walk = row
        run = {"voters": (walk or {}).get("voters") or []}
        for p in picks or []:
            d = info.setdefault(p["symbol"], {"context": "pool", "sources": [], "entries": []})
            d.update(scored=bool(p.get("scored")), chosen=bool(p.get("chosen")), agree=p.get("agree"))
        for t in top or []:
            d = info.setdefault(t["symbol"], {"context": "top", "sources": [], "entries": []})
            d.setdefault("scored", True)
            d.setdefault("chosen", False)
            d["top"] = True
    return info, run


def store(conn, market: str, rows: list[dict], contexts: dict[str, dict], version: int) -> int:
    n = 0
    for r in rows:
        if r["verdict"] is None:
            continue
        info = contexts.get(r["symbol"], {})
        conn.execute(
            """INSERT INTO evaluations (market, as_of, symbol, context, sources, hold_sessions, verdict, mark,
                   n_red, n_amber, n_support, n_unknown, checks, evaluator_version)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s)""",
            (market, r["as_of"], r["symbol"], info.get("context", "manual"), info.get("sources") or [], r["hold"],
             r["verdict"], r["mark"], r["n_red"], r["n_amber"], r["n_support"], r["n_unknown"],
             json.dumps(r["checks"], default=str), version))  # fmt: skip
        n += 1
    conn.commit()
    return n


def run_pool(conn, market: str, hold: int | None = None, as_of: dt.date | None = None) -> dict:
    """Evaluates the active pool and the models' top list, stores the evaluations, returns a summary.
    `as_of` redoes a past session (every check reads only data up to that close); it replaces that day's pool evaluations."""
    cfg = load_config()
    last = paper.last_session(conn, market)
    if last is None:
        return {"market": market, "ok": False, "reason": f"no {market} prices yet", "stocks": 0}
    if as_of is not None and as_of > last:
        return {"market": market, "ok": False, "reason": f"no {market} prices for {as_of} yet", "stocks": 0}
    past = as_of is not None and as_of < last
    as_of = as_of or last
    info, run = pool_targets(conn, market, as_of, point_in_time=past)
    if not info:
        return {"market": market, "ok": False, "reason": "the Recommended pool is empty; fill it first", "stocks": 0}
    rows = evaluate(conn, market, list(info), as_of, hold, info, run)
    if past:  # a rebuild replaces what that day already holds for these stocks
        conn.execute("DELETE FROM evaluations WHERE market = %s AND as_of = %s AND context IN ('pool', 'top') AND symbol = ANY(%s)", (market, as_of, list(info)))
    n = store(conn, market, rows, info, cfg["version"])
    by = {k: sum(r["verdict"] == k for r in rows) for k in ("red", "amber", "green")}
    return {"market": market, "ok": True, "as_of": as_of, "stocks": n, "verdicts": by, "version": cfg["version"],
            "results": [{"symbol": r["symbol"], "verdict": r["verdict"], "mark": r["mark"]} for r in rows], "rows": rows}


def latest(conn, market: str, symbols: list[str] | None = None) -> dict[str, dict]:
    """Latest stored evaluation per stock (without the checks), plus the verdict at its first
    evaluation in the last 30 days, so the card can say 'amber on entry, red now'."""
    rows = conn.execute(
        """SELECT DISTINCT ON (symbol) symbol, as_of, verdict, mark, n_red, n_amber, n_support, n_unknown, hold_sessions,
                  evaluator_version, created_at FROM evaluations WHERE market = %s AND (%s::text[] IS NULL OR symbol = ANY(%s))
           ORDER BY symbol, created_at DESC""", (market, symbols, symbols)).fetchall()  # fmt: skip
    first = dict(conn.execute(
        """SELECT DISTINCT ON (symbol) symbol, verdict FROM evaluations WHERE market = %s
           AND created_at >= now() - interval '30 days' ORDER BY symbol, created_at""", (market,)).fetchall())  # fmt: skip
    out = {}
    for s, as_of, v, mark, nr, na, ns, nu, hold, ver, created in rows:
        out[s] = {"as_of": as_of, "verdict": v, "mark": None if mark is None else float(mark), "n_red": nr, "n_amber": na, "n_support": ns,
                  "n_unknown": nu, "hold": hold, "version": ver, "created_at": created.isoformat(timespec="seconds"),
                  "first_verdict": first.get(s)}  # fmt: skip
    return out


def card(conn, market: str, symbol: str) -> dict | None:
    """The latest stored evaluation of a stock with all its checks, and its history."""
    symbol = symbol.upper()
    row = conn.execute(
        """SELECT as_of, context, sources, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, checks,
                  evaluator_version, created_at FROM evaluations WHERE market = %s AND symbol = %s
           ORDER BY created_at DESC LIMIT 1""", (market, symbol)).fetchone()  # fmt: skip
    if not row:
        return None
    hist = conn.execute(
        "SELECT as_of, verdict, mark, created_at FROM evaluations WHERE market = %s AND symbol = %s ORDER BY created_at DESC LIMIT 12",
        (market, symbol)).fetchall()  # fmt: skip
    as_of, ctx, sources, hold, v, mark, nr, na, ns, nu, checks, ver, created = row
    res = {"verdict": v, "mark": float(mark), "n_red": nr, "n_amber": na, "n_support": ns, "n_unknown": nu}
    return {"symbol": symbol, "market": market, "as_of": as_of, "context": ctx, "sources": sources, "hold": hold,
            "checks": checks, "text": summary_line(res), "version": ver, "created_at": created.isoformat(timespec="seconds"),
            "history": [{"as_of": a, "verdict": x, "mark": float(m), "created_at": t.isoformat(timespec="seconds")} for a, x, m, t in hist],
            "groups": GROUPS} | res  # fmt: skip


def text_report(res: dict, rows: list[dict]) -> str:
    v = res["verdicts"]
    head = f"Evaluator {res['market']} · close {res['as_of']} · {res['stocks']} stocks"
    lines = [f"{head} · {v['red']} red, {v['amber']} amber, {v['green']} green"]
    for r in sorted(rows, key=lambda x: (x["mark"] is None, -(x["mark"] or 0))):
        lines.append(f"  {r['symbol']:<14}{r['mark']!s:>5}  {r['text']}")
    return "\n".join(lines)
