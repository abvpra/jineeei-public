"""Strong results: does a big jump in quarterly profit lead to a +15% month?

The owner's rule (2026-10-26). A stock's results for quarter q, filed on date F, are "good" when:
  G1  net profit q vs q-1 (QoQ) > +30%
  G2  net profit q vs q-4 (YoY, same quarter last year) > +30%
  G3  P_q, P_q-1 and P_q-4 are all positive (growth from a loss is meaningless; loss-to-profit
      turnarounds are a separate set)
  G4  P_q >= Rs 10 cr (US: $5 M), and the stock is in the liquid universe the day before F
  G5  no loss in q-1..q-4 and no QoQ fall of more than 20% among them (needs q-5)
  G6  one consistent basis: consolidated if the stock reports it, else standalone
J&K Bank checks, reported (and used as variants or flags):
  Q1  profit backed by sales: revenue YoY >= +10% and >= a third of the profit growth
  Q4  the market confirms: reaction (close before F -> first close after F) >= 0 on >= 1.5x volume
  Q5  pre-results run-up, by fifth          Q6  the stock's own reaction to its last 4 results
  Q7  a QIP / OFS / preferential / rights / promoter sale filed in the 180 days before F,
      with no allotment or completion notice after it (flag)
  Q8  P/E vs peers (Marks valuation score), by fifth: cheap is not a buy signal by itself
  Q2  profit lifted by other income / exceptional gains (flag; thresholds in config/evaluator.toml [quality])
  Q3  banks: net interest income growing under half as fast as loans, other income a large share of
      income, or gross NPAs up (flag). Both need the quarterly lines the results parser stores since
      migration 0026; filings stored before that have none, so their flags stay off ("no data").

Trade: entry E1 at t0's close (t0 = first session after F), E2 at the next open, or E3 at the
close of t0+1 when Q4 confirms. Exit at the first close >= +target or <= -stop, else after `hold`
sessions. Costs as in the Movers study. Compared with: every results filing of the same stocks
(is it *good* results, or just results?) and random liquid stocks bought the same way on the
same days (luck band, 300 times). Fit = filings before the date splitting all filings 60/40;
check = after. A grid of thresholds and exits is chosen on fit only; its check result is the
honest number.

Filing dates. India: quarterly_results.available_on when it is the real filing date; a date equal
to the SEBI deadline is an estimate, so the nearest results date from the filings / board-meeting
notices is used, else the quarter is left out of the study. US: SEC frames store no filing date,
so the 8-K item 2.02 earnings-release date (`us-events`) is used, else the quarter is left out.
"""

from __future__ import annotations

import datetime as dt
import re
import tomllib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import data, movers
from . import results_study as rs

MIN_PROFIT = {"IN": 1e8, "US": 5e6}  # Rs 10 cr; $5 M
NEED_QUARTERS = 6  # q and q-1..q-5
MATCH_DAYS = 20  # a quarter "3 months back" may end this many days off
MAX_FILING_LAG = {"IN": 100, "US": 100}  # days after the quarter end a filing date can be
POOL_DAYS = 14  # filings this recent go to the Recommended pool (the pool keeps a pick 14 days)
HMAX = 40
ENTRIES = {"close_t0": "E1 · close of the first session after results",
           "open_t1": "E2 · next morning's open",
           "confirm": "E3 · close of the session after, if the reaction confirmed (≥0% on ≥1.5× volume)"}  # fmt: skip
GRID = {"growth": (0.2, 0.3, 0.5), "target": (0.10, 0.15, 0.20), "stop": (0.0, 0.05, 0.08, 0.10),
        "hold": (10, 20, 40)}  # fmt: skip

DILUTION = re.compile(
    r"\bqip\b|qualified institution|preferential (?:issue|allot)|rights issue|offer for sale|\bofs\b"
    r"|stake sale|sale of shares by (?:the )?promoter|block deal|further issue of", re.IGNORECASE)  # fmt: skip
DONE = re.compile(r"allot(?:ted|ment of)|closure of (?:the )?issue|issue closed|completion|completed|"
                  r"listing (?:and trading )?approval|outcome of (?:the )?(?:qip|issue)", re.IGNORECASE)  # fmt: skip


@dataclass
class SParams:
    growth_qoq: float = 0.30
    growth_yoy: float = 0.30
    drop: float = 0.20
    min_profit: float | None = None  # default per market
    target: float = 0.15
    stop: float = 0.08
    hold: int = 20
    entry: str = "close_t0"
    confirm_ret: float = 0.0
    confirm_vol: float = 1.5
    rev_min: float = 0.10  # Q1
    fit_share: float = 0.6
    cost: float | None = None

    def resolved(self, market: str) -> SParams:
        p = SParams(**asdict(self))
        p.min_profit = MIN_PROFIT.get(market, 1e8) if p.min_profit is None else p.min_profit
        p.cost = movers.COSTS.get(market, 0.002) if p.cost is None else p.cost
        return p


# ----------------------------------------------------------------------------- quarters


# the quarterly lines behind Q2 / Q3: this quarter (OI0 ...) and the same quarter a year earlier (OI4 ...)
QSRC = ["other_income", "exceptional", "interest_earned", "interest_expended", "advances", "gnpa_pct"]
QSRC_YA = ["other_income", "interest_earned", "interest_expended", "advances", "gnpa_pct"]
QCOLS = ["OI0", "EX0", "IE0", "IX0", "AD0", "NPA0", "OI4", "IE4", "IX4", "AD4", "NPA4"]


def _v(r, col: str) -> float:
    try:
        x = r[col]
    except (KeyError, TypeError):
        return np.nan
    return np.nan if x is None or pd.isna(x) else float(x)


def quality_flags(t: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(flag_oneoff, flag_bank, bank_lines) per row of a quarter / event table, by the Evaluator's B5 / B6 rules."""
    with open(CONFIG_DIR / "evaluator.toml", "rb") as f:
        cfg = tomllib.load(f).get("quality", {})
    n = len(t)
    if not n or "OI0" not in t:
        z = pd.Series(False, index=t.index)
        return z, z, z
    c = {k: t[k].astype(float) for k in ("P0", "P4", *QCOLS)}
    bank = c["IE0"].notna()
    lift = c["OI0"].fillna(0) + c["EX0"].fillna(0).clip(lower=0)
    known = c["OI0"].notna() | c["EX0"].notna()
    share = (lift / c["P0"]).where(c["P0"] > 0)
    dp = c["P0"] - c["P4"]
    grew = (c["P4"] > 0) & (dp > 0) & (dp / c["P4"] >= cfg.get("min_profit_growth", 0.15))
    driver = ((c["OI0"] - c["OI4"]) / dp).where(grew)
    oneoff = ~bank & known & ((share >= cfg.get("oneoff_share", 0.40)) | (driver >= cfg.get("growth_from_other", 0.60)))
    has_x = c["IX0"].notna()
    nii0 = np.where(has_x, c["IE0"] - c["IX0"], c["IE0"])
    nii4 = np.where(has_x, np.where(c["IX4"].notna(), c["IE4"] - c["IX4"], np.nan), c["IE4"])
    g_core = pd.Series(np.where(nii4 > 0, nii0 / nii4 - 1, np.nan), index=t.index)
    g_adv = pd.Series(np.where(c["AD4"] > 0, c["AD0"] / c["AD4"] - 1, np.nan), index=t.index)
    slow = (g_adv > 0) & (g_core < cfg.get("core_vs_loans", 0.5) * g_adv)
    oshare = c["OI0"] / (pd.Series(nii0, index=t.index) + c["OI0"])
    big_other = oshare > cfg.get("bank_other_share", 0.25)
    npa_up = (c["NPA0"] - c["NPA4"]) >= cfg.get("npa_rise", 0.5)
    return oneoff.fillna(False).astype(bool), (bank & (slow | big_other | npa_up)).fillna(False).astype(bool), bank


def load_quarters(conn, market: str) -> pd.DataFrame:
    return data.query(
        """SELECT symbol, period_end, consolidated, revenue, net_profit, available_on, source,
                  other_income, exceptional, interest_earned, interest_expended, advances, gnpa_pct
           FROM quarterly_results WHERE market = %(m)s AND net_profit IS NOT NULL""",
        {"m": market}, conn)  # fmt: skip


def _deadline(end: pd.Timestamp) -> pd.Timestamp:
    return end + pd.Timedelta(days=60 if end.month == 3 else 45)


def quarter_table(q: pd.DataFrame, events: pd.DataFrame | None, market: str) -> pd.DataFrame:
    """One row per stock and quarter: the basis used, the filing date (real or not), profit of
    q..q-5, revenue of q, q-1, q-4 and the growth figures."""
    cols = ["symbol", "period_end", "basis", "filing_date", "date_real", "date_source",
            "P0", "P1", "P2", "P3", "P4", "P5", "R0", "R1", "R4", "qoq", "yoy", "rev_yoy",
            "np_yoy", "any_loss", "worst_drop", "have6", "quarters_stored", *QCOLS]  # fmt: skip
    if q is None or q.empty:
        return pd.DataFrame(columns=cols)
    q = q.copy()
    q["period_end"] = pd.to_datetime(q["period_end"])
    q["available_on"] = pd.to_datetime(q["available_on"])
    res = movers.results_dates(events)
    by_res = {s: g["filing_date"].sort_values().to_numpy(dtype="datetime64[ns]")
              for s, g in res.groupby("symbol")} if len(res) else {}  # fmt: skip
    lag = pd.Timedelta(days=MAX_FILING_LAG.get(market, 100))
    out = []
    for sym, g in q.groupby("symbol"):
        series = {}
        for basis in (True, False):
            b = (
                g.loc[g["consolidated"] == basis]
                .drop_duplicates("period_end")
                .sort_values("period_end")
            )
            if len(b):
                series[basis] = b.set_index("period_end")
        ends = sorted(g["period_end"].unique())
        stored = len(ends)
        rd = by_res.get(sym)
        for e in ends:
            e = pd.Timestamp(e)
            pick = None
            for basis in (True, False):  # G6: consolidated first
                s = series.get(basis)
                if (
                    s is not None
                    and e in s.index
                    and _back(s, e, 1) is not None
                    and _back(s, e, 4) is not None
                ):
                    pick = basis
                    break
            if pick is None:
                pick = bool(True in series and e in series[True].index)
            s = series.get(pick)
            if s is None or e not in s.index:
                continue
            rows = [s.loc[e]] + [_back(s, e, k) for k in range(1, 6)]
            P = [
                np.nan if r is None or pd.isna(r["net_profit"]) else float(r["net_profit"])
                for r in rows
            ]
            R = [
                np.nan if r is None or pd.isna(r["revenue"]) else float(r["revenue"]) for r in rows
            ]
            # filing date: the real one if stored, else a results date from the filings / notices
            avail = g.loc[g["period_end"] == e, "available_on"].dropna()
            real = [
                d for d in avail if not (market == "IN" and d == _deadline(e)) and market == "IN"
            ]
            fd, src, ok = None, None, False
            if real:
                fd, src, ok = min(real), "results filing", True
            elif rd is not None:
                m = rd[(rd > np.datetime64(e)) & (rd <= np.datetime64(e + lag))]
                if len(m):
                    fd, src, ok = pd.Timestamp(m[0]), "results date (filings / 8-K)", True
            if fd is None:
                fd, src = (min(avail) if len(avail) else _deadline(e)), "estimated (deadline)"
            g1 = lambda a, b: a / b - 1 if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan
            drops = [P[j] / P[j + 1] - 1 for j in range(1, 5)
                     if np.isfinite(P[j]) and np.isfinite(P[j + 1]) and P[j + 1] > 0]  # fmt: skip
            out.append((sym, e, "consolidated" if pick else "standalone", fd, ok, src, *P, R[0], R[1], R[4],
                        g1(P[0], P[1]), g1(P[0], P[4]), g1(R[0], R[4]), g1(P[0], P[4]),
                        any(np.isfinite(x) and x <= 0 for x in P[1:5]),
                        min(drops) if drops else np.nan,
                        all(np.isfinite(x) for x in P), stored,
                        *(_v(rows[0], c) for c in QSRC), *(_v(rows[4], c) for c in QSRC_YA)))  # fmt: skip
    t = pd.DataFrame(out, columns=cols)
    return t.sort_values(["symbol", "period_end"]).reset_index(drop=True)


def _back(s: pd.DataFrame, e: pd.Timestamp, k: int):
    target = e - pd.DateOffset(months=3 * k)
    d = np.abs((s.index - target).days)
    i = int(np.argmin(d)) if len(d) else -1
    return s.iloc[i] if i >= 0 and d[i] <= MATCH_DAYS else None


def screen(t: pd.DataFrame, p: SParams) -> pd.DataFrame:
    """Adds G1..G5, Q1, good, turnaround columns (p must be resolved)."""
    t = t.copy()
    if t.empty:
        for c in ("g1", "g2", "g3", "g4", "g5", "good", "q1", "turnaround"):
            t[c] = pd.Series(dtype=bool)
        return t
    t["g3"] = (t["P0"] > 0) & (t["P1"] > 0) & (t["P4"] > 0)
    t["g4"] = t["P0"] >= p.min_profit
    t["g1"] = t["g3"] & (t["qoq"] > p.growth_qoq)
    t["g2"] = t["g3"] & (t["yoy"] > p.growth_yoy)
    t["g5"] = t["have6"] & ~t["any_loss"] & (t["worst_drop"].fillna(0) > -p.drop)
    t["good"] = t["g1"] & t["g2"] & t["g3"] & t["g4"] & t["g5"]
    t["q1"] = (t["rev_yoy"] >= p.rev_min) & (t["rev_yoy"] >= t["yoy"] / 3)
    t["turnaround"] = (
        (t["P0"] >= p.min_profit)
        & ((t["P1"] <= 0) | (t["P4"] <= 0))
        & t["P1"].notna()
        & t["P4"].notna()
    )
    return t


# ----------------------------------------------------------------------------- flags


def load_dilution_news(conn, market: str) -> pd.DataFrame:
    try:
        return data.query(
            """SELECT symbol, published_at, headline || ' ' || coalesce(summary, '') AS text FROM news_items
               WHERE market = %(m)s AND (headline || ' ' || coalesce(summary, '')) ~* %(r)s""",
            {"m": market, "r": r"qip|qualified institution|preferential|rights issue|offer for sale|\mofs\M"
                                r"|stake sale|block deal|further issue|allot|closure of|completion|completed"},
            conn)  # fmt: skip
    except Exception:  # noqa: BLE001
        conn.rollback()
        return pd.DataFrame(columns=["symbol", "published_at", "text"])


def dilution_flags(ev: pd.DataFrame, news: pd.DataFrame | None) -> pd.Series:
    """Q7 per event: a supply filing in the 180 days before the filing date without an allotment /
    completion notice after it."""
    out = pd.Series(False, index=ev.index)
    if news is None or news.empty or ev.empty:
        return out
    n = news.assign(t=pd.to_datetime(news["published_at"], utc=True).dt.tz_localize(None))
    n["supply"] = n["text"].str.contains(DILUTION)
    n["done"] = n["text"].str.contains(DONE)
    by = {s: g.sort_values("t") for s, g in n.groupby("symbol")}
    for i, r in ev.iterrows():
        g = by.get(r["symbol"])
        if g is None:
            continue
        f = pd.Timestamp(r["filing_date"])
        w = g.loc[(g["t"] >= f - pd.Timedelta(days=180)) & (g["t"] <= f + pd.Timedelta(days=1))]
        sup = w.loc[w["supply"] & ~w["done"]]
        if len(sup):
            last = sup["t"].iloc[-1]
            out[i] = not bool((w.loc[w["t"] > last, "done"]).any())
    return out


def add_flags(ev: pd.DataFrame, news: pd.DataFrame | None, filings: pd.DataFrame | None,
              panel: rs.Panel, hold: int) -> pd.DataFrame:  # fmt: skip
    ev = ev.copy()
    ev["flag_dilution"] = dilution_flags(ev, news)
    ev["flag_falls"] = (ev["past_react"] <= -0.03) | (ev["past_drops"] >= 2)
    ev["flag_oneoff"], ev["flag_bank"], ev["bank_lines"] = quality_flags(ev)
    nxt = np.zeros(len(ev), bool)
    if filings is not None and len(filings):
        by = {
            s: g["filing_date"].sort_values().to_numpy(dtype="datetime64[ns]")
            for s, g in filings.groupby("symbol")
        }
        idx = panel.index.to_numpy(dtype="datetime64[ns]")
        for j, r in enumerate(ev.itertuples()):
            d = by.get(r.symbol)
            if d is None:
                continue
            later = d[d > np.datetime64(r.filing_date + pd.Timedelta(days=movers.CLUSTER_DAYS))]
            if len(later):
                pre = np.searchsorted(idx, later[0], side="left") - 1
                nxt[j] = pre <= r.t0 + hold
    ev["flag_next_results"] = nxt
    return ev


# ----------------------------------------------------------------------------- trades


def entry_point(
    panel: rs.Panel, ev: pd.DataFrame, entry: str, p: SParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(entry session, entry price, first path row) per event; -1 where there is no trade."""
    t0 = ev["t0"].to_numpy(dtype=int)
    k = ev["col"].to_numpy(dtype=int)
    n = panel.n
    if entry == "close_t0":
        e = t0.copy()
        price = np.where(e < n, panel.C[np.minimum(e, n - 1), k], np.nan)
        first = e + 1
    elif entry == "open_t1":
        e = t0 + 1
        price = np.where(e < n, panel.A[np.minimum(e, n - 1), k], np.nan)
        first = e
    else:  # confirm
        ok = (ev["react"] >= p.confirm_ret).to_numpy() & (
            ev["react_vol"] >= p.confirm_vol
        ).to_numpy()
        e = np.where(ok, t0 + 1, -1)
        price = np.where((e >= 0) & (e < n), panel.C[np.clip(e, 0, n - 1), k], np.nan)
        first = e + 1
    e = np.where(np.isfinite(price) & (price > 0) & (e < n), e, -1)
    return e, price, first


def paths_for(panel: rs.Panel, cols: np.ndarray, price: np.ndarray, first: np.ndarray,
              h: int = HMAX) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(h x events) path of close / entry - 1, the last close carried forward where a stock stops
    trading; and how many rows of each path exist yet."""
    n = panel.n
    P = np.full((h, len(cols)), np.nan)
    avail = np.zeros(len(cols), dtype=int)
    for j, (k, pr, f) in enumerate(zip(cols, price, first, strict=True)):
        if not np.isfinite(pr) or f < 0 or f >= n:
            continue
        seg = panel.C[f : min(n, f + h), k]
        seg = pd.Series(seg).ffill().to_numpy()
        P[: len(seg), j] = np.clip(seg / pr - 1, -0.95, 3.0)
        avail[j] = len(seg)
    return P, avail


def outcomes(P: np.ndarray, avail: np.ndarray, target: float, stop: float, hold: int,
             cost: float) -> pd.DataFrame:  # fmt: skip
    """Trade result per event on the first `hold` rows: net return, sessions held, whether it
    touched +target / -10% at a close, and whether the result is final yet."""
    sub = P[:hold]
    gross, held = movers.trade_outcome(sub, target, stop)
    done = avail >= hold
    # a trade that already hit the target or the stop is final even before `hold` rows exist
    up = sub >= target
    dn = sub <= -stop if stop > 0 else np.zeros_like(up)
    early = (up | dn).any(axis=0)
    final = done | (early & (avail > 0))
    touch = np.nanmax(np.where(np.isfinite(sub), sub, -9), axis=0) >= target
    down10 = np.nanmin(np.where(np.isfinite(sub), sub, 9), axis=0) <= -0.10
    return pd.DataFrame({"net": np.where(final, gross - cost, np.nan), "held": held, "touch": touch,
                         "down10": down10, "final": final})  # fmt: skip


def stats(o: pd.DataFrame) -> dict:
    x = o.loc[o["final"], "net"].to_numpy(dtype=float)
    st = rs.summary(x)
    if st["n"]:
        f = o.loc[o["final"]]
        st |= {"hit_target": float(f["touch"].mean()), "hit_down10": float(f["down10"].mean()),
               "avg_held": float(f["held"].mean())}  # fmt: skip
    return st


class Luck:
    """Random liquid stocks bought the same way on the same days."""

    def __init__(self, panel: rs.Panel, p: SParams, entry: str):
        self.panel, self.p, self.entry = panel, p, entry
        self.cache: dict[tuple, np.ndarray] = {}

    def pool(self, e: int, target: float, stop: float, hold: int) -> np.ndarray:
        key = (e, target, stop, hold)
        if key not in self.cache:
            pn = self.panel
            a = e if self.entry != "open_t1" else e - 1  # membership known at the decision close
            ids = np.flatnonzero(pn.M[a] & np.isfinite(pn.C[a]))
            if self.entry == "open_t1":
                price, first = pn.A[e, ids], np.full(len(ids), e)
            else:
                price, first = pn.C[e, ids], np.full(len(ids), e + 1)
            P, avail = paths_for(pn, ids, price, first, hold)
            o = outcomes(P, avail, target, stop, hold, self.p.cost)
            net = o.loc[o["final"], "net"].to_numpy(dtype=float)
            # a stock that did not trade on its first day has an all-NaN path and a NaN result; one NaN in the pool made every luck-band
            # draw NaN, and the page showed "— … —" for the band. Only real results are drawn from.
            self.cache[key] = net[np.isfinite(net)]
        return self.cache[key]

    def band(self, entries: np.ndarray, target: float, stop: float, hold: int, rng,
             reps: int = rs.REPS) -> list[float] | None:  # fmt: skip
        sums, n = np.zeros(reps), 0
        for e in entries:
            pool = self.pool(int(e), target, stop, hold)
            if len(pool):
                sums += pool[rng.integers(0, len(pool), size=reps)]
                n += 1
        if n == 0:
            return None
        return [float(x) for x in np.percentile(sums / n, [2.5, 50, 97.5])]


# ----------------------------------------------------------------------------- the study


def build_events(panel: rs.Panel, qt: pd.DataFrame, p: SParams, news=None, filings=None,
                 valuation=None, sectors=None) -> pd.DataFrame:  # fmt: skip
    q = qt.loc[qt["date_real"]].copy()
    if q.empty:
        return pd.DataFrame()
    ev = rs.event_table(panel, q, rs.RParams(drifts=(5, 20)), qt, valuation, sectors)
    if ev.empty:
        return ev
    ev = screen(ev, p)
    return add_flags(ev, news, filings, panel, p.hold)


def _size_bucket(v: float, market: str) -> str:
    cr = 1e7 if market == "IN" else 1e6
    lo, hi = (50, 250) if market == "IN" else (50, 500)
    unit = "cr" if market == "IN" else "M"
    if not np.isfinite(v):
        return "unknown"
    x = v / cr
    return f"< {lo} {unit}" if x < lo else f"{lo}–{hi} {unit}" if x < hi else f"> {hi} {unit}"


def study(panel: rs.Panel, ev: pd.DataFrame, qt: pd.DataFrame, market: str, p: SParams | None = None,
          seed: int = 0) -> dict:  # fmt: skip
    p = (p or SParams()).resolved(market)
    cov = coverage(qt, ev)
    if ev.empty:
        return {"ok": False, "reason": "no quarterly results with a real filing date and prices around it",
                "coverage": cov, "params": asdict(p)}  # fmt: skip
    ev = ev.loc[ev["member"]].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    split_date = ev["t0_date"].sort_values().iloc[min(len(ev) - 1, int(len(ev) * p.fit_share))]
    fit = (ev["t0_date"] < split_date).to_numpy()

    # paths per entry style, once (HMAX rows), then any exit can be read off them
    pk = {}
    for entry in ENTRIES:
        e, price, first = entry_point(panel, ev, entry, p)
        P, avail = paths_for(panel, ev["col"].to_numpy(dtype=int), price, first)
        pk[entry] = (e, P, avail)
    e, P, avail = pk[p.entry]
    o = outcomes(P, avail, p.target, p.stop, p.hold, p.cost)
    ev = ev.assign(net=o["net"].to_numpy(), touch=o["touch"].to_numpy(), down10=o["down10"].to_numpy(),
                   final=o["final"].to_numpy(), held=o["held"].to_numpy(), entry_t=e)  # fmt: skip
    luck = Luck(panel, p, p.entry)
    traded = ev["entry_t"] >= 0
    sets = {"good": ev["good"], "good_q1": ev["good"] & ev["q1"], "turnaround": ev["turnaround"],
            "all": pd.Series(True, index=ev.index)}  # fmt: skip
    out_sets = {}
    for name, m in sets.items():
        m = (m & traded).to_numpy()
        row = {"events": int(m.sum())}
        for label, pm in (("all", np.ones(len(ev), bool)), ("fit", fit), ("check", ~fit)):
            sel = m & pm
            st = stats(ev.loc[sel])
            band = luck.band(ev.loc[sel & ev["final"].to_numpy(), "entry_t"].to_numpy(),
                             p.target, p.stop, p.hold, rng)  # fmt: skip
            row[label] = st | {"band": band, "verdict": rs.verdict(st, band)}
        out_sets[name] = row

    # by year / size / pre-run / confirmation / sector / valuation / checks (good events, all period)
    g = ev.loc[ev["good"] & traded]
    a = ev.loc[traded]
    edges = _edges(a["prerun20"])
    vedges = _edges(a["valuation"])
    br = {
        "year": _group(g, a, lambda d: d["year"].astype(int).astype(str)),
        "size": _group(g, a, lambda d: d["P0"].map(lambda v: _size_bucket(v, market))),
        "prerun": _group(g, a, lambda d: _fifth(d["prerun20"], edges)),
        "confirmed": _group(g, a, lambda d: np.where((d["react"] >= p.confirm_ret) & (d["react_vol"] >= p.confirm_vol),
                                                     "confirmed (≥0% on ≥1.5× vol)", "not confirmed")),
        "sector": _group(g, a, lambda d: np.where(d["bank"], "banks / financials", "others")),
        "valuation": _group(g, a, lambda d: _fifth(d["valuation"], vedges)),
        "q1": _group(g, a, lambda d: np.where(d["q1"], "revenue backs profit (Q1)", "revenue doesn't (Q1 fails)")),
        "dilution": _group(g, a, lambda d: np.where(d["flag_dilution"], "pending dilution (Q7)", "none found")),
        "falls": _group(g, a, lambda d: np.where(d["flag_falls"], "falls on results (Q6)", "doesn't")),
        "oneoff": _group(g, a, lambda d: np.where(d["flag_oneoff"], "other income / one-offs (Q2)", "not flagged")),
        "bank_core": _group(g, a, lambda d: np.where(d["flag_bank"], "weak core income (Q3)",
                                                     np.where(d["bank_lines"], "core income fine", "not a bank / no lines"))),
    }  # fmt: skip

    grid = _grid(panel, ev, pk, p, fit, rng)
    funnel = _funnel(qt, ev, p)
    examples = _examples(
        ev.loc[ev["good"]].sort_values("t0_date", ascending=False).head(40), p, market
    )
    return {
        "ok": True, "market": market, "params": asdict(p), "entries": ENTRIES,
        "window": [ev["t0_date"].min().date().isoformat(), ev["t0_date"].max().date().isoformat()],
        "split": split_date.date().isoformat(), "fit_events": int(fit.sum()), "check_events": int((~fit).sum()),
        "sets": out_sets, "breakdowns": br, "grid": grid, "funnel": funnel, "coverage": cov,
        "examples": examples, "min_events": rs.MIN_EVENTS,
        "computed": dt.datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip


def _edges(s: pd.Series) -> np.ndarray | None:
    x = s.to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return np.quantile(x, [0.2, 0.4, 0.6, 0.8]) if len(x) >= 25 else None


def _fifth(s: pd.Series, edges) -> np.ndarray:
    x = s.to_numpy(dtype=float)
    if edges is None:
        return np.full(len(x), "no data", dtype=object)
    q = np.searchsorted(edges, x, side="right")
    lab = np.array([f"{i + 1}{'st' if i == 0 else 'nd' if i == 1 else 'rd' if i == 2 else 'th'} fifth" for i in range(5)],
                   dtype=object)  # fmt: skip
    return np.where(np.isfinite(x), lab[np.clip(q, 0, 4)], "no data")


def _group(good: pd.DataFrame, allv: pd.DataFrame, key) -> list[dict]:
    rows = {}
    for label, d in (("good", good), ("all", allv)):
        if d.empty:
            continue
        k = pd.Series(key(d), index=d.index)
        for name, sub in d.groupby(k):
            rows.setdefault(str(name), {"group": str(name)})[label] = stats(sub)
    return sorted(rows.values(), key=lambda r: r["group"])


def _grid(panel: rs.Panel, ev: pd.DataFrame, pk: dict, p: SParams, fit: np.ndarray, rng) -> dict:
    """Thresholds x exits on the good events of the chosen entry; best cell chosen on fit only,
    then judged on the check period against its own luck band."""
    e, P, avail = pk[p.entry]
    cells = []
    base3 = ev["g3"] & ev["g4"] & ev["g5"] & (e >= 0)
    for g in GRID["growth"]:
        m = (base3 & (ev["qoq"] > g) & (ev["yoy"] > g)).to_numpy()
        for h in GRID["hold"]:
            for tg in GRID["target"]:
                for st in GRID["stop"]:
                    o = outcomes(P[:, m], avail[m], tg, st, h, p.cost)
                    f, c = fit[m], ~fit[m]
                    sf, sc = stats(o.loc[f]), stats(o.loc[c])
                    cells.append({"growth": g, "hold": h, "target": tg, "stop": st,
                                  "all": stats(o), "fit": sf, "check": sc})  # fmt: skip
    ok = [
        c
        for c in cells
        if c["fit"].get("n", 0) >= rs.MIN_EVENTS and c["fit"].get("lcb") is not None
    ]
    best = max(ok, key=lambda c: c["fit"]["lcb"]) if ok else None
    if best:
        g = best["growth"]
        m = (base3 & (ev["qoq"] > g) & (ev["yoy"] > g)).to_numpy() & ~fit
        o = outcomes(P[:, m], avail[m], best["target"], best["stop"], best["hold"], p.cost)
        ents = e[m][o["final"].to_numpy()]
        band = Luck(panel, p, p.entry).band(ents, best["target"], best["stop"], best["hold"], rng)
        best = dict(best) | {"check_band": band, "check_verdict": rs.verdict(best["check"], band)}
    return {"cells": cells, "best": best, "dims": GRID, "entry": p.entry}


def _funnel(qt: pd.DataFrame, ev: pd.DataFrame, p: SParams) -> list[dict]:
    steps = [("Quarterly results stored", len(qt)),
             ("…with a real filing date", int(qt["date_real"].sum()) if len(qt) else 0),
             ("…with prices around it (liquid universe history)", len(ev)),
             ("…liquid the day before the filing", int(ev["member"].sum()) if len(ev) else 0)]  # fmt: skip
    if len(ev):
        m = ev["member"] & ev["have6"]
        g3 = m & ev["g3"]
        g4 = g3 & ev["g4"]
        g1 = g4 & ev["g1"]
        g2 = g1 & ev["g2"]
        steps += [("…6 quarters stored (q to q-5)", int(m.sum())),
                  ("G3 · profit positive in q, q-1, q-4", int(g3.sum())),
                  ("G4 · profit ≥ minimum size", int(g4.sum())),
                  (f"G1 · QoQ profit > {p.growth_qoq:.0%}", int(g1.sum())),
                  (f"G2 · YoY profit > {p.growth_yoy:.0%}", int(g2.sum())),
                  (f"G5 · no loss / no fall > {p.drop:.0%} in the last 4 quarters", int((g2 & ev["good"]).sum())),
                  ("Q1 · and revenue backs the profit", int((g2 & ev["good"] & ev["q1"]).sum()))]  # fmt: skip
    return [{"step": a, "n": int(b)} for a, b in steps]


def coverage(qt: pd.DataFrame, ev: pd.DataFrame | None = None) -> dict:
    """How deep the stored results history is: the rule needs q..q-5 before every filing."""
    if qt is None or qt.empty:
        return {"stocks": 0, "quarters": 0}
    per = qt.groupby("symbol").size()
    years = qt.assign(y=pd.to_datetime(qt["period_end"]).dt.year).groupby("y")
    return {
        "stocks": int(per.size), "quarters": len(qt), "median_quarters": float(per.median()),
        "stocks_6plus": int((per >= NEED_QUARTERS).sum()),
        "earliest": pd.Timestamp(qt["period_end"].min()).date().isoformat(),
        "latest": pd.Timestamp(qt["period_end"].max()).date().isoformat(),
        "real_dates": float(qt["date_real"].mean()),
        "by_year": [{"year": int(y), "quarters": len(g), "real_dates": int(g["date_real"].sum()),
                     "with_6": int(g["have6"].sum())} for y, g in years],
        "basis": {str(k): int(v) for k, v in qt["basis"].value_counts().items()},
    }  # fmt: skip


def _examples(ev: pd.DataFrame, p: SParams, market: str) -> list[dict]:
    return [_row(r, market) for _, r in ev.iterrows()]


def _row(r, market: str) -> dict:
    f = lambda k: None if k not in r or pd.isna(r[k]) else float(r[k])
    return {"symbol": r["symbol"], "period_end": pd.Timestamp(r["period_end"]).date().isoformat(),
            "filing_date": pd.Timestamp(r["filing_date"]).date().isoformat(),
            "t0": pd.Timestamp(r["t0_date"]).date().isoformat() if "t0_date" in r and pd.notna(r.get("t0_date")) else None,
            "basis": r["basis"], "profit": f("P0"), "qoq": f("qoq"), "yoy": f("yoy"), "rev_yoy": f("rev_yoy"),
            "quarters": [f(f"P{k}") for k in range(5, -1, -1)],
            "react": f("react"), "react_vol": f("react_vol"), "prerun20": f("prerun20"),
            "past_react": f("past_react"), "valuation": f("valuation"),
            "q1": bool(r.get("q1")), "flag_dilution": bool(r.get("flag_dilution")),
            "flag_falls": bool(r.get("flag_falls")), "flag_next_results": bool(r.get("flag_next_results")),
            "flag_oneoff": bool(r.get("flag_oneoff")), "flag_bank": bool(r.get("flag_bank")),
            "net": f("net"), "touch": None if pd.isna(r.get("touch")) or not r.get("final") else bool(r.get("touch")),
            "final": bool(r.get("final")) if "final" in r else None, "held": f("held")}  # fmt: skip


# ----------------------------------------------------------------------------- loading and running


def load(conn, market: str, years: int = 5) -> dict:
    inp = rs.load(conn, market, years)
    if inp.get("ok"):
        inp["news"] = load_dilution_news(conn, market)
    return inp


def run(
    conn, market: str, years: int = 5, p: SParams | None = None, inp: dict | None = None
) -> dict:
    inp = inp or load(conn, market, years)
    if not inp.get("ok"):
        return inp
    p = (p or SParams()).resolved(market)
    panel = rs.Panel(inp["px"])
    qt = inp["quarters"]
    ev = build_events(
        panel, qt, p, inp.get("news"), inp["filings"], inp["valuation"], inp["sectors"]
    )
    r = study(panel, ev, qt, market, p)
    r["current"] = current_from(panel, qt, p, inp.get("news"), inp["filings"], inp["end"], market)
    return r | {"years": years}


def pullback_study(panel: rs.Panel, ev: pd.DataFrame, filings: pd.DataFrame, market: str, **kw) -> dict:
    """"Buy the half pullback after a strong results jump" (research/pullback.py) on this study's good quarters (those with a positive
    reaction): the same events, a limit below T0's close instead of E1 / E2 / E3, exits v0 / p_hold plus a story-failed stop."""
    from . import pullback

    g = ev.loc[ev["good"] & ev["member"]].reset_index(drop=True) if len(ev) else ev
    return pullback.run_events(panel, market, filings, g, label=pullback.SOURCES["strong"], **kw)


def current_from(panel: rs.Panel, qt: pd.DataFrame, p: SParams, news, filings, as_of: dt.date,
                 market: str, days: int = POOL_DAYS) -> list[dict]:  # fmt: skip
    """Stocks whose results filed in the last `days` days pass G1-G6 (and were liquid the day
    before the filing). Reaction and flags are shown where the prices exist yet."""
    if qt is None or qt.empty:
        return []
    p = p.resolved(market) if p.min_profit is None else p
    recent = qt.loc[qt["date_real"] & (qt["filing_date"] >= pd.Timestamp(as_of - dt.timedelta(days=days)))
                    & (qt["filing_date"] <= pd.Timestamp(as_of))]  # fmt: skip
    recent = screen(recent, p)
    recent = recent.loc[recent["good"]]
    if recent.empty:
        return []
    pre, t0 = movers.filing_sessions(panel.index, recent["filing_date"])
    rows = []
    for (_, r), a, t in zip(recent.iterrows(), pre, t0, strict=True):
        cols = panel.sym_cols.get(r["symbol"])
        if not cols or a < 0:
            continue
        k = rs._member_col(cols, panel.M, panel.C, int(a))
        if k is None or not panel.M[int(a), k]:
            continue
        row = r.to_dict() | {
            "col": k,
            "pre": int(a),
            "t0": int(t),
            "t0_date": panel.index[t] if t < panel.n else pd.NaT,
        }
        base = np.nanmean(panel.V[max(0, a - 19) : a + 1, k])
        if t < panel.n and np.isfinite(panel.C[t, k]) and panel.C[a, k] > 0:
            row["react"] = float(panel.C[t, k] / panel.C[a, k] - 1)
            row["react_vol"] = (
                float(np.nanmax(panel.V[a + 1 : t + 1, k]) / base) if base and base > 0 else np.nan
            )
        row["prerun20"] = panel.ret(k, a - 20, a)
        row["close"] = float(panel.C[-1, k]) if np.isfinite(panel.C[-1, k]) else None
        rows.append(row)
    if not rows:
        return []
    cur = pd.DataFrame(rows)
    cur["flag_dilution"] = dilution_flags(cur, news)
    cur["flag_oneoff"], cur["flag_bank"], cur["bank_lines"] = quality_flags(cur)
    cur["rank_key"] = np.minimum(cur["qoq"], cur["yoy"])
    cur = cur.sort_values("rank_key", ascending=False)
    out = []
    for _, r in cur.iterrows():
        d = _row(r, market)
        d["close"] = r.get("close")
        d["signal_date"] = (pd.Timestamp(r["t0_date"]).date() if pd.notna(r.get("t0_date"))
                            else pd.Timestamp(panel.index[-1]).date()).isoformat()  # fmt: skip
        d["confirmed"] = bool(d["react"] is not None and d["react"] >= p.confirm_ret
                              and (d["react_vol"] or 0) >= p.confirm_vol)  # fmt: skip
        out.append(d)
    return out


def current(conn, market: str, p: SParams | None = None, days: int = POOL_DAYS) -> list[dict]:
    """The latest qualifying filings, loading only what that needs (about 14 months of prices)."""
    end = rs.last_session(conn, market)
    if end is None:
        return []
    px = data.prices(market, end - dt.timedelta(days=days + 40), end, universe=f"{market}_LIQ",
                     history_days=40, conn=conn)  # fmt: skip
    if px.empty:
        return []
    events, _ = movers.inputs(conn, market, end - dt.timedelta(days=500), end)
    qt = quarter_table(load_quarters(conn, market), events, market)
    p = (p or SParams()).resolved(market)
    return current_from(
        rs.Panel(px), qt, p, load_dilution_news(conn, market), None, end, market, days
    )


def pool_note(r: dict, market: str) -> str:
    pc = lambda v: "—" if v is None else f"{v:+.0%}"
    flags = [x for x, k in (("pending dilution", "flag_dilution"), ("profit from other income / one-offs", "flag_oneoff"),
                            ("weak bank core income", "flag_bank")) if r.get(k)]  # fmt: skip
    if not r.get("q1"):
        flags.append("revenue doesn't back profit")
    parts = [f"Profit {pc(r['qoq'])} q/q, {pc(r['yoy'])} y/y", f"revenue {pc(r['rev_yoy'])} y/y",
             f"filed {r['filing_date']}"]  # fmt: skip
    if r.get("react") is not None:
        parts.append(f"reaction {r['react']:+.1%} on {r['react_vol'] or 0:.1f}× vol")
    if flags:
        parts.append("flags: " + ", ".join(flags))
    return " · ".join(parts)[:200]


def _band(b) -> str:
    return f"{b[0]:+.2%}..{b[2]:+.2%}" if b else "—"


def text_report(r: dict) -> str:
    if not r.get("ok"):
        c = r.get("coverage") or {}
        return f"Strong results: {r.get('reason')}" + (
            f" (stored: {c.get('quarters', 0)} quarters of {c.get('stocks', 0)} stocks)"
            if c
            else ""
        )
    p = r["params"]
    pc = lambda v: "—" if v is None else f"{v:+.2%}"
    pp = lambda v: "—" if v is None else f"{v:.0%}"
    c = r["coverage"]
    L = [f"Strong results · {r['market']} · filings {r['window'][0]} to {r['window'][1]} · fit before {r['split']}",
         (f"Rule: profit > {p['growth_qoq']:.0%} q/q and > {p['growth_yoy']:.0%} y/y, positive bases, no loss / fall > {p['drop']:.0%} "
          f"in the last 4 quarters, profit ≥ {p['min_profit']:,.0f}"),
         f"Trade: {ENTRIES[p['entry']]}; +{p['target']:.0%} / -{p['stop']:.0%} / {p['hold']} sessions; costs {p['cost']:.2%}",
         (f"History: {c['quarters']} quarters of {c['stocks']} stocks, median {c['median_quarters']:.0f} per stock, "
          f"{c['stocks_6plus']} with 6+, earliest {c['earliest']}, real filing dates {c['real_dates']:.0%}"), "",
         "Funnel:"] + [f"  {x['step']:58} {x['n']:>6}" for x in r["funnel"]] + ["",
         f"{'Set':24} {'events':>6} {'hit +' + format(p['target'], '.0%'):>8} {'avg':>8} {'win':>6}  check: {'avg':>8} {'n':>4} band                 verdict"]  # fmt: skip
    names = {"good": "Good results (G1-G6)", "good_q1": "Good + revenue (Q1)", "turnaround": "Turnaround (loss→profit)",
             "all": "All results"}  # fmt: skip
    for k, x in r["sets"].items():
        a, ch = x["all"], x["check"]
        bs = _band(ch.get("band"))
        L.append(f"{names[k]:24} {x['events']:>6} {pp(a.get('hit_target')):>8} {pc(a.get('avg')):>8} {pp(a.get('win')):>6}  "
                 f"       {pc(ch.get('avg')):>8} {ch.get('n', 0):>4} {bs:20} {ch['verdict']}")  # fmt: skip
    best = r["grid"]["best"]
    if best:
        L += ["", (f"Best grid cell on fit: growth > {best['growth']:.0%}, +{best['target']:.0%} / -{best['stop']:.0%} / "
                   f"{best['hold']} sessions: fit {pc(best['fit']['avg'])} ({best['fit']['n']}), check {pc(best['check'].get('avg'))} "
                   f"({best['check'].get('n', 0)}), luck band {_band(best['check_band'])} — {best['check_verdict']}; only the check counts")]  # fmt: skip
    cur = r.get("current") or []
    L += ["", f"Qualifying now (filed in the last {POOL_DAYS} days): {len(cur)}"]
    for x in cur[:20]:
        L.append(f"  {x['symbol']:14} {pool_note(x, r['market'])}")
    return "\n".join(L)
