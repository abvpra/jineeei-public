"""Theme radar for My Book bucket 5: find emerging themes early, from data known at the time, and their best stocks. Advice only; the owner decides.

A theme unit is a sector, an industry, or a keyword theme (the config's list plus the owner's My Book themes). For each unit and day the radar reads six signals,
all point in time (quarters by `available_on`, holdings by `filed_on`, news by `published_at`):

  accel     share of the unit's companies whose revenue AND profit growth (y/y) is speeding up against the quarter before
  orders    share of reporting companies whose order book / order inflow grew at least `order_growth` y/y (owner-typed facts, filings' business updates)
  inst      average gain in FII + DII stake over two quarters (shareholding patterns)
  policy    news / filing items in the last `policy_days` that carry a policy word (budget, PLI, import curbs, procurement ...) and the theme's words
  mentions  mentions of the theme's words in the last 30 days against the monthly average of the 90 days before
  supply    share of the unit's companies with a new listing or a fund-raise (IPO, QIP, rights, block deal) lately: capital arriving

Each known signal gets 0 to 1 and a sentence; the theme strength is the weighted mean of the known ones (the weights are in the config), shown with every reason.
A signal the data cannot answer is "unknown" and does not count either way; a theme needs `min_signals` known ones, and earnings acceleration always.

Members of a unit are screened for quality (profitable, or clearly improving; debt where typed), valuation (P/E against the sector and against the stock's own
history), liquidity, then ranked. `adopt` creates the My Book theme with a thesis draft and the stocks, in one step. `study` is the history test: did the radar
flag the themes that later moved, how early, and what did it get wrong."""

from __future__ import annotations

import datetime as dt
import json
import re

import numpy as np
import pandas as pd

from jineeei.research import mybook as M
from jineeei.research import mybook_rules as R
from jineeei.research import mybook_study as S

LIMITS = [
    "Sectors and industries are today's classification (not point in time); a stock that changed sector is counted in its current one.",
    "Keyword themes find their members from news and filings that were public at the time; the stored news archive is thin before the collectors started, so early dates may show 'unknown' for policy and mentions.",
    "Order books, gross margin and export orders are typed by the owner (or read from business-update filings); where nobody typed them the signal is unknown, not zero.",
    "The stored universe can carry survivorship: a good history result is optimistic, a bad one is not.",
]


# ----------------------------------------------------------------------------- point-in-time tables
def _asof(records: dict[str, list[tuple]], nkeys: int, dates: pd.DatetimeIndex) -> list[pd.DataFrame]:
    """records[sym] = [(avail_date, v1, v2, ...)]; one frame (dates x stocks) per value: the latest record public on each day."""
    cols = list(records)
    outs = [pd.DataFrame(np.nan, index=dates, columns=cols) for _ in range(nkeys)]
    dv = dates.to_numpy()
    for sym, recs in records.items():
        if not recs:
            continue
        recs = sorted(recs, key=lambda r: r[0])
        av = np.array([np.datetime64(r[0]) for r in recs])
        pos = np.searchsorted(av, dv, side="right") - 1
        for j in range(nkeys):
            vals = np.array([np.nan if r[j + 1] is None else float(r[j + 1]) for r in recs])
            outs[j][sym] = np.where(pos >= 0, vals[np.clip(pos, 0, None)], np.nan)
    return outs


def quarter_tables(qrows: dict[str, list[tuple]], dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """rev_last / np_last (latest public quarter's y/y growth), rev_prev / np_prev (the quarter before) and ttm (TTM profit) per day and stock."""
    recs: dict[str, list[tuple]] = {}
    lo = dates[0].date() - dt.timedelta(days=1) if len(dates) else None
    for sym, rows in qrows.items():
        avs = sorted({r[4] for r in rows})
        out = []
        keep_from = next((i for i, a in enumerate(avs) if lo and a >= lo), len(avs))
        for a in avs[max(keep_from - 1, 0) :]:
            q = R.quarters_public(rows, a)
            y = R.yoy_table(q).dropna(subset=["rev_yoy", "np_yoy"])
            last = y.iloc[-1] if len(y) else None
            prev = y.iloc[-2] if len(y) > 1 else None
            out.append((a, None if last is None else last["rev_yoy"], None if last is None else last["np_yoy"], None if prev is None else prev["rev_yoy"],
                        None if prev is None else prev["np_yoy"], R.ttm_profit(q)))  # fmt: skip
        recs[sym] = out
    f = _asof(recs, 5, dates)
    return dict(zip(("rev_last", "np_last", "rev_prev", "np_prev", "ttm"), f, strict=True))


def holding_tables(rows: pd.DataFrame, dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """d_inst: gain in FII + DII stake (points) against two filings earlier; d_mf: the same for mutual funds. Filings count from `filed_on`."""
    recs: dict[str, list[tuple]] = {}
    if len(rows):
        for sym, g in rows.sort_values("period_end").groupby("symbol"):
            inst = (g["fii_pct"].astype(float) + g["dii_pct"].astype(float)).to_numpy()
            mf = g["mf_pct"].astype(float).to_numpy()
            av = [(f if pd.notna(f) else p + pd.Timedelta(days=45)) for f, p in zip(g["filed_on"], g["period_end"], strict=True)]
            recs[sym] = [(pd.Timestamp(av[k]).date(), inst[k] - inst[k - 2], mf[k] - mf[k - 2]) for k in range(2, len(g))]
    d_inst, d_mf = _asof(recs, 2, dates) if recs else (pd.DataFrame(index=dates), pd.DataFrame(index=dates))
    return {"d_inst": d_inst, "d_mf": d_mf}


def order_table(orders: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Latest known order book / inflow growth (y/y) per stock; rows are (symbol, avail, yoy)."""
    recs: dict[str, list[tuple]] = {}
    for r in orders.itertuples():
        recs.setdefault(r.symbol, []).append((pd.Timestamp(r.avail).date(), r.yoy))
    return _asof(recs, 1, dates)[0] if recs else pd.DataFrame(index=dates)


# ----------------------------------------------------------------------------- text series (news, filings)
def _pattern(words: list[str]) -> re.Pattern:
    return re.compile("|".join(re.escape(w.lower()) for w in words if w.strip()))


def news_frame(rows: list[tuple]) -> pd.DataFrame:
    """rows: (symbol, published date, text). Sorted by date; text lower-cased."""
    df = pd.DataFrame(rows, columns=["symbol", "date", "text"])
    if df.empty:
        return pd.DataFrame({"symbol": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"), "text": pd.Series(dtype=str)})
    d = pd.to_datetime(df["date"])
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    df["date"] = d.dt.normalize()
    df["text"] = df["text"].fillna("").str.lower()
    return df.sort_values("date").reset_index(drop=True)


def _count(dates_arr: np.ndarray, d0, d1) -> int:
    """Items with d0 < date <= d1 in a sorted array of dates."""
    return int(np.searchsorted(dates_arr, np.datetime64(d1), side="right") - np.searchsorted(dates_arr, np.datetime64(d0), side="right"))


class TextIndex:
    """Match dates of the news rows that carry a word list (and optionally a policy word), for window counts and per-stock counts."""

    def __init__(self, news: pd.DataFrame, words: list[str], policy: list[str] | None = None):
        self.empty = news.empty or not words
        if self.empty:
            self.dates = np.array([], dtype="datetime64[ns]")
            self.symbols = np.array([], dtype=object)
            return
        pat = _pattern(words)
        m = news["text"].str.contains(pat, regex=True)
        if policy:
            m &= news["text"].str.contains(_pattern(policy), regex=True)
        sub = news[m]
        self.dates = sub["date"].to_numpy()
        self.symbols = sub["symbol"].to_numpy()

    def count(self, d0, d1) -> int:
        return 0 if self.empty else _count(self.dates, d0, d1)

    def stocks(self, d0, d1, min_n: int) -> list[str]:
        if self.empty:
            return []
        a, b = np.searchsorted(self.dates, np.datetime64(d0), side="right"), np.searchsorted(self.dates, np.datetime64(d1), side="right")
        vc = pd.Series(self.symbols[a:b]).value_counts()
        return [s for s, n in vc.items() if n >= min_n]


def corpus_known(news: pd.DataFrame, d0, d1) -> bool:
    if news.empty:
        return False
    a = news["date"].to_numpy()
    return _count(a, d0, d1) > 0


# ----------------------------------------------------------------------------- the bundle
def make_bundle(close: pd.DataFrame, turnover: pd.DataFrame, idx: pd.Series, sector: dict, industry: dict, qrows: dict, holdings: pd.DataFrame, orders: pd.DataFrame,
                news: pd.DataFrame, listed: dict, raises: pd.DataFrame, cfg: dict, market: str, extra_keywords: dict[str, list[str]] | None = None,
                owner_members: dict[str, list[str]] | None = None) -> dict:  # fmt: skip
    """Everything the radar reads, as wide tables by date: no database needed after this."""
    dates = close.index
    min_turn = float(cfg["liquidity"][f"min_turnover_{market}"])
    liquid = turnover.rolling(20, min_periods=15).mean() >= min_turn
    B = {"close": close, "dates": dates, "liquid": liquid.reindex(columns=close.columns).fillna(False), "idx": idx.reindex(dates).ffill(), "market": market,
         "sector": sector, "industry": industry, "listed": listed, "raises": raises, "news": news,
         "q": quarter_tables({s: qrows[s] for s in close.columns if s in qrows}, dates), "h": holding_tables(holdings, dates),
         "o": order_table(orders, dates) if len(orders) else pd.DataFrame(index=dates), "owner_members": owner_members or {}}  # fmt: skip
    kw = {k: list(v) for k, v in cfg["radar"]["keyword_themes"].items()} | (extra_keywords or {})
    B["keywords"] = kw
    B["units"] = _units(B, cfg)
    return B


def _units(B: dict, cfg: dict) -> dict[str, dict]:
    """key -> {kind, name, symbols (static members) | keywords}."""
    units: dict[str, dict] = {}
    for kind, mp in (("sector", B["sector"]), ("industry", B["industry"])):
        by: dict[str, list[str]] = {}
        for s, n in mp.items():
            if n and s in B["close"].columns:
                by.setdefault(n, []).append(s)
        for n, syms in by.items():
            if kind == "industry" and n in {B["sector"].get(s) for s in syms} and len(by) and all(B["sector"].get(s) == n for s in syms):
                continue  # an industry that is the same as its sector adds nothing
            units[f"{kind}:{n}"] = {"kind": kind, "name": n, "symbols": syms}
    for n, words in B["keywords"].items():
        units[f"keyword:{n}"] = {"kind": "keyword", "name": n, "keywords": words}
    return units


def unit_words(B: dict, key: str, u: dict) -> list[str]:
    if u["kind"] == "keyword":
        return u["keywords"]
    return [w.lower() for w in re.split(r"[^A-Za-z0-9&]+", u["name"]) if len(w) >= 4 and w.lower() not in {"and", "other", "services", "products", "industries"}] or [u["name"].lower()]


def members_at(B: dict, cfg: dict, key: str, u: dict, t: int, texts: dict | None = None) -> list[str]:
    """Liquid members of the unit on day index t (keyword units: stocks the news and filings tied to the theme's words by that day)."""
    liq = B["liquid"].iloc[t]
    if u["kind"] != "keyword":
        return [s for s in u["symbols"] if bool(liq.get(s, False)) and np.isfinite(B["close"].iloc[t][s])]
    R_ = cfg["radar"]
    d = B["dates"][t]
    ti = (texts or {}).get(key) or TextIndex(B["news"], u["keywords"])
    syms = set(ti.stocks(d - pd.Timedelta(days=int(R_["member_days"])), d, int(R_["member_min_mentions"]))) | set(B["owner_members"].get(u["name"], []))
    return sorted(s for s in syms if s in liq.index and bool(liq.get(s, False)) and np.isfinite(B["close"].iloc[t][s]))


# ----------------------------------------------------------------------------- signals
def _sig(sid: str, label: str, value, score, text: str, w: float) -> dict:
    return {"id": sid, "label": label, "value": value, "score": score, "known": score is not None, "text": text, "weight": w}


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def unit_signals(B: dict, cfg: dict, key: str, u: dict, members: list[str], t: int, texts: dict) -> dict:
    """The six signals, the strength score and its reasons for one unit on day index t, from data public on that day."""
    r, W = cfg["radar"], cfg["radar"]["weights"]
    d = B["dates"][t]
    sigs: list[dict] = []
    n = len(members)
    # 1. earnings acceleration
    q = B["q"]
    rl, rp, nl, npv = (q[k].iloc[t].reindex(members) for k in ("rev_last", "rev_prev", "np_last", "np_prev"))
    known = rl.notna() & rp.notna() & nl.notna() & npv.notna()
    if int(known.sum()) >= int(r["min_known"]):
        acc = ((rl - rp) >= float(r["accel_min"])) & ((nl - npv) >= float(r["accel_min"])) & known
        share = float(acc.sum() / known.sum())
        sc = _clip01((share - float(r["accel_low"])) / (float(r["accel_high"]) - float(r["accel_low"])))
        up = float(((rl > 0) & known).sum() / known.sum())
        sigs.append(_sig("accel", "Earnings acceleration", share, sc, f"{share:.0%} of {int(known.sum())} companies have revenue and profit growth speeding up y/y ({up:.0%} have revenue growing)", W["accel"]))
    else:
        sigs.append(_sig("accel", "Earnings acceleration", None, None, f"only {int(known.sum())} of {n} companies have two year-on-year quarters stored ({r['min_known']} needed)", W["accel"]))
    # 2. order book / inflow
    o = B["o"].iloc[t].reindex(members) if len(B["o"].columns) else pd.Series(dtype=float)
    o = o.dropna()
    if len(o) >= 2:
        share = float((o >= float(r["order_growth"])).mean())
        sigs.append(_sig("orders", "Order book / inflow", share, _clip01((share - 0.3) / 0.4), f"{share:.0%} of {len(o)} reporting companies have order book / inflow up {float(r['order_growth']):.0%}+ y/y", W["orders"]))
    else:
        sigs.append(_sig("orders", "Order book / inflow", None, None, "order book / inflow not reported or typed for enough members", W["orders"]))
    # 3. institutional stake change
    di = B["h"]["d_inst"].iloc[t].reindex(members).dropna() if "d_inst" in B["h"] and len(B["h"]["d_inst"].columns) else pd.Series(dtype=float)
    if len(di) >= 3:
        m = float(di.mean())
        dm = B["h"]["d_mf"].iloc[t].reindex(members).dropna()
        sigs.append(_sig("inst", "Institutional stake", m, _clip01(m / float(r["inst_full"])), f"FII + DII stake {m:+.2f} pts over two quarters on average across {len(di)} companies" + (f" (mutual funds {float(dm.mean()):+.2f})" if len(dm) >= 3 else ""), W["inst"]))
    else:
        sigs.append(_sig("inst", "Institutional stake", None, None, "shareholding patterns stored for too few members", W["inst"]))
    # 4. policy items
    pd_days = int(r["policy_days"])
    ti, pi = texts[key]["words"], texts[key]["policy"]
    cd = B["news_known"](d)
    if cd and not ti.empty:
        c, prior = pi.count(d - pd.Timedelta(days=pd_days), d), pi.count(d - pd.Timedelta(days=2 * pd_days), d - pd.Timedelta(days=pd_days))
        sc = _clip01(c / float(r["policy_full"])) * (1.0 if c >= prior else 0.5)
        sigs.append(_sig("policy", "Policy items", c, sc, f"{c} news / filing item(s) with a policy word and the theme's words in {pd_days} days (before: {prior})", W["policy"]))
    else:
        sigs.append(_sig("policy", "Policy items", None, None, "no news stored for the window or no words to search", W["policy"]))
    # 5. mention frequency
    md, bd = int(r["mention_days"]), int(r["mention_base_days"])
    if cd and not ti.empty:
        now = ti.count(d - pd.Timedelta(days=md), d)
        base = ti.count(d - pd.Timedelta(days=md + bd), d - pd.Timedelta(days=md)) / (bd / md)
        if now >= int(r["mention_min"]):
            ratio = now / max(base, 0.5)
            sigs.append(_sig("mentions", "Mention frequency", ratio, _clip01((ratio - 1) / (float(r["mention_full_ratio"]) - 1)),
                             f"{now} mention(s) in {md} days against {base:.1f} a month before ({ratio:.1f}x)", W["mentions"]))  # fmt: skip
        else:
            sigs.append(_sig("mentions", "Mention frequency", now, 0.0, f"only {now} mention(s) in {md} days (needs {r['mention_min']})", W["mentions"]))
    else:
        sigs.append(_sig("mentions", "Mention frequency", None, None, "no news stored for the window or no words to search", W["mentions"]))
    # 6. new listings and fund-raises
    if n:
        nl_days, rs_days = int(r["newlist_days"]), int(r["raise_days"])
        newl = {s for s in members if (ld := B["listed"].get(s)) is not None and d - pd.Timedelta(days=nl_days) <= pd.Timestamp(ld) <= d}
        rz = B["raises"]
        raised = set()
        if len(rz):
            w = rz[(rz["date"] > d - pd.Timedelta(days=rs_days)) & (rz["date"] <= d)]
            raised = set(w["symbol"]) & set(members)
        share = len(newl | raised) / n
        if len(B["listed"]) or len(rz):
            sigs.append(_sig("supply", "New listings and fund-raises", share, _clip01(share / float(r["supply_full"])),
                             f"{len(newl)} new listing(s) and {len(raised)} fund-raise(s) among {n} companies ({share:.0%})", W["supply"]))  # fmt: skip
        else:
            sigs.append(_sig("supply", "New listings and fund-raises", None, None, "no listing dates or fund-raise news stored", W["supply"]))
    else:
        sigs.append(_sig("supply", "New listings and fund-raises", None, None, "no members", W["supply"]))
    kn = [s for s in sigs if s["known"]]
    accel_known = any(s["id"] == "accel" and s["known"] for s in sigs)
    wsum = sum(s["weight"] for s in kn)
    score = sum(s["weight"] * s["score"] for s in kn) / wsum if wsum else None
    enough = accel_known and len(kn) >= int(r["min_signals"])
    status = "unknown" if score is None or not enough else "emerging" if score >= float(r["emerging_score"]) else "watch" if score >= float(r["watch_score"]) else "quiet"
    return {"key": key, "kind": u["kind"], "name": u["name"], "members": len(members), "score": score, "known": len(kn), "status": status, "signals": sigs,
            "reasons": [f"{s['label']}: {s['text']}" for s in sigs if s["known"] and s["score"] >= 0.5] or ([f"{s['label']}: {s['text']}" for s in kn][:2] if kn else [])}  # fmt: skip


def _texts(B: dict, cfg: dict) -> dict:
    pol = list(cfg["radar"]["policy_words"])
    out = {}
    for k, u in B["units"].items():
        w = unit_words(B, k, u)
        out[k] = {"words": TextIndex(B["news"], w), "policy": TextIndex(B["news"], w, pol)}
    out["_members"] = {k: out[k]["words"] for k in B["units"] if B["units"][k]["kind"] == "keyword"}
    return out


def _prepare(B: dict, cfg: dict) -> dict:
    news = B["news"]
    nd = news["date"].to_numpy() if len(news) else np.array([], dtype="datetime64[ns]")
    B["news_known"] = lambda d, w=int(cfg["radar"]["policy_days"]) * 2: bool(len(nd) and _count(nd, d - pd.Timedelta(days=w), d) > 0)
    return _texts(B, cfg)


# ----------------------------------------------------------------------------- basket facts (price side)
def basket_stats(B: dict, members: list[str], t: int) -> dict:
    """Equal-weight basket of the members against the index over 1 / 3 / 6 / 12 months up to day t (prices only)."""
    C, I = B["close"], B["idx"]
    out = {}
    for name, n in (("m1", 21), ("m3", 63), ("m6", 126), ("m12", 252)):
        if t - n < 0 or not members:
            out[name] = None
            continue
        a, b = C.iloc[t - n][members], C.iloc[t][members]
        ok = a.notna() & b.notna() & (a > 0)
        out[name] = None if not ok.any() else float((b[ok] / a[ok] - 1).mean())
        out[name + "_idx"] = float(I.iloc[t] / I.iloc[t - n] - 1) if np.isfinite(I.iloc[t]) and np.isfinite(I.iloc[t - n]) else None
    return out


# ----------------------------------------------------------------------------- the radar on one day
def scan(B: dict, cfg: dict, t: int | None = None, texts: dict | None = None) -> list[dict]:
    """Every theme unit with enough members on day index t (default: the last day): signals, strength, status, basket facts. Strongest first."""
    texts = texts or _prepare(B, cfg)
    t = len(B["dates"]) - 1 if t is None else t
    out = []
    for key, u in B["units"].items():
        mem = members_at(B, cfg, key, u, t, texts["_members"])
        if len(mem) < int(cfg["radar"]["min_members"]):
            continue
        v = unit_signals(B, cfg, key, u, mem, t, texts)
        v["basket"] = basket_stats(B, mem, t)
        v["already_moved"] = bool(v["basket"].get("m6") is not None and v["basket"].get("m6_idx") is not None and v["basket"]["m6"] - v["basket"]["m6_idx"] >= float(cfg["radar"]["already_run"]))
        v["member_symbols"] = mem
        out.append(v)
    out.sort(key=lambda v: (v["score"] is None, -(v["score"] or 0)))
    return out


# ----------------------------------------------------------------------------- members: screened and ranked
def rank_members(B: dict, cfg: dict, members: list[str], t: int, facts: dict[str, dict] | None = None, pes: dict[str, dict] | None = None) -> list[dict]:
    """Quality (profitable, or clearly improving; debt where typed), valuation (P/E against the sector, against its own history), liquidity, then a rank."""
    r = cfg["radar"]
    facts, pes = facts or {}, pes or {}
    q = B["q"]
    rows = []
    for s in members:
        rl, nl, npv, ttm = (float(q[k].iloc[t].get(s, np.nan)) for k in ("rev_last", "np_last", "np_prev", "ttm"))
        why, flags = [], []
        profitable = bool(np.isfinite(ttm) and ttm > 0)
        improving = bool(np.isfinite(nl) and np.isfinite(npv) and np.isfinite(rl) and nl > npv + 0.2 and rl >= 0.10)
        quality = profitable or improving
        why.append("profitable over the last four quarters" if profitable else "clearly improving (profit growth up, revenue up 10%+)" if improving else "not profitable and not clearly improving")
        de = (facts.get(s) or {}).get("debt_equity")
        debt_ok = None if de is None else de <= float(r["max_debt_equity"])
        if debt_ok is False:
            flags.append(f"debt / equity {de:.2f}")
            quality = False
        pe = pes.get(s) or {}
        ratio = (pe.get("pe") / pe["sector_pe"]) if pe.get("pe") and pe.get("sector_pe") else None
        pct_own = pe.get("own_percentile")
        expensive = bool(ratio and ratio > float(r["pe_expensive_vs_peers"]) and pct_own is not None and pct_own >= 0.8)
        if ratio is not None:
            why.append(f"P/E {pe['pe']:.1f} vs {pe.get('sector_pe_source') or 'sector'} {pe['sector_pe']:.1f} ({ratio:.1f}x)" + (f", {pct_own:.0%} of its own history" if pct_own is not None else ""))
        if expensive:
            flags.append("expensive against peers and its own history")
        turn = float(B["liquid"].iloc[t].get(s, False))
        rows.append({"symbol": s, "rev_yoy": None if not np.isfinite(rl) else rl, "np_yoy": None if not np.isfinite(nl) else nl, "quality": quality, "profitable": profitable,
                     "improving": improving, "debt_equity": de, "pe": pe.get("pe"), "sector_pe": pe.get("sector_pe"), "pe_vs_sector": ratio, "pe_own_percentile": pct_own,
                     "expensive": expensive, "liquid": bool(turn), "why": why, "flags": flags})  # fmt: skip
    if not rows:
        return rows
    df = pd.DataFrame(rows)
    g = (df["rev_yoy"].rank(pct=True, na_option="bottom") + df["np_yoy"].rank(pct=True, na_option="bottom")) / 2
    cheap = 1 - df["pe_vs_sector"].rank(pct=True, na_option="keep")
    cheap = cheap.fillna(0.5)
    comp = 0.40 * g + 0.25 * df["quality"].astype(float) + 0.20 * cheap + 0.15 * df["liquid"].astype(float) - 0.10 * df["expensive"].astype(float)
    for i, row in enumerate(rows):
        row["rank_score"] = float(comp.iloc[i])
        row["screened_in"] = bool(row["quality"] and row["liquid"])
    rows.sort(key=lambda x: (not x["screened_in"], -x["rank_score"]))
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    return rows


# ----------------------------------------------------------------------------- the database side
def load_bundle(conn, market: str, as_of: dt.date | None = None, days: int = 900) -> dict:
    from jineeei.research import paper

    cfg = M.load_config()
    paper.float_numeric(conn)
    as_of = as_of or paper.last_session(conn, market)
    pnl = M.panel(conn, market, as_of, days=days)
    close = pnl["close"]
    fund = conn.execute("SELECT DISTINCT ON (symbol) symbol, sector, industry FROM fundamentals WHERE market = %s AND as_of <= %s ORDER BY symbol, as_of DESC", (market, as_of)).fetchall()
    sector = {s: sec for s, sec, _ in fund if s in close.columns and sec}
    industry = {s: ind for s, _, ind in fund if s in close.columns and ind}
    qrows = S.qrows_for(conn, market)
    hold = pd.DataFrame(conn.execute("SELECT symbol, period_end, filed_on, fii_pct, dii_pct, mf_pct FROM shareholding WHERE market = %s AND fii_pct IS NOT NULL AND dii_pct IS NOT NULL", (market,)).fetchall(),
                        columns=["symbol", "period_end", "filed_on", "fii_pct", "dii_pct", "mf_pct"])  # fmt: skip
    if len(hold):
        hold["period_end"] = pd.to_datetime(hold["period_end"])
        hold["filed_on"] = pd.to_datetime(hold["filed_on"])
    orders = _orders(conn, market, as_of)
    since = (as_of - dt.timedelta(days=days + 200))
    nrows = conn.execute("SELECT symbol, published_at::date, headline || ' ' || COALESCE(summary, '') FROM news_items WHERE market = %s AND published_at >= %s AND published_at < %s",
                         (market, since, as_of + dt.timedelta(days=1))).fetchall()  # fmt: skip
    news = news_frame(nrows)
    listed = {s: d for s, d in conn.execute("SELECT symbol, listed_on FROM instruments WHERE market = %s AND listed_on IS NOT NULL", (market,)).fetchall()}
    rz = news[news["text"].str.contains(_pattern(cfg["radar"]["raise_words"]), regex=True)][["symbol", "date"]] if len(news) else pd.DataFrame(columns=["symbol", "date"])
    themes = conn.execute("SELECT t.name, t.keywords, COALESCE(array_agg(m.symbol) FILTER (WHERE m.symbol IS NOT NULL), '{}') FROM mybook_themes t LEFT JOIN mybook_theme_members m ON m.theme_id = t.id "
                          "WHERE t.market = %s AND t.active GROUP BY t.id", (market,)).fetchall()  # fmt: skip
    extra = {n: list(k) for n, k, _ in themes if k}
    owner = {n: list(m) for n, _, m in themes}
    return make_bundle(close, pnl["turnover"], pnl["idx"], sector, industry, qrows, hold, orders, news, listed, rz, cfg, market, extra, owner)


def _orders(conn, market: str, as_of: dt.date) -> pd.DataFrame:
    rows = []
    for sym, key, d, v in conn.execute("SELECT symbol, key, as_of, value_num FROM mybook_facts WHERE market = %s AND key = ANY(%s) AND value_num IS NOT NULL AND as_of <= %s ORDER BY symbol, key, as_of",
                                       (market, ["order_inflow", "order_book"], as_of)).fetchall():  # fmt: skip
        rows.append((sym, key, d, float(v)))
    out = []
    by: dict[tuple, list] = {}
    for sym, key, d, v in rows:
        by.setdefault((sym, key), []).append((d, v))
    for (sym, _k), ser in by.items():
        for d, v in ser:
            old = [x for x in ser if abs((x[0] - (d - dt.timedelta(days=365))).days) <= 45 and x[0] != d]
            if old and old[0][1]:
                out.append((sym, d, v / old[0][1] - 1))
    for sym, filed, yoy in conn.execute("SELECT symbol, filed_at::date, yoy_pct FROM business_updates WHERE market = %s AND metric ILIKE '%%order%%' AND yoy_pct IS NOT NULL AND filed_at <= %s",
                                        (market, as_of + dt.timedelta(days=1))).fetchall():  # fmt: skip
        out.append((sym, filed, float(yoy) / 100.0))
    return pd.DataFrame(out, columns=["symbol", "avail", "yoy"])


def peer_median_pes(conn, market: str, members: list[str], as_of: dt.date) -> dict[str, tuple[float, int]]:
    """Per member: (median P/E of its peers, number of peers), from the latest stored P/E of every stock on or before `as_of`. Peers are the stock's
    Marks peer group (basic industry, then industry, then sector; the narrowest with enough members), the stock itself left out, loss-makers and
    missing P/Es left out. A member with fewer than MIN_PEERS peers has none."""
    from . import marks

    rows = conn.execute(
        """SELECT DISTINCT ON (f.symbol) f.symbol, f.pe, f.sector, f.industry, f.basic_industry
           FROM fundamentals f WHERE f.market = %s AND f.as_of <= %s ORDER BY f.symbol, f.as_of DESC""", (market, as_of)).fetchall()
    if not rows:
        return {}
    fund = pd.DataFrame(rows, columns=["symbol", "pe", "sector", "industry", "basic_industry"])
    fund["pe"] = pd.to_numeric(fund["pe"], errors="coerce")
    groups = marks._groups(fund, pd.Index(fund["symbol"]), market, None)
    gpe = fund.assign(group=groups.to_numpy()).loc[lambda d: d["pe"] > 0]
    out = {}
    for s in members:
        g = groups.get(s)
        if g is None or g == "whole market":
            continue
        peers = gpe.loc[(gpe["group"] == g) & (gpe["symbol"] != s), "pe"]
        if len(peers) >= marks.MIN_PEERS:
            out[s] = (float(peers.median()), len(peers))
    return out


def member_inputs(conn, market: str, members: list[str], as_of: dt.date, cfg: dict) -> tuple[dict, dict]:
    """Facts and P/E context per member. The "sector P/E" is the median P/E of the stock's own peers, worked out here from the stored P/Es:
    the quote page's sector figure came out equal to the stock's own P/E on the radar ("P/E 9.3 vs sector 9.3 (1.0x)" for every stock), so a
    stored sector figure is used only when it is a different number from the stock's own P/E and no peer median exists."""
    facts = {s: M.latest_facts(conn, market, s, as_of) for s in members}
    pes: dict[str, dict] = {}
    min_pts = int(cfg["theme"]["pe_history_min"])
    med = peer_median_pes(conn, market, members, as_of)
    for s in members:
        rows = conn.execute("SELECT pe, sector_pe FROM fundamentals WHERE market = %s AND symbol = %s AND as_of <= %s AND pe IS NOT NULL AND pe > 0 ORDER BY as_of", (market, s, as_of)).fetchall()
        if not rows:
            continue
        cur, quote_sp = float(rows[-1][0]), (float(rows[-1][1]) if rows[-1][1] else None)
        hist = [float(r[0]) for r in rows]
        if s in med:
            sp, src, npeers = med[s][0], "peer median", med[s][1]
        elif quote_sp and abs(quote_sp - cur) > 1e-6 * max(1.0, cur):
            sp, src, npeers = quote_sp, "quote page", None
        else:
            sp, src, npeers = None, None, None  # equal to its own P/E or missing: not a sector figure
        pes[s] = {"pe": cur, "sector_pe": sp, "sector_pe_source": src, "peers": npeers,
                  "own_percentile": float(np.mean([h <= cur for h in hist])) if len(hist) >= min_pts else None}
    return facts, pes


def radar(conn, market: str, as_of: dt.date | None = None, store: bool = True, B: dict | None = None) -> dict:
    """Today's radar: every theme unit scored with its reasons, the emerging ones with their ranked members. Stored as a `radar` run."""
    cfg = M.load_config()
    B = B or load_bundle(conn, market, as_of)
    if B["close"].empty:
        return {"ok": False, "reason": "No prices for the liquid universe."}
    as_of = B["dates"][-1].date()
    units = scan(B, cfg)
    t = len(B["dates"]) - 1
    keep = [u for u in units if u["status"] in ("emerging", "watch")]
    for u in keep:
        facts, pes = member_inputs(conn, market, u["member_symbols"], as_of, cfg)
        u["members_ranked"] = rank_members(B, cfg, u["member_symbols"], t, facts, pes)[: int(cfg["radar"]["max_members"])]
        u["suggested"] = [m["symbol"] for m in u["members_ranked"] if m["screened_in"]][: int(cfg["radar"]["adopt_top"])]
    for u in units:
        u.pop("member_symbols", None) if u not in keep else None
    res = {"ok": True, "market": market, "as_of": as_of.isoformat(), "units": units, "emerging": [u["key"] for u in units if u["status"] == "emerging"],
           "limits": LIMITS, "note": "Advice only. A theme is flagged from data public on the day; the owner decides whether to follow it."}  # fmt: skip
    for u in units:
        u.pop("member_symbols", None)
    if store:
        conn.execute("INSERT INTO mybook_runs (market, kind, as_of, result) VALUES (%s, 'radar', %s, %s)", (market, as_of, json.dumps(res, default=S._j)))
        conn.commit()
    return res


def latest(conn, market: str, kind: str = "radar") -> dict | None:
    row = conn.execute("SELECT id, as_of, result, created_at FROM mybook_runs WHERE market = %s AND kind = %s ORDER BY id DESC LIMIT 1", (market, kind)).fetchone()
    return None if not row else {"id": row[0], "created_at": str(row[3]), **row[2]}


def thesis_draft(u: dict, as_of: str) -> str:
    why = "; ".join(u.get("reasons") or []) or "no single signal stands out yet"
    return (f"{u['name']}: emerging theme on the radar ({as_of}, strength {u['score']:.0%}). Why now: {why}.\n"
            "What would prove it: members' revenue and profit staying up y/y quarter after quarter, order book / order inflow growing, gross margin holding "
            "(type order inflow, gross margin and export orders on each stock when reported).\n"
            "What breaks it: two negative quarters from the business (revenue down y/y, profit down with margin squeezed). Share supply (OFS, QIP, promoter sales) is information only.")  # fmt: skip


def adopt(conn, market: str, key: str, symbols: list[str] | None = None, name: str | None = None, as_of: dt.date | None = None) -> dict:
    """One click: the radar's theme becomes a My Book theme (bucket 5) with a thesis draft and evidence to track, and its top screened stocks become its members."""
    run = latest(conn, market)
    unit = next((u for u in (run or {}).get("units", []) if u["key"] == key), None)
    if unit is None or not unit.get("members_ranked"):
        run = radar(conn, market, as_of)
        unit = next((u for u in run.get("units", []) if u["key"] == key and u.get("members_ranked")), None)
    if unit is None:
        raise M.NotFound("That theme is not on the radar (it needs enough members and a watch or emerging score).")
    cfg = M.load_config()
    syms = [s.upper() for s in (symbols or unit["suggested"])]
    bad = [s for s in syms if s not in {m["symbol"] for m in unit["members_ranked"]}]
    if bad:
        raise M.Invalid(f"Not among the theme's ranked stocks: {', '.join(bad)}.")
    nm = name or unit["name"]
    ex = conn.execute("SELECT id FROM mybook_themes WHERE market = %s AND name = %s", (market, nm)).fetchone()
    words = [w for w in (unit_words_static(unit)) if w]
    if ex:
        theme = {"id": ex[0], "name": nm}
        created = False
    else:
        theme = M.create_theme(conn, market, nm, thesis_draft(unit, run["as_of"]), words)
        created = True
    for s in syms:
        M.theme_member(conn, market, theme["id"], s, True, source="suggested", note=f"radar {run['as_of']}")
    evidence = [{"key": k, "source": "owner-typed per stock and quarter (My Book fact)"} for k in cfg["theme"]["evidence_keys"]] + [{"key": "revenue_growth", "source": "quarterly results, automatic"}]
    return {"theme_id": theme["id"], "name": nm, "created": created, "members": syms, "evidence": evidence, "thesis": thesis_draft(unit, run["as_of"]) if created else None}


def unit_words_static(unit: dict) -> list[str]:
    if unit["kind"] == "keyword":
        return [unit["name"].lower()]
    return [w.lower() for w in re.split(r"[^A-Za-z0-9&]+", unit["name"]) if len(w) >= 4]


# ----------------------------------------------------------------------------- history test
def study(B: dict, cfg: dict | None = None, seed: int | None = None, min_events: int | None = None) -> dict:
    """Did the radar flag themes before their big moves? Point in time: on every `step`-th session each unit is scored with data public that day; a flag (emerging,
    one per unit per `cooldown`) is followed by the equal-weight basket of its members (bought at the next close, round-trip cost deducted) for each horizon.
    Reported: hit rate (basket beat the index by `hit_excess`) against the base rate of every unit-day, false alarms (basket behind the index), lead time against the day
    price recognised the theme (trailing 126-session basket beat the index by `recognise_excess`), return after costs and drawdown against the index and random
    sector baskets bought the same day, fit / check halves, luck band from random baskets."""
    cfg = cfg or M.load_config()
    st = cfg["radar"]["study"]
    market = B["market"]
    cost = float(st[f"cost_{market}"])
    rng = np.random.default_rng(int(seed if seed is not None else cfg["study"]["seed"]))
    n = len(B["dates"])
    hz = [int(h) for h in st["horizons"]]
    if n < 252 + max(hz) // 2:
        return {"ok": False, "market": market, "reason": f"only {n} sessions of prices; the radar test needs {252 + max(hz) // 2}+"}
    texts = _prepare(B, cfg)
    C, I = B["close"].to_numpy(), B["idx"].to_numpy()
    rows = []
    for t in range(252, n - 2, int(st["step"])):
        for key, u in B["units"].items():
            mem = members_at(B, cfg, key, u, t, texts["_members"])
            if len(mem) < int(cfg["radar"]["min_members"]):
                continue
            v = unit_signals(B, cfg, key, u, mem, t, texts)
            cols = [B["close"].columns.get_loc(s) for s in mem]
            e = t + 1
            row = {"unit": key, "name": u["name"], "t": t, "score": v["score"], "status": v["status"], "known": v["known"], "n": len(cols), "cols": cols}
            tr = C[t, cols] / C[t - 126, cols] - 1 if t >= 126 else np.full(len(cols), np.nan)
            row["trail"] = float(np.nanmean(tr) - (I[t] / I[t - 126] - 1)) if np.isfinite(tr).any() and np.isfinite(I[t]) and np.isfinite(I[t - 126]) else np.nan
            for h in hz:
                if e + h >= n:
                    row[f"ret{h}"] = row[f"idx{h}"] = row[f"dd{h}"] = row[f"idd{h}"] = np.nan
                    continue
                a, b = C[e, cols], C[e + h, cols]
                ok = np.isfinite(a) & np.isfinite(b) & (a > 0)
                if ok.sum() < int(cfg["radar"]["min_members"]):
                    row[f"ret{h}"] = row[f"idx{h}"] = row[f"dd{h}"] = row[f"idd{h}"] = np.nan
                    continue
                path = np.nanmean(C[e : e + h + 1][:, np.array(cols)[ok]] / a[ok][None, :], axis=1)
                ipath = I[e : e + h + 1] / I[e]
                row[f"ret{h}"] = float(b[ok].__truediv__(a[ok]).mean() - 1 - cost)
                row[f"idx{h}"] = float(I[e + h] / I[e] - 1)
                row[f"dd{h}"] = float((path / np.maximum.accumulate(path) - 1).min())
                row[f"idd{h}"] = float((ipath / np.maximum.accumulate(ipath) - 1).min())
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return {"ok": False, "market": market, "reason": "no theme unit had enough members on any radar date"}
    df["flag"] = (df["status"] == "emerging")
    # events: one flag per unit per cooldown
    ev_idx, last = [], {}
    for i, r in df[df["flag"]].sort_values("t").iterrows():
        if r["t"] - last.get(r["unit"], -10**9) >= int(st["cooldown"]):
            ev_idx.append(i)
            last[r["unit"]] = r["t"]
    ev = df.loc[ev_idx]
    out: dict = {"ok": True, "market": market, "window": [B["dates"][252].date().isoformat(), B["dates"][-1].date().isoformat()], "radar_dates": int(df["t"].nunique()),
                 "unit_days": len(df), "flags": int(df["flag"].sum()), "events": len(ev), "units": int(df["unit"].nunique()), "limits": LIMITS,
                 "thresholds": {"emerging_score": cfg["radar"]["emerging_score"], "hit_excess": st["hit_excess"], "recognise_excess": st["recognise_excess"], "cooldown": st["cooldown"]},
                 "horizons": {}}  # fmt: skip
    need = int(min_events if min_events is not None else cfg["study"]["min_events"])
    if len(ev) < need:
        out["ok"] = False
        out["reason"] = f"{len(ev)} flagged themes (one per unit per {st['cooldown']} sessions); needs {need}+ for a verdict (more history, news or fundamentals would help)"
    dates = np.array([B["dates"][t].to_datetime64() for t in ev["t"]]) if len(ev) else np.array([], dtype="datetime64[ns]")
    reps = int(st["random_draws"])
    cs = dict(cfg["study"]) | {"min_events": need}
    for h in hz:
        col, icol = f"ret{h}", f"idx{h}"
        y = ev[col].to_numpy(float) if len(ev) else np.array([])
        yi = ev[icol].to_numpy(float) if len(ev) else np.array([])
        draws = np.full((len(ev), reps), np.nan)
        for k, (_, r) in enumerate(ev.iterrows()):
            pool = df[(df["t"] == r["t"]) & (df["unit"] != r["unit"]) & df[col].notna()][col].to_numpy(float)
            if len(pool) >= 3:
                draws[k] = rng.choice(pool, size=reps)
        allv = df[df[col].notna()]
        ex_all = (allv[col] - allv[icol]).to_numpy(float)
        hit_all = (ex_all >= float(st["hit_excess"]))
        info: dict = {"base_rate": float(hit_all.mean()) if len(hit_all) else None, "unit_days": len(allv)}
        if len(ev):
            blk = S._block(y, yi, draws, dates, cs)
            exv = y - yi
            okm = np.isfinite(exv)
            info["flagged"] = blk
            info["hit_rate"] = float((exv[okm] >= float(st["hit_excess"])).mean()) if okm.any() else None
            info["false_alarm_rate"] = float((exv[okm] < 0).mean()) if okm.any() else None
            info["lift"] = (info["hit_rate"] / info["base_rate"]) if info["hit_rate"] is not None and info["base_rate"] else None
            dd, idd = ev[f"dd{h}"].to_numpy(float), ev[f"idd{h}"].to_numpy(float)
            info["drawdown"] = {"basket_avg": float(np.nanmean(dd)) if np.isfinite(dd).any() else None, "basket_worst": float(np.nanmin(dd)) if np.isfinite(dd).any() else None,
                                "index_avg": float(np.nanmean(idd)) if np.isfinite(idd).any() else None, "no_worse_than_index_share": float(np.nanmean(dd >= idd)) if np.isfinite(dd).any() else None}  # fmt: skip
            has = np.isfinite(draws).any(axis=1)
            info["random_sector_avg"] = float(np.mean(np.nanmean(draws[has], axis=1))) if has.any() else None
        out["horizons"][str(h)] = info
    out["lead"] = _lead(df, ev, st, B)
    out["cases"] = _cases(ev, hz, st)
    return out


def _lead(df: pd.DataFrame, ev: pd.DataFrame, st: dict, B: dict) -> dict:
    """For every theme price recognised (trailing 126-session basket beat the index by recognise_excess): was it flagged before, and how early.
    A move counts only if the unit was NOT already recognised on its first radar date: a theme already running when the test starts was never a chance to be early
    (reported as `already_running`). Recognition = the first radar date at or over the threshold after a date under it."""
    moves, caught, leads, detail, running = 0, 0, [], [], 0
    flags = df[df["flag"]]
    thr = float(st["recognise_excess"])
    for key, g in df.sort_values("t").groupby("unit"):
        tr = g["trail"].to_numpy(float)
        ts = g["t"].to_numpy(int)
        ok = np.isfinite(tr)
        if not ok.any():
            continue
        first = int(np.flatnonzero(ok)[0])
        if tr[first] >= thr:
            running += 1
            continue
        cross = [k for k in range(first + 1, len(tr)) if ok[k] and tr[k] >= thr and (not ok[k - 1] or tr[k - 1] < thr)]
        if not cross:
            continue
        t_rec = int(ts[cross[0]])
        before = flags[(flags["unit"] == key) & (flags["t"] <= t_rec) & (flags["t"] >= t_rec - 252)]
        moves += 1
        row = {"unit": key, "name": g["name"].iloc[0], "recognised": B["dates"][t_rec].date().isoformat(), "flagged": None, "lead_sessions": None}
        if len(before):
            tf = int(before["t"].min())
            caught += 1
            leads.append(t_rec - tf)
            row |= {"flagged": B["dates"][tf].date().isoformat(), "lead_sessions": t_rec - tf}
        detail.append(row)
    return {"moves": moves, "caught_before": caught, "share_caught": (caught / moves) if moves else None, "median_lead_sessions": float(np.median(leads)) if leads else None,
            "already_running": running, "detail": detail[:40]}  # fmt: skip


def _cases(ev: pd.DataFrame, hz: list[int], st: dict) -> list[dict]:
    out = []
    for _, r in ev.sort_values("t").iterrows():
        h = hz[-1]
        out.append({"unit": r["unit"], "name": r["name"], "t": int(r["t"]), "score": r["score"], "ret": None if not np.isfinite(r[f"ret{h}"]) else float(r[f"ret{h}"]),
                    "excess": None if not np.isfinite(r[f"ret{h}"]) else float(r[f"ret{h}"] - r[f"idx{h}"])})  # fmt: skip
    return out[-30:]


def run_study(conn, market: str, as_of: dt.date | None = None, store: bool = True) -> dict:
    cfg = M.load_config()
    B = load_bundle(conn, market, as_of, days=int(cfg["study"]["start_back_years"]) * 366 + 400)
    if B["close"].empty:
        return {"ok": False, "reason": "No prices."}
    r = study(B, cfg)
    r["as_of"] = B["dates"][-1].date().isoformat()
    for c in r.get("cases", []):
        c["date"] = B["dates"][c["t"]].date().isoformat()
    if store:
        conn.execute("INSERT INTO mybook_runs (market, kind, as_of, result) VALUES (%s, 'radar_study', %s, %s)", (market, B["dates"][-1].date(), json.dumps(r, default=S._j)))
        conn.commit()
    return r


def text_report(r: dict) -> str:
    if not r.get("ok") and "horizons" not in r:
        return r.get("reason", "No result.")
    lines = [f"Theme radar history {r['market']} {r['window'][0]} to {r['window'][1]}: {r['events']} flagged themes of {r['units']} units"]
    if r.get("reason"):
        lines.append("  " + r["reason"])
    for h, i in r["horizons"].items():
        f = i.get("flagged")
        if f:
            lines.append(f"  {h} sessions: avg {f['all']['avg']:+.1%} after costs vs index {f['all']['index_avg']:+.1%}; hit {i['hit_rate']:.0%} (base {i['base_rate']:.0%}), false alarms {i['false_alarm_rate']:.0%}; "
                         f"fit {f['fit']['verdict']}, check {f['check']['verdict']}")  # fmt: skip
    ld = r.get("lead") or {}
    if ld.get("moves"):
        lines.append(f"  price-recognised themes: {ld['moves']}, flagged before: {ld['caught_before']}, median lead {ld['median_lead_sessions']} sessions ({ld.get('already_running', 0)} already running at the start, not counted)")
    return "\n".join(lines)

