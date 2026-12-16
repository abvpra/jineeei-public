"""My Book, the rules (pure functions, no database): the five buckets' screens, the add-ladder, the caps, the panic entry signal,
the time-weighted return and the supply information. `research/mybook.py` feeds them from the database; `research/mybook_study.py`
runs the same functions on history, so the live screen and the history test cannot disagree.

Every screen returns criteria: {id, label, status: pass | fail | unknown, value, text}. `unknown` means the data to answer it is not
stored (debt, ROE, pledged shares ... are not collected); a candidate with only unknowns in `[screen] unknown_ok` still qualifies, and
the card says what is missing. Nothing here trades.
"""

from __future__ import annotations

import datetime as dt
import math
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from .growth import profit_growth

CONFIG = Path(__file__).resolve().parents[3] / "config" / "mybook.toml"
BUCKETS = ["quality_sale", "panic_leader", "compounder", "luck", "theme"]
LABEL = {"quality_sale": "Quality on sale", "panic_leader": "Leaders in a panic", "compounder": "FD compounders", "luck": "Luck / penny", "theme": "Future themes"}
INFO_ONLY_SUPPLY = ("compounder", "theme")  # buckets in which supply checks (D1-D3) are information, never a caution or a thesis break


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG, "rb") as f:
        return tomllib.load(f)


def crit(cid: str, label: str, status: str, text: str, value=None) -> dict:
    return {"id": cid, "label": label, "status": status, "text": text, "value": value}


def verdict_of(criteria: list[dict], unknown_ok: list[str]) -> dict:
    """qualifies = no failed criterion and no unknown one outside `unknown_ok`; `missing` lists the unknowns the data cannot answer yet."""
    fails = [c for c in criteria if c["status"] == "fail"]
    unk = [c for c in criteria if c["status"] == "unknown"]
    blocking = [c for c in unk if c["id"] not in unknown_ok]
    return {"ok": not fails and not blocking, "fails": [c["id"] for c in fails], "missing": [c["id"] for c in unk], "blocking": [c["id"] for c in blocking]}


def pct(x, d: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:+.{d}%}"


def pcn(x, d: int = 0) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}%}"


# ----------------------------------------------------------------------------- prices: indicators over a whole panel (live uses the last row, history all rows)
def indicators(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, turnover: pd.DataFrame, idx: pd.Series, sector_of: dict[str, str] | None,
               cfg: dict) -> dict[str, pd.DataFrame | pd.Series]:
    """Per date and stock, from data known that day only: 52-week high / low (252 sessions), 1-month return, 12-1 momentum (return from 252 to 21 sessions
    ago), beta against the index, annual volatility, 20-session average traded value, the sector's 1-month return and the expected move
    (beta x index + loading x the sector's excess). All columns are stocks, rows dates; `idx` is aligned to the same dates."""
    s = cfg["screen"]
    n = int(s["fall_days"])
    ret = close.pct_change(fill_method=None)
    idx = idx.reindex(close.index).ffill()
    iret = idx.pct_change(fill_method=None)
    out: dict = {}
    out["hi52"] = high.rolling(252, min_periods=200).max()
    out["lo52"] = low.rolling(252, min_periods=200).min()
    out["ret21"] = close / close.shift(n) - 1
    out["mom12_1"] = close.shift(n) / close.shift(252) - 1
    out["mom_rank"] = out["mom12_1"].rank(axis=1, pct=True)
    bd = int(s["beta_days"])
    var = iret.rolling(bd, min_periods=int(bd * 0.6)).var()
    out["beta"] = ret.rolling(bd, min_periods=int(bd * 0.6)).cov(iret).div(var, axis=0)
    out["vol_year"] = ret.rolling(252, min_periods=200).std() * math.sqrt(252)
    out["vol_month"] = ret.rolling(60, min_periods=40).std() * math.sqrt(n)
    out["turn20"] = turnover.rolling(20, min_periods=15).mean()
    iret21 = idx / idx.shift(n) - 1
    out["idx_ret21"] = iret21
    if sector_of:
        sec = pd.Series({c: sector_of.get(c) for c in close.columns})
        sret = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
        for cols in sec.dropna().groupby(sec.dropna()).groups.values():
            if len(cols) >= 3:  # a sector of one or two stocks says nothing about the sector
                sret[list(cols)] = np.repeat(out["ret21"][list(cols)].mean(axis=1).to_numpy()[:, None], len(cols), axis=1)
        out["sector_ret21"] = sret
    else:
        out["sector_ret21"] = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    beta = out["beta"].clip(-5, 5)
    excess = out["sector_ret21"].sub(iret21, axis=0).fillna(0.0)
    out["expected21"] = beta.mul(iret21, axis=0) + float(cfg["quality_sale"]["sector_loading"]) * excess
    out["idio21"] = out["ret21"] - out["expected21"]
    return out


def fall_explained(ret21, expected21, cfg: dict) -> tuple[bool | None, str]:
    """Is the 1-month fall mostly the market's and the sector's? ok when the unexplained part is small, or the expected move covers at least
    `explained_min` of the fall."""
    q = cfg["quality_sale"]
    if ret21 is None or expected21 is None or not (math.isfinite(ret21) and math.isfinite(expected21)):
        return None, "No 1-month return or beta."
    idio = ret21 - expected21
    if idio >= -float(q["max_idio_fall"]):
        return True, f"1 month {pct(ret21)}; the market and sector account for {pct(expected21)}, the rest is {pct(idio)} (within {pcn(q['max_idio_fall'])})."
    share = expected21 / ret21 if ret21 < 0 and expected21 < 0 else 0.0
    ok = share >= float(q["explained_min"])
    return ok, f"1 month {pct(ret21)}; the market and sector explain {share:.0%} of it ({pct(expected21)}), {pct(idio)} is the stock's own."


# ----------------------------------------------------------------------------- quarters (point in time)
def quarters_public(rows: list[tuple], asof: dt.date) -> pd.DataFrame:
    """The quarters public on `asof` on the basis (consolidated or standalone) of the latest one: period_end, revenue, net_profit. `rows` are
    (period_end, consolidated, revenue, net_profit, available_on) as thesis_exit.quarter_rows gives them."""
    pub = [r for r in rows if r[4] <= asof]
    if not pub:
        return pd.DataFrame(columns=["period_end", "revenue", "net_profit"])
    cons = max(pub, key=lambda r: r[0])[1]
    q = pd.DataFrame([(r[0], r[2], r[3]) for r in pub if r[1] == cons], columns=["period_end", "revenue", "net_profit"])
    q["period_end"] = pd.to_datetime(q["period_end"])
    return q.drop_duplicates("period_end", keep="last").sort_values("period_end").reset_index(drop=True)


def _growth(new, old) -> float | None:
    if new is None or old is None or not (math.isfinite(new) and math.isfinite(old)) or old == 0:
        return None
    return (new - old) / abs(old)


def yoy_table(q: pd.DataFrame) -> pd.DataFrame:
    """Each quarter against the same quarter a year earlier (matched within 20 days): rev_yoy, np_yoy (the plain ratio the rules test) and np_yoy_nm / np_yoy_why
    (the shared n/m rule, research/growth.py, which is what any page or chat text shows), and the net margin with its change in points."""
    if q.empty:
        return pd.DataFrame(columns=["period_end", "rev_yoy", "np_yoy", "np_yoy_nm", "np_yoy_why", "margin", "margin_chg"])
    pe = q["period_end"].to_numpy()
    rows = []
    for i, r in q.iterrows():
        target = r["period_end"] - pd.Timedelta(days=365)
        gap = np.abs((pe - np.datetime64(target)) / np.timedelta64(1, "D"))
        j = int(np.argmin(gap)) if len(gap) else -1
        old = q.iloc[j] if j >= 0 and gap[j] <= 20 and j != i else None
        margin = r["net_profit"] / r["revenue"] if r["revenue"] else None
        om = (old["net_profit"] / old["revenue"]) if old is not None and old["revenue"] else None
        g = profit_growth(r["net_profit"], old["net_profit"], r["revenue"], old["revenue"]) if old is not None else {"value": None, "why": "no base"}
        rows.append({"period_end": r["period_end"], "rev_yoy": _growth(r["revenue"], old["revenue"]) if old is not None else None,
                     "np_yoy_nm": g["value"], "np_yoy_why": g["why"],
                     "np_yoy": _growth(r["net_profit"], old["net_profit"]) if old is not None else None, "margin": margin,
                     "margin_chg": (margin - om) if margin is not None and om is not None else None})  # fmt: skip
    return pd.DataFrame(rows)


def ttm_profit(q: pd.DataFrame) -> float | None:
    """Net profit of the last four consecutive quarters (about 91 days apart); None when fewer than four are stored."""
    if len(q) < 4:
        return None
    last = q.tail(4)
    gaps = last["period_end"].diff().dropna().dt.days
    if not ((gaps > 60) & (gaps < 125)).all():
        return None
    return float(last["net_profit"].sum())


def results_strength(q: pd.DataFrame, min_growth: float) -> tuple[str, str, dict]:
    """The latest public quarter: revenue and profit both up at least `min_growth` on the same quarter a year earlier."""
    y = yoy_table(q).dropna(subset=["rev_yoy", "np_yoy"])
    if y.empty:
        return "unknown", "No quarter with a year-earlier quarter stored.", {}
    r = y.iloc[-1]
    info = {"period_end": r["period_end"].date().isoformat(), "rev_yoy": float(r["rev_yoy"]), "np_yoy": float(r["np_yoy"])}
    ok = r["rev_yoy"] >= min_growth and r["np_yoy"] >= min_growth
    return ("pass" if ok else "fail"), f"Quarter to {info['period_end']}: revenue {pct(r['rev_yoy'])}, profit {pct(r['np_yoy'])} on the year before.", info


def growth_consistency(q: pd.DataFrame, cfg: dict) -> tuple[str, str, dict]:
    """Share of the last `years` x 4 quarters with revenue AND profit up on the year before, and the average growth. Judged when at least
    `min_yoy_quarters` such quarters are stored; the text always says how many there are."""
    c = cfg["compounder"]
    y = yoy_table(q).dropna(subset=["rev_yoy", "np_yoy"]).tail(int(c["years"]) * 4)
    n = len(y)
    if n < int(c["min_yoy_quarters"]):
        return "unknown", f"{n} year-on-year quarters stored; {c['min_yoy_quarters']} needed (target window {c['years']} years).", {"quarters": n}
    both = float(((y["rev_yoy"] > 0) & (y["np_yoy"] > 0)).mean())
    rev, npf = float(y["rev_yoy"].mean()), float(y["np_yoy"].mean())
    ok = both >= float(c["min_consistency"]) and rev >= float(c["min_rev_growth"]) and npf >= float(c["min_profit_growth"])
    return ("pass" if ok else "fail"), (f"Revenue and profit both up in {both:.0%} of {n} quarters (of the {int(c['years']) * 4} wanted); average growth revenue "
                                        f"{pct(rev)}, profit {pct(npf)}."), {"quarters": n, "share_up": both, "rev": rev, "profit": npf}  # fmt: skip


def negative_quarters(q: pd.DataFrame, margin_drop: float = 0.03) -> list[dict]:
    """Business quarters for a thesis break: negative when revenue and profit are both down on the year before, or profit is down and the
    net margin fell by `margin_drop` or more. Oldest first."""
    y = yoy_table(q)
    out = []
    for r in y.itertuples():
        if r.rev_yoy is None or r.np_yoy is None or not (math.isfinite(r.rev_yoy) and math.isfinite(r.np_yoy)):
            continue
        both = r.rev_yoy < 0 and r.np_yoy < 0
        squeeze = r.np_yoy < 0 and r.margin_chg is not None and math.isfinite(r.margin_chg) and r.margin_chg <= -margin_drop
        out.append({"period_end": r.period_end.date().isoformat(), "rev_yoy": float(r.rev_yoy), "np_yoy": float(r.np_yoy),
                    "margin_chg": None if r.margin_chg is None or not math.isfinite(r.margin_chg) else float(r.margin_chg),
                    "negative": bool(both or squeeze), "why": "revenue and profit down" if both else "profit down, margin squeezed" if squeeze else ""})  # fmt: skip
    return out


def thesis_break(neg: list[dict], need: int) -> dict:
    """A thesis break = the last `need` quarters all negative. Comes from the business only: share supply never counts."""
    last = neg[-need:]
    hit = len(last) >= need and all(x["negative"] for x in last)
    run = 0
    for x in reversed(neg):
        if not x["negative"]:
            break
        run += 1
    return {"break": bool(hit), "negative_in_a_row": run, "need": need, "quarters": neg[-6:]}


# ----------------------------------------------------------------------------- evaluator checks
def risk_flags(checks: list[dict] | None, cfg: dict) -> list[dict]:
    """Company risk flags (C1-C5, B2/B3, D1 ...): checks with one of the listed statuses. Ids the Evaluator does not have are skipped."""
    if not checks:
        return []
    s = cfg["screen"]
    return [c for c in checks if c["id"] in s["risk_flag_ids"] and c["status"] in s["risk_flag_status"]]


def supply_info(checks: list[dict] | None, cfg: dict) -> list[dict]:
    """D1-D3 as information: a possible add window, never a caution or a thesis break."""
    if not checks:
        return []
    ids = cfg["supply"]["ids"]
    return [{"id": c["id"], "name": c["name"], "status": c["status"], "evidence": c["evidence"]} for c in checks if c["id"] in ids and c["status"] not in ("green", "support")]


def mps_info(promoter_pct: float | None, cfg: dict, market: str = "IN") -> dict | None:
    """Promoter holding against the 75% maximum (minimum public shareholding 25%): how much more stock may still come to the public. Above the limit
    the excess has to be sold down (supply to come); below it nothing is forced. Information only."""
    if market != "IN" or promoter_pct is None or not math.isfinite(promoter_pct):
        return None
    lim = float(cfg["supply"]["mps_limit"])
    gap = promoter_pct - lim
    if gap > 0:
        text = (f"Promoters hold {promoter_pct:.1f}%, {gap:.1f} points above the {lim:.0f}% limit: up to about {gap:.1f}% of the company still has to reach the public "
                "(OFS / QIP / sale). Information only: a possible add window, not a warning.")
    else:
        text = f"Promoters hold {promoter_pct:.1f}%, {-gap:.1f} points under the {lim:.0f}% limit: no forced sale. Information only."
    return {"promoter_pct": promoter_pct, "limit": lim, "excess_points": max(gap, 0.0), "room_points": max(-gap, 0.0), "forced_supply": gap > 0, "text": text}


# ----------------------------------------------------------------------------- bucket 1: quality on sale
def quality_price(close, hi52, lo52, ret21, expected21, beta, cfg: dict) -> list[dict]:
    q = cfg["quality_sale"]
    out = []
    if not all(v is not None and math.isfinite(v) for v in (close, hi52, lo52)):
        return [crit("price", "Price on sale", "unknown", "Not enough price history (a year is needed).")]
    below = close / hi52 - 1
    above_low = close / lo52 - 1
    ok = below <= -float(q["below_high"]) or above_low <= float(q["near_low"])
    out.append(crit("price", "Price on sale", "pass" if ok else "fail",
                    f"{pct(below)} from the 52-week high; {pct(above_low)} above the 52-week low (needs {pcn(q['below_high'])} under the high or within {pcn(q['near_low'])} of the low).", below))  # fmt: skip
    ok2, text = fall_explained(ret21, expected21, cfg)
    out.append(crit("market", "Fall explained by market / sector", "unknown" if ok2 is None else "pass" if ok2 else "fail", text, ret21))
    if beta is not None and math.isfinite(beta):
        out.append(crit("beta", "Beta usable", "pass" if q["min_beta"] <= beta <= q["max_beta"] else "fail", f"Beta {beta:.2f} against the index (usable between {q['min_beta']} and {q['max_beta']})."))
    return out


def quality_fundamentals(q: pd.DataFrame, facts: dict, turn20, min_turnover: float, cfg: dict) -> list[dict]:
    out = []
    t = ttm_profit(q)
    out.append(crit("profit", "Profitable (last four quarters)", "unknown" if t is None else "pass" if t > 0 else "fail",
                    "Fewer than four consecutive quarters stored." if t is None else f"Net profit of the last four quarters: {t:,.0f}."))
    out.append(crit("liquid", "Liquid", "unknown" if turn20 is None or not math.isfinite(turn20) else "pass" if turn20 >= min_turnover else "fail",
                    "No traded value." if turn20 is None or not math.isfinite(turn20) else f"20-session average traded value {turn20:,.0f} (needs {min_turnover:,.0f})."))  # fmt: skip
    d = facts.get("debt_equity")
    mx = float(cfg["quality_sale"]["max_debt_equity"])
    out.append(crit("debt", "Debt within limit", "unknown" if d is None else "pass" if d <= mx else "fail",
                    "Debt / equity is not collected: type it on the stock." if d is None else f"Debt / equity {d:.2f} (limit {mx:g})."))
    return out


def evaluator_criteria(checks: list[dict] | None, cfg: dict, verdict: dict | None = None) -> list[dict]:
    """Evaluator without risk reds (bucket 1) and without company risk flags."""
    if checks is None:
        return [crit("evaluator", "Evaluator without risk reds", "unknown", "Not evaluated."), crit("flags", "No company risk flags", "unknown", "Not evaluated.")]
    reds = [c for c in checks if c["status"] == "red"]
    ok = len(reds) <= int(cfg["quality_sale"]["max_evaluator_reds"])
    flags = risk_flags(checks, cfg)
    return [crit("evaluator", "Evaluator without risk reds", "pass" if ok else "fail", "No red checks." if ok else "Red: " + "; ".join(f"{c['id']} {c['name']}" for c in reds[:4])),
            crit("flags", "No company risk flags", "pass" if not flags else "fail",
                 "None of " + "/".join(cfg["screen"]["risk_flag_ids"]) + "." if not flags else "Flagged: " + "; ".join(f"{c['id']} {c['name']} ({c['status']})" for c in flags[:5]))]  # fmt: skip


# ----------------------------------------------------------------------------- bucket 1: the add-ladder
def ladder_plan(first_buy: float, vol_month: float | None, cfg: dict, first_date: dt.date | None = None) -> dict:
    """First buy plus up to N adds at levels fixed in advance: -8 / -15 / -25% from the first buy, scaled by volatility (a stock with a bigger normal month
    gets wider levels: scale = vol_month / vol_ref clipped to the configured range)."""
    lad = cfg["quality_sale"]["ladder"]
    scale = 1.0
    if vol_month is not None and math.isfinite(vol_month) and vol_month > 0:
        scale = min(max(vol_month / float(lad["vol_ref"]), float(lad["vol_min_scale"])), float(lad["vol_max_scale"]))
    levels = [{"n": i + 1, "pct": float(p) * scale, "price": round(first_buy * (1 + float(p) * scale), 4)} for i, p in enumerate(lad["levels"][: int(lad["max_adds"])])]
    return {"first_buy": float(first_buy), "first_date": first_date.isoformat() if first_date else None, "vol_month": vol_month, "scale": scale, "levels": levels,
            "max_adds": int(lad["max_adds"]), "position_cap": float(lad["position_cap"])}  # fmt: skip


def thesis_check(q: pd.DataFrame, checks: list[dict] | None, cfg: dict) -> dict:
    """Before each add: the latest results not weaker (revenue and profit growth y/y at or above `thesis_results_min`, not `thesis_results_drop`
    weaker than the quarter before) and no risk red. ok None = cannot tell."""
    lad = cfg["quality_sale"]["ladder"]
    y = yoy_table(q).dropna(subset=["rev_yoy", "np_yoy"])
    reasons, known = [], False
    if len(y):
        known = True
        last = y.iloc[-1]
        if last["rev_yoy"] < lad["thesis_results_min"] or last["np_yoy"] < lad["thesis_results_min"]:
            reasons.append(f"latest quarter revenue {pct(last['rev_yoy'])}, profit {pct(last['np_yoy'])} on the year before")
        if len(y) >= 2:
            prev = y.iloc[-2]
            if last["np_yoy"] < prev["np_yoy"] - lad["thesis_results_drop"] or last["rev_yoy"] < prev["rev_yoy"] - lad["thesis_results_drop"]:
                reasons.append(f"growth weaker than the quarter before (profit {pct(prev['np_yoy'])} to {pct(last['np_yoy'])})")
    if checks is not None:
        reds = [c for c in checks if c["status"] == "red"]
        known = True
        if reds:
            reasons.append("risk red: " + "; ".join(f"{c['id']} {c['name']}" for c in reds[:3]))
    if not known:
        return {"ok": None, "text": "No results or Evaluator stored to check against."}
    return {"ok": not reasons, "text": "Results not weaker and no risk red." if not reasons else "Thesis check failed: " + "; ".join(reasons) + "."}


def ladder_state(plan: dict, adds_done: int, price: float | None, position_value: float | None, book_value: float | None, thesis: dict | None) -> dict:
    """Where a bucket-1 holding stands on its ladder: the next add level, whether the price has reached it, and the room left under the position cap."""
    lv = plan.get("levels", [])
    nxt = lv[adds_done] if adds_done < len(lv) else None
    cap = float(plan.get("position_cap", 0.1))
    room = None
    if book_value and position_value is not None:
        room = max(cap * book_value - position_value, 0.0)
    out = {"adds_done": adds_done, "adds_left": max(len(lv) - adds_done, 0), "next": nxt, "reached": None, "distance": None, "cap": cap, "room_value": room,
           "room_qty": (room / price) if room is not None and price else None, "over_cap": bool(book_value and position_value is not None and position_value > cap * book_value + 1e-9),
           "thesis": thesis, "warnings": []}  # fmt: skip
    if nxt and price:
        out["reached"] = price <= nxt["price"]
        out["distance"] = price / nxt["price"] - 1
    if nxt is None:
        out["warnings"].append("All planned adds used: any further add needs a typed reason.")
    if out["over_cap"]:
        out["warnings"].append(f"Position is over the {cap:.0%} cap of the book.")
    if nxt and out["reached"] and thesis and thesis.get("ok") is False:
        out["warnings"].append("The next add level is reached but the thesis check failed: " + thesis["text"])
    return out


def add_check(state: dict, price: float, value: float, thesis: dict | None) -> list[str]:
    """Reasons an add is beyond the plan (empty = within it): no add left, price not at the next level, thesis check failed, over the cap room."""
    w = []
    nxt = state["next"]
    if nxt is None:
        w.append("all planned adds are used")
    elif price > nxt["price"] * (1 + 1e-9):
        w.append(f"price {price:g} is above the next add level {nxt['price']:g}")
    if thesis and thesis.get("ok") is False:
        w.append("thesis check failed")
    if state["room_value"] is not None and value > state["room_value"] + 1e-6:
        w.append(f"the add takes the position over the {state['cap']:.0%} cap (room {state['room_value']:,.0f})")
    return w


# ----------------------------------------------------------------------------- bucket 2: leaders in a panic
def locked_lower(close, high, low, prev_close, market: str) -> bool:
    """India: the session closed locked at a lower price band (same test as Evaluator circuit(): a close at the day's low within 0.6 points of a 5/10/20% fall)."""
    if market != "IN" or not all(v is not None and math.isfinite(v) for v in (close, high, low, prev_close)) or prev_close <= 0:
        return False
    r = close / prev_close - 1
    return bool(r <= -0.048 and close <= low * 1.0005 and any(abs(r + b) <= 0.006 for b in (0.05, 0.10, 0.20)))


def panic_signal(close: np.ndarray, high: np.ndarray, low: np.ndarray, market: str, i: int, lookback: int = 5) -> dict:
    """The bounce signal on session `i`: selling has stopped = the first session not locked at the lower circuit after a lock, or a close above the
    previous session's high. Uses sessions up to i only."""
    if i < 1:
        return {"signal": False, "kind": None}
    prev_locked = i - 1 >= 1 and locked_lower(close[i - 1], high[i - 1], low[i - 1], close[i - 2], market)
    now_locked = locked_lower(close[i], high[i], low[i], close[i - 1], market)
    recent_lock = any(locked_lower(close[k], high[k], low[k], close[k - 1], market) for k in range(max(1, i - lookback), i))
    if prev_locked and not now_locked:
        return {"signal": True, "kind": "first session off the lower circuit", "locked_recently": recent_lock}
    if close[i] > high[i - 1]:
        return {"signal": True, "kind": "close above the previous high", "locked_recently": recent_lock}
    return {"signal": False, "kind": None, "locked_recently": recent_lock, "still_locked": bool(now_locked)}


def panic_criteria(mom_rank, ret21, results: tuple[str, str, dict], checks: list[dict] | None, cfg: dict) -> list[dict]:
    p = cfg["panic_leader"]
    out = []
    out.append(crit("momentum", "12-1 momentum in the top decile", "unknown" if mom_rank is None or not math.isfinite(mom_rank) else "pass" if mom_rank >= p["momentum_pct"] else "fail",
                    "No 12-1 momentum." if mom_rank is None or not math.isfinite(mom_rank) else f"12-1 momentum rank {mom_rank:.0%} among liquid stocks (needs {p['momentum_pct']:.0%}).", mom_rank))  # fmt: skip
    out.append(crit("panic", "Panic: 1-month fall", "unknown" if ret21 is None or not math.isfinite(ret21) else "pass" if ret21 <= p["min_fall"] else "fail",
                    "No 1-month return." if ret21 is None or not math.isfinite(ret21) else f"1 month {pct(ret21)} (needs {pct(p['min_fall'], 0)} or lower).", ret21))  # fmt: skip
    out.append(crit("results", "Last results strong", results[0], results[1]))
    if checks is None:
        out.append(crit("news", "No company news (C1 / C3)", "unknown", "Not evaluated."))
    else:
        bad = [c for c in checks if c["id"] in ("C1", "C3") and c["status"] in ("red", "amber")]
        out.append(crit("news", "No company news (C1 / C3)", "pass" if not bad else "fail", "No news shock and no warning filings." if not bad else "; ".join(f"{c['id']} {c['name']}: {c['evidence'][:90]}" for c in bad)))  # fmt: skip
    return out


# ----------------------------------------------------------------------------- bucket 3: compounders
def compounder_criteria(q: pd.DataFrame, facts: dict, vol_year, div_years: int | None, cfg: dict, interest_share: float | None = None) -> list[dict]:
    c = cfg["compounder"]
    g = growth_consistency(q, cfg)
    out = [crit("growth", "Growth consistency", g[0], g[1], g[2].get("share_up"))]
    roe = facts.get("roe")
    out.append(crit("roe", "ROE", "unknown" if roe is None else "pass" if roe >= c["min_roe"] else "fail",
                    "ROE needs book value, which is not stored (the quarters hold sales and profit only): type it on the stock." if roe is None else f"ROE {roe:.1%} (needs {c['min_roe']:.0%})."))
    d = facts.get("debt_equity")
    cap = float(c.get("max_interest_share", 0.06))
    if d is None and interest_share is not None and math.isfinite(interest_share):  # not typed: the stored quarters' finance cost says how much debt there is
        out.append(crit("debt", "Low debt", "pass" if interest_share <= cap else "fail",
                        f"Proxy from the stored quarters: finance cost is {interest_share:.1%} of revenue over the last 4 quarters (limit {cap:.0%}). Type debt / equity on the stock to replace it."))
    else:
        out.append(crit("debt", "Low debt", "unknown" if d is None else "pass" if d <= c["max_debt_equity"] else "fail",
                        "Debt / equity is not collected (no finance cost stored either): type it on the stock." if d is None else f"Debt / equity {d:.2f} (limit {c['max_debt_equity']:g})."))
    out.append(crit("vol", "Low volatility", "unknown" if vol_year is None or not math.isfinite(vol_year) else "pass" if vol_year <= c["max_vol"] else "fail",
                    "No volatility." if vol_year is None or not math.isfinite(vol_year) else f"Annual volatility {vol_year:.0%} (limit {c['max_vol']:.0%}).", vol_year))  # fmt: skip
    out.append(crit("dividend", "Dividend", "unknown" if div_years is None else "pass" if div_years >= c["dividend_years"] else "fail",
                    "Dividend history not stored." if div_years is None else f"Dividend in {div_years} of the last 5 years (needs {c['dividend_years']})."))
    return out


# ----------------------------------------------------------------------------- bucket 4: luck / penny
def luck_flags(q: pd.DataFrame, facts: dict, turn20, zero_volume_days: int, market: str, cfg: dict) -> list[dict]:
    """The luck bucket's filters, as flags on a holding: surveillance list (where stored), pledged promoter shares, losses getting worse, untradeable volume."""
    L = cfg["luck"]
    out = []
    sv = facts.get("surveillance_text")
    out.append(crit("surveillance", "Surveillance list (ASM / GSM)", "unknown" if sv is None else "fail" if str(sv).strip().upper() in {x.upper() for x in L["surveillance_values"]} else "pass",
                    "ASM / GSM stage is not stored: type it on the stock." if sv is None else f"Surveillance: {sv}."))  # fmt: skip
    pl = facts.get("pledged_pct")
    out.append(crit("pledged", "Pledged promoter shares", "unknown" if pl is None else "fail" if pl > L["max_pledged"] else "pass",
                    "Pledged shares are not stored: type it on the stock." if pl is None else f"{pl:.0%} of promoter shares pledged (flag above {L['max_pledged']:.0%})."))
    y = yoy_table(q)
    n = int(L["loss_quarters"])
    last = y.tail(n)
    q2 = q.set_index("period_end")["net_profit"] if len(q) else pd.Series(dtype=float)
    worse = None
    if len(last) >= n and len(q2):
        worse = all((r.period_end in q2.index and q2[r.period_end] < 0 and r.np_yoy is not None and math.isfinite(r.np_yoy) and r.np_yoy < 0) for r in last.itertuples())
    out.append(crit("losses", "Losses getting worse", "unknown" if worse is None else "fail" if worse else "pass",
                    "Not enough quarters stored." if worse is None else (f"Loss-making and worse than a year earlier in each of the last {n} quarters." if worse else "Losses are not widening.")))  # fmt: skip
    floor = float(L[f"min_turnover_{market}"])
    bad = turn20 is not None and math.isfinite(turn20) and (turn20 < floor or zero_volume_days >= 3)
    out.append(crit("volume", "Tradeable volume", "unknown" if turn20 is None or not math.isfinite(turn20) else "fail" if bad else "pass",
                    "No traded value." if turn20 is None or not math.isfinite(turn20) else f"20-session average traded value {turn20:,.0f} (flag under {floor:,.0f}); {zero_volume_days} no-trade days in the last 20."))  # fmt: skip
    return out


# ----------------------------------------------------------------------------- caps
def cap_status(value: float | None, book: float | None, cap: float) -> dict:
    share = (value / book) if value is not None and book else None
    return {"share": share, "cap": cap, "over": bool(share is not None and share > cap + 1e-9),
            "room_value": None if share is None else max(cap * book - value, 0.0)}  # fmt: skip


def bucket_caps(positions: list[dict], book: float, cfg: dict) -> list[dict]:
    """Warnings for the caps: luck total and per stock, theme total and per stock. positions: {symbol, bucket, theme_id, theme, value}."""
    out = []
    if not book:
        return out
    L, T = cfg["luck"], cfg["theme"]
    luck = [p for p in positions if p["bucket"] == "luck"]
    tot = sum(p["value"] or 0 for p in luck)
    if tot / book > L["cap_total"] + 1e-9:
        out.append({"bucket": "luck", "kind": "cap_total", "text": f"Luck bucket is {tot / book:.1%} of the book (cap {L['cap_total']:.0%})."})
    for p in luck:
        if (p["value"] or 0) / book > L["cap_stock"] + 1e-9:
            out.append({"bucket": "luck", "kind": "cap_stock", "symbol": p["symbol"], "text": f"{p['symbol']} is {p['value'] / book:.2%} of the book (luck cap {L['cap_stock']:.0%} a stock)."})
    themes: dict = {}
    for p in positions:
        if p["bucket"] == "theme":
            themes.setdefault(p.get("theme") or "?", []).append(p)
    for name, ps in themes.items():
        tv = sum(p["value"] or 0 for p in ps)
        if tv / book > T["cap_theme"] + 1e-9:
            out.append({"bucket": "theme", "kind": "cap_theme", "theme": name, "text": f"Theme {name} is {tv / book:.1%} of the book (cap {T['cap_theme']:.0%})."})
        for p in ps:
            if (p["value"] or 0) / book > T["cap_stock"] + 1e-9:
                out.append({"bucket": "theme", "kind": "cap_stock", "symbol": p["symbol"], "text": f"{p['symbol']} is {p['value'] / book:.1%} of the book (theme cap {T['cap_stock']:.0%} a stock)."})
    return out


def averaging_down(events: list[dict]) -> list[dict]:
    """Buys / adds at a price below the position's running average cost at that time (luck bucket: no averaging down)."""
    out, qty, cost = [], 0.0, 0.0
    for e in sorted(events, key=lambda x: (x["event_date"], x.get("id", 0))):
        q, p = float(e["qty"]), float(e["price"])
        if e["kind"] in ("open", "buy", "add"):
            if e["kind"] != "open" and qty > 0 and p < cost / qty - 1e-9:
                out.append({"id": e.get("id"), "date": str(e["event_date"]), "price": p, "average": cost / qty})
            qty, cost = qty + q, cost + q * p
        elif e["kind"] == "sell" and qty > 0:
            frac = min(q / qty, 1.0)
            qty, cost = qty - q, cost * (1 - frac)
    return out


# ----------------------------------------------------------------------------- time-weighted return
def twr_levels(value: pd.Series, flow: pd.Series) -> pd.Series:
    """Daily time-weighted return level (100 at the first day with a position). value = what the positions are worth at each close (after that day's
    buys and sells), flow = the money put in (+) or taken out (-) that day, at the close. r_t = (V_t - F_t) / V_{t-1} - 1."""
    v = value.astype(float).fillna(0.0)
    f = flow.reindex(v.index).fillna(0.0).astype(float)
    level, out, prev = 100.0, [], 0.0
    started = False
    for t in v.index:
        cur, fl = float(v[t]), float(f[t])
        if not started:
            if cur > 0 or fl != 0:
                started = True
                out.append(100.0)
            else:
                out.append(np.nan)
            prev = cur
            continue
        if prev > 1e-9:
            level *= (cur - fl) / prev
        out.append(level)
        prev = cur
    return pd.Series(out, index=v.index)


def max_drawdown(level: pd.Series) -> dict:
    s = level.dropna()
    if len(s) < 2:
        return {"max_dd": None, "from": None, "to": None}
    peak = s.cummax()
    dd = s / peak - 1
    end = dd.idxmin()
    start = s.loc[:end].idxmax()
    return {"max_dd": float(dd.min()), "from": pd.Timestamp(start).date().isoformat(), "to": pd.Timestamp(end).date().isoformat()}


def window_return(level: pd.Series, sessions: int) -> float | None:
    s = level.dropna()
    if len(s) <= sessions:
        return None
    return float(s.iloc[-1] / s.iloc[-1 - sessions] - 1)


def total_return(level: pd.Series) -> float | None:
    s = level.dropna()
    return float(s.iloc[-1] / s.iloc[0] - 1) if len(s) >= 2 else None


def rolling_mean(level: pd.Series, sessions: int) -> float | None:
    """Average return over every `sessions`-session stretch of a level series (the book's average 2-week return, for the scoreboard)."""
    s = level.dropna()
    if len(s) <= sessions:
        return None
    r = s.iloc[sessions:].to_numpy() / s.iloc[:-sessions].to_numpy() - 1
    return float(np.mean(r))


# ----------------------------------------------------------------------------- scoreboard tiers
def quarter_wins(s: pd.Series, idx: pd.Series) -> tuple[int, int]:
    """(quarters ahead of the index, quarters) over calendar quarters of the common days; the first quarter counts from the first value."""
    both = pd.concat([s, idx], axis=1, keys=["s", "i"]).dropna()
    if len(both) < 2:
        return 0, 0
    q = both.groupby(both.index.to_period("Q")).last()
    first = both.iloc[[0]]
    base = pd.concat([first.rename(index=lambda _: q.index[0] - 1), q])
    ret = base.pct_change().dropna()
    return int((ret["s"] > ret["i"]).sum()), len(ret)


def tier_card(s: pd.Series, me: pd.Series | None, idx: pd.Series | None, cfg: dict, market: str, cost_drag: float = 0.0, is_me: bool = False) -> dict:
    """The four tiers for one strategy or bucket over the days it has: (1) beats Me, (2) beats the index by the margin after costs and tax, (3) drawdown no worse
    than the index, (4) ahead of the index in most calendar quarters. `tier` counts the passes in a row from the first. Rows shorter than `min_sessions` have none."""
    t = cfg["tiers"]
    s = s.dropna()
    out = {"checks": [], "tier": 0, "text": ""}
    if len(s) < int(t["min_sessions"]) or idx is None:
        out["text"] = f"Under {t['min_sessions']} sessions of history: no tiers yet."
        out["checks"] = [crit(k, lbl, "unknown", "Too short.") for k, lbl in (("me", "Beats Me"), ("index", "Beats the index after costs and tax"), ("dd", "Drawdown no worse than the index"), ("quarters", "Wins most quarters"))]
        return out
    i = idx.reindex(s.index).ffill()
    ok = i.notna()
    s, i = s[ok], i[ok]
    if len(s) < 2:
        return out
    rs, ri = total_return(s), total_return(i)
    tax = float(t[f"tax_{market}"])
    after = lambda r: r - tax * max(r, 0.0)
    checks = []
    if is_me or me is None:
        checks.append(crit("me", "Beats Me", "unknown", "This is you." if is_me else "No book to compare with.", None))
    else:
        m = me.reindex(s.index).ffill().dropna()
        rm = total_return(m) if len(m) >= 2 else None
        if rm is None:
            checks.append(crit("me", "Beats Me", "unknown", "No overlap with your book.", None))
        else:
            checks.append(crit("me", "Beats Me", "pass" if rs > rm else "fail", f"{pct(rs)} against your {pct(rm)} over the same days.", rs - rm))
    diff = after(rs - cost_drag) - after(ri)
    checks.append(crit("index", "Beats the index after costs and tax", "pass" if diff >= float(t["margin"]) else "fail",
                       f"{pct(rs)} (after costs {pct(rs - cost_drag)}, after {tax:.0%} tax {pct(after(rs - cost_drag))}) against the index {pct(ri)} (after tax {pct(after(ri))}): {diff * 100:+.1f} pts, margin {float(t['margin']) * 100:.0f} pts.", diff))  # fmt: skip
    ds, di = max_drawdown(s)["max_dd"], max_drawdown(i)["max_dd"]
    checks.append(crit("dd", "Drawdown no worse than the index", "pass" if abs(ds) <= abs(di) + 1e-9 else "fail", f"Worst fall {pct(ds)} against the index's {pct(di)}.", ds))
    w, n = quarter_wins(s, i)
    if n < int(t["min_quarters"]):
        checks.append(crit("quarters", "Wins most quarters", "unknown", f"{n} full quarter(s) so far; {t['min_quarters']} needed.", None))
    else:
        checks.append(crit("quarters", "Wins most quarters", "pass" if w / n > float(t["quarters_won_min"]) else "fail", f"Ahead of the index in {w} of {n} quarters.", w / n))
    tier = 0
    for c in checks:
        if c["status"] == "pass":
            tier += 1
        elif not (is_me and c["id"] == "me"):
            break
    out.update(checks=checks, tier=tier, text=f"Tier {tier} of 4" + (" (counted from the index test: you cannot beat yourself)" if is_me else ""))
    return out
