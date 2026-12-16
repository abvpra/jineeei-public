"""`jineeei research-check`: proves the collected data can be analysed, end to end.

For each market it loads the liquid universe's prices, adjusts for corporate actions, builds
features and runs one small event study. The output is a plain-text report to read or paste
into a chat. It is a smoke test of the data and tooling, not a validated trading result.
"""

from __future__ import annotations

import datetime as dt
import io
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import data, outlook

BIG_MOVE = 0.40  # a daily move this large is either news or an unadjusted corporate action
HORIZON = 20  # sessions held in the event study


class Problem(str):
    """A finding: reads like plain text, and carries what to do about it in `.fix`."""

    fix: str | None = None

    def __new__(cls, text: str, fix: str | None = None):
        obj = super().__new__(cls, text)
        obj.fix = fix
        return obj


class Report:
    def __init__(self):
        self.buf = io.StringIO()
        self.problems: list[Problem] = []

    def line(self, text: str = "") -> None:
        self.buf.write(text + "\n")

    def problem(self, text: str, fix: str | None = None) -> None:
        self.problems.append(Problem(text, fix))
        self.line(f"  ⚠️ {text}")

    @contextmanager
    def section(self, title: str):
        t0 = time.perf_counter()
        self.line(f"\n== {title}")
        try:
            yield
        except Exception as e:  # noqa: BLE001 — a failing section is itself a finding
            self.problem(
                f"{title}: section failed: {type(e).__name__}: {e}",
                "A bug or a data shape the code didn't expect. Send this report to Claude.",
            )
        self.line(f"  ({time.perf_counter() - t0:.1f}s)")

    def table(self, df: pd.DataFrame, max_rows: int = 10) -> None:
        if df.empty:
            self.line("  (none)")
            return
        text = df.head(max_rows).to_string(index=False, float_format=lambda v: f"{v:,.3f}")
        for row in text.splitlines():
            self.line("  " + row)


def inventory(conn, rep: Report) -> None:
    df = data.query(
        """
        SELECT i.market, min(o.trade_date) AS first_day, max(o.trade_date) AS last_day,
               count(DISTINCT o.trade_date) AS sessions,
               count(DISTINCT o.instrument_id) AS instruments, count(*) AS rows
        FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
        GROUP BY 1 ORDER BY 1
        """,
        conn=conn,
    )
    rep.table(df)
    per_year = data.query(
        """
        SELECT i.market, extract(year FROM o.trade_date)::int AS year,
               count(DISTINCT o.trade_date) AS sessions,
               round(count(*)::numeric / count(DISTINCT o.trade_date)) AS stocks_per_day
        FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
        GROUP BY 1, 2 ORDER BY 1, 2
        """,
        conn=conn,
    )
    rep.line("  Stocks per day by year:")
    for market, g in per_year.groupby("market"):
        cells = ", ".join(f"{int(r.year)}: {int(r.stocks_per_day):,}" for r in g.itertuples())
        rep.line(f"    {market}  {cells}")
        spd = g["stocks_per_day"].astype(float)
        if len(spd) > 1 and spd.iloc[-1] < 0.5 * spd.iloc[:-1].median():
            rep.problem(
                f"{market}: latest year has far fewer stocks per day than earlier years",
                "Days are missing or partial. Data page → Gap check, then re-run the backfill "
                "for the dates it lists.",
            )
    other = data.query(
        """
        SELECT 'universe snapshots' AS what, universe AS detail, count(DISTINCT as_of) AS days,
               min(as_of)::text AS first, max(as_of)::text AS last FROM universe_snapshots GROUP BY 2
        UNION ALL
        SELECT 'index closes', 'NSE', count(DISTINCT trade_date), min(trade_date)::text,
               max(trade_date)::text FROM index_daily
        UNION ALL
        SELECT 'delivery %', 'NSE', count(DISTINCT trade_date), min(trade_date)::text,
               max(trade_date)::text FROM nse_delivery_daily
        UNION ALL
        SELECT 'FII/DII flows', 'NSE', count(DISTINCT trade_date), min(trade_date)::text,
               max(trade_date)::text FROM fii_dii_flows
        UNION ALL
        SELECT 'corporate actions', market || ' ' || kind, count(*), min(ex_date)::text,
               max(ex_date)::text FROM corporate_actions GROUP BY market, kind
        """,
        conn=conn,
    )
    rep.table(other)


def adjustments(px: pd.DataFrame, market: str, rep: Report) -> None:
    """Do splits/bonuses distort returns? Compares raw close-to-close with adjusted returns."""
    g = px.groupby("instrument_id", sort=False)
    raw = px["close"] / g["close"].shift() - 1
    big_raw = raw.abs() > BIG_MOVE
    explained = big_raw & (px["ret"].abs() < BIG_MOVE / 2)
    rep.line(
        f"  Raw daily moves beyond ±{BIG_MOVE:.0%}: {int(big_raw.sum()):,}; explained by "
        f"corporate-action adjustment: {int(explained.sum()):,}"
    )
    if market == "IN" and big_raw.sum() >= 10 and explained.sum() < 0.5 * big_raw.sum():
        rep.problem(
            "IN: most split/bonus-sized moves are unadjusted — corporate actions are missing",
            "Load them: jineeei nse-corp-actions --from 2021-01-01",
        )
    info = px.attrs.get("adjustments") or {}
    if info:
        rep.line(
            f"  Announced actions applied: {info['applied']:,} ({info['moved']:,} on a different "
            f"day than announced); skipped, prices never moved: {len(info['skipped']):,}; "
            f"inferred from prices: {len(info['inferred']):,}"
        )
        if info["skipped"]:
            rep.line("    skipped e.g. " + ", ".join(f"{s} {d}" for s, d, _ in info["skipped"][:6]))
        if info["inferred"]:
            rep.line(
                "    inferred e.g. "
                + ", ".join(f"{s} {d} ×{k:g}" for s, d, k in info["inferred"][:6])
            )
    events = px.loc[(px["adj_factor"] / g["adj_factor"].shift() - 1).abs() > 0.02]
    rep.line(f"  Corporate-action adjustments detected: {len(events):,}")
    if len(events):
        g2 = px.groupby("instrument_id", sort=False)
        shown = px.assign(
            ratio=(g2["adj_factor"].shift() / px["adj_factor"]).round(4), raw_move=raw
        ).loc[events.index, ["trade_date", "symbol", "ratio", "raw_move", "ret"]]
        rep.line("  Largest (ratio 0.5 = 1:1 bonus or 2-for-1 split):")
        rep.table(
            shown.sort_values("ratio").head(5).assign(trade_date=lambda d: d.trade_date.dt.date)
        )
    left = px.loc[px["in_universe"] & (px["ret"].abs() > BIG_MOVE)]
    rep.line(
        f"  Liquid-universe days still moving beyond ±{BIG_MOVE:.0%} after adjustment: {len(left):,}"
    )
    if len(left):
        rep.table(
            left.assign(trade_date=left.trade_date.dt.date)[
                ["trade_date", "symbol", "close", "ret"]
            ]
            .sort_values("ret", key=abs, ascending=False)
            .head(5)
        )
    member_days = int(px["in_universe"].sum())
    # India has 20% price bands, and a liquid US stock rarely moves 40% in a day, so more than
    # 1 in 10,000 member-days means unadjusted corporate actions or bad bars.
    if member_days and len(left) > 0.0001 * member_days:
        rep.problem(
            f"{market}: {len(left):,} adjusted moves beyond ±{BIG_MOVE:.0%} in the liquid "
            "universe — more than news alone would explain; check adjustments",
            "Look at the largest ones in the table above on the Stock page (As traded vs "
            "Adjusted). Splits Alpaca or NSE missed show as a round-ratio jump on normal "
            "volume; send the list to Claude to tune the inference.",
        )


def features(px: pd.DataFrame) -> pd.DataFrame:
    """Per stock per day, using only data up to that day."""
    g = px.groupby("instrument_id", sort=False)
    prior_high = g["adj_close"].transform(lambda s: s.shift().rolling(252, min_periods=200).max())
    avg_vol = g["volume"].transform(lambda s: s.shift().rolling(20, min_periods=15).mean())
    out = px.assign(
        breakout=px["adj_close"] > prior_high,
        vol_ratio=px["volume"] / avg_vol,
        # Winsorised: one bad bar (a reused ticker, a bankruptcy re-listing) must not swing
        # an average built from thousands of events.
        fwd=(g["adj_close"].shift(-HORIZON) / px["adj_close"] - 1).clip(-0.9, 2.0),
    )
    if "deliv_pct" in px.columns:
        avg_deliv = g["deliv_pct"].transform(lambda s: s.shift().rolling(20, min_periods=15).mean())
        out["deliv_change"] = px["deliv_pct"] - avg_deliv
    return out


def screen_latest(f: pd.DataFrame, market: str, rep: Report) -> None:
    last = f["trade_date"].max()
    today = f.loc[(f["trade_date"] == last) & f["in_universe"]]
    hits = today.loc[today["breakout"] & (today["vol_ratio"] >= 2)]
    rep.line(
        f"  {last.date()}: {len(today):,} liquid stocks, {int(today['breakout'].sum())} at a "
        f"52-week high, {len(hits)} of them on ≥2× average volume"
    )
    cols = ["symbol", "close", "ret", "vol_ratio"] + (
        ["deliv_pct", "deliv_change"] if market == "IN" else []
    )
    rep.table(hits.sort_values("vol_ratio", ascending=False)[cols])


def one_per_window(ev: pd.DataFrame, day_no: pd.Series, horizon: int) -> pd.DataFrame:
    """Keeps a stock's event only if its previous kept event is >= `horizon` sessions earlier,
    so no two counted events share a forward window."""
    keep = []
    for _, g in ev.groupby("instrument_id", sort=False):
        last = -(10**9)
        for idx, d in zip(g.index, day_no.loc[g.index], strict=True):
            if d - last >= horizon:
                keep.append(idx)
                last = d
    return ev.loc[keep]


def matched_placebo(u: pd.DataFrame, ev: pd.DataFrame, runs: int = 300) -> np.ndarray:
    """Mean excess of random stocks picked on the *same days* as the events, same count per
    day. Keeps the events' clustering in time, so market-wide days don't fool the test."""
    rng = np.random.default_rng(0)
    pools = {d: g.to_numpy() for d, g in u.groupby("trade_date")["excess"]}
    counts = ev.groupby("trade_date").size()
    days = [(pools[d], k) for d, k in counts.items() if d in pools]
    out = np.empty(runs)
    for i in range(runs):
        out[i] = np.concatenate([p[rng.integers(0, len(p), k)] for p, k in days]).mean()
    return out


def event_study(f: pd.DataFrame, rep: Report) -> None:
    """52-week-high breakout on >=2x volume -> next 20 sessions vs. the same-day universe."""
    u = f.loc[f["in_universe"] & f["fwd"].notna()].copy()
    if u.empty:
        rep.line("  Not enough history for forward returns.")
        return
    u["excess"] = u["fwd"] - u.groupby("trade_date")["fwd"].transform("mean")
    day_no = f["trade_date"].rank(method="dense")
    raw = u.loc[u["breakout"] & (u["vol_ratio"] >= 2)]
    ev = one_per_window(raw, day_no, HORIZON)
    n = len(ev)
    rep.line(
        f"  Window {u.trade_date.min().date()}..{u.trade_date.max().date()}, "
        f"{u.trade_date.nunique():,} days, {len(raw):,} signals, {n:,} events after "
        f"dropping repeats within {HORIZON} sessions"
    )
    if n < 30:
        rep.line("  Too few events for statistics.")
        return
    placebo = matched_placebo(u, ev)
    lo, hi = np.percentile(placebo, [2.5, 97.5])
    excess = ev["excess"].mean()
    verdict = "inside" if lo <= excess <= hi else "outside"
    rep.line(
        f"  {HORIZON}-day return after event: mean {ev['fwd'].mean():+.2%}, median "
        f"{ev['fwd'].median():+.2%}; vs universe: {excess:+.2%} "
        f"(beat it {(ev['excess'] > 0).mean():.0%} of the time)"
    )
    rep.line(
        f"  Random stocks on the same days: {lo:+.2%} to {hi:+.2%} (95% range) — "
        f"result is {verdict} what luck alone produces"
    )
    by_year = ev.groupby(ev["trade_date"].dt.year)["excess"].agg(["count", "mean"])
    rep.line(
        "  By year: "
        + ", ".join(f"{y}: {r['mean']:+.1%} (n={int(r['count'])})" for y, r in by_year.iterrows())
    )
    rep.line(
        "  Smoke test only: entry at the signal day's close, no costs, no out-of-sample split."
    )


def outlook_calibration(px: pd.DataFrame, market: str, rep: Report) -> None:
    """How often the Stock page's 50% and 80% outcome bands held, across liquid stocks."""
    for label, h in (("1 week", 5), ("1 month", 21)):
        c = outlook.pooled_calibration(px, h)
        if not c["n"]:
            rep.line(f"  {label}: not enough history (needs ~400 sessions per stock)")
            continue
        rep.line(
            f"  {label}: the 80% band held {c['in80']:.0%} and the 50% band {c['in50']:.0%} "
            f"of {c['n']:,} outcomes ({c['stocks']} stocks, each band built only from earlier data)"
        )
        if c["n"] >= 500 and not 0.70 <= c["in80"] <= 0.90:
            rep.problem(
                f"{market}: {label} outlook bands are miscalibrated (80% band held {c['in80']:.0%})",
                "Send this report to Claude: the volatility model needs re-tuning.",
            )


def run(years: int = 3, url: str | None = None) -> tuple[str, list[str]]:
    rep = Report()
    rep.line(f"Jineeei research check — {dt.datetime.now():%Y-%m-%d %H:%M}")
    t_all = time.perf_counter()
    with data.research_connection(url) as conn:
        with rep.section("Inventory"):
            inventory(conn, rep)
        for market in ("IN", "US"):
            end = data.query(
                "SELECT max(o.trade_date) AS d FROM ohlcv_daily o JOIN instruments i "
                "ON i.id = o.instrument_id WHERE i.market = %s",
                (market,),
                conn,
            )["d"].iloc[0]
            if pd.isna(end):
                rep.line(f"\n== {market}: no data")
                continue
            end = pd.Timestamp(end)
            start = end.date() - dt.timedelta(days=365 * years)
            px = pd.DataFrame()
            with rep.section(f"{market}: load {years}y of liquid-universe prices"):
                px = data.prices(
                    market, start, end.date(), universe=f"{market}_LIQ", history_days=400, conn=conn
                )
                mem = px.memory_usage(deep=True).sum() / 1e6
                rep.line(
                    f"  {len(px):,} rows, {px['instrument_id'].nunique():,} stocks, "
                    f"{px['trade_date'].min().date()}..{px['trade_date'].max().date()}, {mem:,.0f} MB"
                )
                if not px["in_universe"].any():
                    rep.problem(
                        f"{market}: no liquid-universe snapshots",
                        "Build them: jineeei universe (Data page → Rebuild recent universes)",
                    )
            if px.empty:
                continue
            with rep.section(f"{market}: corporate actions and return sanity"):
                adjustments(px, market, rep)
            f = pd.DataFrame()
            with rep.section(f"{market}: features (52-week high, volume ratio, delivery)"):
                f = features(px)
                rep.line(f"  {len(f):,} feature rows")
            if f.empty:
                continue
            with rep.section(f"{market}: latest-day screen"):
                screen_latest(f, market, rep)
            with rep.section(f"{market}: event study — 52-week high on 2× volume"):
                event_study(f, rep)
            with rep.section(f"{market}: outlook bands — walk-forward calibration"):
                outlook_calibration(px, market, rep)
    rep.line(f"\nTotal {time.perf_counter() - t_all:.0f}s. ")
    rep.line("Problems: " + ("none" if not rep.problems else str(len(rep.problems))))
    for p in rep.problems:
        rep.line(f"  - {p}")
    return rep.buf.getvalue(), rep.problems
