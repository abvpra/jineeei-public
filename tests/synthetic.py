"""Synthetic market data with planted corporate actions, for testing the research tools.

India: on a bonus day the raw close halves; NSE's prev_close stays unadjusted (as in the real
bhavcopy) and a "Bonus 1:1" row goes into corporate_actions. US: on a split day the raw close
halves and adj_close for all earlier days is halved, as Alpaca returns it.
"""

from __future__ import annotations

import datetime as dt
import io

import _snap
import numpy as np

from jineeei import universes
from jineeei.calendars import expected_sessions
from jineeei.db import InstrumentCache


def _copy(conn, table: str, cols: list[str], rows) -> None:
    buf = io.StringIO()
    for r in rows:
        buf.write("\t".join("\\N" if v is None else str(v) for v in r) + "\n")
    with conn.cursor() as cur, cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
        cp.write(buf.getvalue())


def populate(conn, n_in=40, n_us=40, start=dt.date(2023, 1, 2), end=dt.date(2026, 10, 16), seed=7):
    """Returns {(market, symbol): [corporate-action dates]}. Built once per code hash and loaded from a snapshot (tests/_snap.py)."""
    args = {"n_in": n_in, "n_us": n_us, "start": start, "end": end, "seed": seed}
    return _snap.cached(
        conn, ("populate", tuple(sorted(args.items()))), lambda c: _populate(c, **args)
    )


def _populate(conn, n_in=40, n_us=40, start=dt.date(2023, 1, 2), end=dt.date(2026, 10, 16), seed=7):
    rng = np.random.default_rng(seed)
    cache = InstrumentCache(conn)
    planted: dict[tuple[str, str], list[dt.date]] = {}
    for market, n in (("IN", n_in), ("US", n_us)):
        sessions = expected_sessions(conn, market, start, end)
        ohlcv, deliv = [], []
        for k in range(n):
            sym = f"{market}{k:03d}"
            series = "EQ" if market == "IN" else ""
            iid = cache.get(
                market, sym, series, currency="INR" if market == "IN" else "USD", asset_type="Stock"
            )
            rets = rng.normal(0.0004, 0.02, len(sessions))
            price = float(rng.uniform(100, 2000))
            splits = set()
            if k % 4 == 0:  # every 4th stock gets one 1:1 bonus / 2-for-1 split
                splits.add(int(rng.integers(300, len(sessions) - 50)))
            closes, prevs = [], []
            for t, r in enumerate(rets):
                prev_adj = price  # NSE's PREV_CLOSE: yesterday's close, never adjusted
                if t in splits:
                    price /= 2
                price = price * (1 + r)
                closes.append(price)
                prevs.append(prev_adj)
            planted[(market, sym)] = [sessions[t] for t in sorted(splits)]
            if market == "IN":
                for t in splits:
                    conn.execute(
                        "INSERT INTO corporate_actions (market, symbol, ex_date, kind, factor, "
                        "subject, source) VALUES ('IN', %s, %s, 'bonus', 0.5, 'Bonus 1:1', 'test')",
                        (sym, sessions[t]),
                    )
            closes = np.array(closes)
            # US adjusted close: halve everything before each split
            factor = np.ones(len(sessions))
            for t in splits:
                factor[:t] *= 0.5
            vols = rng.integers(100_000, 2_000_000, len(sessions)) * (n - k)  # k=0 most liquid
            for t, d in enumerate(sessions):
                c = round(closes[t], 2)
                o = round(c / (1 + rets[t] / 2), 2)
                hi, lo = max(o, c) * 1.01, min(o, c) * 0.99
                ohlcv.append(
                    (
                        d, iid, o, round(hi, 2), round(lo, 2), c,
                        round(c * factor[t], 4) if market == "US" else None,
                        round(prevs[t], 2) if market == "IN" and t > 0 else None,
                        int(vols[t]), round(c * vols[t], 2), "synthetic",
                    )
                )  # fmt: skip
                if market == "IN":
                    deliv.append((d, iid, int(vols[t]), int(vols[t] * 0.4), 40.0))
        _copy(
            conn,
            "ohlcv_daily",
            ["trade_date", "instrument_id", "open", "high", "low", "close", "adj_close",
             "prev_close", "volume", "turnover", "source"],
            ohlcv,
        )  # fmt: skip
        if deliv:
            _copy(
                conn,
                "nse_delivery_daily",
                ["trade_date", "instrument_id", "traded_qty", "deliv_qty", "deliv_pct"],
                deliv,
            )
        conn.commit()
        _benchmark(conn, market, sessions, rng)
        universes.build(conn, market, sessions[0], sessions[-1])
    return planted


def _benchmark(conn, market: str, sessions: list[dt.date], rng) -> None:
    """India: a NIFTY 100 and a NIFTY 500 index series (the return labels' benchmark, with opens). US: SPY, an ETF in the US_BENCH reference list."""
    level = np.cumprod(1 + rng.normal(0.0003, 0.01, len(sessions))) * 20000
    if market == "IN":
        _copy(conn, "index_daily", ["trade_date", "market", "index_name", "close", "source"],
              [(d, "IN", "NIFTY 100", round(v, 2), "synthetic") for d, v in zip(sessions, level, strict=True)])  # fmt: skip
        prev = np.concatenate([[level[0]], level[:-1]])
        _copy(conn, "index_daily", ["trade_date", "market", "index_name", "open", "high", "low", "close", "source"],
              [(d, "IN", "NIFTY 500", round(p * 1.001, 2), round(max(p, v) * 1.005, 2), round(min(p, v) * 0.995, 2), round(v, 2), "synthetic")
               for d, p, v in zip(sessions, prev, level, strict=True)])  # fmt: skip
    else:
        iid = InstrumentCache(conn).get("US", "SPY", "", currency="USD", asset_type="ETF")
        _copy(conn, "ohlcv_daily",
              ["trade_date", "instrument_id", "open", "high", "low", "close", "adj_close",
               "volume", "turnover", "source"],
              [(d, iid, round(v / 40, 2), round(v / 40 * 1.005, 2), round(v / 40 * 0.995, 2),
                round(v / 40, 2), round(v / 40, 4), 1000, round(v / 40 * 1000, 2), "synthetic")
               for d, v in zip(sessions, level, strict=True)])  # fmt: skip
        conn.execute("INSERT INTO universe_members (universe, instrument_id, added_on) "
                     "VALUES ('US_BENCH', %s, %s)", (iid, sessions[0]))  # fmt: skip
    conn.commit()


def populate_fundamentals(conn, seed=11):
    """P/E, industries, results, shareholding and news for every stock in the latest liquid universes (snapshot, as populate)."""
    return _snap.cached(
        conn, ("fundamentals", (("seed", seed),)), lambda c: _fundamentals(c, seed=seed)
    )


def _fundamentals(conn, seed=11):
    """P/E, industries, 6 quarters of results, 4 quarters of shareholding and some news for
    every stock in the latest liquid universes, so every Marks component has data."""
    rng = np.random.default_rng(seed)
    today = conn.execute("SELECT max(trade_date) FROM ohlcv_daily").fetchone()[0]
    industries = ["Banks", "Software", "Pharma", "Autos"]
    q_ends = [dt.date(2026, 6, 30), dt.date(2026, 3, 31), dt.date(2025, 12, 31),
              dt.date(2025, 9, 30), dt.date(2025, 6, 30), dt.date(2025, 3, 31)]  # fmt: skip
    for market in ("IN", "US"):
        syms = [r[0] for r in conn.execute(
            "SELECT symbol FROM v_universe_latest WHERE universe = %s ORDER BY rank", (f"{market}_LIQ",))]  # fmt: skip
        f, res, shp, news = [], [], [], []
        for k, s in enumerate(syms):
            ind = industries[k % 4]
            eps = float(rng.uniform(-5, 60)) if k % 9 else -3.0  # some loss-makers
            f.append(
                (
                    market,
                    s,
                    today,
                    None,
                    None,
                    round(eps, 4),
                    None,
                    "Sector " + ind[0],
                    ind,
                    ind,
                    "synthetic",
                )
            )
            rev = float(rng.uniform(1e3, 1e5))
            for j, e in enumerate(q_ends):
                r = rev * (1 - 0.03 * j) * float(rng.uniform(0.9, 1.1))
                res.append((market, s, e, False, r, r * float(rng.uniform(-0.05, 0.25)),
                            e + dt.timedelta(days=40), "synthetic"))  # fmt: skip
            if market == "IN":
                fii = float(rng.uniform(5, 30))
                for j, e in enumerate(q_ends[:4]):
                    shp.append(("IN", s, e, 50.0, round(fii - j * float(rng.normal(0, 1)), 3),
                                float(rng.uniform(5, 20)), 6.0, 30.0, e + dt.timedelta(days=20), "synthetic"))  # fmt: skip
            if k % 3 == 0:
                t = dt.datetime.combine(
                    today - dt.timedelta(days=int(rng.integers(1, 15))), dt.time(11, 0)
                )
                news.append((f"{market}{s}{k}", market, s, t.replace(tzinfo=dt.UTC), f"{s} wins a large order",
                             None, "https://example.com/n", "synthetic", "news"))  # fmt: skip
        _copy(conn, "fundamentals", ["market", "symbol", "as_of", "pe", "sector_pe", "eps_ttm", "shares_out",
                                     "sector", "industry", "basic_industry", "source"], f)  # fmt: skip
        _copy(conn, "quarterly_results", ["market", "symbol", "period_end", "consolidated", "revenue",
                                          "net_profit", "available_on", "source"], res)  # fmt: skip
        if shp:
            _copy(conn, "shareholding", ["market", "symbol", "period_end", "promoter_pct", "fii_pct",
                                         "dii_pct", "mf_pct", "public_pct", "filed_on", "source"], shp)  # fmt: skip
        _copy(conn, "news_items", ["id", "market", "symbol", "published_at", "headline", "summary", "url",
                                   "source", "kind"], news)  # fmt: skip
    conn.commit()


_snap._REAL.update({"populate": _populate, "fundamentals": _fundamentals})
