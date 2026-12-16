"""Data-quality gate for Phase 0: "2 weeks of clean daily data, no gaps".

For each market and window it reports, as gate failures:
  * missing sessions   — expected trading days with no prices at all
  * partial sessions   — US days with far fewer bars than the market has stocks; IN days with
                         <90% of the usual row count
  * missing symbols    — pinned US symbols (benchmarks, ADRs) absent on a complete day;
                         the NIFTY 100 index close absent on an IN session
  * anomalies          — rows with impossible OHLC (low > high, close outside range, close <= 0)
  * FII/DII gaps (IN)  — sessions since the first flow record with no flows
and, for information only, exchange events: universe members with no regular bar that day
because they moved series (EQ -> BE/BZ under surveillance), were suspended/halted, delisted or
didn't trade. NSE files load all-or-nothing, so a single missing Indian stock is never a
download gap.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import psycopg

from .. import universes
from ..calendars import expected_sessions

# Reference lists always checked, in addition to the liquidity universe (IN_LIQ / US_LIQ).
PINNED = {"IN": ("NIFTY100",), "US": ("US_ADR", "US_BENCH")}
BENCHMARK_INDEX = "NIFTY 100"  # IN sessions also need this index close


@dataclass
class GapReport:
    market: str
    start: dt.date
    end: dt.date
    expected: int = 0
    missing_sessions: list[dt.date] = field(default_factory=list)
    partial_sessions: list[dt.date] = field(default_factory=list)
    missing_symbols: dict[str, list[str]] = field(default_factory=dict)
    events: dict[str, list[str]] = field(default_factory=dict)
    anomalies: list[str] = field(default_factory=list)
    flow_gaps: list[dt.date] = field(default_factory=list)

    @property
    def blocking(self) -> bool:
        """Prices are incomplete (a missing or partial session): processing must wait for them. Nothing else blocks anything."""
        return bool(self.missing_sessions or self.partial_sessions)

    @property
    def ok(self) -> bool:
        """Nothing at all to report. Exchange events are information, never a gap."""
        return not (
            self.missing_sessions
            or self.partial_sessions
            or self.missing_symbols
            or self.anomalies
            or self.flow_gaps
        )

    @property
    def level(self) -> str:
        return "blocking" if self.blocking else "notes" if not self.ok else "clean"

    def summary(self) -> str:
        complete = self.expected - len(self.missing_sessions) - len(self.partial_sessions)
        head = (
            f"{'✅' if self.ok else '⚠️' if self.blocking else 'ℹ️'} {self.market} data {self.start}..{self.end}: "
            f"{complete}/{self.expected} sessions complete"
        )
        lines = [head]
        if self.missing_sessions:
            lines.append("Missing sessions: " + ", ".join(map(str, self.missing_sessions)))
        if self.partial_sessions:
            shown = ", ".join(map(str, self.partial_sessions[:8]))
            more = (
                f" (+{len(self.partial_sessions) - 8} more)"
                if len(self.partial_sessions) > 8
                else ""
            )
            lines.append(f"Partial sessions: {shown}{more}")
        for d, syms in list(self.missing_symbols.items())[:5]:
            more = f" (+{len(syms) - 15})" if len(syms) > 15 else ""
            lines.append(f"{d} missing {len(syms)}: {', '.join(syms[:15])}{more}")
        if self.anomalies:
            lines.append(f"Anomalies ({len(self.anomalies)}): " + "; ".join(self.anomalies[:5]))
        if self.flow_gaps:
            lines.append("FII/DII missing: " + ", ".join(map(str, self.flow_gaps)))
        if self.events:
            n = sum(len(v) for v in self.events.values())
            lines.append(f"ℹ️ Exchange events, not data gaps ({n}):")
            for d, items in list(self.events.items())[-5:]:
                lines.append(f"  {d}: {', '.join(items[:6])}" + (" …" if len(items) > 6 else ""))
        return "\n".join(lines)


def latest_published(market: str, now: dt.datetime | None = None) -> dt.date:
    """Most recent date whose EOD data should be out by now (NSE: 21:00 IST, US: 17:00 ET)."""
    if market == "IN":
        local = (now or dt.datetime.now(ZoneInfo("Asia/Kolkata"))).astimezone(
            ZoneInfo("Asia/Kolkata")
        )
        return local.date() if local.hour >= 21 else local.date() - dt.timedelta(days=1)
    local = (now or dt.datetime.now(ZoneInfo("America/New_York"))).astimezone(
        ZoneInfo("America/New_York")
    )
    return local.date() if local.hour >= 17 else local.date() - dt.timedelta(days=1)


def check(
    conn: psycopg.Connection, market: str, days: int = 30, end: dt.date | None = None
) -> GapReport:
    end = end or latest_published(market)
    start = end - dt.timedelta(days=days)
    expected = expected_sessions(conn, market, start, end)
    rep = GapReport(market, start, end, expected=len(expected))

    present = {
        d
        for (d,) in conn.execute(
            "SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i "
            "ON i.id = o.instrument_id WHERE i.market = %s AND o.trade_date BETWEEN %s AND %s",
            (market, start, end),
        )
    }
    rep.missing_sessions = [d for d in expected if d not in present]

    counts = dict(
        conn.execute(
            "SELECT o.trade_date, count(*) FROM ohlcv_daily o JOIN instruments i "
            "ON i.id = o.instrument_id WHERE i.market = %s AND o.trade_date BETWEEN %s AND %s "
            "GROUP BY 1",
            (market, start, end),
        ).fetchall()
    )
    # Partial sessions. US: against the number of stocks we collect (independent of what was
    # collected, so a run of uniformly sparse days is still caught). IN: one file per day, so
    # compare with the window's typical count.
    if market == "US":
        from ..collectors import us_eod

        need = us_eod.MIN_COVERAGE * us_eod.expected_rows_per_day(conn)
        rep.partial_sessions = [d for d in expected if d in present and counts.get(d, 0) < need]
        if rep.partial_sessions:
            typical = int(statistics.median(counts[d] for d in rep.partial_sessions))
            rep.anomalies.append(
                f"{len(rep.partial_sessions)} US session(s) with ~{typical} rows, "
                f"expected >= {int(need)}"
            )
    elif len(counts) >= 3:
        typical = statistics.median(counts.values())
        rep.partial_sessions = [d for d, n in sorted(counts.items()) if n < 0.9 * typical]

    pinned = conn.execute(
        "SELECT DISTINCT i.id, i.symbol FROM universe_members u JOIN instruments i "
        "ON i.id = u.instrument_id WHERE u.universe = ANY(%s) AND u.removed_on IS NULL",
        (list(PINNED[market]),),
    ).fetchall()
    for d in sorted(present - set(rep.partial_sessions)):
        # Expected members: pinned lists + the liquid universe as known at the previous close.
        members = set(pinned) | set(universes.members_as_of(conn, market, d - dt.timedelta(1)))
        if not members:
            continue
        have = {
            iid
            for (iid,) in conn.execute(
                "SELECT instrument_id FROM ohlcv_daily WHERE trade_date = %s "
                "AND instrument_id = ANY(%s)",
                (d, [m[0] for m in members]),
            )
        }
        absent = sorted((sym, iid) for iid, sym in members if iid not in have)
        if not absent:
            continue
        if market == "US":
            gaps_ = [sym for sym, iid in absent if (iid, sym) in set(pinned)]
            if gaps_:
                rep.missing_symbols[str(d)] = gaps_
            events = [f"{sym} (no bar)" for sym, iid in absent if (iid, sym) not in set(pinned)]
        else:
            other = dict(
                conn.execute(
                    "SELECT i.symbol, string_agg(i.series, '/') FROM ohlcv_daily o "
                    "JOIN instruments i ON i.id = o.instrument_id WHERE i.market = 'IN' "
                    "AND o.trade_date = %s AND i.symbol = ANY(%s) GROUP BY 1",
                    (d, [sym for sym, _ in absent]),
                ).fetchall()
            )
            events = [
                f"{sym} (traded as {other[sym]})" if sym in other else f"{sym} (no trade)"
                for sym, _ in absent
            ]
        if events:
            rep.events[str(d)] = events

    for d, sym, series, o, h, l, c in conn.execute(
        "SELECT o.trade_date, i.symbol, i.series, o.open, o.high, o.low, o.close FROM ohlcv_daily o "
        "JOIN instruments i ON i.id = o.instrument_id "
        "WHERE i.market = %s AND o.trade_date BETWEEN %s AND %s AND ("
        " o.close <= 0 OR o.low > o.high OR o.close > o.high * 1.0001 "
        " OR o.close < o.low * 0.9999)",
        (market, start, end),
    ):
        if market == "IN" and series not in (None, "", "EQ"):
            # trade-for-trade / surveillance series (BE, BZ, SM, ...) print odd bars: an exchange event, not a data fault
            rep.events.setdefault(str(d), []).append(f"{sym} ({series} series: odd bar)")
            continue
        rep.anomalies.append(f"{d} {sym} o={o} h={h} l={l} c={c}")

    if market == "IN":
        with_index = {
            d
            for (d,) in conn.execute(
                "SELECT trade_date FROM index_daily WHERE market = 'IN' "
                "AND index_name = %s AND trade_date BETWEEN %s AND %s",
                (BENCHMARK_INDEX, start, end),
            )
        }
        for d in sorted(present - with_index):
            rep.missing_symbols.setdefault(str(d), []).append(f"{BENCHMARK_INDEX} (index)")
        first = conn.execute("SELECT min(trade_date) FROM fii_dii_flows").fetchone()[0]
        if first:
            flows = {
                d
                for (d,) in conn.execute(
                    "SELECT trade_date FROM fii_dii_flows WHERE category = 'FII' "
                    "AND trade_date BETWEEN %s AND %s",
                    (start, end),
                )
            }
            rep.flow_gaps = [d for d in expected if d >= first and d not in flows]
    return rep


def save(conn: psycopg.Connection, rep: GapReport) -> None:
    conn.execute(
        "INSERT INTO gap_reports (market, window_from, window_to, missing_sessions, "
        "partial_sessions, missing_symbols, events, ok, anomalies, flow_gaps) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            rep.market,
            rep.start,
            rep.end,
            rep.missing_sessions,
            rep.partial_sessions,
            json.dumps(rep.missing_symbols),
            json.dumps(rep.events),
            rep.ok,
            json.dumps(rep.anomalies[:200]),
            rep.flow_gaps,
        ),
    )
    conn.commit()
